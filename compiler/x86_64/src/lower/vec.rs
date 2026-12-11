//! Lowering of the 128-bit vector instructions to SSE (up to SSE4.2).
//!
//! Operations SSE has no instruction for (64-bit multiplies and min/max,
//! per-lane variable shifts, 8-bit shifts and multiplies, unsigned
//! conversions, `round`, ...) are done lane by lane: the operands are
//! stored to scratch stack slots, each lane goes through the scalar
//! lowering, and the result is loaded back.

use super::*;

fn size_of(shape: VecShape) -> u8 {
    shape.lane_bits().trailing_zeros() as u8 - 3
}

type LaneOp<'a, 'op> = dyn FnMut(&mut Lower<'a>, Reg, Reg, Option<Reg>) -> R<()> + 'op;

impl<'a> Lower<'a> {
    pub(super) fn lower_vector(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        let rd = self.value_vreg(f.first_result(inst));
        match *f.inst(inst) {
            InstData::Vconst { bits } => self.emit(MInst::VConst { rd, bits }),
            InstData::Splat { shape, arg } => {
                let rn = self.value_reg(arg);
                self.splat(shape, rd, rn);
            }
            InstData::ExtractLane { shape, lane, arg } => {
                let rn = self.value_reg(arg);
                self.extract_lane(shape, lane, rd, rn);
            }
            InstData::InsertLane { shape, lane, args } => {
                // Both lanes of an f64x2 from scalars: lane 0 is its
                // scalar's register (the insert replaces the other lane).
                if shape == VecShape::F64x2
                    && lane == 1
                    && let Some(d) = self.fusable(args[0], inst)
                    && let InstData::Splat { shape: VecShape::F64x2, arg } = *f.inst(d)
                    && self.value_type(arg) == Type::F64
                {
                    self.fuse(d);
                    let rn = self.value_reg(arg);
                    let rm = self.value_reg(args[1]);
                    self.emit(MInst::VAlu { op: sse::MOVLHPS, comm: false, rd, rn, rm });
                    return Ok(());
                }
                let rn = self.value_reg(args[0]);
                let rm = self.value_reg(args[1]);
                self.insert_lane(shape, lane, rd, rn, rm);
            }
            InstData::VUnary { op, shape, arg } => {
                let rn = self.value_reg(arg);
                self.vunary(op, shape, rd, rn)?;
            }
            InstData::VBinary { op, shape, args } => {
                // Shifts by a constant splat.
                if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                    && let Some(k) = self.splat_const(args[1], shape)
                {
                    let k = (k % shape.lane_bits() as u64) as u8;
                    if k == 0 {
                        self.consume(args[1]);
                        let rn = self.value_reg(args[0]);
                        self.emit(MInst::VMov { rd, rn });
                        return Ok(());
                    }
                    let grp = match shape {
                        VecShape::I16x8 => Some(sse::PSHIFTW),
                        VecShape::I32x4 => Some(sse::PSHIFTD),
                        VecShape::I64x2 if op != BinaryOp::Sshr => Some(sse::PSHIFTQ),
                        _ => None,
                    };
                    if let Some(grp) = grp {
                        let rn = self.value_reg(args[0]);
                        self.consume(args[1]);
                        let ext = match op {
                            BinaryOp::Ishl => 6,
                            BinaryOp::Ushr => 2,
                            _ => 4,
                        };
                        self.emit(MInst::VShiftImm { op: grp, ext, rd, rn, amt: k });
                        return Ok(());
                    }
                }
                // zip1(x, y) + zip2(x, y) = [x0 + x1, y0 + y1]: haddpd.
                if op == BinaryOp::Fadd
                    && shape == VecShape::F64x2
                    && let (Some(d1), Some(d2)) = (self.fusable(args[0], inst), self.fusable(args[1], inst))
                    && d1 != d2
                    && let (InstData::Shuffle { args: [x, y], idx: i1 }, InstData::Shuffle { args: [x2, y2], idx: i2 }) = (*f.inst(d1), *f.inst(d2))
                    && f.resolve(x) == f.resolve(x2)
                    && f.resolve(y) == f.resolve(y2)
                    && f.resolve(x) != f.resolve(y)
                    && i1.iter().enumerate().all(|(k, &i)| i as usize == if k < 8 { k } else { 8 + k })
                    && i2.iter().enumerate().all(|(k, &i)| i as usize == if k < 8 { 8 + k } else { 16 + k })
                {
                    self.fuse(d1);
                    self.fuse(d2);
                    let rn = self.value_reg(x);
                    let rm = self.value_reg(y);
                    self.consume(x2);
                    self.consume(y2);
                    self.emit(MInst::VAlu { op: sse::HADDPD, comm: false, rd, rn, rm });
                    return Ok(());
                }
                let rn = self.value_reg(args[0]);
                let rm = self.value_reg(args[1]);
                self.vbinary(op, shape, rd, rn, rm)?;
            }
            InstData::VIcmp { cc, shape, args } => {
                let rn = self.value_reg(args[0]);
                let rm = self.value_reg(args[1]);
                self.vicmp(cc, shape, rd, rn, rm);
            }
            InstData::VFcmp { cc, shape, args } => {
                let ra = self.value_reg(args[0]);
                let rb = self.value_reg(args[1]);
                let op = if shape == VecShape::F32x4 { sse::CMPPS } else { sse::CMPPD };
                let (rn, rm, imm) = match cc {
                    FloatCC::Eq => (ra, rb, 0),
                    FloatCC::Lt => (ra, rb, 1),
                    FloatCC::Le => (ra, rb, 2),
                    FloatCC::Uno => (ra, rb, 3),
                    FloatCC::Ne => (ra, rb, 4),
                    FloatCC::Ord => (ra, rb, 7),
                    FloatCC::Gt => (rb, ra, 1),
                    FloatCC::Ge => (rb, ra, 2),
                };
                self.emit(MInst::VAluImm { op, rd, rn, rm, imm });
            }
            InstData::VSelect { args } => {
                let m = self.value_reg(args[0]);
                let a = self.value_reg(args[1]);
                let b = self.value_reg(args[2]);
                self.vselect(rd, m, a, b);
            }
            InstData::Shuffle { args, idx } => {
                let same = f.resolve(args[0]) == f.resolve(args[1]);
                // PSHUFD selects any four intact dwords from a single input.
                let source = usize::from(idx[0] >= 16);
                if (same || idx.iter().all(|&i| usize::from(i >= 16) == source))
                    && (0..16).all(|i| idx[i & !3] % 4 == 0 && idx[i] == idx[i & !3] + (i & 3) as u8)
                {
                    self.consume(args[1 - source]);
                    let rn = self.value_reg(args[source]);
                    let imm = (0..4).fold(0, |k, i| k | ((idx[i * 4] / 4) & 3) << (2 * i));
                    if imm == 0xe4 {
                        self.emit(MInst::VMov { rd, rn });
                    } else {
                        self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm });
                    }
                    return Ok(());
                }
                let a = self.value_reg(args[0]);
                let b = self.value_reg(args[1]);
                // The low (or high) 64-bit lane of each input.
                if (0..16).all(|i| idx[i] == idx[i & 8] + (i as u8 & 7)) && idx[0] % 8 == 0 && idx[8] % 8 == 0 {
                    let (l0, l1) = (idx[0] / 8, idx[8] / 8);
                    if l0 & 1 == l1 & 1 {
                        let op = if l0 & 1 == 0 { sse::PUNPCKLQDQ } else { sse::PUNPCKHQDQ };
                        let (rn, rm) = if l0 < 2 { (a, b) } else { (b, a) };
                        self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
                        return Ok(());
                    }
                }
                let mut ma = [0x80u8; 16];
                let mut mb = [0x80u8; 16];
                for i in 0..16 {
                    if idx[i] < 16 || same {
                        ma[i] = idx[i] & 15;
                    } else {
                        mb[i] = idx[i] - 16;
                    }
                }
                let bits = |m: [u8; 16]| [u64::from_le_bytes(m[..8].try_into().unwrap()), u64::from_le_bytes(m[8..].try_into().unwrap())];
                let uses_a = ma.iter().any(|&x| x < 16);
                let uses_b = mb.iter().any(|&x| x < 16);
                let ta = if uses_a || !uses_b {
                    let c = self.new_vec();
                    self.emit(MInst::VConst { rd: c, bits: bits(ma) });
                    let t = if uses_b { self.new_vec() } else { rd };
                    self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: t, rn: a, rm: c });
                    Some(t)
                } else {
                    None
                };
                if uses_b {
                    let c = self.new_vec();
                    self.emit(MInst::VConst { rd: c, bits: bits(mb) });
                    match ta {
                        Some(ta) => {
                            let t = self.new_vec();
                            self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: t, rn: b, rm: c });
                            self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: ta, rm: t });
                        }
                        None => self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd, rn: b, rm: c }),
                    }
                }
            }
            InstData::VBitmask { shape, arg } => {
                let rn = self.value_reg(arg);
                match shape {
                    VecShape::I8x16 => self.emit(MInst::VMovmsk { op: sse::PMOVMSKB, rd, rn }),
                    VecShape::I32x4 | VecShape::F32x4 => self.emit(MInst::VMovmsk { op: sse::MOVMSKPS, rd, rn }),
                    VecShape::I64x2 | VecShape::F64x2 => self.emit(MInst::VMovmsk { op: sse::MOVMSKPD, rd, rn }),
                    VecShape::I16x8 => {
                        // The high byte of every lane to the low 8 bytes, the rest zero.
                        let c = self.vconst([0x0F0D_0B09_0705_0301, 0x8080_8080_8080_8080]);
                        let t = self.new_vec();
                        self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: t, rn, rm: c });
                        self.emit(MInst::VMovmsk { op: sse::PMOVMSKB, rd, rn: t });
                    }
                }
            }
            InstData::VReduce { op, shape, arg } => {
                // Fold the lanes in order with the scalar operation.
                let rn = self.value_reg(arg);
                let lt = shape.lane_type();
                let mut acc = self.new_vreg(class_of(lt));
                self.extract_lane(shape, 0, acc, rn);
                for lane in 1..shape.lanes() {
                    let x = self.new_vreg(class_of(lt));
                    self.extract_lane(shape, lane as u8, x, rn);
                    let r = if lane + 1 == shape.lanes() { rd } else { self.new_vreg(class_of(lt)) };
                    self.binary_rrr(op, lt, r, acc, x)?;
                    acc = r;
                }
            }
            _ => return unsupported("vector instruction"),
        }
        Ok(())
    }

    /// The byte sign mask of a comparison against zero is already in the input.
    pub(super) fn byte_mask_reg(&mut self, arg: Value, user: Inst) -> Reg {
        if let Some(i) = self.fusable(arg, user)
            && let InstData::VIcmp { cc, shape: VecShape::I8x16, args: [a, b] } = *self.f.inst(i)
        {
            let pair = match cc {
                IntCC::Slt => Some((a, b)),
                IntCC::Sgt => Some((b, a)),
                _ => None,
            };
            if let Some((v, z)) = pair && self.splat_const(z, VecShape::I8x16) == Some(0) {
                self.fuse(i);
                self.consume(z);
                return self.value_reg(v);
            }
        }
        self.value_reg(arg)
    }

    /// The constant every lane of `v` holds when read as `shape`, if it is
    /// a constant splat there. A `splat` of another shape is one only if
    /// its lanes repeat at the width of `shape` too (`splat.i32x4
    /// 0x80003` is not a splat of i16 lanes).
    fn splat_const(&self, v: Value, shape: VecShape) -> Option<u64> {
        let bits = match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Splat { shape: s, arg } => Self::lane_splat(s, self.iconst(arg)?),
            InstData::Vconst { bits } => bits,
            _ => return None,
        };
        let lb = shape.lane_bits();
        let mask = shape.lane_type().mask();
        let lane = |i: u32| (bits[(i * lb / 64) as usize] >> (i * lb % 64)) & mask;
        (1..shape.lanes()).all(|i| lane(i) == lane(0)).then(|| lane(0))
    }

    fn splat(&mut self, shape: VecShape, rd: Reg, rn: Reg) {
        match shape {
            VecShape::I8x16 => {
                let (t, z) = (self.new_vec(), self.new_vec());
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                self.emit(MInst::VConst { rd: z, bits: [0, 0] });
                self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd, rn: t, rm: z });
            }
            VecShape::I16x8 => {
                let (t, u) = (self.new_vec(), self.new_vec());
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                self.emit(MInst::VUnImm { op: sse::PSHUFLW, rd: u, rn: t, imm: 0 });
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: u, imm: 0 });
            }
            VecShape::I32x4 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::L, rd: t, rn });
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: t, imm: 0 });
            }
            VecShape::I64x2 => {
                let t = self.new_vec();
                self.emit(MInst::GprToXmm { sz: Sz::Q, rd: t, rn });
                self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn: t, imm: 0x44 });
            }
            VecShape::F32x4 => self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm: 0 }),
            VecShape::F64x2 => self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm: 0x44 }),
        }
    }

    /// `rd` (scalar of the lane type) = lane `lane` of the vector `rn`.
    fn extract_lane(&mut self, shape: VecShape, lane: u8, rd: Reg, rn: Reg) {
        match shape {
            VecShape::F32x4 => {
                if lane == 0 {
                    self.emit(MInst::FMov { rd, rn });
                } else {
                    self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm: lane });
                }
            }
            VecShape::F64x2 => {
                if lane == 0 {
                    self.emit(MInst::FMov { rd, rn });
                } else {
                    self.emit(MInst::VUnImm { op: sse::PSHUFD, rd, rn, imm: 0xEE });
                }
            }
            _ => self.emit(MInst::VExtr { size: size_of(shape), rd, rn, lane }),
        }
    }

    fn insert_lane(&mut self, shape: VecShape, lane: u8, rd: Reg, rn: Reg, rm: Reg) {
        match shape {
            VecShape::F32x4 => self.emit(MInst::VAluImm { op: sse::INSERTPS, rd, rn, rm, imm: lane << 4 }),
            VecShape::F64x2 => {
                let op = if lane == 0 { sse::MOVSD } else { sse::MOVLHPS };
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            }
            _ => self.emit(MInst::VInsr { size: size_of(shape), rd, rn, rm, lane }),
        }
    }

    /// rd = (m & a) | (!m & b)
    fn vselect(&mut self, rd: Reg, m: Reg, a: Reg, b: Reg) {
        let (t1, t2) = (self.new_vec(), self.new_vec());
        self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: t1, rn: a, rm: m });
        self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: t2, rn: m, rm: b });
        self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: t1, rm: t2 });
    }

    fn vconst(&mut self, bits: [u64; 2]) -> Reg {
        let c = self.new_vec();
        self.emit(MInst::VConst { rd: c, bits });
        c
    }

    fn vnot(&mut self, rd: Reg, rn: Reg) {
        let ones = self.vconst([u64::MAX, u64::MAX]);
        self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd, rn, rm: ones });
    }

    /// The same 64-bit pattern in both halves, built from a lane pattern.
    fn lane_splat(shape: VecShape, lane: u64) -> [u64; 2] {
        let lb = shape.lane_bits();
        let mut v = 0u64;
        let mut i = 0;
        while i < 64 {
            v |= (lane & shape.lane_type().mask()) << i;
            i += lb;
        }
        [v, v]
    }

    fn vicmp(&mut self, cc: IntCC, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) {
        let s = size_of(shape) as usize;
        let eq = [sse::PCMPEQB, sse::PCMPEQW, sse::PCMPEQD, sse::PCMPEQQ][s];
        let gt = [sse::PCMPGTB, sse::PCMPGTW, sse::PCMPGTD, sse::PCMPGTQ][s];
        let (mut a, mut b) = (rn, rm);
        if !matches!(cc, IntCC::Eq | IntCC::Ne) && !cc.is_signed() {
            // Unsigned: flip the sign bits, then compare signed.
            let sign = self.vconst(Self::lane_splat(shape, 1 << (shape.lane_bits() - 1)));
            let (x, y) = (self.new_vec(), self.new_vec());
            self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: x, rn: a, rm: sign });
            self.emit(MInst::VAlu { op: sse::PXOR, comm: true, rd: y, rn: b, rm: sign });
            (a, b) = (x, y);
        }
        // (operands, negate)
        let (x, y, op, neg) = match cc {
            IntCC::Eq => (a, b, eq, false),
            IntCC::Ne => (a, b, eq, true),
            IntCC::Sgt | IntCC::Ugt => (a, b, gt, false),
            IntCC::Slt | IntCC::Ult => (b, a, gt, false),
            IntCC::Sle | IntCC::Ule => (a, b, gt, true),
            IntCC::Sge | IntCC::Uge => (b, a, gt, true),
        };
        if neg {
            let t = self.new_vec();
            self.emit(MInst::VAlu { op, comm: op == eq, rd: t, rn: x, rm: y });
            self.vnot(rd, t);
        } else {
            self.emit(MInst::VAlu { op, comm: op == eq, rd, rn: x, rm: y });
        }
    }

    fn vunary(&mut self, op: UnaryOp, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        let s = size_of(shape) as usize;
        let f32s = shape == VecShape::F32x4;
        match op {
            UnaryOp::Ineg if !shape.is_float() => {
                let z = self.vconst([0, 0]);
                let sub = [sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][s];
                self.emit(MInst::VAlu { op: sub, comm: false, rd, rn: z, rm: rn });
            }
            UnaryOp::Bnot => self.vnot(rd, rn),
            UnaryOp::Fneg | UnaryOp::Fabs => {
                let sign = 1u64 << (shape.lane_bits() - 1);
                let (mask, o) = if op == UnaryOp::Fneg { (sign, sse::XORPS) } else { (!sign, sse::ANDPS) };
                let c = self.vconst(Self::lane_splat(shape, mask));
                self.emit(MInst::VAlu { op: o, comm: true, rd, rn, rm: c });
            }
            UnaryOp::Sqrt => self.emit(MInst::VUn { op: if f32s { sse::SQRTPS } else { sse::SQRTPD }, rd, rn }),
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                let imm = match op {
                    UnaryOp::Floor => 9,
                    UnaryOp::Ceil => 10,
                    UnaryOp::FTrunc => 11,
                    _ => 8,
                };
                self.emit(MInst::VUnImm { op: if f32s { sse::ROUNDPS } else { sse::ROUNDPD }, rd, rn, imm });
            }
            UnaryOp::SToF if f32s => self.emit(MInst::VUn { op: sse::CVTDQ2PS, rd, rn }),
            UnaryOp::SToF | UnaryOp::UToF => {
                let from = shape.as_int();
                self.lanewise(shape, from, rd, rn, None, &mut |me, r, x, _| me.unary_rr(op, from.lane_type(), shape.lane_type(), r, x))?;
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                let from = shape.as_float().unwrap();
                self.lanewise(shape, from, rd, rn, None, &mut |me, r, x, _| me.unary_rr(op, from.lane_type(), shape.lane_type(), r, x))?;
            }
            _ => {
                let lt = shape.lane_type();
                self.lanewise(shape, shape, rd, rn, None, &mut |me, r, x, _| me.unary_rr(op, lt, lt, r, x))?;
            }
        }
        Ok(())
    }

    fn vbinary(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        let s = size_of(shape) as usize;
        let f32s = shape == VecShape::F32x4;
        let native = match op {
            BinaryOp::Iadd => Some(([sse::PADDB, sse::PADDW, sse::PADDD, sse::PADDQ][s], true)),
            BinaryOp::Isub => Some(([sse::PSUBB, sse::PSUBW, sse::PSUBD, sse::PSUBQ][s], false)),
            BinaryOp::Imul => match shape {
                VecShape::I16x8 => Some((sse::PMULLW, true)),
                VecShape::I32x4 => Some((sse::PMULLD, true)),
                _ => None,
            },
            BinaryOp::Band => Some((sse::PAND, true)),
            BinaryOp::Bor => Some((sse::POR, true)),
            BinaryOp::Bxor => Some((sse::PXOR, true)),
            BinaryOp::Smin if s < 3 => Some(([sse::PMINSB, sse::PMINSW, sse::PMINSD][s], true)),
            BinaryOp::Smax if s < 3 => Some(([sse::PMAXSB, sse::PMAXSW, sse::PMAXSD][s], true)),
            BinaryOp::Umin if s < 3 => Some(([sse::PMINUB, sse::PMINUW, sse::PMINUD][s], true)),
            BinaryOp::Umax if s < 3 => Some(([sse::PMAXUB, sse::PMAXUW, sse::PMAXUD][s], true)),
            // Float add and multiply do not commute: of two NaN lanes the
            // result is the first operand's.
            BinaryOp::Fadd => Some((if f32s { sse::ADDPS } else { sse::ADDPD }, false)),
            BinaryOp::Fsub => Some((if f32s { sse::SUBPS } else { sse::SUBPD }, false)),
            BinaryOp::Fmul => Some((if f32s { sse::MULPS } else { sse::MULPD }, false)),
            BinaryOp::Fdiv => Some((if f32s { sse::DIVPS } else { sse::DIVPD }, false)),
            _ => None,
        };
        if let Some((o, comm)) = native {
            self.emit(MInst::VAlu { op: o, comm, rd, rn, rm });
            return Ok(());
        }
        match op {
            BinaryOp::Fmin | BinaryOp::Fmax => {
                // Rust min/max per lane: t1 = op(a, b), t2 = op(b, a) differ
                // only for NaNs and zeros of opposite signs.
                //   neither NaN: min = t1 | t2, max = t1 & t2
                //   a NaN: t1 (= b);  b NaN: t2 (= a)
                let (o, cmp) = match (op == BinaryOp::Fmin, f32s) {
                    (true, true) => (sse::MINPS, sse::CMPPS),
                    (true, false) => (sse::MINPD, sse::CMPPD),
                    (false, true) => (sse::MAXPS, sse::CMPPS),
                    (false, false) => (sse::MAXPD, sse::CMPPD),
                };
                let (t1, t2, ma, mb, u, v) =
                    (self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec(), self.new_vec());
                self.emit(MInst::VAlu { op: o, comm: false, rd: t1, rn, rm });
                self.emit(MInst::VAlu { op: o, comm: false, rd: t2, rn: rm, rm: rn });
                self.emit(MInst::VAluImm { op: cmp, rd: ma, rn, rm: rn, imm: 3 });
                self.emit(MInst::VAluImm { op: cmp, rd: mb, rn: rm, rm, imm: 3 });
                if op == BinaryOp::Fmin {
                    // u = t1 | (!ma & t2)
                    self.emit(MInst::VAlu { op: sse::PANDN, comm: false, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd: u, rn: t1, rm: v });
                } else {
                    // u = t1 & (ma | t2)
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd: v, rn: ma, rm: t2 });
                    self.emit(MInst::VAlu { op: sse::PAND, comm: true, rd: u, rn: t1, rm: v });
                }
                // r = mb ? t2 : u, and rd = r - 0: r, but for the lanes
                // where both are NaN, which get the first one (t2) quieted
                // as the reference has it.
                let (r, zero) = (self.new_vec(), self.vconst([0, 0]));
                self.vselect(r, mb, t2, u);
                self.emit(MInst::VAlu { op: if f32s { sse::SUBPS } else { sse::SUBPD }, comm: false, rd, rn: r, rm: zero });
            }
            BinaryOp::Fcopysign => {
                let sign = self.vconst(Self::lane_splat(shape, 1 << (shape.lane_bits() - 1)));
                self.vselect(rd, sign, rm, rn);
            }
            _ => {
                let lt = shape.lane_type();
                self.lanewise(shape, shape, rd, rn, Some(rm), &mut |me, r, x, y| me.binary_rrr(op, lt, r, x, y.unwrap()))?;
            }
        }
        Ok(())
    }

    /// Lane-by-lane fallback through scratch stack slots: for every lane,
    /// `body(self, result, a_lane, b_lane)` computes the result lane (of
    /// `to`'s lane type) from the operand lanes (of `from`'s lane type).
    #[allow(clippy::too_many_arguments)]
    fn lanewise(
        &mut self,
        to: VecShape,
        from: VecShape,
        rd: Reg,
        a: Reg,
        b: Option<Reg>,
        body: &mut LaneOp<'a, '_>,
    ) -> R<()> {
        let sa = self.scratch_slot(16, 16);
        let sb = self.scratch_slot(16, 16);
        let sr = self.scratch_slot(16, 16);
        self.emit(MInst::Store { op: StoreOp::V128, rs: a, mem: AMode::Slot { slot: sa, off: 0 } });
        if let Some(b) = b {
            self.emit(MInst::Store { op: StoreOp::V128, rs: b, mem: AMode::Slot { slot: sb, off: 0 } });
        }
        let (ft, tt) = (from.lane_type(), to.lane_type());
        for lane in 0..to.lanes() {
            let off = (lane * ft.bytes()) as i32;
            let x = self.new_vreg(class_of(ft));
            self.emit(MInst::Load { op: load_op(ft), rd: x, mem: AMode::Slot { slot: sa, off } });
            let y = b.map(|_| {
                let y = self.new_vreg(class_of(ft));
                self.emit(MInst::Load { op: load_op(ft), rd: y, mem: AMode::Slot { slot: sb, off } });
                y
            });
            let r = self.new_vreg(class_of(tt));
            body(self, r, x, y)?;
            self.emit(MInst::Store { op: store_op(tt), rs: r, mem: AMode::Slot { slot: sr, off: (lane * tt.bytes()) as i32 } });
        }
        self.emit(MInst::Load { op: LoadOp::V128, rd, mem: AMode::Slot { slot: sr, off: 0 } });
        Ok(())
    }
}
