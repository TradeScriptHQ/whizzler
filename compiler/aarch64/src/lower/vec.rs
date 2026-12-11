//! NEON lowering of the 128-bit vector instructions (`v128` values in q
//! registers, lane views per instruction via `VecShape`).
//!
//! Destructive two-address forms (`ins`, `bsl/bit/bif`) are single machine
//! instructions with an ordinary late def: emission picks the form that
//! needs no copy for the registers the allocator chose (the allocator is
//! hinted to reuse the operand that usually dies, `INST_REUSE_HINT`).
//! Constants created by the lowering itself (masks, `tbl` indices) are
//! hoisted to the outermost loop preheader like IR constants.

use super::*;

/// log2 of the lane size in bytes.
pub(super) fn lane_size_log2(shape: VecShape) -> u8 {
    match shape.lane_bits() {
        8 => 0,
        16 => 1,
        32 => 2,
        _ => 3,
    }
}

fn splat_bits(lane_bits: u32, x: u64) -> u128 {
    let m = u128::MAX >> (128 - lane_bits);
    let e = x as u128 & m;
    (0..128 / lane_bits).fold(0u128, |a, i| a | e << (i * lane_bits))
}

fn halves(bits: u128) -> [u64; 2] {
    [bits as u64, (bits >> 64) as u64]
}

fn lane_of(bits: u128, lane_bits: u32, i: u32) -> u64 {
    ((bits >> (i * lane_bits)) & (u128::MAX >> (128 - lane_bits))) as u64
}

fn swap_float_cc(cc: FloatCC) -> FloatCC {
    match cc {
        FloatCC::Lt => FloatCC::Gt,
        FloatCC::Gt => FloatCC::Lt,
        FloatCC::Le => FloatCC::Ge,
        FloatCC::Ge => FloatCC::Le,
        c => c,
    }
}

impl<'a> Lower<'a> {
    /// Bits of a scalar constant (`iconst`, `fconst`).
    fn scalar_const_bits(&self, v: Value) -> Option<u64> {
        if let Some(c) = self.iconst(v) {
            return Some(c);
        }
        match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Fconst { ty, bits } => Some(if ty == Type::F32 { bits & 0xffff_ffff } else { bits }),
            _ => None,
        }
    }

    /// The 128 bits of `v` if it is a `vconst` or a `splat` of a constant.
    pub(super) fn vconst_bits(&self, v: Value) -> Option<u128> {
        match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Vconst { bits } => Some(bits[0] as u128 | (bits[1] as u128) << 64),
            InstData::Splat { shape, arg } => Some(splat_bits(shape.lane_bits(), self.scalar_const_bits(arg)?)),
            _ => None,
        }
    }

    /// True if `v` can never be a signaling NaN (in any lane, for vectors
    /// viewed as `shape`): results of float arithmetic are quiet.
    pub(super) fn never_snan(&self, v: Value, shape: Option<VecShape>) -> bool {
        let is_snan = |bits: u64, ty: Type| {
            if ty == Type::F16 {
                bits & 0x7c00 == 0x7c00 && bits & 0x3ff != 0 && bits & 0x200 == 0
            } else if ty == Type::F32 {
                let b = bits as u32;
                b & 0x7f80_0000 == 0x7f80_0000 && b & 0x007f_ffff != 0 && b & 0x0040_0000 == 0
            } else {
                bits & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000
                    && bits & 0x000f_ffff_ffff_ffff != 0
                    && bits & 0x0008_0000_0000_0000 == 0
            }
        };
        use BinaryOp as B;
        use UnaryOp as U;
        match *self.f.value_inst_data(self.f.resolve(v)).unwrap_or(&InstData::Trap { code: TrapCode(0) }) {
            InstData::Binary { op: B::Fadd | B::Fsub | B::Fmul | B::Fdiv | B::Fmin | B::Fmax, .. }
            | InstData::VBinary { op: B::Fadd | B::Fsub | B::Fmul | B::Fdiv | B::Fmin | B::Fmax, .. }
            | InstData::VReduce { op: B::Fadd | B::Fmin | B::Fmax, .. } => true,
            InstData::Unary {
                op: U::Sqrt | U::Floor | U::Ceil | U::FTrunc | U::Nearest | U::Round | U::SToF | U::UToF | U::FPromote | U::FDemote,
                ..
            }
            | InstData::VUnary {
                op: U::Sqrt | U::Floor | U::Ceil | U::FTrunc | U::Nearest | U::Round | U::SToF | U::UToF,
                ..
            } => true,
            InstData::Fconst { ty, bits } => !is_snan(bits, ty),
            InstData::Splat { shape: s, arg } => shape == Some(s) && self.never_snan(arg, None),
            InstData::Vconst { bits } => match shape {
                Some(s) if s.is_float() => {
                    let b = bits[0] as u128 | (bits[1] as u128) << 64;
                    let lb = s.lane_bits();
                    (0..s.lanes()).all(|i| !is_snan(lane_of(b, lb, i), s.lane_type()))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// `v` with signaling NaN lanes quieted (`fminnm v, v, v`), unless it
    /// cannot hold one: Rust's (and the IR's) min/max ignore NaNs of both
    /// kinds, while `fminnm` returns NaN for a signaling operand.
    fn quiet_vec(&mut self, v: Value, shape: VecShape) -> Reg {
        let r = self.value_reg(v);
        if self.never_snan(v, Some(shape)) {
            return r;
        }
        let t = self.new_vreg(RegClass::Vector);
        self.emit(MInst::VecRRR { op: VecOp3::Fminnm, size: lane_size_log2(shape), rd: t, rn: r, rm: r });
        t
    }

    /// True if `d` (a `splat`) has a constant operand (hoisted like constants).
    pub(super) fn is_const_splat(f: &Function, d: &InstData) -> bool {
        match *d {
            InstData::Splat { arg, .. } => {
                matches!(f.value_inst_data(f.resolve(arg)), Some(InstData::Iconst { .. } | InstData::Fconst { .. }))
            }
            _ => false,
        }
    }

    /// A register holding the constant `bits`. Inside a loop it is
    /// materialized once in the outermost loop's preheader (shared by every
    /// use of the same constant there).
    fn vec_const_reg(&mut self, bits: u128) -> Reg {
        let pre = self.c.block_hoist.get(self.cur_block as usize).copied().unwrap_or(NONE);
        if pre != NONE {
            if let Some(&(_, _, r)) = self.c.late_consts.iter().find(|&&(p, b, _)| p == pre && b == bits) {
                return r;
            }
            let r = self.new_vreg(RegClass::Vector);
            self.c.late_consts.push((pre, bits, r));
            return r;
        }
        let r = self.new_vreg(RegClass::Vector);
        self.emit(MInst::VecLoadConst { rd: r, bits: halves(bits) });
        r
    }

    /// A GPR holding `addr + offset` (for `ld1r`, which has no offset form).
    fn addr_reg(&mut self, addr: Value, offset: i64, size: u32, user: Inst) -> Reg {
        let mem = self.amode(addr, offset, size, user);
        let rd = self.new_int();
        match mem {
            AMode::RegOff { rn, off: 0 } => return rn,
            AMode::RegOff { rn, off } => {
                let (op, mag) = if off >= 0 { (AluOp::Add, off as u64) } else { (AluOp::Sub, off.unsigned_abs()) };
                if let Some((imm, lsl12)) = imm12(mag) {
                    self.emit(MInst::AluRRImm12 { op, sz: Size::X, rd, rn, imm, lsl12 });
                } else {
                    let c = self.load_const(Size::X, off as u64);
                    self.emit(MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd, rn, rm: c });
                }
            }
            AMode::RegReg { rn, rm, scaled } => {
                let amt = if scaled { size.trailing_zeros() as u8 } else { 0 };
                self.emit(MInst::AluRRRShift { op: AluOp::Add, sz: Size::X, rd, rn, rm, shift: ShiftOp::Lsl, amt });
            }
            AMode::RegExt { rn, rm, signed, scaled } => {
                let amt = if scaled { size.trailing_zeros() as u8 } else { 0 };
                let ext = if signed { ExtOp::Sxtw } else { ExtOp::Uxtw };
                self.emit(MInst::AluRRRExt { op: AluOp::Add, sz: Size::X, rd, rn, rm, ext, amt });
            }
            AMode::Slot { slot, off } => self.emit(MInst::StackAddr { rd, slot, off }),
            AMode::Symbol { data, off } => {
                self.emit(MInst::SymbolAddr { rd, target: whizzler_codegen::RelocTarget::Data(data), offset: off, got: false });
            }
            AMode::OutArg { .. } | AMode::InArg { .. } => unreachable!("amode of an IR address"),
        }
        rd
    }

    pub(super) fn lower_vector(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        let res = f.first_result(inst);
        match *f.inst(inst) {
            InstData::Vconst { bits } => {
                let rd = self.value_vreg(res);
                self.emit(MInst::VecLoadConst { rd, bits });
            }
            InstData::Splat { shape, arg } => self.lower_splat(inst, shape, arg, res),
            InstData::ExtractLane { shape, lane, arg } => self.lower_extract(inst, shape, lane, arg, res),
            InstData::InsertLane { shape, lane, args } => self.lower_insert(inst, shape, lane, args[0], args[1], res),
            InstData::VUnary { op, shape, arg } => self.lower_vunary(op, shape, arg, res)?,
            InstData::VBinary { op, shape, args } => self.lower_vbinary(inst, op, shape, args[0], args[1], res)?,
            InstData::VIcmp { cc, shape, args } => {
                let rd = self.value_vreg(res);
                self.vicmp_into(cc, shape, args[0], args[1], rd);
            }
            InstData::VFcmp { cc, shape, args } => {
                let rd = self.value_vreg(res);
                self.vfcmp_into(cc, shape, args[0], args[1], rd);
            }
            InstData::VSelect { args } => self.lower_vselect(inst, args, res),
            InstData::Shuffle { args, idx } => self.lower_shuffle(args[0], args[1], idx, res),
            InstData::VReduce { op, shape, arg } => self.lower_vreduce(op, shape, arg, res)?,
            InstData::VBitmask { shape, arg } => self.lower_vbitmask(shape, arg, res),
            _ => unreachable!(),
        }
        Ok(())
    }

    // ------------------------------------------------------- lanes

    fn lower_splat(&mut self, inst: Inst, shape: VecShape, arg: Value, res: Value) {
        let rd = self.value_vreg(res);
        let size = lane_size_log2(shape);
        if shape == VecShape::F64x2 && !self.c.high_vector[res.index()] {
            let rn = self.value_reg(arg);
            self.emit(MInst::VecLane0 { rd, rn });
            return;
        }
        if let Some(c) = self.scalar_const_bits(arg) {
            self.consume(arg);
            self.emit(MInst::VecLoadConst { rd, bits: halves(splat_bits(shape.lane_bits(), c)) });
            return;
        }
        // Splat of a lane of another vector: dup from that lane.
        if let Some(d) = self.fusable(arg, inst)
            && let InstData::ExtractLane { shape: s2, lane, arg: w } = *self.f.inst(d)
            && s2.lane_bits() == shape.lane_bits()
        {
            self.fuse(d);
            let rn = self.value_reg(w);
            self.emit(MInst::VecDupElem { size, rd, rn, lane, scalar: false });
            return;
        }
        // Splat of a single-use load: ld1r.
        if let Some(d) = self.fusable(arg, inst)
            && let InstData::Load { ty, addr, offset, .. } = *self.f.inst(d)
            && ty == shape.lane_type()
        {
            self.fuse(d);
            let rn = self.addr_reg(addr, offset as i64, ty.bytes(), d);
            self.emit(MInst::VecLd1r { size, rd, rn });
            return;
        }
        let rn = self.value_reg(arg);
        if shape.is_float() {
            self.emit(MInst::VecDupElem { size, rd, rn, lane: 0, scalar: false });
        } else {
            self.emit(MInst::VecDupGpr { size, rd, rn });
        }
    }

    /// Sign bits of the lanes: each 64-bit half keeps its sign bits, and one
    /// multiply gathers them in the top bits of the product (no two partial
    /// products meet, so nothing carries).
    fn lower_vbitmask(&mut self, shape: VecShape, arg: Value, res: Value) {
        let rd = self.value_vreg(res);
        let rn = self.value_reg(arg);
        let w = shape.lane_bits();
        let k = 64 / w;
        let (lo, hi) = (self.new_int(), self.new_int());
        self.emit(MInst::MovFromFpu { sz: FSize::D, rd: lo, rn });
        self.emit(MInst::VecUmov { size: 3, rd: hi, rn, lane: 1 });
        let mut half = [lo, hi];
        if k > 1 {
            let mut signs = 0u64;
            let mut mul = 0u64;
            for j in 0..k {
                signs |= 1 << (j * w + w - 1);
                mul |= 1 << (64 - k - (w - 1) * (j + 1));
            }
            let (signs, mul) = (self.load_const(Size::X, signs), self.load_const(Size::X, mul));
            for h in &mut half {
                let (a, p) = (self.new_int(), self.new_int());
                self.emit(MInst::AluRRR { op: AluOp::And, sz: Size::X, rd: a, rn: *h, rm: signs });
                self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: p, rn: a, rm: mul, ra: zero_reg() });
                *h = p;
            }
        }
        // lsr #(64 - k)
        let s = (64 - k) as u8;
        let (l, h) = (self.new_int(), self.new_int());
        self.emit(MInst::Bfm { signed: false, sz: Size::X, rd: l, rn: half[0], immr: s, imms: 63 });
        self.emit(MInst::Bfm { signed: false, sz: Size::X, rd: h, rn: half[1], immr: s, imms: 63 });
        self.emit(MInst::AluRRRShift { op: AluOp::Orr, sz: Size::W, rd, rn: l, rm: h, shift: ShiftOp::Lsl, amt: k as u8 });
    }

    fn lower_extract(&mut self, inst: Inst, shape: VecShape, lane: u8, arg: Value, res: Value) {
        let rd = self.value_vreg(res);
        let size = lane_size_log2(shape);
        let lty = shape.lane_type();
        // Lane of a single-use vector load: a scalar load.
        if let Some(d) = self.fusable(arg, inst)
            && let InstData::Load { ty: Type::V128, addr, offset, .. } = *self.f.inst(d)
        {
            self.fuse(d);
            let off = offset as i64 + lane as i64 * lty.bytes() as i64;
            let mem = self.amode(addr, off, lty.bytes(), d);
            self.emit(MInst::Load { op: load_op(lty), rd, mem });
            return;
        }
        // Low 64 bits of narrowing shift: extract_lane(I64x2|F64x2, 0, narrow_shuffle(shr(x, k)))
        // -> shrn.{8b,4h,2s} rd, x, #k (plus fmov for I64x2).
        if lane == 0
            && matches!(shape, VecShape::I64x2 | VecShape::F64x2)
            && let Some(d_shuf) = self.fusable(arg, inst)
            && let InstData::Shuffle { args: [sx, sy], idx } = *self.f.inst(d_shuf)
        {
            let narrow_size: Option<u8> = if idx[..8] == [0, 2, 4, 6, 8, 10, 12, 14] {
                Some(0) // 16->8 (shrn.8b)
            } else if idx[..8] == [0, 1, 4, 5, 8, 9, 12, 13] {
                Some(1) // 32->16 (shrn.4h)
            } else if idx[..8] == [0, 1, 2, 3, 8, 9, 10, 11] {
                Some(2) // 64->32 (shrn.2s)
            } else {
                None
            };
            if let Some(nsz) = narrow_size {
                let sx_r = self.f.resolve(sx);
                let sy_r = self.f.resolve(sy);
                let expected_uses = if sx_r == sy_r { 2 } else { 1 };
                if let Some(d_shift) = self.f.value_inst(sx_r)
                    && self.c.inst_block[d_shift.index()] == self.cur_block
                    && !self.c.fused[d_shift.index()]
                    && self.c.uses[sx_r.index()] == expected_uses
                    && let InstData::VBinary {
                        op: BinaryOp::Ushr | BinaryOp::Sshr,
                        shape: ssh,
                        args: [src, sh_val],
                    } = *self.f.inst(d_shift)
                    && ssh.lane_bits() == (16u32 << nsz)
                    && let Some(bits) = self.vconst_bits(sh_val)
                {
                    let lb = ssh.lane_bits();
                    let lane_mask = (1u128 << lb) - 1;
                    let lane0 = bits & lane_mask;
                    let is_splat = (0..(128 / lb)).all(|k| ((bits >> (k * lb)) & lane_mask) == lane0);
                    let amt = (lane0 % lb as u128) as u8;
                    let narrow_bits = 8u8 << nsz;
                    if is_splat && amt >= 1 && amt <= narrow_bits {
                        self.fuse(d_shuf);
                        self.fuse(d_shift);
                        self.consume(sh_val);
                        let rn = self.value_reg(src);
                        if shape == VecShape::F64x2 {
                            self.emit(MInst::VecShiftImm { op: VecShiftOp::Shrn, size: nsz, rd, rn, amt });
                        } else {
                            let tmp = self.new_vreg(RegClass::Float);
                            self.emit(MInst::VecShiftImm { op: VecShiftOp::Shrn, size: nsz, rd: tmp, rn, amt });
                            self.emit(MInst::MovFromFpu { sz: FSize::D, rd, rn: tmp });
                        }
                        return;
                    }
                }
            }
        }
        let rn = self.value_reg(arg);
        if shape.is_float() {
            if lane == 0 {
                self.emit(MInst::VecLane0 { rd, rn });
            } else {
                self.emit(MInst::VecDupElem { size, rd, rn, lane, scalar: true });
            }
        } else if lane == 0 && size >= 2 {
            let sz = if size == 3 { FSize::D } else { FSize::S };
            self.emit(MInst::MovFromFpu { sz, rd, rn });
        } else {
            self.emit(MInst::VecUmov { size, rd, rn, lane });
        }
    }

    fn lower_insert(&mut self, inst: Inst, shape: VecShape, lane: u8, v: Value, x: Value, res: Value) {
        let rd = self.value_vreg(res);
        let size = lane_size_log2(shape);
        // The lane comes from another vector's lane of the same width.
        if let Some(d) = self.fusable(x, inst)
            && let InstData::ExtractLane { shape: s2, lane: l2, arg: w } = *self.f.inst(d)
            && s2.lane_bits() == shape.lane_bits()
        {
            self.fuse(d);
            let rn = self.value_reg(v);
            let rm = self.value_reg(w);
            self.emit(MInst::VecInsElem { size, rd, rn, rm, dst: lane, src: l2 });
            return;
        }
        // Both lanes of an f64x2 from scalars: lane 0 is its scalar's
        // register (no dup; the insert replaces the other lane).
        if shape == VecShape::F64x2
            && lane == 1
            && let Some(d) = self.fusable(v, inst)
            && let InstData::Splat { shape: VecShape::F64x2, arg } = *self.f.inst(d)
            && self.scalar_const_bits(arg).is_none()
            && self.value_type(arg) == Type::F64
        {
            self.fuse(d);
            let rn = self.value_reg(arg);
            let rm = self.value_reg(x);
            self.emit(MInst::VecInsElem { size, rd, rn, rm, dst: 1, src: 0 });
            return;
        }
        let rn = self.value_reg(v);
        if shape.is_float() {
            let rm = self.value_reg(x);
            self.emit(MInst::VecInsElem { size, rd, rn, rm, dst: lane, src: 0 });
        } else {
            let rm = if self.iconst(x) == Some(0) {
                self.consume(x);
                zero_reg()
            } else {
                self.value_reg(x)
            };
            self.emit(MInst::VecInsGpr { size, rd, rn, rm, lane });
        }
    }

    // ------------------------------------------------------- lane-wise

    fn lower_vunary(&mut self, op: UnaryOp, shape: VecShape, arg: Value, res: Value) -> R<()> {
        use UnaryOp::*;
        let vop = match op {
            Ineg => VecOp2::Neg,
            Bnot => VecOp2::Not,
            Popcnt => VecOp2::Cnt,
            Fneg => VecOp2::Fneg,
            Fabs => VecOp2::Fabs,
            Sqrt => VecOp2::Fsqrt,
            Floor => VecOp2::Frintm,
            Ceil => VecOp2::Frintp,
            FTrunc => VecOp2::Frintz,
            Nearest => VecOp2::Frintn,
            Round => VecOp2::Frinta,
            SToF => VecOp2::Scvtf,
            UToF => VecOp2::Ucvtf,
            FToSSat => VecOp2::Fcvtzs,
            FToUSat => VecOp2::Fcvtzu,
            _ => return unsupported(format!("v{}.{shape}", op.name())),
        };
        let rd = self.value_vreg(res);
        let rn = self.value_reg(arg);
        self.emit(MInst::VecRR { op: vop, size: lane_size_log2(shape), rd, rn });
        Ok(())
    }

    /// `v` is a single-use `vbnot` foldable into `user`: its operand.
    fn fusable_not(&self, v: Value, user: Inst) -> Option<(Inst, Value)> {
        let d = self.fusable(v, user)?;
        match *self.f.inst(d) {
            InstData::VUnary { op: UnaryOp::Bnot, arg, .. } => Some((d, arg)),
            _ => None,
        }
    }

    fn lower_vbinary(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, a: Value, b: Value, res: Value) -> R<()> {
        use BinaryOp::*;
        let size = lane_size_log2(shape);
        let rd = self.value_vreg(res);
        // acc +/- x * y: mla / mls.
        if matches!(op, Iadd | Isub) && size < 3 {
            let cands: &[(Value, Value)] = if op == Iadd { &[(a, b), (b, a)] } else { &[(a, b)] };
            for &(acc, p) in cands {
                if let Some(d) = self.fusable(p, inst)
                    && let InstData::VBinary { op: Imul, shape: ms, args: [x, y] } = *self.f.inst(d)
                    && ms.lane_bits() == shape.lane_bits()
                {
                    self.fuse(d);
                    let racc = self.value_reg(acc);
                    let rn = self.value_reg(x);
                    let rm = if self.f.resolve(x) == self.f.resolve(y) {
                        self.consume(y);
                        rn
                    } else {
                        self.value_reg(y)
                    };
                    self.emit(MInst::VecMla { sub: op == Isub, size, rd, acc: racc, rn, rm });
                    return Ok(());
                }
            }
        }
        // zip1(x, y) + zip2(x, y) = [x0 + x1, y0 + y1]: pairwise add.
        if op == Fadd && shape == VecShape::F64x2
            && let (Some(d1), Some(d2)) = (self.fusable(a, inst), self.fusable(b, inst))
            && d1 != d2
            && let (InstData::Shuffle { args: [x, y], idx: i1 }, InstData::Shuffle { args: [x2, y2], idx: i2 }) = (*self.f.inst(d1), *self.f.inst(d2))
            && self.f.resolve(x) == self.f.resolve(x2)
            && self.f.resolve(y) == self.f.resolve(y2)
            && self.f.resolve(x) != self.f.resolve(y)
            && i1.iter().enumerate().all(|(k, &i)| i as usize == if k < 8 { k } else { 8 + k })
            && i2.iter().enumerate().all(|(k, &i)| i as usize == if k < 8 { 8 + k } else { 16 + k })
        {
            self.fuse(d1);
            self.fuse(d2);
            let rn = self.value_reg(x);
            let rm = self.value_reg(y);
            self.consume(x2);
            self.consume(y2);
            self.emit(MInst::VecRRR { op: VecOp3::Faddp, size, rd, rn, rm });
            return Ok(());
        }
        // x * splat(s): fmul by element (one uop, no dup). Only a splat of
        // an f64: the lanes of any other splat (`splat.i32x4`, whose scalar
        // lives in a general register) are not the multiplier.
        if op == Fmul && shape == VecShape::F64x2 {
            for (x, s) in [(a, b), (b, a)] {
                let Some(d) = self.fusable(s, inst) else { continue };
                let InstData::Splat { shape: VecShape::F64x2, arg } = *self.f.inst(d) else { continue };
                if self.scalar_const_bits(arg).is_some() {
                    continue;
                }
                self.fuse(d);
                let (rm, lane) = match self.fusable(arg, d).map(|e| *self.f.inst(e)) {
                    Some(InstData::ExtractLane { shape: VecShape::F64x2, lane, arg: w }) => {
                        self.fuse(self.f.value_inst(self.f.resolve(arg)).unwrap());
                        (self.value_reg(w), lane)
                    }
                    _ => (self.value_reg(arg), 0),
                };
                let rn = self.value_reg(x);
                self.emit(MInst::VecFmulElem { rd, rn, rm, lane, scalar: false });
                return Ok(());
            }
        }
        let op3 = match op {
            Iadd => VecOp3::Add,
            Isub => VecOp3::Sub,
            Imul if size < 3 => VecOp3::Mul,
            Band | Bor => {
                // and/orr with an inverted operand: bic/orn.
                let (inv, fold) = if op == Band { (VecOp3::Bic, VecOp3::And) } else { (VecOp3::Orn, VecOp3::Orr) };
                for (x, y) in [(a, b), (b, a)] {
                    if let Some((d, z)) = self.fusable_not(y, inst) {
                        self.fuse(d);
                        let rn = self.value_reg(x);
                        let rm = self.value_reg(z);
                        self.emit(MInst::VecRRR { op: inv, size: 0, rd, rn, rm });
                        return Ok(());
                    }
                }
                fold
            }
            Bxor => VecOp3::Eor,
            Sqdmulh => VecOp3::Sqdmulh,
            Sqrdmulh => VecOp3::Sqrdmulh,
            Swizzle => VecOp3::Tbl,
            Smin if size < 3 => VecOp3::Smin,
            Smax if size < 3 => VecOp3::Smax,
            Umin if size < 3 => VecOp3::Umin,
            Umax if size < 3 => VecOp3::Umax,
            Fadd => VecOp3::Fadd,
            Fsub => VecOp3::Fsub,
            Fmul => VecOp3::Fmul,
            Fdiv => VecOp3::Fdiv,
            Fmin | Fmax => {
                let vop = if op == Fmin { VecOp3::Fminnm } else { VecOp3::Fmaxnm };
                if self.f.resolve(a) == self.f.resolve(b) {
                    // min(x, x): fminnm already returns a (quiet) NaN for NaN.
                    let rn = self.value_reg(a);
                    self.consume(b);
                    self.emit(MInst::VecRRR { op: vop, size, rd, rn, rm: rn });
                } else {
                    let rn = self.quiet_vec(a, shape);
                    let rm = self.quiet_vec(b, shape);
                    self.emit(MInst::VecRRR { op: vop, size, rd, rn, rm });
                }
                return Ok(());
            }
            Ishl | Ushr | Sshr => {
                self.lower_vshift(op, shape, a, b, rd);
                return Ok(());
            }
            Smin | Smax | Umin | Umax => {
                // 64-bit lanes: compare + bitwise select.
                let ra = self.value_reg(a);
                let rb = self.value_reg(b);
                let m = self.new_vreg(RegClass::Vector);
                let (cop, x, y) = match op {
                    Smin => (VecOp3::Cmgt, rb, ra),
                    Smax => (VecOp3::Cmgt, ra, rb),
                    Umin => (VecOp3::Cmhi, rb, ra),
                    _ => (VecOp3::Cmhi, ra, rb),
                };
                self.emit(MInst::VecRRR { op: cop, size, rd: m, rn: x, rm: y });
                self.emit(MInst::VecBsl { rd, mask: m, a: ra, b: rb, hint: 0 });
                return Ok(());
            }
            Imul => {
                // i64x2: no NEON multiply; two scalar multiplies.
                let ra = self.value_reg(a);
                let rb = self.value_reg(b);
                let mut p = [zero_reg(); 2];
                for (k, pk) in p.iter_mut().enumerate() {
                    let (x, y) = (self.new_int(), self.new_int());
                    if k == 0 {
                        self.emit(MInst::MovFromFpu { sz: FSize::D, rd: x, rn: ra });
                        self.emit(MInst::MovFromFpu { sz: FSize::D, rd: y, rn: rb });
                    } else {
                        self.emit(MInst::VecGetHi { rd: x, rn: ra });
                        self.emit(MInst::VecGetHi { rd: y, rn: rb });
                    }
                    *pk = self.new_int();
                    self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: *pk, rn: x, rm: y, ra: zero_reg() });
                }
                self.emit(MInst::VecFromHalves { rd, lo: p[0], hi: p[1] });
                return Ok(());
            }
            Fcopysign => {
                let mag = if size == 2 { splat_bits(32, 0x7fff_ffff) } else { splat_bits(64, 0x7fff_ffff_ffff_ffff) };
                let hint = self.bsl_hint(None, a, b);
                let m = self.vec_const_reg(mag);
                let ra = self.value_reg(a);
                let rb = self.value_reg(b);
                self.emit(MInst::VecBsl { rd, mask: m, a: ra, b: rb, hint });
                return Ok(());
            }
            _ => return unsupported(format!("v{}.{shape}", op.name())),
        };
        let rn = self.value_reg(a);
        let rm = self.value_reg(b);
        self.emit(MInst::VecRRR { op: op3, size, rd, rn, rm });
        Ok(())
    }

    /// Lane-wise shifts; amounts are taken modulo the lane width.
    fn lower_vshift(&mut self, op: BinaryOp, shape: VecShape, a: Value, b: Value, rd: Reg) {
        let size = lane_size_log2(shape);
        let lb = shape.lane_bits();
        let n = shape.lanes();
        if let Some(c) = self.vconst_bits(b) {
            self.consume(b);
            let amts: SmallVec<[u64; 16]> = (0..n).map(|i| lane_of(c, lb, i) & (lb as u64 - 1)).collect();
            let rn = self.value_reg(a);
            if amts.iter().all(|&k| k == amts[0]) {
                let k = amts[0] as u8;
                if k == 0 {
                    self.emit(MInst::VMov { rd, rn });
                } else {
                    let sop = match op {
                        BinaryOp::Ishl => VecShiftOp::Shl,
                        BinaryOp::Ushr => VecShiftOp::Ushr,
                        _ => VecShiftOp::Sshr,
                    };
                    self.emit(MInst::VecShiftImm { op: sop, size, rd, rn, amt: k });
                }
                return;
            }
            // Per-lane constant amounts: ushl/sshl by a (negated) constant.
            let neg = op != BinaryOp::Ishl;
            let bits = (0..n).fold(0u128, |acc, i| {
                let k = if neg { amts[i as usize].wrapping_neg() } else { amts[i as usize] };
                acc | ((k as u128 & (u128::MAX >> (128 - lb))) << (i * lb))
            });
            let m = self.vec_const_reg(bits);
            let sop = if op == BinaryOp::Sshr { VecOp3::Sshl } else { VecOp3::Ushl };
            self.emit(MInst::VecRRR { op: sop, size, rd, rn, rm: m });
            return;
        }
        let mask = self.vec_const_reg(splat_bits(lb, lb as u64 - 1));
        let rn = self.value_reg(a);
        let rb = self.value_reg(b);
        let t = self.new_vreg(RegClass::Vector);
        self.emit(MInst::VecRRR { op: VecOp3::And, size: 0, rd: t, rn: rb, rm: mask });
        let amt = if op == BinaryOp::Ishl {
            t
        } else {
            let t2 = self.new_vreg(RegClass::Vector);
            self.emit(MInst::VecRR { op: VecOp2::Neg, size, rd: t2, rn: t });
            t2
        };
        let sop = if op == BinaryOp::Sshr { VecOp3::Sshl } else { VecOp3::Ushl };
        self.emit(MInst::VecRRR { op: sop, size, rd, rn, rm: amt });
    }

    // ------------------------------------------------------- compares

    fn vicmp_into(&mut self, cc: IntCC, shape: VecShape, a: Value, b: Value, rd: Reg) {
        let size = lane_size_log2(shape);
        let (mut a, mut b, mut cc) = (a, b, cc);
        if self.vconst_bits(a) == Some(0) && self.vconst_bits(b) != Some(0) {
            std::mem::swap(&mut a, &mut b);
            cc = cc.swap();
        }
        if self.vconst_bits(b) == Some(0) {
            self.consume(b);
            let zop = match cc {
                IntCC::Eq | IntCC::Ule => Some(VecOp2::Cmeq0),
                IntCC::Sgt => Some(VecOp2::Cmgt0),
                IntCC::Sge => Some(VecOp2::Cmge0),
                IntCC::Slt => Some(VecOp2::Cmlt0),
                IntCC::Sle => Some(VecOp2::Cmle0),
                _ => None,
            };
            if let Some(op) = zop {
                let rn = self.value_reg(a);
                self.emit(MInst::VecRR { op, size, rd, rn });
                return;
            }
            match cc {
                IntCC::Ne | IntCC::Ugt => {
                    let rn = self.value_reg(a);
                    self.emit(MInst::VecRRR { op: VecOp3::Cmtst, size, rd, rn, rm: rn });
                }
                IntCC::Uge => {
                    self.consume(a);
                    self.emit(MInst::VecLoadConst { rd, bits: [u64::MAX; 2] });
                }
                _ => {
                    // ult 0
                    self.consume(a);
                    self.emit(MInst::VecLoadConst { rd, bits: [0; 2] });
                }
            }
            return;
        }
        let ra = self.value_reg(a);
        let rb = if self.f.resolve(a) == self.f.resolve(b) {
            self.consume(b);
            ra
        } else {
            self.value_reg(b)
        };
        let (op, x, y) = match cc {
            IntCC::Eq | IntCC::Ne => (VecOp3::Cmeq, ra, rb),
            IntCC::Sgt => (VecOp3::Cmgt, ra, rb),
            IntCC::Sge => (VecOp3::Cmge, ra, rb),
            IntCC::Slt => (VecOp3::Cmgt, rb, ra),
            IntCC::Sle => (VecOp3::Cmge, rb, ra),
            IntCC::Ugt => (VecOp3::Cmhi, ra, rb),
            IntCC::Uge => (VecOp3::Cmhs, ra, rb),
            IntCC::Ult => (VecOp3::Cmhi, rb, ra),
            IntCC::Ule => (VecOp3::Cmhs, rb, ra),
        };
        if cc == IntCC::Ne {
            let t = self.new_vreg(RegClass::Vector);
            self.emit(MInst::VecRRR { op, size, rd: t, rn: x, rm: y });
            self.emit(MInst::VecRR { op: VecOp2::Not, size: 0, rd, rn: t });
        } else {
            self.emit(MInst::VecRRR { op, size, rd, rn: x, rm: y });
        }
    }

    fn vfcmp_into(&mut self, cc: FloatCC, shape: VecShape, a: Value, b: Value, rd: Reg) {
        let size = lane_size_log2(shape);
        let (mut a, mut b, mut cc) = (a, b, cc);
        if self.vconst_bits(a) == Some(0) && self.vconst_bits(b) != Some(0) {
            std::mem::swap(&mut a, &mut b);
            cc = swap_float_cc(cc);
        }
        if self.vconst_bits(b) == Some(0) && !matches!(cc, FloatCC::Ord | FloatCC::Uno) {
            self.consume(b);
            let rn = self.value_reg(a);
            let op = match cc {
                FloatCC::Eq | FloatCC::Ne => VecOp2::Fcmeq0,
                FloatCC::Gt => VecOp2::Fcmgt0,
                FloatCC::Ge => VecOp2::Fcmge0,
                FloatCC::Lt => VecOp2::Fcmlt0,
                _ => VecOp2::Fcmle0,
            };
            if cc == FloatCC::Ne {
                let t = self.new_vreg(RegClass::Vector);
                self.emit(MInst::VecRR { op, size, rd: t, rn });
                self.emit(MInst::VecRR { op: VecOp2::Not, size: 0, rd, rn: t });
            } else {
                self.emit(MInst::VecRR { op, size, rd, rn });
            }
            return;
        }
        let same = self.f.resolve(a) == self.f.resolve(b);
        let ra = self.value_reg(a);
        let rb = if same {
            self.consume(b);
            ra
        } else {
            self.value_reg(b)
        };
        let invert = matches!(cc, FloatCC::Ne | FloatCC::Uno);
        let out = if invert { self.new_vreg(RegClass::Vector) } else { rd };
        match cc {
            FloatCC::Ord | FloatCC::Uno => {
                if same {
                    self.emit(MInst::VecRRR { op: VecOp3::Fcmeq, size, rd: out, rn: ra, rm: ra });
                } else {
                    let t1 = self.new_vreg(RegClass::Vector);
                    let t2 = self.new_vreg(RegClass::Vector);
                    self.emit(MInst::VecRRR { op: VecOp3::Fcmeq, size, rd: t1, rn: ra, rm: ra });
                    self.emit(MInst::VecRRR { op: VecOp3::Fcmeq, size, rd: t2, rn: rb, rm: rb });
                    self.emit(MInst::VecRRR { op: VecOp3::And, size: 0, rd: out, rn: t1, rm: t2 });
                }
            }
            _ => {
                let (op, x, y) = match cc {
                    FloatCC::Eq | FloatCC::Ne => (VecOp3::Fcmeq, ra, rb),
                    FloatCC::Gt => (VecOp3::Fcmgt, ra, rb),
                    FloatCC::Ge => (VecOp3::Fcmge, ra, rb),
                    FloatCC::Lt => (VecOp3::Fcmgt, rb, ra),
                    _ => (VecOp3::Fcmge, rb, ra),
                };
                self.emit(MInst::VecRRR { op, size, rd: out, rn: x, rm: y });
            }
        }
        if invert {
            self.emit(MInst::VecRR { op: VecOp2::Not, size: 0, rd, rn: out });
        }
    }

    // ------------------------------------------------------- select

    /// Which `bsl` operand the result should reuse (0 mask, 1 a, 2 b): one
    /// whose value dies here.
    fn bsl_hint(&self, mask: Option<Value>, a: Value, b: Value) -> u8 {
        let single = |v: Value| self.c.uses[self.f.resolve(v).index()] == 1;
        if let Some(m) = mask
            && single(m)
        {
            return 0;
        }
        if single(b) {
            2
        } else if single(a) {
            1
        } else {
            0
        }
    }

    fn lower_vselect(&mut self, inst: Inst, args: [Value; 3], res: Value) {
        let rd = self.value_vreg(res);
        let [m, mut a, mut b] = args;
        // select(x cc y, x, y) is a lane-wise integer min/max.
        if let Some(d) = self.fusable(m, inst)
            && let InstData::VIcmp { cc, shape, args: [x, y] } = *self.f.inst(d)
            && shape != VecShape::I64x2
        {
            let r = |v: Value| self.f.resolve(v);
            let same = (r(a), r(b)) == (r(x), r(y));
            let swapped = (r(a), r(b)) == (r(y), r(x));
            let op = match cc {
                IntCC::Sgt | IntCC::Sge => Some(VecOp3::Smax),
                IntCC::Slt | IntCC::Sle => Some(VecOp3::Smin),
                IntCC::Ugt | IntCC::Uge => Some(VecOp3::Umax),
                IntCC::Ult | IntCC::Ule => Some(VecOp3::Umin),
                _ => None,
            };
            if let Some(op) = op
                && (same || swapped)
            {
                let op = if same {
                    op
                } else {
                    match op {
                        VecOp3::Smax => VecOp3::Smin,
                        VecOp3::Smin => VecOp3::Smax,
                        VecOp3::Umax => VecOp3::Umin,
                        _ => VecOp3::Umax,
                    }
                };
                self.fuse(d);
                let rn = self.value_reg(a);
                let rm = if r(a) == r(b) {
                    self.consume(b);
                    rn
                } else {
                    self.value_reg(b)
                };
                self.emit(MInst::VecRRR { op, size: lane_size_log2(shape), rd, rn, rm });
                return;
            }
        }
        // An inverted mask (vbnot, or a compare lowered as not(...)) is
        // folded by swapping the arms.
        let mut mreg: Option<Reg> = None;
        if let Some((d, z)) = self.fusable_not(m, inst) {
            self.fuse(d);
            mreg = Some(self.value_reg(z));
            std::mem::swap(&mut a, &mut b);
        } else if let Some(d) = self.fusable(m, inst) {
            match *self.f.inst(d) {
                InstData::VIcmp { cc: IntCC::Ne, shape, args: ca }
                    if self.vconst_bits(ca[0]) != Some(0) && self.vconst_bits(ca[1]) != Some(0) =>
                {
                    self.fuse(d);
                    let t = self.new_vreg(RegClass::Vector);
                    self.vicmp_into(IntCC::Eq, shape, ca[0], ca[1], t);
                    mreg = Some(t);
                    std::mem::swap(&mut a, &mut b);
                }
                InstData::VFcmp { cc: cc @ (FloatCC::Ne | FloatCC::Uno), shape, args: ca } => {
                    self.fuse(d);
                    let t = self.new_vreg(RegClass::Vector);
                    let inv = if cc == FloatCC::Ne { FloatCC::Eq } else { FloatCC::Ord };
                    self.vfcmp_into(inv, shape, ca[0], ca[1], t);
                    mreg = Some(t);
                    std::mem::swap(&mut a, &mut b);
                }
                _ => {}
            }
        }
        let fresh_mask = mreg.is_some();
        let (ca, cb) = (self.vconst_bits(a), self.vconst_bits(b));
        let logic = match (ca, cb) {
            (_, Some(0)) => Some((VecOp3::And, true, false)), // m & a
            (Some(0), _) => Some((VecOp3::Bic, false, false)), // b & !m
            (Some(u128::MAX), _) => Some((VecOp3::Orr, false, false)), // m | b
            (_, Some(u128::MAX)) => Some((VecOp3::Orn, true, true)), // a | !m
            _ => None,
        };
        if let Some((op, keep_a, a_first)) = logic {
            let mr = match mreg {
                Some(r) => r,
                None => self.value_reg(m),
            };
            let (rn, rm) = if keep_a {
                self.consume(b);
                let ra = self.value_reg(a);
                if a_first { (ra, mr) } else { (mr, ra) }
            } else {
                self.consume(a);
                let rb = self.value_reg(b);
                if op == VecOp3::Bic { (rb, mr) } else { (mr, rb) }
            };
            self.emit(MInst::VecRRR { op, size: 0, rd, rn, rm });
            return;
        }
        let hint = if fresh_mask { 0 } else { self.bsl_hint(Some(m), a, b) };
        let mr = match mreg {
            Some(r) => r,
            None => self.value_reg(m),
        };
        let ra = self.value_reg(a);
        let rb = self.value_reg(b);
        self.emit(MInst::VecBsl { rd, mask: mr, a: ra, b: rb, hint });
    }

    // ------------------------------------------------------- shuffles

    fn lower_shuffle(&mut self, a: Value, b: Value, idx: [u8; 16], res: Value) {
        let rd = self.value_vreg(res);
        let (a, b) = (self.f.resolve(a), self.f.resolve(b));
        let mut idx = idx;
        if a == b {
            for i in idx.iter_mut() {
                *i &= 15;
            }
        }
        let uses_a = idx.iter().any(|&i| i < 16);
        let uses_b = idx.iter().any(|&i| i >= 16);
        // Sources: x (indices 0..16) and y (16..32); single-source shuffles
        // use x only.
        let (x, y, two) = if a == b || !uses_b {
            self.consume(b);
            (a, a, false)
        } else if !uses_a {
            self.consume(a);
            for i in idx.iter_mut() {
                *i -= 16;
            }
            (b, b, false)
        } else {
            (a, b, true)
        };
        let rx = self.value_reg(x);
        let ry = if two { self.value_reg(y) } else { rx };
        // Lane-level patterns, widest lanes first.
        for lg in (0..4u8).rev() {
            let es = 1usize << lg;
            let n = 16 / es;
            let mut l = [0u8; 16];
            let mut ok = true;
            for j in 0..n {
                let k = idx[j * es] as usize;
                if !k.is_multiple_of(es) || (0..es).any(|t| idx[j * es + t] as usize != k + t) {
                    ok = false;
                    break;
                }
                l[j] = (k / es) as u8;
            }
            if !ok {
                continue;
            }
            let l = &l[..n];
            let nn = n as u8;
            let src = |k: u8| if k < nn { rx } else { ry };
            // identity / move
            for (p, r) in [(0u8, rx), (nn, ry)] {
                if (p == 0 || two) && l.iter().enumerate().all(|(i, &k)| k == p + i as u8) {
                    self.emit(MInst::VMov { rd, rn: r });
                    return;
                }
            }
            // dup lane
            if l.iter().all(|&k| k == l[0]) {
                self.emit(MInst::VecDupElem { size: lg, rd, rn: src(l[0]), lane: l[0] % nn, scalar: false });
                return;
            }
            // zip / uzp / trn (operands in either order)
            let cands: &[(u8, u8, Reg, Reg)] = if two { &[(0, nn, rx, ry), (nn, 0, ry, rx)] } else { &[(0, 0, rx, rx)] };
            let h = nn / 2;
            for &(p, q, r1, r2) in cands {
                let pats: [(VecOp3, &dyn Fn(u8) -> u8); 6] = [
                    (VecOp3::Zip1, &|i| if i % 2 == 0 { p + i / 2 } else { q + i / 2 }),
                    (VecOp3::Zip2, &|i| if i % 2 == 0 { p + h + i / 2 } else { q + h + i / 2 }),
                    (VecOp3::Uzp1, &|i| if i < h { p + 2 * i } else { q + 2 * (i - h) }),
                    (VecOp3::Uzp2, &|i| if i < h { p + 2 * i + 1 } else { q + 2 * (i - h) + 1 }),
                    (VecOp3::Trn1, &|i| if i % 2 == 0 { p + i } else { q + i - 1 }),
                    (VecOp3::Trn2, &|i| if i % 2 == 0 { p + i + 1 } else { q + i }),
                ];
                for (op, pat) in pats {
                    if l.iter().enumerate().all(|(i, &k)| k == pat(i as u8)) {
                        self.emit(MInst::VecRRR { op, size: lg, rd, rn: r1, rm: r2 });
                        return;
                    }
                }
            }
            // rev16/32/64 within one source
            if !two {
                for (op, cbytes) in [(VecOp2::Rev64, 8usize), (VecOp2::Rev32, 4), (VecOp2::Rev16, 2)] {
                    if cbytes > es && l.iter().enumerate().all(|(i, &k)| k as usize == i ^ (cbytes / es - 1)) {
                        self.emit(MInst::VecRR { op, size: lg, rd, rn: rx });
                        return;
                    }
                }
            }
            // one lane differs from a source: ins
            for (p, r) in [(0u8, rx), (nn, ry)] {
                if p != 0 && !two {
                    continue;
                }
                let diff: SmallVec<[usize; 2]> = (0..n).filter(|&i| l[i] != p + i as u8).collect();
                if diff.len() == 1 {
                    let j = diff[0];
                    self.emit(MInst::VecInsElem { size: lg, rd, rn: r, rm: src(l[j]), dst: j as u8, src: l[j] % nn });
                    return;
                }
            }
        }
        // ext: a byte rotation of x:y (or y:x, or x:x).
        for s in 1..16u8 {
            if two {
                if idx.iter().enumerate().all(|(i, &k)| k == s + i as u8) {
                    self.emit(MInst::VecExt { rd, rn: rx, rm: ry, imm: s });
                    return;
                }
                if idx.iter().enumerate().all(|(i, &k)| k == (16 + s + i as u8) % 32) {
                    self.emit(MInst::VecExt { rd, rn: ry, rm: rx, imm: s });
                    return;
                }
            } else if idx.iter().enumerate().all(|(i, &k)| k == (s + i as u8) % 16) {
                self.emit(MInst::VecExt { rd, rn: rx, rm: rx, imm: s });
                return;
            }
        }
        // tbl: out-of-range indices give zero, so a zero second (or first)
        // operand needs only one table register.
        let bytes = |v: &[u8; 16]| v.iter().enumerate().fold(0u128, |acc, (i, &k)| acc | (k as u128) << (8 * i));
        if !two {
            let t = self.vec_const_reg(bytes(&idx));
            self.emit(MInst::VecRRR { op: VecOp3::Tbl, size: 0, rd, rn: rx, rm: t });
            return;
        }
        if self.vconst_bits(y) == Some(0) || self.vconst_bits(x) == Some(0) {
            let (r, base) = if self.vconst_bits(y) == Some(0) { (rx, 0u8) } else { (ry, 16u8) };
            let mut ix = [0xffu8; 16];
            for (i, &k) in idx.iter().enumerate() {
                if k >= base && k < base + 16 {
                    ix[i] = k - base;
                }
            }
            let t = self.vec_const_reg(bytes(&ix));
            self.emit(MInst::VecRRR { op: VecOp3::Tbl, size: 0, rd, rn: r, rm: t });
            return;
        }
        let ib: [u8; 16] = std::array::from_fn(|i| idx[i].wrapping_sub(16));
        let ia = self.vec_const_reg(bytes(&idx));
        let ibr = self.vec_const_reg(bytes(&ib));
        self.emit(MInst::VecTbl2 { rd, a: rx, b: ry, ia, ib: ibr });
    }

    // ------------------------------------------------------- reductions

    fn lower_vreduce(&mut self, op: BinaryOp, shape: VecShape, arg: Value, res: Value) -> R<()> {
        use BinaryOp::*;
        let rd = self.value_vreg(res);
        let size = lane_size_log2(shape);
        let rn = if matches!(op, Fmin | Fmax) { self.quiet_vec(arg, shape) } else { self.value_reg(arg) };
        let to_gpr = |me: &mut Self, rop: VecRedOp| {
            let t = me.new_vreg(RegClass::Float);
            me.emit(MInst::VecReduce { op: rop, size, rd: t, rn });
            let sz = if size == 3 { FSize::D } else { FSize::S };
            me.emit(MInst::MovFromFpu { sz, rd, rn: t });
        };
        match (op, shape) {
            (Iadd, VecShape::I64x2) => to_gpr(self, VecRedOp::Addp),
            (Iadd, _) => to_gpr(self, VecRedOp::Addv),
            (Smin | Smax | Umin | Umax, VecShape::I64x2) => {
                let (lo, hi) = (self.new_int(), self.new_int());
                self.emit(MInst::MovFromFpu { sz: FSize::D, rd: lo, rn });
                self.emit(MInst::VecGetHi { rd: hi, rn });
                self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zero_reg(), rn: lo, rm: hi });
                let cond = match op {
                    Smin => Cond::Le,
                    Smax => Cond::Ge,
                    Umin => Cond::Ls,
                    _ => Cond::Hs,
                };
                self.emit(MInst::CSel { op: CselOp::Csel, sz: Size::X, cond, rd, rn: lo, rm: hi });
            }
            (Smin, _) => to_gpr(self, VecRedOp::Sminv),
            (Smax, _) => to_gpr(self, VecRedOp::Smaxv),
            (Umin, _) => to_gpr(self, VecRedOp::Uminv),
            (Umax, _) => to_gpr(self, VecRedOp::Umaxv),
            (Fadd, VecShape::F64x2) => self.emit(MInst::VecReduce { op: VecRedOp::Faddp, size: 3, rd, rn }),
            (Fmin, VecShape::F64x2) => self.emit(MInst::VecReduce { op: VecRedOp::Fminnmp, size: 3, rd, rn }),
            (Fmax, VecShape::F64x2) => self.emit(MInst::VecReduce { op: VecRedOp::Fmaxnmp, size: 3, rd, rn }),
            (Fmin, VecShape::F32x4) => self.emit(MInst::VecReduce { op: VecRedOp::Fminnmv, size: 2, rd, rn }),
            (Fmax, VecShape::F32x4) => self.emit(MInst::VecReduce { op: VecRedOp::Fmaxnmv, size: 2, rd, rn }),
            (Fadd, VecShape::F32x4) => {
                // Strictly in lane order: ((l0 + l1) + l2) + l3.
                let s01 = self.new_vreg(RegClass::Float);
                self.emit(MInst::VecReduce { op: VecRedOp::Faddp, size: 2, rd: s01, rn });
                let l2 = self.new_vreg(RegClass::Float);
                self.emit(MInst::VecDupElem { size: 2, rd: l2, rn, lane: 2, scalar: true });
                let s012 = self.new_vreg(RegClass::Float);
                self.emit(MInst::FpuRRR { op: FpuOp2::Add, sz: FSize::S, rd: s012, rn: s01, rm: l2 });
                let l3 = self.new_vreg(RegClass::Float);
                self.emit(MInst::VecDupElem { size: 2, rd: l3, rn, lane: 3, scalar: true });
                self.emit(MInst::FpuRRR { op: FpuOp2::Add, sz: FSize::S, rd, rn: s012, rm: l3 });
            }
            _ => return unsupported(format!("vreduce_{}.{shape}", op.name())),
        }
        Ok(())
    }
}
