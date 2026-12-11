//! Lowering of non-terminator instructions.
//!
//! Operand discipline (keeps use counts exact): every IR operand reference
//! is turned into exactly one of `reg(v)`, `extend_to_32/ext64(v)` or an absorbed
//! immediate (`consume(v)`), never two of them.

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn lower_inst(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        match *f.inst(inst) {
            InstData::Iconst { ty, imm } => {
                let r = f.first_result(inst);
                let rd = self.value_vreg(r);
                self.emit(MInst::LoadConst { sz: size_of(ty), rd, value: imm as u64 & ty.mask() });
            }
            InstData::Fconst { ty, bits } => {
                let r = f.first_result(inst);
                {
                    let rd = self.value_vreg(r);
                    let sz = if ty == Type::F16 { FSize::H } else if ty == Type::F32 { FSize::S } else { FSize::D };
                    self.emit(MInst::FpuLoadConst { sz, rd, bits });
                }
            }
            InstData::Unary { op, ty, arg } => self.lower_unary(inst, op, ty, arg)?,
            InstData::Binary { op, args } => self.lower_binary(inst, op, args[0], args[1])?,
            InstData::Overflow { op, args } => self.lower_overflow(inst, op, args[0], args[1]),
            InstData::Icmp { cc, args } => {
                let rd = self.value_vreg(f.first_result(inst));
                if self.bit_value(cc, args, rd, inst) {
                    return Ok(());
                }
                let c = self.emit_icmp(cc, args[0], args[1], Some(inst));
                self.cset(rd, c);
            }
            InstData::Fcmp { cc, args } => {
                let rd = self.value_vreg(f.first_result(inst));
                let c = self.emit_fcmp(cc, args[0], args[1]);
                self.cset(rd, c);
            }
            InstData::Select { cond, args } => self.lower_select(inst, cond, args[0], args[1])?,
            InstData::Load { ty, flags, addr, offset } => {
                let rd = self.value_vreg(f.first_result(inst));
                let mem = self.amode(addr, offset as i64, ty.bytes(), inst);
                self.emit_access(MInst::Load { op: load_op(ty), rd, mem }, flags.contains(MemFlags::VOLATILE));
            }
            InstData::Store { flags, value, addr, offset } => {
                let ty = self.value_type(value);
                let rt = if ty.is_int() && self.iconst(value) == Some(0) {
                    self.consume(value);
                    zero_reg()
                } else {
                    self.value_reg(value)
                };
                let mem = self.amode(addr, offset as i64, ty.bytes(), inst);
                self.emit_access(MInst::Store { op: store_op(ty), rt, mem }, flags.contains(MemFlags::VOLATILE));
            }
            InstData::VariadicStart => {
                if self.platform == Platform::Linux {
                    return unsupported("initializing a native variadic argument list on this target");
                }
                // Ask the call classifier for the start of an ordinary
                // eight-byte optional slot. Named stack arguments on Darwin
                // may end at a smaller alignment.
                let abi = classify(&f.sig, &[Type::I64], self.platform)?;
                let offset = match abi.args.last() {
                    Some(ArgLoc::Reg(p)) if self.c.varargs_home && p.0 < 8 => 8 * u64::from(p.0),
                    Some(ArgLoc::Stack(off)) => u64::from(*off) + if self.c.varargs_home { 64 } else { 0 },
                    _ => return unsupported("invalid variadic function signature"),
                } + 16; // saved fp and lr separate the cursor from fp
                self.c.uses_incoming_stack = true;
                let rd = self.value_vreg(f.first_result(inst));
                if let Some((imm, lsl12)) = imm12(offset) {
                    self.emit(MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd, rn: gpr_reg(29), imm, lsl12 });
                } else {
                    let rm = self.load_const(Size::X, offset);
                    self.emit(MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd, rn: gpr_reg(29), rm });
                }
            }
            InstData::StackAddr { slot, offset } => {
                let rd = self.value_vreg(f.first_result(inst));
                self.emit(MInst::StackAddr { rd, slot: slot.0, off: offset as i64 });
            }
            InstData::SymbolAddr { sym, offset } => {
                let rd = self.value_vreg(f.first_result(inst));
                let (target, got) = self.symbol_target(sym)?;
                let offset = offset as i64;
                // COFF relocations keep the addend in the `adrp` immediate: 21 bits.
                if self.platform == Platform::Windows && !(-(1 << 20)..(1 << 20)).contains(&offset) {
                    let base = self.new_int();
                    self.emit(MInst::SymbolAddr { rd: base, target, offset: 0, got });
                    let k = self.load_const(Size::X, offset as u64);
                    self.emit(MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd, rn: base, rm: k });
                } else {
                    self.emit(MInst::SymbolAddr { rd, target, offset, got });
                }
            }
            InstData::TlsAddr { data } => {
                let rd = self.value_vreg(f.first_result(inst));
                self.c.has_calls = true;
                let info = self.push_call_info(CallInfo {
                    uses: PRegSet::EMPTY,
                    defs: PRegSet::EMPTY.with(gpr(0)),
                    clobbers: caller_saved(self.x18),
                });
                let model = match self.platform {
                    Platform::Darwin => TlsModel::Tlv,
                    Platform::Linux => TlsModel::Desc,
                    Platform::Windows => TlsModel::WinTeb,
                };
                self.emit(MInst::TlsAddr { target: RelocTarget::Data(data), info, model });
                self.emit(MInst::Mov { rd, rm: gpr_reg(0) });
            }
            InstData::Call { callee, args } => {
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                let decls = self.decls;
                if callee == whizzler_codegen::legalize::libcall_func_id(whizzler_codegen::stack_protect::GUARD_CALL) {
                    self.lower_stack_guard(inst);
                } else if whizzler_codegen::legalize::func_id_libcall(callee).is_none()
                    && let Some(name) = decls.func(callee).name.strip_prefix(crate::A64_INTRINSIC_PREFIX)
                {
                    self.lower_a64_intrinsic(inst, name, &args)?;
                } else if whizzler_codegen::legalize::func_id_libcall(callee).is_none()
                    && self.decls.func(callee).name.starts_with("__whizzler_is_constant")
                {
                    // `is_val_statically_known` not decided by the optimizer: false.
                    for a in &args {
                        self.consume(*a);
                    }
                    let rd = self.value_vreg(f.first_result(inst));
                    self.emit(MInst::LoadConst { sz: Size::W, rd, value: 0 });
                } else if let Some(lc) = whizzler_codegen::legalize::func_id_libcall(callee) {
                    let sig = whizzler_codegen::legalize::libcall_signature(lc);
                    self.lower_call(inst, &sig, Ok(RelocTarget::LibCall(lc)), &args)?;
                } else {
                    let sig = &self.decls.func(callee).sig;
                    self.lower_call(inst, sig, Ok(RelocTarget::Func(callee)), &args)?;
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                let sig = &f.sigs[sig.index()];
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                self.lower_call(inst, sig, Err(callee), &args)?;
            }
            InstData::LandingPad => {
                // The unwinder enters the block with the exception pointer in x0.
                let r = f.first_result(inst);
                if self.c.uses[r.index()] > 0 {
                    let rd = self.value_vreg(r);
                    self.emit(MInst::Mov { rd, rm: gpr_reg(0) });
                }
            }

            InstData::MemOp { kind, args } => self.lower_memop(inst, kind, args)?,
            InstData::AtomicLoad { ty, order, addr } => {
                let rd = self.value_vreg(f.first_result(inst));
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic load of {ty}"));
                }
                if order == AtomicOrdering::Relaxed {
                    let mem = self.amode(addr, 0, ty.bytes(), inst);
                    self.emit_access(MInst::Load { op: load_op(ty), rd, mem }, true);
                } else {
                    let rn = self.value_reg(addr);
                    self.emit(MInst::LoadAcquire { size: ty.bytes().trailing_zeros() as u8, rt: rd, rn });
                }
            }
            InstData::AtomicStore { order, value, addr } => {
                let ty = self.value_type(value);
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic store of {ty}"));
                }
                let rt = if self.iconst(value) == Some(0) {
                    self.consume(value);
                    zero_reg()
                } else {
                    self.value_reg(value)
                };
                if order == AtomicOrdering::Relaxed {
                    let mem = self.amode(addr, 0, ty.bytes(), inst);
                    self.emit_access(MInst::Store { op: store_op(ty), rt, mem }, true);
                } else {
                    let rn = self.value_reg(addr);
                    self.emit(MInst::StoreRelease { size: ty.bytes().trailing_zeros() as u8, rt, rn });
                }
            }
            InstData::AtomicRmw { op, ty, order, addr, value } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic rmw of {ty}"));
                }
                let rd = self.value_vreg(f.first_result(inst));
                let size = ty.bytes().trailing_zeros() as u8;
                let ord = ordering(order);
                let rn = self.value_reg(addr);
                let sz = size_of(ty);
                let (aop, rs) = match op {
                    AtomicRmwOp::Nand => {
                        let rv = self.value_reg(value);
                        self.emit(MInst::AtomicNand { size, ord, rd, rn, rv, lse: self.lse });
                        return Ok(());
                    }
                    AtomicRmwOp::Xchg => (AtomicOp::Swp, self.value_reg(value)),
                    AtomicRmwOp::Add => (AtomicOp::Add, self.value_reg(value)),
                    // (Subtracting or masking with a constant, `fetch_sub(1)`
                    // of a reference count: the constant is negated or
                    // inverted here.)
                    AtomicRmwOp::Sub => {
                        let t = if let Some(c) = self.iconst(value) {
                            self.consume(value);
                            self.load_const(sz, if sz == Size::W { c.wrapping_neg() & 0xffff_ffff } else { c.wrapping_neg() })
                        } else {
                            let v = self.value_reg(value);
                            let t = self.new_int();
                            self.emit(MInst::AluRRR { op: AluOp::Sub, sz, rd: t, rn: zero_reg(), rm: v });
                            t
                        };
                        (AtomicOp::Add, t)
                    }
                    AtomicRmwOp::And => {
                        let t = if let Some(c) = self.iconst(value) {
                            self.consume(value);
                            self.load_const(sz, if sz == Size::W { !c & 0xffff_ffff } else { !c })
                        } else {
                            let v = self.value_reg(value);
                            let t = self.new_int();
                            self.emit(MInst::AluRRR { op: AluOp::Orn, sz, rd: t, rn: zero_reg(), rm: v });
                            t
                        };
                        (AtomicOp::Clr, t)
                    }
                    AtomicRmwOp::Or => (AtomicOp::Set, self.value_reg(value)),
                    AtomicRmwOp::Xor => (AtomicOp::Eor, self.value_reg(value)),
                    AtomicRmwOp::Smax => (AtomicOp::Smax, self.value_reg(value)),
                    AtomicRmwOp::Smin => (AtomicOp::Smin, self.value_reg(value)),
                    AtomicRmwOp::Umax => (AtomicOp::Umax, self.value_reg(value)),
                    AtomicRmwOp::Umin => (AtomicOp::Umin, self.value_reg(value)),
                };
                self.emit(MInst::AtomicRmw { op: aop, size, ord, rs, rt: rd, rn, lse: self.lse });
            }
            InstData::AtomicCas { ty, order, addr, expected, replacement } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic cas of {ty}"));
                }
                let rd = self.value_vreg(f.first_result(inst));
                let rn = self.value_reg(addr);
                let rexp = self.value_reg(expected);
                let rnew = self.value_reg(replacement);
                self.emit(MInst::AtomicCas { size: ty.bytes().trailing_zeros() as u8, ord: ordering(order), rd, rexp, rnew, rn, lse: self.lse });
            }
            InstData::LifetimeStart { .. } | InstData::LifetimeEnd { .. } => {}
            InstData::Fence { order } => match order {
                AtomicOrdering::Relaxed => {}
                AtomicOrdering::Acquire => self.emit(MInst::Fence { ld: true }),
                _ => self.emit(MInst::Fence { ld: false }),
            },
            InstData::Vconst { .. }
            | InstData::Splat { .. }
            | InstData::ExtractLane { .. }
            | InstData::InsertLane { .. }
            | InstData::VUnary { .. }
            | InstData::VBinary { .. }
            | InstData::VIcmp { .. }
            | InstData::VFcmp { .. }
            | InstData::VSelect { .. }
            | InstData::Shuffle { .. }
            | InstData::VReduce { .. }
            | InstData::VBitmask { .. } => self.lower_vector(inst)?,
            InstData::Jump { .. }
            | InstData::Invoke { .. }
            | InstData::Brif { .. }
            | InstData::Switch { .. }
            | InstData::Return { .. }
            | InstData::Trap { .. } => {
                return Err(CodegenError::Invalid("terminator in the middle of a block".into()));
            }
        }
        Ok(())
    }

    fn cset(&mut self, rd: Reg, c: Cond) {
        self.emit(MInst::CSel { op: CselOp::Csinc, sz: Size::W, cond: c.invert(), rd, rn: zero_reg(), rm: zero_reg() });
    }

    /// Whether the address of a symbol with this linkage is loaded from the
    /// GOT. Symbols defined elsewhere always are. On ELF so is every symbol
    /// with default visibility: in a shared object it can be preempted, and
    /// the linker rejects direct page relocations against it (it relaxes
    /// the GOT load back to `adrp` + `add` when the symbol turns out local).
    /// COFF has no GOT: every symbol the linker resolves is addressed
    /// directly (an imported function through its import thunk).
    fn through_got(&self, l: Linkage) -> bool {
        match self.platform {
            Platform::Darwin => matches!(l, Linkage::Import | Linkage::Weak),
            Platform::Linux => matches!(l, Linkage::Import | Linkage::WeakImport | Linkage::Weak | Linkage::Export),
            Platform::Windows => false,
        }
    }

    /// The stack-protector guard value (`whizzler_codegen::stack_protect`):
    /// `___stack_chk_guard` (Darwin) or `__stack_chk_guard` (Linux) through
    /// the GOT, `__security_cookie` on Windows.
    fn lower_stack_guard(&mut self, inst: Inst) {
        let rd = self.value_vreg(self.f.first_result(inst));
        let (target, got) = match self.platform {
            Platform::Windows => (LibCall::SecurityCookie, false),
            Platform::Darwin | Platform::Linux => (LibCall::StackChkGuard, true),
        };
        let addr = self.new_int();
        self.emit(MInst::SymbolAddr { rd: addr, target: RelocTarget::LibCall(target), offset: 0, got });
        self.emit_access(MInst::Load { op: LoadOp::X64, rd, mem: AMode::RegOff { rn: addr, off: 0 } }, true);
    }

    fn symbol_target(&self, sym: Symbol) -> R<(RelocTarget, bool)> {
        Ok(match sym {
            Symbol::Func(id) => {
                let l = self.decls.func(id).linkage;
                (RelocTarget::Func(id), self.through_got(l))
            }
            Symbol::Data(id) => {
                let d = self.decls.data(id);
                if d.kind == DataKind::ThreadLocal {
                    return Err(CodegenError::Invalid(format!("symbol_addr of thread-local @{}; use tls_addr", d.name)));
                }
                (RelocTarget::Data(id), self.through_got(d.linkage))
            }
        })
    }

    // ------------------------------------------------------------ helpers

    /// A left shift can discard every bit introduced by an extension.
    /// Read the original register when those high bits cannot survive.
    fn left_shift_input(&mut self, value: Value, user: Inst, bits: u32, shift: u32) -> Reg {
        if matches!(bits, 32 | 64)
            && let Some(d) = self.fusable(value, user)
            && let InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } = *self.f.inst(d)
            && shift >= bits - self.value_type(arg).bits()
        {
            self.fuse(d);
            return self.value_reg(arg);
        }
        self.value_reg(value)
    }

    /// A single-use extension that still needs an instruction if it is not
    /// folded into its consumer. An aliased zero-extension already costs zero.
    fn extended_operand(&self, value: Value, user: Inst) -> Option<(Inst, Value, ExtOp)> {
        let d = self.fusable(value, user)?;
        let InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } = *self.f.inst(d) else { return None };
        if self.c.alias[self.f.resolve(value).index()] != NONE { return None; }
        let ext = match (op, self.value_type(arg).bits()) {
            (UnaryOp::Uext, 8) => ExtOp::Uxtb,
            (UnaryOp::Uext, 16) => ExtOp::Uxth,
            (UnaryOp::Uext, 32) => ExtOp::Uxtw,
            (UnaryOp::Sext, 8) => ExtOp::Sxtb,
            (UnaryOp::Sext, 16) => ExtOp::Sxth,
            (UnaryOp::Sext, 32) => ExtOp::Sxtw,
            _ => return None,
        };
        Some((d, arg, ext))
    }

    /// A shift by a constant that can be folded into the second operand of
    /// an ALU instruction operating on `ty`.
    pub(super) fn shifted_operand(&mut self, v: Value, user: Inst, ty: Type) -> Option<(Reg, ShiftOp, u8)> {
        let d = self.fusable(v, user)?;
        let InstData::Binary { op, args } = *self.f.inst(d) else { return None };
        let bits = ty.bits();
        let sh = match op {
            BinaryOp::Ishl => ShiftOp::Lsl,
            BinaryOp::Ushr if bits >= 32 => ShiftOp::Lsr,
            BinaryOp::Sshr if bits >= 32 => ShiftOp::Asr,
            _ => return None,
        };
        let k = self.iconst(args[1])? & (bits as u64 - 1);
        if k == 0 {
            return None;
        }
        self.fuse(d);
        self.consume(args[1]);
        let r = if sh == ShiftOp::Lsl { self.left_shift_input(args[0], d, bits, k as u32) } else { self.value_reg(args[0]) };
        Some((r, sh, k as u8))
    }

    /// The factors of the multiplication `mul`, with the negation of one
    /// of them taken off when it has no other use (`(-x) * y`): the
    /// factors, and whether the product is the opposite of theirs.
    pub(super) fn negated_factor(&mut self, mul: Inst, args: [Value; 2]) -> (Value, Value, bool) {
        for k in 0..2 {
            if let Some(n) = self.fusable(args[k], mul)
                && let InstData::Unary { op: UnaryOp::Ineg, arg, .. } = *self.f.inst(n)
            {
                self.fuse(n);
                return if k == 0 { (arg, args[1], true) } else { (args[0], arg, true) };
            }
        }
        (args[0], args[1], false)
    }

    /// A rotation by a constant that can be folded into the second operand
    /// of a logical instruction on `ty` (`eor x12, x10, x12, ror #47`: the
    /// `v1 = v1.rotate_left(13) ^ v0` of a SipHash round; not of an
    /// addition, which has no such form): the register and the amount of
    /// the rotation to the right.
    pub(super) fn rotated_operand(&mut self, v: Value, user: Inst, ty: Type) -> Option<(Reg, u8)> {
        let bits = ty.bits();
        if bits != 32 && bits != 64 {
            return None;
        }
        let d = self.fusable(v, user)?;
        let InstData::Binary { op: op @ (BinaryOp::Rotl | BinaryOp::Rotr), args } = *self.f.inst(d) else { return None };
        let k = (self.iconst(args[1])? & (bits as u64 - 1)) as u32;
        let k = if op == BinaryOp::Rotl { (bits - k) % bits } else { k };
        if k == 0 {
            return None;
        }
        self.fuse(d);
        self.consume(args[1]);
        let r = self.value_reg(args[0]);
        Some((r, k as u8))
    }

    // Keep volatile and atomic accesses at their original width. In particular,
    // adjacent relaxed atomic word stores must not turn into a vector zero-fill.
    fn emit_access(&mut self, inst: MInst, separate: bool) {
        if separate { self.emit(MInst::CompilerBarrier); }
        self.emit(inst);
        if separate { self.emit(MInst::CompilerBarrier); }
    }

    /// Address mode for an access of `size` bytes at `addr + offset`.
    pub(super) fn amode(&mut self, addr: Value, offset: i64, size: u32, user: Inst) -> AMode {
        let addr = self.f.resolve(addr);
        // `base + (i << log2(size))` (or `base + ext(i)` for byte accesses)
        // shared by several accesses of this block (a swap's load and store):
        // each access uses `[base, i, lsl/uxtw/sxtw]`.
        if offset == 0
            && size.is_power_of_two()
            && self.c.uses[addr.index()] > 1
            && let Some(d) = self.f.value_inst(addr)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
        {
            let log2 = size.trailing_zeros() as u64;
            let same_blk = |v: Value| {
                self.f
                    .value_inst(v)
                    .is_some_and(|i| self.c.inst_block[i.index()] == self.c.inst_block[user.index()] && !self.c.fused[i.index()])
            };
            let ext32_of = |v: Value| -> Option<(Value, bool)> {
                let v = self.f.resolve(v);
                if self.c.alias[v.index()] != NONE || !same_blk(v) {
                    return None;
                }
                let di = self.f.value_inst(v)?;
                match *self.f.inst(di) {
                    InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } if self.value_type(arg) == Type::I32 => {
                        Some((self.f.resolve(arg), op == UnaryOp::Sext))
                    }
                    _ => None,
                }
            };
            for (base, idx) in [(args[0], args[1]), (args[1], args[0])] {
                if self.iconst(base).is_some() {
                    continue;
                }
                if size == 1 {
                    if let Some((arg, signed)) = ext32_of(idx) {
                        let base = self.f.resolve(base);
                        self.c.uses[base.index()] += 1;
                        self.c.uses[arg.index()] += 1;
                        self.consume(addr);
                        let rn = self.value_reg(base);
                        let rm = self.value_reg(arg);
                        return AMode::RegExt { rn, rm, signed, scaled: false };
                    }
                } else if let Some(di) = self.f.value_inst(self.f.resolve(idx))
                    && let InstData::Binary { op: BinaryOp::Ishl, args: sa } = *self.f.inst(di)
                    && self.iconst(sa[1]).map(|k| k & 63) == Some(log2)
                {
                    let base = self.f.resolve(base);
                    if let Some((arg, signed)) = ext32_of(sa[0]) {
                        self.c.uses[base.index()] += 1;
                        self.c.uses[arg.index()] += 1;
                        self.consume(addr);
                        let rn = self.value_reg(base);
                        let rm = self.value_reg(arg);
                        return AMode::RegExt { rn, rm, signed, scaled: true };
                    }
                    let x = self.f.resolve(sa[0]);
                    self.c.uses[base.index()] += 1;
                    self.c.uses[x.index()] += 1;
                    self.consume(addr);
                    let rn = self.value_reg(base);
                    let rm = self.value_reg(x);
                    return AMode::RegReg { rn, rm, scaled: true };
                }
            }
        }
        if let Some(d) = self.f.value_inst(addr) {
            match *self.f.inst(d) {
                InstData::SymbolAddr { sym: Symbol::Data(data), offset: o }
                    if self.platform == Platform::Darwin && self.fusable(addr, user) == Some(d) =>
                {
                    let decl = self.decls.data(data);
                    let off = i64::from(o) + offset;
                    // PAGEOFF12 on a load/store is scaled by its access size.
                    if !self.through_got(decl.linkage)
                        && decl.kind != DataKind::ThreadLocal
                        && decl.align >= size
                        && off % i64::from(size) == 0
                        && (-(1 << 23)..1 << 23).contains(&off)
                    {
                        self.fuse(d);
                        return AMode::Symbol { data, off };
                    }
                }
                InstData::StackAddr { slot, offset: o } => {
                    self.consume(addr);
                    return AMode::Slot { slot: slot.0, off: o as i64 + offset };
                }
                InstData::Binary { op: BinaryOp::Iadd, args } if self.fusable(addr, user) == Some(d) => {
                    for (x, y) in [(args[0], args[1]), (args[1], args[0])] {
                        if let Some(c) = self.iconst(y) {
                            let c = c as i64;
                            // stack_addr + const
                            if let Some(InstData::StackAddr { slot, offset: o }) = self.f.value_inst_data(x).copied()
                                && i32::try_from(c).is_ok()
                            {
                                self.fuse(d);
                                self.consume(y);
                                self.consume(x);
                                return AMode::Slot { slot: slot.0, off: o as i64 + c + offset };
                            }
                            self.fuse(d);
                            self.consume(y);
                            let rn = self.value_reg(x);
                            return AMode::RegOff { rn, off: c.wrapping_add(offset) };
                        }
                    }
                    if offset == 0 {
                        let log2 = size.trailing_zeros() as u64;
                        for (base, idx) in [(args[0], args[1]), (args[1], args[0])] {
                            // A scaled shift is folded into the address even
                            // when shared (it is free there).
                            if let Some(di) = self.f.value_inst(self.f.resolve(idx))
                                && let InstData::Binary { op: BinaryOp::Ishl, args: sa } = *self.f.inst(di)
                                && self.iconst(sa[1]).map(|k| k & 63) == Some(log2)
                                && log2 > 0
                                && self.c.uses[self.f.resolve(idx).index()] > 1
                                && !self.c.fused[di.index()]
                            {
                                self.fuse(d);
                                self.consume(idx);
                                let x = self.f.resolve(sa[0]);
                                self.c.uses[x.index()] += 1;
                                let rn = self.value_reg(base);
                                let rm = self.value_reg(x);
                                return AMode::RegReg { rn, rm, scaled: true };
                            }
                            if let Some(di) = self.fusable(idx, d) {
                                match *self.f.inst(di) {
                                    InstData::Binary { op: BinaryOp::Ishl, args: sa }
                                        if self.iconst(sa[1]).map(|k| k & 63) == Some(log2) && log2 > 0 =>
                                    {
                                        self.fuse(d);
                                        self.fuse(di);
                                        self.consume(sa[1]);
                                        let rn = self.value_reg(base);
                                        if let Some((ext, arg, op @ (ExtOp::Uxtw | ExtOp::Sxtw))) = self.extended_operand(sa[0], di) {
                                            self.fuse(ext);
                                            let rm = self.value_reg(arg);
                                            return AMode::RegExt { rn, rm, signed: op == ExtOp::Sxtw, scaled: true };
                                        }
                                        let rm = self.value_reg(sa[0]);
                                        return AMode::RegReg { rn, rm, scaled: true };
                                    }
                                    InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. }
                                        if self.value_type(arg) == Type::I32 =>
                                    {
                                        self.fuse(d);
                                        self.fuse(di);
                                        let rn = self.value_reg(base);
                                        let rm = self.value_reg(arg);
                                        return AMode::RegExt { rn, rm, signed: op == UnaryOp::Sext, scaled: false };
                                    }
                                    _ => {}
                                }
                            }
                        }
                        self.fuse(d);
                        let rn = self.value_reg(args[0]);
                        let rm = self.value_reg(args[1]);
                        return AMode::RegReg { rn, rm, scaled: false };
                    }
                }
                _ => {}
            }
        }
        let rn = self.value_reg(addr);
        AMode::RegOff { rn, off: offset }
    }

    // ------------------------------------------------------------- unary

    fn lower_unary(&mut self, inst: Inst, op: UnaryOp, ty: Type, arg: Value) -> R<()> {
        let f = self.f;
        let res = f.first_result(inst);
        let aty = self.value_type(arg);
        if op == UnaryOp::Trunc || op == UnaryOp::NonNull || self.c.alias[res.index()] != NONE {
            return Ok(()); // register alias, see `alias`
        }
        if whizzler_codegen::legalize::is_v128_split(f, inst) {
            // v128 -> (lo, hi) i64 halves (legalized `bitcast.i128`).
            let rn = self.value_reg(arg);
            let (lo, hi) = (f.result(inst, 0), f.result(inst, 1));
            if self.c.uses[lo.index()] > 0 {
                let rd = self.value_vreg(lo);
                self.emit(MInst::MovFromFpu { sz: FSize::D, rd, rn });
            }
            if self.c.uses[hi.index()] > 0 {
                let rd = self.value_vreg(hi);
                self.emit(MInst::VecGetHi { rd, rn });
            }
            return Ok(());
        }
        if aty == Type::V128 || ty == Type::V128 {
            return unsupported(format!("{} from {aty} to {ty}", op.name()));
        }
        let rd = self.value_vreg(res);
        let bits = ty.bits();
        let sz = size_of(ty);
        match op {
            UnaryOp::Ineg => {
                // `-(x & 1)`: bit 0 of `x`, sign-extended (`sbfx`), and
                // `-((y >> k) & 1)`: bit `k` of `y` (the mask of a
                // bit-at-a-time CRC, `(crc & 1).wrapping_neg()`: the
                // shift is then left with the `eor` that takes it as a
                // shifted operand).
                let one_bit = if bits >= 32 {
                    self.fusable(arg, inst).and_then(|d| match *f.inst(d) {
                        InstData::Binary { op: BinaryOp::Band, args: [a, b] } if self.iconst(b) == Some(1) => Some((d, a, b)),
                        InstData::Binary { op: BinaryOp::Band, args: [a, b] } if self.iconst(a) == Some(1) => Some((d, b, a)),
                        _ => None,
                    })
                } else {
                    None
                };
                if let Some((d, x, one)) = one_bit {
                    self.fuse(d);
                    self.consume(one);
                    let x = f.resolve(x);
                    let (mut src, mut lsb) = (x, 0u8);
                    if let Some(sd) = f.value_inst(x)
                        && self.c.inst_block[sd.index()] == self.c.inst_block[inst.index()]
                        && !self.c.fused[sd.index()]
                        && self.c.alias[x.index()] == NONE
                        && let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [y, k] } = *f.inst(sd)
                        && let Some(k) = self.iconst(k)
                        && k > 0
                        && k < bits as u64
                    {
                        // This use moves from the shift's result to its
                        // operand.
                        self.consume(x);
                        let y = f.resolve(y);
                        self.c.uses[y.index()] += 1;
                        (src, lsb) = (y, k as u8);
                    }
                    let rn = self.value_reg(src);
                    self.emit(MInst::Bfm { signed: true, sz, rd, rn, immr: lsb, imms: lsb });
                } else {
                    let rn = self.value_reg(arg);
                    self.emit(MInst::AluRRR { op: AluOp::Sub, sz, rd, rn: zero_reg(), rm: rn });
                }
            }
            UnaryOp::Bnot => {
                let rn = self.value_reg(arg);
                self.emit(MInst::AluRRR { op: AluOp::Orn, sz, rd, rn: zero_reg(), rm: rn });
            }
            UnaryOp::Clz => {
                if bits >= 32 {
                    let rn = self.value_reg(arg);
                    self.emit(MInst::BitRR { op: BitOp::Clz, sz, rd, rn });
                } else {
                    let t = self.extend_to_32(arg, false);
                    let c = self.new_int();
                    self.emit(MInst::BitRR { op: BitOp::Clz, sz: Size::W, rd: c, rn: t });
                    self.emit(MInst::AluRRImm12 { op: AluOp::Sub, sz: Size::W, rd, rn: c, imm: (32 - bits) as u16, lsl12: false });
                }
            }
            UnaryOp::Ctz => {
                let rn = self.value_reg(arg);
                let src = if bits >= 32 {
                    rn
                } else {
                    let t = self.new_int();
                    let b = logical_imm(1u64 << bits, 32).unwrap();
                    self.emit(MInst::AluRRImmLogic { op: AluOp::Orr, sz: Size::W, rd: t, rn, bits: b });
                    t
                };
                let rsz = if bits == 64 { Size::X } else { Size::W };
                let t = self.new_int();
                self.emit(MInst::BitRR { op: BitOp::Rbit, sz: rsz, rd: t, rn: src });
                self.emit(MInst::BitRR { op: BitOp::Clz, sz: rsz, rd, rn: t });
            }
            UnaryOp::Popcnt => {
                let src = if bits >= 32 { self.value_reg(arg) } else { self.extend_to_32(arg, false) };
                let fsz = if bits == 64 { FSize::D } else { FSize::S };
                let t1 = self.new_vreg(RegClass::Float);
                let t2 = self.new_vreg(RegClass::Float);
                let t3 = self.new_vreg(RegClass::Float);
                self.emit(MInst::MovToFpu { sz: fsz, rd: t1, rn: src });
                self.emit(MInst::VecCnt { rd: t2, rn: t1 });
                self.emit(MInst::VecAddv { rd: t3, rn: t2 });
                self.emit(MInst::MovFromFpu { sz: FSize::S, rd, rn: t3 });
            }
            UnaryOp::Bswap => {
                let rn = self.value_reg(arg);
                match bits {
                    64 => self.emit(MInst::BitRR { op: BitOp::Rev, sz: Size::X, rd, rn }),
                    32 => self.emit(MInst::BitRR { op: BitOp::Rev, sz: Size::W, rd, rn }),
                    16 => self.emit(MInst::BitRR { op: BitOp::Rev16, sz: Size::W, rd, rn }),
                    _ => self.emit(MInst::Mov { rd, rm: rn }),
                }
            }
            UnaryOp::Bitrev => {
                let rn = self.value_reg(arg);
                if bits >= 32 {
                    self.emit(MInst::BitRR { op: BitOp::Rbit, sz, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::BitRR { op: BitOp::Rbit, sz: Size::W, rd: t, rn });
                    self.emit(MInst::Bfm { signed: false, sz: Size::W, rd, rn: t, immr: (32 - bits) as u8, imms: 31 });
                }
            }
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                let fb = aty.bits();
                // Extending loads.
                if let Some(d) = self.fusable(arg, inst)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *f.inst(d)
                {
                    let lop = match (lty, signed, bits) {
                        (Type::I8, false, _) => Some(LoadOp::U8),
                        (Type::I16, false, _) => Some(LoadOp::U16),
                        (Type::I32, false, _) => Some(LoadOp::U32),
                        (Type::I8, true, 64) => Some(LoadOp::S8X),
                        (Type::I8, true, _) => Some(LoadOp::S8W),
                        (Type::I16, true, 64) => Some(LoadOp::S16X),
                        (Type::I16, true, _) => Some(LoadOp::S16W),
                        (Type::I32, true, _) => Some(LoadOp::S32),
                        _ => None,
                    };
                    if let Some(lop) = lop {
                        self.fuse(d);
                        let mem = self.amode(addr, offset as i64, lty.bytes(), d);
                        self.emit(MInst::Load { op: lop, rd, mem });
                        return Ok(());
                    }
                }
                if !signed && self.known_zext(arg) {
                    let rn = self.value_reg(arg);
                    self.emit(MInst::Mov { rd, rm: rn });
                } else if !signed && fb == 32 {
                    let rn = self.value_reg(arg);
                    self.emit(MInst::AluRRR { op: AluOp::Orr, sz: Size::W, rd, rn: zero_reg(), rm: rn });
                } else if signed || self.narrow_field(arg, Some(rd)).is_none() {
                    let rn = self.value_reg(arg);
                    let esz = if signed && bits == 64 { Size::X } else { Size::W };
                    self.emit(MInst::Bfm { signed, sz: esz, rd, rn, immr: 0, imms: (fb - 1) as u8 });
                }
            }
            UnaryOp::Trunc | UnaryOp::NonNull => unreachable!(),
            UnaryOp::Fneg
            | UnaryOp::Fabs
            | UnaryOp::Sqrt
            | UnaryOp::Floor
            | UnaryOp::Ceil
            | UnaryOp::FTrunc
            | UnaryOp::Nearest
            | UnaryOp::Round => {
                let fop = match op {
                    UnaryOp::Fneg => FpuOp1::Neg,
                    UnaryOp::Fabs => FpuOp1::Abs,
                    UnaryOp::Sqrt => FpuOp1::Sqrt,
                    UnaryOp::Floor => FpuOp1::RintM,
                    UnaryOp::Ceil => FpuOp1::RintP,
                    UnaryOp::FTrunc => FpuOp1::RintZ,
                    UnaryOp::Nearest => FpuOp1::RintN,
                    _ => FpuOp1::RintA,
                };
                let rn = self.value_reg(arg);
                self.emit(MInst::FpuRR { op: fop, sz: fsize(ty), rd, rn });
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let rn = if fb < 32 { self.extend_to_32(arg, signed) } else { self.value_reg(arg) };
                let isz = if fb == 64 { Size::X } else { Size::W };
                self.emit(MInst::IntToFpu { signed, isz, fsz: fsize(ty), rd, rn });
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                let signed = op == UnaryOp::FToSSat;
                let rn = self.value_reg(arg);
                let fsz = fsize(aty);
                if bits >= 32 {
                    self.emit(MInst::FpuToInt { signed, isz: sz, fsz, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::FpuToInt { signed, isz: Size::W, fsz, rd: t, rn });
                    if signed {
                        let hi = (1u64 << (bits - 1)) - 1;
                        let lo = (-(1i64 << (bits - 1))) as u64 & 0xffff_ffff;
                        let chi = self.load_const(Size::W, hi);
                        let t1 = self.new_int();
                        self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::W, rd: zero_reg(), rn: t, rm: chi });
                        self.emit(MInst::CSel { op: CselOp::Csel, sz: Size::W, cond: Cond::Lt, rd: t1, rn: t, rm: chi });
                        let clo = self.load_const(Size::W, lo);
                        self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::W, rd: zero_reg(), rn: t1, rm: clo });
                        self.emit(MInst::CSel { op: CselOp::Csel, sz: Size::W, cond: Cond::Gt, rd, rn: t1, rm: clo });
                    } else {
                        let m = self.load_const(Size::W, (1u64 << bits) - 1);
                        self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::W, rd: zero_reg(), rn: t, rm: m });
                        self.emit(MInst::CSel { op: CselOp::Csel, sz: Size::W, cond: Cond::Lo, rd, rn: t, rm: m });
                    }
                }
            }
            UnaryOp::FPromote => {
                let rn = self.value_reg(arg);
                self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(fsize(ty)), sz: fsize(aty), rd, rn });
            }
            UnaryOp::FDemote => {
                let rn = self.value_reg(arg);
                self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(fsize(ty)), sz: fsize(aty), rd, rn });
            }
            UnaryOp::Bitcast => {
                // The bits of a value read from memory (`f64::to_bits` of a
                // field, in every `total_cmp`): read them into the other
                // kind of register, instead of a load and a move between
                // the two.
                if ty.is_int() != aty.is_int()
                    && matches!(ty, Type::I32 | Type::I64 | Type::F16 | Type::F32 | Type::F64)
                    && let Some(d) = self.fusable(arg, inst)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *f.inst(d)
                    && lty == aty
                    && lty.bytes() == ty.bytes()
                {
                    self.fuse(d);
                    let mem = self.amode(addr, offset as i64, lty.bytes(), d);
                    self.emit(MInst::Load { op: load_op(ty), rd, mem });
                    return Ok(());
                }
                let rn = self.value_reg(arg);
                if ty.is_float() {
                    self.emit(MInst::MovToFpu { sz: fsize(ty), rd, rn });
                } else {
                    self.emit(MInst::MovFromFpu { sz: fsize(aty), rd, rn });
                }
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ binary

    fn lower_binary(&mut self, inst: Inst, op: BinaryOp, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.value_type(a);
        let rd = self.value_vreg(f.first_result(inst));
        if whizzler_codegen::legalize::is_v128_concat(f, inst) {
            // (lo, hi) i64 halves -> v128 (legalized `bitcast.v128`).
            let half = |me: &mut Self, v: Value| {
                if me.iconst(v) == Some(0) {
                    me.consume(v);
                    zero_reg()
                } else {
                    me.value_reg(v)
                }
            };
            let lo = half(self, a);
            let hi = half(self, b);
            self.emit(MInst::VecFromHalves { rd, lo, hi });
            return Ok(());
        }
        if ty == Type::V128 {
            return unsupported(format!("{} on v128", op.name()));
        }
        let bits = ty.bits();
        let sz = size_of(ty);
        match op {
            BinaryOp::Iadd | BinaryOp::Isub => self.lower_addsub(inst, op == BinaryOp::Iadd, rd, a, b, ty),
            BinaryOp::Imul => {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(c) = self.iconst(y)
                        && c.is_power_of_two()
                    {
                        let k = c.trailing_zeros();
                        self.consume(y);
                        let rn = self.value_reg(x);
                        let size = sz.bits();
                        self.emit(MInst::Bfm {
                            signed: false,
                            sz,
                            rd,
                            rn,
                            immr: ((size - k) % size) as u8,
                            imms: (size - 1 - k) as u8,
                        });
                        return Ok(());
                    }
                }
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz, rd, rn, rm, ra: zero_reg() });
            }
            BinaryOp::Smulhi | BinaryOp::Umulhi => {
                let signed = op == BinaryOp::Smulhi;
                match bits {
                    64 => {
                        let rn = self.value_reg(a);
                        let rm = self.value_reg(b);
                        let o = if signed { AluOp::Smulh } else { AluOp::Umulh };
                        self.emit(MInst::AluRRR { op: o, sz: Size::X, rd, rn, rm });
                    }
                    32 => {
                        let rn = self.value_reg(a);
                        let rm = self.value_reg(b);
                        let t = self.new_int();
                        let o = if signed { Alu3Op::Smaddl } else { Alu3Op::Umaddl };
                        self.emit(MInst::AluRRRR { op: o, sz: Size::X, rd: t, rn, rm, ra: zero_reg() });
                        self.emit(MInst::Bfm { signed, sz: Size::X, rd, rn: t, immr: 32, imms: 63 });
                    }
                    _ => {
                        let rn = self.extend_to_32(a, signed);
                        let rm = self.extend_to_32(b, signed);
                        let t = self.new_int();
                        self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::W, rd: t, rn, rm, ra: zero_reg() });
                        self.emit(MInst::Bfm { signed, sz: Size::W, rd, rn: t, immr: bits as u8, imms: 31 });
                    }
                }
            }
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem => {
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let (rn, rm) = if bits < 32 {
                    (self.extend_to_32(a, signed), self.extend_to_32(b, signed))
                } else {
                    (self.value_reg(a), self.value_reg(b))
                };
                let dop = if signed { AluOp::Sdiv } else { AluOp::Udiv };
                if matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv) {
                    self.emit(MInst::AluRRR { op: dop, sz, rd, rn, rm });
                } else {
                    let q = self.new_int();
                    self.emit(MInst::AluRRR { op: dop, sz, rd: q, rn, rm });
                    self.emit(MInst::AluRRRR { op: Alu3Op::Msub, sz, rd, rn: q, rm, ra: rn });
                }
            }
            BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => self.lower_logic(inst, op, rd, a, b, ty),
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                self.lower_shift(inst, op, rd, a, b, ty)
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                let signed = matches!(op, BinaryOp::Smin | BinaryOp::Smax);
                let cond = match op {
                    BinaryOp::Smin => Cond::Lt,
                    BinaryOp::Smax => Cond::Gt,
                    BinaryOp::Umin => Cond::Lo,
                    _ => Cond::Hi,
                };
                // Against 0, 1 or all ones (`len.max(1)`, `x.max(0)`): the
                // constant comes from the zero register, with no move for
                // it: `cmp x, #k; csel/csinc/csinv rd, x, zr, cc` picks `x`
                // or 0, 0 + 1, !0. (Both operations are symmetric: the
                // constant may be either operand. `cmn x, #1` sets the flags
                // of `cmp x, #-1`, see `overflow_imm`.)
                if matches!(bits, 32 | 64)
                    && let (x, k) = if self.iconst(b).is_some() { (a, b) } else { (b, a) }
                    && self.iconst(x).is_none()
                    && let Some(c) = self.iconst(k)
                    && let Some(sel) = match c {
                        0 => Some(CselOp::Csel),
                        1 => Some(CselOp::Csinc),
                        _ if c == ty.mask() => Some(CselOp::Csinv),
                        _ => None,
                    }
                {
                    self.consume(k);
                    let rn = self.value_reg(x);
                    let (o, imm) = if sel == CselOp::Csinv { (AluOp::Adds, 1) } else { (AluOp::Subs, c as u16) };
                    self.emit(MInst::AluRRImm12 { op: o, sz, rd: zero_reg(), rn, imm, lsl12: false });
                    self.emit(MInst::CSel { op: sel, sz, cond, rd, rn, rm: zero_reg() });
                    return Ok(());
                }
                let (rn, rm) = if bits < 32 {
                    (self.extend_to_32(a, signed), self.extend_to_32(b, signed))
                } else {
                    (self.value_reg(a), self.value_reg(b))
                };
                self.emit(MInst::AluRRR { op: AluOp::Subs, sz, rd: zero_reg(), rn, rm });
                self.emit(MInst::CSel { op: CselOp::Csel, sz, cond, rd, rn, rm });
            }
            BinaryOp::Fadd
            | BinaryOp::Fsub
            | BinaryOp::Fmul
            | BinaryOp::Fdiv
            | BinaryOp::Fmin
            | BinaryOp::Fmax => {
                // x * lane 1 of a vector: fmul by element, reading the lane
                // in place (no `mov d, v[1]`, even when the lane has other
                // users: the extract dies when all of them fold).
                if op == BinaryOp::Fmul && ty == Type::F64 {
                    for (x, s) in [(a, b), (b, a)] {
                        let s = f.resolve(s);
                        if let Some(d) = f.value_inst(s)
                            && let InstData::ExtractLane { shape: VecShape::F64x2, lane: 1, arg: w } = *f.inst(d)
                            && self.c.inst_block[d.index()] == self.c.inst_block[inst.index()]
                            && !self.c.fused[d.index()]
                            && f.resolve(x) != s
                        {
                            self.consume(s);
                            let w = f.resolve(w);
                            self.c.uses[w.index()] += 1;
                            let rm = self.value_reg(w);
                            let rn = self.value_reg(x);
                            self.emit(MInst::VecFmulElem { rd, rn, rm, lane: 1, scalar: true });
                            return Ok(());
                        }
                    }
                }
                let fop = match op {
                    BinaryOp::Fadd => FpuOp2::Add,
                    BinaryOp::Fsub => FpuOp2::Sub,
                    BinaryOp::Fmul => FpuOp2::Mul,
                    BinaryOp::Fdiv => FpuOp2::Div,
                    BinaryOp::Fmin => FpuOp2::MinNm,
                    _ => FpuOp2::MaxNm,
                };
                let (rn, rm) = if matches!(op, BinaryOp::Fmin | BinaryOp::Fmax) && f.resolve(a) != f.resolve(b) {
                    // Rust's min/max ignore signaling NaNs too; fminnm
                    // returns NaN for them: quiet such operands first.
                    let q = |me: &mut Self, v: Value| {
                        let r = me.value_reg(v);
                        if me.never_snan(v, None) {
                            return r;
                        }
                        let t = me.new_vreg(RegClass::Float);
                        me.emit(MInst::FpuRRR { op: FpuOp2::MinNm, sz: fsize(ty), rd: t, rn: r, rm: r });
                        t
                    };
                    (q(self, a), q(self, b))
                } else {
                    (self.value_reg(a), self.value_reg(b))
                };
                self.emit(MInst::FpuRRR { op: fop, sz: fsize(ty), rd, rn, rm });
            }
            BinaryOp::Fcopysign => {
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                self.emit(MInst::FCopysign { sz: fsize(ty), rd, rn, rm });
            }
            BinaryOp::Sqdmulh | BinaryOp::Sqrdmulh | BinaryOp::Swizzle => {
                return unsupported(format!("scalar {}", op.name()));
            }
        }
        Ok(())
    }

    fn lower_addsub(&mut self, inst: Inst, is_add: bool, rd: Reg, a: Value, b: Value, ty: Type) {
        let bits = ty.bits();
        let sz = size_of(ty);
        let (mut a, mut b) = (a, b);
        if is_add && self.iconst(a).is_some() && self.iconst(b).is_none() {
            std::mem::swap(&mut a, &mut b);
        }
        // Immediate forms.
        if let Some(c) = self.iconst(b) {
            if c == 0 && (bits != 32 || self.known_zext(a)) {
                self.consume(b);
                let rm = self.value_reg(a);
                self.emit(MInst::Mov { rd, rm });
                return;
            }
            let cv = sext_bits(c, bits.min(64));
            let cv = if bits == 32 { cv as i32 as i64 } else { cv };
            let (pos, mag) = if self.c.range_sub[inst.index()] {
                (false, (1u64 << bits) - cv.unsigned_abs())
            } else if cv >= 0 {
                (is_add, cv as u64)
            } else {
                (!is_add, cv.unsigned_abs())
            };
            if let Some((imm, lsl12)) = imm12(mag) {
                self.consume(b);
                let rn = self.value_reg(a);
                let op = if pos { AluOp::Add } else { AluOp::Sub };
                self.emit(MInst::AluRRImm12 { op, sz, rd, rn, imm, lsl12 });
                return;
            }
            // A single-use large addend takes two immediate operations,
            // rather than two constant moves and a register operation.
            if mag < (1 << 24) && const_cost(c, sz) > 1 && !self.is_hoisted(b) && self.fusable(b, inst).is_some() {
                self.consume(b);
                let rn = self.value_reg(a);
                let tmp = self.new_int();
                let op = if pos { AluOp::Add } else { AluOp::Sub };
                self.emit(MInst::AluRRImm12 { op, sz, rd: tmp, rn, imm: (mag >> 12) as u16, lsl12: true });
                self.emit(MInst::AluRRImm12 { op, sz, rd, rn: tmp, imm: (mag & 4095) as u16, lsl12: false });
                return;
            }
            // Adding or subtracting the sign bit flips it: the carry out of
            // the top bit is dropped, and `-2^(bits-1)` is `2^(bits-1)`
            // modulo `2^bits`. The niche decode of an enum whose tag is a
            // capacity (`tag - 0x8000_0000_0000_0000`) is one `eor`, not
            // `mov #0x8000..; add`.
            if matches!(bits, 32 | 64)
                && c == 1u64 << (bits - 1)
                && let Some(m) = logical_imm(c, bits)
            {
                self.consume(b);
                let rn = self.value_reg(a);
                self.emit(MInst::AluRRImmLogic { op: AluOp::Eor, sz, rd, rn, bits: m });
                return;
            }
        }
        // Conditional increment: x + uext(c) is cinc. A compare folds in, or
        // is made again here when all its uses set the flags themselves
        // (`n += c as usize` next to `if c { a } else { b }`: one compare
        // for `csel; cinc`, no `cset`); an overflow operation moves here
        // (the carry into the high half of an `i128` sum: `adds; cinc`).
        if is_add {
            for &(x, y) in &[(a, b), (b, a)] {
                let Some(d) = self.fusable(y, inst) else { continue };
                let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *self.f.inst(d) else { continue };
                if let Some(o) = self.overflow_flag_at(arg, inst) {
                    self.fuse(d);
                    let rn = self.value_reg(x);
                    let cond = self.overflow_flags(o);
                    self.emit(MInst::CSel { op: CselOp::Csinc, sz, cond: cond.invert(), rd, rn, rm: rn });
                    return;
                }
                let folds = self.fusable(arg, d).is_some_and(|c| matches!(self.f.inst(c), InstData::Icmp { .. } | InstData::Fcmp { .. }));
                if folds || self.recomparable(arg, d) {
                    self.fuse(d);
                    let rn = self.value_reg(x);
                    let cond = self.cond_flags(arg, d);
                    self.emit(MInst::CSel { op: CselOp::Csinc, sz, cond: cond.invert(), rd, rn, rm: rn });
                    return;
                }
            }
        }
        // Three-way comparison, `(x > y) - (x < y)`: one compare, `cset gt`,
        // and -1 where less (`csinv`).
        if !is_add && let Some((x, y, cc)) = self.three_way(a, b, inst) {
            // `exact`: the `<` below is read off the same flags.
            let gt = self.emit_icmp_flags(cc, x, y, None, true);
            // The condition of `x < y` on the same flags.
            let lt = match gt {
                Cond::Gt => Cond::Lt,
                Cond::Lt => Cond::Gt,
                Cond::Hi => Cond::Lo,
                Cond::Lo => Cond::Hi,
                c => unreachable!("three-way compare on {c:?}"),
            };
            let t = self.new_int();
            self.cset(t, gt);
            self.emit(MInst::CSel { op: CselOp::Csinv, sz, cond: lt.invert(), rd, rn: t, rm: zero_reg() });
            return;
        }
        // Negation: 0 - x.
        if !is_add && self.iconst(a) == Some(0) {
            self.consume(a);
            if let Some((rm, shift, amt)) = self.shifted_operand(b, inst, ty) {
                self.emit(MInst::AluRRRShift { op: AluOp::Sub, sz, rd, rn: zero_reg(), rm, shift, amt });
            } else {
                let rm = self.value_reg(b);
                self.emit(MInst::AluRRR { op: AluOp::Sub, sz, rd, rn: zero_reg(), rm });
            }
            return;
        }
        // Multiply-add / multiply-subtract (including widening 32x32 -> 64).
        let cands: &[(Value, Value)] = if is_add { &[(b, a), (a, b)] } else { &[(b, a)] };
        for &(m, other) in cands {
            if let Some(d) = self.fusable(m, inst)
                && let InstData::Binary { op: BinaryOp::Imul, args } = *self.f.inst(d)
            {
                self.fuse(d);
                if sz == Size::X {
                    let wide32 = |v: Value| -> Option<(Inst, Value, bool)> {
                        let di = self.fusable(v, d)?;
                        match *self.f.inst(di) {
                            InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } if self.value_type(arg) == Type::I32 => {
                                Some((di, arg, op == UnaryOp::Sext))
                            }
                            _ => None,
                        }
                    };
                    if let (Some((dx, ax, sx)), Some((dy, ay, sy))) = (wide32(args[0]), wide32(args[1]))
                        && sx == sy
                    {
                        self.fuse(dx);
                        self.fuse(dy);
                        let rn = self.value_reg(ax);
                        let rm = self.value_reg(ay);
                        let ra = self.value_reg(other);
                        let op = match (is_add, sx) {
                            (true, true) => Alu3Op::Smaddl,
                            (true, false) => Alu3Op::Umaddl,
                            (false, true) => Alu3Op::Smsubl,
                            (false, false) => Alu3Op::Umsubl,
                        };
                        self.emit(MInst::AluRRRR { op, sz: Size::X, rd, rn, rm, ra });
                        return;
                    }
                }
                // `base + (-i) * size` (what `ptr.sub(i)` is for an
                // element that is not a power of two: a hash table's
                // bucket) subtracts the product: no negation to make.
                let (x, y, negated) = self.negated_factor(d, args);
                let rn = self.value_reg(x);
                let rm = self.value_reg(y);
                let ra = self.value_reg(other);
                let op = if is_add != negated { Alu3Op::Madd } else { Alu3Op::Msub };
                self.emit(MInst::AluRRRR { op, sz, rd, rn, rm, ra });
                return;
            }
        }
        let op = if is_add { AluOp::Add } else { AluOp::Sub };
        // Shifted second operand.
        let cands: &[(Value, Value)] = if is_add { &[(a, b), (b, a)] } else { &[(a, b)] };
        for &(x, y) in cands {
            if let Some(shift) = self.fusable(y, inst)
                && let InstData::Binary { op: BinaryOp::Ishl, args: [index, amount] } = *self.f.inst(shift)
                && let Some(k) = self.iconst(amount)
            {
                let amt = (k & u64::from(bits - 1)) as u8;
                // Negation commutes with a left shift in modular arithmetic.
                if let Some(neg) = self.fusable(index, shift)
                    && let InstData::Unary { op: UnaryOp::Ineg, arg, .. } = *self.f.inst(neg)
                {
                    self.fuse(shift);
                    self.fuse(neg);
                    self.consume(amount);
                    let rn = self.value_reg(x);
                    let rm = self.value_reg(arg);
                    let op = if is_add { AluOp::Sub } else { AluOp::Add };
                    self.emit(MInst::AluRRRShift { op, sz, rd, rn, rm, shift: ShiftOp::Lsl, amt });
                    return;
                }
                if bits >= 32 && amt <= 4 && let Some((extension, arg, ext)) = self.extended_operand(index, shift) {
                    self.fuse(shift);
                    self.fuse(extension);
                    self.consume(amount);
                    let rn = self.value_reg(x);
                    let rm = self.value_reg(arg);
                    self.emit(MInst::AluRRRExt { op, sz, rd, rn, rm, ext, amt });
                    return;
                }
            }
            if let Some((rm, shift, amt)) = self.shifted_operand(y, inst, ty) {
                let rn = self.value_reg(x);
                self.emit(MInst::AluRRRShift { op, sz, rd, rn, rm, shift, amt });
                return;
            }
        }
        // Extended second operand.
        if bits >= 32 {
            for &(x, y) in cands {
                if let Some((d, arg, ext)) = self.extended_operand(y, inst) {
                    self.fuse(d);
                    let rn = self.value_reg(x);
                    let rm = self.value_reg(arg);
                    self.emit(MInst::AluRRRExt { op, sz, rd, rn, rm, ext, amt: 0 });
                    return;
                }
            }
        }
        let rn = self.value_reg(a);
        let rm = self.value_reg(b);
        self.emit(MInst::AluRRR { op, sz, rd, rn, rm });
    }

    /// `a - b` at `user` is `(x > y) - (x < y)`, with both compares (each
    /// possibly zero-extended) only used here: fuses them and returns `x`,
    /// `y` and the greater-than condition.
    fn three_way(&mut self, a: Value, b: Value, user: Inst) -> Option<(Value, Value, IntCC)> {
        let f = self.f;
        // (the compare, the extension between it and `user`)
        let peel = |me: &Self, v: Value| -> Option<(Inst, Option<Inst>)> {
            let d = me.fusable(v, user)?;
            match *f.inst(d) {
                InstData::Icmp { .. } => Some((d, None)),
                InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
                    let i = me.fusable(arg, d)?;
                    matches!(f.inst(i), InstData::Icmp { .. }).then_some((i, Some(d)))
                }
                _ => None,
            }
        };
        let (ia, ua) = peel(self, a)?;
        let (ib, ub) = peel(self, b)?;
        let (InstData::Icmp { cc: ca, args: [x1, y1] }, InstData::Icmp { cc: cb, args: [x2, y2] }) = (*f.inst(ia), *f.inst(ib)) else {
            return None;
        };
        // `y < x` is `x > y`.
        let (x1, y1, ca) = if matches!(ca, IntCC::Slt | IntCC::Ult) { (y1, x1, ca.swap()) } else { (x1, y1, ca) };
        let (rx1, ry1, rx2, ry2) = (f.resolve(x1), f.resolve(y1), f.resolve(x2), f.resolve(y2));
        let cb = if (rx1, ry1) == (rx2, ry2) {
            cb
        } else if (rx1, ry1) == (ry2, rx2) {
            cb.swap()
        } else {
            return None;
        };
        if !matches!((ca, cb), (IntCC::Sgt, IntCC::Slt) | (IntCC::Ugt, IntCC::Ult)) {
            return None;
        }
        for d in [Some(ia), Some(ib), ua, ub].into_iter().flatten() {
            self.fuse(d);
        }
        // The second compare's operands are not read again.
        self.consume(x2);
        self.consume(y2);
        Some((x1, y1, ca))
    }

    /// Bits that may be set in the whole register, including any implicit
    /// zero-extension by a narrow load or compare.
    fn possible_int_bits(&self, v: Value, depth: u8) -> Option<u64> {
        let v = self.f.resolve(v);
        let ValueDef::Result(i, result) = self.f.value_def(v) else { return None };
        match *self.f.inst(i) {
            InstData::Icmp { .. } | InstData::Fcmp { .. } => Some(1),
            InstData::Overflow { .. } if result == 1 => Some(1),
            InstData::Load { ty, .. } if ty.is_int() => Some(ty.mask()),
            InstData::Iconst { .. } => self.iconst(v),
            InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
                let mask = self.value_type(arg).mask();
                Some(if depth == 0 { mask } else { self.possible_int_bits(arg, depth - 1).unwrap_or(mask) & mask })
            }
            InstData::Binary { op: BinaryOp::Band, args: [a, b] } => self.iconst(a).or_else(|| self.iconst(b)),
            InstData::Binary { op: BinaryOp::Ushr, args: [a, b] } => {
                let k = self.iconst(b)? & (self.value_type(v).bits() as u64 - 1);
                let mask = self.value_type(v).mask();
                let hi = if depth == 0 { mask } else { self.possible_int_bits(a, depth - 1).unwrap_or(mask) & mask };
                Some(hi >> k)
            }
            _ => None,
        }
    }

    fn lower_logic(&mut self, inst: Inst, op: BinaryOp, rd: Reg, a: Value, b: Value, ty: Type) {
        if let Some(c) = self.boolean_compare_flags(inst) {
            self.cset(rd, c);
            return;
        }
        let sz = size_of(ty);
        if self.crc && op == BinaryOp::Bxor && ty == Type::I32 && self.lower_crc_byte(rd, a, b) {
            return;
        }
        // Two-source `extr` and destructive bitfield insert (`bfi` / `bfxil`).
        if op == BinaryOp::Bor && ty.bits() >= 32 {
            let bits = ty.bits();
            let full_mask = ty.mask();
            for (x, y) in [(a, b), (b, a)] {
                // `(hi << (W - k)) | (lo >> k)` -> `extr rd, hi, lo, #k`
                if let Some(dx) = self.fusable(x, inst)
                    && let Some(dy) = self.fusable(y, inst)
                    && let InstData::Binary { op: BinaryOp::Ishl, args: [hi, c1] } = *self.f.inst(dx)
                    && let InstData::Binary { op: BinaryOp::Ushr, args: [lo, c2] } = *self.f.inst(dy)
                    && let (Some(k1), Some(k2)) = (self.iconst(c1), self.iconst(c2))
                {
                    let k1 = (k1 & (bits as u64 - 1)) as u32;
                    let k2 = (k2 & (bits as u64 - 1)) as u32;
                    if k1 > 0 && k2 > 0 && k1 + k2 == bits {
                        self.fuse(dx);
                        self.fuse(dy);
                        self.consume(c1);
                        self.consume(c2);
                        let rn = self.value_reg(hi);
                        let rm = self.value_reg(lo);
                        self.emit(MInst::Extr { sz, rd, rn, rm, lsb: k2 as u8 });
                        return;
                    }
                }
                // `(base & ~mask) | ((src & low_mask) << lsb)` -> `bfi` / `bfxil`
                // Also peel a single-use `uext` wrapping a narrow `and` (e.g.
                // UTF-8 `(ch << 6) | (byte & 0x3f) as u32` -> `bfi`).
                let band_x = if let Some(dx) = self.fusable(x, inst) {
                    match *self.f.inst(dx) {
                        InstData::Binary { op: BinaryOp::Band, args: [p, q] } => Some((dx, None, p, q, full_mask)),
                        InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
                            if let Some(db) = self.fusable(arg, dx)
                                && let InstData::Binary { op: BinaryOp::Band, args: [p, q] } = *self.f.inst(db)
                            {
                                Some((db, Some(dx), p, q, self.value_type(arg).mask()))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((dx, uext_x, p, q, arg_mask)) = band_x {
                    for (base, mask_v) in [(p, q), (q, p)] {
                        let Some(raw_clear) = self.iconst(mask_v) else { continue };
                        let clear_mask = raw_clear & arg_mask;
                        if self.iconst(base).is_some() {
                            continue;
                        }
                        let ins_mask = (!clear_mask) & full_mask;
                        if ins_mask == 0 || ins_mask == full_mask {
                            continue;
                        }
                        let lsb = ins_mask.trailing_zeros();
                        let field_mask = ins_mask >> lsb;
                        if field_mask & field_mask.wrapping_add(1) != 0 {
                            continue;
                        }
                        let width = field_mask.trailing_ones();
                        if lsb > 0 {
                            if let Some(dy) = self.fusable(y, inst)
                                && let InstData::Binary { op: BinaryOp::Ishl, args: [val, k_v] } = *self.f.inst(dy)
                                && self.iconst(k_v).map(|k| (k & (bits as u64 - 1)) as u32) == Some(lsb)
                            {
                                let mut src_val = None;
                                let mut extra_fuse: Option<(Inst, Option<Value>)> = None;
                                if lsb + width == bits {
                                    src_val = Some(val);
                                } else if let Some(du) = self.fusable(val, dy) {
                                    match *self.f.inst(du) {
                                        InstData::Unary { op: UnaryOp::Uext, arg, .. } if self.value_type(arg).bits() == width => {
                                            src_val = Some(arg);
                                            extra_fuse = Some((du, None));
                                        }
                                        InstData::Binary { op: BinaryOp::Band, args: [u, v] } => {
                                            if self.iconst(v) == Some(field_mask) {
                                                src_val = Some(u);
                                                extra_fuse = Some((du, Some(v)));
                                            } else if self.iconst(u) == Some(field_mask) {
                                                src_val = Some(v);
                                                extra_fuse = Some((du, Some(u)));
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                if src_val.is_none()
                                    && self.possible_int_bits(val, 3).is_some_and(|b| b & !field_mask == 0)
                                {
                                    src_val = Some(val);
                                }
                                if let Some(sv) = src_val {
                                    if let Some(du) = uext_x {
                                        self.fuse(du);
                                    }
                                    self.fuse(dx);
                                    self.consume(mask_v);
                                    self.fuse(dy);
                                    self.consume(k_v);
                                    if let Some((du, ec)) = extra_fuse {
                                        self.fuse(du);
                                        if let Some(ec) = ec {
                                            self.consume(ec);
                                        }
                                    }
                                    let base_r = self.value_reg(base);
                                    let src_r = self.value_reg(sv);
                                    self.emit(MInst::BfmInsert {
                                        sz,
                                        rd,
                                        base: base_r,
                                        src: src_r,
                                        immr: ((bits - lsb) % bits) as u8,
                                        imms: (width - 1) as u8,
                                    });
                                    return;
                                }
                            }
                        } else if uext_x.is_none() {
                            // `lsb == 0`: `bfxil rd, src, #src_lsb, #width`
                            let mut matched: Option<(Value, u8, u8, Option<(Inst, Option<Value>)>)> = None;
                            if let Some(dy) = self.fusable(y, inst) {
                                match *self.f.inst(dy) {
                                    InstData::Binary { op: BinaryOp::Ushr, args: [raw, k_v] } => {
                                        if let Some(k) = self.iconst(k_v) {
                                            let k = (k & (bits as u64 - 1)) as u32;
                                            if k > 0
                                                && k + width <= bits
                                                && (k + width == bits
                                                    || self.possible_int_bits(y, 3).is_some_and(|b| b & !field_mask == 0))
                                            {
                                                matched = Some((raw, k as u8, (k + width - 1) as u8, Some((dy, Some(k_v)))));
                                            }
                                        }
                                    }
                                    InstData::Unary { op: UnaryOp::Uext, arg, .. } if self.value_type(arg).bits() == width => {
                                        matched = Some((arg, 0, (width - 1) as u8, Some((dy, None))));
                                    }
                                    InstData::Binary { op: BinaryOp::Band, args: [u, v] } => {
                                        if self.iconst(v) == Some(field_mask) {
                                            matched = Some((u, 0, (width - 1) as u8, Some((dy, Some(v)))));
                                        } else if self.iconst(u) == Some(field_mask) {
                                            matched = Some((v, 0, (width - 1) as u8, Some((dy, Some(u)))));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if matched.is_none()
                                && self.possible_int_bits(y, 3).is_some_and(|b| b & !field_mask == 0)
                            {
                                matched = Some((y, 0, (width - 1) as u8, None));
                            }
                            if let Some((sv, immr, imms, fuse_y)) = matched {
                                self.fuse(dx);
                                self.consume(mask_v);
                                if let Some((dy, ec)) = fuse_y {
                                    self.fuse(dy);
                                    if let Some(ec) = ec {
                                        self.consume(ec);
                                    }
                                }
                                let base_r = self.value_reg(base);
                                let src_r = self.value_reg(sv);
                                self.emit(MInst::BfmInsert { sz, rd, base: base_r, src: src_r, immr, imms });
                                return;
                            }
                        }
                    }
                }
            }
            // `base | ((src & low_mask) << lsb)` where `base` already has
            // zeros in `[lsb, lsb + width)` (e.g. `cset` + `uxtb` + `orr lsl #8`):
            // runs after `extr` and `Band`-based `bfi` so two-source `extr` keeps
            // priority. Skip constant `base` (handled by `orr #imm` after shift)
            // and `Uext` that is already a no-op via `known_zext`.
            for (x, y) in [(a, b), (b, a)] {
                if self.iconst(x).is_some() {
                    continue;
                }
                if let Some(dy) = self.fusable(y, inst)
                    && let InstData::Binary { op: BinaryOp::Ishl, args: [val, k_v] } = *self.f.inst(dy)
                    && let Some(k) = self.iconst(k_v)
                {
                    let lsb = (k & (bits as u64 - 1)) as u32;
                    if lsb > 0 && let Some(du) = self.fusable(val, dy) {
                        let narrow_src = match *self.f.inst(du) {
                            InstData::Unary { op: UnaryOp::Uext, arg, .. } if !self.known_zext(arg) => {
                                let w = self.value_type(arg).bits();
                                (w < bits && lsb + w <= bits).then_some((arg, w, None))
                            }
                            InstData::Binary { op: BinaryOp::Band, args: [u, v] } => {
                                let find = |s: Value, mv: Value| {
                                    let m = self.iconst(mv)? & full_mask;
                                    if m != 0 && m != full_mask && (m & m.wrapping_add(1)) == 0 {
                                        let w = m.trailing_ones();
                                        (lsb + w <= bits).then_some((s, w, Some(mv)))
                                    } else {
                                        None
                                    }
                                };
                                find(u, v).or_else(|| find(v, u))
                            }
                            _ => None,
                        };
                        if let Some((sv, width, mask_v)) = narrow_src {
                            let field_mask = ((1u64 << width) - 1) << lsb;
                            if lsb + width == bits {
                                self.fuse(dy);
                                self.consume(k_v);
                                self.fuse(du);
                                if let Some(mv) = mask_v {
                                    self.consume(mv);
                                }
                                let rn = self.value_reg(x);
                                let rm = self.value_reg(sv);
                                self.emit(MInst::AluRRRShift {
                                    op: AluOp::Orr,
                                    sz,
                                    rd,
                                    rn,
                                    rm,
                                    shift: ShiftOp::Lsl,
                                    amt: lsb as u8,
                                });
                                return;
                            } else if self.c.uses[x.index()] == 1
                                && self.possible_int_bits(x, 3).is_some_and(|b| b & field_mask == 0)
                            {
                                self.fuse(dy);
                                self.consume(k_v);
                                self.fuse(du);
                                if let Some(mv) = mask_v {
                                    self.consume(mv);
                                }
                                let base_r = self.value_reg(x);
                                let src_r = self.value_reg(sv);
                                self.emit(MInst::BfmInsert {
                                    sz,
                                    rd,
                                    base: base_r,
                                    src: src_r,
                                    immr: ((bits - lsb) % bits) as u8,
                                    imms: (width - 1) as u8,
                                });
                                return;
                            }
                        }
                    }
                }
            }
        }
        if op == BinaryOp::Bxor {
            for (x, y) in [(a, b), (b, a)] {
                if self.iconst(y) == Some(1)
                    && let Some(dx) = self.fusable(x, inst)
                {
                    match *self.f.inst(dx) {
                        InstData::Icmp { cc, args } => {
                            self.consume(y);
                            self.fuse(dx);
                            let c = self.emit_icmp(cc, args[0], args[1], Some(dx));
                            self.cset(rd, c.invert());
                            return;
                        }
                        InstData::Fcmp { cc, args } => {
                            self.consume(y);
                            self.fuse(dx);
                            let c = self.emit_fcmp(cc, args[0], args[1]);
                            self.cset(rd, c.invert());
                            return;
                        }
                        _ => {}
                    }
                }
            }
        }
        let (aop, nop) = match op {
            BinaryOp::Band => (AluOp::And, AluOp::Bic),
            BinaryOp::Bor => (AluOp::Orr, AluOp::Orn),
            _ => (AluOp::Eor, AluOp::Eon),
        };
        for (x, y) in [(a, b), (b, a)] {
            if op == BinaryOp::Band
                && let Some(mask) = self.iconst(y)
                && self.possible_int_bits(x, 3).is_some_and(|bits| bits & !mask == 0)
            {
                self.consume(y);
                let rm = self.value_reg(x);
                self.emit(MInst::Mov { rd, rm });
                return;
            }
            if let Some(c) = self.iconst(y)
                && let Some(bits) = logical_imm(c, sz.bits())
            {
                self.consume(y);
                // A mask within the low word of a zero-extended word is
                // the `w` instruction on the word: no extension to make.
                if op == BinaryOp::Band
                    && ty == Type::I64
                    && c <= u32::MAX as u64
                    && let Some(d) = self.fusable(x, inst)
                    && let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *self.f.inst(d)
                    && self.value_type(arg) == Type::I32
                    && self.c.alias[self.f.resolve(x).index()] == NONE
                    && let Some(bits) = logical_imm(c, 32)
                {
                    self.fuse(d);
                    let rn = self.value_reg(arg);
                    self.emit(MInst::AluRRImmLogic { op: aop, sz: Size::W, rd, rn, bits });
                    return;
                }
                let rn = if op == BinaryOp::Band { self.reg_for_bits(x, c) } else { self.value_reg(x) };
                self.emit(MInst::AluRRImmLogic { op: aop, sz, rd, rn, bits });
                return;
            }
        }
        for (x, y) in [(a, b), (b, a)] {
            if let Some(d) = self.fusable(y, inst)
                && let InstData::Unary { op: UnaryOp::Bnot, arg, .. } = *self.f.inst(d)
            {
                self.fuse(d);
                let rn = self.logic_operand(op, x, ty);
                let rm = self.value_reg(arg);
                self.emit(MInst::AluRRR { op: nop, sz, rd, rn, rm });
                return;
            }
        }
        for (x, y) in [(a, b), (b, a)] {
            if let Some((rm, shift, amt)) = self.shifted_operand(y, inst, ty) {
                let rn = self.logic_operand(op, x, ty);
                self.emit(MInst::AluRRRShift { op: aop, sz, rd, rn, rm, shift, amt });
                return;
            }
        }
        for (x, y) in [(a, b), (b, a)] {
            if let Some((rm, amt)) = self.rotated_operand(y, inst, ty) {
                let rn = self.logic_operand(op, x, ty);
                self.emit(MInst::AluRRRShift { op: aop, sz, rd, rn, rm, shift: ShiftOp::Ror, amt });
                return;
            }
        }
        let rn = self.logic_operand(op, a, ty);
        let rm = self.logic_operand(op, b, ty);
        self.emit(MInst::AluRRR { op: aop, sz, rd, rn, rm });
    }

    /// The register of an operand of a logic op. A narrow `and` clears the
    /// bits above the type (`known_zext_base`), so a constant operand must
    /// be clean: a truncated wider constant shares the register of the
    /// wider one (`alias`), whose upper bits would survive. Materialize the
    /// masked value for every form of the `and` (plain, `bic`, shifted).
    fn logic_operand(&mut self, op: BinaryOp, v: Value, ty: Type) -> Reg {
        if op == BinaryOp::Band
            && ty.bits() < 32
            && let Some(c) = self.iconst(v)
            && self.c.alias[self.f.resolve(v).index()] != NONE
        {
            self.consume(v);
            return self.load_const(size_of(ty), c);
        }
        self.value_reg(v)
    }

    fn lower_shift(&mut self, inst: Inst, op: BinaryOp, rd: Reg, a: Value, b: Value, ty: Type) {
        let bits = ty.bits();
        let sz = size_of(ty);
        let size = sz.bits();
        if let Some(k) = self.iconst(b) {
            self.consume(b);
            let k = (k & (bits as u64 - 1)) as u32;
            let k = match op {
                BinaryOp::Rotl => (bits - k) % bits,
                _ => k,
            };
            // (x & mask) >> k extracts a bitfield when the surviving
            // mask bits form a run starting at k. Lower bits fall out.
            if op == BinaryOp::Ushr
                && let Some(d) = self.fusable(a, inst)
                && let InstData::Binary { op: BinaryOp::Band, args: [x, y] } = *self.f.inst(d)
            {
                for (src, mask) in [(x, y), (y, x)] {
                    if let Some(field) = self.iconst(mask).map(|m| m >> k)
                        && field != 0 && field & field.wrapping_add(1) == 0
                    {
                        self.fuse(d);
                        self.consume(mask);
                        let rn = self.value_reg(src);
                        self.emit(MInst::Bfm { signed: false, sz, rd, rn, immr: k as u8, imms: (k + field.trailing_ones() - 1) as u8 });
                        return;
                    }
                }
            }
            let rn = if op == BinaryOp::Ishl { self.left_shift_input(a, inst, bits, k) } else { self.value_reg(a) };
            if k == 0 {
                self.emit(MInst::Mov { rd, rm: rn });
                return;
            }
            match op {
                BinaryOp::Ishl => self.emit(MInst::Bfm {
                    signed: false,
                    sz,
                    rd,
                    rn,
                    immr: ((size - k) % size) as u8,
                    imms: (size - 1 - k) as u8,
                }),
                BinaryOp::Ushr => self.emit(MInst::Bfm { signed: false, sz, rd, rn, immr: k as u8, imms: (bits - 1) as u8 }),
                BinaryOp::Sshr => self.emit(MInst::Bfm { signed: true, sz, rd, rn, immr: k as u8, imms: (bits - 1) as u8 }),
                _ => {
                    // rotate right by k
                    if bits >= 32 {
                        self.emit(MInst::Extr { sz, rd, rn, rm: rn, lsb: k as u8 });
                    } else {
                        let t = self.new_int();
                        self.emit(MInst::Bfm { signed: false, sz: Size::W, rd: t, rn, immr: k as u8, imms: (bits - 1) as u8 });
                        self.emit(MInst::AluRRRShift {
                            op: AluOp::Orr,
                            sz: Size::W,
                            rd,
                            rn: t,
                            rm: rn,
                            shift: ShiftOp::Lsl,
                            amt: (bits - k) as u8,
                        });
                    }
                }
            }
            return;
        }
        if bits >= 32 {
            let mask = u64::from(bits - 1);
            let count = self.value_for_bits(b, mask);
            // 1 << (k - n) is a right rotation of the bit at k mod width.
            // Rotating any value left by -n is rotating it right by n.
            let single_bit = op == BinaryOp::Ishl && self.iconst(a) == Some(1);
            if (single_bit || op == BinaryOp::Rotl)
                && self.value_type(count).mask() & mask == mask
                && let Some(d) = self.f.value_inst(count)
                && self.c.inst_block[d.index()] == self.cur_block && !self.c.fused[d.index()]
            {
                let position = match *self.f.inst(d) {
                    InstData::Unary { op: UnaryOp::Ineg, arg, .. } => Some((0, arg)),
                    InstData::Binary { op: BinaryOp::Isub, args: [k, n] } => self.iconst(k).map(|v| (v & mask, n)),
                    _ => None,
                };
                if let Some((k, n)) = position
                    && (k == 0 || single_bit && self.fusable(count, inst).is_some() && !self.is_hoisted(a))
                {
                    let rn = if k == 0 { self.value_reg(a) } else {
                        self.consume(a);
                        self.load_const(sz, 1 << k)
                    };
                    self.consume(count);
                    let n = self.f.resolve(n);
                    self.c.uses[n.index()] += 1;
                    let rm = self.reg_for_bits(n, mask);
                    self.emit(MInst::AluRRR { op: AluOp::Rorv, sz, rd, rn, rm });
                    return;
                }
            }
            let rn = self.value_reg(a);
            let rm = self.value_reg(count);
            match op {
                BinaryOp::Ishl => self.emit(MInst::AluRRR { op: AluOp::Lslv, sz, rd, rn, rm }),
                BinaryOp::Ushr => self.emit(MInst::AluRRR { op: AluOp::Lsrv, sz, rd, rn, rm }),
                BinaryOp::Sshr => self.emit(MInst::AluRRR { op: AluOp::Asrv, sz, rd, rn, rm }),
                BinaryOp::Rotr => self.emit(MInst::AluRRR { op: AluOp::Rorv, sz, rd, rn, rm }),
                _ => {
                    let t = self.new_int();
                    self.emit(MInst::AluRRR { op: AluOp::Sub, sz: Size::W, rd: t, rn: zero_reg(), rm });
                    self.emit(MInst::AluRRR { op: AluOp::Rorv, sz, rd, rn, rm: t });
                }
            }
            return;
        }
        // Narrow variable shifts: mask the amount, extend the value.
        let mask = logical_imm(bits as u64 - 1, 32).unwrap();
        let (val, sop) = match op {
            BinaryOp::Ishl => (self.value_reg(a), AluOp::Lslv),
            BinaryOp::Ushr => (self.extend_to_32(a, false), AluOp::Lsrv),
            BinaryOp::Sshr => (self.extend_to_32(a, true), AluOp::Asrv),
            _ => (self.extend_to_32(a, false), AluOp::Lslv),
        };
        let amt = self.value_reg(b);
        let m = self.new_int();
        self.emit(MInst::AluRRImmLogic { op: AluOp::And, sz: Size::W, rd: m, rn: amt, bits: mask });
        if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr) {
            self.emit(MInst::AluRRR { op: sop, sz: Size::W, rd, rn: val, rm: m });
            return;
        }
        // rotates: (x << n) | (x >> (bits - n)) with n masked; rotr = rotl by -n.
        let neg = self.new_int();
        self.emit(MInst::AluRRR { op: AluOp::Sub, sz: Size::W, rd: neg, rn: zero_reg(), rm: m });
        let negm = self.new_int();
        self.emit(MInst::AluRRImmLogic { op: AluOp::And, sz: Size::W, rd: negm, rn: neg, bits: mask });
        let (l, r) = if op == BinaryOp::Rotl { (m, negm) } else { (negm, m) };
        let t1 = self.new_int();
        let t2 = self.new_int();
        self.emit(MInst::AluRRR { op: AluOp::Lslv, sz: Size::W, rd: t1, rn: val, rm: l });
        self.emit(MInst::AluRRR { op: AluOp::Lsrv, sz: Size::W, rd: t2, rn: val, rm: r });
        self.emit(MInst::AluRRR { op: AluOp::Orr, sz: Size::W, rd, rn: t1, rm: t2 });
    }

    // ------------------------------------------------------- overflow ops

    fn lower_overflow(&mut self, inst: Inst, op: OverflowOp, a: Value, b: Value) {
        let flag = self.f.result(inst, 1);
        let flag_used = self.c.uses[flag.index()] > 0;
        let cond = self.emit_overflow(inst, op, a, b);
        if flag_used {
            let fd = self.value_vreg(flag);
            self.cset(fd, cond);
        }
    }

    /// Emits an overflow op; defines its value result (if used) and returns
    /// the condition that is true on overflow.
    /// The 64-bit unsigned multiplication with overflow `inst`, for a
    /// branch on its flag: the product, when something uses it, and the
    /// high half of the full product, which is zero unless it overflows.
    pub(super) fn emit_umul64_high(&mut self, inst: Inst, a: Value, b: Value) -> Reg {
        let val = self.f.result(inst, 0);
        let vd = (self.c.uses[val.index()] > 0).then(|| self.value_vreg(val));
        let rn = self.value_reg(a);
        let rm = self.value_reg(b);
        let hi = self.new_int();
        self.emit(MInst::AluRRR { op: AluOp::Umulh, sz: Size::X, rd: hi, rn, rm });
        if let Some(vd) = vd {
            self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: vd, rn, rm, ra: zero_reg() });
        }
        hi
    }

    pub(super) fn emit_overflow(&mut self, inst: Inst, op: OverflowOp, a: Value, b: Value) -> Cond {
        let f = self.f;
        let val = f.result(inst, 0);
        let ty = self.value_type(a);
        let bits = ty.bits();
        let sz = size_of(ty);
        let val_used = self.c.uses[val.index()] > 0;
        let vd = if val_used { self.value_vreg(val) } else { self.new_int() };
        match (op, bits) {
            (OverflowOp::Uadd | OverflowOp::Sadd | OverflowOp::Usub | OverflowOp::Ssub, 32 | 64) => {
                let add = matches!(op, OverflowOp::Uadd | OverflowOp::Sadd);
                let o = if add { AluOp::Adds } else { AluOp::Subs };
                let rd = if val_used { vd } else { zero_reg() };
                // A sum's constant goes second, where it can be an
                // immediate (`cse` orders the operands by value number).
                let (a, b) = if add && self.iconst(a).is_some() && self.iconst(b).is_none() { (b, a) } else { (a, b) };
                // A small constant is an immediate (`len + 1` that must not
                // wrap): no register for it.
                if let Some((o, (imm, lsl12))) = self.iconst(b).and_then(|k| overflow_imm(add, k, bits)) {
                    self.consume(b);
                    let rn = self.value_reg(a);
                    self.emit(MInst::AluRRImm12 { op: o, sz, rd, rn, imm, lsl12 });
                } else {
                    let rn = self.value_reg(a);
                    let rm = self.value_reg(b);
                    self.emit(MInst::AluRRR { op: o, sz, rd, rn, rm });
                }
                // (Unchanged when `overflow_imm` flips the operation: the
                // flags are the same.)
                match op {
                    OverflowOp::Uadd => Cond::Hs,
                    OverflowOp::Usub => Cond::Lo,
                    _ => Cond::Vs,
                }
            }
            (OverflowOp::Umul | OverflowOp::Smul, 64) => {
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                let hi = self.new_int();
                let signed = op == OverflowOp::Smul;
                self.emit(MInst::AluRRR { op: if signed { AluOp::Smulh } else { AluOp::Umulh }, sz: Size::X, rd: hi, rn, rm });
                self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: vd, rn, rm, ra: zero_reg() });
                if signed {
                    self.emit(MInst::AluRRRShift {
                        op: AluOp::Subs,
                        sz: Size::X,
                        rd: zero_reg(),
                        rn: hi,
                        rm: vd,
                        shift: ShiftOp::Asr,
                        amt: 63,
                    });
                } else {
                    self.emit(MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::X, rd: zero_reg(), rn: hi, imm: 0, lsl12: false });
                }
                Cond::Ne
            }
            (OverflowOp::Umul | OverflowOp::Smul, 32) => {
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                let signed = op == OverflowOp::Smul;
                self.emit(MInst::AluRRRR {
                    op: if signed { Alu3Op::Smaddl } else { Alu3Op::Umaddl },
                    sz: Size::X,
                    rd: vd,
                    rn,
                    rm,
                    ra: zero_reg(),
                });
                let ext = if signed { ExtOp::Sxtw } else { ExtOp::Uxtw };
                self.emit(MInst::AluRRRExt { op: AluOp::Subs, sz: Size::X, rd: zero_reg(), rn: vd, rm: vd, ext, amt: 0 });
                Cond::Ne
            }
            _ => {
                // 8/16-bit: compute exactly in 32 bits.
                let signed = matches!(op, OverflowOp::Sadd | OverflowOp::Ssub | OverflowOp::Smul);
                let rn = self.extend_to_32(a, signed);
                let rm = self.extend_to_32(b, signed);
                let ext = match (bits, signed) {
                    (8, false) => ExtOp::Uxtb,
                    (8, true) => ExtOp::Sxtb,
                    (16, false) => ExtOp::Uxth,
                    _ => ExtOp::Sxth,
                };
                match op {
                    OverflowOp::Uadd => {
                        self.emit(MInst::AluRRR { op: AluOp::Add, sz: Size::W, rd: vd, rn, rm });
                        let bit = logical_imm(1 << bits, 32).unwrap();
                        self.emit(MInst::AluRRImmLogic { op: AluOp::Ands, sz: Size::W, rd: zero_reg(), rn: vd, bits: bit });
                        Cond::Ne
                    }
                    OverflowOp::Usub => {
                        self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::W, rd: vd, rn, rm });
                        Cond::Lo
                    }
                    _ => {
                        let o = match op {
                            OverflowOp::Sadd => MInst::AluRRR { op: AluOp::Add, sz: Size::W, rd: vd, rn, rm },
                            OverflowOp::Ssub => MInst::AluRRR { op: AluOp::Sub, sz: Size::W, rd: vd, rn, rm },
                            _ => MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::W, rd: vd, rn, rm, ra: zero_reg() },
                        };
                        self.emit(o);
                        self.emit(MInst::AluRRRExt { op: AluOp::Subs, sz: Size::W, rd: zero_reg(), rn: vd, rm: vd, ext, amt: 0 });
                        Cond::Ne
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------ select

    /// `select c, x, y` of two constants as `c ? r : op(r)` with one of
    /// them in a register: the operation, and whether that one is `y` (the
    /// condition is then inverted).
    fn csel_pair(x: u64, y: u64, mask: u64, bits: u32) -> Option<(CselOp, bool)> {
        if x != mask && y == x + 1 {
            Some((CselOp::Csinc, false))
        } else if y != mask && x == y + 1 {
            Some((CselOp::Csinc, true))
        } else if bits >= 32 && y == !x & mask {
            Some((CselOp::Csinv, false))
        } else if bits >= 32 && y == x.wrapping_neg() & mask {
            Some((CselOp::Csneg, false))
        } else {
            None
        }
    }

    fn lower_select(&mut self, inst: Inst, cond: Value, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.value_type(a);
        if ty == Type::V128 {
            return unsupported("select on v128");
        }
        let rd = self.value_vreg(f.first_result(inst));
        if let Some(c) = self.boolean_compare_flags(inst) {
            self.cset(rd, c);
            return Ok(());
        }
        if ty.is_float() {
            let rn = self.value_reg(a);
            let rm = self.value_reg(b);
            let c = self.cond_flags(cond, inst);
            self.emit(MInst::FpuCsel { sz: fsize(ty), cond: c, rd, rn, rm });
            return Ok(());
        }
        let (ca, cb) = (self.iconst(a), self.iconst(b));
        let mask = ty.mask();
        match (ca, cb) {
            (Some(1), Some(0)) | (Some(0), Some(1)) => {
                self.consume(a);
                self.consume(b);
                let c = self.cond_flags(cond, inst);
                let c = if ca == Some(1) { c } else { c.invert() };
                self.cset(rd, c);
            }
            (Some(m1), Some(0)) if m1 == mask => {
                self.consume(a);
                self.consume(b);
                let c = self.cond_flags(cond, inst);
                self.emit(MInst::CSel { op: CselOp::Csinv, sz: size_of(ty), cond: c.invert(), rd, rn: zero_reg(), rm: zero_reg() });
            }
            (Some(0), Some(m1)) if m1 == mask => {
                self.consume(a);
                self.consume(b);
                let c = self.cond_flags(cond, inst);
                self.emit(MInst::CSel { op: CselOp::Csinv, sz: size_of(ty), cond: c, rd, rn: zero_reg(), rm: zero_reg() });
            }
            // Two constants one apart, or each other's complement or
            // negation: one of them, conditionally incremented, inverted
            // or negated (`c.len_utf16()`: 1 or 2).
            (Some(x), Some(y)) if x != 0 && y != 0 && Self::csel_pair(x, y, mask, ty.bits()).is_some() => {
                let (op, swap) = Self::csel_pair(x, y, mask, ty.bits()).unwrap();
                let (keep, drop) = if swap { (b, a) } else { (a, b) };
                self.consume(drop);
                let rn = self.value_reg(keep);
                let c = self.cond_flags(cond, inst);
                let c = if swap { c.invert() } else { c };
                self.emit(MInst::CSel { op, sz: size_of(ty), cond: c, rd, rn, rm: rn });
            }
            // One side is 1 or all ones: the zero register incremented or
            // inverted (covers both `(var, 1|-1)` and `(const, 1|-1)`).
            (_, Some(k)) if k == 1 || (k == mask && ty.bits() >= 32) => {
                self.consume(b);
                let rn = if ca == Some(0) {
                    self.consume(a);
                    zero_reg()
                } else {
                    self.value_reg(a)
                };
                let c = self.cond_flags(cond, inst);
                let op = if k == 1 { CselOp::Csinc } else { CselOp::Csinv };
                self.emit(MInst::CSel { op, sz: size_of(ty), cond: c, rd, rn, rm: zero_reg() });
            }
            (Some(k), _) if k == 1 || (k == mask && ty.bits() >= 32) => {
                self.consume(a);
                let rn = if cb == Some(0) {
                    self.consume(b);
                    zero_reg()
                } else {
                    self.value_reg(b)
                };
                let c = self.cond_flags(cond, inst).invert();
                let op = if k == 1 { CselOp::Csinc } else { CselOp::Csinv };
                self.emit(MInst::CSel { op, sz: size_of(ty), cond: c, rd, rn, rm: zero_reg() });
            }
            _ => {
                // Fold single-use `x + 1`, `~x`, or `-x` on either arm into
                // `csinc`, `csinv`, or `csneg`.
                if ty.bits() >= 32 {
                    for (keep, keep_c, mod_v, inv) in [(a, ca, b, false), (b, cb, a, true)] {
                        let Some(d) = self.fusable(mod_v, inst) else { continue };
                        let folded = match *self.f.inst(d) {
                            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                                if self.iconst(y) == Some(1) {
                                    Some((CselOp::Csinc, x, Some(y)))
                                } else if self.iconst(x) == Some(1) {
                                    Some((CselOp::Csinc, y, Some(x)))
                                } else {
                                    None
                                }
                            }
                            InstData::Unary { op: UnaryOp::Bnot, arg, .. } => Some((CselOp::Csinv, arg, None)),
                            InstData::Unary { op: UnaryOp::Ineg, arg, .. } => Some((CselOp::Csneg, arg, None)),
                            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if self.iconst(x) == Some(0) => {
                                Some((CselOp::Csneg, y, Some(x)))
                            }
                            _ => None,
                        };
                        if let Some((op, src, extra_c)) = folded {
                            self.fuse(d);
                            if let Some(ec) = extra_c {
                                self.consume(ec);
                            }
                            let rn = if keep_c == Some(0) {
                                self.consume(keep);
                                zero_reg()
                            } else {
                                self.value_reg(keep)
                            };
                            let rm = self.value_reg(src);
                            let c = self.cond_flags(cond, inst);
                            let c = if inv { c.invert() } else { c };
                            self.emit(MInst::CSel { op, sz: size_of(ty), cond: c, rd, rn, rm });
                            return Ok(());
                        }
                    }
                }
                let rn = if ca == Some(0) {
                    self.consume(a);
                    zero_reg()
                } else {
                    self.value_reg(a)
                };
                let rm = if cb == Some(0) {
                    self.consume(b);
                    zero_reg()
                } else {
                    self.value_reg(b)
                };
                let c = self.cond_flags(cond, inst);
                self.emit(MInst::CSel { op: CselOp::Csel, sz: size_of(ty), cond: c, rd, rn, rm });
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------- calls

    /// `__whizzler_a64_raw_<encoding>_<fields>[_<types>]`: the instruction with
    /// that encoding (8 hex digits, register fields zero). `<fields>` names
    /// the register field of each result (upper case) and each argument
    /// (lower case), in order: `d` bits 0-4, `n` 5-9, `a` 10-14, `m` 16-20.
    /// A last argument `t` is the value the first result's register holds
    /// before the instruction (which reads and writes that register).
    /// The Rust frontend assembles inline assembly into these.
    fn lower_a64_raw(&mut self, inst: Inst, spec: &str, args: &[Value]) -> R<()> {
        let mut parts = spec.split('_');
        let (Some(hex), Some(fields)) = (parts.next(), parts.next()) else {
            return unsupported(format!("raw instruction `{spec}`"));
        };
        let Ok(enc) = u32::from_str_radix(hex, 16) else { return unsupported(format!("raw instruction `{spec}`")) };
        let results: SmallVec<[Value; 2]> = self.f.inst_results(inst).collect();
        let ndef = fields.chars().filter(char::is_ascii_uppercase).count();
        let nuse = fields.chars().filter(char::is_ascii_lowercase).count();
        if ndef != results.len() || nuse != args.len() || ndef + nuse > 4 || ndef + nuse != fields.len() {
            return unsupported(format!("raw instruction `{spec}` with {} results and {} arguments", results.len(), args.len()));
        }
        let mut regs = [gpr_reg(0); 4];
        let mut shifts = [0u8; 4];
        let mut n = 0;
        let mut tied = 0;
        // Results first, then arguments, each in the order of its letters.
        for (upper, vals) in [(true, &results[..]), (false, args)] {
            for (c, &v) in fields.chars().filter(|c| c.is_ascii_uppercase() == upper).zip(vals) {
                if c == 't' && ndef > 0 && n + 1 == ndef + nuse {
                    tied = if self.value_type(v).is_int() { 1 } else { 2 };
                    regs[n] = self.value_reg(v);
                    continue;
                }
                shifts[n] = match c.to_ascii_lowercase() {
                    'd' => 0,
                    'n' => 5,
                    'a' => 10,
                    'm' => 16,
                    _ => return unsupported(format!("raw instruction `{spec}`")),
                };
                regs[n] = if upper { self.value_vreg(v) } else { self.value_reg(v) };
                n += 1;
            }
        }
        self.emit(MInst::Raw { enc, regs, shifts, n: n as u8, ndef: ndef as u8, tied });
        Ok(())
    }

    /// Calls to `__whizzler_a64_<mnemonic>`: one instruction of the CRC32 or
    /// crypto extensions each, emitted by the Rust frontend for the
    /// `llvm.aarch64.*` intrinsics behind `core::arch`.
    fn lower_a64_intrinsic(&mut self, inst: Inst, name: &str, args: &[Value]) -> R<()> {
        if name == "fma16" {
            let rd = self.value_vreg(self.f.first_result(inst));
            let mut regs = [rd, self.value_reg(args[0]), self.value_reg(args[1]), self.value_reg(args[2])];
            if !self.fp16 {
                regs[0] = self.new_vreg(RegClass::Float);
                for r in &mut regs[1..] { *r = self.promote_half(*r); }
            }
            self.emit(MInst::Raw { enc: if self.fp16 { 0x1fc00000 } else { 0x1f000000 }, regs, shifts: [0,5,16,10], n: 4, ndef: 1, tied: 0 });
            if !self.fp16 { self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(FSize::H), sz: FSize::S, rd, rn: regs[0] }); }
            return Ok(());
        }
        if name == "fjcvtzs" {
            let rd = self.value_vreg(self.f.first_result(inst));
            let rn = self.value_reg(args[0]);
            self.emit(MInst::Raw {
                enc: 0x1e7e_0000,
                regs: [rd, rn, gpr_reg(0), gpr_reg(0)],
                shifts: [0, 5, 0, 0],
                n: 2,
                ndef: 1,
                tied: 0,
            });
            return Ok(());
        }
        if let Some(spec) = name.strip_prefix("raw_") {
            return self.lower_a64_raw(inst, spec, args);
        }
        let res = self.f.first_result(inst);
        let crc = match name {
            "crc32b" => Some(AluOp::Crc32b),
            "crc32h" => Some(AluOp::Crc32h),
            "crc32w" => Some(AluOp::Crc32w),
            "crc32x" => Some(AluOp::Crc32x),
            "crc32cb" => Some(AluOp::Crc32cb),
            "crc32ch" => Some(AluOp::Crc32ch),
            "crc32cw" => Some(AluOp::Crc32cw),
            "crc32cx" => Some(AluOp::Crc32cx),
            _ => None,
        };
        let tys: SmallVec<[Type; 4]> = args.iter().map(|&a| self.value_type(a)).collect();
        if let Some(op) = crc {
            let wide = matches!(op, AluOp::Crc32x | AluOp::Crc32cx);
            if tys[..] != [Type::I32, if wide { Type::I64 } else { Type::I32 }] {
                return unsupported(format!("aarch64 intrinsic {name} with operands {tys:?}"));
            }
            let rd = self.value_vreg(res);
            let rn = self.value_reg(args[0]);
            let rm = self.value_reg(args[1]);
            self.emit(MInst::AluRRR { op, sz: if wide { Size::X } else { Size::W }, rd, rn, rm });
            return Ok(());
        }
        let Some(op) = CryptoOp::from_name(name) else { return unsupported(format!("aarch64 intrinsic {name}")) };
        const V: Type = Type::V128;
        use CryptoOp::*;
        let shape: &[Type] = match op {
            Sha256h | Sha256h2 | Sha256su1 | Sha1su0 | Sha512h | Sha512h2 | Sha512su1 | Eor3 | Bcax => &[V, V, V],
            Sha256su0 | Sha1su1 | Aese | Aesd | Sha512su0 | Rax1 => &[V, V],
            Aesmc | Aesimc => &[V],
            Sha1c | Sha1p | Sha1m => &[V, Type::I32, V],
            Sha1h => &[Type::I32],
            Pmull64 => &[Type::I64, Type::I64],
        };
        if tys[..] != *shape {
            return unsupported(format!("aarch64 intrinsic {name} with operands {tys:?}"));
        }
        let rd = self.value_vreg(res);
        let rs: SmallVec<[Reg; 4]> = args.iter().map(|&a| self.value_reg(a)).collect();
        // Integer operands travel through the low lane of a vector register.
        let to_fpu = |this: &mut Self, sz: FSize, rn: Reg| {
            let t = this.new_vreg(RegClass::Float);
            this.emit(MInst::MovToFpu { sz, rd: t, rn });
            t
        };
        match op {
            Sha256h | Sha256h2 | Sha256su1 | Sha1su0 | Sha512h | Sha512h2 | Sha512su1 => {
                self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: rs[1], rm: rs[2] })
            }
            Sha256su0 | Sha1su1 | Aese | Aesd | Sha512su0 => self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: rs[1], rm: rs[1] }),
            Rax1 => self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: rs[0], rm: rs[1] }),
            Eor3 | Bcax => self.emit(MInst::VecCrypto { op, rd, acc: rs[2], rn: rs[0], rm: rs[1] }),
            Aesmc | Aesimc => self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: rs[0], rm: rs[0] }),
            Sha1c | Sha1p | Sha1m => {
                let e = to_fpu(self, FSize::S, rs[1]);
                self.emit(MInst::VecCrypto { op, rd, acc: rs[0], rn: e, rm: rs[2] });
            }
            Sha1h => {
                let e = to_fpu(self, FSize::S, rs[0]);
                let t = self.new_vreg(RegClass::Float);
                self.emit(MInst::VecCrypto { op, rd: t, acc: e, rn: e, rm: e });
                self.emit(MInst::MovFromFpu { sz: FSize::S, rd, rn: t });
            }
            Pmull64 => {
                let a = to_fpu(self, FSize::D, rs[0]);
                let b = to_fpu(self, FSize::D, rs[1]);
                self.emit(MInst::VecCrypto { op, rd, acc: a, rn: a, rm: b });
            }
        }
        Ok(())
    }

    /// Lowers a call. `args` are flattened: an `i128` parameter of `sig`
    /// takes two consecutive (lo, hi) values; same for `i128` results.
    fn lower_call(&mut self, inst: Inst, sig: &Signature, target: Result<RelocTarget, Value>, args: &[Value]) -> R<()> {
        let nflat: usize = sig.params.iter().map(|p| if p.ty == Type::I128 { 2 } else { 1 }).sum();
        let extra: SmallVec<[Type; 4]> = args[nflat.min(args.len())..].iter().map(|&a| self.value_type(a)).collect();
        let abi = classify(sig, &extra, self.platform)?;
        let tail = self.c.tail_call == Some(inst);
        // A tail call leaves through the epilogue with LR intact.
        self.c.has_calls |= !tail;
        self.c.outgoing_size = self.c.outgoing_size.max(abi.stack_size);
        // Expand pair locations: (location, value, param index).
        let mut locs: SmallVec<[(ArgLoc, Value, usize); 12]> = SmallVec::new();
        let mut ai = 0;
        for (k, loc) in abi.args.iter().copied().enumerate() {
            match loc {
                ArgLoc::RegPair(a, b) => {
                    locs.push((ArgLoc::Reg(a), args[ai], k));
                    locs.push((ArgLoc::Reg(b), args[ai + 1], k));
                    ai += 2;
                }
                ArgLoc::StackPair(off) => {
                    locs.push((ArgLoc::Stack(off), args[ai], k));
                    locs.push((ArgLoc::Stack(off + 8), args[ai + 1], k));
                    ai += 2;
                }
                l => {
                    locs.push((l, args[ai], k));
                    ai += 1;
                }
            }
        }
        if ai != args.len() {
            return Err(CodegenError::Invalid("call arguments do not match the signature".into()));
        }
        // Stack arguments.
        for &(loc, a, _) in &locs {
            if let ArgLoc::Stack(off) = loc {
                let ty = self.value_type(a);
                let rt = if ty.is_int() && self.iconst(a) == Some(0) {
                    self.consume(a);
                    zero_reg()
                } else {
                    self.value_reg(a)
                };
                self.emit(MInst::Store { op: store_op(ty), rt, mem: AMode::OutArg { off: off as i64 } });
            }
        }
        // Register arguments: compute values first, then move into place.
        let mut moves: SmallVec<[(Reg, Reg, Type); 8]> = SmallVec::new();
        let mut uses = PRegSet::EMPTY;
        for &(loc, a, k) in &locs {
            let ArgLoc::Reg(p) = loc else { continue };
            let ty = self.value_type(a);
            let ext = if k < sig.params.len() { sig.params[k].ext } else { ArgExt::None };
            let r = if ty.is_int() && ty.bits() < 32 && ext != ArgExt::None {
                self.extend_to_32(a, ext == ArgExt::Sext)
            } else {
                self.value_reg(a)
            };
            // A float passed in an integer register (Windows variadic calls).
            let (r, ty) = if !is_fpr(p) && matches!(ty, Type::F16 | Type::F32 | Type::F64) {
                let t = self.new_int();
                self.emit(MInst::MovFromFpu { sz: fsize(ty), rd: t, rn: r });
                (t, Type::I64)
            } else {
                (r, ty)
            };
            moves.push((Reg::preg(p), r, ty));
            uses.insert(p);
        }
        let callee = match target {
            Err(v) => Some(self.value_reg(v)),
            Ok(_) => None,
        };
        for (p, r, ty) in moves {
            self.emit(copy_inst(ty, p, r));
        }
        let mut defs = PRegSet::EMPTY;
        let rets = self.ret_regs(&abi)?;
        for &p in &rets {
            defs.insert(p);
        }
        if tail {
            let Ok(t) = target else { unreachable!("indirect tail call") };
            let info = self.push_call_info(CallInfo { uses, ..Default::default() });
            self.emit(MInst::TailCall { target: t, info });
            return Ok(());
        }
        let info = self.push_call_info(CallInfo { uses, defs, clobbers: caller_saved(self.x18) });
        match (target, callee) {
            (Ok(t), _) => self.emit(MInst::Call { target: t, info }),
            (Err(_), Some(rn)) => self.emit(MInst::CallInd { rn, info }),
            _ => unreachable!(),
        }
        if self.c.invoke_call == Some(inst) {
            // The results are picked up on the normal edge.
            self.c.invoke_call = None;
        } else {
            self.emit_call_results(inst, &rets);
        }
        Ok(())
    }

    /// The registers a call's results come back in, flattened.
    pub(super) fn ret_regs(&self, abi: &crate::abi::AbiInfo) -> R<SmallVec<[PReg; 4]>> {
        let mut rets: SmallVec<[PReg; 4]> = SmallVec::new();
        for r in &abi.rets {
            match *r {
                ArgLoc::Reg(p) => rets.push(p),
                ArgLoc::RegPair(a, b) => {
                    rets.push(a);
                    rets.push(b);
                }
                _ => return unsupported("stack call result"),
            }
        }
        Ok(rets)
    }

    /// Moves the results of call `inst` out of their ABI registers.
    pub(super) fn emit_call_results(&mut self, inst: Inst, rets: &[PReg]) {
        let f = self.f;
        for (k, r) in f.inst_results(inst).enumerate() {
            if self.c.uses[r.index()] == 0 {
                continue;
            }
            let p = rets[k];
            let rd = self.value_vreg(r);
            self.emit(copy_inst(self.value_type(r), rd, Reg::preg(p)));
        }
    }

    // ------------------------------------------------------------ memops

    /// The stack slot `addr` points into, when an access of `size` bytes
    /// there keeps its alignment.
    fn slot_place(&self, addr: Value, size: u32) -> Option<(u32, i32)> {
        let Some(&InstData::StackAddr { slot, offset }) = self.f.value_inst_data(addr) else { return None };
        (offset >= 0 && offset % size as i32 == 0).then_some((slot.0, offset))
    }

    /// The base of `n` bytes accessed by pairs of Q registers: an address
    /// the pairs reach directly, or a register.
    fn pair_base(&mut self, addr: Value, n: i64, user: Inst) -> AMode {
        // Q pairs in a slot place it at a multiple of 16 (`layout_frame`).
        // A slot stays a slot even in a large frame: the emitter addresses
        // it from sp or x29, or from x16/x17 when out of their reach (one
        // `add`, as a register base would take, but no allocatable
        // register and none at all within reach).
        if let Some((slot, off)) = self.slot_place(addr, 16) {
            self.consume(addr);
            return AMode::Slot { slot, off: off.into() };
        }
        if let Some(d) = self.fusable(addr, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
        {
            for (x, y) in [(args[0], args[1]), (args[1], args[0])] {
                if let Some(c) = self.iconst(y)
                    && let c = c as i64
                    && c % 16 == 0
                    && c >= -1024
                    && c <= 1024 - n
                    && !matches!(self.f.value_inst_data(x), Some(InstData::StackAddr { .. }))
                {
                    self.fuse(d);
                    self.consume(y);
                    return AMode::RegOff { rn: self.value_reg(x), off: c };
                }
            }
        }
        AMode::RegOff { rn: self.value_reg(addr), off: 0 }
    }

    fn lower_memop(&mut self, inst: Inst, kind: MemOpKind, args: [Value; 3]) -> R<()> {
        let [dst, src, len] = args;
        let limit = match kind {
            MemOpKind::Move => 16,
            MemOpKind::Copy => 384,
            // Copying a medium record inline avoids call clobbers and the
            // resulting spills. Keep the smaller limit for other operations.
            _ => 192,
        };
        if let Some(n) = self.iconst(len)
            && n <= limit
        {
            self.consume(len);
            if n == 0 {
                // Still evaluate nothing: memcpy of 0 bytes is a no-op.
                self.consume(dst);
                self.consume(src);
                return Ok(());
            }
            let at = |m, o| match m {
                AMode::Slot { slot, off } => AMode::Slot { slot, off: off + o },
                AMode::RegOff { rn, off } => AMode::RegOff { rn, off: off + o },
                _ => unreachable!(),
            };
            if kind == MemOpKind::Set && self.iconst(src).is_some_and(|b| b & 0xff == 0) && self.vector_zero_fill(inst, n) {
                // Zeroes: 32 bytes per `stp q` of one zeroed vector register
                // (16 per `stp xzr, xzr`); the tail is one or two
                // overlapping 16-byte stores. The fills of a block share
                // the register (`reuse_consts`).
                self.consume(src);
                let d = self.pair_base(dst, n as i64, inst);
                let z = self.new_vreg(RegClass::Vector);
                self.mark_fresh(z);
                self.emit(MInst::VecLoadConst { rd: z, bits: [0, 0] });
                let n = n as i64;
                let mut off = 0i64;
                while n - off >= 32 {
                    self.emit(MInst::StorePair { op: StoreOp::Q128, rt1: z, rt2: z, mem: at(d, off) });
                    off += 32;
                }
                let mut rem = n - off;
                if rem > 16 {
                    self.emit(MInst::Store { op: StoreOp::Q128, rt: z, mem: at(d, off) });
                    rem -= 16;
                }
                // Up to 8 bytes left: one `str xzr`, whose offset (a
                // multiple of 8 when `n` is) is scaled where a `str q`'s
                // is not.
                if rem > 8 {
                    self.emit(MInst::Store { op: StoreOp::Q128, rt: z, mem: at(d, n - 16) });
                } else if rem > 0 {
                    self.emit(MInst::Store { op: StoreOp::X64, rt: zero_reg(), mem: at(d, n - 8) });
                }
                return Ok(());
            }
            if kind == MemOpKind::Copy && n >= 32 {
                // 32 bytes per load/store pair of vector registers (16 with
                // x16/x17); the tail is one or two overlapping 16-byte copies.
                let d = self.pair_base(dst, n as i64, inst);
                let s = self.pair_base(src, n as i64, inst);
                let n = n as i64;
                let mut off = 0i64;
                while n - off >= 32 {
                    let (a, b) = (self.new_vreg(RegClass::Vector), self.new_vreg(RegClass::Vector));
                    self.emit(MInst::LoadPair { op: LoadOp::Q128, rd1: a, rd2: b, mem: at(s, off) });
                    self.emit(MInst::StorePair { op: StoreOp::Q128, rt1: a, rt2: b, mem: at(d, off) });
                    off += 32;
                }
                let mut rem = n - off;
                // (offset, 16 or 8 bytes): up to 8 bytes left are one
                // `ldr x`/`str x`, whose offsets (multiples of 8 when `n`
                // is) are scaled where those of a `ldr q` are not.
                let mut tail: SmallVec<[(i64, bool); 2]> = SmallVec::new();
                if rem > 16 {
                    tail.push((off, true));
                    rem -= 16;
                }
                if rem > 8 {
                    tail.push((n - 16, true));
                } else if rem > 0 {
                    tail.push((n - 8, false));
                }
                for (o, q) in tail {
                    if q {
                        let a = self.new_vreg(RegClass::Vector);
                        self.emit(MInst::Load { op: LoadOp::Q128, rd: a, mem: at(s, o) });
                        self.emit(MInst::Store { op: StoreOp::Q128, rt: a, mem: at(d, o) });
                    } else {
                        let a = self.new_vreg(RegClass::Int);
                        self.emit(MInst::Load { op: LoadOp::X64, rd: a, mem: at(s, o) });
                        self.emit(MInst::Store { op: StoreOp::X64, rt: a, mem: at(d, o) });
                    }
                }
                return Ok(());
            }
            // A copy uses both scratch registers for its data, and has none
            // left for a far address. The frame is laid out after
            // allocation: estimate it from the slots.
            let frame: u64 = self.f.slots.iter().map(|s| u64::from(s.size)).sum();
            let slots = kind != MemOpKind::Move && frame <= 384;
            let size = if n >= 8 { 8 } else { 1 << n.ilog2() };
            let place = |this: &mut Self, addr| match this.slot_place(addr, size) {
                Some((slot, off)) if slots && this.f.slots[slot as usize].align >= size => {
                    this.consume(addr);
                    Place::Slot { slot, off }
                }
                _ => Place::Reg(this.value_reg(addr)),
            };
            let d = place(self, dst);
            let (mk, s) = match kind {
                MemOpKind::Copy => (MemKind::Copy, place(self, src)),
                MemOpKind::Move => (MemKind::Move, place(self, src)),
                MemOpKind::Set => {
                    let s = if let Some(byte) = self.iconst(src) {
                        self.consume(src);
                        let pat = (byte & 0xff).wrapping_mul(0x0101_0101_0101_0101);
                        if pat == 0 { zero_reg() } else { self.load_const(Size::X, pat) }
                    } else {
                        let b = self.extend_to_32(src, false);
                        let k = self.load_const(Size::X, 0x0101_0101_0101_0101);
                        let t = self.new_int();
                        self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: t, rn: b, rm: k, ra: zero_reg() });
                        t
                    };
                    (MemKind::Set, Place::Reg(s))
                }
            };
            self.emit(MInst::MemInline { kind: mk, dst: d, src: s, len: n as u32 });
            return Ok(());
        }
        let lc = match kind {
            MemOpKind::Copy => LibCall::Memcpy,
            MemOpKind::Move => LibCall::Memmove,
            MemOpKind::Set => LibCall::Memset,
        };
        let d = self.value_reg(dst);
        let s = if kind == MemOpKind::Set { self.extend_to_32(src, false) } else { self.value_reg(src) };
        let l = self.value_reg(len);
        self.emit(MInst::Mov { rd: gpr_reg(0), rm: d });
        self.emit(MInst::Mov { rd: gpr_reg(1), rm: s });
        self.emit(MInst::Mov { rd: gpr_reg(2), rm: l });
        self.c.has_calls = true;
        let uses = PRegSet::EMPTY.with(gpr(0)).with(gpr(1)).with(gpr(2));
        let info = self.push_call_info(CallInfo { uses, defs: PRegSet::EMPTY.with(gpr(0)), clobbers: caller_saved(self.x18) });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
        Ok(())
    }

    /// Whether an inline fill of `n` zero bytes stores a zeroed vector
    /// register (`movi`, then `stp q` / `str q`) instead of `xzr` pairs.
    /// With its `movi`, that takes fewer instructions from 64 bytes and at
    /// 41-47 and 57-63 (where the `xzr` tail takes two stores), and as many
    /// at the other sizes from 32 (32: `movi` + `stp q` against two `stp
    /// xzr`): there only when another zero fill of the block, with no call
    /// between, can share the register (`reuse_consts`).
    fn vector_zero_fill(&mut self, inst: Inst, n: u64) -> bool {
        if n >= 64 || (n > 32 && n % 16 > 8) {
            return true;
        }
        if n < 32 {
            return false;
        }
        if self.c.zf_block != self.cur_block {
            self.c.zf_block = self.cur_block;
            let mut shared = std::mem::take(&mut self.c.zf_shared);
            shared.clear();
            self.zero_fill_sharing(&mut shared);
            shared.sort_unstable();
            self.c.zf_shared = shared;
        }
        self.c.zf_shared.binary_search(&inst).is_ok()
    }

    /// The zero fills of the current block that another zero fill can
    /// share a zeroed vector register with: a neighbor fill with no call
    /// (or other instruction that clears `reuse_consts`'s cache) between.
    /// One pass over the block.
    fn zero_fill_sharing(&self, out: &mut Vec<Inst>) {
        let insts = self.f.block_insts(Block::new(self.cur_block as usize));
        // A fill that shares the register (Some(Some(i))), a barrier
        // (Some(None)), or neither (None).
        let probe = |i: Inst| -> Option<Option<Inst>> {
            match *self.f.inst(i) {
                InstData::MemOp { kind, args: [_, src, len] } => {
                    let limit = match kind {
                        MemOpKind::Move => 16,
                        MemOpKind::Copy => 384,
                        _ => 192,
                    };
                    match self.iconst(len).filter(|&l| l <= limit) {
                        None => Some(None),
                        Some(l) => (kind == MemOpKind::Set
                            && l >= 32
                            && self.iconst(src).is_some_and(|b| b & 0xff == 0))
                        .then_some(Some(i)),
                    }
                }
                InstData::TlsAddr { .. } => Some(None),
                ref d if d.is_call() => Some(None),
                _ => None,
            }
        };
        // Consecutive fills with no barrier between share with each other.
        let mut prev: Option<Inst> = None;
        let mut prev_added = false;
        for &i in insts {
            match probe(i) {
                None => {}
                Some(None) => prev = None,
                Some(Some(f)) => {
                    if let Some(p) = prev {
                        if !prev_added {
                            out.push(p);
                        }
                        out.push(f);
                        prev_added = true;
                    } else {
                        prev_added = false;
                    }
                    prev = Some(f);
                }
            }
        }
    }

    /// `r` is a constant that `reuse_consts` may share within its block.
    fn mark_fresh(&mut self, r: Reg) {
        let k = r.as_vreg().unwrap().0 as usize;
        if self.c.fresh_const.len() <= k {
            self.c.fresh_const.resize(k + 1, false);
        }
        self.c.fresh_const[k] = true;
    }
}

pub(super) fn fsize(ty: Type) -> FSize {
    if ty == Type::F16 { FSize::H } else if ty == Type::F32 { FSize::S } else { FSize::D }
}

/// The flag-setting immediate operation for `a + k` (`add`) or `a - k` on
/// `bits`-bit values (32 or 64) and its immediate: `adds`/`subs` of `k`, or
/// the opposite operation of `-k` when only that one fits (`x + (-1)`, a
/// `checked_sub(1)` written as an add: `subs x, #1`, not `mov #-1; adds`).
///
/// For `k` neither 0 nor `2^(bits-1)`, `adds rn, #k` and `subs rn, #m` with
/// `m = 2^bits - k` leave the same result and the same NZCV. `subs` is
/// `AddWithCarry(rn, NOT(m), 1)` and `NOT(m) = k - 1`, so both compute the
/// unsigned sum `UInt(rn) + k` (same result, N, Z and C) and the signed sum
/// `SInt(rn) + SInt(k)` (`SInt(k - 1) + 1 = SInt(k)` unless `k = 2^(bits-1)`:
/// same V). The same holds with the roles swapped (`subs rn, #k` against
/// `adds rn, #m`), so the overflow condition of the operation (C for the
/// unsigned ones, V for the signed ones) does not change.
pub(super) fn overflow_imm(add: bool, k: u64, bits: u32) -> Option<(AluOp, (u16, bool))> {
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let k = k & mask;
    if let Some(i) = imm12(k) {
        return Some((if add { AluOp::Adds } else { AluOp::Subs }, i));
    }
    if !matches!(bits, 32 | 64) || k == 0 || k == 1u64 << (bits - 1) {
        return None;
    }
    imm12(k.wrapping_neg() & mask).map(|i| (if add { AluOp::Subs } else { AluOp::Adds }, i))
}

use whizzler_codegen::LibCall;
