//! Lowering of non-terminator instructions.
//!
//! Operand discipline (keeps use counts exact): every IR operand reference
//! is turned into exactly one of `reg(v)`, `extend_to_32/extend_to_64(v)` or an absorbed
//! immediate (`consume(v)`), never two of them.
//!
//! The scalar operations are also available on plain registers
//! (`unary_rr`, `binary_rrr`): the lane-wise fallback of the vector
//! lowering reuses them.

use whizzler_codegen::{LibCall, TlsModel};

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn lower_inst(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        match *f.inst(inst) {
            InstData::LandingPad => {
                // The unwinder enters the block with the exception pointer in rax.
                let r = f.first_result(inst);
                if self.c.uses[r.index()] > 0 {
                    let rd = self.value_vreg(r);
                    self.emit(MInst::Mov { rd, rm: preg_to_reg(RAX) });
                }
            }
            InstData::Iconst { ty, imm } => {
                let rd = self.value_vreg(f.first_result(inst));
                self.emit(MInst::MovImm { sz: alu_size(ty), rd, value: imm as u64 & ty.mask() });
            }
            InstData::Fconst { ty, bits } => {
                let rd = self.value_vreg(f.first_result(inst));
                self.emit(MInst::FConst { sz: float_size(ty), rd, bits });
            }
            InstData::Unary { op, ty, arg } => self.lower_unary(inst, op, ty, arg)?,
            InstData::Binary { op, args } => self.lower_binary(inst, op, args[0], args[1])?,
            InstData::Overflow { op, args } => {
                let flag = f.result(inst, 1);
                let flag_used = self.c.uses[flag.index()] > 0;
                let cc = self.emit_overflow(inst, op, args[0], args[1]);
                if flag_used {
                    let rd = self.value_vreg(flag);
                    self.emit(MInst::Setcc { cc, rd });
                }
            }
            InstData::Icmp { cc, args } => {
                let rd = self.value_vreg(f.first_result(inst));
                let c = self.emit_icmp(cc, args[0], args[1], Some(inst), inst);
                self.emit(MInst::Setcc { cc: c, rd });
            }
            InstData::Fcmp { cc, args } => {
                let rd = self.value_vreg(f.first_result(inst));
                let c = self.emit_fcmp(cc, args[0], args[1]);
                self.emit(MInst::Setcc { cc: c, rd });
            }
            InstData::Select { cond, args } => self.lower_select(inst, cond, args[0], args[1])?,
            InstData::Load { ty, addr, offset, .. } => {
                let rd = self.value_vreg(f.first_result(inst));
                self.lower_load(rd, ty, addr, offset, inst)?;
            }
            InstData::Store { .. } if self.pair_copy(inst) => {}
            InstData::Store { flags, value, addr, offset }
                if !flags.contains(MemFlags::VOLATILE) && self.store_update(inst, value, addr, offset) => {}
            InstData::Store { flags, value, addr, offset } => {
                let ty = self.value_type(value);
                if ty.is_int()
                    && let Some(imm) = self.imm32_const(value)
                {
                    self.consume(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.c.volatile_imm_store |= flags.contains(MemFlags::VOLATILE);
                    self.emit(MInst::StoreImm { sz: native_size(ty), imm, mem });
                } else {
                    let rs = self.value_reg(value);
                    let mem = self.amode(addr, offset as i64, inst);
                    self.emit(MInst::Store { op: store_op(ty), rs, mem });
                }
            }
            InstData::VariadicStart if crate::abi::uses_win64(&self.f.sig, self.c.win64) => {
                let count = self.f.sig.variadic_from.ok_or_else(|| CodegenError::Abi("va_start outside variadic function".into()))?;
                let rd = self.value_vreg(f.first_result(inst));
                self.emit(MInst::Lea { sz: Sz::Q, rd, mem: AMode::InArg { off: i32::from(count) * 8 } });
            }
            InstData::VariadicStart => return unsupported("initializing a native variadic argument list on x86-64"),
            InstData::StackAddr { slot, offset } => {
                let rd = self.value_vreg(f.first_result(inst));
                self.stack_addr(rd, slot, offset);
            }
            InstData::SymbolAddr { sym, offset } => {
                let rd = self.value_vreg(f.first_result(inst));
                let (target, got) = self.symbol_target(sym)?;
                self.emit(MInst::SymbolAddr { rd, target, offset, got });
            }
            InstData::TlsAddr { data } if let Some(initial) = self.static_tls_block(data) => {
                let rd = self.value_vreg(f.first_result(inst));
                self.emit(MInst::TlsExec { rd, target: RelocTarget::Data(data), initial });
            }
            InstData::TlsAddr { data } => {
                let rd = self.value_vreg(f.first_result(inst));
                // PE TLS reads the TEB using RAX and RCX. Other targets call
                // a TLS accessor and need the usual call-clobber set.
                let clobbers = if self.c.win64 {
                    PRegSet::EMPTY.with(RAX).with(RCX)
                } else {
                    self.c.has_calls = true;
                    call_clobbers(false)
                };
                let info = self.push_call_info(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY.with(RAX), clobbers, ..Default::default() });
                self.emit(MInst::TlsAddr { target: RelocTarget::Data(data), info });
                self.emit(MInst::Mov { rd, rm: preg_to_reg(RAX) });
            }
            InstData::Call { callee, args } => {
                let args: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
                if callee == whizzler_codegen::legalize::libcall_func_id(whizzler_codegen::stack_protect::GUARD_CALL) {
                    self.lower_stack_guard(inst);
                } else if whizzler_codegen::legalize::func_id_libcall(callee).is_none()
                    && self.decls.func(callee).name.starts_with("__whizzler_is_constant")
                {
                    // `is_val_statically_known` not decided by the optimizer: false.
                    for a in &args {
                        self.consume(*a);
                    }
                    let rd = self.value_vreg(f.first_result(inst));
                    self.emit(MInst::MovImm { sz: Sz::L, rd, value: 0 });
                } else if let Some(lc) = whizzler_codegen::legalize::func_id_libcall(callee) {
                    let sig = whizzler_codegen::legalize::libcall_signature(lc);
                    if self.c.win64 && sig.params.iter().chain(&sig.returns).any(|p| p.ty == Type::I128) {
                        self.win64_wide_libcall(inst, lc, &sig, &args);
                    } else {
                        self.lower_call(inst, &sig, Ok(RelocTarget::LibCall(lc)), &args)?;
                    }
                } else if let Some(desc) = self.decls.func(callee).name.strip_prefix(crate::X86_ASM_PREFIX) {
                    self.lower_asm(inst, desc, &args)?;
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
            InstData::MemOp { kind, args } => self.lower_memop(kind, args)?,
            InstData::AtomicLoad { ty, addr, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic load of {ty}"));
                }
                // x86 loads are acquire loads (TSO).
                let rd = self.value_vreg(f.first_result(inst));
                self.lower_load(rd, ty, addr, 0, inst)?;
            }
            InstData::AtomicStore { order, value, addr } => {
                let ty = self.value_type(value);
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic store of {ty}"));
                }
                let rs = self.value_reg(value);
                let mem = self.amode(addr, 0, inst);
                if order == AtomicOrdering::SeqCst {
                    let rd = self.new_int();
                    self.emit(MInst::Xchg { sz: native_size(ty), rd, rs, mem });
                } else {
                    self.emit(MInst::Store { op: store_op(ty), rs, mem });
                }
            }
            InstData::AtomicRmw { op, ty, addr, value, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic rmw of {ty}"));
                }
                let rd = self.value_vreg(f.first_result(inst));
                let sz = native_size(ty);
                if self.c.uses[f.first_result(inst).index()] == 0
                    && let Some(imm) = self.imm32_const(value)
                    && let Some(op) = match op {
                        AtomicRmwOp::Add => Some(AluOp::Add),
                        AtomicRmwOp::Sub => Some(AluOp::Sub),
                        AtomicRmwOp::And => Some(AluOp::And),
                        AtomicRmwOp::Or => Some(AluOp::Or),
                        AtomicRmwOp::Xor => Some(AluOp::Xor),
                        _ => None,
                    }
                {
                    self.consume(value);
                    let mem = self.amode(addr, 0, inst);
                    self.emit(MInst::AluMemImm { sz, op, mem, imm, locked: true });
                    return Ok(());
                }
                let rs = self.value_reg(value);
                let mem = self.amode(addr, 0, inst);
                let lop = match op {
                    AtomicRmwOp::Xchg => {
                        self.emit(MInst::Xchg { sz, rd, rs, mem });
                        return Ok(());
                    }
                    AtomicRmwOp::Add | AtomicRmwOp::Sub => {
                        self.emit(MInst::LockXadd { sz, sub: op == AtomicRmwOp::Sub, rd, rs, mem });
                        return Ok(());
                    }
                    AtomicRmwOp::And => RmwOp::And,
                    AtomicRmwOp::Nand => RmwOp::Nand,
                    AtomicRmwOp::Or => RmwOp::Or,
                    AtomicRmwOp::Xor => RmwOp::Xor,
                    AtomicRmwOp::Smin => RmwOp::Smin,
                    AtomicRmwOp::Smax => RmwOp::Smax,
                    AtomicRmwOp::Umin => RmwOp::Umin,
                    AtomicRmwOp::Umax => RmwOp::Umax,
                };
                self.emit(MInst::AtomicRmwLoop { op: lop, sz, mem, rs });
                self.emit(MInst::Mov { rd, rm: preg_to_reg(RAX) });
            }
            InstData::AtomicCas { ty, addr, expected, replacement, .. } => {
                if !ty.is_int() || ty == Type::I128 {
                    return unsupported(format!("atomic cas of {ty}"));
                }
                let rd = self.value_vreg(f.first_result(inst));
                let rexp = self.value_reg(expected);
                let rnew = self.value_reg(replacement);
                let mem = self.amode(addr, 0, inst);
                self.emit(MInst::Mov { rd: preg_to_reg(RAX), rm: rexp });
                self.emit(MInst::LockCmpxchg { sz: native_size(ty), mem, rnew });
                self.emit(MInst::Mov { rd, rm: preg_to_reg(RAX) });
            }
            InstData::LifetimeStart { .. } | InstData::LifetimeEnd { .. } => {}
            InstData::Fence { order } => {
                if order == AtomicOrdering::SeqCst {
                    self.emit(MInst::Mfence);
                }
            }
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

    fn store_update(&mut self, store: Inst, value: Value, addr: Value, offset: i32) -> bool {
        let f = self.f;
        let ty = self.value_type(value);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            return false;
        }
        let Some(update) = self.fusable(value, store) else { return false };
        let InstData::Binary { op, args: [a, b] } = *f.inst(update) else { return false };
        let op = match op {
            BinaryOp::Iadd => AluOp::Add,
            BinaryOp::Isub => AluOp::Sub,
            BinaryOp::Band => AluOp::And,
            BinaryOp::Bor => AluOp::Or,
            BinaryOp::Bxor => AluOp::Xor,
            _ => return false,
        };
        let (old, constant) = if op.commutes() && self.iconst(a).is_some() { (b, a) } else { (a, b) };
        let (Some(load), Some(imm)) = (self.fusable(old, update), self.imm32_const(constant)) else { return false };
        let InstData::Load { addr: from, offset: off, .. } = *f.inst(load) else { return false };
        if f.resolve(from) != f.resolve(addr) || off != offset {
            return false;
        }
        let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
        if preceding.iter().rev().find(|&&i| !f.inst(i).is_pure()) != Some(&load) {
            return false;
        }
        self.fuse(update);
        self.fuse(load);
        self.consume(from);
        self.consume(constant);
        let mem = self.amode(addr, offset as i64, store);
        self.emit(MInst::AluMemImm { sz: native_size(ty), op, mem, imm, locked: false });
        true
    }

    fn lower_load(&mut self, rd: Reg, ty: Type, addr: Value, offset: i32, inst: Inst) -> R<()> {
        let op = load_op(ty);
        // A Win64 symbol address is RIP-relative. Fold it directly into the
        // load, including an atomic acquire load of an import or heap handle.
        if self.c.win64 && let Some(&InstData::SymbolAddr { sym, offset: base }) = self.f.value_inst_data(self.f.resolve(addr))
            && let Some(offset) = offset.checked_add(base)
        {
            let (target, _) = self.symbol_target(sym)?;
            self.consume(addr);
            self.emit(MInst::LoadSymbol { op, rd, target, offset });
        } else {
            let mem = self.amode(addr, i64::from(offset), inst);
            self.emit(MInst::Load { op, rd, mem });
        }
        Ok(())
    }

    /// Is the address of a symbol with linkage `l` loaded from the GOT?
    /// On ELF a default-visibility definition can be preempted when it ends
    /// up in a shared object, so it goes through the GOT too (the linker
    /// relaxes the load to a `lea` when the symbol binds locally).
    fn through_got(&self, l: Linkage) -> bool {
        if self.c.win64 { return false; }
        matches!(l, Linkage::Import | Linkage::Weak) || (!self.darwin && matches!(l, Linkage::Export | Linkage::WeakImport))
    }

    /// The stack-protector guard value (`whizzler_codegen::stack_protect`):
    /// `%fs:0x28` on Linux (the TCB's `stack_guard`, glibc and musl),
    /// `___stack_chk_guard` through the GOT on Darwin, `__security_cookie`
    /// (MSVC) or `__stack_chk_guard` (MinGW) on Windows.
    fn lower_stack_guard(&mut self, inst: Inst) {
        let rd = self.value_vreg(self.f.first_result(inst));
        if self.c.win64 {
            let target = if self.c.msvc { LibCall::SecurityCookie } else { LibCall::StackChkGuard };
            self.emit(MInst::LoadSymbol { op: LoadOp::Q64, rd, target: RelocTarget::LibCall(target), offset: 0 });
        } else if self.darwin {
            let addr = self.new_int();
            self.emit(MInst::SymbolAddr { rd: addr, target: RelocTarget::LibCall(LibCall::StackChkGuard), offset: 0, got: true });
            self.emit(MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Base { base: addr, disp: 0 } });
        } else {
            self.emit(MInst::LoadFs { rd, disp: 0x28 });
        }
    }

    /// Some(initial exec?) for an ELF thread-local in the static TLS block, `None` for `__tls_get_addr`.
    fn static_tls_block(&self, data: DataId) -> Option<bool> {
        match self.c.tls?.model_for(self.decls.data(data).linkage) {
            TlsModel::LocalExec => Some(false),
            TlsModel::InitialExec => Some(true),
            TlsModel::GeneralDynamic | TlsModel::LocalDynamic => None,
        }
    }

    pub(super) fn symbol_target(&self, sym: Symbol) -> R<(RelocTarget, bool)> {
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

    /// Address mode for an access at `addr + offset`:
    /// `[base + index << shift + disp]`, folding constant offsets, stack
    /// slots, and one add with an optionally scaled index.
    /// 8-byte loads from `[s + o]`, `[s + o + 8]` stored only to `[d + p]`,
    /// `[d + p + 8]`: one 16-byte `movups` load and store (8 bytes of code
    /// instead of 16), as a copy of 16 bytes or more is.
    ///
    /// * A run of stores ending at `last`, each of a single-use load, all
    ///   loads before the first store with no memory write since: the
    ///   loads, then the stores, in pairs where the offsets allow.
    /// * A copy that alternates (load, store, load, store) where the first
    ///   store cannot overlap the second load.
    fn pair_copy(&mut self, last: Inst) -> bool {
        let f = self.f;
        let k = self.cur_pos;
        let insts = f.block_insts(Block(self.cur_block));
        if k == 0 || insts.get(k) != Some(&last) {
            return false;
        }
        let store = |me: &Self, i: Inst| match *f.inst(i) {
            InstData::Store { flags, value, addr, offset }
                if !flags.contains(MemFlags::VOLATILE) && !me.c.fused[i.index()] && me.c.hoist_to[i.index()] == NONE =>
            {
                Some((f.resolve(value), f.resolve(addr), offset))
            }
            _ => None,
        };
        let load = |me: &Self, v: Value| -> Option<(Inst, Value, i32)> {
            let i = f.value_inst(v)?;
            match *f.inst(i) {
                InstData::Load { ty: Type::I64, flags, addr, offset }
                    if !flags.contains(MemFlags::VOLATILE)
                        && me.c.uses[v.index()] == 1
                        && me.c.inst_block[i.index()] == me.cur_block
                        && !me.c.fused[i.index()]
                        && me.c.hoist_to[i.index()] == NONE =>
                {
                    Some((i, f.resolve(addr), offset))
                }
                _ => None,
            }
        };
        let color = |me: &Self, i: Inst| me.c.inst_color[i.index()];
        let Some((v_last, d, _)) = store(self, last) else { return false };
        // (store, load, store offset, load offset), last store first.
        let mut run: SmallVec<[(Inst, Inst, i32, i32); 8]> = SmallVec::new();
        let mut src = None;
        let mut j = k + 1;
        while j > 0 && run.len() < 16 {
            let si = insts[j - 1];
            let Some((v, sd, so)) = store(self, si) else { break };
            let Some((li, ls, lo)) = load(self, v) else { break };
            if sd != d || *src.get_or_insert(ls) != ls {
                break;
            }
            run.push((si, li, so, lo));
            j -= 1;
        }
        run.reverse();
        let pairs = |run: &[(Inst, Inst, i32, i32)]| {
            let mut out: SmallVec<[(usize, bool); 8]> = SmallVec::new();
            let mut i = 0;
            while i < run.len() {
                let pair = i + 1 < run.len()
                    && run[i].2.checked_add(8) == Some(run[i + 1].2)
                    && run[i].3.checked_add(8) == Some(run[i + 1].3);
                out.push((i, pair));
                i += if pair { 2 } else { 1 };
            }
            out
        };
        if run.len() >= 2 {
            // Drop leading stores whose loads follow an earlier one of the run.
            while run.len() >= 2 && !run.iter().all(|r| color(self, r.1) + 1 == color(self, run[0].0)) {
                run.remove(0);
            }
            let groups = pairs(&run);
            if run.len() >= 2 && groups.iter().any(|g| g.1) {
                let (s, n) = (src.unwrap(), run.len());
                for &(_, li, _, _) in &run {
                    self.fuse(li);
                }
                for &(si, ..) in &run[..n - 1] {
                    self.c.fused[si.index()] = true;
                }
                for _ in 1..n {
                    self.consume(s);
                    self.consume(d);
                }
                let (so0, lo0) = (run[0].2, run[0].3);
                let lm = self.amode(s, lo0 as i64, run[0].1);
                let sm = self.amode(d, so0 as i64, run[0].0);
                let mut regs: SmallVec<[Reg; 8]> = SmallVec::new();
                for &(i, pair) in &groups {
                    let (op, rd) = if pair { (LoadOp::V128, self.new_vec()) } else { (load_op(Type::I64), self.new_int()) };
                    self.emit(MInst::Load { op, rd, mem: shift_amode(lm, run[i].3 - lo0) });
                    regs.push(rd);
                }
                for (&(i, pair), &rs) in groups.iter().zip(&regs) {
                    let op = if pair { StoreOp::V128 } else { store_op(Type::I64) };
                    self.emit(MInst::Store { op, rs, mem: shift_amode(sm, run[i].2 - so0) });
                }
                return true;
            }
        }
        // Alternating: load, store `s1`, load (right before `last`), `last`.
        if k < 2 || f.value_inst(v_last) != Some(insts[k - 1]) {
            return false;
        }
        let s1 = insts[k - 2];
        let Some((v1, a1, o1)) = store(self, s1) else { return false };
        let o2 = match *f.inst(last) {
            InstData::Store { offset, .. } => offset,
            _ => return false,
        };
        if a1 != d || o1.checked_add(8) != Some(o2) {
            return false;
        }
        let (Some((l1, la1, lo1)), Some((l2, la2, lo2))) = (load(self, v1), load(self, v_last)) else { return false };
        if la1 != la2 || lo1.checked_add(8) != Some(lo2) {
            return false;
        }
        // The second load moves above the first store.
        if color(self, l1) + 1 != color(self, s1) || color(self, l2) != color(self, s1) {
            return false;
        }
        let disjoint = if la2 == a1 {
            lo2 as i64 >= o1 as i64 + 8 || lo2 as i64 + 8 <= o1 as i64
        } else {
            match (f.value_inst_data(la2), f.value_inst_data(a1)) {
                (Some(&InstData::StackAddr { slot: x, .. }), Some(&InstData::StackAddr { slot: y, .. })) => x != y,
                _ => false,
            }
        };
        if !disjoint {
            return false;
        }
        self.fuse(l1);
        self.fuse(l2);
        self.c.fused[s1.index()] = true;
        // The second users of both addresses (the other load, the other store).
        self.consume(la1);
        self.consume(a1);
        let x = self.new_vec();
        let lm = self.amode(la1, lo1 as i64, l1);
        self.emit(MInst::Load { op: LoadOp::V128, rd: x, mem: lm });
        let sm = self.amode(a1, o1 as i64, s1);
        self.emit(MInst::Store { op: StoreOp::V128, rs: x, mem: sm });
        true
    }

    pub(super) fn amode(&mut self, addr: Value, offset: i64, user: Inst) -> AMode {
        let mut a = self.f.resolve(addr);
        let mut disp = offset;
        let mut user = user;
        // a = x + const
        while let Some(d) = self.fusable(a, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
        {
            let (x, k) = if self.iconst(args[1]).is_some() { (args[0], args[1]) } else { (args[1], args[0]) };
            let Some(c) = self.iconst(k) else { break };
            let nd = disp.wrapping_add(c as i64);
            if nd != nd as i32 as i64 || self.iconst(x).is_some() {
                break;
            }
            self.fuse(d);
            self.consume(k);
            disp = nd;
            a = self.f.resolve(x);
            user = d;
        }
        if disp != disp as i32 as i64 {
            let rn = self.value_reg(a);
            let c = self.load_const(Sz::Q, disp as u64);
            return AMode::Index { base: rn, index: c, shift: 0, disp: 0 };
        }
        let disp = disp as i32;
        if let Some((slot, off)) = self.frame_slot(a, disp) {
            self.consume(a);
            return AMode::Slot { slot, off };
        }
        if let Some(d) = self.fusable(a, user)
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
            && self.iconst(args[0]).is_none()
            && self.iconst(args[1]).is_none()
        {
            self.fuse(d);
            return self.add_amode(d, args[0], args[1], disp);
        }
        // `x + y` / `x + (y << k)` only used as the address of loads and
        // stores of its block: every one of them takes the indexed mode
        // and the add dies (its operands get one more reader each). Not
        // with a displacement: `d(b, i, s)` has no one-instruction arm64
        // translation, unlike `(b, i, s)`.
        if disp == 0
            && self.c.other_uses[a.index()] == 0
            && let Some(d) = self.f.value_inst(a)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE
            && let InstData::Binary { op: BinaryOp::Iadd, args } = *self.f.inst(d)
            && self.iconst(args[0]).is_none()
            && self.iconst(args[1]).is_none()
        {
            self.consume(a);
            let (x, y) = (self.f.resolve(args[0]), self.f.resolve(args[1]));
            for (b, i) in [(x, y), (y, x)] {
                if b != i && let Some((_, src, _, shift)) = self.scaled_index(i, d) {
                    let s = self.f.resolve(src);
                    self.c.uses[b.index()] += 1;
                    self.c.uses[s.index()] += 1;
                    return self.indexed_amode(b, s, shift, disp);
                }
            }
            self.c.uses[x.index()] += 1;
            self.c.uses[y.index()] += 1;
            return self.indexed_amode(x, y, 0, disp);
        }
        let base = self.value_reg(a);
        AMode::Base { base, disp }
    }

    fn frame_slot(&self, addr: Value, disp: i32) -> Option<(u32, i32)> {
        let InstData::StackAddr { slot, offset } = *self.f.value_inst_data(self.f.resolve(addr))? else { return None };
        if self.c.win64 && self.f.slots[slot.index()].align > 16 {
            return None;
        }
        Some((slot.0, offset.checked_add(disp)?))
    }

    fn indexed_amode(&mut self, base: Value, index: Value, shift: u8, disp: i32) -> AMode {
        if let Some((slot, off)) = self.frame_slot(base, disp) {
            self.consume(base);
            AMode::SlotIndex { slot, off, index: self.value_reg(index), shift }
        } else {
            AMode::Index { base: self.value_reg(base), index: self.value_reg(index), shift, disp }
        }
    }

    /// A single-use value computed as a SIB scale times an index.
    fn scaled_index(&self, v: Value, user: Inst) -> Option<(Inst, Value, Value, u8)> {
        let d = self.fusable(v, user)?;
        let InstData::Binary { op, args: [a, b] } = *self.f.inst(d) else { return None };
        let (index, scale, shift) = match op {
            BinaryOp::Ishl => (a, b, self.iconst(b)? % u64::from(self.value_type(v).bits())),
            BinaryOp::Imul => {
                let (index, scale) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                let k = self.iconst(scale)?;
                if !k.is_power_of_two() { return None; }
                (index, scale, u64::from(k.trailing_zeros()))
            }
            _ => return None,
        };
        (1..=3).contains(&shift).then_some((d, index, scale, shift as u8))
    }

    fn scaled_add(&mut self, d: Inst, x: Value, y: Value, disp: i32) -> Option<AMode> {
        for (base, scaled) in [(x, y), (y, x)] {
            if let Some((di, index, scale, shift)) = self.scaled_index(scaled, d) {
                self.fuse(di);
                self.consume(scale);
                return Some(self.indexed_amode(base, index, shift, disp));
            }
        }
        None
    }

    fn add_amode(&mut self, d: Inst, x: Value, y: Value, disp: i32) -> AMode {
        if let Some(mem) = self.scaled_add(d, x, y, disp) {
            return mem;
        }
        self.indexed_amode(x, y, 0, disp)
    }

    /// A single-use load of type `ty` that can be folded into `user` as a
    /// memory operand.
    pub(super) fn mem_operand(&mut self, v: Value, user: Inst, ty: Type) -> Option<AMode> {
        let d = self.fusable(v, user)?;
        let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d) else { return None };
        if lty != ty {
            return None;
        }
        self.fuse(d);
        Some(self.amode(addr, offset as i64, d))
    }

    /// `uext(lo) | (uext(hi) << 32)` of two i32 loads of adjacent words
    /// (`a | b`, computed by `inst`) with no store since: the address of
    /// the 64-bit word they make up (forwarding rebuilt an 8-byte copy
    /// from its two fields; a load is one instruction, the shift and the
    /// or are two).
    fn halves_word(&mut self, inst: Inst, a: Value, b: Value) -> Option<AMode> {
        let f = self.f;
        let color = self.c.inst_color[inst.index()];
        let blk = self.c.inst_block[inst.index()];
        let load32 = |me: &Self, v: Value| -> Option<(Value, i32)> {
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.value_inst_data(f.resolve(v))? else { return None };
            let d = f.value_inst(f.resolve(arg))?;
            let InstData::Load { ty: Type::I32, flags, addr, offset } = *f.inst(d) else { return None };
            (!flags.contains(MemFlags::VOLATILE) && me.c.inst_block[d.index()] == blk && me.c.inst_color[d.index()] == color)
                .then(|| (f.resolve(addr), offset))
        };
        for (lo, hi) in [(a, b), (b, a)] {
            let Some((p, o)) = load32(self, lo) else { continue };
            let Some(&InstData::Binary { op: BinaryOp::Ishl, args: sa }) = f.value_inst_data(f.resolve(hi)) else { continue };
            if self.iconst(sa[1]) != Some(32) {
                continue;
            }
            let Some((p2, o2)) = load32(self, sa[0]) else { continue };
            if p2 != p || o.checked_add(4) != Some(o2) {
                continue;
            }
            self.consume(a);
            self.consume(b);
            self.c.uses[p.index()] += 1;
            return Some(self.amode(p, o as i64, inst));
        }
        None
    }

    // ------------------------------------------------------------- unary

    fn lower_unary(&mut self, inst: Inst, op: UnaryOp, ty: Type, arg: Value) -> R<()> {
        let f = self.f;
        let res = f.first_result(inst);
        let aty = self.value_type(arg);
        if op == UnaryOp::Trunc || op == UnaryOp::NonNull {
            return Ok(()); // register alias, see `alias`
        }
        if whizzler_codegen::legalize::is_v128_split(f, inst) {
            // v128 -> (lo, hi) i64 halves (legalized `bitcast.i128`).
            let rn = self.value_reg(arg);
            let (lo, hi) = (f.result(inst, 0), f.result(inst, 1));
            if self.c.uses[lo.index()] > 0 {
                let rd = self.value_vreg(lo);
                self.emit(MInst::XmmToGpr { sz: Sz::Q, rd, rn });
            }
            if self.c.uses[hi.index()] > 0 {
                let rd = self.value_vreg(hi);
                self.emit(MInst::VExtr { size: 3, rd, rn, lane: 1 });
            }
            return Ok(());
        }
        if aty == Type::V128 || ty == Type::V128 {
            return unsupported(format!("{} from {aty} to {ty}", op.name()));
        }
        let rd = self.value_vreg(res);
        // The bits of a value read from memory (`f64::to_bits` of a field,
        // in every `total_cmp`): read them into the other kind of register,
        // instead of a load and a move between the two.
        if op == UnaryOp::Bitcast
            && ty.is_int() != aty.is_int()
            && matches!(ty, Type::I32 | Type::I64 | Type::F32 | Type::F64)
            && ty.bytes() == aty.bytes()
            && let Some(mem) = self.mem_operand(arg, inst, aty)
        {
            self.emit(MInst::Load { op: load_op(ty), rd, mem });
            return Ok(());
        }
        match op {
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                let wide = ty.bits() == 64;
                // Extending loads.
                if let Some(d) = self.fusable(arg, inst)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *f.inst(d)
                {
                    let lop = match (lty, signed, wide) {
                        (Type::I8, false, _) => Some(LoadOp::U8),
                        (Type::I16, false, _) => Some(LoadOp::U16),
                        (Type::I32, false, _) => Some(LoadOp::U32),
                        (Type::I8, true, true) => Some(LoadOp::S8Q),
                        (Type::I8, true, false) => Some(LoadOp::S8L),
                        (Type::I16, true, true) => Some(LoadOp::S16Q),
                        (Type::I16, true, false) => Some(LoadOp::S16L),
                        (Type::I32, true, _) => Some(LoadOp::S32Q),
                        _ => None,
                    };
                    if let Some(lop) = lop {
                        self.fuse(d);
                        let mem = self.amode(addr, offset as i64, d);
                        self.emit(MInst::Load { op: lop, rd, mem });
                        return Ok(());
                    }
                }
                if !signed && self.known_zext(arg) {
                    let rn = self.value_reg(arg);
                    self.emit(MInst::Mov { rd, rm: rn });
                } else {
                    let rn = self.value_reg(arg);
                    self.emit(MInst::Ext { signed, from: native_size(aty), to: if wide && signed { Sz::Q } else { Sz::L }, rd, rn });
                }
            }
            UnaryOp::Ctz | UnaryOp::Clz if aty.bits() >= 32 && self.nonzero_at(inst, arg) => {
                let rn = self.value_reg(arg);
                let op = if op == UnaryOp::Ctz { BitOp::CtzNonZero } else { BitOp::ClzNonZero };
                self.emit(MInst::Bit { op, sz: alu_size(aty), rd, rn });
            }
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let fs = float_size(ty);
                if signed {
                    let rn = if fb < 32 { self.extend_to_32(arg, true) } else { self.value_reg(arg) };
                    self.emit(MInst::IntToF { isz: Sz::min_op_size(fb), fsz: fs, rd, rn });
                } else if fb < 32 {
                    let rn = self.extend_to_32(arg, false);
                    self.emit(MInst::IntToF { isz: Sz::L, fsz: fs, rd, rn });
                } else if fb == 32 {
                    let rn = self.extend_to_64(arg, false);
                    self.emit(MInst::IntToF { isz: Sz::Q, fsz: fs, rd, rn });
                } else {
                    let rn = self.value_reg(arg);
                    self.emit(MInst::U64ToF { fsz: fs, rd, rn });
                }
            }
            _ => {
                let rn = self.value_reg(arg);
                self.unary_rr(op, aty, ty, rd, rn)?;
            }
        }
        Ok(())
    }

    /// A unique incoming branch proved the input to this bit scan nonzero.
    fn nonzero_at(&self, inst: Inst, arg: Value) -> bool {
        let f = self.f;
        let arg = f.resolve(arg);
        if matches!(f.value_inst_data(arg), Some(InstData::Unary { op: UnaryOp::NonNull, .. })) { return true }
        let b = Block(self.c.inst_block[inst.index()]);
        if Some(b) == f.entry_block() || self.c.in_edges[b.index()] != 1 { return false }
        let Some(t) = f.terminator(self.c.last_pred[b.index()]) else { return false };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
        let cond = f.resolve(cond);
        if cond == arg { return then_dest.block == b }
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) else { return false };
        let checks_arg = (f.resolve(x) == arg && self.iconst(y) == Some(0)) || (f.resolve(y) == arg && self.iconst(x) == Some(0));
        checks_arg && ((cc == IntCC::Ne && then_dest.block == b) || (cc == IntCC::Eq && else_dest.block == b))
    }

    /// `rd = op(rn)` on registers; `rn` holds a value of type `aty` (upper
    /// bits undefined), `rd` receives one of type `ty`.
    pub(super) fn unary_rr(&mut self, op: UnaryOp, aty: Type, ty: Type, rd: Reg, rn: Reg) -> R<()> {
        let bits = ty.bits();
        let sz = alu_size(ty);
        // The operand zero-extended to 32 bits when it is narrower.
        let zext32 = |me: &mut Self| {
            if aty.bits() >= 32 {
                rn
            } else {
                let t = me.new_int();
                me.emit(MInst::Ext { signed: false, from: native_size(aty), to: Sz::L, rd: t, rn });
                t
            }
        };
        match op {
            UnaryOp::Ineg => self.emit(MInst::Un { op: UnOp::Neg, sz, rd, rn }),
            UnaryOp::Bnot => self.emit(MInst::Un { op: UnOp::Not, sz, rd, rn }),
            UnaryOp::Clz => {
                if bits >= 32 {
                    self.emit(MInst::Bit { op: BitOp::Clz, sz, rd, rn });
                } else {
                    let t = zext32(self);
                    let c = self.new_int();
                    self.emit(MInst::Bit { op: BitOp::Clz, sz: Sz::L, rd: c, rn: t });
                    self.emit(MInst::AluImm { op: AluOp::Sub, sz: Sz::L, flags: false, rd, rn: c, imm: 32 - bits as i32 });
                }
            }
            UnaryOp::Ctz => {
                if bits >= 32 {
                    self.emit(MInst::Bit { op: BitOp::Ctz, sz, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::Or, sz: Sz::L, flags: false, rd: t, rn, imm: 1 << bits });
                    self.emit(MInst::Bit { op: BitOp::Ctz, sz: Sz::L, rd, rn: t });
                }
            }
            UnaryOp::Popcnt => {
                let t = zext32(self);
                self.emit(MInst::Bit { op: BitOp::Popcnt, sz, rd, rn: t });
            }
            UnaryOp::Bswap => match bits {
                64 | 32 => self.emit(MInst::Un { op: UnOp::Bswap, sz, rd, rn }),
                16 => self.emit(MInst::ShiftImm { op: ShOp::Rol, sz: Sz::W, rd, rn, amt: 8 }),
                _ => self.emit(MInst::Mov { rd, rm: rn }),
            },
            UnaryOp::Bitrev => {
                // Byte swap, then swap nibbles, bit pairs and bits.
                let wide = bits == 64;
                let mut t = self.new_int();
                self.emit(MInst::Un { op: UnOp::Bswap, sz, rd: t, rn });
                for (sh, mask) in [(4u8, 0x0F0F_0F0F_0F0F_0F0Fu64), (2, 0x3333_3333_3333_3333), (1, 0x5555_5555_5555_5555)] {
                    let (a, a2, b, b2, r) = (self.new_int(), self.new_int(), self.new_int(), self.new_int(), self.new_int());
                    self.emit(MInst::ShiftImm { op: ShOp::Shr, sz, rd: a, rn: t, amt: sh });
                    if wide {
                        let m = self.load_const(Sz::Q, mask);
                        self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd: a2, rn: a, rm: m });
                        self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd: b, rn: t, rm: m });
                    } else {
                        self.emit(MInst::AluImm { op: AluOp::And, sz, flags: false, rd: a2, rn: a, imm: mask as u32 as i32 });
                        self.emit(MInst::AluImm { op: AluOp::And, sz, flags: false, rd: b, rn: t, imm: mask as u32 as i32 });
                    }
                    self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd: b2, rn: b, amt: sh });
                    self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd: r, rn: a2, rm: b2 });
                    t = r;
                }
                if bits < 32 {
                    self.emit(MInst::ShiftImm { op: ShOp::Shr, sz: Sz::L, rd, rn: t, amt: (32 - bits) as u8 });
                } else {
                    self.emit(MInst::Mov { rd, rm: t });
                }
            }
            UnaryOp::Sext | UnaryOp::Uext => {
                let signed = op == UnaryOp::Sext;
                self.emit(MInst::Ext { signed, from: native_size(aty), to: if bits == 64 && signed { Sz::Q } else { Sz::L }, rd, rn });
            }
            UnaryOp::Trunc | UnaryOp::NonNull => self.emit(MInst::Mov { rd, rm: rn }),
            UnaryOp::Fneg | UnaryOp::Fabs => self.emit(MInst::FNegAbs { abs: op == UnaryOp::Fabs, sz: float_size(ty), rd, rn }),
            UnaryOp::Sqrt => {
                let o = if ty == Type::F32 { sse::SQRTSS } else { sse::SQRTSD };
                self.emit(MInst::VUn { op: o, rd, rn });
            }
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                let imm = match op {
                    UnaryOp::Floor => 9,
                    UnaryOp::Ceil => 10,
                    UnaryOp::FTrunc => 11,
                    _ => 8,
                };
                let o = if ty == Type::F32 { sse::ROUNDSS } else { sse::ROUNDSD };
                self.emit(MInst::VUnImm { op: o, rd, rn, imm });
            }
            UnaryOp::Round => self.emit(MInst::FRoundAway { sz: float_size(ty), rd, rn }),
            UnaryOp::SToF | UnaryOp::UToF => {
                let signed = op == UnaryOp::SToF;
                let fb = aty.bits();
                let fs = float_size(ty);
                if fb == 64 && !signed {
                    self.emit(MInst::U64ToF { fsz: fs, rd, rn });
                } else if signed {
                    let t = if fb < 32 {
                        let t = self.new_int();
                        self.emit(MInst::Ext { signed: true, from: native_size(aty), to: Sz::L, rd: t, rn });
                        t
                    } else {
                        rn
                    };
                    self.emit(MInst::IntToF { isz: Sz::min_op_size(fb), fsz: fs, rd, rn: t });
                } else {
                    // Zero-extended (to 64 bits) and converted as signed.
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed: false, from: native_size(aty), to: Sz::L, rd: t, rn });
                    self.emit(MInst::IntToF { isz: if fb == 32 { Sz::Q } else { Sz::L }, fsz: fs, rd, rn: t });
                }
            }
            UnaryOp::FToSSat | UnaryOp::FToUSat => {
                let signed = op == UnaryOp::FToSSat;
                let fs = float_size(aty);
                if bits >= 32 {
                    self.emit(MInst::FToInt { signed, isz: sz, fsz: fs, rd, rn });
                } else {
                    let t = self.new_int();
                    self.emit(MInst::FToInt { signed, isz: Sz::L, fsz: fs, rd: t, rn });
                    if signed {
                        let hi = (1u64 << (bits - 1)) - 1;
                        let lo = (-(1i64 << (bits - 1))) as u64 & 0xffff_ffff;
                        let chi = self.load_const(Sz::L, hi);
                        let clo = self.load_const(Sz::L, lo);
                        let t1 = self.new_int();
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: chi });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::L, rd: t1, rn: t, rm: chi });
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t1, rm: clo });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::G, rd, rn: t1, rm: clo });
                    } else {
                        let m = self.load_const(Sz::L, (1u64 << bits) - 1);
                        self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: m });
                        self.emit(MInst::Cmov { sz: Sz::L, cc: Cc::B, rd, rn: t, rm: m });
                    }
                }
            }
            UnaryOp::FPromote => self.emit(MInst::VUn { op: sse::CVTSS2SD, rd, rn }),
            UnaryOp::FDemote => self.emit(MInst::VUn { op: sse::CVTSD2SS, rd, rn }),
            UnaryOp::Bitcast => {
                if ty.is_float() {
                    self.emit(MInst::GprToXmm { sz: Sz::from_bits(ty.bits()), rd, rn });
                } else {
                    self.emit(MInst::XmmToGpr { sz: Sz::from_bits(aty.bits()), rd, rn });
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
            let lo = self.value_reg(a);
            if self.iconst(b) == Some(0) {
                self.consume(b);
                self.emit(MInst::GprToXmm { sz: Sz::Q, rd, rn: lo });
                return Ok(());
            }
            let hi = self.value_reg(b);
            let t = self.new_vec();
            self.emit(MInst::GprToXmm { sz: Sz::Q, rd: t, rn: lo });
            self.emit(MInst::VInsr { size: 3, rd, rn: t, rm: hi, lane: 1 });
            return Ok(());
        }
        if ty == Type::V128 {
            return unsupported(format!("{} on v128", op.name()));
        }
        let bits = ty.bits();
        let sz = alu_size(ty);
        match op {
            BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => {
                if bits == 64 && matches!(op, BinaryOp::Iadd | BinaryOp::Isub) && self.add_with_carry(inst, op, a, b, rd) {
                    return Ok(());
                }
                let aop = match op {
                    BinaryOp::Iadd => AluOp::Add,
                    BinaryOp::Isub => AluOp::Sub,
                    BinaryOp::Band => AluOp::And,
                    BinaryOp::Bor => AluOp::Or,
                    _ => AluOp::Xor,
                };
                if op == BinaryOp::Bor
                    && ty == Type::I64
                    && let Some(mem) = self.halves_word(inst, a, b)
                {
                    self.emit(MInst::Load { op: load_op(ty), rd, mem });
                    return Ok(());
                }
                if op == BinaryOp::Bor && bits >= 32 && self.double_shift(inst, rd, a, b) {
                    return Ok(());
                }
                let (mut a, mut b) = (a, b);
                if aop.commutes() && self.iconst(a).is_some() && self.iconst(b).is_none() {
                    std::mem::swap(&mut a, &mut b);
                }
                if let Some(c) = self.iconst(b) {
                    // Zero-extending masks.
                    if op == BinaryOp::Band && matches!(c, 0xff | 0xffff | 0xffff_ffff) && c != ty.mask() {
                        self.consume(b);
                        let rn = self.value_reg(a);
                        let from = Sz::from_bits(64 - c.leading_zeros());
                        self.emit(MInst::Ext { signed: false, from, to: Sz::L, rd, rn });
                        return Ok(());
                    }
                    let dword_mask = op == BinaryOp::Band && bits == 64 && c <= u64::from(u32::MAX);
                    if let Some(imm) = if dword_mask { Some(c as i32) } else { self.imm32_const(b) } {
                        let sz = if dword_mask { Sz::L } else { sz };
                        self.consume(b);
                        // x + c with x = y + (z << k): one lea.
                        if op == BinaryOp::Iadd
                            && bits >= 32
                            && let Some(d) = self.fusable(a, inst)
                            && let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(d)
                            && self.iconst(args[0]).is_none()
                            && self.iconst(args[1]).is_none()
                        {
                            self.fuse(d);
                            let mem = self.add_amode(d, args[0], args[1], imm);
                            self.emit(MInst::Lea { sz, rd, mem });
                            return Ok(());
                        }
                        let rn = self.value_reg(a);
                        if op == BinaryOp::Isub && imm != i32::MIN {
                            self.emit(MInst::AluImm { op: AluOp::Add, sz, flags: false, rd, rn, imm: imm.wrapping_neg() });
                        } else {
                            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn, imm });
                        }
                        return Ok(());
                    }
                }
                // x + (p <u q): the carry of `cmp p, q` (`adc x, 0`; for
                // `>=`, `sbb x, -1`).
                if op == BinaryOp::Iadd && bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if let Some(du) = self.fusable(y, inst)
                            && let InstData::Unary { op: UnaryOp::Uext, arg: c, .. } = *f.inst(du)
                            && let Some(dc) = self.fusable(c, du)
                            && let InstData::Icmp { cc, args } = *f.inst(dc)
                            && self.value_type(args[0]).bits() <= 64
                            && f.resolve(x) != f.resolve(y)
                        {
                            let (p, q, lt) = match cc {
                                IntCC::Ult => (args[0], args[1], true),
                                IntCC::Ugt => (args[1], args[0], true),
                                IntCC::Uge => (args[0], args[1], false),
                                IntCC::Ule => (args[1], args[0], false),
                                _ => break,
                            };
                            // `emit_icmp` would swap a constant to the right,
                            // and reads the sign flag instead of the carry
                            // for a bound next to the sign bit.
                            if self.iconst(p).is_some() || self.sign_bit_test(if lt { IntCC::Ult } else { IntCC::Uge }, q).is_some() {
                                break;
                            }
                            self.fuse(du);
                            self.fuse(dc);
                            let rn = self.value_reg(x);
                            // Do not let emit_icmp fold a load by swapping the
                            // operands: ADC/SBB needs the carry from p - q,
                            // not an equivalent condition on different flags.
                            let got = self.emit_icmp(if lt { IntCC::Ult } else { IntCC::Uge }, p, q, None, inst);
                            debug_assert!(got == if lt { Cc::B } else { Cc::Ae });
                            let (aop, imm) = if lt { (AluOp::Adc, 0) } else { (AluOp::Sbb, -1) };
                            self.emit(MInst::AluImm { op: aop, sz, flags: false, rd, rn, imm });
                            return Ok(());
                        }
                    }
                }
                if op == BinaryOp::Iadd && bits >= 32 && let Some(mem) = self.scaled_add(inst, a, b, 0) {
                    self.emit(MInst::Lea { sz, rd, mem });
                    return Ok(());
                }
                // Memory operand (the register operand is evaluated first).
                if bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if (x == a || aop.commutes())
                            && f.resolve(x) != f.resolve(y)
                            && self.fusable(y, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty))
                        {
                            let rn = self.value_reg(x);
                            let mem = self.mem_operand(y, inst, ty).unwrap();
                            self.emit(MInst::AluMem { op: aop, sz, rd, rn, mem });
                            return Ok(());
                        }
                    }
                }
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                self.emit(MInst::Alu { op: aop, sz, flags: false, rd, rn, rm });
            }
            BinaryOp::Imul => {
                for (x, y) in [(a, b), (b, a)] {
                    if let Some(c) = self.iconst(y) {
                        if c.is_power_of_two() {
                            self.consume(y);
                            let rn = self.value_reg(x);
                            self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn, amt: c.trailing_zeros() as u8 });
                            return Ok(());
                        }
                        if matches!(c, 3 | 5 | 9) && bits >= 32 {
                            self.consume(y);
                            let rn = self.value_reg(x);
                            let shift = (c - 1).trailing_zeros() as u8;
                            self.emit(MInst::Lea { sz, rd, mem: AMode::Index { base: rn, index: rn, shift, disp: 0 } });
                            return Ok(());
                        }
                        if let Some(imm) = self.imm32_const(y) {
                            self.consume(y);
                            if bits >= 32 && let Some(mem) = self.mem_operand(x, inst, ty) {
                                self.emit(MInst::ImulMemImm { sz, rd, mem, imm });
                                return Ok(());
                            }
                            let rn = self.value_reg(x);
                            self.emit(MInst::AluImm { op: AluOp::Imul, sz, flags: false, rd, rn, imm });
                            return Ok(());
                        }
                    }
                }
                if bits >= 32 {
                    for (x, y) in [(a, b), (b, a)] {
                        if self.fusable(y, inst).is_some_and(|d| matches!(f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty)) {
                            let rn = self.value_reg(x);
                            let mem = self.mem_operand(y, inst, ty).unwrap();
                            self.emit(MInst::AluMem { op: AluOp::Imul, sz, rd, rn, mem });
                            return Ok(());
                        }
                    }
                }
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                self.emit(MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn, rm });
            }
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                let count = self.shift_count(b, inst, bits);
                let rn = self.value_reg(a);
                if let Some(k) = self.iconst(count) {
                    self.consume(count);
                    self.shift_imm(op, ty, rd, rn, (k % u64::from(bits)) as u8);
                } else {
                    let rm = self.value_reg(count);
                    self.binary_rrr(op, ty, rd, rn, rm)?;
                }
            }
            _ => {
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                self.binary_rrr(op, ty, rd, rn, rm)?;
            }
        }
        Ok(())
    }

    /// Combine complementary constant shifts, or the zero-count-safe
    /// variable carry from i128 legalization, into one SHLD/SHRD.
    fn double_shift(&mut self, user: Inst, rd: Reg, a: Value, b: Value) -> bool {
        let f = self.f;
        let bits = u64::from(self.value_type(a).bits());
        for (word, carry) in [(a, b), (b, a)] {
            let (Some(w), Some(c)) = (self.fusable(word, user), self.fusable(carry, user)) else { continue };
            let InstData::Binary { op, args: [x, n] } = *f.inst(w) else { continue };
            let InstData::Binary { op: cross, args: [mut y, m] } = *f.inst(c) else { continue };
            if !matches!((op, cross), (BinaryOp::Ishl, BinaryOp::Ushr) | (BinaryOp::Ushr, BinaryOp::Ishl)) { continue; }
            let amt = if let (Some(k), Some(j)) = (self.iconst(n), self.iconst(m)) {
                if k % bits + j % bits != bits { continue; }
                self.consume(n);
                Some((k % bits) as u8)
            } else {
                // (x << n) | ((y >> 1) >> !n), and its right-shift mirror.
                // At n % bits == 0 the carry is zero, as required by x86.
                let Some(&InstData::Unary { op: UnaryOp::Bnot, arg, .. }) = f.value_inst_data(f.resolve(m)) else { continue };
                if f.resolve(arg) != f.resolve(n) { continue; }
                let Some(first) = self.fusable(y, c) else { continue };
                let InstData::Binary { op: first_op, args: [src, one] } = *f.inst(first) else { continue };
                if first_op != cross || self.iconst(one) != Some(1) { continue; }
                self.fuse(first);
                self.consume(one);
                y = src;
                None
            };
            self.fuse(w);
            self.fuse(c);
            self.consume(m);
            let rn = self.value_reg(x);
            let rm = self.value_reg(y);
            if amt.is_none() {
                let count = self.value_reg(n);
                self.emit(MInst::Mov { rd: preg_to_reg(RCX), rm: count });
            }
            self.emit(MInst::DoubleShift { left: op == BinaryOp::Ishl, sz: alu_size(self.value_type(a)), rd, rn, rm, amt });
            return true;
        }
        false
    }

    /// x86 and the narrow-shift expansion below only observe the low
    /// log2(width) bits. Strip single-use masks and extensions preserving them.
    fn shift_count(&mut self, mut count: Value, mut user: Inst, bits: u32) -> Value {
        let needed = u64::from(bits - 1);
        while let Some(d) = self.fusable(count, user) {
            count = match *self.f.inst(d) {
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, arg, .. } => arg,
                InstData::Binary { op: BinaryOp::Band, args: [a, b] } => {
                    let (src, mask) = if self.iconst(a).is_some() { (b, a) } else { (a, b) };
                    if !self.iconst(mask).is_some_and(|k| k & needed == needed) { break; }
                    self.consume(mask);
                    src
                }
                _ => break,
            };
            self.fuse(d);
            user = d;
        }
        count
    }

    /// The legalized high word is (a +/- b) +/- uext(carry), with the
    /// unsigned low-word overflow operation in the same block. Keep CF in
    /// flags from ADD/SUB to ADC/SBB. The low result may still be live.
    fn add_with_carry(&mut self, inst: Inst, op: BinaryOp, a: Value, b: Value, rd: Reg) -> bool {
        let f = self.f;
        let add = op == BinaryOp::Iadd;
        for (base, carry) in [(a, b), (b, a)] {
            if !add && carry != b { break; }
            let Some(ext) = self.fusable(carry, inst) else { continue };
            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.inst(ext) else { continue };
            let flag = f.resolve(arg);
            let ValueDef::Result(low, 1) = f.value_def(flag) else { continue };
            let InstData::Overflow { op: low_op @ (OverflowOp::Uadd | OverflowOp::Usub), args } = *f.inst(low) else { continue };
            if self.c.uses[flag.index()] != 1 || self.c.fused[low.index()] { continue; }
            let high = self.fusable(base, inst).and_then(|i| match *f.inst(i) {
                InstData::Binary { op: high_op, args } if high_op == op => Some((i, args)),
                _ => None,
            });
            // Sinking the low operation past a use of its value would break
            // SSA. Only the instructions replaced here and constants may lie
            // between it and the new carry reader.
            let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
            let previous = preceding.iter().rev().find(|&&i| {
                i != ext && high.is_none_or(|(h, _)| h != i) && !matches!(f.inst(i), InstData::Iconst { .. })
            });
            if previous != Some(&low) { continue; }

            self.fuse(ext);
            self.c.fused[low.index()] = true;
            self.c.uses[flag.index()] = 0;
            let (rn, rhs) = if let Some((i, [mut x, mut y])) = high {
                self.fuse(i);
                if add && self.imm32_const(x).is_some() { std::mem::swap(&mut x, &mut y); }
                (self.value_reg(x), Some(y))
            } else {
                (self.value_reg(base), None)
            };
            let op = if add { AluOp::Adc } else { AluOp::Sbb };
            let high_imm = |imm| MInst::AluImm { op, sz: Sz::Q, flags: false, rd, rn, imm };
            let reader = if let Some(y) = rhs {
                if let Some(imm) = self.imm32_const(y) {
                    self.consume(y);
                    high_imm(imm)
                } else {
                    MInst::Alu { op, sz: Sz::Q, flags: false, rd, rn, rm: self.value_reg(y) }
                }
            } else {
                high_imm(0)
            };
            self.emit_overflow(low, low_op, args[0], args[1]);
            self.emit(reader);
            return true;
        }
        false
    }

    /// `rd = rn op k` for a shift/rotate by the constant `k < bits`.
    fn shift_imm(&mut self, op: BinaryOp, ty: Type, rd: Reg, rn: Reg, k: u8) {
        let bits = ty.bits();
        let sz = alu_size(ty);
        if k == 0 {
            self.emit(MInst::Mov { rd, rm: rn });
            return;
        }
        match op {
            BinaryOp::Ishl => self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn, amt: k }),
            BinaryOp::Ushr | BinaryOp::Sshr => {
                let signed = op == BinaryOp::Sshr;
                let sop = if signed { ShOp::Sar } else { ShOp::Shr };
                if bits < 32 {
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed, from: native_size(ty), to: Sz::L, rd: t, rn });
                    self.emit(MInst::ShiftImm { op: sop, sz: Sz::L, rd, rn: t, amt: k });
                } else {
                    self.emit(MInst::ShiftImm { op: sop, sz, rd, rn, amt: k });
                }
            }
            _ => {
                let sop = if op == BinaryOp::Rotl { ShOp::Rol } else { ShOp::Ror };
                self.emit(MInst::ShiftImm { op: sop, sz: native_size(ty), rd, rn, amt: k });
            }
        }
    }

    /// `rd = rn op rm` on registers holding values of type `ty` (upper bits
    /// undefined).
    pub(super) fn binary_rrr(&mut self, op: BinaryOp, ty: Type, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        let bits = ty.bits();
        let sz = alu_size(ty);
        let nsz = native_size(ty);
        // Operands extended to 32 bits when narrower.
        let ext = |me: &mut Self, r: Reg, signed: bool| {
            if bits >= 32 {
                r
            } else {
                let t = me.new_int();
                me.emit(MInst::Ext { signed, from: nsz, to: Sz::L, rd: t, rn: r });
                t
            }
        };
        match op {
            BinaryOp::Sqdmulh | BinaryOp::Sqrdmulh | BinaryOp::Swizzle => {
                return Err(CodegenError::Invalid(format!("{op:?} is a vector-only operation (AArch64 NEON)")));
            }
            BinaryOp::Iadd => self.emit(MInst::Alu { op: AluOp::Add, sz, flags: false, rd, rn, rm }),
            BinaryOp::Isub => self.emit(MInst::Alu { op: AluOp::Sub, sz, flags: false, rd, rn, rm }),
            BinaryOp::Imul => self.emit(MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn, rm }),
            BinaryOp::Band => self.emit(MInst::Alu { op: AluOp::And, sz, flags: false, rd, rn, rm }),
            BinaryOp::Bor => self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd, rn, rm }),
            BinaryOp::Bxor => self.emit(MInst::Alu { op: AluOp::Xor, sz, flags: false, rd, rn, rm }),
            BinaryOp::Smulhi | BinaryOp::Umulhi => {
                let signed = op == BinaryOp::Smulhi;
                if bits >= 32 {
                    self.emit(MInst::Mov { rd: preg_to_reg(RAX), rm: rn });
                    self.emit(MInst::Mul1 { signed, sz, rm });
                    self.emit(MInst::Mov { rd, rm: preg_to_reg(RDX) });
                } else {
                    let (x, y) = (ext(self, rn, signed), ext(self, rm, signed));
                    let t = self.new_int();
                    self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::L, flags: false, rd: t, rn: x, rm: y });
                    let sop = if signed { ShOp::Sar } else { ShOp::Shr };
                    self.emit(MInst::ShiftImm { op: sop, sz: Sz::L, rd, rn: t, amt: bits as u8 });
                }
            }
            BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem => {
                let signed = matches!(op, BinaryOp::Sdiv | BinaryOp::Srem);
                let (x, y) = (ext(self, rn, signed), ext(self, rm, signed));
                self.emit(MInst::Mov { rd: preg_to_reg(RAX), rm: x });
                if signed {
                    self.emit(MInst::Cqo { sz });
                } else {
                    self.emit(MInst::MovImm { sz: Sz::L, rd: preg_to_reg(RDX), value: 0 });
                }
                self.emit(MInst::Div { signed, sz, rm: y });
                let res = if matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv) { RAX } else { RDX };
                self.emit(MInst::Mov { rd, rm: preg_to_reg(res) });
            }
            BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr => {
                let rot = matches!(op, BinaryOp::Rotl | BinaryOp::Rotr);
                let (sop, signed) = match op {
                    BinaryOp::Ishl => (ShOp::Shl, false),
                    BinaryOp::Ushr => (ShOp::Shr, false),
                    BinaryOp::Sshr => (ShOp::Sar, true),
                    BinaryOp::Rotl => (ShOp::Rol, false),
                    _ => (ShOp::Ror, false),
                };
                // The hardware masks the count to 5 (6) bits: enough for
                // 32/64-bit shifts and for rotates of any width.
                let cnt = if bits < 32 && !rot {
                    let t = self.new_int();
                    self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: t, rn: rm, imm: bits as i32 - 1 });
                    t
                } else {
                    rm
                };
                let x = if matches!(op, BinaryOp::Ushr | BinaryOp::Sshr) { ext(self, rn, signed) } else { rn };
                self.emit(MInst::Mov { rd: preg_to_reg(RCX), rm: cnt });
                self.emit(MInst::Shift { op: sop, sz: if rot { nsz } else { sz }, rd, rn: x });
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                let cc = match op {
                    BinaryOp::Smin => Cc::L,
                    BinaryOp::Smax => Cc::G,
                    BinaryOp::Umin => Cc::B,
                    _ => Cc::A,
                };
                self.emit(MInst::Cmp { sz: nsz, rn, rm });
                self.emit(MInst::Cmov { sz, cc, rd, rn, rm });
            }
            BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv => {
                let s = ty == Type::F32;
                let o = match op {
                    BinaryOp::Fadd => if s { sse::ADDSS } else { sse::ADDSD },
                    BinaryOp::Fsub => if s { sse::SUBSS } else { sse::SUBSD },
                    BinaryOp::Fmul => if s { sse::MULSS } else { sse::MULSD },
                    _ => if s { sse::DIVSS } else { sse::DIVSD },
                };
                // Not commutative, add and multiply included: of two NaN
                // operands the result is the first (the destination), and
                // its sign and payload are observable.
                self.emit(MInst::VAlu { op: o, comm: false, rd, rn, rm });
            }
            BinaryOp::Fmin | BinaryOp::Fmax => {
                self.emit(MInst::FMinMax { max: op == BinaryOp::Fmax, sz: float_size(ty), rd, rn, rm });
            }
            BinaryOp::Fcopysign => self.emit(MInst::FCopysign { sz: float_size(ty), rd, rn, rm }),
        }
        Ok(())
    }

    /// Emits an overflow op; defines its value result (if used) and returns
    /// the condition that is true on overflow. The flags are valid right
    /// after the returned instruction sequence.
    pub(super) fn emit_overflow(&mut self, inst: Inst, op: OverflowOp, a: Value, b: Value) -> Cc {
        let f = self.f;
        let val = f.result(inst, 0);
        let ty = self.value_type(a);
        let bits = ty.bits();
        let val_used = self.c.uses[val.index()] > 0;
        let vd = if val_used { self.value_vreg(val) } else { self.new_int() };
        match op {
            OverflowOp::Uadd | OverflowOp::Sadd | OverflowOp::Usub | OverflowOp::Ssub => {
                // Native-width add/sub: the flags are exact for every width.
                let sz = native_size(ty);
                let add = matches!(op, OverflowOp::Uadd | OverflowOp::Sadd);
                let aop = if add { AluOp::Add } else { AluOp::Sub };
                let (mut a, mut b) = (a, b);
                if add && self.iconst(a).is_some() && self.iconst(b).is_none() {
                    std::mem::swap(&mut a, &mut b);
                }
                let rn = self.value_reg(a);
                if let Some(imm) = self.imm32_const(b) {
                    self.consume(b);
                    self.emit(MInst::AluImm { op: aop, sz, flags: true, rd: vd, rn, imm });
                } else {
                    let rm = self.value_reg(b);
                    self.emit(MInst::Alu { op: aop, sz, flags: true, rd: vd, rn, rm });
                }
                match op {
                    OverflowOp::Uadd | OverflowOp::Usub => Cc::B,
                    _ => Cc::O,
                }
            }
            OverflowOp::Smul if bits >= 32 => {
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: alu_size(ty), flags: true, rd: vd, rn, rm });
                Cc::O
            }
            OverflowOp::Umul if bits >= 32 => {
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                self.emit(MInst::Mov { rd: preg_to_reg(RAX), rm: rn });
                self.emit(MInst::Mul1 { signed: false, sz: alu_size(ty), rm });
                self.emit(MInst::Mov { rd: vd, rm: preg_to_reg(RAX) });
                Cc::O
            }
            _ => {
                // 8/16-bit multiply: exact in 32 bits.
                let signed = op == OverflowOp::Smul;
                let rn = self.extend_to_32(a, signed);
                let rm = self.extend_to_32(b, signed);
                self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::L, flags: false, rd: vd, rn, rm });
                if signed {
                    let t = self.new_int();
                    self.emit(MInst::Ext { signed: true, from: native_size(ty), to: Sz::L, rd: t, rn: vd });
                    self.emit(MInst::Cmp { sz: Sz::L, rn: t, rm: vd });
                } else {
                    self.emit(MInst::TestImm { sz: Sz::L, rn: vd, imm: !(ty.mask() as u32) as i32 });
                }
                Cc::Ne
            }
        }
    }

    // ------------------------------------------------------------ select

    fn lower_select(&mut self, inst: Inst, cond: Value, a: Value, b: Value) -> R<()> {
        let f = self.f;
        let ty = self.value_type(a);
        if ty == Type::V128 {
            return unsupported("select on v128");
        }
        let rd = self.value_vreg(f.first_result(inst));
        if ty.is_float() {
            let rn = self.value_reg(a);
            let rm = self.value_reg(b);
            let cc = self.cond_flags(cond, inst);
            self.emit(MInst::FCmov { cc, rd, rn, rm });
            return Ok(());
        }
        match (self.iconst(a), self.iconst(b)) {
            (Some(1), Some(0)) | (Some(0), Some(1)) => {
                let one_first = self.iconst(a) == Some(1);
                self.consume(a);
                self.consume(b);
                let cc = self.cond_flags(cond, inst);
                self.emit(MInst::Setcc { cc: if one_first { cc } else { cc.invert() }, rd });
            }
            _ => {
                let rn = self.value_reg(a);
                let rm = self.value_reg(b);
                let cc = self.cond_flags(cond, inst);
                self.emit(MInst::Cmov { sz: alu_size(ty), cc, rd, rn, rm });
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------- calls

    /// One unaligned m256 operand for two adjacent, single-use XMM loads.
    fn avx2_mem(&mut self, low: Value, high: Value, user: Inst) -> Option<AMode> {
        let l = self.fusable(low, user)?;
        let h = self.fusable(high, user)?;
        let InstData::Load { ty: Type::V128, addr, offset, .. } = *self.f.inst(l) else { return None };
        let InstData::Load { ty: Type::V128, addr: other, offset: end, .. } = *self.f.inst(h) else { return None };
        if self.f.resolve(addr) != self.f.resolve(other) || offset.checked_add(16) != Some(end) {
            return None;
        }
        self.fuse(l);
        self.fuse(h);
        self.consume(other);
        Some(self.amode(addr, offset as i64, l))
    }

    /// Lowers a call. `args` are flattened: an `i128` parameter of `sig`
    /// takes two consecutive (lo, hi) values; same for `i128` results.
    fn lower_call(&mut self, inst: Inst, sig: &Signature, target: Result<RelocTarget, Value>, args: &[Value]) -> R<()> {
        if self.c.win64 && let Ok(RelocTarget::Func(id)) = target
            && self.decls.func(id).linkage == Linkage::Import
            && let Some(op) = self.decls.func(id).name.strip_prefix("__whizzler_x86_avx2_")
        {
            if op == "mask8" && args.len() == 2 && sig.params.len() == 2
                && sig.params.iter().all(|p| p.ty == Type::V128)
                && sig.returns.len() == 1 && sig.returns[0].ty == Type::I32 {
                let rd = self.value_vreg(self.f.first_result(inst));
                let [lo, hi] = [args[0], args[1]].map(|v| self.byte_mask_reg(v, inst));
                self.emit(MInst::Avx2Mask { rd, lo, hi });
                return Ok(());
            }
            if args.len() != 4 || sig.params.len() != 4 || sig.returns.len() != 2
                || sig.params.iter().chain(&sig.returns).any(|p| p.ty != Type::V128) {
                return unsupported("AVX2 binary vector operands");
            }
            // High byte is the VEX opcode map (1 = 0F, 2 = 0F38).
            let opcode = match op {
                "eq8" => 0x174, "eq16" => 0x175, "eq32" => 0x176, "eq64" => 0x229,
                "and" => 0x1db, "or" => 0x1eb, "xor" => 0x1ef,
                "add8" => 0x1fc, "add16" => 0x1fd, "add32" => 0x1fe, "add64" => 0x1d4,
                "sub8" => 0x1f8, "sub16" => 0x1f9, "sub32" => 0x1fa, "sub64" => 0x1fb,
                "pshufb" => 0x200, "pmulhuw" => 0x1e4, "pmulhw" => 0x1e5,
                _ => return unsupported(format!("AVX2 intrinsic {op}")),
            };
            let lo = self.value_vreg(self.f.first_result(inst));
            let upper = self.f.result(inst, 1);
            let hi = (self.c.uses[upper.index()] > 0).then(|| self.value_vreg(upper));
            let [a, b, c, d] = [args[0], args[1], args[2], args[3]];
            let commutative = !matches!(op, "sub8" | "sub16" | "sub32" | "sub64" | "pshufb");
            let folded = self.avx2_mem(c, d, inst).map(|mem| ([a, b], mem)).or_else(|| {
                if !commutative { return None }
                self.avx2_mem(a, b, inst).map(|mem| ([c, d], mem))
            });
            if let Some((left, mem)) = folded {
                let left = left.map(|v| self.value_reg(v));
                self.emit(MInst::Avx2Mem { opcode, lo, hi, left, mem });
            } else {
                let args = [a, b, c, d].map(|v| self.value_reg(v));
                self.emit(MInst::Avx2Binary { opcode, lo, hi, args });
            }
            return Ok(());
        }
        if let Ok(RelocTarget::Func(id)) = target
            && self.decls.func(id).name == "__whizzler_x86_prefetch"
        {
            if args.len() != 4 || sig.params.iter().map(|p| p.ty).collect::<Vec<_>>() != [Type::PTR, Type::I32, Type::I32, Type::I32]
                || !sig.returns.is_empty()
            {
                return unsupported("prefetch intrinsic signature");
            }
            // Hint expressions are normally constant after optimization.
            // At O0 an unresolved hint may conservatively use T0: prefetch
            // locality, read/write intent, and cache type are advisory.
            let locality = self.iconst(args[2]).filter(|&k| k < 4).unwrap_or(3) as usize;
            let instruction_cache = self.iconst(args[3]) == Some(0);
            for &hint in &args[1..] { self.consume(hint); }
            if instruction_cache {
                self.consume(args[0]);
            } else {
                let base = self.value_reg(args[0]);
                self.emit(MInst::Prefetch { hint: [0, 3, 2, 1][locality], mem: AMode::Base { base, disp: 0 } });
            }
            return Ok(());
        }
        if let Ok(RelocTarget::Func(id)) = target
            && let Some((op, imm)) = sse_binary_imm(&self.decls.func(id).name)
        {
            if args.len() != 2 || sig.params.len() != 2 || sig.params.iter().any(|p| p.ty != Type::V128)
                || sig.returns.len() != 1 || sig.returns[0].ty != Type::V128
            {
                return unsupported("SSE binary immediate intrinsic signature");
            }
            let rd = self.value_vreg(self.f.first_result(inst));
            let rn = self.value_reg(args[0]);
            let rm = self.value_reg(args[1]);
            self.emit(MInst::VAluImm { op, rd, rn, rm, imm });
            return Ok(());
        }
        if let Ok(RelocTarget::Func(id)) = target
            && let Some((op, scalar)) = sse_estimate(&self.decls.func(id).name)
        {
            if args.len() != 1 || sig.params.len() != 1 || sig.params[0].ty != Type::V128
                || sig.returns.len() != 1 || sig.returns[0].ty != Type::V128
            {
                return unsupported("SSE estimate intrinsic signature");
            }
            let rd = self.value_vreg(self.f.first_result(inst));
            let rn = self.value_reg(args[0]);
            if scalar {
                // RCPSS/RSQRTSS leave the destination's upper lanes alone;
                // LLVM requires the source's upper lanes in the result.
                self.emit(MInst::VAlu { op, comm: false, rd, rn, rm: rn });
            } else {
                self.emit(MInst::VUn { op, rd, rn });
            }
            return Ok(());
        }
        if let Ok(RelocTarget::Func(id)) = target
            && let Some(op) = sse_convert(&self.decls.func(id).name)
        {
            if args.len() != 1 || sig.params.len() != 1 || sig.params[0].ty != Type::V128
                || sig.returns.len() != 1 || sig.returns[0].ty != Type::V128
            {
                return unsupported("SSE conversion intrinsic signature");
            }
            let rd = self.value_vreg(self.f.first_result(inst));
            let rn = self.value_reg(args[0]);
            // Native conversion honors MXCSR and returns integer-indefinite
            // on invalid inputs. The double forms also clear the upper lanes.
            self.emit(MInst::VUn { op, rd, rn });
            return Ok(());
        }
        if let Ok(RelocTarget::Func(id)) = target
            && let Some((truncate, isz, fsz)) = sse_scalar_cvt_to_si(&self.decls.func(id).name)
        {
            let ret_ty = if isz == Sz::Q { Type::I64 } else { Type::I32 };
            if args.len() != 1 || sig.params.len() != 1 || sig.params[0].ty != Type::V128
                || sig.returns.len() != 1 || sig.returns[0].ty != ret_ty
            {
                return unsupported("SSE scalar float-to-int intrinsic signature");
            }
            let rd = self.value_vreg(self.f.first_result(inst));
            let rn = self.value_reg(args[0]);
            self.emit(MInst::CvtFToSi { truncate, isz, fsz, rd, rn });
            return Ok(());
        }
        if let Ok(RelocTarget::Func(id)) = target
            && let Some(op) = sse_binary(&self.decls.func(id).name)
        {
            if args.len() != 2 || sig.params.iter().any(|p| p.ty != Type::V128)
                || sig.params.len() != 2 || sig.returns.len() != 1 || sig.returns[0].ty != Type::V128
            {
                return unsupported("SSE binary intrinsic signature");
            }
            let rd = self.value_vreg(self.f.first_result(inst));
            let rn = self.value_reg(args[0]);
            let rm = self.value_reg(args[1]);
            // Operand order matters for shifts, NaNs and signed zero. Scalar forms
            // also retain the upper lanes of the first operand.
            self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
            return Ok(());
        }
        let nflat: usize = sig.params.iter().map(|p| if p.ty == Type::I128 { 2 } else { 1 }).sum();
        let extra: SmallVec<[Type; 4]> = args[nflat.min(args.len())..].iter().map(|&a| self.value_type(a)).collect();
        let abi = classify(sig, &extra, self.c.win64)?;
        let win64 = crate::abi::uses_win64(sig, self.c.win64);
        let tail = self.c.tail_call == Some(inst);
        self.c.has_calls |= !tail;
        if !tail {
            self.c.outgoing_size = self.c.outgoing_size.max(abi.stack_size);
            self.c.outgoing_align = self.c.outgoing_align.max(abi.stack_align);
        }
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
                ArgLoc::RegStack(a, off) => {
                    locs.push((ArgLoc::Reg(a), args[ai], k));
                    locs.push((ArgLoc::Stack(off), args[ai + 1], k));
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
        let arg_reg = |me: &mut Self, a: Value, k: usize| {
            let ty = me.value_type(a);
            let ext = if k < sig.params.len() { sig.params[k].ext } else { ArgExt::None };
            if win64 && ty == Type::V128 {
                let slot = me.scratch_slot(16, 16);
                let mem = AMode::Slot { slot, off: 0 };
                let value = me.value_reg(a);
                me.emit(MInst::Store { op: store_op(ty), rs: value, mem });
                let ptr = me.new_int();
                me.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem });
                return ptr;
            }
            if ty.is_int() && ty.bits() < 32 && ext != ArgExt::None { me.extend_to_32(a, ext == ArgExt::Sext) } else { me.value_reg(a) }
        };
        // Stack arguments (8-byte slots; integers are stored whole).
        for &(loc, a, k) in &locs {
            if let ArgLoc::StackValue { off, size } = loc {
                let dst = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::OutArg { off: off as i32 } });
                let src = self.value_reg(a);
                if size <= 64 {
                    self.emit(MInst::MemInline { kind: MemKind::Copy, dst, src, len: size });
                } else {
                    let len = self.load_const(Sz::Q, u64::from(size));
                    self.mem_libcall(LibCall::Memcpy, dst, src, len);
                }
            } else if let ArgLoc::Stack(off) = loc {
                let ty = self.value_type(a);
                let mem = AMode::OutArg { off: off as i32 };
                let ext = if k < sig.params.len() { sig.params[k].ext } else { ArgExt::None };
                if ty.is_int()
                    && let Some(c) = self.iconst(a)
                    && (ty.bits() >= 32 || ext != ArgExt::Sext)
                    && c as i64 == c as i64 as i32 as i64
                {
                    self.consume(a);
                    self.emit(MInst::StoreImm { sz: Sz::Q, imm: c as i32, mem });
                    continue;
                }
                let rs = arg_reg(self, a, k);
                let op = if ty.is_int() || (win64 && ty == Type::V128) { StoreOp::Q64 } else { store_op(ty) };
                self.emit(MInst::Store { op, rs, mem });
            }
        }
        // Register arguments: compute values first, then move into place.
        let mut moves: SmallVec<[(Reg, Reg, Type); 8]> = SmallVec::new();
        let mut uses = PRegSet::EMPTY;
        for &(loc, a, k) in &locs {
            let ArgLoc::Reg(p) = loc else { continue };
            let ty = self.value_type(a);
            let r = arg_reg(self, a, k);
            if win64 && sig.variadic_from.is_some() && ty.is_float() {
                let bits = self.new_int();
                self.emit(MInst::XmmToGpr { sz: Sz::from_bits(ty.bits()), rd: bits, rn: r });
                let gp = crate::abi::WIN_ARGS[hw_encoding(p) as usize];
                moves.push((preg_to_reg(gp), bits, Type::I64));
                uses.insert(gp);
            }
            let carrier = if win64 && ty == Type::V128 { Type::PTR } else { ty };
            moves.push((Reg::preg(p), r, carrier));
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
        let vararg_xmm = sig.variadic_from.filter(|_| !win64).map(|_| abi.num_xmm);
        let nounwind = matches!(target, Ok(RelocTarget::Func(id)) if self.decls.func(id).nounwind);
        let info = self.push_call_info(CallInfo { uses, defs, clobbers: call_clobbers(win64), vararg_xmm, nounwind });
        match (target, callee) {
            (Ok(RelocTarget::Func(id)), _) if self.decls.func(id).name.starts_with(crate::X86_INTRINSIC_PREFIX) => {
                let kind = match &self.decls.func(id).name[crate::X86_INTRINSIC_PREFIX.len()..] {
                    "cpuid" => 0,
                    "xgetbv" => 1,
                    _ => return unsupported("x86 instruction intrinsic"),
                };
                self.emit(MInst::RawCall { kind, info });
            }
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

    fn lower_memop(&mut self, kind: MemOpKind, args: [Value; 3]) -> R<()> {
        let [dst, src, len] = args;
        let inline = match (kind, self.iconst(len)) {
            (MemOpKind::Move, Some(n)) => n <= 16 && n != 3,
            (_, Some(n)) => n <= 128,
            _ => false,
        };
        if inline {
            let n = self.iconst(len).unwrap();
            self.consume(len);
            if n == 0 {
                self.consume(dst);
                self.consume(src);
                return Ok(());
            }
            let d = self.value_reg(dst);
            let (mk, s) = match kind {
                MemOpKind::Copy => (MemKind::Copy, self.value_reg(src)),
                MemOpKind::Move => (MemKind::Move, self.value_reg(src)),
                MemOpKind::Set => {
                    let s = if let Some(byte) = self.iconst(src) {
                        self.consume(src);
                        self.load_const(Sz::Q, (byte & 0xff).wrapping_mul(0x0101_0101_0101_0101))
                    } else {
                        let b = self.extend_to_32(src, false);
                        let k = self.load_const(Sz::Q, 0x0101_0101_0101_0101);
                        let t = self.new_int();
                        self.emit(MInst::Alu { op: AluOp::Imul, sz: Sz::Q, flags: false, rd: t, rn: b, rm: k });
                        t
                    };
                    (MemKind::Set, s)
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
        self.mem_libcall(lc, d, s, l);
        Ok(())
    }

    /// compiler-builtins uses the MinGW C ABI. The legalizer supplies each
    /// i128 as two SSA values; the helper takes a pointer and returns xmm0.
    fn win64_wide_libcall(&mut self, inst: Inst, lc: LibCall, sig: &Signature, args: &[Value]) {
        let mut regs = Vec::new();
        let mut args = args.iter().copied();
        let mut uses = PRegSet::EMPTY;
        for (i, param) in sig.params.iter().enumerate() {
            let value = self.value_reg(args.next().unwrap());
            let (value, ty, preg) = if param.ty == Type::I128 {
                let high = self.value_reg(args.next().unwrap());
                let slot = self.scratch_slot(16, 16);
                self.emit(MInst::Store { op: StoreOp::Q64, rs: value, mem: AMode::Slot { slot, off: 0 } });
                self.emit(MInst::Store { op: StoreOp::Q64, rs: high, mem: AMode::Slot { slot, off: 8 } });
                let ptr = self.new_int();
                self.emit(MInst::Lea { sz: Sz::Q, rd: ptr, mem: AMode::Slot { slot, off: 0 } });
                (ptr, Type::PTR, crate::abi::WIN_ARGS[i])
            } else {
                (value, param.ty, xmm(i as u8))
            };
            uses.insert(preg);
            regs.push(copy_inst(ty, preg_to_reg(preg), value));
        }
        for mi in regs { self.emit(mi); }
        self.c.has_calls = true;
        self.c.outgoing_size = self.c.outgoing_size.max(32);
        let info = self.push_call_info(CallInfo { uses, defs: PRegSet::EMPTY.with(xmm(0)), clobbers: call_clobbers(self.c.win64), ..Default::default() });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
        if sig.returns[0].ty == Type::I128 {
            let slot = self.scratch_slot(16, 16);
            self.emit(MInst::Store { op: StoreOp::V128, rs: preg_to_reg(xmm(0)), mem: AMode::Slot { slot, off: 0 } });
            for (k, v) in self.f.inst_results(inst).enumerate() {
                if self.c.uses[v.index()] > 0 {
                    let rd = self.value_vreg(v);
                    self.emit(MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Slot { slot, off: 8 * k as i32 } });
                }
            }
        } else {
            self.emit_call_results(inst, &[xmm(0)]);
        }
    }

    fn mem_libcall(&mut self, lc: LibCall, d: Reg, s: Reg, l: Reg) {
        let [dst, src, len] = if self.c.win64 {
            self.c.outgoing_size = self.c.outgoing_size.max(32);
            [RCX, RDX, R8]
        } else {
            [RDI, RSI, RDX]
        };
        self.emit(MInst::Mov { rd: preg_to_reg(dst), rm: d });
        self.emit(MInst::Mov { rd: preg_to_reg(src), rm: s });
        self.emit(MInst::Mov { rd: preg_to_reg(len), rm: l });
        self.c.has_calls = true;
        let uses = PRegSet::EMPTY.with(dst).with(src).with(len);
        let info = self.push_call_info(CallInfo { uses, defs: PRegSet::EMPTY.with(RAX), clobbers: call_clobbers(self.c.win64), ..Default::default() });
        self.emit(MInst::Call { target: RelocTarget::LibCall(lc), info });
    }
}

/// `m` moved `d` bytes up.
fn shift_amode(m: AMode, d: i32) -> AMode {
    match m {
        AMode::Base { base, disp } => AMode::Base { base, disp: disp + d },
        AMode::Index { base, index, shift, disp } => AMode::Index { base, index, shift, disp: disp + d },
        AMode::Slot { slot, off } => AMode::Slot { slot, off: off + d },
        AMode::SlotIndex { slot, off, index, shift } => AMode::SlotIndex { slot, off: off + d, index, shift },
        AMode::OutArg { off } => AMode::OutArg { off: off + d },
        AMode::InArg { off } => AMode::InArg { off: off + d },
    }
}

fn sse_binary_imm(name: &str) -> Option<(SseOp, u8)> {
    let (name, predicate) = name.strip_prefix(crate::X86_INTRINSIC_PREFIX)?.rsplit_once('_')?;
    let imm = predicate.parse::<u8>().ok()?;
    if name == "pclmulqdq" {
        return Some((sse::PCLMULQDQ, imm & 0x11));
    }
    match name {
        // The round constant, and the round function selector (its low two bits).
        "aeskeygenassist" => return Some((sse::AESKEYGENASSIST, imm)),
        "sha1rnds4" => return Some((sse::SHA1RNDS4, imm & 3)),
        _ => {}
    }
    if imm >= 8 { return None; }
    let op = match name {
        "cmpps" => sse::CMPPS,
        "cmpss" => sse::CMPSS,
        "cmppd" => sse::CMPPD,
        "cmpsd" => sse::CMPSD,
        _ => return None,
    };
    Some((op, imm))
}

fn sse_estimate(name: &str) -> Option<(SseOp, bool)> {
    Some(match name.strip_prefix(crate::X86_INTRINSIC_PREFIX)? {
        "rcpps" => (sse::RCPPS, false),
        "rcpss" => (sse::RCPSS, true),
        "rsqrtps" => (sse::RSQRTPS, false),
        "rsqrtss" => (sse::RSQRTSS, true),
        _ => return None,
    })
}

fn sse_convert(name: &str) -> Option<SseOp> {
    Some(match name.strip_prefix(crate::X86_INTRINSIC_PREFIX)? {
        "cvtps2dq" => sse::CVTPS2DQ,
        "cvttps2dq" => sse::CVTTPS2DQ,
        "cvtpd2dq" => sse::CVTPD2DQ,
        "cvttpd2dq" => sse::CVTTPD2DQ,
        _ => return None,
    })
}

fn sse_scalar_cvt_to_si(name: &str) -> Option<(bool, Sz, FSz)> {
    Some(match name.strip_prefix(crate::X86_INTRINSIC_PREFIX)? {
        "cvtss2si" => (false, Sz::L, FSz::S),
        "cvttss2si" => (true, Sz::L, FSz::S),
        "cvtss2si64" => (false, Sz::Q, FSz::S),
        "cvttss2si64" => (true, Sz::Q, FSz::S),
        "cvtsd2si" => (false, Sz::L, FSz::D),
        "cvttsd2si" => (true, Sz::L, FSz::D),
        "cvtsd2si64" => (false, Sz::Q, FSz::D),
        "cvttsd2si64" => (true, Sz::Q, FSz::D),
        _ => return None,
    })
}

fn sse_binary(name: &str) -> Option<SseOp> {
    Some(match name.strip_prefix(crate::X86_INTRINSIC_PREFIX)? {
        "pmulhw" => sse::PMULHW,
        "pmulhuw" => sse::PMULHUW,
        "pshufb" => sse::PSHUFB,
        "aesimc" => sse::AESIMC,
        "aesenc" => sse::AESENC,
        "aesenclast" => sse::AESENCLAST,
        "aesdec" => sse::AESDEC,
        "aesdeclast" => sse::AESDECLAST,
        "sha1nexte" => sse::SHA1NEXTE,
        "sha1msg1" => sse::SHA1MSG1,
        "sha1msg2" => sse::SHA1MSG2,
        "sha256msg1" => sse::SHA256MSG1,
        "sha256msg2" => sse::SHA256MSG2,
        "minps" => sse::MINPS,
        "maxps" => sse::MAXPS,
        "minss" => sse::MINSS,
        "maxss" => sse::MAXSS,
        "minpd" => sse::MINPD,
        "maxpd" => sse::MAXPD,
        "minsd" => sse::MINSD,
        "maxsd" => sse::MAXSD,
        "psllw" => sse::PSLLW,
        "pslld" => sse::PSLLD,
        "psllq" => sse::PSLLQ,
        "psrlw" => sse::PSRLW,
        "psrld" => sse::PSRLD,
        "psrlq" => sse::PSRLQ,
        "psraw" => sse::PSRAW,
        "psrad" => sse::PSRAD,
        _ => return None,
    })
}
