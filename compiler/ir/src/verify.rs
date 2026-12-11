//! IR verifier: structural, type and SSA-dominance checks.

use crate::analysis::{Cfg, DomTree};
use crate::entity::*;
use crate::function::*;
use crate::inst::*;
use crate::module::*;
use crate::types::*;

#[derive(Debug, Clone)]
pub struct VerifyError {
    pub func: String,
    pub msg: String,
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "verifier error in {}: {}", self.func, self.msg)
    }
}
impl std::error::Error for VerifyError {}

pub fn verify_module(m: &Module) -> Result<(), VerifyError> {
    check_decls(&m.decls).map_err(|msg| VerifyError { func: "<module>".into(), msg })?;
    for (_, f) in m.defined_funcs() {
        verify_function(f, Some(&m.decls))?;
    }
    Ok(())
}

/// Module declarations the object writers can trust: symbols in range and
/// free of NUL bytes, power-of-two data alignments and every data relocation on an
/// initialized pointer-sized slot (the writers patch addends in place).
/// The text parser enforces the same; the binary decoders call this.
pub fn check_decls(d: &ModuleDecls) -> Result<(), String> {
    let (nf, nd) = (d.funcs.len(), d.datas.len());
    let ptr = d.ptr_bytes() as usize;
    if d.personality.is_some_and(|p| p.index() >= nf) {
        return Err("personality out of range".into());
    }
    // Object string tables are NUL-terminated.
    if let Some(name) = d.funcs.iter().map(|f| &f.name).chain(d.datas.iter().map(|d| &d.name)).find(|n| n.contains('\0')) {
        return Err(format!("symbol name {name:?} contains a NUL byte"));
    }
    if d.debug.as_ref().is_some_and(|dbg| dbg.funcs.iter().any(|f| f.func.index() >= nf)) {
        return Err("debug function out of range".into());
    }
    for data in &d.datas {
        if !data.align.is_power_of_two() {
            return Err(format!("@{}: alignment {} is not a power of two", data.name, data.align));
        }
        for r in &data.relocs {
            let in_range = match r.target {
                Symbol::Func(id) => id.index() < nf,
                Symbol::Data(id) => id.index() < nd,
            };
            if !in_range {
                return Err(format!("@{}: relocation target out of range", data.name));
            }
            if data.kind == DataKind::Zeroed || data.bytes.len().saturating_sub(r.offset as usize) < ptr {
                return Err(format!("@{}: relocation has no initialized pointer-sized slot", data.name));
            }
        }
    }
    Ok(())
}

const MAX_SLOT_ALIGN: u32 = 1 << 29;

/// Every entity a function names is in range: values, instructions,
/// blocks, value lists, stack slots, signatures, switch tables and (with
/// `decls`) symbols; value aliases form no cycle. The other checks (and
/// every pass) index with these freely, so a body decoded from disk must
/// pass this before anything else looks at it.
pub fn check_indices(f: &Function, decls: Option<&ModuleDecls>) -> Result<(), String> {
    let nv = f.values.len();
    let (ni, nb) = (f.insts.len(), f.blocks.len());
    let value = |v: Value| if v.index() < nv { Ok(()) } else { Err(format!("{v} out of range")) };
    let block = |b: Block| if b.index() < nb { Ok(()) } else { Err(format!("{b} out of range")) };
    let list = |l: ValueList| -> Result<(), String> {
        let end = l.start as usize + l.len as usize;
        let vals = f.pool.get(l.start as usize..end).ok_or_else(|| "value list out of range".to_string())?;
        vals.iter().try_for_each(|&v| value(v))
    };
    let call = |bc: &BlockCall| -> Result<(), String> {
        block(bc.block)?;
        list(bc.args)
    };
    let func = |id: FuncId| match decls {
        Some(d) if id.index() >= d.funcs.len() => Err(format!("{id} out of range")),
        _ => Ok(()),
    };
    let data = |id: DataId| match decls {
        Some(d) if id.index() >= d.datas.len() => Err(format!("{id} out of range")),
        _ => Ok(()),
    };
    if f.results.len() != ni {
        return Err("result table does not match the instructions".into());
    }
    for r in &f.results {
        if r.first as usize + r.len as usize > nv {
            return Err("instruction results out of range".into());
        }
    }
    for (k, vd) in f.values.iter().enumerate() {
        // Passes leave a dead value's position stale (a removed block
        // parameter); the defining entity must still exist.
        match vd.def {
            ValueDef::Result(i, _) if i.index() >= ni => {
                return Err(format!("v{k}: result of an invalid instruction"));
            }
            ValueDef::Param(b, _) if b.index() >= nb => {
                return Err(format!("v{k}: parameter of an invalid block"));
            }
            ValueDef::Alias(t) => value(t)?,
            _ => {}
        }
    }
    // Alias chains end (`Function::resolve` would loop forever on a cycle).
    let mut state = vec![0u8; nv]; // 0 new, 1 on the current chain, 2 ends
    for start in 0..nv {
        let mut v = start;
        while state[v] == 0 {
            state[v] = 1;
            match f.values[v].def {
                ValueDef::Alias(t) => v = t.index(),
                _ => break,
            }
        }
        if state[v] == 1 && matches!(f.values[v].def, ValueDef::Alias(_)) {
            return Err(format!("v{v}: alias cycle"));
        }
        let mut v = start;
        while state[v] == 1 {
            state[v] = 2;
            if let ValueDef::Alias(t) = f.values[v].def {
                v = t.index();
            }
        }
    }
    for b in &f.blocks {
        b.params.iter().try_for_each(|&v| value(v))?;
        if let Some(i) = b.insts.iter().find(|i| i.index() >= ni) {
            return Err(format!("{i} out of range"));
        }
    }
    f.layout.iter().chain(&f.emit_order).try_for_each(|&b| block(b))?;
    // Frame layout rounds and masks with the alignment (`#[repr(align)]`
    // stops at 2^29).
    if let Some(k) = f.slots.iter().position(|s| !s.align.is_power_of_two() || s.align > MAX_SLOT_ALIGN) {
        return Err(format!("ss{k}: alignment {} is not a power of two up to 2^29", f.slots[k].align));
    }
    f.pool.iter().try_for_each(|&v| value(v))?;
    let nparams = f.sig.params.len();
    if f.ro_args.iter().chain(&f.deref_args).map(|a| a.0).chain(f.noalias_args.iter().copied()).any(|p| p as usize >= nparams) {
        return Err("argument attribute out of range".into());
    }
    // Symbols only on laid-out instructions: a dead one may still name a
    // data object a later pass removed (nothing reads it again). Their
    // results and the block parameters are defined where they claim to be
    // (or replaced by an alias).
    let defined_as = |v: Value, def: ValueDef| match f.values[v.index()].def {
        ValueDef::Alias(_) => true,
        d => d == def,
    };
    for &b in &f.layout {
        for (n, &p) in f.blocks[b.index()].params.iter().enumerate() {
            if !defined_as(p, ValueDef::Param(b, n as u16)) {
                return Err(format!("{p} is not parameter {n} of {b}"));
            }
        }
        for &i in &f.blocks[b.index()].insts {
            for (k, r) in f.inst_results(i).enumerate() {
                if !defined_as(r, ValueDef::Result(i, k as u16)) {
                    return Err(format!("{r} is not result {k} of {i}"));
                }
            }
            match f.insts[i.index()] {
                InstData::SymbolAddr { sym: Symbol::Func(id), .. } | InstData::Call { callee: id, .. } => func(id)?,
                InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => data(id)?,
                _ => {}
            }
        }
    }
    for d in &f.insts {
        match *d {
            InstData::StackAddr { slot, .. } | InstData::LifetimeStart { slot } | InstData::LifetimeEnd { slot }
                if slot.index() >= f.slots.len() =>
            {
                return Err(format!("{slot} out of range"));
            }
            InstData::CallIndirect { sig, .. } if sig.index() >= f.sigs.len() => return Err(format!("{sig} out of range")),
            _ => {}
        }
        match d {
            InstData::Call { args, .. } | InstData::CallIndirect { args, .. } | InstData::Return { args } => list(*args)?,
            InstData::Jump { dest } => call(dest)?,
            InstData::Brif { then_dest, else_dest, .. } => {
                call(then_dest)?;
                call(else_dest)?;
            }
            InstData::Invoke { normal, unwind, .. } => {
                call(normal)?;
                call(unwind)?;
            }
            InstData::Switch { table, .. } => {
                let t = f.switches.get(table.index()).ok_or_else(|| format!("{table} out of range"))?;
                t.cases.iter().try_for_each(|(_, bc)| call(bc))?;
                call(&t.default)?;
            }
            _ => {}
        }
    }
    for i in 0..ni {
        let mut bad = None;
        f.for_each_arg(Inst::new(i), |v| {
            if v.index() >= nv {
                bad = Some(v);
            }
        });
        if let Some(v) = bad {
            return Err(format!("{v} out of range"));
        }
    }
    Ok(())
}

pub fn verify_function(f: &Function, decls: Option<&ModuleDecls>) -> Result<(), VerifyError> {
    let err = |msg: String| Err(VerifyError { func: f.name.clone(), msg });
    if let Err(msg) = check_indices(f, decls) {
        return err(msg);
    }
    let ptr_ty = f.pointer_type();
    if let Some(d) = decls
        && d.ptr_32 != f.ptr_32
    {
        return err(format!("function pointer width ({}) != module pointer width ({})", ptr_ty, d.pointer_type()));
    }
    let Some(entry) = f.entry_block() else { return err("no entry block".into()) };

    // Entry params match the signature.
    let ep = f.block_params(entry);
    if ep.len() != f.sig.params.len() {
        return err(format!("entry block has {} params, signature has {}", ep.len(), f.sig.params.len()));
    }
    for (i, (&v, p)) in ep.iter().zip(&f.sig.params).enumerate() {
        if let ArgPurpose::ByVal { size, align } = p.purpose
            && (p.ty != ptr_ty || size == 0 || !align.is_power_of_two())
        {
            return err(format!("invalid byval layout on entry parameter {i}"));
        }
        if f.value_type(v) != p.ty {
            return err(format!("entry param {i} type {} != signature {}", f.value_type(v), p.ty));
        }
    }

    // Structure: each inst in one block, terminators last.
    let mut inst_block = vec![Block::INVALID; f.insts.len()];
    let mut inst_pos = vec![0u32; f.insts.len()];
    let mut in_layout = BitSet::new(f.blocks.len());
    for &b in &f.layout {
        if !in_layout.insert(b.index()) {
            return err(format!("{b} appears twice in layout"));
        }
        let insts = f.block_insts(b);
        if insts.is_empty() {
            return err(format!("{b} is empty"));
        }
        for (pos, &i) in insts.iter().enumerate() {
            if inst_block[i.index()].is_valid() {
                return err(format!("{i} placed twice"));
            }
            inst_block[i.index()] = b;
            inst_pos[i.index()] = pos as u32;
            let is_last = pos + 1 == insts.len();
            if f.inst(i).is_terminator() != is_last {
                return err(format!("{b}: terminator placement wrong at {i} ({})", f.inst(i).opcode_name()));
            }
        }
    }
    for &b in &f.layout {
        for (pi, &p) in f.block_params(b).iter().enumerate() {
            let Ok(pi16) = u16::try_from(pi) else {
                return err(format!("{b}: param {pi} exceeds the u16 param index range"));
            };
            if f.values[p.index()].def != ValueDef::Param(b, pi16) {
                return err(format!("{p} is not param {pi} of {b}"));
            }
        }
    }

    // One block that ends the function dominates itself only.
    let single = f.layout.len() == 1 && matches!(f.terminator(entry).map(|t| f.inst(t)), Some(InstData::Return { .. } | InstData::Trap { .. }));
    let dt = if single {
        None
    } else {
        let cfg = Cfg::compute(f);
        if !cfg.preds(entry).is_empty() {
            return err("entry block has predecessors".into());
        }
        Some(DomTree::compute(f, &cfg))
    };
    let dominates = |a: Block, b: Block| dt.as_ref().map_or(a == b, |dt| dt.dominates(a, b));

    // Is `v` available at instruction `user` (in block `ub`)?
    let available = |v: Value, ub: Block, upos: u32| -> bool {
        match f.value_def(v) {
            ValueDef::Param(b, _) => in_layout.contains(b.index()) && dominates(b, ub),
            ValueDef::Result(di, _) => {
                let db = inst_block[di.index()];
                if !db.is_valid() {
                    return false;
                }
                if db == ub { inst_pos[di.index()] < upos } else { dominates(db, ub) }
            }
            ValueDef::Alias(_) => false,
        }
    };

    let check_bc = |bc: &BlockCall| -> Result<(), String> {
        if !in_layout.contains(bc.block.index()) {
            return Err(format!("branch to {} which is not in the layout", bc.block));
        }
        if bc.block == entry {
            return Err("branch to entry block".into());
        }
        let params = f.block_params(bc.block);
        let args = f.list(bc.args);
        if params.len() != args.len() {
            return Err(format!("branch to {} passes {} args, expected {}", bc.block, args.len(), params.len()));
        }
        for (&a, &p) in args.iter().zip(params) {
            if f.value_type(f.resolve(a)) != f.value_type(p) {
                return Err(format!("branch arg {a} type mismatch for {p} of {}", bc.block));
            }
        }
        Ok(())
    };

    for &b in &f.layout {
        for (pos, &inst) in f.block_insts(b).iter().enumerate() {
            let mut bad = None;
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if bad.is_none() && !available(v, b, pos as u32) {
                    bad = Some(v);
                }
            });
            if let Some(v) = bad {
                return err(format!("{inst} in {b} uses {v} which does not dominate it"));
            }
            if let Some(msg) = result_mismatch(f, inst, ptr_ty) {
                return err(format!("{inst}: {msg}"));
            }
            let t = |v: Value| f.value_type(f.resolve(v));
            let res = |n: usize| f.value_type(f.result(inst, n));
            let d = f.inst(inst);
            let msg: Option<String> = match *d {
                InstData::Iconst { ty, .. } if !ty.is_int() => Some("iconst of float type".into()),
                InstData::Fconst { ty, .. } if !ty.is_float() => Some("fconst of int type".into()),
                InstData::Unary { op, ty, arg } => check_unary(op, t(arg), ty),
                InstData::Binary { op, args } => {
                    let (a, bt) = (t(args[0]), t(args[1]));
                    if a.is_vector() {
                        Some(format!("{} on a vector", op.name()))
                    } else if op.is_vector_only() {
                        Some(format!("{} is a vector-only op", op.name()))
                    } else if a != bt {
                        Some(format!("{} operands {a} and {bt} differ", op.name()))
                    } else if op.is_float() != a.is_float() {
                        Some(format!("{} on {a}", op.name()))
                    } else if res(0) != a {
                        Some("binary result type mismatch".into())
                    } else {
                        None
                    }
                }
                InstData::Overflow { args, .. } => {
                    (t(args[0]) != t(args[1]) || !t(args[0]).is_int()).then(|| "overflow op operand types".into())
                }
                InstData::Icmp { args, .. } => {
                    (t(args[0]) != t(args[1]) || !t(args[0]).is_int()).then(|| "icmp operand types".into())
                }
                InstData::Fcmp { args, .. } => {
                    (t(args[0]) != t(args[1]) || !t(args[0]).is_float()).then(|| "fcmp operand types".into())
                }
                InstData::Select { cond, args } => {
                    (t(args[0]) != t(args[1]) || !t(cond).is_int() || t(args[0]).is_vector())
                        .then(|| "select operand types".into())
                }
                InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => {
                    (t(addr) != ptr_ty).then(|| "address is not a pointer".into())
                }
                InstData::Store { addr, .. } | InstData::AtomicStore { addr, .. } => {
                    (t(addr) != ptr_ty).then(|| "address is not a pointer".into())
                }
                InstData::AtomicRmw { ty, addr, value, .. } => {
                    (t(addr) != ptr_ty || t(value) != ty || !ty.is_int()).then(|| "atomic_rmw types".into())
                }
                InstData::AtomicCas { ty, addr, expected, replacement, .. } => {
                    (t(addr) != ptr_ty || t(expected) != ty || t(replacement) != ty).then(|| "atomic_cas types".into())
                }
                InstData::VariadicStart => {
                    if f.sig.variadic_from.map(usize::from) != Some(f.sig.params.len()) {
                        Some("variadic_start requires a variadic function definition".into())
                    } else if res(0) != ptr_ty {
                        Some("variadic_start result must be a pointer".into())
                    } else {
                        None
                    }
                }
                InstData::StackAddr { slot, .. } => {
                    if slot.index() >= f.slots.len() {
                        Some("bad stack slot".into())
                    } else if res(0) != ptr_ty {
                        Some("stack_addr result must be a pointer".into())
                    } else {
                        None
                    }
                }
                InstData::SymbolAddr { .. } => (res(0) != ptr_ty).then(|| "symbol_addr result must be a pointer".into()),
                InstData::TlsAddr { .. } => (res(0) != ptr_ty).then(|| "tls_addr result must be a pointer".into()),
                InstData::MemOp { kind, args } => {
                    if t(args[0]) != ptr_ty || t(args[2]) != ptr_ty {
                        Some("memop dst/len must be pointer-sized".into())
                    } else if kind == MemOpKind::Set && t(args[1]) != Type::I8 {
                        Some("memset byte must be i8".into())
                    } else if kind != MemOpKind::Set && t(args[1]) != ptr_ty {
                        Some("memcpy src must be a pointer".into())
                    } else {
                        None
                    }
                }
                InstData::Call { callee, args } => decls.and_then(|d| {
                    let sig = &d.funcs.get(callee.index())?.sig;
                    check_call(f, sig, f.list(args), inst)
                }),
                InstData::CallIndirect { sig, callee, args } => {
                    if sig.index() >= f.sigs.len() {
                        Some("bad sig ref".into())
                    } else if t(callee) != ptr_ty {
                        Some("callee is not a pointer".into())
                    } else {
                        check_call(f, &f.sigs[sig.index()], f.list(args), inst)
                    }
                }
                InstData::Jump { ref dest } => check_bc(dest).err(),
                InstData::Invoke { ref normal, ref unwind, .. } => {
                    // The invoking call is the last instruction before the
                    // terminator; a block without calls is fine (the call
                    // was removed: the terminator is a jump).
                    let insts = f.block_insts(b);
                    let last_call = insts.iter().rposition(|&i| f.inst(i).is_call());
                    if last_call.is_some_and(|p| p + 2 != insts.len()) {
                        Some("instructions between the invoking call and its invoke".into())
                    } else {
                        check_bc(normal).err().or_else(|| check_bc(unwind).err())
                    }
                }
                InstData::LandingPad => (res(0) != ptr_ty).then(|| "landingpad result must be a pointer".into()),
                InstData::Brif { cond, ref then_dest, ref else_dest } => {
                    if !t(cond).is_int() {
                        Some("brif condition must be an integer".into())
                    } else {
                        check_bc(then_dest).err().or_else(|| check_bc(else_dest).err())
                    }
                }
                InstData::Switch { arg, table } => {
                    if table.index() >= f.switches.len() {
                        Some("bad switch table".into())
                    } else if !t(arg).is_int() || t(arg) == Type::I128 {
                        Some("switch selector must be an integer of at most 64 bits".into())
                    } else {
                        let tb = &f.switches[table.index()];
                        tb.cases.iter().find_map(|(_, bc)| check_bc(bc).err()).or_else(|| check_bc(&tb.default).err())
                    }
                }
                InstData::Vconst { .. } => (res(0) != Type::V128).then(|| "vconst result must be v128".into()),
                InstData::Splat { shape, arg } => {
                    (t(arg) != shape.lane_type() || res(0) != Type::V128).then(|| "splat operand must be the lane type".into())
                }
                InstData::ExtractLane { shape, lane, arg } => (t(arg) != Type::V128
                    || res(0) != shape.lane_type()
                    || lane as u32 >= shape.lanes())
                .then(|| "extractlane types or lane".into()),
                InstData::InsertLane { shape, lane, args } => (t(args[0]) != Type::V128
                    || t(args[1]) != shape.lane_type()
                    || res(0) != Type::V128
                    || lane as u32 >= shape.lanes())
                .then(|| "insertlane types or lane".into()),
                InstData::VUnary { op, shape, arg } => {
                    if t(arg) != Type::V128 || res(0) != Type::V128 {
                        Some("vector unary operand/result must be v128".into())
                    } else {
                        check_vunary(op, shape)
                    }
                }
                InstData::VBinary { op, shape, args } => {
                    if t(args[0]) != Type::V128 || t(args[1]) != Type::V128 || res(0) != Type::V128 {
                        Some("vector binary operands/result must be v128".into())
                    } else {
                        check_vbinary(op, shape)
                    }
                }
                InstData::VIcmp { shape, args, .. } => (t(args[0]) != Type::V128
                    || t(args[1]) != Type::V128
                    || res(0) != Type::V128
                    || shape.is_float())
                .then(|| "vicmp needs v128 operands and an integer shape".into()),
                InstData::VFcmp { shape, args, .. } => (t(args[0]) != Type::V128
                    || t(args[1]) != Type::V128
                    || res(0) != Type::V128
                    || !shape.is_float())
                .then(|| "vfcmp needs v128 operands and a float shape".into()),
                InstData::VSelect { args } => {
                    (args.iter().any(|&a| t(a) != Type::V128) || res(0) != Type::V128).then(|| "vselect operands must be v128".into())
                }
                InstData::Shuffle { args, idx } => {
                    if t(args[0]) != Type::V128 || t(args[1]) != Type::V128 || res(0) != Type::V128 {
                        Some("shuffle operands must be v128".into())
                    } else if idx.iter().any(|&i| i >= 32) {
                        Some("shuffle index out of range".into())
                    } else {
                        None
                    }
                }
                InstData::VBitmask { arg, .. } => {
                    (t(arg) != Type::V128 || res(0) != Type::I32).then(|| "vbitmask takes a v128 and gives an i32".into())
                }
                InstData::VReduce { op, shape, arg } => {
                    use BinaryOp::*;
                    let ok = if shape.is_float() {
                        matches!(op, Fadd | Fmin | Fmax)
                    } else {
                        matches!(op, Iadd | Smin | Smax | Umin | Umax)
                    };
                    if t(arg) != Type::V128 || res(0) != shape.lane_type() {
                        Some("vreduce operand must be v128, result the lane type".into())
                    } else if !ok {
                        Some(format!("vreduce_{} on {shape}", op.name()))
                    } else {
                        None
                    }
                }
                InstData::Return { args } => {
                    let a = f.list(args);
                    if a.len() != f.sig.returns.len() {
                        Some(format!("return of {} values, signature has {}", a.len(), f.sig.returns.len()))
                    } else {
                        a.iter()
                            .zip(&f.sig.returns)
                            .find(|(v, r)| t(**v) != r.ty)
                            .map(|(v, r)| format!("return value {v} is not {}", r.ty))
                    }
                }
                _ => None,
            };
            if let Some(m) = msg {
                let mut s = String::new();
                let _ = crate::print::write_inst(&mut s, f, decls, inst);
                return err(format!("{inst} ({s}): {m}"));
            }
        }
    }
    Ok(())
}

fn check_unary(op: UnaryOp, from: Type, to: Type) -> Option<String> {
    use UnaryOp::*;
    let ok = match op {
        Ineg | Bnot | Clz | Ctz | Popcnt | Bswap | Bitrev => from.is_int() && from == to,
        Sext | Uext => from.is_int() && to.is_int() && to.bits() > from.bits(),
        Trunc => from.is_int() && to.is_int() && to.bits() < from.bits(),
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => from.is_float() && from == to,
        SToF | UToF => from.is_int() && to.is_float(),
        FToSSat | FToUSat => from.is_float() && to.is_int(),
        FPromote => from.is_float() && to.is_float() && from.bits() < to.bits(),
        FDemote => from.is_float() && to.is_float() && from.bits() > to.bits(),
        Bitcast => {
            from.bits() == to.bits()
                && (from.is_float() != to.is_float() || (from.is_vector() && to == Type::I128) || (to.is_vector() && from == Type::I128))
        }
        NonNull => from.is_int() && from == to,
    };
    (!ok).then(|| format!("{} from {from} to {to} is invalid", op.name()))
}

fn check_vunary(op: UnaryOp, shape: VecShape) -> Option<String> {
    use UnaryOp::*;
    let ok = match op {
        Ineg | Bnot => !shape.is_float(),
        Popcnt => shape == VecShape::I8x16,
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => shape.is_float(),
        SToF | UToF => shape.is_float(),
        FToSSat | FToUSat => matches!(shape, VecShape::I32x4 | VecShape::I64x2),
        _ => false,
    };
    (!ok).then(|| format!("v{}.{shape} is invalid", op.name()))
}

fn check_vbinary(op: BinaryOp, shape: VecShape) -> Option<String> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        matches!(op, Iadd | Isub | Imul | Band | Bor | Bxor | Ishl | Ushr | Sshr | Smin | Smax | Umin | Umax)
            || (matches!(op, Sqdmulh | Sqrdmulh) && matches!(shape, VecShape::I16x8 | VecShape::I32x4))
            || (op == Swizzle && shape == VecShape::I8x16)
    };
    (!ok).then(|| format!("v{}.{shape} is invalid", op.name()))
}

/// The results `inst` must have (as the builder makes them), unless it is
/// a call (checked against its signature). Passes rely on these: a decoded
/// `load.i8` whose result claims i64 would make them combine values of
/// different types.
fn result_mismatch(f: &Function, inst: Inst, ptr_ty: Type) -> Option<String> {
    let t = |v: Value| f.value_type(f.resolve(v));
    let expected: &[Type] = match *f.inst(inst) {
        InstData::Call { .. } | InstData::CallIndirect { .. } => return None,
        InstData::Iconst { ty, .. }
        | InstData::Fconst { ty, .. }
        | InstData::Unary { ty, .. }
        | InstData::Load { ty, .. }
        | InstData::AtomicLoad { ty, .. }
        | InstData::AtomicRmw { ty, .. }
        | InstData::AtomicCas { ty, .. } => &[ty],
        InstData::Binary { args, .. } | InstData::Select { args, .. } => &[t(args[0])],
        InstData::Overflow { args, .. } => &[t(args[0]), Type::I8],
        InstData::Icmp { .. } | InstData::Fcmp { .. } => &[Type::I8],
        InstData::Vconst { .. }
        | InstData::Splat { .. }
        | InstData::InsertLane { .. }
        | InstData::VUnary { .. }
        | InstData::VBinary { .. }
        | InstData::VIcmp { .. }
        | InstData::VFcmp { .. }
        | InstData::VSelect { .. }
        | InstData::Shuffle { .. } => &[Type::V128],
        InstData::ExtractLane { shape, .. } | InstData::VReduce { shape, .. } => &[shape.lane_type()],
        InstData::VBitmask { .. } => &[Type::I32],
        InstData::VariadicStart
        | InstData::StackAddr { .. }
        | InstData::SymbolAddr { .. }
        | InstData::TlsAddr { .. }
        | InstData::LandingPad => &[ptr_ty],
        InstData::Store { .. }
        | InstData::MemOp { .. }
        | InstData::AtomicStore { .. }
        | InstData::Fence { .. }
        | InstData::LifetimeStart { .. }
        | InstData::LifetimeEnd { .. }
        | InstData::Jump { .. }
        | InstData::Brif { .. }
        | InstData::Switch { .. }
        | InstData::Return { .. }
        | InstData::Trap { .. }
        | InstData::Invoke { .. } => &[],
    };
    let n = f.num_results(inst);
    if n != expected.len() {
        return Some(format!("{} has {n} results, expected {}", f.inst(inst).opcode_name(), expected.len()));
    }
    let k = (0..n).find(|&k| f.value_type(f.result(inst, k)) != expected[k])?;
    Some(format!("{} result {k} is {}, expected {}", f.inst(inst).opcode_name(), f.value_type(f.result(inst, k)), expected[k]))
}

fn check_call(f: &Function, sig: &Signature, args: &[Value], inst: Inst) -> Option<String> {
    let fixed = sig.variadic_from.map_or(sig.params.len(), |v| v as usize);
    if args.len() < fixed || (sig.variadic_from.is_none() && args.len() != sig.params.len()) {
        return Some(format!("call passes {} args, signature has {}", args.len(), sig.params.len()));
    }
    for (i, (&a, p)) in args.iter().zip(&sig.params).enumerate().take(fixed) {
        if f.value_type(f.resolve(a)) != p.ty {
            return Some(format!("call arg {i} is {}, expected {}", f.value_type(f.resolve(a)), p.ty));
        }
    }
    if f.num_results(inst) != sig.returns.len() {
        return Some("call result count does not match signature".into());
    }
    for (i, r) in sig.returns.iter().enumerate() {
        if f.value_type(f.result(inst, i)) != r.ty {
            return Some(format!("call result {i} type mismatch"));
        }
    }
    None
}
