//! Pointer facts for the parameters of local functions, from their callers.
//!
//! A local function whose address is never taken is called only from this
//! module. When every call passes, for one pointer parameter, the address of
//! a stack slot of the caller that nothing else ever learns (the caller only
//! loads and stores through it and hands it to this parameter), and the
//! callee itself never lets the pointer go (it only loads and stores through
//! values computed from it, or compares them), then while the callee runs:
//! * the slot is reached through that parameter alone, so the parameter is
//!   `noalias` ([`Function::noalias_args`]);
//! * the slot is live, so its bytes past the offset passed are
//!   dereferenceable ([`Function::deref_args`]).
//!
//! `callback` handing its closure to `each(n, &mut |i| acc ^= i)` is the
//! shape: `each` receives the address of the closure's environment (a slot
//! holding `&mut acc`). Without the facts, the store to `acc` in the loop
//! may overwrite the environment, so neither the load of `&mut acc` nor
//! `acc` itself can leave the loop.
//!
//! Run between inlining and the late pipeline, when the calls are final.

use whizzler_ir::*;

use crate::alias::{Base, decompose};

#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    Unseen,
    /// Every call so far passes a private slot with this many bytes left.
    Slot(u32),
    Varies,
}

/// Adds the facts; returns the number of parameters that gained one.
pub fn run(m: &mut Module) -> usize {
    let nf = m.decls.funcs.len();
    let ptr_ty = m.decls.pointer_type();
    m.bodies.resize_with(nf, || None);
    // Candidate parameters: pointers of local functions whose address is
    // never taken, that the body never lets go.
    let mut cand: Vec<Vec<State>> = (0..nf)
        .map(|i| {
            let d = &m.decls.funcs[i];
            let Some(b) = m.bodies[i].as_ref() else { return Vec::new() };
            let Some(entry) = b.entry_block() else { return Vec::new() };
            if d.linkage != Linkage::Local || b.sig != d.sig || d.sig.variadic_from.is_some() || b.block_params(entry).len() != d.sig.params.len() {
                return Vec::new();
            }
            d.sig
                .params
                .iter()
                .enumerate()
                .map(|(k, p)| {
                    let plain = matches!(p.purpose, ArgPurpose::Normal | ArgPurpose::StructReturn);
                    if p.ty == ptr_ty && plain && !captures_param(b, b.block_params(entry)[k]) { State::Unseen } else { State::Varies }
                })
                .collect()
        })
        .collect();
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                cand[g.index()].clear();
            }
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        cand[p.index()].clear();
    }
    for b in m.bodies.iter().flatten() {
        for (_, i) in b.layout_insts() {
            if let InstData::SymbolAddr { sym: Symbol::Func(g), .. } = *b.inst(i) {
                cand[g.index()].clear();
            }
        }
    }
    if cand.iter().all(|c| !c.contains(&State::Unseen)) {
        return 0;
    }
    // Whether each param keeps its pointer to itself (fixed from here on,
    // whatever the calls pass).
    let nocapture: Vec<Vec<bool>> = cand.iter().map(|st| st.iter().map(|&s| s == State::Unseen).collect()).collect();
    for b in m.bodies.iter().flatten() {
        scan_caller(b, &nocapture, &mut cand);
    }
    let mut added = 0;
    for (i, st) in cand.iter().enumerate() {
        let Some(body) = m.bodies[i].as_mut() else { continue };
        for (k, s) in st.iter().enumerate() {
            let State::Slot(bytes) = *s else { continue };
            let k = k as u32;
            let mut gained = false;
            if !body.noalias_args.contains(&k) {
                body.noalias_args.push(k);
                gained = true;
            }
            if bytes > 0 {
                match body.deref_args.iter_mut().find(|x| x.0 == k) {
                    Some(x) if x.1 < bytes => {
                        x.1 = bytes;
                        gained = true;
                    }
                    Some(_) => {}
                    None => {
                        body.deref_args.push((k, bytes));
                        gained = true;
                    }
                }
            }
            added += usize::from(gained);
        }
    }
    added
}

/// Whether `f` may let the pointer `p` (an entry param) go: store a value
/// computed from it, pass one to a call, return one, or anything else but
/// loading and storing through it and comparing it.
fn captures_param(f: &Function, p: Value) -> bool {
    let mut derived = BitSet::new(f.values.len());
    derived.insert(p.index());
    let is = |d: &BitSet, v: Value| d.contains(f.resolve(v).index());
    // Values flow forward and through block params: iterate to a fixpoint.
    for _ in 0..16 {
        let mut grew = false;
        for (_, i) in f.layout_insts() {
            let d = f.inst(i);
            let mut uses = false;
            f.for_each_arg(i, |v| uses |= is(&derived, v));
            if !uses {
                continue;
            }
            match *d {
                InstData::Load { .. } | InstData::Icmp { .. } => {}
                InstData::Store { value, .. } => {
                    if is(&derived, value) {
                        return true;
                    }
                }
                InstData::MemOp { kind, args: [_, src, len] } => {
                    if is(&derived, len) || (kind == MemOpKind::Set && is(&derived, src)) {
                        return true;
                    }
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {
                    let mut flows: Vec<Value> = Vec::new();
                    f.for_each_dest(i, |bc| {
                        let ps = f.block_params(bc.block);
                        for (k, &a) in f.list(bc.args).iter().enumerate() {
                            if is(&derived, a)
                                && let Some(&pv) = ps.get(k)
                            {
                                flows.push(pv);
                            }
                        }
                    });
                    for pv in flows {
                        grew |= derived.insert(pv.index());
                    }
                }
                ref d if d.is_pure() && !d.is_terminator() => {
                    for r in 0..f.num_results(i) {
                        grew |= derived.insert(f.result(i, r).index());
                    }
                }
                _ => return true,
            }
        }
        if !grew {
            return false;
        }
    }
    true
}

/// Records, for each call of a candidate in `f`, what it passes.
fn scan_caller(f: &Function, nocapture: &[Vec<bool>], cand: &mut [Vec<State>]) {
    // The slot each value points into, by constant offsets.
    let slot_of = |v: Value| match decompose(f, v, 0) {
        (Base::Slot(s), off) => Some((s, off)),
        _ => None,
    };
    let mut escaped = BitSet::new(f.slots.len());
    // (callee, param, slot, offset) of each call that passes a slot.
    let mut sites: Vec<(FuncId, usize, StackSlot, i64)> = Vec::new();
    // Calls that pass something else for a candidate parameter.
    let mut varies: Vec<(FuncId, usize)> = Vec::new();
    for (_, i) in f.layout_insts() {
        let d = *f.inst(i);
        match d {
            InstData::StackAddr { .. } => {}
            InstData::Load { .. } | InstData::Icmp { .. } => {}
            InstData::Store { value, .. } => {
                if let Some((s, _)) = slot_of(value) {
                    escaped.insert(s.index());
                }
            }
            InstData::MemOp { kind, args: [_, src, len] } => {
                for v in [Some(len), (kind == MemOpKind::Set).then_some(src)].into_iter().flatten() {
                    if let Some((s, _)) = slot_of(v) {
                        escaped.insert(s.index());
                    }
                }
            }
            InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {
                // Constant offsets keep the slot (the result is followed on
                // its own); anything else makes an address we do not follow.
                let r = f.first_result(i);
                let into = slot_of(r).map(|x| x.0);
                f.for_each_arg(i, |v| {
                    if let Some((s, _)) = slot_of(v)
                        && into != Some(s)
                    {
                        escaped.insert(s.index());
                    }
                });
            }
            InstData::Call { callee, args } => {
                let a = f.list(args);
                let nc = &nocapture[callee.index()];
                for (k, &v) in a.iter().enumerate() {
                    let slot = slot_of(v);
                    let tracked = nc.len() == a.len() && nc[k];
                    match (slot, tracked) {
                        (Some((s, off)), true) => {
                            // A slot passed twice to one call reaches the
                            // callee through two params.
                            let twice = a.iter().enumerate().any(|(j, &w)| j != k && slot_of(w).is_some_and(|x| x.0 == s));
                            if twice {
                                escaped.insert(s.index());
                            }
                            sites.push((callee, k, s, off));
                        }
                        (Some((s, _)), false) => {
                            escaped.insert(s.index());
                        }
                        (None, true) => varies.push((callee, k)),
                        (None, false) => {}
                    }
                }
            }
            _ => {
                f.for_each_arg(i, |v| {
                    if let Some((s, _)) = slot_of(v) {
                        escaped.insert(s.index());
                    }
                });
            }
        }
    }
    let merge = |st: &mut State, next: State| {
        *st = match (*st, next) {
            (State::Varies, _) | (_, State::Varies) => State::Varies,
            (State::Unseen, n) => n,
            (State::Slot(a), State::Slot(b)) => State::Slot(a.min(b)),
            (s, State::Unseen) => s,
        }
    };
    for (g, k) in varies {
        merge(&mut cand[g.index()][k], State::Varies);
    }
    for (g, k, s, off) in sites {
        let size = i64::from(f.slots[s.index()].size);
        let next = if escaped.contains(s.index()) || off < 0 || off > size { State::Varies } else { State::Slot((size - off) as u32) };
        merge(&mut cand[g.index()][k], next);
    }
}
