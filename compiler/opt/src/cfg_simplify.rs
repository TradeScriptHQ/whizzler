//! CFG simplification.
//!
//! * folds `brif`/`switch` on constants, `brif` with identical targets,
//!   and small switches testing a range or two labels differing in one bit;
//! * drops impossible and default-equivalent switch cases;
//! * removes unreachable blocks;
//! * threads edges through empty forwarding blocks (`block: jump other(args)`);
//! * duplicates tiny `return`/`trap`-only blocks into their jump predecessors;
//! * merges a block into its single predecessor when that predecessor ends
//!   in an unconditional jump;
//! * removes trivial block parameters (all incoming args are the same value or
//!   the parameter itself).
//!
//! Every step is linear in the function size; the outer loop is bounded.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    simplify_inner(f, Some(cx))
}

/// A cleanup that ends by resuming into a landing pad of its own function
/// (what inlining leaves of a callee's `_Unwind_Resume` under an invoking
/// call: `call @_Unwind_Resume(e)`, `invoke .., unwind pad`) jumps to what
/// that pad does, with its exception: the pad is `landingpad`, `jump
/// body(..)` (split that way when it is not), and the cleanup ends in
/// `jump body(..)` with `e` in place of the pad's exception. One call, its
/// entry in the call-site table and a trip through the unwinder less per
/// level of inlined cleanups. This also forwards into catch handlers:
/// resuming a caught exception through the unwinder would enter the same
/// cleanup again instead of reaching the handler in this frame.
///
/// A pass of the late pipeline only (`chain_resumes`): a body is judged
/// for inlining with its `_Unwind_Resume` calls. Without them the bodies
/// that hold inlined cleanups look smaller and more of them are copied
/// (carnet's server: +3% of `__text`, where the bench loses 0.4%).
pub fn chain_resumes(f: &mut Function, cx: &PassCtx) -> bool {
    if !cx.decls.unwind {
        return false;
    }
    // (block, the exception it resumes with, the pad)
    let mut sites: SmallVec<[(Block, Value, BlockCall); 8]> = SmallVec::new();
    for &b in &f.layout {
        let insts = f.block_insts(b);
        let n = insts.len();
        if n < 2 {
            continue;
        }
        let InstData::Invoke { unwind, .. } = f.insts[insts[n - 1].index()] else { continue };
        let InstData::Call { callee, args } = f.insts[insts[n - 2].index()] else { continue };
        if cx.decls.func(callee).name != "_Unwind_Resume" {
            continue;
        }
        let &[e] = f.list(args) else { continue };
        let pad = unwind.block;
        if pad == b {
            continue;
        }
        if !f.block_insts(pad).iter().any(|&i| matches!(f.insts[i.index()], InstData::LandingPad)) {
            continue;
        }
        sites.push((b, e, unwind));
    }
    if sites.is_empty() {
        return false;
    }
    let mut split = false;
    for k in 0..sites.len() {
        let (b, e, unwind) = sites[k];
        let pad = unwind.block;
        let lp = *f.block_insts(pad).iter().find(|&&i| matches!(f.inst(i), InstData::LandingPad)).unwrap();
        // Already `landingpad`, `jump body(..)`, the exception used by
        // that jump only (not by what the pad dominates).
        let shaped = match *f.block_insts(pad) {
            [first, j] => {
                let mut vals = f.block_params(pad).to_vec();
                vals.push(f.first_result(lp));
                first == lp && matches!(f.insts[j.index()], InstData::Jump { .. })
                    && !f.layout_insts().any(|(_, i)| {
                        let mut used = false;
                        if i != j {
                            f.for_each_arg(i, |a| used |= vals.contains(&f.resolve(a)));
                        }
                        used
                    })
            }
            _ => false,
        };
        if !shaped {
            // pad: v = landingpad; rest   =>   pad: v2 = landingpad; jump body(v2)
            //                                  body(p): rest, with p for v
            let v = f.first_result(lp);
            // Scheduling can put instructions before the landingpad.
            // They belong to the shared body too, and its old parameters
            // must remain available when a resume bypasses the pad.
            let rest: Vec<Inst> = f.block_insts(pad).iter().copied().filter(|&i| i != lp).collect();
            let body = f.create_block();
            f.blocks[body.index()].cold = true;
            let params = std::mem::take(&mut f.blocks[pad.index()].params);
            let mut args = SmallVec::<[Value; 8]>::new();
            for (k, &pv) in params.iter().enumerate() {
                f.values[pv.index()].def = ValueDef::Param(body, k as u16);
                args.push(f.append_block_param(pad, f.value_type(pv)));
            }
            f.blocks[body.index()].params = params;
            let ptr_ty = f.pointer_type();
            let p = f.append_block_param(body, ptr_ty);
            f.blocks[body.index()].insts = rest.into_iter().collect();
            f.replace_uses(v, p);
            let nlp = f.make_inst(InstData::LandingPad, &[ptr_ty]);
            let nv = f.first_result(nlp);
            args.push(nv);
            let dest = f.block_call(body, &args);
            let j = f.make_inst(InstData::Jump { dest }, &[]);
            f.blocks[pad.index()].insts = [nlp, j].into_iter().collect();
            let at = f.layout.iter().position(|&x| x == pad).unwrap();
            f.layout.insert(at + 1, body);
            split = true;
            // A pad that resumes into another one: its resume moved.
            for s in sites[k + 1..].iter_mut().filter(|s| s.0 == pad) {
                s.0 = body;
            }
        }
        let &[lp, j] = f.block_insts(pad) else { unreachable!() };
        let InstData::Jump { dest } = f.insts[j.index()] else { unreachable!() };
        let v = f.first_result(lp);
        let e = f.resolve(e);
        let args: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&a| {
            let a = f.resolve(a);
            if a == v {
                e
            } else if let Some(k) = f.block_params(pad).iter().position(|&p| p == a) {
                f.resolve(f.list(unwind.args)[k])
            } else {
                a
            }
        }).collect();
        let dest = f.block_call(dest.block, &args);
        let jump = f.make_inst(InstData::Jump { dest }, &[]);
        let insts = &mut f.blocks[b.index()].insts;
        insts.truncate(insts.len() - 2);
        insts.push(jump);
        // Still cleanup code, as the call of `_Unwind_Resume` (cold) said.
        f.blocks[b.index()].cold = true;
    }
    if split {
        crate::util::resolve_aliases(f);
    }
    true
}

/// Is `pad` a landing pad that does nothing but resume the unwinding with
/// the exception it got: `landingpad`, `call @_Unwind_Resume(it)`, `trap`,
/// the last two possibly in a block of their own that it jumps to?
fn only_resumes(f: &Function, decls: &ModuleDecls, pad: Block) -> bool {
    let resume_of = |i: Inst| match *f.inst(i) {
        InstData::Call { callee, args } if decls.func(callee).name == "_Unwind_Resume" => match f.list(args) {
            &[e] => Some(f.resolve(e)),
            _ => None,
        },
        _ => None,
    };
    let is_trap = |i: Inst| matches!(f.inst(i), InstData::Trap { .. });
    let insts = f.block_insts(pad);
    let Some(&first) = insts.first() else { return false };
    if !matches!(f.inst(first), InstData::LandingPad) {
        return false;
    }
    let exc = f.resolve(f.first_result(first));
    match *insts {
        [_, call, trap] => resume_of(call) == Some(exc) && is_trap(trap),
        [_, jump] => {
            let InstData::Jump { dest } = *f.inst(jump) else { return false };
            let &[call, trap] = f.block_insts(dest.block) else { return false };
            let Some(e) = resume_of(call) else { return false };
            if !is_trap(trap) {
                return false;
            }
            // The exception of this pad, directly or as the argument of
            // the block's parameter.
            e == exc
                || f.block_params(dest.block).iter().position(|&p| p == e).is_some_and(|k| f.list(dest.args).get(k).is_some_and(|&a| f.resolve(a) == exc))
        }
        _ => false,
    }
}

pub fn simplify(f: &mut Function) -> bool {
    simplify_inner(f, None)
}

fn simplify_inner(f: &mut Function, cx: Option<&PassCtx>) -> bool {
    let mut changed = false;
    let mut alias_bloom = 0u64;
    let mut round_changed = false;
    for round in 0..6 {
        let fb = fold_branches_inner(f, if round == 0 { cx } else { None });
        round_changed = fb | thread_and_merge(f, &mut alias_bloom);
        if !round_changed {
            break;
        }
        changed = true;
    }
    if remove_trivial_params_bloom(f, &mut alias_bloom) {
        changed = true;
    }
    if f.ptr_32 && split_packed_i64_params(f) {
        changed = true;
    }
    // At the iteration limit the last round may have stranded blocks.
    if round_changed {
        remove_unreachable_blocks(f);
    }
    if alias_bloom != 0 {
        crate::util::resolve_aliases_bloom(f, alias_bloom);
    }
    changed
}

fn same_args(f: &Function, a: &BlockCall, b: &BlockCall) -> bool {
    a.block == b.block && {
        let (x, y) = (f.list(a.args), f.list(b.args));
        x.len() == y.len() && x.iter().zip(y).all(|(&p, &q)| f.resolve(p) == f.resolve(q))
    }
}

/// The outcome of a constant or comparison of two constants (one possibly
/// truncated): combines `iconst_of` and `const_icmp` in one value lookup.
#[inline]
fn const_brif_cond(f: &Function, cond: Value) -> Option<bool> {
    let v = f.resolve(cond);
    let d = f.value_inst_data(v)?;
    match *d {
        InstData::Iconst { ty, imm } => Some(mask(ty, imm as u64 as u128) != 0),
        InstData::Icmp { cc, args } => {
            let int = |v: Value| match *f.value_inst_data(v)? {
                InstData::Unary { op: UnaryOp::Trunc, ty, arg } => iconst_of(f, arg).map(|(_, c)| (ty, mask(ty, c))),
                _ => iconst_of(f, v),
            };
            let (ty, a) = int(args[0])?;
            let (_, b) = int(args[1])?;
            Some(crate::fold::icmp(cc, ty, a, b))
        }
        _ => None,
    }
}

/// Test a small set of case labels with one comparison. A consecutive
/// range needs at most a subtraction. Two labels differing in one bit
/// (for example 'A' and 'a') compare equal after clearing that bit.
fn small_switch(f: &mut Function, b: Block, t: Inst, arg: Value, table: SwitchRef) -> bool {
    let sw = &f.switches[table.index()];
    if sw.cases.is_empty() || sw.cases.len() > 3 {
        return false;
    }
    let hit = sw.cases[0].1;
    if !sw.cases[1..].iter().all(|(_, bc)| same_args(f, bc, &hit)) {
        return false;
    }
    let default = sw.default;
    let ty = f.value_type(arg);
    let mut keys: SmallVec<[u64; 3]> = sw.cases.iter().map(|&(v, _)| v).collect();
    keys.sort_unstable();
    let lo = keys[0];
    let hi = *keys.last().unwrap();
    let (adjust, cc, limit) = if keys.len() == 1 {
        (None, IntCC::Eq, lo)
    } else if keys.windows(2).all(|w| w[0].checked_add(1) == Some(w[1])) {
        if lo == 0 {
            (None, IntCC::Ule, hi)
        } else if hi == ty.mask() {
            (None, IntCC::Uge, lo)
        } else {
            (Some((BinaryOp::Isub, lo)), IntCC::Ule, hi - lo)
        }
    } else if keys.len() == 2 && (lo ^ hi).is_power_of_two() {
        (Some((BinaryOp::Band, !(lo ^ hi))), IntCC::Eq, lo)
    } else {
        return false;
    };
    // Switch selectors are at most 64 bits, so every immediate fits.
    let at = f.block_insts(b).len() - 1;
    let x = if let Some((op, imm)) = adjust {
        let (ki, k) = make_const(f, ty, imm as u128).unwrap();
        let (i, x) = make_single_result_inst(f, InstData::Binary { op, args: [arg, k] }, ty);
        f.blocks[b.index()].insts.splice(at..at, [ki, i]);
        x
    } else {
        arg
    };
    let (ki, k) = make_const(f, ty, limit as u128).unwrap();
    let (cmp, cond) = make_single_result_inst(f, InstData::Icmp { cc, args: [x, k] }, Type::I8);
    let at = f.block_insts(b).len() - 1;
    f.blocks[b.index()].insts.splice(at..at, [ki, cmp]);
    f.insts[t.index()] = InstData::Brif { cond, then_dest: hit, else_dest: default };
    true
}

fn fold_branches_inner(f: &mut Function, cx: Option<&PassCtx>) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        match f.insts[t.index()] {
            InstData::Invoke { normal, unwind, catch } => {
                let fold = match f.invoking_call(b) {
                    None => true,
                    Some(c) => cx.is_some_and(|cx| !cx.call_may_unwind(f, c) || (!catch && only_resumes(f, cx.decls, unwind.block))),
                };
                if fold {
                    f.insts[t.index()] = InstData::Jump { dest: normal };
                    changed = true;
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if let Some(taken) = const_brif_cond(f, cond) {
                    let dest = if taken { then_dest } else { else_dest };
                    f.insts[t.index()] = InstData::Jump { dest };
                    changed = true;
                } else if same_args(f, &then_dest, &else_dest) {
                    f.insts[t.index()] = InstData::Jump { dest: then_dest };
                    changed = true;
                }
            }
            InstData::Switch { arg, table } => {
                let ty = f.value_type(arg);
                if let Some((_, c)) = iconst_of(f, arg) {
                    let tb = &f.switches[table.index()];
                    let dest = tb.cases.iter().find(|(v, _)| *v as u128 == c).map_or(tb.default, |(_, bc)| *bc);
                    f.insts[t.index()] = InstData::Jump { dest };
                    changed = true;
                    continue;
                }
                // Drop cases that can never match or that behave like the default.
                let default = f.switches[table.index()].default;
                let mut cases = std::mem::take(&mut f.switches[table.index()].cases);
                let n0 = cases.len();
                let ty_mask = ty.mask();
                // A switch takes its first matching label. Removing a
                // default-equivalent case also shadows later copies of it.
                let mut to_default: Option<rustc_hash::FxHashSet<u64>> = None;
                cases.retain(|&(v, bc)| {
                    if v > ty_mask {
                        return false;
                    }
                    if same_args(f, &bc, &default) {
                        to_default.get_or_insert_with(Default::default).insert(v);
                        return false;
                    }
                    !to_default.as_ref().is_some_and(|s| s.contains(&v))
                });
                changed |= cases.len() != n0;
                f.switches[table.index()].cases = cases;
                if f.switches[table.index()].cases.is_empty() {
                    f.insts[t.index()] = InstData::Jump { dest: default };
                    changed = true;
                } else {
                    changed |= small_switch(f, b, t, arg, table);
                }
            }
            _ => {}
        }
    }
    changed
}

/// Is `b` a forwarding block: only `jump c(args)` with `c != b`, and its
/// params are used nowhere else?
fn forward_target(f: &Function, b: Block, uses: &mut Vec<u32>, has_uses: &mut bool) -> Option<BlockCall> {
    let insts = f.block_insts(b);
    if insts.len() != 1 {
        return None;
    }
    match f.insts[insts[0].index()] {
        InstData::Jump { dest } if dest.block != b => {
            let args = f.list(dest.args);
            if f.block_params(b).is_empty() {
                return Some(dest);
            }
            if !*has_uses {
                use_counts_into(f, uses);
                *has_uses = true;
            }
            for &p in f.block_params(b) {
                let local = args.iter().filter(|&&a| f.resolve(a) == p).count() as u32;
                if uses[p.index()] != local {
                    return None;
                }
            }
            Some(dest)
        }
        _ => None,
    }
}

/// Substitutes `b`'s params by `args` in `vals`.
fn subst_params(f: &Function, b: Block, args: &[Value], vals: &[Value], out: &mut SmallVec<[Value; 8]>) {
    out.clear();
    let params = f.block_params(b);
    for &v in vals {
        let v = f.resolve(v);
        match f.values[v.index()].def {
            ValueDef::Param(pb, i) if pb == b && params.get(i as usize) == Some(&v) => out.push(args[i as usize]),
            _ => out.push(v),
        }
    }
}

#[derive(Default)]
struct CfgScratch {
    npreds: Vec<u32>,
    incoming: IncomingEdges,
    uses: Vec<u32>,
}

thread_local! {
    static CFG_SCRATCH: std::cell::RefCell<CfgScratch> = std::cell::RefCell::new(CfgScratch::default());
}

/// Count incoming edges while dropping blocks unreachable from the entry.
/// Returns `(has_forwarder, has_jump, has_single_exit)`.
fn reachable_predecessor_counts(f: &mut Function, entry: Block, npreds: &mut Vec<u32>) -> (bool, bool, bool) {
    npreds.clear();
    npreds.resize(f.blocks.len(), 0);
    let mut stack = SmallVec::<[Block; 32]>::new();
    stack.push(entry);
    // An extra predecessor marks the entry as visited, including on backedges.
    npreds[entry.index()] = 1;
    let mut reachable = 0;
    let mut has_forwarder = false;
    let mut has_jump = false;
    let mut has_single_exit = false;
    macro_rules! edge_to {
        ($blk:expr) => {{
            let n = &mut npreds[$blk.index()];
            if *n == 0 {
                stack.push($blk);
            }
            *n += 1;
        }};
    }
    while let Some(b) = stack.pop() {
        reachable += 1;
        let insts = f.block_insts(b);
        if let Some(&t) = insts.last() {
            match *f.inst(t) {
                InstData::Jump { dest } => {
                    has_jump = true;
                    has_forwarder |= insts.len() == 1;
                    edge_to!(dest.block);
                }
                InstData::Brif { then_dest, else_dest, .. } => {
                    edge_to!(then_dest.block);
                    edge_to!(else_dest.block);
                }
                InstData::Invoke { normal, unwind, .. } => {
                    edge_to!(normal.block);
                    edge_to!(unwind.block);
                }
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    for &(_, bc) in &sw.cases {
                        edge_to!(bc.block);
                    }
                    edge_to!(sw.default.block);
                }
                InstData::Return { .. } | InstData::Trap { .. } => {
                    has_single_exit |= insts.len() == 1;
                }
                _ => {}
            }
        }
    }
    if reachable != f.layout.len() {
        f.layout.retain(|b| npreds[b.index()] != 0);
    }
    npreds[entry.index()] -= 1;
    (has_forwarder, has_jump, has_single_exit)
}

fn thread_and_merge(f: &mut Function, alias_bloom: &mut u64) -> bool {
    let before = f.layout.len();
    if before <= 1 {
        return false;
    }
    let entry = f.layout[0];
    let mut sc = CFG_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let (has_forwarder, has_jump, has_single_exit) = reachable_predecessor_counts(f, entry, &mut sc.npreds);
    let mut changed = f.layout.len() != before;
    if !has_forwarder && !has_jump {
        if sc.npreds.capacity() <= 1 << 16 && sc.incoming.capacity() <= 1 << 16 && sc.uses.capacity() <= 1 << 16 {
            let _ = CFG_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
        }
        return changed;
    }
    let mut buf: SmallVec<[Value; 8]> = SmallVec::new();
    let mut args_buf: SmallVec<[Value; 8]> = SmallVec::new();
    let mut has_uses = false;

    // 1. Thread edges through forwarding blocks and duplicate return/trap blocks.
    if has_forwarder || (has_jump && has_single_exit) {
        for bi in 0..f.layout.len() {
            let p = f.layout[bi];
            let Some(t) = f.terminator(p) else { continue };
            // Rewriting an edge or duplicating a return/trap cannot create a forwarding block.
            if has_forwarder {
                let n = num_edges(f, t);
                for e in 0..n {
                    let mut hops = 0;
                    loop {
                        let bc = edge(f, t, e);
                        if bc.block == entry || bc.block == p || hops > 8 || f.blocks[bc.block.index()].insts.len() != 1 {
                            break;
                        }
                        let Some(fwd) = forward_target(f, bc.block, &mut sc.uses, &mut has_uses) else { break };
                        if fwd.block == bc.block || fwd.block == entry {
                            break;
                        }
                        hops += 1;
                        args_buf.clear();
                        args_buf.extend(f.list(bc.args).iter().copied());
                        subst_params(f, bc.block, &args_buf, f.list(fwd.args), &mut buf);
                        let l = f.make_list(&buf);
                        sc.npreds[bc.block.index()] -= 1;
                        sc.npreds[fwd.block.index()] += 1;
                        *edge_mut(f, t, e) = BlockCall { block: fwd.block, args: l };
                        changed = true;
                    }
                }
            }
            // Jump to a block that only returns / traps: duplicate it.
            if has_single_exit
                && let InstData::Jump { dest } = f.insts[t.index()]
            {
                let d = dest.block;
                if d != p && sc.npreds[d.index()] > 1 && f.block_insts(d).len() == 1 {
                    let di = f.block_insts(d)[0];
                    match f.insts[di.index()] {
                        InstData::Return { args } => {
                            // With stack slots a return can expand to several frame
                            // restores. Keep a shared epilogue for multiway exits,
                            // but expose call + return so tail calls still lower.
                            if !f.slots.is_empty() && sc.npreds[d.index()] >= 3 {
                                let ins = f.block_insts(p);
                                if ins.len() < 2 || !f.inst(ins[ins.len() - 2]).is_call() {
                                    continue;
                                }
                            }
                            args_buf.clear();
                            args_buf.extend(f.list(dest.args).iter().copied());
                            subst_params(f, d, &args_buf, f.list(args), &mut buf);
                            let l = f.make_list(&buf);
                            f.insts[t.index()] = InstData::Return { args: l };
                            sc.npreds[d.index()] -= 1;
                            changed = true;
                        }
                        InstData::Trap { code } => {
                            f.insts[t.index()] = InstData::Trap { code };
                            sc.npreds[d.index()] -= 1;
                            changed = true;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // 2. Merge blocks into their single predecessor.
    if has_jump {
        let mut removed: Option<BitSet> = None;
        for bi in 0..f.layout.len() {
            let p = f.layout[bi];
            if removed.as_ref().is_some_and(|r| r.contains(p.index())) {
                continue;
            }
            while let Some(t) = f.terminator(p) {
                let InstData::Jump { dest } = f.insts[t.index()] else { break };
                let b = dest.block;
                if b == p || b == entry || sc.npreds[b.index()] != 1 || removed.as_ref().is_some_and(|r| r.contains(b.index())) {
                    break;
                }
                // An `invoke` applies to the last call of its block: `b` must
                // bring its own (else a call of `p` would get the unwind edge).
                if matches!(f.terminator(b).map(|t| &f.insts[t.index()]), Some(InstData::Invoke { .. })) && f.invoking_call(b).is_none() {
                    break;
                }
                // Replace b's params by the jump args.
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
                let args: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(dest.args));
                for (&pv, &a) in params.iter().zip(&args) {
                    f.replace_uses(pv, a);
                    *alias_bloom |= 1u64 << (pv.0 & 63);
                }
                f.blocks[b.index()].params.clear();
                let moved = std::mem::take(&mut f.blocks[b.index()].insts);
                let pinsts = &mut f.blocks[p.index()].insts;
                pinsts.pop();
                pinsts.extend(moved);
                removed.get_or_insert_with(|| BitSet::new(f.blocks.len())).insert(b.index());
                changed = true;
            }
        }
        if let Some(removed) = removed {
            f.layout.retain(|b| !removed.contains(b.index()));
        }
    }
    if sc.npreds.capacity() <= 1 << 16 && sc.incoming.capacity() <= 1 << 16 && sc.uses.capacity() <= 1 << 16 {
        let _ = CFG_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    changed
}

/// Removes block params whose incoming values are all identical (ignoring
/// the param itself), and params that duplicate another param of their
/// block. Iterates to a fixpoint (bounded).
pub fn remove_trivial_params(f: &mut Function) -> bool {
    let mut bloom = 0u64;
    remove_trivial_params_bloom(f, &mut bloom)
}

fn remove_trivial_params_bloom(f: &mut Function, alias_bloom: &mut u64) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    // Nothing to look at without a block param outside the entry.
    if !f.layout.iter().any(|&b| b != entry && !f.blocks[b.index()].params.is_empty()) {
        return false;
    }
    let mut incoming = CFG_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().incoming)).unwrap_or_default();
    incoming_edges_with_args_into(f, &mut incoming);
    let mut changed = false;
    for _ in 0..8 {
        let mut any = false;
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            if b == entry || f.blocks[b.index()].params.is_empty() {
                continue;
            }
            let inc = &incoming[b.index()];
            if inc.is_empty() {
                continue;
            }
            let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
            let mut keep: SmallVec<[bool; 8]> = SmallVec::from_elem(true, params.len());
            for (pi, &p) in params.iter().enumerate() {
                let mut same: Option<Value> = None;
                let mut trivial = true;
                for &(t, e) in inc.iter() {
                    let bc = edge(f, t, e as usize);
                    let a = f.resolve(f.list(bc.args)[pi]);
                    if a == p || Some(a) == same {
                        continue;
                    }
                    if same.is_some() {
                        trivial = false;
                        break;
                    }
                    same = Some(a);
                }
                if trivial && let Some(s) = same {
                    f.replace_uses(p, s);
                    *alias_bloom |= 1u64 << (p.0 & 63);
                    keep[pi] = false;
                }
            }
            // Two params fed the same value on every edge are one (a slot
            // promoted next to the param that already carried its contents).
            if params.len() >= 2 && params.len() <= 32 {
                for j in 1..params.len() {
                    if !keep[j] {
                        continue;
                    }
                    let tj = f.value_type(params[j]);
                    for i in 0..j {
                        if !keep[i] || f.value_type(params[i]) != tj {
                            continue;
                        }
                        let same = inc.iter().all(|&(t, e)| {
                            let l = f.list(edge(f, t, e as usize).args);
                            let (x, y) = (f.resolve(l[i]), f.resolve(l[j]));
                            x == y || (x == params[i] && y == params[j])
                        });
                        if same {
                            f.replace_uses(params[j], params[i]);
                            *alias_bloom |= 1u64 << (params[j].0 & 63);
                            keep[j] = false;
                            break;
                        }
                    }
                }
            }
            if keep.iter().any(|k| !k) {
                remove_block_params(f, b, &keep, inc);
                any = true;
            }
        }
        changed |= any;
        if !any {
            break;
        }
    }
    if incoming.capacity() <= 1 << 16 {
        let _ = CFG_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
    }
    changed
}

/// The longest block [`merge_ends`] compares.
const MERGE_ENDS_MAX: usize = 12;

/// Blocks that end a path the same way are one block.
///
/// ```text
/// block7:  v9 = iconst 1; call @handle_error(v9, v4); trap 1
/// block12: v31 = iconst 1; call @handle_error(v31, v4); trap 1    => block7
/// ```
/// A callee inlined at several places brings its failure paths with it
/// each time: the same `handle_error`, `panic_bounds_check` or
/// `unwrap_failed` call with the same operands, once per copy (a quarter
/// of the calls of noreturn functions in regex-automata). A block without
/// parameters that only holds constants and direct calls and ends in a
/// `trap` defines nothing that is used elsewhere; when another one has
/// the same instructions with the same operands (the same value, or the
/// same constant), every branch to it goes to the first instead.
///
/// So do the blocks whose last call may unwind, when they leave it the
/// same way: an `invoke` into a block that only traps, without arguments,
/// whose landing pads are one block or go on the same way (each only
/// jumps to the same cleanup with the same values, its own exception
/// aside). Where locals are live, the panics of an inlined callee all
/// run one cleanup of the caller. Such a block has successors: it only
/// goes when nothing it defines is used elsewhere.
pub fn merge_ends(f: &mut Function, _cx: &PassCtx) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    // `b` only traps.
    fn only_traps(f: &Function, b: Block) -> Option<&InstData> {
        match f.block_insts(b) {
            &[t] if f.block_params(b).is_empty() && matches!(f.inst(t), InstData::Trap { .. }) => Some(f.inst(t)),
            _ => None,
        }
    }
    // The landing pad of an end that unwinds.
    fn end_pad(f: &Function, t: Inst) -> Option<Block> {
        match *f.inst(t) {
            InstData::Invoke { normal, unwind, .. }
                if normal.args.len == 0 && unwind.args.len == 0 && normal.block != unwind.block && only_traps(f, normal.block).is_some() =>
            {
                Some(unwind.block)
            }
            _ => None,
        }
    }
    // Where a pad that only jumps goes, and with what (`None`: the
    // exception it landed with).
    fn pad_jump(f: &Function, pad: Block) -> Option<(Block, SmallVec<[Option<Value>; 4]>)> {
        let &[lp, j] = f.block_insts(pad) else { return None };
        let (InstData::LandingPad, InstData::Jump { dest }) = (f.inst(lp), f.inst(j)) else { return None };
        if !f.block_params(pad).is_empty() || dest.block == pad {
            return None;
        }
        let args = f.list(dest.args).iter().map(|&v| f.resolve(v)).map(|v| (!f.inst_results(lp).any(|r| r == v)).then_some(v)).collect();
        Some((dest.block, args))
    }
    fn same_end(f: &Function, a: Inst, b: Inst) -> bool {
        match (*f.inst(a), *f.inst(b)) {
            (InstData::Invoke { normal: n1, unwind: u1, catch: c1 }, InstData::Invoke { normal: n2, unwind: u2, catch: c2 }) => {
                c1 == c2
                    && end_pad(f, a).is_some()
                    && end_pad(f, b).is_some()
                    && only_traps(f, n1.block) == only_traps(f, n2.block)
                    && (u1.block == u2.block || pad_jump(f, u1.block).is_some_and(|x| pad_jump(f, u2.block) == Some(x)))
            }
            (x, y) => x == y,
        }
    }
    // The constant behind an operand, if it is one.
    fn emit_const(f: &Function, v: Value) -> Option<InstData> {
        match f.value_inst_data(v) {
            Some(d @ (InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::SymbolAddr { .. })) => Some(*d),
            _ => None,
        }
    }
    fn same_value(f: &Function, a: Value, b: Value) -> bool {
        let (a, b) = (f.resolve(a), f.resolve(b));
        a == b || emit_const(f, a).is_some_and(|x| emit_const(f, b) == Some(x))
    }
    // The calls (the constants in between are only their operands).
    fn calls(f: &Function, b: Block) -> impl Iterator<Item = (FuncId, ValueList)> + '_ {
        f.block_insts(b).iter().filter_map(move |&i| match *f.inst(i) {
            InstData::Call { callee, args } => Some((callee, args)),
            _ => None,
        })
    }
    fn same_block(f: &Function, a: Block, b: Block) -> bool {
        let same_call = |(c, p): (FuncId, ValueList), (d, q): (FuncId, ValueList)| {
            let (p, q) = (f.list(p), f.list(q));
            c == d && p.len() == q.len() && p.iter().zip(q).all(|(&u, &v)| same_value(f, u, v))
        };
        f.terminator(a).zip(f.terminator(b)).is_some_and(|(s, t)| same_end(f, s, t)) && calls(f, a).zip(calls(f, b)).all(|(x, y)| same_call(x, y))
    }
    let mut seen: rustc_hash::FxHashMap<(u32, u32), SmallVec<[Block; 2]>> = Default::default();
    let mut to: Vec<(Block, Block)> = Vec::new();
    // Some candidate unwinds.
    let mut unwinds = false;
    for &b in &f.layout {
        let insts = f.block_insts(b);
        if b == entry || insts.len() < 2 || insts.len() > MERGE_ENDS_MAX || !f.block_params(b).is_empty() {
            continue;
        }
        let Some((&t, body)) = insts.split_last() else { continue };
        let mut key = match end_pad(f, t) {
            Some(pad) => {
                unwinds = true;
                // (Pads that go on the same way meet in one list.)
                1 + pad_jump(f, pad).map_or(pad.0, |(to, _)| to.0)
            }
            None if matches!(f.inst(t), InstData::Trap { .. }) => 0,
            None => continue,
        };
        let mut calls = 0u32;
        let ok = body.iter().all(|&i| match f.inst(i) {
            InstData::Call { callee, .. } => {
                key = key.wrapping_mul(31).wrapping_add(callee.index() as u32);
                calls += 1;
                true
            }
            InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::SymbolAddr { .. } => true,
            _ => false,
        });
        if !ok || calls == 0 {
            continue;
        }
        let list = seen.entry((key, calls)).or_default();
        match list.iter().find(|&&a| same_block(f, a, b)) {
            Some(&a) => to.push((b, a)),
            None => list.push(b),
        }
    }
    // A block that unwinds has successors, which may use what it defines
    // (they do not when they are also reached from the block it would
    // merge into, but that is not looked at): it stays if anything does.
    if unwinds && to.iter().any(|&(b, _)| f.terminator(b).is_some_and(|t| end_pad(f, t).is_some())) {
        let mut going = vec![false; f.blocks.len()];
        let mut def_in = vec![u32::MAX; f.values.len()];
        for &(b, _) in &to {
            if f.terminator(b).is_some_and(|t| end_pad(f, t).is_some()) {
                going[b.index()] = true;
                for &i in f.block_insts(b) {
                    for v in f.inst_results(i) {
                        def_in[v.index()] = b.0;
                    }
                }
            }
        }
        let mut stays = vec![false; f.blocks.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                for v in f.inst_args(i) {
                    let d = def_in[f.resolve(v).index()];
                    if d != u32::MAX && d != b.0 {
                        stays[d as usize] = true;
                    }
                }
            }
        }
        to.retain(|&(b, _)| !(going[b.index()] && stays[b.index()]));
    }
    if to.is_empty() {
        return false;
    }
    let mut map: Vec<Block> = (0..f.blocks.len()).map(Block::new).collect();
    let mut kept: SmallVec<[Block; 8]> = SmallVec::new();
    for &(b, a) in &to {
        map[b.index()] = a;
        if !kept.contains(&a) {
            kept.push(a);
        }
    }
    // The constants of a kept block come with it: the one it used may not
    // be available on the paths that now lead to it.
    for &a in &kept {
        let mut own: SmallVec<[(Value, Value); 4]> = SmallVec::new();
        for k in 0..f.block_insts(a).len() {
            let i = f.block_insts(a)[k];
            if let Some(&InstData::Iconst { .. } | &InstData::Fconst { .. } | &InstData::SymbolAddr { .. }) = f.insts.get(i.index()) {
                let v = f.first_result(i);
                own.push((v, v));
            }
        }
        let mut k = 0;
        while k < f.block_insts(a).len() {
            let i = f.block_insts(a)[k];
            k += 1;
            let InstData::Call { callee, args } = *f.inst(i) else { continue };
            let mut list: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
            let mut changed = false;
            for v in list.iter_mut() {
                let Some(d) = emit_const(f, *v) else { continue };
                let new = match own.iter().find(|&&(o, _)| o == *v) {
                    Some(&(_, n)) => n,
                    None => {
                        let ty = f.value_type(*v);
                        let ni = f.make_inst(d, &[ty]);
                        let n = f.first_result(ni);
                        f.blocks[a.index()].insts.insert(0, ni);
                        k += 1;
                        own.push((*v, n));
                        own.push((n, n));
                        n
                    }
                };
                if new != *v {
                    *v = new;
                    changed = true;
                }
            }
            if changed {
                let args = f.make_list(&list);
                f.insts[i.index()] = InstData::Call { callee, args };
            }
        }
    }
    for bi in 0..f.layout.len() {
        let p = f.layout[bi];
        if let Some(t) = f.terminator(p) {
            f.for_each_dest_mut(t, |bc| bc.block = map[bc.block.index()]);
        }
    }
    f.layout.retain(|b| map[b.index()] == *b);
    if unwinds {
        // The blocks that only trap after the calls that went, and their
        // pads.
        crate::util::remove_unreachable_blocks(f);
    }
    true
}

#[derive(Copy, Clone)]
enum PackedHalf {
    Val(Value),
    Const(u32),
}

/// Matches a 64-bit integer built from two 32-bit halves (`(lo & 0xFFFF_FFFF) | (hi << 32)`).
fn unpack_i64_pair(f: &Function, v: Value) -> Option<(PackedHalf, PackedHalf)> {
    let v = f.resolve(v);
    let &InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, args: [a, b] } =
        f.value_inst_data(v)?
    else {
        return None;
    };
    let lo_half = |x: Value| -> Option<PackedHalf> {
        let x = f.resolve(x);
        match *f.value_inst_data(x)? {
            InstData::Iconst { imm, .. } if (0..=i64::from(u32::MAX)).contains(&imm) => {
                Some(PackedHalf::Const(imm as u32))
            }
            InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }
                if matches!(f.value_type(f.resolve(arg)), Type::I8 | Type::I16 | Type::I32) =>
            {
                Some(PackedHalf::Val(f.resolve(arg)))
            }
            _ => None,
        }
    };
    let hi_half = |x: Value| -> Option<PackedHalf> {
        let x = f.resolve(x);
        match *f.value_inst_data(x)? {
            InstData::Iconst { imm, .. } if (imm as u64) & 0xFFFF_FFFF == 0 => {
                Some(PackedHalf::Const(((imm as u64) >> 32) as u32))
            }
            InstData::Binary { op: BinaryOp::Ishl, args: [y, sh] }
                if iconst_of(f, sh).is_some_and(|(_, k)| k == 32) =>
            {
                lo_half(y)
            }
            _ => None,
        }
    };
    match (lo_half(a), hi_half(b)) {
        (Some(lo), Some(hi)) => Some((lo, hi)),
        _ => lo_half(b).zip(hi_half(a)),
    }
}

/// On 32-bit pointer targets (`wasm32`), slices and 2x32-bit structs are
/// often carried across loop/join block parameters packed into a single `i64`
/// (`bor (uext lo), (ishl (uext hi), 32)`). When every user of such an `i64`
/// block parameter only extracts its 32-bit halves (`trunc` and `trunc (ushr 32)`),
/// split it into two `i32` block parameters so the loop body avoids re-packing
/// and unpacking on every iteration and exposes the `i32` induction variables
/// to downstream passes.
fn split_packed_i64_params(f: &mut Function) -> bool {
    if f.layout.len() < 2 {
        return false;
    }
    let has_i64_param = f.layout.iter().skip(1).any(|&b| {
        f.block_params(b).iter().any(|&p| f.value_type(p) == Type::I64)
    });
    if !has_i64_param {
        return false;
    }
    let mut any_changed = false;
    for _ in 0..8 {
        let mut users: Vec<SmallVec<[Inst; 4]>> = vec![SmallVec::new(); f.values.len()];
        let mut inc: Vec<SmallVec<[(Block, Inst, usize); 4]>> = vec![SmallVec::new(); f.blocks.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if !users[v.index()].contains(&i) {
                        users[v.index()].push(i);
                    }
                });
            }
            if let Some(t) = f.terminator(b) {
                for e in 0..num_edges(f, t) {
                    let dst = edge(f, t, e).block;
                    inc[dst.index()].push((b, t, e));
                }
            }
        }
        let mut split_one = None;
        'find: for &b in f.layout.iter().skip(1) {
            let nparams = f.block_params(b).len();
            if nparams == 0 || nparams >= 32 || inc[b.index()].is_empty() {
                continue;
            }
            if !inc[b.index()].iter().all(|&(_, t, _)| {
                matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. })
            }) {
                continue;
            }
            for k in 0..nparams {
                let p = f.block_params(b)[k];
                if f.value_type(p) != Type::I64 || users[p.index()].is_empty() {
                    continue;
                }
                let has_packed = inc[b.index()].iter().any(|&(_, t, e)| {
                    let arg = f.list(edge(f, t, e).args)[k];
                    unpack_i64_pair(f, arg).is_some()
                });
                if !has_packed {
                    continue;
                }
                let mut lo_users: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut hi_shifts: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut hi_users: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut ok = true;
                for &u in &users[p.index()] {
                    match *f.inst(u) {
                        InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8 | Type::I16 | Type::I32, arg }
                            if f.resolve(arg) == p =>
                        {
                            lo_users.push(u);
                        }
                        InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, sh] }
                            if f.resolve(x) == p
                                && f.resolve(sh) != p
                                && iconst_of(f, sh).is_some_and(|(_, c)| c == 32) =>
                        {
                            let sr = f.first_result(u);
                            if users[sr.index()].is_empty() {
                                ok = false;
                                break;
                            }
                            hi_shifts.push(u);
                            for &tu in &users[sr.index()] {
                                if matches!(
                                    *f.inst(tu),
                                    InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8 | Type::I16 | Type::I32, arg }
                                        if f.resolve(arg) == sr
                                ) {
                                    hi_users.push(tu);
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {
                            let cond_uses_p = match *f.inst(u) {
                                InstData::Brif { cond, .. } => f.resolve(cond) == p,
                                InstData::Switch { arg, .. } => f.resolve(arg) == p,
                                _ => false,
                            };
                            if cond_uses_p {
                                ok = false;
                                break;
                            }
                            for e in 0..num_edges(f, u) {
                                let bc = edge(f, u, e);
                                for (ai, &av) in f.list(bc.args).iter().enumerate() {
                                    if f.resolve(av) == p && !(bc.block == b && ai == k) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if !ok {
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && (!lo_users.is_empty() || !hi_users.is_empty()) {
                    split_one = Some((b, k, p, lo_users, hi_shifts, hi_users, inc[b.index()].clone()));
                    break 'find;
                }
            }
        }
        let Some((b, k, p, lo_users, hi_shifts, hi_users, edges)) = split_one else {
            break;
        };
        let hi_idx = f.blocks[b.index()].params.len();
        let p_lo = f.make_value(Type::I32, ValueDef::Param(b, k as u16));
        let p_hi = f.make_value(Type::I32, ValueDef::Param(b, hi_idx as u16));
        f.blocks[b.index()].params[k] = p_lo;
        f.blocks[b.index()].params.push(p_hi);

        let materialize_half = |f: &mut Function, pb: Block, h: PackedHalf| -> Value {
            let pos = f.blocks[pb.index()].insts.len() - 1;
            match h {
                PackedHalf::Const(c) => {
                    let (ci, cv) = make_const(f, Type::I32, c as u128).unwrap();
                    f.blocks[pb.index()].insts.insert(pos, ci);
                    cv
                }
                PackedHalf::Val(v) => {
                    if f.value_type(v) == Type::I32 {
                        v
                    } else {
                        let (ei, ev) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg: v }, Type::I32);
                        f.blocks[pb.index()].insts.insert(pos, ei);
                        ev
                    }
                }
            }
        };

        for (pb, t, e) in edges {
            let old_args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(edge(f, t, e).args));
            let arg = f.resolve(old_args[k]);
            let (lo_v, hi_v) = if arg == p {
                (p_lo, p_hi)
            } else if let Some((lo_h, hi_h)) = unpack_i64_pair(f, arg) {
                (materialize_half(f, pb, lo_h), materialize_half(f, pb, hi_h))
            } else if let Some((_, c)) = iconst_of(f, arg) {
                (
                    materialize_half(f, pb, PackedHalf::Const(c as u32)),
                    materialize_half(f, pb, PackedHalf::Const((c >> 32) as u32)),
                )
            } else {
                let pos = f.blocks[pb.index()].insts.len() - 1;
                let (li, lv) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg }, Type::I32);
                let (c32i, c32v) = make_const(f, Type::I64, 32).unwrap();
                let (shi, shv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Ushr, args: [arg, c32v] }, Type::I64);
                let (hi, hv) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: shv }, Type::I32);
                f.blocks[pb.index()].insts.splice(pos..pos, [li, c32i, shi, hi]);
                (lv, hv)
            };
            let mut new_args = old_args;
            new_args[k] = lo_v;
            new_args.push(hi_v);
            let bc = f.block_call(b, &new_args);
            *edge_mut(f, t, e) = bc;
        }

        let mut dead_insts: SmallVec<[Inst; 4]> = hi_shifts;
        for u in lo_users {
            if let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = &mut f.insts[u.index()] {
                if *ty == Type::I32 {
                    f.replace_uses(f.first_result(u), p_lo);
                    dead_insts.push(u);
                } else {
                    *arg = p_lo;
                }
            }
        }
        for u in hi_users {
            if let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = &mut f.insts[u.index()] {
                if *ty == Type::I32 {
                    f.replace_uses(f.first_result(u), p_hi);
                    dead_insts.push(u);
                } else {
                    *arg = p_hi;
                }
            }
        }
        if !dead_insts.is_empty() {
            for &blk in &f.layout {
                let insts = &mut f.blocks[blk.index()].insts;
                if insts.iter().any(|i| dead_insts.contains(i)) {
                    insts.retain(|i| !dead_insts.contains(i));
                }
            }
        }
        resolve_aliases(f);
        any_changed = true;
    }
    any_changed
}
