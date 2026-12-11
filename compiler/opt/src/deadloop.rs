//! Removal of loops whose work is never used.
//!
//! ```text
//! h(p): x = load p            (no stores, calls, traps)
//!       brif (x == 5), b, exit(a)
//! b:    q = iadd p, 32
//!       jump h(q)             =>   entry edges jump to exit(a)
//! ```
//! A loop qualifies when it has no side effects (only pure instructions and
//! non-volatile loads), none of its values is used outside it, and all its
//! exit edges go to one block with the same arguments (defined outside the
//! loop). Rust has no forward-progress guarantee, so the loop must also
//! provably terminate: its header reads memory at a pointer that every back
//! edge advances by a nonzero constant. An endless run would read ever
//! further away from any allocation, which is undefined behavior, so every
//! defined execution leaves the loop, through the one exit, with the same
//! arguments. (This is syn's `Cursor` walk over `None` groups whose result
//! `peek_keyword` drops; LLVM keeps it: it cannot assume progress for Rust.)

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    for _ in 0..8 {
        if !remove_one(f) {
            break;
        }
        changed = true;
        remove_unreachable_blocks(f);
    }
    changed
}

fn strip(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    v
}

fn body_is_acyclic(f: &Function, header: Block, blocks: &[Block], in_loop: &BitSet) -> bool {
    if blocks.len() <= 1 {
        return true;
    }
    // Kahn's algorithm on the subgraph induced by `blocks`, excluding edges back to `header`.
    let mut indeg = vec![0u32; f.blocks.len()];
    for &b in blocks {
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..num_edges(f, t) {
            let s = edge(f, t, e).block;
            if s != header && in_loop.contains(s.index()) {
                indeg[s.index()] += 1;
            }
        }
    }
    let mut ready: SmallVec<[Block; 8]> = blocks.iter().copied().filter(|&b| indeg[b.index()] == 0).collect();
    let mut visited = 0usize;
    while let Some(b) = ready.pop() {
        visited += 1;
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..num_edges(f, t) {
            let s = edge(f, t, e).block;
            if s != header && in_loop.contains(s.index()) {
                indeg[s.index()] -= 1;
                if indeg[s.index()] == 0 {
                    ready.push(s);
                }
            }
        }
    }
    visited == blocks.len()
}

fn remove_one(f: &mut Function) -> bool {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dom_tree(), ana.loop_info());
    'loops: for l in li.loops.iter().rev() {
        let h = l.header;
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // Defined in the loop.
        let mut def = BitSet::new(f.values.len());
        for &b in &l.blocks {
            for &p in f.block_params(b) {
                def.insert(p.index());
            }
            for &i in f.block_insts(b) {
                for r in f.inst_results(i) {
                    def.insert(r.index());
                }
            }
        }
        // Side effects and exits.
        let mut exit: Option<(Block, SmallVec<[Value; 4]>)> = None;
        for &b in &l.blocks {
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                let ok = match d {
                    InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
                    InstData::Trap { .. } => false,
                    // a division cannot trap: not by 0, and a signed one not by -1 (MIN / -1 overflows)
                    InstData::Binary { op: op @ (BinaryOp::Udiv | BinaryOp::Sdiv | BinaryOp::Urem | BinaryOp::Srem), args: [_, y] } => {
                        iconst_of(f, *y).is_some_and(|(ty, c)| c != 0 && (!matches!(op, BinaryOp::Sdiv | BinaryOp::Srem) || sign_extend(ty, c) != -1))
                    }
                    d if d.is_terminator() => true,
                    d => !d.writes_memory() && !d.is_call() && !d.reads_memory(),
                };
                if !ok {
                    continue 'loops;
                }
            }
            let Some(t) = f.terminator(b) else { continue 'loops };
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                if in_loop.contains(bc.block.index()) {
                    continue;
                }
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                if args.iter().any(|a| def.contains(a.index())) {
                    continue 'loops;
                }
                match &exit {
                    None => exit = Some((bc.block, args)),
                    Some((eb, ea)) if *eb == bc.block && *ea == args => {}
                    _ => continue 'loops,
                }
            }
        }
        let Some((eb, eargs)) = exit else { continue };
        // No other use outside the loop.
        for &b in &f.layout {
            if in_loop.contains(b.index()) {
                continue;
            }
            let mut used = false;
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| used |= def.contains(f.resolve(v).index()));
            }
            if used {
                continue 'loops;
            }
        }
        // Termination: either (a) a header param advanced by a nonzero constant
        // on every back edge and used as a load address in the header, or (b) a
        // counting loop with no inner cycle whose dominating exit test compares
        // a unit/odd-stepped integer header param (or its next value) against a
        // loop-invariant bound such that the test must eventually become false.
        let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(h));
        let mut latches: SmallVec<[Block; 4]> = SmallVec::new();
        for &b in &l.blocks {
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    if !latches.contains(&b) {
                        latches.push(b);
                    }
                    break;
                }
            }
        }
        let step_of = |f: &Function, v: Value, p: Value| -> Option<u128> {
            let a = strip(f, v);
            let ty = f.value_type(p);
            if !ty.is_int() || ty.bits() > 64 {
                return None;
            }
            match *f.value_inst_data(a)? {
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let k = if strip(f, x) == p {
                        y
                    } else if strip(f, y) == p {
                        x
                    } else {
                        return None;
                    };
                    let (_, c) = iconst_of(f, k)?;
                    let c = mask(ty, c);
                    (c != 0).then_some(c)
                }
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if strip(f, x) == p => {
                    let (_, c) = iconst_of(f, y)?;
                    let c = mask(ty, 0u128.wrapping_sub(c));
                    (c != 0).then_some(c)
                }
                _ => None,
            }
        };
        let progress = !latches.is_empty() && params.iter().enumerate().any(|(pi, &p)| {
            let mut same_step: Option<u128> = None;
            let mut uniform_step = true;
            for &b in &l.blocks {
                let Some(t) = f.terminator(b) else { return false };
                for e in 0..num_edges(f, t) {
                    let bc = edge(f, t, e);
                    if bc.block != h {
                        continue;
                    }
                    let Some(st) = step_of(f, f.list(bc.args)[pi], p) else { return false };
                    match same_step {
                        None => same_step = Some(st),
                        Some(prev) if prev == st => {}
                        Some(_) => uniform_step = false,
                    }
                }
            }
            let (true, Some(step)) = (uniform_step, same_step) else { return false };
            // Check that the loop body (excluding back edges to `h`) is acyclic,
            // so no inner cycle can prevent reaching the exit test on every turn.
            if !body_is_acyclic(f, h, &l.blocks, &in_loop) {
                return false;
            }
            // A pointer that moves by the same step on every turn and is read
            // on every turn leaves its object eventually: the loop ends before
            // that. (One that moves back and forth may loop forever.)
            if f.block_insts(h).iter().any(|&i| matches!(*f.inst(i), InstData::Load { addr, .. } if strip(f, addr) == p)) {
                return true;
            }
            let ty = f.value_type(p);
            let umax = mask(ty, u128::MAX);
            let smax = crate::fold::signed_max_bits(ty) as i128;
            let smin = -(smax + 1);
            l.blocks.iter().any(|&b| {
                if !latches.iter().all(|&lt| dt.dominates(b, lt)) {
                    return false;
                }
                let Some(t) = f.terminator(b) else { return false };
                let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
                let then_in = in_loop.contains(then_dest.block.index());
                let else_in = in_loop.contains(else_dest.block.index());
                if then_in == else_in {
                    return false;
                }
                let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else {
                    return false;
                };
                let stay_cc = if then_in { cc } else { cc.inverse() };
                let is_iv = |v: Value| {
                    let v = strip(f, v);
                    v == p || step_of(f, v, p) == Some(step)
                };
                let (stay_cc, bound) = if is_iv(x) && !def.contains(f.resolve(y).index()) {
                    (stay_cc, f.resolve(y))
                } else if is_iv(y) && !def.contains(f.resolve(x).index()) {
                    (stay_cc.swap(), f.resolve(x))
                } else {
                    return false;
                };
                if f.value_type(bound) != ty {
                    return false;
                }
                match stay_cc {
                    IntCC::Ne => step & 1 == 1,
                    IntCC::Ult | IntCC::Slt => step == 1,
                    IntCC::Ugt | IntCC::Sgt => step == umax,
                    IntCC::Ule => step == 1 && iconst_of(f, bound).is_some_and(|(_, c)| mask(ty, c) < umax),
                    IntCC::Sle => step == 1 && iconst_of(f, bound).is_some_and(|(_, c)| sign_extend(ty, c) < smax),
                    IntCC::Uge => step == umax && iconst_of(f, bound).is_some_and(|(_, c)| mask(ty, c) > 0),
                    IntCC::Sge => step == umax && iconst_of(f, bound).is_some_and(|(_, c)| sign_extend(ty, c) > smin),
                    IntCC::Eq => false,
                }
            })
        });
        if !progress {
            continue;
        }
        // The loop's markers go with it; a start there may have opened a lifetime used past the loop.
        crate::util::unmark_blocks(f, &l.blocks);
        // Redirect the entry edges to the exit.
        let preds: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        for p in preds {
            let Some(t) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    let bc = f.block_call(eb, &eargs);
                    *edge_mut(f, t, e) = bc;
                }
            }
        }
        return true;
    }
    false
}
