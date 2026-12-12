//! Hoists computations shared by every arm of a branch.
//!
//! ```text
//! d: brif c, y, x              d: s = fadd a, b
//! y: s1 = fadd a, b; ...  =>      brif c, y, x
//!    brif c2, body, x          y: ...; brif c2, body, x
//! x: s2 = fadd a, b; ...       x: ... (uses s)
//! ```
//! `y` is entered only from `d`, and `d` is the immediate dominator of `x`
//! (which may also be reached through `y`): every path leaving `d` computes
//! the value, so computing it in `d` costs nothing and makes the copy in
//! `x` redundant. This is the shape of a rotated `while i < n && f(a, b)`
//! loop whose exit recomputes `f`'s operand: the exit reuses the value of
//! the last test instead.
//!
//! When every arm has just the branch as predecessor, its common prefix
//! can also contain constants, addresses and nonvolatile, nontrapping
//! loads. Matching a prefix preserves the order of the loads and keeps
//! them ahead of any effects in the arms. Compares stay by their users
//! for instruction selection.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

/// Instructions checked for arithmetic in each `brif` arm.
const WINDOW: usize = 12;
/// Keep load and address chains short and avoid matching large jump tables.
const MAX_PREFIX: usize = 4;
const MAX_EDGES: usize = 16;

fn arithmetic(d: &InstData) -> bool {
    match d {
        InstData::Binary { op, .. } => !op.can_trap(),
        InstData::Unary { .. } => true,
        _ => false,
    }
}

fn prefix_candidate(d: &InstData) -> bool {
    arithmetic(d)
        || matches!(d, InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::StackAddr { .. } | InstData::SymbolAddr { .. })
        || matches!(d, InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE))
}

fn same_computation(a: InstData, b: InstData) -> bool {
    a == b || matches!((a, b),
        (InstData::Binary { op, args: [x, y] }, InstData::Binary { op: other, args: [u, v] })
        if op == other && op.is_commutative() && !op.is_float() && x == v && y == u)
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let entry = f.entry_block();
    let mut todo = Vec::new();
    'blocks: for &d in &f.layout {
        let Some(t) = f.terminator(d) else { continue };
        let brif = matches!(f.inst(t), InstData::Brif { .. });
        if !brif && !matches!(f.inst(t), InstData::Switch { .. }) {
            continue;
        }
        let n = num_edges(f, t);
        if n > MAX_EDGES {
            continue;
        }
        let mut arms = SmallVec::<[Block; 4]>::new();
        for e in 0..n {
            let b = edge(f, t, e).block;
            if b == d || Some(b) == entry {
                continue 'blocks;
            }
            if !arms.contains(&b) {
                arms.push(b);
            }
        }
        if arms.len() < 2 {
            continue;
        }
        let prefix = arms.iter().all(|&b| f.block_insts(b).first().is_some_and(|&i| prefix_candidate(f.inst(i))));
        let loose = brif && arms.iter().all(|&b| f.block_insts(b).iter().take(WINDOW).any(|&i| arithmetic(f.inst(i))));
        if prefix || loose {
            todo.push((d, arms, prefix, loose));
        }
    }
    if todo.is_empty() {
        return hoist_invariant_exit(f);
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dom_tree());
    let mut changed = false;
    for (d, arms, prefix, loose) in todo {
        if !dt.is_reachable(d) {
            continue;
        }
        if prefix && arms.iter().all(|&b| cfg.preds(b) == [d]) {
            changed |= hoist_prefix(f, d, &arms);
        }
        if !loose {
            continue;
        }
        let (s1, s2) = (arms[0], arms[1]);
        for (y, x) in [(s1, s2), (s2, s1)] {
            if cfg.preds(y) != [d] || dt.idom(x) != Some(d) {
                continue;
            }
            let mut k = 0;
            while k < f.blocks[x.index()].insts.len().min(WINDOW) {
                let xi = f.blocks[x.index()].insts[k];
                k += 1;
                if !arithmetic(f.inst(xi)) {
                    continue;
                }
                resolve_args(f, xi);
                // Operands come from above `x`.
                let mut local = false;
                f.for_each_arg(xi, |v| {
                    local |= match f.values[v.index()].def {
                        ValueDef::Param(pb, _) => pb == x,
                        ValueDef::Result(di, _) => f.block_insts(x).contains(&di),
                        _ => true,
                    }
                });
                if local {
                    continue;
                }
                let data = *f.inst(xi);
                let mut found = None;
                for j in 0..f.blocks[y.index()].insts.len().min(WINDOW) {
                    let yi = f.blocks[y.index()].insts[j];
                    if arithmetic(f.inst(yi)) {
                        resolve_args(f, yi);
                        if same_computation(*f.inst(yi), data) {
                            found = Some((j, yi));
                            break;
                        }
                    }
                }
                let Some((j, yi)) = found else { continue };
                f.blocks[y.index()].insts.remove(j);
                let at = f.blocks[d.index()].insts.len() - 1;
                f.blocks[d.index()].insts.insert(at, yi);
                let (old, new) = (f.first_result(xi), f.first_result(yi));
                f.replace_uses(old, new);
                k -= 1;
                f.blocks[x.index()].insts.remove(k);
                changed = true;
            }
        }
    }
    if changed {
        resolve_aliases(f);
    }
    drop(ana);
    hoist_invariant_exit(f) || changed
}

fn hoist_prefix(f: &mut Function, d: Block, arms: &[Block]) -> bool {
    let (first, others) = (arms[0], &arms[1..]);
    let mut len = 0;
    for k in 0..MAX_PREFIX {
        let Some(&keep) = f.block_insts(first).get(k) else { break };
        if !prefix_candidate(f.inst(keep)) {
            break;
        }
        resolve_args(f, keep);
        let data = *f.inst(keep);
        let value = f.first_result(keep);
        // An identical operand in distinct single-predecessor arms is
        // available in `d` or defined by an earlier shared instruction.
        let matches = others.iter().all(|&b| {
            let Some(&i) = f.block_insts(b).get(k) else { return false };
            resolve_args(f, i);
            same_computation(*f.inst(i), data) && f.value_type(f.first_result(i)) == f.value_type(value)
        });
        if !matches {
            break;
        }
        for &b in others {
            f.replace_uses(f.first_result(f.block_insts(b)[k]), value);
        }
        len += 1;
    }
    if len == 0 {
        return false;
    }
    let prefix: SmallVec<[Inst; MAX_PREFIX]> = f.blocks[first.index()].insts.drain(..len).collect();
    let at = f.block_insts(d).len() - 1;
    f.blocks[d.index()].insts.splice(at..at, prefix);
    for &b in others {
        f.blocks[b.index()].insts.drain(..len);
    }
    true
}

/// Hoists one loop-invariant exit branch from a pure, non-trapping header
/// exit chain into the loop's single jump preheader.
fn hoist_invariant_exit(f: &mut Function) -> bool {
    if !may_have_loops(f) { return false; }
    const MAX_CHAIN: usize = 8;
    let Some(entry) = f.entry_block() else { return false };
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dom_tree(), ana.loop_info());
    if li.loops.is_empty() {
        return false;
    }
    let iblock = inst_blocks(f);
    let mut in_loop = BitSet::new(f.blocks.len());

    for l in li.loops.iter().rev() {
        let h = l.header;
        if h == entry {
            continue;
        }
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let mut outside = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index()));
        let (Some(ph), None) = (outside.next(), outside.next()) else { continue };
        if !dt.is_reachable(ph) || !dt.dominates(ph, h) {
            continue;
        }
        let Some(pterm) = f.terminator(ph) else { continue };
        let InstData::Jump { dest: entry_call } = *f.inst(pterm) else { continue };
        if entry_call.block != h {
            continue;
        }
        let same_call = |a: BlockCall, b: BlockCall| -> bool {
            if a.block != b.block {
                return false;
            }
            let la = f.list(a.args);
            let lb = f.list(b.args);
            la.len() == lb.len() && la.iter().zip(lb).all(|(&x, &y)| f.resolve(x) == f.resolve(y))
        };
        let dom_ph = |v: Value| -> bool {
            match f.value_def(v) {
                ValueDef::Param(b, _) => dt.dominates(b, ph),
                ValueDef::Result(ci, _) => {
                    let db = iblock.get(ci.index()).copied().unwrap_or(Block::INVALID);
                    db.is_valid() && dt.dominates(db, ph)
                }
                ValueDef::Alias(_) => unreachable!(),
            }
        };

        let mut expected_exit: Option<BlockCall> = None;
        let mut found: Option<(Block, Value, BlockCall, BlockCall, bool)> = None;
        let mut cur = h;
        for _ in 0..MAX_CHAIN {
            let Some((&term, body)) = f.block_insts(cur).split_last() else { break };
            if !body.iter().all(|&i| f.inst(i).is_pure() || matches!(f.inst(i),
                InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE))) {
                break;
            }
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { break };
            let (tin, ein) = (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index()));
            if tin == ein {
                break;
            }
            let (stay, exit, exit_on_true) = if tin { (then_dest, else_dest, false) } else { (else_dest, then_dest, true) };
            match expected_exit {
                Some(prev) if !same_call(prev, exit) => break,
                None => expected_exit = Some(exit),
                _ => {}
            }
            let cond = f.resolve(cond);
            if const_of(f, cond).is_none() && dom_ph(cond) {
                found = Some((cur, cond, stay, exit, exit_on_true));
                break;
            }
            let next = stay.block;
            if next == h
                || !f.list(stay.args).is_empty()
                || !f.block_params(next).is_empty()
                || cfg.preds(next) != [cur]
            {
                break;
            }
            cur = next;
        }
        let Some((exit_b, cond, stay_call, exit_call, exit_on_true)) = found else { continue };
        if !f.list(exit_call.args).iter().all(|&a| dom_ph(f.resolve(a))) {
            continue;
        }

        // The header already has a direct edge to this exit. Bypassing it
        // can only break dominance for values defined in the header itself.
        // Move literal constants to the preheader and reject other live-outs.
        let mut literals = SmallVec::<[Inst; 4]>::new();
        let mut seen = BitSet::new(f.blocks.len());
        let mut pending = vec![exit_call.block];
        let mut safe = true;
        while let Some(b) = pending.pop() {
            if b == h || seen.contains(b.index()) { continue; }
            seen.insert(b.index());
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| match f.value_def(f.resolve(v)) {
                    ValueDef::Param(block, _) if block == h => safe = false,
                    ValueDef::Result(def, _) if iblock[def.index()] == h => {
                        if !matches!(f.inst(def), InstData::Iconst { .. }) {
                            safe = false;
                        } else if !literals.contains(&def) {
                            literals.push(def);
                        }
                    }
                    _ => {}
                });
                if !safe { break; }
            }
            if !safe { break; }
            pending.extend(f.successors(b));
        }
        if !safe { continue; }
        if !literals.is_empty() {
            f.blocks[h.index()].insts.retain(|i| !literals.contains(i));
            let insts = &mut f.blocks[ph.index()].insts;
            let term = insts.pop().unwrap();
            insts.extend(literals);
            insts.push(term);
        }
        let (then_dest, else_dest) = if exit_on_true { (exit_call, entry_call) } else { (entry_call, exit_call) };
        let branch = f.terminator(exit_b).unwrap();
        *f.inst_mut(pterm) = InstData::Brif { cond, then_dest, else_dest };
        *f.inst_mut(branch) = InstData::Jump { dest: stay_call };
        pipe_fast_mark_cfg_dirty();
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use whizzler_ir::builder::{FunctionBuilder, SsaState};

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Case { Literal, Store, DifferentArgs, LiveCounter, Volatile }

    #[test]
    fn invariant_exit_preserves_effects_and_live_values() {
        use Case::*;
        for case in [Literal, Store, DifferentArgs, LiveCounter, Volatile] {
            let sig = Signature::new(&[Type::I64, Type::I64, Type::I8], &[Type::I64]);
            let mut f = Function::new("invariant_exit", sig);
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let header = b.create_block();
            let guard = b.create_block();
            let exit = b.create_block();
            let ptr = b.append_block_param(entry, Type::I64);
            let n = b.append_block_param(entry, Type::I64);
            let stop = b.append_block_param(entry, Type::I8);
            let i = b.append_block_param(header, Type::I64);
            let out = b.append_block_param(exit, Type::I64);
            b.switch_to_block(entry);
            b.jump(header, &[n]);
            b.switch_to_block(header);
            let one = b.iconst(Type::I64, 1);
            let next = b.iadd(i, one);
            b.brif(i, guard, &[], exit, &[n]);
            b.switch_to_block(guard);
            if case == Store { b.store(MemFlags::trusted(), i, ptr, 0); }
            if case == Volatile { b.load(Type::I64, MemFlags::VOLATILE, ptr, 0); }
            let arg = if case == DifferentArgs { ptr } else { n };
            b.brif(stop, exit, &[arg], header, &[next]);
            b.switch_to_block(exit);
            let result = b.iadd(out, if case == LiveCounter { i } else { one });
            b.ret(&[result]);
            b.finalize();
            assert_eq!(hoist_invariant_exit(&mut f), case == Literal, "{case:?}");
            whizzler_ir::verify::verify_function(&f, None).unwrap();
        }
    }
}
