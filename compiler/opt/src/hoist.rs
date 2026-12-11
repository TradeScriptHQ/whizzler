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
        return false;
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
    changed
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
