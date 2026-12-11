//! Sinks a computation into the only branch target that uses it.
//!
//! ```text
//! loop: rest_len = isub n, i              loop: b = load.i8 p+i
//!       b = load.i8 p+i                         brif b, esc, loop
//!       brif b, esc, loop            =>   esc:  rest_len = isub n, i
//! esc:  ... rest_len ...                        ... rest_len ...
//! ```
//! `bytes.split_at(i)` / `split_first()` in a scanning loop compute the
//! remainder of the slice on every iteration, for the exit that handles a
//! special byte. A pure instruction all of whose uses are dominated by one
//! successor of its block, a successor that has no other predecessor, is
//! computed there instead: the other paths out of the block no longer pay
//! for it (nor keep its result in a register or a stack slot).
//!
//! A cycle through the target must pass through its sole predecessor too,
//! so sinking cannot move the computation into a deeper loop. Nonvolatile
//! `readonly notrap` loads can also sink through an ordinary branch when
//! the rest of the source block has no memory or control effects.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

fn sinkable(d: &InstData, loads_ok: bool) -> bool {
    if let InstData::Load { flags, .. } = *d {
        return loads_ok && flags.contains(MemFlags::READONLY);
    }
    // Constants and addresses are placed by `fsched` and the backend.
    d.is_pure()
        && !matches!(
            d,
            InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
        )
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    let target_of = |b: Block, t: Block| t != b && cfg.preds(t).len() == 1;
    let has_target = |b: Block| {
        let s = cfg.succs(b);
        s.len() >= 2 && s.iter().any(|&t| target_of(b, t))
    };
    if !f.layout.iter().any(|&b| has_target(b)) {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let dt = ana.dom_tree();
    let mut inst_block = vec![Block::INVALID; f.insts.len()];
    let mut users: Vec<SmallVec<[Inst; 2]>> = vec![SmallVec::new(); f.values.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            inst_block[i.index()] = b;
            f.for_each_arg(i, |v| users[f.resolve(v).index()].push(i));
        }
    }
    let mut changed = false;
    let mut moved: Vec<(Inst, Block)> = Vec::new();
    // Reverse post-order: a computation keeps sinking through a chain of
    // branches. Within a block, users sink before their operands.
    for bi in 0..dt.rpo.len() {
        let b = dt.rpo[bi];
        if !has_target(b) {
            continue;
        }
        let targets: SmallVec<[Block; 2]> = cfg.succs(b).iter().copied().filter(|&t| target_of(b, t)).collect();
        moved.clear();
        let n = f.block_insts(b).len();
        // A call (including the call of an invoke), store, atomic access,
        // fence or volatile load can change what a later read observes.
        let mut loads_ok = f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. }));
        for k in (0..n.saturating_sub(1)).rev() {
            let i = f.block_insts(b)[k];
            let d = f.inst(i);
            loads_ok &= d.is_pure()
                || matches!(d, InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE));
            if !sinkable(d, loads_ok) {
                continue;
            }
            let mut target: Option<Block> = None;
            let mut ok = true;
            'uses: for r in f.inst_results(i) {
                for &u in &users[r.index()] {
                    let ub = inst_block[u.index()];
                    if ub == b || !ub.is_valid() || !dt.is_reachable(ub) {
                        ok = false;
                        break 'uses;
                    }
                    match target {
                        Some(t) if dt.dominates(t, ub) => {}
                        Some(_) => {
                            ok = false;
                            break 'uses;
                        }
                        None => match targets.iter().find(|&&t| dt.dominates(t, ub)) {
                            Some(&t) => target = Some(t),
                            None => {
                                ok = false;
                                break 'uses;
                            }
                        },
                    }
                }
            }
            // An unused instruction is left to dce.
            let Some(t) = target.filter(|_| ok) else { continue };
            inst_block[i.index()] = t;
            moved.push((i, t));
        }
        if moved.is_empty() {
            continue;
        }
        changed = true;
        f.blocks[b.index()].insts.retain(|i| inst_block[i.index()] == b);
        for &t in &targets {
            // `moved` is in reverse block order.
            let new: SmallVec<[Inst; 8]> = moved.iter().rev().filter(|m| m.1 == t).map(|m| m.0).collect();
            if !new.is_empty() {
                // Capture the exception register before any sunk code.
                let at = usize::from(f.block_insts(t).first().is_some_and(|&i| matches!(f.inst(i), InstData::LandingPad)));
                f.blocks[t.index()].insts.splice(at..at, new);
            }
        }
    }
    changed
}
