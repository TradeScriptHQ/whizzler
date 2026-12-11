//! Loop rotation for loops that carry a value through memory.
//!
//! ```text
//! p: jump h(p0)                        p: jump h(p0)
//! h(p): c = icmp eq p, end             h(p): c = icmp eq p, end
//!       brif c, x, s                         brif c, x, e
//! s: n = load v+16                     e: jump s(p)
//!    ...                        =>     s(p'): n = load v+16
//!    store n + 1, v+16                    ...
//!    jump h(p + 1)                        store n + 1, v+16
//!                                         c' = icmp eq p' + 1, end
//!                                         brif c', x, s(p' + 1)
//! ```
//! `for b in bytes { vec.push(*b) }` loads `vec.len` at the start of every
//! turn, right behind the store of the turn before. [`crate::cse`] keeps
//! such a location in a block param of the loop header when the header
//! itself loads it (`header_loads`), but the header of a `while` loop is
//! only the test: the load is in the block after it, which the entry
//! reaches too, and a load before the loop would be one the program never
//! asked for when the loop does not run.
//!
//! So the test goes to the end of the latch, applied to the values of the
//! next turn, and the old header stays as the test on entry. The first block
//! of the body is then the header, entered from a new block that only jumps
//! (where `cse` puts the load) and from the latch (which knows the value it
//! stored). The values of the old header that the body or the blocks past
//! the exit use become block params there: they are the header's on entry
//! and the copy's afterwards.
//!
//! Only loops that gain from it are rotated: the body starts by loading a
//! location, through an address made outside the loop, that the latch stores
//! last. Requirements: one latch ending in a plain jump, a header of a few
//! pure instructions and a `brif` with one side in the loop, whose only
//! predecessor is the header; the header's values are used only in the loop
//! and, if the exit has no other predecessor, past the exit.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{Base, decompose};
use crate::util::*;

/// Instructions in the test.
const MAX_TEST_INSTS: usize = 8;
/// Header values that become block params.
const MAX_VALUES: usize = 12;
const MAX_ROUNDS: usize = 4;

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    let mut skip: Vec<Block> = Vec::new();
    for _ in 0..MAX_ROUNDS {
        if !rotate_one(f, &mut skip) {
            break;
        }
        changed = true;
    }
    changed
}

/// True if `s` loads, before anything that is not pure, a location that
/// `latch` stores last, through an address made in neither `h` nor `s`.
fn carries_load(f: &Function, h: Block, s: Block, latch: Block) -> bool {
    let made_in = |v: Value, b: Block| match f.value_def(v) {
        ValueDef::Param(pb, _) => pb == b,
        ValueDef::Result(i, _) => f.block_insts(b).contains(&i),
        _ => false,
    };
    for &i in f.block_insts(s) {
        match *f.inst(i) {
            InstData::Load { ty, flags, addr, offset } => {
                let (base, off) = decompose(f, addr, offset as i64);
                let Base::Val(v) = base else { continue };
                if flags.contains(MemFlags::VOLATILE) || made_in(v, h) || made_in(v, s) {
                    continue;
                }
                for &j in f.block_insts(latch).iter().rev() {
                    match *f.inst(j) {
                        InstData::Store { flags: sf, value, addr: sa, offset: so } => {
                            if decompose(f, sa, so as i64) == (base, off) {
                                if !sf.contains(MemFlags::VOLATILE) && f.value_type(value) == ty {
                                    return true;
                                }
                                break;
                            }
                        }
                        InstData::Load { .. } => {}
                        ref d if d.is_pure() || d.is_terminator() => {}
                        _ => break,
                    }
                }
            }
            ref d if d.is_pure() => {}
            _ => break,
        }
    }
    false
}

/// Replaces the uses of `from[k]` in `blocks` by `to[k]`.
fn rewrite(f: &mut Function, blocks: &[Block], from: &[Value], to: &[Value]) {
    for &y in blocks {
        for k in 0..f.blocks[y.index()].insts.len() {
            let i = f.blocks[y.index()].insts[k];
            let mut hit = false;
            f.for_each_arg(i, |v| hit |= from.contains(&f.resolve(v)));
            if hit {
                if f.inst(i).is_terminator() || f.inst(i).is_call() {
                    crate::thread::clone_lists(f, i);
                }
                resolve_args(f, i);
                f.map_args(i, |v| from.iter().position(|&o| o == v).map_or(v, |p| to[p]));
            }
        }
    }
}

fn rotate_one(f: &mut Function, skip: &mut Vec<Block>) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dom_tree(), ana.loop_info());
    for l in &li.loops {
        let h = l.header;
        if h == entry || skip.contains(&h) {
            continue;
        }
        skip.push(h);
        // One latch ending in a jump.
        if cfg.preds(h).iter().any(|&p| !dt.is_reachable(p)) {
            continue;
        }
        let mut latches = cfg.preds(h).iter().copied().filter(|&p| dt.dominates(h, p));
        let (Some(latch), None) = (latches.next(), latches.next()) else { continue };
        if latch == h {
            continue;
        }
        let Some(lterm) = f.terminator(latch) else { continue };
        if !matches!(*f.inst(lterm), InstData::Jump { .. }) {
            continue;
        }
        // The header is a test with one side in the loop.
        let hinsts: SmallVec<[Inst; 8]> = SmallVec::from_slice(f.block_insts(h));
        let Some((&hterm, test)) = hinsts.split_last() else { continue };
        if test.len() > MAX_TEST_INSTS || !test.iter().all(|&i| f.inst(i).is_pure() && f.num_results(i) == 1) {
            continue;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(hterm) else { continue };
        let in_loop = |b: Block| l.blocks.contains(&b);
        let then_stays = in_loop(then_dest.block);
        if then_stays == in_loop(else_dest.block) {
            continue;
        }
        let (stay, exit) = if then_stays { (then_dest, else_dest) } else { (else_dest, then_dest) };
        let (s, x) = (stay.block, exit.block);
        if s == h || x == h || s == x || cfg.preds(s) != [h] || !dt.dominates(s, latch) {
            continue;
        }
        if !carries_load(f, h, s, latch) {
            continue;
        }
        // The header's values used in the loop and past the exit.
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        let mut hvals: SmallVec<[Value; 16]> = params.iter().copied().collect();
        hvals.extend(test.iter().map(|&i| f.first_result(i)));
        let x_single = cfg.preds(x) == [h];
        let (mut sv, mut xv): (SmallVec<[Value; 8]>, SmallVec<[Value; 8]>) = Default::default();
        let (mut sblocks, mut xblocks): (Vec<Block>, Vec<Block>) = Default::default();
        let mut bad = false;
        for &y in &f.layout {
            if y == h || !dt.is_reachable(y) {
                continue;
            }
            let mut used: SmallVec<[Value; 8]> = SmallVec::new();
            for &i in f.block_insts(y) {
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if hvals.contains(&v) && !used.contains(&v) {
                        used.push(v);
                    }
                });
            }
            if used.is_empty() {
                continue;
            }
            let (list, blocks) = if dt.dominates(s, y) {
                (&mut sv, &mut sblocks)
            } else if x_single && dt.dominates(x, y) {
                (&mut xv, &mut xblocks)
            } else {
                bad = true;
                break;
            };
            for v in used {
                if !list.contains(&v) {
                    list.push(v);
                }
            }
            blocks.push(y);
        }
        if bad || sv.len() + xv.len() > MAX_VALUES {
            continue;
        }

        // They are block params of the body and of the exit.
        let add_params = |f: &mut Function, b: Block, vals: &[Value]| -> SmallVec<[Value; 8]> {
            vals.iter()
                .map(|&v| {
                    let ty = f.value_type(v);
                    f.append_block_param(b, ty)
                })
                .collect()
        };
        let sp = add_params(f, s, &sv);
        let xp = add_params(f, x, &xv);
        rewrite(f, &sblocks, &sv, &sp);
        rewrite(f, &xblocks, &xv, &xp);

        // The test at the end of the latch, on the values of the next turn.
        let InstData::Jump { dest: latch_call } = *f.inst(lterm) else { unreachable!() };
        let latch_args: SmallVec<[Value; 8]> = f.list(latch_call.args).iter().map(|&v| f.resolve(v)).collect();
        let mut sub: SmallVec<[(Value, Value); 16]> = params.iter().copied().zip(latch_args.iter().copied()).collect();
        let lookup = |sub: &[(Value, Value)], v: Value| sub.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n);
        f.blocks[latch.index()].insts.pop();
        for &i in test {
            let data = *f.inst(i);
            let r = f.first_result(i);
            let (ni, nv) = make_single_result_inst(f, data, f.value_type(r));
            resolve_args(f, ni);
            f.map_args(ni, |a| lookup(&sub, a));
            f.blocks[latch.index()].insts.push(ni);
            sub.push((r, nv));
        }
        let stay_args: SmallVec<[Value; 8]> = f.list(stay.args).iter().map(|&v| f.resolve(v)).collect();
        let exit_args: SmallVec<[Value; 8]> = f.list(exit.args).iter().map(|&v| f.resolve(v)).collect();
        let next = |args: &[Value], more: &[Value]| -> SmallVec<[Value; 8]> {
            args.iter().chain(more).map(|&v| lookup(&sub, v)).collect()
        };
        let (a, b) = (next(&stay_args, &sv), next(&exit_args, &xv));
        let (stay_call, exit_call) = (f.block_call(s, &a), f.block_call(x, &b));
        let (then_dest, else_dest) = if then_stays { (stay_call, exit_call) } else { (exit_call, stay_call) };
        let br = f.make_inst(InstData::Brif { cond: lookup(&sub, f.resolve(cond)), then_dest, else_dest }, &[]);
        f.blocks[latch.index()].insts.push(br);

        // The header is the test on entry: it enters the loop through a
        // block of its own.
        let e = f.create_block();
        let pos = f.layout.iter().position(|&y| y == h).unwrap();
        f.layout.insert(pos + 1, e);
        f.blocks[e.index()].cold = f.blocks[s.index()].cold;
        let a: SmallVec<[Value; 8]> = stay_args.iter().chain(&sv).copied().collect();
        let dest = f.block_call(s, &a);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.blocks[e.index()].insts.push(j);
        let stay_call = BlockCall { block: e, args: ValueList::default() };
        let b: SmallVec<[Value; 8]> = exit_args.iter().chain(&xv).copied().collect();
        let exit_call = f.block_call(x, &b);
        let (then_dest, else_dest) = if then_stays { (stay_call, exit_call) } else { (exit_call, stay_call) };
        *f.inst_mut(hterm) = InstData::Brif { cond, then_dest, else_dest };
        return true;
    }
    false
}
