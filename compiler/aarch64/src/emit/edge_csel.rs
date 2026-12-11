//! Turn the moves of an edge block into conditional selects before the
//! conditional branch to it.
//!
//! [`super::edge_hoist`] moves the moves of an edge block before the
//! branch when what they write is dead on the branch's other side. When it
//! is live there (the phi's register already holds the value of the other
//! side, as in `if c { x = a }`, or the other side reads it), a move still
//! can run on both sides as a `csel` that keeps the old value on the other
//! one. The branch then goes straight to the jump's target:
//!
//! ```text
//!         cmp x0, x1                 cmp x0, x1
//!         b.eq E                     csel x2, x3, x2, eq
//!     S:  ...                =>      b.eq J
//!     E:  mov x2, x3             S:  ...
//!         b J
//! ```
//!
//! When `S` is `J` itself, both sides of the branch go to `J` and the branch
//! goes too. Only registers live on the other side are selected: those
//! dead there are `edge_hoist`'s. A cold edge, or a loop's exit, adds no
//! select to the other (hot) side unless one select replaces the branch.
//! Constants 0, 1 and -1 select from `xzr` (`csel`, `csinc`, `csinv`);
//! other constants and stack addresses are first set in a caller-saved
//! register that is dead on both sides.
//!
//! Soundness (each checked below):
//! - only branches on the flags (`b.cond`): the selects read the flags the
//!   branch reads and set none, so a successor that reuses the compare (or
//!   reads the flags) sees the same flags; `cbz`/`tbz` branches stay;
//! - every reference to the edge block (after forwarding) is a branch on
//!   the flags that converts, so the block goes (a block shared by several
//!   branches only when the code shrinks); it holds only integer register
//!   copies, constants and stack addresses that need no scratch register
//!   (as in `edge_hoist`): no spill, reload, call or trap; vector and
//!   floating-point moves stay (an `fcsel` clears the upper half of the
//!   register on the other side);
//! - no move reads a register another move of the block writes, and each
//!   select is 64-bit, so the other side keeps all of its register;
//! - a temporary register is caller-saved, not x16/x17, and dead into both
//!   sides (post-allocation liveness, where a raw instruction reads every
//!   register); when both edges of a branch convert, it is also none of the
//!   registers either edge reads or selects, nor live into either target
//!   (it is set on both sides, before every select of the branch);
//! - a test block that a jump may copy keeps its edge blocks (the copy would
//!   not carry the selects), and the emitter neither turns the compare into
//!   a `cbz` nor copies a test that has selects.
//!
//! `WHIZZLER_NO_EDGE_CSEL=1` turns it off.

use whizzler_codegen::{Edit, Loc, PReg, Reg};

use super::edge_hoist::{Consts, EdgeMoves, edge_moves, is_candidate_edge_block, live_in, terminator_successors};
use super::{NONE, copyable_test};
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

/// At most this many selects for an edge whose branch stays (they run on
/// the other side too).
const MAX_SELECTS: usize = 2;
/// ...and when both sides then go to the same block (the branch goes).
const MAX_SELECTS_JOIN: usize = 4;

/// Registers a select may set a constant or stack address in first:
/// caller-saved x0-x15 (x9-x15 preferred), never x16/x17.
const TEMPS: u64 = 0xffff;
const TEMPS_PREFERRED: u64 = 0xfe00;

/// `WHIZZLER_NO_EDGE_CSEL=1`: edge blocks whose registers are live on the
/// other side keep their moves. (Unset, empty or `0`: on.)
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_enabled(std::env::var_os("WHIZZLER_NO_EDGE_CSEL").as_deref()))
}

fn env_enabled(v: Option<&std::ffi::OsStr>) -> bool {
    v.is_none_or(|v| v.is_empty() || v == "0")
}

/// What a select takes when its condition holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SelSrc {
    Reg(PReg),
    Zero,
    One,
    /// All ones (a 64-bit -1).
    Ones,
    /// A constant or stack address (its vreg) set in the register first.
    Temp(PReg, u32),
}

/// `dst = cond ? src : dst`, emitted right before the branch at `gap`
/// (after the allocator's edits there), in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Select {
    pub(super) gap: u32,
    pub(super) dst: PReg,
    pub(super) src: SelSrc,
    pub(super) cond: Cond,
}

impl Select {
    /// The instruction (after the temporary register is set).
    pub(super) fn inst(&self) -> MInst {
        let d = Reg::preg(self.dst);
        let (op, cond, rn, rm) = match self.src {
            SelSrc::Reg(s) | SelSrc::Temp(s, _) => (CselOp::Csel, self.cond, Reg::preg(s), d),
            SelSrc::Zero => (CselOp::Csel, self.cond, zero_reg(), d),
            // `!cond ? dst : zr + 1`, `!cond ? dst : ~zr`
            SelSrc::One => (CselOp::Csinc, self.cond.invert(), d, zero_reg()),
            SelSrc::Ones => (CselOp::Csinv, self.cond.invert(), d, zero_reg()),
        };
        MInst::CSel { op, sz: Size::X, cond, rd: d, rn, rm }
    }
}

/// Whether the branch at instruction `i` has selects before it.
pub(super) fn has_selects(selects: &[Select], i: u32) -> bool {
    selects.get(selects.partition_point(|s| s.gap < i)).is_some_and(|s| s.gap == i)
}

/// The selects of one edge's moves, or `None` when one cannot be one.
/// `free`: the registers a constant or stack address may go through.
fn selects_of(lc: &LowerCtx, remat_def: &[u32], m: &EdgeMoves, gap: u32, cond: Cond, mut free: u64) -> Option<smallvec::SmallVec<[Select; 4]>> {
    let mut out = smallvec::SmallVec::new();
    for mv in &m.moves {
        let Loc::Reg(dst) = mv.to else { return None };
        if is_fpr(dst) || !is_allocatable_preg(dst) {
            return None;
        }
        let src = match mv.from {
            Loc::Reg(s) if !is_fpr(s) && is_allocatable_preg(s) => SelSrc::Reg(s),
            Loc::Remat(v) => {
                let d = *remat_def.get(v as usize)?;
                match *lc.insts.get(d as usize)? {
                    MInst::LoadConst { sz, value, .. } if (if sz == Size::W { value & 0xffff_ffff } else { value }) <= 1 => {
                        if value & 1 == 0 { SelSrc::Zero } else { SelSrc::One }
                    }
                    MInst::LoadConst { sz: Size::X, value: u64::MAX, .. } => SelSrc::Ones,
                    MInst::LoadConst { .. } | MInst::StackAddr { .. } => {
                        let pick = if free & TEMPS_PREFERRED != 0 { free & TEMPS_PREFERRED } else { free };
                        if pick == 0 {
                            return None;
                        }
                        let t = pick.trailing_zeros() as u8;
                        free &= !(1 << t);
                        SelSrc::Temp(gpr(t), v)
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        out.push(Select { gap, dst, src, cond });
    }
    Some(out)
}


pub(super) fn convert_with_live(
    lc: &mut LowerCtx,
    forward: &[u32],
    edits: &mut Vec<Edit>,
    remat_def: &[u32],
    arg_only: &[bool],
    slot_off: &[u32],
    dropped: &mut Vec<(u32, u32)>,
    out: &mut Vec<Select>,
    cached_live: Option<&[u64]>,
) -> u32 {
    out.clear();
    let nb = lc.mblocks.len();
    if nb < 2 {
        return 0;
    }
    let n = lc.num_mblock_ids as usize;
    let emitted = |li: usize| forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id;
    let mut index_of = vec![NONE; n];
    for (li, mb) in lc.mblocks.iter().enumerate() {
        index_of[mb.id as usize] = li as u32;
    }
    let mut consts = Consts::new(remat_def, arg_only, slot_off);
    const NO_MOVES: u32 = NONE - 1;
    let mut cands: Vec<(usize, bool, usize)> = Vec::new();
    let mut moves_idx: Vec<u32> = Vec::new();
    let mut moves_pool: Vec<Option<EdgeMoves>> = Vec::new();
    for p in 0..nb {
        let mb = &lc.mblocks[p];
        if !emitted(p) || mb.end <= mb.start {
            continue;
        }
        let MInst::CondBr { kind: CondBrKind::Cond(c), taken, not_taken } = lc.insts[mb.end as usize - 1] else { continue };
        if c == Cond::Al {
            continue;
        }
        for (side, t) in [(true, taken), (false, not_taken)] {
            let e = index_of.get(forward[t as usize] as usize).copied().unwrap_or(NONE);
            if e == NONE || e as usize == p {
                continue;
            }
            let e = e as usize;
            if moves_idx.get(e).copied().unwrap_or(NONE) == NO_MOVES {
                continue;
            }
            let slot = if moves_idx.is_empty() {
                if !is_candidate_edge_block(lc, e) {
                    continue;
                }
                moves_idx.resize(nb, NONE);
                NONE
            } else {
                moves_idx[e]
            };
            let idx = if slot == NONE {
                if !is_candidate_edge_block(lc, e) {
                    moves_idx[e] = NO_MOVES;
                    continue;
                }
                match edge_moves(lc, edits, &mut consts, forward, e) {
                    Some(em) => {
                        let k = moves_pool.len() as u32;
                        moves_pool.push(Some(em));
                        moves_idx[e] = k;
                        k
                    }
                    None => {
                        moves_idx[e] = NO_MOVES;
                        continue;
                    }
                }
            } else {
                slot
            };
            if idx != NO_MOVES {
                cands.push((p, side, e));
            }
        }
    }
    if cands.is_empty() {
        return 0;
    }
    // References to each block from the emitted ones (after forwarding),
    // and the blocks a jump goes to (a test there may be copied into it).
    let mut refs = vec![0u32; n];
    let mut jumped_to = vec![false; n];
    let mut tmp = Vec::new();
    for li in 0..nb {
        let mb = &lc.mblocks[li];
        if !emitted(li) || mb.end <= mb.start {
            continue;
        }
        let last = lc.insts[mb.end as usize - 1];
        if let MInst::Jump { target } = last {
            jumped_to[forward[target as usize] as usize] = true;
        }
        if terminator_successors(&last, &lc.jt_targets, &mut tmp).is_some() {
            for &t in &tmp {
                refs[forward[t as usize] as usize] += 1;
            }
        }
    }
    let live_owned;
    let live: &[u64] = match cached_live {
        Some(l) => l,
        None => {
            live_owned = live_in(lc, edits, &index_of);
            &live_owned
        }
    };
    for m in moves_pool.iter_mut() {
        if let Some(em) = m {
            let t = index_of.get(forward[em.target as usize] as usize).copied().unwrap_or(NONE);
            let live_t = if t == NONE { !0 } else { live[t as usize] };
            *m = std::mem::replace(em, EdgeMoves::empty()).finish(live_t);
        }
    }
    let mut owner = vec![NONE; nb];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(b) = lc.order.get(mb.id as usize) {
            at = b.index() as u32;
        }
        owner[li] = at;
    }
    let loop_of = |li: usize| lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE);
    let inside = |li: usize, l: u32| {
        let mut k = loop_of(li);
        while k != NONE && k != l {
            k = lc.loop_parent[k as usize];
        }
        k == l
    };
    let cold = |li: usize| lc.cold_ids.get(lc.mblocks[li].id as usize).copied().unwrap_or(false);
    // Per branching block, what its edges that may convert read, write and
    // pass to their targets: when both convert, each temporary register is
    // set unconditionally before the branch, so it must clobber neither
    // edge's sources, selected registers nor what either target reads.
    let mut reserved = vec![0u64; nb];
    for &(p, _, e) in &cands {
        let Some(m) = moves_pool[moves_idx[e] as usize].as_ref() else { continue };
        let t = index_of.get(forward[m.target as usize] as usize).copied().unwrap_or(NONE);
        reserved[p] |= m.writes | m.reads | if t == NONE { !0 } else { live[t as usize] };
    }
    // (edge block, branching block, side, its selects)
    // Qualifying sites: (edge block, branching block, side, its selects,
    // whether the branch then goes).
    let mut sites: Vec<(usize, usize, bool, smallvec::SmallVec<[Select; 4]>, bool)> = Vec::new();
    for &(p, side, e) in &cands {
        let Some(m) = moves_pool[moves_idx[e] as usize].as_ref() else { continue };
        let mb = &lc.mblocks[p];
        let last = mb.end - 1;
        let MInst::CondBr { kind: CondBrKind::Cond(c), taken, not_taken } = lc.insts[last as usize] else { continue };
        let eid = lc.mblocks[e].id;
        let other = if side { not_taken } else { taken };
        let s = forward[other as usize];
        let j = forward[m.target as usize];
        let (Some(&si), Some(&ji)) = (index_of.get(s as usize), index_of.get(j as usize)) else { continue };
        if si == NONE || ji == NONE || s == eid || j == mb.id || j == eid {
            continue;
        }
        let (si, ji) = (si as usize, ji as usize);
        // A test that a jump may copy keeps its edge blocks.
        if jumped_to[mb.id as usize] && copyable_test(lc, forward, edits, &index_of, mb.id, &[]).is_some() {
            continue;
        }
        // Registers dead on the other side are `edge_hoist`'s (it left
        // them for a reason that holds here too).
        if m.writes & live[si] == 0 || m.reads & m.writes != 0 {
            continue;
        }
        // The other side already goes where the edge goes: the branch goes.
        let join = s == j;
        if m.moves.len() > if join { MAX_SELECTS_JOIN } else { MAX_SELECTS } {
            continue;
        }
        let free = TEMPS & !(live[si] | live[ji] | reserved[p]);
        let cond = if side { c } else { c.invert() };
        let Some(sels) = selects_of(lc, remat_def, m, last, cond, free) else { continue };
        // The selects run on the other side too: not on a hot path for a
        // cold edge, nor on a loop's back edge for its exit; unless one
        // select takes the place of the branch.
        let l = loop_of(p);
        let swap = join && sels.len() == 1 && !matches!(sels[0].src, SelSrc::Temp(..));
        if !swap && ((cold(e) && !cold(p)) || (l != NONE && inside(si, l) && !inside(ji, l))) {
            continue;
        }
        sites.push((e, p, side, sels, join));
    }
    // Per edge block: every branch to it converts, and the code shrinks
    // (or, for one branch, stays the size and loses a taken branch).
    // Instructions: the block's moves and `b`, and the branches that go,
    // against the selects (and what their temporary registers take).
    sites.sort_by_key(|x| (x.0, x.1));
    let mut done: Vec<(usize, usize, bool)> = Vec::new();
    let mut i = 0;
    while i < sites.len() {
        let e = sites[i].0;
        let mut k = i;
        while k < sites.len() && sites[k].0 == e {
            k += 1;
        }
        let n = (k - i) as i64;
        let nm = moves_pool[moves_idx[e] as usize].as_ref().unwrap().moves.len() as i64;
        let cost: i64 = sites[i..k].iter().map(|x| x.3.iter().map(|s| 1 + i64::from(matches!(s.src, SelSrc::Temp(..)))).sum::<i64>()).sum();
        let joins = sites[i..k].iter().filter(|x| x.4).count() as i64;
        let gain = nm + 1 + joins - cost;
        if refs[lc.mblocks[e].id as usize] as i64 == n && (gain > 0 || (gain == 0 && n == 1)) {
            for x in &mut sites[i..k] {
                done.push((x.0, x.1, x.2));
                out.extend(x.3.drain(..));
            }
        }
        i = k;
    }
    if done.is_empty() {
        return 0;
    }
    // Selects in gap order (one branch per gap; per branch, in the order
    // the edges were taken).
    out.sort_by_key(|s| s.gap);
    // Branches go to the jump's target; the edge blocks go, with their
    // edits.
    let mut gone: Vec<(u32, u32)> = Vec::with_capacity(done.len());
    let mut dropped_e = vec![false; nb];
    for &(e, p, side) in &done {
        let target = moves_pool[moves_idx[e] as usize].as_ref().unwrap().target;
        let last = lc.mblocks[p].end as usize - 1;
        if let MInst::CondBr { taken, not_taken, .. } = &mut lc.insts[last] {
            *(if side { taken } else { not_taken }) = target;
        }
        if !std::mem::replace(&mut dropped_e[e], true) {
            dropped.push((lc.mblocks[e].id, target));
            gone.push((lc.mblocks[e].start, lc.mblocks[e].end));
        }
    }
    gone.sort_unstable();
    edits.retain(|ed| {
        let k = gone.partition_point(|g| g.1 <= ed.gap);
        !(k < gone.len() && gone[k].0 <= ed.gap)
    });
    done.len() as u32
}
