//! Cross-jumping after register allocation: blocks that end with the same
//! instructions before a jump to the same block (or before a return, or a
//! trap) share one copy of them.
//!
//! ```text
//!     A:  ...                        A:  ...
//!         mov rax, rbx               S:  mov rax, rbx
//!         add rsi, 8                     add rsi, 8
//!         jmp T                          jmp T
//!     B:  ...                =>      B:  ...
//!         mov rax, rbx                   jmp S
//!         add rsi, 8
//!         jmp T
//! ```
//!
//! The optimizer merges the tails it can see; what is left is the same
//! only once registers are assigned: the allocator's moves, reloads and
//! rematerialized constants, and instructions on different values that got
//! the same registers.
//!
//! `A` is split in place: its tail becomes a block of its own (`S`) emitted
//! right after what is left of `A`, which falls into it (it has no jump at
//! its end, so `compute_forwarding` never skips `S`). `B` keeps its
//! instructions up to the tail, then jumps to `S`; a `B` that was only the
//! tail is a lone jump, which the forwarding skips.
//!
//! Soundness (each checked below):
//! - the tails are the same instructions with the same physical registers,
//!   the same allocator edits in the same gaps (rematerializations: of the
//!   same constant), and the same end: a jump to the same block after
//!   forwarding, the same return, the same trap. A call is the same call
//!   when its register interface and unwinding are (its `CallInfo`); what
//!   names a table or another block ends a block and is not merged (the
//!   last `jmp` aside);
//! - an instruction means the same thing wherever it is emitted in the
//!   function: operands are registers, immediates, frame slots and symbols,
//!   never a position, and the emitter looks from one instruction at the
//!   next inside a block only;
//! - the flags are dead where a tail starts, so the emitter's per-block
//!   flag liveness (which picks `xor r, r` over `mov r, 0`, and `add` over
//!   `lea`) holds on both sides of the split: no block ends with live
//!   flags, as before;
//! - a constant whose defining instruction the jump to `S` replaces is
//!   rematerialized from `S`'s copy of that instruction.
//!
//! Cost: `B` jumped already, and now jumps to `S`. When `A` fell into the
//! target, `S` does too, and no path runs a jump more. Else `B`'s path
//! runs `S`'s jump as well: taken for a cold `B`, and for a tail of
//! [`MIN_HOT`] instructions and moves or more. A hot block never jumps
//! into a cold one.
//!
//! `WHIZZLER_X86_NO_TAIL_MERGE=1` turns it off.

use whizzler_codegen::{Edit, Loc};

use super::NONE;
use crate::inst::*;
use crate::lower::{LowerCtx, MBlock};

/// `WHIZZLER_X86_NO_TAIL_MERGE=1`: every block keeps its own tail.
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("WHIZZLER_X86_NO_TAIL_MERGE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// At most this many instructions of a tail are compared.
const MAX_TAIL: u32 = 32;
/// The "targets" of the blocks that return, and of those that trap.
const RETURNS: u32 = NONE - 1;
const TRAPS: u32 = NONE - 2;

/// At most this many kept tails of one target are tried for a block.
const MAX_HOSTS: usize = 12;
/// A tail of a hot block that costs its path a jump is this many
/// instructions and moves at least (LLVM's `-tail-merge-size`).
const MIN_HOT: usize = 3;

/// The same instruction, wherever it is emitted. Calls: the same target
/// with the same register interface and unwinding.
fn same_inst(a: &MInst, b: &MInst, infos: &[CallInfo]) -> bool {
    let info = |x: u32, y: u32| x == y || infos.get(x as usize).is_some_and(|i| infos.get(y as usize) == Some(i));
    match (*a, *b) {
        (MInst::Call { target: t1, info: i1 }, MInst::Call { target: t2, info: i2 }) => t1 == t2 && info(i1, i2),
        (MInst::CallInd { rn: r1, info: i1 }, MInst::CallInd { rn: r2, info: i2 }) => r1 == r2 && info(i1, i2),
        // (Position-dependent, or the interface of a call without its
        // unwinding: left alone.)
        (MInst::Invoke { .. } | MInst::CondBr { .. } | MInst::JumpTable { .. } | MInst::LoadTable { .. } | MInst::Jump { .. }, _) => false,
        (MInst::RawCall { .. } | MInst::Asm { .. } | MInst::TlsAddr { .. } | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap { .. }, _) => false,
        _ => a == b,
    }
}

/// What an edit rematerializes, apart from the register it defined.
fn remat_key(insts: &[MInst], remat_def: &[u32], v: u32) -> Option<MInst> {
    let d = *remat_def.get(v as usize)?;
    let zero = whizzler_codegen::Reg::preg(crate::regs::RAX);
    match *insts.get(d as usize)? {
        MInst::MovImm { sz, value, .. } => Some(MInst::MovImm { sz, rd: zero, value: if sz == Sz::L { value & 0xffff_ffff } else { value } }),
        MInst::FConst { sz, bits, .. } => Some(MInst::FConst { sz, rd: zero, bits }),
        MInst::VConst { bits, .. } => Some(MInst::VConst { rd: zero, bits }),
        MInst::StackAddr { slot, off, .. } => Some(MInst::StackAddr { rd: zero, slot, off }),
        _ => None,
    }
}

fn same_edit(a: &Edit, b: &Edit, insts: &[MInst], remat_def: &[u32]) -> bool {
    if a.to != b.to || a.class != b.class {
        return false;
    }
    match (a.from, b.from) {
        (Loc::Remat(x), Loc::Remat(y)) => x == y || remat_key(insts, remat_def, x).is_some_and(|k| remat_key(insts, remat_def, y) == Some(k)),
        (x, y) => x == y,
    }
}

/// The edits before instruction `i`.
fn edits_at(edits: &[Edit], i: u32) -> &[Edit] {
    let k = edits.partition_point(|e| e.gap < i);
    let n = edits[k..].partition_point(|e| e.gap == i);
    &edits[k..k + n]
}

/// The flags are read from `start` on before anything sets them.
fn flags_live_in(insts: &[MInst], start: u32, end: u32) -> bool {
    for mi in &insts[start as usize..end as usize] {
        if mi.reads_flags() {
            return true;
        }
        if !mi.keeps_flags() {
            return false;
        }
    }
    false
}

/// Merges the tails of the blocks that jump to one block, of those that
/// return and of those that trap (see the module comment). `forward` is the branch forwarding of `compute_forwarding`,
/// to compute again afterwards (new blocks, blocks left as lone jumps);
/// `remat_def` the instruction that defines each rematerialized vreg.
/// Returns the number of tails removed.
pub(super) fn merge(lc: &mut LowerCtx, forward: &mut Vec<u32>, edits: &mut Vec<Edit>, remat_def: &mut [u32]) -> u32 {
    let nb = lc.mblocks.len();
    if nb < 3 {
        return 0;
    }
    let emitted = |lc: &LowerCtx, li: usize| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id;
    // The blocks that end with a jump, by the block it goes to, in emission
    // order; the one that falls into that block first (it cannot give its
    // tail away without a new jump).
    let seq: Vec<u32> = lc.emit_seq.iter().copied().filter(|&li| emitted(lc, li as usize)).collect();
    let mut groups: Vec<(u32, u32, bool)> = Vec::new();
    for (pos, &li) in seq.iter().enumerate() {
        let mb = &lc.mblocks[li as usize];
        // (All the returns are one group, all the traps another: the tails
        // are compared from the terminator back.)
        let t = match lc.insts[mb.end as usize - 1] {
            MInst::Jump { target } => forward[target as usize],
            MInst::Ret { .. } => RETURNS,
            MInst::Trap { .. } => TRAPS,
            _ => continue,
        };
        let falls = seq.get(pos + 1).is_some_and(|&n| lc.mblocks[n as usize].id == t);
        groups.push((t, li, falls));
    }
    if groups.len() < 2 {
        return 0;
    }
    groups.sort_by_key(|&(t, _, falls)| (t, !falls));
    let mut merged = 0u32;
    // Edits removed (those of the tails given away), by index.
    let mut gone: Vec<bool> = Vec::new();
    // Blocks split off, to place right after the block they come from:
    // (block they follow, new block), in creation order.
    let mut splits: Vec<(u32, u32)> = Vec::new();
    let mut hosts: Vec<u32> = Vec::new();
    // Constants whose defining instruction is replaced by a jump: the
    // host's copy of it defines them from now on.
    let mut moved_defs: Vec<(u32, u32)> = Vec::new();
    let mut g = 0;
    while g < groups.len() {
        let mut e = g + 1;
        while e < groups.len() && groups[e].0 == groups[g].0 {
            e += 1;
        }
        if e - g < 2 {
            g = e;
            continue;
        }
        hosts.clear();
        hosts.push(groups[g].1);
        let host_falls = groups[g].2;
        for &(_, b, falls) in &groups[g + 1..e] {
            let b = b as usize;
            debug_assert!(!falls, "two blocks fall into one");
            let (bs, be, b_cold) = (lc.mblocks[b].start, lc.mblocks[b].end, lc.mblocks[b].cold);
            // The longest tail shared with a kept one: (instructions with
            // the jump, host).
            let mut best: Option<(u32, usize)> = None;
            // (The first one, which may fall into the target, and the latest.)
            let first_host = hosts.len().saturating_sub(MAX_HOSTS - 1);
            for (hk, &h) in hosts.iter().enumerate().filter(|&(hk, _)| hk == 0 || hk >= first_host) {
                let hm = &lc.mblocks[h as usize];
                if hm.cold && !b_cold {
                    continue;
                }
                let (hs, he) = (hm.start, hm.end);
                let max = (be - bs).min(he - hs).min(MAX_TAIL);
                // The jumps (same target) and the edits before them.
                let same_gap = |i: u32, j: u32| {
                    let (x, y) = (edits_at(edits, i), edits_at(edits, j));
                    x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_edit(p, q, &lc.insts, remat_def))
                };
                let same_end = match (lc.insts[be as usize - 1], lc.insts[he as usize - 1]) {
                    (MInst::Jump { .. }, MInst::Jump { .. }) => true,
                    (MInst::Ret { info: x }, MInst::Ret { info: y }) => x == y || lc.call_infos.get(x as usize).is_some_and(|i| lc.call_infos.get(y as usize) == Some(i)),
                    (x @ MInst::Trap { .. }, y) => x == y,
                    _ => false,
                };
                if !same_end || !same_gap(be - 1, he - 1) {
                    continue;
                }
                let mut l = 1;
                while l < max
                    && same_inst(&lc.insts[(be - 1 - l) as usize], &lc.insts[(he - 1 - l) as usize], &lc.call_infos)
                    && same_gap(be - 1 - l, he - 1 - l)
                {
                    l += 1;
                }
                // The flags are dead where the tail starts.
                while l > 1 && flags_live_in(&lc.insts, he - l, he) {
                    l -= 1;
                }
                // Something to save: an instruction that emits code, or an edit.
                let weight = lc.insts[(be - l) as usize..(be - 1) as usize].iter().filter(|mi| !super::elided_copy(mi)).count()
                    + (be - l..be).map(|i| edits_at(edits, i).len()).sum::<usize>();
                // A tail that falls into the target, or a cold block: the
                // path runs as many jumps as before, or nobody counts
                // them. Else it gains one, for a tail worth it.
                let free = hk == 0 && host_falls || b_cold;
                if weight < if free { 1 } else { MIN_HOT } {
                    continue;
                }
                if best.is_none_or(|(bl, _)| l > bl) {
                    best = Some((l, hk));
                }
            }
            let Some((l, hk)) = best else {
                hosts.push(b as u32);
                continue;
            };
            let h = hosts[hk] as usize;
            let (hs, he) = (lc.mblocks[h].start, lc.mblocks[h].end);
            // The host's tail as a block of its own, unless it is all of it.
            let s = if he - hs == l {
                h
            } else {
                let id = lc.num_mblock_ids;
                lc.num_mblock_ids += 1;
                forward.push(id);
                let cold = lc.mblocks[h].cold;
                lc.mblocks[h].end = he - l;
                lc.mblocks.push(MBlock { id, cold, start: he - l, end: he, ..Default::default() });
                let s = lc.mblocks.len() - 1;
                splits.push((h as u32, s as u32));
                hosts[hk] = s as u32;
                s
            };
            // `b` gives its tail away: a jump to the shared one in its place.
            if gone.is_empty() {
                gone.resize(edits.len(), false);
            }
            let k0 = edits.partition_point(|e| e.gap < be - l);
            let k1 = edits.partition_point(|e| e.gap < be);
            for x in &mut gone[k0..k1] {
                *x = true;
            }
            if matches!(lc.insts[(be - l) as usize], MInst::MovImm { .. } | MInst::FConst { .. } | MInst::VConst { .. } | MInst::StackAddr { .. }) {
                moved_defs.push((be - l, lc.mblocks[s].start));
            }
            lc.insts[(be - l) as usize] = MInst::Jump { target: lc.mblocks[s].id };
            lc.mblocks[b].end = be - l + 1;
            if lc.inst_locs.len() == lc.insts.len() {
                lc.inst_locs[(be - l) as usize] = lc.inst_locs[be as usize - 1];
            }
            merged += 1;
        }
        g = e;
    }
    if merged == 0 {
        return 0;
    }
    if !moved_defs.is_empty() {
        moved_defs.sort_unstable();
        for d in remat_def.iter_mut() {
            if let Ok(k) = moved_defs.binary_search_by_key(d, |&(from, _)| from) {
                *d = moved_defs[k].1;
            }
        }
    }
    let mut k = 0;
    edits.retain(|_| {
        k += 1;
        !gone[k - 1]
    });
    // Each split-off block right after the block it was the end of (a
    // block split twice: the later piece first, it ends the earlier one).
    if !splits.is_empty() {
        let mut after: Vec<Vec<u32>> = vec![Vec::new(); lc.mblocks.len()];
        for &(h, s) in &splits {
            after[h as usize].push(s);
        }
        let mut seq = Vec::with_capacity(lc.mblocks.len());
        fn place_block_order(li: u32, after: &[Vec<u32>], seq: &mut Vec<u32>) {
            seq.push(li);
            for &s in after[li as usize].iter().rev() {
                place_block_order(s, after, seq);
            }
        }
        for &li in &lc.emit_seq {
            place_block_order(li, &after, &mut seq);
        }
        lc.emit_seq = seq;
    }
    debug_assert_eq!(lc.emit_seq.len(), lc.mblocks.len());
    debug_assert!(lc.mblocks.iter().all(|mb| mb.id < lc.num_mblock_ids && mb.start < mb.end));
    merged
}
