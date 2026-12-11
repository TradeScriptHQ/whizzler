//! Hoist the moves of an edge block into the conditional branch before it.
//!
//! The lowering gives a conditional edge that passes block arguments (or
//! goes to a block with other predecessors) a block of its own: a lone
//! jump. After register allocation that block holds the allocator's moves
//! for the edge. When the registers those moves write are dead on the
//! branch's other side, the moves can run before the branch, which then
//! goes straight to the jump's target:
//!
//! ```text
//!         cmp rdi, rsi               mov rax, rcx
//!         je E                       cmp rdi, rsi
//!         ...                =>      je J
//!     E:  mov rax, rcx               ...
//!         jmp J
//! ```
//!
//! The edge block is then a lone jump, which `compute_forwarding` skips:
//! one `jmp` less in the code and on the taken path.
//!
//! Soundness (each checked below):
//! - the edge block is entered from that branch only (no other branch,
//!   jump table or landing pad names it), so its moves run nowhere else;
//! - the registers written are dead on the branch's other side:
//!   post-allocation liveness of the allocator's registers, over every
//!   successor (both sides, jump tables, landing pads), from the operands
//!   and clobbers the allocator itself was given, and its edits;
//! - only moves that leave the flags and memory alone and need no scratch
//!   register go: copies between allocator registers, constants and stack
//!   addresses the allocator rematerializes (the emitter picks `mov r, 0`
//!   over `xor r, r` wherever the flags are live), and reloads of spill
//!   slots. Spills and the scratch register of a copy cycle stay;
//! - a spill slot is written by allocator edits only, and none stands
//!   between the new place of a reload and its old one;
//! - the moves go before the instruction that precedes the branch (to keep
//!   a compare and its branch together) only when no allocator edit sits
//!   between the two and that instruction neither reads nor writes what
//!   the moves write, nor writes what they read. Otherwise they go right
//!   before the branch.
//!
//! The moves then also run on the other side, so they stay out of a hot
//! path when the edge is cold, and off a loop's back edge when the edge
//! leaves the loop.
//!
//! `WHIZZLER_X86_NO_EDGE_HOIST=1` turns it off.

use whizzler_codegen::{Edit, Loc, OperandKind, PReg};

use super::NONE;
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

/// At most this many moves go into the branching block (they run on both
/// of its sides).
const MAX_MOVES: usize = 4;

/// `WHIZZLER_X86_NO_EDGE_HOIST=1`: edge blocks keep their moves.
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("WHIZZLER_X86_NO_EDGE_HOIST").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// `WHIZZLER_X86_EDGE_HOIST_RELOADS=0`: reloads of spill slots stay in their
/// edge block.
pub(super) fn reloads() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("WHIZZLER_X86_EDGE_HOIST_RELOADS").is_none_or(|v| v != "0"))
}

/// The allocator's registers (see [`is_allocatable_preg`]), as a bit set.
#[inline]
fn preg_bit(p: PReg) -> u64 {
    if is_allocatable_preg(p) { 1 << p.0 } else { 0 }
}

/// Every allocator register: an operand the allocation left virtual reads
/// them all.
const ALL: u64 = !0;

/// Registers an instruction reads and writes (calls: also what they
/// clobber).
fn uses_defs(mi: MInst, infos: &[CallInfo]) -> (u64, u64) {
    let (mut uses, mut defs) = (0u64, 0u64);
    let mut mi = mi;
    mi.visit_operands(infos, &mut |r, k| {
        if r.is_virtual() {
            uses = ALL;
        } else if k == OperandKind::Use {
            uses |= preg_bit(r.to_preg());
        } else {
            defs |= preg_bit(r.to_preg());
        }
    });
    if let Some(c) = mi.clobbers(infos) {
        for p in c.iter() {
            defs |= preg_bit(p);
        }
    }
    (uses, defs)
}

fn edit_uses_defs(e: &Edit) -> (u64, u64) {
    let u = if let Loc::Reg(a) = e.from { preg_bit(a) } else { 0 };
    let d = if let Loc::Reg(b) = e.to { preg_bit(b) } else { 0 };
    (u, d)
}

/// Successors (block ids) of a block's last instruction; `None` when it is
/// not a known terminator (then everything counts as live after it).
fn terminator_successors(mi: &MInst, jt: &[u32], out: &mut Vec<u32>) -> Option<()> {
    out.clear();
    match *mi {
        MInst::Jump { target } => out.push(target),
        MInst::Invoke { normal, pad, .. } => out.extend([normal, pad]),
        MInst::CondBr { taken, not_taken, .. } => out.extend([taken, not_taken]),
        MInst::JumpTable { start, len, .. } => out.extend_from_slice(&jt[start as usize..(start + len) as usize]),
        MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap { .. } => {}
        _ => return None,
    }
    Some(())
}

/// Allocator registers live into each block (by index in `mblocks`), after
/// allocation: instructions and the allocator's edits. The landing pad of
/// an `invoke` is reached from its call: the edits between the call and
/// the `invoke` (and the `invoke`) only run on the normal edge.
fn live_in(lc: &LowerCtx, edits: &[Edit], index_of: &[u32]) -> Vec<u64> {
    let nb = lc.mblocks.len();
    let mut gen_ = vec![0u64; nb];
    let mut kill = vec![0u64; nb];
    let mut out_all = vec![false; nb];
    let mut succ_start = Vec::with_capacity(nb + 1);
    let mut succ_data: Vec<u32> = Vec::new();
    // The landing pad of a block that ends with `invoke`, and what the
    // normal edge alone reads and writes after the call.
    let mut pad_of = vec![NONE; nb];
    let mut normal_only = vec![(0u64, 0u64); nb];
    let mut tmp = Vec::new();
    let to_index = |t: u32| index_of.get(t as usize).copied().filter(|&x| x != NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        succ_start.push(succ_data.len() as u32);
        let (mut g, mut k) = (0u64, 0u64);
        let invoke = mb.end > mb.start && matches!(lc.insts[mb.end as usize - 1], MInst::Invoke { .. });
        let mut ek = edits.partition_point(|e| e.gap < mb.end);
        for i in (mb.start..mb.end).rev() {
            let (u, d) = uses_defs(lc.insts[i as usize], &lc.call_infos);
            g = (g & !d) | u;
            k |= d;
            while ek > 0 && edits[ek - 1].gap == i {
                ek -= 1;
                let (u, d) = edit_uses_defs(&edits[ek]);
                g = (g & !d) | u;
                k |= d;
            }
            if invoke && i + 1 == mb.end {
                normal_only[li] = (g, k);
                (g, k) = (0, 0);
            }
        }
        (gen_[li], kill[li]) = (g, k);
        if mb.end == mb.start || terminator_successors(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut tmp).is_none() {
            out_all[li] = true;
        } else if let MInst::Invoke { normal, pad, .. } = lc.insts[mb.end as usize - 1] {
            match (to_index(normal), to_index(pad)) {
                (Some(ni), Some(pi)) => {
                    succ_data.push(ni);
                    pad_of[li] = pi;
                }
                _ => out_all[li] = true,
            }
        } else {
            for &t in &tmp {
                match to_index(t) {
                    Some(si) => succ_data.push(si),
                    None => out_all[li] = true,
                }
            }
        }
    }
    succ_start.push(succ_data.len() as u32);
    let mut live = gen_.clone();
    loop {
        let mut changed = false;
        for li in (0..nb).rev() {
            let mut out = 0u64;
            for &s in &succ_data[succ_start[li] as usize..succ_start[li + 1] as usize] {
                out |= live[s as usize];
            }
            // After the call of an `invoke`: the normal edge's own edits,
            // or the pad.
            let (g, k) = normal_only[li];
            out = g | (out & !k);
            if pad_of[li] != NONE {
                out |= live[pad_of[li] as usize];
            }
            if out_all[li] {
                out = ALL;
            }
            let v = gen_[li] | (out & !kill[li]);
            if v != live[li] {
                live[li] = v;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    live
}

/// The moves of an edge block: `edits[first..last]`, the registers they
/// write and read, the block its jump goes to (raw id).
struct EdgeMoves {
    target: u32,
    first: usize,
    last: usize,
    writes: u64,
    reads: u64,
}

/// The block at `li` is a lone jump (with copies the allocation made
/// empty) whose edits can all run before the branch into it.
fn edge_moves(lc: &LowerCtx, edits: &[Edit], li: usize, reloads: bool) -> Option<EdgeMoves> {
    let mb = &lc.mblocks[li];
    let (last_inst, body) = lc.insts[mb.start as usize..mb.end as usize].split_last()?;
    let MInst::Jump { target } = *last_inst else { return None };
    if !body.iter().all(super::elided_copy) {
        return None;
    }
    let first = edits.partition_point(|e| e.gap < mb.start);
    let last = first + edits[first..].partition_point(|e| e.gap < mb.end);
    if first == last || last - first > MAX_MOVES {
        return None;
    }
    let mut em = EdgeMoves { target, first, last, writes: 0, reads: 0 };
    for e in &edits[first..last] {
        let Loc::Reg(b) = e.to else { return None };
        if !is_allocatable_preg(b) {
            return None;
        }
        match e.from {
            Loc::Reg(a) if is_allocatable_preg(a) => em.reads |= preg_bit(a),
            // `mov r, imm`, `lea r, [slot]`, a literal load, `xorps`.
            Loc::Remat(_) => {}
            Loc::Stack(_) if reloads => {}
            // Spills, the scratch register of a copy cycle.
            _ => return None,
        }
        em.writes |= preg_bit(b);
    }
    Some(em)
}

/// Moves the moves of edge blocks into the conditional branches before
/// them (see the module comment). `forward` is the branch forwarding of
/// `compute_forwarding`, to compute again afterwards: the edge blocks left
/// without moves are lone jumps. `reloads`: reloads of spill slots move
/// too. Returns the number of edge blocks emptied.
pub(super) fn hoist(lc: &mut LowerCtx, forward: &[u32], edits: &mut Vec<Edit>, reloads: bool) -> u32 {
    let nb = lc.mblocks.len();
    if nb < 3 || edits.is_empty() {
        return 0;
    }
    let n = lc.num_mblock_ids as usize;
    let mut index_of = vec![NONE; n];
    for (li, mb) in lc.mblocks.iter().enumerate() {
        index_of[mb.id as usize] = li as u32;
    }
    let emitted = |li: usize| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id;
    let block_at = |id: u32| index_of.get(id as usize).copied().filter(|&x| x != NONE).map(|x| x as usize);
    // Candidate edges: (P, taken side?, E, E's moves).
    let mut cands: Vec<(usize, bool, usize, EdgeMoves)> = Vec::new();
    for p in 0..nb {
        let mb = &lc.mblocks[p];
        if !emitted(p) || mb.end <= mb.start {
            continue;
        }
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[mb.end as usize - 1] else { continue };
        for (side, t, other) in [(true, taken, not_taken), (false, not_taken, taken)] {
            let Some(e) = block_at(forward[t as usize]) else { continue };
            if e == 0 || e == p || forward[other as usize] == lc.mblocks[e].id {
                continue;
            }
            // Moves of a cold edge stay off a hot path.
            if lc.mblocks[e].cold && !mb.cold {
                continue;
            }
            if let Some(em) = edge_moves(lc, edits, e, reloads) {
                cands.push((p, side, e, em));
                // (One site per branching block.)
                break;
            }
        }
    }
    if cands.is_empty() {
        return 0;
    }
    // References to each block from the emitted ones (after forwarding):
    // branches, jump tables, landing pads.
    let mut refs = vec![0u32; n];
    let mut tmp = Vec::new();
    for li in 0..nb {
        let mb = &lc.mblocks[li];
        if !emitted(li) || mb.end <= mb.start {
            continue;
        }
        if terminator_successors(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut tmp).is_none() {
            // An unknown way out: nothing is known about who enters what.
            return 0;
        }
        for &t in &tmp {
            if let Some(r) = refs.get_mut(forward[t as usize] as usize) {
                *r += 1;
            }
        }
    }
    let live = live_in(lc, edits, &index_of);
    // The IR block of each machine block (auxiliary blocks belong to the
    // main block before them), for loops.
    let mut owner = vec![NONE; nb];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(&b) = lc.order_block.get(mb.id as usize) {
            at = b;
        }
        owner[li] = at;
    }
    let loop_of = |li: usize| lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE);
    let inside = |li: usize, l: u32| {
        let mut k = loop_of(li);
        while k != NONE && k != l {
            k = lc.loop_parent.get(k as usize).copied().unwrap_or(NONE);
        }
        k == l
    };
    // The block emitted after each emitted block (`emit_body`'s order).
    let mut next_emitted = vec![NONE; nb];
    let mut prev = NONE;
    for &li in &lc.emit_seq {
        if emitted(li as usize) {
            if prev != NONE {
                next_emitted[prev as usize] = li;
            }
            prev = li;
        }
    }
    // The sites that qualify: (edge block's edits, gap they go to), and the
    // branch to redirect.
    let mut removed = vec![false; edits.len()];
    let mut ins: Vec<Edit> = Vec::new();
    let mut count = 0;
    for (p, side, e, m) in &cands {
        let (p, e) = (*p, *e);
        let mb = &lc.mblocks[p];
        let last = mb.end - 1;
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[last as usize] else { unreachable!() };
        let other = if *side { not_taken } else { taken };
        let (s, j) = (forward[other as usize], forward[m.target as usize]);
        let (Some(si), Some(ji)) = (block_at(s), block_at(j)) else { continue };
        // Entered from this branch only.
        if refs[lc.mblocks[e].id as usize] != 1 {
            continue;
        }
        if s == lc.mblocks[e].id || j == lc.mblocks[e].id || s == j || j == mb.id {
            continue;
        }
        // An edge block right before its target falls into it: there is
        // no jump to save, and its moves are better off the other side.
        if next_emitted[e] == ji as u32 {
            continue;
        }
        // The moves on the way out of a loop stay off its back edge.
        let l = loop_of(p);
        if l != NONE && inside(si, l) && !inside(ji, l) {
            continue;
        }
        // What the moves write is dead on the other side.
        if m.writes & live[si] != 0 {
            continue;
        }
        // Where the moves go: before the instruction that precedes the
        // branch (the compare that sets its flags), when no edit sits
        // between the two and it leaves what the moves touch alone; else
        // right before the branch (they leave the flags alone).
        let gap_free = |g: u32| edits.get(edits.partition_point(|e| e.gap < g)).is_none_or(|e| e.gap != g);
        let mut gap = last;
        if last > mb.start && gap_free(last) {
            let (u, d) = uses_defs(lc.insts[last as usize - 1], &lc.call_infos);
            if m.writes & (u | d) == 0 && m.reads & d == 0 {
                gap = last - 1;
            }
        }
        for k in m.first..m.last {
            removed[k] = true;
            ins.push(Edit { gap, ..edits[k] });
        }
        if let MInst::CondBr { taken, not_taken, .. } = &mut lc.insts[last as usize] {
            *(if *side { taken } else { not_taken }) = m.target;
        }
        count += 1;
    }
    if count == 0 {
        return 0;
    }
    // The moves of a site keep their order and follow the edits already in
    // their gap (one site per branching block, so one run per gap).
    ins.sort_by_key(|e| e.gap);
    let mut out = Vec::with_capacity(edits.len());
    let mut k = 0;
    for (i, e) in edits.iter().enumerate() {
        if removed[i] {
            continue;
        }
        while k < ins.len() && ins[k].gap < e.gap {
            out.push(ins[k]);
            k += 1;
        }
        out.push(*e);
    }
    out.extend_from_slice(&ins[k..]);
    *edits = out;
    count
}
