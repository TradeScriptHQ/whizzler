//! Copy optimizations for moves of large values (Rust moves are `memcpy`s).
//!
//! * **Copy forwarding.** After `memcpy B, A, n`, and while neither range
//!   is overwritten, reads of `B` read `A` instead: a later `memcpy C, B, ..`
//!   becomes `memcpy C, A, ..` and `load B+k` becomes `load A+k`. A value
//!   moved through temporaries (`Box::new(expr)`: `t1 = e; t2 = t1; t3 =
//!   t2; *heap = t3`) is then copied once, and DSE removes the dead
//!   temporaries. Facts flow through straight-line code: a block with a
//!   single predecessor starts with its predecessor's facts.
//! * **Build in place.** A non-escaping slot that is only written by stores
//!   in blocks that dominate its single reader `memcpy D, S, n`
//!   is built directly in `D`: the stores sink to the copy, write `D`, and
//!   the copy disappears (e.g. `Box::new` builds the value before
//!   `__rust_alloc` returns its destination, `Vec::push` before the vector
//!   has grown). Uninitialized bytes in `S` can leave the old bytes in
//!   `D` intact. With no writes at all, the copy just goes. One of the
//!   writes may be a fill or a copy into the slot (`Entry { generation, value }`
//!   around a large `value`, `Some(x)`, `Ok(x)`: the value is copied into
//!   the temporary, a header is stored next to it, and the whole is copied
//!   out). It moves to the final copy like the stores. A copy reads its
//!   source there when nothing on the way can write that source.
//! * **Slot merging.** A temporary slot `S` that is written, then copied
//!   whole into a range of another slot `D` (`memcpy D+k, S, n`), and not
//!   used again, is that range of `D` from the start when nothing reads or
//!   writes it in between: the accesses of `S` (stores, loads, copies and
//!   fills into it, copies out of it) address `D+k` and the copy
//!   disappears. This is what collapses `Arc::new(Mutex::new(v))`, where
//!   each wrapper is a temporary holding a copy of the previous one plus a
//!   header: one copy of `v` instead of one per wrapper. The accesses must
//!   all be on the straight-line path leading to the copy (as for building
//!   in place), and the paths that leave it early must not use `D`'s range
//!   before they come back to the first access or leave the function.
//!   (A copy out of a slot that nothing writes moves uninitialized bytes:
//!   it is removed.)
//! * **Narrow copies.** A copy out of a non-escaping slot moves only the
//!   bytes that something in the function writes: the others are
//!   uninitialized wherever the copy runs. An empty inline vector (a
//!   length and `N` uninitialized elements), `None` in an `Option` of a
//!   large type, an enum built in its small variant: a few stores into a
//!   slot of hundreds of bytes, which is then moved whole, often twice. The
//!   copy is split into its written ranges when they are few and leave
//!   enough out; SROA then turns those into loads and stores, and the next
//!   run builds the value in place.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose, loc};
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Each transformation starts from a copy with a known, nonzero length.
    let mut has_copy = false;
    let mut has_slot_to_slot = false;
    let has_slots = !f.slots.is_empty();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(i)
                && const_len(f, n).is_some()
            {
                has_copy = true;
                if !has_slots {
                    break;
                }
                if !has_slot_to_slot
                    && let (Base::Slot(ss), _) = decompose(f, s, 0)
                    && let (Base::Slot(sd), _) = decompose(f, d, 0)
                    && ss != sd
                {
                    has_slot_to_slot = true;
                }
            }
        }
        if has_copy && (!has_slots || has_slot_to_slot) {
            break;
        }
    }
    if !has_copy {
        return false;
    }
    if !has_slots {
        let ana = crate::util::analyses_rpo(f);
        let shared = AliasInfo::try_shared(f, true);
        let owned;
        let alias: &AliasInfo = match &shared {
            Some(s) => s,
            None => {
                owned = AliasInfo::shared_recycled(f, ana.rpo(), cx, true);
                &owned
            }
        };
        return forward(f, cx, alias, &ana);
    }
    // Building in place first: forwarding would turn reads of the final
    // destination into reads of the temporary and keep it alive.
    let mut changed = has_slot_to_slot && merge_slots(f);
    let ana = crate::util::analyses_rpo(f);
    let shared = AliasInfo::try_shared(f, !changed);
    let mut owned = None;
    let alias_ref: &AliasInfo = match &shared {
        Some(s) => s,
        None => owned.insert(AliasInfo::shared_recycled(f, ana.rpo(), cx, !changed)),
    };
    let built = build_in_place(f, cx, alias_ref, &ana);
    if built {
        drop(shared);
        changed = true;
        owned = Some(AliasInfo::shared_recycled(f, ana.rpo(), cx, false));
        let alias = owned.as_ref().unwrap();
        if forward(f, cx, alias, &ana) {
            let (escaped, slots) = AliasInfo::slots(f);
            narrow_copies(f, &escaped, &slots);
            return true;
        }
        return narrow_copies(f, &alias.escaped, &alias.slot_of) || changed;
    }
    // Only reuse the slot facts while the instructions that produced them
    // are unchanged. Forwarding can introduce a new address or remove a copy.
    if forward(f, cx, alias_ref, &ana) {
        drop(shared);
        let (escaped, slots) = AliasInfo::slots(f);
        narrow_copies(f, &escaped, &slots);
        return true;
    }
    narrow_copies(f, &alias_ref.escaped, &alias_ref.slot_of) || changed
}

#[derive(Copy, Clone)]
struct Fact {
    /// Bytes `dst` hold the same contents as `src_loc`...
    dst: Loc,
    src_loc: Loc,
    /// ...which starts at this address value.
    src: Value,
}

const MAX_FACTS: usize = 16;

fn const_len(f: &Function, v: Value) -> Option<u64> {
    iconst_of(f, v).map(|(_, k)| k as u64).filter(|&n| n > 0 && n < (1 << 30))
}

fn forward(f: &mut Function, cx: &PassCtx, alias: &AliasInfo, ana: &Analyses) -> bool {
    let cfg = &ana.cfg;
    let rpo = ana.rpo();
    let mut end_facts: Vec<SmallVec<[Fact; 4]>> = vec![SmallVec::new(); f.blocks.len()];
    let mut changed = false;
    for &b in rpo {
        let preds = cfg.preds(b);
        let mut facts: SmallVec<[Fact; 4]> = match preds {
            [p] if *p != b && !end_facts[p.index()].is_empty() => end_facts[p.index()].clone(),
            _ => SmallVec::new(),
        };
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[idx];
            let d = f.inst(i);
            if facts.is_empty() && !matches!(*d, InstData::MemOp { kind: MemOpKind::Copy, .. }) {
                idx += 1;
                continue;
            }
            match *d {
                InstData::Load { ty, flags, addr, offset } if !facts.is_empty() && !flags.contains(MemFlags::VOLATILE) => {
                    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                    if let Some(fa) = facts.iter().find(|fa| fa.dst.covers(&l)) {
                        let k = l.off - fa.dst.off;
                        if let Ok(k) = i32::try_from(k) {
                            let mut flags = flags.without(MemFlags::STACK).without(MemFlags::ALIGNED);
                            if !matches!(fa.src_loc.base, Base::Slot(_)) {
                                // Dereferenceable here, but not necessarily
                                // wherever a speculating pass may move it.
                                flags = flags.without(MemFlags::NOTRAP);
                            }
                            f.insts[i.index()] = InstData::Load { ty, flags, addr: fa.src, offset: k };
                            changed = true;
                        }
                    }
                }
                InstData::Store { addr, offset, value, .. } if !facts.is_empty() => {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    facts.retain(|fa| !alias.may_alias(&l, &fa.dst) && !alias.may_alias(&l, &fa.src_loc));
                }
                InstData::MemOp { kind, args: [d, s, n] } => {
                    let len = const_len(f, n);
                    let dl = loc(f, d, 0, len.unwrap_or(u64::MAX));
                    if !facts.is_empty()
                        && kind == MemOpKind::Copy
                        && let Some(len) = len
                    {
                        let sl = loc(f, s, 0, len);
                        if let Some(fa) = facts.iter().find(|fa| fa.dst.covers(&sl)).copied() {
                            let k = sl.off - fa.dst.off;
                            let nsl = Loc { base: fa.src_loc.base, off: fa.src_loc.off + k, size: len };
                            if !alias.may_alias(&dl, &nsl) || dl == nsl {
                                let ns = if k == 0 {
                                    fa.src
                                } else {
                                    let ptr_ty = f.pointer_type();
                                    let (ci, c) = make_const(f, ptr_ty, k as u64 as u128).unwrap();
                                    let (ai, a) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Iadd, args: [fa.src, c] }, ptr_ty);
                                    f.blocks[b.index()].insts.insert(idx, ai);
                                    f.blocks[b.index()].insts.insert(idx, ci);
                                    idx += 2;
                                    a
                                };
                                if dl == nsl {
                                    // Copying a range onto itself.
                                    f.blocks[b.index()].insts.remove(idx);
                                    changed = true;
                                    continue;
                                }
                                f.insts[i.index()] = InstData::MemOp { kind, args: [d, ns, n] };
                                changed = true;
                            }
                        }
                    }
                    // The destination changes.
                    if !facts.is_empty() {
                        facts.retain(|fa| !alias.may_alias(&dl, &fa.dst) && !alias.may_alias(&dl, &fa.src_loc));
                    }
                    if kind == MemOpKind::Copy
                        && let Some(len) = len
                        && let InstData::MemOp { args: [_, s, _], .. } = *f.inst(i)
                    {
                        let sl = loc(f, s, 0, len);
                        if !alias.may_alias(&dl, &sl) && dl.base != Base::Unknown && sl.base != Base::Unknown {
                            if facts.len() == MAX_FACTS {
                                facts.remove(0);
                            }
                            facts.push(Fact { dst: dl, src_loc: sl, src: s });
                        }
                    }
                }
                ref d if d.is_call() => {
                    if cx.attrs.is_some() {
                        facts.retain(|fa| !alias.call_may_write(f, cx, i, &fa.dst) && !alias.call_may_write(f, cx, i, &fa.src_loc));
                    } else {
                        facts.retain(|fa| !alias.call_may_touch(&fa.dst) && !alias.call_may_touch(&fa.src_loc));
                    }
                }
                // a write, or an acquire load or fence that makes other threads' writes visible
                ref d if d.may_clobber_memory() => facts.clear(),
                _ => {}
            }
            idx += 1;
        }
        if !facts.is_empty() {
            end_facts[b.index()] = facts;
        }
    }
    changed
}

/// Blocks looked at between a copy into a temporary and the copy out of it.
const COPY_IN_REGION: usize = 24;

/// Is `src` left as it is from the copy into slot `slot` at `from` (block,
/// position) to the copy out of it at `to`? `from`'s block dominates
/// `to`'s. The writes of the slot itself are not looked at: they move.
#[allow(clippy::too_many_arguments)]
fn source_kept(
    f: &Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &whizzler_ir::analysis::Cfg,
    slot_of: &dyn Fn(&Function, Value) -> Option<StackSlot>,
    slot: StackSlot,
    src: &Loc,
    from: (Block, usize),
    to: (Block, usize),
) -> bool {
    let clobbers = |i: Inst| -> bool {
        match *f.inst(i) {
            InstData::Store { addr, offset, value, .. } => {
                slot_of(f, addr) != Some(slot) && alias.may_alias(&loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), src)
            }
            InstData::MemOp { args: [d, _, n], .. } => {
                slot_of(f, d) != Some(slot) && alias.may_alias(&loc(f, d, 0, const_len(f, n).unwrap_or(u64::MAX)), src)
            }
            ref d if d.is_call() => {
                if cx.attrs.is_some() {
                    alias.call_may_write(f, cx, i, src)
                } else {
                    alias.call_may_touch(src)
                }
            }
            ref d => d.may_clobber_memory(),
        }
    };
    let ((ob, k), (b, mpos)) = (from, to);
    if ob == b {
        return !f.block_insts(b)[k + 1..mpos].iter().any(|&i| clobbers(i));
    }
    // The blocks on the paths from `ob` to `b`: backwards from `b`, every
    // path meets `ob`. Coming back to `b` first means the copy out runs
    // again without the copy in.
    let mut region: SmallVec<[Block; 16]> = SmallVec::new();
    let mut work: SmallVec<[Block; 16]> = cfg.preds(b).iter().copied().collect();
    while let Some(x) = work.pop() {
        if x == ob || region.contains(&x) {
            continue;
        }
        if x == b || region.len() >= COPY_IN_REGION {
            return false;
        }
        region.push(x);
        work.extend(cfg.preds(x).iter().copied());
    }
    // A call that unwinds into the region wrote what it wrote before it
    // left: `call_may_write` only speaks of the calls that return.
    let unwinds_in = |x: Block| match f.terminator(x).map(|t| f.inst(t)) {
        Some(&InstData::Invoke { unwind, .. }) => unwind.block == b || region.contains(&unwind.block),
        _ => false,
    };
    if unwinds_in(ob) || region.iter().any(|&x| unwinds_in(x)) {
        return false;
    }
    !f.block_insts(ob)[k + 1..].iter().any(|&i| clobbers(i))
        && !region.iter().any(|&x| f.block_insts(x).iter().any(|&i| clobbers(i)))
        && !f.block_insts(b)[..mpos].iter().any(|&i| clobbers(i))
}

/// See the module docs ("build in place").
fn build_in_place(f: &mut Function, cx: &PassCtx, alias: &AliasInfo, ana: &Analyses) -> bool {
    let (escaped, slots) = (&alias.escaped, &alias.slot_of);
    let ns = f.slots.len();
    if escaped.count() == ns {
        return false;
    }
    // Per slot: the single copy out of it, and whether it is otherwise read;
    // the single bulk write into it.
    let mut bulk_in: Vec<Option<(Block, Inst)>> = vec![None; ns];
    let mut copy_out: Vec<Option<(Block, Inst)>> = vec![None; ns];
    let mut bad = BitSet::new(ns);
    let slot_of = |f: &Function, v: Value| {
        let s = slots.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
        (s.is_valid() && !escaped.contains(s.index())).then_some(s)
    };
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { addr, .. } => {
                    if let Some(s) = slot_of(f, addr) {
                        bad.insert(s.index());
                    }
                }
                InstData::Store { flags, addr, .. } => {
                    // The access itself is observable: changing its address
                    // or moving it past another volatile access is invalid.
                    if flags.contains(MemFlags::VOLATILE) && let Some(s) = slot_of(f, addr) {
                        bad.insert(s.index());
                    }
                }
                InstData::MemOp { kind, args: [d, s, n] } => {
                    if let Some(sd) = slot_of(f, d) {
                        // One fill or copy from elsewhere may write the slot.
                        if !matches!(kind, MemOpKind::Copy | MemOpKind::Set)
                            || const_len(f, n).is_none()
                            || bulk_in[sd.index()].is_some()
                            || (kind == MemOpKind::Copy && slot_of(f, s) == Some(sd))
                        {
                            bad.insert(sd.index());
                        } else {
                            bulk_in[sd.index()] = Some((b, i));
                        }
                    }
                    if kind != MemOpKind::Set && let Some(ss) = slot_of(f, s) {
                        if kind != MemOpKind::Copy || const_len(f, n).is_none() || copy_out[ss.index()].is_some() {
                            bad.insert(ss.index());
                        } else {
                            copy_out[ss.index()] = Some((b, i));
                        }
                    }
                }
                InstData::StackAddr { .. } | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {}
                // An atomic access reads or writes the slot where it is.
                _ => f.for_each_arg(i, |v| {
                    if let Some(s) = slot_of(f, v) {
                        bad.insert(s.index());
                    }
                }),
            }
        }
    }
    if !(0..ns).any(|s| !bad.contains(s) && copy_out[s].is_some()) {
        return false;
    }
    let ana_dom = crate::util::analyses_dom(f);
    let dt = ana_dom.dom_tree();
    let mut changed = false;
    let mut fresh: Option<AliasInfo> = None;
    let mut fresh_stale = false;
    for s in 0..ns {
        if bad.contains(s) {
            continue;
        }
        let Some((b, mc)) = copy_out[s] else { continue };
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { continue };
        let len = const_len(f, n).unwrap();
        let sl = loc(f, src, 0, len);
        let dl = loc(f, d, 0, len);
        // (An earlier slot's rewrite may have moved this copy.)
        let Some(mpos) = f.block_insts(b).iter().position(|&x| x == mc) else { continue };
        if !dt.is_reachable(b) {
            continue;
        }
        // Every store into the slot must be in a block that dominates `b`
        // (before the copy in `b` itself): all of them have run before
        // every execution of the copy, and of two that write the same
        // bytes, the one in the dominated block ran last (after it, the
        // other cannot run again without passing it on the way to `b`). A
        // stored value is the one its definition last made, for the same
        // reason. They then move to the copy, in that order, and write
        // `d` directly: the same bytes at the same moment as the copy. (A
        // copy in a loop whose slot was filled before it repeats the
        // stores on every turn, with the same values.)
        let mut stores: Vec<(u32, usize, Inst, Block)> = Vec::new();
        let mut ok = true;
        for &ob in &f.layout {
            for (k, &i) in f.block_insts(ob).iter().enumerate() {
                if let InstData::Store { addr, offset, value, .. } = *f.inst(i)
                    && slot_of(f, addr).is_some_and(|x| x.index() == s)
                {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    let before = if ob == b { k < mpos } else { dt.is_reachable(ob) && dt.dominates(ob, b) };
                    if before && sl.covers(&l) {
                        stores.push((dt.rpo_index[ob.index()], k, i, ob));
                    } else {
                        ok = false;
                    }
                }
            }
        }
        if !ok {
            continue;
        }
        // The bulk write and its offset in the destination.
        let mut bulk_write: Option<(Inst, i64)> = None;
        if let Some((ob, mi)) = bulk_in[s] {
            let Some(k) = f.block_insts(ob).iter().position(|&x| x == mi) else { continue };
            let InstData::MemOp { kind, args: [md, ms, mn] } = *f.inst(mi) else { continue };
            let Some(mlen) = const_len(f, mn) else { continue };
            let ml = loc(f, md, 0, mlen);
            let before = if ob == b { k < mpos } else { dt.is_reachable(ob) && dt.dominates(ob, b) };
            if !before || !sl.covers(&ml) {
                continue;
            }
            if kind == MemOpKind::Copy {
                // None of the writes moved to the destination may clobber
                // the copy's source. Recompute alias facts after rewrites
                // that may have introduced addresses.
                let src_loc = loc(f, ms, 0, mlen);
                let alias = if fresh_stale {
                    fresh.get_or_insert_with(|| AliasInfo::compute_with_order_and_ctx(f, ana.rpo(), Some(cx)))
                } else {
                    alias
                };
                if alias.may_alias(&dl, &src_loc)
                    || !source_kept(f, cx, alias, &ana.cfg, &slot_of, StackSlot(s as u32), &src_loc, (ob, k), (b, mpos))
                {
                    continue;
                }
            }
            stores.push((dt.rpo_index[ob.index()], k, mi, ob));
            bulk_write = Some((mi, ml.off - sl.off));
        }
        if stores.is_empty() {
            // Nothing writes the slot: the copy moves uninitialized bytes
            // (`[MaybeUninit::uninit(); N]` moved into the struct that holds
            // it: the 4 KB of stack scratch of every stable sort).
            f.blocks[b.index()].insts.retain(|&x| x != mc);
            changed = true;
            fresh = None;
            fresh_stale = true;
            continue;
        }
        stores.sort_unstable_by_key(|&(ci, k, ..)| (ci, k));
        let mut new: Vec<(Inst, InstData)> = Vec::new();
        for &(_, _, i, _) in &stores {
            let InstData::Store { flags, value, addr, offset } = *f.inst(i) else {
                // The bulk write into the slot: placed below.
                new.push((i, *f.inst(i)));
                continue;
            };
            let l = loc(f, addr, offset as i64, 0);
            let Ok(rel) = i32::try_from(l.off - sl.off) else { break };
            let flags = flags.without(MemFlags::STACK).without(MemFlags::ALIGNED);
            new.push((i, InstData::Store { flags, value, addr: d, offset: rel }));
        }
        if new.len() != stores.len() {
            continue;
        }
        for &(_, _, i, ob) in &stores {
            f.blocks[ob.index()].insts.retain(|&x| x != i);
        }
        let mut order: Vec<Inst> = Vec::with_capacity(new.len() + 2);
        for (i, data) in new {
            match (data, bulk_write) {
                (InstData::MemOp { kind, args: [_, ms, mn] }, Some((mi, rel))) if mi == i => {
                    let to = if rel == 0 {
                        d
                    } else {
                        let ptr_ty = f.pointer_type();
                        let (ci, c) = make_const(f, ptr_ty, rel as u64 as u128).unwrap();
                        let (ai, a) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Iadd, args: [d, c] }, ptr_ty);
                        order.extend([ci, ai]);
                        a
                    };
                    f.insts[i.index()] = InstData::MemOp { kind, args: [to, ms, mn] };
                }
                _ => f.insts[i.index()] = data,
            }
            order.push(i);
        }
        let pos = f.block_insts(b).iter().position(|&x| x == mc).unwrap();
        f.blocks[b.index()].insts.splice(pos..pos + 1, order);
        changed = true;
        fresh = None;
        fresh_stale = true;
    }
    changed
}

/// Bytes a copy out of a slot must leave behind before it is split into
/// its written ranges, and the ranges it may be split into.
const NARROW_MIN_SAVED: i64 = 32;
const NARROW_PARTS: usize = 3;
/// Written ranges no further apart than this are copied as one.
const NARROW_GAP: i64 = 8;
/// The longest range that is expanded into loads and stores, and the bytes
/// each further range beyond that must save.
const NARROW_INLINE: i64 = 64;
const NARROW_CALL: i64 = 256;

/// See the module docs ("narrow copies").
fn narrow_copies(f: &mut Function, escaped: &BitSet, slots: &[StackSlot]) -> bool {
    if escaped.count() == f.slots.len() {
        return false;
    }
    let slot_of = |f: &Function, v: Value| {
        let s = slots.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
        (s.is_valid() && !escaped.contains(s.index())).then_some(s)
    };
    // Per slot, the byte ranges written anywhere in the function; `None`
    // when a write has no constant place or size. (The address of a slot
    // that does not escape is only used by this function's accesses.)
    let mut written: Vec<Option<Vec<(i64, i64)>>> = vec![Some(Vec::new()); f.slots.len()];
    let mut copies: Vec<(Block, Inst)> = Vec::new();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let (addr, offset, size) = match *f.inst(i) {
                InstData::Load { .. } | InstData::StackAddr { .. } => continue,
                // An address computed from a slot's.
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => continue,
                InstData::Store { addr, offset, value, .. } => (addr, offset as i64, Some(f.value_type(value).bytes() as u64)),
                InstData::MemOp { kind, args: [d, src, n] } => {
                    let len = const_len(f, n);
                    if kind == MemOpKind::Copy && len.is_some() && slot_of(f, src).is_some() {
                        copies.push((b, i));
                    }
                    (d, 0, len)
                }
                // Atomic accesses and whatever else takes the address.
                _ => {
                    f.for_each_arg(i, |v| {
                        if let Some(s) = slot_of(f, v) {
                            written[s.index()] = None;
                        }
                    });
                    continue;
                }
            };
            let Some(s) = slot_of(f, addr) else { continue };
            match (decompose(f, addr, offset), size) {
                ((Base::Slot(x), off), Some(n)) if x == s => {
                    if let Some(w) = &mut written[s.index()] {
                        w.push((off, off + n as i64));
                    }
                }
                _ => written[s.index()] = None,
            }
        }
    }
    let mut changed = false;
    for (b, mc) in copies {
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { continue };
        let len = const_len(f, n).unwrap() as i64;
        let Some(s) = slot_of(f, src) else { continue };
        let (Base::Slot(x), k) = decompose(f, src, 0) else { continue };
        let Some(w) = &written[s.index()] else { continue };
        if x != s {
            continue;
        }
        // The written bytes of the copied range, from its start.
        let mut parts: Vec<(i64, i64)> = w.iter().map(|&(a, e)| (a.max(k) - k, e.min(k + len) - k)).filter(|&(a, e)| a < e).collect();
        parts.sort_unstable();
        let mut merged: SmallVec<[(i64, i64); 4]> = SmallVec::new();
        for (a, e) in parts {
            match merged.last_mut() {
                Some(l) if a <= l.1 + NARROW_GAP => l.1 = l.1.max(e),
                _ => merged.push((a, e)),
            }
        }
        let kept: i64 = merged.iter().map(|&(a, e)| e - a).sum();
        if merged.len() > NARROW_PARTS || len - kept < NARROW_MIN_SAVED {
            continue;
        }
        // A range of up to `NARROW_INLINE` bytes becomes loads and stores;
        // a longer one stays a call, and a second call costs what copying
        // a few hundred bytes does.
        let calls = merged.iter().filter(|&&(a, e)| e - a > NARROW_INLINE).count() as i64;
        if calls > 1 && len - kept < NARROW_CALL * (calls - 1) {
            continue;
        }
        let ptr_ty = f.pointer_type();
        let mut new: Vec<Inst> = Vec::new();
        for &(a, e) in &merged {
            let (dp, sp) = if a == 0 {
                (d, src)
            } else {
                let (ci, c) = make_const(f, ptr_ty, a as u128).unwrap();
                let (di, dv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Iadd, args: [d, c] }, ptr_ty);
                let (si, sv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Iadd, args: [src, c] }, ptr_ty);
                new.extend([ci, di, si]);
                (dv, sv)
            };
            let (li, lv) = make_const(f, ptr_ty, (e - a) as u128).unwrap();
            new.push(li);
            new.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Copy, args: [dp, sp, lv] }, &[]));
        }
        let pos = f.block_insts(b).iter().position(|&x| x == mc).unwrap();
        f.blocks[b.index()].insts.splice(pos..pos + 1, new);
        changed = true;
    }
    changed
}

/// Scans of [`merge_slots`] per run: a chain of `k` temporaries needs
/// about `k / 2` of them.
const MERGE_SCANS: usize = 6;
/// Blocks looked at on the paths that leave a merge's region early.
const MERGE_SIDE_BLOCKS: usize = 48;

/// See the module docs ("slot merging").
fn merge_slots(f: &mut Function) -> bool {
    let mut changed = false;
    for _ in 0..MERGE_SCANS {
        if !merge_scan(f, !changed) {
            break;
        }
        changed = true;
    }
    changed
}

/// May `i`, an instruction that is not one of the merged slot's accesses,
/// read or write the range `dl` of slot `ds`? `d_escaped`: something else
/// than this function's own accesses may hold the slot's address by then.
fn touches_slot(f: &Function, i: Inst, ds: StackSlot, dl: &Loc, d_escaped: bool) -> bool {
    let hit = |l: Loc| match l.base {
        Base::Slot(x) => x == ds && l.overlaps(dl, f.ptr_32),
        Base::Sym(_) | Base::Tls(_) => false,
        Base::Val(_) | Base::Unknown => d_escaped,
    };
    match *f.inst(i) {
        InstData::Load { ty, addr, offset, .. } => hit(loc(f, addr, offset as i64, ty.bytes() as u64)),
        InstData::Store { addr, offset, value, .. } => hit(loc(f, addr, offset as i64, f.value_type(value).bytes() as u64)),
        InstData::MemOp { kind, args: [d, s, n] } => {
            let len = const_len(f, n).unwrap_or(u64::MAX);
            hit(loc(f, d, 0, len)) || (kind != MemOpKind::Set && hit(loc(f, s, 0, len)))
        }
        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Return { .. } | InstData::Trap { .. } | InstData::Invoke { .. } => false,
        ref d if d.is_pure() => false,
        _ => {
            // A call that is given the slot, an atomic access to it.
            let mut used = false;
            f.for_each_arg(i, |v| used |= matches!(crate::alias::decompose(f, v, 0).0, Base::Slot(x) if x == ds));
            used || d_escaped
        }
    }
}

/// Per block, the smallest reverse-postorder number among the blocks it
/// can reach (itself included): a block cannot reach one with a smaller
/// number than that. `None` when the fixpoint takes too long.
fn lowest_reachable(cfg: &whizzler_ir::analysis::Cfg, rpo: &[Block], nblocks: usize) -> Option<(Vec<u32>, Vec<u32>)> {
    let mut num = vec![u32::MAX; nblocks];
    for (k, &b) in rpo.iter().enumerate() {
        num[b.index()] = k as u32;
    }
    let mut low = num.clone();
    for _ in 0..16 {
        let mut changed = false;
        for &b in rpo.iter().rev() {
            let mut m = low[b.index()];
            for &s in cfg.succs(b) {
                m = m.min(low[s.index()]);
            }
            if m != low[b.index()] {
                low[b.index()] = m;
                changed = true;
            }
        }
        if !changed {
            return Some((num, low));
        }
    }
    None
}

fn merge_scan(f: &mut Function, untouched: bool) -> bool {
    // The candidates: constant-size copies from a slot into another slot.
    let mut cands: Vec<(Block, u32, Inst)> = Vec::new();
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            if let InstData::MemOp { kind: MemOpKind::Copy, args: [d, s, n] } = *f.inst(i)
                && const_len(f, n).is_some()
                && let (Base::Slot(ss), _) = crate::alias::decompose(f, s, 0)
                && let (Base::Slot(sd), _) = crate::alias::decompose(f, d, 0)
                && ss != sd
            {
                cands.push((b, k as u32, i));
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let (escaped, slot_of) = AliasInfo::shared_slots(f, untouched);
    let ns = f.slots.len();
    let mut is_src = BitSet::new(ns);
    let mut is_dst = BitSet::new(ns);
    let mut any = false;
    for &(_, _, i) in &cands {
        let InstData::MemOp { args: [d, s, _], .. } = *f.inst(i) else { unreachable!() };
        if let (Base::Slot(ss), _) = crate::alias::decompose(f, s, 0)
            && !escaped.contains(ss.index())
        {
            is_src.insert(ss.index());
            any = true;
            if let (Base::Slot(sd), _) = crate::alias::decompose(f, d, 0)
                && escaped.contains(sd.index())
            {
                is_dst.insert(sd.index());
            }
        }
    }
    if !any {
        return false;
    }
    let slot = |f: &Function, v: Value| slot_of.get(f.resolve(v).index()).copied().unwrap_or(StackSlot::INVALID);
    // Every access of the candidate sources (their addresses do not escape:
    // loads, stores, memops and atomics are all there is), and where the
    // address of an escaping destination is used for something else than
    // an access of this function.
    let mut accesses: Vec<Vec<(Block, u32, Inst)>> = vec![Vec::new(); ns];
    let mut esc_sites: Vec<Vec<(Block, u32)>> = vec![Vec::new(); ns];
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let d = f.inst(i);
            match d {
                InstData::StackAddr { .. } | InstData::Iconst { .. } => continue,
                // An address computation.
                InstData::Binary { .. } if slot(f, f.first_result(i)).is_valid() => continue,
                _ => {}
            }
            let mut seen = StackSlot::INVALID;
            f.for_each_arg(i, |v| {
                let s = slot(f, v);
                if !s.is_valid() {
                    return;
                }
                if is_src.contains(s.index()) && s != seen {
                    accesses[s.index()].push((b, k as u32, i));
                    seen = s;
                }
                if is_dst.contains(s.index()) {
                    let address_only = match *d {
                        InstData::Load { .. } => true,
                        InstData::Store { value, .. } => slot(f, value) != s,
                        InstData::MemOp { args, .. } => slot(f, args[2]) != s,
                        _ => false,
                    };
                    if !address_only && esc_sites[s.index()].last() != Some(&(b, k as u32)) {
                        esc_sites[s.index()].push((b, k as u32));
                    }
                }
            });
        }
    }
    let cfg = &ana.cfg;
    let mut reach: Option<Option<(Vec<u32>, Vec<u32>)>> = None;
    let mut dirty = BitSet::new(ns);
    let mut removed: Vec<Inst> = Vec::new();
    let mut merged: SmallVec<[StackSlot; 8]> = SmallVec::new();
    // New address instructions, each to be placed before its user.
    let mut placed: rustc_hash::FxHashMap<Inst, SmallVec<[Inst; 2]>> = rustc_hash::FxHashMap::default();
    let mut touched_blocks: Vec<Block> = Vec::new();
    let mut seen_blocks = BitSet::new(f.blocks.len());
    'cand: for &(b, mpos, mc) in &cands {
        let InstData::MemOp { args: [d, src, n], .. } = *f.inst(mc) else { unreachable!() };
        let len = const_len(f, n).unwrap();
        let sl = loc(f, src, 0, len);
        let dl = loc(f, d, 0, len);
        let (Base::Slot(ss), Base::Slot(ds)) = (sl.base, dl.base) else { continue };
        if !is_src.contains(ss.index()) || dirty.contains(ss.index()) || dirty.contains(ds.index()) {
            continue;
        }
        // The straight-line chain of single predecessors ending at `b`
        // (see `build_in_place`).
        let mut chain: SmallVec<[Block; 8]> = SmallVec::new();
        chain.push(b);
        let mut cur = b;
        while let [p] = cfg.preds(cur) {
            if *p == b || chain.contains(p) || chain.len() > 64 {
                break;
            }
            chain.push(*p);
            cur = *p;
        }
        chain.reverse();
        let last = chain.len() - 1;
        // The other accesses of the source, in execution order: all on the
        // chain, before the copy, inside the copied range.
        let mut accs: SmallVec<[(usize, u32, Inst); 16]> = SmallVec::new();
        for &(ab, ak, ai) in &accesses[ss.index()] {
            if ai == mc {
                continue;
            }
            match chain.iter().position(|&c| c == ab) {
                Some(ci) if ab != b || ak < mpos => accs.push((ci, ak, ai)),
                _ => continue 'cand,
            }
        }
        if accs.is_empty() {
            // Never written: the copy moves uninitialized bytes.
            removed.push(mc);
            dirty.insert(ss.index());
            dirty.insert(ds.index());
            if !touched_blocks.contains(&b) {
                touched_blocks.push(b);
            }
            continue;
        }
        accs.sort_unstable_by_key(|&(ci, k, _)| (ci, k));
        let (first_ci, first_k, _) = accs[0];
        let head = chain[first_ci];
        // The destination's address escapes somewhere. Where that cannot
        // run before the first access (it is not in the region and cannot
        // reach it: typically the code after the copy, and the cleanup
        // that drops the destination), nothing else holds the address
        // while the region runs.
        let mut d_escaped = escaped.contains(ds.index());
        if d_escaped {
            let r = reach.get_or_insert_with(|| lowest_reachable(cfg, ana.rpo(), f.blocks.len()));
            if let Some((num, low)) = r {
                let head_num = num[head.index()];
                // After the copy, in its block: harmless unless the block
                // leads back to the first access.
                let after_copy = cfg.succs(b).iter().all(|s| low[s.index()] > head_num);
                d_escaped = !esc_sites[ds.index()].iter().all(|&(eb, ek)| match chain.iter().position(|&c| c == eb) {
                    Some(ci) if ci >= first_ci => ci == last && ek > mpos && after_copy,
                    _ => low[eb.index()] > head_num,
                });
            }
        }
        // What each access becomes; reads must see bytes written before
        // them on the chain (not what an earlier run of the chain left).
        let rel = |l: &Loc| i32::try_from(dl.off + (l.off - sl.off)).ok();
        // The other operand of a copy into or out of the source.
        let other_ok = |l: Loc| match l.base {
            Base::Slot(x) => x != ss && !(x == ds && l.overlaps(&dl, f.ptr_32)),
            Base::Sym(_) | Base::Tls(_) => true,
            Base::Val(_) | Base::Unknown => !d_escaped,
        };
        let mut writes: SmallVec<[Loc; 16]> = SmallVec::new();
        // (instruction, operand index for a memop, new offset)
        let mut plan: SmallVec<[(Inst, u8, i32); 16]> = SmallVec::new();
        for &(_, _, ai) in &accs {
            match *f.inst(ai) {
                InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
                    if !sl.covers(&l) || !writes.iter().any(|w| w.covers(&l)) {
                        continue 'cand;
                    }
                    let Some(r) = rel(&l) else { continue 'cand };
                    plan.push((ai, 0, r));
                }
                InstData::Store { flags, addr, offset, value } if !flags.contains(MemFlags::VOLATILE) => {
                    let l = loc(f, addr, offset as i64, f.value_type(value).bytes() as u64);
                    if !sl.covers(&l) {
                        continue 'cand;
                    }
                    let Some(r) = rel(&l) else { continue 'cand };
                    writes.push(l);
                    plan.push((ai, 0, r));
                }
                InstData::MemOp { kind, args: [md, ms, mn] } => {
                    let Some(mlen) = const_len(f, mn) else { continue 'cand };
                    let ml = loc(f, md, 0, mlen);
                    if ml.base == sl.base {
                        // Written; the source is somewhere else.
                        if !sl.covers(&ml) || (kind != MemOpKind::Set && !other_ok(loc(f, ms, 0, mlen))) {
                            continue 'cand;
                        }
                        let Some(r) = rel(&ml) else { continue 'cand };
                        writes.push(ml);
                        plan.push((ai, 0, r));
                    } else {
                        // Copied out before the final copy.
                        if kind == MemOpKind::Set {
                            continue 'cand;
                        }
                        let rl = loc(f, ms, 0, mlen);
                        if !sl.covers(&rl) || !writes.iter().any(|w| w.covers(&rl)) || !other_ok(ml) {
                            continue 'cand;
                        }
                        let Some(r) = rel(&rl) else { continue 'cand };
                        plan.push((ai, 1, r));
                    }
                }
                _ => continue 'cand,
            }
        }
        // Nothing else reads or writes the destination range from the
        // first access to the copy...
        let mut next = 0;
        for ci in first_ci..=last {
            let insts = f.block_insts(chain[ci]);
            let from = if ci == first_ci { first_k as usize } else { 0 };
            let to = if ci == last { mpos as usize } else { insts.len() };
            for &i in &insts[from..to] {
                if next < accs.len() && accs[next].2 == i {
                    next += 1;
                    continue;
                }
                if touches_slot(f, i, ds, &dl, d_escaped) {
                    continue 'cand;
                }
            }
        }
        // ...nor on the paths that leave the chain in between, where the
        // destination now holds the bytes written so far: until they come
        // back to the first access (where everything is written again) or
        // leave the function.
        let mut work: SmallVec<[Block; 8]> = SmallVec::new();
        for ci in first_ci..last {
            for &s in cfg.succs(chain[ci]) {
                if s != chain[ci + 1] {
                    work.push(s);
                }
            }
        }
        if !work.is_empty() {
            seen_blocks.clear();
            let mut count = 0;
            while let Some(x) = work.pop() {
                if !seen_blocks.insert(x.index()) {
                    continue;
                }
                count += 1;
                // (A path that hands the destination to someone: what it
                // may do with it afterwards is not followed.)
                if count > MERGE_SIDE_BLOCKS || esc_sites[ds.index()].iter().any(|s| s.0 == x) {
                    continue 'cand;
                }
                let insts = f.block_insts(x);
                let to = if x == head { first_k as usize } else { insts.len() };
                for &i in &insts[..to] {
                    if touches_slot(f, i, ds, &dl, d_escaped) {
                        continue 'cand;
                    }
                }
                if x != head {
                    work.extend(cfg.succs(x).iter().copied());
                }
            }
        }
        // Merge: the accesses go to the destination, the copy disappears.
        for &(ai, operand, r) in &plan {
            let mut addr_at = |f: &mut Function, offset: i32| {
                let ptr_ty = f.pointer_type();
                let (ni, nv) = make_single_result_inst(f, InstData::StackAddr { slot: ds, offset }, ptr_ty);
                placed.entry(ai).or_default().push(ni);
                nv
            };
            match *f.inst(ai) {
                InstData::Load { ty, flags, .. } => {
                    let a = addr_at(f, 0);
                    f.insts[ai.index()] = InstData::Load { ty, flags: flags.without(MemFlags::ALIGNED), addr: a, offset: r };
                }
                InstData::Store { flags, value, .. } => {
                    let a = addr_at(f, 0);
                    f.insts[ai.index()] = InstData::Store { flags: flags.without(MemFlags::ALIGNED), value, addr: a, offset: r };
                }
                InstData::MemOp { kind, mut args } => {
                    args[operand as usize] = addr_at(f, r);
                    f.insts[ai.index()] = InstData::MemOp { kind, args };
                }
                _ => unreachable!(),
            }
        }
        removed.push(mc);
        dirty.insert(ss.index());
        dirty.insert(ds.index());
        merged.push(ss);
        merged.push(ds);
        for &(ci, _, _) in &accs {
            if !touched_blocks.contains(&chain[ci]) {
                touched_blocks.push(chain[ci]);
            }
        }
        if !touched_blocks.contains(&b) {
            touched_blocks.push(b);
        }
    }
    if removed.is_empty() {
        return false;
    }
    // One slot now holds both lifetimes: neither's markers bound it any more.
    crate::util::drop_lifetime_markers(f, |s| merged.contains(&s));
    for b in touched_blocks {
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len() + 8);
        for i in old {
            if removed.contains(&i) {
                continue;
            }
            if let Some(p) = placed.get(&i) {
                new.extend(p.iter().copied());
            }
            new.push(i);
        }
        f.blocks[b.index()].insts = new;
    }
    true
}
