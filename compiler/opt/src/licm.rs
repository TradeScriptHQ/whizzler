//! Loop-invariant code motion.
//!
//! Gives every natural loop a preheader (a block outside the loop whose
//! only successor is the header; created when missing), then hoists, from
//! the innermost loops outwards, every instruction whose operands are all
//! defined outside the loop and which can execute speculatively:
//! * pure instructions (constants themselves stay put: they are copied into
//!   the preheader when a hoisted instruction needs them);
//! * division/remainder by a constant that is neither 0 nor -1;
//! * non-volatile loads marked both `readonly` and `notrap`;
//! * other non-volatile loads when nothing in the loop may write their
//!   bytes (no aliasing store or copy, no call that may touch them) and
//!   reading them in the preheader cannot fault: they are already read
//!   before the loop with no call in between (e.g. a partition's pivot,
//!   with the scratch buffer it writes being a different `noalias` slice),
//!   or they read an argument's dereferenceable bytes
//!   ([`Function::deref_args`]: `self.table`'s pointer in a loop over
//!   `&mut self` that only writes the table's elements);
//! * one in-bounds scalar load from a private stack slot in the header of
//!   a call-free loop, when the loop cannot write its bytes.

use whizzler_ir::analysis::{Cfg, LoopInfo};
use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    licm(f, cx)
}

fn hoistable(f: &Function, d: &InstData) -> bool {
    match *d {
        InstData::Iconst { .. } | InstData::Fconst { .. } => false,
        InstData::Binary { op, args: [_, b] } if op.can_trap() => match iconst_of(f, b) {
            Some((ty, k)) => k != 0 && (!matches!(op, BinaryOp::Sdiv | BinaryOp::Srem) || sign_extend(ty, k) != -1),
            None => false,
        },
        InstData::Load { flags, .. } => {
            flags.contains(MemFlags::READONLY) && flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE)
        }
        _ => d.is_pure(),
    }
}

/// Ensures every loop has a preheader. Returns true if blocks were created.
fn make_preheaders(f: &mut Function, cfg: &Cfg, li: &LoopInfo) -> bool {
    let mut created = false;
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut new_before: FxHashMap<Block, Block> = FxHashMap::default();
    for l in &li.loops {
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let h = l.header;
        let outside: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        if outside.len() == 1 {
            let p = outside[0];
            if let Some(t) = f.terminator(p)
                && matches!(f.inst(t), InstData::Jump { .. })
            {
                continue;
            }
        }
        if outside.is_empty() {
            continue;
        }
        // Create a preheader with the header's param types.
        let ph = f.create_block();
        let tys: SmallVec<[Type; 4]> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
        let params: SmallVec<[Value; 4]> = tys.iter().map(|&t| f.append_block_param(ph, t)).collect();
        for &p in &outside {
            let t = f.terminator(p).unwrap();
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    edge_mut(f, t, e).block = ph;
                }
            }
        }
        let dest = f.block_call(h, &params);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(ph, j);
        new_before.insert(h, ph);
        created = true;
    }
    if created {
        let mut layout = Vec::with_capacity(f.layout.len() + new_before.len());
        for &b in &f.layout {
            if let Some(&ph) = new_before.get(&b) {
                layout.push(ph);
            }
            layout.push(b);
        }
        f.layout = layout;
        crate::util::pipe_fast_mark_cfg_dirty();
    }
    created
}

pub fn licm(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let removed = remove_unreachable_blocks(f);
    let mut ana = crate::util::analyses_loops(f);
    if ana.loop_info().loops.is_empty() {
        return removed;
    }
    let mut changed = removed;
    if make_preheaders(f, &ana.cfg, ana.loop_info()) {
        changed = true;
        ana = crate::util::analyses_loops(f);
    }
    let (cfg, dt, li) = (&ana.cfg, ana.dom_tree(), ana.loop_info());
    let mut iblock = inst_blocks(f);
    // Entry params with their dereferenceable bytes.
    let deref: SmallVec<[(Value, i64); 4]> = match f.entry_block() {
        Some(e) => {
            let params = f.block_params(e);
            f.deref_args.iter().chain(&f.ro_args).filter_map(|&(i, n)| params.get(i as usize).map(|&p| (p, n as i64))).collect()
        }
        None => SmallVec::new(),
    };
    let mut alias: Option<crate::alias::AliasInfo> = None;
    let mut in_loop = BitSet::new(f.blocks.len());
    // Innermost loops first (headers of inner loops come later in RPO).
    for l in li.loops.iter().rev() {
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let h = l.header;
        let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
        if outside.len() != 1 {
            continue;
        }
        let ph = outside[0];
        let invariant = |f: &Function, iblock: &[Block], v: Value| -> bool {
            match f.value_def(v) {
                ValueDef::Param(b, _) => !in_loop.contains(b.index()),
                ValueDef::Result(i, _) => {
                    let b = iblock.get(i.index()).copied().unwrap_or(Block::INVALID);
                    !b.is_valid() || !in_loop.contains(b.index())
                }
                ValueDef::Alias(_) => unreachable!(),
            }
        };
        // Memory the loop may write (for hoisting plain loads).
        let mut writes: SmallVec<[crate::alias::Loc; 8]> = SmallVec::new();
        let mut marked_slots: SmallVec<[StackSlot; 4]> = SmallVec::new();
        let mut opaque = false;
        let mut sync = false;
        let mut has_call = false;
        // A call that may unwind or never returns leaves the loop without a branch.
        let mut leaves = false;
        // Calls that may write memory: each load is asked about them (a
        // callee cannot reach what only a `noalias` argument it was not
        // handed points to: the `&mut W` behind a `&mut &mut W`).
        let mut calls: SmallVec<[Inst; 8]> = SmallVec::new();
        for &b in &l.blocks {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Store { addr, offset, value, .. } => writes.push(crate::alias::loc(f, addr, offset as i64, f.value_type(value).bytes() as u64)),
                    InstData::MemOp { args: [d, _, n], .. } => {
                        let len = iconst_of(f, n).map_or(u64::MAX, |(_, k)| k as u64);
                        writes.push(crate::alias::loc(f, d, 0, len));
                    }
                    ref d @ (InstData::Call { .. } | InstData::CallIndirect { .. }) => {
                        has_call = true;
                        leaves |= match *d {
                            InstData::Call { callee, .. } => cx.may_unwind(callee) || cx.decls.func(callee).noreturn,
                            _ => true,
                        };
                        if crate::fnattr::inst_clobbers(cx, d) {
                            calls.push(i);
                        }
                    }
                    InstData::LifetimeStart { slot } | InstData::LifetimeEnd { slot } => {
                        if !marked_slots.contains(&slot) {
                            marked_slots.push(slot);
                        }
                    }
                    // Writes, and acquire loads / fences that may make other
                    // threads' writes visible.
                    ref d if d.is_sync_barrier() => {
                        sync = true;
                        opaque = true;
                    }
                    ref d if d.writes_memory() => opaque = true,
                    _ => {}
                }
            }
        }
        // Blocks with an edge out of the loop: a block dominating all of
        // them runs whenever the loop is entered, if there are any (a loop
        // with none may leave only through a call, or never) and no call in
        // the loop can leave it by unwinding or never returning.
        let exiting: SmallVec<[Block; 4]> =
            l.blocks.iter().copied().filter(|&b| f.successors(b).iter().any(|s| !in_loop.contains(s.index()))).collect();
        // A `readonly notrap` load cannot fault where it is, which may be
        // only because a test before it found its pointer valid (a vtable
        // entry behind `Option<&dyn T>`, `None` passing a null vtable).
        // It moves to the preheader only when nothing in the loop decides
        // whether it runs, or when it reads the function's own arguments
        // (`scoped`, for the whole call) or constant data.
        let anywhere = |f: &Function, i: Inst, b: Block| -> bool {
            let InstData::Load { flags, addr, offset, .. } = *f.inst(i) else { return true };
            if flags.contains(MemFlags::SCOPED) || (!sync && !leaves && !exiting.is_empty() && exiting.iter().all(|&e| dt.dominates(b, e))) {
                return true;
            }
            matches!(crate::alias::decompose(f, addr, offset as i64).0, crate::alias::Base::Sym(_) | crate::alias::Base::Slot(_))
        };
        // A wide dispatch in a lookup loop executes only one arm. Hoisting
        // every arm's field loads adds work even on a one-iteration hit and
        // keeps all variants live together, increasing register pressure.
        let mut dispatch_arms = Vec::new();
        for &block in &l.blocks {
            if let Some(term) = f.terminator(block)
                && matches!(f.inst(term), InstData::Switch { .. })
            {
                let mut successors = f.successors(block);
                successors.sort_unstable();
                successors.dedup();
                if successors.len() >= 4 {
                    dispatch_arms.extend(successors.into_iter().filter(|s| in_loop.contains(s.index()) && cfg.preds(*s).len() == 1));
                }
            }
        }
        let mut hoisted: Vec<Inst> = Vec::new();
        let mut const_copies: FxHashMap<Value, Value> = FxHashMap::default();
        let mut hoisted_set = BitSet::new(f.insts.len());
        // Keep at most one additional stack value live around a loop and
        // avoid adding liveness across a call.
        let mut stack_hoisted = false;
        let blocks: Vec<Block> = dt.rpo.iter().copied().filter(|b| in_loop.contains(b.index())).collect();
        for &b in &blocks {
            let n = f.blocks[b.index()].insts.len();
            for k in 0..n.saturating_sub(1) {
                let i = f.blocks[b.index()].insts[k];
                let d = *f.inst(i);
                let is_load = matches!(d, InstData::Load { .. });
                if is_load && dispatch_arms.iter().any(|&arm| dt.dominates(arm, b))
                    && !exiting.iter().all(|&e| dt.dominates(b, e)) {
                    continue;
                }
                if let InstData::Load { ty, addr, offset, .. } = d
                    && !marked_slots.is_empty()
                {
                    let l = crate::alias::loc(f, addr, offset as i64, ty.bytes() as u64);
                    let crosses_marker = match l.base {
                        crate::alias::Base::Slot(s) => marked_slots.contains(&s),
                        crate::alias::Base::Sym(_) | crate::alias::Base::Tls(_) => false,
                        crate::alias::Base::Val(_) | crate::alias::Base::Unknown => {
                            let a = alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
                            marked_slots.iter().any(|&s| {
                                a.may_alias(&crate::alias::Loc { base: crate::alias::Base::Slot(s), off: 0, size: u64::MAX }, &l)
                            })
                        }
                    };
                    if crosses_marker {
                        continue;
                    }
                }
                let stack_proof = if hoistable(f, &d) && anywhere(f, i, b) {
                    false
                } else if let InstData::Load { ty, flags, addr, offset } = d {
                    if flags.contains(MemFlags::VOLATILE) || opaque || writes.len() > 64 || calls.len() > 16 {
                        continue;
                    }
                    if !invariant(f, &iblock, addr) && const_of(f, addr).is_none() {
                        continue;
                    }
                    let l = crate::alias::loc(f, addr, offset as i64, ty.bytes() as u64);
                    // Reject loads that obviously overlap a same-base write or fail the
                    // speculation / slot-alignment checks before computing full AliasInfo.
                    if writes.iter().any(|w| w.base == l.base && w.base != crate::alias::Base::Unknown && w.overlaps(&l, f.ptr_32)) {
                        continue;
                    }
                    let in_arg = matches!(l.base, crate::alias::Base::Val(v) if !ty.is_vector()
                        && deref.iter().any(|&(p, n)| p == v && l.off >= 0 && l.off <= n - ty.bytes() as i64));
                    let need_stack_proof = if in_arg || crate::ifconv::loaded_before_in(f, cfg, dt, i, ph) {
                        false
                    } else {
                        if b != h || has_call || stack_hoisted {
                            continue;
                        }
                        let crate::alias::Base::Slot(s) = l.base else { continue };
                        let slot = &f.slots[s.index()];
                        let size = i64::from(ty.bytes());
                        let aligned = !flags.contains(MemFlags::ALIGNED)
                            || (slot.align >= ty.bytes() && l.off % size == 0);
                        if size > 8 || !aligned || l.off < 0 || l.off > i64::from(slot.size) - size {
                            continue;
                        }
                        true
                    };
                    if !writes.is_empty() || !calls.is_empty() {
                        let a = alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
                        if writes.iter().any(|w| a.may_alias(w, &l)) || calls.iter().any(|&c| a.call_may_write(f, cx, c, &l)) {
                            continue;
                        }
                        if need_stack_proof && !a.is_private(l.base) {
                            continue;
                        }
                    } else if need_stack_proof {
                        let a = alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
                        if !a.is_private(l.base) {
                            continue;
                        }
                    }
                    need_stack_proof
                } else {
                    continue;
                };
                let mut ok = true;
                let mut consts: SmallVec<[Value; 2]> = SmallVec::new();
                f.for_each_arg(i, |v| {
                    if invariant(f, &iblock, v) {
                        return;
                    }
                    if const_of(f, v).is_some() {
                        consts.push(v);
                    } else {
                        ok = false;
                    }
                });
                if !ok {
                    continue;
                }
                // Copy in-loop constants into the preheader.
                for c in consts {
                    if const_copies.contains_key(&c) {
                        continue;
                    }
                    let cd = *f.value_inst_data(c).unwrap();
                    let ty = f.value_type(c);
                    let (ci, cv) = make_single_result_inst(f, cd, ty);
                    if iblock.len() <= ci.index() {
                        iblock.resize(ci.index() + 1, Block::INVALID);
                    }
                    iblock[ci.index()] = ph;
                    hoisted.push(ci);
                    const_copies.insert(c, cv);
                }
                if !const_copies.is_empty() {
                    f.map_args(i, |v| const_copies.get(&v).copied().unwrap_or(v));
                }
                // A load moved ahead of a loop's exits or traps loses any
                // promise about the validity of a Rust bool at that point.
                if is_load && (stack_proof || !exiting.iter().all(|&e| dt.dominates(b, e))) {
                    crate::util::drop_speculation_unsafe_flags(f, &[i]);
                }
                iblock[i.index()] = ph;
                hoisted_set.insert(i.index());
                hoisted.push(i);
                stack_hoisted |= stack_proof;
            }
        }
        if hoisted.is_empty() {
            continue;
        }
        changed = true;
        for &b in &blocks {
            f.blocks[b.index()].insts.retain(|i| !hoisted_set.contains(i.index()));
        }
        let insts = &mut f.blocks[ph.index()].insts;
        let term = insts.pop().unwrap();
        insts.extend(hoisted);
        insts.push(term);
    }
    changed
}
