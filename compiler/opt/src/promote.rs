//! Loop scalar promotion: a memory location that a loop keeps loading and
//! storing becomes a register for the length of the loop.
//!
//! ```text
//! p: jump h(0)                         p: v0 = load a+8
//! h(i): x = load a+8                      jump h(0, v0)
//!       store x ^ i, a+8        =>     h(i, x): ...
//!       c = icmp ...                        c = icmp ...
//!       brif c, h(i + 1), e                 brif c, h(i + 1, x ^ i), e'
//!                                      e': store x ^ i, a+8
//!                                          jump e
//! ```
//! `acc ^= f(i)` through `&mut acc` (a closure's capture once its call is
//! inlined, a struct field behind `&mut self`) otherwise waits on the store
//! of the turn before at every turn.
//!
//! A location `(base, offset, type)` with an address made outside the loop
//! is promoted when:
//! * the loop has one preheader (ending in a jump to the header), and no
//!   unwinding call, `invoke`, atomic or fence;
//! * every access of the loop that may touch the location's bytes is a
//!   plain (not volatile) load or store of exactly that location and type,
//!   and no call of the loop may read or write it ([`AliasInfo`]);
//! * a store of the location runs on every path from the header to each
//!   exit (so the store added on the exit edge writes only where the loop
//!   would have written: never to memory the loop only reads, nor when the
//!   loop leaves before its first store);
//! * if a load may read the value the location had before the loop, that
//!   value is loaded in the preheader, which must not fault there: a stack
//!   slot or a dereferenceable argument in bounds, a location the code
//!   before the loop already loaded, or one the loop accesses before any
//!   call or trap on every turn of an innermost loop (a loop that runs at
//!   least once, since the stores run before every exit). Otherwise the
//!   value entering the loop is never read and is a zero.
//!
//! The value is threaded through block params of the loop's blocks, loads
//! become the value, stores update it, and each edge leaving the loop
//! stores it (in a block of its own unless the exit has no other
//! predecessor).

use whizzler_ir::analysis::{Cfg, DomTree, Loop, LoopInfo};
use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose, loc};
use crate::util::*;

/// Promotions per run (each recomputes the analyses).
const MAX_PROMOTIONS: usize = 8;
/// Memory instructions of a loop that are checked against a location.
const MAX_MEM: usize = 256;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    for _ in 0..MAX_PROMOTIONS {
        if !promote_one(f, cx) {
            break;
        }
        changed = true;
    }
    changed
}

/// What a promotion does.
struct Plan {
    base: Base,
    off: i32,
    ty: Type,
    /// The loads and stores that go away.
    accesses: SmallVec<[Inst; 8]>,
    /// Whether the value entering the loop is read (and so loaded).
    load_init: bool,
    /// The init load cannot fault where it is placed (in bounds of a slot
    /// or a dereferenceable argument).
    init_notrap: bool,
    load_flags: MemFlags,
    store_flags: MemFlags,
}

fn promote_one(f: &mut Function, cx: &PassCtx) -> bool {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dom_tree(), ana.loop_info());
    if li.loops.is_empty() {
        return false;
    }
    let mut alias: Option<AliasInfo> = None;
    let mut iblock: Option<Vec<Block>> = None;
    let mut in_loop = BitSet::new(f.blocks.len());
    // Innermost loops first: what they store on exit is then in the loop
    // around them, which may promote it again.
    for l in li.loops.iter().rev() {
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let Some(ph) = preheader(f, cfg, l, &in_loop) else { continue };
        let Some((mem, marked_slots)) = memory_insts(f, cx, l) else { continue };
        // Candidates: the locations stored with an address made outside.
        let mut cands: SmallVec<[(Base, i64, Type); 4]> = SmallVec::new();
        for &i in &mem {
            let InstData::Store { flags, value, addr, offset } = *f.inst(i) else { continue };
            let ty = f.value_type(value);
            if flags.contains(MemFlags::VOLATILE) || ty.is_vector() || !(ty.is_int() || ty.is_float()) {
                continue;
            }
            let (base, off) = decompose(f, addr, i64::from(offset));
            let invariant = match base {
                Base::Val(v) => {
                    let ib = iblock.get_or_insert_with(|| inst_blocks(f));
                    defined_outside(f, ib, v, &in_loop)
                }
                Base::Slot(_) | Base::Sym(_) => true,
                Base::Tls(_) | Base::Unknown => false,
            };
            if invariant && i32::try_from(off).is_ok() && !cands.contains(&(base, off, ty)) {
                cands.push((base, off, ty));
            }
        }
        for (base, off, ty) in cands {
            let a = alias.get_or_insert_with(|| AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
            if let Some(plan) = check(f, cx, cfg, dt, li, l, &in_loop, ph, &mem, &marked_slots, a, base, off, ty) {
                apply(f, cfg, dt, l, &in_loop, ph, &plan);
                return true;
            }
        }
    }
    false
}

/// The loop's only predecessor outside it, if it ends in a jump to the
/// header, and no other block of the loop is entered from outside.
fn preheader(f: &Function, cfg: &Cfg, l: &Loop, in_loop: &BitSet) -> Option<Block> {
    let mut outside = cfg.preds(l.header).iter().copied().filter(|p| !in_loop.contains(p.index()));
    let ph = outside.next()?;
    if outside.any(|p| p != ph) {
        return None;
    }
    let t = f.terminator(ph)?;
    if !matches!(*f.inst(t), InstData::Jump { dest } if dest.block == l.header) {
        return None;
    }
    let entered_elsewhere = l.blocks.iter().any(|&b| b != l.header && cfg.preds(b).iter().any(|p| !in_loop.contains(p.index())));
    (!entered_elsewhere).then_some(ph)
}

/// The loop's loads, stores, copies and calls, or `None` if something in
/// it rules out promotion altogether: an unwinding call or `invoke` (the
/// unwind edge would leave without the store), an atomic or a fence (other
/// threads may read the location in between), another memory access.
fn memory_insts(f: &Function, cx: &PassCtx, l: &Loop) -> Option<(Vec<Inst>, SmallVec<[StackSlot; 4]>)> {
    let mut mem = Vec::new();
    let mut marked_slots: SmallVec<[StackSlot; 4]> = SmallVec::new();
    for &b in &l.blocks {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { .. } | InstData::Store { .. } | InstData::MemOp { .. } => mem.push(i),
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    if cx.call_may_unwind(f, i) {
                        return None;
                    }
                    mem.push(i);
                }
                InstData::Invoke { .. } => return None,
                InstData::LifetimeStart { slot } | InstData::LifetimeEnd { slot } => {
                    if !marked_slots.contains(&slot) {
                        marked_slots.push(slot);
                    }
                }
                ref d if d.reads_memory() || d.writes_memory() => return None,
                _ => {}
            }
        }
    }
    (mem.len() <= MAX_MEM).then_some((mem, marked_slots))
}

fn defined_outside(f: &Function, iblock: &[Block], v: Value, in_loop: &BitSet) -> bool {
    match f.value_def(v) {
        ValueDef::Param(b, _) => !in_loop.contains(b.index()),
        ValueDef::Result(i, _) => iblock.get(i.index()).is_none_or(|b| !b.is_valid() || !in_loop.contains(b.index())),
        ValueDef::Alias(_) => false,
    }
}

fn mem_loc(f: &Function, i: Inst) -> Option<(Loc, Type)> {
    match *f.inst(i) {
        InstData::Load { ty, addr, offset, .. } => Some((loc(f, addr, i64::from(offset), u64::from(ty.bytes())), ty)),
        InstData::Store { value, addr, offset, .. } => {
            let ty = f.value_type(value);
            Some((loc(f, addr, i64::from(offset), u64::from(ty.bytes())), ty))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn check(
    f: &Function,
    cx: &PassCtx,
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    l: &Loop,
    in_loop: &BitSet,
    ph: Block,
    mem: &[Inst],
    marked_slots: &[StackSlot],
    a: &AliasInfo,
    base: Base,
    off: i64,
    ty: Type,
) -> Option<Plan> {
    let size = u64::from(ty.bytes());
    let target = Loc { base, off, size };
    // Never hoist a load before a slot's `lifetime_start` or sink a store past its `lifetime_end`.
    for &slot in marked_slots {
        if base == Base::Slot(slot)
            || a.may_alias(&Loc { base: Base::Slot(slot), off: 0, size: u64::MAX }, &target)
        {
            return None;
        }
    }
    let mut accesses: SmallVec<[Inst; 8]> = SmallVec::new();
    let mut load_flags = MemFlags(!0);
    let mut store_flags = MemFlags(!0);
    let mut any_load = false;
    for &i in mem {
        if let Some((l2, t2)) = mem_loc(f, i) {
            if l2 == target && t2 == ty {
                let (InstData::Load { flags, .. } | InstData::Store { flags, .. }) = *f.inst(i) else { unreachable!() };
                // A `readonly` load promises nothing writes the location.
                if flags.contains(MemFlags::VOLATILE) || flags.contains(MemFlags::READONLY) {
                    return None;
                }
                if matches!(f.inst(i), InstData::Load { .. }) {
                    any_load = true;
                    load_flags = MemFlags(load_flags.0 & flags.0);
                } else {
                    store_flags = MemFlags(store_flags.0 & flags.0);
                }
                accesses.push(i);
            } else if a.may_alias(&l2, &target) {
                return None;
            }
            continue;
        }
        match *f.inst(i) {
            InstData::MemOp { kind, args: [d, s, n] } => {
                let len = iconst_of(f, n).map_or(u64::MAX, |(_, k)| k as u64);
                if a.may_alias(&loc(f, d, 0, len), &target) || (kind != MemOpKind::Set && a.may_alias(&loc(f, s, 0, len), &target)) {
                    return None;
                }
            }
            _ => {
                if a.call_may_read(f, cx, i, &target) || a.call_may_write(f, cx, i, &target) {
                    return None;
                }
            }
        }
    }
    // Which loads may read the value from before the loop, and whether each
    // exit is behind a store: the value "since the header" is the entry
    // value until a store, iterated over the loop's edges.
    let blocks: SmallVec<[Block; 16]> = dt.rpo.iter().copied().filter(|b| in_loop.contains(b.index())).collect();
    let is_access = |i: Inst| accesses.contains(&i);
    let mut out_init: FxHashMap<Block, bool> = blocks.iter().map(|&b| (b, false)).collect();
    let mut load_init = false;
    loop {
        let mut grew = false;
        for &b in &blocks {
            let mut init = b == l.header || cfg.preds(b).iter().any(|p| in_loop.contains(p.index()) && out_init[p]);
            for &i in f.block_insts(b) {
                if !is_access(i) {
                    continue;
                }
                match f.inst(i) {
                    InstData::Load { .. } => load_init |= init,
                    _ => init = false,
                }
            }
            if init && !out_init[&b] {
                out_init.insert(b, true);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let exiting: SmallVec<[Block; 4]> = blocks.iter().copied().filter(|&b| f.successors(b).iter().any(|s| !in_loop.contains(s.index()))).collect();
    if exiting.is_empty() || exiting.iter().any(|e| out_init[e]) {
        return None;
    }
    let mut init_notrap = false;
    if load_init {
        debug_assert!(any_load);
        let in_bounds = |n: i64| off >= 0 && off + size as i64 <= n;
        init_notrap = match base {
            Base::Slot(s) => in_bounds(i64::from(f.slots[s.index()].size)),
            Base::Val(v) => {
                let params = f.entry_block().map(|e| f.block_params(e)).unwrap_or(&[]);
                f.deref_args.iter().chain(&f.ro_args).any(|&(k, n)| params.get(k as usize) == Some(&v) && in_bounds(i64::from(n)))
            }
            _ => false,
        };
        let safe = init_notrap
            || accesses.iter().any(|&i| matches!(f.inst(i), InstData::Load { .. }) && crate::ifconv::loaded_before_in(f, cfg, dt, i, ph))
            || accessed_every_turn(f, cfg, dt, li, l, in_loop, &exiting, &accesses);
        if !safe {
            return None;
        }
    }
    Some(Plan { base, off: off as i32, ty, accesses, load_init, init_notrap, load_flags, store_flags })
}

/// Whether the loop, once entered, reaches one of `accesses` before it can
/// leave, call anything or trap: an access in a block that dominates every
/// exit and latch of an innermost loop (where nothing cycles without the
/// header), with nothing that may not continue on the way to it.
#[allow(clippy::too_many_arguments)]
fn accessed_every_turn(f: &Function, cfg: &Cfg, dt: &DomTree, li: &LoopInfo, l: &Loop, in_loop: &BitSet, exiting: &[Block], accesses: &[Inst]) -> bool {
    if li.loops.iter().any(|o| o.header != l.header && in_loop.contains(o.header.index())) {
        return false;
    }
    let latches: SmallVec<[Block; 2]> = cfg.preds(l.header).iter().copied().filter(|p| in_loop.contains(p.index())).collect();
    let stops = |i: Inst| match *f.inst(i) {
        InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::Trap { .. } => true,
        InstData::Binary { op, .. } => op.can_trap(),
        _ => false,
    };
    for &b in &l.blocks {
        let insts = f.block_insts(b);
        let Some(k) = insts.iter().position(|i| accesses.contains(i)) else { continue };
        if !exiting.iter().chain(&latches).all(|&e| dt.dominates(b, e)) {
            continue;
        }
        // What runs before it on the first turn: its block up to it, and
        // the blocks it does not dominate.
        let before = insts[..k].iter().any(|&i| stops(i))
            || l.blocks.iter().any(|&o| o != b && !dt.dominates(b, o) && f.block_insts(o).iter().any(|&i| stops(i)));
        if !before {
            return true;
        }
    }
    false
}

fn apply(f: &mut Function, cfg: &Cfg, dt: &DomTree, l: &Loop, in_loop: &BitSet, ph: Block, plan: &Plan) {
    let ty = plan.ty;
    let ptr = f.pointer_type();
    // The address, in the preheader.
    let mut pre: SmallVec<[Inst; 3]> = SmallVec::new();
    let addr = match plan.base {
        Base::Val(v) => v,
        Base::Slot(slot) => {
            let (i, v) = make_single_result_inst(f, InstData::StackAddr { slot, offset: 0 }, ptr);
            pre.push(i);
            v
        }
        Base::Sym(sym) => {
            let (i, v) = make_single_result_inst(f, InstData::SymbolAddr { sym, offset: 0 }, ptr);
            pre.push(i);
            v
        }
        Base::Tls(_) | Base::Unknown => unreachable!(),
    };
    let init = if plan.load_init {
        let mut flags = plan.load_flags.without(MemFlags::BOOL);
        if plan.init_notrap {
            flags = MemFlags(flags.0 | MemFlags::NOTRAP.0);
        }
        let (i, v) = make_single_result_inst(f, InstData::Load { ty, flags, addr, offset: plan.off }, ty);
        pre.push(i);
        v
    } else {
        // Never read: the loop stores before every load and exit.
        let d = if ty.is_float() { InstData::Fconst { ty, bits: 0 } } else { InstData::Iconst { ty, imm: 0 } };
        let (i, v) = make_single_result_inst(f, d, ty);
        pre.push(i);
        v
    };
    {
        let insts = &mut f.blocks[ph.index()].insts;
        let term = insts.pop().unwrap();
        insts.extend(pre);
        insts.push(term);
    }
    let h = l.header;
    let hp = f.append_block_param(h, ty);
    let t = f.terminator(ph).unwrap();
    append_edge_arg(f, t, 0, init);
    // The value at the start and end of each block.
    let blocks: Vec<Block> = dt.rpo.iter().copied().filter(|b| in_loop.contains(b.index())).collect();
    let mut out: FxHashMap<Block, Value> = FxHashMap::default();
    let mut joins: Vec<Block> = vec![h];
    let mut dead: Vec<Inst> = Vec::new();
    for &b in &blocks {
        let mut cur = if b == h {
            hp
        } else {
            let mut preds: SmallVec<[Block; 4]> = cfg.preds(b).iter().copied().collect();
            preds.sort_unstable();
            preds.dedup();
            match (preds.len(), preds.first().and_then(|p| out.get(p))) {
                (1, Some(&v)) => v,
                _ => {
                    joins.push(b);
                    f.append_block_param(b, ty)
                }
            }
        };
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            if !plan.accesses.contains(&i) {
                continue;
            }
            match *f.inst(i) {
                InstData::Load { .. } => {
                    let r = f.first_result(i);
                    f.replace_uses(r, cur);
                }
                InstData::Store { value, .. } => cur = f.resolve(value),
                _ => unreachable!(),
            }
            dead.push(i);
        }
        out.insert(b, cur);
    }
    // Edges into the joins (the header's from the preheader is done).
    for &b in &joins {
        let mut preds: SmallVec<[Block; 4]> = cfg.preds(b).iter().copied().filter(|p| in_loop.contains(p.index())).collect();
        preds.sort_unstable();
        preds.dedup();
        for p in preds {
            let t = f.terminator(p).unwrap();
            let v = out[&p];
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == b {
                    append_edge_arg(f, t, e, v);
                }
            }
        }
    }
    // A store on every edge out of the loop: at the start of an exit only
    // this edge enters, else in a block of its own on the edge.
    let mut incoming: FxHashMap<Block, usize> = FxHashMap::default();
    let mut exits: Vec<(Block, Inst, usize, Block)> = Vec::new();
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..num_edges(f, t) {
            let x = edge(f, t, e).block;
            *incoming.entry(x).or_default() += 1;
            if in_loop.contains(b.index()) && !in_loop.contains(x.index()) {
                exits.push((b, t, e, x));
            }
        }
    }
    let mut new_blocks = false;
    for (b, t, e, x) in exits {
        let si = f.make_inst(InstData::Store { flags: plan.store_flags, value: out[&b], addr, offset: plan.off }, &[]);
        if incoming[&x] == 1 {
            f.blocks[x.index()].insts.insert(0, si);
            continue;
        }
        let n = f.create_block();
        let tys: SmallVec<[Type; 4]> = f.block_params(x).iter().map(|&p| f.value_type(p)).collect();
        let params: SmallVec<[Value; 4]> = tys.iter().map(|&t| f.append_block_param(n, t)).collect();
        let old = edge(f, t, e);
        let args: SmallVec<[Value; 4]> = f.list(old.args).iter().copied().collect();
        let dest = f.block_call(x, &params);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(n, si);
        f.append_inst(n, j);
        *edge_mut(f, t, e) = f.block_call(n, &args);
        let at = f.layout.iter().position(|&o| o == b).map_or(f.layout.len(), |p| p + 1);
        f.layout.insert(at, n);
        new_blocks = true;
    }
    for &b in &blocks {
        f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
    }
    // The loads' results are aliases of the promoted value now. Passes hand
    // over operands with no alias left: `compact` in the pipeline relies on
    // it and would map an aliased operand to no value.
    resolve_aliases(f);
    if new_blocks {
        pipe_fast_mark_cfg_dirty();
    }
}

/// Adds `v` at the end of the arguments of edge `e` of `term`.
fn append_edge_arg(f: &mut Function, term: Inst, e: usize, v: Value) {
    let bc = edge(f, term, e);
    let mut args: SmallVec<[Value; 8]> = f.list(bc.args).iter().copied().collect();
    args.push(v);
    *edge_mut(f, term, e) = f.block_call(bc.block, &args);
}
