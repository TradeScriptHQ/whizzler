//! Scalar replacement of aggregates + mem2reg.
//!
//! A stack slot is promoted when every use of its address (through constant
//! offsets) is a non-volatile load or store address, or a `memcpy`/`memmove`/
//! `memset` operand with a small constant length. Memory operations touching
//! such slots are first expanded into loads/stores, chunked along the field
//! boundaries of the slots involved. Accesses are then partitioned into
//! fields: identical `(offset, size)` accesses form a field of that type
//! (int/float punning via `bitcast`); overlapping accesses of different sizes
//! form an integer field (≤ 8 bytes) accessed with shifts/masks
//! (little-endian). An overlap too wide to represent stays in memory.
//! Each representable field becomes an SSA variable: block params are
//! placed at the iterated dominance frontier of its stores, pruned by
//! liveness, and uses are renamed in one dominator-tree walk. Reads of
//! never-written bytes produce zero.

use std::collections::VecDeque;

use whizzler_ir::analysis::{Cfg, DomTree};
use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    let (mut a, mut has_der, has_const_copy, mut all_reachable) = crate::slotfwd::run_with_info(f, cx);
    let c = if has_const_copy && crate::slotfwd::const_copies(f, cx) {
        let (a2, hd2, _, ar2) = crate::slotfwd::run_with_info(f, cx);
        a |= a2;
        has_der = hd2;
        all_reachable = ar2;
        true
    } else {
        false
    };
    if !has_der && all_reachable {
        let mut relaxed = false;
        for slot in &mut f.slots {
            if slot.align > 16 {
                slot.align = 16;
                relaxed = true;
            }
        }
        return a | c | relaxed;
    }
    sroa(f) | a | c
}

const MAX_MEMOP_EXPAND: u64 = 128;
/// Copies and fills of up to this many bytes are expanded on wasm32 even
/// for slots that are only copied (see [`expand_memops`]): one `i64` load
/// and store.
const WASM_MEMOP_INLINE: u128 = 8;
/// Field stores on the edges entering escaped regions (accesses x edges,
/// over the slots promoted outside their escaped region) a function may
/// have, in all and per instruction, before the slots that need more than
/// `MAX_SLOT_STORE_BACKS` stay in memory.
const MAX_STORE_BACKS: usize = 4096;
const MAX_STORE_BACKS_PER_INST: usize = 16;

/// Block params are indexed by `u16`: each promoted variable may add one
/// param to a join block, so the promoted variables of a function plus the
/// params a block already has must stay within the `u16::MAX + 1` indices
/// `u16` can address. Past that, the remaining slots stay in memory.
fn fits_param_budget(existing_max: usize, promoted: usize, new: usize) -> bool {
    const MAX_PARAMS: usize = u16::MAX as usize + 1;
    existing_max
        .checked_add(promoted)
        .and_then(|n| n.checked_add(new))
        .is_some_and(|n| n <= MAX_PARAMS)
}

const MAX_SLOT_STORE_BACKS: usize = 32;
/// Field stores on the unwind edges entering a slot's escaped region (the
/// same bound, over the edges that lead to cleanup code) a slot may need
/// before it stays in memory, whatever the function's budget. A local
/// that the cleanup code drops through a call escapes there only: with
/// `n` calls that may unwind while it is live, promoting it stores every
/// field on `n` edges, in code that runs when a panic unwinds, and keeps
/// the fields alive up to each of those calls. carnet's perf bench had
/// 111 000 stores in its cleanup code, a fifth of it: with this limit
/// its `__text` is 5.2% smaller for as many instructions retired, and
/// syn's with `panic=unwind` 5.7% smaller for 0.6% more. Below the limit
/// are the `String`s and `Vec`s that nine or ten calls may unwind past
/// (three fields, 27 to 30 stores): promoted, their drop on the normal
/// path folds, and with a limit of 24 carnet's code is 2.8% larger than
/// with 32. Nothing changes without `panic=unwind`.
const MAX_PAD_STORE_BACKS: usize = 32;

/// Field stores on the edges into escaped regions a function has before
/// the edges that store the same share them (see [`insert_store_backs`]).
/// Many slots that are each below the limits above add up.
const MAX_PRIVATE_STORE_BACKS: usize = 32;

#[derive(Copy, Clone, Debug)]
struct Access {
    inst: Inst,
    block: Block,
    off: i64,
    ty: Type,
    store: bool,
}

#[derive(Default)]
struct SlotUses {
    /// Not promotable at all (volatile or out-of-bounds accesses).
    bad: bool,
    /// Blocks where the address escapes. Everything reachable from them
    /// (the "escaped region") keeps using memory; the rest is promoted and
    /// the values are stored back on edges entering the escaped region.
    escapes: SmallVec<[Block; 2]>,
    accesses: SmallVec<[Access; 4]>,
    memops: Vec<(Inst, Block)>,
}

impl SlotUses {
    fn escape(&mut self, b: Block) {
        if !self.escapes.contains(&b) {
            self.escapes.push(b);
        }
    }
}

struct Analysis {
    slots: Vec<SlotUses>,
    /// (slot, offset) each derived address value points to.
    derived: Vec<(StackSlot, i64)>,
    /// Whether an operand seen is an alias (every operand of the reachable
    /// instructions goes through [`Analysis::derived`]).
    alias_args: std::cell::Cell<bool>,
}

impl Analysis {
    #[inline(always)]
    fn derived(&self, f: &Function, v: Value) -> Option<(StackSlot, i64)> {
        self.derived_of::<false>(f, v)
    }

    #[inline(always)]
    fn derived_of<const RESOLVED: bool>(&self, f: &Function, v: Value) -> Option<(StackSlot, i64)> {
        let r = if RESOLVED {
            v
        } else {
            let r = f.resolve(v);
            if r != v {
                self.alias_args.set(true);
            }
            r
        };
        let d = self.derived[r.index()];
        d.0.is_valid().then_some(d)
    }
}

fn analyze(f: &Function, rpo: &[Block], derived: Vec<(StackSlot, i64)>) -> Analysis {
    if crate::util::pipe_operands_resolved(f) {
        analyze_inner::<true>(f, rpo, derived)
    } else {
        analyze_inner::<false>(f, rpo, derived)
    }
}

fn analyze_inner<const RESOLVED: bool>(f: &Function, rpo: &[Block], mut derived: Vec<(StackSlot, i64)>) -> Analysis {
    derived.clear();
    derived.resize(f.values.len(), (StackSlot::INVALID, 0));
    let mut a = Analysis {
        slots: (0..f.slots.len()).map(|_| SlotUses::default()).collect(),
        derived,
        alias_args: std::cell::Cell::new(false),
    };
    let mut has_der = false;
    for &b in rpo {
        for &i in f.block_insts(b) {
            let bad = |a: &mut Analysis, v: Value| {
                if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v) {
                    a.slots[s.index()].escape(b);
                }
            };
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::Trap { .. } => {}
                InstData::StackAddr { slot, offset } => {
                    a.derived[f.first_result(i).index()] = (slot, offset as i64);
                    has_der = true;
                }
                _ if RESOLVED && !has_der => {}
                // `nonnull(addr)` is the same address.
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    if let Some(d) = a.derived_of::<RESOLVED>(f, arg) {
                        a.derived[f.first_result(i).index()] = d;
                    }
                }
                InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args: [x, y] } => {
                    let r = f.first_result(i);
                    let (dx, dy) = (a.derived_of::<RESOLVED>(f, x), a.derived_of::<RESOLVED>(f, y));
                    match (dx, dy) {
                        (None, None) => {}
                        (Some((s, o)), None) if let Some((_, k)) = iconst_of(f, y) => {
                            let k = k as u64 as i64;
                            a.derived[r.index()] = (s, if op == BinaryOp::Iadd { o.wrapping_add(k) } else { o.wrapping_sub(k) });
                        }
                        (None, Some((s, o))) if op == BinaryOp::Iadd && let Some((_, k)) = iconst_of(f, x) => {
                            a.derived[r.index()] = (s, o.wrapping_add(k as u64 as i64));
                        }
                        _ => {
                            for (s, _) in [dx, dy].into_iter().flatten() {
                                a.slots[s.index()].escape(b);
                            }
                        }
                    }
                }
                InstData::Load { ty, flags, addr, offset } => {
                    if let Some((s, o)) = a.derived_of::<RESOLVED>(f, addr) {
                        let su = &mut a.slots[s.index()];
                        if flags.contains(MemFlags::VOLATILE) {
                            su.bad = true;
                        } else {
                            su.accesses.push(Access { inst: i, block: b, off: o.wrapping_add(offset as i64), ty, store: false });
                        }
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    bad(&mut a, value);
                    if let Some((s, o)) = a.derived_of::<RESOLVED>(f, addr) {
                        let ty = f.value_type(value);
                        let su = &mut a.slots[s.index()];
                        if flags.contains(MemFlags::VOLATILE) {
                            su.bad = true;
                        } else {
                            su.accesses.push(Access { inst: i, block: b, off: o.wrapping_add(offset as i64), ty, store: true });
                        }
                    }
                }
                InstData::MemOp { kind, args: [dst, src, len] } => {
                    bad(&mut a, len);
                    let small = iconst_of(f, len).is_some_and(|(_, k)| k as u64 <= MAX_MEMOP_EXPAND);
                    let mut sides: SmallVec<[Value; 2]> = SmallVec::new();
                    sides.push(dst);
                    if kind != MemOpKind::Set {
                        sides.push(src);
                    } else {
                        bad(&mut a, src);
                    }
                    for v in sides {
                        if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v) {
                            let su = &mut a.slots[s.index()];
                            if small {
                                if !su.memops.iter().any(|&(m, _)| m == i) {
                                    su.memops.push((i, b));
                                }
                            } else {
                                su.escape(b);
                            }
                        }
                    }
                }
                InstData::Unary { arg, .. } => bad(&mut a, arg),
                InstData::Binary { args: [x, y], .. }
                | InstData::Icmp { args: [x, y], .. }
                | InstData::Fcmp { args: [x, y], .. } => {
                    bad(&mut a, x);
                    bad(&mut a, y);
                }
                InstData::Select { cond, args: [x, y] } => {
                    bad(&mut a, cond);
                    bad(&mut a, x);
                    bad(&mut a, y);
                }
                _ => f.for_each_arg(i, |v| {
                    if let Some((s, _)) = a.derived_of::<RESOLVED>(f, v) {
                        a.slots[s.index()].escape(b);
                    }
                }),
            }
        }
    }
    // Out-of-bounds accesses: leave such slots alone.
    for (si, su) in a.slots.iter_mut().enumerate() {
        let size = f.slots[si].size as i64;
        if su.accesses.iter().any(|x| x.off < 0 || x.off > size - x.ty.bytes() as i64) {
            su.bad = true;
        }
    }
    a
}

/// Caches forward closures for escape roots shared by multiple slots.
struct Reach {
    /// Index in `sets` of each block's set, or `u32::MAX`.
    of: Vec<u32>,
    sets: Vec<BitSet>,
    /// Words the kept sets may take in all.
    budget: usize,
    work: VecDeque<Block>,
}

impl Reach {
    fn new(nb: usize) -> Reach {
        Reach { of: vec![u32::MAX; nb], sets: Vec::new(), budget: 1 << 18, work: VecDeque::new() }
    }

    fn known(&self, b: Block) -> Option<usize> {
        let k = self.of[b.index()];
        (k != u32::MAX).then_some(k as usize)
    }

    /// Adds the closures of any cached roots and caches shared roots while
    /// the budget permits. Walks the remaining roots together.
    fn add(&mut self, cfg: &Cfg, roots: &[Block], escape_counts: &[u8], m: &mut BitSet) {
        let words = self.of.len().div_ceil(64);
        for &b in roots {
            if m.contains(b.index()) {
                continue;
            }
            if let Some(k) = self.known(b) {
                m.union_with(&self.sets[k]);
            } else if escape_counts[b.index()] >= 2 && words <= self.budget {
                self.budget -= words;
                let mut closure = BitSet::new(self.of.len());
                self.search(cfg, &[b], &mut closure);
                m.union_with(&closure);
                self.of[b.index()] = self.sets.len() as u32;
                self.sets.push(closure);
            }
        }
        self.search(cfg, roots, m);
    }

    /// Extends an already forward-closed set from all unmarked roots.
    /// Marking blocks when queued keeps converging paths from rewalking them.
    fn search(&mut self, cfg: &Cfg, roots: &[Block], m: &mut BitSet) {
        for &b in roots {
            if m.insert(b.index()) {
                self.work.push_back(b);
            }
        }
        while let Some(x) = self.work.pop_front() {
            for &s in cfg.succs(x) {
                if !m.contains(s.index()) {
                    if let Some(k) = self.known(s) {
                        m.union_with(&self.sets[k]);
                    } else {
                        m.insert(s.index());
                        self.work.push_back(s);
                    }
                }
            }
        }
    }
}

/// Blocks reachable from the slot's escape points (where memory semantics
/// must be kept). `None` if the slot never escapes.
fn escaped_region(f: &Function, cfg: &Cfg, su: &SlotUses, escape_counts: &[u8], reach: &mut Reach) -> Option<BitSet> {
    if su.escapes.is_empty() {
        return None;
    }
    let mut m = BitSet::new(f.blocks.len());
    reach.add(cfg, &su.escapes, escape_counts, &mut m);
    Some(m)
}

/// Restricts each slot to the accesses outside its escaped region.
fn restrict(f: &Function, cfg: &Cfg, entry: Block, an: &mut Analysis, reach: &mut Option<Reach>) -> Vec<Option<BitSet>> {
    if !an.slots.iter().any(|su| !su.bad && !su.escapes.is_empty() && (!su.accesses.is_empty() || !su.memops.is_empty())) {
        return vec![None; an.slots.len()];
    }
    let mut regions = vec![None; an.slots.len()];
    // Fast path: slots that escape in the entry block (everything is escaped)
    // or only have accesses in their single escape block need no BFS at all.
    let mut need_bfs = false;
    for su in an.slots.iter_mut() {
        if su.bad || su.escapes.is_empty() || (su.accesses.is_empty() && su.memops.is_empty()) {
            continue;
        }
        if su.escapes.contains(&entry)
            || (su.escapes.len() == 1
                && su.accesses.iter().all(|a| a.block == su.escapes[0])
                && su.memops.iter().all(|&(_, b)| b == su.escapes[0]))
        {
            su.accesses.clear();
            su.memops.clear();
        } else {
            need_bfs = true;
        }
    }
    if !need_bfs {
        return regions;
    }
    let reach = reach.get_or_insert_with(|| Reach::new(f.blocks.len()));
    let mut escape_counts = vec![0u8; f.blocks.len()];
    for su in &an.slots {
        if su.bad || (su.accesses.is_empty() && su.memops.is_empty()) {
            continue;
        }
        for &b in &su.escapes {
            let count = &mut escape_counts[b.index()];
            *count = count.saturating_add(1);
        }
    }
    for (su, reg) in an.slots.iter_mut().zip(regions.iter_mut()) {
        if su.bad || su.escapes.is_empty() || (su.accesses.is_empty() && su.memops.is_empty()) {
            continue;
        }
        let r = escaped_region(f, cfg, su, &escape_counts, reach);
        if let Some(m) = &r {
            su.accesses.retain(|a| !m.contains(a.block.index()));
            su.memops.retain(|&(_, b)| !m.contains(b.index()));
        }
        *reg = r;
    }
    regions
}

pub fn sroa(f: &mut Function) -> bool {
    if f.slots.is_empty() {
        return false;
    }
    // Store-back edges must not turn a shared landingpad's unwind
    // predecessors into ordinary jumps: a later pad split would lose
    // their exception pointer. Capture it on private pads first.
    let split = whizzler_ir::unwind::needs_unwind_split(f) && whizzler_ir::unwind::split_unwind_edges(f);
    if split {
        crate::util::pipe_fast_mark_cfg_dirty();
    }
    // Start with RPO+CFG only; build the dominator tree lazily only when a
    // slot actually turns out to be promotable.
    let mut ana = crate::util::analyses_rpo(f);
    let pruned = ana.rpo().len() != f.layout.len();
    if pruned {
        let mut live = BitSet::new(f.blocks.len());
        for &b in ana.rpo() {
            live.insert(b.index());
        }
        f.layout.retain(|b| live.contains(b.index()));
        crate::util::pipe_fast_mark_cfg_dirty();
        ana = crate::util::analyses_rpo(f);
    }
    let removed = pruned || split;
    let cfg = &ana.cfg;
    let rpo = ana.rpo();
    let entry = rpo.first().copied().unwrap_or(Block::INVALID);
    let mut kept_derived = DERIVED_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut an = analyze(f, rpo, kept_derived);
    // Local slots seen only through ordinary loads, stores and fixed-size
    // byte copies need at most the alignment of the widest native load.
    // Keep the declared alignment wherever the address itself is observable.
    let mut relaxed = false;
    for (slot, uses) in f.slots.iter_mut().zip(&an.slots) {
        if slot.align > 16 && !uses.bad && uses.escapes.is_empty() {
            slot.align = 16;
            relaxed = true;
        }
    }
    if an.slots.iter().all(|s| s.bad || (s.accesses.is_empty() && s.memops.is_empty())) {
        kept_derived = an.derived;
        if kept_derived.capacity() <= (1 << 16) {
            let _ = DERIVED_SCRATCH.try_with(|s| *s.borrow_mut() = kept_derived);
        }
        return removed || relaxed;
    }
    let mut reach: Option<Reach> = None;
    let mut regions = restrict(f, cfg, entry, &mut an, &mut reach);
    if an.slots.iter().all(|s| s.bad || (s.accesses.is_empty() && s.memops.is_empty())) {
        kept_derived = an.derived;
        if kept_derived.capacity() <= (1 << 16) {
            let _ = DERIVED_SCRATCH.try_with(|s| *s.borrow_mut() = kept_derived);
        }
        return removed || relaxed;
    }
    let mut ir_changed = removed;
    if an.slots.iter().any(|s| !s.bad && !s.memops.is_empty()) && expand_memops(f, &an) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    if split_overlapping_words(f, &an, &regions) {
        ir_changed = true;
        an = analyze(f, rpo, an.derived);
        regions = restrict(f, cfg, entry, &mut an, &mut reach);
    }
    let dom_ana = crate::util::analyses_dom(f);
    ir_changed |= promote(f, &an, &dom_ana.cfg, dom_ana.dom_tree(), &regions);
    kept_derived = an.derived;
    if kept_derived.capacity() <= (1 << 16) {
        let _ = DERIVED_SCRATCH.try_with(|s| *s.borrow_mut() = kept_derived);
    }
    if ir_changed {
        crate::dce::dce(f);
    }
    ir_changed || relaxed
}

// ------------------------------------------------------------ memop expansion

/// Expands small constant-length memory operations touching promotable slots
/// into loads and stores.
///
/// On wasm32 (32-bit addresses) `memory.copy` and `memory.fill` are one
/// instruction each, where the expansion is a load and a store per word: a
/// copy longer than [`WASM_MEMOP_INLINE`] bytes is expanded only for a slot
/// whose fields are read or written one by one, which promotion then turns
/// into values. A slot only ever copied in and out keeps its bulk copies.
fn expand_memops(f: &mut Function, an: &Analysis) -> bool {
    let mut todo = BitSet::new(f.insts.len());
    for su in &an.slots {
        if !su.bad {
            for &(i, _) in &su.memops {
                todo.insert(i.index());
            }
        }
    }
    if f.ptr_32 {
        let fields = |i: Inst, v: Value| {
            an.derived(f, v).is_some_and(|(s, _)| {
                let su = &an.slots[s.index()];
                !su.bad && !su.accesses.is_empty() && su.memops.iter().any(|&(m, _)| m == i)
            })
        };
        for su in &an.slots {
            for &(i, _) in &su.memops {
                let InstData::MemOp { kind, args: [dst, src, len] } = *f.inst(i) else { continue };
                let long = iconst_of(f, len).is_none_or(|(_, k)| k > WASM_MEMOP_INLINE);
                if long && !fields(i, dst) && (kind == MemOpKind::Set || !fields(i, src)) {
                    todo.remove(i.index());
                }
            }
        }
    }
    if todo.is_empty() {
        return false;
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for i in old {
            if todo.contains(i.index())
                && let InstData::MemOp { kind, args: [dst, src, len] } = *f.inst(i) {
                    let len = iconst_of(f, len).unwrap().1 as u64;
                    // Breakpoints from the field layouts of the slots involved.
                    let mut cuts: Vec<i64> = vec![0, len as i64];
                    // Starts of the 16-byte ranges a slot accesses as one vector.
                    let mut vecs: SmallVec<[i64; 2]> = SmallVec::new();
                    let mut add_cuts = |v: Value| {
                        if let Some((s, o)) = an.derived(f, v) {
                            // A slot that stays in memory here (not
                            // promotable, or this copy is in its escaped
                            // region) has no fields to cut along: the copy
                            // of a buffer filled byte by byte would move
                            // as that many byte loads.
                            let su = &an.slots[s.index()];
                            if su.bad || !su.memops.iter().any(|&(m, _)| m == i) {
                                return;
                            }
                            for acc in &su.accesses {
                                if acc.ty == Type::V128 && kind != MemOpKind::Set {
                                    vecs.push(acc.off - o);
                                }
                                for p in [acc.off - o, acc.off + acc.ty.bytes() as i64 - o] {
                                    if p > 0 && p < len as i64 {
                                        cuts.push(p);
                                    }
                                }
                            }
                        }
                    };
                    add_cuts(dst);
                    if kind != MemOpKind::Set {
                        add_cuts(src);
                    }
                    cuts.sort_unstable();
                    cuts.dedup();
                    let mut chunks: Vec<(i64, Type)> = Vec::new();
                    for w in cuts.windows(2) {
                        let (mut p, end) = (w[0], w[1]);
                        // A vector moves as one value: the slot then has a
                        // single `v128` field, where two 8-byte stores
                        // followed by a 16-byte load would keep it in
                        // memory (and defeat store-to-load forwarding).
                        if end - p == 16 && vecs.contains(&p) {
                            chunks.push((p, Type::V128));
                            continue;
                        }
                        while p < end {
                            let rem = end - p;
                            let sz = [8i64, 4, 2, 1].into_iter().find(|&s| s <= rem).unwrap();
                            chunks.push((p, Type::int(sz as u32 * 8).unwrap()));
                            p += sz;
                        }
                    }
                    let fl = MemFlags::trusted();
                    match kind {
                        MemOpKind::Set => {
                            let byte = f.resolve(src);
                            let cb = iconst_of(f, byte).map(|(_, k)| k as u8);
                            for &(off, ty) in &chunks {
                                let splat = |n: u32| (0..n).fold(0u128, |acc, _| (acc << 8) | 1);
                                let v = match cb {
                                    Some(k) => {
                                        let (ci, cv) = make_const(f, ty, splat(ty.bytes()) * k as u128).unwrap();
                                        out.push(ci);
                                        cv
                                    }
                                    None => {
                                        if ty == Type::I8 {
                                            byte
                                        } else {
                                            let (ei, ev) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Uext, ty, arg: byte }, ty);
                                            out.push(ei);
                                            let (ci, cv) = make_const(f, ty, splat(ty.bytes())).unwrap();
                                            out.push(ci);
                                            let (mi, mv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Imul, args: [ev, cv] }, ty);
                                            out.push(mi);
                                            mv
                                        }
                                    }
                                };
                                let si = f.make_inst(InstData::Store { flags: fl, value: v, addr: dst, offset: off as i32 }, &[]);
                                out.push(si);
                            }
                        }
                        MemOpKind::Copy | MemOpKind::Move => {
                            // The bytes of a copy are not known to be 16-byte aligned.
                            let flags_of = |ty: Type| if ty == Type::V128 { MemFlags::NOTRAP } else { fl };
                            let mut vals = Vec::with_capacity(chunks.len());
                            for &(off, ty) in &chunks {
                                let (li, lv) = make_single_result_inst(f, InstData::Load { ty, flags: flags_of(ty), addr: src, offset: off as i32 }, ty);
                                out.push(li);
                                vals.push(lv);
                            }
                            for (&(off, ty), &v) in chunks.iter().zip(&vals) {
                                let si = f.make_inst(InstData::Store { flags: flags_of(ty), value: v, addr: dst, offset: off as i32 }, &[]);
                                out.push(si);
                            }
                        }
                    }
                    changed = true;
                    continue;
                }
            out.push(i);
        }
        f.blocks[b.index()].insts = out;
    }
    changed
}

/// An enum's views can contain 64-bit accesses at offsets 0, 4, 8, ... .
/// Their overlap connects the entire record, exceeding the integer field
/// limit. Split only accesses crossing an eight-byte boundary into words;
/// aligned accesses keep their original width. Restrict
/// this to local slots: no wider stores are introduced on escape edges.
fn split_overlapping_words(f: &mut Function, an: &Analysis, regions: &[Option<BitSet>]) -> bool {
    let mut todo = BitSet::new(f.insts.len());
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || regions[si].is_some() || !su.memops.is_empty() || f.slots[si].size > 128
            || su.accesses.iter().any(|a| a.off % 4 != 0 || !matches!(a.ty, Type::I32 | Type::I64))
            || su.accesses.iter().any(|a| matches!(*f.inst(a.inst), InstData::Load { offset, .. } | InstData::Store { offset, .. } if offset.checked_add(4).is_none()))
            || partition(&su.accesses, false).1.len() == su.accesses.len() { continue; }
        for a in &su.accesses {
            if a.ty == Type::I64 && a.off % 8 != 0 { todo.insert(a.inst.index()); }
        }
    }
    if todo.is_empty() { return false; }
    for b in f.layout.clone() {
        if !f.block_insts(b).iter().any(|i| todo.contains(i.index())) { continue; }
        let old = std::mem::take(&mut f.blocks[b.index()].insts);
        let mut out = Vec::with_capacity(old.len());
        for i in old {
            if !todo.contains(i.index()) { out.push(i); continue; }
            match *f.inst(i) {
                InstData::Load { flags, addr, offset, .. } => {
                    let flags = flags.widened();
                    let lo = push1(f, &mut out, InstData::Load { ty: Type::I32, flags, addr, offset }, Type::I32);
                    let hi = push1(f, &mut out, InstData::Load { ty: Type::I32, flags, addr, offset: offset + 4 }, Type::I32);
                    let lo = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: lo }, Type::I64);
                    let hi = push1(f, &mut out, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: hi }, Type::I64);
                    let (ci, shift) = make_const(f, Type::I64, 32).unwrap();
                    out.push(ci);
                    let hi = push1(f, &mut out, InstData::Binary { op: BinaryOp::Ishl, args: [hi, shift] }, Type::I64);
                    let value = push1(f, &mut out, InstData::Binary { op: BinaryOp::Bor, args: [lo, hi] }, Type::I64);
                    f.replace_uses(f.first_result(i), value);
                }
                InstData::Store { flags, value, addr, offset } => {
                    let value = f.resolve(value);
                    for n in [0, 4] {
                        let word = extract_bits(f, &mut out, value, n as u32 * 8, Type::I32);
                        let si = f.make_inst(InstData::Store { flags: flags.widened(), value: word, addr, offset: offset + n }, &[]);
                        out.push(si);
                    }
                }
                _ => unreachable!(),
            }
        }
        f.blocks[b.index()].insts = out;
    }
    resolve_aliases(f);
    true
}

// ---------------------------------------------------------------- promotion

#[derive(Copy, Clone, Debug)]
struct Field {
    off: i64,
    ty: Type,
}

#[derive(Copy, Clone, Debug)]
struct AccInfo {
    var: u32,
    /// Bit offset of the access inside the field.
    shift: u32,
    ty: Type,
    store: bool,
}

/// (Access index, field index, shift) for the accesses we can promote.
type AccessFields = Vec<(usize, usize, u32)>;

/// Every transitively overlapping group is independent of the next one.
/// An unsupported group can keep using memory alongside the promoted ones.
fn partition(accs: &[Access], store_back: bool) -> (Vec<Field>, AccessFields) {
    let mut idx: Vec<usize> = (0..accs.len()).collect();
    idx.sort_by_key(|&i| (accs[i].off, accs[i].ty.bytes()));
    let mut fields: Vec<Field> = Vec::new();
    let mut map = Vec::with_capacity(accs.len());
    let mut i = 0;
    while i < idx.len() {
        let start = accs[idx[i]].off;
        let mut end = start + accs[idx[i]].ty.bytes() as i64;
        let mut j = i + 1;
        while j < idx.len() && accs[idx[j]].off < end {
            end = end.max(accs[idx[j]].off + accs[idx[j]].ty.bytes() as i64);
            j += 1;
        }
        let group = &idx[i..j];
        i = j;
        let exact = group.iter().all(|&g| accs[g].off == start && accs[g].ty.bytes() as i64 == end - start);
        let ty = if exact {
            group.iter().map(|&g| accs[g].ty).find(|t| t.is_int()).unwrap_or(accs[group[0]].ty)
        } else {
            let span = (end - start) as u32;
            if span > 8 {
                continue;
            }
            Type::int(span.next_power_of_two() * 8).unwrap()
        };
        // A store-back must fit the physical field. A rounded-up integer
        // in SSA is fine, but spilling its padding could overwrite the next
        // group or extend beyond the end of the slot.
        if store_back && (ty.bytes() as i64 != end - start || i32::try_from(start).is_err()) {
            continue;
        }
        let fi = fields.len();
        fields.push(Field { off: start, ty });
        for &g in group {
            map.push((g, fi, ((accs[g].off - start) * 8) as u32));
        }
    }
    (fields, map)
}

/// Buffers [`promote`] keeps per thread from one function to the next.
#[derive(Default)]
struct Scratch {
    acc_of: Vec<u32>,
    live: Vec<u32>,
    defb: Vec<u32>,
    placed: Vec<u32>,
    df: Vec<SmallVec<[Block; 2]>>,
    phis: Vec<SmallVec<[(u32, Value); 2]>>,
    out: Vec<Inst>,
    def_blocks: Vec<SmallVec<[Block; 4]>>,
    ue_blocks: Vec<SmallVec<[Block; 4]>>,
    def_stamp: Vec<u32>,
    use_stamp: Vec<u32>,
    log: Vec<(u32, Value)>,
    work: Vec<Block>,
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
    static DERIVED_SCRATCH: std::cell::RefCell<Vec<(StackSlot, i64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The thread's [`Scratch`], given back when dropped (unless a buffer grew
/// so large that keeping it would hold too much memory).
struct Kept(Scratch);

impl Kept {
    fn take() -> Kept {
        Kept(SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default())
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        const MAX: usize = 1 << 16;
        fn trim<T>(v: &mut Vec<T>) {
            if v.capacity() > MAX {
                *v = Vec::new();
            } else {
                v.clear();
            }
        }
        let mut s = std::mem::take(&mut self.0);
        trim(&mut s.acc_of);
        trim(&mut s.live);
        trim(&mut s.defb);
        trim(&mut s.placed);
        trim(&mut s.df);
        trim(&mut s.phis);
        trim(&mut s.out);
        trim(&mut s.def_blocks);
        trim(&mut s.ue_blocks);
        trim(&mut s.def_stamp);
        trim(&mut s.use_stamp);
        trim(&mut s.log);
        trim(&mut s.work);
        let _ = SCRATCH.try_with(|c| *c.borrow_mut() = s);
    }
}

/// `v` cleared and filled with `n` copies of `x`.
fn reset<T: Clone>(v: &mut Vec<T>, n: usize, x: T) -> &mut Vec<T> {
    v.clear();
    v.resize(n, x);
    v
}

fn promote(f: &mut Function, an: &Analysis, cfg: &Cfg, dt: &DomTree, regions: &[Option<BitSet>]) -> bool {
    let mut kept = Kept::take();
    let Scratch { acc_of, live, defb, placed, df, phis, out, def_blocks, ue_blocks, def_stamp, use_stamp, log, work } = &mut kept.0;
    let mut var_ty: Vec<Type> = Vec::new();
    let acc_of = reset(acc_of, f.insts.len(), u32::MAX);
    let mut accs: Vec<AccInfo> = Vec::new();
    // Per var: the bits some store writes. The others are uninitialized
    // wherever they are read (padding copied along with a value), so a
    // store covering all the written bits defines the whole field: it
    // does not merge with (and keep alive) the previous contents.
    let mut written: Vec<u128> = Vec::new();
    // Slots promoted only outside their escaped region: (slot, first var, fields).
    let mut partial: Vec<(StackSlot, u32, Vec<Field>)> = Vec::new();
    // Every edge into a slot's escaped region stores every field back, and
    // keeps the fields alive up to it. Slots that the cleanup code of a
    // function with thousands of unwinding calls drops have thousands of
    // such edges each (`proc_macro::quote::quote` with unwinding: 32 per
    // instruction, 6 MB of code and 50 s in the register allocator; the
    // parsers of `syn` reach 6): past a budget for the function, the slots
    // with many store-backs stay in memory.
    let mut store_backs: Vec<usize> = vec![0; an.slots.len()];
    // Those on unwind edges (see `MAX_PAD_STORE_BACKS`).
    let mut pad_backs: Vec<usize> = vec![0; an.slots.len()];
    let mut pads: Option<Vec<bool>> = None;
    let mut loops = None;
    let mut total = 0usize;
    // Every edge of the function (source, target), listed once for all
    // the slots with a region.
    let mut all_edges: Vec<(u32, u32)> = Vec::new();
    for (si, su) in an.slots.iter().enumerate() {
        let Some(m) = &regions[si] else { continue };
        if su.bad || !su.memops.is_empty() || su.accesses.is_empty() {
            continue;
        }
        if all_edges.is_empty() {
            for b in 0..f.blocks.len() {
                if let Some(t) = f.terminator(Block::new(b)) {
                    f.for_each_dest(t, |bc| all_edges.push((b as u32, bc.block.0)));
                }
            }
        }
        let pads = pads.get_or_insert_with(|| whizzler_ir::unwind::cleanup_blocks(f));
        let (mut edges, mut pad_edges) = (0, 0);
        for &(s, d) in &all_edges {
            if !m.contains(s as usize) && m.contains(d as usize) {
                edges += 1;
                pad_edges += (!pads.is_empty() && pads[d as usize]) as usize;
            }
        }
        // An upper bound on the fields: the accesses.
        let fields = su.accesses.len().min(f.slots[si].size as usize);
        store_backs[si] = edges * fields;
        total += store_backs[si];
        if !pads.is_empty() {
            pad_backs[si] = fields * pad_edges;
        }
    }
    let over_budget = total > MAX_STORE_BACKS.max(MAX_STORE_BACKS_PER_INST * f.insts.len());
    let max_params = (0..f.blocks.len()).map(|b| f.block_params(Block::new(b)).len()).max().unwrap_or(0);
    let mut acc_blocks = BitSet::new(f.blocks.len());
    let mut acc_list: Vec<(Block, u32)> = Vec::new();
    for (si, su) in an.slots.iter().enumerate() {
        if su.bad || !su.memops.is_empty() || su.accesses.is_empty() {
            continue;
        }
        let (fields, mut map) = partition(&su.accesses, regions[si].is_some());
        if fields.is_empty() {
            continue;
        }
        if regions[si].is_some() && ((over_budget && store_backs[si] > MAX_SLOT_STORE_BACKS) || pad_backs[si] > MAX_PAD_STORE_BACKS) {
            continue;
        }
        // A write-once aggregate consumed by address on the normal path
        // already needs its stores there. Promoting it would duplicate them
        // on unwind edges and keep the initializer values live across calls.
        if pad_backs[si] != 0
            && pad_backs[si] < store_backs[si]
            && fields.len() == su.accesses.len()
            && su.accesses.iter().all(|a| a.store)
        {
            let analysis = loops.get_or_insert_with(|| crate::util::analyses_loops(f));
            if su.accesses.iter().all(|a| analysis.loop_info().block_loop[a.block.index()].is_none()) {
                continue;
            }
        }
        if !fits_param_budget(max_params, var_ty.len(), fields.len()) {
            continue;
        }
        let base = var_ty.len() as u32;
        var_ty.extend(fields.iter().map(|fl| fl.ty));
        if regions[si].is_some() {
            partial.push((StackSlot::new(si), base, fields.clone()));
        }
        if map.len() > 1 {
            // `partition` groups by `(off, bytes)`; restore `su.accesses`
            // (exact RPO + block instruction) order for def/use scanning.
            map.sort_unstable_by_key(|&(index, _, _)| index);
        }
        written.resize(var_ty.len(), 0);
        for (index, fi, shift) in map {
            let a = &su.accesses[index];
            let ai = accs.len() as u32;
            acc_of[a.inst.index()] = ai;
            acc_blocks.insert(a.block.index());
            acc_list.push((a.block, ai));
            accs.push(AccInfo { var: base + fi as u32, shift, ty: a.ty, store: a.store });
            if a.store {
                written[base as usize + fi] |= bits_mask(a.ty) << shift;
            }
        }
    }
    if var_ty.is_empty() {
        return false;
    }
    let nvars = var_ty.len();
    let nb = f.blocks.len();

    // Per-var def blocks and upward-exposed use blocks.
    // Within each slot, `su.accesses` is already in `(rpo_block, inst)` order,
    // and distinct slots map to disjoint variable indices `v`, so iterating
    // `acc_list` visits every variable's accesses in exact RPO + block order
    // without scanning non-access instructions across the function.
    let def_blocks = reset(def_blocks, nvars, SmallVec::new());
    let ue_blocks = reset(ue_blocks, nvars, SmallVec::new());
    let def_stamp = reset(def_stamp, nvars, u32::MAX);
    let use_stamp = reset(use_stamp, nvars, u32::MAX);
    for &(b, ai) in &acc_list {
        let bs = b.0;
        let a = accs[ai as usize];
        let v = a.var as usize;
        let full = a.store && written[v] & !(bits_mask(a.ty) << a.shift) == 0;
        if !full && def_stamp[v] != bs && use_stamp[v] != bs {
            use_stamp[v] = bs;
            ue_blocks[v].push(b);
        }
        if a.store && def_stamp[v] != bs {
            def_stamp[v] = bs;
            def_blocks[v].push(b);
        }
    }

    // Store-backs on edges entering a slot's escaped region read the fields:
    // the source blocks are use points (live-out) for those variables.
    // `enters`: the blocks with an edge into some slot's escaped region.
    let mut enters = BitSet::new(if partial.is_empty() { 0 } else { nb });
    let mut srcs: Vec<Block> = Vec::new();
    let mut seen = vec![u32::MAX; if partial.is_empty() { 0 } else { nb }];
    let mut stamp = 0u32;
    for (slot, base, fields) in &partial {
        let m = regions[slot.index()].as_ref().unwrap();
        srcs.clear();
        for &b in &dt.rpo {
            if m.contains(b.index()) || !cfg.succs(b).iter().any(|s| m.contains(s.index())) {
                continue;
            }
            srcs.push(b);
            enters.insert(b.index());
        }
        if srcs.is_empty() {
            continue;
        }
        for k in 0..fields.len() {
            let v = *base as usize + k;
            for &b in def_blocks[v].iter().chain(&ue_blocks[v]) {
                seen[b.index()] = stamp;
            }
            for &b in &srcs {
                if seen[b.index()] != stamp {
                    seen[b.index()] = stamp;
                    ue_blocks[v].push(b);
                }
            }
            stamp += 1;
        }
    }

    // Param placement (pruned by liveness). Skip dominance frontier
    // construction when no promoted field can need a block param: either
    // never read before a local write, or defined in a single block that
    // strictly dominates all upward-exposed uses.
    let phis = reset(phis, nb, SmallVec::new());
    let mut has_phis = false;
    let needs_phi_check = |v: usize| -> bool {
        if ue_blocks[v].is_empty() || def_blocks[v].is_empty() {
            return false;
        }
        if def_blocks[v].len() == 1 {
            let d = def_blocks[v][0];
            if ue_blocks[v].iter().all(|&u| u != d && dt.dominates(d, u)) {
                return false;
            }
        }
        true
    };
    if (0..nvars).any(needs_phi_check) {
        // Dominance frontiers.
        let df = reset(df, nb, SmallVec::new());
        for &b in &dt.rpo {
            let preds = cfg.preds(b);
            if preds.len() < 2 {
                continue;
            }
            let idom = dt.idom[b.index()];
            for &p in preds {
                if !dt.is_reachable(p) {
                    continue;
                }
                let mut r = p;
                while r != idom && r.is_valid() {
                    if df[r.index()].last() != Some(&b) {
                        df[r.index()].push(b);
                    }
                    r = dt.idom[r.index()];
                }
            }
        }

        let live = reset(live, nb, u32::MAX);
        let defb = reset(defb, nb, u32::MAX);
        let placed = reset(placed, nb, u32::MAX);
        work.clear();
        for v in 0..nvars {
            let tag = v as u32;
            if !needs_phi_check(v) {
                continue;
            }
            for &b in &def_blocks[v] {
                defb[b.index()] = tag;
            }
            // Live-in blocks.
            work.clear();
            for &b in &ue_blocks[v] {
                if live[b.index()] != tag {
                    live[b.index()] = tag;
                    work.push(b);
                }
            }
            while let Some(b) = work.pop() {
                for &p in cfg.preds(b) {
                    if live[p.index()] != tag && defb[p.index()] != tag && dt.is_reachable(p) {
                        live[p.index()] = tag;
                        work.push(p);
                    }
                }
            }
            // Iterated dominance frontier of the def blocks.
            work.clear();
            work.extend_from_slice(&def_blocks[v]);
            while let Some(x) = work.pop() {
                for &y in &df[x.index()] {
                    if placed[y.index()] != tag {
                        placed[y.index()] = tag;
                        if live[y.index()] == tag {
                            let p = f.append_block_param(y, var_ty[v]);
                            phis[y.index()].push((tag, p));
                            has_phis = true;
                        }
                        if defb[y.index()] != tag {
                            work.push(y);
                        }
                    }
                }
            }
        }
    }

    // Zero values for reads of never-written bytes.
    let entry = dt.rpo[0];
    let mut zero_of: [Option<Value>; 9] = [None; 9];
    let mut entry_prefix: Vec<Inst> = Vec::new();
    let mut cur: Vec<Value> = Vec::with_capacity(nvars);
    for &ty in &var_ty {
        let slot = &mut zero_of[ty as usize];
        if slot.is_none() {
            let z = if ty.is_vector() {
                // No vector constants in the IR: bitcast an i128 zero.
                let (i, z) = make_const(f, Type::I128, 0).unwrap();
                entry_prefix.push(i);
                let (bi, bz) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: z }, ty);
                entry_prefix.push(bi);
                bz
            } else {
                let (i, z) = make_const(f, ty, 0).unwrap();
                entry_prefix.push(i);
                z
            };
            *slot = Some(z);
        }
        cur.push(slot.unwrap());
    }

    // Renaming walk over the dominator tree.
    log.clear();
    struct Frame {
        block: Block,
        child: usize,
        mark: usize,
        prev_bloom: u64,
    }
    let mut stack: Vec<Frame> = Vec::with_capacity(dt.rpo.len().min(32));
    let mut pending = Some(entry);
    let mut shareable: Vec<StoreBack> = Vec::new();
    // Operands only need resolving once one is an alias: one from before
    // the pass, or a load replaced earlier in this walk.
    let mut alias_bloom = if an.alias_args.get() { u64::MAX } else { 0u64 };
    loop {
        if let Some(b) = pending.take() {
            let mark = log.len();
            let prev_bloom = alias_bloom;
            let is_leaf = dt.children[b.index()].is_empty();
            for &(v, p) in &phis[b.index()] {
                log.push((v, cur[v as usize]));
                cur[v as usize] = p;
            }
            // Fast path: when this block has no promoted accesses (and no entry
            // prefix to prepend), avoid taking/copying `insts` or querying `acc_of`.
            if !acc_blocks.contains(b.index()) && !(b == entry && !entry_prefix.is_empty()) {
                if alias_bloom != 0 {
                    let n_insts = f.blocks[b.index()].insts.len();
                    for k in 0..n_insts {
                        let i = f.blocks[b.index()].insts[k];
                        resolve_args_bloom(f, i, alias_bloom);
                    }
                }
                if (has_phis || enters.contains(b.index()))
                    && let Some(i) = f.terminator(b)
                {
                    let n = num_edges(f, i);
                    for e in 0..n {
                        let s = edge(f, i, e).block;
                        if !phis[s.index()].is_empty() {
                            let vals: SmallVec<[Value; 4]> =
                                phis[s.index()].iter().map(|&(v, _)| cur[v as usize]).collect();
                            append_edge_args(f, i, e, &vals);
                        }
                        if enters.contains(b.index()) {
                            let mut back: SmallVec<[(StackSlot, i64, Value); 4]> = SmallVec::new();
                            for (slot, base, fields) in &partial[..] {
                                let m = regions[slot.index()].as_ref().unwrap();
                                if m.contains(s.index()) && !m.contains(b.index()) {
                                    for (k, fl) in fields.iter().enumerate() {
                                        let fv = *base as usize + k;
                                        if zero_of[var_ty[fv] as usize] == Some(cur[fv]) {
                                            continue;
                                        }
                                        back.push((*slot, fl.off, cur[fv]));
                                    }
                                }
                            }
                            if !back.is_empty() && !matches!(f.inst(i), InstData::Invoke { .. }) {
                                shareable.push(StoreBack { term: i, edge: e, dest: s, fields: back });
                            } else if !back.is_empty() {
                                let bc = edge(f, i, e);
                                let sb = f.create_block();
                                f.blocks[sb.index()].cold = f.blocks[s.index()].cold;
                                f.layout.push(sb);
                                crate::util::pipe_fast_mark_cfg_dirty();
                                if matches!(f.inst(i), InstData::Invoke { unwind, .. } if unwind.block == s && e == 1)
                                    && let Some(lp) = f.blocks[s.index()].insts.iter().copied().find(|&i| matches!(f.inst(i), InstData::LandingPad))
                                {
                                    f.blocks[s.index()].insts.retain(|&i| i != lp);
                                    f.append_inst(sb, lp);
                                }
                                append_store_backs(f, sb, &back);
                                let j = f.make_inst(InstData::Jump { dest: bc }, &[]);
                                f.append_inst(sb, j);
                                *edge_mut(f, i, e) = BlockCall { block: sb, args: ValueList::EMPTY };
                            }
                        }
                    }
                }
                if is_leaf {
                    alias_bloom = prev_bloom;
                    while log.len() > mark {
                        let (v, old) = log.pop().unwrap();
                        cur[v as usize] = old;
                    }
                } else {
                    stack.push(Frame { block: b, child: 0, mark, prev_bloom });
                }
                continue;
            }
            // Lazily populate `out` only when an instruction is removed or inserted;
            // blocks with no promoted accesses avoid copying every instruction twice.
            let mut old = std::mem::take(&mut f.blocks[b.index()].insts);
            let mut dirty_out = false;
            if b == entry && !entry_prefix.is_empty() {
                dirty_out = true;
                out.clear();
                out.reserve(old.len() + entry_prefix.len());
                out.append(&mut entry_prefix);
            }
            let last_idx = old.len().saturating_sub(1);
            for (idx, &i) in old.iter().enumerate() {
                let ai = acc_of[i.index()];
                if ai == u32::MAX {
                    // Loads replaced earlier in this walk dominate their uses.
                    if alias_bloom != 0 {
                        resolve_args_bloom(f, i, alias_bloom);
                    }
                    if idx == last_idx
                        && (has_phis || enters.contains(b.index()))
                        && f.inst(i).is_terminator()
                    {
                        let n = num_edges(f, i);
                        for e in 0..n {
                            let s = edge(f, i, e).block;
                            if !phis[s.index()].is_empty() {
                                let vals: SmallVec<[Value; 4]> =
                                    phis[s.index()].iter().map(|&(v, _)| cur[v as usize]).collect();
                                append_edge_args(f, i, e, &vals);
                            }
                            // Entering a slot's escaped region: store the
                            // promoted fields back on a split edge.
                            let mut back: SmallVec<[(StackSlot, i64, Value); 4]> = SmallVec::new();
                            for (slot, base, fields) in if enters.contains(b.index()) { &partial[..] } else { &[] } {
                                let m = regions[slot.index()].as_ref().unwrap();
                                if m.contains(s.index()) && !m.contains(b.index()) {
                                    for (k, fl) in fields.iter().enumerate() {
                                        let fv = *base as usize + k;
                                        // Never written on this path: the
                                        // memory is as uninitialized as the
                                        // value, nothing to store.
                                        if zero_of[var_ty[fv] as usize] == Some(cur[fv]) {
                                            continue;
                                        }
                                        back.push((*slot, fl.off, cur[fv]));
                                    }
                                }
                            }
                            // (An invoke's edges take no arguments and an
                            // unwind destination belongs to its invoke.)
                            if !back.is_empty() && !matches!(f.inst(i), InstData::Invoke { .. }) {
                                shareable.push(StoreBack { term: i, edge: e, dest: s, fields: back });
                            } else if !back.is_empty() {
                                let bc = edge(f, i, e);
                                let sb = f.create_block();
                                f.blocks[sb.index()].cold = f.blocks[s.index()].cold;
                                f.layout.push(sb);
                                crate::util::pipe_fast_mark_cfg_dirty();
                                // A unique pad may itself be the escaped
                                // region. Capture its exception before the
                                // stores, on the actual unwind destination.
                                if matches!(f.inst(i), InstData::Invoke { unwind, .. } if unwind.block == s && e == 1)
                                    && let Some(lp) = f.blocks[s.index()].insts.iter().copied().find(|&i| matches!(f.inst(i), InstData::LandingPad))
                                {
                                    f.blocks[s.index()].insts.retain(|&i| i != lp);
                                    f.append_inst(sb, lp);
                                }
                                append_store_backs(f, sb, &back);
                                let j = f.make_inst(InstData::Jump { dest: bc }, &[]);
                                f.append_inst(sb, j);
                                *edge_mut(f, i, e) = BlockCall { block: sb, args: ValueList::EMPTY };
                            }
                        }
                    }
                    if dirty_out {
                        out.push(i);
                    }
                    continue;
                }
                if !dirty_out {
                    dirty_out = true;
                    out.clear();
                    out.reserve(old.len());
                    out.extend_from_slice(&old[..idx]);
                }
                let a = accs[ai as usize];
                let v = a.var as usize;
                let fty = var_ty[v];
                if a.store {
                    let InstData::Store { value, .. } = *f.inst(i) else { unreachable!() };
                    let value = f.resolve(value);
                    let nv = if a.shift == 0 && a.ty.bytes() == fty.bytes() {
                        convert(f, out, value, fty)
                    } else {
                        insert_bits(f, out, cur[v], value, a.shift, written[v])
                    };
                    log.push((a.var, cur[v]));
                    cur[v] = nv;
                } else {
                    let x = extract_bits(f, out, cur[v], a.shift, a.ty);
                    let r = f.first_result(i);
                    f.replace_uses(r, x);
                    alias_bloom |= 1u64 << (r.0 & 63);
                }
            }
            if dirty_out {
                old.clear();
                old.extend_from_slice(out);
            }
            f.blocks[b.index()].insts = old;
            if is_leaf {
                alias_bloom = prev_bloom;
                while log.len() > mark {
                    let (v, old) = log.pop().unwrap();
                    cur[v as usize] = old;
                }
            } else {
                stack.push(Frame { block: b, child: 0, mark, prev_bloom });
            }
        }
        let Some(top) = stack.last_mut() else { break };
        let b = top.block;
        if top.child < dt.children[b.index()].len() {
            pending = Some(dt.children[b.index()][top.child]);
            top.child += 1;
            continue;
        }
        let fr = stack.pop().unwrap();
        alias_bloom = fr.prev_bloom;
        while log.len() > fr.mark {
            let (v, old) = log.pop().unwrap();
            cur[v as usize] = old;
        }
    }
    insert_store_backs(f, shareable);
    true
}

/// A slot, an offset in it and the value it holds.
type FieldBack = (StackSlot, i64, Value);
type FieldBacks = SmallVec<[FieldBack; 4]>;

/// Fields to store back on an edge that enters an escaped region.
struct StoreBack {
    term: Inst,
    edge: usize,
    dest: Block,
    fields: FieldBacks,
}

fn append_store_backs(f: &mut Function, b: Block, fields: &[FieldBack]) {
    let mut addr: Option<(StackSlot, Value)> = None;
    for &(slot, off, v) in fields {
        let a = match addr {
            Some((s0, a)) if s0 == slot => a,
            _ => {
                let ptr_ty = f.pointer_type();
                let (ai, a) = make_single_result_inst(f, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
                f.append_inst(b, ai);
                addr = Some((slot, a));
                a
            }
        };
        let width = f.value_type(v).bytes();
        let mut flags = MemFlags::NOTRAP.with(MemFlags::STACK);
        if f.slots[slot.index()].align >= width && off % i64::from(width) == 0 {
            flags = flags.with(MemFlags::ALIGNED);
        }
        let st = f.make_inst(InstData::Store { flags, value: v, addr: a, offset: off as i32 }, &[]);
        f.append_inst(b, st);
    }
}

/// Block that stores `fields` and goes on to `dest` with the arguments it
/// is given.
fn store_back_block(f: &mut Function, dest: Block, fields: &[FieldBack]) -> Block {
    let sb = f.create_block();
    f.blocks[sb.index()].cold = f.blocks[dest.index()].cold;
    f.layout.push(sb);
    crate::util::pipe_fast_mark_cfg_dirty();
    let tys: SmallVec<[Type; 4]> = f.block_params(dest).iter().map(|&p| f.value_type(p)).collect();
    let args: SmallVec<[Value; 4]> = tys.iter().map(|&ty| f.append_block_param(sb, ty)).collect();
    append_store_backs(f, sb, fields);
    let bc = f.block_call(dest, &args);
    let j = f.make_inst(InstData::Jump { dest: bc }, &[]);
    f.append_inst(sb, j);
    sb
}

/// The store-backs on the edges into one escaped region. The landing pads
/// of the calls a local is live across all lead to the one cleanup that
/// drops it, and a field that no call in between changed has the same value
/// on each of those edges: what they agree on is stored once, in a block
/// they share, and only the rest on the edges themselves (again one block
/// for the edges that store the same). A value that reaches every edge
/// into a block dominates it.
fn insert_store_backs(f: &mut Function, mut todo: Vec<StoreBack>) {
    // A store-back can land before the slot's start marker on the edge: its markers no longer bound it.
    let backed: SmallVec<[StackSlot; 8]> = todo.iter().flat_map(|x| x.fields.iter().map(|&(s, _, _)| s)).collect();
    if !backed.is_empty() {
        crate::util::drop_lifetime_markers(f, |s| backed.contains(&s));
    }
    if todo.iter().map(|x| x.fields.len()).sum::<usize>() <= MAX_PRIVATE_STORE_BACKS {
        for x in todo {
            let sb = f.create_block();
            f.blocks[sb.index()].cold = f.blocks[x.dest.index()].cold;
            f.layout.push(sb);
            crate::util::pipe_fast_mark_cfg_dirty();
            append_store_backs(f, sb, &x.fields);
            let dest = edge(f, x.term, x.edge);
            let j = f.make_inst(InstData::Jump { dest }, &[]);
            f.append_inst(sb, j);
            *edge_mut(f, x.term, x.edge) = BlockCall { block: sb, args: ValueList::EMPTY };
        }
        return;
    }
    for x in &mut todo {
        for field in &mut x.fields {
            field.2 = f.resolve(field.2);
        }
    }
    // Edges of one destination together, in the order they were found.
    todo.sort_by_key(|x| x.dest.0);
    let mut rest = &todo[..];
    while let Some(first) = rest.first() {
        let n = rest.iter().take_while(|x| x.dest == first.dest).count();
        let (group, next) = rest.split_at(n);
        rest = next;
        let mut dest = first.dest;
        let mut common = FieldBacks::new();
        if n > 1 {
            common.extend(first.fields.iter().copied().filter(|x| group[1..].iter().all(|g| g.fields.contains(x))));
        }
        if !common.is_empty() {
            dest = store_back_block(f, dest, &common);
        }
        let mut made: SmallVec<[(FieldBacks, Block); 4]> = SmallVec::new();
        for g in group {
            let own: FieldBacks = g.fields.iter().copied().filter(|x| !common.contains(x)).collect();
            let to = if own.is_empty() {
                dest
            } else if let Some(m) = made.iter().find(|m| m.0 == own) {
                m.1
            } else {
                let b = store_back_block(f, dest, &own);
                made.push((own, b));
                b
            };
            edge_mut(f, g.term, g.edge).block = to;
        }
    }
}

fn push1(f: &mut Function, out: &mut Vec<Inst>, d: InstData, ty: Type) -> Value {
    let (i, v) = make_single_result_inst(f, d, ty);
    out.push(i);
    v
}

/// Converts between same-sized int and float types.
fn convert(f: &mut Function, out: &mut Vec<Inst>, v: Value, to: Type) -> Value {
    let from = f.value_type(v);
    if from == to {
        return v;
    }
    debug_assert_eq!(from.bits(), to.bits());
    push1(f, out, InstData::Unary { op: UnaryOp::Bitcast, ty: to, arg: v }, to)
}

fn extract_bits(f: &mut Function, out: &mut Vec<Inst>, field: Value, shift: u32, ty: Type) -> Value {
    let fty = f.value_type(field);
    if shift == 0 && fty.bits() == ty.bits() {
        return convert(f, out, field, ty);
    }
    let mut x = field;
    if fty.is_float() {
        x = convert(f, out, x, fty.as_int());
    }
    let xt = f.value_type(x);
    if shift > 0 {
        let (ci, cv) = make_const(f, xt, shift as u128).unwrap();
        out.push(ci);
        x = push1(f, out, InstData::Binary { op: BinaryOp::Ushr, args: [x, cv] }, xt);
    }
    let ity = ty.as_int();
    if xt.bits() > ity.bits() {
        x = push1(f, out, InstData::Unary { op: UnaryOp::Trunc, ty: ity, arg: x }, ity);
    }
    convert(f, out, x, ty)
}

#[inline]
fn bits_mask(ty: Type) -> u128 {
    if ty.bits() >= 128 { u128::MAX } else { (1u128 << ty.bits()) - 1 }
}

/// `old` with `val` written at bit `shift`. `written`: the bits of the
/// field that some store writes (the rest never holds a defined value).
fn insert_bits(f: &mut Function, out: &mut Vec<Inst>, old: Value, val: Value, shift: u32, written: u128) -> Value {
    let fty = f.value_type(old);
    debug_assert!(fty.is_int());
    let vty = f.value_type(val);
    let mut x = convert(f, out, val, vty.as_int());
    if vty.bits() < fty.bits() {
        x = push1(f, out, InstData::Unary { op: UnaryOp::Uext, ty: fty, arg: x }, fty);
    }
    if shift > 0 {
        let (ci, cv) = make_const(f, fty, shift as u128).unwrap();
        out.push(ci);
        x = push1(f, out, InstData::Binary { op: BinaryOp::Ishl, args: [x, cv] }, fty);
    }
    let vmask = bits_mask(vty);
    let keep = mask(fty, !(vmask << shift));
    if keep & written == 0 {
        return x;
    }
    let (ki, kv) = make_const(f, fty, keep).unwrap();
    out.push(ki);
    let cleared = push1(f, out, InstData::Binary { op: BinaryOp::Band, args: [old, kv] }, fty);
    push1(f, out, InstData::Binary { op: BinaryOp::Bor, args: [cleared, x] }, fty)
}
