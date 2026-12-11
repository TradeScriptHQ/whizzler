//! Simple, fast alias analysis.
//!
//! An address is decomposed into `base + constant offset` by following
//! `iadd`/`isub` with constants and the offsets of `stack_addr` /
//! `symbol_addr`. Rules:
//! * distinct stack slots never alias; distinct data/function symbols never
//!   alias; a stack slot never aliases a symbol or TLS object;
//! * a stack slot whose address never escapes (only used as a load/store/
//!   memop address, possibly through constant offsets) aliases nothing but
//!   accesses to the same slot, and is not touched by calls;
//!   A slot whose address is only computed on (indexed, selected, carried
//!   in block params) and used as an address or handed to `nocapture`
//!   parameters is not captured either: see `slot_objects`;
//! * the same base with non-overlapping constant ranges does not alias, nor
//!   with bounded dynamic offsets (`spans`) whose ranges do not overlap;
//! * everything else may alias.

use whizzler_ir::*;
use smallvec::SmallVec;

/// [`crate::util::iconst_of`], inlined: the walks below ask it of most
/// additions.
#[inline(always)]
fn iconst_of(f: &Function, v: Value) -> Option<(Type, u128)> {
    match f.value_inst_data(v)? {
        &InstData::Iconst { ty, imm } => Some((ty, crate::util::mask(ty, imm as i128 as u128))),
        _ => None,
    }
}

/// Whether `v` is an `iconst` (`iconst_of(f, v).is_some()`).
#[inline(always)]
fn is_iconst(f: &Function, v: Value) -> bool {
    matches!(f.value_inst_data(v), Some(InstData::Iconst { .. }))
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Base {
    Slot(StackSlot),
    Sym(Symbol),
    Tls(DataId),
    Val(Value),
    /// Address chain too long to analyze: may alias anything.
    Unknown,
}

/// A memory range: `base + off .. base + off + size` (`size == u64::MAX`
/// means unknown).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Loc {
    pub base: Base,
    pub off: i64,
    pub size: u64,
}

impl Loc {
    pub fn overlaps(&self, o: &Loc, ptr_32: bool) -> bool {
        if self.size == u64::MAX || o.size == u64::MAX {
            return true;
        }
        // Compare both distances modulo the pointer width, including ranges
        // that straddle the boundary between the largest and smallest offsets.
        let distance = |from: i64, to: i64| {
            let d = to.wrapping_sub(from);
            if ptr_32 { u64::from(d as u32) } else { d as u64 }
        };
        self.size != 0 && o.size != 0
            && (distance(self.off, o.off) < self.size || distance(o.off, self.off) < o.size)
    }
    /// True if `self` fully contains `o`.
    pub fn covers(&self, o: &Loc) -> bool {
        self.base == o.base
            && self.size != u64::MAX
            && o.size != u64::MAX
            && self.off <= o.off
            && o.off as i128 + o.size as i128 <= self.off as i128 + self.size as i128
    }
}

/// Decomposes `addr + off` into a base and a constant offset.
pub fn decompose(f: &Function, addr: Value, off: i64) -> (Base, i64) {
    let normalize = |off: i64| if f.ptr_32 { i64::from(off as i32) } else { off };
    let mut v = addr;
    let mut off = off;
    let values = &f.values;
    let insts = &f.insts;
    let mut steps = 0u32;
    loop {
        if steps == 64 {
            return (Base::Unknown, 0);
        }
        match values[v.index()].def {
            ValueDef::Alias(t) => {
                v = t;
                continue;
            }
            ValueDef::Param(..) => break,
            ValueDef::Result(i, _) => {
                steps += 1;
                match insts[i.index()] {
                    InstData::StackAddr { slot, offset } => return (Base::Slot(slot), normalize(off.wrapping_add(i64::from(offset)))),
                    InstData::SymbolAddr { sym, offset } => return (Base::Sym(sym), normalize(off.wrapping_add(i64::from(offset)))),
                    InstData::TlsAddr { data } => return (Base::Tls(data), normalize(off)),
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = arg,
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                        if let Some((_, k)) = iconst_of(f, y) {
                            off = off.wrapping_add(k as u64 as i64);
                            v = x;
                        } else if let Some((_, k)) = iconst_of(f, x) {
                            off = off.wrapping_add(k as u64 as i64);
                            v = y;
                        } else {
                            break;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                        if let Some((_, k)) = iconst_of(f, y) {
                            off = off.wrapping_sub(k as u64 as i64);
                            v = x;
                        } else {
                            break;
                        }
                    }
                    _ => break,
                }
            }
        }
    }
    (Base::Val(v), normalize(off))
}

pub fn loc(f: &Function, addr: Value, off: i64, size: u64) -> Loc {
    let (base, off) = decompose(f, addr, off);
    Loc { base, off, size }
}

/// Lower-bound address facts: per value, a root it is computed from by
/// `nonnull`, constant offsets and non-negative offsets (`exact` when only
/// constants), so that the value is at least `root + off`; and per loop
/// param, a root it never goes below (an induction pointer that starts at
/// `root + lo` and only moves up).
#[derive(Default, PartialEq)]
struct LowerBounds {
    walk: Vec<(Value, i64, bool)>,
    iv: rustc_hash::FxHashMap<Value, (Value, i64)>,
    /// The `stack_addr`s, as roots: their slot and offset.
    slots: rustc_hash::FxHashMap<Value, (StackSlot, i64)>,
}

/// Whether `f` has a loop pointer, the param of a block other than the
/// entry that its edges feed both from elsewhere and back from itself by
/// pointer arithmetic (`nonnull`, `iadd`, `isub`): the shape
/// [`lower_bounds`] gives its facts for (std's sort partition stores
/// through one that starts past `v[0]` and reads `v[0]` in the loop).
/// Without one, the walk is not made. One look at the edges.
fn has_loop_pointer(f: &Function, rpo: &[Block]) -> bool {
    let Some(&entry) = rpo.first() else { return false };
    // Whether `a` is `p` plus or minus some amounts.
    let fed_back = |p: Value, a: Value| -> bool {
        let mut stack: SmallVec<[Value; 8]> = SmallVec::new();
        stack.push(f.resolve(a));
        let mut budget = 16;
        while let Some(v) = stack.pop() {
            if v == p {
                return true;
            }
            budget -= 1;
            if budget == 0 {
                // Conservatively treat a deep chain as a possible induction pointer.
                return true;
            }
            match f.value_inst_data(v) {
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => stack.push(f.resolve(arg)),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                    stack.push(f.resolve(x));
                    stack.push(f.resolve(y));
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, _] }) => stack.push(f.resolve(x)),
                _ => {}
            }
        }
        false
    };
    // Per loop param: fed back from itself (1), from elsewhere (2).
    let mut fed: rustc_hash::FxHashMap<Value, u8> = rustc_hash::FxHashMap::default();
    for &b in rpo {
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..crate::util::num_edges(f, t) {
            let bc = crate::util::edge(f, t, e);
            if bc.block == entry {
                continue;
            }
            for (&p, &a) in f.block_params(bc.block).iter().zip(f.list(bc.args)) {
                if f.value_type(p) == f.pointer_type() {
                    let bits = fed.entry(p).or_default();
                    *bits |= if fed_back(p, a) { 1 } else { 2 };
                    if *bits == 3 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Lower bounds of addresses (see [`LowerBounds`]). A non-negative offset
/// is a "small" integer (a constant below 2^32, a zero-extended 32-bit
/// value, or a counter that only grows by constants up to 2^16 or by
/// zero-extended 16-bit values), possibly scaled by a constant up to 128:
/// such a counter cannot reach 2^56 in any real run, so the scaled offset
/// never wraps (and a valid address does not wrap around the address
/// space).
///
/// With 32-bit addresses no count of turns is out of reach, so nothing
/// rests on one: a small integer is a constant below 2^16 or a zero-extended
/// 16-bit value (no counters, no sums), scaled by up to 128; every offset
/// from a root is at most [`MAX_SPAN_32`] in magnitude, its largest value
/// included; and there are no induction pointers. Whatever is compared then
/// lies within 2^27 bytes, where integer order is address order modulo 2^32.
fn lower_bounds(f: &Function, rpo: &[Block]) -> LowerBounds {
    let p32 = f.ptr_32;
    // A constant from 0 to `max` (a signed `i32` with 32-bit addresses).
    let const_upto = |v: Value, max: u64| -> bool {
        if p32 {
            crate::util::iconst_signed(f, v).is_some_and(|k| (0..=max as i64).contains(&k))
        } else {
            iconst_of(f, v).is_some_and(|(_, k)| k <= u128::from(max))
        }
    };
    let Some(entry) = f.entry_block() else { return LowerBounds::default() };
    if !rpo.iter().any(|&b| b != entry && !f.block_params(b).is_empty()) {
        return LowerBounds::default();
    }
    let n = f.values.len();
    // Incoming edge arguments per block param; params of blocks whose
    // edges do not map one argument per param are left out.
    let mut incoming: rustc_hash::FxHashMap<Value, SmallVec<[Value; 2]>> = rustc_hash::FxHashMap::default();
    let mut bad: rustc_hash::FxHashSet<Block> = rustc_hash::FxHashSet::default();
    for &b in rpo {
        let Some(t) = f.terminator(b) else { continue };
        for e in 0..crate::util::num_edges(f, t) {
            let bc = crate::util::edge(f, t, e);
            let ps = f.block_params(bc.block);
            let args = f.list(bc.args);
            if args.len() != ps.len() || matches!(f.inst(t), InstData::Invoke { .. }) {
                bad.insert(bc.block);
                continue;
            }
            for (&p, &a) in ps.iter().zip(args) {
                incoming.entry(p).or_default().push(f.resolve(a));
            }
        }
    }
    incoming.retain(|p, _| matches!(f.value_def(*p), ValueDef::Param(b, _) if b != entry && !bad.contains(&b)));
    if incoming.is_empty() {
        return LowerBounds::default();
    }
    let tiny = |v: Value| match f.value_inst_data(v) {
        Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => f.value_type(arg).bits() <= 16,
        _ => const_upto(v, 1 << 16),
    };
    // Which values are small: only a sum of two non-constants asks, and
    // most functions have none, so the fixpoint runs when the first one
    // does.
    let compute_small = || -> Vec<bool> {
        let mut small = vec![false; n];
        let inst_small = |small: &[bool], i: Inst| -> bool {
            match *f.inst(i) {
                InstData::Unary { op: UnaryOp::Uext, arg, .. } => f.value_type(arg).bits() <= if p32 { 16 } else { 32 },
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } if !p32 => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    (small[x.index()] && tiny(y)) || (tiny(x) && small[y.index()])
                }
                InstData::Binary { .. } => false,
                _ => const_upto(f.first_result(i), if p32 { (1 << 16) - 1 } else { (1 << 32) - 1 }),
            }
        };
        // Only an addition depends on other values (hence on the params): the
        // first walk computes every instruction and lists the additions, in
        // order, for the walks after it.
        let mut adds: Vec<Inst> = Vec::new();
        let mut first = true;
        let mut recompute = |small: &mut Vec<bool>| {
            if !first {
                for &i in &adds {
                    let r = f.first_result(i);
                    small[r.index()] = inst_small(small, i);
                }
                return;
            }
            first = false;
            for &b in rpo {
                for &i in f.block_insts(b) {
                    if f.num_results(i) == 1 {
                        let r = f.first_result(i);
                        small[r.index()] = inst_small(small, i);
                        if matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. }) {
                            adds.push(i);
                        }
                    }
                }
            }
        };
        // Optimistic fixpoint: params start small and only lose it (with
        // 32-bit addresses, a param is never small).
        for p in incoming.keys() {
            small[p.index()] = !p32 && f.value_type(*p).is_int();
        }
        let mut converged = false;
        for _ in 0..16 {
            recompute(&mut small);
            let mut changed = false;
            for (p, args) in &incoming {
                if small[p.index()] && !args.iter().all(|a| small[a.index()]) {
                    small[p.index()] = false;
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            for p in incoming.keys() {
                small[p.index()] = false;
            }
            recompute(&mut small);
        }
        small
    };
    let mut small: Option<Vec<bool>> = None;
    let nonneg = |small: &[bool], v: Value| -> bool {
        if small[v.index()] {
            return true;
        }
        match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, c] }) => small[f.resolve(x).index()] && iconst_of(f, c).is_some_and(|(_, k)| k <= 7),
            Some(&InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) => {
                let (x, y) = (f.resolve(x), f.resolve(y));
                (small[x.index()] && iconst_of(f, y).is_some_and(|(_, k)| k <= 128)) || (small[y.index()] && iconst_of(f, x).is_some_and(|(_, k)| k <= 128))
            }
            _ => false,
        }
    };
    let mut slots: rustc_hash::FxHashMap<Value, (StackSlot, i64)> = rustc_hash::FxHashMap::default();
    let mut walk = vec![(Value::INVALID, 0i64, true); n];
    // With 32-bit addresses: the largest offset from the root (the
    // smallest is in `walk`), which bounds what the walk follows.
    let mut top = if p32 { vec![0i64; n] } else { Vec::new() };
    // The most a non-negative offset adds with 32-bit addresses: a small
    // integer (below 2^16 + 1) times 128.
    const NONNEG_32: i64 = ((1 << 16) + 1) * 128;
    let mut defb = vec![Block::INVALID; n];
    let get = |walk: &[(Value, i64, bool)], v: Value| -> (Value, i64, bool) {
        let w = walk[v.index()];
        if w.0.is_valid() { w } else { (v, 0, true) }
    };
    for &b in rpo {
        for &p in f.block_params(b) {
            defb[p.index()] = b;
        }
        for &i in f.block_insts(b) {
            if f.num_results(i) != 1 {
                continue;
            }
            let r = f.first_result(i);
            defb[r.index()] = b;
            if f.value_type(r) != f.pointer_type() {
                continue;
            }
            let off = |w: (Value, i64, bool), k: Option<i64>| match k {
                Some(o) => (w.0, o, w.2),
                None => (r, 0, true),
            };
            // An added constant (a signed `i32` with 32-bit addresses).
            let k_of = |k: u128| if p32 { i64::from(k as u32 as i32) } else { k as u64 as i64 };
            let top_of = |top: &[i64], v: Value| if walk[v.index()].0.is_valid() { top[v.index()] } else { 0 };
            // With 32-bit addresses, the largest offset of the result.
            let mut hi = 0i64;
            let w = match *f.inst(i) {
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    let arg = f.resolve(arg);
                    if p32 {
                        hi = top_of(&top, arg);
                    }
                    get(&walk, arg)
                }
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    if let Some((_, k)) = iconst_of(f, y) {
                        let w = get(&walk, x);
                        if p32 {
                            hi = top_of(&top, x).saturating_add(k_of(k));
                        }
                        off(w, w.1.checked_add(k_of(k)))
                    } else if let Some((_, k)) = iconst_of(f, x) {
                        let w = get(&walk, y);
                        if p32 {
                            hi = top_of(&top, y).saturating_add(k_of(k));
                        }
                        off(w, w.1.checked_add(k_of(k)))
                    } else {
                        let small = small.get_or_insert_with(&compute_small);
                        let base = if nonneg(small, y) {
                            Some(x)
                        } else if nonneg(small, x) {
                            Some(y)
                        } else {
                            None
                        };
                        match base {
                            Some(base) => {
                                let w = get(&walk, base);
                                if p32 {
                                    hi = top_of(&top, base).saturating_add(NONNEG_32);
                                }
                                (w.0, w.1, false)
                            }
                            None => (r, 0, true),
                        }
                    }
                }
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => match iconst_of(f, y) {
                    Some((_, k)) => {
                        let x = f.resolve(x);
                        let w = get(&walk, x);
                        if p32 {
                            hi = top_of(&top, x).saturating_sub(k_of(k));
                        }
                        off(w, w.1.checked_sub(k_of(k)))
                    }
                    None => (r, 0, true),
                },
                InstData::StackAddr { slot, offset } => {
                    slots.insert(r, (slot, i64::from(offset)));
                    (r, 0, true)
                }
                _ => (r, 0, true),
            };
            if p32 {
                // Every offset from the root stays within the window.
                if w.0 == r || w.1 < -MAX_SPAN_32 || hi > MAX_SPAN_32 || hi < w.1 {
                    walk[r.index()] = (r, 0, true);
                    top[r.index()] = 0;
                } else {
                    walk[r.index()] = w;
                    top[r.index()] = hi;
                }
                continue;
            }
            walk[r.index()] = w;
        }
    }
    // A pointer that only moves up in a loop can wrap around 32 bits.
    if p32 {
        return LowerBounds { walk, iv: rustc_hash::FxHashMap::default(), slots };
    }
    // Induction pointers: every incoming value is the param itself plus a
    // non-negative amount, or at least one common root (defined in a block
    // that strictly dominates the param's) plus a constant, possibly
    // through a sibling param already known to be such a pointer (rounds,
    // so that only established facts are used).
    let mut iv: rustc_hash::FxHashMap<Value, (Value, i64)> = rustc_hash::FxHashMap::default();
    let mut ana = None;
    for _ in 0..3 {
        let mut added = false;
        for (&p, args) in &incoming {
            if iv.contains_key(&p) {
                continue;
            }
            let mut root = None;
            let mut lo = i64::MAX;
            let mut ok = true;
            for &a in args {
                let (mut r, mut o, _) = get(&walk, a);
                if r == p {
                    // Moving up by a bounded step: the IR does not say which
                    // adds are in bounds, and a large enough step (as from
                    // `wrapping_byte_add`) wraps around in a few turns. At
                    // this cap, wrapping takes over 2^40 turns.
                    ok &= (0..=MAX_IV_STEP).contains(&o);
                    continue;
                }
                // Through a sibling (a param of the same block): a root
                // defined outside stays, so that accesses based on it
                // directly compare exactly.
                if let Some(&(r2, lo2)) = iv.get(&r).filter(|_| defb[r.index()] == defb[p.index()]) {
                    match lo2.checked_add(o) {
                        Some(x) => (r, o) = (r2, x),
                        None => ok = false,
                    }
                }
                if root.is_some_and(|x| x != r) {
                    ok = false;
                }
                if !ok {
                    break;
                }
                root = Some(r);
                lo = lo.min(o);
            }
            let Some(root) = root else { continue };
            if !ok {
                continue;
            }
            let (pb, rb) = (defb[p.index()], defb[root.index()]);
            if !pb.is_valid() || !rb.is_valid() || rb == pb {
                continue;
            }
            let a = ana.get_or_insert_with(|| crate::util::analyses_dom(f));
            if a.dom_tree().dominates(rb, pb) {
                iv.insert(p, (root, lo));
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    LowerBounds { walk, iv, slots }
}

/// A dynamic address: it is `base + o` for some `lo <= o <= hi`.
type Span = (Base, i64, i64);
type Spans = rustc_hash::FxHashMap<Value, Span>;

/// Offsets past this are not followed: sums of two of them and an access
/// size stay far from the width of an address.
const MAX_SPAN: i64 = 1 << 48;

/// [`MAX_SPAN`] for 32-bit addresses. Every span, offset and size compared
/// is at most 2^24 in magnitude, so two ranges that are apart as integers
/// lie within 2^27 bytes of each other and stay apart modulo 2^32: a
/// wrapping address is never taken for a distant one.
const MAX_SPAN_32: i64 = 1 << 24;
/// The most an induction pointer may move up per turn for [`lower_bounds`] to take it as only moving up: a pointer
/// can wrap only after more than 2^40 turns.
const MAX_IV_STEP: i64 = 1 << 24;

/// The largest span, offset or size followed for `f`'s address width.
#[inline]
fn max_span(ptr_32: bool) -> i64 {
    if ptr_32 { MAX_SPAN_32 } else { MAX_SPAN }
}

fn span_of(f: &Function, spans: &Spans, v: Value) -> Option<Span> {
    let max = max_span(f.ptr_32);
    let (base, off) = decompose(f, v, 0);
    let (base, lo, hi) = match base {
        Base::Unknown => return None,
        Base::Val(r) => spans.get(&r).copied().unwrap_or((base, 0, 0)),
        _ => (base, 0, 0),
    };
    let (lo, hi) = (lo.checked_add(off)?, hi.checked_add(off)?);
    (lo >= -max && hi <= max).then_some((base, lo, hi))
}

/// The bounded dynamic addresses of `f`: a base plus or minus an integer
/// that its own definition bounds (`(x & 7) << 3`, a zero-extended narrow
/// integer times a constant), and selects and block params (but not loop
/// headers) of addresses over one base. Only arithmetic is used: nothing is
/// assumed of the object the base points to.
///
/// The walk goes one block and instruction at a time, along with the other
/// walks of [`AliasInfo::compute_with_order_and_ctx`].
struct SpanWalk {
    spans: Spans,
    /// Per block: the edges into it seen so far and their number (empty
    /// when no block but the entry has an `i64` param).
    edges: Vec<(u32, u32)>,
    /// Per param (indexed by `Value::index()`): 0 = unseen, 1 = Some(span), 2 = None.
    joined_state: Vec<u8>,
    joined_val: Vec<Span>,
    joined_dirty: Vec<u32>,
    entry: Option<Block>,
}

#[derive(Default)]
struct AliasScratch {
    taint_seen: Vec<bool>,
    span_edges: Vec<(u32, u32)>,
    joined_state: Vec<u8>,
    joined_val: Vec<Span>,
    joined_dirty: Vec<u32>,
    slot_of: Vec<StackSlot>,
    root: Vec<u32>,
    taint: Vec<u32>,
    spans: Spans,
}

thread_local! {
    static ALIAS_SCRATCH: std::cell::RefCell<AliasScratch> = std::cell::RefCell::new(AliasScratch::default());
}

impl SpanWalk {
    fn new(
        f: &Function,
        rpo: &[Block],
        mut spans: Spans,
        mut edges: Vec<(u32, u32)>,
        mut joined_state: Vec<u8>,
        mut joined_val: Vec<Span>,
        mut joined_dirty: Vec<u32>,
    ) -> SpanWalk {
        let entry = rpo.first().copied();
        spans.clear();
        edges.clear();
        for &idx in &joined_dirty {
            if let Some(s) = joined_state.get_mut(idx as usize) {
                *s = 0;
            }
        }
        joined_dirty.clear();
        if rpo.iter().any(|&b| Self::carries(f, entry, b)) {
            edges.resize(f.blocks.len(), (0, 0));
            for &b in rpo {
                if let Some(t) = f.terminator(b) {
                    match *f.inst(t) {
                        InstData::Jump { dest } => edges[dest.block.index()].1 += 1,
                        InstData::Brif { then_dest, else_dest, .. } => {
                            edges[then_dest.block.index()].1 += 1;
                            edges[else_dest.block.index()].1 += 1;
                        }
                        InstData::Invoke { normal, unwind, .. } => {
                            edges[normal.block.index()].1 += 1;
                            edges[unwind.block.index()].1 += 1;
                        }
                        InstData::Switch { table, .. } => {
                            let sw = &f.switches[table.index()];
                            for &(_, bc) in &sw.cases {
                                edges[bc.block.index()].1 += 1;
                            }
                            edges[sw.default.block.index()].1 += 1;
                        }
                        _ => {}
                    }
                }
            }
            if joined_state.len() < f.values.len() {
                joined_state.resize(f.values.len(), 0);
                joined_val.resize(f.values.len(), (Base::Unknown, 0, 0));
            }
        }
        SpanWalk { spans, edges, joined_state, joined_val, joined_dirty, entry }
    }

    #[inline]
    fn carries(f: &Function, entry: Option<Block>, b: Block) -> bool {
        Some(b) != entry && f.block_params(b).iter().any(|&p| f.value_type(p) == f.pointer_type())
    }

    fn bound(f: &Function, v: Value) -> Option<i64> {
        let v = f.resolve(v);
        let m = match f.value_inst_data(v) {
            None
            | Some(
                InstData::Call { .. }
                | InstData::CallIndirect { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Overflow { .. },
            ) => return None,
            Some(&InstData::Load { flags, .. }) if !flags.contains(MemFlags::BOOL) => return None,
            Some(&InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) => {
                let (x, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                    (_, Some((_, k))) => (x, k),
                    (Some((_, k)), _) => (y, k),
                    _ => return None,
                };
                crate::instcombine::umax_upto(f, x, 0, 3).checked_mul(k)?
            }
            _ => crate::instcombine::umax_upto(f, v, 0, 3),
        };
        (m <= max_span(f.ptr_32) as u128).then_some(m as i64)
    }

    #[inline]
    fn hull(a: Span, b: Span) -> Option<Span> {
        (a.0 == b.0).then(|| (a.0, a.1.min(b.1), a.2.max(b.2)))
    }

    #[inline(always)]
    fn block_start(&mut self, f: &Function, b: Block) {
        if !self.edges.is_empty() && self.edges[b.index()].0 == self.edges[b.index()].1 && Self::carries(f, self.entry, b) {
            for &p in f.block_params(b) {
                if self.joined_state[p.index()] == 1 {
                    self.spans.insert(p, self.joined_val[p.index()]);
                }
            }
        }
    }

    #[inline(always)]
    fn inst(&mut self, f: &Function, i: Inst, d: &InstData) {
        let s = match *d {
            InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args: [x, y] } => {
                let r = f.first_result(i);
                if f.value_type(r) != f.pointer_type() || is_iconst(f, y) || is_iconst(f, x) {
                    return;
                }
                let (root, m) = match (Self::bound(f, y), op) {
                    (Some(m), _) => (x, m),
                    (None, BinaryOp::Iadd) => match Self::bound(f, x) {
                        Some(m) => (y, m),
                        None => return,
                    },
                    _ => return,
                };
                let (down, up) = if op == BinaryOp::Iadd { (0, m) } else { (m, 0) };
                // (Both bounds are at most twice the largest span in
                // magnitude here.)
                span_of(f, &self.spans, root).map(|(base, lo, hi)| (base, lo - down, hi + up))
            }
            InstData::Select { args: [x, y], .. } if f.value_type(f.first_result(i)) == f.pointer_type() => {
                match (span_of(f, &self.spans, x), span_of(f, &self.spans, y)) {
                    (Some(x), Some(y)) => Self::hull(x, y),
                    _ => None,
                }
            }
            _ => return,
        };
        let max = max_span(f.ptr_32);
        if let Some(s) = s.filter(|s| s.1 >= -max && s.2 <= max) {
            self.spans.insert(f.first_result(i), s);
        }
    }

    #[inline(always)]
    fn edge_dest(&mut self, f: &Function, bc: BlockCall) {
        if self.edges.is_empty() {
            return;
        }
        self.edges[bc.block.index()].0 += 1;
        if Some(bc.block) == self.entry {
            return;
        }
        let ps = f.block_params(bc.block);
        if ps.is_empty() {
            return;
        }
        for (k, &a) in f.list(bc.args).iter().enumerate() {
            let Some(&p) = ps.get(k) else { continue };
            let pi = p.index();
            let st = self.joined_state[pi];
            if st == 2 || f.value_type(p) != f.pointer_type() {
                continue;
            }
            let s = span_of(f, &self.spans, a);
            if st == 0 {
                self.joined_dirty.push(pi as u32);
                match s {
                    Some(sp) => {
                        self.joined_state[pi] = 1;
                        self.joined_val[pi] = sp;
                    }
                    None => self.joined_state[pi] = 2,
                }
            } else {
                match s.and_then(|y| Self::hull(self.joined_val[pi], y)) {
                    Some(sp) => self.joined_val[pi] = sp,
                    None => self.joined_state[pi] = 2,
                }
            }
        }
    }
}

#[inline(always)]
fn resolve_value<const RESOLVED: bool>(f: &Function, v: Value) -> Value {
    if RESOLVED {
        debug_assert!(!matches!(f.values[v.index()].def, ValueDef::Alias(_)));
        v
    } else {
        f.resolve(v)
    }
}

const ROOT_NONE: u32 = u32::MAX; // not computed / not derived
const ROOT_MIXED: u32 = u32::MAX - 1; // several roots, or a root and something else

/// For each value: the `noalias` entry param it is derived from by pointer
/// arithmetic (`nonnull`, `iadd`/`isub` with a non-pointer operand,
/// `select` and block params agreeing on one root), as a param index.
///
/// The rounds go one block and instruction at a time: the first one along
/// with the other walks of [`AliasInfo::compute_with_order_and_ctx`], the others
/// (if any) in [`RootWalk::finish`].
struct RootWalk {
    root: Vec<u32>,
    /// Whether some edge carries to a param that has a root (the recheck
    /// in [`Self::finish`] has nothing to do otherwise).
    rooted: bool,
    changed: bool,
    param_changed: bool,
}

impl RootWalk {
    /// `Err` holds the result when there is no walk to make.
    fn new(f: &Function, mut root: Vec<u32>) -> Result<RootWalk, Vec<u32>> {
        // (`root_of` reads a missing entry as `ROOT_NONE`.)
        if f.noalias_args.is_empty() {
            root.clear();
            return Err(root);
        }
        root.clear();
        root.resize(f.values.len(), ROOT_NONE);
        let Some(entry) = f.entry_block() else { return Err(root) };
        let params = f.block_params(entry);
        for &i in &f.noalias_args {
            if let Some(&p) = params.get(i as usize) {
                root[p.index()] = i;
            }
        }
        Ok(RootWalk { root, rooted: false, changed: false, param_changed: false })
    }

    // A value is "plain" (no root) unless it is computed from a root; plain
    // values never change, so only rooted ones need the fixpoint.
    #[inline]
    fn join(a: u32, b: u32) -> u32 {
        if a == ROOT_NONE { b } else if b == ROOT_NONE || a == b { a } else { ROOT_MIXED }
    }

    /// The root of the result of `d`, if it is pointer arithmetic.
    #[inline(always)]
    fn of<const RESOLVED: bool>(f: &Function, root: &[u32], d: &InstData) -> Option<u32> {
        Some(match *d {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => root[resolve_value::<RESOLVED>(f, arg).index()],
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                let (rx, ry) = (root[resolve_value::<RESOLVED>(f, x).index()], root[resolve_value::<RESOLVED>(f, y).index()]);
                match (rx, ry) {
                    (ROOT_NONE, r) | (r, ROOT_NONE) => r,
                    _ => ROOT_MIXED,
                }
            }
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                if root[resolve_value::<RESOLVED>(f, y).index()] == ROOT_NONE {
                    root[resolve_value::<RESOLVED>(f, x).index()]
                } else {
                    ROOT_MIXED
                }
            }
            InstData::Select { args: [x, y], .. } => {
                let (rx, ry) = (root[resolve_value::<RESOLVED>(f, x).index()], root[resolve_value::<RESOLVED>(f, y).index()]);
                if rx == ROOT_NONE || ry == ROOT_NONE { if rx == ry { ROOT_NONE } else { ROOT_MIXED } } else { Self::join(rx, ry) }
            }
            _ => return None,
        })
    }

    #[inline(always)]
    fn inst<const RESOLVED: bool>(&mut self, f: &Function, i: Inst, d: &InstData) {
        let Some(r) = Self::of::<RESOLVED>(f, &self.root, d) else { return };
        let v = f.first_result(i);
        let root = &mut self.root;
        if r != root[v.index()] && root[v.index()] != ROOT_MIXED {
            root[v.index()] = if root[v.index()] == ROOT_NONE { r } else { Self::join(root[v.index()], r) };
            self.changed = true;
        }
    }

    /// Block params: all incoming arguments must agree.
    #[inline(always)]
    fn edge_dest<const RESOLVED: bool>(&mut self, f: &Function, bc: BlockCall) {
        if bc.args.is_empty() {
            return;
        }
        let ps = f.block_params(bc.block);
        for (k, &a) in f.list(bc.args).iter().enumerate() {
            let pv = ps[k];
            let ra = self.root[resolve_value::<RESOLVED>(f, a).index()];
            let cur = self.root[pv.index()];
            self.rooted |= (cur & ra) != ROOT_NONE;
            if cur == ROOT_MIXED || ra == cur {
                continue;
            }
            self.root[pv.index()] = if cur == ROOT_NONE { ra } else { ROOT_MIXED };
            self.changed = true;
            self.param_changed = true;
        }
    }

    #[inline(always)]
    fn block_end<const RESOLVED: bool>(&mut self, f: &Function, b: Block) {
        let Some(t) = f.terminator(b) else { return };
        f.for_each_dest(t, |bc| self.edge_dest::<RESOLVED>(f, *bc));
    }

    /// The rounds after the first one (made by the caller), and the result.
    fn finish<const RESOLVED: bool>(mut self, f: &Function, rpo: &[Block]) -> Vec<u32> {
        let mut converged = false;
        for round in 0..8 {
            if round > 0 {
                self.changed = false;
                self.param_changed = false;
                for &b in rpo {
                    for &i in f.block_insts(b) {
                        self.inst::<RESOLVED>(f, i, f.inst(i));
                    }
                    self.block_end::<RESOLVED>(f, b);
                }
            }
            if !self.changed || !self.param_changed {
                converged = true;
                break;
            }
        }
        if !converged {
            return Vec::new();
        }
        let mut root = self.root;
        if !self.rooted {
            return root;
        }
        // A param that some edge feeds with a plain value is not rooted: the
        // join above treats "plain" as "unknown yet"; recheck every edge and
        // propagate any newly mixed params to their derived values.
        let mut mixed_any = false;
        for &b in rpo {
            if let Some(t) = f.terminator(b) {
                f.for_each_dest(t, |bc| {
                    for (k, &a) in f.list(bc.args).iter().enumerate() {
                        let pv = f.block_params(bc.block)[k];
                        if root[pv.index()] != ROOT_NONE && root[pv.index()] != ROOT_MIXED && root[resolve_value::<RESOLVED>(f, a).index()] == ROOT_NONE {
                            root[pv.index()] = ROOT_MIXED;
                            mixed_any = true;
                        }
                    }
                });
            }
        }
        if mixed_any {
            let mut prop_converged = false;
            for _ in 0..8 {
                let mut changed = false;
                for &b in rpo {
                    for &i in f.block_insts(b) {
                        let Some(r) = Self::of::<RESOLVED>(f, &root, f.inst(i)) else { continue };
                        let v = f.first_result(i);
                        if r == ROOT_MIXED && root[v.index()] != ROOT_MIXED {
                            root[v.index()] = ROOT_MIXED;
                            changed = true;
                        }
                    }
                    if let Some(t) = f.terminator(b) {
                        f.for_each_dest(t, |bc| {
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                let pv = f.block_params(bc.block)[k];
                                if root[resolve_value::<RESOLVED>(f, a).index()] == ROOT_MIXED && root[pv.index()] != ROOT_MIXED {
                                    root[pv.index()] = ROOT_MIXED;
                                    changed = true;
                                }
                            }
                        });
                    }
                }
                if !changed {
                    prop_converged = true;
                    break;
                }
            }
            if !prop_converged {
                return Vec::new();
            }
        }
        root
    }
}

/// What the `noalias` entry params (the first 32 of `f.noalias_args`, one
/// bit each) flow into.
///
/// Returns, per value, the params it may be computed from (any instruction
/// but a memory read, a call or a compare carries its operands over), and
/// the params this function may keep a copy of: a value computed from one is
/// stored, or handed to a call that may keep it. A param that is not kept
/// is only ever named by the values that carry its bit, so an address
/// without the bit is not based on it: by `noalias`, the two do not reach
/// the same memory while one of them writes it.
///
/// The rounds go one block and instruction at a time: the first one along
/// with the other walks of [`AliasInfo::compute_with_order_and_ctx`], the others
/// (if any) in [`TaintWalk::finish`].
struct TaintWalk<'a> {
    cx: Option<&'a crate::PassCtx<'a>>,
    taint: Vec<u32>,
    active: u32,
    seen: Vec<bool>,
    captured: u32,
    again: bool,
}

impl<'a> TaintWalk<'a> {
    /// `Err` holds the result when there is no walk to make.
    fn new(
        f: &Function,
        rpo: &[Block],
        cx: Option<&'a crate::PassCtx<'a>>,
        mut taint: Vec<u32>,
        mut seen: Vec<bool>,
    ) -> Result<TaintWalk<'a>, (Vec<u32>, u32, Vec<bool>)> {
        let Some(&entry) = rpo.first() else {
            taint.clear();
            return Err((taint, u32::MAX, seen));
        };
        let params = f.block_params(entry);
        taint.clear();
        taint.resize(f.values.len(), 0u32);
        let mut active = 0u32;
        for (k, &i) in f.noalias_args.iter().enumerate().take(32) {
            if let Some(&p) = params.get(i as usize) {
                taint[p.index()] |= 1 << k;
                active |= 1 << k;
            }
        }
        if active == 0 {
            taint.clear();
            return Err((taint, u32::MAX, seen));
        }
        seen.clear();
        seen.resize(f.blocks.len(), false);
        Ok(TaintWalk { cx, taint, active, seen, captured: 0, again: false })
    }

    #[inline(always)]
    fn block_start(&mut self, b: Block) {
        self.seen[b.index()] = true;
    }

    #[inline(always)]
    fn inst<const RESOLVED: bool>(&mut self, f: &Function, i: Inst, d: &InstData) {
        let cx = self.cx;
        let taint = &mut self.taint;
        let captured = &mut self.captured;
        let t = |taint: &[u32], v: Value| taint[resolve_value::<RESOLVED>(f, v).index()];
        match *d {
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Vconst { .. }
            | InstData::StackAddr { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::VariadicStart
            | InstData::LandingPad
            | InstData::Fence { .. }
            | InstData::Trap { .. }
            | InstData::Load { .. }
            | InstData::AtomicLoad { .. }
            | InstData::Icmp { .. }
            | InstData::Fcmp { .. } => {}
            InstData::Store { value, .. } | InstData::AtomicStore { value, .. } | InstData::AtomicRmw { value, .. } => *captured |= t(taint, value),
            InstData::AtomicCas { expected, replacement, .. } => *captured |= t(taint, expected) | t(taint, replacement),
            InstData::MemOp { kind, args: [_, src, len] } => {
                *captured |= t(taint, len);
                if kind == MemOpKind::Set {
                    *captured |= t(taint, src);
                }
            }
            InstData::Call { callee, args } => {
                // Nothing of this function runs after a call that does
                // not return, unless it unwinds into this function's
                // cleanup.
                let noreturn = cx.is_some_and(|c| c.decls.func(callee).noreturn && !c.may_unwind(callee));
                if !noreturn {
                    let s = cx.and_then(|c| crate::fnattr::summary_of(c, callee));
                    for (j, &a) in f.list(args).iter().enumerate() {
                        if !s.is_some_and(|s| s.arg_nocapture(j)) {
                            *captured |= t(taint, a);
                        }
                    }
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                let abi = crate::fnattr::abi_nocapture(&f.sigs[sig.index()]);
                *captured |= t(taint, callee);
                for (j, &a) in f.list(args).iter().enumerate() {
                    if j >= crate::fnattr::MAX_ARGS || abi >> j & 1 == 0 {
                        *captured |= t(taint, a);
                    }
                }
            }
            InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                f.for_each_dest(i, |bc| {
                    let ps = f.block_params(bc.block);
                    for (k, &a) in f.list(bc.args).iter().enumerate() {
                        let ta = taint[resolve_value::<RESOLVED>(f, a).index()];
                        let Some(&pv) = ps.get(k) else { continue };
                        if ta & !taint[pv.index()] != 0 {
                            taint[pv.index()] |= ta;
                            // The uses of the param were already
                            // looked at: once more.
                            self.again |= self.seen[bc.block.index()];
                        }
                    }
                });
            }
            InstData::Unary { arg, .. } => {
                let ta = taint[resolve_value::<RESOLVED>(f, arg).index()];
                if ta != 0 {
                    taint[f.first_result(i).index()] |= ta;
                }
            }
            InstData::Binary { args: [a, b], .. } => {
                let ta = taint[resolve_value::<RESOLVED>(f, a).index()] | taint[resolve_value::<RESOLVED>(f, b).index()];
                if ta != 0 {
                    taint[f.first_result(i).index()] |= ta;
                }
            }
            InstData::Select { cond, args: [a, b] } => {
                let ta = taint[resolve_value::<RESOLVED>(f, cond).index()] | taint[resolve_value::<RESOLVED>(f, a).index()] | taint[resolve_value::<RESOLVED>(f, b).index()];
                if ta != 0 {
                    taint[f.first_result(i).index()] |= ta;
                }
            }
            InstData::Return { .. } => {}
            _ => {
                if f.num_results(i) == 0 {
                    // Any other consumer (a return aside: nothing
                    // runs after it) is taken to keep the value.
                    f.for_each_arg(i, |v| *captured |= taint[resolve_value::<RESOLVED>(f, v).index()]);
                    return;
                }
                let mut ta = 0;
                f.for_each_arg(i, |v| ta |= taint[resolve_value::<RESOLVED>(f, v).index()]);
                if ta != 0 {
                    for r in f.inst_results(i) {
                        taint[r.index()] |= ta;
                    }
                }
            }
        }
    }

    /// The rounds after the first one (made by the caller), and the result.
    fn finish<const RESOLVED: bool>(mut self, f: &Function, rpo: &[Block]) -> (Vec<u32>, u32, Vec<bool>) {
        for round in 0.. {
            if round == 8 {
                return (Vec::new(), u32::MAX, self.seen);
            }
            if round > 0 {
                self.again = false;
                self.captured = 0;
                self.seen.fill(false);
                for &b in rpo {
                    self.block_start(b);
                    for &i in f.block_insts(b) {
                        self.inst::<RESOLVED>(f, i, f.inst(i));
                    }
                }
            }
            // Only an uncaptured parameter's bit is queried. Taint grows
            // monotonically, so later rounds cannot make one private again.
            if self.captured == self.active {
                return (Vec::new(), u32::MAX, self.seen);
            }
            if !self.again {
                break;
            }
        }
        (self.taint, self.captured, self.seen)
    }
}

struct SlotFacts {
    escaped: BitSet,
    captured: BitSet,
    slot_of: Vec<StackSlot>,
    /// See [`slot_objects`]; empty when `slot_of` says it all.
    object: Vec<StackSlot>,
    fresh: Vec<(Value, u32, Block)>,
    /// Definition numbers when `fresh` is not empty (see `AliasInfo::seq`).
    seq: Vec<(u32, Block)>,
}

/// The slot each value points into, also through dynamic offsets, `select`s
/// and block params, and the slots whose address may be kept: some value
/// that points into them goes where this cannot follow it.
///
/// The slots of the values are a guess (found in a few rounds) that a last
/// walk checks one instruction at a time: an instruction whose operands
/// and result do not fit captures every slot they are said to point into.
/// So a value that points into a slot that is not captured is always known
/// to, and one that is said to point into such a slot does.
///
/// Arithmetic stays inside an object: an address plus an integer that was
/// not made from an address of the same object points into that object or
/// is not dereferenced. Where such an integer could come from (a difference
/// of addresses of two objects, a truncation, ...) counts as a capture.
/// Comparing addresses of two objects does as well: what follows may use
/// one for the other.
fn slot_objects(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>) -> (Vec<StackSlot>, BitSet) {
    const NONE: StackSlot = StackSlot::INVALID;
    let mut obj = vec![NONE; f.values.len()];
    let entry = rpo.first().copied();
    // The slot of the result of an instruction that carries an address.
    #[inline(always)]
    fn carried(f: &Function, obj: &[StackSlot], d: &InstData) -> Option<StackSlot> {
        const NONE: StackSlot = StackSlot::INVALID;
        let of = |v: Value| obj[f.resolve(v).index()];
        Some(match *d {
            InstData::StackAddr { slot, .. } => slot,
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => of(arg),
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => match (of(x), of(y)) {
                (s, NONE) | (NONE, s) => s,
                _ => NONE,
            },
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => match (of(x), of(y)) {
                (s, NONE) => s,
                _ => NONE,
            },
            InstData::Select { args: [x, y], .. } if of(x) == of(y) => of(x),
            InstData::Select { .. } => NONE,
            _ => return None,
        })
    }
    for _ in 0..4 {
        let mut again = false;
        for &b in rpo {
            for &i in f.block_insts(b) {
                if let Some(s) = carried(f, &obj, f.inst(i))
                    && s.is_valid()
                {
                    obj[f.first_result(i).index()] = s;
                }
            }
            let Some(t) = f.terminator(b) else { continue };
            f.for_each_dest(t, |bc| {
                if Some(bc.block) == entry {
                    return;
                }
                for (&p, &a) in f.block_params(bc.block).iter().zip(f.list(bc.args)) {
                    let s = obj[f.resolve(a).index()];
                    if s.is_valid() && !obj[p.index()].is_valid() {
                        obj[p.index()] = s;
                        again = true;
                    }
                }
            });
        }
        if !again {
            break;
        }
    }
    let mut captured = BitSet::new(f.slots.len());
    for &b in rpo {
        for &i in f.block_insts(b) {
            let of = |v: Value| obj[f.resolve(v).index()];
            let mut cap = |s: StackSlot| {
                if s.is_valid() {
                    captured.insert(s.index());
                }
            };
            match *f.inst(i) {
                InstData::StackAddr { slot, .. } => {
                    if of(f.first_result(i)) != slot {
                        cap(slot);
                        cap(of(f.first_result(i)));
                    }
                }
                InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } | InstData::Select { .. } => {
                    // (The result may have been replaced by another value.)
                    let r = obj[f.first_result(i).index()];
                    let expected = carried(f, &obj, f.inst(i)).unwrap_or(NONE);
                    let difference = matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if of(x) == of(y));
                    if r != expected || (!expected.is_valid() && !difference) {
                        cap(r);
                        f.for_each_arg(i, |v| cap(of(v)));
                    }
                    if let InstData::Select { cond, .. } = *f.inst(i) {
                        cap(of(cond));
                    }
                }
                // Two addresses of one object compare by their offsets.
                InstData::Icmp { args: [x, y], .. } if of(x) == of(y) => {}
                InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Vconst { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::VariadicStart
            | InstData::LandingPad
            | InstData::Fence { .. }
            | InstData::Trap { .. }
            | InstData::Load { .. }
            | InstData::AtomicLoad { .. } => {}
                InstData::Store { value, .. } | InstData::AtomicStore { value, .. } | InstData::AtomicRmw { value, .. } => cap(of(value)),
                InstData::AtomicCas { expected, replacement, .. } => {
                    cap(of(expected));
                    cap(of(replacement));
                }
                InstData::MemOp { kind, args } => {
                    cap(of(args[2]));
                    if kind == MemOpKind::Set {
                        cap(of(args[1]));
                    }
                }
                InstData::Call { callee, args } if let Some(cx) = cx => {
                    let noreturn = crate::fnattr::ignores_noreturn_call(cx.decls, callee);
                    let s = crate::fnattr::summary_of(cx, callee);
                    for (j, &a) in f.list(args).iter().enumerate() {
                        if !noreturn && !s.is_some_and(|s| s.arg_nocapture(j)) {
                            cap(of(a));
                        }
                    }
                }
                InstData::CallIndirect { sig, callee, args } if cx.is_some() => {
                    let abi = crate::fnattr::abi_nocapture(&f.sigs[sig.index()]);
                    cap(of(callee));
                    for (j, &a) in f.list(args).iter().enumerate() {
                        if j >= crate::fnattr::MAX_ARGS || abi >> j & 1 == 0 {
                            cap(of(a));
                        }
                    }
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                    if let InstData::Brif { cond: v, .. } | InstData::Switch { arg: v, .. } = *f.inst(i) {
                        cap(of(v));
                    }
                    f.for_each_dest(i, |bc| {
                        let ps = f.block_params(bc.block);
                        for (k, &a) in f.list(bc.args).iter().enumerate() {
                            let (s, r) = (of(a), ps.get(k).map_or(NONE, |p| obj[p.index()]));
                            if s != r {
                                cap(s);
                                cap(r);
                            }
                        }
                    });
                }
                _ => f.for_each_arg(i, |v| cap(of(v))),
            }
        }
    }
    (obj, captured)
}

/// The first walk of [`AliasInfo::compute_with_order_and_ctx`]: the slots whose
/// address escapes, those of them that may be kept, the slot each value
/// points into, and the results of allocation calls (with their definition
/// number and block, unsorted). The escaped slots and the slot of a value
/// are the same with and without function attributes (`cx`). Which slots
/// are captured is only worked out with `captures`.
fn slot_facts(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>, captures: bool) -> SlotFacts {
    let mut w = SlotWalk::new(f, cx, Vec::new());
    if w.walks() {
        for &b in rpo {
            w.block_start(f, b);
            for &i in f.block_insts(b) {
                w.inst::<false>(f, rpo, b, i, f.inst(i));
            }
        }
    }
    w.finish(f, rpo, captures)
}

/// The walk of [`slot_facts`], one block and instruction at a time, so that
/// [`AliasInfo::compute_with_order_and_ctx`] can make it along with the others.
struct SlotWalk<'a> {
    cx: Option<&'a crate::PassCtx<'a>>,
    escaped: BitSet,
    captured: BitSet,
    /// Slots that only the arithmetic on their address captured so far, and
    /// those that something else did.
    soft: BitSet,
    slot_of: Vec<StackSlot>,
    fresh: Vec<(Value, u32, Block)>,
    /// The definition numbers (`AliasInfo::seq`), from the first
    /// allocation call on: empty until then.
    seq: Vec<(u32, Block)>,
    has_slots: bool,
    /// Definition number of the instruction at hand: one per block, then
    /// one per instruction (the same count as for `seq`).
    n: u32,
    /// The blocks of the walk started so far.
    walked: usize,
}

impl<'a> SlotWalk<'a> {
    fn new(f: &Function, cx: Option<&'a crate::PassCtx<'a>>, mut slot_of: Vec<StackSlot>) -> SlotWalk<'a> {
        let has_slots = !f.slots.is_empty();
        slot_of.clear();
        if has_slots {
            slot_of.resize(f.values.len(), StackSlot::INVALID);
        }
        SlotWalk {
            cx,
            escaped: BitSet::new(f.slots.len()),
            captured: BitSet::new(f.slots.len()),
            soft: BitSet::new(f.slots.len()),
            slot_of,
            fresh: Vec::new(),
            seq: Vec::new(),
            has_slots,
            n: 0,
            walked: 0,
        }
    }

    /// Whether there is anything to walk for: some slot, or (with function
    /// attributes) allocation calls, whose results still need their
    /// definition numbers for `fresh_apart`.
    #[inline]
    fn walks(&self) -> bool {
        self.has_slots || self.cx.is_some()
    }

    #[inline(always)]
    fn block_start(&mut self, f: &Function, b: Block) {
        self.n += 1;
        self.walked += 1;
        if !self.seq.is_empty() {
            for &p in f.block_params(b) {
                self.seq[p.index()] = (self.n, b);
            }
        }
    }

    /// Fills `seq` for the walk so far, up to instruction `upto` (the one
    /// at hand), when the first allocation call turns up: later
    /// definitions are numbered as they come.
    #[cold]
    fn backfill(f: &Function, rpo: &[Block], walked: usize, upto: Inst, seq: &mut Vec<(u32, Block)>) {
        *seq = vec![(0, Block::INVALID); f.values.len()];
        let mut n = 0u32;
        for &b in &rpo[..walked] {
            n += 1;
            for &p in f.block_params(b) {
                seq[p.index()] = (n, b);
            }
            for &i in f.block_insts(b) {
                n += 1;
                for r in f.inst_results(i) {
                    seq[r.index()] = (n, b);
                }
                if i == upto {
                    return;
                }
            }
        }
    }

    #[inline(always)]
    fn inst<const RESOLVED: bool>(&mut self, f: &Function, rpo: &[Block], b: Block, i: Inst, d: &InstData) {
        self.n += 1;
        let n = self.n;
        if !self.seq.is_empty() {
            for r in f.inst_results(i) {
                self.seq[r.index()] = (n, b);
            }
        }
        if !self.has_slots {
            // No operand can derive from a stack slot.
            if let Some(cx) = self.cx
                && let InstData::Call { callee, .. } = *d
                && f.num_results(i) == 1
                && crate::fnattr::summary_of(cx, callee).is_some_and(|s| s.ret_fresh)
            {
                if self.seq.is_empty() {
                    Self::backfill(f, rpo, self.walked, i, &mut self.seq);
                }
                self.fresh.push((f.first_result(i), n, b));
            }
            return;
        }
        let SlotWalk { cx, escaped, captured, soft, slot_of, fresh, seq, walked, .. } = self;
        let cx = *cx;
        let derived = |slot_of: &[StackSlot], v: Value| -> Option<StackSlot> {
            let s = slot_of[resolve_value::<RESOLVED>(f, v).index()];
            s.is_valid().then_some(s)
        };
        let mut esc = |slot_of: &[StackSlot], v: Value| {
            if let Some(s) = derived(slot_of, v) {
                escaped.insert(s.index());
                captured.insert(s.index());
            }
        };
        match *d {
            InstData::Call { callee, args } if cx.is_some() => {
                let cx = cx.unwrap();
                // Nothing of this function runs after a call that
                // does not return: it keeps no pointer that matters.
                // (Unless it unwinds: the cleanup code then runs.)
                let noreturn = crate::fnattr::ignores_noreturn_call(cx.decls, callee);
                let s = crate::fnattr::summary_of(cx, callee);
                if s.is_some_and(|s| s.ret_fresh) && f.num_results(i) == 1 {
                    if seq.is_empty() {
                        Self::backfill(f, rpo, *walked, i, seq);
                    }
                    fresh.push((f.first_result(i), n, b));
                }
                for (j, &a) in f.list(args).iter().enumerate() {
                    if let Some(sl) = derived(slot_of, a) {
                        escaped.insert(sl.index());
                        if !noreturn && !s.is_some_and(|s| s.arg_nocapture(j)) {
                            captured.insert(sl.index());
                        }
                    }
                }
            }
            InstData::StackAddr { slot, .. } => slot_of[f.first_result(i).index()] = slot,
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [x, y] } => {
                match (derived(slot_of, x), derived(slot_of, y)) {
                    (Some(s), None) if is_iconst(f, y) => slot_of[f.first_result(i).index()] = s,
                    (None, Some(s)) if matches!(d, InstData::Binary { op: BinaryOp::Iadd, .. }) && is_iconst(f, x) => {
                        slot_of[f.first_result(i).index()] = s
                    }
                    (sx, sy) => {
                        for s in sx.into_iter().chain(sy) {
                            escaped.insert(s.index());
                            soft.insert(s.index());
                        }
                    }
                }
            }
            InstData::CallIndirect { sig, callee, args } if cx.is_some() => {
                // The ABI alone says what the return slot and
                // by-reference values are used for.
                let abi = crate::fnattr::abi_nocapture(&f.sigs[sig.index()]);
                esc(slot_of, callee);
                for (j, &a) in f.list(args).iter().enumerate() {
                    if let Some(sl) = derived(slot_of, a) {
                        escaped.insert(sl.index());
                        if j >= crate::fnattr::MAX_ARGS || abi >> j & 1 == 0 {
                            captured.insert(sl.index());
                        }
                    }
                }
            }
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::Vconst { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::VariadicStart
            | InstData::LandingPad
            | InstData::Fence { .. }
            | InstData::Trap { .. }
            | InstData::Load { .. }
            | InstData::AtomicLoad { .. } => {}
            InstData::Store { value, .. } | InstData::AtomicStore { value, .. } => esc(slot_of, value),
            InstData::AtomicRmw { value, .. } => esc(slot_of, value),
            InstData::AtomicCas { expected, replacement, .. } => {
                esc(slot_of, expected);
                esc(slot_of, replacement);
            }
            InstData::MemOp { args, .. } => esc(slot_of, args[2]),
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                if let Some(s) = derived(slot_of, arg) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
            }
            InstData::Unary { arg, .. } => esc(slot_of, arg),
            InstData::Icmp { args: [a, b2], .. } => {
                if let Some(s) = derived(slot_of, a) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
                if let Some(s) = derived(slot_of, b2) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
            }
            InstData::Binary { args: [a, b2], .. } | InstData::Overflow { args: [a, b2], .. } => {
                esc(slot_of, a);
                esc(slot_of, b2);
            }
            InstData::Select { cond, args: [a, b2] } => {
                for v in [cond, a, b2] {
                    if let Some(s) = derived(slot_of, v) {
                        escaped.insert(s.index());
                        soft.insert(s.index());
                    }
                }
            }
            InstData::Jump { dest } => {
                for &v in f.list(dest.args) {
                    if let Some(s) = derived(slot_of, v) {
                        escaped.insert(s.index());
                        soft.insert(s.index());
                    }
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if let Some(s) = derived(slot_of, cond) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
                for &v in f.list(then_dest.args) {
                    if let Some(s) = derived(slot_of, v) {
                        escaped.insert(s.index());
                        soft.insert(s.index());
                    }
                }
                for &v in f.list(else_dest.args) {
                    if let Some(s) = derived(slot_of, v) {
                        escaped.insert(s.index());
                        soft.insert(s.index());
                    }
                }
            }
            InstData::Return { args } => {
                for &v in f.list(args) {
                    esc(slot_of, v);
                }
            }
            InstData::Switch { .. } | InstData::Invoke { .. } => f.for_each_arg(i, |v| {
                if let Some(s) = derived(slot_of, v) {
                    escaped.insert(s.index());
                    soft.insert(s.index());
                }
            }),
            _ => f.for_each_arg(i, |v| esc(slot_of, v)),
        }
    }

    fn finish(self, f: &Function, rpo: &[Block], captures: bool) -> SlotFacts {
        let SlotWalk { cx, escaped, mut captured, soft, slot_of, fresh, seq, .. } = self;
        // Where the arithmetic is all there is, follow its results.
        let mut object = Vec::new();
        if captures && !f.slots.is_empty() && soft.iter().any(|s| !captured.contains(s)) {
            (object, captured) = slot_objects(f, rpo, cx);
        }
        SlotFacts { escaped, captured, slot_of, object, fresh, seq }
    }
}


/// Per-function alias facts.
#[derive(PartialEq)]
pub struct AliasInfo {
    pub(crate) ptr_32: bool,
    /// Slots whose address escapes: it is used as something else than the
    /// address of a load/store/memop of this function.
    pub escaped: BitSet,
    /// The escaped slots whose address may be kept somewhere. An escaped
    /// slot that is not captured only had its address passed to `nocapture`
    /// parameters ([`crate::fnattr`]): besides this function's own
    /// loads/stores, only those calls access it, while they run.
    captured: BitSet,
    /// For each value: the slot it points into (if derived from `stack_addr`
    /// through constant offsets).
    pub slot_of: Vec<StackSlot>,
    /// Like `slot_of`, through dynamic offsets and joins as well; empty if
    /// that adds nothing (see [`slot_objects`]).
    object: Vec<StackSlot>,
    /// Bounded dynamic addresses (see [`SpanWalk`]).
    spans: Spans,
    /// `noalias` param root of each value (see [`RootWalk`]).
    root: Vec<u32>,
    /// Per value, the `noalias` params it may be computed from, and the
    /// params the function may keep (see [`TaintWalk`]); the bit of a
    /// param is its position in `noalias_args`.
    taint: Vec<u32>,
    kept: u32,
    /// Bit of each `noalias` param in `taint`, by param index.
    root_bit: Vec<(u32, u32)>,
    /// Results of allocation calls ([`crate::fnattr::Summary::ret_fresh`]),
    /// sorted, with their definition number and block.
    fresh: Vec<(Value, u32, Block)>,
    /// Per value, when the function allocates: a number that grows along
    /// the walk (0: not seen) and the defining block.
    seq: Vec<(u32, Block)>,
    entry: Block,
    /// Lower-bound address facts (see [`lower_bounds`]): empty unless
    /// asked for by [`Self::compute_with_lower_bounds`] on a function with
    /// a loop pointer, or by `WHIZZLER_ALIAS_LB_EAGER=1`.
    lb: LowerBounds,
}

/// Recycle the buffers once the last internal user lets go of the facts.
#[derive(Clone)]
pub(crate) struct SharedAlias(std::rc::Rc<AliasInfo>);

impl std::ops::Deref for SharedAlias {
    type Target = AliasInfo;

    fn deref(&self) -> &AliasInfo {
        &self.0
    }
}

impl Drop for SharedAlias {
    fn drop(&mut self) {
        if let Some(facts) = std::rc::Rc::get_mut(&mut self.0) {
            facts.recycle();
        }
    }
}

impl AliasInfo {
    fn recycle(&mut self) {
        let _ = ALIAS_SCRATCH.try_with(|s| {
            if let Ok(mut sc) = s.try_borrow_mut() {
                if self.slot_of.capacity() > sc.slot_of.capacity() && self.slot_of.capacity() <= 65536 {
                    sc.slot_of = std::mem::take(&mut self.slot_of);
                }
                if self.root.capacity() > sc.root.capacity() && self.root.capacity() <= 65536 {
                    sc.root = std::mem::take(&mut self.root);
                }
                if self.taint.capacity() > sc.taint.capacity() && self.taint.capacity() <= 65536 {
                    sc.taint = std::mem::take(&mut self.taint);
                }
                if self.spans.capacity() > sc.spans.capacity() && self.spans.capacity() <= 4096 {
                    sc.spans = std::mem::take(&mut self.spans);
                }
            }
        });
    }
}

thread_local! {
    /// The facts (with function attributes) of the function the pipeline
    /// is running on this thread, while they hold: `None` unless one of
    /// the [`SHARING`] passes is running as a step of [`crate::run_passes`]
    /// (or has just run and reported no change), `Some(None)` when none
    /// of them has computed the facts since the function last changed.
    static SHARED: std::cell::RefCell<Option<Option<SharedAlias>>> = const { std::cell::RefCell::new(None) };
}

/// The passes that leave the function as it was when they report no change
/// (as far as the facts can tell: `cse` says when it does not, see
/// [`forget_shared`]), so that the facts one of them computed still hold
/// for the next one ([`AliasInfo::shared`]). They run in a row in the
/// pipelines.
pub(crate) const SHARING: &[&str] = &["cse", "memcpyopt", "dse"];

/// [`crate::run_passes`] says what its next step is, and when a step has
/// changed the function (`false`): the facts are kept from one [`SHARING`]
/// step to the next one only. A pass that another pass runs on its own
/// (`run_pass`) is no such step, and shares nothing.
pub(crate) fn share(on: bool) {
    SHARED.with(|c| {
        let mut c = c.borrow_mut();
        if !on {
            *c = None;
        } else if c.is_none() {
            *c = Some(None);
        }
    });
}

/// Forgets the shared facts: for a [`SHARING`] pass that changes the
/// function in a way it does not report, and that the facts depend on.
pub(crate) fn forget_shared() {
    SHARED.with(|c| {
        if let Some(slot) = &mut *c.borrow_mut() {
            *slot = None;
        }
    });
}

impl AliasInfo {
    /// [`Self::compute_with_order_and_ctx`] with the attributes of `cx`, for one
    /// of the [`SHARING`] passes: the facts the pass before it computed, if
    /// the function has not changed since. `untouched` says that the
    /// calling pass has not changed the function yet either.
    /// (`WHIZZLER_VERIFY_EACH_PASS=1` checks that what is handed out is what a
    /// fresh computation returns.)
    pub fn shared(f: &Function, rpo: &[Block], cx: &crate::PassCtx, untouched: bool) -> std::rc::Rc<AliasInfo> {
        Self::shared_recycled(f, rpo, cx, untouched).0.clone()
    }

    pub(crate) fn shared_recycled(f: &Function, rpo: &[Block], cx: &crate::PassCtx, untouched: bool) -> SharedAlias {
        SHARED.with(|c| {
            let mut c = c.borrow_mut();
            if !untouched {
                if let Some(slot) = &mut *c {
                    *slot = None;
                }
                return SharedAlias(std::rc::Rc::new(Self::compute_with_order_and_ctx(f, rpo, Some(cx))));
            }
            if let Some(Some(a)) = &*c {
                if crate::options().verify_each {
                    assert!(**a == Self::compute_with_bounds::<false>(f, rpo, Some(cx), false), "whizzler-opt: stale shared alias facts of {}", f.name);
                }
                return a.clone();
            }
            let a = SharedAlias(std::rc::Rc::new(Self::compute_with_order_and_ctx(f, rpo, Some(cx))));
            if let Some(slot) = &mut *c {
                *slot = Some(a.clone());
            }
            a
        })
    }

    pub fn compute(f: &Function) -> AliasInfo {
        let ana = crate::util::analyses_rpo(f);
        Self::compute_with_order(f, ana.rpo())
    }

    /// The slots whose address escapes and the slot each value points
    /// into (`escaped` and `slot_of` of [`Self::compute`], with or without
    /// function attributes), for a pass that asks nothing else.
    pub fn slots(f: &Function) -> (BitSet, Vec<StackSlot>) {
        let ana = crate::util::analyses_rpo(f);
        let SlotFacts { escaped, slot_of, .. } = slot_facts(f, ana.rpo(), None, false);
        (escaped, slot_of)
    }

    /// Reuse the slot subset of a preceding pass's alias facts until the
    /// first mutation. Unlike capture and freshness, these facts do not
    /// depend on callee summaries.
    pub(crate) fn shared_slots(f: &Function, untouched: bool) -> (BitSet, Vec<StackSlot>) {
        if untouched && let Some(facts) = SHARED.with_borrow(|s| s.as_ref().and_then(Clone::clone)) {
            let slots = (facts.escaped.clone(), facts.slot_of.clone());
            if crate::options().verify_each { assert!(slots == Self::slots(f)); }
            return slots;
        }
        Self::slots(f)
    }

    /// Borrow a cached `AliasInfo` if available and `untouched`, without cloning.
    pub(crate) fn try_shared(f: &Function, untouched: bool) -> Option<SharedAlias> {
        if !untouched {
            return None;
        }
        let facts = SHARED.with_borrow(|s| s.as_ref().and_then(Clone::clone))?;
        if crate::options().verify_each {
            assert!((&facts.escaped, &facts.slot_of) == {
                let s = Self::slots(f);
                assert!(facts.escaped == s.0 && facts.slot_of == s.1);
                (&facts.escaped, &facts.slot_of)
            });
        }
        Some(facts)
    }

    /// [`Self::compute`] with the function attributes of `cx`.
    pub fn compute_with_ctx(f: &Function, cx: &crate::PassCtx) -> AliasInfo {
        let ana = crate::util::analyses_rpo(f);
        Self::compute_with_order_and_ctx(f, ana.rpo(), Some(cx))
    }

    /// `order` must list every reachable block with dominators first (RPO).
    pub fn compute_with_order(f: &Function, rpo: &[Block]) -> AliasInfo {
        Self::compute_with_order_and_ctx(f, rpo, None)
    }

    pub fn compute_with_order_and_ctx(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>) -> AliasInfo {
        Self::compute_dispatch(f, rpo, cx, false)
    }

    /// [`Self::compute_with_ctx`] with the lower bounds of loop pointers (see
    /// [`lower_bounds`]), for LICM: they keep a load of `v[0]` apart from
    /// the stores of a loop over `v[1..]`. Other passes go without them:
    /// they never changed what those passes do, and cost a third of the
    /// analysis (`WHIZZLER_ALIAS_LB_EAGER=1` computes them for every pass).
    pub fn compute_with_lower_bounds(f: &Function, cx: &crate::PassCtx) -> AliasInfo {
        let ana = crate::util::analyses_rpo(f);
        Self::compute_with_lower_bounds_rpo(f, ana.rpo(), cx)
    }

    pub fn compute_with_lower_bounds_rpo(f: &Function, rpo: &[Block], cx: &crate::PassCtx) -> AliasInfo {
        let lb = crate::options().alias_lb_eager || has_loop_pointer(f, rpo);
        Self::compute_dispatch(f, rpo, Some(cx), lb)
    }

    fn compute_dispatch(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>, lb: bool) -> AliasInfo {
        if crate::util::pipe_operands_resolved(f) || !f.has_aliases() {
            let res = Self::compute_with_bounds::<true>(f, rpo, cx, lb);
            if crate::options().verify_each {
                assert!(res == Self::compute_with_bounds::<false>(f, rpo, cx, lb), "whizzler-opt: resolved alias fast path diverged in {}", f.name);
            }
            res
        } else {
            Self::compute_with_bounds::<false>(f, rpo, cx, lb)
        }
    }

    fn compute_with_bounds<const RESOLVED: bool>(f: &Function, rpo: &[Block], cx: Option<&crate::PassCtx>, lb: bool) -> AliasInfo {
        let cx = cx.filter(|c| c.attrs.is_some());
        let mut scratch = ALIAS_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
        // The first walks of `slot_facts`, `RootWalk`, `TaintWalk` and
        // `SpanWalk` are made as one: each instruction is read once.
        let mut slots = SlotWalk::new(f, cx, std::mem::take(&mut scratch.slot_of));
        let slot_walk = slots.walks();
        let has_slots = slots.has_slots;
        let mut roots = RootWalk::new(f, std::mem::take(&mut scratch.root));
        let mut taint = if f.noalias_args.is_empty() {
            scratch.taint.clear();
            Err((std::mem::take(&mut scratch.taint), u32::MAX, std::mem::take(&mut scratch.taint_seen)))
        } else {
            TaintWalk::new(
                f,
                rpo,
                cx,
                std::mem::take(&mut scratch.taint),
                std::mem::take(&mut scratch.taint_seen),
            )
        };
        let mut span = SpanWalk::new(
            f,
            rpo,
            std::mem::take(&mut scratch.spans),
            std::mem::take(&mut scratch.span_edges),
            std::mem::take(&mut scratch.joined_state),
            std::mem::take(&mut scratch.joined_val),
            std::mem::take(&mut scratch.joined_dirty),
        );
        let has_span_edges = !span.edges.is_empty();
        if !has_slots && roots.is_err() && taint.is_err() {
            for &b in rpo {
                if slot_walk {
                    slots.block_start(f, b);
                }
                if has_span_edges {
                    span.block_start(f, b);
                }
                for &i in f.block_insts(b) {
                    let d = f.inst(i);
                    if slot_walk {
                        if !slots.seq.is_empty() || matches!(*d, InstData::Call { .. }) {
                            slots.inst::<RESOLVED>(f, rpo, b, i, d);
                        } else {
                            slots.n += 1;
                        }
                    }
                    if matches!(*d, InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } | InstData::Select { .. }) {
                        span.inst(f, i, d);
                    }
                }
                if has_span_edges
                    && let Some(t) = f.terminator(b)
                {
                    match *f.inst(t) {
                        InstData::Jump { dest } => span.edge_dest(f, dest),
                        InstData::Brif { then_dest, else_dest, .. } => {
                            span.edge_dest(f, then_dest);
                            span.edge_dest(f, else_dest);
                        }
                        InstData::Invoke { normal, unwind, .. } => {
                            span.edge_dest(f, normal);
                            span.edge_dest(f, unwind);
                        }
                        InstData::Switch { table, .. } => {
                            let sw = &f.switches[table.index()];
                            for &(_, bc) in &sw.cases {
                                span.edge_dest(f, bc);
                            }
                            span.edge_dest(f, sw.default);
                        }
                        _ => {}
                    }
                }
            }
        } else {
            for &b in rpo {
                if slot_walk {
                    slots.block_start(f, b);
                }
                if let Ok(t) = &mut taint {
                    t.block_start(b);
                }
                if has_span_edges {
                    span.block_start(f, b);
                }
                for &i in f.block_insts(b) {
                    let d = f.inst(i);
                    // Fast skip for instructions ignored by all four walks (except
                    // slot numbering when `seq` is active).
                    if matches!(
                        *d,
                        InstData::Iconst { .. }
                            | InstData::Fconst { .. }
                            | InstData::Vconst { .. }
                            | InstData::SymbolAddr { .. }
                            | InstData::TlsAddr { .. }
                            | InstData::VariadicStart
                            | InstData::LandingPad
                            | InstData::Fence { .. }
                            | InstData::Trap { .. }
                            | InstData::Load { .. }
                            | InstData::AtomicLoad { .. }
                            | InstData::Fcmp { .. }
                    ) {
                        if slot_walk {
                            slots.n += 1;
                            if !slots.seq.is_empty() {
                                let n = slots.n;
                                for r in f.inst_results(i) {
                                    slots.seq[r.index()] = (n, b);
                                }
                            }
                        }
                        continue;
                    }
                    if slot_walk {
                        if has_slots || !slots.seq.is_empty() || matches!(*d, InstData::Call { .. }) {
                            slots.inst::<RESOLVED>(f, rpo, b, i, d);
                        } else {
                            slots.n += 1;
                        }
                    }
                    if let Ok(r) = &mut roots
                        && matches!(
                            *d,
                            InstData::Unary { op: UnaryOp::NonNull, .. }
                                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }
                                | InstData::Select { .. }
                        )
                    {
                        r.inst::<RESOLVED>(f, i, d);
                    }
                    if let Ok(t) = &mut taint {
                        t.inst::<RESOLVED>(f, i, d);
                        // Every param is kept: so much for the taints (see
                        // `TaintWalk::finish`), the rest of the walk is moot.
                        if t.captured == t.active {
                            let seen = std::mem::take(&mut t.seen);
                            let mut tv = std::mem::take(&mut t.taint);
                            tv.clear();
                            taint = Err((tv, u32::MAX, seen));
                        }
                    }
                    if matches!(*d, InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } | InstData::Select { .. }) {
                        span.inst(f, i, d);
                    }
                }
                if (roots.is_ok() || has_span_edges)
                    && let Some(t) = f.terminator(b)
                {
                    macro_rules! do_edge {
                        ($bc:expr) => {{
                            if let Ok(r) = &mut roots {
                                r.edge_dest::<RESOLVED>(f, $bc);
                            }
                            if has_span_edges {
                                span.edge_dest(f, $bc);
                            }
                        }};
                    }
                    match *f.inst(t) {
                        InstData::Jump { dest } => do_edge!(dest),
                        InstData::Brif { then_dest, else_dest, .. } => {
                            do_edge!(then_dest);
                            do_edge!(else_dest);
                        }
                        InstData::Invoke { normal, unwind, .. } => {
                            do_edge!(normal);
                            do_edge!(unwind);
                        }
                        InstData::Switch { table, .. } => {
                            let sw = &f.switches[table.index()];
                            for &(_, bc) in &sw.cases {
                                do_edge!(bc);
                            }
                            do_edge!(sw.default);
                        }
                        _ => {}
                    }
                }
            }
        }
        let SlotFacts { escaped, captured, slot_of, object, mut fresh, seq } = slots.finish(f, rpo, true);
        // (Definition numbers, only if they will be asked for: `seq` is
        // empty otherwise.)
        fresh.sort_unstable_by_key(|x| x.0);
        let root = match roots {
            Ok(w) => w.finish::<RESOLVED>(f, rpo),
            Err(root) => root,
        };
        let (taint, kept, taint_seen) = match taint {
            Ok(w) => w.finish::<RESOLVED>(f, rpo),
            Err(r) => r,
        };
        let root_bit = if taint.is_empty() { Vec::new() } else { f.noalias_args.iter().take(32).enumerate().map(|(k, &i)| (i, 1u32 << k)).collect() };
        let lb = if lb || crate::options().alias_lb_eager { lower_bounds(f, rpo) } else { LowerBounds::default() };
        let SpanWalk { spans, edges: span_edges, joined_state, joined_val, joined_dirty, .. } = span;
        scratch.taint_seen = taint_seen;
        scratch.span_edges = span_edges;
        scratch.joined_state = joined_state;
        scratch.joined_val = joined_val;
        scratch.joined_dirty = joined_dirty;
        if scratch.taint_seen.capacity() <= 1 << 16 && scratch.span_edges.capacity() <= 1 << 16 && scratch.joined_state.capacity() <= 1 << 16 && scratch.joined_dirty.capacity() <= 1 << 16 && scratch.joined_val.capacity() <= 1 << 14 {
            let _ = ALIAS_SCRATCH.try_with(|s| *s.borrow_mut() = scratch);
        }
        AliasInfo { ptr_32: f.ptr_32, escaped, captured, slot_of, object, spans, root, taint, kept, root_bit, fresh, seq, entry: rpo.first().copied().unwrap_or(Block::INVALID), lb }
    }

    /// A base that only this function can access (non-escaping slot).
    #[inline]
    pub fn is_local(&self, base: Base) -> bool {
        matches!(base, Base::Slot(s) if !self.escaped.contains(s.index()))
    }

    /// The slot `v` points into, if it is not captured: every value that
    /// points into it is known to. `Err` if `v` was made after the analysis
    /// and could point into such a slot.
    #[inline]
    fn private_object(&self, v: Value) -> Result<Option<StackSlot>, ()> {
        if self.object.is_empty() {
            return Ok(None);
        }
        match self.object.get(v.index()) {
            Some(&s) => Ok(Some(s).filter(|s| s.is_valid() && !self.captured.contains(s.index()))),
            None => Err(()),
        }
    }

    /// The slots the address `v` may point into, among those that are not
    /// captured: none, one, or (`Err`) any.
    pub(crate) fn private_slot_of(&self, f: &Function, v: Value) -> Result<Option<StackSlot>, ()> {
        let v = f.resolve(v);
        match self.slot_of.get(v.index()) {
            Some(&s) if s.is_valid() => Ok(Some(s)),
            _ => self.private_object(v),
        }
    }

    /// `a` and `b` are apart by the bounds of their offsets from one base.
    fn span_apart(&self, a: &Loc, b: &Loc) -> bool {
        if self.spans.is_empty() || a.size == u64::MAX || b.size == u64::MAX {
            return false;
        }
        let span = |l: &Loc| match l.base {
            Base::Val(v) => self.spans.get(&v).copied().unwrap_or((l.base, 0, 0)),
            _ => (l.base, 0, 0),
        };
        let ((ba, alo, ahi), (bb, blo, bhi)) = (span(a), span(b));
        if ba != bb || ba == Base::Unknown {
            return false;
        }
        // Far from the width of an address, so that nothing wraps.
        let max = max_span(self.ptr_32) as u64;
        let small = |l: &Loc| l.off.unsigned_abs() <= max && l.size <= max;
        small(a)
            && small(b)
            && (ahi + a.off + a.size as i64 <= blo + b.off || bhi + b.off + b.size as i64 <= alo + a.off)
    }

    /// The access `a` of slot `s` is before whatever is accessed as `b`
    /// based on `v`, by the lower bounds of [`lower_bounds`].
    fn slot_lower_bounds_apart(&self, s: StackSlot, a: &Loc, v: Value, b: &Loc) -> bool {
        if a.size == u64::MAX || b.size == u64::MAX || !self.lower_bound_window(a, b) {
            return false;
        }
        let Some(&w) = self.lb.walk.get(v.index()) else { return false };
        let (r, o) = if w.0.is_valid() { (w.0, w.1) } else { (v, 0) };
        let (r, o) = match self.lb.iv.get(&r) {
            Some(&(root, lo)) => (root, lo.saturating_add(o)),
            None => (r, o),
        };
        self.lb.slots.get(&r).is_some_and(|&(rs, ro)| {
            rs == s
                && (!self.ptr_32 || ro.unsigned_abs() <= MAX_SPAN_32 as u64)
                && i128::from(ro) + i128::from(o) + i128::from(b.off) >= i128::from(a.off) + i128::from(a.size)
        })
    }

    pub fn may_alias(&self, a: &Loc, b: &Loc) -> bool {
        use Base::*;
        if a.base != b.base {
            if self.span_apart(a, b) {
                return false;
            }
            if !self.object.is_empty()
                && let Some(answer) = self.objects_alias(a, b)
            {
                return answer;
            }
        }
        match (a.base, b.base) {
            (Unknown, _) | (_, Unknown) => true,
            (Slot(x), Slot(y)) => x == y && a.overlaps(b, self.ptr_32),
            (Slot(s), Val(v)) if self.slot_lower_bounds_apart(s, a, v, b) => false,
            (Val(v), Slot(s)) if self.slot_lower_bounds_apart(s, b, v, a) => false,
            (Slot(s), Val(v)) | (Val(v), Slot(s)) => self.captured.contains(s.index()) && self.fresh_of(v).is_none() && self.private_root(v) == 0,
            (Slot(_), _) | (_, Slot(_)) => false,
            (Sym(x), Sym(y)) => x == y && a.overlaps(b, self.ptr_32),
            (Tls(x), Tls(y)) => x == y && a.overlaps(b, self.ptr_32),
            (Val(x), Val(y)) => {
                if x != y {
                    // Derived from two different noalias params: disjoint.
                    let (rx, ry) = (self.root_of(x), self.root_of(y));
                    !(rx < ROOT_MIXED && ry < ROOT_MIXED && rx != ry)
                        && !self.fresh_apart(x, y)
                        && !self.fresh_apart(y, x)
                        && !self.root_apart(x, y)
                        && !self.root_apart(y, x)
                        && !self.lower_bounds_apart(x, a, y, b)
                } else {
                    a.overlaps(b, self.ptr_32)
                }
            }
            // A new allocation is no global or thread-local, and neither is
            // what a `noalias` param that is not kept points to.
            (Val(v), _) | (_, Val(v)) => self.fresh_of(v).is_none() && self.private_root(v) == 0,
            _ => true,
        }
    }

    /// What the objects of two accesses with different bases say: `None` if
    /// neither is known to be in a slot that is not captured.
    fn objects_alias(&self, a: &Loc, b: &Loc) -> Option<bool> {
        use Base::*;
        let object = |l: &Loc| match l.base {
            Val(v) => self.private_object(v),
            Slot(s) if !self.captured.contains(s.index()) => Ok(Some(s)),
            _ => Ok(None),
        };
        if a.base == Unknown || b.base == Unknown {
            return None;
        }
        match (object(a), object(b)) {
            (Ok(None), Ok(None)) => None,
            (Ok(Some(x)), Ok(Some(y))) if x == y => Some(match (a.base, b.base) {
                (Slot(s), Val(v)) => !self.slot_lower_bounds_apart(s, a, v, b),
                (Val(v), Slot(s)) => !self.slot_lower_bounds_apart(s, b, v, a),
                (Val(x), Val(y)) => !self.lower_bounds_apart(x, a, y, b),
                _ => true,
            }),
            (Ok(_), Ok(_)) => Some(false),
            // Made after the analysis: it could point into any of them.
            (Err(()), Ok(None)) | (Ok(None), Err(())) => None,
            _ => Some(true),
        }
    }

    /// `a` (based on `x`) and `b` (based on `y`) are apart by the lower
    /// bounds of [`lower_bounds`]: over a common root, one access is exact
    /// and the other one starts at or past its end.
    /// With 32-bit addresses, both accesses are small enough for the lower
    /// bounds to compare them (see [`lower_bounds`]).
    fn lower_bound_window(&self, a: &Loc, b: &Loc) -> bool {
        let small = |l: &Loc| l.off.unsigned_abs() <= MAX_SPAN_32 as u64 && l.size <= MAX_SPAN_32 as u64;
        !self.ptr_32 || (small(a) && small(b))
    }

    fn lower_bounds_apart(&self, x: Value, a: &Loc, y: Value, b: &Loc) -> bool {
        if self.lb.walk.is_empty() || a.size == u64::MAX || b.size == u64::MAX || !self.lower_bound_window(a, b) {
            return false;
        }
        let cands = |v: Value| -> SmallVec<[(Value, i64, bool); 3]> {
            let mut c: SmallVec<[(Value, i64, bool); 3]> = SmallVec::new();
            c.push((v, 0, true));
            // (Values made after the analysis have no facts.)
            let w = self.lb.walk.get(v.index()).copied().unwrap_or((Value::INVALID, 0, true));
            let (r, o) = if w.0.is_valid() { (w.0, w.1) } else { (v, 0) };
            if r != v {
                c.push(w);
            }
            if let Some(&(root, lo)) = self.lb.iv.get(&r) {
                c.push((root, lo.saturating_add(o), false));
            }
            c
        };
        let (cx, cy) = (cands(x), cands(y));
        for &(rx, ox, ex) in &cx {
            for &(ry, oy, ey) in &cy {
                if rx != ry {
                    continue;
                }
                let a0 = ox as i128 + a.off as i128;
                let b0 = oy as i128 + b.off as i128;
                if (ex && b0 >= a0 + a.size as i128) || (ey && a0 >= b0 + b.size as i128) {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn fresh_of(&self, v: Value) -> Option<(u32, Block)> {
        if self.fresh.is_empty() {
            return None;
        }
        self.fresh.binary_search_by_key(&v, |x| x.0).ok().map(|k| (self.fresh[k].1, self.fresh[k].2))
    }

    /// `x` is the result of an allocation call and `y` cannot point into
    /// that object: `y` is the result of another allocation call, or it was
    /// computed before `x` on every path (in the entry block or earlier in
    /// the same block), when the object did not exist yet. A pointer into
    /// an object the same call made earlier (in a loop) is a pointer into
    /// another object.
    fn fresh_apart(&self, x: Value, y: Value) -> bool {
        let Some((nx, bx)) = self.fresh_of(x) else { return false };
        if self.fresh_of(y).is_some() {
            return true;
        }
        match self.seq.get(y.index()) {
            Some(&(ny, by)) => ny != 0 && ny < nx && (by == self.entry || by == bx),
            None => false,
        }
    }

    /// The bit of the `noalias` param `v` is derived from by pointer
    /// arithmetic, if the function keeps no copy of that param: only
    /// values that carry the bit are based on it. 0 otherwise.
    #[inline]
    fn private_root(&self, v: Value) -> u32 {
        if self.taint.is_empty() {
            return 0;
        }
        let r = self.root_of(v);
        if r >= ROOT_MIXED {
            return 0;
        }
        match self.root_bit.iter().find(|x| x.0 == r) {
            Some(&(_, bit)) if self.kept & bit == 0 => bit,
            _ => 0,
        }
    }

    /// `x` is based on a `noalias` param the function keeps no copy of,
    /// and `y` is not computed from that param.
    #[inline]
    fn root_apart(&self, x: Value, y: Value) -> bool {
        let bit = self.private_root(x);
        bit != 0 && self.taint.get(y.index()).is_some_and(|&t| t & bit == 0)
    }

    #[inline]
    fn root_of(&self, v: Value) -> u32 {
        self.root.get(v.index()).copied().unwrap_or(ROOT_NONE)
    }

    /// Can a call (or other opaque memory effect) touch `l`?
    #[inline]
    pub fn call_may_touch(&self, l: &Loc) -> bool {
        !self.is_local(l.base)
    }

    /// A slot that nothing outside this function holds a pointer to: only
    /// its own accesses and the calls it passes the address to reach it.
    #[inline]
    pub fn is_private(&self, base: Base) -> bool {
        matches!(base, Base::Slot(s) if !self.captured.contains(s.index()))
    }

    /// An escaped slot that is not captured.
    #[inline]
    pub fn is_exposed(&self, base: Base) -> bool {
        matches!(base, Base::Slot(s) if self.escaped.contains(s.index()) && !self.captured.contains(s.index()))
    }

    /// Whether some slot escapes without being captured.
    pub fn has_exposed(&self) -> bool {
        self.escaped.iter().any(|s| !self.captured.contains(s))
    }

    /// Does `call` receive a pointer into slot `s`? With `written`, only
    /// through a parameter the callee may write through.
    fn passes_slot(&self, f: &Function, cx: &crate::PassCtx, call: Inst, s: StackSlot, written: bool) -> bool {
        let into = |a: Value| self.private_slot_of(f, a).map_or(true, |x| x == Some(s));
        match *f.inst(call) {
            InstData::Call { callee, args } => {
                let sum = crate::fnattr::summary_of(cx, callee);
                f.list(args).iter().enumerate().any(|(j, &a)| {
                    into(a) && !(written && sum.is_some_and(|x| x.arg_readonly(j)))
                })
            }
            InstData::CallIndirect { args, .. } => f.list(args).iter().any(|&a| into(a)),
            _ => true,
        }
    }

    /// `v` is based on a `noalias` param the function keeps no copy of,
    /// and `call` is given nothing computed from that param: the callee has
    /// no pointer based on it, so (by `noalias`) it does not touch the
    /// memory this function reaches through `v`.
    fn call_blind_to(&self, f: &Function, call: Inst, v: Value) -> bool {
        let bit = self.private_root(v);
        if bit == 0 {
            return false;
        }
        let mut blind = true;
        f.for_each_arg(call, |a| blind &= self.taint.get(f.resolve(a).index()).is_some_and(|&t| t & bit == 0));
        blind
    }

    /// Can the call instruction `call` write `l`, if it returns?
    pub fn call_may_write(&self, f: &Function, cx: &crate::PassCtx, call: Inst, l: &Loc) -> bool {
        let no_write = || matches!(*f.inst(call), InstData::Call { callee, .. } if crate::fnattr::summary_of(cx, callee).is_some_and(|s| s.no_write));
        match l.base {
            Base::Slot(s) if !self.escaped.contains(s.index()) => false,
            Base::Slot(s) if !self.captured.contains(s.index()) => self.passes_slot(f, cx, call, s, true),
            Base::Val(v) if let Ok(Some(s)) = self.private_object(v) => self.passes_slot(f, cx, call, s, true),
            Base::Val(v) if self.call_blind_to(f, call, v) => false,
            _ => !no_write(),
        }
    }

    /// Can the call instruction `call` read `l`?
    pub fn call_may_read(&self, f: &Function, cx: &crate::PassCtx, call: Inst, l: &Loc) -> bool {
        match l.base {
            Base::Slot(s) if !self.escaped.contains(s.index()) => false,
            Base::Slot(s) if !self.captured.contains(s.index()) => self.passes_slot(f, cx, call, s, false),
            Base::Val(v) if let Ok(Some(s)) = self.private_object(v) => self.passes_slot(f, cx, call, s, false),
            Base::Val(v) => !self.call_blind_to(f, call, v),
            _ => true,
        }
    }
}
