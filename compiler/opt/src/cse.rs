//! Dominator-scoped common subexpression elimination ("EarlyCSE").
//!
//! One pre-order walk of the dominator tree with scoped tables:
//! * pure instructions are hashed (commutative operands and `icmp` operand
//!   order normalized); a dominated duplicate is replaced;
//! * conditions of dominating `brif`s are recorded on the edges that are the
//!   only way into a block; dominated `icmp`s implied by them fold to
//!   constants and dominated `brif`/`select` on known conditions fold. This
//!   removes repeated bounds checks such as `i < len` inside `if i < len`;
//! * loads are forwarded from dominating stores/loads of the same location
//!   when no may-alias write intervenes (see [`crate::alias`]). Memory facts
//!   flow into a block from its immediate dominator if the block's only
//!   predecessor is that dominator, or if no block on any path between them
//!   writes memory (bounded search); facts from `readonly` loads always flow.

use whizzler_ir::analysis::DomTree;
use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::collections::hash_map::Entry;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose, loc};
use crate::util::*;

thread_local! {
    static LAST_NORMALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the last [`run`] call on this thread normalized any instruction's
/// operands in place (without necessarily reporting a change).
pub(crate) fn last_normalized() -> bool {
    LAST_NORMALIZED.with(|c| c.get())
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    cse(f, cx)
}

#[derive(Copy, Clone, Debug)]
struct MemFact {
    loc: Loc,
    val: Value,
    readonly: bool,
}

const MAX_MEM_FACTS: usize = 48;

fn order_mask(cc: IntCC) -> u8 {
    use IntCC::*;
    // Bits for less, equal and greater, in the comparison's order.
    match cc {
        Ult | Slt => 0b001,
        Eq => 0b010,
        Ugt | Sgt => 0b100,
        Ne => 0b101,
        Ule | Sle => 0b011,
        Uge | Sge => 0b110,
    }
}

fn strict_order(cc: IntCC) -> bool {
    matches!(cc, IntCC::Ult | IntCC::Ugt | IntCC::Slt | IntCC::Sgt)
}

fn orders_in_domain(cc: IntCC, signed: bool) -> u8 {
    if cc.is_signed() == signed || matches!(cc, IntCC::Eq | IntCC::Ne) {
        order_mask(cc)
    } else if strict_order(cc) {
        // Both orders agree on equality.
        order_mask(IntCC::Ne)
    } else {
        0b111
    }
}

fn decide_order(possible: u8, query: IntCC) -> Option<bool> {
    let want = order_mask(query);
    if possible & want == 0 {
        Some(false)
    } else if possible & !want == 0 {
        Some(true)
    } else {
        None
    }
}

pub(crate) fn compare_under_relation(known: IntCC, query: IntCC) -> Option<bool> {
    decide_order(orders_in_domain(known, query.is_signed()), query)
}

fn less_than_cc(signed: bool, strict: bool) -> IntCC {
    match (signed, strict) {
        (false, false) => IntCC::Ule,
        (false, true) => IntCC::Ult,
        (true, false) => IntCC::Sle,
        (true, true) => IntCC::Slt,
    }
}

fn unsigned_source(f: &Function, mut v: Value) -> Value {
    for _ in 0..4 {
        let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(v) else { break };
        v = f.resolve(arg);
    }
    v
}

fn comparison_sources(f: &Function, cc: IntCC, a: Value, b: Value) -> (Value, Value) {
    // In unsigned order, widening does not change either operand's
    // magnitude. The two sources can have different widths.
    if cc.is_signed() { (a, b) } else { (unsigned_source(f, a), unsigned_source(f, b)) }
}

type RelationFacts = SmallVec<[(IntCC, Block); 2]>;
type UpperBounds = SmallVec<[(IntCC, Value, Block); 2]>;
type ConstantFacts = SmallVec<[(IntCC, u128, Block); 2]>;
const MAX_UPPER_BOUNDS: usize = 6;

/// The bit patterns satisfying `x cc k` form one inclusive, possibly
/// wrapping range. Signed order starts at the sign bit, and `ne` starts
/// immediately after the excluded value and ends immediately before it.
fn comparison_range(cc: IntCC, k: u128, max: u128) -> Option<(u128, u128)> {
    use IntCC::*;
    let sign = if cc.is_signed() { (max >> 1) + 1 } else { 0 };
    let k = k ^ sign;
    let (lo, hi) = match cc {
        Eq => (k, k),
        Ne => (k.wrapping_add(1) & max, k.wrapping_sub(1) & max),
        Slt | Ult => (0, k.checked_sub(1)?),
        Sle | Ule => (0, k),
        Sgt | Ugt => (k.checked_add(1).filter(|&n| n <= max)?, max),
        Sge | Uge => (k, max),
    };
    Some((lo ^ sign, hi ^ sign))
}

fn ranges_overlap((a, b): (u128, u128), (c, d): (u128, u128), max: u128) -> bool {
    // Two circular ranges overlap if either contains the other's start.
    (c.wrapping_sub(a) & max) <= (b.wrapping_sub(a) & max)
        || (a.wrapping_sub(c) & max) <= (d.wrapping_sub(c) & max)
}

pub(crate) fn compare_under_constant(
    ty: Type,
    known: (IntCC, u128),
    query: (IntCC, u128),
) -> Option<bool> {
    let max = mask(ty, u128::MAX);
    let range = comparison_range(known.0, known.1, max)?;
    for (cc, result) in [(query.0, false), (query.0.inverse(), true)] {
        if !comparison_range(cc, query.1, max).is_some_and(|r| ranges_overlap(range, r, max)) {
            return Some(result);
        }
    }
    None
}

/// Packs common pure [`InstData`] variants bijectively into `(u64, u64)` (16 bytes)
/// so `State::pure` uses 24-byte hash entries and 2-word equality instead of
/// 48-byte `InstData` entries. Rare variants (wide `i128` constants, SIMD ops)
/// fall back to `State::pure_large`.
#[inline(always)]
fn pack_pure_key(d: &InstData) -> Option<(u64, u64)> {
    match *d {
        InstData::Iconst { ty, imm } => Some((1u64 | ((ty as u64) << 8), imm as u64)),
        InstData::Fconst { ty, bits } => Some((2u64 | ((ty as u64) << 8), bits)),
        InstData::Binary { op, args: [a, b] } => {
            Some((3u64 | ((op as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Unary { op, ty, arg } => {
            Some((4u64 | ((op as u64) << 8) | ((ty as u64) << 16), arg.0 as u64))
        }
        InstData::Icmp { cc, args: [a, b] } => {
            Some((5u64 | ((cc as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Fcmp { cc, args: [a, b] } => {
            Some((6u64 | ((cc as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Overflow { op, args: [a, b] } => {
            Some((7u64 | ((op as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Select { cond, args: [a, b] } => {
            Some((8u64 | ((cond.0 as u64) << 32), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::StackAddr { slot, offset } => {
            Some((9u64 | ((slot.0 as u64) << 32), offset as u32 as u64))
        }
        InstData::SymbolAddr { sym, offset } => {
            let s = match sym {
                Symbol::Func(id) => (id.0 as u64) << 1,
                Symbol::Data(id) => (id.0 as u64) << 1 | 1,
            };
            Some((10u64 | (s << 8), offset as u32 as u64))
        }
        InstData::VariadicStart => Some((11u64, 0)),
        _ => None,
    }
}

/// Scoped tables without undo logs: every entry remembers the block that
/// established it and is only valid where that block dominates (O(1) check).
/// Visiting blocks in dominator-tree pre-order and overwriting only invalid
/// entries keeps every valid entry reachable.
struct State<'a> {
    dt: Option<&'a DomTree>,
    pure: FxHashMap<(u64, u64), (Inst, Block)>,
    pure_large: FxHashMap<InstData, (Inst, Block)>,
    /// A select must precede its uses in dominator order. If its condition
    /// has never had a fact, scanning operands for that select cannot help.
    /// Collisions in these bit sets only enable the ordinary scan earlier.
    select_conditions: u64,
    select_vals_bloom: u64,
    /// Whether `pure` has ever held an overflow check (else no sum looks
    /// one up).
    overflow_keys: bool,
    fact_conditions: u64,
    rel_bloom: u64,
    const_rel_bloom: u64,
    upper_bloom: u64,
    /// Known truth of condition values.
    facts: FxHashMap<Value, (bool, Block)>,
    /// Known relations `a cc b`.
    rel: FxHashMap<(Value, Value), RelationFacts>,
    /// Comparisons against constants, indexed by the non-constant operand.
    const_rel: FxHashMap<Value, ConstantFacts>,
    /// Upper bounds by value: `x cc y` with cc in {eq, ult, ule, slt, sle}.
    upper: FxHashMap<Value, UpperBounds>,
}

fn condition_bit(v: Value) -> u64 {
    1 << (v.index() % 64)
}

impl State<'_> {
    #[inline(always)]
    fn dominates(&self, a: Block, b: Block) -> bool {
        a == b || self.dt.is_none_or(|dt| dt.dominates(a, b))
    }
    #[inline]
    fn has_facts(&self) -> bool {
        self.fact_conditions != 0 || !self.rel.is_empty() || !self.const_rel.is_empty()
    }
    fn fact(&self, v: Value, cur: Block) -> Option<bool> {
        self.facts.get(&v).filter(|(_, b)| self.dominates(*b, cur)).map(|x| x.0)
    }
    fn set_fact(&mut self, v: Value, t: bool, at: Block) {
        self.fact_conditions |= condition_bit(v);
        let dt = self.dt;
        match self.facts.entry(v) {
            Entry::Occupied(mut e) => {
                let pb = e.get().1;
                if pb != at && dt.is_some_and(|d| !d.dominates(pb, at)) {
                    e.insert((t, at));
                }
            }
            Entry::Vacant(e) => {
                e.insert((t, at));
            }
        }
    }
    fn add_rel(&mut self, cc: IntCC, a: Value, b: Value, at: Block) {
        if a == b {
            return;
        }
        self.rel_bloom |= condition_bit(a) | condition_bit(b);
        let dt = self.dt;
        let dom = |blk: Block| blk == at || dt.is_none_or(|d| d.dominates(blk, at));
        let (key, cc_for_key) = if a < b { ((a, b), cc) } else { ((b, a), cc.swap()) };
        let e = self.rel.entry(key).or_default();
        e.retain(|(_, blk)| dom(*blk));
        if e.iter().any(|&(known, _)| known == cc_for_key) {
            return;
        }
        e.push((cc_for_key, at));
        let mut ub = |x: Value, cc: IntCC, y: Value| {
            self.upper_bloom |= condition_bit(x);
            let e = self.upper.entry(x).or_default();
            e.retain(|(_, _, blk)| dom(*blk));
            if e.len() < MAX_UPPER_BOUNDS {
                e.push((cc, y, at));
            }
        };
        match cc {
            IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle => ub(a, cc, b),
            IntCC::Ugt | IntCC::Uge | IntCC::Sgt | IntCC::Sge => ub(b, cc.swap(), a),
            IntCC::Eq => {
                ub(a, IntCC::Eq, b);
                ub(b, IntCC::Eq, a);
            }
            IntCC::Ne => {}
        }
    }
    fn add_const_rel(&mut self, cc: IntCC, v: Value, k: u128, at: Block) {
        self.const_rel_bloom |= condition_bit(v);
        let dt = self.dt;
        let facts = self.const_rel.entry(v).or_default();
        facts.retain(|(_, _, blk)| *blk == at || dt.is_none_or(|d| d.dominates(*blk, at)));
        if facts.len() < 4 && !facts.iter().any(|&(old_cc, old_k, _)| (old_cc, old_k) == (cc, k)) {
            facts.push((cc, k, at));
        }
    }
    fn leaf_umax(&self, f: &Function, v: Value, cur: Block) -> u128 {
        let v = f.resolve(v);
        let full = mask(f.value_type(v), u128::MAX);
        if let Some((_, c)) = iconst_of(f, v) { return c; }
        let mut hi = full;
        if self.const_rel_bloom & condition_bit(v) != 0 && let Some(facts) = self.const_rel.get(&v) {
            for &(cc, k, at) in facts {
                if self.dominates(at, cur) && k <= full && let Some((l, h)) = comparison_range(cc, k, full) && l <= h {
                    hi = hi.min(h);
                }
            }
        }
        if matches!(f.value_inst_data(v), Some(InstData::Unary { op: UnaryOp::Uext, .. } | InstData::Binary { op: BinaryOp::Band, .. })) {
            hi = hi.min(crate::instcombine::umax_upto(f, v, 0, 1));
        }
        hi
    }
    // Bound (index & mask) + zero_extend(max(floor, offset)), optionally
    // biased down by a constant. Neither arithmetic step may wrap.
    fn masked_sum_range(&self, f: &Function, x: Value, cur: Block) -> Option<(u128, u128)> {
        let full = mask(f.value_type(x), u128::MAX);
        let (sum, bias) = match unsigned_offset(f, x) {
            Some((base, k)) if k != 0 => (base, full - k + 1),
            _ => (x, 0),
        };
        let &InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = f.value_inst_data(sum)? else { return None };
        for (idx, offset) in [(a, b), (b, a)] {
            let idx = f.resolve(idx);
            if !matches!(f.value_inst_data(idx), Some(InstData::Binary { op: BinaryOp::Band, .. })) {
                continue;
            }
            let src = unsigned_source(f, f.resolve(offset));
            let Some(&InstData::Binary { op: BinaryOp::Umax, args }) = f.value_inst_data(src) else { continue };
            let floor = args.into_iter().filter_map(|v| iconst_of(f, f.resolve(v)).map(|(_, k)| k)).max()?;
            let hi = self.leaf_umax(f, src, cur);
            let idx_hi = self.leaf_umax(f, idx, cur);
            if bias <= floor && floor <= hi && idx_hi <= full - hi {
                return Some((floor - bias, idx_hi + hi - bias));
            }
        }
        None
    }

    fn record_shifted_constant(&mut self, f: &Function, cc: IntCC, v: Value, k: u128, at: Block) {
        if !matches!(cc, IntCC::Ult | IntCC::Ule) { return; }
        let Some((base, off)) = unsigned_offset(f, v) else { return };
        let full = mask(f.value_type(v), u128::MAX);
        if k > full { return; }
        let Some((_, upper)) = comparison_range(cc, k, full) else { return };
        // (base - d) <= upper implies base <= d + upper only when
        // translating the entire interval back cannot wrap.
        let d = full - off + 1;
        if let Some(hi) = d.checked_add(upper).filter(|&hi| hi < full) {
            self.add_const_rel(IntCC::Ule, base, hi, at);
        }
    }

    fn query_constant(&self, f: &Function, cc: IntCC, x: Value, k: u128, cur: Block) -> Option<bool> {
        let max = mask(f.value_type(x), u128::MAX);
        // An unsigned query can use a zero extension's narrower source.
        if k > max {
            debug_assert!(!cc.is_signed());
            return Some(matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Ne));
        }
        let bit = condition_bit(x);
        let facts = if self.const_rel_bloom & bit != 0 { self.const_rel.get(&x) } else { None };
        let truth = if self.fact_conditions & bit != 0 { self.fact(x, cur) } else { None };
        let sum = match f.value_inst_data(x) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args }) if f.value_type(x).is_int() => Some(args),
            _ => None,
        };
        if facts.is_none() && truth.is_none() && sum.is_none() {
            return None;
        }
        let yes = comparison_range(cc, k, max);
        let no = comparison_range(cc.inverse(), k, max);
        let decide = |range| {
            if !yes.is_some_and(|yes| ranges_overlap(range, yes, max)) {
                Some(false)
            } else if !no.is_some_and(|no| ranges_overlap(range, no, max)) {
                Some(true)
            } else {
                None
            }
        };
        if let Some(truth) = truth
            && let Some(result) = decide(if truth { (1, max) } else { (0, 0) })
        {
            return Some(result);
        }
        for &(known, bound, blk) in facts.into_iter().flatten() {
            if self.dominates(blk, cur)
                && let Some(range) = comparison_range(known, bound, max)
                && let Some(result) = decide(range)
            {
                return Some(result);
            }
        }
        if let Some([a, b]) = sum {
            let (ah, bh) = (self.leaf_umax(f, a, cur), self.leaf_umax(f, b, cur));
            if ah <= max - bh && let Some(answer) = decide((0, ah + bh)) {
                return Some(answer);
            }
            if matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge) {
                return self.masked_sum_range(f, x, cur).and_then(decide);
            }
        }
        None
    }
    /// True if `x + k` (k > 0) provably does not overflow, in the unsigned
    /// range (`signed == false`) or the signed range.
    fn add_no_overflow(&self, f: &Function, x: Value, k: u128, signed: bool, cur: Block) -> bool {
        let ty = f.value_type(x);
        let umax = mask(ty, u128::MAX);
        let smax = crate::fold::signed_max_bits(ty);
        let max = if signed { smax } else { umax };
        let source = if signed { x } else { unsigned_source(f, x) };
        if self.upper_bloom & condition_bit(source) == 0 {
            return false;
        }
        let Some(bounds) = self.upper.get(&source) else { return false };
        for &(cc, y, blk) in bounds {
            if !self.dominates(blk, cur) {
                continue;
            }
            let strict = matches!(cc, IntCC::Ult | IntCC::Slt);
            let fact_signed = matches!(cc, IntCC::Slt | IntCC::Sle);
            // Upper bound of x valid in the queried range, if any.
            let bound: Option<u128> = match (iconst_of(f, y), fact_signed, signed) {
                // x <=u c (unsigned fact, constant).
                (Some((_, c)), _, true) if cc == IntCC::Eq => Some(sign_extend(ty, c).max(0) as u128),
                (Some((_, c)), false, _) => {
                    let b = if strict { c.checked_sub(1) } else { Some(c) };
                    // For a signed query x is in [0, b] only if b <= smax.
                    b.filter(|&b| !signed || b <= smax)
                }
                // x <=s c (signed fact, constant): no unsigned bound (x may be negative).
                (Some((_, c)), true, true) => {
                    let cs = sign_extend(ty, c);
                    let b = if strict { cs.saturating_sub(1) } else { cs };
                    Some(if b < 0 { 0 } else { b as u128 })
                }
                (Some(_), true, false) => None,
                // x < y for some y in the same domain: x <= max - 1, provided y
                // is no wider than x's queried type (comparing `u8 as u64 < y: u64`
                // still allows `x == u8::MAX`).
                (None, fs, s) if strict && fs == s && f.value_type(y).bits() <= ty.bits() => Some(max - 1),
                (None, ..) => None,
            };
            if bound.is_some_and(|b| b.checked_add(k).is_some_and(|s| s <= max)) {
                return true;
            }
        }
        false
    }
    fn query_relation(&self, cc: IntCC, a: Value, b: Value, cur: Block) -> Option<bool> {
        if a == b {
            return Some(order_mask(cc) & 0b010 != 0);
        }
        if self.rel_bloom & condition_bit(a) == 0 || self.rel_bloom & condition_bit(b) == 0 {
            return None;
        }
        let (key, cc) = if a < b { ((a, b), cc) } else { ((b, a), cc.swap()) };
        let mut possible = 0b111;
        for &(known, blk) in self.rel.get(&key)? {
            if !self.dominates(blk, cur) {
                continue;
            }
            possible &= orders_in_domain(known, cc.is_signed());
        }
        decide_order(possible, cc)
    }

    fn query_base(&self, f: &Function, cc: IntCC, x: Value, y: Value, cur: Block) -> Option<bool> {
        if let Some(t) = self.query_relation(cc, x, y, cur) {
            return Some(t);
        }
        match (iconst_of(f, x), iconst_of(f, y)) {
            (None, Some((_, k))) => self.query_constant(f, cc, x, k, cur),
            (Some((_, k)), None) => self.query_constant(f, cc.swap(), y, k, cur),
            (Some((ty, a)), Some((_, b))) => {
                Some(crate::fold::icmp(cc, if cc.is_signed() { ty } else { Type::I128 }, a, b))
            }
            _ => None,
        }
    }

    fn record_cmp(&mut self, f: &Function, cc: IntCC, x: Value, y: Value, at: Block) {
        let (a, b) = comparison_sources(f, cc, x, y);
        self.add_rel(cc, a, b, at);
        self.record_min_max(f, cc, a, b, at, 2);
        if matches!(cc, IntCC::Eq | IntCC::Ne) && (a, b) != (x, y) {
            // Equality facts also apply to signed tests on the wide values.
            self.add_rel(cc, x, y, at);
        }
        let (ka, kb) = (iconst_of(f, a), iconst_of(f, b));
        let mut record_constant = |cc, original, source, k| {
            self.add_const_rel(cc, original, k, at);
            self.record_shifted_constant(f, cc, source, k, at);
            if source != original && k <= mask(f.value_type(source), u128::MAX) {
                self.add_const_rel(cc, source, k, at);
            }
        };
        match (ka, kb) {
            (None, Some((_, k))) => record_constant(cc, x, a, k),
            (Some((_, k)), None) => record_constant(cc.swap(), y, b, k),
            _ => {}
        }
        // The upper endpoint of a strict unsigned comparison is nonzero.
        let positive = match cc {
            IntCC::Ult => Some((y, b)),
            IntCC::Ugt => Some((x, a)),
            IntCC::Ule if ka.is_some_and(|(_, k)| k != 0) => Some((y, b)),
            IntCC::Uge if kb.is_some_and(|(_, k)| k != 0) => Some((x, a)),
            _ => None,
        };
        if let Some((v, source)) = positive {
            self.set_fact(v, true, at);
            if v != source {
                self.set_fact(source, true, at);
            }
        }
    }

    fn record_condition(&mut self, f: &Function, v: Value, truth: bool, at: Block, depth: u8) {
        let v = f.resolve(v);
        self.set_fact(v, truth, at);
        match f.value_inst_data(v).copied() {
            Some(InstData::Icmp { cc, args: [x, y] }) => {
                let cc = if truth { cc } else { cc.inverse() };
                let (x, y) = (f.resolve(x), f.resolve(y));
                self.record_cmp(f, cc, x, y, at);
                if !cc.is_signed() && !matches!(cc, IntCC::Eq | IntCC::Ne) {
                    for v in [x, y] {
                        self.record_offset_order(f, v, at);
                    }
                }
            }
            // A true AND has two nonzero operands, a false OR two zero operands.
            Some(InstData::Binary { op, args })
                if depth > 0 && op == if truth { BinaryOp::Band } else { BinaryOp::Bor } =>
            {
                for arg in args {
                    self.record_condition(f, arg, truth, at, depth - 1);
                }
            }
            Some(InstData::Overflow { op: op @ (OverflowOp::Uadd | OverflowOp::Usub), args })
                if !truth && let ValueDef::Result(inst, 1) = f.value_def(v) =>
            {
                let result = f.resolve(f.first_result(inst));
                let a = f.resolve(args[0]);
                if op == OverflowOp::Uadd {
                    self.record_cmp(f, IntCC::Ule, a, result, at);
                    self.record_cmp(f, IntCC::Ule, f.resolve(args[1]), result, at);
                } else {
                    self.record_cmp(f, IntCC::Ule, result, a, at);
                }
            }
            _ => {}
        }
    }

    /// `x < min(p, q)` gives `x < p` and `x < q`; `max(p, q) < y` gives
    /// `p < y` and `q < y` (in the order of the comparison, a loop over
    /// `0..a.len().min(b.len())` indexing both slices).
    fn record_min_max(&mut self, f: &Function, cc: IntCC, a: Value, b: Value, at: Block, depth: u8) {
        let (lo, cc, hi) = match cc {
            IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle => (a, cc, b),
            IntCC::Ugt | IntCC::Uge | IntCC::Sgt | IntCC::Sge => (b, cc.swap(), a),
            _ => return,
        };
        let signed = cc.is_signed();
        let (min, max) = if signed { (BinaryOp::Smin, BinaryOp::Smax) } else { (BinaryOp::Umin, BinaryOp::Umax) };
        let parts = |v: Value, want: BinaryOp| match f.value_inst_data(v) {
            Some(&InstData::Binary { op, args: [p, q] }) if op == want => Some([f.resolve(p), f.resolve(q)]),
            _ => None,
        };
        let ty = f.value_type(lo);
        if let Some(args) = parts(hi, min) {
            for p in args {
                if f.value_type(p) == ty || !signed {
                    let (l, r) = comparison_sources(f, cc, lo, p);
                    self.add_rel(cc, l, r, at);
                    // A bound derived from x < min(y, K) is also available
                    // to interval queries, which index facts by x alone.
                    if !signed && let Some((_, k)) = iconst_of(f, r)
                        && k <= mask(f.value_type(l), u128::MAX)
                    {
                        self.add_const_rel(cc, l, k, at);
                    }
                    if depth > 1 {
                        self.record_min_max(f, cc, l, r, at, depth - 1);
                    }
                }
            }
        }
        if let Some(args) = parts(lo, max) {
            for p in args {
                if f.value_type(p) == f.value_type(hi) || !signed {
                    let (l, r) = comparison_sources(f, cc, p, hi);
                    self.add_rel(cc, l, r, at);
                    if depth > 1 {
                        self.record_min_max(f, cc, l, r, at, depth - 1);
                    }
                }
            }
        }
    }

    /// Facts at a loop header `h` that hold on every iteration, by
    /// induction over its incoming edges (the facts of the blocks above
    /// `h` are known; those inside the loop are found from the branches
    /// that dominate each back edge):
    /// * `p <=u B` for a parameter `p` and a bound `B` defined above `h`,
    ///   when each entry value is at most `B` and each back edge passes
    ///   `p` itself, a value it tested `<= B` / `< B`, or `p + 1` after
    ///   `p < B` or `p != B` (with `p <= B` assumed, `p != B` is `p < B`).
    /// * `p >=u c` when every entry value is a constant of at least `c`
    ///   and each back edge passes `p` or `p + 1` after a test `p < X`
    ///   (for some `X`) or `p != B` with `p <= B`: the `+ 1` cannot wrap.
    fn record_inductive(&mut self, f: &Function, cfg: &whizzler_ir::analysis::Cfg, dt: &DomTree, joins: &mut JoinCx, h: Block) {
        const MAX_EDGES: usize = 8;
        let preds = cfg.preds(h);
        if preds.len() > MAX_EDGES || !preds.iter().any(|&p| dt.dominates(h, p)) {
            return;
        }
        // Incoming edges: (from, is back edge, its conditions as `(lhs, kind, rhs)`).
        let mut edges: SmallVec<[(Block, bool, EdgeConds); 4]> = SmallVec::new();
        for (n, &pr) in preds.iter().enumerate() {
            if preds[..n].contains(&pr) {
                continue;
            }
            let back = dt.dominates(h, pr);
            let mut conds = SmallVec::new();
            if back {
                let Some(t) = f.terminator(pr) else { return };
                if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) {
                    if then_dest.block == else_dest.block {
                        // Both edges reach `h`: no condition, and each
                        // edge has its own arguments.
                        return;
                    }
                    edge_conditions(f, cond, then_dest.block == h, &mut conds, 2);
                }
                let mut d = pr;
                let mut steps = 0;
                while d != h && steps < 32 {
                    let Some(s) = dt.idom(d) else { return };
                    if cfg.preds(d) == [s]
                        && let Some(t) = f.terminator(s)
                        && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
                        && then_dest.block != else_dest.block
                    {
                        edge_conditions(f, cond, then_dest.block == d, &mut conds, 2);
                    }
                    d = s;
                    steps += 1;
                }
                if d != h {
                    return;
                }
            }
            edges.push((pr, back, conds));
        }
        let arg = |pr: Block, k: usize| -> Option<Value> {
            let t = f.terminator(pr)?;
            let mut found: Option<Option<Value>> = None;
            f.for_each_dest(t, |bc| {
                if bc.block == h {
                    let a = f.list(bc.args).get(k).map(|&a| f.resolve(a));
                    // Two edges with different values: give up.
                    found = Some(match found {
                        None => a,
                        Some(prev) if prev == a => a,
                        Some(_) => None,
                    });
                }
            });
            found.flatten()
        };
        let invariant = |joins: &mut JoinCx, v: Value| {
            iconst_of(f, v).is_some() || joins.def_block(f, v).is_some_and(|b| b != h && dt.dominates(b, h))
        };
        for (k, &p) in f.block_params(h).iter().enumerate() {
            let ty = f.value_type(p);
            if f.resolve(p) != p || !ty.is_int() || ty.bits() > 64 {
                continue;
            }
            let mut args: SmallVec<[Value; 4]> = SmallVec::new();
            for e in &edges {
                match arg(e.0, k) {
                    Some(a) if f.value_type(a) == ty => args.push(a),
                    _ => break,
                }
            }
            if args.len() != edges.len() {
                continue;
            }
            let has = |conds: &[(Value, Kind, Value)], l: Value, kind: Kind, r: Value| conds.contains(&(l, kind, r));
            let plus_one = |a: Value| unsigned_offset(f, a) == Some((p, 1));
            // Candidate bounds, from the first back edge.
            let mut bounds: SmallVec<[Value; 4]> = SmallVec::new();
            if let Some((i, e)) = edges.iter().enumerate().find(|(_, e)| e.1) {
                let a = args[i];
                for &(l, kind, r) in &e.2 {
                    let ok = (l == a && matches!(kind, Kind::Lt | Kind::Le)) || (l == p && plus_one(a) && matches!(kind, Kind::Lt | Kind::Ne));
                    if ok && r != p && f.value_type(r) == ty && !bounds.contains(&r) && invariant(joins, r) {
                        bounds.push(r);
                    }
                }
            }
            let mut upper: Option<Value> = None;
            for &b in &bounds {
                let holds = edges.iter().zip(&args).all(|(e, &a)| {
                    if !e.1 {
                        a == b
                            || iconst_of(f, a).is_some_and(|(_, c)| c == 0)
                            || self.proves_order(f, false, false, a, b, h)
                    } else {
                        a == p
                            || has(&e.2, a, Kind::Le, b)
                            || has(&e.2, a, Kind::Lt, b)
                            || (plus_one(a) && (has(&e.2, p, Kind::Lt, b) || has(&e.2, p, Kind::Ne, b)))
                    }
                });
                if holds {
                    self.add_rel(IntCC::Ule, p, b, h);
                    self.fact_conditions |= condition_bit(p);
                    upper = Some(b);
                    break;
                }
            }
            // A lower bound above zero.
            let mut low = u128::MAX;
            let lower = edges.iter().zip(&args).all(|(e, &a)| {
                if !e.1 {
                    iconst_of(f, a).is_some_and(|(_, c)| {
                        low = low.min(c);
                        true
                    })
                } else {
                    a == p
                        || (plus_one(a)
                            && e.2.iter().any(|&(l, kind, r)| {
                                l == p && (kind == Kind::Lt || (kind == Kind::Ne && Some(r) == upper))
                            }))
                }
            });
            if lower && low != 0 && low != u128::MAX {
                self.add_const_rel(IntCC::Uge, p, low, h);
                self.fact_conditions |= condition_bit(p);
            }
        }
    }

    fn record_offset_order(&mut self, f: &Function, v: Value, at: Block) {
        let Some((base, k)) = unsigned_offset(f, v) else { return };
        let limit = mask(f.value_type(v), u128::MAX) - k;
        let source = unsigned_source(f, base);
        match self.query_constant(f, IntCC::Ule, base, limit, at) {
            Some(false) => self.add_rel(IntCC::Ult, v, source, at),
            Some(true) => self.add_rel(IntCC::Ult, source, v, at),
            None if self.add_no_overflow(f, base, k, false, at)
                || crate::instcombine::umax_upto(f, base, 0, 2) <= limit =>
            {
                self.add_rel(IntCC::Ult, source, v, at);
            }
            None => {}
        }
    }

    fn proves_order(&self, f: &Function, signed: bool, strict: bool, x: Value, y: Value, cur: Block) -> bool {
        let cc = less_than_cc(signed, strict);
        let (x, y) = comparison_sources(f, cc, x, y);
        self.query_base(f, cc, x, y, cur)
            .unwrap_or_else(|| self.proves_transitive_order(f, signed, strict, x, y, cur))
    }

    /// A two-edge chain is enough for a loop index or subslice with
    /// `i < mid <= len`. Equality can bridge either order.
    fn proves_transitive_order(&self, f: &Function, signed: bool, strict: bool, x: Value, y: Value, cur: Block) -> bool {
        if self.upper_bloom & condition_bit(x) == 0 {
            return false;
        }
        self.upper.get(&x).is_some_and(|bounds| bounds.iter().any(|&(known, mid, at)| {
            if !self.dominates(at, cur)
                || (known != IntCC::Eq && known.is_signed() != signed)
                || (signed && f.value_type(x) != f.value_type(mid))
            {
                return false;
            }
            let strict = strict && !strict_order(known);
            self.query_base(f, less_than_cc(signed, strict), mid, y, cur) == Some(true)
        }))
    }

    fn query_cmp(&self, f: &Function, cc: IntCC, x: Value, y: Value, cur: Block) -> Option<bool> {
        if self.fact_conditions == 0 && self.const_rel.is_empty() {
            return None;
        }
        let (a, b) = comparison_sources(f, cc, x, y);
        if let Some(t) = self.query_base(f, cc, a, b, cur).or_else(|| {
            if (a, b) != (x, y) { self.query_base(f, cc, x, y, cur) } else { None }
        }) {
            return Some(t);
        }
        for (want, result) in [(cc, true), (cc.inverse(), false)] {
            let signed = want.is_signed();
            let strict = strict_order(want);
            let (lhs, rhs) = match want {
                IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle => (a, b),
                IntCC::Ugt | IntCC::Uge | IntCC::Sgt | IntCC::Sge => (b, a),
                _ => continue,
            };
            if self.proves_transitive_order(f, signed, strict, lhs, rhs, cur)
                || (!signed && self.proves_unsigned_order(f, strict, lhs, rhs, cur))
            {
                return Some(result);
            }
        }
        None
    }

    /// `base + k < y` (`<= y` unless `strict`), from `base < top - c`
    /// (or `<=`) with `top >= c` and `top <= y`: then `base + k <= top - c
    /// + k - 1`, below `top` for every `k <= c` (and no sum wraps). The
    /// bound of a loop over `0..len - 3` that reads `a[i + 3]`.
    fn below_offset_bound(&self, f: &Function, base: Value, k: u128, strict: bool, y: Value, cur: Block) -> bool {
        let ty = f.value_type(base);
        let max = mask(ty, u128::MAX);
        if k > max >> 1 || self.upper_bloom & condition_bit(base) == 0 {
            return false;
        }
        let Some(bounds) = self.upper.get(&base) else { return false };
        bounds.iter().any(|&(cc, mid, at)| {
            if !matches!(cc, IntCC::Ult | IntCC::Ule) || !self.dominates(at, cur) || f.value_type(mid) != ty {
                return false;
            }
            // mid = top + m with m = 2^w - c: top - c.
            let Some((top, m)) = unsigned_offset(f, mid) else { return false };
            let c = max - m + 1;
            if c > max >> 1 || f.value_type(top) != ty {
                return false;
            }
            let slack = c + u128::from(cc == IntCC::Ult);
            k + u128::from(strict) <= slack
                && self.query_constant(f, IntCC::Uge, top, c, cur) == Some(true)
                && (top == y || self.query_base(f, IntCC::Ule, top, y, cur) == Some(true))
        })
    }

    /// `(p << s) + k < y` with `k < 2^s` (also `|` for `+`), from
    /// `p < (top >> s)` and `top <= y`: `p << s <= top - 2^s` then (and
    /// nothing wraps). A loop over `0..len / 2` that reads `a[2 * i + 1]`.
    fn below_scaled_bound(&self, f: &Function, x: Value, y: Value, cur: Block) -> bool {
        let shifted = |v: Value| match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Ishl, args: [p, s] }) => {
                iconst_of(f, f.resolve(s)).map(|(_, s)| (f.resolve(p), s))
            }
            _ => None,
        };
        let ty = f.value_type(x);
        let (p, s, k) = if let Some((p, s)) = shifted(x) {
            (p, s, 0)
        } else {
            let Some(&InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Bor, args: [a, b] }) = f.value_inst_data(x) else { return false };
            let (a, b) = (f.resolve(a), f.resolve(b));
            let (sh, k) = match (iconst_of(f, a), iconst_of(f, b)) {
                (None, Some((_, k))) => (a, k),
                (Some((_, k)), None) => (b, k),
                _ => return false,
            };
            let Some((p, s)) = shifted(sh) else { return false };
            (p, s, k)
        };
        if s == 0 || s >= u128::from(ty.bits()) || k >> s != 0 || f.value_type(p) != ty || self.upper_bloom & condition_bit(p) == 0 {
            return false;
        }
        let Some(bounds) = self.upper.get(&p) else { return false };
        bounds.iter().any(|&(cc, mid, at)| {
            cc == IntCC::Ult
                && self.dominates(at, cur)
                && matches!(f.value_inst_data(mid), Some(&InstData::Binary { op: BinaryOp::Ushr, args: [top, sh] })
                    if iconst_of(f, f.resolve(sh)).is_some_and(|(_, t)| t == s)
                        && f.value_type(top) == ty
                        && (f.resolve(top) == y || self.query_base(f, IntCC::Ule, f.resolve(top), y, cur) == Some(true)))
        })
    }

    fn proves_unsigned_order(&self, f: &Function, strict: bool, x: Value, y: Value, cur: Block) -> bool {
        // A narrow or masked index fits when a lower bound on the length
        // covers the entire range of the index.
        if self.const_rel.contains_key(&y) {
            let max = crate::instcombine::umax_upto(f, x, 0, 2);
            if self.query_constant(f, less_than_cc(false, strict).swap(), y, max, cur) == Some(true) {
                return true;
            }
        }
        if let Some(&InstData::Binary { op: BinaryOp::Urem, args: [_, divisor] }) = f.value_inst_data(x)
            && unsigned_source(f, f.resolve(divisor)) == y
            && self.query_constant(f, IntCC::Ne, y, 0, cur) == Some(true)
        {
            return true;
        }
        if let Some(&InstData::Binary { op: BinaryOp::Isub, args: [base, delta] }) = f.value_inst_data(x)
            && self.proves_order(f, false, false, f.resolve(delta), f.resolve(base), cur)
            && self.proves_order(f, false, strict, f.resolve(base), y, cur)
        {
            // A guarded subtraction is no greater than its left operand.
            return true;
        }
        if self.below_scaled_bound(f, x, y, cur) {
            return true;
        }
        if let Some((base, k)) = unsigned_offset(f, x) {
            // base < y implies base + 1 <= y, without overflow.
            if k == 1 && !strict && self.proves_order(f, false, true, base, y, cur) {
                return true;
            }
            if self.below_offset_bound(f, base, k, strict, y, cur) {
                return true;
            }
            // Adding k lowers the value exactly when it wraps. For
            // base - C this is the case base >= C.
            let limit = mask(f.value_type(x), u128::MAX) - k;
            if self.query_constant(f, IntCC::Ugt, base, limit, cur) == Some(true)
                && self.proves_order(f, false, false, base, y, cur)
            {
                return true;
            }
        }
        if let Some((base, k)) = unsigned_offset(f, y)
            && self.query_base(f, IntCC::Ule, x, unsigned_source(f, base), cur) == Some(true)
        {
            // If base + k does not wrap, base < base + k.
            let limit = mask(f.value_type(y), u128::MAX) - k;
            return self.query_constant(f, IntCC::Ule, base, limit, cur) == Some(true)
                || self.add_no_overflow(f, base, k, false, cur)
                || crate::instcombine::umax_upto(f, base, 0, 2) <= limit;
        }
        false
    }
}

/// An unsigned order between two values, as a branch establishes it.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Kind {
    Lt,
    Le,
    Ne,
}

/// Comparisons known on an edge, as [`edge_conditions`] lists them.
type EdgeConds = SmallVec<[(Value, Kind, Value); 8]>;

/// The unsigned comparisons that hold when `cond` is `truth`, as
/// `(lhs, kind, rhs)`: `a > b` is `(b, Lt, a)`, `a == b` both `a <= b`
/// and `b <= a`; a true AND (a false OR) holds both of its operands.
fn edge_conditions(f: &Function, cond: Value, truth: bool, out: &mut EdgeConds, depth: u8) {
    let cond = f.resolve(cond);
    match f.value_inst_data(cond).copied() {
        Some(InstData::Icmp { cc, args: [x, y] }) => {
            let cc = if truth { cc } else { cc.inverse() };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let mut push = |e| {
                if out.len() < out.inline_size() * 2 {
                    out.push(e);
                }
            };
            match cc {
                IntCC::Ult => push((x, Kind::Lt, y)),
                IntCC::Ugt => push((y, Kind::Lt, x)),
                IntCC::Ule => push((x, Kind::Le, y)),
                IntCC::Uge => push((y, Kind::Le, x)),
                IntCC::Ne => {
                    push((x, Kind::Ne, y));
                    push((y, Kind::Ne, x));
                }
                IntCC::Eq => {
                    push((x, Kind::Le, y));
                    push((y, Kind::Le, x));
                }
                _ => {}
            }
        }
        Some(InstData::Binary { op, args }) if depth > 0 && op == if truth { BinaryOp::Band } else { BinaryOp::Bor } => {
            for a in args {
                edge_conditions(f, a, truth, out, depth - 1);
            }
        }
        _ => {}
    }
}

/// A nonzero constant offset, represented modulo the result's width.
fn unsigned_offset(f: &Function, v: Value) -> Option<(Value, u128)> {
    let InstData::Binary { op, args: [a, b] } = *f.value_inst_data(v)? else { return None };
    let (base, k) = match op {
        BinaryOp::Iadd => iconst_of(f, b).map(|(_, k)| (a, k)).or_else(|| iconst_of(f, a).map(|(_, k)| (b, k)))?,
        BinaryOp::Isub => {
            let (ty, k) = iconst_of(f, b)?;
            (a, mask(ty, k.wrapping_neg()))
        }
        _ => return None,
    };
    (k != 0).then(|| (f.resolve(base), k))
}

/// Normalizes a pure instruction for hashing (in place); returns whether it changed.
#[inline(always)]
fn normalize(d: &mut InstData) -> bool {
    match d {
        // Float operands are never swapped: NaN payload propagation depends on order.
        InstData::Binary { op, args } if op.is_commutative() && !op.is_float() && args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        InstData::Overflow { op, args }
            if matches!(op, OverflowOp::Uadd | OverflowOp::Sadd | OverflowOp::Umul | OverflowOp::Smul)
                && args[0] > args[1] =>
        {
            args.swap(0, 1);
            true
        }
        InstData::Icmp { cc, args } if args[0] > args[1] => {
            args.swap(0, 1);
            *cc = cc.swap();
            true
        }
        InstData::Fcmp { cc: FloatCC::Eq | FloatCC::Ne | FloatCC::Ord | FloatCC::Uno, args } if args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        InstData::VBinary { op, shape, args } if op.is_commutative() && !shape.is_float() && args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        InstData::VIcmp { cc, args, .. } if args[0] > args[1] => {
            args.swap(0, 1);
            *cc = cc.swap();
            true
        }
        InstData::VFcmp { cc: FloatCC::Eq | FloatCC::Ne | FloatCC::Ord | FloatCC::Uno, args, .. } if args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        _ => false,
    }
}

/// Reuse a dominating offset calculation: (a + b) + c becomes
/// (a + c) + b. Integer addition wraps at the same width in either order.
fn reassociate_iadd(f: &Function, st: &State<'_>, block: Block, key: InstData) -> Option<InstData> {
    let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = key else { return None };
    let (inner, c) = if iconst_of(f, x).is_some() { (y, x) } else { (x, y) };
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.value_inst_data(inner)? else { return None };
    if iconst_of(f, c).is_none() || iconst_of(f, a).is_some() || iconst_of(f, b).is_some() {
        return None;
    }
    // Only replace a local addition, and prefer an exact match.
    let (_, ib) = *st.pure.get(&pack_pure_key(f.value_inst_data(inner)?)?)?;
    if ib != block || st.pure.get(&pack_pure_key(&key)?).is_some_and(|&(_, pb)| st.dominates(pb, block)) {
        return None;
    }
    for (base, index) in [(a, b), (b, a)] {
        let mut probe = InstData::Binary { op: BinaryOp::Iadd, args: [base, c] };
        normalize(&mut probe);
        if let Some(&(prev, pb)) = st.pure.get(&pack_pure_key(&probe)?)
            && pb != block && st.dominates(pb, block)
        {
            let mut rewritten = InstData::Binary { op: BinaryOp::Iadd, args: [f.first_result(prev), index] };
            normalize(&mut rewritten);
            return Some(rewritten);
        }
    }
    None
}

pub fn cse(f: &mut Function, cx: &PassCtx) -> bool {
    LAST_NORMALIZED.with(|c| c.set(false));
    let removed = remove_unreachable_blocks(f);
    if f.layout.is_empty() {
        return removed;
    }
    if f.layout.len() == 1 {
        let entry = f.layout[0];
        let insts = f.block_insts(entry);
        let live = insts.len();
        if live <= 1 {
            return removed;
        }
        let mut loads = 0usize;
        let mut has_store = false;
        for &i in insts {
            match f.inst(i) {
                InstData::Load { .. } => {
                    loads += 1;
                    if loads >= 2 || has_store {
                        break;
                    }
                }
                InstData::Store { .. } => {
                    has_store = true;
                    if loads >= 1 {
                        break;
                    }
                }
                _ => {}
            }
        }
        let has_loads = loads >= 2 || (loads == 1 && has_store);
        let alias = if has_loads { Some(AliasInfo::shared_recycled(f, &[entry], cx, !removed)) } else { None };
        let mut tables = TABLES.try_with(|t| std::mem::take(&mut *t.borrow_mut())).unwrap_or_default();
        tables.pure.reserve((live / 2).min(2048));
        let mut st = State {
            dt: None,
            pure: tables.pure,
            pure_large: tables.pure_large,
            select_conditions: 0,
            select_vals_bloom: 0,
            overflow_keys: false,
            fact_conditions: 0,
            rel_bloom: 0,
            const_rel_bloom: 0,
            upper_bloom: 0,
            facts: tables.facts,
            rel: tables.rel,
            const_rel: tables.const_rel,
            upper: tables.upper,
        };
        let mut mem: Vec<MemFact> = tables.spare.pop().unwrap_or_default();
        let mut out = tables.out;
        let mut alias_bloom = 0u64;
        let mut has_const_alias = false;
        let c = process_block(f, cx, entry, &mut st, alias.as_deref(), &mut mem, &mut out, &mut alias_bloom, &mut has_const_alias, true);
        if mem.capacity() != 0 {
            mem.clear();
            tables.spare.push(mem);
        }
        Tables::give_back(Tables {
            pure: st.pure,
            pure_large: st.pure_large,
            facts: st.facts,
            rel: st.rel,
            const_rel: st.const_rel,
            upper: st.upper,
            spare: tables.spare,
            out,
            npreds: tables.npreds,
            clobbers: tables.clobbers,
            clobbers_local: tables.clobbers_local,
            clean: tables.clean,
            clean_local: tables.clean_local,
            slot_writes: tables.slot_writes,
            joins_inst_block: tables.joins_inst_block,
            block_has_load: tables.block_has_load,
            subtree_has_load: tables.subtree_has_load,
        });
        return removed || c;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dom_tree());
    let Some(&entry) = dt.rpo.first() else { return removed };
    let nblocks = f.blocks.len();
    // The tables of the previous function on this thread, empty, so that
    // they are not allocated (and grown) again for every function.
    let mut tables = TABLES.try_with(|t| std::mem::take(&mut *t.borrow_mut())).unwrap_or_default();
    let mut block_has_load = tables.block_has_load;
    block_has_load.clear();
    block_has_load.resize(nblocks, false);
    // Incoming edge counts, fused into the RPO load scan (unreachable blocks
    // were already removed above, so `dt.rpo` visits every block in `f.layout`).
    let mut npreds = tables.npreds;
    npreds.clear();
    npreds.resize(nblocks, 0);
    let mut loads = 0usize;
    let mut load_block = Block::INVALID;
    let mut has_store = false;
    let mut live = 0usize;
    for &b in &dt.rpo {
        let insts = f.block_insts(b);
        live += insts.len();
        if let Some(&t) = insts.last() {
            match *f.inst(t) {
                InstData::Jump { dest } => npreds[dest.block.index()] += 1,
                InstData::Brif { then_dest, else_dest, .. } => {
                    npreds[then_dest.block.index()] += 1;
                    npreds[else_dest.block.index()] += 1;
                }
                InstData::Invoke { normal, unwind, .. } => {
                    npreds[normal.block.index()] += 1;
                    npreds[unwind.block.index()] += 1;
                }
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    for &(_, bc) in &sw.cases {
                        npreds[bc.block.index()] += 1;
                    }
                    npreds[sw.default.block.index()] += 1;
                }
                _ => {}
            }
        }
        let mut b_load = false;
        for &i in insts {
            match f.inst(i) {
                InstData::Load { .. } => {
                    loads += 1;
                    load_block = b;
                    b_load = true;
                    if loads >= 2 {
                        break;
                    }
                }
                InstData::Store { .. } => {
                    has_store = true;
                    if b_load {
                        break;
                    }
                }
                _ => {}
            }
        }
        if b_load {
            block_has_load[b.index()] = true;
        }
    }
    let has_loads = loads >= 2 || (loads == 1 && (has_store || cfg.preds(load_block).contains(&load_block)));
    let mut subtree_has_load = tables.subtree_has_load;
    subtree_has_load.clear();
    if has_loads {
        subtree_has_load.extend_from_slice(&block_has_load);
        for &b in dt.rpo.iter().rev() {
            if subtree_has_load[b.index()]
                && let Some(p) = dt.idom(b)
            {
                subtree_has_load[p.index()] = true;
            }
        }
    }
    let alias = if has_loads { Some(AliasInfo::shared_recycled(f, &dt.rpo, cx, !removed)) } else { None };
    // A unique edge from the immediate dominator inherits its memory facts
    // directly. Only the other blocks ask which paths clobber memory.
    let needs_regions = has_loads && dt.rpo.iter().skip(1).any(|&b| {
        npreds[b.index()] != 1 || dt.idom(b).is_none_or(|p| cfg.preds(b) != [p])
    });
    // Which blocks may write memory, found when first asked (what the pass
    // changes in a block never changes that).
    let mut clobbers_flags = tables.clobbers;
    clobbers_flags.clear();
    if needs_regions {
        clobbers_flags.resize(nblocks, CLOBBERS_UNKNOWN);
    }
    let mut clobbers = Clobbers { flags: clobbers_flags };
    // Blocks that may write a non-escaping stack slot (calls cannot),
    // computed lazily on demand.
    let track_local = alias.as_ref().is_some_and(|a| needs_regions && a.escaped.count() < f.slots.len());
    let mut clobbers_local_flags = tables.clobbers_local;
    clobbers_local_flags.clear();
    if track_local {
        clobbers_local_flags.resize(nblocks, CLOBBERS_UNKNOWN);
    }
    // Per block, the slots it may write (see [`slot_region_clean`]); only
    // needed when some slot escapes to `nocapture` parameters only, and
    // computed lazily per block when first queried.
    let has_exposed = alias.as_ref().is_some_and(|a| a.has_exposed());
    let mut slot_writes = tables.slot_writes;
    slot_writes.clear();

    // Sized for half the instructions at once, instead of growing
    // (and rehashing) through every power of two up to there.
    tables.pure.reserve((live / 2).min(2048));
    let mut st = State {
        dt: Some(dt),
        pure: tables.pure,
        pure_large: tables.pure_large,
        select_conditions: 0,
        select_vals_bloom: 0,
        overflow_keys: false,
        fact_conditions: 0,
        rel_bloom: 0,
        const_rel_bloom: 0,
        upper_bloom: 0,
        facts: tables.facts,
        rel: tables.rel,
        const_rel: tables.const_rel,
        upper: tables.upper,
    };
    let mut changed = removed;

    struct Frame {
        block: Block,
        child: usize,
        mem_out: Vec<MemFact>,
        prev_bloom: u64,
    }
    let mut stack: Vec<Frame> = Vec::with_capacity(dt.rpo.len().min(16));
    // Fact lists of the blocks that are done, to be filled again.
    let mut spare: Vec<Vec<MemFact>> = tables.spare;
    let mut out: Vec<Inst> = tables.out;
    let mut clean = tables.clean;
    clean.clear();
    clean.resize(clobbers.flags.len(), CLEAN_UNKNOWN);
    let mut clean_local = tables.clean_local;
    clean_local.clear();
    clean_local.resize(clobbers_local_flags.len(), CLEAN_UNKNOWN);
    let mut alias_bloom = 0u64;
    let mut has_const_alias = false;
    let mut joins_inst_block = tables.joins_inst_block;
    joins_inst_block.clear();
    let mut joins = JoinCx { budget: 1024 + 4 * live, inst_block: joins_inst_block };

    let mut pending: Option<(Block, Option<usize>)> = Some((entry, None));
    loop {
        if let Some((b, parent)) = pending.take() {
            let mut mem: Vec<MemFact> = Vec::new();
            let mut got_mem = false;
            let track_mem = has_loads && subtree_has_load[b.index()];
            let is_leaf = dt.children[b.index()].is_empty();
            if let Some(pi) = parent {
                let p = stack[pi].block;
                // Facts from the dominating branch.
                if npreds[b.index()] == 1
                    && let Some(t) = f.terminator(p)
                    && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
                    && then_dest.block != else_dest.block
                {
                    st.record_condition(f, cond, then_dest.block == b, b, 3);
                }
                if !f.block_params(b).is_empty() && cfg.preds(b).len() >= 2 {
                    // A merge is bounded only if every edge, including all
                    // backedges, provides a bounded argument.
                    if let Some(edges) = incoming_edges(f, cfg.preds(b), b) {
                        for (k, &param) in f.block_params(b).iter().enumerate() {
                            let ty = f.value_type(param);
                            if !ty.is_int() || f.resolve(param) != param { continue; }
                            let full = mask(ty, u128::MAX);
                            let bound = merged_param_umax(f, cfg, &edges, k, ty, &mut 8);
                            if bound < full {
                                st.add_const_rel(IntCC::Ule, param, bound, b);
                            }
                        }
                    }
                    st.record_inductive(f, cfg, dt, &mut joins, b);
                }
                if track_mem {
                    if !stack[pi].mem_out.is_empty() {
                        let single = npreds[b.index()] == 1 && cfg.preds(b) == [p];
                        let inherit = single || region_clean(cfg, dt, b, &mut |q| clobbers.get(f, cx, q), &mut clean, 0);
                        if inherit {
                            if stack[pi].child == dt.children[p.index()].len() {
                                // Last dominator child of `p`: take `mem_out` in O(1) without copying.
                                mem = std::mem::take(&mut stack[pi].mem_out);
                                got_mem = true;
                            } else {
                                mem = spare.pop().unwrap_or_default();
                                got_mem = true;
                                let pmem = &stack[pi].mem_out;
                                // Room for the block's own facts.
                                mem.reserve(pmem.len() + 4);
                                mem.extend_from_slice(pmem);
                            }
                        } else {
                            mem = spare.pop().unwrap_or_default();
                            got_mem = true;
                            let pmem = &stack[pi].mem_out;
                            if let Some(alias) = &alias
                                && has_exposed
                                && pmem.iter().any(|m| alias.is_exposed(m.loc.base))
                            {
                                if slot_writes.is_empty() {
                                    slot_writes.resize_with(nblocks, || None);
                                }
                                // Slots that only `nocapture` parameters were
                                // given: each keeps its contents if nothing in
                                // between writes it or passes it on to be
                                // written (checked for the first few).
                                let local_ok = pmem.iter().any(|m| alias.is_local(m.loc.base))
                                    && region_clean(cfg, dt, b, &mut |q| clobbers_local_at(f, alias, &mut clobbers_local_flags, q), &mut clean_local, 0);
                                let mut known: SmallVec<[(StackSlot, bool); 4]> = SmallVec::new();
                                for m in pmem {
                                    let keep = m.readonly
                                        || (local_ok && alias.is_local(m.loc.base))
                                        || match m.loc.base {
                                            Base::Slot(s) if alias.is_exposed(m.loc.base) => match known.iter().find(|k| k.0 == s) {
                                                Some(k) => k.1,
                                                None if known.len() < 4 => {
                                                    let ok = slot_region_clean(f, cx, alias, cfg, dt, b, s, &mut slot_writes);
                                                    known.push((s, ok));
                                                    ok
                                                }
                                                None => false,
                                            },
                                            _ => false,
                                        };
                                    if keep {
                                        mem.push(*m);
                                    }
                                }
                            } else if let Some(alias) = &alias
                                && pmem.iter().any(|m| alias.is_local(m.loc.base))
                                && region_clean(cfg, dt, b, &mut |q| clobbers_local_at(f, alias, &mut clobbers_local_flags, q), &mut clean_local, 0)
                            {
                                // Only calls and stores elsewhere in between:
                                // non-escaping slots keep their contents.
                                mem.extend(pmem.iter().filter(|m| m.readonly || alias.is_local(m.loc.base)));
                            } else {
                                mem.extend(pmem.iter().filter(|m| m.readonly));
                            }
                            if let Some(alias) = &alias {
                                changed |= merge_loads(f, cx, alias, cfg, dt, b, p, pmem, &mut mem, &mut clobbers, &mut clean);
                            }
                        }
                    }
                    if npreds[b.index()] >= 2 && let Some(alias) = &alias {
                        if !got_mem {
                            mem = spare.pop().unwrap_or_default();
                            got_mem = true;
                        }
                        if block_has_load[b.index()] || cfg.preds(b).len() == 2 {
                            changed |= header_loads(f, cx, alias, cfg, dt, b, &mut mem);
                        }
                        if block_has_load[b.index()] {
                            changed |= join_loads(f, cx, alias, cfg, dt, &npreds, b, &mut mem, &mut joins);
                        }
                    }
                }
            }
            if !got_mem && track_mem {
                mem = spare.pop().unwrap_or_default();
            }
            let prev_bloom = alias_bloom;
            let c = process_block(
                f,
                cx,
                b,
                &mut st,
                if track_mem { alias.as_deref() } else { None },
                &mut mem,
                &mut out,
                &mut alias_bloom,
                &mut has_const_alias,
                is_leaf,
            );
            changed |= c;
            if is_leaf {
                alias_bloom = prev_bloom;
                if mem.capacity() != 0 {
                    mem.clear();
                    spare.push(mem);
                }
            } else {
                stack.push(Frame { block: b, child: 0, mem_out: mem, prev_bloom });
            }
        }
        let Some(top) = stack.last_mut() else { break };
        let b = top.block;
        if top.child < dt.children[b.index()].len() {
            let c = dt.children[b.index()][top.child];
            top.child += 1;
            pending = Some((c, Some(stack.len() - 1)));
            continue;
        }
        if let Some(fr) = stack.pop() {
            alias_bloom = fr.prev_bloom;
            let mut done = fr.mem_out;
            if done.capacity() != 0 {
                done.clear();
                spare.push(done);
            }
        }
    }
    // Fact lists still on the stack go back to the spares too.
    spare.extend(stack.into_iter().map(|fr| fr.mem_out).filter(|v| v.capacity() != 0));
    Tables::give_back(Tables {
        pure: st.pure,
        pure_large: st.pure_large,
        facts: st.facts,
        rel: st.rel,
        const_rel: st.const_rel,
        upper: st.upper,
        spare,
        out,
        npreds,
        clobbers: clobbers.flags,
        clobbers_local: clobbers_local_flags,
        clean,
        clean_local,
        slot_writes,
        joins_inst_block: joins.inst_block,
        block_has_load,
        subtree_has_load,
    });
    // Every use was visited after its definition (dominator pre-order) and
    // resolved, so no aliased operands remain.
    changed
}

/// The tables of [`cse`], kept on each thread from one function to the next.
#[derive(Default)]
struct Tables {
    pure: FxHashMap<(u64, u64), (Inst, Block)>,
    pure_large: FxHashMap<InstData, (Inst, Block)>,
    facts: FxHashMap<Value, (bool, Block)>,
    rel: FxHashMap<(Value, Value), RelationFacts>,
    const_rel: FxHashMap<Value, ConstantFacts>,
    upper: FxHashMap<Value, UpperBounds>,
    spare: Vec<Vec<MemFact>>,
    out: Vec<Inst>,
    npreds: Vec<u32>,
    clobbers: Vec<u8>,
    clobbers_local: Vec<u8>,
    clean: Vec<u8>,
    clean_local: Vec<u8>,
    slot_writes: Vec<Option<SlotWrites>>,
    joins_inst_block: Vec<Block>,
    block_has_load: Vec<bool>,
    subtree_has_load: Vec<bool>,
}

thread_local! {
    static TABLES: std::cell::RefCell<Tables> = std::cell::RefCell::new(Tables::default());
}

impl Tables {
    /// Empties the tables and keeps them for the next function, unless one
    /// grew so large that clearing it would cost more than a new one.
    fn give_back(mut t: Tables) {
        fn reset<K, V>(m: &mut FxHashMap<K, V>, max: usize) {
            if m.capacity() > max {
                *m = FxHashMap::default();
            } else {
                m.clear();
            }
        }
        reset(&mut t.pure, 512);
        reset(&mut t.pure_large, 512);
        reset(&mut t.facts, 1024);
        reset(&mut t.rel, 1024);
        reset(&mut t.const_rel, 1024);
        reset(&mut t.upper, 1024);
        t.spare.retain(|v| v.capacity() <= 1024);
        t.spare.truncate(64);
        if t.spare.capacity() > 128 {
            t.spare.shrink_to(64);
        }
        for v in &mut t.spare {
            v.clear();
        }
        if t.out.capacity() > 1 << 16 {
            t.out = Vec::new();
        }
        t.slot_writes.clear();
        if t.slot_writes.capacity() > 1024 {
            t.slot_writes = Vec::new();
        }
        if [t.npreds.capacity(), t.clobbers.capacity(), t.clobbers_local.capacity(), t.clean.capacity(),
            t.clean_local.capacity(), t.joins_inst_block.capacity(), t.block_has_load.capacity(), t.subtree_has_load.capacity()].into_iter().all(|cap| cap <= 1 << 16)
        {
            let _ = TABLES.try_with(|c| *c.borrow_mut() = t);
        }
    }
}

/// What a predecessor of a merge does to memory, taken alone: the facts
/// its own instructions establish (as [`process_block`] would from no
/// fact), and what may undo a fact that held on entry.
struct PredMem {
    block: Block,
    /// Every fact of the merge's dominator holds at the end.
    clean: bool,
    /// The only way in is from the merge's dominator.
    below_dom: bool,
    /// An instruction that may write anything (or too many to look at).
    opaque: bool,
    facts: SmallVec<[MemFact; 8]>,
    writes: SmallVec<[Loc; 8]>,
    calls: SmallVec<[Inst; 2]>,
}

impl PredMem {
    fn scan(f: &Function, cx: &PassCtx, alias: &AliasInfo, block: Block, below_dom: bool) -> PredMem {
        let mut pm = PredMem { block, clean: false, below_dom, opaque: false, facts: SmallVec::new(), writes: SmallVec::new(), calls: SmallVec::new() };
        let insts = f.block_insts(block);
        if insts.len() > 64 {
            pm.opaque = true;
            return pm;
        }
        for &i in insts {
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => {
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: ty.bytes() as u64 };
                    if base != Base::Unknown && !flags.contains(MemFlags::VOLATILE) && !pm.facts.iter().any(|m| m.loc == l) && pm.facts.len() < 8 {
                        pm.facts.push(MemFact { loc: l, val: f.first_result(i), readonly: false });
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: f.value_type(value).bytes() as u64 };
                    pm.facts.retain(|m| !may_alias(alias, &m.loc, &l));
                    if pm.writes.len() == 8 {
                        pm.opaque = true;
                    } else {
                        pm.writes.push(l);
                    }
                    if !flags.contains(MemFlags::VOLATILE) && base != Base::Unknown && pm.facts.len() < 8 {
                        pm.facts.push(MemFact { loc: l, val: f.resolve(value), readonly: false });
                    }
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    let size = iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64);
                    let (base, off) = decompose(f, dst, 0);
                    let l = Loc { base, off, size };
                    pm.facts.retain(|m| !may_alias(alias, &m.loc, &l));
                    if pm.writes.len() == 8 {
                        pm.opaque = true;
                    } else {
                        pm.writes.push(l);
                    }
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } if cx.attrs.is_some() && pm.calls.len() < 2 => {
                    pm.facts.retain(|m| !alias.call_may_write(f, cx, i, &m.loc));
                    pm.calls.push(i);
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {}
                ref d if d.is_pure() => {}
                _ => {
                    pm.facts.clear();
                    pm.opaque = true;
                }
            }
        }
        pm
    }

    /// The value of `m.loc` at the end of the block, given that `m` holds
    /// at the end of the merge's dominator.
    fn value(&self, f: &Function, cx: &PassCtx, alias: &AliasInfo, m: &MemFact) -> Option<Value> {
        if self.clean {
            return Some(m.val);
        }
        let kept = self.below_dom
            && !self.opaque
            && !self.writes.iter().any(|w| may_alias(alias, w, &m.loc))
            && !self.calls.iter().any(|&c| alias.call_may_write(f, cx, c, &m.loc));
        if kept {
            return Some(m.val);
        }
        let fa = self.facts.iter().find(|fa| fa.loc == m.loc)?;
        (f.value_type(fa.val) == f.value_type(m.val)).then_some(fa.val)
    }
}

/// Memory facts at a merge. `b` has several predecessors and something
/// between its immediate dominator `d` and `b` may write memory, so the
/// facts `pmem` of the end of `d` do not all hold in `b`. Each of them is
/// looked at on its own: the location has a known value at the end of a
/// predecessor if the fact still holds there (nothing on the way from `d`
/// writes memory, or the predecessor is a block below `d` that does not
/// write this location), or if the predecessor itself loads or stores it
/// last. Then:
/// * the same value everywhere: the fact holds in `b`;
/// * a block param of `b` that is fed exactly those values: the param is
///   the location's value (`len` kept in a variable around a cold
///   `reserve`, or around a loop);
/// * otherwise, if `b` starts by loading the location, a new block param
///   gets the values, and a predecessor without one that only jumps to `b`
///   reloads the location at its end (partial redundancy elimination). The
///   typical one is the cold call of a conditional `reserve`: the `len` of
///   a `Vec` then stays in a register from one `push` to the next instead
///   of going through memory each time.
#[allow(clippy::too_many_arguments)]
fn merge_loads(
    f: &mut Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &whizzler_ir::analysis::Cfg,
    dt: &DomTree,
    b: Block,
    d: Block,
    pmem: &[MemFact],
    mem: &mut Vec<MemFact>,
    clobbers: &mut Clobbers,
    clean: &mut [u8],
) -> bool {
    const MAX_NEW: usize = 4;
    let preds = cfg.preds(b);
    if preds.len() < 2 || preds.len() > 6 || !pmem.iter().any(|m| !m.readonly) {
        return false;
    }
    let mut pms: SmallVec<[PredMem; 4]> = SmallVec::new();
    for &p in preds {
        if pms.iter().any(|x| x.block == p) {
            continue;
        }
        if !dt.is_reachable(p) || f.terminator(p).is_none() {
            return false;
        }
        let mut q = p;
        let mut ok = true;
        let mut steps = 0;
        while q != d {
            steps += 1;
            if steps > 64 || clobbers.get(f, cx, q) || !region_clean(cfg, dt, q, &mut |x| clobbers.get(f, cx, x), clean, 0) {
                ok = false;
                break;
            }
            match dt.idom(q) {
                Some(i) => q = i,
                None => return false,
            }
        }
        if ok {
            pms.push(PredMem { block: p, clean: true, below_dom: false, opaque: false, facts: SmallVec::new(), writes: SmallVec::new(), calls: SmallVec::new() });
        } else {
            pms.push(PredMem::scan(f, cx, alias, p, cfg.preds(p) == [d]));
        }
    }
    // Edges into `b`: (index in `pms`, terminator, edge).
    let mut edges: SmallVec<[(usize, Inst, usize); 6]> = SmallVec::new();
    // New params need edges that can take an argument, and no back edge
    // (the value would be carried around the loop for a load per turn).
    let mut can_add = true;
    for (k, pm) in pms.iter().enumerate() {
        let t = f.terminator(pm.block).unwrap();
        can_add &= matches!(*f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. });
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b {
                edges.push((k, t, e));
            }
        }
    }
    // What the start of `b` loads before anything that may write it or may
    // not return (found when first asked).
    let mut wanted: Option<SmallVec<[(Loc, MemFlags); 4]>> = None;
    let find_wanted = |f: &Function| {
        let mut w: SmallVec<[(Loc, MemFlags); 4]> = SmallVec::new();
        let mut stores: SmallVec<[Loc; 4]> = SmallVec::new();
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => {
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: ty.bytes() as u64 };
                    if !flags.contains(MemFlags::VOLATILE)
                        && matches!(base, Base::Val(_) | Base::Slot(_))
                        && i32::try_from(off).is_ok()
                        && !stores.iter().any(|s| may_alias(alias, s, &l))
                        && !w.iter().any(|x| x.0 == l)
                    {
                        if w.len() == 4 {
                            break;
                        }
                        w.push((l, flags));
                    }
                }
                InstData::Store { value, addr, offset, .. } => {
                    if stores.len() == 4 {
                        break;
                    }
                    stores.push(loc(f, addr, offset as i64, f.value_type(value).bytes() as u64));
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    if stores.len() == 4 {
                        break;
                    }
                    stores.push(loc(f, dst, 0, iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64)));
                }
                ref d if d.is_pure() => {}
                _ => break,
            }
        }
        w
    };
    let mut changed = false;
    let mut added = 0;
    let mut vals: SmallVec<[Option<Value>; 4]> = SmallVec::new();
    for m in pmem {
        if m.readonly || mem.iter().any(|k| k.loc == m.loc) {
            continue;
        }
        vals.clear();
        vals.extend(pms.iter().map(|pm| pm.value(f, cx, alias, m).map(|v| f.resolve(v))));
        let known = vals.iter().filter(|v| v.is_some()).count();
        if known == 0 {
            continue;
        }
        if known == vals.len() {
            let v0 = vals[0].unwrap();
            if vals.iter().all(|v| *v == Some(v0)) {
                push_fact(mem, MemFact { loc: m.loc, val: v0, readonly: false });
                continue;
            }
            let ty = f.value_type(m.val);
            let param = f.block_params(b).iter().enumerate().find_map(|(k, &pv)| {
                (f.value_type(pv) == ty
                    && edges.iter().all(|&(pi, t, e)| f.list(edge(f, t, e).args).get(k).is_some_and(|&a| Some(f.resolve(a)) == vals[pi])))
                .then_some(pv)
            });
            if let Some(pv) = param {
                push_fact(mem, MemFact { loc: m.loc, val: pv, readonly: false });
                continue;
            }
        }
        if !can_add || added == MAX_NEW {
            continue;
        }
        // A predecessor without a value gets a reload.
        if pms.iter().zip(&vals).any(|(pm, v)| v.is_none() && (dt.dominates(b, pm.block) || !matches!(f.inst(f.terminator(pm.block).unwrap()), InstData::Jump { .. }))) {
            continue;
        }
        let w = wanted.get_or_insert_with(|| find_wanted(f));
        let Some(&(_, flags)) = w.iter().find(|x| x.0 == m.loc) else { continue };
        let ty = f.value_type(m.val);
        if ty.bytes() as u64 != m.loc.size {
            continue;
        }
        let pv = f.append_block_param(b, ty);
        for (k, pm) in pms.iter().enumerate() {
            if vals[k].is_some() {
                continue;
            }
            let p = pm.block;
            let addr = match m.loc.base {
                Base::Val(v) => v,
                Base::Slot(slot) => {
                    let ptr_ty = f.pointer_type();
                    let (i, v) = make_single_result_inst(f, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
                    let insts = &mut f.blocks[p.index()].insts;
                    insts.insert(insts.len() - 1, i);
                    v
                }
                _ => unreachable!(),
            };
            let (li, lv) = make_single_result_inst(f, InstData::Load { ty, flags, addr, offset: m.loc.off as i32 }, ty);
            let insts = &mut f.blocks[p.index()].insts;
            insts.insert(insts.len() - 1, li);
            vals[k] = Some(lv);
        }
        for &(pi, t, e) in &edges {
            append_edge_args(f, t, e, &[vals[pi].unwrap()]);
        }
        push_fact(mem, MemFact { loc: m.loc, val: pv, readonly: false });
        added += 1;
        changed = true;
    }
    changed
}

/// Look through the latch's final store for a local counter increment. The
/// store initializes the next iteration even if a slow path calls out.
fn latch_counter(f: &Function, latch: Block) -> Option<(Loc, MemFlags, Type)> {
    let store = f.block_insts(latch).iter().rev().find(|&&i| !f.inst(i).is_terminator() && !f.inst(i).is_pure())?;
    let InstData::Store { flags, value, addr, offset } = *f.inst(*store) else { return None };
    let ty = f.value_type(value);
    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
    if flags.contains(MemFlags::VOLATILE) || !matches!(l.base, Base::Slot(_)) { return None }
    let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(value)? else { return None };
    let old = if f.iconst_value(y) == Some(1) { x } else if f.iconst_value(x) == Some(1) { y } else { return None };
    let &InstData::Load { ty: t, addr, offset, flags } = f.value_inst_data(old)? else { return None };
    (t == ty && !flags.contains(MemFlags::VOLATILE) && loc(f, addr, offset as i64, ty.bytes() as u64) == l).then_some((l, flags, ty))
}

/// Loads at the start of a loop header `b` of a location that every latch
/// leaves with a value it knows (it stores or loads it last), while nothing
/// is known of it on the way in: `while r.index < len { .. r.index += 1 }`
/// with `r` behind a pointer. A new block param carries the value around
/// the loop, and the predecessors outside the loop, which only jump to
/// `b`, load the location at their end: one load on entry instead of one
/// per turn right behind the store (and a header that is only a compare,
/// which rotation then copies).
fn header_loads(f: &mut Function, cx: &PassCtx, alias: &AliasInfo, cfg: &whizzler_ir::analysis::Cfg, dt: &DomTree, b: Block, mem: &mut Vec<MemFact>) -> bool {
    let preds = cfg.preds(b);
    if preds.len() < 2 || preds.len() > 4 || preds.iter().any(|&p| !dt.is_reachable(p)) || !preds.iter().any(|&p| dt.dominates(b, p)) {
        return false;
    }
    // What the start of `b` loads before anything that may write memory
    // or may not return, through an address made outside of `b`.
    let mut wanted: SmallVec<[(Loc, MemFlags, Type); 2]> = SmallVec::new();
    for &i in f.block_insts(b) {
        match *f.inst(i) {
            InstData::Load { ty, flags, addr, offset } => {
                let (base, off) = decompose(f, addr, offset as i64);
                let Base::Val(v) = base else { continue };
                let outside = match f.value_def(v) {
                    ValueDef::Param(pb, _) => pb != b,
                    ValueDef::Result(di, _) => !f.block_insts(b).contains(&di),
                    _ => false,
                };
                let l = Loc { base, off, size: ty.bytes() as u64 };
                if !outside
                    || flags.contains(MemFlags::VOLATILE)
                    || i32::try_from(off).is_err()
                    || mem.iter().any(|k| k.loc == l)
                    || wanted.iter().any(|w| w.0 == l)
                {
                    continue;
                }
                if wanted.len() == 2 {
                    break;
                }
                wanted.push((l, flags, ty));
            }
            ref d if d.is_pure() => {}
            _ => break,
        }
    }
    // A guarded push loads its length in the loop body and stores len + 1
    // in the latch. When both incoming edges initialize that field, carry
    // the two values to the header without speculating a load on entry.
    let counter = if let [p, q] = *preds
        && let Some(latch) = [p, q].into_iter().find(|&x| dt.dominates(b, x))
        && [p, q].iter().all(|&x| f.terminator(x).is_some_and(|t| matches!(f.inst(t), InstData::Jump { .. })))
    {
        latch_counter(f, latch)
    } else { None };
    if let Some((l, flags, ty)) = counter
        && !mem.iter().any(|m| m.loc == l)
    {
        wanted.push((l, flags, ty));
    }
    if wanted.is_empty() {
        return false;
    }
    // (facts at the end of the predecessor, it is a latch, it only jumps).
    let mut pms: SmallVec<[(PredMem, bool, bool); 4]> = SmallVec::new();
    let mut edges: SmallVec<[(usize, Inst, usize); 6]> = SmallVec::new();
    for &p in preds {
        if pms.iter().any(|x| x.0.block == p) {
            continue;
        }
        let Some(t) = f.terminator(p) else { return false };
        if !matches!(*f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
            return false;
        }
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b {
                edges.push((pms.len(), t, e));
            }
        }
        pms.push((PredMem::scan(f, cx, alias, p, false), dt.dominates(b, p), matches!(*f.inst(t), InstData::Jump { .. })));
    }
    let mut changed = false;
    let mut vals: SmallVec<[Option<Value>; 4]> = SmallVec::new();
    for &(l, flags, ty) in &wanted {
        vals.clear();
        vals.extend(pms.iter().map(|(pm, ..)| pm.facts.iter().find(|fa| fa.loc == l && f.value_type(fa.val) == ty).map(|fa| f.resolve(fa.val))));
        // Every latch knows the value; the way in knows it too, or can
        // load it for `b` alone.
        if pms.iter().zip(&vals).any(|(&(_, latch, jumps), v)| v.is_none() && (latch || !jumps)) {
            continue;
        }
        if matches!(l.base, Base::Slot(_)) && vals.iter().any(Option::is_none) { continue }
        // Reuse an already carried field on later CSE rounds.
        if matches!(l.base, Base::Slot(_)) && let Some((_, &v)) = f.block_params(b).iter().enumerate().find(|(k, v)| f.value_type(**v) == ty
            && edges.iter().all(|&(pi, t, e)| f.list(edge(f, t, e).args).get(*k).is_some_and(|&a| Some(f.resolve(a)) == vals[pi]))) {
            push_fact(mem, MemFact { loc: l, val: v, readonly: false });
            continue;
        }
        let pv = f.append_block_param(b, ty);
        for (k, (pm, ..)) in pms.iter().enumerate() {
            if vals[k].is_some() {
                continue;
            }
            let Base::Val(addr) = l.base else { unreachable!() };
            let (li, lv) = make_single_result_inst(f, InstData::Load { ty, flags, addr, offset: l.off as i32 }, ty);
            let insts = &mut f.blocks[pm.block.index()].insts;
            insts.insert(insts.len() - 1, li);
            vals[k] = Some(lv);
        }
        for &(pi, t, e) in &edges {
            append_edge_args(f, t, e, &[vals[pi].unwrap()]);
        }
        push_fact(mem, MemFact { loc: l, val: pv, readonly: false });
        changed = true;
    }
    changed
}

/// What the [`join_loads`] of one function share.
struct JoinCx {
    /// Instructions the searches may still look at.
    budget: usize,
    /// Block of every instruction, computed when first asked.
    inst_block: Vec<Block>,
}

impl JoinCx {
    /// The block `v` is defined in (unknown for what the pass made since).
    fn def_block(&mut self, f: &Function, v: Value) -> Option<Block> {
        match f.value_def(v) {
            ValueDef::Param(b, _) => Some(b),
            ValueDef::Result(i, _) => {
                if self.inst_block.is_empty() {
                    self.inst_block = inst_blocks(f);
                }
                self.inst_block.get(i.index()).copied().filter(|b| b.is_valid())
            }
            ValueDef::Alias(_) => None,
        }
    }
}

/// What a location holds where a [`Reaching`] search arrives.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Reach {
    Val(Value),
    /// Whatever the join the search started from holds.
    Start,
    /// Whatever a join the search is inside of holds: a cycle that does
    /// not write the location.
    Cycle,
}

/// `Reach`, given that the joins from this one on (an index into
/// [`Reaching::joins`]) hold what they were found to hold. `CLOSED`: no
/// assumption.
type Reached = (Reach, usize);
const CLOSED: usize = usize::MAX;

const MAX_REACH_BLOCKS: usize = 24;
const MAX_REACH_DEPTH: u32 = 12;

/// A search, backwards from the edges into `start`, for the last store or
/// load of exactly one location on every path.
struct Reaching<'a> {
    f: &'a Function,
    cx: &'a PassCtx<'a>,
    alias: &'a AliasInfo,
    cfg: &'a whizzler_ir::analysis::Cfg,
    dt: &'a DomTree,
    npreds: &'a [u32],
    start: Block,
    want: Loc,
    ty: Type,
    /// Joins gone through (`None`: being looked at).
    joins: SmallVec<[(Block, Loc, Option<Reached>); 8]>,
    blocks: usize,
    shared: &'a mut JoinCx,
}

impl Reaching<'_> {
    /// The content of `l` when edge `e` of `t`, the terminator of `p`, is
    /// taken. `None`: not known on some path (the whole search fails).
    fn edge_value(&mut self, p: Block, t: Inst, e: usize, l: Loc, depth: u32) -> Option<Reached> {
        // What a call that unwinds did to memory is not known, and what
        // follows it has not run.
        if !self.dt.is_reachable(p) || (e != 0 && matches!(self.f.inst(t), InstData::Invoke { .. })) {
            return None;
        }
        // An address that is a parameter of the target is the argument.
        let mut l = l;
        let bc = edge(self.f, t, e);
        if let Base::Val(v) = l.base
            && let ValueDef::Param(b, k) = self.f.value_def(v)
            && b == bc.block
        {
            l = loc(self.f, *self.f.list(bc.args).get(k as usize)?, l.off, l.size);
            if l.base == Base::Unknown {
                return None;
            }
        }
        self.block_end(p, l, depth)
    }

    fn block_end(&mut self, b: Block, l: Loc, depth: u32) -> Option<Reached> {
        self.blocks += 1;
        if self.blocks > MAX_REACH_BLOCKS || depth > MAX_REACH_DEPTH {
            return None;
        }
        let f = self.f;
        let base_inst = match l.base {
            Base::Val(v) => f.value_inst(v),
            _ => None,
        };
        for &i in f.block_insts(b).iter().rev() {
            self.shared.budget = self.shared.budget.checked_sub(1)?;
            // Above its definition, the address is the one of an earlier
            // round of a loop.
            if Some(i) == base_inst {
                return None;
            }
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => {
                    if ty == self.ty && !flags.contains(MemFlags::VOLATILE) && loc(f, addr, i64::from(offset), l.size) == l {
                        return Some((Reach::Val(f.resolve(f.first_result(i))), CLOSED));
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let w = loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()));
                    if w == l && f.value_type(value) == self.ty && !flags.contains(MemFlags::VOLATILE) {
                        return Some((Reach::Val(f.resolve(value)), CLOSED));
                    }
                    if may_alias(self.alias, &w, &l) {
                        return None;
                    }
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    let w = loc(f, dst, 0, iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64));
                    if may_alias(self.alias, &w, &l) {
                        return None;
                    }
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    let written = if self.cx.attrs.is_some() {
                        self.alias.call_may_write(f, self.cx, i, &l)
                    } else {
                        self.alias.call_may_touch(&l)
                    };
                    if written {
                        return None;
                    }
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {}
                ref d if d.is_pure() => {}
                _ => return None,
            }
        }
        let r = self.block_start(b, l, depth)?;
        // Above its definition, so is a value.
        match r.0 {
            Reach::Val(v) if f.value_inst(v).is_some_and(|i| f.block_insts(b).contains(&i)) => None,
            _ => Some(r),
        }
    }

    fn block_start(&mut self, b: Block, l: Loc, depth: u32) -> Option<Reached> {
        if b == self.start {
            return (l == self.want).then_some((Reach::Start, CLOSED));
        }
        let f = self.f;
        let preds = self.cfg.preds(b);
        let ne = self.npreds[b.index()];
        if ne == 0 || ne > 8 || preds.is_empty() || preds.len() > 6 || Some(b) == f.entry_block() {
            return None;
        }
        // Common linear predecessor chain: single incoming edge, no join
        // tracking or edge-list allocation needed.
        if ne == 1 {
            let p = preds[0];
            let t = f.terminator(p)?;
            let e = match *f.inst(t) {
                InstData::Jump { dest } if dest.block == b => 0,
                InstData::Brif { then_dest, else_dest, .. } => {
                    if then_dest.block == b {
                        0
                    } else if else_dest.block == b {
                        1
                    } else {
                        return None;
                    }
                }
                InstData::Invoke { normal, unwind, .. } => {
                    if normal.block == b {
                        0
                    } else if unwind.block == b {
                        1
                    } else {
                        return None;
                    }
                }
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    if let Some(idx) = sw.cases.iter().position(|&(_, bc)| bc.block == b) {
                        idx
                    } else if sw.default.block == b {
                        sw.cases.len()
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            let r = self.edge_value(p, t, e, l, depth + 1)?;
            if matches!(r.0, Reach::Val(v) if matches!(f.value_def(v), ValueDef::Param(pb, _) if pb == b)) {
                return None;
            }
            return Some(r);
        }
        if let Some(j) = self.joins.iter().position(|j| j.0 == b) {
            // (With another address: one is enough.)
            return (self.joins[j].1 == l).then(|| self.joins[j].2.unwrap_or((Reach::Cycle, j)));
        }
        let edges = incoming_edges(f, preds, b)?;
        let j = self.joins.len();
        if edges.len() > 1 {
            self.joins.push((b, l, None));
        }
        let mut vals: SmallVec<[Reached; 6]> = SmallVec::new();
        for &(p, t, e) in &edges {
            vals.push(self.edge_value(p, t, e, l, depth + 1)?);
        }
        let open = vals.iter().map(|r| r.1).min()?;
        let mut known = vals.iter().map(|r| r.0).filter(|&r| r != Reach::Cycle);
        let r = match known.next() {
            None => Reach::Cycle,
            Some(first) if known.all(|r| r == first) => {
                // A parameter of `b` before `b`: of an earlier round.
                if matches!(first, Reach::Val(v) if matches!(f.value_def(v), ValueDef::Param(pb, _) if pb == b)) {
                    return None;
                }
                first
            }
            // A parameter that is fed those very values, when none of them
            // was found assuming what a join around holds.
            Some(_) if open == CLOSED => Reach::Val(f.block_params(b).iter().enumerate().find_map(|(k, &pv)| {
                (f.value_type(pv) == self.ty
                    && edges.iter().zip(&vals).all(|(&(_, t, e), r)| {
                        f.list(edge(f, t, e).args).get(k).is_some_and(|&a| r.0 == Reach::Val(f.resolve(a)))
                    }))
                .then_some(pv)
            })?),
            Some(_) => return None,
        };
        // What was assumed of this join is what was found.
        let r = (r, if open >= j { CLOSED } else { open });
        if edges.len() > 1 {
            if r == (Reach::Cycle, CLOSED) {
                return None;
            }
            self.joins[j].2 = Some(r);
        }
        Some(r)
    }
}

type JoinEdges = SmallVec<[(Block, Inst, usize); 6]>;

/// The edges into `b` from its predecessors, if there are at most 8.
fn incoming_edges(f: &Function, preds: &[Block], b: Block) -> Option<JoinEdges> {
    let mut edges = JoinEdges::new();
    for (n, &p) in preds.iter().enumerate() {
        if preds[..n].contains(&p) {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b {
                if edges.len() == 8 {
                    return None;
                }
                edges.push((p, t, e));
            }
        }
    }
    Some(edges)
}

/// Follow forwarded parameters through nested joins. The shared budget
/// limits both fan-out and cycles. Any unknown input gives the full range.
fn merged_param_umax(
    f: &Function, cfg: &whizzler_ir::analysis::Cfg, edges: &JoinEdges,
    k: usize, ty: Type, budget: &mut usize,
) -> u128 {
    let full = mask(ty, u128::MAX);
    if edges.is_empty() { return full; }
    let mut hi = 0;
    for &(_, t, e) in edges {
        let Some(&raw) = f.list(edge(f, t, e).args).get(k) else { return full };
        let arg = f.resolve(raw);
        if f.value_type(arg) != ty { return full; }
        let mut bound = crate::instcombine::umax_upto(f, arg, 0, 2);
        if bound == full {
            let ValueDef::Param(block, index) = f.value_def(arg) else { return full };
            if *budget == 0 || Some(block) == f.entry_block() { return full; }
            *budget -= 1;
            let Some(inputs) = incoming_edges(f, cfg.preds(block), block) else { return full };
            bound = merged_param_umax(f, cfg, &inputs, index as usize, ty, budget);
            if bound == full { return full; }
        }
        hi = hi.max(bound);
    }
    hi
}

/// Loads at the start of a join whose location every way in has stored or
/// loaded, while nothing of it was known at the immediate dominator:
///
/// ```text
/// brif c, A, B
/// A: store x, v+16; jump J     B: store y, v+16; jump J
/// J: n = load v+16          => J(n)
/// ```
/// [`merge_loads`] starts from the facts of the dominator; this starts from
/// the load, and goes back along every path to a definition: past writes
/// that cannot reach the location, through inner joins and around loops
/// that leave it alone. An address that is a parameter of the join is the
/// argument of each edge. The load goes away only when every path has a
/// value: none gets a load (or a trap) it did not have.
#[allow(clippy::too_many_arguments)]
fn join_loads(
    f: &mut Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &whizzler_ir::analysis::Cfg,
    dt: &DomTree,
    npreds: &[u32],
    b: Block,
    mem: &mut Vec<MemFact>,
    shared: &mut JoinCx,
) -> bool {
    /// New parameters (and so live ranges) of one join.
    const MAX_NEW: usize = 3;
    const MAX_WANTED: usize = 4;
    const MAX_PREFIX: usize = 48;
    let ne = npreds[b.index()];
    if !(2..=8).contains(&ne) || shared.budget == 0 || Some(b) == f.entry_block() {
        return false;
    }
    let preds = cfg.preds(b);
    if preds.len() > 6 {
        return false;
    }
    // What `b` loads before anything that may write it: a fact at the
    // start of `b` reaches those loads.
    let mut wanted: SmallVec<[(Loc, Type); MAX_WANTED]> = SmallVec::new();
    let mut stores: SmallVec<[Loc; 4]> = SmallVec::new();
    let block_insts = f.block_insts(b);
    for (idx, &i) in block_insts.iter().take(MAX_PREFIX).enumerate() {
        match *f.inst(i) {
            InstData::Load { ty, flags, addr, offset } => {
                if flags.contains(MemFlags::VOLATILE) || flags.contains(MemFlags::READONLY) {
                    continue;
                }
                let l = loc(f, addr, i64::from(offset), u64::from(ty.bytes()));
                // The address exists on entry (any definition inside `b` must precede `i`).
                let on_entry = match l.base {
                    Base::Val(v) => !f.value_inst(v).is_some_and(|d| block_insts[..idx].contains(&d)),
                    Base::Slot(_) => true,
                    _ => false,
                };
                if on_entry
                    && !stores.iter().any(|s| may_alias(alias, s, &l))
                    && !mem.iter().any(|m| m.loc == l)
                    && !wanted.iter().any(|w| w.0 == l)
                {
                    wanted.push((l, ty));
                    if wanted.len() == MAX_WANTED {
                        break;
                    }
                }
            }
            InstData::Store { value, addr, offset, .. } if stores.len() < 4 => {
                stores.push(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes())));
            }
            ref d if d.is_pure() => {}
            _ => break,
        }
    }
    if wanted.is_empty() {
        return false;
    }
    let Some(edges) = incoming_edges(f, preds, b) else { return false };
    if edges.len() < 2 {
        return false;
    }
    let can_add = edges.iter().all(|&(_, t, _)| matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }));
    let mut added = 0;
    for (l, ty) in wanted {
        let mut search = Reaching { f, cx, alias, cfg, dt, npreds, start: b, want: l, ty, joins: SmallVec::new(), blocks: 0, shared };
        let mut vals: SmallVec<[Reach; 6]> = SmallVec::with_capacity(edges.len());
        let mut all_ok = true;
        for &(p, t, e) in &edges {
            if let Some(r) = search.edge_value(p, t, e, l, 0) {
                vals.push(r.0);
            } else {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            continue;
        }
        let value = |r: &Reach| if let Reach::Val(v) = *r { Some(v) } else { None };
        if vals.contains(&Reach::Cycle) {
            continue;
        }
        let Some(v0) = vals.iter().find_map(value) else { continue };
        if vals.iter().all(|r| value(r).is_none_or(|v| v == v0)) {
            // One value on every way in, from outside of `b`.
            if shared.def_block(f, v0).is_some_and(|d| d != b && dt.dominates(d, b)) {
                push_fact(mem, MemFact { loc: l, val: v0, readonly: false });
            }
            continue;
        }
        // A parameter that carries those values.
        let param = f.block_params(b).iter().enumerate().find_map(|(k, &pv)| {
            (f.value_type(pv) == ty
                && edges.iter().zip(&vals).all(|(&(_, t, e), r)| {
                    f.list(edge(f, t, e).args).get(k).is_some_and(|&a| f.resolve(a) == value(r).unwrap_or(pv))
                }))
            .then_some(pv)
        });
        if let Some(pv) = param {
            push_fact(mem, MemFact { loc: l, val: pv, readonly: false });
            continue;
        }
        let available = edges.iter().zip(&vals).all(|(&(p, ..), r)| {
            value(r).is_none_or(|v| shared.def_block(f, v).is_some_and(|d| dt.dominates(d, p)))
        });
        if !can_add || added == MAX_NEW || !available {
            continue;
        }
        let pv = f.append_block_param(b, ty);
        for (&(_, t, e), r) in edges.iter().zip(&vals) {
            append_edge_args(f, t, e, &[value(r).unwrap_or(pv)]);
        }
        push_fact(mem, MemFact { loc: l, val: pv, readonly: false });
        added += 1;
    }
    added != 0
}

/// What a block may write of the stack slots.
#[derive(Default)]
struct SlotWrites {
    /// A write through an address that could not be analyzed.
    unknown: bool,
    slots: SmallVec<[StackSlot; 4]>,
}

fn slot_writes_of(f: &Function, cx: &PassCtx, alias: &AliasInfo, b: Block) -> SlotWrites {
    let mut w = SlotWrites::default();
    let derived = |w: &mut SlotWrites, v: Value| {
        let s = alias.private_slot_of(f, v);
        w.unknown |= s.is_err();
        s.ok().flatten()
    };
    for &i in f.block_insts(b) {
        match *f.inst(i) {
            InstData::Store { addr, .. }
            | InstData::MemOp { args: [addr, ..], .. }
            | InstData::AtomicStore { addr, .. }
            | InstData::AtomicRmw { addr, .. }
            | InstData::AtomicCas { addr, .. } => match decompose(f, addr, 0).0 {
                Base::Slot(s) => w.slots.push(s),
                Base::Unknown => w.unknown = true,
                Base::Val(v) => {
                    let s = derived(&mut w, v);
                    w.slots.extend(s);
                }
                _ => {}
            },
            InstData::Call { callee, args } => {
                let sum = crate::fnattr::summary_of(cx, callee);
                for (j, &a) in f.list(args).iter().enumerate() {
                    if let Some(s) = derived(&mut w, a)
                        && !sum.is_some_and(|x| x.arg_readonly(j))
                    {
                        w.slots.push(s);
                    }
                }
            }
            InstData::CallIndirect { .. } => f.for_each_arg(i, |a| {
                let s = derived(&mut w, a);
                w.slots.extend(s);
            }),
            _ => {}
        }
    }
    w
}

fn clobbers_local_at(f: &Function, alias: &AliasInfo, flags: &mut [u8], q: Block) -> bool {
    match flags[q.index()] {
        CLOBBERS_NO => false,
        CLOBBERS_YES => true,
        _ => {
            let w = f.blocks[q.index()].insts.iter().any(|&i| match *f.inst(i) {
                InstData::Store { addr, .. } | InstData::MemOp { args: [addr, ..], .. } => {
                    let (base, _) = decompose(f, addr, 0);
                    base == Base::Unknown || alias.is_local(base)
                }
                InstData::AtomicStore { .. } | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } => true,
                _ => false,
            });
            flags[q.index()] = if w { CLOBBERS_YES } else { CLOBBERS_NO };
            w
        }
    }
}

/// True if no block on a path from the immediate dominator of `b`
/// (exclusive) to `b` may write slot `s`, a slot that only this function's
/// accesses and the calls it is passed to can reach. Small regions only.
fn slot_region_clean(
    f: &Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &whizzler_ir::analysis::Cfg,
    dt: &DomTree,
    b: Block,
    s: StackSlot,
    writes: &mut [Option<SlotWrites>],
) -> bool {
    let Some(d) = dt.idom(b) else { return false };
    let mut seen: SmallVec<[Block; 24]> = SmallVec::new();
    let mut stack: SmallVec<[Block; 8]> = cfg.preds(b).iter().copied().collect();
    while let Some(q) = stack.pop() {
        if q == d || !dt.is_reachable(q) || seen.contains(&q) {
            continue;
        }
        if seen.len() == 24 {
            return false;
        }
        seen.push(q);
        let w = writes[q.index()].get_or_insert_with(|| slot_writes_of(f, cx, alias, q));
        if w.unknown || w.slots.contains(&s) {
            return false;
        }
        stack.extend(cfg.preds(q).iter().copied());
    }
    true
}

const CLOBBERS_UNKNOWN: u8 = 0;
const CLOBBERS_NO: u8 = 1;
const CLOBBERS_YES: u8 = 2;

/// Per block, whether it may write memory (or synchronize), computed when
/// first asked: the pass only adds loads and pure instructions, removes
/// loads and pure instructions, and turns branches into jumps, none of
/// which changes the answer.
struct Clobbers {
    flags: Vec<u8>,
}

impl Clobbers {
    #[inline]
    fn get(&mut self, f: &Function, cx: &PassCtx, b: Block) -> bool {
        match self.flags[b.index()] {
            CLOBBERS_NO => false,
            CLOBBERS_YES => true,
            _ => {
                let w = f.blocks[b.index()].insts.iter().any(|&i| {
                    let d = f.inst(i);
                    crate::fnattr::inst_clobbers(cx, d) || matches!(d, InstData::AtomicLoad { .. })
                });
                self.flags[b.index()] = if w { CLOBBERS_YES } else { CLOBBERS_NO };
                w
            }
        }
    }
}

const CLEAN_UNKNOWN: u8 = 0;
const CLEAN_YES: u8 = 1;
const CLEAN_NO: u8 = 2;
const CLEAN_BUSY: u8 = 3;

/// True if no block on a path from the immediate dominator of `b`
/// (exclusive) to `b` (inclusive of loops through `b`) writes memory.
///
/// Every such path enters `b` from a predecessor `p`, and goes through the
/// dominators of `p` below `idom(b)`: the region is those dominators plus,
/// for each of them, its own region. The answers are kept in `memo`, so a
/// long chain of merges (one inlined call after another, none writing) costs
/// one walk up the dominator tree per merge instead of a search of
/// everything between.
fn region_clean(cfg: &whizzler_ir::analysis::Cfg, dt: &DomTree, b: Block, clobbers: &mut impl FnMut(Block) -> bool, memo: &mut [u8], depth: u32) -> bool {
    match memo[b.index()] {
        CLEAN_YES => return true,
        CLEAN_NO => return false,
        // A cycle that is not a loop through `b` (irreducible): give up.
        CLEAN_BUSY => return false,
        _ => {}
    }
    let Some(d) = dt.idom(b) else { return false };
    if depth > 48 {
        return false;
    }
    memo[b.index()] = CLEAN_BUSY;
    let mut ok = true;
    let mut steps = 0;
    'preds: for &p in cfg.preds(b) {
        if !dt.is_reachable(p) {
            continue;
        }
        let mut q = p;
        while q != d {
            steps += 1;
            // `q == b`: a loop through `b`; its region is the one being checked.
            if steps > 256 || clobbers(q) || (q != b && !region_clean(cfg, dt, q, clobbers, memo, depth + 1)) {
                ok = false;
                break 'preds;
            }
            match dt.idom(q) {
                Some(i) => q = i,
                None => {
                    ok = false;
                    break 'preds;
                }
            }
        }
    }
    memo[b.index()] = if ok { CLEAN_YES } else { CLEAN_NO };
    ok
}

/// Returns whether the block changed; updates `alias_bloom` on any replacement.
#[allow(clippy::too_many_arguments)]
fn process_block(
    f: &mut Function,
    cx: &PassCtx,
    b: Block,
    st: &mut State,
    alias: Option<&AliasInfo>,
    mem: &mut Vec<MemFact>,
    out: &mut Vec<Inst>,
    alias_bloom: &mut u64,
    has_const_alias: &mut bool,
    is_leaf: bool,
) -> bool {
    let mut changed = false;
    let mut insts = std::mem::take(&mut f.blocks[b.index()].insts);
    // Lazily populate `out` only when an instruction is removed or inserted;
    // unchanged blocks avoid pushing every instruction and copying `out` back.
    let mut dirty_out = false;
    macro_rules! ensure_out {
        ($idx:expr) => {
            if !dirty_out {
                dirty_out = true;
                out.clear();
                out.reserve(insts.len());
                out.extend_from_slice(&insts[..$idx]);
            }
        };
    }
    for (idx, &inst) in insts.iter().enumerate() {
        let mut d = *f.inst(inst);
        // Zero-operand packed pure instructions need neither operand resolution,
        // select substitution, constant folding, fact queries, nor normalization.
        let fast_pk = match d {
            InstData::Iconst { ty, imm } => Some((1u64 | ((ty as u64) << 8), imm as u64)),
            InstData::Fconst { ty, bits } => Some((2u64 | ((ty as u64) << 8), bits)),
            InstData::StackAddr { slot, offset } => Some((9u64 | ((slot.0 as u64) << 32), offset as u32 as u64)),
            InstData::SymbolAddr { sym, offset } => {
                let s = match sym {
                    Symbol::Func(id) => (id.0 as u64) << 1,
                    Symbol::Data(id) => (id.0 as u64) << 1 | 1,
                };
                Some((10u64 | (s << 8), offset as u32 as u64))
            }
            _ => None,
        };
        if let Some(pk) = fast_pk {
            let dt = st.dt;
            let insert_pure = !(is_leaf && idx + 2 >= insts.len());
            let hit = if insert_pure {
                match st.pure.entry(pk) {
                    Entry::Occupied(e) if e.get().1 == b || dt.is_none_or(|d| d.dominates(e.get().1, b)) => Some(e.get().0),
                    Entry::Occupied(mut e) => {
                        e.insert((inst, b));
                        None
                    }
                    Entry::Vacant(e) => {
                        e.insert((inst, b));
                        None
                    }
                }
            } else {
                st.pure
                    .get(&pk)
                    .filter(|&&(_, pb)| pb == b || dt.is_none_or(|d| d.dominates(pb, b)))
                    .map(|&(prev, _)| prev)
            };
            if let Some(prev) = hit {
                ensure_out!(idx);
                let (r, pr) = (f.first_result(inst), f.first_result(prev));
                f.replace_uses(r, pr);
                *alias_bloom |= 1u64 << (r.0 & 63);
                changed = true;
                continue;
            }
            if dirty_out {
                out.push(inst);
            }
            continue;
        }
        if *alias_bloom != 0 {
            resolve_args_bloom(f, inst, *alias_bloom);
            d = *f.inst(inst);
        }
        // Operands that are `select`s on a condition known here (from a
        // dominating branch) use the chosen arm directly, e.g. the
        // `select(done, null, p)` of an inlined `Iterator::next()` inside the
        // loop body where `done` is false.
        if st.select_conditions & st.fact_conditions != 0
            && !matches!(
                d,
                InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::Fence { .. }
                    | InstData::VariadicStart
            )
        {
            let mut subst: SmallVec<[(Value, Value); 2]> = SmallVec::new();
            let sb = st.select_vals_bloom;
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if sb & (1u64 << (v.0 & 63)) != 0
                    && let Some(&InstData::Select { cond, args }) = f.value_inst_data(v)
                    && let Some(t) = st.fact(f.resolve(cond), b)
                    && !subst.iter().any(|&(o, _)| o == v)
                {
                    subst.push((v, if t { args[0] } else { args[1] }));
                }
            });
            if !subst.is_empty() {
                if *alias_bloom != 0 {
                    resolve_args_bloom(f, inst, *alias_bloom);
                }
                f.map_args(inst, |v| subst.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n));
                if !*has_const_alias && subst.iter().any(|&(_, n)| const_of(f, n).is_some()) {
                    *has_const_alias = true;
                }
                d = *f.inst(inst);
                changed = true;
            }
        }
        if d.is_pure() {
            // An operation on what the facts made constants is its value
            // (`!locked` under the branch that knows `locked`): no later
            // pass of the late pipeline would fold it.
            if *has_const_alias {
                let folded = match d {
                    InstData::Unary { op, ty, arg } if ty.is_int() => const_of(f, arg).and_then(|(at, x)| Some((ty, crate::fold::unary(op, at, ty, x)?))),
                    InstData::Binary { op, args: [x, y] } if f.value_type(x).is_int() => match (const_of(f, x), const_of(f, y)) {
                        (Some((ty, a)), Some((_, c))) => crate::fold::binary(op, ty, a, c).map(|v| (ty, v)),
                        _ => None,
                    },
                    InstData::Icmp { cc, args: [x, y] } => match (const_of(f, x), const_of(f, y)) {
                        (Some((ty, a)), Some((_, c))) if ty.is_int() => Some((Type::I8, crate::fold::icmp(cc, ty, a, c) as u128)),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((ty, bits)) = folded
                    && f.value_type(f.first_result(inst)) == ty
                    && let Some((ci, cv)) = make_const(f, ty, bits)
                {
                    ensure_out!(idx);
                    out.push(ci);
                    let r = f.first_result(inst);
                    f.replace_uses(r, cv);
                    *alias_bloom |= 1u64 << (r.0 & 63);
                    *has_const_alias = true;
                    changed = true;
                    continue;
                }
            }
            // Conditions implied by dominating branches.
            let known = match d {
                InstData::Icmp { cc, args: [x, y] } if st.has_facts() => st.query_cmp(f, cc, x, y, b),
                InstData::Select { cond, args } => {
                    if st.fact_conditions & condition_bit(cond) != 0
                        && let Some(t) = st.fact(cond, b)
                    {
                        ensure_out!(idx);
                        let r = f.first_result(inst);
                        let chosen = if t { args[0] } else { args[1] };
                        f.replace_uses(r, chosen);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        if !*has_const_alias && const_of(f, chosen).is_some() {
                            *has_const_alias = true;
                        }
                        changed = true;
                        continue;
                    }
                    st.select_conditions |= condition_bit(f.resolve(cond));
                    st.select_vals_bloom |= 1u64 << (f.first_result(inst).0 & 63);
                    None
                }
                _ => None,
            };
            if let Some(t) = known {
                ensure_out!(idx);
                let (ci, cv) = make_const(f, Type::I8, t as u128).unwrap();
                out.push(ci);
                let r = f.first_result(inst);
                f.replace_uses(r, cv);
                *alias_bloom |= 1u64 << (r.0 & 63);
                *has_const_alias = true;
                changed = true;
                continue;
            }
            // Overflow flags disproved by dominating bounds (`i + 1` inside `i < n`).
            if !st.upper.is_empty()
                && let InstData::Overflow { op: op @ (OverflowOp::Uadd | OverflowOp::Sadd), args: [x, y] } = d
            {
                let flag = f.result(inst, 1);
                let k = iconst_of(f, y).map(|(t, k)| (k, sign_extend(t, k)));
                if let Some((k, ks)) = k {
                    let signed = op == OverflowOp::Sadd;
                    if (k != 0 && (!signed || ks > 0)) && st.add_no_overflow(f, x, k, signed, b) {
                        // The flag is 0 and the value a plain addition. The
                        // operation does not stay with a flag that reads 0:
                        // that holds here, not where the operation may be
                        // moved to (out of a loop whose body tests the
                        // bound), and an equal operation found there later
                        // would take the 0 with the value.
                        if !matches!(f.values[flag.index()].def, ValueDef::Alias(_)) {
                            ensure_out!(idx);
                            let (ci, cv) = make_const(f, Type::I8, 0).unwrap();
                            out.push(ci);
                            f.replace_uses(flag, cv);
                            *alias_bloom |= 1u64 << (flag.0 & 63);
                            *has_const_alias = true;
                            let sum = f.result(inst, 0);
                            let mut key = InstData::Binary { op: BinaryOp::Iadd, args: [f.resolve(x), f.resolve(y)] };
                            normalize(&mut key);
                            let pk = pack_pure_key(&key).unwrap();
                            match st.pure.get(&pk) {
                                Some(&(prev, pb)) if st.dominates(pb, b) => {
                                    let pr = f.first_result(prev);
                                    f.replace_uses(sum, pr);
                                }
                                _ => {
                                    let (ai, av) = make_single_result_inst(f, key, f.value_type(sum));
                                    f.replace_uses(sum, av);
                                    st.pure.insert(pk, (ai, b));
                                    out.push(ai);
                                }
                            }
                            *alias_bloom |= 1u64 << (sum.0 & 63);
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            // `b - a` is not zero where `a != b` is known (`rest.len()` after
            // `i < len`): a branch on it folds.
            if st.has_facts()
                && let InstData::Binary { op: BinaryOp::Isub | BinaryOp::Bxor, args: [x, y] } = d
                && st.query_cmp(f, IntCC::Ne, x, y, b) == Some(true)
            {
                st.set_fact(f.first_result(inst), true, b);
            }
            // A narrow truncation of a wide value still live in `mem` (e.g.
            // `trunc.i8 (load.i64 p)` after an earlier `v = load.i8 p`, or
            // `trunc (ushr wide, k*8)`) equals any live narrow fact for those
            // exact bytes (little-endian). Reusing the earlier value lets
            // downstream branch/switch pruning see they are the same tag.
            if !mem.is_empty()
                && let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = d
                && ty.is_int()
                && ty.bits() <= 64
            {
                let (wide, byte_off) = match f.value_inst_data(arg) {
                    Some(&InstData::Binary { op: BinaryOp::Ushr, args: [x, sh] })
                        if iconst_of(f, sh).is_some_and(|(_, k)| k % 8 == 0 && k / 8 < 8) =>
                    {
                        (f.resolve(x), (iconst_of(f, sh).unwrap().1 / 8) as i64)
                    }
                    _ => (arg, 0),
                };
                let nsz = ty.bytes() as u64;
                if let Some(mw) = mem.iter().rev().find(|m| {
                    m.val == wide && m.loc.size <= 8 && (byte_off as u64) + nsz <= m.loc.size
                }) {
                    let want_off = mw.loc.off.wrapping_add(byte_off);
                    let want_base = mw.loc.base;
                    if let Some(mn) = mem.iter().rev().find(|m| {
                        m.loc.base == want_base
                            && m.loc.off == want_off
                            && m.loc.size == nsz
                            && f.value_type(m.val) == ty
                    }) {
                        ensure_out!(idx);
                        let r = f.first_result(inst);
                        let v = mn.val;
                        f.replace_uses(r, v);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        if !*has_const_alias && const_of(f, v).is_some() {
                            *has_const_alias = true;
                        }
                        changed = true;
                        continue;
                    }
                }
            }
            let mut key = d;
            if normalize(&mut key) {
                f.insts[inst.index()] = key;
                LAST_NORMALIZED.with(|c| c.set(true));
                // Which operand of a sum an address is taken to be based
                // on depends on their order unless exactly one is a
                // constant, and this is no reported change: the facts
                // computed for this pass may not be those of the function
                // it leaves.
                if let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = key
                    && iconst_of(f, x).is_some() == iconst_of(f, y).is_some()
                {
                    crate::alias::forget_shared();
                }
            }
            if let Some(rewritten) = reassociate_iadd(f, st, b, key) {
                key = rewritten;
                f.insts[inst.index()] = key;
                crate::alias::forget_shared();
                changed = true;
            }
            // The sum, difference or product an overflow check above
            // already made (`checked_add` tests `add_with_overflow`, then
            // adds unchecked): that value, so the check and the result are
            // one flag-setting instruction.
            if st.overflow_keys
                && let InstData::Binary { op, args } = key
            {
                let checks: &[OverflowOp] = match op {
                    BinaryOp::Iadd => &[OverflowOp::Uadd, OverflowOp::Sadd],
                    BinaryOp::Isub => &[OverflowOp::Usub, OverflowOp::Ssub],
                    BinaryOp::Imul => &[OverflowOp::Umul, OverflowOp::Smul],
                    _ => &[],
                };
                let prev = checks
                    .iter()
                    .find_map(|&op| {
                        let pk = pack_pure_key(&InstData::Overflow { op, args }).unwrap();
                        st.pure.get(&pk).filter(|e| st.dominates(e.1, b)).map(|e| e.0)
                    });
                if let Some(prev) = prev {
                    ensure_out!(idx);
                    let r = f.first_result(inst);
                    f.replace_uses(r, f.result(prev, 0));
                    *alias_bloom |= 1u64 << (r.0 & 63);
                    changed = true;
                    continue;
                }
            }
            // One hash of the key for the lookup and the insertion.
            // In a leaf block, the last non-terminator instruction cannot be
            // matched by any subsequent instruction, so only look up without inserting.
            let dt = st.dt;
            let insert_pure = !(is_leaf && idx + 2 >= insts.len());
            let hit = if let Some(pk) = pack_pure_key(&key) {
                if insert_pure {
                    match st.pure.entry(pk) {
                        Entry::Occupied(e) if e.get().1 == b || dt.is_none_or(|d| d.dominates(e.get().1, b)) => Some(e.get().0),
                        Entry::Occupied(mut e) => {
                            e.insert((inst, b));
                            None
                        }
                        Entry::Vacant(e) => {
                            e.insert((inst, b));
                            None
                        }
                    }
                } else {
                    st.pure
                        .get(&pk)
                        .filter(|&&( _, pb)| pb == b || dt.is_none_or(|d| d.dominates(pb, b)))
                        .map(|&(prev, _)| prev)
                }
            } else if insert_pure {
                match st.pure_large.entry(key) {
                    Entry::Occupied(e) if e.get().1 == b || dt.is_none_or(|d| d.dominates(e.get().1, b)) => Some(e.get().0),
                    Entry::Occupied(mut e) => {
                        e.insert((inst, b));
                        None
                    }
                    Entry::Vacant(e) => {
                        e.insert((inst, b));
                        None
                    }
                }
            } else {
                st.pure_large
                    .get(&key)
                    .filter(|&&(_, pb)| pb == b || dt.is_none_or(|d| d.dominates(pb, b)))
                    .map(|&(prev, _)| prev)
            };
            if let Some(prev) = hit {
                ensure_out!(idx);
                for k in 0..f.num_results(inst) {
                    let (r, pr) = (f.result(inst, k), f.result(prev, k));
                    f.replace_uses(r, pr);
                    *alias_bloom |= 1u64 << (r.0 & 63);
                }
                changed = true;
                continue;
            }
            st.overflow_keys |= matches!(key, InstData::Overflow { .. });
            if dirty_out {
                out.push(inst);
            }
            continue;
        }
        let Some(alias) = alias else {
            if let InstData::Brif { cond, then_dest, else_dest } = d
                && st.fact_conditions & condition_bit(cond) != 0
                && let Some(t) = st.fact(cond, b)
            {
                f.insts[inst.index()] = InstData::Jump { dest: if t { then_dest } else { else_dest } };
                crate::util::pipe_fast_mark_cfg_dirty();
                changed = true;
            }
            if dirty_out {
                out.push(inst);
            }
            continue;
        };
        match d {
            InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                let (base, off) = decompose(f, addr, offset as i64);
                let l = Loc { base, off, size: ty.bytes() as u64 };
                if base == Base::Unknown {
                    if dirty_out {
                        out.push(inst);
                    }
                    continue;
                }
                let mut found = None;
                let mut has_same_base = false;
                let mut has_v128_same_base = false;
                for (k, m) in mem.iter().enumerate().rev() {
                    if m.loc.base == l.base {
                        if m.loc.off == l.off && m.loc.size == l.size {
                            found = Some(k);
                            break;
                        }
                        has_same_base = true;
                        has_v128_same_base |= m.loc.size == 16;
                    }
                }
                if let Some(k) = found {
                    // Most recently used last: the oldest facts go first when
                    // the list is full, and a fact that keeps hitting (the
                    // same field read by every inlined call) must stay.
                    let m = mem.remove(k);
                    mem.push(m);
                    let v = m.val;
                    let vt = f.value_type(v);
                    let r = f.first_result(inst);
                    if vt == ty {
                        ensure_out!(idx);
                        f.replace_uses(r, v);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        if !*has_const_alias && const_of(f, v).is_some() {
                            *has_const_alias = true;
                        }
                        changed = true;
                        continue;
                    }
                    if vt.bits() == ty.bits() && vt.is_float() != ty.is_float() {
                        ensure_out!(idx);
                        let (bi, bv) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: v }, ty);
                        out.push(bi);
                        f.replace_uses(r, bv);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        changed = true;
                        continue;
                    }
                } else if has_same_base {
                    let mut tmp: SmallVec<[Inst; 8]> = SmallVec::new();
                    let fwd = forward_pieces(f, mem, &l, ty, &mut tmp).or_else(|| {
                        if ty == Type::V128 || has_v128_same_base {
                            forward_vector(f, mem, &l, ty, &mut tmp)
                        } else {
                            None
                        }
                    });
                    if let Some(v) = fwd {
                        ensure_out!(idx);
                        out.extend_from_slice(&tmp);
                        let r = f.first_result(inst);
                        f.replace_uses(r, v);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        // The assembled value is a memory fact too. Later reads
                        // reuse it instead of rebuilding the same shifts and ORs;
                        // intervening writes invalidate it like an ordinary load.
                        push_fact(mem, MemFact { loc: l, val: v, readonly: flags.contains(MemFlags::READONLY) });
                        changed = true;
                        continue;
                    }
                }
                push_fact(mem, MemFact { loc: l, val: f.first_result(inst), readonly: flags.contains(MemFlags::READONLY) });
            }
            InstData::Store { flags, value, addr, offset } => {
                if !mem.is_empty() || !flags.contains(MemFlags::VOLATILE) {
                    let ty = f.value_type(value);
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: ty.bytes() as u64 };
                    if !mem.is_empty() {
                        mem.retain(|m| !may_alias(alias, &m.loc, &l));
                    }
                    if !flags.contains(MemFlags::VOLATILE) && base != Base::Unknown {
                        push_fact(mem, MemFact { loc: l, val: value, readonly: false });
                    }
                }
            }
            InstData::MemOp { args: [dst, _, len], .. } => {
                if !mem.is_empty() {
                    let size = iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64);
                    let (base, off) = decompose(f, dst, 0);
                    let l = Loc { base, off, size };
                    mem.retain(|m| !may_alias(alias, &m.loc, &l));
                }
            }
            InstData::AtomicStore { addr, .. } | InstData::AtomicRmw { addr, .. } | InstData::AtomicCas { addr, .. } => {
                if !mem.is_empty() {
                    let (base, off) = decompose(f, addr, 0);
                    let l = Loc { base, off, size: u64::MAX };
                    mem.retain(|m| (m.readonly || !alias.call_may_touch(&m.loc)) && !may_alias(alias, &m.loc, &l));
                }
            }
            InstData::Call { .. } | InstData::CallIndirect { .. } => {
                if !mem.is_empty() {
                    if cx.attrs.is_some() {
                        mem.retain(|m| m.readonly || !alias.call_may_write(f, cx, inst, &m.loc));
                    } else {
                        mem.retain(|m| m.readonly || !alias.call_may_touch(&m.loc));
                    }
                }
            }
            InstData::AtomicLoad { .. } | InstData::Fence { .. } => {
                if !mem.is_empty() {
                    mem.retain(|m| m.readonly || !alias.call_may_touch(&m.loc));
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if st.fact_conditions & condition_bit(cond) != 0
                    && let Some(t) = st.fact(cond, b)
                {
                    f.insts[inst.index()] = InstData::Jump { dest: if t { then_dest } else { else_dest } };
                    crate::util::pipe_fast_mark_cfg_dirty();
                    changed = true;
                }
            }
            _ => {}
        }
        if dirty_out {
            out.push(inst);
        }
    }
    if dirty_out {
        insts.clear();
        insts.extend_from_slice(out);
    }
    f.blocks[b.index()].insts = insts;
    changed
}

/// An integer load whose bytes are all known from wider or neighbouring
/// facts (no fact has exactly its location): the value is assembled from
/// at most [`MAX_PIECES`] of them with shifts (little-endian). Reading a
/// narrow field of a value stored whole (`store.i64 v, p; load.i32 p` is
/// `trunc v`: an enum tag after the enum was moved) and reads that straddle
/// two stores (`load.i64 p+4`) no longer go through memory, so a copy that
/// is only read back this way is dead.
fn forward_pieces(f: &mut Function, mem: &[MemFact], l: &Loc, ty: Type, out: &mut SmallVec<[Inst; 8]>) -> Option<Value> {
    const MAX_PIECES: usize = 3;
    if !ty.is_int() || ty.bits() > 64 || mem.is_empty() {
        return None;
    }
    // (value, offset of the first wanted byte in it, position in the load)
    let mut pieces: SmallVec<[(Value, i64, i64); MAX_PIECES]> = SmallVec::new();
    let mut at = 0i64;
    while at < l.size as i64 {
        let pos = l.off.wrapping_add(at);
        if pieces.len() == MAX_PIECES {
            return None;
        }
        let m = mem.iter().rev().find(|m| {
            m.loc.base == l.base && m.loc.size <= 8 && (pos.wrapping_sub(m.loc.off) as u64) < m.loc.size && {
                let vt = f.value_type(m.val);
                vt.is_int() && vt.bytes() as u64 == m.loc.size
            }
        })?;
        let skip = pos.wrapping_sub(m.loc.off);
        pieces.push((m.val, skip, at));
        at += m.loc.size as i64 - skip;
    }
    let mut acc: Option<Value> = None;
    for (v, skip, at) in pieces {
        let vt = f.value_type(v);
        let mut x = v;
        let emit = |f: &mut Function, out: &mut SmallVec<[Inst; 8]>, d: InstData, ty: Type| {
            let (i, r) = make_single_result_inst(f, d, ty);
            out.push(i);
            r
        };
        if skip > 0 {
            let (ci, c) = make_const(f, vt, skip as u128 * 8)?;
            out.push(ci);
            x = emit(f, out, InstData::Binary { op: BinaryOp::Ushr, args: [x, c] }, vt);
        }
        if vt.bits() > ty.bits() {
            x = emit(f, out, InstData::Unary { op: UnaryOp::Trunc, ty, arg: x }, ty);
        } else if vt.bits() < ty.bits() {
            x = emit(f, out, InstData::Unary { op: UnaryOp::Uext, ty, arg: x }, ty);
        }
        if at > 0 {
            let (ci, c) = make_const(f, ty, at as u128 * 8)?;
            out.push(ci);
            x = emit(f, out, InstData::Binary { op: BinaryOp::Ishl, args: [x, c] }, ty);
        }
        acc = Some(match acc {
            None => x,
            Some(a) => emit(f, out, InstData::Binary { op: BinaryOp::Bor, args: [a, x] }, ty),
        });
    }
    acc
}

/// Loads through a stored vector: a scalar load of one lane of a stored
/// `v128` is that lane (`transmute::<_, [i32; 4]>(v)[2]`), and a `v128`
/// load of two stored 8-byte constants is a vector constant.
fn forward_vector(f: &mut Function, mem: &[MemFact], l: &Loc, ty: Type, out: &mut SmallVec<[Inst; 8]>) -> Option<Value> {
    if ty == Type::V128 {
        let half = |off: i64| {
            let m = mem.iter().rev().find(|m| m.loc.base == l.base && m.loc.off == off && m.loc.size == 8)?;
            (f.value_type(m.val).bytes() == 8).then_some(m.val)
        };
        let (lo, hi) = (half(l.off)?, half(l.off.checked_add(8)?)?);
        if let (Some((_, a)), Some((_, b))) = (const_of(f, lo), const_of(f, hi)) {
            let (i, v) = make_vconst(f, a | b << 64);
            out.push(i);
            return Some(v);
        }
        // A local filled in machine words and then read as SIMD can pass
        // the two lanes directly, even when their contents are dynamic.
        if !matches!(l.base, Base::Slot(_)) || [lo, hi].iter().any(|&v| f.value_type(v) != Type::I64) {
            return None;
        }
        let shape = VecShape::I64x2;
        let (splat, first) = make_single_result_inst(f, InstData::Splat { shape, arg: lo }, Type::V128);
        out.push(splat);
        if lo == hi {
            return Some(first);
        }
        let (i, v) = make_single_result_inst(f, InstData::InsertLane { shape, lane: 1, args: [first, hi] }, Type::V128);
        out.push(i);
        return Some(v);
    }
    let shape = VecShape::from_lane(ty)?;
    let m = mem.iter().rev().find(|m| {
        m.loc.base == l.base
            && m.loc.size == 16
            && f.value_type(m.val) == Type::V128
            && (l.off.wrapping_sub(m.loc.off) as u64) <= 16 - l.size
            && (l.off.wrapping_sub(m.loc.off) as u64).is_multiple_of(l.size)
    })?;
    let lane = (l.off.wrapping_sub(m.loc.off) as u64 / l.size) as u8;
    let (i, v) = make_single_result_inst(f, InstData::ExtractLane { shape, lane, arg: m.val }, ty);
    out.push(i);
    Some(v)
}

/// [`AliasInfo::may_alias`], answered inline for two accesses off the same
/// known base (there it is exactly whether the ranges overlap).
#[inline]
fn may_alias(alias: &AliasInfo, a: &Loc, b: &Loc) -> bool {
    if a.base == b.base && a.base != Base::Unknown { a.overlaps(b, alias.ptr_32) } else { alias.may_alias(a, b) }
}

fn push_fact(mem: &mut Vec<MemFact>, m: MemFact) {
    if mem.len() >= MAX_MEM_FACTS {
        mem.remove(0);
    }
    mem.push(m);
}


#[cfg(test)]
mod tests {
    use super::*;
    use whizzler_ir::builder::{FunctionBuilder, SsaState};

    fn run_cse(f: &mut Function) {
        let decls = ModuleDecls::default();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        run(f, &cx);
        whizzler_ir::verify::verify_function(f, Some(&decls)).unwrap();
    }

    #[test]
    fn reassociate_dominating_iadd() {
        let sig = Signature::new(&[Type::I64, Type::I64], &[Type::I64]);
        let mut f = Function::new("reassociate_dominating_iadd", sig);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let (entry, body) = (b.create_block(), b.create_block());
        let base = b.append_block_param(entry, Type::I64);
        let idx = b.append_block_param(entry, Type::I64);
        b.switch_to_block(entry);
        let adjusted = b.iadd_imm(base, -16);
        b.jump(body, &[]);
        b.switch_to_block(body);
        let combined = b.iadd(base, idx);
        let addr = b.iadd_imm(combined, -16);
        b.ret(&[addr]);
        b.finalize();

        let decls = ModuleDecls::default();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(&mut f, &cx));
        whizzler_ir::verify::verify_function(&f, Some(&decls)).unwrap();
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args }) = f.value_inst_data(addr) else {
            panic!("expected iadd");
        };
        assert!(args == [adjusted, idx] || args == [idx, adjusted]);
        assert!(!run(&mut f, &cx));
    }

    #[test]
    fn masked_loop_bound_requires_every_edge() {
        for masked in [false, true] {
            let sig = Signature::new(&[Type::I64, Type::I8], &[Type::I8]);
            let mut f = Function::new("unmasked_backedge", sig);
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);

            let entry = b.create_block();
            let header = b.create_block();
            let exit = b.create_block();

            let init = b.append_block_param(entry, Type::I64);
            let cont = b.append_block_param(entry, Type::I8);
            let p = b.append_block_param(header, Type::I64);

            b.switch_to_block(entry);
            let p0 = b.band_imm(init, 0x7fff);
            b.jump(header, &[p0]);

            b.switch_to_block(header);
            let check = b.icmp_imm(IntCC::Uge, p, 0x8000);
            let next = b.iadd_imm(p, 1);
            let next = if masked { b.band_imm(next, 0x7fff) } else { next };
            b.brif(cont, header, &[next], exit, &[]);

            b.switch_to_block(exit);
            b.ret(&[check]);
            b.finalize();

            run_cse(&mut f);
            assert_eq!(iconst_of(&f, check), masked.then_some((Type::I8, 0)));
        }
    }

    #[test]
    fn adjacent_masked_sum_bounds() {
        for floor in [0, 1] {
            let mut f = Function::new("adjacent", Signature::new(&[Type::I64, Type::I32, Type::I32], &[Type::I8]));
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let check = b.create_block();
            let exit = b.create_block();
            let idx = b.append_block_param(entry, Type::I64);
            let len = b.append_block_param(entry, Type::I32);
            let raw = b.append_block_param(entry, Type::I32);
            b.switch_to_block(entry);
            let cap = b.iconst(Type::I32, 18);
            let min = b.iconst(Type::I32, floor);
            let limit = b.binary(BinaryOp::Umin, len, cap);
            let off = b.binary(BinaryOp::Umax, min, raw);
            let stop = b.icmp(IntCC::Ule, limit, off);
            b.brif(stop, exit, &[], check, &[]);
            b.switch_to_block(check);
            let masked = b.band_imm(idx, 127);
            let ext = b.unary(UnaryOp::Uext, Type::I64, off);
            let sum = b.iadd(masked, ext);
            let prev = b.iadd_imm(sum, -1);
            let a = b.icmp_imm(IntCC::Ult, prev, 145);
            let z = b.icmp_imm(IntCC::Ult, sum, 145);
            let both = b.band(a, z);
            b.ret(&[both]);
            b.switch_to_block(exit);
            b.ret(&[stop]);
            b.finalize();
            run_cse(&mut f);
            assert_eq!(iconst_of(&f, a), (floor == 1).then_some((Type::I8, 1)));
            assert_eq!(iconst_of(&f, z), Some((Type::I8, 1)));
        }
    }

    #[test]
    fn shifted_sum_bounds() {
        for (off, guard_k, limit, expect) in [
            (-1, 0x102, 0x8102, Some((Type::I8, 1))),
            (-1, 0x102, 0x8101, None),
            (1, 2, 0x8102, None),
            (-1, -2, 0x8102, None),
        ] {
            let sig = Signature::new(&[Type::I64, Type::I64], &[Type::I8]);
            let mut f = Function::new("shifted_sum_bounds", sig);
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);
            let (entry, then_b, else_b) = (b.create_block(), b.create_block(), b.create_block());
            let (x, y) = (b.append_block_param(entry, Type::I64), b.append_block_param(entry, Type::I64));
            b.switch_to_block(entry);
            let shifted = b.iadd_imm(x, off);
            let cond = b.icmp_imm(IntCC::Ult, shifted, guard_k);
            b.brif(cond, then_b, &[], else_b, &[]);
            b.switch_to_block(then_b);
            let masked = b.band_imm(y, 0x7fff);
            let sum = b.iadd(x, masked);
            let check = b.icmp_imm(IntCC::Ult, sum, limit);
            b.ret(&[check]);
            b.switch_to_block(else_b);
            b.ret(&[cond]);
            b.finalize();
            run_cse(&mut f);
            assert_eq!(iconst_of(&f, check), expect);
        }
    }

    #[test]
    fn nested_param_merge_upper_bound() {
        for masked in [false, true] {
            let sig = Signature::new(&[Type::I64, Type::I8, Type::I8, Type::I8], &[Type::I8]);
            let mut f = Function::new("nested_param_merge_upper_bound", sig);
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);

            let entry = b.create_block();
            let outer = b.create_block();
            let inner = b.create_block();
            let left = b.create_block();
            let right = b.create_block();
            let join = b.create_block();
            let exit = b.create_block();

            let x = b.append_block_param(entry, Type::I64);
            let c1 = b.append_block_param(entry, Type::I8);
            let c2 = b.append_block_param(entry, Type::I8);
            let c3 = b.append_block_param(entry, Type::I8);
            let v_outer = b.append_block_param(outer, Type::I64);
            let v_inner = b.append_block_param(inner, Type::I64);
            let v_join = b.append_block_param(join, Type::I64);

            b.switch_to_block(entry);
            let x0 = b.band_imm(x, 0x7fff);
            b.jump(outer, &[x0]);

            b.switch_to_block(outer);
            b.jump(inner, &[v_outer]);

            b.switch_to_block(inner);
            let check = b.icmp_imm(IntCC::Ult, v_inner, 0x8000);
            let m1 = b.band_imm(x, 0x7fff);
            let m2 = if masked { b.band_imm(v_inner, 0x7fff) } else { b.iadd_imm(v_inner, 1) };
            b.brif(c1, inner, &[m1], left, &[]);

            b.switch_to_block(left);
            b.brif(c2, join, &[m1], right, &[]);

            b.switch_to_block(right);
            b.jump(join, &[m2]);

            b.switch_to_block(join);
            b.brif(c3, outer, &[v_join], exit, &[]);

            b.switch_to_block(exit);
            b.ret(&[check]);
            b.finalize();

            run_cse(&mut f);
            assert_eq!(iconst_of(&f, check), masked.then_some((Type::I8, 1)));
        }
    }

    #[test]
    fn cyclic_param_merge_fails_closed() {
        let sig = Signature::new(&[Type::I64, Type::I8], &[Type::I8]);
        let mut f = Function::new("cyclic_param_merge_fails_closed", sig);
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);

        let entry = b.create_block();
        let a = b.create_block();
        let c = b.create_block();
        let exit = b.create_block();

        let x = b.append_block_param(entry, Type::I64);
        let cond = b.append_block_param(entry, Type::I8);
        let pa = b.append_block_param(a, Type::I64);
        let pc = b.append_block_param(c, Type::I64);

        b.switch_to_block(entry);
        let x0 = b.band_imm(x, 0x7fff);
        b.jump(a, &[x0]);

        b.switch_to_block(a);
        let check = b.icmp_imm(IntCC::Ult, pa, 0x8000);
        b.jump(c, &[pa]);

        b.switch_to_block(c);
        b.brif(cond, a, &[pc], exit, &[]);

        b.switch_to_block(exit);
        b.ret(&[check]);
        b.finalize();

        run_cse(&mut f);
        assert_eq!(iconst_of(&f, check), None);
    }

}
