//! Module optimization driver: bottom-up inlining over the call graph plus
//! the per-function pipeline, scheduled in parallel.
//!
//! * Call graph from direct `call`s; SCCs (Tarjan). Edges inside an SCC
//!   (recursion) are never inlined.
//! * A function is processed once all its callees in other SCCs are final:
//!   cheap pre-cleanup, inline call sites by cost model, then the full
//!   per-function pipeline. Independent functions run on worker threads
//!   (dependency-counting scheduler), so the only serialization is along
//!   call chains.
//! * Cost model on the callee's *optimized* body: `InlineHint::Always`
//!   always (unless recursive), `Never` never; skip cold/noreturn callees and
//!   call sites in cold blocks (cleanup code takes small callees, see
//!   `CLEANUP_THRESHOLD`); threshold per level, doubled for `Hint`,
//!   raised for single-call-site local functions and calls inside loops;
//!   caller growth is capped, and so are the copies of one callee in one
//!   caller (`REPEAT_MAX`).
//! * Under `InlinePolicy::Size`/`MinSize` (`-Copt-level=s`/`z`, at O2),
//!   callees shared by more than `SIZE_FEW_SITES` call sites have a
//!   threshold about the size of their call (`SIZE_THRESHOLD`,
//!   `MIN_SIZE_THRESHOLD`).
//! * At O3, a call site estimated to run in at most one call of its
//!   function out of eight (`rare_blocks`) gets the O2 threshold.
//! * At O3, large callers have tighter limits outside loops (`BIG_CALLER`).
//!   A few sites can share an unhinted body that carries substantial work
//!   into each copy without known arguments to specialize it.
//! * At O3, callers of `LARGE_CALLER` and more copy fewer bodies that they
//!   share with other callers, and specialize nothing in them.
//! * Under `InlinePolicy::ShareCallees` (O3), that goes for callers of any
//!   size, with tighter limits.
//! * At O3, the shared copies a caller takes outside loops are charged
//!   against a footprint budget of its own size (`FOOTPRINT_MIN`); past it,
//!   only what the arguments cut down still goes in.
//! * Drop glue larger than `GLUE_THRESHOLD` stays a call outside loops;
//!   with several call sites, glue larger than `COLD_GLUE_THRESHOLD` does
//!   too unless it frees what the caller allocated, and shared non-leaf
//!   callees in rare blocks larger than `RARE_SHARED_THRESHOLD`.
//! * At O3, a large copy that stays shared on an error path, of drop glue
//!   or of a recursive type needs a benefit from the call's arguments
//!   (`BENEFIT_COST`).
//! * Afterwards, `Local` functions with no remaining references (calls,
//!   `symbol_addr`, data relocations) have their bodies removed.
//! * Before the late phase, every call that is left of a callee no larger
//!   than its call takes the body (`tiny_callees`), and the functions this
//!   leaves without a reference are removed too.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::{OptLevel, PassCtx, run_passes};

/// Inlining cost of a function body (roughly: machine instructions added).
pub fn inline_cost(f: &Function) -> usize {
    f.layout_insts().map(|(_, i)| inst_cost(f, i)).sum()
}

/// `WHIZZLER_UNWIND_CALL_COST=<n>` (tuning, off by default): what a call that
/// may unwind adds to the cost of the body it is in when that body is
/// judged as a callee. Each copy of such a call is one more place the
/// caller's cleanups are reached from: its ranges in the call-site table,
/// its unwind edge, and whatever the copy keeps alive for the landing pad.
/// With 10, the drop glue that frees field after field stays a call
/// instead of being copied into every user. Not the calls of cold blocks
/// (a panic, the cleanup code): a small function with three bounds checks
/// is still the hot helper it was. Nothing without `panic=unwind`.
/// Measured in the README ("Whole program"): code size against
/// instructions, a trade that is not taken by default.
fn unwind_call_cost() -> usize {
    crate::options().unwind_call_cost.unwrap_or(0)
}

/// The calls of block `b` that [`unwind_call_cost`] is about.
fn unwind_calls(f: &Function, b: Block, decls: &ModuleDecls) -> usize {
    if !decls.unwind || is_cold_block(f, b, decls) {
        return 0;
    }
    f.block_insts(b)
        .iter()
        .filter(|&&i| match *f.inst(i) {
            InstData::Call { callee, .. } => decls.may_unwind(callee),
            InstData::CallIndirect { .. } => true,
            _ => false,
        })
        .count()
}

/// [`inline_cost`] of a body as a callee: with `per_call` for each of its
/// [`unwind_calls`].
pub(crate) fn callee_cost(f: &Function, decls: &ModuleDecls, per_call: usize, unrolled: &[(Block, usize)]) -> usize {
    let calls: usize = if per_call == 0 { 0 } else { f.layout.iter().map(|&b| unwind_calls(f, b, decls)).sum() };
    inline_cost(f) + calls * per_call + unrolled_cost(unrolled, |_| true)
}

/// The unroller's copies (see [`crate::unroll::copies_cost`]) of the loops whose header passes `inc`.
fn unrolled_cost(unrolled: &[(Block, usize)], inc: impl Fn(Block) -> bool) -> usize {
    unrolled.iter().filter(|&&(h, _)| inc(h)).map(|&(_, c)| c).sum()
}

#[inline]
fn inst_cost(f: &Function, i: Inst) -> usize {
    match f.inst(i) {
        // (An `invoke` falls through to its normal edge.)
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::Jump { .. }
        | InstData::Return { .. }
        | InstData::Invoke { .. }
        | InstData::LifetimeStart { .. }
        | InstData::LifetimeEnd { .. } => 0,
        // These annotations and narrowing operations share the input's
        // register. Integer loads and comparisons already clear their high
        // bits, so widening their result adds no instruction either.
        InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Trunc, .. } => 0,
        InstData::Unary { op: UnaryOp::Uext, arg, .. }
            if matches!(f.value_inst_data(*arg), Some(InstData::Load { ty, .. }) if ty.is_int() && ty.bits() <= 32)
                || matches!(f.value_inst_data(*arg), Some(InstData::Icmp { .. })) => 0,
        InstData::Call { args, .. } => 2 + args.len() / 2,
        InstData::CallIndirect { args, .. } => 3 + args.len() / 2,
        InstData::Switch { table, .. } => 2 + f.switches[table.index()].cases.len() / 2,
        _ => 1,
    }
}

/// [`callee_cost`] of the part of `f` that is reached when its params
/// `consts` (`(index, value)`) have these values: a `brif` or `switch` on
/// such a param (or on its compare with a constant) has one successor.
/// serde_json's `skip_to_escape(validate)` holds a `memchr2` and a
/// word-at-a-time scan; every caller picks one with a constant.
fn pruned_cost(f: &Function, consts: &[(usize, u128)], decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> usize {
    let Some(entry) = f.entry_block() else { return usize::MAX };
    let params = f.block_params(entry);
    let known = |v: Value| -> Option<u128> {
        let v = f.resolve(v);
        consts.iter().find(|&&(i, _)| params.get(i) == Some(&v)).map(|&(_, c)| crate::util::mask(f.value_type(v), c))
    };
    let cond_val = |v: Value| -> Option<u128> {
        if let Some(c) = known(v) {
            return Some(c);
        }
        match *f.value_inst_data(f.resolve(v))? {
            InstData::Icmp { cc, args: [a, b] } => {
                let x = known(a)?;
                let k = f.iconst_value(b)? as u128;
                Some(crate::fold::icmp(cc, f.value_type(f.resolve(a)), x, k) as u128)
            }
            _ => None,
        }
    };
    let mut seen = vec![false; f.blocks.len()];
    let mut stack = vec![entry];
    seen[entry.index()] = true;
    let mut cost = 0;
    let per_call = unwind_call_cost();
    while let Some(b) = stack.pop() {
        cost += f.block_insts(b).iter().map(|&i| inst_cost(f, i)).sum::<usize>();
        if per_call != 0 {
            cost += per_call * unwind_calls(f, b, decls);
        }
        let Some(t) = f.terminator(b) else { continue };
        let only = match *f.inst(t) {
            InstData::Brif { cond, then_dest, else_dest } => cond_val(cond).map(|c| if c != 0 { then_dest.block } else { else_dest.block }),
            InstData::Switch { arg, table } => known(arg).map(|c| {
                let d = &f.switches[table.index()];
                d.cases.iter().find(|x| x.0 as u128 == c).map_or(d.default.block, |x| x.1.block)
            }),
            _ => None,
        };
        let mut reach = |s: Block| {
            if !seen[s.index()] {
                seen[s.index()] = true;
                stack.push(s);
            }
        };
        match only {
            Some(s) => reach(s),
            None => (0..crate::util::num_edges(f, t)).for_each(|k| reach(crate::util::edge(f, t, k).block)),
        }
    }
    cost + unrolled_cost(unrolled, |h| seen[h.index()])
}

/// The value of `v` when it is a constant or a comparison of two constants.
fn const_cond(f: &Function, v: Value) -> Option<u128> {
    let v = f.resolve(v);
    match *f.value_inst_data(v)? {
        InstData::Iconst { imm, .. } => Some(crate::util::mask(f.value_type(v), imm as u128)),
        InstData::Icmp { cc, args: [a, b] } => {
            let (a, b) = (f.resolve(a), f.resolve(b));
            Some(crate::fold::icmp(cc, f.value_type(a), f.iconst_value(a)? as u128, f.iconst_value(b)? as u128) as u128)
        }
        _ => None,
    }
}

/// The one successor of terminator `t` when it branches on a constant.
fn const_succ(f: &Function, t: Inst) -> Option<Block> {
    match *f.inst(t) {
        InstData::Brif { cond, then_dest, else_dest } => const_cond(f, cond).map(|c| if c != 0 { then_dest.block } else { else_dest.block }),
        InstData::Switch { arg, table } => {
            let c = const_cond(f, arg)?;
            let ty = f.value_type(f.resolve(arg));
            let d = &f.switches[table.index()];
            Some(d.cases.iter().find(|x| crate::util::mask(ty, x.0 as u128) == c).map_or(d.default.block, |x| x.1.block))
        }
        _ => None,
    }
}

/// Marks in `live` what the successors of `starts` reach, taking one edge of a branch on a constant.
fn mark_live(f: &Function, starts: &[Block], live: &mut [bool]) {
    let mut stack: SmallVec<[Block; 16]> = starts.iter().copied().collect();
    for &s in starts {
        live[s.index()] = true;
    }
    while let Some(b) = stack.pop() {
        let Some(t) = f.terminator(b) else { continue };
        let mut reach = |s: Block| {
            if !live[s.index()] {
                live[s.index()] = true;
                stack.push(s);
            }
        };
        match const_succ(f, t) {
            Some(s) => reach(s),
            None => (0..crate::util::num_edges(f, t)).for_each(|k| reach(crate::util::edge(f, t, k).block)),
        }
    }
}

/// Largest callee inlined at a call in cleanup code (a landing pad and
/// what only it reaches). Such a call is nearly always the drop glue of a
/// local: out of line, it takes the address of the local, so the value
/// lives in memory on the normal path too, and whatever the local owns
/// escapes there. A heap allocation that `heap2stack` or `heapfwd` would
/// remove (the `Ident` clone that `peek_keyword` compares and drops) then
/// stays, although no panic ever happens. Small glue costs about what its
/// call does; larger glue stays out of line, as in every cold block.
const CLEANUP_THRESHOLD: usize = 45;

/// Largest drop glue inlined at a call outside loops (in cleanup code:
/// `CLEANUP_THRESHOLD`). Glue is called wherever a value of its type
/// dies, once per early return of every function that owns one: the glue
/// of a struct with a few `String`s, `Vec`s and `Arc`s costs 50 to 110
/// and was copied to each of those places. Small glue (one buffer to
/// free) costs about what its call does, and is what lets an allocation
/// meet its release in the caller. carnet's perf bench: `__text`
/// 10 891 632 -> 10 449 264 (-4.1%) for as many instructions retired
/// (101.11 G -> 101.13 G); synbench 807 856 -> 801 392 and realworld
/// 961 840 -> 959 280, as many instructions. With 35 or 40 carnet loses
/// 0.5% more and realworld runs 0.7% more instructions; with 25 synbench
/// runs 3.5% more.
const GLUE_THRESHOLD: usize = 45;

/// Largest drop glue with several call sites inlined outside loops when
/// the copy frees nothing the caller allocated (see [`ends_meet`]), and
/// the limit in a caller past `BIG_CALLER`. Such glue only runs where a
/// value dies, once per call of its caller: the copy saves a call and
/// costs its body at every scope exit of every owner. Glue that frees
/// what the caller allocated keeps `GLUE_THRESHOLD`: that is the hot glue
/// of a parser (syn's `peek` builds an `Ident`, compares and drops it),
/// where `heap2stack` and `heapfwd` remove the allocation once both ends
/// meet. Inside loops glue keeps `GLUE_THRESHOLD` and the loop bonus.
///
/// `whizzler build --release`, with `RARE_SHARED_THRESHOLD`: realworld
/// `__text` 920,368 -> 904,560 bytes for as many instructions and cycles,
/// synbench 750,384 -> 739,376 bytes and 0.1 to 0.35% fewer instructions.
/// 20 for all glue outside loops, without the exemption, saved 14.4 KB of
/// realworld alone but ran synbench 3.4% more instructions; 12 instead of
/// 20 with the exemption, 3.5% more. 12 in callers past `BIG_CALLER` saves
/// 0.6 KB more, for the same instructions.
const COLD_GLUE_THRESHOLD: usize = 20;
const BIG_CALLER_GLUE_THRESHOLD: usize = 12;

/// Largest callee with several call sites inlined in a rare block (see
/// [`rare_blocks`]) outside loops, unless it is a leaf (see [`is_leaf`]).
/// A rare block runs in at most one call of its function out of eight;
/// what a copy there takes along (the regex translator's `push` at 27
/// places behind the arms of its `match`es) is code for a path that
/// seldom runs. Leaves keep the rare-block limit of `O2_THRESHOLD`: they
/// are the end of a hot path more often than not (serde_json's
/// `f64_from_parts` behind three `match`es of the number parser: kept out
/// of line, realworld runs 0.1% more instructions for 1.7 KB less code).
const RARE_SHARED_THRESHOLD: usize = 20;

/// Copies of one callee inlined into one caller, when the callee costs
/// more than `REPEAT_COST` inside loops or `REPEAT_NOLOOP_COST` outside loops.
/// A function that calls the same helper again and again (the parser's
/// `char()` at 84 places, the translator's `push` at 41, one boxed
/// constructor per match arm) gets its body that many times: the first
/// copies make the common path call-free, each further one adds as much code
/// for a path that is no more likely than the others. Smaller callees cost
/// about what their call does and are always taken; `Always` callees and
/// dropped results are not counted.
const REPEAT_MAX: u32 = 2;
/// A callee up to this many times the threshold is walked for what its
/// constant arguments leave of it (see [`pruned_cost`]).
const PRUNED_MAX: usize = 4;
const REPEAT_COST: usize = 45;
const REPEAT_NOLOOP_COST: usize = 24;

struct ModInfo {
    /// SCC id per function in the full call graph (before cutting cycles):
    /// members of one recursive family are inlined into each other only
    /// inside loops.
    family: Vec<u32>,
    family_size: Vec<u32>,
    /// Members of a recursive family entered from outside it (called from
    /// another SCC, non-local, or address-taken).
    entry_member: BitSet,
    /// SCC id per function after breaking recursive cycles at their heads
    /// (see `break_cycles`): calls between different ids may be inlined.
    scc: Vec<u32>,
    /// Calls to these are never inlined (entry points of recursive cycles).
    head: BitSet,
    call_sites: Vec<u32>,
    addr_taken: BitSet,
    /// Functions called by a recursive function: what they do runs as
    /// often as the recursion turns.
    rec_called: BitSet,
    /// Functions called from inside a loop (or through small forwarding
    /// wrappers called from a loop).
    loop_called: BitSet,
    /// Shared callees have the limits of [`InlinePolicy::ShareCallees`].
    share_callees: bool,
    /// Shared copies are charged against the caller's footprint budget
    /// (see [`FOOTPRINT_MIN`]).
    footprint: bool,
    /// Large shared copies need a benefit (see [`BENEFIT_COST`]).
    benefit: bool,
    /// The tighter few-site limits (see [`O3_FEW_SITES`]); with
    /// `WHIZZLER_NO_FEW_SITES_LIMIT=1`, the older `O3_FEW_SITES_WIDE` ones.
    few_limit: bool,
    /// Mid-size few-site copies need a benefit (see [`FEW_BENEFIT_COST`]).
    few_gate: bool,
    /// [`InlinePolicy::size_level`] at O2 (0 otherwise).
    size: u8,
}

struct Done {
    body: Function,
    cost: usize,
    /// What the unroller adds to each copy, by loop header (in `cost` already).
    unrolled: SmallVec<[(Block, usize); 2]>,
    predicate_path: Option<usize>,
    /// An unhinted, mid-size body with several sites and work that is
    /// likely to survive copying into a caller (see [`costly_to_duplicate`]).
    costly_to_duplicate: bool,
    /// Every path from the entry to a `return` passes cold code (see
    /// [`returns_through_cold`]): an error constructor.
    error_path: bool,
    /// What a caller may remove of the body (see [`Specializes`]).
    specializes: Specializes,
    /// The body calls `__rust_alloc` itself.
    allocs: bool,
    /// The body calls `__rust_dealloc` itself.
    frees: bool,
    /// Partial inlining plan (see [`partial_plan`]).
    partial: Option<Partial>,
    /// The same when the slow side is cold code (see [`cold_tail_plan`]).
    cold_tail: Option<Partial>,
    /// Callees of direct calls the early pipeline made out of indirect
    /// ones, here or in a body inlined here (see [`inline_late_calls`]).
    late: SmallVec<[FuncId; 2]>,
    /// Callees whose calls the body kept because `REPEAT_MAX` copies were taken.
    repeat_capped: SmallVec<[FuncId; 2]>,
    /// Passes clean at the end of `pipeline_early` (bitmask over `PASSES`).
    early_clean: u64,
}

impl Done {
    fn fits(&self, limit: usize) -> bool {
        self.cost <= limit || (self.cost <= limit.saturating_mul(4) && self.predicate_path.is_some_and(|c| c <= limit))
    }
}

/// A wide, read-only predicate executes one match arm, not their sum.
/// Keep the ordinary size cost for growth limits; this is only a decision
/// cost for acyclic leaf predicates with a bounded total footprint.
fn predicate_path_cost(f: &Function) -> Option<usize> {
    if f.sig.params.len() != 2
        || !matches!(f.sig.returns.as_slice(), [r] if r.ty == Type::I8)
        || f.layout.len() > 512
        || !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Switch { table, .. } if f.switches[table.index()].cases.len() >= 4)) {
        return None;
    }
    for (_, i) in f.layout_insts() {
        match f.inst(i) {
            InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {},
            InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Return { .. } | InstData::Trap { .. } => {},
            d if d.is_pure() => {},
            _ => return None,
        }
    }
    fn visit(f: &Function, b: Block, state: &mut [u8], memo: &mut [usize]) -> Option<usize> {
        match state[b.index()] { 1 => return None, 2 => return Some(memo[b.index()]), _ => {} }
        state[b.index()] = 1;
        let own: usize = f.block_insts(b).iter().map(|&i| {
            if matches!(f.inst(i), InstData::Switch { .. }) { 6 } else { inst_cost(f, i) }
        }).sum();
        let mut longest = 0;
        for next in f.successors(b) { longest = longest.max(visit(f, next, state, memo)?); }
        let cost = own + longest;
        state[b.index()] = 2;
        memo[b.index()] = cost;
        Some(cost)
    }
    visit(f, f.entry_block()?, &mut vec![0; f.blocks.len()], &mut vec![0; f.blocks.len()])
}

/// Inline only the entry block and the cheap side of its branch; the other
/// side (`slow`, entered only from the entry, with its dominated blocks in
/// `region`) becomes a call of the function itself.
struct Partial {
    slow: Block,
    region: Vec<bool>,
    fast_cost: usize,
    /// The slow side never returns (every path through it ends in a trap):
    /// neither does the call that replaces it.
    diverges: bool,
}

/// A partial plan for `f`: its entry block has no side effects (it runs
/// again in the out-of-line call) and ends in a branch one side of which
/// dominates most of the function (`<char as Pattern>::is_contained_in`:
/// `if c < 128 { memchr } else { two-way search }`).
fn partial_plan(f: &Function, cost: usize, decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> Option<Partial> {
    let entry = f.entry_block()?;
    let insts = f.block_insts(entry);
    let (&term, body) = insts.split_last()?;
    if !body.iter().all(|&i| f.inst(i).is_pure() || matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))) {
        return None;
    }
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(term) else { return None };
    if then_dest.block == else_dest.block {
        return None;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dom_tree());
    let per_call = unwind_call_cost();
    let mut best: Option<Partial> = None;
    for s in [then_dest.block, else_dest.block] {
        if s == entry || cfg.preds(s) != [entry] {
            continue;
        }
        let mut region = vec![false; f.blocks.len()];
        let mut stack = vec![s];
        let mut rcost = 0usize;
        while let Some(x) = stack.pop() {
            region[x.index()] = true;
            for &i in f.block_insts(x) {
                rcost += match f.inst(i) {
                    InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Jump { .. } | InstData::Return { .. } => 0,
                    InstData::Call { args, .. } => 2 + f.list(*args).len() / 2,
                    _ => 1,
                };
            }
            if per_call != 0 {
                rcost += per_call * unwind_calls(f, x, decls);
            }
            stack.extend(dt.children[x.index()].iter().copied());
        }
        rcost += unrolled_cost(unrolled, |h| region[h.index()]);
        let fast = cost.saturating_sub(rcost) + 4 + f.block_params(entry).len() / 2;
        if rcost >= 3 * fast && best.as_ref().is_none_or(|b| fast < b.fast_cost) {
            best = Some(Partial { slow: s, region, fast_cost: fast, diverges: false });
        }
    }
    best
}

/// Largest body considered for cross-crate cold-tail inlining.
const COLD_TAIL_MAX: usize = 40;
/// Larger local bodies can share cold tails when several copies would
/// otherwise be made.
const SHARED_COLD_TAIL_COST: std::ops::RangeInclusive<usize> = 16..=160;

/// A partial plan for a small `f` whose entry block (no side effects)
/// branches either to its one live successor or to cold code that only it
/// reaches: a check and its panic (`fn unwrap_leaf(self) -> LeafIndex {
/// match self { Leaf(i) => i, _ => panic!(..) } }`). The message and its
/// formatting are most of the body; the caller takes the check and what
/// follows it, and calls the function itself on the cold sides (`slow` is
/// one of them, `region` all of them). [`partial_plan`] asks for a slow
/// side three times the fast one, which such a body is too small for.
/// `fast_cost` is what the caller grows by: the call it had moves to the
/// cold side.
fn cold_tail_plan(f: &Function, cost: usize, decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> Option<Partial> {
    let entry = f.entry_block()?;
    let insts = f.block_insts(entry);
    let (&term, body) = insts.split_last()?;
    if !matches!(f.inst(term), InstData::Brif { .. } | InstData::Switch { .. }) {
        return None;
    }
    if !body.iter().all(|&i| f.inst(i).is_pure() || matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))) {
        return None;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dom_tree());
    let mut targets = f.successors(entry);
    targets.sort_unstable();
    targets.dedup();
    let mut region = vec![false; f.blocks.len()];
    let mut slow = None;
    let mut rcost = 0usize;
    let mut live = 0usize;
    let mut diverges = true;
    for &s in targets.iter() {
        // A cold side: entered from the entry only, without arguments,
        // every path through it ends in a panic or a trap.
        let mut cold = s != entry && cfg.preds(s) == [entry] && f.block_params(s).is_empty();
        let mut blocks: SmallVec<[Block; 4]> = SmallVec::new();
        let mut stack: SmallVec<[Block; 4]> = SmallVec::new();
        let mut traps = true;
        stack.push(s);
        while let (true, Some(x)) = (cold, stack.pop()) {
            let succs = f.successors(x);
            cold = if succs.is_empty() { is_cold_block(f, x, decls) } else { succs.iter().all(|&t| dt.dominates(s, t)) };
            traps &= !succs.is_empty() || matches!(f.terminator(x).map(|t| f.inst(t)), Some(InstData::Trap { .. }));
            blocks.push(x);
            stack.extend(dt.children[x.index()].iter().copied());
        }
        if !cold {
            live += 1;
            continue;
        }
        diverges &= traps;
        for &x in &blocks {
            region[x.index()] = true;
            rcost += f.block_insts(x).iter().map(|&i| inst_cost(f, i)).sum::<usize>();
        }
        slow.get_or_insert(s);
    }
    rcost += unrolled_cost(unrolled, |h| region[h.index()]);
    let call = 2 + f.block_params(entry).len() / 2;
    match slow {
        Some(slow) if live == 1 && rcost > call => Some(Partial { slow, region, fast_cost: cost.saturating_sub(rcost), diverges }),
        _ => None,
    }
}

/// The out-of-line call replays the guard in a new frame.
fn replayable_cold_tail(callee: &Done) -> Option<&Partial> {
    let plan = callee.cold_tail.as_ref()?;
    let f = &callee.body;
    let (_, guard) = f.block_insts(f.entry_block()?).split_last()?;
    if f.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal)
        || !guard.iter().all(|&i| f.inst(i).is_pure() && !matches!(f.inst(i), InstData::StackAddr { .. } | InstData::VariadicStart))
    {
        return None;
    }
    Some(plan)
}

/// Use the original function as a slow path when the fast path is already
/// worth inlining and there is enough cold work to pay for keeping a body.
fn shared_cold_tail_cost(callee: &Done, sites: u32) -> Option<usize> {
    let plan = replayable_cold_tail(callee).filter(|p| p.diverges)?;
    let copied = plan.fast_cost + 4 + callee.body.sig.params.len();
    (callee.cost >= 2 * copied
        && (callee.cost - copied) * sites as usize > callee.cost + 8).then_some(copied)
}

fn direct_callees(f: &Function) -> impl Iterator<Item = FuncId> + '_ {
    f.layout_insts().filter_map(move |(_, i)| match f.inst(i) {
        InstData::Call { callee, .. } => Some(*callee),
        _ => None,
    })
}

/// Breaks recursive cycles so that small helpers inside them can still be
/// inlined (e.g. `check -> Option::map_or -> closure -> check`).
///
/// In every SCC with more than one function, the *heads* are the members
/// that can be entered from outside the cycle: called from another SCC,
/// non-`Local`, or address-taken. Calls to heads from inside their SCC are
/// recursion and are never inlined; dropping those edges and recomputing
/// SCCs lets the other members be inlined into each other and into the heads
/// (bottom-up, as for acyclic code). Returns `(scc ids, heads, call graph
/// without the dropped edges)`.
///
/// `single`: local functions with one call site, in another function,
/// and no other reference. Such a function is inlined at that site and
/// disappears, so up to `SINGLE` instructions it is not cut for its size:
/// every cycle through it goes through its caller, and is broken there.
/// (Larger ones are few, and their bodies would go through the early
/// phase a second time in the caller: on syn, 15 functions more for 1.2%
/// of the optimizer's time.)
fn break_cycles(
    nf: usize,
    succ: Vec<Vec<FuncId>>,
    sizes: &[usize],
    single: &[bool],
) -> (Vec<u32>, BitSet, Vec<Vec<FuncId>>) {
    let mut head = BitSet::new(nf);
    let mut cur = succ;
    // Members of a cycle larger than SMALL are cut (calls to them from
    // inside the cycle are never inlined); cycles left among small members
    // are cut at their largest one, until the graph is acyclic. The small
    // members of a recursive family (`drop_glue<TokenTree>` inside
    // `TokenStream::drop`) stay inlinable; inlining the big ones into each
    // other costs compile time for little.
    const SMALL: usize = 40;
    const SINGLE: usize = 250;
    {
        let scc = sccs(nf, &cur);
        let mut count = vec![0u32; nf];
        for &c in &scc {
            count[c as usize] += 1;
        }
        let big: Vec<bool> = (0..nf).map(|f| count[scc[f] as usize] > 1 && sizes[f] > SMALL && !(single[f] && sizes[f] <= SINGLE)).collect();
        for (f, &is_big) in big.iter().enumerate() {
            if is_big {
                head.insert(f);
            }
        }
        for f in 0..nf {
            cur[f].retain(|g| !(big[g.index()] && scc[g.index()] == scc[f]));
        }
    }
    for _ in 0..64 {
        let scc = sccs(nf, &cur);
        let mut count = vec![0u32; nf];
        for &c in &scc {
            count[c as usize] += 1;
        }
        if !count.iter().any(|&n| n > 1) {
            return (scc, head, cur);
        }
        let mut pick: Vec<Option<usize>> = vec![None; nf];
        for f in 0..nf {
            let c = scc[f] as usize;
            if count[c] < 2 {
                continue;
            }
            if pick[c].is_none_or(|g| sizes[f] > sizes[g] || (sizes[f] == sizes[g] && f < g)) {
                pick[c] = Some(f);
            }
        }
        for g in pick.into_iter().flatten() {
            head.insert(g);
            let c = scc[g];
            for f in 0..nf {
                if scc[f] == c {
                    cur[f].retain(|x| x.index() != g);
                }
            }
        }
    }
    let scc = sccs(nf, &cur);
    (scc, head, cur)
}

/// Tarjan's SCC algorithm (iterative). Returns the SCC id of each node.
fn sccs(n: usize, succ: &[Vec<FuncId>]) -> Vec<u32> {
    let mut index = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut comp = vec![u32::MAX; n];
    let mut next_index = 0u32;
    let mut next_comp = 0u32;
    let mut call: Vec<(usize, usize)> = Vec::new();
    for root in 0..n {
        if index[root] != u32::MAX {
            continue;
        }
        call.push((root, 0));
        while let Some(&mut (v, ref mut ei)) = call.last_mut() {
            if *ei == 0 && index[v] == u32::MAX {
                index[v] = next_index;
                low[v] = next_index;
                next_index += 1;
                stack.push(v);
                on_stack[v] = true;
            }
            if *ei < succ[v].len() {
                let w = succ[v][*ei].index();
                *ei += 1;
                if index[w] == u32::MAX {
                    call.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            // Done with v.
            call.pop();
            if let Some(&(p, _)) = call.last() {
                low[p] = low[p].min(low[v]);
            }
            if low[v] == index[v] {
                loop {
                    let w = stack.pop().unwrap();
                    on_stack[w] = false;
                    comp[w] = next_comp;
                    if w == v {
                        break;
                    }
                }
                next_comp += 1;
            }
        }
    }
    comp
}

/// How freely bodies that other callers share are copied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InlinePolicy {
    #[default]
    Default,
    /// At O3 outside loops, a copy of a body that stays in the module for
    /// other callers is limited by what survives of it once the caller has
    /// specialized it (`SHARED_THRESHOLD`); above that the call takes the
    /// body's fast side ([`partial_plan`]) or stays. For one of several
    /// modules of a crate: most of what it inlines is compiled again by the
    /// others. Nothing in a whole program, or with `WHIZZLER_INLINE_THRESHOLD`.
    ShareCallees,
    /// `-Copt-level=s`: the O2 pipeline with a lower threshold for callees
    /// shared by more than [`SIZE_FEW_SITES`] call sites
    /// ([`SIZE_THRESHOLD`]), none of the larger copies taken for a result
    /// the caller drops at once, and no frameless fast paths (`fastpath`).
    Size,
    /// `-Copt-level=z`: as [`InlinePolicy::Size`] with
    /// [`MIN_SIZE_THRESHOLD`], and no bonus for calls in loops.
    MinSize,
}

impl InlinePolicy {
    /// 0 for speed, 1 for `Size`, 2 for `MinSize`.
    pub fn size_level(self) -> u8 {
        match self {
            InlinePolicy::Default | InlinePolicy::ShareCallees => 0,
            InlinePolicy::Size => 1,
            InlinePolicy::MinSize => 2,
        }
    }
}

pub fn optimize_module_with_inlining(m: &mut Module, level: OptLevel) {
    optimize_module_hooked(m, level, None)
}

/// [`optimize_module_with_inlining`]; `after_inline` is given the module
/// between the two phases: every body inlined into, through the early
/// pipeline and marked [`Function::pre_opt`], the unreferenced local
/// functions removed. That is what a library writes for the whole-program
/// mode: the executable's optimizer does not redo that work.
pub fn optimize_module_hooked(m: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>) {
    optimize_module_staged(m, level, after_inline, false, InlinePolicy::Default)
}

/// [`optimize_module_hooked`] under `policy`; with `stop_after_hook`, returns once
/// `after_inline` has seen the module: the late pipeline is left to
/// whoever compiles the module the hook wrote (its bodies stay marked
/// [`Function::pre_opt`]).
pub fn optimize_module_staged(m: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>, stop_after_hook: bool, policy: InlinePolicy) {
    let nf = m.decls.funcs.len();
    m.bodies.resize_with(nf, || None);
    // In a whole program, most of what the libraries define for other
    // programs is not reached. It goes before the call graph is built: a
    // function whose other callers are all unreached has one call site,
    // moves into its caller and disappears (realworld's merged module:
    // `__text` -0.2%), and what only unreached code calls from outside a
    // recursive family, or takes the address of, is not held back by it.
    // (The module is then the one its reader would have made by leaving
    // those bodies out.)
    let keep_dead = std::env::var_os("WHIZZLER_OPT_DEAD_FUNCTIONS").is_some();
    if m.decls.whole_program && !keep_dead {
        remove_dead_functions(m);
    }
    // Indirect calls of known functions become direct calls before the
    // call graph is built, so that they are edges of it: the scheduler then
    // finishes the callee first. (Done per function at its turn, such a
    // call was inlined or not depending on which thread was faster.)
    // The call graph, built in the same walk over the bodies (one walk:
    // this part runs on one thread).
    let mut succ: Vec<Vec<FuncId>> = vec![Vec::new(); nf];
    let mut call_sites = vec![0u32; nf];
    let mut addr_taken = BitSet::new(nf);
    {
        let defined_count = m.bodies.iter().filter(|b| b.is_some()).count();
        let scan_threads = whizzler_ir::threads::limit().min(defined_count / 32 + 1);
        let decls = &m.decls;
        if scan_threads <= 1 {
            for id in 0..nf {
                match m.bodies[id].as_mut() {
                    Some(f) => devirtualize(f, decls),
                    None => continue,
                }
                let f = m.bodies[id].as_ref().unwrap();
                for (_, i) in f.layout_insts() {
                    match f.inst(i) {
                        InstData::Call { callee, .. } => {
                            call_sites[callee.index()] += 1;
                            if m.bodies[callee.index()].is_some() && !succ[id].contains(callee) {
                                succ[id].push(*callee);
                            }
                        }
                        InstData::SymbolAddr { sym: Symbol::Func(g), .. } => {
                            addr_taken.insert(g.index());
                        }
                        _ => {}
                    }
                }
            }
        } else {
            let has_body: Vec<bool> = m.bodies.iter().map(Option::is_some).collect();
            let slots: Vec<Mutex<Option<(usize, &mut Function)>>> = m
                .bodies
                .iter_mut()
                .enumerate()
                .filter_map(|(id, b)| b.as_mut().map(|f| Mutex::new(Some((id, f)))))
                .collect();
            let ns = slots.len();
            let results: Vec<Mutex<Option<(usize, Vec<FuncId>, Vec<FuncId>, Vec<usize>)>>> =
                (0..ns).map(|_| Mutex::new(None)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            whizzler_ir::threads::run(scan_threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = slots.get(k) else { break };
                    let (id, f) = slot.lock().unwrap().take().unwrap();
                    devirtualize(f, decls);
                    let mut f_succ: Vec<FuncId> = Vec::new();
                    let mut f_calls: Vec<FuncId> = Vec::new();
                    let mut f_addr: Vec<usize> = Vec::new();
                    for (_, i) in f.layout_insts() {
                        match *f.inst(i) {
                            InstData::Call { callee, .. } => {
                                f_calls.push(callee);
                                if has_body[callee.index()] && !f_succ.contains(&callee) {
                                    f_succ.push(callee);
                                }
                            }
                            InstData::SymbolAddr { sym: Symbol::Func(g), .. } => {
                                f_addr.push(g.index());
                            }
                            _ => {}
                        }
                    }
                    *results[k].lock().unwrap() = Some((id, f_succ, f_calls, f_addr));
                }
            });
            for r in results {
                let (id, f_succ, f_calls, f_addr) = r.into_inner().unwrap().unwrap();
                succ[id] = f_succ;
                for c in f_calls {
                    call_sites[c.index()] += 1;
                }
                for a in f_addr {
                    addr_taken.insert(a);
                }
            }
        }
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                addr_taken.insert(g.index());
            }
        }
    }
    // The functions nothing reaches any more are not optimized:
    // `remove_dead_functions` drops them after the first phase whatever
    // they have become. `WHIZZLER_OPT_DEAD_FUNCTIONS=1` optimizes them as
    // before; outside a whole program they still count in the call graph
    // (the number of call sites of a callee decides how it is inlined), so
    // the other functions come out the same either way.
    let unreferenced = if keep_dead || m.decls.whole_program {
        BitSet::new(nf)
    } else {
        // The data only they name goes now (the vtables of types the
        // program does not use, whose methods are unreached too); their
        // bodies once the call graph is settled, below.
        let (dead_f, dead_d) = unreached(m);
        whizzler_ir::remove_datas(m, &dead_d);
        dead_f
    };
    let decls = &m.decls;
    let sizes: Vec<usize> = (0..nf).map(|f| m.bodies[f].as_ref().map_or(0, |b| b.layout.iter().map(|&x| b.block_insts(x).len()).sum())).collect();
    let family = sccs(nf, &succ);
    let mut family_size = vec![0u32; nf];
    for &c in &family {
        family_size[c as usize] += 1;
    }
    let mut entry_member = BitSet::new(nf);
    for f in 0..nf {
        let in_cycle = family_size[family[f] as usize] > 1;
        if in_cycle && (decls.funcs[f].linkage != Linkage::Local || addr_taken.contains(f)) {
            entry_member.insert(f);
        }
        for &g in &succ[f] {
            if family[g.index()] != family[f] && family_size[family[g.index()] as usize] > 1 {
                entry_member.insert(g.index());
            }
        }
    }
    const WRAPPER_PROP_MAX: usize = 64;
    let propagate_wrappers = |set: &mut BitSet| {
        for _ in 0..16 {
            let mut added: SmallVec<[usize; 16]> = SmallVec::new();
            for f in set.iter() {
                if sizes[f] <= WRAPPER_PROP_MAX {
                    for &g in &succ[f] {
                        let gi = g.index();
                        let gd = &decls.funcs[gi];
                        if !set.contains(gi) && !gd.cold && !gd.noreturn && !gd.drop_glue {
                            added.push(gi);
                        }
                    }
                }
            }
            if added.is_empty() {
                break;
            }
            for g in added {
                set.insert(g);
            }
        }
    };
    // What a recursive function calls runs as often as the recursion turns.
    let mut rec_called = BitSet::new(nf);
    for f in 0..nf {
        if family_size[family[f] as usize] > 1 || succ[f].contains(&FuncId::new(f)) {
            for &g in &succ[f] {
                rec_called.insert(g.index());
            }
        }
    }
    if level >= OptLevel::O3 {
        propagate_wrappers(&mut rec_called);
    }
    let single: Vec<bool> = (0..nf)
        .map(|g| decls.funcs[g].linkage == Linkage::Local && call_sites[g] == 1 && !addr_taken.contains(g) && !succ[g].contains(&FuncId::new(g)))
        .collect();
    // Functions called from inside a loop, propagated through small
    // forwarding wrappers (e.g. trait adapters called in a loop).
    let mut loop_called = BitSet::new(nf);
    if level >= OptLevel::O3 {
        // Only functions that call at least one defined callee and can contain
        // a loop can contribute to `loop_called` (queried only on defined funcs).
        let loop_cands: Vec<usize> = (0..nf)
            .filter(|&f| {
                !unreferenced.contains(f)
                    && !succ[f].is_empty()
                    && m.bodies[f].as_ref().is_some_and(crate::util::may_have_loops)
            })
            .collect();
        let lc_threads = whizzler_ir::threads::limit().min(loop_cands.len() / 16 + 1);
        if lc_threads <= 1 {
            for f in loop_cands {
                let body = m.bodies[f].as_ref().unwrap();
                let ana = crate::util::analyses_loops(body);
                let li = ana.loop_info();
                if li.loops.is_empty() {
                    continue;
                }
                for &b in &body.layout {
                    if li.loop_depth(b) == 0 {
                        continue;
                    }
                    for &i in body.block_insts(b) {
                        if let InstData::Call { callee, .. } = *body.inst(i) {
                            loop_called.insert(callee.index());
                        }
                    }
                }
            }
        } else {
            let nc = loop_cands.len();
            let slots: Vec<Mutex<SmallVec<[usize; 8]>>> = (0..nc).map(|_| Mutex::new(SmallVec::new())).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let bodies_ref = &m.bodies;
            whizzler_ir::threads::run(lc_threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= nc {
                        break;
                    }
                    let body = bodies_ref[loop_cands[k]].as_ref().unwrap();
                    let ana = crate::util::analyses_loops(body);
                    let li = ana.loop_info();
                    if li.loops.is_empty() {
                        continue;
                    }
                    let mut hit: SmallVec<[usize; 8]> = SmallVec::new();
                    for &b in &body.layout {
                        if li.loop_depth(b) == 0 {
                            continue;
                        }
                        for &i in body.block_insts(b) {
                            if let InstData::Call { callee, .. } = *body.inst(i) {
                                hit.push(callee.index());
                            }
                        }
                    }
                    if !hit.is_empty() {
                        *slots[k].lock().unwrap() = hit;
                    }
                }
            });
            for s in slots {
                for g in s.into_inner().unwrap() {
                    loop_called.insert(g);
                }
            }
        }
        propagate_wrappers(&mut loop_called);
    }
    let (scc, head, succ) = break_cycles(nf, succ, &sizes, &single);
    // Functions whose summary is not guaranteed final when another one
    // looks at it: cycle heads (cut edges are not dependencies), members
    // of cycles that could not be broken, and address-taken functions (a
    // devirtualized `call_indirect` is not a call graph edge). Every other
    // callee a body can name while it is processed is a dependency of it
    // or of something inlined into it.
    let mut unordered = BitSet::new(nf);
    {
        let mut count = vec![0u32; nf];
        for &c in &scc {
            count[c as usize] += 1;
        }
        for f in 0..nf {
            if head.contains(f) || count[scc[f] as usize] > 1 || addr_taken.contains(f) {
                unordered.insert(f);
            }
        }
    }
    let summaries = crate::fnattr::Summaries::new(decls);
    let no_attrs = std::env::var_os("WHIZZLER_NO_FNATTR").is_some();
    let print_attrs = std::env::var_os("WHIZZLER_PRINT_FNATTR").is_some();
    let share_callees = policy == InlinePolicy::ShareCallees
        && level >= OptLevel::O3
        && !decls.whole_program
        && crate::options().inline_threshold.is_none();
    let footprint = level >= OptLevel::O3 && crate::options().inline_footprint && crate::options().inline_threshold.is_none();
    let benefit = level >= OptLevel::O3 && crate::options().inline_benefit && crate::options().inline_threshold.is_none();
    let few_limit = level >= OptLevel::O3 && crate::options().few_sites_limit;
    let few_gate = few_limit && crate::options().inline_threshold.is_none();
    let size = if level == OptLevel::O2 { policy.size_level() } else { 0 };
    let info = ModInfo { family, family_size, entry_member, scc, head, call_sites, addr_taken, rec_called, loop_called, share_callees, footprint, benefit, few_limit, few_gate, size };

    // Dependencies: callees in other SCCs.
    let mut deps = vec![0u32; nf];
    let mut rdeps: Vec<Vec<FuncId>> = vec![Vec::new(); nf];
    for f in 0..nf {
        if unreferenced.contains(f) {
            continue;
        }
        for &g in &succ[f] {
            if info.scc[g.index()] != info.scc[f] {
                deps[f] += 1;
                rdeps[g.index()].push(FuncId::new(f));
            }
        }
    }
    let todo: Vec<FuncId> = (0..nf).filter(|&i| m.bodies[i].is_some() && !unreferenced.contains(i)).map(FuncId::new).collect();
    let total_size: usize = m.bodies.iter().flatten().map(|b| b.insts.len()).sum();
    let own_work: Vec<u32> = (0..nf)
        .map(|i| match &m.bodies[i] {
            Some(b) if !unreferenced.contains(i) => {
                if b.pre_opt && deps[i] == 0 {
                    4
                } else {
                    (b.insts.len().max(1)).min(u32::MAX as usize / 2) as u32
                }
            }
            _ => 0,
        })
        .collect();

    free_later((0..nf).filter(|&i| unreferenced.contains(i)).filter_map(|i| m.bodies[i].take()).collect());
    let early_cache = whizzler_ir::body_cache::FunctionCache::open(m, "early", || level as u8 | info.size << 4);
    let inputs: Vec<Mutex<Option<Function>>> = m.bodies.iter_mut().map(|b| Mutex::new(b.take())).collect();
    let done: Vec<OnceLock<Done>> = (0..nf).map(|_| OnceLock::new()).collect();

    let refine_large_inlining = level == OptLevel::O3;
    // The cheapest body that `surviving_cost` is asked about.
    let specialize_above = if info.share_callees { SHARED_THRESHOLD } else { LARGE_CALLER_SPENT };
    let specialize_above = if info.benefit { specialize_above.min(BENEFIT_COST) } else { specialize_above };
    let process = |fid: FuncId| {
        let mut body = inputs[fid.index()].lock().unwrap().take().unwrap();
        let level = crate::capped(level, &body);
        let attrs = (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
        let cx = PassCtx { decls, level, attrs };
        let t0 = Instant::now();
        let mut out = InlineOut::default();
        let before_inline = inline_into(&mut body, fid, decls, &info, &done, level, &mut out);
        let InlineOut { mut late, repeat_capped } = out;
        let inlined = before_inline.is_some();
        crate::INLINE_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if inlined && crate::options().print_after.as_deref().is_some_and(|p| p == "inline" || p == "all") && crate::options().prints(&body.name) {
            eprintln!("; after inline\n{}", whizzler_ir::print::function_to_string(&body, Some(decls)));
        }
        // A `pre_opt` body may have come from an O1 producer, whose early
        // pipeline does not run compact.
        let early_clean = if inlined || !body.pre_opt {
            // An indirect call may become a direct one in there (the
            // closure behind a `&mut dyn FnMut` of a callee inlined above).
            let watch = level >= OptLevel::O2 && body.layout_insts().any(|(_, i)| matches!(body.inst(i), InstData::CallIndirect { .. }));
            let before: SmallVec<[FuncId; 8]> = if watch { direct_callees(&body).collect() } else { SmallVec::new() };
            let clean = run_early(&mut body, fid, &cx, info.size, early_cache.as_ref());
            if watch {
                for g in direct_callees(&body) {
                    if g != fid && info.addr_taken.contains(g.index()) && !before.contains(&g) && !late.contains(&g) {
                        late.push(g);
                    }
                }
            }
            clean
        } else {
            crate::early_clean_mask(level, decls.unwind && body.has_invoke(), false)
        };
        let t0 = crate::options().time.then(Instant::now);
        let sum = attrs.and_then(|a| crate::fnattr::summarize(&body, fid, decls, &|g| a.get(g)));
        if let Some(t0) = t0 {
            crate::FNATTR_NANOS[0].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if decls.unwind && attrs.is_some_and(|a| crate::fnattr::body_nounwind(&body, fid, decls, &|g| a.nounwind(g))) {
            summaries.set_nounwind(fid);
        }
        if let Some(s) = sum {
            summaries.set(fid, s);
            if print_attrs {
                eprintln!("fnattr {} no_write={} nocapture={:b} readonly={:b} hidden={}", body.name, s.no_write, s.nocapture, s.readonly, unordered.contains(fid.index()));
            }
        }
        // Each site of a shared callee pays its unrolled copies; few-site limits were tuned on rolled bodies.
        let shared = info.call_sites[fid.index()] > if info.few_limit { O3_FEW_SITES } else { O3_FEW_SITES_WIDE };
        let unrolled = if shared && crate::pipeline_late(level).contains(&"unroll") {
            crate::unroll::copies_cost(&body, decls, &crate::unroll::limits(level), inst_cost)
        } else {
            SmallVec::new()
        };
        let cost = callee_cost(&body, decls, unwind_call_cost(), &unrolled);
        let partial = if level >= OptLevel::O2 { partial_plan(&body, cost, decls, &unrolled) } else { None };
        let allocs = body.layout_insts().any(|(_, i)| matches!(*body.inst(i), InstData::Call { callee, .. } if crate::heapfwd::callee_is(decls, callee, "__rust_alloc")));
        let frees = body.layout_insts().any(|(_, i)| matches!(*body.inst(i), InstData::Call { callee, .. } if crate::heapfwd::callee_is(decls, callee, "__rust_dealloc")));
        let shared_cold = info.call_sites[fid.index()] >= 3
            && SHARED_COLD_TAIL_COST.contains(&cost)
            && !matches!(decls.func(fid).inline, InlineHint::Always | InlineHint::Never);
        let xcrate_cold = decls.whole_program && partial.is_none() && cost <= COLD_TAIL_MAX;
        let cold_tail = if level >= OptLevel::O2 && (shared_cold || xcrate_cold) && inline_body_eligible(decls.func(fid), &body) {
            cold_tail_plan(&body, cost, decls, &unrolled)
        } else {
            None
        };
        let predicate_path = predicate_path_cost(&body);
        let costly_to_duplicate = refine_large_inlining
            && decls.func(fid).inline == InlineHint::None
            && (2..=if info.few_limit { O3_FEW_SITES } else { O3_FEW_SITES_WIDE }).contains(&info.call_sites[fid.index()])
            && (O3_DUPLICATE_COST..=O3_FEW_THRESHOLD).contains(&cost)
            && predicate_path.is_none()
            && costly_to_duplicate(&body, decls, before_inline.is_some_and(|before| before <= cost / 2));
        let specializes = if refine_large_inlining && cost > specialize_above { specializes(&body) } else { Specializes::default() };
        let error_path = info.benefit && cost > BENEFIT_COST && returns_through_cold(&body, decls);
        let _ = done[fid.index()].set(Done { body, cost, unrolled, predicate_path, costly_to_duplicate, error_path, specializes, allocs, frees, partial, cold_tail, late, repeat_capped, early_clean });
    };

    let threads = whizzler_ir::threads::limit().min(todo.len() / 4 + 1);
    if threads <= 1 || total_size < 20_000 {
        // Sequential: process in dependency order.
        let mut deps = deps;
        let mut q: VecDeque<FuncId> = todo.iter().copied().filter(|f| deps[f.index()] == 0).collect();
        while let Some(f) = q.pop_front() {
            process(f);
            for &c in &rdeps[f.index()] {
                deps[c.index()] -= 1;
                if deps[c.index()] == 0 {
                    q.push_back(c);
                }
            }
        }
    } else {
        // Compute bottom-up critical-path weights along the condensed SCC DAG
        // so leaves on the longest chain into large callers run first instead
        // of stalling behind unrelated leaves in arbitrary FuncId order.
        let mut cp = own_work.clone();
        let mut out_deg: Vec<u32> = rdeps.iter().map(|v| v.len() as u32).collect();
        let mut rev_q: VecDeque<FuncId> = todo
            .iter()
            .copied()
            .filter(|f| out_deg[f.index()] == 0)
            .collect();
        while let Some(c) = rev_q.pop_front() {
            let c_cp = cp[c.index()];
            let c_scc = info.scc[c.index()];
            for &g in &succ[c.index()] {
                if info.scc[g.index()] != c_scc {
                    let cand = c_cp.saturating_add(own_work[g.index()]);
                    if cand > cp[g.index()] {
                        cp[g.index()] = cand;
                    }
                    let d = &mut out_deg[g.index()];
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        rev_q.push_back(g);
                    }
                }
            }
        }
        type ReadyItem = (u32, std::cmp::Reverse<usize>, FuncId);
        struct Sched {
            ready: std::collections::BinaryHeap<ReadyItem>,
            deps: Vec<u32>,
            remaining: usize,
            /// A worker panicked: the others stop instead of waiting for
            /// functions that will never become ready.
            aborted: bool,
        }
        /// Armed while a worker processes a function. If that panics (a
        /// pass bug, `WHIZZLER_VERIFY_EACH_PASS`), the function's dependents
        /// would never be released and the other workers would wait on the
        /// condvar forever; this stops them, and the scope then re-raises
        /// the panic.
        struct AbortOnPanic<'a>(&'a Mutex<Sched>, &'a Condvar);
        impl Drop for AbortOnPanic<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
                    g.aborted = true;
                    self.1.notify_all();
                }
            }
        }
        let ready: std::collections::BinaryHeap<ReadyItem> = todo
            .iter()
            .copied()
            .filter(|f| deps[f.index()] == 0)
            .map(|f| (cp[f.index()], std::cmp::Reverse(f.index()), f))
            .collect();
        let sched = Mutex::new(Sched { ready, deps, remaining: todo.len(), aborted: false });
        let cv = Condvar::new();
        /// Functions a worker takes from the queue at once, at most.
        const MAX_BATCH: usize = 8;
        /// Approximate instruction budget per batch: heavy or critical-path
        /// functions run alone so their callers unblock immediately.
        const BATCH_WORK_BUDGET: u32 = 192;
        whizzler_ir::threads::run(threads, || {
            let mut batch: Vec<FuncId> = Vec::with_capacity(MAX_BATCH);
            let mut g = sched.lock().unwrap();
            loop {
                let found = loop {
                    if g.aborted {
                        break false;
                    }
                    if let Some((_, _, first)) = g.ready.pop() {
                        let max_n = ((g.ready.len() + 1) / threads).clamp(1, MAX_BATCH);
                        batch.push(first);
                        let mut work = own_work[first.index()];
                        while batch.len() < max_n && work < BATCH_WORK_BUDGET {
                            let Some((_, _, next)) = g.ready.pop() else { break };
                            work = work.saturating_add(own_work[next.index()]);
                            batch.push(next);
                        }
                        break true;
                    }
                    if g.remaining == 0 {
                        break false;
                    }
                    g = cv.wait(g).unwrap();
                };
                drop(g);
                if !found {
                    break;
                }
                {
                    let _abort = AbortOnPanic(&sched, &cv);
                    for &f in &batch {
                        process(f);
                    }
                }
                g = sched.lock().unwrap();
                g.remaining -= batch.len();
                let mut released = 0usize;
                for f in batch.drain(..) {
                    for &c in &rdeps[f.index()] {
                        g.deps[c.index()] -= 1;
                        if g.deps[c.index()] == 0 {
                            g.ready.push((cp[c.index()], std::cmp::Reverse(c.index()), c));
                            released += 1;
                        }
                    }
                }
                // A worker waits only when the queue is empty, and
                // this one takes a function itself next: wake one
                // waiter per other function released, not all of
                // them for each function finished. Everyone at the
                // end.
                if g.remaining == 0 {
                    cv.notify_all();
                } else {
                    for _ in 1..released {
                        cv.notify_one();
                    }
                }
            }
        });
    }

    if let Some(c) = early_cache { c.publish(); }
    let mut lates: Vec<(FuncId, SmallVec<[FuncId; 2]>)> = Vec::new();
    let mut early_clean = vec![0u64; nf];
    for (i, d) in done.into_iter().enumerate() {
        if let Some(d) = d.into_inner() {
            m.bodies[i] = Some(d.body);
            early_clean[i] = d.early_clean;
            if !d.late.is_empty() {
                lates.push((FuncId::new(i), d.late));
            }
        }
    }
    if !lates.is_empty() {
        let attrs = |fid: FuncId| (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
        for &(fid, _) in &lates {
            early_clean[fid.index()] = 0;
        }
        inline_late_calls(m, &lates, level, &attrs);
    }
    remove_dead_functions(m);
    if let Some(hook) = after_inline {
        for b in m.bodies.iter_mut().flatten() {
            b.pre_opt = true;
        }
        hook(m);
        if stop_after_hook {
            return;
        }
        for b in m.bodies.iter_mut().flatten() {
            b.pre_opt = false;
        }
    }
    let devirt = crate::options().devirt;
    if level >= OptLevel::O2 && (m.decls.whole_program || devirt) && std::env::var_os("WHIZZLER_NO_IPCP").is_none() {
        let mut ipcp_touched = BitSet::new(nf);
        // The calls a known function pointer made direct, by caller.
        let mut direct: Vec<(FuncId, FuncId)> = Vec::new();
        crate::ipcp::propagate_constant_args_marked(m, &mut ipcp_touched, m.decls.whole_program, devirt, &mut direct);
        // A body that names its vtable now calls the methods directly once
        // the loads are folded: here, while such a call can still take the
        // callee's body (as the calls the early pipeline devirtualized did).
        let decls = &m.decls;
        for i in ipcp_touched.iter() {
            early_clean[i] = 0;
            let (fid, Some(f)) = (FuncId::new(i), m.bodies[i].as_mut()) else { continue };
            if !f.layout_insts().any(|(_, x)| matches!(f.inst(x), InstData::CallIndirect { .. })) {
                continue;
            }
            let before: SmallVec<[FuncId; 8]> = direct_callees(f).collect();
            run_passes(&["instcombine"], f, &PassCtx { decls, level: crate::capped(level, f), attrs: None });
            for g in direct_callees(f) {
                if !before.contains(&g) && !direct.contains(&(fid, g)) {
                    direct.push((fid, g));
                }
            }
        }
        let mut lates: Vec<(FuncId, SmallVec<[FuncId; 2]>)> = Vec::new();
        direct.sort_unstable_by_key(|&(f, g)| (f.index(), g.index()));
        direct.dedup();
        for (f, g) in direct {
            if f == g {
                continue;
            }
            match lates.last_mut() {
                Some((last, gs)) if *last == f => gs.push(g),
                _ => lates.push((f, SmallVec::from_slice(&[g]))),
            }
        }
        if !lates.is_empty() {
            let attrs = |fid: FuncId| (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
            inline_late_calls(m, &lates, level, &attrs);
        }
    }
    // The calls are final: parameters that always receive a private slot
    // of their caller become `noalias` and dereferenceable.
    if level >= OptLevel::O2 && std::env::var_os("WHIZZLER_NO_ARGFACTS").is_none() {
        crate::argfacts::run(m);
    }
    // Phase 2: the rest of the pipeline on the surviving functions. Their
    // bodies are all known now: the summaries are solved again as a whole,
    // which settles the recursive families.
    let (_, late) = crate::pipeline_indices_sized(level, size, m.decls.ptr_32);
    let decls = &m.decls;
    let t0 = Instant::now();
    let solved = if no_attrs { None } else { crate::fnattr::solve_module(&m.bodies, decls) };
    crate::FNATTR_NANOS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let has_useful_summary = |s: &crate::fnattr::Summaries, id: FuncId| {
        s.get(id) != s.abi_only(id) || (decls.unwind && s.nounwind(id))
    };
    let mut attr_changed = BitSet::new(nf);
    if !no_attrs {
        for i in 0..nf {
            let id = FuncId::new(i);
            let changed = if unordered.contains(i) {
                solved.as_ref().is_some_and(|s2| has_useful_summary(s2, id))
            } else {
                solved.as_ref().is_some_and(|s2| {
                    summaries.get(id) != s2.get(id) || (decls.unwind && summaries.nounwind(id) != s2.nounwind(id))
                })
            };
            if changed {
                attr_changed.insert(i);
            }
        }
    }
    let summaries = solved.unwrap_or(summaries);
    if print_attrs {
        for (i, b) in m.bodies.iter().enumerate() {
            if let (Some(b), Some(s)) = (b, summaries.get(FuncId::new(i))) {
                eprintln!("fnattr2 {} no_write={} nocapture={:b} readonly={:b}", b.name, s.no_write, s.nocapture, s.readonly);
            }
        }
    }
    // Callees no larger than their call (see `tiny_callees`): every call
    // of one that is left takes its body now, whatever kept the first
    // round from it.
    let tiny = if level >= OptLevel::O2 { tiny_callees(m) } else { Vec::new() };
    let any_tiny = tiny.iter().any(|t| t.is_some());
    let cache = whizzler_ir::body_cache::FunctionCache::open(m, "bodies", || {
        let attrs: Vec<_> = (0..nf).map(|i| {
            let id = FuncId::new(i);
            (summaries.get(id).map_or(0, |s| s.encode()), summaries.nounwind(id))
        }).collect();
        (level as u8 | size << 4, attrs)
    });
    let mut bodies: Vec<(FuncId, &mut Function)> = m.bodies.iter_mut().enumerate().filter_map(|(i, b)| b.as_mut().map(|b| (FuncId::new(i), b))).collect();
    let total: usize = bodies.iter().map(|(_, b)| b.insts.len()).sum();
    let threads = whizzler_ir::threads::limit().min(bodies.len() / 4 + 1);
    // Every summary is final now.
    let attrs = (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: None });
    let cx = PassCtx { decls, level, attrs };
    let attrs_mask = crate::attrs_pass_mask();
    let finish = |fid: FuncId, f: &mut Function| {
        let mut clean = early_clean[fid.index()];
        if any_tiny && inline_tiny(f, fid, decls, &tiny) {
            run_passes(TINY_CLEANUP, f, &cx);
            clean = 0;
        }
        let key = cache.as_ref().and_then(|c| c.key(f, decls));
        if let (Some(c), Some(k)) = (&cache, key)
            && let Some(saved) = c.restore(fid, k) {
            *f = saved;
            return;
        }
        if clean & attrs_mask != 0
            && direct_callees(f).any(|g| attr_changed.contains(g.index()) || (g == fid && has_useful_summary(&summaries, fid)))
        {
            clean &= !attrs_mask;
        }
        if f.opt_cap != 0 {
            let lv = crate::capped(level, f);
            let (_, late) = crate::pipeline_indices_sized(lv, if lv == level { size } else { 0 }, cx.decls.ptr_32);
            crate::run_pass_indices_with_clean(late.iter().copied(), f, &PassCtx { level: lv, ..cx }, clean);
        } else {
            crate::run_pass_indices_with_clean(late.iter().copied(), f, &cx, clean);
        }
        if let (Some(c), Some(k)) = (&cache, key) {
            c.record(fid, k, f);
        }
    };
    if threads <= 1 || total < 20_000 {
        for (fid, b) in bodies {
            finish(fid, b);
        }
    } else {
        // Largest first for load balance; workers pull from a shared index.
        bodies.sort_by_key(|(_, b)| std::cmp::Reverse(b.insts.len()));
        let slots: Vec<Mutex<Option<(FuncId, &mut Function)>>> = bodies.into_iter().map(|b| Mutex::new(Some(b))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        whizzler_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                let (fid, f) = slot.lock().unwrap().take().unwrap();
                finish(fid, f);
            }
        });
    }
    if let Some(c) = cache {
        c.publish();
    }
    if any_tiny {
        // The tiny functions whose calls are all gone.
        remove_dead_functions(m);
    }
}

/// Largest body, over the cost of the call it replaces, that
/// [`inline_tiny`] takes at any number of call sites: the two instructions
/// a constant result or argument costs (`Token::display`: the address and
/// length of a string; `Token::peek`: `peek_keyword(cursor, "fn")`).
const TINY_SLACK: usize = 2;
/// Largest body it takes when the function disappears with its last
/// call (a local one here, an exported one in the linker, unless another
/// crate uses it), and what a function costs besides its body, in
/// instructions (a symbol with its name, an unwind entry, alignment: 106
/// bytes each in syn): the call sites together may grow by that much plus
/// the body.
const TINY_MAX: usize = 24;
const TINY_FUNCTION: usize = 24;
/// Tiny bodies inlined into each other at one call site, at most.
const TINY_DEPTH: u8 = 4;
/// What follows [`inline_tiny`] in a function it changed: the blocks it
/// split are merged again; the late phase does the rest (running
/// `instcombine cse dce` here as well costs 2% of the optimizer's time on
/// syn and changes nothing).
const TINY_CLEANUP: &[&str] = &["cfg_simplify"];

/// The bodies that cost about what a call of them does (a constant, a
/// field, a forwarded call), by function. The first round leaves calls of
/// such functions behind: in cold blocks, between members of a recursive
/// family, and wherever the callee became known only after it (a function
/// pointer argument of a callee inlined there: the `peek` and `display`
/// of every token type in `Lookahead1::peek`). Out of line, each one
/// costs its call sites what its body would, plus a function, a symbol
/// and an unwind entry.
fn tiny_callees(m: &Module) -> Vec<Option<Function>> {
    let nf = m.decls.funcs.len();
    // Direct call sites; `u32::MAX` for a function whose address is taken
    // (it stays, whatever happens to its calls).
    let mut sites = vec![0u32; nf];
    for b in m.bodies.iter().flatten() {
        for (_, i) in b.layout_insts() {
            match b.inst(i) {
                InstData::Call { callee, .. } => sites[callee.index()] = sites[callee.index()].saturating_add(1),
                InstData::SymbolAddr { sym: Symbol::Func(g), .. } => sites[g.index()] = u32::MAX,
                _ => {}
            }
        }
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                sites[g.index()] = u32::MAX;
            }
        }
    }
    m.bodies
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let b = b.as_ref()?;
            let d = &m.decls.funcs[i];
            let entry = b.entry_block()?;
            if d.inline == InlineHint::Never || b.sig.variadic_from.is_some() || b.sig != d.sig {
                return None;
            }
            // A call of these marks its block as cold.
            if d.cold || d.noreturn {
                return None;
            }
            // Nothing larger is ever looked at.
            if b.layout.len() > 4 || b.layout.iter().map(|&x| b.block_insts(x).len()).sum::<usize>() > 2 * TINY_MAX {
                return None;
            }
            if direct_callees(b).any(|g| g.index() == i) {
                return None;
            }
            let call = 2 + b.block_params(entry).len() / 2;
            let cost = inline_cost(b);
            let vanishes = sites[i] != u32::MAX;
            let fits = cost <= call + TINY_SLACK
                || (vanishes && cost <= TINY_MAX && (cost - call) * sites[i] as usize <= cost + TINY_FUNCTION);
            fits.then(|| b.clone())
        })
        .collect()
}

/// Inlines every call of a [`tiny_callees`] body in `f`. Returns whether
/// `f` changed.
fn inline_tiny(f: &mut Function, fid: FuncId, decls: &ModuleDecls, tiny: &[Option<Function>]) -> bool {
    inline_calls_of(f, decls, TINY_DEPTH, false, false, &|g, _| if g != fid { tiny.get(g.index()).and_then(|t| t.as_ref()) } else { None })
}

/// Largest callee [`inline_late_calls`] takes. These calls are found after
/// the first round, when the growth of their caller is no longer weighed:
/// a key comparison or a hasher (carnet: 9 in 10 of the 428 callees cost
/// less), not a parser (at the O2 threshold of 45, syn's `__text` grows by
/// 0.6% for no cycle).
const LATE_THRESHOLD: usize = 30;
/// Largest callee it takes at a call inside a loop of the caller: the key
/// comparison of a hash table runs once per candidate bucket of the probe
/// loop, the hasher once per element of a table that grows. hashbrown's
/// `find::{closure}` costs 36 for an enum of two indices (loro's
/// `ArenaIndex`), 45 for an `Arc` compared by content, 54 for loro's
/// `ContainerID`; out of line, its environment (the key, the table) also
/// lives in the caller's frame.
const LATE_LOOP_THRESHOLD: usize = 60;
/// What follows in a function that took such a body: the closure's
/// environment, a stack slot of pointers, is promoted and the loads through
/// it fold. The late phase does the rest (the whole early pipeline again
/// here costs carnet's whole-program step a fifth of its time for the same
/// code).
const LATE_CLEANUP: &[&str] = &["cfg_simplify", "sroa", "instcombine", "cse", "dce", "cfg_simplify"];

/// The first round judges the direct calls a function has when its turn
/// comes. A call through a pointer that only the early pipeline resolves is
/// left behind as a direct call nothing looks at again: hashbrown's
/// `find_inner(hash, eq: &mut dyn FnMut(usize) -> bool)`, inlined into every
/// `find`, calls the key comparison of that lookup through the closure's
/// vtable, once per candidate bucket. `lates` holds, by function, the
/// callees of such calls: the ones its own early pipeline resolved, and the
/// ones of the bodies inlined into it (`find` itself is inlined, call
/// included, wherever it is used). A callee like that was not a call graph
/// edge of its caller, so its body was not known to be final at that point
/// (it would have been taken or not depending on which thread was faster).
/// Here every body is final: the small ones among these callees are inlined
/// outside cold blocks, from a copy taken before any body changes, and the
/// functions that took one are cleaned up (`LATE_CLEANUP`).
fn inline_late_calls<'a>(m: &mut Module, lates: &[(FuncId, SmallVec<[FuncId; 2]>)], level: OptLevel, attrs: &(dyn Fn(FuncId) -> Option<crate::fnattr::AttrView<'a>> + Sync)) {
    // By callee: its body, and whether only its calls in a loop take it.
    let mut bodies: FxHashMap<FuncId, (Function, bool)> = FxHashMap::default();
    for &g in lates.iter().flat_map(|(_, gs)| gs.iter()) {
        if bodies.contains_key(&g) {
            continue;
        }
        let d = m.decls.func(g);
        let Some(b) = m.bodies[g.index()].as_ref() else { continue };
        if !matches!(d.linkage, Linkage::Local | Linkage::Hidden)
            || d.inline == InlineHint::Never
            || d.cold
            || d.noreturn
            || b.sig.variadic_from.is_some()
            || b.sig != d.sig
            || b.entry_block().is_none()
        {
            continue;
        }
        if direct_callees(b).any(|c| c == g) {
            continue;
        }
        let hint = if d.inline == InlineHint::Hint { 2 } else { 1 };
        let cost = inline_cost(b);
        // (The bodies that cost what their call does are left to
        // `inline_tiny`, which needs no cleanup after them.)
        let call = 2 + b.block_params(b.entry_block().unwrap()).len() / 2;
        if d.inline == InlineHint::Always || (cost > call + TINY_SLACK && cost <= hint * LATE_THRESHOLD) {
            bodies.insert(g, (b.clone(), false));
        } else if cost > call + TINY_SLACK
            && (cost <= hint * LATE_LOOP_THRESHOLD
                || (cost <= 8 * LATE_LOOP_THRESHOLD && predicate_path_cost(b).is_some_and(|path| path <= hint * LATE_LOOP_THRESHOLD))) {
            bodies.insert(g, (b.clone(), true));
        }
    }
    if bodies.is_empty() {
        return;
    }
    let decls = &m.decls;
    let by_caller: FxHashMap<FuncId, &[FuncId]> = lates.iter().map(|(f, gs)| (*f, &gs[..])).collect();
    let work: Vec<(FuncId, &[FuncId], &mut Function)> = m
        .bodies
        .iter_mut()
        .enumerate()
        .filter_map(|(i, b)| {
            let (fid, f) = (FuncId::new(i), b.as_mut()?);
            let gs = *by_caller.get(&fid)?;
            let any = direct_callees(f).any(|g| g != fid && gs.contains(&g) && bodies.contains_key(&g));
            any.then_some((fid, gs, f))
        })
        .collect();
    let one = |(fid, gs, f): (FuncId, &[FuncId], &mut Function)| {
        let body_of = |g: FuncId, looped: bool| if g != fid && gs.contains(&g) { bodies.get(&g).filter(|(_, loop_only)| looped || !loop_only).map(|(b, _)| b) } else { None };
        if inline_calls_of(f, decls, 0, true, true, &body_of) {
            let lv = crate::capped(level, f);
            run_passes(LATE_CLEANUP, f, &PassCtx { decls, level: lv, attrs: attrs(fid) });
        }
    };
    let threads = whizzler_ir::threads::limit().min(work.len() / 8 + 1);
    if threads <= 1 {
        work.into_iter().for_each(one);
    } else {
        let slots: Vec<_> = work.into_iter().map(|w| Mutex::new(Some(w))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        whizzler_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                one(slot.lock().unwrap().take().unwrap());
            }
        });
    }
}

/// Inlines every call in `f` of a function `body_of` gives a body for (and,
/// up to `max_depth` levels, such calls in the inlined bodies), except in
/// cold blocks when `skip_cold`. Returns whether `f` changed.
fn inline_calls_of<'a>(f: &mut Function, decls: &ModuleDecls, max_depth: u8, skip_cold: bool, loops: bool, body_of: &dyn Fn(FuncId, bool) -> Option<&'a Function>) -> bool {
    if !direct_callees(f).any(|g| body_of(g, loops).is_some()) {
        return false;
    }
    // Which blocks are in a loop of `f`, when the caller asks (`loops`).
    let mut in_loop: Vec<bool> = if loops && crate::util::may_have_loops(f) {
        let ana = crate::util::analyses_loops(f);
        (0..f.blocks.len()).map(|b| ana.loop_info().loop_depth(Block::new(b)) > 0).collect()
    } else {
        Vec::new()
    };
    let mut after: FxHashMap<Block, SmallVec<[Block; 4]>> = FxHashMap::default();
    let mut work: Vec<(Block, u8)> = f.layout.iter().rev().map(|&b| (b, 0)).collect();
    let mut count = 0usize;
    while let Some((b, depth)) = work.pop() {
        if skip_cold && is_cold_block(f, b, decls) {
            continue;
        }
        let looped = in_loop.get(b.index()).copied().unwrap_or(false);
        let pick = f.block_insts(b).iter().enumerate().find_map(|(pos, &i)| match *f.inst(i) {
            InstData::Call { callee, args } => {
                body_of(callee, looped).filter(|body| call_matches_signature(f, i, args, &body.sig)).map(|body| (pos, i, body))
            }
            _ => None,
        });
        let Some((pos, call, body)) = pick else { continue };
        let (mut blocks, cont) = inline_call_with_partial(f, b, pos, call, body, None, Some(decls));
        if !in_loop.is_empty() {
            // The body runs as often as its call did.
            in_loop.resize(f.blocks.len(), looped);
        }
        work.push((cont, depth));
        if depth < max_depth {
            work.extend(blocks.iter().rev().map(|&nb| (nb, depth + 1)));
        }
        blocks.push(cont);
        after.entry(b).or_default().extend(blocks);
        count += 1;
        if count > 10_000 {
            break;
        }
    }
    if count == 0 {
        return false;
    }
    // Inlined blocks follow their call site.
    let mut layout = Vec::with_capacity(f.blocks.len());
    let mut stack: Vec<Block> = Vec::new();
    for &b in f.layout.iter() {
        stack.push(b);
        while let Some(x) = stack.pop() {
            layout.push(x);
            if let Some(list) = after.get(&x) {
                stack.extend(list.iter().rev().copied());
            }
        }
    }
    f.layout = layout;
    if decls.unwind {
        whizzler_ir::unwind::split_unwind_edges(f);
    }
    true
}

/// The bottom-up worker has finished inlining. Its early passes read the
/// resulting IR, declarations, and the summaries visible to this caller.
/// Recheck the summaries actually queried by the previous evaluation.
fn run_early(body: &mut Function, fid: FuncId, cx: &PassCtx, size: u8, cache: Option<&whizzler_ir::body_cache::FunctionCache>) -> u64 {
    let (early, _) = crate::pipeline_indices_sized(cx.level, size, cx.decls.ptr_32);
    let run = |f: &mut Function| crate::run_pass_indices_with_clean(early.iter().copied(), f, cx, 0);
    let Some((cache, key)) = cache.and_then(|c| c.key(body, cx.decls).map(|key| (c, key))) else {
        return run(body);
    };
    let facts = |id| {
        cx.attrs.map_or((0, false), |a| (a.get(id).map_or(0, |s| s.encode()), a.nounwind(id)))
    };
    type Queries = Vec<(FuncId, (u64, bool))>;
    if let Some((queries, saved)) = cache.restore::<(Queries, Function)>(fid, key)
        && queries.iter().all(|&(id, before)| facts(id) == before) {
        *body = saved;
        return crate::early_clean_mask(cx.level, cx.decls.unwind && body.has_invoke(), true);
    }
    let (clean, ids) = crate::fnattr::track_queries(|| run(body));
    let queries: Queries = ids.into_iter().map(|id| (id, facts(id))).collect();
    cache.record(fid, key, &(queries, &*body));
    clean
}

/// `call_indirect` of `symbol_addr @f` with a matching signature becomes a
/// direct call (so it can be inlined).
pub fn devirtualize(f: &mut Function, decls: &ModuleDecls) {
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            if let InstData::CallIndirect { sig, callee, args } = *f.inst(i)
                && let Some(&InstData::SymbolAddr { sym: Symbol::Func(g), offset: 0 }) = f.value_inst_data(callee)
                && g.index() < decls.funcs.len()
                && decls.func(g).sig == f.sigs[sig.index()]
            {
                f.insts[i.index()] = InstData::Call { callee: g, args };
            }
        }
    }
}

/// A call site that runs in at most one call of its function out of
/// `1 << RARE_SHIFT` (as [`rare_blocks`] estimates it) takes callees up
/// to `O2_THRESHOLD` only, the O2 threshold: what an inlined body saves
/// there is that much less often, what it costs in size is the same.
const RARE_SHIFT: u32 = 3;
const O2_THRESHOLD: usize = 45;
/// Under `-Copt-level=s` and `z`, a callee with at most this many call
/// sites keeps the O2 threshold: two copies of a body hardly cost more
/// than the function, and taking it is what lets the callers' constants
/// and unused results delete paths (a `cdylib` whose exports parse a few
/// numbers: 4,926 bytes of wasm32 with this, 27,185 without, the parsing
/// helpers out of line keeping `fmt` and the allocator alive).
const SIZE_FEW_SITES: u32 = 2;
/// The O2 threshold under [`InlinePolicy::Size`] (`-Copt-level=s`), for
/// callees with more than [`SIZE_FEW_SITES`] call sites.
const SIZE_THRESHOLD: usize = 20;
/// The O2 threshold under [`InlinePolicy::MinSize`] (`-Copt-level=z`), for
/// callees with more than [`SIZE_FEW_SITES`] call sites. Measured on
/// wasm32-wasip1 (code section), with `SIZE_FEW_SITES` at 2: the 17
/// programs of `tests/run_wasm.sh` total 1,170,964 bytes at the O2
/// threshold, 1,161,838 at 6, 1,163,265 at 10, 1,169,679 at 14; a
/// serde_json program linked whole (`lto = true`) has 148,604 at the O2
/// threshold, 134,226 at 6 and 135,782 at 10 (4 sites at 10: 1,164,282 and
/// 140,223).
const MIN_SIZE_THRESHOLD: usize = 6;

/// The blocks of `f` that run in at most one call of `f` out of
/// `1 << RARE_SHIFT`, by a static estimate: every `switch` (a `match` on
/// an enum, a `?`, an `if let`) divides the calls that reach it evenly
/// among its targets that are not cold; a block reached several ways
/// takes the most frequent one; a two-way `brif` (a comparison: bounds,
/// emptiness, a flag) does not divide. So the estimate only says "rare"
/// of code behind three enum tests, or behind an arm of a wide `match`:
/// the tail of a long parser (`parse_stmt` past its third `?`), the arms
/// of `Item::fmt`. Back edges are ignored (calls inside loops keep their
/// threshold anyway). Empty when no block is rare.
/// Classify blocks by static execution frequency from `switch` splits:
/// `2` = at most `1 / (1 << RARE_SHIFT)` (1/8) of calls,
/// `1` = at most `1 / (1 << (RARE_SHIFT - 1))` (1/4) of calls,
/// `0` = more frequent.
fn rare_blocks(f: &Function, decls: &ModuleDecls) -> Vec<u8> {
    const ONE: u32 = 1 << 16;
    let is_switch = |b: Block| matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Switch { .. }));
    let Some(entry) = f.entry_block() else { return Vec::new() };
    if !f.layout.iter().any(|&b| is_switch(b)) {
        return Vec::new();
    }
    // Reverse postorder.
    let n = f.blocks.len();
    let mut seen = vec![false; n];
    let mut post: Vec<Block> = Vec::with_capacity(f.layout.len());
    let mut stack: Vec<(Block, SmallVec<[Block; 2]>, usize)> = vec![(entry, f.successors(entry), 0)];
    seen[entry.index()] = true;
    while let Some((b, succs, k)) = stack.last_mut() {
        if let Some(&s) = succs.get(*k) {
            *k += 1;
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push((s, f.successors(s), 0));
            }
        } else {
            post.push(*b);
            stack.pop();
        }
    }
    let mut order = vec![u32::MAX; n];
    for (k, &b) in post.iter().rev().enumerate() {
        order[b.index()] = k as u32;
    }
    let mut freq = vec![0u32; n];
    freq[entry.index()] = ONE;
    for &b in post.iter().rev() {
        let unwind = match f.terminator(b).map(|t| f.inst(t)) {
            Some(InstData::Invoke { unwind, .. }) => Some(unwind.block),
            _ => None,
        };
        let succs = f.successors(b);
        let mut live: SmallVec<[Block; 4]> = succs.iter().copied().filter(|&s| Some(s) != unwind && !is_cold_block(f, s, decls)).collect();
        live.sort_unstable();
        live.dedup();
        let share = if is_switch(b) { freq[b.index()] / live.len().max(1) as u32 } else { freq[b.index()] };
        for &s in &live {
            if order[s.index()] > order[b.index()] {
                freq[s.index()] = freq[s.index()].max(share);
            }
        }
    }
    let rare: Vec<u8> = freq
        .iter()
        .map(|&x| {
            if x <= ONE >> RARE_SHIFT {
                2
            } else if x <= ONE >> (RARE_SHIFT - 1) {
                1
            } else {
                0
            }
        })
        .collect();
    // (Blocks out of the layout have no frequency.)
    if f.layout.iter().any(|&b| rare[b.index()] != 0) { rare } else { Vec::new() }
}

/// A caller that has grown past `BIG_CALLER` (its own code and what it
/// has taken so far) has tighter limits at sites outside loops. The call
/// overhead is a small part of the work around the site. The tighter limit
/// for allocating callees also avoids copying a whole allocation-heavy
/// operation, such as an insertion, into each caller.
///
/// Not when the caller is what a loop runs:
/// * a member of a recursive family (a recursive-descent parser: the
///   recursion is its loop, `peek`/`parse::<Token>` its hot helpers);
/// * a function called by a recursive one (`ModInfo::rec_called`; syn's
///   `BinOp::parse`, 28 `peek`s in a row, once per operand of every
///   expression);
/// * a local function with one call site, up to `BIG_SINGLE_CALLER`: it
///   moves into its caller, and nothing here says how deep in loops.
///
/// And not when the callee holds one end of an allocation (see
/// [`ends_meet`]) and costs no more than `BIG_CALLER_MEET`, what a callee
/// without a hint may cost anywhere: a constructor or a `clone` is that
/// small, and what an `#[inline]` hint lets in above it is a whole
/// operation that allocates on the way (`BTreeMap::insert`, 174, copied
/// to 655 places of carnet's crates). carnet's perf bench: `__text`
/// -0.5% for as many instructions, as on synbench and realworld.
/// Callees with one call site and `Always` ones are taken
/// as before; a callee turned down is still taken for its fast side
/// (`partial_plan`) when that fits.
const BIG_CALLER: usize = 150;
/// In a whole program, a library's body looks again at the calls its own
/// crate could not judge: the callee is a plain function of another crate
/// (not generic, not `#[inline]`), a declaration until the modules were
/// merged ([`ModuleDecls::from_another_module`]). It takes the ones up to
/// this cost, and of a larger one the fast side when that fits: its
/// [`partial_plan`], or the check in front of a panic ([`cold_tail_plan`]).
/// generic_btree's `ArenaIndex::unwrap_leaf` (a tag test, 14 with its
/// panic) is called from 1 100 places of loro's B-trees, once or twice per
/// node visited. Fat LTO inlines such calls like any other; the limit is
/// low here because every copy of the call that the crate's inliner made
/// takes the body (at 20, syn's code grows by 4% with proc_macro2's
/// functions; at 8, by 64 bytes). `WHIZZLER_XCRATE_INLINE` overrides it
/// (0: none).
const XCRATE_THRESHOLD: usize = 8;

const BIG_CALLER_THRESHOLD: usize = 45;
const BIG_PLAIN_CALLER_THRESHOLD: usize = 180;
const BIG_SINGLE_CALLER: usize = 500;
const BIG_CALLER_MEET: usize = 110;

/// What [`BIG_CALLER`] needs to know of the caller.
struct CallerInfo {
    /// The rule can apply: not recursive, not called by a recursive
    /// function (see [`BIG_CALLER`]).
    settled: bool,
    /// A local function with one call site.
    single: bool,
    /// Calls `__rust_alloc`, itself or in a callee's body.
    allocs: bool,
}

fn caller_info(f: &Function, fid: FuncId, decls: &ModuleDecls, info: &ModInfo, done: &[OnceLock<Done>], orig: &[FuncId]) -> CallerInfo {
    let recursive = info.family_size[info.family[fid.index()] as usize] > 1 || direct_callees(f).any(|g| g == fid);
    let single = decls.func(fid).linkage == Linkage::Local && info.call_sites[fid.index()] == 1 && !info.addr_taken.contains(fid.index());
    // Every block: the ones inlined so far are not in the layout yet. Only
    // the callees `f` waited for are looked at (`orig`, its direct callees
    // in other SCCs before inlining): a callee an inlined body or a
    // devirtualized call brought may or may not be done by now, depending
    // on the workers' timing.
    let allocs = f.blocks.iter().flat_map(|b| b.insts.iter()).any(|&i| match *f.inst(i) {
        InstData::Call { callee: g, .. } => {
            crate::heapfwd::callee_is(decls, g, "__rust_alloc")
                || (info.scc[g.index()] != info.scc[fid.index()] && !info.head.contains(g.index()) && orig.binary_search(&g).is_ok() && done.get(g.index()).and_then(|d| d.get()).is_some_and(|d| d.allocs))
        }
        _ => false,
    });
    CallerInfo { settled: !recursive && !info.rec_called.contains(fid.index()), single, allocs }
}

/// Inlining `callee` may bring an allocation and its release into one
/// function, where `heap2stack` and `heapfwd` remove both: the callee
/// allocates (a constructor, a `clone`), or it frees and the caller
/// allocates (the drop glue of what the caller built). syn's `peek` makes
/// an `Ident` to compare and drop it: out of line, each one is a `malloc`
/// and a `free`.
fn ends_meet(callee: &Done, caller: &CallerInfo) -> bool {
    callee.allocs || (callee.frees && caller.allocs)
}

#[inline]
fn is_cold_block(f: &Function, b: Block, decls: &ModuleDecls) -> bool {
    if f.blocks[b.index()].cold {
        return true;
    }
    let insts = f.block_insts(b);
    if let Some(InstData::Trap { .. }) = insts.last().map(|&i| f.inst(i)) { return true }
    insts.iter().any(|&i| match f.inst(i) {
        InstData::Call { callee, .. } => {
            let d = decls.func(*callee);
            d.noreturn || d.cold
        }
        _ => false,
    })
}

fn inline_body_eligible(d: &FuncDecl, body: &Function) -> bool {
    d.inline != InlineHint::Never && body.sig.variadic_from.is_none() && body.sig == d.sig && body.entry_block().is_some()
}

/// Whether the call `i` passes what `sig` takes and expects what it
/// returns. Not always so: a runtime helper declared with the IR's types
/// (`__udivti3(i128, i128) -> i128`) can meet a definition with the C
/// ABI's `sret` pointer instead (compiler_builtins on wasm32; the linker
/// matches the two, and a copy of the body would read parameters the call
/// does not pass). The frontend no longer emits that call on wasm32; this
/// stays for IR from elsewhere.
fn call_matches_signature(f: &Function, i: Inst, args: ValueList, sig: &Signature) -> bool {
    let args = f.list(args);
    args.len() == sig.params.len()
        && args.iter().zip(&sig.params).all(|(&a, p)| f.value_type(a) == p.ty)
        && f.inst_results(i).count() == sig.returns.len()
        && f.inst_results(i).zip(&sig.returns).all(|(r, p)| f.value_type(r) == p.ty)
}

/// Common eligibility for full inlining and every partial plan.
fn inline_candidate<'a>(
    caller: FuncId,
    callee: FuncId,
    d: &FuncDecl,
    info: &ModInfo,
    done: &'a [OnceLock<Done>],
    loop_depth: u32,
) -> Option<&'a Done> {
    if callee == caller || info.head.contains(callee.index()) || info.scc[callee.index()] == info.scc[caller.index()] {
        return None;
    }
    let fam = info.family[callee.index()];
    if fam == info.family[caller.index()] && info.family_size[fam as usize] > 1 && loop_depth == 0 && info.entry_member.contains(callee.index()) {
        return None;
    }
    let cd = done.get(callee.index())?.get()?;
    inline_body_eligible(d, &cd.body).then_some(cd)
}

#[allow(clippy::too_many_arguments)]
fn should_inline(
    caller: FuncId,
    callee: FuncId,
    decls: &ModuleDecls,
    info: &ModInfo,
    cd: &Done,
    level: OptLevel,
    caller_orig_size: usize,
    cold_site: bool,
    loop_depth: u32,
    nconst_args: usize,
    consts: &[(usize, u128)],
    pruned_only: bool,
    dropped: bool,
) -> Option<(usize, bool)> {
    let d = decls.func(callee);
    if d.inline == InlineHint::Always && !pruned_only {
        return Some((cd.cost, false));
    }
    if cold_site || d.cold || d.noreturn {
        return None;
    }
    let in_loop_caller = loop_depth > 0 || info.loop_called.contains(caller.index());
    let rec_caller = info.family_size[info.family[caller.index()] as usize] > 1 || info.rec_called.contains(caller.index());
    let hot_caller = in_loop_caller || rec_caller;
    // Tighten few-site copying outside loops when the few-site and benefit
    // gates are enabled; spare tiny forwarding wrappers (`orig_size < NONHOT_WRAPPER`)
    // and widely shared callers (`call_sites > O3_FEW_SITES`) to avoid shrinking
    // a shared helper below `O3_THRESHOLD` and fanning it out to its callers.
    let nonwrapper = info.few_limit && info.benefit && caller_orig_size >= NONHOT_WRAPPER;
    let nonhot_few_caller = nonwrapper && !hot_caller && info.call_sites[caller.index()] <= O3_FEW_SITES;
    let wasm32 = decls.ptr_32;
    let base = match level {
        OptLevel::O0 => return None,
        OptLevel::O1 => 6,
        OptLevel::O2 if info.size > 0 && info.call_sites[callee.index()] <= SIZE_FEW_SITES => O2_THRESHOLD,
        OptLevel::O2 if info.size >= 2 => MIN_SIZE_THRESHOLD,
        OptLevel::O2 if info.size == 1 => SIZE_THRESHOLD,
        OptLevel::O2 => O2_THRESHOLD,
        // Cold and large callers still use the separate limits below.
        OptLevel::O3 if info.call_sites[callee.index()] > if info.few_limit { O3_FEW_SITES } else { O3_FEW_SITES_WIDE } => O3_THRESHOLD,
        OptLevel::O3 if loop_depth == 0 => {
            if wasm32 {
                // On wasm32, non-loop calls have no prologue/callee-save cost,
                // while duplicating large multi-site `#[inline]` bodies across
                // monomorphizations bloats module size past runtime caps.
                O3_THRESHOLD
            } else if nonwrapper && !in_loop_caller && d.inline == InlineHint::None {
                if nonhot_few_caller { O3_FEW_NONHOT_THRESHOLD } else { O3_FEW_NOLOOP_THRESHOLD }
            } else {
                O3_FEW_THRESHOLD
            }
        }
        OptLevel::O3 if info.few_limit => O3_FEW_LOOP_THRESHOLD,
        OptLevel::O3 => O3_FEW_LOOP_THRESHOLD_WIDE,
    };
    let base = crate::options().inline_threshold.map_or(base, |t| if level >= OptLevel::O2 { t } else { base });
    let single_site = d.linkage == Linkage::Local
        && info.call_sites[callee.index()] == 1
        && !info.addr_taken.contains(callee.index());
    let mut threshold = base;
    let min_size = info.size >= 2;
    if d.inline == InlineHint::Hint {
        if nonhot_few_caller && loop_depth == 0 && crate::options().inline_threshold.is_none() {
            threshold = (threshold * 2).min(O3_NONHOT_HINT_CAP);
        } else {
            threshold *= 2;
        }
    }
    if single_site {
        threshold = threshold.max(match level {
            OptLevel::O1 => 40,
            _ => 1000,
        });
    }
    if loop_depth > 0 {
        if !min_size {
            threshold += threshold / 2;
        }
    } else if d.drop_glue && !single_site {
        threshold = threshold.min(GLUE_THRESHOLD);
    }
    threshold += 4 * nconst_args;
    if dropped && info.size == 0 {
        threshold = threshold.max(DROPPED_RESULT_THRESHOLD);
    }
    if cd.fits(threshold) && !pruned_only {
        return Some((cd.cost, false));
    }
    // What the constant arguments leave of the body.
    if !consts.is_empty() && level >= OptLevel::O2 && cd.cost <= PRUNED_MAX * threshold {
        let pc = pruned_cost(&cd.body, consts, decls, &cd.unrolled);
        if pc <= threshold && (!pruned_only || pc < cd.cost) {
            return Some((pc, false));
        }
    }
    if pruned_only {
        return None;
    }
    // Partial inlining: the fast side only (never for the function itself:
    // its out-of-line call is the slow side).
    if let Some(p) = &cd.partial && p.fast_cost <= threshold {
        return Some((p.fast_cost, true));
    }
    None
}

/// Inlining threshold for a callee whose product the caller destroys at
/// once (see [`dropped_at_once`]): a caller of at most
/// `DROPPED_RESULT_CALLER` (a `peek` wrapper) takes a callee up to
/// `DROPPED_RESULT_THRESHOLD`; inside that body, only the constructors
/// (functions that allocate themselves) follow, up to
/// `DROPPED_RESULT_NESTED`. Without the caller limit every `?` in a large
/// parser qualifies and the code grows by a tenth for nothing.
///
/// The callee taken first must allocate itself as well. What the caller
/// frees is otherwise not something this call built: `set.remove(k)` hands
/// back what was in the set and the caller drops it, and `BTreeMap::remove`
/// (995, no allocation in it) went into 25 small functions of carnet's
/// perf bench, a `MapAccess::next_value` of 457 into 32, where no
/// allocation met its release. A limit on the callee's call sites (32)
/// took `BTreeMap::insert` (170, 110 to 1 000 call sites) out of 500
/// `serialize_field` and `serialize_entry` instances as well, for 0.5% of
/// carnet's code. It was not kept: the local edit of a design node
/// serializes its patch through them, and over 16 runs at a machine load
/// of 50 to 200 its median was 1 to 2.5% above that of two builds without
/// the limit (which are 1.2% apart themselves): not shown to be free.
const DROPPED_RESULT_THRESHOLD: usize = 1500;
const DROPPED_RESULT_CALLER: usize = 80;
const DROPPED_RESULT_NESTED: usize = 400;

/// No caller grows past `MAX_CALLER_SIZE` by inlining (four times its own
/// size, or 3 000 more, below that), except by what `#[inline(always)]`
/// requires.
const MAX_CALLER_SIZE: usize = 60_000;

/// A local callee with one call site is taken until its caller is
/// `MOVED_BODY_ROOM` past its growth limit: the body moves, the program
/// does not grow. The limit fills in the order of the calls, so without
/// this room what stays out of line is whatever comes last. A derived
/// `visit_map` of a dozen fields calls one `next_value` instance per field
/// type, each with this one call site and a cost of 150 to 800: the one
/// for a skipped value took the last of the room, the one for `f64`, read
/// for every record, stayed a call. With the room, parsing and printing a
/// JSON document takes 2% fewer cycles and 0.35% fewer instructions; an
/// optimizing compiler built this way is the same size (88.61 MB of code
/// against 88.63 MB) and runs the same number of instructions.
const MOVED_BODY_ROOM: usize = 1500;

/// The O3 threshold for a callee with more than `O3_FEW_SITES` call sites.
const O3_THRESHOLD: usize = 110;
/// O3 takes a callee with at most `O3_FEW_SITES` call sites up to
/// `O3_FEW_THRESHOLD` outside loops and `O3_FEW_LOOP_THRESHOLD` inside
/// (the loop bonus comes on top): a mid-size helper that few callers
/// share is copied a few times.
///
/// One threshold of 880 for every callee saved a compiler built at O3
/// 1.3% of its instructions over 110 and grew its code by a third (the
/// dynamic library of its 250 crates: 66.8 MB to 88.9 MB, 56.4 MB from
/// LLVM); the cycles did not follow the instructions. Measured on that
/// library type-checking four crates (instructions retired against the
/// LLVM build, geometric mean; size of the code):
///
/// * 110 for every callee: 1.0118, 66.8 MB; 880: 0.9992, 88.9 MB;
/// * 880 outside loops only: 0.9961, 83.3 MB. Loops gain nothing here
///   from the larger bodies: with 400 outside them, 110 inside gives
///   0.9987 and 76.6 MB, 250 inside 0.9997 and 78.8 MB;
/// * outside loops, 300 instead of 400: 1.0033, 74.6 MB;
/// * 400 only for a callee with at most 8 call sites: 0.9988, 73.5 MB
///   (at most 16: 0.9990, 74.8 MB; 4: 1.0023, 71.7 MB; 2: 1.0059,
///   69.4 MB);
/// * as chosen (250 inside loops, for such a callee only): 0.9983,
///   74.4 MB, and 1.023 of the LLVM build's cycles against 1.038.
///
/// The loop threshold is not 110: a JSON string scanner of 226 has to
/// fit in the loop of its three callers. Parsing and printing a document
/// runs 0.9% more instructions without it; with it, 0.15% fewer than
/// with 880 everywhere in 10.6% less code (1 178 160 to 1 052 720
/// bytes), the cycles within 0.4%. 300 outside loops costs that program
/// 1% of both.
///
/// The figures above are for `O3_FEW_SITES_WIDE` and
/// `O3_FEW_LOOP_THRESHOLD_WIDE`, which `WHIZZLER_NO_FEW_SITES_LIMIT=1`
/// restores (with [`FEW_BENEFIT_COST`] off). On today's pipeline the
/// footprint budget and the benefit gate cover most of what the wider
/// limits bought: `whizzler build --release`, 4 instead of 8 sites and 165
/// instead of 250 in loops took realworld's `__text` from 936,944 to
/// 928,560 bytes for the same instructions and cycles (synbench +832).
const O3_FEW_THRESHOLD: usize = 400;
/// Outside loops, non-hot callers (`!loop_called && !rec_caller`) that are
/// neither tiny forwarding wrappers (`orig_size >= NONHOT_WRAPPER`) nor widely
/// shared themselves (`call_sites <= O3_FEW_SITES`) use
/// `O3_FEW_NONHOT_THRESHOLD` for unhinted few-site callees and cap `#[inline]`
/// doubling at `O3_NONHOT_HINT_CAP`. Keeping the caller-site guard prevents
/// shrinking a widely called helper below `O3_THRESHOLD` and triggering a
/// fan-out cascade into all of its callers.
const NONHOT_WRAPPER: usize = 6;
const O3_FEW_NOLOOP_THRESHOLD: usize = 200;
const O3_FEW_NONHOT_THRESHOLD: usize = O3_THRESHOLD;
const O3_NONHOT_HINT_CAP: usize = 250;
const O3_FEW_LOOP_THRESHOLD: usize = 165;
const O3_FEW_SITES: u32 = 4;
const O3_FEW_LOOP_THRESHOLD_WIDE: usize = 250;
const O3_FEW_SITES_WIDE: u32 = 8;

/// The few-site gate (O3): a full copy above `FEW_BENEFIT_COST` (up to
/// `O3_FEW_THRESHOLD`) of an unhinted callee with 2 to `O3_FEW_SITES`
/// call sites, outside loops, is taken only when what survives of it
/// ([`surviving_cost`]: constants that prune it, stack slots that
/// scalarize, an allocation that meets its release, a resolved callback)
/// is no more than `FEW_BENEFIT_COST`, else its fast side if that fits,
/// or a call. Inside loops `O3_FEW_LOOP_THRESHOLD` (165, 247 with the
/// loop bonus) already keeps copies below what the gate would allow.
///
/// Left alone: leaf callees (no call outside cold code, see [`is_leaf`]:
/// `hash_one::<String>`, SipHash in 190 instructions, kept out of line ran
/// the hashmap bench program 1.1% more instructions and 2% more cycles),
/// read-only predicates (`predicate_path`), `#[inline]` and `Always`
/// callees, moved bodies (one site), forwarding wrappers (callers below
/// `FOOTPRINT_WRAPPER`, as for the footprint budget), recursive callers
/// and what they call (their bodies run once per turn of the recursion,
/// as for `BIG_CALLER`), and cold or cleanup sites.
///
/// `whizzler build --release`, with the narrower few-site limits against the
/// wider ones (interleaved, 61 runs of realworld, 41 of synbench,
/// medians): realworld 936,944 → 924,656 bytes (the gate: 928,560 →
/// 924,656), instructions +0.03%, cycles −0.4%; synbench 753,904 →
/// 750,768 bytes, instructions +0.1 to +0.5%, cycles the same. Gating leaf
/// callees too saved 4 KB more on realworld for +0.1% instructions and
/// +0.5% cycles; a limit of 250 instead of 180 saved less and cost
/// realworld 1.4% of its cycles. Off with `WHIZZLER_NO_FEW_SITES_LIMIT=1` and
/// with `WHIZZLER_INLINE_THRESHOLD`.
const FEW_BENEFIT_COST: usize = LARGE_CALLER_THRESHOLD;

/// `f` calls nothing outside its cold blocks but cold or diverging
/// functions.
fn is_leaf(f: &Function, decls: &ModuleDecls) -> bool {
    !f.layout_insts().any(|(b, i)| match *f.inst(i) {
        InstData::CallIndirect { .. } => !f.blocks[b.index()].cold,
        InstData::Call { callee, .. } => !f.blocks[b.index()].cold && !decls.func(callee).cold && !decls.func(callee).noreturn,
        _ => false,
    })
}

/// Consider sharing an unhinted body of at least this cost between sites
/// outside loops in large callers.
const O3_DUPLICATE_COST: usize = 150;

fn costly_to_duplicate(f: &Function, decls: &ModuleDecls, grew: bool) -> bool {
    // Inlining can scalarize a by-value argument's private copy or resolve
    // an indirect call when the caller supplies the closure or its vtable.
    if f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. })) {
        return false;
    }
    let mut costly = grew;
    for (b, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::CallIndirect { .. } => return false,
            InstData::Call { callee, .. } if !f.blocks[b.index()].cold => {
                let d = decls.func(callee);
                costly |= !d.cold && !d.noreturn;
            }
            InstData::Switch { table, .. } => costly |= f.switches[table.index()].cases.len() >= 8,
            InstData::StackAddr { slot, .. } => costly |= f.slots[slot.index()].size >= 256,
            _ => {}
        }
    }
    costly || (crate::util::may_have_loops(f) && !crate::util::analyses_loops(f).loop_info().loops.is_empty())
}

/// A caller of this size (its own code and what it has taken so far, about
/// 1 KiB of machine code) copies a body that stays shared with other
/// callers only up to `LARGE_CALLER_THRESHOLD` outside loops
/// (`LARGE_CALLER_HINT` with an `#[inline]` hint), recursive or not: the
/// tighter limits of [`BIG_CALLER`] do not reach the members of a recursive
/// family or what they call, which in a large crate is most of the code.
/// What the arguments remove of the body is not counted (see
/// [`surviving_cost`]). Loops, callees that move and `Always` ones have no
/// part in this.
const LARGE_CALLER: usize = 256;
const LARGE_CALLER_THRESHOLD: usize = 180;
const LARGE_CALLER_HINT: usize = 250;
/// Once such copies have added as much as the caller's own code (and no
/// less than `LARGE_CALLER_COPIES`), the limits go down to these. Above the
/// 100 to 112 of the parsers' token functions, dozens of which one caller
/// takes (see `MANY_SITES`).
const LARGE_CALLER_SPENT: usize = 120;
const LARGE_CALLER_HINT_SPENT: usize = 180;
const LARGE_CALLER_COPIES: usize = 512;

/// [`InlinePolicy::ShareCallees`]: what may survive of a copy of a body that
/// stays shared with other callers, at a call outside loops and whatever
/// the size of the caller (`SHARED_HINT` with an `#[inline]` hint).
///
/// A compiler built at O3 with 16 CGUs per crate and no LTO (`__text` of
/// its dynamic library, 53.1 MB from LLVM; instructions it retires on four
/// type-checking runs):
///
/// * without: 66.2 MB;
/// * 180 and 300: 64.8 MB, 0.2 to 0.4% more instructions;
/// * as chosen: 63.9 MB, 0.4 to 1.0% more instructions, the cycles within
///   the noise between two builds of the same code;
/// * without the fast sides: the same size, 0.1% more instructions still;
/// * only at sites that run in half the calls or fewer: 65.5 MB.
const SHARED_THRESHOLD: usize = 110;
const SHARED_HINT: usize = 220;

/// The footprint budget of a caller: the shared copies it takes outside
/// loops may add as much as its own code, and no less than `FOOTPRINT_MIN`
/// (about 1 KiB of machine code). A copy that goes past it is taken only
/// if what survives of it ([`surviving_cost`]) is no more than an ordinary
/// O3 inline (`FOOTPRINT_LIMIT`), else its fast side or a call. That
/// includes the first copy of a large body into a small caller: it becomes
/// one more large function while the body stays for the other callers.
///
/// Charged are unhinted bodies of `FOOTPRINT_SITES` call sites or more
/// (with fewer, copying into every one removes the body) at calls that pass
/// no stack slot or vector constant (scalarization), in callers of at least
/// `FOOTPRINT_WRAPPER` (below that, a forwarding wrapper: syn's
/// `ParseBuffer::parse::<Ident>` and quote's `ToTokens` impls run once per
/// token). Loops, moved bodies, `Always` and `#[inline]` ones and small
/// callees (`REPEAT_COST`) are not charged; constants are, by what they
/// leave of the body. The budget keeps its own tally, apart from
/// `LARGE_CALLER`'s: only the charged copies actually taken add to it, by
/// what survives of them when that was asked. Past the budget, a body may
/// leave a replayable cold tail if its generic partial plan does not fit. The
/// check is one comparison per call site, and `surviving_cost` is asked
/// only past the budget. Off with
/// `WHIZZLER_NO_INLINE_FOOTPRINT=1`.
///
/// `whizzler build --release`, `__text` / functions above 1 KiB, instructions
/// retired the same within noise: synbench 761,072 → 757,168 bytes, 201 →
/// 200; realworld 979,632 → 950,448 bytes, 213 → 209.
///
/// Tried: twice the caller's size (no change); a limit of 45 or charging
/// two-site callees (realworld +1.5% instructions: serde_json's number
/// parsing and sequence visitors); a limit of 80 or charging wrappers too
/// (synbench 752,624 and 754,928 bytes, median instructions +0.7%); only callers
/// already above `FOOTPRINT_MIN`, or that already took a copy (nearly no
/// change); `FOOTPRINT_MIN` at 128 (synbench +2%).
const FOOTPRINT_MIN: usize = 256;
const FOOTPRINT_SITES: u32 = 3;
const FOOTPRINT_WRAPPER: usize = 16;
const FOOTPRINT_LIMIT: usize = O3_THRESHOLD;

/// The benefit gate (O3): a full copy of a body above `BENEFIT_COST` that
/// stays shared with other call sites is taken only when the call
/// specializes it, i.e. when what survives of it ([`surviving_cost`]:
/// constant arguments that prune branches, stack slots that scalarize,
/// an allocation that meets its release, a resolved callback) is no more
/// than `BENEFIT_COST` (half more inside loops). Otherwise the call keeps
/// the callee's fast side (`partial_plan`, else a replayable cold tail as
/// in [`shared_cold_tail_cost`]) if that fits, or stays a call. It applies
/// to
///
/// * (a) error paths: a callee that returns only through cold code
///   (`Done::error_path`, an error constructor such as serde_json's
///   `read::error`, which carries `position_of_index`), or a site in a block
///   of the caller that reaches cold code and a return only through it
///   ([`error_blocks`]);
/// * (b) drop glue, and the members of a recursive function or family
///   called from outside it (the glue and `clone` of a recursive type:
///   `Hir`, `ClassSet`), in loops as well: the recursion stays a call, and
///   the copy only adds a second body. (No full copy on realworld or
///   synbench is this large today: their glue goes in as small wrappers.)
///
/// Plain large bodies with several sites are left to the footprint budget
/// (`FOOTPRINT_MIN`): gating them as well traded synbench cycles for size.
///
/// Never: `Always` callees, callees with one call site (a local one
/// moves), results dropped at once (an allocation meets its release, see
/// [`dropped_at_once`]), cold and cleanup sites (their own limits apply),
/// and read-only predicates outside error paths (`predicate_path`). The
/// check is O(1) per call site; `surviving_cost` is asked only of the
/// calls it covers. Off with `WHIZZLER_NO_INLINE_BENEFIT=1`, with
/// `WHIZZLER_INLINE_THRESHOLD`, and below O3.
const BENEFIT_COST: usize = O3_THRESHOLD;

/// Every path from the entry of `f` to a `return` passes a cold block (a
/// call of a `#[cold]` or diverging function, a trap), and some return is
/// reached that way: what `f` returns is built only on an error path. False
/// without such a path (a function that loops, or whose only `return` is
/// unreachable).
pub(crate) fn returns_through_cold(f: &Function, decls: &ModuleDecls) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let is_return = |b: Block| f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Return { .. }));
    let mut seen = vec![false; f.blocks.len()];
    let mut stack = vec![entry];
    let mut cold = Vec::new();
    seen[entry.index()] = true;
    while let Some(b) = stack.pop() {
        if is_cold_block(f, b, decls) {
            cold.push(b);
            continue;
        }
        if is_return(b) {
            return false;
        }
        for s in f.successors(b) {
            if !seen[s.index()] {
                seen[s.index()] = true;
                stack.push(s);
            }
        }
    }
    // Positive evidence: a return behind one of the cold blocks reached.
    let mut seen = vec![false; f.blocks.len()];
    for &b in &cold {
        seen[b.index()] = true;
    }
    while let Some(b) = cold.pop() {
        if is_return(b) {
            return true;
        }
        for s in f.successors(b) {
            if !seen[s.index()] {
                seen[s.index()] = true;
                cold.push(s);
            }
        }
    }
    false
}

/// Per block of `f`: it is not cold itself, it reaches a cold block, and
/// every path from it to a `return` passes a cold block (the formatting in
/// front of a panic). A hot loop that reaches neither a return nor cold code
/// is not one. Empty when there is no such block, or when no `return` is
/// reached through hot code at all (a function that loops until it exits).
fn error_blocks(f: &Function, decls: &ModuleDecls) -> Vec<bool> {
    let n = f.blocks.len();
    let mut preds: Vec<SmallVec<[Block; 2]>> = vec![SmallVec::new(); n];
    let mut cold = vec![false; n];
    let mut hot = vec![false; n];
    let mut stack = Vec::new();
    let mut colds = Vec::new();
    for &b in &f.layout {
        cold[b.index()] = is_cold_block(f, b, decls);
        for s in f.successors(b) {
            preds[s.index()].push(b);
        }
        if cold[b.index()] {
            colds.push(b);
        } else if f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Return { .. })) {
            hot[b.index()] = true;
            stack.push(b);
        }
    }
    if stack.is_empty() || colds.is_empty() {
        return Vec::new();
    }
    while let Some(b) = stack.pop() {
        for &p in &preds[b.index()] {
            if !hot[p.index()] && !cold[p.index()] {
                hot[p.index()] = true;
                stack.push(p);
            }
        }
    }
    // The blocks that reach a cold block.
    let mut reach = vec![false; n];
    while let Some(b) = colds.pop() {
        for &p in &preds[b.index()] {
            if !reach[p.index()] && !cold[p.index()] {
                reach[p.index()] = true;
                colds.push(p);
            }
        }
    }
    let mut err = vec![false; n];
    let mut any = false;
    for &b in &f.layout {
        let e = reach[b.index()] && !hot[b.index()] && !cold[b.index()];
        err[b.index()] = e;
        any |= e;
    }
    if any { err } else { Vec::new() }
}

/// What the arguments of a call may remove of a body.
#[derive(Default)]
struct Specializes {
    /// Per param, the accesses through it and the address arithmetic for
    /// them (none if its address goes anywhere else): they disappear with a
    /// stack slot of the caller's.
    access: SmallVec<[u32; 4]>,
    /// A param is called, or a function is loaded through it.
    callback: bool,
}

fn specializes(f: &Function) -> Specializes {
    let Some(entry) = f.entry_block() else { return Specializes::default() };
    let params = f.block_params(entry);
    let mut access: SmallVec<[Option<u32>; 4]> = SmallVec::from_elem(Some(0), params.len());
    // The param behind an address in one of its objects.
    let base = |mut v: Value| {
        for _ in 0..4 {
            v = f.resolve(v);
            match f.value_def(v) {
                ValueDef::Param(b, k) => return (b == entry).then_some(k as usize),
                _ => v = match *f.value_inst_data(v)? {
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => arg,
                    InstData::Binary { op: BinaryOp::Iadd, args: [a, k] } if f.iconst_value(k).is_some() => a,
                    _ => return None,
                },
            }
        }
        None
    };
    let mut callback = false;
    for (_, i) in f.layout_insts() {
        let mut credit = |v: Value, n: u32| {
            if let Some(k) = base(v) {
                access[k] = access[k].map(|c| c + n);
            }
        };
        let addr = match *f.inst(i) {
            InstData::Load { addr, flags, .. } | InstData::Store { addr, flags, .. } if !flags.contains(MemFlags::VOLATILE) => {
                credit(addr, 1);
                Some(addr)
            }
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => Some(arg),
            InstData::Binary { op: BinaryOp::Iadd, args: [a, k] } if f.iconst_value(k).is_some() => {
                credit(a, 1);
                Some(a)
            }
            InstData::Icmp { .. } => continue,
            InstData::CallIndirect { callee, .. } => {
                let mut c = f.resolve(callee);
                if let Some(&InstData::Load { addr, .. }) = f.value_inst_data(c) {
                    c = addr;
                }
                callback |= base(c).is_some();
                None
            }
            _ => None,
        };
        // A stored value, a call's argument: the address escapes there.
        let mut skip = addr.is_some();
        f.for_each_arg(i, |v| {
            if skip && Some(v) == addr {
                skip = false;
            } else if let Some(k) = base(v) {
                access[k] = None;
            }
        });
    }
    Specializes { access: access.iter().map(|c| c.unwrap_or(0)).collect(), callback }
}

/// What of a copy of `callee` with `args` is left once the caller has
/// simplified it: the blocks that the constants leave, without the accesses
/// to the caller's stack slots. Zero if the copy resolves calls, or scalarizes
/// an argument passed by value.
fn surviving_cost(f: &Function, args: &[Value], callee: &Done, consts: &[(usize, u128)], cost: usize, meets: bool, decls: &ModuleDecls) -> usize {
    let arg = |a: Value| f.value_inst_data(f.resolve(a));
    let sp = &callee.specializes;
    if callee.body.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }))
        || (sp.callback && args.iter().any(|&a| matches!(arg(a), Some(InstData::SymbolAddr { .. }))))
    {
        return 0;
    }
    let mut left = if consts.is_empty() { cost } else { cost.min(pruned_cost(&callee.body, consts, decls, &callee.unrolled)) };
    for (k, &a) in args.iter().enumerate() {
        left = left.saturating_sub(match arg(a) {
            Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } | InstData::SymbolAddr { .. } | InstData::TlsAddr { .. }) => 4,
            _ if slot_of(f, a).is_some() => 4 + sp.access.get(k).copied().unwrap_or(0) as usize,
            _ => 0,
        });
    }
    left.saturating_sub(if meets { O2_THRESHOLD } else { 0 })
}

/// A callee with at least `MANY_SITES` call sites is taken outside loops
/// up to `MANY_SITES_THRESHOLD` only (and its fast side when that fits):
/// above it, what brings it in is `#[inline]` doubling the threshold, and
/// each of its callers gets a body of 130 to 220 where a call does
/// (pdf_writer's `Dict::insert` and `Dict::pair` at 190 and 130 places).
/// The limit sits above the helpers that are hot at the default threshold
/// (syn's and quote's token functions, 100 to 112): with 45 from 8 sites
/// on, synbench ran 7% more instructions.
const MANY_SITES: u32 = 16;
const MANY_SITES_THRESHOLD: usize = 250;

/// What [`dropped_at_once`] needs of a function (rebuilt after every inlining).
struct DropInfo {
    /// `(from, to)`: a value loaded from slot `from` is stored into slot
    /// `to`, or `from` is copied to `to`.
    flows: Vec<(u32, u32)>,
    /// Deallocations of a pointer loaded from a slot.
    frees: Vec<(Inst, u32)>,
}

/// The stack slot `v` is an address in.
fn slot_of(f: &Function, v: Value) -> Option<u32> {
    let mut v = f.resolve(v);
    for _ in 0..4 {
        match *f.value_inst_data(v)? {
            InstData::StackAddr { slot, .. } => return Some(slot.0),
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = f.resolve(arg),
            InstData::Binary { op: BinaryOp::Iadd, args: [a, k] } if f.iconst_value(k).is_some() => v = f.resolve(a),
            _ => return None,
        }
    }
    None
}

/// At a loop call with a borrowed search key, use the regular O2 loop
/// budget. Inlining lets SROA see a key built on the stack and lets LICM
/// lift its loads out of the scan. Keep the smaller cross-crate limit for
/// calls that compare two elements fetched during the iteration.
fn loop_key_predicate(f: &Function, args: ValueList, body: &Function, depth: &[u32], call_depth: u32, home: &mut Option<Vec<Block>>) -> bool {
    let [a, b] = f.list(args) else { return false };
    if body.ro_args.len() != 2 || !matches!(body.sig.returns.as_slice(), [r] if r.ty == Type::I8) {
        return false;
    }
    [*a, *b].iter().any(|&v| {
        if slot_of(f, v).is_some() {
            return true;
        }
        let block = match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => b,
            ValueDef::Result(i, _) => {
                let blocks = home.get_or_insert_with(|| crate::util::inst_blocks(f));
                let Some(&b) = blocks.get(i.index()) else { return false };
                b
            }
            ValueDef::Alias(_) => unreachable!(),
        };
        depth.get(block.index()).is_some_and(|&d| d < call_depth)
    })
}

/// The stack slots `v` (or the pointer it is an offset of) was loaded
/// from, looking through block parameters (`srcs`: their incoming values).
fn loaded_slots(f: &Function, srcs: &FxHashMap<Value, SmallVec<[Value; 2]>>, v: Value, depth: u32, out: &mut SmallVec<[u32; 4]>) {
    let mut v = f.resolve(v);
    for _ in 0..4 {
        match f.value_inst_data(v) {
            Some(&InstData::Load { addr, .. }) => {
                if let Some(s) = slot_of(f, addr)
                    && !out.contains(&s)
                {
                    out.push(s);
                }
                return;
            }
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = f.resolve(arg),
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, k] }) if f.iconst_value(k).is_some() => v = f.resolve(a),
            Some(_) => return,
            None => {
                if depth < 3 {
                    for &s in srcs.get(&v).map(|l| l.as_slice()).unwrap_or(&[]) {
                        loaded_slots(f, srcs, s, depth + 1, out);
                    }
                }
                return;
            }
        }
    }
}

fn drop_info(f: &Function, decls: &ModuleDecls) -> DropInfo {
    let mut info = DropInfo { flows: Vec::new(), frees: Vec::new() };
    // Every block: the ones inlined so far are not in the layout yet.
    let insts = || f.blocks.iter().flat_map(|b| b.insts.iter().copied());
    if !insts().any(|i| matches!(*f.inst(i), InstData::Call { callee, .. } if crate::heapfwd::callee_is(decls, callee, "__rust_dealloc"))) {
        return info;
    }
    let mut srcs: FxHashMap<Value, SmallVec<[Value; 2]>> = FxHashMap::default();
    for i in insts() {
        if f.inst(i).is_terminator() {
            f.for_each_dest(i, |bc| {
                for (k, &a) in f.list(bc.args).iter().enumerate() {
                    let a = f.resolve(a);
                    let e = srcs.entry(f.block_params(bc.block)[k]).or_default();
                    if !e.contains(&a) {
                        e.push(a);
                    }
                }
            });
        }
    }
    let mut from: SmallVec<[u32; 4]> = SmallVec::new();
    for i in insts() {
        match *f.inst(i) {
            InstData::Store { value, addr, .. } => {
                let Some(y) = slot_of(f, addr) else { continue };
                from.clear();
                loaded_slots(f, &srcs, value, 0, &mut from);
                for &x in &from {
                    if x != y && !info.flows.contains(&(x, y)) {
                        info.flows.push((x, y));
                    }
                }
            }
            InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, src, _] } => {
                if let (Some(x), Some(y)) = (slot_of(f, src), slot_of(f, dst))
                    && x != y
                    && !info.flows.contains(&(x, y))
                {
                    info.flows.push((x, y));
                }
            }
            InstData::Call { callee, args } if crate::heapfwd::callee_is(decls, callee, "__rust_dealloc") => {
                from.clear();
                if let Some(&p) = f.list(args).first() {
                    loaded_slots(f, &srcs, p, 0, &mut from);
                }
                for &s in &from {
                    info.frees.push((i, s));
                }
            }
            _ => {}
        }
    }
    info
}

/// The call at `pos` of `b` fills a stack slot of `f` with something `f`
/// frees before it calls anything else: a pointer loaded from that slot
/// (or from a slot it is copied to) reaches `__rust_dealloc` on a path
/// without another call.
///
/// This is a value built to be thrown away (`input.parse::<T>().is_ok()`,
/// `if let Ok(op) = ahead.parse::<BinOp>()`: syn builds an `Error`, with
/// its message, for every failed attempt). With the callee inlined, the
/// allocation and the deallocation meet in one function and `heap2stack`
/// removes both; no size heuristic sees that.
fn dropped_at_once(f: &Function, decls: &ModuleDecls, info: &DropInfo, b: Block, pos: usize, call: Inst) -> bool {
    if info.frees.is_empty() {
        return false;
    }
    let InstData::Call { args, .. } = *f.inst(call) else { return false };
    let mut slots: SmallVec<[u32; 4]> = f.list(args).iter().filter_map(|&a| slot_of(f, a)).collect();
    if slots.is_empty() {
        return false;
    }
    let mut k = 0;
    while k < slots.len() {
        let s = slots[k];
        k += 1;
        for &(x, y) in &info.flows {
            if x == s && !slots.contains(&y) {
                slots.push(y);
            }
        }
    }
    let targets: SmallVec<[Inst; 4]> = info.frees.iter().filter(|(_, s)| slots.contains(s)).map(|&(i, _)| i).collect();
    if targets.is_empty() {
        return false;
    }
    let mut seen: SmallVec<[Block; 16]> = SmallVec::new();
    let mut work: SmallVec<[(Block, usize); 8]> = SmallVec::new();
    work.push((b, pos + 1));
    while let Some((x, start)) = work.pop() {
        if seen.len() > 48 {
            return false;
        }
        let insts = f.block_insts(x);
        let mut open = true;
        for &i in &insts[start.min(insts.len())..] {
            if targets.contains(&i) {
                return true;
            }
            match *f.inst(i) {
                InstData::Call { callee, .. } if !crate::heapfwd::callee_is(decls, callee, "__rust_dealloc") => {
                    open = false;
                    break;
                }
                InstData::CallIndirect { .. } => {
                    open = false;
                    break;
                }
                _ => {}
            }
        }
        if open {
            for s in f.successors(x) {
                if !f.blocks[s.index()].cold && !seen.contains(&s) {
                    seen.push(s);
                    work.push((s, 0));
                }
            }
        }
    }
    false
}

/// Inlines the profitable direct calls of `f`. Returns its original cost
/// when it grows, for the cost model of callers that may copy this body.
/// What [`inline_into`] reports besides the size before inlining (see the fields of [`Done`]).
#[derive(Default)]
struct InlineOut {
    late: SmallVec<[FuncId; 2]>,
    repeat_capped: SmallVec<[FuncId; 2]>,
}

fn inline_into(
    f: &mut Function,
    fid: FuncId,
    decls: &ModuleDecls,
    info: &ModInfo,
    done: &[OnceLock<Done>],
    level: OptLevel,
    out: &mut InlineOut,
) -> Option<usize> {
    let InlineOut { late, repeat_capped: capped_out } = out;
    // Quick exit: no call has an inlinable callee.
    // A body optimized in its own crate (`pre_opt`): its calls were judged
    // there, and the callees other crates define were judged against
    // their own callers. Looked at again, each copy of a call that the
    // crate's inliner made would take the callee (syn's code grew by a
    // quarter with proc_macro2's functions). What only the whole program
    // shows is a callee that became local with this one call site: it
    // moves here.
    let pre = f.pre_opt;
    let xoverride = crate::options().xcrate_inline;
    let xlimit = xoverride.unwrap_or(XCRATE_THRESHOLD);
    let xcrate = |g: FuncId| pre && xlimit > 0 && decls.from_another_module(fid, g);
    let judged = |g: FuncId| pre && !(decls.func(g).linkage == Linkage::Local && info.call_sites[g.index()] == 1 && !info.addr_taken.contains(g.index())) && !xcrate(g);
    let any = direct_callees(f).any(|g| {
        info.scc[g.index()] != info.scc[fid.index()]
            && !info.head.contains(g.index())
            && done.get(g.index()).is_some_and(|d| d.get().is_some())
            && !judged(g)
    });
    if !any {
        return None;
    }
    let orig_size = crate::inline::inline_cost(f).max(1);
    // The callees `f` waited for (see `caller_info`).
    let mut orig: Vec<FuncId> = direct_callees(f).filter(|g| info.scc[g.index()] != info.scc[fid.index()]).collect();
    orig.sort_unstable();
    orig.dedup();
    let max_size = (orig_size * 4).max(orig_size + 3000).min(MAX_CALLER_SIZE);
    let mut size = orig_size;

    // Without a backward edge in the layout there is no loop.
    let mut depth: Vec<u32> = if crate::util::may_have_loops(f) {
        let ana = crate::util::analyses_loops(f);
        (0..f.blocks.len()).map(|b| ana.loop_info().loop_depth(Block::new(b))).collect()
    } else {
        vec![0; f.blocks.len()]
    };

    // Cleanup code (see `CLEANUP_THRESHOLD`); the blocks inlined there
    // are cleanup code as well.
    // Rarely executed blocks (see `rare_blocks`); the blocks inlined there
    // are as rare.
    let hot_fn = info.loop_called.contains(fid.index())
        || info.rec_called.contains(fid.index())
        || info.family_size[info.family[fid.index()] as usize] > 1;
    let nonhot_few = info.few_limit && info.benefit && orig_size >= NONHOT_WRAPPER && !hot_fn && info.call_sites[fid.index()] <= O3_FEW_SITES;
    let mut rare: Vec<u8> = if level >= OptLevel::O3 {
        rare_blocks(f, decls)
    } else {
        Vec::new()
    };
    let mut in_pad: Vec<bool> = if decls.unwind { whizzler_ir::unwind::cleanup_blocks(f) } else { Vec::new() };
    let mut after: FxHashMap<Block, SmallVec<[Block; 4]>> = FxHashMap::default();
    let mut work: Vec<Block> = f.layout.iter().rev().copied().collect();
    // Blocks reached past constant branches; the others are never looked at (see `mark_live`).
    let mut live = vec![false; f.blocks.len()];
    if let Some(entry) = f.entry_block() {
        mark_live(f, &[entry], &mut live);
    }
    // Copies still allowed of callees a body inlined here kept as calls for `REPEAT_MAX`, as many as its cut-away part could hold.
    let mut reopened: SmallVec<[(FuncId, u32); 4]> = SmallVec::new();
    // Loop depth of the blocks of such a body (the others have the depth of their call site).
    let mut real_depth: FxHashMap<Block, u32> = FxHashMap::default();
    let mut changed = false;
    let mut count = 0usize;
    // Blocks of a body inlined for its dropped result: their calls were
    // judged in the callee and are looked at again only for the same reason
    // (the error constructor inside the parser that was just inlined).
    let mut dropped_only: rustc_hash::FxHashSet<Block> = Default::default();
    // Blocks of such a body (and what follows the calls inlined in them).
    let mut nested: rustc_hash::FxHashSet<Block> = Default::default();
    // Blocks of a body inlined at a call with constant arguments: a call
    // in them that the callee turned down is looked at again when it now
    // has constant arguments that cut its callee down (`pruned_cost`).
    let mut pruned_only: rustc_hash::FxHashSet<Block> = Default::default();
    let mut dinfo: Option<DropInfo> = None;
    let mut key_home = None;
    let mut big: Option<CallerInfo> = None;
    // Copies taken per callee (see `REPEAT_MAX`).
    let mut repeats: FxHashMap<FuncId, u32> = FxHashMap::default();
    // Cost of the shared bodies copied outside loops (see `LARGE_CALLER`).
    let mut copies = 0usize;
    // What the footprint budget has been charged (see `FOOTPRINT_MIN`).
    let mut footprint_copies = 0usize;
    // Error blocks (see `error_blocks`); the blocks inlined there are
    // error blocks too.
    let mut errs: Vec<bool> = if info.benefit { error_blocks(f, decls) } else { Vec::new() };
    // Only small callers can take a first dropped-result callee. A larger
    // caller therefore has no nested dropped-result sites to revisit either.
    let mut swept = level < OptLevel::O2 || orig_size > DROPPED_RESULT_CALLER;
    loop {
        let Some(b) = work.pop() else {
            if swept {
                break;
            }
            // The destructor of a result is often a call itself (drop
            // glue), inlined after the call that produced the result was
            // looked at: one more sweep, for dropped results only.
            swept = true;
            if !changed {
                break;
            }
            let mut all: Vec<Block> = Vec::new();
            let mut stack: Vec<Block> = f.layout.iter().rev().copied().collect();
            while let Some(x) = stack.pop() {
                all.push(x);
                if let Some(list) = after.get(&x) {
                    stack.extend(list.iter().rev().copied());
                }
            }
            dropped_only.extend(all.iter().copied());
            work.extend(all.into_iter().rev());
            continue;
        };
        if !live[b.index()] {
            continue;
        }
        let cold = is_cold_block(f, b, decls);
        let only = dropped_only.contains(&b);
        let block_ponly = pruned_only.contains(&b);
        let pad = in_pad.get(b.index()).copied().unwrap_or(false);
        let mut pick = None;
        let mut shared_copy = false;
        let mut footprint_charge = 0usize;
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            if let InstData::Call { callee, args } = *f.inst(i) {
                if judged(callee) {
                    continue;
                }
                let reopen = block_ponly && reopened.iter().any(|&(g, n)| g == callee && n > 0);
                let lvl_depth = if reopen { real_depth.get(&b).copied() } else { None }.unwrap_or_else(|| depth.get(b.index()).copied().unwrap_or(0));
                let d = decls.func(callee);
                let Some(candidate) = inline_candidate(fid, callee, d, info, done, lvl_depth) else { continue };
                if !call_matches_signature(f, i, args, &candidate.body.sig) {
                    continue;
                }
                let nconst = f.list(args).iter().filter(|&&a| f.value_inst_data(a).is_some_and(|d| matches!(d, InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::SymbolAddr { .. } | InstData::StackAddr { .. }))).count();
                let consts: SmallVec<[(usize, u128); 2]> =
                    f.list(args).iter().enumerate().filter_map(|(k, &a)| Some((k, f.iconst_value(f.resolve(a))? as u128))).collect();
                // A call its callee kept only for `REPEAT_MAX` is judged like any other.
                let ponly = block_ponly && !reopen;
                if ponly && consts.is_empty() {
                    continue;
                }
                let mut choice = if only { None } else { should_inline(fid, callee, decls, info, candidate, level, orig_size, cold && !pad, lvl_depth, nconst, &consts, ponly, false) };
                // The partial plan in `choice` is the callee's `cold_tail`.
                let mut cold_tail = false;
                if choice.is_none() && !only && !ponly && lvl_depth == 0 && nonhot_few && !cold && !pad
                    && !d.cold && !d.noreturn
                    && candidate.partial.is_none()
                    && (!xcrate(callee) || candidate.cost <= COLD_TAIL_MAX)
                    && let Some(c) = shared_cold_tail_cost(candidate, info.call_sites[callee.index()]).filter(|&c| c <= O3_FEW_NONHOT_THRESHOLD)
                {
                    choice = Some((c, true));
                    cold_tail = true;
                }
                let rtier = rare.get(b.index()).copied().unwrap_or(0);
                let is_rare = rtier >= 2 || (rtier >= 1 && nonhot_few);
                if lvl_depth == 0 && is_rare {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    let limit = O2_THRESHOLD * if d.inline == InlineHint::Hint { 2 } else { 1 } + 4 * nconst;
                    choice = choice.filter(|&(cost, partial)| cost <= limit || (!partial && done[callee.index()].get().is_some_and(|d| d.fits(limit))) || single || d.inline == InlineHint::Always);
                }
                // A large caller, outside its loops (see `BIG_CALLER`).
                if level >= OptLevel::O3 && lvl_depth == 0 && size > BIG_CALLER && choice.is_some_and(|(cost, _)| cost > BIG_CALLER_THRESHOLD) {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    let ci = big.get_or_insert_with(|| caller_info(f, fid, decls, info, done, &orig));
                    let dn = done[callee.index()].get().unwrap();
                    if ci.settled && !(ci.single && size <= BIG_SINGLE_CALLER) && !single && d.inline != InlineHint::Always && !(ends_meet(dn, ci) && choice.is_some_and(|(cost, _)| cost <= BIG_CALLER_MEET)) {
                        let base = if dn.allocs || dn.frees { BIG_CALLER_THRESHOLD } else { BIG_PLAIN_CALLER_THRESHOLD };
                        let limit = base * if d.inline == InlineHint::Hint { 2 } else { 1 } + 4 * nconst;
                        let keep_shared = dn.costly_to_duplicate
                            && !ci.single
                            && decls.func(fid).inline != InlineHint::Always
                            && nconst == 0
                            && !f.list(args).iter().any(|&a| {
                                slot_of(f, a).is_some()
                                    || matches!(f.value_inst_data(a), Some(InstData::Vconst { .. } | InstData::TlsAddr { .. }))
                            });
                        choice = match choice {
                            Some((_, false)) if keep_shared || !dn.fits(limit) => dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true)),
                            c => c.filter(|&(cost, partial)| cost <= limit || (!partial && dn.fits(limit))),
                        };
                    }
                }
                // A body that stays shared, copied outside the loops of a
                // large caller (see `LARGE_CALLER`).
                shared_copy = false;
                footprint_charge = 0;
                let mut capped = false;
                // The full copy a footprint-charged site would take, and
                // what survives of it once asked (see `FOOTPRINT_MIN`).
                let mut charged: Option<(usize, Option<usize>)> = None;
                if level >= OptLevel::O3 && lvl_depth == 0 && choice.is_some_and(|(cost, partial)| !partial && cost > REPEAT_COST) {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    shared_copy = !single && d.inline != InlineHint::Always;
                    let shared_limit = if d.inline == InlineHint::Hint { SHARED_HINT } else { SHARED_THRESHOLD };
                    let large = size >= LARGE_CALLER && choice.is_some_and(|(cost, _)| cost > LARGE_CALLER_SPENT);
                    capped = shared_copy && info.share_callees && choice.is_some_and(|(cost, _)| cost > shared_limit);
                    let footprint_site = shared_copy
                        && info.footprint
                        && d.inline != InlineHint::Hint
                        && orig_size >= FOOTPRINT_WRAPPER
                        && info.call_sites[callee.index()] >= FOOTPRINT_SITES
                        && !f.list(args).iter().any(|&a| {
                            slot_of(f, a).is_some() || matches!(f.value_inst_data(a), Some(InstData::Vconst { .. } | InstData::TlsAddr { .. }))
                        });
                    if footprint_site {
                        charged = choice.map(|(cost, _)| (cost, None));
                    }
                    let over = footprint_site && choice.is_some_and(|(cost, _)| footprint_copies + cost > orig_size.max(FOOTPRINT_MIN));
                    if capped || (shared_copy && large) || over {
                        let dn = done[callee.index()].get().unwrap();
                        let limit = match (d.inline == InlineHint::Hint, copies > orig_size.max(LARGE_CALLER_COPIES)) {
                            _ if !large => shared_limit,
                            (false, false) => LARGE_CALLER_THRESHOLD,
                            (true, false) => LARGE_CALLER_HINT,
                            (false, true) => LARGE_CALLER_SPENT,
                            (true, true) => LARGE_CALLER_HINT_SPENT,
                        };
                        let limit = if capped { limit.min(shared_limit) } else { limit };
                        let limit = if over { limit.min(FOOTPRINT_LIMIT) } else { limit };
                        let ci = big.get_or_insert_with(|| caller_info(f, fid, decls, info, done, &orig));
                        choice = choice
                            .filter(|&(cost, _)| {
                                dn.predicate_path.is_some() || {
                                    let left = surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls);
                                    if let Some(c) = charged.as_mut() {
                                        c.1 = Some(left);
                                    }
                                    left <= limit
                                }
                            })
                            .or_else(|| dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true)));
                        // Past the footprint budget, try a replayable cold tail
                        // if the full copy and generic partial plan do not fit.
                        if over && choice.is_none() && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX) {
                            choice = replayable_cold_tail(dn).filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                            cold_tail = choice.is_some();
                        }
                    }
                }
                if pad && decls.func(callee).inline != InlineHint::Always {
                    choice = choice.filter(|&(cost, partial)| !partial && cost <= CLEANUP_THRESHOLD);
                }
                // This only caps an accepted candidate. A rejected call may
                // name a cycle head whose body is intentionally not ready.
                if choice.is_some() && xcrate(callee) && decls.func(callee).inline != InlineHint::Always {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    if !single {
                        let dn = done[callee.index()].get().unwrap();
                        let xlimit = if xoverride.is_none() && lvl_depth != 0 && loop_key_predicate(f, args, &dn.body, &depth, lvl_depth, &mut key_home) {
                            O2_THRESHOLD + O2_THRESHOLD / 2
                        } else {
                            xlimit
                        };
                        choice = match choice {
                            Some((cost, false)) if cost > xlimit => {
                                let plan = dn.partial.as_ref().filter(|p| p.fast_cost <= xlimit);
                                cold_tail = plan.is_none();
                                plan.or(dn.cold_tail.as_ref().filter(|p| dn.partial.is_none() && dn.cost <= COLD_TAIL_MAX && p.fast_cost <= xlimit))
                                    .map(|p| (p.fast_cost, true))
                            }
                            c => c.filter(|&(cost, _)| cost <= xlimit),
                        };
                    }
                }
                // A callee with many call sites (see `MANY_SITES`).
                if lvl_depth == 0 && info.call_sites[callee.index()] >= MANY_SITES && decls.func(callee).inline != InlineHint::Always {
                    let limit = MANY_SITES_THRESHOLD + 4 * nconst;
                    choice = choice.filter(|&(cost, partial)| cost <= limit || (!partial && done[callee.index()].get().is_some_and(|d| d.fits(limit))));
                }
                // Outside loops: drop glue that frees nothing the caller
                // allocated, and shared callees in rare blocks (see
                // `COLD_GLUE_THRESHOLD` and `RARE_SHARED_THRESHOLD`).
                if level >= OptLevel::O2 && lvl_depth == 0 && choice.is_some()
                    && let Some(dn) = done.get(callee.index()).and_then(|d| d.get())
                {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    if d.inline != InlineHint::Always && !single && info.call_sites[callee.index()] >= 2 {
                        let fits = |choice: Option<(usize, bool)>, limit: usize| {
                            choice.is_some_and(|(cost, partial)| cost <= limit + 4 * nconst || (!partial && dn.fits(limit + 4 * nconst)))
                        };
                        if d.drop_glue {
                            let limit = if orig_size >= BIG_CALLER { BIG_CALLER_GLUE_THRESHOLD } else { COLD_GLUE_THRESHOLD };
                            if !fits(choice, limit) && !ends_meet(dn, big.get_or_insert_with(|| caller_info(f, fid, decls, info, done, &orig))) {
                                choice = None;
                            }
                        }
                        // An allocation and its release brought together keep
                        // their limit in a rare block too.
                        if is_rare
                            && !fits(choice, RARE_SHARED_THRESHOLD)
                            && choice.is_some()
                            && !is_leaf(&dn.body, decls)
                            && !(d.drop_glue && ends_meet(dn, big.get_or_insert_with(|| caller_info(f, fid, decls, info, done, &orig))))
                        {
                            choice = None;
                        }
                    }
                }
                // What survives of the full copy at this site, once asked
                // (by the footprint rule or a benefit gate), with its cost.
                let mut survived: Option<(usize, usize)> = charged.and_then(|(c, left)| left.map(|l| (c, l)));
                // A large shared copy needs a benefit (see `BENEFIT_COST`).
                let mut gated = false;
                if info.benefit
                    && !cold
                    && !pad
                    && !ponly
                    && choice.is_some_and(|(cost, partial)| !partial && cost > BENEFIT_COST)
                    && info.call_sites[callee.index()] >= 2
                    && decls.func(callee).inline != InlineHint::Always
                {
                    let d = decls.func(callee);
                    let dn = done[callee.index()].get().unwrap();
                    let fam = info.family[callee.index()];
                    // A recursive family, or a directly recursive callee
                    // (looked at last: it walks the body).
                    let recursive_type = || {
                        (info.family_size[fam as usize] > 1 && fam != info.family[fid.index()])
                            || (callee != fid && direct_callees(&dn.body).any(|g| g == callee))
                    };
                    let error = dn.error_path || errs.get(b.index()).copied().unwrap_or(false);
                    if error || d.drop_glue || recursive_type() {
                        let limit = if lvl_depth > 0 { BENEFIT_COST + BENEFIT_COST / 2 } else { BENEFIT_COST };
                        let (cost, _) = choice.unwrap();
                        let benefit = (dn.predicate_path.is_some() && !error) || {
                            let left = survived.filter(|s| s.0 == cost).map_or_else(
                                || {
                                    let ci = big.get_or_insert_with(|| caller_info(f, fid, decls, info, done, &orig));
                                    surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls)
                                },
                                |s| s.1,
                            );
                            survived = Some((cost, left));
                            if let Some(c) = charged.as_mut().filter(|c| c.0 == cost) {
                                c.1 = Some(left);
                            }
                            left <= limit
                        };
                        if !benefit {
                            gated = true;
                            choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                            // Else the fast side of a replayable cold tail, as
                            // the footprint rule does.
                            if choice.is_none() && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX) {
                                choice = shared_cold_tail_cost(dn, info.call_sites[callee.index()]).filter(|&c| c <= limit).map(|c| (c, true));
                                cold_tail = choice.is_some();
                            }
                        }
                    }
                }
                // A mid-size few-site copy needs a benefit (see `FEW_BENEFIT_COST`).
                if info.few_gate
                    && !gated
                    && !cold
                    && !pad
                    && !ponly
                    && lvl_depth == 0
                    && orig_size >= FOOTPRINT_WRAPPER
                    && choice.is_some_and(|(cost, partial)| !partial && cost > FEW_BENEFIT_COST)
                    && (2..=O3_FEW_SITES).contains(&info.call_sites[callee.index()])
                    && matches!(decls.func(callee).inline, InlineHint::None)
                    && done[callee.index()].get().is_some_and(|d| !is_leaf(&d.body, decls))
                    && big.get_or_insert_with(|| caller_info(f, fid, decls, info, done, &orig)).settled
                {
                    let dn = done[callee.index()].get().unwrap();
                    let (cost, _) = choice.unwrap();
                    let limit = FEW_BENEFIT_COST;
                    let benefit = dn.predicate_path.is_some() || {
                        let left = survived.filter(|s| s.0 == cost).map_or_else(
                            || {
                                let ci = big.as_ref().unwrap();
                                surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls)
                            },
                            |s| s.1,
                        );
                        if let Some(c) = charged.as_mut().filter(|c| c.0 == cost) {
                            c.1 = Some(left);
                        }
                        left <= limit
                    };
                    if !benefit {
                        gated = true;
                        choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                    }
                }
                // Keep the accepted fast path at a normal call. The whole
                // original body is only needed on its diverging cold side.
                // Leave loops, known arguments and stack scalarization to
                // full inlining.
                if level >= OptLevel::O2 && lvl_depth == 0 && !cold && !pad && !xcrate(callee) && nconst == 0 && f.slots.is_empty()
                    && info.call_sites[callee.index()] >= 3
                    && decls.func(callee).inline != InlineHint::Always
                    && choice.is_some_and(|(_, partial)| !partial)
                    && !f.list(args).iter().any(|&a| matches!(f.value_inst_data(a), Some(InstData::Vconst { .. } | InstData::TlsAddr { .. })))
                    && let Some(cost) = shared_cold_tail_cost(done[callee.index()].get().unwrap(), info.call_sites[callee.index()])
                {
                    choice = Some((cost, true));
                    cold_tail = true;
                }
                let mut dropped = false;
                let inner = nested.contains(&b);
                let fits = done.get(callee.index()).and_then(|d| d.get()).is_some_and(|d| {
                    if inner {
                        d.allocs && d.cost <= DROPPED_RESULT_NESTED
                    } else {
                        orig_size <= DROPPED_RESULT_CALLER && d.allocs
                    }
                });
                // (A call that `SHARED_THRESHOLD` or a benefit gate cut down to
                // its fast side still takes the whole body of a result that is
                // dropped at once.)
                if (choice.is_none() || capped || gated) && choice.is_none_or(|(_, partial)| partial) && !ponly && level >= OptLevel::O2 && !cold && fits && f.list(args).iter().any(|&a| slot_of(f, a).is_some()) {
                    let di = dinfo.get_or_insert_with(|| drop_info(f, decls));
                    let hit = dropped_at_once(f, decls, di, b, pos, i);
                    if hit {
                        let whole = should_inline(fid, callee, decls, info, candidate, level, orig_size, cold, lvl_depth, nconst, &consts, false, true).filter(|&(_, partial)| !partial);
                        dropped = whole.is_some();
                        if dropped {
                            choice = whole;
                        }
                    }
                }
                if let Some((cost, _)) = choice {
                    let rep_cost = if lvl_depth == 0 { REPEAT_NOLOOP_COST } else { REPEAT_COST };
                    let counted = cost > rep_cost && !dropped && decls.func(callee).inline != InlineHint::Always;
                    if counted && repeats.get(&callee).copied().unwrap_or(0) >= REPEAT_MAX {
                        choice = None;
                        if !capped_out.contains(&callee) {
                            capped_out.push(callee);
                        }
                    }
                }
                if let Some((cost, partial)) = choice {
                    let always = decls.func(callee).inline == InlineHint::Always;
                    let d = decls.func(callee);
                    let moved = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    if size + cost <= max_size
                        || (always && size + cost <= 200_000)
                        || (dropped && size + cost <= max_size + DROPPED_RESULT_THRESHOLD)
                        || (moved && size + cost <= (max_size + MOVED_BODY_ROOM).min(MAX_CALLER_SIZE))
                    {
                        // Only the full copy the footprint rule judged is charged,
                        // by what survives of it when that was asked.
                        footprint_charge = match charged {
                            Some((c, left)) if !partial && !dropped && c == cost => left.unwrap_or(cost),
                            _ => 0,
                        };
                        pick = Some((pos, i, callee, cost, partial, dropped, !consts.is_empty(), cold_tail, lvl_depth));
                        break;
                    }
                }
            }
        }
        let Some((pos, call, callee, cost, partial, dropped, had_consts, cold_tail, site_depth)) = pick else { continue };
        if block_ponly && let Some(r) = reopened.iter_mut().find(|r| r.0 == callee && r.1 > 0) {
            r.1 -= 1;
        }
        dinfo = None;
        let dn = done[callee.index()].get().unwrap();
        let body = &dn.body;
        let slow = if partial { (if cold_tail { &dn.cold_tail } else { &dn.partial }).as_ref().map(|p| (p, callee)) } else { None };
        let rep_cost = if site_depth == 0 { REPEAT_NOLOOP_COST } else { REPEAT_COST };
        if cost > rep_cost && !dropped && decls.func(callee).inline != InlineHint::Always {
            *repeats.entry(callee).or_insert(0) += 1;
        }
        let (mut blocks, cont) = inline_call_with_partial(f, b, pos, call, body, slow, Some(decls));
        // The calls of the body that are waiting for `inline_late_calls`
        // wait here now.
        for &g in &dn.late {
            if g != fid && !late.contains(&g) {
                late.push(g);
            }
        }
        size += cost;
        if shared_copy && !partial {
            copies += cost;
        }
        footprint_copies += footprint_charge;
        count += 1;
        let d = depth.get(b.index()).copied().unwrap_or(0);
        depth.resize(f.blocks.len(), d);
        for &nb in blocks.iter() {
            depth[nb.index()] = d;
        }
        depth[cont.index()] = d;
        if !rare.is_empty() {
            let r = rare[b.index()];
            rare.resize(f.blocks.len(), r);
        }
        if !in_pad.is_empty() {
            let p = in_pad[b.index()];
            in_pad.resize(f.blocks.len(), p);
        }
        if !errs.is_empty() {
            let e = errs[b.index()];
            errs.resize(f.blocks.len(), e);
        }
        if let Some(&rd) = real_depth.get(&b) {
            real_depth.insert(cont, rd);
        }
        live.resize(f.blocks.len(), false);
        mark_live(f, &[b], &mut live);
        if block_ponly {
            pruned_only.insert(cont);
        }
        if had_consts && !dropped && !only && level >= OptLevel::O2 {
            for &nb in blocks.iter().rev() {
                pruned_only.insert(nb);
                work.push(nb);
            }
            let dead_cost: usize = blocks.iter().filter(|nb| !live[nb.index()]).map(|&nb| f.block_insts(nb).iter().map(|&i| inst_cost(f, i)).sum::<usize>()).sum();
            let mut granted = false;
            for &g in if partial { &[][..] } else { &dn.repeat_capped[..] } {
                let fits = dead_cost / done[g.index()].get().map_or(usize::MAX, |d| d.cost.max(1));
                let n = fits.min(REPEAT_MAX as usize) as u32;
                granted |= n > 0;
                match reopened.iter_mut().find(|r| r.0 == g) {
                    Some(r) => r.1 = (r.1 + n).min(REPEAT_MAX),
                    None if n > 0 => reopened.push((g, n)),
                    None => {}
                }
            }
            if granted && crate::util::may_have_loops(body) {
                let li = crate::util::analyses_loops(body);
                // A full copy clones the callee's layout in order.
                for (&cb, &nb) in body.layout.iter().zip(blocks.iter()) {
                    real_depth.insert(nb, d + li.loop_info().loop_depth(cb));
                }
            }
        }
        if dropped || only {
            if only {
                dropped_only.insert(cont);
            }
            if nested.contains(&b) {
                nested.insert(cont);
            }
            if dropped {
                for &nb in blocks.iter().rev() {
                    dropped_only.insert(nb);
                    nested.insert(nb);
                    work.push(nb);
                }
            }
        }
        blocks.push(cont);
        after.entry(b).or_default().extend(blocks);
        work.push(cont);
        changed = true;
        if count > 10_000 {
            break;
        }
    }
    if changed {
        // Rebuild the layout: inlined blocks follow their call site.
        let mut layout = Vec::with_capacity(f.blocks.len());
        let mut stack: Vec<Block> = Vec::new();
        for &b in f.layout.iter() {
            stack.push(b);
            while let Some(x) = stack.pop() {
                layout.push(x);
                if let Some(list) = after.get(&x) {
                    for &y in list.iter().rev() {
                        stack.push(y);
                    }
                }
            }
        }
        f.layout = layout;
        // Calls inlined at an invoking call share its landing pad now:
        // one pad block per unwind edge again.
        if decls.unwind {
            whizzler_ir::unwind::split_unwind_edges(f);
        }
    }
    changed.then_some(orig_size)
}

/// Inlines `callee` at `call` (the `pos`-th instruction of `b`). Returns the
/// cloned blocks (in callee layout order) and the continuation block.
pub fn inline_call(f: &mut Function, b: Block, pos: usize, call: Inst, callee: &Function) -> (SmallVec<[Block; 4]>, Block) {
    inline_call_with_partial(f, b, pos, call, callee, None, None)
}

#[derive(Default)]
struct InlineCloneScratch {
    bmap: Vec<Block>,
    vmap: Vec<Value>,
    smap: Vec<StackSlot>,
    sigmap: Vec<SigRef>,
}

thread_local! {
    static INLINE_CLONE_SCRATCH: std::cell::RefCell<InlineCloneScratch> = const {
        std::cell::RefCell::new(InlineCloneScratch {
            bmap: Vec::new(),
            vmap: Vec::new(),
            smap: Vec::new(),
            sigmap: Vec::new(),
        })
    };
}

fn inline_call_with_partial(
    f: &mut Function,
    b: Block,
    pos: usize,
    call: Inst,
    callee: &Function,
    partial: Option<(&Partial, FuncId)>,
    decls: Option<&ModuleDecls>,
) -> (SmallVec<[Block; 4]>, Block) {
    let InstData::Call { args, .. } = *f.inst(call) else { unreachable!() };
    let skip = |cb: Block| partial.is_some_and(|(p, _)| p.region[cb.index()]);
    let args: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    let cold = f.blocks[b.index()].cold;
    // Debug info: the source location of the call (0: none, as without
    // debug info).
    let call_loc = f.locs.get(call.index()).copied().unwrap_or(0);

    // Split the block after the call.
    let tail = f.blocks[b.index()].insts.split_off(pos + 1);
    let popped = f.blocks[b.index()].insts.pop();
    debug_assert_eq!(popped, Some(call));
    let cont = f.create_block();
    f.blocks[cont.index()].insts = tail;
    f.blocks[cont.index()].cold = cold;
    // The call results become the continuation's params (no aliases needed;
    // the call instruction is dropped).
    let results: SmallVec<[Value; 2]> = f.inst_results(call).collect();
    for (k, r) in results.into_iter().enumerate() {
        f.values[r.index()].def = ValueDef::Param(cont, k as u16);
        f.blocks[cont.index()].params.push(r);
    }

    // Clone the callee (room for all of it at once).
    f.blocks.reserve(callee.layout.len() + 1);
    f.insts.reserve(callee.insts.len() + 2);
    f.results.reserve(callee.insts.len() + 2);
    f.values.reserve(callee.values.len());
    f.pool.reserve(callee.pool.len());
    let mut sc = INLINE_CLONE_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    sc.bmap.clear();
    sc.bmap.resize(callee.blocks.len(), Block::INVALID);
    sc.vmap.clear();
    sc.vmap.resize(callee.values.len(), Value::INVALID);
    sc.smap.clear();
    sc.sigmap.clear();
    let InlineCloneScratch { mut bmap, mut vmap, mut smap, mut sigmap } = sc;
    let mut blocks: SmallVec<[Block; 4]> = SmallVec::new();
    for &cb in &callee.layout {
        if skip(cb) {
            continue;
        }
        let nb = f.create_block();
        f.blocks[nb.index()].cold = cold || callee.blocks[cb.index()].cold;
        bmap[cb.index()] = nb;
        blocks.push(nb);
    }
    // Partial: the slow side calls the function itself.
    if let Some((p, fid)) = partial {
        let sb = f.create_block();
        f.blocks[sb.index()].cold = cold;
        // Same params as the slow side's first block (the entry's edge
        // still passes them; unused).
        for &q in callee.block_params(p.slow) {
            f.append_block_param(sb, callee.value_type(q));
        }
        let la = f.make_list(&args);
        let tys: SmallVec<[Type; 2]> = callee.sig.returns.iter().map(|a| a.ty).collect();
        let ci = f.make_inst(InstData::Call { callee: fid, args: la }, &tys);
        f.copy_loc(call, ci);
        f.append_inst(sb, ci);
        if p.diverges {
            // Nothing is live across a call that does not come back.
            f.blocks[sb.index()].cold = true;
            let t = f.make_inst(InstData::Trap { code: TrapCode(1) }, &[]);
            f.append_inst(sb, t);
        } else {
            let rs: SmallVec<[Value; 2]> = f.inst_results(ci).collect();
            let jc = f.block_call(cont, &rs);
            let j = f.make_inst(InstData::Jump { dest: jc }, &[]);
            f.append_inst(sb, j);
        }
        // (Every block of the region the rest can name: a cold-tail plan
        // has several sides, all without params.)
        for (x, _) in p.region.iter().enumerate().filter(|(_, r)| **r) {
            bmap[x] = sb;
        }
        blocks.push(sb);
    }
    let centry = callee.layout[0];
    let mut bracketed: SmallVec<[StackSlot; 8]> = SmallVec::new();
    for ((&p, &a), param) in callee.block_params(centry).iter().zip(&args).zip(&callee.sig.params) {
        vmap[p.index()] = if let ArgPurpose::ByVal { size, align } = param.purpose {
            let slot = f.create_stack_slot(size, align);
            bracketed.push(slot);
            let mut state = whizzler_ir::builder::SsaState::default();
            let mut builder = whizzler_ir::builder::FunctionBuilder::new(f, &mut state);
            builder.switch_to_block(b);
            builder.lifetime_start(slot);
            let copy = builder.stack_addr(slot, 0);
            let ptr_ty = builder.func.pointer_type();
            let len = builder.iconst(ptr_ty, i64::from(size));
            builder.memop(MemOpKind::Copy, copy, a, len);
            copy
        } else {
            a
        };
    }
    for &cb in &callee.layout[1..] {
        if skip(cb) {
            continue;
        }
        for &p in callee.block_params(cb) {
            vmap[p.index()] = f.append_block_param(bmap[cb.index()], callee.value_type(p));
        }
    }
    smap.extend(callee.slots.iter().map(|s| f.create_stack_slot(s.size, s.align)));
    // The callee's buffers now live in the caller's frame: the caller is
    // protected at least as strongly as the callee asked to be.
    f.stack_protector = f.stack_protector.max(callee.stack_protector);
    sigmap.extend(callee.sigs.iter().map(|s| f.import_signature(s.clone())));
    // Number the instructions and their results in layout order first:
    // an operand can be defined in a block that follows its use in layout.
    let cloned_blocks = || callee.layout.iter().copied().filter(|&cb| !skip(cb));
    for cb in cloned_blocks() {
        let dest = &mut f.blocks[bmap[cb.index()].index()].insts;
        let insts = callee.block_insts(cb);
        let first = f.results.len();
        dest.extend((first..first + insts.len()).map(Inst::new));
        for &ci in insts {
            let ni = Inst::new(f.results.len());
            let results = callee.results[ci.index()];
            f.results.push(Results { first: f.values.len() as u32, len: results.len });
            if results.len == 1 {
                let r = Value(results.first);
                vmap[r.index()] = f.make_value(callee.value_type(r), ValueDef::Result(ni, 0));
            } else {
                for k in 0..results.len {
                    let r = Value(results.first + u32::from(k));
                    vmap[r.index()] = f.make_value(callee.value_type(r), ValueDef::Result(ni, k));
                }
            }
        }
    }
    // Pass 2: remap operands directly into `f.pool` (specializing on whether
    // `callee` has aliases so compacted callees skip `callee.resolve`).
    #[inline(always)]
    fn remap_cloned_inst<const HAS_ALIASES: bool>(
        f: &mut Function,
        callee: &Function,
        ci: Inst,
        bmap: &[Block],
        vmap: &[Value],
        smap: &[StackSlot],
        sigmap: &[SigRef],
        cont: Block,
    ) -> InstData {
        let mv = |v: Value| -> Value {
            let src = if HAS_ALIASES { callee.resolve(v) } else { v };
            let r = vmap[src.index()];
            debug_assert!(r.is_valid(), "inline: unmapped value {v} in {}", callee.name);
            r
        };
        let list = |f: &mut Function, l: ValueList| -> ValueList {
            if l.is_empty() {
                return ValueList::EMPTY;
            }
            let start = f.pool.len() as u32;
            f.pool.extend(callee.list(l).iter().map(|&v| mv(v)));
            ValueList { start, len: l.len }
        };
        match *callee.inst(ci) {
            InstData::Call { callee: g, args } => InstData::Call { callee: g, args: list(f, args) },
            InstData::CallIndirect { sig, callee: c, args } => {
                InstData::CallIndirect { sig: sigmap[sig.index()], callee: mv(c), args: list(f, args) }
            }
            InstData::Jump { dest } => {
                InstData::Jump { dest: BlockCall { block: bmap[dest.block.index()], args: list(f, dest.args) } }
            }
            InstData::Brif { cond, then_dest, else_dest } => InstData::Brif {
                cond: mv(cond),
                then_dest: BlockCall { block: bmap[then_dest.block.index()], args: list(f, then_dest.args) },
                else_dest: BlockCall { block: bmap[else_dest.block.index()], args: list(f, else_dest.args) },
            },
            InstData::Switch { arg, table } => {
                let t = &callee.switches[table.index()];
                let mut cases = Vec::with_capacity(t.cases.len());
                for &(v, bc) in &t.cases {
                    cases.push((v, BlockCall { block: bmap[bc.block.index()], args: list(f, bc.args) }));
                }
                let default = BlockCall { block: bmap[t.default.block.index()], args: list(f, t.default.args) };
                let table = f.create_switch(SwitchData { cases, default });
                InstData::Switch { arg: mv(arg), table }
            }
            InstData::Return { args } => {
                InstData::Jump { dest: BlockCall { block: cont, args: list(f, args) } }
            }
            InstData::Invoke { normal, unwind, catch } => InstData::Invoke {
                normal: BlockCall { block: bmap[normal.block.index()], args: list(f, normal.args) },
                unwind: BlockCall { block: bmap[unwind.block.index()], args: list(f, unwind.args) },
                catch,
            },
            InstData::StackAddr { slot, offset } => InstData::StackAddr { slot: smap[slot.index()], offset },
            InstData::LifetimeStart { slot } => InstData::LifetimeStart { slot: smap[slot.index()] },
            InstData::LifetimeEnd { slot } => InstData::LifetimeEnd { slot: smap[slot.index()] },
            InstData::Load { ty, flags, addr, offset } if flags.contains(MemFlags::SCOPED) => InstData::Load {
                ty,
                flags: flags.without(MemFlags::SCOPED).without(MemFlags::READONLY),
                addr: mv(addr),
                offset,
            },
            mut d => {
                remap_fixed(&mut d, mv);
                d
            }
        }
    }
    let first_clone = f.insts.len();
    if callee.has_aliases() {
        for &ci in cloned_blocks().flat_map(|cb| callee.block_insts(cb)) {
            let d = remap_cloned_inst::<true>(f, callee, ci, &bmap, &vmap, &smap, &sigmap, cont);
            f.insts.push(d);
        }
    } else {
        for &ci in cloned_blocks().flat_map(|cb| callee.block_insts(cb)) {
            let d = remap_cloned_inst::<false>(f, callee, ci, &bmap, &vmap, &smap, &sigmap, cont);
            f.insts.push(d);
        }
    }
    // Debug info: an instruction of the body keeps its source location
    // (the line table has the callee's line; the frame is the caller's,
    // there are no inlined-subroutine records), or has the call's.
    if call_loc != 0 || !callee.locs.is_empty() {
        f.locs.resize(first_clone, 0);
        f.locs.extend(
            cloned_blocks()
                .flat_map(|cb| callee.block_insts(cb))
                .map(|&ci| callee.locs.get(ci.index()).copied().filter(|&l| l != 0).unwrap_or(call_loc)),
        );
    }
    // Bracket the callee's slots: those without a start of their own begin here, all end on return.
    let mut started = vec![false; callee.slots.len()];
    let mut addressed = vec![false; callee.slots.len()];
    for &ci in cloned_blocks().flat_map(|cb| callee.block_insts(cb)) {
        match *callee.inst(ci) {
            InstData::StackAddr { slot, .. } => addressed[slot.index()] = true,
            InstData::LifetimeStart { slot } => started[slot.index()] = true,
            _ => {}
        }
    }
    for (k, &s) in smap.iter().enumerate() {
        if !addressed[k] {
            continue;
        }
        if !started[k] {
            let i = f.make_inst(InstData::LifetimeStart { slot: s }, &[]);
            f.copy_loc(call, i);
            f.append_inst(b, i);
        }
        bracketed.push(s);
    }
    // Enter the inlined body.
    let entry_call = f.block_call(bmap[centry.index()], &[]);
    let j = f.make_inst(InstData::Jump { dest: entry_call }, &[]);
    f.append_inst(b, j);
    // The call was an invoking call: what unwound out of the callee now
    // unwinds to the call's landing pad. Every call of the inlined body
    // that may unwind and has no unwind edge of its own (the callee's
    // `_Unwind_Resume` calls included) ends its block with an `invoke` to
    // that pad.
    let mut pad = None;
    if let Some(&t) = f.blocks[cont.index()].insts.last()
        && let InstData::Invoke { normal, unwind, catch } = f.insts[t.index()]
        && f.invoking_call(cont).is_none()
    {
        pad = Some(unwind.block);
        f.insts[t.index()] = InstData::Jump { dest: normal };
        let mut k = 0;
        while k < blocks.len() {
            let nb = blocks[k];
            k += 1;
            // The unwinder looks for a handler before it runs any cleanup:
            // under a catching call, the body's own cleanups (which end by
            // resuming, to that pad) must stop the search themselves, or it
            // walks past the frame that catches.
            if catch
                && let Some(&last) = f.blocks[nb.index()].insts.last()
                && let InstData::Invoke { catch: inner, .. } = &mut f.insts[last.index()]
            {
                *inner = true;
            }
            let own = f.invoking_call(nb);
            let insts = &f.blocks[nb.index()].insts;
            let pos = insts.iter().position(|&i| {
                Some(i) != own
                    && match f.insts[i.index()] {
                        InstData::Call { callee, .. } => !decls.is_some_and(|d| d.func(callee).nounwind),
                        InstData::CallIndirect { .. } => true,
                        _ => false,
                    }
            });
            let Some(pos) = pos else { continue };
            let rest_insts = f.blocks[nb.index()].insts.split_off(pos + 1);
            let rest = f.create_block();
            f.blocks[rest.index()].insts = rest_insts;
            f.blocks[rest.index()].cold = f.blocks[nb.index()].cold;
            let ua: SmallVec<[Value; 8]> = f.list(unwind.args).iter().copied().collect();
            let ul = f.make_list(&ua);
            let inv = f.make_inst(
                InstData::Invoke {
                    normal: BlockCall { block: rest, args: ValueList::EMPTY },
                    unwind: BlockCall { block: unwind.block, args: ul },
                    catch,
                },
                &[],
            );
            f.append_inst(nb, inv);
            blocks.insert(k, rest);
        }
    }
    // The callee's frame is gone on return and once it unwinds to the call's landing pad.
    if !bracketed.is_empty() {
        let ends = |f: &mut Function, at: Block, pos: usize| {
            let new: SmallVec<[Inst; 8]> = bracketed
                .iter()
                .map(|&s| {
                    let i = f.make_inst(InstData::LifetimeEnd { slot: s }, &[]);
                    f.copy_loc(call, i);
                    i
                })
                .collect();
            f.blocks[at.index()].insts.splice(pos..pos, new);
        };
        ends(f, cont, 0);
        if let Some(p) = pad
            && p != cont
        {
            let lp = f.blocks[p.index()].insts.first().is_some_and(|&i| matches!(f.insts[i.index()], InstData::LandingPad));
            ends(f, p, usize::from(lp));
        }
    }
    if [bmap.capacity(), vmap.capacity(), smap.capacity(), sigmap.capacity()].into_iter().all(|cap| cap <= 1 << 16) {
        let _ = INLINE_CLONE_SCRATCH.try_with(|s| *s.borrow_mut() = InlineCloneScratch { bmap, vmap, smap, sigmap });
    }
    (blocks, cont)
}

/// Remaps the inline (non-list) operands. Exhaustive on purpose: a new
/// instruction kind must decide here how its operands are remapped.
#[inline]
pub(crate) fn remap_fixed(d: &mut InstData, mv: impl Fn(Value) -> Value) {
    match d {
        InstData::Unary { arg, .. }
        | InstData::Splat { arg, .. }
        | InstData::ExtractLane { arg, .. }
        | InstData::VUnary { arg, .. }
        | InstData::VReduce { arg, .. }
            | InstData::VBitmask { arg, .. } => *arg = mv(*arg),
        InstData::VSelect { args } => {
            for a in args.iter_mut() {
                *a = mv(*a);
            }
        }
        InstData::Binary { args, .. }
        | InstData::Overflow { args, .. }
        | InstData::Icmp { args, .. }
        | InstData::Fcmp { args, .. }
        | InstData::InsertLane { args, .. }
        | InstData::VBinary { args, .. }
        | InstData::VIcmp { args, .. }
        | InstData::VFcmp { args, .. }
        | InstData::Shuffle { args, .. } => {
            args[0] = mv(args[0]);
            args[1] = mv(args[1]);
        }
        InstData::Select { cond, args } => {
            *cond = mv(*cond);
            args[0] = mv(args[0]);
            args[1] = mv(args[1]);
        }
        InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => *addr = mv(*addr),
        InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
            *value = mv(*value);
            *addr = mv(*addr);
        }
        InstData::AtomicRmw { addr, value, .. } => {
            *addr = mv(*addr);
            *value = mv(*value);
        }
        InstData::AtomicCas { addr, expected, replacement, .. } => {
            *addr = mv(*addr);
            *expected = mv(*expected);
            *replacement = mv(*replacement);
        }
        InstData::MemOp { args, .. } => {
            for a in args.iter_mut() {
                *a = mv(*a);
            }
        }
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::Vconst { .. }
        | InstData::VariadicStart
        | InstData::StackAddr { .. }
        | InstData::SymbolAddr { .. }
        | InstData::TlsAddr { .. }
        | InstData::Fence { .. }
        | InstData::LifetimeStart { .. }
        | InstData::LifetimeEnd { .. }
        | InstData::LandingPad
        | InstData::Trap { .. } => {}
        // Operands in value lists / block calls / switch tables are remapped by the caller.
        InstData::Call { .. }
        | InstData::CallIndirect { .. }
        | InstData::Jump { .. }
        | InstData::Brif { .. }
        | InstData::Switch { .. }
        | InstData::Invoke { .. }
        | InstData::Return { .. } => {}
    }
}

/// What the module's roots reach: the functions and the data objects.
/// The roots are everything another object can name (functions and data
/// that are not local), loader initializers, and the personality routine. A body reaches the
/// functions it calls or takes the address of and the data it names; a
/// data object reaches the targets of its relocations.
///
/// References are not counted: a local vtable that only unreached code
/// names keeps none of its methods, and neither do the members of an
/// unreached recursive family keep each other.
fn reachable(m: &Module) -> (BitSet, BitSet) {
    let nf = m.decls.funcs.len();
    let nd = m.decls.datas.len();
    let mut live_f = BitSet::new(nf);
    let mut live_d = BitSet::new(nd);
    let mut work_f: Vec<usize> = Vec::new();
    let mut work_d: Vec<usize> = Vec::new();
    for (i, d) in m.decls.funcs.iter().enumerate() {
        if d.linkage != Linkage::Local {
            live_f.insert(i);
            work_f.push(i);
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality"))
        && live_f.insert(p.index())
    {
        work_f.push(p.index());
    }
    for (i, d) in m.decls.datas.iter().enumerate() {
        if d.is_root() {
            live_d.insert(i);
            work_d.push(i);
        }
    }
    // Parallel pre-extraction of per-function symbol references when the module
    // is large enough; the BFS itself then only touches compact adjacency lists.
    let threads = whizzler_ir::threads::limit().min(nf / 64 + 1);
    let body_refs: Option<Vec<(SmallVec<[u32; 8]>, SmallVec<[u32; 4]>)>> = if threads > 1 && nf >= 128 {
        let mut live_ids: Vec<usize> = Vec::with_capacity(nf);
        for (i, b) in m.bodies.iter().enumerate() {
            if b.is_some() {
                live_ids.push(i);
            }
        }
        let nl = live_ids.len();
        if nl >= 128 {
            let eff_threads = threads.min(nl / 32 + 1);
            if eff_threads > 1 {
                let mut refs: Vec<(SmallVec<[u32; 8]>, SmallVec<[u32; 4]>)> =
                    vec![(SmallVec::new(), SmallVec::new()); nf];
                let slots: Vec<Mutex<Vec<(usize, SmallVec<[u32; 8]>, SmallVec<[u32; 4]>)>>> =
                    (0..eff_threads).map(|_| Mutex::new(Vec::new())).collect();
                let next_chunk = std::sync::atomic::AtomicUsize::new(0);
                let chunk = nl.div_ceil(eff_threads);
                let bodies = &m.bodies;
                let live_ids_ref = &live_ids;
                whizzler_ir::threads::run(eff_threads, || {
                    loop {
                        let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if cid >= eff_threads {
                            break;
                        }
                        let start = (cid * chunk).min(nl);
                        let end = (start + chunk).min(nl);
                        let mut local = Vec::with_capacity(end - start);
                        for &fi in &live_ids_ref[start..end] {
                            let f = bodies[fi].as_ref().unwrap();
                            let mut frefs = SmallVec::<[u32; 8]>::new();
                            let mut drefs = SmallVec::<[u32; 4]>::new();
                            for &b in &f.layout {
                                for &inst in &f.blocks[b.index()].insts {
                                    match f.insts[inst.index()] {
                                        InstData::Call { callee: g, .. }
                                        | InstData::SymbolAddr { sym: Symbol::Func(g), .. } => {
                                            frefs.push(g.0);
                                        }
                                        InstData::SymbolAddr { sym: Symbol::Data(d), .. }
                                        | InstData::TlsAddr { data: d } => {
                                            drefs.push(d.0);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            if !frefs.is_empty() || !drefs.is_empty() {
                                local.push((fi, frefs, drefs));
                            }
                        }
                        *slots[cid].lock().unwrap() = local;
                    }
                });
                for s in slots {
                    for (fi, frefs, drefs) in s.into_inner().unwrap() {
                        refs[fi] = (frefs, drefs);
                    }
                }
                Some(refs)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    loop {
        if let Some(i) = work_f.pop() {
            if let Some(refs) = &body_refs {
                let (frefs, drefs) = &refs[i];
                for &g in frefs {
                    if live_f.insert(g as usize) {
                        work_f.push(g as usize);
                    }
                }
                for &d in drefs {
                    if live_d.insert(d as usize) {
                        work_d.push(d as usize);
                    }
                }
            } else {
                let Some(f) = m.bodies.get(i).and_then(|b| b.as_ref()) else { continue };
                for (_, inst) in f.layout_insts() {
                    match f.inst(inst) {
                        InstData::Call { callee: g, .. } | InstData::SymbolAddr { sym: Symbol::Func(g), .. } => {
                            if live_f.insert(g.index()) {
                                work_f.push(g.index());
                            }
                        }
                        InstData::SymbolAddr { sym: Symbol::Data(d), .. } | InstData::TlsAddr { data: d } => {
                            if live_d.insert(d.index()) {
                                work_d.push(d.index());
                            }
                        }
                        _ => {}
                    }
                }
            }
        } else if let Some(i) = work_d.pop() {
            for r in &m.decls.datas[i].relocs {
                match r.target {
                    Symbol::Func(g) => {
                        if live_f.insert(g.index()) {
                            work_f.push(g.index());
                        }
                    }
                    Symbol::Data(d) => {
                        if live_d.insert(d.index()) {
                            work_d.push(d.index());
                        }
                    }
                }
            }
        } else {
            break;
        }
    }
    (live_f, live_d)
}

/// The local functions with a body, and the local data objects, that the
/// module's roots do not reach (see [`reachable`]).
///
/// Optimizing the module keeps them so: a body only gains references by
/// inlining a function it references, and those are that function's own;
/// a constant read out of a data object is one of its relocations. So
/// what a member is referenced by stays unreached:
/// [`remove_dead_functions`] removes the whole set later, whatever the
/// bodies have become.
fn unreached(m: &Module) -> (BitSet, BitSet) {
    let (live_f, live_d) = reachable(m);
    let mut dead_f = BitSet::new(m.decls.funcs.len());
    for i in 0..m.decls.funcs.len() {
        if !live_f.contains(i) && m.bodies.get(i).is_some_and(|b| b.is_some()) {
            dead_f.insert(i);
        }
    }
    let mut dead_d = BitSet::new(m.decls.datas.len());
    for i in 0..m.decls.datas.len() {
        if !live_d.contains(i) {
            dead_d.insert(i);
        }
    }
    (dead_f, dead_d)
}

/// Removes the bodies of the local functions, and the local data objects,
/// that nothing reaches any more.
pub fn remove_dead_functions(m: &mut Module) {
    let (dead_f, dead_d) = unreached(m);
    free_later((0..m.bodies.len()).filter(|&i| dead_f.contains(i)).filter_map(|i| m.bodies[i].take()).collect());
    whizzler_ir::remove_datas(m, &dead_d);
}

/// Drops `bodies`; many of them on another thread (freeing the thousands
/// of functions a whole program does not use takes milliseconds, and the
/// thread that removes them is the one everything else waits for).
fn free_later(bodies: Vec<Function>) {
    if bodies.len() < 256 {
        return;
    }
    // If the thread cannot be started, the closure is dropped here.
    let _ = std::thread::Builder::new().spawn(move || drop(bodies));
}
