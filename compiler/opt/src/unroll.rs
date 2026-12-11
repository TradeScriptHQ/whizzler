//! Full unrolling of small loops with a constant trip count (O3).
//!
//! Handles loops whose only exit is the header's `brif` on
//! `icmp cc i, N` (either operand order), where `i` is a header param that
//! starts at a constant and is advanced by `iadd i, step` (constant) on every
//! back edge, and `N` is a constant. The trip count is found by simulating
//! the induction variable (bounded). The loop body is cloned once per
//! iteration (back edges go to the next copy's header) followed by a final
//! header copy that jumps to the exit; constant folding and CFG
//! simplification then clean up the copies.
//!
//! A loop of two or more trips must also be worth its copies (see
//! [`worth_copying`]); one trip never grows the code:
//! * a loop that calls a function on its hot path gets the small
//!   [`CALL_BUDGET`]: the call costs far more than the loop test the copies
//!   save, and every copy repeats the argument setup;
//! * an outer loop is unrolled only when that gives each inner loop a trip
//!   count the next round can count (`for j in i + 1..5`); otherwise the
//!   copies only repeat inner loops that stay loops;
//! * a cold loop is not copied at all.
//!
//! `WHIZZLER_UNROLL=k=v,...` changes the limits without a rebuild (A/B runs):
//! `legacy` (none of the three rules above), `calls=N` (the call budget),
//! `nest=0` (outer loops whatever their inner loops), `budget=N` (the O3
//! budget), `log` (print the verdict on each loop of two or more trips to
//! stderr: function, header, trips, size, `copied` or the rule that
//! refused it).

use std::sync::OnceLock;

use whizzler_ir::analysis::{Cfg, DomTree, Loop, LoopInfo};
use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::util::*;
use crate::{OptLevel, PassCtx, fold};

/// Instructions of the copies, `(trips + 1) * size`, allowed for a loop that
/// calls a function outside its cold paths (see [`hot_call`]).
/// Default is uncapped (`usize::MAX`): capping at 64 saved only ~1.1 KB on
/// `whizzler-opt` while adding +0.89% retired instructions on `realworld`,
/// whereas the `nest` and `cold` rules alone save ~38 KB at zero instruction
/// cost. Override with `WHIZZLER_UNROLL=calls=N` for A/B experiments.
const CALL_BUDGET: usize = usize::MAX;

/// What a full unrolling may cost.
#[derive(Copy, Clone, Debug)]
pub struct Limits {
    /// Trips at most.
    pub max_trips: u32,
    /// Instructions of the copies, `(trips + 1) * size`, at most.
    pub budget: usize,
    /// The same, for a loop with a call on its hot path.
    pub call_budget: usize,
    /// Outer loops only when unrolling them makes their inner loops
    /// countable (see [`inner_loop_folds`]).
    pub nest: bool,
    /// Cold loops only when they run once at most.
    pub cold: bool,
}

/// `WHIZZLER_UNROLL` (see the module documentation).
struct Knobs {
    legacy: bool,
    calls: Option<usize>,
    nest: bool,
    budget: Option<usize>,
    log: bool,
}

fn knobs() -> &'static Knobs {
    static K: OnceLock<Knobs> = OnceLock::new();
    K.get_or_init(|| {
        let mut k = Knobs { legacy: false, calls: None, nest: true, budget: None, log: false };
        let s = std::env::var("WHIZZLER_UNROLL").unwrap_or_default();
        for kv in s.split(',') {
            let (key, val) = kv.split_once('=').unwrap_or((kv, "1"));
            let val = val.trim();
            match key.trim() {
                "legacy" => k.legacy = val != "0",
                "calls" => k.calls = val.parse().ok(),
                "nest" => k.nest = val != "0",
                "budget" => k.budget = val.parse().ok(),
                "log" => k.log = val != "0",
                _ => {}
            }
        }
        k
    })
}

/// The limits at `level`.
pub fn limits(level: OptLevel) -> Limits {
    let k = knobs();
    let (max_trips, budget) = match level {
        OptLevel::O3 => (16, k.budget.unwrap_or(400)),
        _ => (8, 48),
    };
    if k.legacy {
        return Limits { max_trips, budget, call_budget: usize::MAX, nest: false, cold: false };
    }
    Limits { max_trips, budget, call_budget: k.calls.unwrap_or(CALL_BUDGET), nest: k.nest, cold: true }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let lim = limits(cx.level);
    // Unrolling an outer loop gives its inner loops constant bounds (e.g.
    // `for i in 0..5 { for j in i+1..5 {..} }`); fold constants and retry.
    let mut changed = false;
    for _ in 0..3 {
        if !unroll(f, cx.decls, &lim) {
            break;
        }
        changed = true;
        // Copies' header params have one constant incoming value; CFG
        // simplification turns them into constants, then fold.
        crate::run_pass("cfg_simplify", f, cx);
        crate::run_pass("instcombine", f, cx);
    }
    changed
}

struct Plan {
    header: Block,
    blocks: Vec<Block>,
    trips: u32,
    /// Edge of the header's brif that exits the loop (0 = then, 1 = else).
    exit_edge: usize,
    iv: Value,
    /// Loop values used outside the loop, with the exit target that
    /// dominates those uses (see [`exit_values`]).
    carried: Vec<(Block, Value)>,
}

#[allow(clippy::too_many_arguments)]
fn analyze(f: &Function, decls: &ModuleDecls, cfg: &Cfg, dt: &DomTree, li: &LoopInfo, l: &Loop, lim: &Limits, log: bool) -> Option<Plan> {
    let (max_trips, budget) = (lim.max_trips, lim.budget);
    let h = l.header;
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    // Nested loops are cloned along with the outer body (their own trip
    // counts are handled by a later round); `size` counts all their blocks.
    let size: usize = l.blocks.iter().map(|&b| f.block_size(b)).sum();
    // The header's exit, plus possibly early exits from the body (e.g.
    // `iter().any(..)` over a constant array). With early exits, no value
    // defined in the loop may be used outside it except through branch
    // arguments: each copy passes its own values on its own exit edges.
    let mut early_exit = false;
    for &b in &l.blocks {
        for s in f.successors(b) {
            if !in_loop.contains(s.index()) && b != h {
                early_exit = true;
            }
        }
    }
    let t = f.terminator(h)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return None };
    let (tin, ein) = (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index()));
    if tin == ein {
        return None;
    }
    let exit_edge = if tin { 1 } else { 0 };
    // One entering edge.
    let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
    if outside.len() != 1 {
        return None;
    }
    let pt = f.terminator(outside[0])?;
    let mut entry_edges = 0;
    let mut init_args: Option<ValueList> = None;
    for e in 0..num_edges(f, pt) {
        let bc = edge(f, pt, e);
        if bc.block == h {
            entry_edges += 1;
            init_args = Some(bc.args);
        }
    }
    if entry_edges != 1 {
        return None;
    }
    let init_args = init_args?;
    // Condition: `icmp cc i, N` with i a header param, or `brif i` itself
    // (= `i != 0`, e.g. a one-chunk `swap_nonoverlapping` loop). N is a
    // constant, or (for `eq`/`ne`, e.g. slice iterators `ptr == end`) any
    // loop-invariant value with the same symbolic base as i's start.
    let params = f.block_params(h);
    let cond_r = f.resolve(cond);
    let (cc, iv, nval, iv_left) = if params.contains(&cond_r) {
        (IntCC::Ne, cond_r, None, true)
    } else {
        let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(cond)? else { return None };
        let (a, b) = (strip_nonnull(f, a), strip_nonnull(f, b));
        if params.contains(&a) && !params.contains(&b) {
            (cc, a, Some(b), true)
        } else if params.contains(&b) && !params.contains(&a) {
            (cc, b, Some(a), false)
        } else {
            return None;
        }
    };
    let ty = f.value_type(iv);
    let pidx = params.iter().position(|&p| p == iv)?;
    // A preheader may hand the start value on as its own param.
    let mut init_v = f.resolve(f.list(init_args)[pidx]);
    for _ in 0..4 {
        let ValueDef::Param(pb, i) = f.values[init_v.index()].def else { break };
        let &[pp] = cfg.preds(pb) else { break };
        let Some(pt) = f.terminator(pp) else { break };
        let mut src: SmallVec<[Value; 2]> = SmallVec::new();
        for e in 0..num_edges(f, pt) {
            let bc = edge(f, pt, e);
            if bc.block == pb {
                src.push(f.resolve(f.list(bc.args)[i as usize]));
            }
        }
        let &[v] = &src[..] else { break };
        init_v = v;
    }
    // Every back edge advances iv by the same constant.
    let mut step: Option<u128> = None;
    for &b in &l.blocks {
        let bt = f.terminator(b)?;
        for e in 0..num_edges(f, bt) {
            let bc = edge(f, bt, e);
            if bc.block != h {
                continue;
            }
            let arg = f.resolve(f.list(bc.args)[pidx]);
            let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(arg)? else { return None };
            // `iv + k` or `k + iv`.
            let k = if strip_nonnull(f, x) == iv {
                y
            } else if strip_nonnull(f, y) == iv {
                x
            } else {
                return None;
            };
            let s = const_expr(f, k, 0)?;
            if step.is_some_and(|p| p != s) {
                return None;
            }
            step = Some(s);
        }
    }
    let step = step?;
    let const_n = match nval {
        None => Some(0),
        Some(n) => const_expr(f, n, 0),
    };
    let mut trips = 0u32;
    if let (Some(n), Some(init)) = (const_n, const_expr(f, init_v, 0)) {
        // Constant bounds: simulate exactly in the IV's type.
        let mut x = init;
        loop {
            let c = if iv_left { fold::icmp(cc, ty, x, n) } else { fold::icmp(cc, ty, n, x) };
            let stay = if exit_edge == 1 { c } else { !c };
            if !stay {
                break;
            }
            trips += 1;
            if trips > max_trips || (trips as usize + 1) * size > budget {
                return None;
            }
            x = mask(ty, x.wrapping_add(step));
        }
    } else {
        // Symbolic bounds: same base, constant offsets, equality exit.
        let n = nval?;
        if !matches!(cc, IntCC::Eq | IntCC::Ne) || ty != f.pointer_type() {
            return None;
        }
        // N must be defined outside the loop.
        if let Some(ni) = f.value_inst(n)
            && l.blocks.iter().any(|&b| f.block_insts(b).contains(&ni))
        {
            return None;
        }
        let (bi, mut x) = affine(f, init_v);
        let (bn, nk) = affine(f, n);
        if bi != bn || bi == AffBase::Const {
            return None;
        }
        let step = step as u64 as i64;
        if step == 0 {
            return None;
        }
        // (Offsets add up modulo 2^64; a narrower IV compares modulo its
        // own width, which divides it.)
        let width = ty.mask() as i64;
        loop {
            let eq = (x ^ nk) & width == 0;
            let c = if cc == IntCC::Eq { eq } else { !eq };
            let stay = if exit_edge == 1 { c } else { !c };
            if !stay {
                break;
            }
            trips += 1;
            if trips > max_trips || (trips as usize + 1) * size > budget {
                return None;
            }
            x = x.wrapping_add(step);
        }
    }
    if trips >= 2 && !worth_copying(f, decls, cfg, li, l, &in_loop, iv, trips, size, lim, log) {
        return None;
    }
    // Last: this walks the whole function, and most loops were turned
    // down above.
    let carried = if early_exit && loop_values_used_outside(f, &l.blocks, &in_loop) {
        exit_values(f, cfg, dt, &l.blocks, &in_loop)?
    } else {
        Vec::new()
    };
    Some(Plan { header: h, blocks: l.blocks.clone(), trips, exit_edge, iv, carried })
}

/// The value of `v` if it is an integer constant, or arithmetic on constants
/// that is not folded yet. The early pipeline ends with CFG simplification,
/// which turns block parameters with one incoming value into that value, and
/// nothing folds before this pass: the bound `len - (len & 7)` of an inlined
/// `Hasher::write` of 8 bytes is still spelled out.
fn const_expr(f: &Function, v: Value, depth: u32) -> Option<u128> {
    let v = f.resolve(v);
    if let Some((_, k)) = iconst_of(f, v) {
        return Some(k);
    }
    if depth >= 6 {
        return None;
    }
    let ty = f.value_type(v);
    if !ty.is_int() || ty.bits() > 64 {
        return None;
    }
    match *f.value_inst_data(v)? {
        InstData::Binary { op, args: [a, b] } => {
            if f.value_type(a) != ty || f.value_type(b) != ty {
                return None;
            }
            let (x, y) = (const_expr(f, a, depth + 1)?, const_expr(f, b, depth + 1)?);
            fold::binary(op, ty, x, y)
        }
        _ => None,
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum AffBase {
    Const,
    Slot(StackSlot),
    Sym(Symbol),
    Val(Value),
}

/// `v` as `base + offset` (looking through constant adds, `stack_addr`
/// offsets and `nonnull` markers).
fn affine(f: &Function, v: Value) -> (AffBase, i64) {
    let mut v = f.resolve(v);
    let mut off = 0i64;
    for _ in 0..32 {
        match f.value_inst_data(v) {
            Some(&InstData::Iconst { imm, .. }) => return (AffBase::Const, off.wrapping_add(imm)),
            Some(&InstData::StackAddr { slot, offset }) => return (AffBase::Slot(slot), off.wrapping_add(offset as i64)),
            Some(&InstData::SymbolAddr { sym, offset }) => return (AffBase::Sym(sym), off.wrapping_add(offset as i64)),
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = f.resolve(arg),
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                if let Some((_, k)) = iconst_of(f, y) {
                    off = off.wrapping_add(k as u64 as i64);
                    v = f.resolve(x);
                } else if let Some((_, k)) = iconst_of(f, x) {
                    off = off.wrapping_add(k as u64 as i64);
                    v = f.resolve(y);
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (AffBase::Val(v), off)
}

/// `v` without `nonnull` markers (pointer induction variables).
fn strip_nonnull(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    v
}

/// Whether `trips` (two or more) copies of loop `l` pay for the code they
/// add (see the module documentation). `WHIZZLER_UNROLL=log` prints each
/// verdict.
#[allow(clippy::too_many_arguments)]
fn worth_copying(f: &Function, decls: &ModuleDecls, cfg: &Cfg, li: &LoopInfo, l: &Loop, in_loop: &BitSet, iv: Value, trips: u32, size: usize, lim: &Limits, log: bool) -> bool {
    let refused = refusal(f, decls, cfg, li, l, in_loop, iv, trips, size, lim);
    if log && knobs().log {
        eprintln!("unroll {}: {} x{} ({} insts): {}", f.name, l.header, trips, size, refused.unwrap_or("copied"));
    }
    refused.is_none()
}

/// Why [`worth_copying`] turns the loop down, if it does.
#[allow(clippy::too_many_arguments)]
fn refusal(f: &Function, decls: &ModuleDecls, cfg: &Cfg, li: &LoopInfo, l: &Loop, in_loop: &BitSet, iv: Value, trips: u32, size: usize, lim: &Limits) -> Option<&'static str> {
    if lim.cold && f.blocks[l.header.index()].cold {
        return Some("cold");
    }
    let inner = |o: &&Loop| o.header != l.header && in_loop.contains(o.header.index());
    let calls = (trips as usize + 1) * size > lim.call_budget;
    let nested = lim.nest && li.loops.iter().any(|o| inner(&o));
    if !calls && !nested {
        return None;
    }
    let fc = FoldCx::new(f, l.header, &l.blocks, in_loop, iv);
    if calls && hot_call(f, decls, &l.blocks, &fc) {
        return Some("calls");
    }
    if nested && !li.loops.iter().filter(inner).all(|o| inner_loop_folds(f, cfg, o, &fc)) {
        return Some("nest");
    }
    None
}

/// What a loop value is in each copy of the body.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Fold {
    /// The same in every copy: a constant, or a value from outside the loop.
    Fixed,
    /// Arithmetic on the loop's induction values (and fixed values): a
    /// constant, or a constant offset from a fixed base, in each copy.
    Iv,
    /// Anything else (loads, calls, values carried around the loop).
    Varies,
}

/// A loop's instructions and induction values, for [`FoldCx::class`].
struct FoldCx<'a> {
    in_loop: &'a BitSet,
    insts: BitSet,
    /// Header params that the back edges advance by a constant.
    ivs: SmallVec<[Value; 4]>,
    /// Header params that the back edges pass on unchanged.
    fixed: SmallVec<[Value; 4]>,
}

impl<'a> FoldCx<'a> {
    fn new(f: &Function, header: Block, blocks: &[Block], in_loop: &'a BitSet, iv: Value) -> Self {
        let mut insts = BitSet::new(f.insts.len());
        for &b in blocks {
            for &i in f.block_insts(b) {
                insts.insert(i.index());
            }
        }
        let mut ivs: SmallVec<[Value; 4]> = SmallVec::new();
        let mut fixed: SmallVec<[Value; 4]> = SmallVec::new();
        for (q, &p) in f.block_params(header).iter().enumerate() {
            match param_step(f, header, blocks, q) {
                Some(true) => ivs.push(p),
                Some(false) => fixed.push(p),
                None => {}
            }
        }
        if !ivs.contains(&iv) {
            ivs.push(iv);
        }
        FoldCx { in_loop, insts, ivs, fixed }
    }

    /// The class of `v`. With `loads`, a load from an address of class
    /// [`Fold::Iv`] is one too (an entry of a constant table, by copy).
    fn class(&self, f: &Function, v: Value, loads: bool, depth: u32) -> Fold {
        let v = strip_nonnull(f, v);
        if self.ivs.contains(&v) {
            return Fold::Iv;
        }
        if self.fixed.contains(&v) {
            return Fold::Fixed;
        }
        let i = match f.value_def(v) {
            ValueDef::Result(i, _) => i,
            ValueDef::Param(b, _) => return if self.in_loop.contains(b.index()) { Fold::Varies } else { Fold::Fixed },
            ValueDef::Alias(_) => return Fold::Varies,
        };
        if !self.insts.contains(i.index()) {
            return Fold::Fixed;
        }
        if depth >= 8 {
            return Fold::Varies;
        }
        let c = |a: Value| self.class(f, a, loads, depth + 1);
        match *f.inst(i) {
            InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::StackAddr { .. } | InstData::SymbolAddr { .. } => Fold::Fixed,
            InstData::Unary { arg, .. } => c(arg),
            InstData::Binary { args: [a, b], .. } | InstData::Icmp { args: [a, b], .. } => c(a).max(c(b)),
            InstData::Select { cond, args: [a, b] } => c(cond).max(c(a)).max(c(b)),
            InstData::Load { addr, .. } if loads && c(addr) == Fold::Iv => Fold::Iv,
            _ => Fold::Varies,
        }
    }
}

/// How the back edges to `h` from `blocks` pass param `q` of `h`:
/// `Some(true)` if each passes it plus a constant or unchanged and one adds
/// a constant, `Some(false)` if each passes it unchanged, `None` otherwise.
fn param_step(f: &Function, h: Block, blocks: &[Block], q: usize) -> Option<bool> {
    let p = f.block_params(h)[q];
    let mut stepped = false;
    for &b in blocks {
        let t = f.terminator(b)?;
        for e in 0..num_edges(f, t) {
            let bc = edge(f, t, e);
            if bc.block != h {
                continue;
            }
            let a = strip_nonnull(f, f.list(bc.args)[q]);
            if a == p {
                continue;
            }
            let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(a)? else { return None };
            let k = if strip_nonnull(f, x) == p {
                y
            } else if strip_nonnull(f, y) == p {
                x
            } else {
                return None;
            };
            const_expr(f, k, 0)?;
            stepped = true;
        }
    }
    Some(stepped)
}

/// Whether a loop block outside the cold paths calls a function, other than
/// a `noreturn` or cold one (a panic) and a `memcmp`/`bcmp` of a length that
/// is a constant in each copy (instcombine expands those into loads, as in
/// `["ab", "xyz"].iter().any(|p| s.starts_with(p))`).
fn hot_call(f: &Function, decls: &ModuleDecls, blocks: &[Block], fc: &FoldCx) -> bool {
    for &b in blocks {
        if f.blocks[b.index()].cold {
            continue;
        }
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Call { callee, args } => {
                    let d = decls.func(callee);
                    if d.noreturn || d.cold {
                        continue;
                    }
                    let cmp = d.linkage == Linkage::Import && matches!(d.name.as_str(), "memcmp" | "bcmp");
                    let folds = |&n: &Value| const_expr(f, n, 0).is_some() || fc.class(f, n, true, 0) == Fold::Iv;
                    if cmp && f.list(args).get(2).is_some_and(folds) {
                        continue;
                    }
                    return true;
                }
                InstData::CallIndirect { .. } => return true,
                _ => {}
            }
        }
    }
    false
}

/// Whether unrolling the outer loop gives inner loop `o` a trip count that
/// the next round can count: the exit test in `o`'s header compares values
/// of class [`Fold::Iv`] or [`Fold::Fixed`] (an induction param of `o`, by
/// its start value), and at least one of them goes through the outer
/// loop's induction values (`for j in i + 1..5`, `for x in &a[i + 1..]`).
fn inner_loop_folds(f: &Function, cfg: &Cfg, o: &Loop, fc: &FoldCx) -> bool {
    let ih = o.header;
    let Some(t) = f.terminator(ih) else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
    if o.blocks.contains(&then_dest.block) == o.blocks.contains(&else_dest.block) {
        return false;
    }
    let params = f.block_params(ih);
    let cond = f.resolve(cond);
    let tested: SmallVec<[Value; 2]> = if params.contains(&cond) {
        SmallVec::from_slice(&[cond])
    } else if let Some(&InstData::Icmp { args: [a, b], .. }) = f.value_inst_data(cond) {
        SmallVec::from_slice(&[strip_nonnull(f, a), strip_nonnull(f, b)])
    } else {
        return false;
    };
    let mut through_iv = false;
    for v in tested {
        let class = match params.iter().position(|&p| p == v) {
            Some(q) => {
                if param_step(f, ih, &o.blocks, q).is_none() {
                    return false;
                }
                // Its start value, on the edges entering `o`.
                let mut c: Option<Fold> = None;
                for &p in cfg.preds(ih) {
                    if o.blocks.contains(&p) {
                        continue;
                    }
                    let Some(pt) = f.terminator(p) else { return false };
                    for e in 0..num_edges(f, pt) {
                        let bc = edge(f, pt, e);
                        if bc.block == ih {
                            let k = fc.class(f, f.list(bc.args)[q], false, 0);
                            c = Some(c.map_or(k, |c| c.max(k)));
                        }
                    }
                }
                c.unwrap_or(Fold::Varies)
            }
            None => fc.class(f, v, false, 0),
        };
        match class {
            Fold::Varies => return false,
            Fold::Iv => through_iv = true,
            Fold::Fixed => {}
        }
    }
    through_iv
}

/// The loop values used outside the loop, each with the exit target (a
/// block outside the loop that one edge enters, from the loop) dominating
/// its uses there; `None` if a use has no such block. The value can then
/// reach its uses as an argument of that edge:
/// ```text
/// b (in loop): brif c, s, next        b: brif c, s(max), next
/// s: use(max)                    =>   s(m): use(m)
/// ```
/// (`for i in 1..4 { let max = max_scalar_value(i); if .. { push(start,
/// max); .. } }` in regex-syntax's `Utf8Sequences`), and every copy of the
/// body passes its own.
fn exit_values(f: &Function, cfg: &Cfg, dt: &DomTree, blocks: &[Block], in_loop: &BitSet) -> Option<Vec<(Block, Value)>> {
    let mut def = BitSet::new(f.values.len());
    let mut targets: SmallVec<[Block; 4]> = SmallVec::new();
    for &b in blocks {
        for &p in f.block_params(b) {
            def.insert(p.index());
        }
        for &i in f.block_insts(b) {
            for r in f.inst_results(i) {
                def.insert(r.index());
            }
        }
        let succs = f.successors(b);
        for &s in &succs {
            if !in_loop.contains(s.index()) && cfg.preds(s) == [b] && succs.iter().filter(|&&x| x == s).count() == 1 {
                targets.push(s);
            }
        }
    }
    let mut out: Vec<(Block, Value)> = Vec::new();
    for &u in &f.layout {
        if in_loop.contains(u.index()) {
            continue;
        }
        let mut ok = true;
        for &i in f.block_insts(u) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if def.contains(v.index()) {
                    match targets.iter().find(|&&s| dt.dominates(s, u)) {
                        Some(&s) if dt.is_reachable(u) => {
                            if !out.contains(&(s, v)) {
                                out.push((s, v));
                            }
                        }
                        _ => ok = false,
                    }
                }
            });
        }
        if !ok {
            return None;
        }
    }
    Some(out)
}

/// Passes the plan's `carried` values to their exit targets as arguments.
fn carry_exit_values(f: &mut Function, p: &Plan, dt: &DomTree) {
    for &(s, v) in &p.carried {
        let np = f.append_block_param(s, f.value_type(v));
        for &b in &p.blocks {
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == s {
                    append_edge_args(f, t, e, &[v]);
                }
            }
        }
        for bi in 0..f.layout.len() {
            let u = f.layout[bi];
            if !dt.dominates(s, u) || !dt.is_reachable(u) || p.blocks.contains(&u) {
                continue;
            }
            for k in 0..f.blocks[u.index()].insts.len() {
                let i = f.blocks[u.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |a| hit |= f.resolve(a) == v);
                if hit {
                    crate::thread::clone_lists(f, i);
                    resolve_args(f, i);
                    f.map_args(i, |a| if a == v { np } else { a });
                }
            }
        }
    }
}

/// Whether a value defined in the loop is used outside it other than as a
/// branch argument of a loop block's exit edge.
pub(crate) fn loop_values_used_outside(f: &Function, blocks: &[Block], in_loop: &BitSet) -> bool {
    let mut def = BitSet::new(f.values.len());
    for &b in blocks {
        for &p in f.block_params(b) {
            def.insert(p.index());
        }
        for &i in f.block_insts(b) {
            for r in f.inst_results(i) {
                def.insert(r.index());
            }
        }
    }
    let mut used = false;
    for &b in &f.layout {
        if in_loop.contains(b.index()) {
            continue;
        }
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| used |= def.contains(f.resolve(v).index()));
        }
    }
    used
}

pub fn unroll(f: &mut Function, decls: &ModuleDecls, lim: &Limits) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let removed = remove_unreachable_blocks(f);
    let ana = crate::util::analyses_loops(f);
    let (dt, li) = (ana.dom_tree(), ana.loop_info());
    if li.loops.is_empty() {
        return removed;
    }
    let plans = plans(f, decls, &ana.cfg, dt, li, lim, true);
    if plans.is_empty() {
        return removed;
    }
    // (Before any copy is made: the dominator tree is of this function.)
    for p in &plans {
        carry_exit_values(f, p, dt);
    }
    for p in &plans {
        apply(f, p, dt);
    }
    crate::util::resolve_aliases(f);
    remove_unreachable_blocks(f);
    true
}

/// The loops one round of [`unroll`] copies: non-overlapping, innermost first.
fn plans(f: &Function, decls: &ModuleDecls, cfg: &Cfg, dt: &DomTree, li: &LoopInfo, lim: &Limits, log: bool) -> Vec<Plan> {
    let mut plans = Vec::new();
    let mut taken = BitSet::new(f.blocks.len());
    for l in li.loops.iter().rev() {
        if l.blocks.iter().any(|b| taken.contains(b.index())) {
            continue;
        }
        if let Some(p) = analyze(f, decls, cfg, dt, li, l, lim, log) {
            for &b in &p.blocks {
                taken.insert(b.index());
            }
            plans.push(p);
        }
    }
    plans
}

/// Cost the first [`unroll`] round under `lim` adds to `f` per loop header: copies keep what does not fold.
pub fn copies_cost(f: &Function, decls: &ModuleDecls, lim: &Limits, cost: impl Fn(&Function, Inst) -> usize) -> SmallVec<[(Block, usize); 2]> {
    let mut out = SmallVec::new();
    if !may_have_loops(f) {
        return out;
    }
    let ana = crate::util::analyses_loops(f);
    let (dt, li) = (ana.dom_tree(), ana.loop_info());
    if li.loops.is_empty() {
        return out;
    }
    for p in plans(f, decls, &ana.cfg, dt, li, lim, false) {
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &p.blocks {
            in_loop.insert(b.index());
        }
        let fc = FoldCx::new(f, p.header, &p.blocks, &in_loop, p.iv);
        let test = f.terminator(p.header);
        let (mut whole, mut kept) = (0usize, 0usize);
        for &b in &p.blocks {
            for &i in f.block_insts(b) {
                let c = cost(f, i);
                whole += c;
                let folds = Some(i) == test
                    || match *f.inst(i) {
                        InstData::Brif { cond, .. } => fc.class(f, cond, false, 0) != Fold::Varies,
                        _ => f.inst_results(i).next().is_some_and(|r| fc.class(f, r, false, 0) != Fold::Varies),
                    };
                if !folds {
                    kept += c;
                }
            }
        }
        let extra = (p.trips as usize * kept).saturating_sub(whole);
        if extra > 0 {
            out.push((p.header, extra));
        }
    }
    out
}

fn apply(f: &mut Function, p: &Plan, dt: &DomTree) {
    let h = p.header;
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &p.blocks {
        in_loop.insert(b.index());
    }
    // Loop blocks in RPO (defs before uses).
    let order: Vec<Block> = dt.rpo.iter().copied().filter(|b| in_loop.contains(b.index())).collect();
    let k = p.trips as usize;
    // Block copies: copies[j][b] for j in 0..=k (copy k: header only).
    let mut copies: Vec<FxHashMap<Block, Block>> = Vec::with_capacity(k + 1);
    for j in 0..=k {
        let mut m = FxHashMap::default();
        for &b in &order {
            if j == k && b != h {
                continue;
            }
            let nb = f.create_block();
            f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
            m.insert(b, nb);
        }
        copies.push(m);
    }
    let mut vmaps: Vec<FxHashMap<Value, Value>> = vec![FxHashMap::default(); k + 1];
    for j in 0..=k {
        for &b in &order {
            let Some(&nb) = copies[j].get(&b) else { continue };
            let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
            for pv in params {
                let np = f.append_block_param(nb, f.value_type(pv));
                vmaps[j].insert(pv, np);
            }
        }
    }
    let ht = f.terminator(h).unwrap();
    let exit_bc = edge(f, ht, p.exit_edge);
    let stay_bc = edge(f, ht, 1 - p.exit_edge);
    for j in 0..=k {
        for &b in &order {
            let Some(&nb) = copies[j].get(&b) else { continue };
            let insts: Vec<Inst> = f.block_insts(b).to_vec();
            for i in insts {
                let d = *f.inst(i);
                if d.is_terminator() && b == h {
                    // The header's branch outcome is known in every copy:
                    // stay in the loop for copies 0..k, exit in copy k.
                    let (bc, target) = if j == k {
                        (exit_bc, exit_bc.block)
                    } else if stay_bc.block == h {
                        (stay_bc, copies[j + 1][&h])
                    } else {
                        (stay_bc, copies[j][&stay_bc.block])
                    };
                    let vals: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| remap_value(f, &vmaps[j], v)).collect();
                    let dest = f.block_call(target, &vals);
                    let ni = f.make_inst(InstData::Jump { dest }, &[]);
                    f.append_inst(nb, ni);
                    continue;
                }
                let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
                let ni = f.make_inst(d, &tys);
                f.copy_loc(i, ni);
                let olds: SmallVec<[Value; 2]> = f.inst_results(i).collect();
                for (r, o) in olds.iter().enumerate() {
                    let nr = f.result(ni, r);
                    vmaps[j].insert(*o, nr);
                }
                // Remap operands and successors.
                remap_inst(f, ni, &vmaps[j]);
                if d.is_terminator() {
                    let n = num_edges(f, ni);
                    for e in 0..n {
                        let bc = edge(f, ni, e);
                        let target = if bc.block == h {
                            copies[j + 1][&h]
                        } else if let Some(&c) = copies[j].get(&bc.block) {
                            c
                        } else {
                            bc.block
                        };
                        edge_mut(f, ni, e).block = target;
                    }
                }
                f.append_inst(nb, ni);
            }
        }
    }
    // Enter copy 0 instead of the loop.
    let c0 = copies[0][&h];
    for &pb in f.layout.clone().iter() {
        if in_loop.contains(pb.index()) {
            continue;
        }
        if let Some(t) = f.terminator(pb) {
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    edge_mut(f, t, e).block = c0;
                }
            }
        }
    }
    // Outside uses of header values now refer to the last header copy.
    let hvals: Vec<Value> = f
        .block_params(h)
        .iter()
        .copied()
        .chain(f.block_insts(h).iter().flat_map(|&i| f.inst_results(i).collect::<SmallVec<[Value; 2]>>()))
        .collect();
    for v in hvals {
        if let Some(&nv) = vmaps[k].get(&v) {
            f.replace_uses(v, nv);
        }
    }
    // Layout: copies replace the loop at the header's position.
    let mut layout = Vec::with_capacity(f.layout.len() + (k + 1) * order.len());
    for &b in &f.layout {
        if b == h {
            for copy in &copies[..=k] {
                for &ob in &order {
                    if let Some(&c) = copy.get(&ob) {
                        layout.push(c);
                    }
                }
            }
        } else if !in_loop.contains(b.index()) {
            layout.push(b);
        }
    }
    f.layout = layout;
}

pub(crate) fn remap_value(f: &Function, m: &FxHashMap<Value, Value>, v: Value) -> Value {
    let v = f.resolve(v);
    m.get(&v).copied().unwrap_or(v)
}

/// Remaps operands (incl. branch args, which get fresh lists) of a cloned
/// instruction.
pub(crate) fn remap_inst(f: &mut Function, i: Inst, m: &FxHashMap<Value, Value>) {
    // Fresh value lists so the original instruction is untouched.
    match *f.inst(i) {
        InstData::Call { callee, args } => {
            let vals: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| remap_value(f, m, v)).collect();
            let args = f.make_list(&vals);
            f.insts[i.index()] = InstData::Call { callee, args };
            return;
        }
        InstData::CallIndirect { sig, callee, args } => {
            let vals: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| remap_value(f, m, v)).collect();
            let args = f.make_list(&vals);
            f.insts[i.index()] = InstData::CallIndirect { sig, callee: remap_value(f, m, callee), args };
            return;
        }
        InstData::Return { args } => {
            let vals: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| remap_value(f, m, v)).collect();
            let args = f.make_list(&vals);
            f.insts[i.index()] = InstData::Return { args };
            return;
        }
        InstData::Switch { arg, table } => {
            let t = f.switches[table.index()].clone();
            let mut nt = t.clone();
            for (k, (_, bc)) in t.cases.iter().enumerate() {
                let vals: SmallVec<[Value; 8]> = f.list(bc.args).iter().map(|&v| remap_value(f, m, v)).collect();
                nt.cases[k].1.args = f.make_list(&vals);
            }
            let vals: SmallVec<[Value; 8]> = f.list(t.default.args).iter().map(|&v| remap_value(f, m, v)).collect();
            nt.default.args = f.make_list(&vals);
            let table = f.create_switch(nt);
            f.insts[i.index()] = InstData::Switch { arg: remap_value(f, m, arg), table };
            return;
        }
        _ => {}
    }
    if f.inst(i).is_terminator() {
        let n = num_edges(f, i);
        for e in 0..n {
            let bc = edge(f, i, e);
            let vals: SmallVec<[Value; 8]> = f.list(bc.args).iter().map(|&v| remap_value(f, m, v)).collect();
            edge_mut(f, i, e).args = f.make_list(&vals);
        }
        if let InstData::Brif { cond, .. } = *f.inst(i) {
            let c = remap_value(f, m, cond);
            if let InstData::Brif { cond, .. } = f.inst_mut(i) {
                *cond = c;
            }
        }
        return;
    }
    let args = f.inst_args(i);
    let mapped: SmallVec<[Value; 4]> = args.iter().map(|&v| remap_value(f, m, v)).collect();
    let mut k = 0;
    f.map_args(i, |_| {
        let r = mapped[k];
        k += 1;
        r
    });
}
