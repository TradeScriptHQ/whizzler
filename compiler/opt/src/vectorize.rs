//! Loop vectorizer (`loop_vectorize`).
//!
//! Handles innermost counted loops of the shape left by rustc lowering plus
//! the scalar pipeline (top-tested, the body a chain of blocks):
//!
//! ```text
//! H(p, r, ..):  c = icmp ult p, n ; brif c, B1, E(..)
//! B1:           ... ; brif p <u len, B2, Panic(..)
//! B2:           ... ; jump H(p + 1, r + x, ..)
//! ```
//!
//! * Side exits (bounds checks, invariant tests) join the guard: if the vector iterations could take one, the original loop runs.
//! * `p` is an induction (`p + step`, step a power of two) compared with a
//!   loop-invariant bound (`ult`, `slt` or `ne`). Other header params must be
//!   inductions too, integer reductions (`iadd isub smin smax umin umax` of
//!   the param and a value, the param used nowhere else) or unchanged.
//!   Float reductions are never vectorized (no reassociation without
//!   fast-math).
//! * Only what the stores and reductions need is vectorized: unit-stride
//!   loads and stores (address = loop-invariant base + induction * element
//!   size), lane-wise arithmetic expressible with the vector instructions,
//!   compares feeding selects. Address arithmetic stays scalar (computed for
//!   lane 0, lanes are lane 0 + k * stride). Loop-invariant scalars are
//!   splatted before the vector loop. All vector values have lanes of one
//!   width `W`; `VF = 128 / W`, interleaved by 2 (`UF`) when the body is small.
//!
//! The loop itself becomes the scalar epilogue. Every entry edge goes to a
//! new guard block that computes the trip count `T` and `K = T & -(VF*UF)`,
//! and checks overlap for ranges whose disjointness is unknown. Accesses
//! with the same address touch the same lane in the same iteration.
//! If `K == 0` or a check fails the original loop runs alone;
//! otherwise the vector loop runs `K` iterations, then a middle block
//! reduces the accumulators and enters the scalar loop with the advanced
//! inductions, which runs the remaining `T - K` iterations (and the exit
//! test).

use whizzler_ir::analysis::Cfg;
use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, loc};
use crate::util::*;

/// Largest loop body (header + body instructions) considered.
const MAX_BODY: usize = 96;
/// Most runtime overlap checks per loop.
const MAX_CHECKS: usize = 16;
/// Interleave by 2 when at most this many vector instructions per part.
const MAX_VEC_FOR_UF2: usize = 24;
/// Most blocks in a loop chain (header, body blocks and latch).
const MAX_CHAIN: usize = 16;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // wasm32 without `simd128`: no v128 at all.
    if f.ptr_32 && !cx.decls.wasm_simd {
        return false;
    }
    let mut changed = false;
    // Canonical reductions (`c ? a + x : a` -> `a + (c ? x : 0)`) first. The
    // O2 pipeline leaves them alone, and so does its vectorizer.
    let is_select = |i: Inst| matches!(f.inst(i), InstData::Select { .. });
    if cx.level == crate::OptLevel::O3
        && f.layout_insts().any(|(_, i)| is_select(i))
        && chain_loops(f, &Cfg::compute(f)).iter().any(|chain| chain.iter().any(|&x| f.block_insts(x).iter().any(|&i| is_select(i))))
    {
        changed |= crate::run_pass("instcombine", f, cx);
        changed |= crate::run_pass("dce", f, cx);
    }
    changed | loop_vectorize(f)
}

/// `h` runs what is left of a vector loop: an entry edge comes from the block
/// after a SIMD loop, which hands over the value its induction reached as the
/// header's param `iv`. (The fallback of a failed overlap check is the same
/// loop.)
pub(crate) fn is_vector_tail(f: &Function, cfg: &Cfg, h: Block, iv: usize) -> bool {
    cfg.preds(h).iter().any(|&mid| {
        let &[v] = cfg.preds(mid) else { return false };
        if v == mid || !cfg.preds(v).contains(&v) {
            return false;
        }
        let Some(InstData::Jump { dest }) = f.terminator(mid).map(|t| *f.inst(t)) else { return false };
        let from_v = |x: Value| match f.value_def(x) {
            ValueDef::Param(b, _) => b == v,
            ValueDef::Result(i, _) => f.block_insts(v).contains(&i),
            ValueDef::Alias(_) => false,
        };
        f.list(dest.args).get(iv).is_some_and(|&x| from_v(f.resolve(x)))
            && f.block_insts(v).iter().any(|&i| match *f.inst(i) {
                InstData::Load { ty, .. } => ty == Type::V128,
                InstData::Store { value, .. } => f.value_type(value) == Type::V128,
                InstData::VBinary { .. } => true,
                _ => false,
            })
    })
}

pub fn loop_vectorize(f: &mut Function) -> bool {
    let mut cfg = Cfg::compute(f);
    let cands = chain_loops(f, &cfg);
    if cands.is_empty() {
        return false;
    }
    let mut changed = false;
    for chain in cands {
        // A cold loop is not worth a guard and a second copy.
        if chain.iter().any(|b| f.blocks[b.index()].cold) {
            continue;
        }
        if let Some(plan) = analyze(f, &cfg, &chain) {
            transform(f, &plan);
            changed = true;
            cfg = Cfg::compute(f);
        }
    }
    changed
}

/// Loops made of a header `H` ending in a `brif` with one edge to `B` and
/// the other leaving the loop, and a body `B` whose only predecessor is `H`
/// and which jumps back to `H`. Found by pattern in one pass (no dominator
/// tree): with `B` reachable only from `H`, `H` dominates `B`, so {H, B} is
/// a natural loop with header `H`, and it contains no other loop.
pub(crate) fn two_block_loops(f: &Function) -> Vec<(Block, Block)> {
    let mut npreds = vec![0u32; f.blocks.len()];
    let mut cands = Vec::new();
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
            if let InstData::Jump { dest } = *f.inst(t)
                && dest.block != b
            {
                cands.push((dest.block, b));
            }
        }
    }
    cands.retain(|&(h, b)| {
        npreds[b.index()] == 1
            && match f.terminator(h).map(|t| *f.inst(t)) {
                Some(InstData::Brif { then_dest, else_dest, .. }) => {
                    (then_dest.block == b) != (else_dest.block == b) && then_dest.block != h && else_dest.block != h
                }
                _ => false,
            }
    });
    cands
}

/// The edges of terminator `t` that go to `to`.
fn edges_to(f: &Function, t: Inst, to: Block) -> usize {
    (0..num_edges(f, t)).filter(|&e| edge(f, t, e).block == to).count()
}

/// Innermost loops `[H, B1, .., Bk]`: `Bk` jumps to `H`, each `Bi` has one predecessor, the rest branch once to the next block.
pub(crate) fn chain_loops(f: &Function, cfg: &Cfg) -> Vec<Vec<Block>> {
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
        }
    }
    let mut out = Vec::new();
    'latches: for &latch in &f.layout {
        let Some(t) = f.terminator(latch) else { continue };
        let InstData::Jump { dest } = *f.inst(t) else { continue };
        let h = dest.block;
        if h == latch {
            continue;
        }
        let mut chain = vec![latch];
        loop {
            let cur = *chain.last().unwrap();
            if chain.len() >= MAX_CHAIN || npreds[cur.index()] != 1 {
                continue 'latches;
            }
            let &[p] = cfg.preds(cur) else { continue 'latches };
            if p == h {
                break;
            }
            if chain.contains(&p) {
                continue 'latches;
            }
            chain.push(p);
        }
        chain.push(h);
        chain.reverse();
        let ok = chain[..chain.len() - 1].iter().enumerate().all(|(k, &b)| {
            let Some(t) = f.terminator(b) else { return false };
            let shape = match f.inst(t) {
                InstData::Brif { .. } => true,
                InstData::Switch { .. } | InstData::Jump { .. } => k > 0,
                _ => false,
            };
            let mut leaves = true;
            f.for_each_dest(t, |bc| leaves &= bc.block == chain[k + 1] || !chain.contains(&bc.block));
            shape && leaves && edges_to(f, t, chain[k + 1]) == 1
        });
        if ok {
            out.push(chain);
        }
    }
    out
}

/// What must hold on the hot path at a side exit, for every vector iteration.
#[derive(Clone, PartialEq, Eq, Debug)]
enum SideGuard {
    /// The loop-invariant `v` is nonzero (`want`) or zero.
    Truth { v: Value, want: bool },
    /// The loop-invariant selector `v` is one of `cases`, or none of them when `default`.
    Cases { v: Value, cases: SmallVec<[u64; 4]>, default: bool },
    /// `x cc l` (`l` loop invariant, or 0 when `None`), with `x` growing by `stride` (a power of two) per iteration.
    Range { x: Value, stride: i64, l: Option<Value>, cc: IntCC },
}

/// `v` is computed only by pure instructions of `cond` (the loop blocks after the header), so the guard may compute it early.
fn speculatable(f: &Function, cond: &FxHashMap<Inst, ()>, v: Value, seen: &mut FxHashMap<Value, ()>) -> bool {
    let v = f.resolve(v);
    if seen.insert(v, ()).is_some() {
        return true;
    }
    let ValueDef::Result(i, _) = f.value_def(v) else { return true };
    if !cond.contains_key(&i) {
        return true;
    }
    if !f.inst(i).is_pure() {
        return false;
    }
    let mut ok = true;
    f.for_each_arg(i, |a| ok &= speculatable(f, cond, a, seen));
    ok
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum ParamKind {
    /// `p' = p + step`.
    Ind { step: i64 },
    /// `r' = op(r, x)` (`isub`: r on the left); `upd` is `r'`.
    Red { op: BinaryOp, upd: Value, x: Value },
    /// Not changed by the loop.
    Same,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Kind {
    /// Scalar computed for lane 0; lane `k` = lane 0 + k * stride. `hoist`:
    /// depends only on loop-invariant values (computable before the loop).
    Uni { stride: i64, hoist: bool },
    /// Lane-wise vector value.
    Vec,
    /// Lane mask (result of a compare), only used as a select condition.
    Mask,
}

struct Plan {
    h: Block,
    /// Outside edges entering the header.
    entries: Vec<(Inst, u32)>,
    params: Vec<ParamKind>,
    /// Index of the exit induction param, the bound, and the stay condition
    /// `p cc n` (`Ult`, `Slt` or `Ne`).
    iv: usize,
    bound: Value,
    cc: IntCC,
    kinds: FxHashMap<Value, Kind>,
    /// Loop instructions (header then body, terminators excluded).
    body: Vec<Inst>,
    in_loop: FxHashMap<Inst, ()>,
    /// Pairs of accesses `(store, other)` needing a runtime disjointness check.
    checks: Vec<(Inst, Inst)>,
    w: u32,
    uf: u32,
    /// Reversed loads (see `Analyzer::rev`).
    rev: Vec<Inst>,
    /// Side exits the vector iterations must not take.
    guards: Vec<SideGuard>,
}

impl Plan {
    fn vector_factor(&self) -> u32 {
        128 / self.w
    }
    fn unrolled_lanes(&self) -> u32 {
        self.vector_factor() * self.uf
    }
}

struct Analyzer<'a> {
    f: &'a Function,
    h: Block,
    in_loop: FxHashMap<Inst, ()>,
    params: &'a [ParamKind],
    kinds: FxHashMap<Value, Kind>,
    w: Option<u32>,
    nvec: usize,
    /// Loads walking down (stride `-W/8`): vector-loaded below lane 0's
    /// address and lane-reversed.
    rev: Vec<Inst>,
}

impl Analyzer<'_> {
    fn set_width(&mut self, ty: Type) -> Option<()> {
        if !(ty.is_int() || ty.is_float()) || ty.bits() > 64 {
            return None;
        }
        match self.w {
            None => self.w = Some(ty.bits()),
            Some(w) if w == ty.bits() => {}
            _ => return None,
        }
        Some(())
    }

    fn shape(ty: Type) -> Option<VecShape> {
        VecShape::from_lane(ty)
    }

    /// Classifies `v` (memoized). `None` = cannot vectorize.
    fn classify_value(&mut self, v: Value, depth: u32) -> Option<Kind> {
        let f = self.f;
        let v = f.resolve(v);
        if let Some(&k) = self.kinds.get(&v) {
            return Some(k);
        }
        if depth > 64 {
            return None;
        }
        let k = match f.values[v.index()].def {
            ValueDef::Param(b, i) if b == self.h => match self.params[i as usize] {
                ParamKind::Ind { step } => Kind::Uni { stride: step, hoist: false },
                ParamKind::Same => Kind::Uni { stride: 0, hoist: true },
                ParamKind::Red { .. } => return None,
            },
            ValueDef::Param(..) => Kind::Uni { stride: 0, hoist: true },
            ValueDef::Result(i, _) if !self.in_loop.contains_key(&i) => Kind::Uni { stride: 0, hoist: true },
            ValueDef::Result(i, r) => {
                if r != 0 {
                    return None;
                }
                self.classify_inst(i, v, depth)?
            }
            ValueDef::Alias(_) => unreachable!(),
        };
        if k == Kind::Vec {
            self.nvec += 1;
        }
        self.kinds.insert(v, k);
        Some(k)
    }

    /// The vector form of operand `v` can be produced (vector value, or a
    /// scalar of lane width `W` to splat).
    fn vec_operand(&mut self, v: Value, depth: u32) -> Option<()> {
        match self.classify_value(v, depth + 1)? {
            Kind::Vec => Some(()),
            Kind::Mask => None,
            Kind::Uni { stride, .. } => {
                let ty = self.f.value_type(v);
                self.set_width(ty)?;
                if stride != 0 && !ty.is_int() {
                    return None;
                }
                Some(())
            }
        }
    }

    fn classify_inst(&mut self, i: Inst, v: Value, depth: u32) -> Option<Kind> {
        let f = self.f;
        let ty = f.value_type(v);
        let uni = |s: Option<i64>, h: bool| s.map(|stride| Kind::Uni { stride, hoist: h });
        match *f.inst(i) {
            InstData::Iconst { .. } | InstData::Fconst { .. } => Some(Kind::Uni { stride: 0, hoist: true }),
            InstData::Binary { op, args: [a, b] } => {
                let ka = self.classify_value(a, depth + 1)?;
                let kb = self.classify_value(b, depth + 1)?;
                if let (Kind::Uni { stride: sa, hoist: ha }, Kind::Uni { stride: sb, hoist: hb }) = (ka, kb) {
                    let both0 = sa == 0 && sb == 0;
                    let s = if both0 {
                        Some(0)
                    } else if !ty.is_int() {
                        None
                    } else {
                        let c = |x: Value| iconst_of(f, x).map(|(_, k)| sign_extend(f.value_type(x), k) as i64);
                        match op {
                            BinaryOp::Iadd => sa.checked_add(sb),
                            BinaryOp::Isub => sa.checked_sub(sb),
                            BinaryOp::Imul => match (c(a), c(b)) {
                                (_, Some(k)) => sa.checked_mul(k),
                                (Some(k), _) => sb.checked_mul(k),
                                _ => None,
                            },
                            BinaryOp::Ishl if sb == 0 => match c(b) {
                                Some(k) if (0..32).contains(&(k % ty.bits() as i64)) => {
                                    sa.checked_mul(1i64 << (k % ty.bits() as i64))
                                }
                                _ => None,
                            },
                            _ => None,
                        }
                    };
                    if let Some(k) = uni(s, ha && hb) {
                        return Some(k);
                    }
                }
                // Lane-wise vector op.
                let shape = Self::shape(ty)?;
                vbinary_ok(op, shape)?;
                self.set_width(ty)?;
                self.vec_operand(a, depth)?;
                self.vec_operand(b, depth)?;
                Some(Kind::Vec)
            }
            InstData::Unary { op, ty: rt, arg } => {
                let ka = self.classify_value(arg, depth + 1)?;
                if let Kind::Uni { stride, hoist } = ka {
                    let s = match op {
                        _ if stride == 0 => Some(0),
                        UnaryOp::Ineg | UnaryOp::Bnot => stride.checked_neg(),
                        UnaryOp::NonNull => Some(stride),
                        _ => None,
                    };
                    if let Some(k) = uni(s, hoist) {
                        return Some(k);
                    }
                }
                let from = f.value_type(arg);
                match op {
                    UnaryOp::NonNull => {}
                    UnaryOp::Bitcast if from.bits() == rt.bits() && rt.bits() <= 64 => {}
                    _ => {
                        vunary_shape(op, from, rt)?;
                    }
                }
                self.set_width(rt)?;
                self.vec_operand(arg, depth)?;
                Some(Kind::Vec)
            }
            InstData::Icmp { args: [a, b], .. } | InstData::Fcmp { args: [a, b], .. } => {
                let ka = self.classify_value(a, depth + 1)?;
                let kb = self.classify_value(b, depth + 1)?;
                if let (Kind::Uni { stride: 0, hoist: ha }, Kind::Uni { stride: 0, hoist: hb }) = (ka, kb) {
                    return Some(Kind::Uni { stride: 0, hoist: ha && hb });
                }
                let ot = f.value_type(a);
                Self::shape(ot)?;
                self.set_width(ot)?;
                self.vec_operand(a, depth)?;
                self.vec_operand(b, depth)?;
                Some(Kind::Mask)
            }
            InstData::Select { cond, args: [a, b] } => {
                let kc = self.classify_value(cond, depth + 1)?;
                let ka = self.classify_value(a, depth + 1)?;
                let kb = self.classify_value(b, depth + 1)?;
                match (kc, ka, kb) {
                    (Kind::Uni { stride: 0, hoist: h0 }, Kind::Uni { stride: 0, hoist: h1 }, Kind::Uni { stride: 0, hoist: h2 }) => {
                        Some(Kind::Uni { stride: 0, hoist: h0 && h1 && h2 })
                    }
                    (Kind::Mask, ..) => {
                        Self::shape(ty)?;
                        self.set_width(ty)?;
                        self.vec_operand(a, depth)?;
                        self.vec_operand(b, depth)?;
                        Some(Kind::Vec)
                    }
                    _ => None,
                }
            }
            InstData::Load { ty: lt, flags, addr, .. } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                Self::shape(lt)?;
                match self.classify_value(addr, depth + 1)? {
                    Kind::Uni { stride, .. } if stride == lt.bytes() as i64 => {}
                    Kind::Uni { stride, .. } if stride == -(lt.bytes() as i64) && lt.bits() >= 32 => self.rev.push(i),
                    _ => return None,
                }
                self.set_width(lt)?;
                Some(Kind::Vec)
            }
            _ => None,
        }
    }
}

fn vbinary_ok(op: BinaryOp, shape: VecShape) -> Option<()> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        match op {
            // No 64-bit lane multiply on NEON.
            Imul => shape != VecShape::I64x2,
            Iadd | Isub | Band | Bor | Bxor | Ishl | Ushr | Sshr | Smin | Smax | Umin | Umax => true,
            _ => false,
        }
    };
    ok.then_some(())
}

/// Whether `whizzler-wasm` lowers this SIMD op to SIMD128. The vectorizers
/// emit only these on wasm32 (`ptr_32`): the backend rejects the rest
/// (lane shifts, `i8x16` multiply, `i64x2` min/max and unsigned compares,
/// `copysign`, `round`, 64-bit int/float conversions, unordered compares,
/// and horizontal reductions other than sums). Non-SIMD-op data is `true`.
pub fn wasm_simd_ok(d: &InstData) -> bool {
    use VecShape::*;
    match *d {
        InstData::VBinary { op, shape, .. } => {
            use BinaryOp::*;
            match op {
                Band | Bor | Bxor => true,
                Swizzle => shape == I8x16,
                Iadd | Isub => !shape.is_float(),
                Imul => matches!(shape, I16x8 | I32x4 | I64x2),
                Smin | Smax | Umin | Umax => matches!(shape, I8x16 | I16x8 | I32x4),
                Sqrdmulh => shape == I16x8,
                Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax => shape.is_float(),
                _ => false,
            }
        }
        InstData::VUnary { op, shape, .. } => {
            use UnaryOp::*;
            match op {
                Bnot => true,
                Ineg => !shape.is_float(),
                Popcnt => shape == I8x16,
                Fabs | Fneg | Sqrt | Ceil | Floor | FTrunc | Nearest => shape.is_float(),
                SToF | UToF => shape == F32x4,
                FToSSat | FToUSat => shape == I32x4,
                _ => false,
            }
        }
        InstData::VIcmp { cc, shape, .. } => {
            !shape.is_float() && (shape != I64x2 || matches!(cc, IntCC::Eq | IntCC::Ne | IntCC::Slt | IntCC::Sgt | IntCC::Sle | IntCC::Sge))
        }
        InstData::VFcmp { cc, shape, .. } => {
            shape.is_float() && matches!(cc, FloatCC::Eq | FloatCC::Ne | FloatCC::Lt | FloatCC::Gt | FloatCC::Le | FloatCC::Ge)
        }
        InstData::VReduce { op, shape, .. } => match op {
            BinaryOp::Iadd => !shape.is_float(),
            BinaryOp::Fadd => shape.is_float(),
            _ => false,
        },
        _ => true,
    }
}

/// The vector op `emit_vec_inst` makes of the scalar body instruction `d`
/// (operands left invalid): for [`wasm_simd_ok`].
fn vector_form(f: &Function, d: &InstData, ty: Type) -> Option<InstData> {
    let z = Value::INVALID;
    let shape_of = |t: Type| VecShape::from_lane(t);
    Some(match *d {
        InstData::Binary { op, .. } => InstData::VBinary { op, shape: shape_of(ty)?, args: [z, z] },
        InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. } => return None,
        InstData::Unary { op, ty: rt, .. } => InstData::VUnary { op, shape: shape_of(rt)?, arg: z },
        InstData::Icmp { cc, args: [a, _] } => InstData::VIcmp { cc, shape: shape_of(f.value_type(a))?, args: [z, z] },
        InstData::Fcmp { cc, args: [a, _] } => InstData::VFcmp { cc, shape: shape_of(f.value_type(a))?, args: [z, z] },
        _ => return None,
    })
}

/// On wasm32, every vector op the plan would emit lowers to SIMD128.
fn wasm_plan_ok(f: &Function, plan: &Plan) -> bool {
    let body_ok = plan.kinds.iter().all(|(&v, k)| {
        if !matches!(k, Kind::Vec | Kind::Mask) {
            return true;
        }
        let ValueDef::Result(i, _) = f.value_def(v) else { return true };
        vector_form(f, f.inst(i), f.value_type(v)).is_none_or(|d| wasm_simd_ok(&d))
    });
    body_ok
        && plan.params.iter().all(|pk| {
            let ParamKind::Red { op, upd, .. } = *pk else { return true };
            let Some(shape) = VecShape::from_lane(f.value_type(upd)) else { return false };
            let comb = if op == BinaryOp::Isub { BinaryOp::Iadd } else { op };
            let z = Value::INVALID;
            wasm_simd_ok(&InstData::VBinary { op, shape, args: [z, z] })
                && wasm_simd_ok(&InstData::VBinary { op: comb, shape, args: [z, z] })
                && wasm_simd_ok(&InstData::VReduce { op: comb, shape, arg: z })
        })
}

/// Result shape of a lane-wise unary op from `from` to `to` lanes.
pub(crate) fn vunary_shape(op: UnaryOp, from: Type, to: Type) -> Option<VecShape> {
    use UnaryOp::*;
    let shape = VecShape::from_lane(to)?;
    let ok = match op {
        Ineg | Bnot => from == to && to.is_int(),
        Popcnt => from == to && to == Type::I8,
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => from == to && to.is_float(),
        SToF | UToF => from.is_int() && to.is_float() && from.bits() == to.bits(),
        FToSSat | FToUSat => from.is_float() && to.is_int() && from.bits() == to.bits(),
        _ => false,
    };
    ok.then_some(shape)
}

/// Where an address comes from, for the elision of an overlap check.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Root {
    /// Not reached yet (optimistic).
    Top,
    /// Nothing it is computed from is a `noalias` param.
    Plain,
    /// This `noalias` param on every path, plus plain offsets.
    Param(u32),
    Mixed,
}

impl Root {
    fn proven(self) -> bool {
        matches!(self, Root::Plain | Root::Param(_))
    }

    fn join(self, o: Root) -> Root {
        match (self, o) {
            (Root::Top, r) | (r, Root::Top) => r,
            (a, b) if a == b => a,
            _ => Root::Mixed,
        }
    }
}

/// The [`Root`] of every value, at the fixpoint over all edges.
///
/// `AliasInfo` bounds its rounds and does not carry what its last one finds
/// to dependent values: a pointer handed along by loop params may keep the
/// root of its first source. Wherever this analysis says `Plain` or
/// `Param(i)`, the root in `AliasInfo` is none, `i` or mixed, never another
/// param, so its answer can be trusted. `None`: no fixpoint within the
/// budget.
fn noalias_roots(f: &Function, cfg: &Cfg) -> Option<Vec<Root>> {
    const MAX_ROUNDS: usize = 64;
    let entry = f.entry_block()?;
    let rpo = whizzler_ir::analysis::reverse_postorder(f, cfg);
    let mut root = vec![Root::Top; f.values.len()];
    for (k, &p) in f.block_params(entry).iter().enumerate() {
        root[p.index()] = if f.noalias_args.contains(&(k as u32)) { Root::Param(k as u32) } else { Root::Plain };
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        for &b in &rpo {
            for &i in f.block_insts(b) {
                if f.num_results(i) == 0 {
                    continue;
                }
                let get = |v: Value| root[f.resolve(v).index()];
                let r = match *f.inst(i) {
                    // What memory holds is covered by the capture of params.
                    InstData::Load { .. } | InstData::AtomicLoad { .. } | InstData::Icmp { .. } | InstData::Fcmp { .. } => Root::Plain,
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => get(arg),
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => match (get(x), get(y)) {
                        (Root::Top, _) | (_, Root::Top) => Root::Top,
                        (Root::Plain, r) | (r, Root::Plain) => r,
                        _ => Root::Mixed,
                    },
                    InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => match (get(x), get(y)) {
                        (Root::Top, _) | (_, Root::Top) => Root::Top,
                        (r, Root::Plain) => r,
                        // A pointer difference: added to one pointer it may
                        // give one into the other object.
                        _ => Root::Mixed,
                    },
                    InstData::Select { args: [x, y], .. } => get(x).join(get(y)),
                    _ => {
                        let mut r = Root::Plain;
                        f.for_each_arg(i, |v| {
                            r = match (r, get(v)) {
                                (Root::Mixed, _) | (_, Root::Mixed | Root::Param(_)) => Root::Mixed,
                                (Root::Top, _) | (_, Root::Top) => Root::Top,
                                _ => Root::Plain,
                            }
                        });
                        r
                    }
                };
                for v in f.inst_results(i) {
                    changed |= root[v.index()] != r;
                    root[v.index()] = r;
                }
            }
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                let args = f.list(bc.args);
                for (k, &p) in f.block_params(bc.block).iter().enumerate() {
                    let a = args.get(k).map_or(Root::Mixed, |&a| root[f.resolve(a).index()]);
                    let r = root[p.index()].join(a);
                    changed |= root[p.index()] != r;
                    root[p.index()] = r;
                }
            }
        }
        if !changed {
            return Some(root);
        }
    }
    None
}

/// A [`SideGuard::Range`] if the guard can bound `x` over the vector iterations.
fn range(f: &Function, x: Value, stride: i64, l: Option<Value>, cc: IntCC) -> Option<SideGuard> {
    let bits = f.value_type(x).bits();
    let ok = stride > 0 && (stride as u64).is_power_of_two() && (stride as u64) < 1u64 << (bits - 1).min(62);
    (ok && cc != IntCC::Eq).then(|| SideGuard::Range { x: f.resolve(x), stride, l: l.map(|l| f.resolve(l)), cc })
}

/// The guard keeping the side exit `t` (whose hot edge goes to `next`) off the vector iterations, if one can be computed before the loop.
fn side_guard(f: &Function, an: &mut Analyzer, t: Inst, next: Block) -> Option<SideGuard> {
    let invariant = |k: Kind| matches!(k, Kind::Uni { stride: 0, .. });
    match *f.inst(t) {
        InstData::Switch { arg, table } => {
            if !invariant(an.classify_value(arg, 0)?) {
                return None;
            }
            let sw = &f.switches[table.index()];
            let all: SmallVec<[u64; 4]> = sw.cases.iter().map(|&(k, _)| k).collect();
            if sw.default.block == next {
                return Some(SideGuard::Cases { v: f.resolve(arg), cases: all, default: true });
            }
            let at = sw.cases.iter().position(|(_, bc)| bc.block == next)?;
            // Of equal case values the first wins.
            if all[..at].contains(&all[at]) {
                return None;
            }
            Some(SideGuard::Cases { v: f.resolve(arg), cases: SmallVec::from_slice(&[all[at]]), default: false })
        }
        InstData::Brif { cond, then_dest, .. } => {
            let want = then_dest.block == next;
            let cond = f.resolve(cond);
            if let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) {
                let cc = if want { cc } else { cc.inverse() };
                let (ka, kb) = (an.classify_value(a, 0)?, an.classify_value(b, 0)?);
                return match (ka, kb) {
                    _ if invariant(ka) && invariant(kb) => Some(SideGuard::Truth { v: cond, want }),
                    (Kind::Uni { stride, .. }, _) if invariant(kb) => range(f, a, stride, Some(b), cc),
                    (_, Kind::Uni { stride, .. }) if invariant(ka) => range(f, b, stride, Some(a), cc.swap()),
                    _ => None,
                };
            }
            // A branch on the value itself: on a strided one (a pointer iterator's `Option`), `x != 0`.
            match an.classify_value(cond, 0)? {
                k if invariant(k) => Some(SideGuard::Truth { v: cond, want }),
                Kind::Uni { stride, .. } => range(f, cond, stride, None, if want { IntCC::Ne } else { IntCC::Eq }),
                _ => None,
            }
        }
        _ => None,
    }
}

fn analyze(f: &Function, cfg: &Cfg, chain: &[Block]) -> Option<Plan> {
    let (&h, &b) = (chain.first()?, chain.last()?);
    if chain.len() < 2 || chain.len() > MAX_CHAIN {
        return None;
    }
    for (k, &x) in chain.iter().enumerate().skip(1) {
        if x == h || !f.blocks[x.index()].params.is_empty() || cfg.preds(x) != [chain[k - 1]] {
            return None;
        }
    }
    let nb: usize = chain.iter().map(|&x| f.block_insts(x).len()).sum();
    if nb > MAX_BODY {
        return None;
    }
    // Latch: the last block jumps to H.
    let bt = f.terminator(b)?;
    let InstData::Jump { dest: latch } = *f.inst(bt) else { return None };
    if latch.block != h {
        return None;
    }
    // Exit: H's brif, one edge to the next block.
    let ht = f.terminator(h)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return None };
    let stay_then = match (then_dest.block == chain[1], else_dest.block == chain[1]) {
        (true, false) => true,
        (false, true) => false,
        _ => return None,
    };
    let exit = if stay_then { else_dest.block } else { then_dest.block };
    if chain.contains(&exit) {
        return None;
    }
    // Side exits: one edge to the next block, the others leave the chain.
    let mut sides: SmallVec<[(Inst, Block); 8]> = SmallVec::new();
    for k in 1..chain.len() - 1 {
        let t = f.terminator(chain[k])?;
        let branch = matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. } | InstData::Jump { .. });
        if !branch || edges_to(f, t, chain[k + 1]) != 1 {
            return None;
        }
        let mut leaves = true;
        f.for_each_dest(t, |bc| leaves &= bc.block == chain[k + 1] || !chain.contains(&bc.block));
        if !leaves {
            return None;
        }
        if !matches!(f.inst(t), InstData::Jump { .. }) {
            sides.push((t, chain[k + 1]));
        }
    }
    let stay_args = if stay_then { then_dest.args } else { else_dest.args };
    if !stay_args.is_empty() {
        return None;
    }
    // Entry edges.
    let mut entries: Vec<(Inst, u32)> = Vec::new();
    for &p in cfg.preds(h) {
        if p == b {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                entries.push((t, e as u32));
            }
        }
    }
    if entries.is_empty() {
        return None;
    }
    let mut in_loop: FxHashMap<Inst, ()> = FxHashMap::default();
    // Instructions after the header: they run only once its test passes.
    let mut after_h: FxHashMap<Inst, ()> = FxHashMap::default();
    let mut body: Vec<Inst> = Vec::with_capacity(nb);
    for &blk in chain {
        let insts = f.block_insts(blk);
        for &i in &insts[..insts.len() - 1] {
            in_loop.insert(i, ());
            if blk != h {
                after_h.insert(i, ());
            }
            body.push(i);
        }
    }
    let defined_in_loop = |v: Value| match f.value_def(v) {
        ValueDef::Param(pb, _) => chain.contains(&pb),
        ValueDef::Result(i, _) => in_loop.contains_key(&i),
        ValueDef::Alias(_) => unreachable!(),
    };

    // Use counts inside the loop (exit edge args excluded).
    let mut uses: FxHashMap<Value, u32> = FxHashMap::default();
    for &i in &body {
        f.for_each_arg(i, |v| *uses.entry(f.resolve(v)).or_default() += 1);
    }
    f.for_each_arg(bt, |v| *uses.entry(f.resolve(v)).or_default() += 1);
    for t in std::iter::once(ht).chain(sides.iter().map(|&(t, _)| t)) {
        // Branch conditions count; exit args don't.
        if let InstData::Brif { cond: c, .. } | InstData::Switch { arg: c, .. } = *f.inst(t) {
            *uses.entry(f.resolve(c)).or_default() += 1;
        }
    }

    // Header params.
    let hparams = f.block_params(h);
    // `nonnull p` is `p`: rustc's slice iterators test and step it.
    let thru = |v: Value| match f.value_inst_data(f.resolve(v)) {
        Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => f.resolve(arg),
        _ => f.resolve(v),
    };
    let largs: SmallVec<[Value; 8]> = f.list(latch.args).iter().map(|&v| f.resolve(v)).collect();
    let mut params: Vec<ParamKind> = Vec::with_capacity(hparams.len());
    for (k, &p) in hparams.iter().enumerate() {
        let a = largs[k];
        let ty = f.value_type(p);
        if a == p {
            params.push(ParamKind::Same);
            continue;
        }
        if !ty.is_int() || ty.bits() > 64 {
            // Float accumulators would need reassociation; v128/i128 params are left alone.
            return None;
        }
        let &InstData::Binary { op, args: [x, y] } = f.value_inst_data(a)? else { return None };
        let (x, y) = (f.resolve(x), f.resolve(y));
        if op == BinaryOp::Iadd {
            let other = if thru(x) == p {
                Some(y)
            } else if thru(y) == p {
                Some(x)
            } else {
                None
            };
            if let Some(o) = other
                && let Some((_, s)) = iconst_of(f, o)
            {
                params.push(ParamKind::Ind { step: sign_extend(ty, s) as i64 });
                continue;
            }
        }
        let other = match op {
            BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax if x == p => y,
            BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax if y == p => x,
            BinaryOp::Isub if x == p && y != p => y,
            _ => return None,
        };
        // `r` feeds only its update, the update only the latch.
        let upd = a;
        if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
            return None;
        }
        params.push(ParamKind::Red { op, upd, x: other });
    }

    // Exit condition: `p cc n` with p an induction param.
    let cond = f.resolve(cond);
    let &InstData::Icmp { cc, args: [ca, cb] } = f.value_inst_data(cond)? else { return None };
    let (ca, cb) = (f.resolve(ca), f.resolve(cb));
    let pidx = |v: Value| hparams.iter().position(|&p| p == v);
    let (iv, bound, mut cc) = match (pidx(thru(ca)), pidx(thru(cb))) {
        (Some(i), _) if matches!(params[i], ParamKind::Ind { .. }) => (i, cb, cc),
        (_, Some(i)) if matches!(params[i], ParamKind::Ind { .. }) => (i, ca, cc.swap()),
        _ => return None,
    };
    if !stay_then {
        cc = cc.inverse();
    }
    let ParamKind::Ind { step } = params[iv] else { unreachable!() };
    if !matches!(cc, IntCC::Ult | IntCC::Slt | IntCC::Ne) || step <= 0 || !(step as u64).is_power_of_two() || step > 64 {
        return None;
    }

    let mut an = Analyzer { f, h, in_loop, params: &params, kinds: FxHashMap::default(), w: None, nvec: 0, rev: Vec::new() };
    // The bound must be loop invariant.
    match an.classify_value(bound, 0)? {
        Kind::Uni { stride: 0, hoist: true } => {}
        _ => return None,
    }
    // Roots: stores, then reductions.
    let mut accesses: Vec<(Inst, bool)> = Vec::new();
    let mut nstores = 0;
    for &i in &body {
        match *f.inst(i) {
            InstData::Store { flags, value, addr, .. } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                let ty = f.value_type(value);
                Analyzer::shape(ty)?;
                match an.classify_value(addr, 0)? {
                    Kind::Uni { stride, .. } if stride == ty.bytes() as i64 => {}
                    _ => return None,
                }
                an.set_width(ty)?;
                an.vec_operand(value, 0)?;
                accesses.push((i, true));
                nstores += 1;
            }
            InstData::Load { flags, .. } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                accesses.push((i, false));
            }
            ref d if d.reads_memory() || d.writes_memory() => return None,
            _ => {}
        }
    }
    let mut nred = 0;
    for pk in &params {
        if let ParamKind::Red { x, upd, .. } = *pk {
            an.set_width(f.value_type(upd))?;
            an.vec_operand(x, 0)?;
            nred += 1;
        }
    }
    if nstores == 0 && nred == 0 {
        return None;
    }
    let w = an.w?;
    if w < 8 {
        return None;
    }
    let mut guards: Vec<SideGuard> = Vec::with_capacity(sides.len());
    for &(t, next) in &sides {
        guards.push(side_guard(f, &mut an, t, next)?);
    }
    let mut seen = FxHashMap::default();
    let guard_values = guards.iter().flat_map(|g| match *g {
        SideGuard::Truth { v, .. } | SideGuard::Cases { v, .. } => [v, v],
        SideGuard::Range { x, l, .. } => [x, l.unwrap_or(x)],
    });
    if !guard_values.into_iter().all(|v| speculatable(f, &after_h, v, &mut seen)) {
        return None;
    }
    // Loads that are not part of the vector computation still execute in
    // the scalar loop only; they need no check but must not be dropped:
    // they are removable, so ignoring them is fine. Keep only classified
    // loads among the accesses.
    let kinds = an.kinds;
    let in_loop = an.in_loop;
    let rev = an.rev;
    accesses.retain(|&(i, st)| st || kinds.contains_key(&f.first_result(i)));
    // Runtime checks: each store against every other access.
    let mut checks: Vec<(Inst, Inst)> = Vec::new();
    let accesses: SmallVec<[_; 8]> = accesses.into_iter().map(|(i, store)| {
        let (addr, offset) = match *f.inst(i) {
            InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } => (f.resolve(addr), offset),
            _ => unreachable!(),
        };
        (i, store, (addr, offset), loc(f, addr, offset as i64, u64::MAX))
    }).collect();
    let mut alias: Option<(AliasInfo, Option<Vec<Root>>)> = None;
    for (si, &(s, st, sa, sl)) in accesses.iter().enumerate() {
        if !st {
            continue;
        }
        for (ai, &(a, ast, aa, al)) in accesses.iter().enumerate() {
            if ai == si || (ast && ai < si) || sa == aa {
                continue;
            }
            let distinct = match (sl.base, al.base) {
                (Base::Slot(x), Base::Slot(y)) => x != y,
                (Base::Sym(x), Base::Sym(y)) => x != y,
                (Base::Slot(_), Base::Sym(_)) | (Base::Sym(_), Base::Slot(_)) => true,
                _ => false,
            };
            let mut apart = || {
                let (alias, roots) = alias.get_or_insert_with(|| (AliasInfo::compute(f), noalias_roots(f, cfg)));
                // The ranges cover all iterations. Only object-level
                // disjointness suffices, even if single lanes are apart.
                [sl.base, al.base].iter().all(|b| match *b {
                    Base::Val(v) => roots.as_ref().is_some_and(|r| r[v.index()].proven()),
                    _ => true,
                }) && !alias.may_alias(&sl, &al)
            };
            if distinct || (!f.noalias_args.is_empty() && apart()) {
                continue;
            }
            checks.push((s, a));
            if checks.len() > MAX_CHECKS {
                return None;
            }
        }
    }
    // The guard computes the checked ranges' addresses.
    for &(s, a) in &checks {
        for i in [s, a] {
            let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { unreachable!() };
            if !speculatable(f, &after_h, addr, &mut seen) {
                return None;
            }
        }
    }
    let uf = if an.nvec <= MAX_VEC_FOR_UF2 { 2 } else { 1 };
    let plan = Plan { h, entries, params, iv, bound, cc, kinds, body, in_loop, checks, w, uf, rev, guards };
    // wasm32: only what the SIMD128 lowering supports.
    if f.ptr_32 && !wasm_plan_ok(f, &plan) {
        return None;
    }
    Some(plan)
}

// ---------------------------------------------------------------- transform

struct Emitter<'p> {
    plan: &'p Plan,
    /// Header params' values in the guard block.
    gparams: Vec<Value>,
    /// Vector loop params for inductions (by header param index).
    vparams: Vec<Value>,
    g_insts: Vec<Inst>,
    vph_insts: Vec<Inst>,
    vb_insts: Vec<Inst>,
    /// Scalar clones: in the guard block, in the vector loop.
    uni_g: FxHashMap<Value, Value>,
    uni_v: FxHashMap<Value, Value>,
    /// Hoisted scalars and splats (vector preheader).
    uni_h: FxHashMap<Value, Value>,
    splat_h: FxHashMap<Value, Value>,
    /// Per-part vector values.
    vecs: FxHashMap<Value, [Value; 2]>,
    /// Lane-step constants `[0, s, 2s, ..] + part offset`, by (stride bits, ty, part).
    steps: FxHashMap<(i64, Type, u32), Value>,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Ctx {
    Guard,
    Hoist,
    Body,
}

fn push(f: &mut Function, out: &mut Vec<Inst>, d: InstData, ty: Type) -> Value {
    let (i, v) = make_single_result_inst(f, d, ty);
    out.push(i);
    v
}

fn emit_const(f: &mut Function, out: &mut Vec<Inst>, ty: Type, bits: u128) -> Value {
    let (i, v) = make_const(f, ty, bits).expect("scalar constant");
    out.push(i);
    v
}

impl Emitter<'_> {
    fn out(&mut self, cx: Ctx) -> &mut Vec<Inst> {
        match cx {
            Ctx::Guard => &mut self.g_insts,
            Ctx::Hoist => &mut self.vph_insts,
            Ctx::Body => &mut self.vb_insts,
        }
    }

    /// Scalar value of `v` (lane 0 in the vector loop) in context `cx`.
    fn emit_scalar(&mut self, f: &mut Function, v: Value, cx: Ctx) -> Value {
        let v = f.resolve(v);
        let kind = self.plan.kinds.get(&v).copied();
        let h = self.plan.h;
        match f.values[v.index()].def {
            ValueDef::Param(b, i) if b == h => {
                let i = i as usize;
                return match (cx, self.plan.params[i]) {
                    (Ctx::Guard, _) | (_, ParamKind::Same) => self.gparams[i],
                    (Ctx::Body, ParamKind::Ind { .. }) => self.vparams[i],
                    _ => unreachable!("induction param needed outside the vector loop"),
                };
            }
            ValueDef::Result(i, _) if self.plan.in_loop.contains_key(&i) => {
                // In-loop instruction: clone below.
            }
            _ => return v,
        }
        // Hoistable values go to the vector preheader when needed in the body.
        let hoist = matches!(kind, Some(Kind::Uni { hoist: true, .. }));
        let cx = if cx == Ctx::Body && hoist { Ctx::Hoist } else { cx };
        let memo = match cx {
            Ctx::Guard => &self.uni_g,
            Ctx::Hoist => &self.uni_h,
            Ctx::Body => &self.uni_v,
        };
        if let Some(&r) = memo.get(&v) {
            return r;
        }
        let i = f.value_inst(v).unwrap();
        let d = *f.inst(i);
        let args = f.inst_args(i);
        let mapped: SmallVec<[Value; 4]> = args.iter().map(|&a| self.emit_scalar(f, a, cx)).collect();
        let ty = f.value_type(v);
        let (ni, nv) = make_single_result_inst(f, d, ty);
        let mut k = 0;
        f.map_args(ni, |_| {
            k += 1;
            mapped[k - 1]
        });
        self.out(cx).push(ni);
        match cx {
            Ctx::Guard => self.uni_g.insert(v, nv),
            Ctx::Hoist => self.uni_h.insert(v, nv),
            Ctx::Body => self.uni_v.insert(v, nv),
        };
        nv
    }

    /// Vector value of `v` for part `u` (in the vector loop).
    fn emit_vector(&mut self, f: &mut Function, v: Value, u: u32) -> Value {
        let v = f.resolve(v);
        if let Some(p) = self.vecs.get(&v) {
            return p[u as usize];
        }
        let ty = f.value_type(v);
        let shape = VecShape::from_lane(ty).expect("lane type");
        let (stride, hoist) = match self.plan.kinds.get(&v) {
            Some(&Kind::Uni { stride, hoist }) => (stride, hoist),
            None => (0, true),
            Some(k) => unreachable!("vector value {v} not emitted ({k:?})"),
        };
        if stride == 0 && hoist {
            if let Some(&s) = self.splat_h.get(&v) {
                return s;
            }
            let s = if let Some((_, bits)) = const_of(f, v) {
                let (i, s) = make_vconst(f, crate::fold::vsplat(shape, bits));
                self.vph_insts.push(i);
                s
            } else {
                let x = self.emit_scalar(f, v, Ctx::Hoist);
                push(f, &mut self.vph_insts, InstData::Splat { shape, arg: x }, Type::V128)
            };
            self.splat_h.insert(v, s);
            return s;
        }
        // Lane k of part u = lane0 + (u * VF + k) * stride.
        let x = self.emit_scalar(f, v, Ctx::Body);
        let s = push(f, &mut self.vb_insts, InstData::Splat { shape, arg: x }, Type::V128);
        if stride == 0 {
            return s;
        }
        let vf = self.plan.vector_factor();
        let key = (stride, ty, u);
        let st = match self.steps.get(&key) {
            Some(&c) => c,
            None => {
                let mut bits = 0u128;
                for k in 0..vf {
                    let lane = (stride as i128).wrapping_mul((u * vf + k) as i128) as u128;
                    bits = crate::fold::set_lane(shape, bits, k, lane);
                }
                let (i, c) = make_vconst(f, bits);
                self.vph_insts.push(i);
                self.steps.insert(key, c);
                c
            }
        };
        push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Iadd, shape, args: [s, st] }, Type::V128)
    }

    /// Emits the vector form of a body instruction classified `Vec`/`Mask`.
    fn emit_vec_inst(&mut self, f: &mut Function, i: Inst) {
        let r = f.first_result(i);
        let ty = f.value_type(r);
        let uf = self.plan.uf;
        let mut parts = [Value::INVALID; 2];
        let d = *f.inst(i);
        for u in 0..uf {
            let nv = match d {
                InstData::Load { ty: lt, flags, addr, offset } => {
                    let a = self.emit_scalar(f, addr, Ctx::Body);
                    let flags = flags.widened();
                    if self.plan.rev.contains(&i) {
                        // Lanes u*VF .. u*VF+VF-1 sit below lane 0, highest first.
                        let wb = lt.bytes() as i32;
                        let offset = offset - 16 * u as i32 - (16 - wb);
                        let v = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset }, Type::V128);
                        let mut idx = [0u8; 16];
                        let n = 16 / wb as usize;
                        for (k, b) in idx.iter_mut().enumerate() {
                            let (lane, byte) = (k / wb as usize, k % wb as usize);
                            *b = ((n - 1 - lane) * wb as usize + byte) as u8;
                        }
                        push(f, &mut self.vb_insts, InstData::Shuffle { args: [v, v], idx }, Type::V128)
                    } else {
                        let offset = offset + 16 * u as i32;
                        push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset }, Type::V128)
                    }
                }
                InstData::Binary { op, args: [a, b] } => {
                    let shape = VecShape::from_lane(ty).unwrap();
                    let (va, vb) = (self.emit_vector(f, a, u), self.emit_vector(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VBinary { op, shape, args: [va, vb] }, Type::V128)
                }
                InstData::Unary { op, ty: rt, arg } => {
                    let va = self.emit_vector(f, arg, u);
                    match op {
                        UnaryOp::NonNull | UnaryOp::Bitcast => va,
                        _ => {
                            let shape = VecShape::from_lane(rt).unwrap();
                            push(f, &mut self.vb_insts, InstData::VUnary { op, shape, arg: va }, Type::V128)
                        }
                    }
                }
                InstData::Icmp { cc, args: [a, b] } => {
                    let shape = VecShape::from_lane(f.value_type(a)).unwrap();
                    let (va, vb) = (self.emit_vector(f, a, u), self.emit_vector(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VIcmp { cc, shape, args: [va, vb] }, Type::V128)
                }
                InstData::Fcmp { cc, args: [a, b] } => {
                    let shape = VecShape::from_lane(f.value_type(a)).unwrap();
                    let (va, vb) = (self.emit_vector(f, a, u), self.emit_vector(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VFcmp { cc, shape, args: [va, vb] }, Type::V128)
                }
                InstData::Select { cond, args: [a, b] } => {
                    let m = self.vecs[&f.resolve(cond)][u as usize];
                    let (va, vb) = (self.emit_vector(f, a, u), self.emit_vector(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VSelect { args: [m, va, vb] }, Type::V128)
                }
                _ => unreachable!("not vectorizable: {d:?}"),
            };
            parts[u as usize] = nv;
        }
        self.vecs.insert(r, parts);
    }
}

/// An `i8` that is nonzero only if the side guard `g` holds for the `kv` (> 0) vector iterations; garbage when `kv == 0`.
fn side_guard_value(f: &mut Function, em: &mut Emitter, g: &SideGuard, kv: Value, ivt: Type) -> Value {
    let icmp = |f: &mut Function, em: &mut Emitter, cc: IntCC, a: Value, b: Value| {
        push(f, &mut em.g_insts, InstData::Icmp { cc, args: [a, b] }, Type::I8)
    };
    let band = |f: &mut Function, em: &mut Emitter, a: Value, b: Value| {
        push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [a, b] }, Type::I8)
    };
    match *g {
        SideGuard::Truth { v, want } => {
            let c = em.emit_scalar(f, v, Ctx::Guard);
            let t = f.value_type(c);
            let z = emit_const(f, &mut em.g_insts, t, 0);
            icmp(f, em, if want { IntCC::Ne } else { IntCC::Eq }, c, z)
        }
        SideGuard::Cases { v, ref cases, default } => {
            let c = em.emit_scalar(f, v, Ctx::Guard);
            let t = f.value_type(c);
            let mut acc: Option<Value> = None;
            for &k in cases {
                // The selector, zero-extended, never equals a wider case value.
                if t.bits() < 64 && k >> t.bits() != 0 {
                    continue;
                }
                let kc = emit_const(f, &mut em.g_insts, t, k as u128);
                let e = icmp(f, em, if default { IntCC::Ne } else { IntCC::Eq }, c, kc);
                let op = if default { BinaryOp::Band } else { BinaryOp::Bor };
                acc = Some(match acc {
                    None => e,
                    Some(a) => push(f, &mut em.g_insts, InstData::Binary { op, args: [a, e] }, Type::I8),
                });
            }
            acc.unwrap_or_else(|| emit_const(f, &mut em.g_insts, Type::I8, default as u128))
        }
        SideGuard::Range { x, stride, l, cc } => {
            // x takes x0 + k * stride for k < K: x0 must pass, and (K - 1) * stride must fit in the room x0 has.
            let x0 = em.emit_scalar(f, x, Ctx::Guard);
            let t = f.value_type(x0);
            let l0 = match l {
                Some(l) => em.emit_scalar(f, l, Ctx::Guard),
                None => emit_const(f, &mut em.g_insts, t, 0),
            };
            let lg = stride.trailing_zeros();
            let one = emit_const(f, &mut em.g_insts, ivt, 1);
            let km1 = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [kv, one] }, ivt);
            let lim = mask(t, u128::MAX) >> lg;
            let mut fits = None;
            if lim < mask(ivt, u128::MAX) {
                let lc = emit_const(f, &mut em.g_insts, ivt, lim);
                fits = Some(icmp(f, em, IntCC::Ule, km1, lc));
            }
            let kt = if t == ivt {
                km1
            } else if t.bits() > ivt.bits() {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: t, arg: km1 }, t)
            } else {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: t, arg: km1 }, t)
            };
            let span = if lg == 0 {
                kt
            } else {
                let sh = emit_const(f, &mut em.g_insts, t, lg as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Ishl, args: [kt, sh] }, t)
            };
            // Below `l` all the way up (`first` holds at x0, the span fits under l), or above it without wrapping.
            let part = |f: &mut Function, em: &mut Emitter, first: IntCC| {
                let (room, within) = match first {
                    IntCC::Ult | IntCC::Slt | IntCC::Ule | IntCC::Sle => {
                        let within = if matches!(first, IntCC::Ule | IntCC::Sle) { IntCC::Ule } else { IntCC::Ult };
                        (push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [l0, x0] }, t), within)
                    }
                    _ => {
                        let top = if first.is_signed() { mask(t, u128::MAX) >> 1 } else { mask(t, u128::MAX) };
                        let top = emit_const(f, &mut em.g_insts, t, top);
                        (push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [top, x0] }, t), IntCC::Ule)
                    }
                };
                let c1 = icmp(f, em, first, x0, l0);
                let c2 = icmp(f, em, within, span, room);
                band(f, em, c1, c2)
            };
            let ok = if cc == IntCC::Ne {
                let below = part(f, em, IntCC::Ult);
                let above = part(f, em, IntCC::Ugt);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Bor, args: [below, above] }, Type::I8)
            } else {
                part(f, em, cc)
            };
            match fits {
                Some(fits) => band(f, em, ok, fits),
                None => ok,
            }
        }
    }
}

fn transform(f: &mut Function, plan: &Plan) {
    let h = plan.h;
    let hparams: Vec<Value> = f.block_params(h).to_vec();
    let ptys: Vec<Type> = hparams.iter().map(|&p| f.value_type(p)).collect();
    let vf = plan.vector_factor();
    let vw = plan.unrolled_lanes();
    let uf = plan.uf;
    let lane_ty_of = |f: &Function, v: Value| f.value_type(v);

    // Guard block on the entry edges. With one entry edge it uses the
    // edge's arguments directly (constant starts fold); otherwise it gets
    // the header's params.
    let g = f.create_block();
    let gparams: Vec<Value> = if let [(t, e)] = plan.entries[..] {
        let args: Vec<Value> = f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect();
        let bc = edge_mut(f, t, e as usize);
        bc.block = g;
        bc.args = ValueList::EMPTY;
        args
    } else {
        let gp: Vec<Value> = ptys.iter().map(|&t| f.append_block_param(g, t)).collect();
        for &(t, e) in &plan.entries {
            edge_mut(f, t, e as usize).block = g;
        }
        gp
    };
    let vph = f.create_block();
    let vb = f.create_block();
    let mid = f.create_block();
    // Vector loop params: inductions (scalar), reductions (UF vectors each).
    let mut vparams = vec![Value::INVALID; hparams.len()];
    let mut vacc: Vec<[Value; 2]> = vec![[Value::INVALID; 2]; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        match pk {
            ParamKind::Ind { .. } => vparams[k] = f.append_block_param(vb, ptys[k]),
            ParamKind::Red { .. } => {
                for u in 0..uf {
                    vacc[k][u as usize] = f.append_block_param(vb, Type::V128);
                }
            }
            ParamKind::Same => {}
        }
    }
    let mut em = Emitter {
        plan,
        gparams,
        vparams,
        g_insts: Vec::new(),
        vph_insts: Vec::new(),
        vb_insts: Vec::new(),
        uni_g: FxHashMap::default(),
        uni_v: FxHashMap::default(),
        uni_h: FxHashMap::default(),
        splat_h: FxHashMap::default(),
        vecs: FxHashMap::default(),
        steps: FxHashMap::default(),
    };

    // ---- guard: trip count, vector iterations, overlap checks.
    let ivt = ptys[plan.iv];
    let ParamKind::Ind { step } = plan.params[plan.iv] else { unreachable!() };
    let p0 = em.gparams[plan.iv];
    let n = em.emit_scalar(f, plan.bound, Ctx::Guard);
    let gi = &mut em.g_insts;
    let d = match plan.cc {
        IntCC::Ult | IntCC::Slt => {
            let op = if plan.cc == IntCC::Ult { BinaryOp::Umax } else { BinaryOp::Smax };
            let m = push(f, gi, InstData::Binary { op, args: [n, p0] }, ivt);
            push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [m, p0] }, ivt)
        }
        _ => push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [n, p0] }, ivt),
    };
    let lg = step.trailing_zeros() as u128;
    let trips = if step == 1 {
        d
    } else {
        let sh = emit_const(f, gi, ivt, lg);
        let q = push(f, gi, InstData::Binary { op: BinaryOp::Ushr, args: [d, sh] }, ivt);
        if plan.cc == IntCC::Ne {
            q
        } else {
            let mk = emit_const(f, gi, ivt, step as u128 - 1);
            let rem = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [d, mk] }, ivt);
            let z = emit_const(f, gi, ivt, 0);
            let nz = push(f, gi, InstData::Icmp { cc: IntCC::Ne, args: [rem, z] }, Type::I8);
            let nz = if ivt == Type::I8 { nz } else { push(f, gi, InstData::Unary { op: UnaryOp::Uext, ty: ivt, arg: nz }, ivt) };
            push(f, gi, InstData::Binary { op: BinaryOp::Iadd, args: [q, nz] }, ivt)
        }
    };
    let negvw = emit_const(f, gi, ivt, mask(ivt, (vw as u128).wrapping_neg()));
    let kv = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [trips, negvw] }, ivt);
    let z = emit_const(f, gi, ivt, 0);
    let mut guard = push(f, gi, InstData::Icmp { cc: IntCC::Ne, args: [kv, z] }, Type::I8);
    // End value of every induction after K iterations: p0 + K*step.
    let mut ind_end = vec![Value::INVALID; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        if let ParamKind::Ind { step } = *pk {
            let t = ptys[k];
            let kk = if t == ivt {
                kv
            } else if t.bits() > ivt.bits() {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: t, arg: kv }, t)
            } else {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: t, arg: kv }, t)
            };
            let sc = emit_const(f, &mut em.g_insts, t, mask(t, step as i128 as u128));
            let adv = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Imul, args: [kk, sc] }, t);
            ind_end[k] = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.gparams[k], adv] }, t);
        }
    }
    for g in &plan.guards {
        let ok = side_guard_value(f, &mut em, g, kv, ivt);
        guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, ok] }, Type::I8);
    }
    if !plan.checks.is_empty() {
        // Byte length of every accessed range: K * W/8 (as a pointer-sized
        // integer: i64, or i32 on wasm32).
        let pt = f.pointer_type();
        let k64 = if ivt == pt {
            if f.ptr_32 && plan.w > 8 {
                // `K << esz` must not wrap the 32-bit pointer type either.
                let lim = emit_const(f, &mut em.g_insts, ivt, (u32::MAX >> (plan.w / 8).trailing_zeros()) as u128);
                let fits = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Ule, args: [kv, lim] }, Type::I8);
                guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, fits] }, Type::I8);
            }
            kv
        } else if ivt.bits() < pt.bits() {
            push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: pt, arg: kv }, pt)
        } else {
            // A 64-bit count on a 32-bit target: the byte length must fit
            // the pointer type, or the overlap tests below would wrap.
            let lim = emit_const(f, &mut em.g_insts, ivt, (u32::MAX >> (plan.w / 8).trailing_zeros()) as u128);
            let fits = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Ule, args: [kv, lim] }, Type::I8);
            guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, fits] }, Type::I8);
            push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: pt, arg: kv }, pt)
        };
        let esz = emit_const(f, &mut em.g_insts, pt, (plan.w / 8).trailing_zeros() as u128);
        let len = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Ishl, args: [k64, esz] }, pt);
        let mut starts: FxHashMap<Inst, (Value, Value)> = FxHashMap::default();
        let mut range = |f: &mut Function, em: &mut Emitter, i: Inst| -> (Value, Value) {
            if let Some(&r) = starts.get(&i) {
                return r;
            }
            let (addr, offset) = match *f.inst(i) {
                InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } => (addr, offset),
                _ => unreachable!(),
            };
            let a = em.emit_scalar(f, addr, Ctx::Guard);
            let lo = if offset != 0 {
                let o = emit_const(f, &mut em.g_insts, pt, offset as i64 as u64 as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [a, o] }, pt)
            } else {
                a
            };
            let (lo, hi) = if plan.rev.contains(&i) {
                // Lane 0 is the top element: [lo + W - len, lo + W).
                let wb = emit_const(f, &mut em.g_insts, pt, (plan.w / 8) as u128);
                let top = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [lo, wb] }, pt);
                let bot = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [top, len] }, pt);
                (bot, top)
            } else {
                (lo, push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [lo, len] }, pt))
            };
            starts.insert(i, (lo, hi));
            (lo, hi)
        };
        for &(s, a) in &plan.checks {
            let (s0, s1) = range(f, &mut em, s);
            let (a0, a1) = range(f, &mut em, a);
            let gi = &mut em.g_insts;
            let c1 = push(f, gi, InstData::Icmp { cc: IntCC::Ule, args: [s1, a0] }, Type::I8);
            let c2 = push(f, gi, InstData::Icmp { cc: IntCC::Ule, args: [a1, s0] }, Type::I8);
            let ok = push(f, gi, InstData::Binary { op: BinaryOp::Bor, args: [c1, c2] }, Type::I8);
            guard = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [guard, ok] }, Type::I8);
        }
    }

    // ---- vector loop body, in program order.
    for &i in &plan.body {
        match *f.inst(i) {
            InstData::Store { flags, value, addr, offset } => {
                let a = em.emit_scalar(f, addr, Ctx::Body);
                let flags = flags.widened();
                for u in 0..uf {
                    let v = em.emit_vector(f, value, u);
                    let si = f.make_inst(InstData::Store { flags, value: v, addr: a, offset: offset + 16 * u as i32 }, &[]);
                    em.vb_insts.push(si);
                }
            }
            _ => {
                if f.num_results(i) == 1 {
                    let r = f.first_result(i);
                    if matches!(plan.kinds.get(&r), Some(Kind::Vec | Kind::Mask)) {
                        em.emit_vec_inst(f, i);
                    }
                }
            }
        }
    }
    // Reductions.
    let mut vacc_next: Vec<[Value; 2]> = vec![[Value::INVALID; 2]; hparams.len()];
    let mut acc_init: Vec<[Value; 2]> = vec![[Value::INVALID; 2]; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        if let ParamKind::Red { op, x, upd } = *pk {
            let t = lane_ty_of(f, upd);
            let shape = VecShape::from_lane(t).unwrap();
            for u in 0..uf {
                let vx = em.emit_vector(f, x, u);
                vacc_next[k][u as usize] =
                    push(f, &mut em.vb_insts, InstData::VBinary { op, shape, args: [vacc[k][u as usize], vx] }, Type::V128);
            }
            // Initial accumulators: zero for sums (r0 added at the end),
            // splat(r0) for min/max.
            let init = match op {
                BinaryOp::Iadd | BinaryOp::Isub => {
                    let (i, z) = make_vconst(f, 0);
                    em.vph_insts.push(i);
                    z
                }
                _ => push(f, &mut em.vph_insts, InstData::Splat { shape, arg: em.gparams[k] }, Type::V128),
            };
            acc_init[k] = [init, init];
        }
    }
    // Vector loop latch.
    let mut next_iv = vec![Value::INVALID; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        if let ParamKind::Ind { step } = *pk {
            let t = ptys[k];
            let inc = emit_const(f, &mut em.vb_insts, t, mask(t, (step as i128 * vw as i128) as u128));
            next_iv[k] = push(f, &mut em.vb_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.vparams[k], inc] }, t);
        }
    }
    let cont = push(f, &mut em.vb_insts, InstData::Icmp { cc: IntCC::Ne, args: [next_iv[plan.iv], ind_end[plan.iv]] }, Type::I8);
    let mut loop_args: Vec<Value> = Vec::new();
    let mut init_args: Vec<Value> = Vec::new();
    for (k, pk) in plan.params.iter().enumerate() {
        match pk {
            ParamKind::Ind { .. } => {
                loop_args.push(next_iv[k]);
                init_args.push(em.gparams[k]);
            }
            ParamKind::Red { .. } => {
                for u in 0..uf as usize {
                    loop_args.push(vacc_next[k][u]);
                    init_args.push(acc_init[k][u]);
                }
            }
            ParamKind::Same => {}
        }
    }
    let then_dest = f.block_call(vb, &loop_args);
    let else_dest = f.block_call(mid, &[]);
    let bi = f.make_inst(InstData::Brif { cond: cont, then_dest, else_dest }, &[]);
    em.vb_insts.push(bi);

    // ---- middle block: reduce, re-enter the scalar loop.
    let mut mid_insts: Vec<Inst> = Vec::new();
    let mut final_args: Vec<Value> = Vec::new();
    for (k, pk) in plan.params.iter().enumerate() {
        match *pk {
            ParamKind::Ind { .. } => final_args.push(next_iv[k]),
            ParamKind::Same => final_args.push(em.gparams[k]),
            ParamKind::Red { op, upd, .. } => {
                let t = lane_ty_of(f, upd);
                let shape = VecShape::from_lane(t).unwrap();
                let comb = if op == BinaryOp::Isub { BinaryOp::Iadd } else { op };
                let mut v = vacc_next[k][0];
                if uf == 2 {
                    v = push(f, &mut mid_insts, InstData::VBinary { op: comb, shape, args: [v, vacc_next[k][1]] }, Type::V128);
                }
                let r = push(f, &mut mid_insts, InstData::VReduce { op: comb, shape, arg: v }, t);
                let fin = match op {
                    BinaryOp::Iadd | BinaryOp::Isub => {
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.gparams[k], r] }, t)
                    }
                    _ => r,
                };
                final_args.push(fin);
            }
        }
    }
    let dest = f.block_call(h, &final_args);
    let j = f.make_inst(InstData::Jump { dest }, &[]);
    mid_insts.push(j);
    // Vector preheader.
    let dest = f.block_call(vb, &init_args);
    let j = f.make_inst(InstData::Jump { dest }, &[]);
    em.vph_insts.push(j);
    // Guard terminator.
    let then_dest = f.block_call(vph, &[]);
    let else_dest = f.block_call(h, &em.gparams.clone());
    let t = f.make_inst(InstData::Brif { cond: guard, then_dest, else_dest }, &[]);
    em.g_insts.push(t);

    f.blocks[g.index()].insts = std::mem::take(&mut em.g_insts);
    f.blocks[vph.index()].insts = std::mem::take(&mut em.vph_insts);
    f.blocks[vb.index()].insts = std::mem::take(&mut em.vb_insts);
    f.blocks[mid.index()].insts = mid_insts;
    let pos = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.splice(pos..pos, [g, vph, vb, mid]);
    let _ = vf;
}
