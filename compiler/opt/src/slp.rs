//! Superword-level parallelism (`slp`): packs isomorphic scalar operations
//! of one block into 128-bit vector operations.
//!
//! Seeds (each a bundle of `L = 128 / W` scalars of `W`-bit lanes, W = 32
//! or 64):
//! * consecutive stores of one block (same base, offsets `off + k*W/8`);
//! * loop-carried values: consecutive header params of a two-block loop
//!   (`H: brif c, B, E`, `B: ...; jump H(..)`) become one `v128` param when
//!   their back-edge values pack (e.g. the `(x, y)` / `(vx, vy)` pairs of
//!   an n-body step whose bodies live in registers);
//! * horizontal operations `op(a, b)` of 64-bit lanes whose operands pack
//!   into `[a, b]`: `vreduce` in lane order (bit-exact for `fadd` too).
//!
//! From each seed the operand bundles are grown bottom-up: same opcode in
//! every lane (operands are never swapped: float NaN propagation depends on
//! order), consecutive loads, a param bundle, one scalar (splat), constants,
//! or a gather of scalars (insertlane). `bitcast` between same-width ints
//! and floats is free on vectors. Each scalar belongs to at most one
//! bundle. Scalars still needed outside the packed code get an
//! `extractlane`. A block's (or loop's) packing is done all-or-nothing when
//! the instruction count drops (cost model below); dead scalars are left to
//! DCE (including the scalar loop-carried cycles).
//!
//! Scheduling: a vector operation is placed as early as its operands allow
//! (a vector store after the last scalar store of its bundle, a vector load
//! at the first scalar load); memory operations between the scalar lanes
//! that may alias the 16 moved bytes forbid the packing, as does a scalar
//! use of a packed value placed before the vector value exists.

use whizzler_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose};
use crate::util::*;
use crate::vectorize::wasm_simd_ok;

/// Node budget per block graph.
const MAX_NODES: usize = 1024;
/// Bundle recursion depth.
const MAX_DEPTH: u32 = 32;
/// Horizontal-operation seeds tried per block.
const MAX_HSEEDS: usize = 128;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // wasm32 without `simd128`: no v128 at all.
    if f.ptr_32 && !cx.decls.wasm_simd {
        return false;
    }
    slp(f)
}

pub fn run_pairs(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32 && !cx.decls.wasm_simd {
        return false;
    }
    slp_pairs(f)
}

pub fn slp(f: &mut Function) -> bool {
    if f.layout.is_empty() {
        return false;
    }
    let mut changed = false;
    if may_have_loops(f) {
        changed |= slp_loops(f);
    }
    changed |= slp_stores(f);
    changed
}

type Lanes = SmallVec<[Value; 4]>;

#[derive(Clone, Debug)]
enum NK {
    /// Lane-wise op with the opcode of lane 0.
    Op(InstData),
    /// Consecutive loads: lane 0's address and offset.
    Load { flags: MemFlags, addr: Value, offset: i32 },
    /// A vector loop param (bundle index).
    Param(usize),
    Splat(Value),
    Const(u128),
    Gather,
    /// `[a0 + a1, b0 + b1]` of two f64x2 vectors: the lanes are the
    /// `vreduce_fadd` of `a` and of `b` (one pairwise add).
    PairAdd(Value, Value),
}

#[derive(Clone, Debug)]
struct Node {
    nk: NK,
    lanes: Lanes,
    /// Scalar lane type.
    ty: Type,
    ops: SmallVec<[u32; 3]>,
    /// Insertion point in the block: before original instruction `at`.
    at: u32,
    /// Computed before the loop (preheader).
    hoist: bool,
}

/// Loop context of a graph built in a loop body.
struct LoopCx {
    h: Block,
    exit: Block,
    /// Single outside predecessor ending in a jump (hoisting target).
    preheader: Option<Block>,
    /// Bundles of header params: param indices.
    bundles: Vec<SmallVec<[usize; 4]>>,
    /// Header param -> (bundle, lane).
    param_lane: FxHashMap<Value, (usize, u8)>,
    in_loop: FxHashSet<Inst>,
}

enum Root {
    /// Scalar stores (lane order) of a value bundle.
    Store { stores: SmallVec<[Inst; 4]>, node: u32, at: u32 },
    /// `r = op(a, b)` replaced by `vreduce op [a, b]`.
    Horizontal { inst: Inst, op: BinaryOp, node: u32 },
    /// Back-edge value of a param bundle.
    Latch { bundle: usize, node: u32 },
}

struct Graph<'a> {
    f: &'a Function,
    blk: Block,
    pos: FxHashMap<Inst, u32>,
    lp: Option<&'a LoopCx>,
    nodes: Vec<Node>,
    memo: FxHashMap<Lanes, u32>,
    /// Scalar instructions replaced by a node lane (ops and bitcasts).
    owner: FxHashMap<Inst, u32>,
    /// Scalar values available as a node lane.
    lane_of: FxHashMap<Value, (u32, u8)>,
    /// Undo log: memo keys, owned insts, lane_of values.
    log: Vec<(Option<Lanes>, Option<Inst>, Option<Value>)>,
    roots: Vec<Root>,
    /// Instructions replaced by horizontal roots (never packed as lanes).
    hroots: FxHashSet<Inst>,
    /// Scalars kept scalar (gathered when a bundle needs them).
    no_pack: FxHashSet<Value>,
}

/// What emission needs from an analyzed graph (no borrow of the function).
struct Parts {
    pos: FxHashMap<Inst, u32>,
    nodes: Vec<Node>,
    lane_of: FxHashMap<Value, (u32, u8)>,
    owner: FxHashMap<Inst, u32>,
    memo: FxHashMap<Lanes, u32>,
    roots: Vec<Root>,
    hroots: FxHashSet<Inst>,
}

impl<'a> Graph<'a> {
    fn new(f: &'a Function, blk: Block, lp: Option<&'a LoopCx>) -> Self {
        let pos = f.block_insts(blk).iter().enumerate().map(|(k, &i)| (i, k as u32)).collect();
        Graph {
            f,
            blk,
            pos,
            lp,
            nodes: Vec::new(),
            memo: FxHashMap::default(),
            owner: FxHashMap::default(),
            lane_of: FxHashMap::default(),
            log: Vec::new(),
            roots: Vec::new(),
            hroots: FxHashSet::default(),
            no_pack: FxHashSet::default(),
        }
    }

    fn into_parts(self) -> Parts {
        Parts {
            pos: self.pos,
            nodes: self.nodes,
            lane_of: self.lane_of,
            owner: self.owner,
            memo: self.memo,
            roots: self.roots,
            hroots: self.hroots,
        }
    }

    fn from_parts(f: &'a Function, blk: Block, lp: Option<&'a LoopCx>, p: Parts) -> Self {
        Graph {
            f,
            blk,
            pos: p.pos,
            lp,
            nodes: p.nodes,
            memo: p.memo,
            owner: p.owner,
            lane_of: p.lane_of,
            log: Vec::new(),
            roots: p.roots,
            hroots: p.hroots,
            no_pack: FxHashSet::default(),
        }
    }

    fn checkpoint(&self) -> (usize, usize) {
        (self.nodes.len(), self.log.len())
    }

    fn rollback(&mut self, cp: (usize, usize)) {
        while self.log.len() > cp.1 {
            let (k, i, v) = self.log.pop().unwrap();
            if let Some(k) = k {
                self.memo.remove(&k);
            }
            if let Some(i) = i {
                self.owner.remove(&i);
            }
            if let Some(v) = v {
                self.lane_of.remove(&v);
            }
        }
        self.nodes.truncate(cp.0);
    }

    fn add(&mut self, key: Lanes, n: Node) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(n);
        self.memo.insert(key.clone(), id);
        self.log.push((Some(key), None, None));
        id
    }

    fn claim_inst_lane(&mut self, i: Inst, v: Value, id: u32, lane: u8) {
        self.owner.insert(i, id);
        self.lane_of.insert(v, (id, lane));
        self.log.push((None, Some(i), Some(v)));
    }

    /// Defining instruction of `v` if it is in the graph's block.
    fn local(&self, v: Value) -> Option<Inst> {
        let i = self.f.value_inst(v)?;
        self.pos.contains_key(&i).then_some(i)
    }

    fn outside_loop(&self, v: Value) -> bool {
        let Some(lp) = self.lp else { return false };
        match self.f.value_def(v) {
            ValueDef::Param(b, _) => b != lp.h && b != self.blk,
            ValueDef::Result(i, _) => !lp.in_loop.contains(&i),
            ValueDef::Alias(_) => unreachable!(),
        }
    }

    fn leaf(&mut self, key: Lanes, nk: NK, ty: Type) -> u32 {
        let lanes = key.clone();
        self.add(key, Node { nk, lanes, ty, ops: SmallVec::new(), at: 0, hoist: false })
    }

    /// Builds (or finds) the node producing `lanes`; `None` if impossible.
    fn build(&mut self, lanes: Lanes, depth: u32) -> Option<u32> {
        let f = self.f;
        if let Some(&id) = self.memo.get(&lanes) {
            return Some(id);
        }
        if depth > MAX_DEPTH || self.nodes.len() >= MAX_NODES {
            return None;
        }
        // Param bundle (in order; lanes may mix ints and floats of one width).
        if let Some(lp) = self.lp
            && let Some(&(b, 0)) = lp.param_lane.get(&lanes[0]) {
                let ok = lanes.iter().enumerate().all(|(k, v)| lp.param_lane.get(v) == Some(&(b, k as u8)));
                if ok && lp.bundles[b].len() == lanes.len() {
                    return self.memo.get(&lanes).copied();
                }
            }
        let ty = f.value_type(lanes[0]);
        if !(ty.is_int() || ty.is_float()) || ty.bits() * lanes.len() as u32 != 128 || lanes.iter().any(|&v| f.value_type(v) != ty) {
            return None;
        }
        let shape = VecShape::from_lane(ty)?;
        // One scalar: splat (or a constant).
        if lanes.iter().all(|&v| v == lanes[0]) {
            let v = lanes[0];
            if self.lane_of.contains_key(&v) {
                return None;
            }
            if let Some((_, bits)) = const_of(f, v) {
                return Some(self.leaf(lanes, NK::Const(crate::fold::vsplat(shape, bits)), ty));
            }
            return Some(self.leaf(lanes, NK::Splat(v), ty));
        }
        if lanes.iter().all(|&v| const_of(f, v).is_some()) {
            let bits = lanes.iter().enumerate().fold(0u128, |acc, (k, &v)| crate::fold::set_lane(shape, acc, k as u32, const_of(f, v).unwrap().1));
            return Some(self.leaf(lanes, NK::Const(bits), ty));
        }
        if let Some(id) = self.build_op(&lanes, ty, shape, depth) {
            return Some(id);
        }
        // Gather of available scalars.
        if lanes.iter().any(|v| self.lane_of.contains_key(v)) {
            return None;
        }
        Some(self.leaf(lanes, NK::Gather, ty))
    }

    fn build_op(&mut self, lanes: &Lanes, ty: Type, shape: VecShape, depth: u32) -> Option<u32> {
        let f = self.f;
        let insts: SmallVec<[Inst; 4]> = lanes.iter().map(|&v| self.local(v)).collect::<Option<_>>()?;
        if insts.iter().any(|i| self.owner.contains_key(i) || self.hroots.contains(i) || f.num_results(*i) != 1) {
            return None;
        }
        if !self.no_pack.is_empty() && lanes.iter().any(|v| self.no_pack.contains(v)) {
            return None;
        }
        // Distinct instructions.
        for (k, i) in insts.iter().enumerate() {
            if insts[..k].contains(i) {
                return None;
            }
        }
        let d0 = *f.inst(insts[0]);
        let cp = self.checkpoint();
        let res = (|| -> Option<u32> {
            match d0 {
                InstData::Unary { op: op @ (UnaryOp::Bitcast | UnaryOp::NonNull), arg, .. } => {
                    let from = f.value_type(arg);
                    if from.bits() != ty.bits() {
                        return None;
                    }
                    let mut args = Lanes::new();
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Unary { op: o, arg, .. } if o == op && f.value_type(arg) == from => args.push(f.resolve(arg)),
                            _ => return None,
                        }
                    }
                    // Same bits: the operand bundle's node.
                    let inner = self.build(args, depth + 1)?;
                    if matches!(self.nodes[inner as usize].nk, NK::Gather | NK::Splat(_)) {
                        return None;
                    }
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.claim_inst_lane(i, v, inner, k as u8);
                    }
                    self.memo.insert(lanes.clone(), inner);
                    self.log.push((Some(lanes.clone()), None, None));
                    Some(inner)
                }
                InstData::Binary { op, .. } => {
                    vbinary_ok(op, shape)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VBinary { op, shape, args: [Value::INVALID; 2] }) {
                        return None;
                    }
                    let (mut a, mut b) = (Lanes::new(), Lanes::new());
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Binary { op: o, args: [x, y] } if o == op => {
                                a.push(f.resolve(x));
                                b.push(f.resolve(y));
                            }
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    let nb = self.build(b, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[na, nb]))
                }
                InstData::Unary { op, ty: rt, arg } => {
                    let from = f.value_type(arg);
                    let vshape = crate::vectorize::vunary_shape(op, from, rt)?;
                    if f.ptr_32 && !wasm_simd_ok(&InstData::VUnary { op, shape: vshape, arg: Value::INVALID }) {
                        return None;
                    }
                    let mut a = Lanes::new();
                    for &i in &insts {
                        match *f.inst(i) {
                            InstData::Unary { op: o, arg, .. } if o == op && f.value_type(arg) == from => a.push(f.resolve(arg)),
                            _ => return None,
                        }
                    }
                    let na = self.build(a, depth + 1)?;
                    Some(self.op_node(lanes, &insts, d0, ty, &[na]))
                }
                // Two horizontal sums: one pairwise add of their vectors.
                InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg } if insts.len() == 2 => {
                    let &InstData::VReduce { op: BinaryOp::Fadd, shape: VecShape::F64x2, arg: arg1 } = f.inst(insts[1]) else {
                        return None;
                    };
                    let (va, vb) = (f.resolve(arg), f.resolve(arg1));
                    let id = self.leaf(lanes.clone(), NK::PairAdd(va, vb), ty);
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.claim_inst_lane(i, v, id, k as u8);
                    }
                    Some(id)
                }
                InstData::Load { ty: lt, flags, addr, offset } => {
                    if flags.contains(MemFlags::VOLATILE) || lt != ty {
                        return None;
                    }
                    let (b0, o0) = decompose(f, addr, offset as i64);
                    if b0 == Base::Unknown || self.lane_of.contains_key(&f.resolve(addr)) {
                        return None;
                    }
                    let mut common = flags;
                    for (k, &i) in insts.iter().enumerate() {
                        let &InstData::Load { ty: t, flags: fl, addr: a, offset: o } = f.inst(i) else { return None };
                        if t != lt || fl.contains(MemFlags::VOLATILE) {
                            return None;
                        }
                        let (bk, ok) = decompose(f, a, o as i64);
                        if bk != b0 || ok != o0 + k as i64 * lt.bytes() as i64 {
                            return None;
                        }
                        common = common.common(fl);
                    }
                    let flags = common.widened();
                    let id = self.leaf(lanes.clone(), NK::Load { flags, addr: f.resolve(addr), offset }, ty);
                    for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
                        self.claim_inst_lane(i, v, id, k as u8);
                    }
                    Some(id)
                }
                _ => None,
            }
        })();
        if res.is_none() {
            self.rollback(cp);
        }
        res
    }

    fn op_node(&mut self, lanes: &Lanes, insts: &[Inst], d0: InstData, ty: Type, ops: &[u32]) -> u32 {
        let id = self.add(
            lanes.clone(),
            Node { nk: NK::Op(d0), lanes: lanes.clone(), ty, ops: ops.iter().copied().collect(), at: 0, hoist: false },
        );
        for (k, (&i, &v)) in insts.iter().zip(lanes.iter()).enumerate() {
            self.claim_inst_lane(i, v, id, k as u8);
        }
        id
    }

    /// Tries a seed transactionally: `None` (and no trace) unless the root
    /// bundle packs into a real vector computation.
    fn try_root(&mut self, lanes: Lanes) -> Option<u32> {
        let cp = self.checkpoint();
        match self.build(lanes, 0) {
            Some(id) if matches!(self.nodes[id as usize].nk, NK::Op(_) | NK::Load { .. } | NK::Param(_)) => Some(id),
            Some(id) if self.lp.is_some() && id as usize >= cp.0 => Some(id),
            Some(id) if (id as usize) < cp.0 => Some(id),
            _ => {
                self.rollback(cp);
                None
            }
        }
    }
}

fn vbinary_ok(op: BinaryOp, shape: VecShape) -> Option<()> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        match op {
            Imul => shape != VecShape::I64x2,
            Iadd | Isub | Band | Bor | Bxor | Smin | Smax | Umin | Umax => true,
            _ => false,
        }
    };
    ok.then_some(())
}

// ------------------------------------------------------------ scheduling

/// A memory effect of the block, for reordering checks.
struct MemOp {
    pos: u32,
    inst: Inst,
    loc: Option<Loc>,
    writes: bool,
    reads: bool,
}

fn mem_ops(f: &Function, blk: Block) -> Vec<MemOp> {
    let mut v = Vec::new();
    for (k, &i) in f.block_insts(blk).iter().enumerate() {
        let d = f.inst(i);
        let (loc, reads, writes) = match *d {
            InstData::Load { ty, addr, offset, .. } => (Some(crate::alias::loc(f, addr, offset as i64, ty.bytes() as u64)), true, false),
            InstData::Store { value, addr, offset, .. } => {
                (Some(crate::alias::loc(f, addr, offset as i64, f.value_type(value).bytes() as u64)), false, true)
            }
            // an acquire load or fence orders accesses around it like a read+write barrier
            _ if d.is_sync_barrier() => (None, true, true),
            _ if d.reads_memory() || d.may_clobber_memory() => (None, d.reads_memory(), d.may_clobber_memory()),
            _ => continue,
        };
        v.push(MemOp { pos: k as u32, inst: i, loc, writes, reads });
    }
    v
}

/// No memory operation strictly between `lo` and `hi` (other than `own`)
/// conflicts with moving an access of `loc` (`write`: a store) across it.
fn no_conflict(mops: &[MemOp], alias: &AliasInfo, lo: u32, hi: u32, loc: &Loc, write: bool, own: &[Inst]) -> bool {
    mops.iter().filter(|m| m.pos > lo && m.pos < hi && !own.contains(&m.inst)).all(|m| {
        if !(m.writes || (write && m.reads)) {
            return true;
        }
        match &m.loc {
            Some(l) => !alias.may_alias(l, loc),
            None => !alias.call_may_touch(loc),
        }
    })
}

/// Placement and cost check; returns false if the graph cannot be emitted.
fn schedule(g: &mut Graph, alias: &AliasInfo, ext: &[(Value, ExtractAt, SmallVec<[Inst; 2]>)]) -> bool {
    let f = g.f;
    let mops = mem_ops(f, g.blk);
    let lp = g.lp;
    for id in 0..g.nodes.len() {
        let n = g.nodes[id].clone();
        let (at, hoist) = match &n.nk {
            NK::Param(_) => (0, false),
            NK::Const(_) => (0, lp.is_some_and(|l| l.preheader.is_some())),
            NK::Splat(_) | NK::Gather => {
                let mut at = 0;
                let mut all_out = true;
                for &v in &n.lanes {
                    if let Some(i) = g.local(v) {
                        at = at.max(g.pos[&i] + 1);
                    }
                    all_out &= g.outside_loop(v);
                }
                let hoist = all_out && lp.is_some_and(|l| l.preheader.is_some());
                (if hoist { 0 } else { at }, hoist)
            }
            NK::PairAdd(a, b) => {
                let at = [*a, *b].iter().filter_map(|&v| g.local(v)).map(|i| g.pos[&i] + 1).max().unwrap_or(0);
                (at, false)
            }
            NK::Op(_) => (n.ops.iter().map(|&o| g.nodes[o as usize].at).max().unwrap_or(0), false),
            NK::Load { addr, offset, .. } => {
                let ps: SmallVec<[u32; 4]> = n.lanes.iter().map(|&v| g.pos[&f.value_inst(v).unwrap()]).collect();
                let lo = *ps.iter().min().unwrap();
                let hi = *ps.iter().max().unwrap();
                if let Some(ai) = g.local(*addr)
                    && g.pos[&ai] >= lo
                {
                    return false;
                }
                let loc = crate::alias::loc(f, *addr, *offset as i64, 16);
                let own: SmallVec<[Inst; 4]> = n.lanes.iter().map(|&v| f.value_inst(v).unwrap()).collect();
                if !no_conflict(&mops, alias, lo, hi, &loc, false, &own) {
                    return false;
                }
                (lo, false)
            }
        };
        g.nodes[id].at = at;
        g.nodes[id].hoist = hoist;
    }
    // Store roots: after the last scalar store, no conflicting access between.
    for r in &mut g.roots {
        if let Root::Store { stores, node, at } = r {
            let ps: SmallVec<[u32; 4]> = stores.iter().map(|i| g.pos[i]).collect();
            let lo = *ps.iter().min().unwrap();
            let hi = *ps.iter().max().unwrap();
            let &InstData::Store { addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
            let loc = crate::alias::loc(f, addr, offset as i64, 16);
            if !no_conflict(&mops, alias, lo, hi, &loc, true, stores) {
                return false;
            }
            if g.nodes[*node as usize].at > hi {
                return false;
            }
            *at = hi + 1;
        }
    }
    // Late placement (keeps vector live ranges short, like the scalar code):
    // an operation goes where the last scalar of its bundle was, but not
    // after a consumer, a root, or a scalar use served by an extract.
    let n = g.nodes.len();
    let mut limit = vec![u32::MAX; n];
    let term = g.pos.len() as u32 - 1;
    for r in &g.roots {
        let (node, lim) = match *r {
            Root::Store { node, at, .. } => (node, at - 1),
            Root::Horizontal { inst, node, .. } => (node, g.pos[&inst]),
            Root::Latch { node, .. } => (node, term),
        };
        limit[node as usize] = limit[node as usize].min(lim);
    }
    for (v, place, users) in ext {
        if *place != ExtractAt::Node {
            continue;
        }
        let id = g.lane_of[v].0 as usize;
        for u in users {
            if let Some(&p) = g.pos.get(u) {
                limit[id] = limit[id].min(p);
            }
        }
    }
    for id in (0..n).rev() {
        let nd = &g.nodes[id];
        let movable = match nd.nk {
            NK::Op(_) | NK::PairAdd(..) => true,
            NK::Splat(_) | NK::Gather => !nd.hoist,
            _ => false,
        };
        if movable {
            let desired = match nd.nk {
                NK::Op(_) => nd.lanes.iter().filter_map(|&v| g.local(v)).map(|i| g.pos[&i]).max().unwrap_or(0),
                _ => u32::MAX,
            };
            let late = desired.min(limit[id]).min(term);
            if late > nd.at {
                g.nodes[id].at = late;
            }
        }
        let at = g.nodes[id].at;
        for k in 0..g.nodes[id].ops.len() {
            let o = g.nodes[id].ops[k] as usize;
            limit[o] = limit[o].min(at);
        }
    }
    true
}

/// Users of the given values (all values if `None`).
fn users_of(f: &Function, of: Option<&FxHashMap<Value, (u32, u8)>>) -> FxHashMap<Value, SmallVec<[Inst; 2]>> {
    let mut m: FxHashMap<Value, SmallVec<[Inst; 2]>> = FxHashMap::default();
    for (_, i) in f.layout_insts() {
        f.for_each_arg(i, |v| {
            if of.is_none_or(|o| o.contains_key(&v)) {
                let e = m.entry(v).or_default();
                if e.last() != Some(&i) {
                    e.push(i);
                }
            }
        });
    }
    m
}

/// Where scalar uses of a packed value need an extract.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum ExtractAt {
    /// In the graph's block, right after the node.
    Node,
    Header,
    Exit,
}

struct Plan {
    /// (value, block of placement, users to rewrite)
    extracts: Vec<(Value, ExtractAt, SmallVec<[Inst; 2]>)>,
}

type Ext = Vec<(Value, ExtractAt, SmallVec<[Inst; 2]>)>;

/// Finds the scalar uses of packed values that survive and where their
/// extract goes.
fn external_uses(g: &Graph, users: &FxHashMap<Value, SmallVec<[Inst; 2]>>, inst_block: &dyn Fn(Inst) -> Block) -> Option<Ext> {
    let f = g.f;
    let mut covered: FxHashSet<Inst> = g.owner.keys().copied().collect();
    let mut latch_term = None;
    for r in &g.roots {
        match r {
            Root::Store { stores, .. } => covered.extend(stores.iter().copied()),
            Root::Horizontal { inst, .. } => {
                covered.insert(*inst);
            }
            Root::Latch { .. } => latch_term = f.terminator(g.blk),
        }
    }
    let mut extracts = Vec::new();
    let mut vals: Vec<(&Value, &(u32, u8))> = g.lane_of.iter().collect();
    vals.sort_by_key(|(v, _)| v.index());
    for (&v, &(id, _)) in vals {
        let n = &g.nodes[id as usize];
        let mut ext: SmallVec<[Inst; 2]> = SmallVec::new();
        let mut place: Option<ExtractAt> = None;
        for &u in users.get(&v).map(|x| x.as_slice()).unwrap_or(&[]) {
            if covered.contains(&u) {
                continue;
            }
            if Some(u) == latch_term {
                // Covered if `v` only appears at packed latch positions.
                let lp = g.lp.unwrap();
                let InstData::Jump { dest } = *f.inst(u) else { return None };
                let packed: FxHashSet<usize> = lp.bundles.iter().flatten().copied().collect();
                if f.list(dest.args).iter().enumerate().all(|(k, &a)| f.resolve(a) != v || packed.contains(&k)) {
                    continue;
                }
            }
            let ub = inst_block(u);
            let at = if ub == g.blk {
                ExtractAt::Node
            } else if let Some(lp) = g.lp {
                if !matches!(n.nk, NK::Param(_)) {
                    return None;
                }
                if ub == lp.h { ExtractAt::Header } else { ExtractAt::Exit }
            } else {
                ExtractAt::Node
            };
            // One placement per value: the header dominates the body and the exit.
            place = Some(match (place, at) {
                (None, a) => a,
                (Some(a), b) if a == b => a,
                _ => ExtractAt::Header,
            });
            if place == Some(ExtractAt::Header) && !matches!(n.nk, NK::Param(_)) {
                return None;
            }
            ext.push(u);
        }
        if let Some(p) = place {
            extracts.push((v, p, ext));
        }
    }
    Some(extracts)
}

/// Checks that every extract precedes its users and evaluates the cost
/// model.
fn plan_extracts(g: &Graph, extracts: Ext) -> Option<Plan> {
    let mut cost_extract = 0usize;
    for (v, p, users) in &extracts {
        let n = &g.nodes[g.lane_of[v].0 as usize];
        if *p == ExtractAt::Node {
            for u in users {
                if g.pos.get(u).is_some_and(|&q| q < n.at) {
                    return None;
                }
            }
        }
        if *p != ExtractAt::Exit {
            cost_extract += 1;
        }
    }
    // Cost model: instructions in the block (or loop) before and after.
    let saved = g.owner.len()
        + g.roots
            .iter()
            .map(|r| match r {
                Root::Store { stores, .. } => stores.len(),
                Root::Horizontal { .. } => 1,
                Root::Latch { .. } => 0,
            })
            .sum::<usize>();
    let mut added = cost_extract;
    for n in &g.nodes {
        if n.hoist {
            continue;
        }
        added += match n.nk {
            NK::Op(_) | NK::Load { .. } | NK::Splat(_) | NK::PairAdd(..) => 1,
            NK::Param(_) => 0,
            NK::Const(_) => usize::from(g.lp.is_some()),
            NK::Gather => n.lanes.len(),
        };
    }
    added += g.roots.iter().filter(|r| !matches!(r, Root::Latch { .. })).count();
    (saved > added).then_some(Plan { extracts })
}

/// Optimistic cost check before the expensive analyses (use lists, alias
/// info): extracts cost nothing and hoistable leaves are free here.
fn rough_profit(g: &Graph) -> bool {
    let saved = g.owner.len()
        + g.roots
            .iter()
            .map(|r| match r {
                Root::Store { stores, .. } => stores.len(),
                Root::Horizontal { .. } => 1,
                Root::Latch { .. } => 0,
            })
            .sum::<usize>();
    let mut added = g.roots.iter().filter(|r| !matches!(r, Root::Latch { .. })).count();
    for n in &g.nodes {
        added += match n.nk {
            NK::Op(_) | NK::Load { .. } | NK::PairAdd(..) => 1,
            NK::Splat(_) | NK::Gather if n.lanes.iter().all(|&v| g.outside_loop(v)) => 0,
            NK::Splat(_) => 1,
            NK::Gather => n.lanes.len(),
            NK::Param(_) | NK::Const(_) => 0,
        };
    }
    saved > added
}

// ---------------------------------------------------------------- emission

/// Emits the vector code of a scheduled graph.
fn emit(f: &mut Function, blk: Block, lp: Option<&LoopCx>, g: Parts, plan: &Plan, vparams: &[Value]) {
    // (at, seq, inst) insertions into the block; hoisted ones.
    let mut ins: Vec<(u32, u32, Inst)> = Vec::new();
    let mut hoisted: Vec<Inst> = Vec::new();
    let mut seq = 0u32;
    let mut put = |ins: &mut Vec<(u32, u32, Inst)>, hoisted: &mut Vec<Inst>, at: u32, hoist: bool, i: Inst| {
        if hoist {
            hoisted.push(i);
        } else {
            ins.push((at, seq, i));
            seq += 1;
        }
    };
    let nodes = g.nodes;
    let mut vecs: Vec<Value> = Vec::with_capacity(nodes.len());
    for n in &nodes {
        let shape = VecShape::from_lane(n.ty).unwrap();
        let v = match &n.nk {
            NK::Param(b) => vparams[*b],
            NK::Const(bits) => {
                let (i, v) = make_vconst(f, *bits);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::Splat(x) => {
                let (i, v) = make_single_result_inst(f, InstData::Splat { shape, arg: *x }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                v
            }
            NK::Gather => {
                let (i, mut v) = make_single_result_inst(f, InstData::Splat { shape, arg: n.lanes[0] }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                for (k, &x) in n.lanes.iter().enumerate().skip(1) {
                    if x == n.lanes[0] {
                        continue;
                    }
                    let (i, nv) = make_single_result_inst(f, InstData::InsertLane { shape, lane: k as u8, args: [v, x] }, Type::V128);
                    put(&mut ins, &mut hoisted, n.at, n.hoist, i);
                    v = nv;
                }
                v
            }
            NK::Load { flags, addr, offset } => {
                let (i, v) = make_single_result_inst(f, InstData::Load { ty: Type::V128, flags: *flags, addr: *addr, offset: *offset }, Type::V128);
                put(&mut ins, &mut hoisted, n.at, false, i);
                v
            }
            NK::PairAdd(a, b) => {
                // zip1 = [a0, b0], zip2 = [a1, b1]; the backends fold the
                // three into one pairwise add where they have one.
                let lo: [u8; 16] = std::array::from_fn(|k| if k < 8 { k as u8 } else { 8 + k as u8 });
                let hi: [u8; 16] = std::array::from_fn(|k| if k < 8 { 8 + k as u8 } else { 16 + k as u8 });
                let (i0, z1) = make_single_result_inst(f, InstData::Shuffle { args: [*a, *b], idx: lo }, Type::V128);
                let (i1, z2) = make_single_result_inst(f, InstData::Shuffle { args: [*a, *b], idx: hi }, Type::V128);
                let (i2, v) = make_single_result_inst(f, InstData::VBinary { op: BinaryOp::Fadd, shape, args: [z1, z2] }, Type::V128);
                for i in [i0, i1, i2] {
                    put(&mut ins, &mut hoisted, n.at, false, i);
                }
                v
            }
            NK::Op(d) => {
                let a = |k: usize| vecs[n.ops[k] as usize];
                let d = match *d {
                    InstData::Binary { op, .. } => InstData::VBinary { op, shape, args: [a(0), a(1)] },
                    InstData::Unary { op, ty: rt, .. } => InstData::VUnary { op, shape: VecShape::from_lane(rt).unwrap(), arg: a(0) },
                    _ => unreachable!(),
                };
                let (i, v) = make_single_result_inst(f, d, Type::V128);
                put(&mut ins, &mut hoisted, n.at, false, i);
                v
            }
        };
        vecs.push(v);
    }
    // Roots.
    let mut dead: FxHashSet<Inst> = FxHashSet::default();
    let mut latch_vals: Vec<(usize, Value)> = Vec::new();
    for r in &g.roots {
        match *r {
            Root::Store { ref stores, node, at } => {
                let &InstData::Store { flags, addr, offset, .. } = f.inst(stores[0]) else { unreachable!() };
                let flags = stores[1..].iter().fold(flags, |common, &i| {
                    let &InstData::Store { flags, .. } = f.inst(i) else { unreachable!() };
                    common.common(flags)
                }).widened();
                let si = f.make_inst(InstData::Store { flags, value: vecs[node as usize], addr, offset }, &[]);
                put(&mut ins, &mut hoisted, at, false, si);
                dead.extend(stores.iter().copied());
            }
            Root::Horizontal { inst, op, node } => {
                let n = &nodes[node as usize];
                let shape = VecShape::from_lane(n.ty).unwrap();
                let (ri, rv) = make_single_result_inst(f, InstData::VReduce { op, shape, arg: vecs[node as usize] }, n.ty);
                let at = g.pos[&inst];
                put(&mut ins, &mut hoisted, at, false, ri);
                let r = f.first_result(inst);
                f.replace_uses(r, rv);
            }
            Root::Latch { bundle, node } => latch_vals.push((bundle, vecs[node as usize])),
        }
    }
    // Extracts.
    let mut head_ins: Vec<Inst> = Vec::new();
    let mut exit_ins: Vec<Inst> = Vec::new();
    for (v, place, users) in &plan.extracts {
        let (id, lane) = g.lane_of[v];
        let ty = f.value_type(*v);
        let shape = VecShape::from_lane(ty).unwrap();
        let (ei, ev) = make_single_result_inst(f, InstData::ExtractLane { shape, lane, arg: vecs[id as usize] }, ty);
        match place {
            ExtractAt::Node => put(&mut ins, &mut hoisted, nodes[id as usize].at, false, ei),
            ExtractAt::Header => head_ins.push(ei),
            ExtractAt::Exit => exit_ins.push(ei),
        }
        for &u in users {
            let v = *v;
            f.map_args(u, |x| if x == v { ev } else { x });
        }
    }
    // Rebuild the block.
    ins.sort_by_key(|&(at, s, _)| (at, s));
    let old = std::mem::take(&mut f.blocks[blk.index()].insts);
    let mut out = Vec::with_capacity(old.len() + ins.len());
    let mut k = 0;
    for (p, &i) in old.iter().enumerate() {
        while k < ins.len() && ins[k].0 as usize <= p {
            out.push(ins[k].2);
            k += 1;
        }
        if !dead.contains(&i) {
            out.push(i);
        }
    }
    // Insertions at the very end must precede the terminator; there are none
    // past the last instruction (`at` <= terminator position).
    while k < ins.len() {
        let t = out.pop().unwrap();
        out.push(ins[k].2);
        out.push(t);
        k += 1;
    }
    f.blocks[blk.index()].insts = out;
    let any_h = g.roots.iter().any(|r| matches!(r, Root::Horizontal { .. }));
    if let Some(lp) = lp {
        if !head_ins.is_empty() {
            let b = &mut f.blocks[lp.h.index()].insts;
            b.splice(0..0, head_ins);
        }
        if !exit_ins.is_empty() {
            let b = &mut f.blocks[lp.exit.index()].insts;
            b.splice(0..0, exit_ins);
        }
        if !hoisted.is_empty() {
            let ph = lp.preheader.unwrap();
            let b = &mut f.blocks[ph.index()].insts;
            let t = b.pop().unwrap();
            b.extend(hoisted);
            b.push(t);
        }
        // Back edge: append the packed values.
        let t = f.terminator(blk).unwrap();
        latch_vals.sort_by_key(|x| x.0);
        let vals: SmallVec<[Value; 8]> = latch_vals.iter().map(|x| x.1).collect();
        let idx = (0..num_edges(f, t)).find(|&e| edge(f, t, e).block == lp.h).unwrap();
        append_edge_args(f, t, idx, &vals);
    } else {
        debug_assert!(hoisted.is_empty());
    }
    if any_h {
        // `replace_uses` left aliases behind.
        resolve_aliases(f);
    }
}

// ------------------------------------------------------------- store seeds

/// Packs runs of consecutive stores, block by block.
#[inline]
fn is_slp_store_val(f: &Function, value: Value) -> bool {
    match f.value_inst_data(value) {
        Some(InstData::Binary { .. }) => true,
        Some(InstData::Unary { op, .. }) => !matches!(op, UnaryOp::Bitcast | UnaryOp::NonNull),
        _ => false,
    }
}

fn slp_stores(f: &mut Function) -> bool {
    let mut cand_blocks: SmallVec<[Block; 8]> = SmallVec::new();
    for &b in &f.layout {
        let mut n = 0usize;
        for &i in f.block_insts(b) {
            if let InstData::Store { flags, value, .. } = *f.inst(i)
                && !flags.contains(MemFlags::VOLATILE)
                && matches!(f.value_type(value).bits(), 32 | 64)
                && is_slp_store_val(f, value)
            {
                n += 1;
                if n >= 2 {
                    cand_blocks.push(b);
                    break;
                }
            }
        }
    }
    if cand_blocks.is_empty() {
        return false;
    }
    let mut alias: Option<AliasInfo> = None;
    let mut changed = false;
    let mut users: Option<FxHashMap<Value, SmallVec<[Inst; 2]>>> = None;
    let mut iblocks: Option<Vec<Block>> = None;
    for b in cand_blocks {
        // Group stores by (base, lane type), groups in order of appearance.
        let mut gidx: FxHashMap<(Base, Type), usize> = FxHashMap::default();
        let mut groups = Vec::new();
        for &i in f.block_insts(b) {
            if let InstData::Store { flags, value, addr, offset } = *f.inst(i) {
                let ty = f.value_type(value);
                if flags.contains(MemFlags::VOLATILE)
                    || !(ty.is_int() || ty.is_float())
                    || !matches!(ty.bits(), 32 | 64)
                    || !is_slp_store_val(f, value)
                {
                    continue;
                }
                let (base, off) = decompose(f, addr, offset as i64);
                if base == Base::Unknown {
                    continue;
                }
                let key = (base, VecShape::from_lane(ty).unwrap().as_int().lane_type());
                let k = *gidx.entry(key).or_insert_with(|| {
                    groups.push((key, Vec::new()));
                    groups.len() - 1
                });
                groups[k].1.push((off, i));
            }
        }
        let mut seeds: Vec<SmallVec<[Inst; 4]>> = Vec::new();
        for (key, mut v) in groups {
            if v.len() < 2 {
                continue;
            }
            let esz = key.1.bytes() as i64;
            let l = (16 / esz) as usize;
            v.sort_by_key(|&(o, _)| o);
            v.dedup_by_key(|x| x.0);
            let mut k = 0;
            while k + l <= v.len() {
                if (0..l).all(|j| v[k + j].0 == v[k].0 + j as i64 * esz) {
                    seeds.push(v[k..k + l].iter().map(|x| x.1).collect());
                    k += l;
                } else {
                    k += 1;
                }
            }
        }
        // Only stores of computed values seed: lanes must all come from the
        // same arithmetic operation. Copies (load/store pairs, moves through
        // bitcasts) are left to the backend's paired loads/stores, and seeds
        // of distinct or equal scalars never pack: skip them before building
        // anything.
        seeds.retain(|s| {
            let op = |i: Inst| match *f.inst(i) {
                InstData::Store { value, .. } => match f.value_inst_data(value) {
                    Some(InstData::Binary { op, .. }) => Some((0u8, *op as u8)),
                    Some(InstData::Unary { op, .. }) if !matches!(op, UnaryOp::Bitcast | UnaryOp::NonNull) => {
                        Some((1, *op as u8))
                    }
                    _ => None,
                },
                _ => None,
            };
            let o0 = op(s[0]);
            o0.is_some() && s[1..].iter().all(|&i| op(i) == o0)
        });
        if seeds.is_empty() {
            continue;
        }
        let fr: &Function = f;
        let mut g = Graph::new(fr, b, None);
        for s in &seeds {
            let lanes: Lanes = s.iter().map(|&i| match *fr.inst(i) {
                InstData::Store { value, .. } => fr.resolve(value),
                _ => unreachable!(),
            }).collect();
            // Every lane must store the same type.
            if lanes.iter().any(|&v| fr.value_type(v) != fr.value_type(lanes[0])) {
                continue;
            }
            let cp = g.checkpoint();
            match g.try_root(lanes) {
                Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_) | NK::Load { .. }) => {
                    g.roots.push(Root::Store { stores: s.clone(), node, at: 0 });
                }
                _ => g.rollback(cp),
            }
        }
        if g.roots.is_empty() || !rough_profit(&g) {
            continue;
        }
        // Use lists and instruction blocks are computed once per function:
        // emission elsewhere only adds users (affecting the cost estimate,
        // never correctness: packed scalars are left in place for DCE).
        let us = users.get_or_insert_with(|| users_of(fr, None));
        let ib_map = iblocks.get_or_insert_with(|| inst_blocks(fr));
        let ib = |i: Inst| ib_map.get(i.index()).copied().unwrap_or(Block::INVALID);
        let Some(ext) = external_uses(&g, us, &ib) else { continue };
        let alias = alias.get_or_insert_with(|| AliasInfo::compute(fr));
        if !schedule(&mut g, alias, &ext) {
            continue;
        }
        let Some(plan) = plan_extracts(&g, ext) else { continue };
        let parts = g.into_parts();
        emit(f, b, None, parts, &plan, &[]);
        changed = true;
    }
    changed
}

// -------------------------------------------------- division / root seeds

/// Seeds of [`slp_pairs`]: f64 divisions (`sqrt` when `roots`).
fn pair_seed(f: &Function, i: Inst, roots: bool) -> bool {
    match *f.inst(i) {
        InstData::Binary { op: BinaryOp::Fdiv, args: [x, _] } => !roots && f.value_type(x) == Type::F64,
        InstData::Unary { op: UnaryOp::Sqrt, arg, .. } => roots && f.value_type(arg) == Type::F64,
        _ => false,
    }
}

/// Packs pairs of independent f64 divisions (or square roots) of one block
/// with the isomorphic code that feeds them: a divider serves both lanes
/// of a `fdiv.2d` / `fsqrt.2d` in the time of one scalar operation (10%
/// more throughput on Apple cores, where an unrolled n-body step is bound
/// by the divider). The results are extracted for their scalar users.
///
/// The computation of the second lane is first moved up to the first
/// lane's (it is pure and does not depend on it), so that the vector code
/// precedes every user of the first result.
pub fn slp_pairs(f: &mut Function) -> bool {
    let mut changed = false;
    for k in 0..f.layout.len() {
        let b = f.layout[k];
        // One scan per block: most have neither.
        let (mut divs, mut roots) = (0u32, 0u32);
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Binary { op: BinaryOp::Fdiv, .. } => divs += 1,
                InstData::Unary { op: UnaryOp::Sqrt, .. } => roots += 1,
                _ => {}
            }
        }
        if (divs < 2 && roots < 2) || f.block_insts(b).len() > 4096 {
            continue;
        }
        if divs >= 2 {
            changed |= slp_pairs_block(f, b, false);
        }
        if roots >= 2 {
            changed |= slp_pairs_block(f, b, true);
        }
    }
    changed
}

/// Moves the part of `c`'s computation that follows `a` in the block to
/// right after `a`. False (nothing moved) if `c` depends on `a` or on an
/// instruction that cannot be moved: only pure instructions move, and
/// loads that no effect (store, call, trap) separates from `a`.
fn hoist_slice(f: &mut Function, b: Block, a: Inst, c: Inst) -> bool {
    let insts = f.block_insts(b);
    let pos: FxHashMap<Inst, usize> = insts.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let pa = pos[&a];
    let plain_load = |i: Inst| matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE));
    let barrier = (pa + 1..insts.len()).find(|&p| !f.inst(insts[p]).is_pure() && !plain_load(insts[p])).unwrap_or(insts.len());
    let mut seen: FxHashSet<Inst> = FxHashSet::default();
    let mut work = vec![c];
    let mut moved: Vec<usize> = Vec::new();
    while let Some(i) = work.pop() {
        if !seen.insert(i) {
            continue;
        }
        if i == a || seen.len() > 256 {
            return false;
        }
        let p = pos[&i];
        if p > pa {
            if !(f.inst(i).is_pure() || (plain_load(i) && p < barrier)) || f.inst(i).is_terminator() {
                return false;
            }
            moved.push(p);
        }
        f.for_each_arg(i, |v| {
            if let Some(d) = f.value_inst(f.resolve(v))
                && pos.contains_key(&d)
            {
                work.push(d);
            }
        });
    }
    moved.sort_unstable();
    if moved.iter().enumerate().all(|(k, &p)| p == pa + 1 + k) {
        return true;
    }
    let mut out: Vec<Inst> = Vec::with_capacity(insts.len());
    out.extend_from_slice(&insts[..=pa]);
    out.extend(moved.iter().map(|&p| insts[p]));
    let is_moved: FxHashSet<usize> = moved.iter().copied().collect();
    out.extend(insts.iter().enumerate().skip(pa + 1).filter(|(p, _)| !is_moved.contains(p)).map(|(_, &i)| i));
    f.blocks[b.index()].insts = out;
    true
}

fn slp_pairs_block(f: &mut Function, b: Block, roots: bool) -> bool {
    // Pair the seeds in block order: neighbours of the same shape.
    let seeds: Vec<Inst> = f.block_insts(b).iter().copied().filter(|&i| pair_seed(f, i, roots)).collect();
    let similar = |f: &Function, a: Inst, c: Inst| {
        let (mut x, mut y): (SmallVec<[Value; 2]>, SmallVec<[Value; 2]>) = (SmallVec::new(), SmallVec::new());
        f.for_each_arg(a, |v| x.push(f.resolve(v)));
        f.for_each_arg(c, |v| y.push(f.resolve(v)));
        x.len() == y.len()
            && x.iter().zip(&y).all(|(&p, &q)| {
                p == q || (const_of(f, p).is_some() && const_of(f, q).is_some()) || (f.value_inst(p).is_some() && top_op(f, p) == top_op(f, q))
            })
    };
    let mut pairs: Vec<(Inst, Inst)> = Vec::new();
    let mut k = 0;
    while k + 1 < seeds.len() && pairs.len() < 64 {
        let (a, c) = (seeds[k], seeds[k + 1]);
        if similar(f, a, c) && hoist_slice(f, b, a, c) {
            pairs.push((a, c));
            k += 2;
        } else {
            k += 1;
        }
    }
    let dbg = std::env::var_os("WHIZZLER_SLP_DEBUG").is_some();
    if dbg {
        eprintln!("slp_pairs {} {b}: {} seeds, {} pairs", f.name, seeds.len(), pairs.len());
    }
    if pairs.is_empty() {
        return false;
    }
    let fr: &Function = f;
    // Operations whose scalars are needed elsewhere stay scalar (their
    // bundle is gathered): rebuild until none is left.
    let mut no_pack: FxHashSet<Value> = FxHashSet::default();
    let mut round = 0;
    let (mut g, users) = loop {
        let mut g = Graph::new(fr, b, None);
        g.no_pack = no_pack.clone();
        let mut tops: FxHashSet<u32> = FxHashSet::default();
        for &(a, c) in &pairs {
            if g.owner.contains_key(&a) || g.owner.contains_key(&c) {
                continue;
            }
            let lanes: Lanes = SmallVec::from_slice(&[fr.first_result(a), fr.first_result(c)]);
            let cp = g.checkpoint();
            match g.try_root(lanes) {
                Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_)) => {
                    tops.insert(node);
                }
                _ => g.rollback(cp),
            }
        }
        if tops.is_empty() || !rough_profit(&g) {
            if dbg {
                eprintln!("  {} tops, {} nodes: no profit", tops.len(), g.nodes.len());
            }
            return false;
        }
        let users = users_of(fr, Some(&g.lane_of));
        let mut grew = false;
        for (v, &(id, _)) in &g.lane_of {
            if tops.contains(&id) || !matches!(g.nodes[id as usize].nk, NK::Op(_)) {
                continue;
            }
            if users.get(v).is_some_and(|us| us.iter().any(|u| !g.owner.contains_key(u))) {
                for &l in &g.nodes[id as usize].lanes {
                    grew |= no_pack.insert(l);
                }
            }
        }
        round += 1;
        if !grew {
            break (g, users);
        }
        if round > 4 {
            return false;
        }
    };
    let ib_map = inst_blocks(fr);
    let ib = |i: Inst| ib_map.get(i.index()).copied().unwrap_or(Block::INVALID);
    let Some(ext) = external_uses(&g, &users, &ib) else { return false };
    let alias = AliasInfo::compute(fr);
    if !schedule(&mut g, &alias, &ext) {
        if dbg {
            eprintln!("  not schedulable");
        }
        return false;
    }
    let Some(plan) = plan_extracts(&g, ext) else {
        if dbg {
            eprintln!("  {} nodes: extracts cost too much", g.nodes.len());
        }
        return false;
    };
    if dbg {
        eprintln!("  packed, {} nodes", g.nodes.len());
    }
    let parts = g.into_parts();
    emit(f, b, None, parts, &plan, &[]);
    true
}

// -------------------------------------------------------------- loop seeds

fn slp_loops(f: &mut Function) -> bool {
    let loops = crate::vectorize::two_block_loops(f);
    if loops.is_empty() {
        return false;
    }
    let has_fp_bitcast = f.layout_insts().any(|(_, i)| {
        matches!(f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, ty, .. } if matches!(ty, Type::F32 | Type::F64))
    });
    let mut changed = has_fp_bitcast && retype_float_params(f, &loops);
    for (h, b) in loops {
        if f.block_params(h).len() >= 2 && slp_loop(f, h, b) {
            changed = true;
        }
    }
    changed
}

/// Loop-carried values kept as integer bits but only used as floats (SROA
/// types memcpy'd fields as integers): a header param of int type whose
/// every use is a `bitcast` to one float type, and whose incoming values
/// are `bitcast`s from that float type, integer constants or the param
/// itself, becomes a float param. Saves two register-file moves per
/// iteration and lets such values pack with float neighbours.
fn retype_float_params(f: &mut Function, loops: &[(Block, Block)]) -> bool {
    // Candidate params -> float type they are bitcast to (None: no use yet).
    let mut cand: FxHashMap<Value, Option<Type>> = FxHashMap::default();
    for &(h, _) in loops {
        for &p in f.block_params(h) {
            if matches!(f.value_type(p), Type::I32 | Type::I64) {
                cand.insert(p, None);
            }
        }
    }
    if cand.is_empty() {
        return false;
    }
    let float_of = |t: Type| if t == Type::I32 { Type::F32 } else { Type::F64 };
    let mut bad: FxHashSet<Value> = FxHashSet::default();
    let mut casts: Vec<(Value, Value)> = Vec::new();
    for (_, i) in f.layout_insts() {
        let d = f.inst(i);
        if let InstData::Unary { op: UnaryOp::Bitcast, ty, arg } = *d
            && let Some(e) = cand.get_mut(&arg)
            && ty == float_of(f.value_type(arg))
        {
            *e = Some(ty);
            casts.push((arg, f.first_result(i)));
            continue;
        }
        if d.is_terminator() {
            // Branch args are checked per edge below; other operands
            // (conditions, switch selectors, returned values) disqualify.
            let mut other: SmallVec<[Value; 4]> = SmallVec::new();
            match *d {
                InstData::Brif { cond, .. } => other.push(cond),
                InstData::Switch { arg, .. } => other.push(arg),
                InstData::Return { args } => other.extend(f.list(args).iter().copied()),
                _ => {}
            }
            for v in other {
                if cand.contains_key(&v) {
                    bad.insert(v);
                }
            }
            continue;
        }
        f.for_each_arg(i, |v| {
            if cand.contains_key(&v) {
                bad.insert(v);
            }
        });
    }
    // Incoming values, edge by edge.
    let mut edges: FxHashMap<Block, Vec<(Inst, usize)>> = FxHashMap::default();
    let headers: FxHashSet<Block> = loops.iter().map(|x| x.0).collect();
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                if headers.contains(&bc.block) {
                    edges.entry(bc.block).or_default().push((t, e));
                }
                for (pos, &a) in f.list(bc.args).iter().enumerate() {
                    // A candidate passed to anything but its own position.
                    if cand.contains_key(&a) && f.block_params(bc.block).get(pos) != Some(&a) {
                        bad.insert(a);
                    }
                }
            }
        }
    }
    let mut changed = false;
    let mut dead_casts: FxHashSet<Inst> = FxHashSet::default();
    for &(h, _) in loops {
        let params: Vec<Value> = f.block_params(h).to_vec();
        for (k, &p) in params.iter().enumerate() {
            let Some(&Some(fty)) = cand.get(&p) else { continue };
            if bad.contains(&p) {
                continue;
            }
            let Some(es) = edges.get(&h) else { continue };
            let ok = es.iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e).args)[k]);
                a == p
                    || iconst_of(f, a).is_some()
                    || matches!(f.value_inst_data(a), Some(&InstData::Unary { op: UnaryOp::Bitcast, arg, .. }) if f.value_type(arg) == fty)
            });
            if !ok {
                continue;
            }
            // Retype in place (the param keeps its position, so bundles of
            // neighbouring params still line up).
            let es = es.clone();
            for (t, e) in es {
                let a = f.resolve(f.list(edge(f, t, e).args)[k]);
                let na = if a == p {
                    p
                } else if let Some((_, bits)) = iconst_of(f, a) {
                    let pb = f.layout.iter().copied().find(|&b| f.terminator(b) == Some(t)).unwrap();
                    let (ci, cv) = make_const(f, fty, bits).unwrap();
                    let at = f.end_insert_pos(pb);
                    f.blocks[pb.index()].insts.insert(at, ci);
                    cv
                } else {
                    let &InstData::Unary { arg, .. } = f.value_inst_data(a).unwrap() else { unreachable!() };
                    f.resolve(arg)
                };
                let bc = edge(f, t, e);
                let mut args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
                args[k] = na;
                let l = f.make_list(&args);
                edge_mut(f, t, e).args = l;
            }
            f.values[p.index()].ty = fty;
            for &(src, r) in &casts {
                if src == p {
                    dead_casts.insert(f.value_inst(r).unwrap());
                    f.replace_uses(r, p);
                }
            }
            changed = true;
        }
    }
    if !dead_casts.is_empty() {
        // The casts now read a float: drop them (their results are aliased).
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            f.blocks[b.index()].insts.retain(|i| !dead_casts.contains(i));
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// Lane width and kind of a param for bundling.
fn lane_bits(ty: Type) -> Option<u32> {
    ((ty.is_int() || ty.is_float()) && matches!(ty.bits(), 32 | 64)).then(|| ty.bits())
}

/// Opcode of `v` with `bitcast`/`nonnull` looked through.
fn top_op(f: &Function, mut v: Value) -> Option<(std::mem::Discriminant<InstData>, Option<BinaryOp>, Option<UnaryOp>)> {
    for _ in 0..4 {
        match *f.value_inst_data(v)? {
            InstData::Unary { op: UnaryOp::Bitcast | UnaryOp::NonNull, arg, .. } => v = arg,
            ref d => {
                let (b, u) = match *d {
                    InstData::Binary { op, .. } => (Some(op), None),
                    InstData::Unary { op, .. } => (None, Some(op)),
                    _ => (None, None),
                };
                return Some((std::mem::discriminant(d), b, u));
            }
        }
    }
    None
}

fn slp_loop(f: &mut Function, h: Block, b: Block) -> bool {
    if !f.block_params(b).is_empty() {
        return false;
    }
    let Some(bt) = f.terminator(b) else { return false };
    let InstData::Jump { dest: latch } = *f.inst(bt) else { return false };
    if latch.block != h {
        return false;
    }
    let Some(ht) = f.terminator(h) else { return false };
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { return false };
    let exit = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => else_dest,
        (false, true) => then_dest,
        _ => return false,
    };
    if exit.block == h || !exit.args.is_empty() {
        return false;
    }
    // Candidate bundles: consecutive params of one lane width whose back-edge
    // values have the same top opcode.
    let params: Vec<Value> = f.block_params(h).to_vec();
    let largs: Vec<Value> = f.list(latch.args).iter().map(|&v| f.resolve(v)).collect();
    let mut cands: Vec<SmallVec<[usize; 4]>> = Vec::new();
    let mut k = 0;
    while k < params.len() {
        let Some(w) = lane_bits(f.value_type(params[k])) else {
            k += 1;
            continue;
        };
        let l = (128 / w) as usize;
        if k + l > params.len() {
            break;
        }
        // `p + c` in every lane (counters, pointer inductions): their
        // scalar uses (compares, addresses) would all need extracts.
        let induction = |j: usize| match f.value_inst_data(largs[k + j]) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                let p = params[k + j];
                (f.resolve(x) == p && const_of(f, y).is_some()) || (f.resolve(y) == p && const_of(f, x).is_some())
            }
            _ => false,
        };
        let ok = (0..l).all(|j| {
            let p = params[k + j];
            lane_bits(f.value_type(p)) == Some(w) && largs[k + j] != p
        }) && !(0..l).all(induction) && {
            let t0 = top_op(f, largs[k]);
            t0.is_some() && (1..l).all(|j| top_op(f, largs[k + j]) == t0)
        };
        if ok {
            cands.push((k..k + l).collect());
            k += l;
        } else {
            k += 1;
        }
    }
    if cands.is_empty() {
        return false;
    }
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    if cfg.preds(exit.block) != [h] {
        return false;
    }
    let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|&p| p != b).collect();
    let preheader = (outside.len() == 1)
        .then(|| outside[0])
        .filter(|&p| f.terminator(p).is_some_and(|t| matches!(f.inst(t), InstData::Jump { .. })));
    let mut in_loop: FxHashSet<Inst> = FxHashSet::default();
    for blk in [h, b] {
        in_loop.extend(f.block_insts(blk).iter().copied());
    }
    let fr: &Function = f;
    // Shrink the set of bundles until every back-edge value packs.
    let mut bundles = cands;
    let mut tried: Vec<SmallVec<[usize; 4]>> = Vec::new();
    let (parts, lp) = loop {
        if bundles.is_empty() {
            return false;
        }
        let mut param_lane = FxHashMap::default();
        for (bi, bd) in bundles.iter().enumerate() {
            for (j, &pi) in bd.iter().enumerate() {
                param_lane.insert(params[pi], (bi, j as u8));
            }
        }
        let lp = LoopCx { h, exit: exit.block, preheader, bundles: bundles.clone(), param_lane, in_loop: in_loop.clone() };
        let mut g = Graph::new(fr, b, Some(&lp));
        for (bi, bd) in bundles.iter().enumerate() {
            let lanes: Lanes = bd.iter().map(|&pi| params[pi]).collect();
            let ty = fr.value_type(lanes[0]);
            // Lanes may mix ints and floats of one width: use lane 0's type.
            let id = g.leaf(lanes.clone(), NK::Param(bi), ty);
            for (j, &v) in lanes.iter().enumerate() {
                g.lane_of.insert(v, (id, j as u8));
            }
        }
        let mut failed = None;
        for (bi, bd) in bundles.iter().enumerate() {
            let lanes: Lanes = bd.iter().map(|&pi| largs[pi]).collect();
            if lanes.iter().any(|&v| fr.value_type(v) != fr.value_type(lanes[0])) {
                failed = Some(bi);
                break;
            }
            match g.try_root(lanes) {
                Some(node) => g.roots.push(Root::Latch { bundle: bi, node }),
                None => {
                    failed = Some(bi);
                    break;
                }
            }
        }
        match failed {
            Some(bi) => {
                let bd = bundles.remove(bi);
                tried.push(bd);
            }
            None => {
                // Params left out (a greedy scan can pair `[z, vx]` and
                // `[vy, vz]`, both failing, and never try `[vx, vy]`): try
                // new consecutive bundles among them.
                let mut fresh: Vec<SmallVec<[usize; 4]>> = Vec::new();
                let mut k = 0;
                while k < params.len() {
                    let free = |p: usize| !bundles.iter().any(|b| b.contains(&p)) && !fresh.iter().any(|b| b.contains(&p));
                    let Some(w) = lane_bits(fr.value_type(params[k])) else {
                        k += 1;
                        continue;
                    };
                    let l = (128 / w) as usize;
                    let cand: SmallVec<[usize; 4]> = (k..k + l).collect();
                    let ok = k + l <= params.len()
                        && cand.iter().all(|&p| free(p) && lane_bits(fr.value_type(params[p])) == Some(w) && largs[p] != params[p])
                        && !tried.contains(&cand)
                        && {
                            let t0 = top_op(fr, largs[k]);
                            t0.is_some() && cand.iter().all(|&p| top_op(fr, largs[p]) == t0)
                        };
                    if ok {
                        fresh.push(cand);
                        k += l;
                    } else {
                        k += 1;
                    }
                }
                if !fresh.is_empty() {
                    tried.extend(fresh.iter().cloned());
                    bundles.extend(fresh);
                    continue;
                }
                if std::env::var_os("WHIZZLER_SLP_DEBUG").is_some() {
                    eprintln!("slp_loop {} bundles {:?} (of {} params)", fr.name, bundles, params.len());
                }
                let parts = g.into_parts();
                break (parts, lp);
            }
        }
    };
    let mut g = Graph::from_parts(fr, b, Some(&lp), parts);
    // Param bundles whose lanes have mixed types: the node type is lane 0's;
    // extracts use each value's own type (same width).
    // Horizontal seeds: op(a, b) with [a, b] packing.
    let mut tried = 0;
    let binsts: Vec<Inst> = fr.block_insts(b).to_vec();
    for &i in &binsts {
        if tried >= MAX_HSEEDS {
            break;
        }
        let InstData::Binary { op, args: [x, y] } = *fr.inst(i) else { continue };
        let ty = fr.value_type(x);
        let ok = match ty {
            Type::F64 => matches!(op, BinaryOp::Fadd | BinaryOp::Fmin | BinaryOp::Fmax),
            Type::I64 => matches!(op, BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax),
            _ => false,
        };
        let ok = ok
            && (!fr.ptr_32
                || VecShape::from_lane(ty).is_some_and(|shape| {
                    wasm_simd_ok(&InstData::VReduce { op, shape, arg: Value::INVALID })
                }));
        if !ok || g.owner.contains_key(&i) {
            continue;
        }
        let (x, y) = (fr.resolve(x), fr.resolve(y));
        if x == y || top_op(fr, x).is_none() || top_op(fr, x) != top_op(fr, y) {
            continue;
        }
        tried += 1;
        let cp = g.checkpoint();
        match g.try_root(SmallVec::from_slice(&[x, y])) {
            Some(node) if matches!(g.nodes[node as usize].nk, NK::Op(_) | NK::Load { .. }) && !g.owner.contains_key(&i) => {
                g.hroots.insert(i);
                g.roots.push(Root::Horizontal { inst: i, op, node })
            }
            _ => g.rollback(cp),
        }
    }
    if !rough_profit(&g) {
        return false;
    }
    let users = users_of(fr, Some(&g.lane_of));
    let ib = |i: Inst| {
        if in_loop.contains(&i) {
            if fr.block_insts(b).contains(&i) { b } else { h }
        } else {
            exit.block
        }
    };
    let Some(ext) = external_uses(&g, &users, &ib) else { return false };
    let alias = AliasInfo::compute(fr);
    if !schedule(&mut g, &alias, &ext) {
        return false;
    }
    let Some(plan) = plan_extracts(&g, ext) else { return false };
    // Exit extracts need the exit block to dominate the outside uses: the
    // exit's only predecessor is the header, and outside uses of header
    // params are dominated by the header, hence by the exit.
    let nb = lp.bundles.len();
    let parts = g.into_parts();
    // New vector params, fed on every entry edge with the packed init values.
    let vparams: Vec<Value> = (0..nb).map(|_| f.append_block_param(h, Type::V128)).collect();
    let mut entry_edges: Vec<(Block, Inst, usize)> = Vec::new();
    for &p in cfg.preds(h) {
        if p == b {
            continue;
        }
        let t = f.terminator(p).unwrap();
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                entry_edges.push((p, t, e));
            }
        }
    }
    for (pb, t, e) in entry_edges {
        let init: Vec<Value> = f.list(edge(f, t, e).args).to_vec();
        let mut new_insts: Vec<Inst> = Vec::new();
        let mut vals: Vec<Value> = Vec::new();
        for bd in &lp.bundles {
            let ty = f.value_type(params[bd[0]]);
            let shape = VecShape::from_lane(ty).unwrap();
            let x0 = f.resolve(init[bd[0]]);
            let x0 = as_type(f, &mut new_insts, x0, ty);
            let (i0, mut v) = make_single_result_inst(f, InstData::Splat { shape, arg: x0 }, Type::V128);
            new_insts.push(i0);
            for (j, &pi) in bd.iter().enumerate().skip(1) {
                let x = f.resolve(init[pi]);
                let x = as_type(f, &mut new_insts, x, ty);
                let (ii, nv) = make_single_result_inst(f, InstData::InsertLane { shape, lane: j as u8, args: [v, x] }, Type::V128);
                new_insts.push(ii);
                v = nv;
            }
            vals.push(v);
        }
        let end = f.end_insert_pos(pb);
        let tail = &f.blocks[pb.index()].insts[end..];
        let after_call = f.invoking_call(pb).is_some()
            && lp.bundles.iter().flatten().any(|&pi| {
                matches!(f.values[f.resolve(init[pi]).index()].def, ValueDef::Result(x, _) if tail.contains(&x))
            });
        let at = if after_call { f.blocks[pb.index()].insts.len() - 1 } else { end };
        f.blocks[pb.index()].insts.splice(at..at, new_insts);
        append_edge_args(f, t, e, &vals);
    }
    emit(f, b, Some(&lp), parts, &plan, &vparams);
    true
}

/// `v` reinterpreted as `ty` (same width).
fn as_type(f: &mut Function, out: &mut Vec<Inst>, v: Value, ty: Type) -> Value {
    if f.value_type(v) == ty {
        return v;
    }
    let (i, r) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: v }, ty);
    out.push(i);
    r
}
