//! Shared helpers for the passes: constants, edges, use counts, CFG utilities.

use std::cell::{OnceCell, RefCell};
use std::rc::Rc;

use whizzler_ir::analysis::{Cfg, DomTree, LoopInfo, reverse_postorder};
use whizzler_ir::*;
use smallvec::SmallVec;

/// Whether `callee` is an in-place x86-64 inline assembly call
/// (`whizzler_x86_64::X86_ASM_PREFIX`), which can depend on its frame/`[rip]`
/// position and requires literal `SymbolAddr` operands for `sym` relocations.
#[inline]
pub(crate) fn is_inline_asm_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    decls.func(callee).name.starts_with("__whizzler_x86_asm_")
}

/// Whether every use of a slot address in this block (or outlined suffix)
/// stays in the region. All of the slot's `StackAddr`s must be in `insts`, and
/// `outside` marks values with uses the scan cannot see.
pub(crate) fn stack_addr_stays_local(
    f: &Function,
    block: Block,
    insts: &[Inst],
    slot: StackSlot,
    outside: &[bool],
    decls: &ModuleDecls,
    nocapture: impl Fn(FuncId, usize) -> bool,
) -> bool {
    let mut derived = SmallVec::<[Value; 8]>::new();
    let invoking = f.invoking_call(block);
    for &i in insts {
        let local = |v| derived.contains(&f.resolve(v));
        match *f.inst(i) {
            InstData::StackAddr { slot: s, .. } if s == slot => {}
            _ if derived.is_empty() || !f.inst_args(i).into_iter().any(local) => continue,
            InstData::Load { .. } => continue,
            InstData::Store { value, .. } if !local(value) => continue,
            InstData::MemOp { kind, args: [_, src, len] }
                if !local(len) && (kind != MemOpKind::Set || !local(src)) => continue,
            InstData::Unary { op: UnaryOp::NonNull, .. } => {}
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if !(local(a) && local(b)) => {}
            InstData::Binary { op: BinaryOp::Isub, args: [_, b] } if !local(b) => {}
            InstData::Select { cond, .. } if !local(cond) => {}
            InstData::Call { callee, args } => {
                let d = decls.func(callee);
                let terminal = d.noreturn && d.nounwind && invoking != Some(i);
                if !terminal && f.list(args).iter().enumerate().any(|(k, &a)| local(a) && !nocapture(callee, k)) {
                    return false;
                }
                continue;
            }
            _ => return false,
        }
        let v = f.first_result(i);
        if outside[v.index()] {
            return false;
        }
        derived.push(v);
    }
    true
}

// ------------------------------------------------------------------ constants

#[inline]
pub fn mask(ty: Type, bits: u128) -> u128 {
    let w = ty.bits();
    if w >= 128 { bits } else { bits & ((1u128 << w) - 1) }
}

#[inline]
pub fn sign_extend(ty: Type, bits: u128) -> i128 {
    let s = 128 - ty.bits();
    ((bits << s) as i128) >> s
}

/// Canonical bits of an `iconst` / `fconst` instruction.
pub fn inst_const_bits(d: &InstData) -> Option<(Type, u128)> {
    match *d {
        InstData::Iconst { ty, imm } => Some((ty, mask(ty, imm as i128 as u128))),
        InstData::Fconst { ty, bits } => {
            Some((ty, if ty == Type::F32 { bits as u32 as u128 } else { bits as u128 }))
        }
        _ => None,
    }
}

/// True if `v` is provably nonzero (`nonnull` markers, stack/symbol
/// addresses with strong references, nonzero constants, and selects/extensions of those).
pub fn known_nonzero(f: &Function, decls: &ModuleDecls, v: Value) -> bool {
    fn is_nonzero_rec(f: &Function, decls: &ModuleDecls, v: Value, d: u32) -> bool {
        match f.value_inst_data(f.resolve(v)) {
            Some(&InstData::Iconst { ty, imm }) => mask(ty, imm as i128 as u128) != 0,
            Some(InstData::Unary { op: UnaryOp::NonNull, .. })
            | Some(InstData::StackAddr { .. })
            | Some(InstData::TlsAddr { .. }) => true,
            Some(&InstData::SymbolAddr { sym, .. }) => {
                let linkage = match sym {
                    Symbol::Func(id) => decls.func(id).linkage,
                    Symbol::Data(id) => decls.data(id).linkage,
                };
                linkage != Linkage::WeakImport
            }
            Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. }) if d < 4 => is_nonzero_rec(f, decls, arg, d + 1),
            Some(&InstData::Select { args: [a, b], .. }) if d < 4 => is_nonzero_rec(f, decls, a, d + 1) && is_nonzero_rec(f, decls, b, d + 1),
            // x + k with k != 0 that cannot wrap (niche-encoded enum
            // discriminants: `uext(tag - base) + 1`).
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) => {
                let ty = f.value_type(v);
                let full = mask(ty, u128::MAX);
                let no_wrap = |x: Value, k: Value| {
                    iconst_of(f, k).is_some_and(|(_, k)| k != 0 && crate::instcombine::umax_of(f, x, 0).checked_add(k).is_some_and(|s| s <= full))
                };
                no_wrap(a, b) || no_wrap(b, a)
            }
            Some(&InstData::Binary { op: BinaryOp::Bor, args: [a, b] }) if d < 4 => is_nonzero_rec(f, decls, a, d + 1) || is_nonzero_rec(f, decls, b, d + 1),
            _ => false,
        }
    }
    is_nonzero_rec(f, decls, v, 0)
}

/// If `v` is an integer constant, its type and (masked) bits.
#[inline(always)]
pub fn iconst_of(f: &Function, v: Value) -> Option<(Type, u128)> {
    match f.value_inst_data(v)? {
        &InstData::Iconst { ty, imm } => Some((ty, mask(ty, imm as i128 as u128))),
        _ => None,
    }
}

/// An integer constant of at most 64 bits as a signed value of its type:
/// an `i32` pointer offset of `0xffff_fffc` is -4.
#[inline]
pub fn iconst_signed(f: &Function, v: Value) -> Option<i64> {
    match *f.value_inst_data(v)? {
        InstData::Iconst { ty, imm } if ty.is_int() && ty.bits() <= 64 => {
            let sh = 64 - ty.bits();
            Some((imm << sh) >> sh)
        }
        _ => None,
    }
}

/// Integer or float constant bits.
#[inline]
pub fn const_of(f: &Function, v: Value) -> Option<(Type, u128)> {
    inst_const_bits(f.value_inst_data(v)?)
}

/// The `InstData` materializing a constant, or `None` if an i128 value does
/// not fit the sign-extended 64-bit immediate.
pub fn const_data(ty: Type, bits: u128) -> Option<InstData> {
    match ty {
        Type::F16 => Some(InstData::Fconst { ty, bits: bits as u16 as u64 }),
        Type::F32 => Some(InstData::Fconst { ty, bits: bits as u32 as u64 }),
        Type::F64 => Some(InstData::Fconst { ty, bits: bits as u64 }),
        Type::I128 => {
            let imm = bits as u64 as i64;
            (imm as i128 as u128 == bits).then_some(InstData::Iconst { ty, imm })
        }
        Type::I64 => Some(InstData::Iconst { ty, imm: bits as u64 as i64 }),
        // No v128 constants in the IR.
        Type::V128 => None,
        _ => Some(InstData::Iconst { ty, imm: mask(ty, bits) as i64 }),
    }
}

/// Bits of a `vconst` (lane 0 in the low bits).
#[inline]
pub fn vconst_of(f: &Function, v: Value) -> Option<u128> {
    match f.value_inst_data(v)? {
        InstData::Vconst { bits } => Some(bits[0] as u128 | (bits[1] as u128) << 64),
        _ => None,
    }
}

/// `InstData` of a 128-bit vector constant.
#[inline]
pub fn vconst_data(bits: u128) -> InstData {
    InstData::Vconst { bits: [bits as u64, (bits >> 64) as u64] }
}

/// Creates (but does not place) a `vconst`.
pub fn make_vconst(f: &mut Function, bits: u128) -> (Inst, Value) {
    make_single_result_inst(f, vconst_data(bits), Type::V128)
}

/// Creates (but does not place) a constant instruction.
pub fn make_const(f: &mut Function, ty: Type, bits: u128) -> Option<(Inst, Value)> {
    let d = const_data(ty, bits)?;
    let i = f.make_inst(d, &[ty]);
    Some((i, f.first_result(i)))
}

/// Creates (but does not place) a one-result instruction.
pub fn make_single_result_inst(f: &mut Function, d: InstData, ty: Type) -> (Inst, Value) {
    let i = f.make_inst(d, &[ty]);
    (i, f.first_result(i))
}

// ---------------------------------------------------------------------- edges

/// The `idx`-th successor edge of terminator `term`.
#[inline]
pub fn edge(f: &Function, term: Inst, idx: usize) -> BlockCall {
    match f.insts[term.index()] {
        InstData::Jump { dest } => dest,
        InstData::Brif { then_dest, else_dest, .. } => {
            if idx == 0 {
                then_dest
            } else {
                else_dest
            }
        }
        InstData::Switch { table, .. } => {
            let t = &f.switches[table.index()];
            if idx < t.cases.len() { t.cases[idx].1 } else { t.default }
        }
        InstData::Invoke { normal, unwind, .. } => {
            if idx == 0 {
                normal
            } else {
                unwind
            }
        }
        _ => unreachable!("not a branch"),
    }
}

#[inline]
pub fn edge_mut(f: &mut Function, term: Inst, idx: usize) -> &mut BlockCall {
    if let InstData::Switch { table, .. } = f.insts[term.index()] {
        let t = &mut f.switches[table.index()];
        let n = t.cases.len();
        return if idx < n { &mut t.cases[idx].1 } else { &mut t.default };
    }
    match &mut f.insts[term.index()] {
        InstData::Jump { dest } => dest,
        InstData::Brif { then_dest, else_dest, .. } => {
            if idx == 0 {
                then_dest
            } else {
                else_dest
            }
        }
        InstData::Invoke { normal, unwind, .. } => {
            if idx == 0 {
                normal
            } else {
                unwind
            }
        }
        _ => unreachable!("not a branch"),
    }
}

#[inline]
pub fn num_edges(f: &Function, term: Inst) -> usize {
    match f.insts[term.index()] {
        InstData::Jump { .. } => 1,
        InstData::Brif { .. } | InstData::Invoke { .. } => 2,
        InstData::Switch { table, .. } => f.switches[table.index()].cases.len() + 1,
        _ => 0,
    }
}

/// Incoming edges of every block, `(terminator, edge index)`, stored flat:
/// `edges[b.index()]` is the list of block `b`.
#[derive(Default)]
pub struct IncomingEdges {
    start: SmallVec<[u32; 10]>,
    data: SmallVec<[(Inst, u32); 8]>,
}

impl IncomingEdges {
    pub(crate) fn capacity(&self) -> usize {
        self.start.capacity().max(self.data.capacity())
    }
}

impl std::ops::Index<usize> for IncomingEdges {
    type Output = [(Inst, u32)];
    #[inline]
    fn index(&self, i: usize) -> &[(Inst, u32)] {
        &self.data[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

/// Incoming edges of every block: `(terminator, edge index)`, in layout
/// order of the source blocks.
pub fn incoming_edges(f: &Function) -> IncomingEdges {
    let mut edges = IncomingEdges::default();
    incoming_edges_into(f, &mut edges);
    edges
}

/// Fills `edges` with the incoming edges of every block, reusing its buffers.
pub fn incoming_edges_into(f: &Function, edges: &mut IncomingEdges) {
    let n = f.blocks.len();
    // Counts at `b + 2`: after the prefix sum `start[b + 1]` is the fill
    // cursor of `b`, and ends up as the start of `b + 1`.
    edges.start.clear();
    edges.start.resize(n + 2, 0);
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| edges.start[bc.block.index() + 2] += 1);
        }
    }
    for i in 1..n + 2 {
        edges.start[i] += edges.start[i - 1];
    }
    edges.data.clear();
    edges.data.resize(edges.start[n + 1] as usize, (Inst::INVALID, 0u32));
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            let mut i = 0u32;
            f.for_each_dest(t, |bc| {
                let at = &mut edges.start[bc.block.index() + 1];
                edges.data[*at as usize] = (t, i);
                *at += 1;
                i += 1;
            });
        }
    }
    edges.start.pop();
}

/// Like [`incoming_edges_into`], but only records edges carrying arguments
/// (i.e. targeting blocks with parameters), skipping the 90%+ parameterless edges.
pub fn incoming_edges_with_args_into(f: &Function, edges: &mut IncomingEdges) {
    let n = f.blocks.len();
    edges.start.clear();
    edges.start.resize(n + 2, 0);
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        match *f.inst(t) {
            InstData::Jump { dest } => {
                if !dest.args.is_empty() {
                    edges.start[dest.block.index() + 2] += 1;
                }
            }
            InstData::Brif { then_dest, else_dest, .. } => {
                if !then_dest.args.is_empty() {
                    edges.start[then_dest.block.index() + 2] += 1;
                }
                if !else_dest.args.is_empty() {
                    edges.start[else_dest.block.index() + 2] += 1;
                }
            }
            InstData::Invoke { normal, unwind, .. } => {
                if !normal.args.is_empty() {
                    edges.start[normal.block.index() + 2] += 1;
                }
                if !unwind.args.is_empty() {
                    edges.start[unwind.block.index() + 2] += 1;
                }
            }
            InstData::Switch { table, .. } => {
                let sw = &f.switches[table.index()];
                for (_, bc) in &sw.cases {
                    if !bc.args.is_empty() {
                        edges.start[bc.block.index() + 2] += 1;
                    }
                }
                if !sw.default.args.is_empty() {
                    edges.start[sw.default.block.index() + 2] += 1;
                }
            }
            _ => {}
        }
    }
    for i in 1..n + 2 {
        edges.start[i] += edges.start[i - 1];
    }
    edges.data.clear();
    let total = edges.start[n + 1] as usize;
    if total == 0 {
        edges.start.pop();
        return;
    }
    edges.data.resize(total, (Inst::INVALID, 0u32));
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        match *f.inst(t) {
            InstData::Jump { dest } => {
                if !dest.args.is_empty() {
                    let at = &mut edges.start[dest.block.index() + 1];
                    edges.data[*at as usize] = (t, 0);
                    *at += 1;
                }
            }
            InstData::Brif { then_dest, else_dest, .. } => {
                if !then_dest.args.is_empty() {
                    let at = &mut edges.start[then_dest.block.index() + 1];
                    edges.data[*at as usize] = (t, 0);
                    *at += 1;
                }
                if !else_dest.args.is_empty() {
                    let at = &mut edges.start[else_dest.block.index() + 1];
                    edges.data[*at as usize] = (t, 1);
                    *at += 1;
                }
            }
            InstData::Invoke { normal, unwind, .. } => {
                if !normal.args.is_empty() {
                    let at = &mut edges.start[normal.block.index() + 1];
                    edges.data[*at as usize] = (t, 0);
                    *at += 1;
                }
                if !unwind.args.is_empty() {
                    let at = &mut edges.start[unwind.block.index() + 1];
                    edges.data[*at as usize] = (t, 1);
                    *at += 1;
                }
            }
            InstData::Switch { table, .. } => {
                let sw = &f.switches[table.index()];
                for (i, (_, bc)) in sw.cases.iter().enumerate() {
                    if !bc.args.is_empty() {
                        let at = &mut edges.start[bc.block.index() + 1];
                        edges.data[*at as usize] = (t, i as u32);
                        *at += 1;
                    }
                }
                if !sw.default.args.is_empty() {
                    let at = &mut edges.start[sw.default.block.index() + 1];
                    edges.data[*at as usize] = (t, sw.cases.len() as u32);
                    *at += 1;
                }
            }
            _ => {}
        }
    }
    edges.start.pop();
}

/// Removes the block params of `b` where `keep[i]` is false and drops the
/// corresponding arguments on all incoming edges.
pub fn remove_block_params(f: &mut Function, b: Block, keep: &[bool], incoming: &[(Inst, u32)]) {
    if keep.iter().all(|&k| k) {
        return;
    }
    f.retain_block_params(b, keep);
    let mut buf: SmallVec<[Value; 8]> = SmallVec::new();
    for &(t, e) in incoming {
        let bc = edge(f, t, e as usize);
        debug_assert_eq!(bc.block, b);
        buf.clear();
        buf.extend(f.list(bc.args).iter().zip(keep).filter(|&(_, &k)| k).map(|(&v, _)| v));
        let l = f.make_list(&buf);
        edge_mut(f, t, e as usize).args = l;
    }
}

/// Appends `vals` to the args of edge `(term, idx)`.
pub fn append_edge_args(f: &mut Function, term: Inst, idx: usize, vals: &[Value]) {
    if vals.is_empty() {
        return;
    }
    let bc = edge(f, term, idx);
    let mut buf: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
    buf.extend_from_slice(vals);
    let l = f.make_list(&buf);
    edge_mut(f, term, idx).args = l;
}

// ----------------------------------------------------------------- analyses

/// Block containing each placed instruction (`INVALID` for unplaced ones).
pub fn inst_blocks(f: &Function) -> Vec<Block> {
    let mut m = vec![Block::INVALID; f.insts.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            m[i.index()] = b;
        }
    }
    m
}

/// Number of uses of every (resolved) value among placed instructions.
pub fn use_counts(f: &Function) -> Vec<u32> {
    let mut c = Vec::new();
    use_counts_into(f, &mut c);
    c
}

/// Fills `c` with the number of uses of every (resolved) value among placed instructions.
pub fn use_counts_into(f: &Function, c: &mut Vec<u32>) {
    c.clear();
    if f.values.is_empty() {
        return;
    }
    c.resize(f.values.len(), 0);
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::VariadicStart => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => {
                    c[f.resolve(arg).index()] += 1;
                }
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    c[f.resolve(a).index()] += 1;
                    c[f.resolve(b2).index()] += 1;
                }
                InstData::Select { cond, args: [a, b2] } => {
                    c[f.resolve(cond).index()] += 1;
                    c[f.resolve(a).index()] += 1;
                    c[f.resolve(b2).index()] += 1;
                }
                InstData::Jump { dest } => {
                    for &v in f.list(dest.args) {
                        c[f.resolve(v).index()] += 1;
                    }
                }
                InstData::Brif { cond, then_dest, else_dest } => {
                    c[f.resolve(cond).index()] += 1;
                    for &v in f.list(then_dest.args) {
                        c[f.resolve(v).index()] += 1;
                    }
                    for &v in f.list(else_dest.args) {
                        c[f.resolve(v).index()] += 1;
                    }
                }
                InstData::Call { args, .. } | InstData::Return { args } => {
                    for &v in f.list(args) {
                        c[f.resolve(v).index()] += 1;
                    }
                }
                _ => {
                    f.for_each_arg(i, |v| c[f.resolve(v).index()] += 1);
                }
            }
        }
    }
}

#[derive(Default)]
struct UnreachScratch {
    seen: Vec<u64>,
    stack: Vec<Block>,
}

thread_local! {
    static UNREACH_SCRATCH: RefCell<UnreachScratch> = const { RefCell::new(UnreachScratch { seen: Vec::new(), stack: Vec::new() }) };
}

/// Removes blocks not reachable from the entry. Returns true if any was removed.
pub fn remove_unreachable_blocks(f: &mut Function) -> bool {
    if f.layout.len() <= 1 {
        return false;
    }
    let entry = f.layout[0];
    let nb = f.blocks.len();
    let words = nb.div_ceil(64);
    let remove = |f: &mut Function, sc: &mut UnreachScratch| {
        sc.seen.clear();
        sc.seen.resize(words, 0);
        sc.stack.clear();
        let UnreachScratch { seen, stack } = sc;
        let e = entry.index();
        seen[e >> 6] |= 1u64 << (e & 63);
        stack.push(entry);
        let mut seen_count = 1usize;
        macro_rules! visit {
            ($blk:expr) => {{
                let idx = $blk.index();
                let w = &mut seen[idx >> 6];
                let bit = 1u64 << (idx & 63);
                if *w & bit == 0 {
                    *w |= bit;
                    seen_count += 1;
                    stack.push($blk);
                }
            }};
        }
        while let Some(b) = stack.pop() {
            if let Some(t) = f.terminator(b) {
                match *f.inst(t) {
                    InstData::Jump { dest } => visit!(dest.block),
                    InstData::Brif { then_dest, else_dest, .. } => {
                        visit!(then_dest.block);
                        visit!(else_dest.block);
                    }
                    InstData::Invoke { normal, unwind, .. } => {
                        visit!(normal.block);
                        visit!(unwind.block);
                    }
                    InstData::Switch { table, .. } => {
                        let sw = &f.switches[table.index()];
                        for &(_, bc) in &sw.cases {
                            visit!(bc.block);
                        }
                        visit!(sw.default.block);
                    }
                    _ => {}
                }
            }
        }
        let before = f.layout.len();
        if before == nb && seen_count == before {
            return false;
        }
        f.layout.retain(|b| {
            let idx = b.index();
            seen[idx >> 6] & (1u64 << (idx & 63)) != 0
        });
        let changed = f.layout.len() != before;
        if changed {
            pipe_fast_mark_cfg_dirty();
        }
        changed
    };
    UNREACH_SCRATCH.try_with(|s| {
        let mut sc = s.borrow_mut();
        let changed = remove(f, &mut sc);
        if sc.seen.capacity() > 1024 || sc.stack.capacity() > 1 << 16 {
            *sc = UnreachScratch::default();
        }
        changed
    }).unwrap_or_else(|_| remove(f, &mut UnreachScratch::default()))
}

/// The analyses of one control-flow graph, shared by the passes that run on
/// it ([`analyses`], [`analyses_dom`], [`analyses_loops`]).
pub struct Analyses {
    /// What the analyses depend on besides the edges.
    nblocks: usize,
    entry: Option<Block>,
    pub cfg: Cfg,
    /// Reverse post-order, when asked for without the dominator tree
    /// (which holds the same order).
    rpo: OnceCell<Vec<Block>>,
    dt: OnceCell<DomTree>,
    li: OnceCell<LoopInfo>,
    /// The dominator tree of the graph these analyses replaced in the
    /// cache, for its vectors.
    old_dt: std::cell::Cell<Option<DomTree>>,
}

impl Analyses {
    /// The dominator tree (of [`analyses_dom`] and [`analyses_loops`]).
    #[inline]
    pub fn dom_tree(&self) -> &DomTree {
        self.dt.get().expect("analyses fetched without the dominator tree")
    }
    /// The reachable blocks in reverse post-order (of [`analyses_rpo`], or
    /// with the dominator tree).
    #[inline]
    pub fn rpo(&self) -> &[Block] {
        match self.dt.get() {
            Some(dt) => &dt.rpo,
            None => self.rpo.get().expect("analyses fetched without the block order"),
        }
    }
    /// `WHIZZLER_VERIFY_EACH_PASS`: what the cache hands out for `f` is what
    /// a fresh computation returns.
    fn verify(&self, f: &Function) {
        let cfg = Cfg::compute(f);
        for b in (0..f.blocks.len()).map(Block::new) {
            assert!(
                self.cfg.succs(b) == cfg.succs(b) && self.cfg.preds(b) == cfg.preds(b),
                "whizzler-opt: stale cached CFG at {b} of {}",
                f.name
            );
        }
        if let Some(rpo) = self.rpo.get() {
            assert!(*rpo == reverse_postorder(f, &cfg), "whizzler-opt: stale cached block order of {}", f.name);
        }
        if let Some(dt) = self.dt.get() {
            let fresh = DomTree::compute(f, &cfg);
            assert!(*dt == fresh, "whizzler-opt: stale cached dominator tree of {}", f.name);
            if let Some(li) = self.li.get() {
                assert!(*li == LoopInfo::compute(f, &cfg, &fresh), "whizzler-opt: stale cached loops of {}", f.name);
            }
        }
    }
    /// The loops (of [`analyses_loops`]).
    #[inline]
    pub fn loop_info(&self) -> &LoopInfo {
        self.li.get().expect("analyses fetched without the loops")
    }
}

thread_local! {
    /// The analyses of the last control-flow graph asked about on this
    /// thread. Most passes rewrite instructions and leave the blocks and
    /// edges alone, so the next pass asks about the same graph.
    static ANALYSES: RefCell<Option<Rc<Analyses>>> = const { RefCell::new(None) };
    /// Pipeline-scoped fast-path state for the function currently being
    /// optimized on this thread:
    /// - `func_ptr`: address of `f` (`0` outside a pipeline)
    /// - `cfg_cached`: `true` once `ANALYSES` was computed/verified for `f`
    /// - `cfg_fast`: `true` when `ANALYSES` is known current for `f` without
    ///   re-walking terminators (`Cfg::is_current`)
    /// - `cfg_preserving`: `true` while a pass that cannot mutate the CFG runs
    /// - `operands_resolved`: `true` when placed operands are guaranteed alias-free
    static PIPE_FAST: std::cell::Cell<(usize, bool, bool, bool, bool)> = const { std::cell::Cell::new((0, false, false, false, false)) };
}

pub(crate) struct PipeFastGuard((usize, bool, bool, bool, bool));

impl Drop for PipeFastGuard {
    fn drop(&mut self) {
        let _ = PIPE_FAST.try_with(|c| c.set(self.0));
    }
}

#[inline]
pub(crate) fn pipe_fast_enter(f: &Function, operands_resolved: bool) -> PipeFastGuard {
    let prev = PIPE_FAST
        .try_with(|c| c.replace((f as *const Function as usize, false, false, false, operands_resolved)))
        .unwrap_or((0, false, false, false, false));
    PipeFastGuard(prev)
}

#[inline]
pub(crate) fn pipe_fast_before_pass(cfg_preserving: bool, cfg_read_first: bool) {
    let _ = PIPE_FAST.try_with(|c| {
        let (ptr, cached, fast, _, res) = c.get();
        let next_fast = fast && (cfg_preserving || cfg_read_first);
        c.set((ptr, cached, next_fast, cfg_preserving, res));
    });
}

#[inline]
pub(crate) fn pipe_fast_after_pass(f: &Function, changed: bool, cfg_preserving: bool, is_compact: bool) {
    let _ = PIPE_FAST.try_with(|c| {
        let (ptr, cached, fast, _, res) = c.get();
        if ptr == f as *const Function as usize {
            let (next_cached, next_fast) = if is_compact {
                (false, false)
            } else if !changed {
                (cached, cached)
            } else if cfg_preserving {
                (cached, fast)
            } else {
                (false, false)
            };
            let next_res = res || is_compact;
            c.set((ptr, next_cached, next_fast, false, next_res));
        }
    });
}

#[inline]
pub(crate) fn pipe_fast_mark_cfg_dirty() {
    let _ = PIPE_FAST.try_with(|c| {
        let (ptr, _, _, pres, res) = c.get();
        c.set((ptr, false, false, pres, res));
    });
}

#[inline]
pub(crate) fn pipe_operands_resolved(f: &Function) -> bool {
    PIPE_FAST
        .try_with(|c| {
            let (ptr, _, _, _, res) = c.get();
            res && ptr == f as *const Function as usize
        })
        .unwrap_or(false)
}

/// The CFG of `f`, from the cache if the blocks, the entry and the edges of
/// `f` are still those it was computed for. The check is one walk over the
/// terminators ([`Cfg::is_current`]), so a pass need not say what it
/// changed, and the result is always what a fresh computation returns: the
/// `Cfg`, `DomTree` and `LoopInfo` are functions of exactly those inputs.
pub fn analyses(f: &Function) -> Rc<Analyses> {
    let fptr = f as *const Function as usize;
    let fast_hit = PIPE_FAST
        .try_with(|c| {
            let (ptr, cached, fast, pres, res) = c.get();
            if ptr == fptr && fast {
                if !pres {
                    // A non-CFG-preserving pass may mutate the CFG before asking again.
                    c.set((ptr, cached, false, false, res));
                }
                true
            } else {
                false
            }
        })
        .unwrap_or(false);
    ANALYSES.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(a) = &*c
            && a.nblocks == f.blocks.len()
            && a.entry == f.entry_block()
            && (fast_hit || a.cfg.is_current(f))
        {
            if crate::options().verify_each {
                a.verify(f);
            }
            if !fast_hit {
                let _ = PIPE_FAST.try_with(|p| {
                    let (ptr, _, _, pres, res) = p.get();
                    if ptr == fptr {
                        p.set((ptr, true, pres, pres, res));
                    }
                });
            }
            return a.clone();
        }
        // The analyses of the graph as it was are computed again in their
        // own vectors, if no pass still holds them.
        let (old_cfg, old_dt) = match c.take().map(Rc::try_unwrap) {
            Some(Ok(old)) => (old.cfg, old.dt.into_inner().or(old.old_dt.into_inner())),
            _ => (Cfg::default(), None),
        };
        let a = Rc::new(Analyses {
            nblocks: f.blocks.len(),
            entry: f.entry_block(),
            cfg: Cfg::compute_in(f, old_cfg),
            rpo: OnceCell::new(),
            dt: OnceCell::new(),
            li: OnceCell::new(),
            old_dt: std::cell::Cell::new(old_dt),
        });
        *c = Some(a.clone());
        let _ = PIPE_FAST.try_with(|p| {
            let (ptr, _, _, pres, res) = p.get();
            if ptr == fptr {
                p.set((ptr, true, pres, pres, res));
            }
        });
        a
    })
}

/// [`analyses`] with the reverse post-order of the reachable blocks
/// (`whizzler_ir::analysis::reverse_postorder`).
pub fn analyses_rpo(f: &Function) -> Rc<Analyses> {
    let a = analyses(f);
    if a.dt.get().is_none() {
        a.rpo.get_or_init(|| reverse_postorder(f, &a.cfg));
    }
    a
}

/// [`analyses`] with the dominator tree.
pub fn analyses_dom(f: &Function) -> Rc<Analyses> {
    let a = analyses(f);
    a.dt.get_or_init(|| DomTree::compute_in(f, &a.cfg, a.old_dt.take().unwrap_or_default()));
    a
}

/// [`analyses`] with the dominator tree and the loops.
pub fn analyses_loops(f: &Function) -> Rc<Analyses> {
    let a = analyses_dom(f);
    a.li.get_or_init(|| LoopInfo::compute(f, &a.cfg, a.dom_tree()));
    a
}

#[inline(always)]
fn resolve_value_in_place(values: &[ValueData], v: &mut Value) {
    if let ValueDef::Alias(mut t) = values[v.index()].def {
        while let ValueDef::Alias(next) = values[t.index()].def {
            t = next;
        }
        *v = t;
    }
}

#[inline(always)]
fn resolve_value_in_place_bloom(values: &[ValueData], v: &mut Value, bloom: u64) {
    if (bloom >> (v.0 & 63)) & 1 != 0
        && let ValueDef::Alias(mut t) = values[v.index()].def
    {
        while let ValueDef::Alias(next) = values[t.index()].def {
            t = next;
        }
        *v = t;
    }
}

#[inline]
fn resolve_value_list(values: &[ValueData], pool: &mut [Value], l: ValueList) {
    for v in &mut pool[l.start as usize..(l.start + l.len) as usize] {
        resolve_value_in_place(values, v);
    }
}

#[inline]
fn resolve_value_list_bloom(values: &[ValueData], pool: &mut [Value], l: ValueList, bloom: u64) {
    for v in &mut pool[l.start as usize..(l.start + l.len) as usize] {
        resolve_value_in_place_bloom(values, v, bloom);
    }
}

/// Resolves the operands of `inst` in place (no allocation).
pub fn resolve_args(f: &mut Function, inst: Inst) {
    let Function { insts, values, pool, switches, .. } = f;
    let r = |v: &mut Value| resolve_value_in_place(values, v);
    match &mut insts[inst.index()] {
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::VariadicStart
        | InstData::StackAddr { .. }
        | InstData::SymbolAddr { .. }
        | InstData::TlsAddr { .. }
        | InstData::Fence { .. }
        | InstData::LifetimeStart { .. }
        | InstData::LifetimeEnd { .. }
        | InstData::Vconst { .. }
        | InstData::LandingPad
        | InstData::Trap { .. } => {}
        InstData::Unary { arg, .. }
        | InstData::Splat { arg, .. }
        | InstData::ExtractLane { arg, .. }
        | InstData::VUnary { arg, .. }
        | InstData::VReduce { arg, .. }
        | InstData::VBitmask { arg, .. } => r(arg),
        InstData::VSelect { args } => {
            for a in args.iter_mut() {
                r(a);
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
            let [a, b] = args;
            r(a);
            r(b);
        }
        InstData::Select { cond, args } => {
            r(cond);
            let [a, b] = args;
            r(a);
            r(b);
        }
        InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => r(addr),
        InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
            r(value);
            r(addr);
        }
        InstData::AtomicRmw { addr, value, .. } => {
            r(addr);
            r(value);
        }
        InstData::AtomicCas { addr, expected, replacement, .. } => {
            r(addr);
            r(expected);
            r(replacement);
        }
        InstData::MemOp { args, .. } => {
            for a in args.iter_mut() {
                r(a);
            }
        }
        InstData::Call { args, .. } => resolve_value_list(values, pool, *args),
        InstData::CallIndirect { callee, args, .. } => {
            r(callee);
            resolve_value_list(values, pool, *args);
        }
        InstData::Jump { dest } => resolve_value_list(values, pool, dest.args),
        InstData::Brif { cond, then_dest, else_dest } => {
            r(cond);
            resolve_value_list(values, pool, then_dest.args);
            resolve_value_list(values, pool, else_dest.args);
        }
        InstData::Switch { arg, table } => {
            r(arg);
            let t = &switches[table.index()];
            for (_, bc) in &t.cases {
                resolve_value_list(values, pool, bc.args);
            }
            resolve_value_list(values, pool, t.default.args);
        }
        InstData::Return { args } => resolve_value_list(values, pool, *args),
        InstData::Invoke { normal, unwind, .. } => {
            resolve_value_list(values, pool, normal.args);
            resolve_value_list(values, pool, unwind.args);
        }
    }
}

/// Resolves the operands of `inst` in place, skipping `f.values` lookups
/// for values whose low 6-bit hash is absent from `bloom`.
#[inline]
pub fn resolve_args_bloom(f: &mut Function, inst: Inst, bloom: u64) {
    if bloom == 0 {
        return;
    }
    let Function { insts, values, pool, switches, .. } = f;
    let r = |v: &mut Value| resolve_value_in_place_bloom(values, v, bloom);
    match &mut insts[inst.index()] {
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::VariadicStart
        | InstData::StackAddr { .. }
        | InstData::SymbolAddr { .. }
        | InstData::TlsAddr { .. }
        | InstData::Fence { .. }
        | InstData::LifetimeStart { .. }
        | InstData::LifetimeEnd { .. }
        | InstData::Vconst { .. }
        | InstData::LandingPad
        | InstData::Trap { .. } => {}
        InstData::Unary { arg, .. }
        | InstData::Splat { arg, .. }
        | InstData::ExtractLane { arg, .. }
        | InstData::VUnary { arg, .. }
        | InstData::VReduce { arg, .. }
        | InstData::VBitmask { arg, .. } => r(arg),
        InstData::VSelect { args } => {
            for a in args.iter_mut() {
                r(a);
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
            let [a, b] = args;
            r(a);
            r(b);
        }
        InstData::Select { cond, args } => {
            r(cond);
            let [a, b] = args;
            r(a);
            r(b);
        }
        InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => r(addr),
        InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
            r(value);
            r(addr);
        }
        InstData::AtomicRmw { addr, value, .. } => {
            r(addr);
            r(value);
        }
        InstData::AtomicCas { addr, expected, replacement, .. } => {
            r(addr);
            r(expected);
            r(replacement);
        }
        InstData::MemOp { args, .. } => {
            for a in args.iter_mut() {
                r(a);
            }
        }
        InstData::Call { args, .. } => resolve_value_list_bloom(values, pool, *args, bloom),
        InstData::CallIndirect { callee, args, .. } => {
            r(callee);
            resolve_value_list_bloom(values, pool, *args, bloom);
        }
        InstData::Jump { dest } => resolve_value_list_bloom(values, pool, dest.args, bloom),
        InstData::Brif { cond, then_dest, else_dest } => {
            r(cond);
            resolve_value_list_bloom(values, pool, then_dest.args, bloom);
            resolve_value_list_bloom(values, pool, else_dest.args, bloom);
        }
        InstData::Switch { arg, table } => {
            r(arg);
            let t = &switches[table.index()];
            for (_, bc) in &t.cases {
                resolve_value_list_bloom(values, pool, bc.args, bloom);
            }
            resolve_value_list_bloom(values, pool, t.default.args, bloom);
        }
        InstData::Return { args } => resolve_value_list_bloom(values, pool, *args, bloom),
        InstData::Invoke { normal, unwind, .. } => {
            resolve_value_list_bloom(values, pool, normal.args, bloom);
            resolve_value_list_bloom(values, pool, unwind.args, bloom);
        }
    }
}

/// The invariant every pass maintains: no placed instruction has an
/// aliased operand (passes rely on it to skip resolution). Returns the first
/// offending instruction.
pub fn find_aliased_operand(f: &Function) -> Option<(Block, Inst, Value)> {
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let mut bad = None;
            f.for_each_arg(i, |v| {
                if bad.is_none() && matches!(f.values[v.index()].def, ValueDef::Alias(_)) {
                    bad = Some(v);
                }
            });
            if let Some(v) = bad {
                return Some((b, i, v));
            }
        }
    }
    None
}

/// Resolves every operand of every placed instruction whose low 6-bit hash is
/// present in `bloom` (skipping `f.values` lookups for all other operands).
pub fn resolve_aliases_bloom(f: &mut Function, bloom: u64) {
    if bloom == 0 {
        return;
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            resolve_args_bloom(f, i, bloom);
        }
    }
}

/// Resolves every operand of every placed instruction (cheaper than
/// `Function::resolve_all_aliases`: ignores dead instructions and lists).
pub fn resolve_aliases(f: &mut Function) {
    // The definitions are contiguous, unlike the placed instructions. Bound
    // the probe so sparse bodies with many dead values don't pay for it.
    if f.values.len() <= 64 && !f.values.iter().any(|v| matches!(v.def, ValueDef::Alias(_))) {
        return;
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            resolve_args(f, i);
        }
    }
}

/// Removes the lifetime markers whose slot `drop` selects; returns whether any went.
pub fn drop_lifetime_markers(f: &mut Function, mut drop: impl FnMut(StackSlot) -> bool) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Function { blocks, insts, .. } = &mut *f;
        let list = &mut blocks[b.index()].insts;
        let before = list.len();
        list.retain(|&i| insts[i.index()].lifetime_slot().is_none_or(|s| !drop(s)));
        changed |= list.len() != before;
    }
    changed
}

/// Takes the markers out of code about to run unconditionally: ends go, slots with a start lose all markers.
pub fn unmark_speculated(f: &mut Function, moved: &mut Vec<Inst>) -> bool {
    let mut forget: SmallVec<[StackSlot; 4]> = SmallVec::new();
    let before = moved.len();
    moved.retain(|&i| match *f.inst(i) {
        InstData::LifetimeStart { slot } => {
            forget.push(slot);
            false
        }
        InstData::LifetimeEnd { .. } => false,
        _ => true,
    });
    if !forget.is_empty() {
        drop_lifetime_markers(f, |s| forget.contains(&s));
    }
    moved.len() != before
}

/// Takes the markers out of blocks a pass rewrites: ends go, slots with a start there lose all markers.
pub fn unmark_blocks(f: &mut Function, blocks: &[Block]) -> bool {
    let mut forget: SmallVec<[StackSlot; 4]> = SmallVec::new();
    let mut changed = false;
    for &b in blocks {
        let Function { blocks: bd, insts, .. } = &mut *f;
        bd[b.index()].insts.retain(|&i| match insts[i.index()] {
            InstData::LifetimeStart { slot } => {
                forget.push(slot);
                changed = true;
                false
            }
            InstData::LifetimeEnd { .. } => {
                changed = true;
                false
            }
            _ => true,
        });
    }
    if !forget.is_empty() {
        drop_lifetime_markers(f, |s| forget.contains(&s));
    }
    changed
}

/// Removes every lifetime marker (after stack coloring, which is their only reader).
pub fn strip_lifetime_markers(f: &mut Function) -> bool {
    drop_lifetime_markers(f, |_| true)
}

/// Removes the markers of slots that no `stack_addr` names any more.
pub fn drop_dead_lifetime_markers(f: &mut Function) -> bool {
    let mut has_marker = false;
    let mut addressed = vec![false; f.slots.len()];
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::StackAddr { slot, .. } => addressed[slot.index()] = true,
            InstData::LifetimeStart { .. } | InstData::LifetimeEnd { .. } => has_marker = true,
            _ => {}
        }
    }
    has_marker && drop_lifetime_markers(f, |s| !addressed[s.index()])
}

/// Conservative loop test: false only if every edge goes forward in layout
/// order (then the layout is a topological order and there is no cycle).
pub fn may_have_loops(f: &Function) -> bool {
    let mut seen = BitSet::new(f.blocks.len());
    for &b in &f.layout {
        // Include b itself so self edges count. The layout lists each
        // placed block once, so the set represents positions through b.
        seen.insert(b.index());
        if let Some(t) = f.terminator(b) {
            let mut back = false;
            f.for_each_dest(t, |bc| back |= seen.contains(bc.block.index()));
            if back {
                return true;
            }
        }
    }
    false
}

/// Flags loads through [`Function::ro_args`] (in bounds) `readonly notrap
/// scoped`, including loads that inlining brought in. Returns true if any
/// flag changed.
pub fn mark_readonly_arg_loads(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    if f.ro_args.is_empty() {
        return false;
    }
    let params = f.block_params(entry);
    let ro: SmallVec<[(Value, i64); 4]> =
        f.ro_args.iter().filter_map(|&(i, n)| params.get(i as usize).map(|&p| (p, n as i64))).collect();
    if ro.is_empty() {
        return false;
    }
    let want = MemFlags::READONLY.with(MemFlags::NOTRAP).with(MemFlags::SCOPED);
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { continue };
            if flags.contains(MemFlags::VOLATILE) || flags.contains(want) {
                continue;
            }
            let (base, off) = crate::alias::decompose(f, addr, offset as i64);
            let crate::alias::Base::Val(v) = base else { continue };
            if let Some(&(_, n)) = ro.iter().find(|(p, _)| *p == v)
                && off >= 0
                && off + ty.bytes() as i64 <= n
            {
                *f.inst_mut(i) = InstData::Load { ty, flags: flags.with(want), addr, offset };
                changed = true;
            }
        }
    }
    changed
}

/// Loads that now run on paths where they did not (hoisted out of a branch
/// or out of a loop that may not reach them): a `bool` load only promises
/// 0 or 1 where the program read a `bool`, so the promise goes.
pub(crate) fn drop_speculation_unsafe_flags(f: &mut Function, insts: &[Inst]) {
    for &i in insts {
        if let InstData::Load { flags, .. } = &mut f.insts[i.index()] {
            *flags = flags.without(MemFlags::BOOL);
        }
    }
}
