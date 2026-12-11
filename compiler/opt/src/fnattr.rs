//! Interprocedural function attributes, inferred bottom-up.
//!
//! A [`Summary`] says what a call of a function can do to the memory its
//! caller knows about, *if the call returns*:
//! * `no_write`: nothing the caller can observe is written (the function
//!   stores only into its own stack slots), nothing is freed, and no atomic
//!   operation or fence runs (those synchronize with other threads, which
//!   may have written). Memory facts of the caller survive the call. The
//!   call is NOT pure: it may read memory, trap, abort or never return, so
//!   it is never removed, duplicated or moved.
//! * `nocapture` (bit per parameter): the pointer passed there is only used
//!   during the call. It is not stored, returned, turned into anything but
//!   an address (compares aside), or handed to a callee that might keep it.
//!   A stack slot whose address only goes to such parameters is accessed by
//!   the function's own loads/stores and by those calls, nothing else.
//! * `readonly` (bit per parameter, implies `nocapture`): additionally
//!   nothing is written through the pointer.
//!
//! The summary of a function is computed from its body once the early
//! pipeline has run on it (so after its callees were inlined), in the
//! bottom-up order of [`crate::inline`]. A callee without a summary
//! (imported, indirect, or a cycle member that is not final yet) is assumed
//! to do anything; self-recursion is solved optimistically (greatest
//! fixpoint). Calls to `noreturn` functions are ignored: nothing runs after
//! them.

use std::sync::atomic::{AtomicU64, Ordering};

use whizzler_ir::*;

use crate::alias::{Base, decompose};
use crate::util::{edge, iconst_of, num_edges};

/// Parameters beyond this index are never `nocapture`/`readonly`.
pub const MAX_ARGS: usize = 30;

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Summary {
    pub no_write: bool,
    /// The (single, pointer) result is memory allocated by this call: an
    /// object that did not exist before it.
    pub ret_fresh: bool,
    pub nocapture: u32,
    pub readonly: u32,
}

impl Summary {
    #[inline]
    pub fn arg_nocapture(&self, k: usize) -> bool {
        k < MAX_ARGS && self.nocapture >> k & 1 != 0
    }
    /// Nothing is written through argument `k` (and it is not captured).
    #[inline]
    pub fn arg_readonly(&self, k: usize) -> bool {
        self.no_write && self.arg_nocapture(k) || k < MAX_ARGS && self.readonly >> k & 1 != 0
    }
    pub(crate) fn encode(self) -> u64 {
        VALID | (self.no_write as u64) << 62 | (self.ret_fresh as u64) << 61 | (self.nocapture as u64) | (self.readonly as u64) << MAX_ARGS
    }
    fn decode(x: u64) -> Option<Summary> {
        let m = (1u64 << MAX_ARGS) - 1;
        (x & VALID != 0).then_some(Summary {
            no_write: x >> 62 & 1 != 0,
            ret_fresh: x >> 61 & 1 != 0,
            nocapture: (x & m) as u32,
            readonly: (x >> MAX_ARGS & m) as u32,
        })
    }
}

const VALID: u64 = 1 << 63;

/// One summary slot per function of a module, filled as functions finish.
pub struct Summaries {
    v: Vec<AtomicU64>,
    /// What the signature alone promises ([`abi_nocapture`]).
    abi: Vec<u32>,
    /// Functions inferred never to unwind ([`body_nounwind`]); only filled
    /// in for modules with `panic=unwind`.
    nounwind: Vec<std::sync::atomic::AtomicBool>,
}

/// `f` cannot unwind into its caller: every call that is not an invoking
/// call (those unwind into a landing pad of `f`, whose own calls count) is
/// a direct call of a function that does not unwind (`known`, or `f`
/// itself). The landing pad of an invoking call that does not unwind is
/// never entered, and what only such pads lead to (their
/// `_Unwind_Resume`) is not looked at: drop glue that calls itself for a
/// boxed field invokes itself, to free the box if the inner drop unwinds.
pub fn body_nounwind(f: &Function, me: FuncId, decls: &ModuleDecls, known: &dyn Fn(FuncId) -> bool) -> bool {
    let quiet = |callee: FuncId| callee == me || decls.func(callee).nounwind || known(callee);
    let Some(entry) = f.entry_block() else { return true };
    let mut seen = vec![false; f.blocks.len()];
    seen[entry.index()] = true;
    let mut stack = vec![entry];
    while let Some(b) = stack.pop() {
        let invoking = f.invoking_call(b);
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if Some(i) != invoking && !quiet(callee) {
                        return false;
                    }
                }
                InstData::CallIndirect { .. } if Some(i) != invoking => return false,
                _ => {}
            }
        }
        let Some(t) = f.terminator(b) else { continue };
        let mut reach = |s: Block| {
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push(s);
            }
        };
        match *f.inst(t) {
            InstData::Invoke { normal, unwind, .. } => {
                reach(normal.block);
                if has_unwind_edge(f, invoking, &quiet) {
                    reach(unwind.block);
                }
            }
            _ => f.for_each_dest(t, |bc| reach(bc.block)),
        }
    }
    true
}

fn has_unwind_edge(f: &Function, invoking: Option<Inst>, quiet: &impl Fn(FuncId) -> bool) -> bool {
    invoking.is_some_and(|c| !matches!(*f.inst(c), InstData::Call { callee, .. } if quiet(callee)))
}

/// [`body_nounwind`] for a whole module, cycles included (greatest fixpoint).
/// `proven` holds any already settled proofs for this set of bodies.
fn solve_nounwind(bodies: &[Option<Function>], decls: &ModuleDecls, locals_only: bool, proven: &[bool]) -> Vec<bool> {
    let n = decls.funcs.len();
    let mut nu: Vec<bool> = (0..n).map(|i| bodies.get(i).is_some_and(|b| b.is_some())
        && (!locals_only || decls.funcs[i].linkage == Linkage::Local)).collect();
    if !decls.unwind {
        return vec![false; n];
    }
    loop {
        let mut changed = false;
        for (i, b) in bodies.iter().enumerate() {
            let Some(b) = b else { continue };
            if nu[i] && !proven.get(i).copied().unwrap_or(false)
                && !body_nounwind(b, FuncId::new(i), decls, &|g| nu[g.index()])
            {
                nu[i] = false;
                changed = true;
            }
        }
        if !changed {
            return nu;
        }
    }
}

/// Publish final local proofs for the machine unwind-table writer.
pub(crate) fn mark_local_nounwind(m: &mut Module) {
    let proofs = solve_nounwind(&m.bodies, &m.decls, true, &[]);
    for (d, proven) in m.decls.funcs.iter_mut().zip(proofs) {
        d.nounwind |= proven;
    }
}

/// The parameters the ABI says are not captured: the return slot and
/// values passed by reference (`ArgPurpose`). This holds for any callee,
/// known or not.
pub fn abi_nocapture(sig: &Signature) -> u32 {
    let mut m = 0;
    for (k, p) in sig.params.iter().enumerate().take(MAX_ARGS) {
        if matches!(p.purpose, ArgPurpose::StructReturn | ArgPurpose::ByRef) {
            m |= 1 << k;
        }
    }
    m
}

impl Summaries {
    /// Empty table with the well-known imports filled in.
    pub fn new(decls: &ModuleDecls) -> Summaries {
        let v: Vec<AtomicU64> = decls.funcs.iter().map(|d| AtomicU64::new(well_known(d).map_or(0, Summary::encode))).collect();
        let abi = decls.funcs.iter().map(|d| abi_nocapture(&d.sig)).collect();
        let nounwind = decls.funcs.iter().map(|_| std::sync::atomic::AtomicBool::new(false)).collect();
        Summaries { v, abi, nounwind }
    }
    pub fn set_nounwind(&self, f: FuncId) {
        self.nounwind[f.index()].store(true, Ordering::Release);
    }
    #[inline]
    pub fn nounwind(&self, f: FuncId) -> bool {
        self.nounwind.get(f.index()).is_some_and(|b| b.load(Ordering::Acquire))
    }
    pub fn set(&self, f: FuncId, mut s: Summary) {
        s.nocapture |= self.abi[f.index()];
        self.v[f.index()].store(s.encode(), Ordering::Release);
    }
    /// The summary of `f`, or what its signature promises.
    #[inline]
    pub fn get(&self, f: FuncId) -> Option<Summary> {
        Summary::decode(self.v.get(f.index())?.load(Ordering::Acquire)).or_else(|| self.abi_only(f))
    }
    #[inline]
    pub fn abi_only(&self, f: FuncId) -> Option<Summary> {
        let m = *self.abi.get(f.index())?;
        (m != 0).then_some(Summary { no_write: false, ret_fresh: false, nocapture: m, readonly: 0 })
    }
}

/// A nonreturning call has no continuation only when it cannot unwind.
/// A panic can run user formatting, hooks and cleanups with observable effects.
pub fn ignores_noreturn_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    decls.func(callee).noreturn && !decls.may_unwind(callee)
}

/// Imported functions with known behaviour (exact symbols, see
/// `heapfwd::callee_is`): the libc readers, and the Rust allocation entry
/// points, which hand out fresh memory and write nothing a caller can name.
/// (`__rust_dealloc`/`__rust_realloc` free memory: not `no_write`.)
fn well_known(d: &FuncDecl) -> Option<Summary> {
    if d.linkage != Linkage::Import {
        return None;
    }
    let n = d.name.as_str();
    let all = (1u32 << d.sig.params.len().min(MAX_ARGS)) - 1;
    if matches!(n, "memcmp" | "bcmp" | "strlen") {
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: all, readonly: all });
    }
    let rustc = |name: &str| n == name || n.starts_with("_R") && n.contains("7___rustc") && n.ends_with(&format!("{}_{}", name.len(), name));
    if rustc("__rust_alloc") || rustc("__rust_alloc_zeroed") {
        return Some(Summary { no_write: true, ret_fresh: true, nocapture: 0, readonly: 0 });
    }
    if rustc("__rust_no_alloc_shim_is_unstable_v2") {
        return Some(Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0 });
    }
    if rustc("__rust_realloc") {
        // The old block is gone; the result is a new object.
        return Some(Summary { no_write: false, ret_fresh: true, nocapture: 0, readonly: 0 });
    }
    None
}

/// What a pass may read of the table. During the bottom-up phase only
/// summaries that are guaranteed final are visible, so that the result does
/// not depend on thread timing: not the function's own, and not those of
/// functions the scheduler does not order (recursion heads: calls to them
/// from their cycle are not dependencies, and inlining spreads such calls).
#[derive(Copy, Clone)]
pub struct AttrView<'a> {
    pub table: &'a Summaries,
    /// `(unordered functions, the function being optimized)`; `None` once
    /// every summary is final.
    pub hidden: Option<(&'a BitSet, FuncId)>,
}

thread_local! {
    static QUERIES: std::cell::RefCell<Option<rustc_hash::FxHashSet<FuncId>>> = const { std::cell::RefCell::new(None) };
}

/// Track precisely which summaries a cached bottom-up pass consulted,
/// including indirect calls it resolved while rewriting the function.
pub(crate) fn track_queries<R>(f: impl FnOnce() -> R) -> (R, Vec<FuncId>) {
    struct Restore(Option<rustc_hash::FxHashSet<FuncId>>);
    impl Drop for Restore {
        fn drop(&mut self) { QUERIES.replace(self.0.take()); }
    }
    let _guard = Restore(QUERIES.replace(Some(Default::default())));
    let result = f();
    let reads = QUERIES.take().unwrap().into_iter().collect();
    (result, reads)
}

#[inline]
fn note_query(id: FuncId) {
    QUERIES.with_borrow_mut(|reads| {
        if let Some(reads) = reads { reads.insert(id); }
    });
}

impl AttrView<'_> {
    #[inline]
    pub fn get(&self, g: FuncId) -> Option<Summary> {
        note_query(g);
        if let Some((unordered, me)) = self.hidden
            && (g == me || unordered.contains(g.index()))
        {
            return self.table.abi_only(g);
        }
        self.table.get(g)
    }
    /// `g` was inferred never to unwind (same visibility rule).
    #[inline]
    pub fn nounwind(&self, g: FuncId) -> bool {
        note_query(g);
        if let Some((unordered, me)) = self.hidden
            && (g == me || unordered.contains(g.index()))
        {
            return false;
        }
        self.table.nounwind(g)
    }
}

/// The summary of `callee` for a pass (none without module context).
#[inline]
pub fn summary_of(cx: &crate::PassCtx, callee: FuncId) -> Option<Summary> {
    cx.attrs.as_ref().and_then(|a| a.get(callee))
}

/// Whether instruction `d` may write memory the function's caller-visible
/// facts are about, or synchronize with another thread: `writes_memory`
/// minus calls of `no_write` functions.
#[inline]
pub fn inst_clobbers(cx: &crate::PassCtx, d: &InstData) -> bool {
    match *d {
        InstData::Call { callee, .. } => !summary_of(cx, callee).is_some_and(|s| s.no_write),
        _ => d.writes_memory(),
    }
}

/// [`inst_clobbers`] for any instruction of a block.
pub fn block_clobbers(f: &Function, cx: &crate::PassCtx, b: Block) -> bool {
    f.block_insts(b).iter().any(|&i| inst_clobbers(cx, f.inst(i)))
}

/// The reachable CFG after ignoring unwind edges that cannot be taken.
struct EffectPaths {
    live: BitSet,
    no_unwind: BitSet,
}

impl EffectPaths {
    fn new(f: &Function, quiet: &impl Fn(FuncId) -> bool) -> Option<Self> {
        if !f.has_invoke() {
            return None;
        }
        let entry = f.entry_block()?;
        let mut paths = Self { live: BitSet::new(f.blocks.len()), no_unwind: BitSet::new(f.blocks.len()) };
        let mut stack = vec![entry];
        let mut pruned = false;
        while let Some(b) = stack.pop() {
            if !paths.live.insert(b.index()) {
                continue;
            }
            let Some(t) = f.terminator(b) else { continue };
            match *f.inst(t) {
                InstData::Invoke { normal, .. } if !has_unwind_edge(f, f.invoking_call(b), quiet) => {
                    paths.no_unwind.insert(b.index());
                    stack.push(normal.block);
                    pruned = true;
                }
                _ => f.for_each_dest(t, |dest| stack.push(dest.block)),
            }
        }
        pruned.then_some(paths)
    }
}

/// Computes the summary of `f` (function `me`); `lookup` gives the
/// summaries of its callees that are final.
pub fn summarize(f: &Function, me: FuncId, decls: &ModuleDecls, lookup: &dyn Fn(FuncId) -> Option<Summary>) -> Option<Summary> {
    summarize_on_paths(f, me, decls, lookup, None)
}

#[derive(Default)]
struct FnAttrScratch {
    taint: Vec<u32>,
    /// Params whose bits (not the pointer moved by an offset) each value is computed from.
    bits: Vec<u32>,
    seen: Vec<bool>,
}

thread_local! {
    static FNATTR_SCRATCH: std::cell::RefCell<FnAttrScratch> = std::cell::RefCell::new(FnAttrScratch::default());
}

fn recycle_scratch(sc: FnAttrScratch) {
    if sc.taint.capacity() <= 1 << 16 && sc.seen.capacity() <= 1 << 16 {
        let _ = FNATTR_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

fn summarize_on_paths(
    f: &Function,
    me: FuncId,
    decls: &ModuleDecls,
    lookup: &dyn Fn(FuncId) -> Option<Summary>,
    paths: Option<&EffectPaths>,
) -> Option<Summary> {
    let entry = f.entry_block()?;
    let d = decls.func(me);
    let params = f.block_params(entry);
    if f.sig.variadic_from.is_some() || f.sig != d.sig || params.len() != f.sig.params.len() {
        return None;
    }
    let mut ptrs = 0u32;
    let ptr_ty = f.pointer_type();
    for (k, &p) in params.iter().enumerate().take(MAX_ARGS) {
        if f.value_type(p) == ptr_ty {
            ptrs |= 1 << k;
        }
    }
    if ptrs == 0 {
        let assume = Summary { no_write: true, ret_fresh: false, nocapture: 0, readonly: 0 };
        let s = effects(f, me, decls, lookup, &|_| 0, &|_| 0, assume, paths);
        return Some(Summary { no_write: s.no_write, ret_fresh: false, nocapture: 0, readonly: 0 });
    }
    let mut sc = FNATTR_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    // Taint: which pointer params each value is computed from.
    sc.taint.clear();
    sc.taint.resize(f.values.len(), 0);
    sc.bits.clear();
    sc.bits.resize(f.values.len(), 0);
    let taint = &mut sc.taint;
    let bits = &mut sc.bits;
    for (k, &p) in params.iter().enumerate().take(MAX_ARGS) {
        if ptrs >> k & 1 != 0 {
            taint[p.index()] = 1 << k;
        }
    }
    let mut recursive = false;
    {
        sc.seen.clear();
        sc.seen.resize(f.blocks.len(), false);
        let seen = &mut sc.seen;
        let mut rounds = 0;
        loop {
            let mut changed = false;
            let mut has_back = false;
            for &b in &f.layout {
                if paths.is_some_and(|p| !p.live.contains(b.index())) {
                    continue;
                }
                if rounds == 0 {
                    seen[b.index()] = true;
                }
                for &i in f.block_insts(b) {
                    let d = f.inst(i);
                    match d {
                        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                            let count = if paths.is_some_and(|p| p.no_unwind.contains(b.index())) { 1 } else { num_edges(f, i) };
                            for e in 0..count {
                                let bc = edge(f, i, e);
                                if rounds == 0 && seen[bc.block.index()] {
                                    has_back = true;
                                }
                                for (k, &a) in f.list(bc.args).iter().enumerate() {
                                    let (t, tb) = (taint[f.resolve(a).index()], bits[f.resolve(a).index()]);
                                    let pv = f.block_params(bc.block)[k];
                                    if t & !taint[pv.index()] != 0 || tb & !bits[pv.index()] != 0 {
                                        taint[pv.index()] |= t;
                                        bits[pv.index()] |= tb;
                                        changed = true;
                                    }
                                }
                            }
                        }
                        // The result says nothing about where the pointer points.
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
                        | InstData::Icmp { .. }
                        | InstData::Fcmp { .. }
                        | InstData::Load { .. }
                        | InstData::AtomicLoad { .. }
                        | InstData::AtomicRmw { .. }
                        | InstData::AtomicCas { .. }
                        | InstData::CallIndirect { .. } => {}
                        InstData::Call { callee, .. } => {
                            recursive |= *callee == me;
                        }
                        _ => {
                            if f.num_results(i) == 0 {
                                continue;
                            }
                            let mut t = 0;
                            f.for_each_arg(i, |v| t |= taint[f.resolve(v).index()]);
                            if t != 0 {
                                // A pointer moved by an offset stays a pointer; anything else computed from it (masked,
                                // shifted, multiplied, two pointers added) holds bits of its address.
                                let (tv, bv) = (|v: Value| taint[f.resolve(v).index()], |v: Value| bits[f.resolve(v).index()]);
                                let tb = match *d {
                                    InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [x, y] } => {
                                        bv(x) | bv(y) | if tv(x) != 0 && tv(y) != 0 { t } else { 0 }
                                    }
                                    InstData::Unary { op: UnaryOp::Bitcast | UnaryOp::NonNull, arg, .. } => bv(arg),
                                    InstData::Select { args: [x, y], .. } => bv(x) | bv(y),
                                    _ => t,
                                };
                                for r in f.inst_results(i) {
                                    if t & !taint[r.index()] != 0 || tb & !bits[r.index()] != 0 {
                                        taint[r.index()] |= t;
                                        bits[r.index()] |= tb;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !changed || (rounds == 0 && !has_back) {
                break;
            }
            rounds += 1;
            if rounds > 32 {
                recycle_scratch(sc);
                return Some(Summary::default());
            }
        }
    }
    // Self-recursion: assume the best and shrink until stable.
    let mut assume = Summary { no_write: true, ret_fresh: false, nocapture: ptrs, readonly: ptrs };
    let mut res = Summary::default();
    for _ in 0..(2 * MAX_ARGS + 2) {
        let s = {
            let t = |v: Value| sc.taint[f.resolve(v).index()];
            let b = |v: Value| sc.bits[f.resolve(v).index()];
            effects(f, me, decls, lookup, &t, &b, assume, paths)
        };
        let s = Summary { no_write: s.no_write && assume.no_write, ret_fresh: false, nocapture: s.nocapture & assume.nocapture, readonly: s.readonly & assume.readonly };
        if !recursive || s == assume {
            res = s;
            break;
        }
        assume = s;
    }
    recycle_scratch(sc);
    Some(res)
}

/// One evaluation of the body with `me_sum` assumed for self calls.
fn effects(
    f: &Function,
    me: FuncId,
    decls: &ModuleDecls,
    lookup: &dyn Fn(FuncId) -> Option<Summary>,
    t: &dyn Fn(Value) -> u32,
    bits: &dyn Fn(Value) -> u32,
    me_sum: Summary,
    paths: Option<&EffectPaths>,
) -> Summary {
    let entry = f.entry_block().unwrap();
    let mut ptrs = 0u32;
    let ptr_ty = f.pointer_type();
    for (k, &p) in f.block_params(entry).iter().enumerate().take(MAX_ARGS) {
        if f.value_type(p) == ptr_ty {
            ptrs |= 1 << k;
        }
    }
    let mut captured = 0u32;
    let mut written = 0u32;
    let mut writes = false;
    let own_slot = |addr: Value| matches!(decompose(f, addr, 0).0, Base::Slot(_));
    // A comparison tells something about a pointer's address unless it tests it against null or against another
    // pointer into the same objects; bits computed from a pointer always do. Enough comparisons (a mask per bit, or
    // a search over constants) rebuild the address, and an integer equal to it can become a pointer again.
    let leaks = |a: Value, b: Value| -> u32 {
        let (ta, tb) = (t(a), t(b));
        let null = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
        if ta | tb == 0 || (bits(a) | bits(b) == 0 && (ta == tb || (tb == 0 && null(b)) || (ta == 0 && null(a)))) {
            0
        } else {
            ta | tb
        }
    };
    for (b, i) in f.layout_insts() {
        if paths.is_some_and(|p| !p.live.contains(b.index())) {
            continue;
        }
        match *f.inst(i) {
            InstData::Load { .. } => {}
            InstData::Store { value, addr, .. } => {
                captured |= t(value);
                written |= t(addr);
                writes |= !own_slot(addr);
            }
            InstData::MemOp { kind, args: [dst, src, len] } => {
                written |= t(dst);
                captured |= t(len);
                if kind == MemOpKind::Set {
                    captured |= t(src);
                }
                writes |= !own_slot(dst);
            }
            InstData::AtomicLoad { .. } | InstData::Fence { .. } => writes = true,
            InstData::AtomicStore { value, addr, .. } | InstData::AtomicRmw { value, addr, .. } => {
                captured |= t(value);
                written |= t(addr);
                writes = true;
            }
            InstData::AtomicCas { addr, expected, replacement, .. } => {
                captured |= t(expected) | t(replacement);
                written |= t(addr);
                writes = true;
            }
            InstData::Call { callee, args } => {
                // Nothing of this function runs after a call that neither
                // returns nor unwinds (with unwinding, the caller's cleanup
                // code runs after a panicking callee wrote or kept pointers).
                if ignores_noreturn_call(decls, callee) {
                    continue;
                }
                let s = if callee == me { Some(me_sum) } else { lookup(callee) };
                match s {
                    Some(s) => {
                        writes |= !s.no_write;
                        for (j, &a) in f.list(args).iter().enumerate() {
                            let ta = t(a);
                            if ta == 0 {
                                continue;
                            }
                            if !s.arg_nocapture(j) {
                                captured |= ta;
                            }
                            if !s.arg_readonly(j) {
                                written |= ta;
                            }
                        }
                    }
                    None => {
                        writes = true;
                        for &a in f.list(args) {
                            captured |= t(a);
                        }
                    }
                }
            }
            InstData::CallIndirect { sig, callee, args } => {
                writes = true;
                captured |= t(callee);
                let abi = abi_nocapture(&f.sigs[sig.index()]);
                for (j, &a) in f.list(args).iter().enumerate() {
                    if j < MAX_ARGS && abi >> j & 1 != 0 {
                        written |= t(a);
                    } else {
                        captured |= t(a);
                    }
                }
            }
            InstData::Return { args } => {
                for &a in f.list(args) {
                    captured |= t(a);
                }
            }
            InstData::Switch { arg, .. } => captured |= t(arg),
            InstData::Icmp { args: [a, b], .. } => captured |= leaks(a, b),
            InstData::Fcmp { args: [a, b], .. } => captured |= bits(a) | bits(b),
            InstData::Brif { cond, .. } | InstData::Select { cond, .. } => captured |= bits(cond),
            // Pure computations carry the taint to their results; a branch
            // on a pointer (null test) keeps nothing.
            _ => {}
        }
        if writes && captured == ptrs {
            break;
        }
    }
    let nocapture = ptrs & !captured;
    Summary { no_write: !writes, ret_fresh: false, nocapture, readonly: nocapture & !written }
}

/// Summaries of a whole module at once, cycles included: every function
/// starts with the best summary and loses what its body (given the current
/// summaries of its callees) does not support, until nothing changes — the
/// greatest fixpoint. It is sound because each property fails at one
/// instruction of one body (a store, a kept pointer), which the summary of
/// that body reports whatever is assumed of its callees, and the callers'
/// summaries follow.
///
/// If parallel initialization leads to too many visits, restart with the
/// serial callee-first order. Both orders converge to the same fixpoint.
pub fn solve_module(bodies: &[Option<Function>], decls: &ModuleDecls) -> Option<Summaries> {
    solve_module_with_threads(bodies, decls, whizzler_ir::threads::limit())
}

fn solve_module_with_threads(bodies: &[Option<Function>], decls: &ModuleDecls, thread_limit: usize) -> Option<Summaries> {
    let n = decls.funcs.len();
    let all = (1u32 << MAX_ARGS) - 1;
    let top = Summary { no_write: true, ret_fresh: false, nocapture: all, readonly: all };
    let abi: Vec<u32> = decls.funcs.iter().map(|d| abi_nocapture(&d.sig)).collect();
    let abi_only = |i: usize| (abi[i] != 0).then_some(Summary { no_write: false, ret_fresh: false, nocapture: abi[i], readonly: 0 });
    let mut cur: Vec<Option<Summary>> =
        (0..n).map(|i| if bodies.get(i).is_some_and(|b| b.is_some()) { Some(top) } else { well_known(&decls.funcs[i]).or(abi_only(i)) }).collect();
    // Effects in a dead cleanup should not prevent proving readonly or
    // nocapture. Infer nounwind from local bodies because a call to an
    // interposable definition might behave differently at runtime.
    let local_nounwind = if decls.unwind { solve_nounwind(bodies, decls, true, &[]) } else { Vec::new() };
    let quiet = |g: FuncId| decls.func(g).nounwind || local_nounwind[g.index()];
    let mut callers: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut callees: Vec<Vec<u32>> = vec![Vec::new(); n];
    let defined: Vec<usize> = (0..n).filter(|&i| bodies.get(i).is_some_and(|b| b.is_some())).collect();
    let nd = defined.len();
    let threads = thread_limit.min(nd / 32 + 1);
    let mut queued = BitSet::new(n);
    let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    if threads <= 1 {
        for &i in &defined {
            let b = bodies[i].as_ref().unwrap();
            for (_, inst) in b.layout_insts() {
                if let InstData::Call { callee, .. } = *b.inst(inst) {
                    let g = callee.index();
                    if g != i && bodies.get(g).is_some_and(|x| x.is_some()) && !callees[i].contains(&(g as u32)) {
                        callees[i].push(g as u32);
                        callers[g].push(i as u32);
                    }
                }
            }
        }
        // Callees first (DFS post-order), so that most functions are final
        // after one visit.
        let mut order: Vec<u32> = Vec::with_capacity(nd);
        let mut state = vec![0u8; n];
        let mut stack: Vec<(u32, usize)> = Vec::new();
        for &root in &defined {
            if state[root] != 0 {
                continue;
            }
            state[root] = 1;
            stack.push((root as u32, 0));
            while let Some(&mut (v, ref mut k)) = stack.last_mut() {
                if let Some(&w) = callees[v as usize].get(*k) {
                    *k += 1;
                    if state[w as usize] == 0 {
                        state[w as usize] = 1;
                        stack.push((w, 0));
                    }
                } else {
                    order.push(v);
                    stack.pop();
                }
            }
        }
        for f in order {
            queued.insert(f as usize);
            queue.push_back(f);
        }
    } else {
        // Round 1 in parallel: compute each function's initial summary against
        // the `top` lattice (plus known/ABI imports) and extract direct callees
        // in one pass. Because the fixpoint operator is monotone on a finite
        // lattice, only callers of functions whose summary changed from `top`
        // can change in subsequent rounds.
        let init_cur = &cur;
        let round1: Vec<std::sync::Mutex<Option<(Option<Summary>, Vec<u32>)>>> =
            (0..nd).map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        whizzler_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= nd {
                    break;
                }
                let fi = defined[k];
                let body = bodies[fi].as_ref().unwrap();
                let mut f_callees: Vec<u32> = Vec::new();
                for (_, inst) in body.layout_insts() {
                    if let InstData::Call { callee, .. } = *body.inst(inst) {
                        let g = callee.index();
                        if g != fi && bodies.get(g).is_some_and(|x| x.is_some()) && !f_callees.contains(&(g as u32)) {
                            f_callees.push(g as u32);
                        }
                    }
                }
                let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
                let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| init_cur.get(g.index()).copied().flatten(), paths.as_ref());
                let new = match (s, init_cur[fi]) {
                    (Some(s), Some(o)) => Some(Summary {
                        no_write: s.no_write && o.no_write,
                        ret_fresh: false,
                        nocapture: (s.nocapture & o.nocapture) | abi[fi],
                        readonly: s.readonly & o.readonly,
                    }),
                    _ => abi_only(fi),
                };
                *round1[k].lock().unwrap() = Some((new, f_callees));
            }
        });
        let mut wave: Vec<u32> = Vec::new();
        let mut changed_r1 = Vec::new();
        for (k, slot) in round1.into_iter().enumerate() {
            let fi = defined[k];
            let (new, f_callees) = slot.into_inner().unwrap().unwrap();
            for &g in &f_callees {
                callers[g as usize].push(fi as u32);
            }
            callees[fi] = f_callees;
            if new != cur[fi] {
                cur[fi] = new;
                changed_r1.push(fi);
            }
        }
        for fi in changed_r1 {
            for &c in &callers[fi] {
                let ci = c as usize;
                if cur[ci] != abi_only(ci) && queued.insert(ci) {
                    wave.push(c);
                }
            }
        }
        // Wave-parallel Jacobi refinement while enough functions are dirty.
        // Because the operator is monotone on a finite lattice, synchronous
        // waves converge to the exact same greatest fixpoint.
        let mut wave_budget = 16 * nd + 1024;
        while wave.len() >= 16 {
            if wave_budget < wave.len() {
                return solve_module_with_threads(bodies, decls, 1);
            }
            wave_budget -= wave.len();
            for &c in &wave {
                queued.remove(c as usize);
            }
            let nw = wave.len();
            let w_threads = threads.min(nw / 8 + 1);
            let cur_ref = &cur;
            let wave_ref = &wave;
            let out_wave: Vec<std::sync::Mutex<Option<Option<Summary>>>> =
                (0..nw).map(|_| std::sync::Mutex::new(None)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            whizzler_ir::threads::run(w_threads, || {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= nw {
                        break;
                    }
                    let fi = wave_ref[k] as usize;
                    let old = cur_ref[fi];
                    if old == abi_only(fi) {
                        continue;
                    }
                    let body = bodies[fi].as_ref().unwrap();
                    let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
                    let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| cur_ref.get(g.index()).copied().flatten(), paths.as_ref());
                    let new = match (s, old) {
                        (Some(s), Some(o)) => Some(Summary {
                            no_write: s.no_write && o.no_write,
                            ret_fresh: false,
                            nocapture: (s.nocapture & o.nocapture) | abi[fi],
                            readonly: s.readonly & o.readonly,
                        }),
                        _ => abi_only(fi),
                    };
                    if new != old {
                        *out_wave[k].lock().unwrap() = Some(new);
                    }
                }
            });
            let mut next_wave: Vec<u32> = Vec::new();
            for (k, slot) in out_wave.into_iter().enumerate() {
                if let Some(new) = slot.into_inner().unwrap() {
                    let fi = wave[k] as usize;
                    cur[fi] = new;
                    for &c in &callers[fi] {
                        let ci = c as usize;
                        if cur[ci] != abi_only(ci) && queued.insert(ci) {
                            next_wave.push(c);
                        }
                    }
                }
            }
            wave = next_wave;
        }
        for c in wave {
            queue.push_back(c);
        }
    }
    let mut budget = 16 * nd + 1024;
    while let Some(fi) = queue.pop_front() {
        let fi = fi as usize;
        queued.remove(fi);
        let old = cur[fi];
        if old == abi_only(fi) {
            continue;
        }
        if threads > 1 {
            if budget == 0 {
                return solve_module_with_threads(bodies, decls, 1);
            }
            budget -= 1;
        }
        let body = bodies[fi].as_ref().unwrap();
        let paths = if decls.unwind { EffectPaths::new(body, &quiet) } else { None };
        let s = summarize_on_paths(body, FuncId::new(fi), decls, &|g| cur.get(g.index()).copied().flatten(), paths.as_ref());
        let new = match (s, old) {
            (Some(s), Some(o)) => Some(Summary {
                no_write: s.no_write && o.no_write,
                ret_fresh: false,
                nocapture: (s.nocapture & o.nocapture) | abi[fi],
                readonly: s.readonly & o.readonly,
            }),
            _ => abi_only(fi),
        };
        if new != old {
            cur[fi] = new;
            for &c in &callers[fi] {
                let ci = c as usize;
                if cur[ci] != abi_only(ci) && queued.insert(ci) {
                    queue.push_back(c);
                }
            }
        }
    }
    let nounwind = solve_nounwind(bodies, decls, false, &local_nounwind).into_iter().map(std::sync::atomic::AtomicBool::new).collect();
    let out = Summaries { v: (0..n).map(|_| AtomicU64::new(0)).collect(), abi, nounwind };
    for (i, s) in cur.iter().enumerate() {
        if let Some(s) = s {
            out.set(FuncId::new(i), *s);
        }
    }
    Some(out)
}
