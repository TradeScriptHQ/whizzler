//! Target-independent optimization passes for whizzler IR.
//!
//! Entry points:
//! * [`optimize_module`]: bottom-up inlining over the call graph plus the
//!   per-function pipeline on every function, in parallel; removes local
//!   functions that end up unreferenced.
//! * [`optimize_function`]: the per-function pipeline only.
//!
//! See `README.md` for the pipeline per [`OptLevel`] and what every pass
//! guarantees. Debugging knobs (environment variables, read once):
//! * `WHIZZLER_VERIFY_EACH_PASS=1`: run the verifier after every pass and panic
//!   naming the offending pass.
//! * `WHIZZLER_OPT_DISABLE=pass1,pass2`: skip passes (bisecting miscompiles).
//! * `WHIZZLER_PRINT_AFTER=pass|inline|all`: print the function after the pass
//!   (`WHIZZLER_PRINT_FUNC=substr` limits it to matching function names).
//! * `WHIZZLER_OPT_TIME=1`: print per-pass timings at the end of `optimize_module`.
//! * `WHIZZLER_VECTORIZE=0`: keep `loop_vectorize` and `slp` out of the pipelines.
//! * `WHIZZLER_NO_FNATTR=1`: no inferred function attributes ([`fnattr`]): every
//!   call is opaque again. `WHIZZLER_PRINT_FNATTR=1` prints the summaries.
//! * `WHIZZLER_NO_SRET_PROMOTE=1`: keep wasm32 `sret` results in memory
//!   ([`sret_promote`]); `WHIZZLER_SRET_RULE=all` promotes only callees all
//!   of whose calls gain; `WHIZZLER_PRINT_SRET=1` prints its decisions.

pub mod alias;
pub mod argfacts;
pub mod cfg_simplify;
pub mod coiv;
pub mod compact;
pub mod cse;
mod cold_args;
mod cold_outline;
mod crc;
mod fastpath;
mod append_copy;
mod loop_loads;
pub mod dce;
pub mod deadloop;
mod devirt;
pub mod dse;
pub mod heap2stack;
pub mod heapfwd;
pub mod hoist;
pub mod eqprop;
pub mod fnattr;
pub mod fold;
pub mod ifconv;
pub mod inline;
pub mod ipcp;
pub mod instcombine;
pub mod layout;
pub mod licm;
pub mod magic;
mod merge_funcs;
pub mod memcpyopt;
pub mod peel;
pub mod rewalk;
pub mod promote;
pub mod rotate;
mod bump;
pub mod sink;
pub mod slp;
pub mod runroll;
pub mod slotfwd;
pub mod slicecmp;
pub mod smallcopy;
pub mod sret_promote;
pub mod vecload;
pub mod fsched;
pub mod idiom;
pub mod sroa;
pub mod stackcolor;
pub mod tagphi;
pub mod tagsplit;
pub mod tailmerge;
pub mod thread;
pub mod unroll;
pub mod util;
pub mod vectorize;

pub use inline::InlinePolicy;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use whizzler_ir::{Function, InstData, Module, ModuleDecls};

/// Optimization level, mapped from rustc's `-Copt-level`.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Default, Hash)]
pub enum OptLevel {
    /// No optimization: fastest compile (debug builds).
    #[default]
    O0,
    /// Cheap cleanups only.
    O1,
    /// Full pipeline (release default).
    O2,
    /// Full pipeline with more aggressive inlining/unrolling thresholds.
    O3,
}

/// Read-only context handed to every pass.
pub struct PassCtx<'a> {
    pub decls: &'a ModuleDecls,
    pub level: OptLevel,
    /// Inferred function attributes of the module ([`fnattr`]); `None`
    /// without module context, and every call is then opaque.
    pub attrs: Option<fnattr::AttrView<'a>>,
}

impl PassCtx<'_> {
    /// Can a call of `callee` unwind (leave through an unwind edge, or out
    /// of the calling function)? Never without `panic=unwind`.
    #[inline]
    pub fn may_unwind(&self, callee: whizzler_ir::FuncId) -> bool {
        self.decls.may_unwind(callee) && !self.attrs.as_ref().is_some_and(|a| a.nounwind(callee))
    }
    /// [`PassCtx::may_unwind`] for a call instruction (an indirect call
    /// may always unwind).
    #[inline]
    pub fn call_may_unwind(&self, f: &Function, call: whizzler_ir::Inst) -> bool {
        match *f.inst(call) {
            whizzler_ir::InstData::Call { callee, .. } => self.may_unwind(callee),
            whizzler_ir::InstData::CallIndirect { .. } => self.decls.unwind,
            _ => false,
        }
    }
}

pub type PassFn = fn(&mut Function, &PassCtx) -> bool;

/// A named per-function pass.
pub struct Pass {
    pub name: &'static str,
    pub run: PassFn,
}

/// Every per-function pass, by name.
pub const PASSES: &[Pass] = &[
    Pass { name: "cfg_simplify", run: cfg_simplify::run },
    Pass { name: "sroa", run: sroa::run },
    Pass { name: "instcombine", run: instcombine::run },
    Pass { name: "cse", run: cse::run },
    Pass { name: "dce", run: dce::run },
    Pass { name: "dse", run: dse::run },
    Pass { name: "deadloop", run: deadloop::run },
    Pass { name: "tagphi", run: tagphi::run },
    Pass { name: "tagsplit", run: tagsplit::run },
    Pass { name: "heapfwd", run: heapfwd::run },
    Pass { name: "heap2stack", run: heap2stack::run },
    Pass { name: "slice_cmp", run: slicecmp::run },
    Pass { name: "small_copy", run: smallcopy::run },
    Pass { name: "peel", run: peel::run },
    Pass { name: "rewalk", run: rewalk::run },
    Pass { name: "memcpyopt", run: memcpyopt::run },
    Pass { name: "licm", run: licm::run },
    Pass { name: "coiv", run: coiv::run },
    Pass { name: "modiv", run: coiv::run_urem },
    Pass { name: "ifconv", run: ifconv::run },
    Pass { name: "jump_thread", run: thread::run },
    Pass { name: "eqprop", run: eqprop::run },
    Pass { name: "ro_args", run: |f, _| util::mark_readonly_arg_loads(f) },
    Pass { name: "branch_dup", run: |f, _| thread::branch_tail_dup(f) },
    Pass { name: "unroll", run: unroll::run },
    Pass { name: "runroll", run: runroll::run },
    Pass { name: "loop_vectorize", run: vectorize::run },
    Pass { name: "slp", run: slp::run },
    Pass { name: "slp_pairs", run: slp::run_pairs },
    Pass { name: "loop_idiom", run: idiom::run },
    Pass { name: "switch_branches", run: idiom::switch_to_branches },
    Pass { name: "rotate", run: rotate::run },
    Pass { name: "promote", run: promote::run },
    Pass { name: "loop_loads", run: loop_loads::run },
    Pass { name: "hoist", run: hoist::run },
    Pass { name: "bump", run: bump::run },
    Pass { name: "append_copy", run: append_copy::run },
    Pass { name: "field_cursor", run: bump::field::run },
    Pass { name: "sink", run: sink::run },
    Pass { name: "fsched", run: fsched::run },
    Pass { name: "chain_resumes", run: cfg_simplify::chain_resumes },
    Pass { name: "merge_ends", run: cfg_simplify::merge_ends },
    Pass { name: "stack_color", run: stackcolor::run },
    Pass { name: "merge_tails", run: tailmerge::run },
    Pass { name: "merge_brif", run: ifconv::merge_brif },
    Pass { name: "layout", run: layout::run },
    Pass { name: "compact", run: compact::run },
];

thread_local! {
    /// Overrides [`Options::vectorize`] for pipelines run on this thread
    /// (tests of the scalar pipeline).
    pub static VECTORIZE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Passes that create vector instructions (skipped by the pipelines unless
/// enabled, see [`Options::vectorize`]).
const VECTORIZERS: &[&str] = &["loop_vectorize", "slp", "slp_pairs"];

#[derive(Clone, Copy)]
enum Requirement {
    None,
    StackSlot,
    StackSlotLoop,
    SlotMerge,
    MultipleBlocks,
    ThreeBlocks,
    ParamPair,
    Loop,
    LoopStore,
    HasAllocDealloc,
    HasAllocMemOp,
    HasMemOp,
    HasStoreOrMemOp,
    HasMemcmp,
    HasRoArgs,
    HasUnwind,
    HasLoopOrStore,
    HasFpHeavy,
    BlockLayout,
}

/// Bitmask of cheap syntactic features present in a function's live instructions,
/// computed on first demand and updated when a pass exposes new features.
#[derive(Clone, Copy, Default)]
struct FuncFlags(u16);

impl FuncFlags {
    const LOOP: u16 = 1 << 0;
    const ALLOC: u16 = 1 << 1;
    const MEMOP: u16 = 1 << 2;
    const STORE: u16 = 1 << 3;
    const LOAD: u16 = 1 << 4;
    const MEMCMP: u16 = 1 << 5;
    const INVOKE: u16 = 1 << 6;
    const FP_HEAVY: u16 = 1 << 7;
    const DEALLOC: u16 = 1 << 8;
    const CALL_INDIRECT: u16 = 1 << 9;

    fn compute(f: &Function, cx: &PassCtx) -> Self {
        let mut bits = 0u16;
        if f.layout.len() >= 2 && util::may_have_loops(f) {
            bits |= Self::LOOP;
        }
        let check_unwind = cx.decls.unwind;
        let check_load = !f.ro_args.is_empty();
        const CALL_FLAGS: u16 = FuncFlags::ALLOC | FuncFlags::DEALLOC | FuncFlags::MEMCMP;
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Load { .. } | InstData::AtomicLoad { .. } if check_load => bits |= Self::LOAD,
                    InstData::Store { .. } | InstData::AtomicStore { .. } => bits |= Self::STORE,
                    InstData::MemOp { .. } => bits |= Self::MEMOP | Self::STORE,
                    InstData::Invoke { .. } | InstData::LandingPad if check_unwind => bits |= Self::INVOKE,
                    InstData::Binary { op: whizzler_ir::BinaryOp::Fdiv, .. }
                    | InstData::Unary { op: whizzler_ir::UnaryOp::Sqrt, .. } => bits |= Self::FP_HEAVY,
                    InstData::CallIndirect { .. } => bits |= Self::CALL_INDIRECT,
                    InstData::Call { callee, .. } if bits & CALL_FLAGS != CALL_FLAGS => {
                        let d = cx.decls.func(callee);
                        if bits & Self::MEMCMP == 0 && d.linkage == whizzler_ir::Linkage::Import && d.name == "memcmp" {
                            bits |= Self::MEMCMP;
                        } else if bits & Self::ALLOC == 0 && heapfwd::callee_is(cx.decls, callee, "__rust_alloc") {
                            bits |= Self::ALLOC;
                        } else if bits & Self::DEALLOC == 0 && heapfwd::callee_is(cx.decls, callee, "__rust_dealloc") {
                            bits |= Self::DEALLOC;
                        }
                    }
                    _ => {}
                }
            }
        }
        Self(bits)
    }

    #[inline]
    fn has(self, mask: u16) -> bool {
        self.0 & mask != 0
    }

    #[inline]
    fn has_all(self, mask: u16) -> bool {
        self.0 & mask == mask
    }
}

impl Requirement {
    fn for_pass(name: &str) -> Self {
        match name {
            "sroa" | "stack_color" => Self::StackSlot,
            "append_copy" => Self::StackSlotLoop,
            "tagphi" => Self::SlotMerge,
            // The verifier forbids predecessors of the entry. A lone
            // block therefore has no branches or non-entry parameters.
            "cfg_simplify" | "tagsplit" | "jump_thread" | "eqprop" | "branch_dup" | "switch_branches" =>
                Self::MultipleBlocks,
            // Distinct branch targets (hoist, sink) or a pair of non-entry
            // blocks to merge.
            "hoist" | "sink" | "merge_ends" | "merge_tails" | "merge_brif" => Self::ThreeBlocks,
            // coiv also simplifies block parameters on acyclic paths.
            "coiv" => Self::ParamPair,
            // Loop-only passes: skipped immediately on acyclic functions.
            "deadloop" | "peel" | "licm" | "loop_loads" | "unroll" | "runroll" | "loop_vectorize"
            | "loop_idiom" | "rotate" | "bump" | "field_cursor" | "rewalk" | "modiv" => Self::Loop,
            "promote" => Self::LoopStore,
            "heap2stack" => Self::HasAllocDealloc,
            "heapfwd" => Self::HasAllocMemOp,
            "memcpyopt" | "small_copy" => Self::HasMemOp,
            "dse" => Self::HasStoreOrMemOp,
            "slice_cmp" => Self::HasMemcmp,
            "ro_args" => Self::HasRoArgs,
            "chain_resumes" => Self::HasUnwind,
            "slp" => Self::HasLoopOrStore,
            "slp_pairs" => Self::HasFpHeavy,
            "layout" => Self::BlockLayout,
            _ => Self::None,
        }
    }

    #[inline]
    fn quick_reject(self, f: &Function, cx: &PassCtx) -> bool {
        match self {
            Self::StackSlotLoop => f.slots.is_empty() || f.layout.len() < 2,
            Self::Loop | Self::LoopStore => f.layout.len() < 2,
            Self::HasRoArgs => f.ro_args.is_empty(),
            Self::HasUnwind => !cx.decls.unwind,
            _ => false,
        }
    }

    #[inline]
    fn needs_flags(self) -> bool {
        matches!(
            self,
            Self::StackSlotLoop
                | Self::Loop
                | Self::LoopStore
                | Self::HasAllocDealloc
                | Self::HasAllocMemOp
                | Self::HasMemOp
                | Self::HasStoreOrMemOp
                | Self::HasMemcmp
                | Self::HasRoArgs
                | Self::HasUnwind
                | Self::HasLoopOrStore
                | Self::HasFpHeavy
        )
    }

    #[inline]
    fn met(self, f: &Function, cx: &PassCtx, flags: Option<FuncFlags>) -> bool {
        match self {
            Self::None => true,
            Self::StackSlot => !f.slots.is_empty(),
            Self::StackSlotLoop => !f.slots.is_empty() && flags.unwrap().has(FuncFlags::LOOP),
            Self::SlotMerge => f.layout.len() >= 3 && !f.slots.is_empty(),
            Self::MultipleBlocks => f.layout.len() >= 2,
            Self::ThreeBlocks => f.layout.len() >= 3,
            Self::ParamPair => f.layout.iter().skip(1).any(|&b| f.block_params(b).len() >= 2),
            Self::Loop => flags.unwrap().has(FuncFlags::LOOP),
            Self::LoopStore => flags.unwrap().has_all(FuncFlags::LOOP | FuncFlags::STORE),
            Self::HasAllocDealloc => flags.unwrap().has_all(FuncFlags::ALLOC | FuncFlags::DEALLOC),
            Self::HasAllocMemOp => flags.unwrap().has_all(FuncFlags::ALLOC | FuncFlags::MEMOP),
            Self::HasMemOp => flags.unwrap().has(FuncFlags::MEMOP),
            Self::HasStoreOrMemOp => flags.unwrap().has(FuncFlags::STORE),
            Self::HasMemcmp => flags.unwrap().has(FuncFlags::MEMCMP),
            Self::HasRoArgs => !f.ro_args.is_empty() && flags.unwrap().has(FuncFlags::LOAD),
            Self::HasUnwind => cx.decls.unwind && flags.unwrap().has(FuncFlags::INVOKE),
            Self::HasLoopOrStore => flags.unwrap().has(FuncFlags::LOOP | FuncFlags::STORE),
            Self::HasFpHeavy => flags.unwrap().has(FuncFlags::FP_HEAVY),
            // Layout clears a previously set emission order even when the
            // entry is the only remaining block.
            Self::BlockLayout => f.layout.len() >= 2 || !f.emit_order.is_empty(),
        }
    }
}

#[derive(Clone, Copy)]
struct PipelineStep {
    requirement: Requirement,
    enabled: bool,
    vectorizer: bool,
    shares_alias: bool,
    adds_memop: bool,
    invalidates_flags: bool,
    may_drop_loop: bool,
    idempotent: bool,
    is_dce: bool,
    is_cse: bool,
    is_compact: bool,
    is_loop_xform: bool,
    is_ifconv: bool,
    is_runroll: bool,
    is_slp: bool,
    is_cfg_simplify: bool,
    is_sroa: bool,
    is_jump_thread: bool,
    is_memcpyopt: bool,
    is_dse: bool,
    is_heap2stack: bool,
    is_heapfwd: bool,
    dirties_slots: bool,
    dirties_thread: bool,
    dirties_mem: bool,
    dirties_heap: bool,
    reads_attrs: bool,
    cfg_preserving: bool,
    cfg_read_first: bool,
    compact_preserving: bool,
    stage_d_kind: u8, // 0: none, 1: sroa, 2: instcombine, 3: cse, 4: mem_clean (memcpyopt/dse/heapfwd)
}

const _: () = assert!(PASSES.len() <= 64);

pub fn pass_by_name(name: &str) -> Option<&'static Pass> {
    PASSES.iter().find(|p| p.name == name)
}

/// The per-function pipeline for a level (pass names, in order):
/// [`pipeline_early`] followed by [`pipeline_late`].
pub fn pipeline(level: OptLevel) -> Vec<&'static str> {
    let mut v = pipeline_early(level).to_vec();
    v.extend_from_slice(pipeline_late(level));
    v
}

/// Cleanups run on a function before it is inlined into its callers (and
/// before its own size is measured for inlining decisions).
pub fn pipeline_early(level: OptLevel) -> &'static [&'static str] {
    match level {
        OptLevel::O0 => &[],
        OptLevel::O1 => &["cfg_simplify", "sroa", "instcombine", "cse", "dce", "cfg_simplify"],
        OptLevel::O2 | OptLevel::O3 => {
            &["ro_args", "cfg_simplify", "sroa", "instcombine", "cse", "memcpyopt", "dse", "heap2stack", "eqprop", "dce", "deadloop", "peel", "tagphi", "tagsplit", "heapfwd", "jump_thread", "cfg_simplify", "rewalk", "instcombine", "cse", "dce", "cfg_simplify", "compact"]
        }
    }
}

/// The rest of the pipeline, run by `optimize_module` only on functions that
/// survive inlining (in parallel, after dead functions are removed).
pub fn pipeline_late(level: OptLevel) -> &'static [&'static str] {
    match level {
        OptLevel::O0 => &[],
        // Even O1 may inline an alwaysinline cleanup under a catch.
        OptLevel::O1 => &["chain_resumes", "stack_color", "layout", "compact"],
        OptLevel::O2 => &[
            "ro_args",
            "licm",
            "coiv",
            "modiv",
            "instcombine",
            "loop_loads",
            "cse",
            "memcpyopt",
            "dse",
            "heap2stack",
            "heapfwd",
            "ifconv",
            "dce",
            "cfg_simplify",
            "loop_idiom",
            "loop_vectorize",
            "slp",
            "instcombine",
            "dce",
            "jump_thread",
            "branch_dup",
            "rotate",
            // Rotated loops run their body at least once: what they keep
            // storing to one location is stored once on exit.
            "promote",
            "hoist",
            "bump",
            "sink",
            // Threading leaves values only dead paths used (the previous
            // contents of a word whose tag was rewritten, carried around a loop).
            "dce",
            "chain_resumes",
            "cfg_simplify",
            // Allocations that threading left alone with their free.
            "heap2stack",
            "slice_cmp",
            "small_copy",
            "fsched",
            "append_copy",
            "field_cursor",
            "switch_branches",
            "stack_color",
            "merge_ends",
            "merge_tails",
            "merge_brif",
            "layout",
            "compact",
        ],
        OptLevel::O3 => &[
            "ro_args",
            "licm",
            "coiv",
            "modiv",
            "unroll",
            "cfg_simplify",
            "sroa",
            "instcombine",
            "cse",
            "memcpyopt",
            "dse",
            "heap2stack",
            "heapfwd",
            "ifconv",
            "dce",
            "cfg_simplify",
            // Fills and SIMD get the loops they recognize as they are; scalar
            // unrolling takes those they decline.
            "loop_idiom",
            "loop_vectorize",
            "runroll",
            // Unrolling makes addresses constant only after the folds above;
            // promote the stack slots that became scalarizable.
            "sroa",
            "instcombine",
            // After the loop passes, which look for the test in the header.
            "loop_loads",
            "cse",
            "memcpyopt",
            "dse",
            "heapfwd",
            "slp",
            "dce",
            "slp_pairs",
            "jump_thread",
            "branch_dup",
            "rotate",
            // Rotated loops run their body at least once: what they keep
            // storing to one location is stored once on exit.
            "promote",
            "hoist",
            "bump",
            "sink",
            // Threading leaves values only dead paths used (the previous
            // contents of a word whose tag was rewritten, carried around a loop).
            "dce",
            "chain_resumes",
            "cfg_simplify",
            // Allocations that threading left alone with their free.
            "heap2stack",
            "slice_cmp",
            "small_copy",
            "fsched",
            "append_copy",
            "field_cursor",
            "switch_branches",
            "stack_color",
            "merge_ends",
            "merge_tails",
            "merge_brif",
            "layout",
            "compact",
        ],
    }
}

// ------------------------------------------------------------------ options

pub(crate) struct Options {
    pub verify_each: bool,
    pub disabled: Vec<String>,
    pub print_after: Option<String>,
    /// Only print functions whose name contains this (`WHIZZLER_PRINT_FUNC`).
    pub print_func: Option<String>,
    pub time: bool,
    /// Base inlining threshold at O2/O3 (`WHIZZLER_INLINE_THRESHOLD`, tuning).
    pub inline_threshold: Option<usize>,
    /// What a call that may unwind adds to the inlining cost of the body
    /// it is in (`WHIZZLER_UNWIND_CALL_COST`, tuning).
    pub unwind_call_cost: Option<usize>,
    /// Largest callee a library's body takes, in a whole program, at a call
    /// its own crate could not inline (`WHIZZLER_XCRATE_INLINE`, tuning; 0: none).
    pub xcrate_inline: Option<usize>,
    /// Run the vectorizers in the pipelines (default; `WHIZZLER_VECTORIZE=0` disables).
    pub vectorize: bool,
    /// Charge shared inline copies against the caller's footprint budget
    /// (default; `WHIZZLER_NO_INLINE_FOOTPRINT=1` disables).
    pub inline_footprint: bool,
    /// Copies of large shared bodies need a specialization benefit at O3
    /// (default; `WHIZZLER_NO_INLINE_BENEFIT=1` disables).
    pub inline_benefit: bool,
    /// O3's tighter few-site inlining limits (default;
    /// `WHIZZLER_NO_FEW_SITES_LIMIT=1` restores the wider ones).
    pub few_sites_limit: bool,
    /// Alias analysis computes the lower bounds of addresses for every
    /// pass, not only for LICM on a function with a loop pointer
    /// (`WHIZZLER_ALIAS_LB_EAGER=1`, A/B checks).
    pub alias_lb_eager: bool,
    /// Sink the stores every predecessor of a join makes to the same place
    /// into the join (default; `WHIZZLER_NO_STORE_SINK=1` disables).
    pub store_sink: bool,
    /// Merge identical anonymous data (disabled by `WHIZZLER_NO_CONST_MERGE`).
    pub const_merge: bool,
    /// Move every constant test of a block param that only receives
    /// three-way comparisons (`Ordering`s) to its incoming edges, as
    /// compares of their operands (default; `WHIZZLER_NO_THREEWAY_FOLD=1`
    /// disables, see `instcombine::fold_ord_params`).
    pub threeway_fold: bool,
    /// Skip redundant passes across fixpoint boundaries, DCE-only changes
    /// before CSE, and O3's post-loop-opt second scalar cleanup round when
    /// no loop transformation fired (default; `WHIZZLER_NO_ADAPTIVE_PIPE=1`
    /// disables).
    pub adaptive_pipe: bool,
    /// Follow vtables and function pointers through joins, helper
    /// parameters and results (default; `WHIZZLER_NO_DEVIRT=1` disables, see
    /// `devirt` and `ipcp`).
    pub devirt: bool,
    steps: [PipelineStep; PASSES.len()],
}

impl Options {
    pub(crate) fn prints(&self, func: &str) -> bool {
        self.print_func.as_deref().is_none_or(|p| func.contains(p))
    }
}

pub(crate) fn options() -> &'static Options {
    static O: OnceLock<Options> = OnceLock::new();
    O.get_or_init(|| {
        let env = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        let disabled: Vec<String> = env("WHIZZLER_OPT_DISABLE")
            .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
            .unwrap_or_default();
        let steps = std::array::from_fn(|i| {
            let name = PASSES[i].name;
            PipelineStep {
                requirement: Requirement::for_pass(name),
                enabled: !disabled.iter().any(|d| d == name),
                vectorizer: VECTORIZERS.contains(&name),
                shares_alias: alias::SHARING.contains(&name),
                adds_memop: matches!(name, "loop_idiom" | "append_copy"),
                invalidates_flags: name == "instcombine",
                may_drop_loop: matches!(name, "cfg_simplify" | "deadloop" | "unroll" | "loop_idiom" | "loop_vectorize" | "rewalk"),
                idempotent: matches!(name, "dce" | "cfg_simplify" | "sroa" | "instcombine"),
                is_dce: name == "dce",
                is_cse: name == "cse",
                is_compact: name == "compact",
                is_loop_xform: matches!(name, "unroll" | "loop_idiom" | "loop_vectorize" | "runroll"),
                is_ifconv: name == "ifconv",
                is_runroll: name == "runroll",
                is_slp: name == "slp",
                is_cfg_simplify: name == "cfg_simplify",
                is_sroa: name == "sroa",
                is_jump_thread: name == "jump_thread",
                is_memcpyopt: name == "memcpyopt",
                is_dse: name == "dse",
                is_heap2stack: name == "heap2stack",
                is_heapfwd: name == "heapfwd",
                dirties_slots: !matches!(
                    name,
                    "ro_args" | "dse" | "fsched"
                        | "layout" | "compact" | "coiv" | "modiv" | "hoist" | "sink"
                        | "bump" | "rotate" | "branch_dup" | "slp" | "slp_pairs"
                ),
                dirties_thread: !matches!(
                    name,
                    "ro_args" | "dce" | "dse" | "memcpyopt" | "heap2stack" | "heapfwd"
                        | "fsched" | "layout" | "compact" | "hoist" | "sink"
                        | "bump" | "rotate" | "branch_dup" | "slp" | "slp_pairs"
                        | "small_copy" | "slice_cmp"
                ),
                dirties_mem: !matches!(
                    name,
                    "ro_args" | "coiv" | "modiv" | "hoist" | "sink" | "bump" | "rotate"
                        | "branch_dup" | "slp" | "slp_pairs" | "fsched" | "layout"
                        | "compact" | "chain_resumes" | "switch_branches" | "merge_ends"
                        | "merge_tails" | "merge_brif" | "slice_cmp" | "append_copy"
                        | "field_cursor"
                ),
                dirties_heap: !matches!(
                    name,
                    "ro_args" | "dse" | "coiv" | "modiv" | "hoist" | "sink" | "bump" | "rotate"
                        | "branch_dup" | "slp" | "slp_pairs" | "fsched" | "layout"
                        | "compact" | "chain_resumes" | "switch_branches" | "merge_ends"
                        | "merge_tails" | "merge_brif" | "slice_cmp" | "small_copy" | "append_copy"
                        | "field_cursor"
                ),
                reads_attrs: matches!(
                    name,
                    "cse" | "memcpyopt" | "dse" | "heap2stack" | "heapfwd" | "licm"
                        | "append_copy" | "rewalk" | "slp" | "tagphi" | "loop_vectorize" | "cfg_simplify"
                ),
                cfg_preserving: matches!(
                    name,
                    "ro_args" | "dce" | "dse" | "fsched"
                        | "memcpyopt" | "heapfwd" | "eqprop" | "coiv" | "modiv"
                        | "slp" | "slp_pairs" | "hoist" | "sink" | "tagphi"
                        | "sroa" | "instcombine" | "cse" | "licm"
                ),
                cfg_read_first: matches!(
                    name,
                    "cse" | "licm" | "deadloop" | "unroll" | "runroll" | "rotate"
                        | "loop_loads" | "bump" | "hoist" | "sink" | "heap2stack" | "heapfwd"
                        | "memcpyopt" | "slp" | "tagsplit" | "peel" | "rewalk" | "layout"
                ),
                compact_preserving: matches!(name, "layout" | "ro_args"),
                stage_d_kind: match name {
                    "sroa" => 1,
                    "instcombine" => 2,
                    "cse" => 3,
                    "memcpyopt" | "dse" | "heapfwd" => 4,
                    _ => 0,
                },
            }
        });
        Options {
            verify_each: env("WHIZZLER_VERIFY_EACH_PASS").is_some_and(|s| s != "0"),
            disabled,
            print_after: env("WHIZZLER_PRINT_AFTER"),
            print_func: env("WHIZZLER_PRINT_FUNC"),
            time: env("WHIZZLER_OPT_TIME").is_some_and(|s| s != "0"),
            inline_threshold: env("WHIZZLER_INLINE_THRESHOLD").and_then(|s| s.parse().ok()),
            unwind_call_cost: env("WHIZZLER_UNWIND_CALL_COST").and_then(|s| s.parse().ok()),
            xcrate_inline: env("WHIZZLER_XCRATE_INLINE").and_then(|s| s.parse().ok()),
            vectorize: env("WHIZZLER_VECTORIZE").is_none_or(|s| s != "0"),
            inline_footprint: env("WHIZZLER_NO_INLINE_FOOTPRINT").is_none_or(|s| s == "0"),
            inline_benefit: env("WHIZZLER_NO_INLINE_BENEFIT").is_none_or(|s| s == "0"),
            few_sites_limit: env("WHIZZLER_NO_FEW_SITES_LIMIT").is_none_or(|s| s == "0"),
            alias_lb_eager: env("WHIZZLER_ALIAS_LB_EAGER").is_some_and(|s| s != "0"),
            store_sink: env("WHIZZLER_NO_STORE_SINK").is_none_or(|s| s == "0"),
            const_merge: env("WHIZZLER_NO_CONST_MERGE").is_none_or(|s| s == "0"),
            threeway_fold: env("WHIZZLER_NO_THREEWAY_FOLD").is_none_or(|s| s == "0"),
            adaptive_pipe: env("WHIZZLER_NO_ADAPTIVE_PIPE").is_none_or(|s| s == "0"),
            devirt: env("WHIZZLER_NO_DEVIRT").is_none_or(|s| s == "0"),
            steps,
        }
    })
}

static PASS_NANOS: [AtomicU64; PASSES.len()] = [const { AtomicU64::new(0) }; PASSES.len()];
static PASS_RUNS: [AtomicU64; PASSES.len()] = [const { AtomicU64::new(0) }; PASSES.len()];
/// Time and count of the runs that changed nothing (what a cheaper
/// "nothing to do" check could save).
static PASS_IDLE_NANOS: [AtomicU64; PASSES.len()] = [const { AtomicU64::new(0) }; PASSES.len()];
static PASS_IDLE_RUNS: [AtomicU64; PASSES.len()] = [const { AtomicU64::new(0) }; PASSES.len()];
pub(crate) static INLINE_NANOS: AtomicU64 = AtomicU64::new(0);
/// Time in `fnattr`: per-function summaries, and the module-wide solve.
pub(crate) static FNATTR_NANOS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) static PIPELINE_INSTS: AtomicU64 = AtomicU64::new(0);

/// Runs one named pass with the debugging hooks (verify / print / timing).
pub fn run_pass(name: &str, func: &mut Function, cx: &PassCtx) -> bool {
    let opts = options();
    if opts.disabled.iter().any(|d| d == name) {
        return false;
    }
    let idx = pass_index(name);
    let step = opts.steps[idx];
    util::pipe_fast_before_pass(step.cfg_preserving, step.cfg_read_first);
    let changed = run_pass_at(idx, func, cx, opts, true, cx.decls.unwind, cx.decls.unwind);
    util::pipe_fast_after_pass(func, changed, step.cfg_preserving, step.is_compact);
    changed
}

fn pass_index(name: &str) -> usize {
    PASSES.iter().position(|p| p.name == name).unwrap_or_else(|| panic!("unknown pass {name}"))
}

/// Resolve the built-in plans once per process, rather than looking up each
/// pass name for every function.
pub(crate) fn pipeline_indices(level: OptLevel) -> (&'static [usize], &'static [usize]) {
    type Plans = [(Vec<usize>, Vec<usize>); 4];
    static PLANS: OnceLock<Plans> = OnceLock::new();
    let plans = PLANS.get_or_init(|| {
        [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3].map(|level| {
            let indices = |names: &[&str]| names.iter().map(|name| pass_index(name)).collect();
            (indices(pipeline_early(level)), indices(pipeline_late(level)))
        })
    });
    let (early, late) = &plans[level as usize];
    (early, late)
}

/// Passes that copy code to run faster (a loop's first turn, a tag's
/// cases, a branch's tail, inline compares and copies): left out of both
/// halves of the pipeline under `-Copt-level=s`/`z`
/// ([`InlinePolicy::size_level`] above 0), where a smaller binary is the
/// point (wasm32 modules most of all, whose `memcmp`/`memory.copy` are a
/// call or one instruction).
pub const SIZE_SKIPPED: &[&str] = &["peel", "tagsplit", "branch_dup", "slice_cmp", "small_copy"];

/// [`pipeline_early`] or [`pipeline_late`] for a size level: without
/// [`SIZE_SKIPPED`] when it is above 0.
pub fn pipeline_sized(names: &'static [&'static str], size_level: u8) -> Vec<&'static str> {
    names.iter().copied().filter(|n| size_level == 0 || !SIZE_SKIPPED.contains(n)).collect()
}

/// [`pipeline_indices`] for a size level (see [`pipeline_sized`]). On
/// wasm32 (`ptr_32`) a size level above 0 also leaves out the vectorizers
/// ([`VECTORIZERS`]): SIMD128 code is wider than the scalar loop it
/// replaces, and `-Copt-level=s`/`z` modules are sized, not timed.
pub(crate) fn pipeline_indices_sized(level: OptLevel, size_level: u8, ptr_32: bool) -> (&'static [usize], &'static [usize]) {
    if size_level == 0 {
        return pipeline_indices(level);
    }
    type Plans = [[(Vec<usize>, Vec<usize>); 4]; 2];
    static PLANS: OnceLock<Plans> = OnceLock::new();
    let plans = PLANS.get_or_init(|| {
        [false, true].map(|wasm| {
            [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3].map(|level| {
                let indices = |names: &'static [&'static str]| {
                    pipeline_sized(names, 1)
                        .into_iter()
                        .filter(|n| !(wasm && VECTORIZERS.contains(n)))
                        .map(pass_index)
                        .collect()
                };
                (indices(pipeline_early(level)), indices(pipeline_late(level)))
            })
        })
    });
    let (early, late) = &plans[ptr_32 as usize][level as usize];
    (early, late)
}

/// [`run_pass`] of `PASSES[idx]`, known to be enabled.
fn run_pass_at(
    idx: usize,
    func: &mut Function,
    cx: &PassCtx,
    opts: &Options,
    run_body: bool,
    force_invoke_check: bool,
    may_have_invoke: bool,
) -> bool {
    let name = PASSES[idx].name;
    let t0 = opts.time.then(Instant::now);
    let mut changed = run_body && (PASSES[idx].run)(func, cx);
    // Instructions a pass left after an invoking call run on the normal
    // edge only: give them their block, so that the next pass does not
    // take their values for available on the unwind path.
    if (force_invoke_check || (changed && may_have_invoke))
        && whizzler_ir::unwind::has_invoke_tail(func)
        && whizzler_ir::unwind::split_invoke_tails(func)
    {
        util::pipe_fast_mark_cfg_dirty();
        changed = true;
    }
    if let Some(t0) = t0 {
        let ns = t0.elapsed().as_nanos() as u64;
        PASS_NANOS[idx].fetch_add(ns, Ordering::Relaxed);
        PASS_RUNS[idx].fetch_add(1, Ordering::Relaxed);
        if !changed {
            PASS_IDLE_NANOS[idx].fetch_add(ns, Ordering::Relaxed);
            PASS_IDLE_RUNS[idx].fetch_add(1, Ordering::Relaxed);
        }
    }
    if opts.print_after.as_deref().is_some_and(|p| p == name || p == "all") && opts.prints(&func.name) {
        eprintln!("; after {name}\n{}", whizzler_ir::print::function_to_string(func, Some(cx.decls)));
    }
    if opts.verify_each {
        if let Some((b, i, v)) = util::find_aliased_operand(func) {
            panic!("whizzler-opt: pass `{name}` left aliased operand {v} in {i} ({b}) of {}", func.name);
        }
        if let Err(e) = whizzler_ir::verify::verify_function(func, Some(cx.decls)) {
            panic!(
                "whizzler-opt: pass `{name}` produced invalid IR: {e}\n{}",
                whizzler_ir::print::function_to_string(func, Some(cx.decls))
            );
        }
    }
    changed
}

/// Runs a list of passes in order. A pass is skipped when it already ran
/// without changing anything and no pass changed the function since
/// (passes are deterministic, so this is exactly equivalent).
pub fn run_passes(names: &[&str], func: &mut Function, cx: &PassCtx) {
    run_pass_indices(names.iter().map(|name| pass_index(name)), func, cx);
}

pub(crate) fn attrs_pass_mask() -> u64 {
    let opts = options();
    let mut mask = 0u64;
    for (idx, step) in opts.steps.iter().enumerate() {
        if step.reads_attrs {
            mask |= 1u64 << idx;
        }
    }
    mask
}

/// Passes guaranteed clean after the early pipeline. The early cache is
/// keyed by optimization level. Imported `pre_opt` bodies lack that level.
pub(crate) fn early_clean_mask(level: OptLevel, has_invoke: bool, from_cache: bool) -> u64 {
    if level >= OptLevel::O2 {
        let mut mask = 0;
        if from_cache {
            mask |= 1u64 << pass_index("compact");
        }
        if !has_invoke {
            mask |= 1u64 << pass_index("cfg_simplify");
        }
        mask
    } else {
        0
    }
}

pub(crate) fn run_pass_indices(indices: impl IntoIterator<Item = usize>, func: &mut Function, cx: &PassCtx) {
    let opts = options();
    run_pipeline(indices, func, cx, opts, &opts.steps, 0);
}

pub(crate) fn run_pass_indices_with_clean(
    indices: impl IntoIterator<Item = usize>,
    func: &mut Function,
    cx: &PassCtx,
    initial_clean: u64,
) -> u64 {
    let opts = options();
    run_pipeline(indices, func, cx, opts, &opts.steps, initial_clean)
}

fn run_pipeline(
    indices: impl IntoIterator<Item = usize>,
    func: &mut Function,
    cx: &PassCtx,
    opts: &Options,
    steps: &[PipelineStep; PASSES.len()],
    initial_clean: u64,
) -> u64 {
    if opts.time {
        PIPELINE_INSTS.fetch_add(func.num_live_insts() as u64, Ordering::Relaxed);
    }
    let mut epoch = 0u32;
    let mut non_dce_epoch = 0u32;
    let mut cse_clean_non_dce = u32::MAX;
    let mut cfg_epoch = 0u32;
    let mut cfg_clean_epoch = u32::MAX;
    let mut compact_epoch = 0u32;
    let mut compact_clean_epoch = u32::MAX;
    let mut slot_epoch = 0u32;
    let mut slot_clean_epoch = u32::MAX;
    let mut thread_epoch = 0u32;
    let mut thread_clean_epoch = u32::MAX;
    let mut mem_epoch = 0u32;
    let mut memcpyopt_clean_epoch = u32::MAX;
    let mut dse_clean_epoch = u32::MAX;
    let mut heap_epoch = 0u32;
    let mut heap2stack_clean_epoch = u32::MAX;
    let mut heapfwd_clean_epoch = u32::MAX;
    let mut clean_at = [u32::MAX; PASSES.len()];
    let mut noop_at = [u32::MAX; PASSES.len()];
    let mut cached_flags: Option<FuncFlags> = None;
    // wasm32 vectorizes only with `simd128` enabled (`ModuleDecls::wasm_simd`).
    let vectorize = (!cx.decls.ptr_32 || cx.decls.wasm_simd) && VECTORIZE_OVERRIDE.with(|o| o.get()).unwrap_or(opts.vectorize);
    let adaptive = opts.adaptive_pipe;
    if adaptive && initial_clean != 0 {
        let mut bits = initial_clean;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            clean_at[idx] = 0;
            noop_at[idx] = 0;
            if steps[idx].is_cse {
                cse_clean_non_dce = 0;
            }
            if steps[idx].is_cfg_simplify {
                cfg_clean_epoch = 0;
            }
            if steps[idx].is_compact {
                compact_clean_epoch = 0;
            }
            if steps[idx].is_sroa {
                slot_clean_epoch = 0;
            }
            if steps[idx].is_jump_thread {
                thread_clean_epoch = 0;
            }
            if steps[idx].is_memcpyopt {
                memcpyopt_clean_epoch = 0;
            }
            if steps[idx].is_dse {
                dse_clean_epoch = 0;
            }
            if steps[idx].is_heap2stack {
                heap2stack_clean_epoch = 0;
            }
            if steps[idx].is_heapfwd {
                heapfwd_clean_epoch = 0;
            }
        }
    }
    let report_skipped = opts.time || opts.verify_each || opts.print_after.is_some();
    // Incoming IR can still have invoke tails. Once a step checks them,
    // a gated pass cannot create any new ones.
    let mut check_incoming_invoke_tails = cx.decls.unwind;
    let mut in_stage_d = false;
    let mut loop_xform_changed = false;
    let mut ifconv_changed = false;
    let mut stage_d_changed = false;
    // `heap2stack` made a slot of an allocation since the last `sroa`. Its
    // own cleanup runs `sroa` before `instcombine` folds the tests of the
    // allocation's address (`brif`, `nonnull`), which keep the slot in
    // memory: the `sroa` and `instcombine` after the loop transforms are
    // where it is promoted (`Box::new` in a loop's preheader, then a load
    // and a store of the box on every iteration).
    let mut new_slots = false;
    // Alias facts are shared between steps of this pipeline only.
    struct Sharing;
    impl Drop for Sharing {
        fn drop(&mut self) {
            alias::share(false);
        }
    }
    let _sharing = Sharing;
    if func.has_aliases() {
        util::resolve_aliases(func);
    }
    let _pipe_fast = util::pipe_fast_enter(func, true);
    for idx in indices {
        let step = steps[idx];
        if step.is_slp {
            in_stage_d = false;
        }
        let mark_stage_d = step.is_runroll;
        if !vectorize && step.vectorizer {
            if mark_stage_d {
                in_stage_d = true;
            }
            continue;
        }
        if adaptive {
            if in_stage_d && !loop_xform_changed {
                let skip = match step.stage_d_kind {
                    1 => !new_slots,
                    2 => !ifconv_changed && !new_slots,
                    3 => !ifconv_changed && !stage_d_changed,
                    4 => !stage_d_changed,
                    _ => false,
                };
                if skip {
                    continue;
                }
            }
            if step.is_cse && cse_clean_non_dce == non_dce_epoch {
                continue;
            }
            if step.is_cfg_simplify && cfg_clean_epoch == cfg_epoch {
                continue;
            }
            if step.is_compact && compact_clean_epoch == compact_epoch {
                continue;
            }
            if step.is_sroa && slot_clean_epoch == slot_epoch {
                continue;
            }
            if step.is_jump_thread && thread_clean_epoch == thread_epoch {
                continue;
            }
            if step.is_memcpyopt && memcpyopt_clean_epoch == mem_epoch {
                continue;
            }
            if step.is_dse && dse_clean_epoch == mem_epoch {
                continue;
            }
            if step.is_heap2stack && heap2stack_clean_epoch == heap_epoch {
                continue;
            }
            if step.is_heapfwd && heapfwd_clean_epoch == heap_epoch {
                continue;
            }
        }
        if clean_at[idx] == epoch {
            if mark_stage_d {
                in_stage_d = true;
            }
            continue;
        }
        if !step.enabled {
            clean_at[idx] = epoch;
            if mark_stage_d {
                in_stage_d = true;
            }
            continue;
        }
        let run_body = !step.requirement.quick_reject(func, cx) && {
            let flags = step.requirement.needs_flags().then(|| {
                *cached_flags.get_or_insert_with(|| FuncFlags::compute(func, cx))
            });
            step.requirement.met(func, cx, flags)
        };
        if !run_body && !check_incoming_invoke_tails && !report_skipped {
            clean_at[idx] = epoch;
            noop_at[idx] = epoch;
            if mark_stage_d {
                in_stage_d = true;
            }
            continue;
        }
        alias::share(step.shares_alias);
        let made = (func.values.len(), func.insts.len());
        let dce_cfg_sig = if adaptive && step.is_dce && cfg_clean_epoch == cfg_epoch {
            let mut params = 0usize;
            let mut single = 0usize;
            for &b in &func.layout {
                params += func.blocks[b.index()].params.len();
                single += usize::from(func.blocks[b.index()].insts.len() <= 1);
            }
            Some((params, single))
        } else {
            None
        };
        let force_invoke = cx.decls.unwind && check_incoming_invoke_tails;
        let may_have_invoke = cx.decls.unwind && cached_flags.is_none_or(|fl| fl.has(FuncFlags::INVOKE));
        check_incoming_invoke_tails = false;
        util::pipe_fast_before_pass(step.cfg_preserving, step.cfg_read_first);
        let pass_changed = run_pass_at(idx, func, cx, opts, run_body, force_invoke, may_have_invoke);
        util::pipe_fast_after_pass(func, pass_changed, step.cfg_preserving, step.is_compact);
        if pass_changed {
            if step.is_compact {
                // Compacting only renumbers live arenas and drops dead entries;
                // it cannot expose new rewrites for other passes.
                clean_at[idx] = epoch;
                noop_at[idx] = epoch;
                compact_clean_epoch = compact_epoch;
                alias::share(false);
            } else {
                epoch += 1;
                if !step.is_dce {
                    non_dce_epoch += 1;
                    cfg_epoch += 1;
                } else if let Some((params_before, single_before)) = dce_cfg_sig {
                    let mut params = 0usize;
                    let mut single = 0usize;
                    for &b in &func.layout {
                        params += func.blocks[b.index()].params.len();
                        single += usize::from(func.blocks[b.index()].insts.len() <= 1);
                    }
                    if params != params_before || single != single_before {
                        cfg_epoch += 1;
                    }
                } else {
                    cfg_epoch += 1;
                }
                if !step.compact_preserving {
                    compact_epoch += 1;
                }
                if step.dirties_slots {
                    slot_epoch += 1;
                }
                if step.dirties_thread {
                    thread_epoch += 1;
                }
                if step.dirties_mem {
                    mem_epoch += 1;
                }
                if step.dirties_heap {
                    heap_epoch += 1;
                }
                if adaptive && step.idempotent {
                    clean_at[idx] = epoch;
                }
                if step.is_cse {
                    cse_clean_non_dce = non_dce_epoch;
                }
                if step.is_cfg_simplify {
                    cfg_clean_epoch = cfg_epoch;
                }
                if step.is_sroa {
                    slot_clean_epoch = slot_epoch;
                }
                if step.is_loop_xform {
                    loop_xform_changed = true;
                }
                if step.is_ifconv {
                    ifconv_changed = true;
                }
                if step.is_heap2stack && !func.slots.is_empty() {
                    new_slots = true;
                } else if step.is_sroa {
                    new_slots = false;
                }
                if in_stage_d {
                    stage_d_changed = true;
                }
                alias::share(false);
                if step.invalidates_flags {
                    // Devirtualization can expose direct allocator or memcmp calls,
                    // which only happens when a CallIndirect was present.
                    if cached_flags.is_some_and(|fl| fl.has(FuncFlags::CALL_INDIRECT)) {
                        cached_flags = None;
                    }
                } else if let Some(fl) = &mut cached_flags {
                    if step.adds_memop {
                        fl.0 |= FuncFlags::MEMOP | FuncFlags::STORE;
                    }
                    if step.may_drop_loop && fl.has(FuncFlags::LOOP) && (func.layout.len() < 2 || !util::may_have_loops(func)) {
                        fl.0 &= !FuncFlags::LOOP;
                    }
                }
            }
        } else {
            clean_at[idx] = epoch;
            noop_at[idx] = epoch;
            if step.is_cse {
                cse_clean_non_dce = non_dce_epoch;
            }
            if step.is_cfg_simplify {
                cfg_clean_epoch = cfg_epoch;
            }
            if step.is_compact {
                compact_clean_epoch = compact_epoch;
            }
            if step.is_sroa {
                slot_clean_epoch = slot_epoch;
                new_slots = false;
            }
            if step.is_jump_thread {
                thread_clean_epoch = thread_epoch;
            }
            if step.is_memcpyopt {
                memcpyopt_clean_epoch = mem_epoch;
            }
            if step.is_dse {
                dse_clean_epoch = mem_epoch;
            }
            if step.is_heap2stack {
                heap2stack_clean_epoch = heap_epoch;
            }
            if step.is_heapfwd {
                heapfwd_clean_epoch = heap_epoch;
            }
            // (Instructions made and left unused are no reported change.)
            if made != (func.values.len(), func.insts.len()) {
                compact_epoch += 1;
                alias::share(false);
            }
        }
        if mark_stage_d {
            in_stage_d = true;
        }
    }
    let mut out_clean = 0u64;
    if adaptive {
        for (idx, step) in steps.iter().enumerate() {
            if noop_at[idx] == epoch
                || (step.idempotent && clean_at[idx] == epoch)
                || (step.is_cse && cse_clean_non_dce == non_dce_epoch)
                || (step.is_cfg_simplify && cfg_clean_epoch == cfg_epoch)
                || (step.is_compact && compact_clean_epoch == compact_epoch)
                || (step.is_sroa && slot_clean_epoch == slot_epoch)
                || (step.is_jump_thread && thread_clean_epoch == thread_epoch)
                || (step.is_memcpyopt && memcpyopt_clean_epoch == mem_epoch)
                || (step.is_dse && dse_clean_epoch == mem_epoch)
                || (step.is_heap2stack && heap2stack_clean_epoch == heap_epoch)
                || (step.is_heapfwd && heapfwd_clean_epoch == heap_epoch)
            {
                out_clean |= 1u64 << idx;
            }
        }
    } else {
        for (idx, _) in steps.iter().enumerate() {
            if noop_at[idx] == epoch {
                out_clean |= 1u64 << idx;
            }
        }
    }
    out_clean
}

pub fn print_timings() {
    let mut rows: Vec<(String, f64, u64, f64, u64)> = PASSES
        .iter()
        .enumerate()
        .map(|(i, p)| {
            (
                p.name.to_string(),
                PASS_NANOS[i].load(Ordering::Relaxed) as f64 / 1e6,
                PASS_RUNS[i].load(Ordering::Relaxed),
                PASS_IDLE_NANOS[i].load(Ordering::Relaxed) as f64 / 1e6,
                PASS_IDLE_RUNS[i].load(Ordering::Relaxed),
            )
        })
        .collect();
    rows.push(("inline(clone)".into(), INLINE_NANOS.load(Ordering::Relaxed) as f64 / 1e6, 0, 0.0, 0));
    rows.push(("fnattr(func)".into(), FNATTR_NANOS[0].load(Ordering::Relaxed) as f64 / 1e6, 0, 0.0, 0));
    rows.push(("fnattr(solve)".into(), FNATTR_NANOS[1].load(Ordering::Relaxed) as f64 / 1e6, 0, 0.0, 0));
    rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!(
        "whizzler-opt pass timings (cpu ms, summed over threads); pipeline input volume {} insts:",
        PIPELINE_INSTS.load(Ordering::Relaxed)
    );
    for (n, ms, runs, idle_ms, idle_runs) in rows {
        eprintln!("  {n:<14} {ms:>10.2} ms  {runs:>8} runs   unchanged: {idle_ms:>8.2} ms {idle_runs:>8} runs");
    }
}

// ------------------------------------------------------------------ entry points

/// `level`, lowered to the function's own cap ([`Function::opt_cap`]).
pub(crate) fn capped(level: OptLevel, f: &Function) -> OptLevel {
    let cap = match f.opt_cap {
        0 => return level,
        1 => OptLevel::O1,
        2 => OptLevel::O2,
        _ => OptLevel::O3,
    };
    level.min(cap)
}

/// Optimizes a whole module: interprocedural passes (inlining) plus the
/// per-function pipeline on every defined function (in parallel).
pub fn optimize_module(module: &mut Module, level: OptLevel) {
    optimize_module_hooked(module, level, None)
}

/// [`optimize_module`], with a look at the module between inlining and the
/// late pipeline (see [`inline::optimize_module_hooked`]). Not called at O0.
pub fn optimize_module_hooked(module: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>) {
    optimize_module_hooked_for_target(module, level, after_inline, "", InlinePolicy::Default);
}

/// Optimize under `policy`, using the target's register argument limits when
/// outlining a tail call.
pub fn optimize_module_hooked_for_target(module: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>, triple: &str, policy: InlinePolicy) {
    if level == OptLevel::O0 {
        return;
    }
    module.decls.x86_64 = triple.starts_with("x86_64-");
    inline::optimize_module_staged(module, level, after_inline, false, policy);
    if level >= OptLevel::O2 {
        // Apple arm64 already turns these bit steps into a single hardware CRC.
        if triple.starts_with("x86_64") || (triple.starts_with("aarch64") && triple.contains("linux")) {
            crc::run(module, level);
        }
        if module.decls.whole_program && options().const_merge {
            merge_funcs::dedup_anon_data(module);
        }
        cold_outline::run(module);
        if options().verify_each {
            whizzler_ir::verify::verify_module(module).unwrap_or_else(|e| panic!("cold outlining: {e}"));
        }
        // A frameless fast path is a copy of what both halves reach: not
        // under `-Copt-level=s`/`z`, and not on wasm32 (`ptr_32`), where
        // ordinary calls and bulk memory ops need no shadow-stack frame.
        if policy.size_level() == 0 && !module.decls.ptr_32 {
            fastpath::run(module, level, triple.starts_with("x86_64") && triple.contains("-windows-"));
        }
        merge_funcs::run_sized(module, policy.size_level());
        cold_args::run(module);
        sret_promote_and_clean(module, level);
        if options().verify_each {
            whizzler_ir::verify::verify_module(module).unwrap_or_else(|e| panic!("late module optimization: {e}"));
        }
    }
    if module.decls.whole_program && module.decls.unwind {
        fnattr::mark_local_nounwind(module);
    }
    if options().time {
        print_timings();
    }
}

/// Passes run on the functions [`sret_promote`] changed: the callee's
/// private slot and the callers' destination slots become SSA values.
const SRET_CLEANUP: &[&str] = &["sroa", "instcombine", "cse", "dse", "dce", "cfg_simplify", "dce", "layout", "compact"];

/// [`sret_promote::run`] (wasm32 only), then [`SRET_CLEANUP`] on what it changed.
fn sret_promote_and_clean(module: &mut Module, level: OptLevel) {
    let touched = sret_promote::run(module);
    let decls = &module.decls;
    for id in touched {
        if let Some(f) = module.bodies[id.index()].as_mut() {
            let before = f.slots.len();
            run_passes(SRET_CLEANUP, f, &PassCtx { decls, level: capped(level, f), attrs: None });
            if std::env::var_os("WHIZZLER_PRINT_SRET").is_some() {
                eprintln!("sret_promote: {} keeps {} of {before} slots", f.name, f.slots.len());
            }
        }
    }
}

/// The first half of [`optimize_module_hooked`]: inlining and the early
/// pipeline, then `after_inline` sees the module (every body marked
/// `pre_opt`) and nothing else runs. For a library whose native code is
/// only made when a link asks for it: compiling the module the hook saw
/// gives the code [`optimize_module`] would have led to. `level` is not O0.
pub fn optimize_module_early(module: &mut Module, level: OptLevel, after_inline: &mut dyn FnMut(&Module)) {
    debug_assert!(level != OptLevel::O0);
    inline::optimize_module_staged(module, level, Some(after_inline), true, InlinePolicy::Default);
    if options().time {
        print_timings();
    }
}

/// Runs the per-function pipeline on one function.
pub fn optimize_function(func: &mut Function, decls: &ModuleDecls, level: OptLevel) {
    let cx = PassCtx { decls, level, attrs: None };
    let (early, late) = pipeline_indices(level);
    run_pass_indices(early.iter().chain(late).copied(), func, &cx);
}
