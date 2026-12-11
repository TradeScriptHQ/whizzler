//! Glue between `rustc_codegen_ssa`'s CGU scheduler and whizzler.
//!
//! `compile_codegen_unit` runs on rustc's main thread: it lowers every mono
//! item of the CGU from MIR to whizzler IR (needs `TyCtxt`). `codegen` then runs
//! on a worker thread: whizzler optimizes and compiles the IR module to an object
//! file. CGUs are pipelined, so lowering of CGU N+1 overlaps with machine code
//! generation of CGU N.
//!
//! Optimized builds with several CGUs go through rustc's "local ThinLTO"
//! hooks instead (see `crate_wide_opt`): each lowered CGU is handed back
//! unoptimized, `run_thin_lto` links them into one whizzler module, and that
//! module is optimized and compiled with whizzler's own per-function
//! parallelism. Inlining then crosses CGU boundaries like LLVM's ThinLTO.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use rustc_ast::expand::allocator::AllocatorMethod;
use rustc_attr_ir::Linkage as RLinkage;
use rustc_codegen_ssa::back::lto::{SerializedModule, ThinModule, ThinShared};
use rustc_codegen_ssa::back::write::{
    CodegenContext, FatLtoInput, ModuleConfig, SharedEmitter, TargetMachineFactoryFn, ThinLtoInput,
};
use rustc_codegen_ssa::traits::{ExtraBackendMethods, WriteBackendMethods};
use rustc_codegen_ssa::{CompiledModule, ModuleCodegen, ModuleKind};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_errors::DiagCtxt;
use rustc_hash::{FxHashMap, FxHashSet};
use rustc_middle::dep_graph::WorkProduct;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mono::{MonoItem, Visibility};
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{OptLevel, OutputType};
#[cfg(whizzler_rustc_1_102)]
use rustc_session::BorrowedIncrCompSession;
use rustc_session::Session;
use rustc_span::Symbol;

use crate::base::ModuleCx;

/// Whether optimized multi-CGU builds link their CGUs into one module before
/// optimizing (`WHIZZLER_NO_CRATE_OPT=1` keeps CGUs separate). Incremental
/// builds keep CGUs separate: rustc would need serialized modules.
pub(crate) fn crate_wide_opt(incremental: bool) -> bool {
    !incremental && !crate::env_flag("WHIZZLER_NO_CRATE_OPT")
}

/// A lowered CGU handed to `run_thin_lto` (never serialized: rustc only
/// writes these buffers to disk for incremental builds, where the crate-wide
/// mode is off).
pub(crate) struct WhizzlerBuffer(std::sync::Mutex<Option<WhizzlerModule>>);

impl rustc_codegen_ssa::traits::ModuleBufferMethods for WhizzlerBuffer {
    fn data(&self) -> &[u8] {
        &[]
    }
}

/// A lowered CGU waiting for machine code generation.
pub(crate) struct WhizzlerModule {
    module: crate::backend::ir::Module,
    opts: crate::backend::CompileOptions,
    dump_ir: bool,
    /// Functions defined here that only this crate's CGUs can reference
    /// (see [`crate_private`]): once the CGUs are linked into one module
    /// they are local to it.
    crate_private: Vec<String>,
    /// Assembly text (`ModuleCx::asm`).
    asm: Vec<(String, String)>,
    /// Partial linker when rustc will publish the CGU as a standalone object.
    assembly_linker: Option<PathBuf>,
    /// Symbols the assembly names (`ModuleCx::asm_syms`).
    asm_syms: Vec<String>,
    /// The whole-program mode's role (see `crate::lto`).
    lto: &'static crate::lto::Role,
    /// Functions defined here that only Rust code can reference (a
    /// superset of `crate_private`): local once every crate is linked.
    lto_private: Vec<String>,
    /// The module holds the whole crate (its CGUs are linked, or it has
    /// only one).
    whole_crate: bool,
}

impl WhizzlerModule {
    fn new(module: crate::backend::ir::Module, opts: crate::backend::CompileOptions) -> WhizzlerModule {
        WhizzlerModule {
            module,
            opts,
            dump_ir: crate::env_flag("WHIZZLER_DUMP_MODULE"),
            crate_private: Vec::new(),
            asm: Vec::new(),
            asm_syms: Vec::new(),
            assembly_linker: None,
            lto: &crate::lto::Role::None,
            lto_private: Vec::new(),
            whole_crate: false,
        }
    }
}

/// Direct hot-patch lowering & emission called from `whizzlerd`'s `after_analysis`.
/// Lowers only `__whizzler_hp_*` functions and their transitive local/generic callees,
/// skipping full-crate monomorphization, CGU partitioning, coordinator threads,
/// full-crate `.o` emission, and `link`.
///
/// Fails closed: returns `Ok(false)` (falling back to full `rustc` codegen) if inline
/// assembly, naked functions, or unresolvable items are encountered.
pub(crate) fn compile_hotpatch_direct(tcx: TyCtxt<'_>, patch_dir: &str) -> Result<bool, String> {
    use rustc_middle::ty::{Instance, InstanceKind};

    if tcx.dcx().has_errors().is_some() {
        return Err("compilation had errors".to_string());
    }

    let mut roots: Vec<Instance<'_>> = Vec::new();
    for &local_def_id in tcx.mir_keys(()) {
        let def_id = local_def_id.to_def_id();
        let attrs = tcx.codegen_fn_attrs(def_id);
        let Some(sym) = attrs.symbol_name else { continue };
        if !sym.as_str().starts_with("__whizzler_hp_") {
            continue;
        }
        if attrs.flags.contains(CodegenFnAttrFlags::NAKED) {
            return Ok(false);
        }
        roots.push(Instance::mono(tcx, def_id));
    }
    if roots.is_empty() {
        return Ok(true);
    }

    let mut mcx = ModuleCx::new(tcx);
    let mut lowered: FxHashSet<Instance<'_>> = FxHashSet::default();
    let mut worklist: Vec<Instance<'_>> = Vec::new();

    for inst in roots {
        let attrs = tcx.codegen_instance_attrs(inst.def);
        mcx.declare_instance_with_attrs(inst, crate::backend::ir::Linkage::Export, &attrs);
        lowered.insert(inst);
        worklist.push(inst);
    }

    while let Some(inst) = worklist.pop() {
        crate::base::codegen_fn(&mut mcx, inst);
        if !mcx.asm.is_empty() {
            return Ok(false);
        }
        // Check if lowering `inst` referenced any local, generic, or shim callees
        // that must also be defined inside the hot-patch bundle.
        let pending: Vec<(Instance<'_>, crate::backend::ir::FuncId)> = mcx
            .instances
            .iter()
            .filter_map(|(&callee, &fid)| {
                if lowered.contains(&callee) {
                    return None;
                }
                if matches!(callee.def, InstanceKind::Virtual(..)) {
                    return None;
                }
                let def_id = callee.def_id();
                if tcx.is_foreign_item(def_id) {
                    return None;
                }
                let is_local_or_generic = def_id.is_local()
                    || !callee.args.is_empty()
                    || matches!(callee.def, InstanceKind::Shim(_));
                if !is_local_or_generic {
                    return None;
                }
                // Only lower if MIR is actually available for this instance.
                if matches!(callee.def, InstanceKind::Item(_)) && !tcx.is_mir_available(def_id) {
                    return None;
                }
                Some((callee, fid))
            })
            .collect();

        for (callee, fid) in pending {
            let attrs = tcx.codegen_instance_attrs(callee.def);
            if attrs.flags.contains(CodegenFnAttrFlags::NAKED) {
                return Ok(false);
            }
            mcx.module.decls.funcs[fid.index()].linkage = crate::backend::ir::Linkage::Local;
            lowered.insert(callee);
            worklist.push(callee);
        }
    }

    mcx.finalize_constants();
    let opts = compile_options(tcx);
    let crate_name = tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE);
    let cache_path = std::env::temp_dir().join(format!(
        "whizzler-hp-cache-{}-{}-{:?}",
        crate_name,
        opts.triple.replace('/', "_"),
        opts.opt_level
    ));
    whizzler_ir::body_cache::with_body_cache(Some(cache_path), || {
        crate::backend::compile_hotpatch_module(mcx.module, &opts, patch_dir)
    })
    .map_err(|e| e.to_string())?;
    Ok(true)
}

/// The CGUs lowered by [`lower_ahead`], until rustc asks for them.
static LOWERED: std::sync::Mutex<Option<FxHashMap<Symbol, WhizzlerModule>>> = std::sync::Mutex::new(None);

/// Clear per-invocation static state so a resident daemon (`whizzlerd`) can
/// safely run repeated compilations inside one process.
pub(crate) fn reset_state() {
    if let Ok(mut g) = LOWERED.lock() {
        *g = None;
    }
    if let Ok(mut g) = MERGED.lock() {
        g.paths.clear();
        g.helpers.clear();
    }
    if let Ok(mut g) = DEFERRED.lock() {
        *g = None;
    }
    ROLE.reset();
}

/// Lowers every CGU of an optimized crate on rustc's thread pool, before
/// rustc's own scheduler starts.
///
/// That scheduler lowers one CGU per thread of the parallel front-end at
/// once (4 under `whizzler`) and the others one after the other on the main
/// thread, to feed LLVM's workers as they become free. whizzler's workers
/// have nothing to do until the last CGU is lowered: the CGUs of an
/// optimized crate are linked into one module first (`crate_wide_opt`).
/// So the 12 CGUs lowered one by one, of 16, were only waited for. The
/// modules do not depend on the order they are lowered in (the first
/// ones were lowered in parallel already), and they are linked in name
/// order.
///
/// Not for incremental builds (a CGU is a task of the dependency graph
/// there), nor unoptimized ones (each CGU is compiled as soon as it is
/// lowered); `WHIZZLER_NO_LOWER_AHEAD=1` turns it off.
pub(crate) fn lower_ahead(tcx: TyCtxt<'_>) {
    use rustc_data_structures::sync::{IntoDynSyncSend, par_map};
    #[cfg(whizzler_rustc_1_102)]
    let threads = {
        use rustc_session::config::JobsMode;
        let JobsMode::Parallel(threads) = tcx.sess.opts.jobs.frontend else { return };
        threads.get()
    };
    #[cfg(not(whizzler_rustc_1_102))]
    let threads = {
        if !rustc_data_structures::sync::is_dyn_thread_safe() {
            return;
        }
        let parsed = tcx.sess.opts.unstable_opts.threads.as_deref().and_then(|s| s.parse::<usize>().ok());
        let threads = match parsed {
            Some(0) => std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
            Some(n) => n,
            None => 1,
        };
        if threads <= 1 {
            return;
        }
        threads
    };
    if crate::env_flag("WHIZZLER_NO_LOWER_AHEAD")
        || tcx.sess.opts.optimize == OptLevel::No
        || !crate_wide_opt(tcx.sess.opts.incremental.is_some())
        || tcx.dep_graph.is_fully_enabled()
        || tcx.sess.opts.unstable_opts.no_codegen
        || !tcx.sess.opts.output_types.should_codegen()
    {
        return;
    }
    let cgus = tcx.collect_and_partition_mono_items(()).codegen_units;
    // rustc lowers that many in parallel itself.
    if cgus.len() <= threads {
        return;
    }
    let t0 = Instant::now();
    // Largest first: the pool's threads take them in this order.
    let mut order: Vec<_> = cgus.iter().collect();
    order.sort_by_key(|cgu| std::cmp::Reverse(cgu.size_estimate()));
    let names: Vec<Symbol> = order.iter().map(|cgu| cgu.name()).collect();
    let lowered: Vec<(Symbol, IntoDynSyncSend<WhizzlerModule>)> = par_map(names, |name| (name, IntoDynSyncSend(codegen_unit(tcx, name))));
    if crate::env_flag("WHIZZLER_TIME") {
        eprintln!("[whizzler] lowered {} CGUs ahead in {:?}", lowered.len(), t0.elapsed());
    }
    *LOWERED.lock().unwrap() = Some(lowered.into_iter().map(|(name, m)| (name, m.0)).collect());
}

/// The crate's whole-program role, computed once.
pub(crate) fn lto_role(tcx: TyCtxt<'_>) -> &'static crate::lto::Role {
    ROLE.get_or_init(|| crate::lto::role(tcx))
}

static ROLE: crate::PerCompile<crate::lto::Role> = crate::PerCompile::new();

/// Whether an item rustc gave `Hidden` visibility can only be referenced
/// from this crate: rustc's own `can_be_internalized` (it makes such a
/// function internal itself when one CGU holds all its users). Not the
/// symbols the linker resolves across crates: std-internal symbols
/// (allocator, panic handler), externally implementable items, the entry
/// point (called by the `main` wrapper).
fn crate_private<'tcx>(tcx: TyCtxt<'tcx>, instance: rustc_middle::ty::Instance<'tcx>) -> bool {
    use rustc_middle::ty::{InstanceKind, ShimKind};
    let def_id = match instance.def {
        InstanceKind::Item(def_id) | InstanceKind::Shim(ShimKind::DropGlue(def_id, Some(_))) => def_id,
        // Compiler glue, never exported.
        InstanceKind::Shim(
            ShimKind::VTable(..)
            | ShimKind::Reify(..)
            | ShimKind::FnPtr(..)
            | ShimKind::ClosureOnce { .. }
            | ShimKind::DropGlue(..)
            | ShimKind::Clone(..),
        ) => return true,
        _ => return false,
    };
    let attrs = tcx.codegen_fn_attrs(def_id);
    !(attrs.flags.intersects(
        CodegenFnAttrFlags::RUSTC_STD_INTERNAL_SYMBOL
            | CodegenFnAttrFlags::EXTERNALLY_IMPLEMENTABLE_ITEM
            | CodegenFnAttrFlags::OFFLOAD_KERNEL
            | CodegenFnAttrFlags::USED_COMPILER
            | CodegenFnAttrFlags::USED_LINKER,
    ) || attrs.symbol_name.is_some()
        || attrs.linkage.is_some()
        || tcx.is_entrypoint(def_id))
}

fn opt_level(tcx: TyCtxt<'_>) -> crate::backend::OptLevel {
    if let Ok(v) = std::env::var("WHIZZLER_OPT") {
        return match v.as_str() {
            "0" => crate::backend::OptLevel::O0,
            "1" => crate::backend::OptLevel::O1,
            "2" => crate::backend::OptLevel::O2,
            _ => crate::backend::OptLevel::O3,
        };
    }
    match tcx.sess.opts.optimize {
        OptLevel::No => crate::backend::OptLevel::O0,
        OptLevel::Less => crate::backend::OptLevel::O1,
        OptLevel::More | OptLevel::Size | OptLevel::SizeMin => crate::backend::OptLevel::O2,
        OptLevel::Aggressive => crate::backend::OptLevel::O3,
    }
}

/// `-Copt-level=s` and `z` run the O2 pipeline with the inlining limits
/// of [`crate::backend::InlinePolicy::Size`] and `MinSize`
/// (`WHIZZLER_OPT` set: the level it names, for speed).
fn size_policy(tcx: TyCtxt<'_>) -> crate::backend::InlinePolicy {
    match tcx.sess.opts.optimize {
        _ if std::env::var_os("WHIZZLER_OPT").is_some() => crate::backend::InlinePolicy::Default,
        OptLevel::Size => crate::backend::InlinePolicy::Size,
        OptLevel::SizeMin => crate::backend::InlinePolicy::MinSize,
        _ => crate::backend::InlinePolicy::Default,
    }
}

pub(crate) fn compile_options(tcx: TyCtxt<'_>) -> crate::backend::CompileOptions {
    crate::backend::CompileOptions {
        triple: rustc_codegen_ssa::back::versioned_llvm_target(tcx.sess).into_owned(),
        opt_level: opt_level(tcx),
        verify: cfg!(debug_assertions) || crate::env_flag("WHIZZLER_VERIFY"),
        // rustc already runs one worker per CGU; keep per-module work on this thread.
        threads: 1,
        function_sections: tcx.sess.opts.unstable_opts.function_sections.unwrap_or(tcx.sess.target.function_sections),
        import_redirects: allocator_redirects(tcx),
        private_statics: Vec::new(),
        inline_policy: size_policy(tcx),
        system_alloc: system_alloc(tcx),
        tls: tls_options(tcx),
    }
}

/// Thread-local models of this output, from rustc's PIE level and `dso_local` rules (`codegen_llvm` context.rs, mono_item.rs).
fn tls_options(tcx: TyCtxt<'_>) -> crate::backend::TlsOptions {
    use rustc_target::spec::{RelocModel, TlsModel as R};
    use crate::backend::TlsModel;
    let all_exe = tcx.crate_types().iter().all(|&t| t == rustc_structures::CrateType::Executable);
    let reloc = tcx.sess.relocation_model();
    let model = match tcx.sess.tls_model() {
        R::GeneralDynamic | R::Emulated => TlsModel::GeneralDynamic,
        R::LocalDynamic => TlsModel::LocalDynamic,
        R::InitialExec => TlsModel::InitialExec,
        R::LocalExec => TlsModel::LocalExec,
    };
    crate::backend::TlsOptions { shared: reloc == RelocModel::Pic && !all_exe, local_definitions: all_exe || reloc == RelocModel::Pie, model }
}

/// Does std's `System` allocator end in `malloc`/`free`/`realloc` for
/// alignments up to 16 on this target (`library/std/src/sys/alloc/unix.rs`)?
/// Only enabled where it is tested: 64-bit Apple targets linking `std`, whose
/// `malloc` aligns every block to 16 bytes (`malloc(3)`), whatever its size.
pub(crate) fn system_malloc_fast_path(tcx: TyCtxt<'_>) -> bool {
    let t = &tcx.sess.target;
    t.is_like_darwin
        && t.pointer_width == 64
        && tcx.crates(()).iter().any(|&c| tcx.crate_name(c) == rustc_span::sym::std)
        && !crate::env_flag("WHIZZLER_NO_ALLOC_FAST_PATH")
}

/// Use the process heap only for the ordinary allocator supplied by std.
pub(crate) fn windows_heap_shim(tcx: TyCtxt<'_>) -> bool {
    crate::is_win64(&tcx.sess.target)
        && tcx.crate_types() == [rustc_structures::CrateType::Executable]
        && tcx.allocator_kind(()) == Some(rustc_ast::expand::allocator::AllocatorKind::Default)
        && tcx.crates(()).iter().any(|&c| tcx.crate_name(c) == rustc_span::sym::std)
        && !crate::env_flag("WHIZZLER_NO_ALLOC_FAST_PATH")
}

/// The names of `__rust_alloc`, `__rust_dealloc` and `__rust_realloc` when
/// they end in std's `System` allocator (see `allocator_redirects`) and
/// that has a `malloc` fast path: it is then called directly, as LTO
/// inlines `__rdl_alloc` into its callers.
fn system_alloc(tcx: TyCtxt<'_>) -> Option<crate::backend::SystemAlloc> {
    use rustc_ast::expand::allocator::global_fn_name;
    use rustc_span::sym;
    use rustc_symbol_mangling::mangle_internal_symbol;
    // On glibc/musl targets preserve std's size >= alignment test, including
    // when a different malloc is interposed. An alignment of one always
    // passes because the allocation contract requires nonzero size.
    let malloc_align = if system_malloc_fast_path(tcx) {
        16
    } else if matches!(
        tcx.sess.target.llvm_target.as_ref(),
        "aarch64-unknown-linux-gnu"
            | "x86_64-unknown-linux-gnu"
            | "aarch64-unknown-linux-musl"
            | "x86_64-unknown-linux-musl"
    )
        && !crate::env_flag("WHIZZLER_NO_ALLOC_FAST_PATH")
        && tcx.crates(()).iter().any(|&c| tcx.crate_name(c) == sym::std)
    {
        1
    } else {
        return None;
    };
    if allocator_redirects(tcx).is_empty() {
        return None;
    }
    Some(crate::backend::SystemAlloc {
        names: [sym::alloc, sym::dealloc, sym::realloc].map(|m| mangle_internal_symbol(tcx, &global_fn_name(m))),
        malloc_align,
    })
}

/// With the default allocator, the shim this crate is linked with defines
/// `__rust_alloc` and friends as jumps to std's `__rdl_alloc`...: the
/// crate's own calls go there directly (what LTO makes of the shim), one
/// taken branch less per allocation and per free. Only known where the
/// shim is generated (an executable); libraries keep calling the shim.
fn allocator_redirects(tcx: TyCtxt<'_>) -> Vec<(String, String)> {
    use rustc_ast::expand::allocator::{ALLOCATOR_METHODS, AllocatorKind, default_fn_name, global_fn_name};
    use rustc_symbol_mangling::mangle_internal_symbol;
    if crate::env_flag("WHIZZLER_NO_ALLOC_REDIRECT") || windows_heap_shim(tcx)
        || tcx.allocator_kind(()) != Some(AllocatorKind::Default)
        || tcx.crate_types().iter().any(|t| *t != rustc_structures::CrateType::Executable)
    {
        return Vec::new();
    }
    ALLOCATOR_METHODS
        .iter()
        .map(|m| (mangle_internal_symbol(tcx, &global_fn_name(m.name)), mangle_internal_symbol(tcx, &default_fn_name(m.name))))
        .collect()
}

pub(crate) fn linkage_for(linkage: RLinkage, visibility: Visibility, is_compiler_builtins: bool) -> crate::backend::ir::Linkage {
    use crate::backend::ir::Linkage;
    match (linkage, visibility) {
        (RLinkage::External, Visibility::Default) if is_compiler_builtins => Linkage::Hidden,
        (RLinkage::External, Visibility::Default | Visibility::Protected) => Linkage::Export,
        (RLinkage::External, Visibility::Hidden) => Linkage::Hidden,
        (RLinkage::Internal, _) => Linkage::Local,
        (RLinkage::WeakAny | RLinkage::WeakODR | RLinkage::LinkOnceAny | RLinkage::LinkOnceODR, Visibility::Hidden) => {
            Linkage::Hidden
        }
        (RLinkage::WeakAny | RLinkage::WeakODR | RLinkage::LinkOnceAny | RLinkage::LinkOnceODR, _) => Linkage::Weak,
        (l, v) => panic!("unsupported linkage {l:?} / visibility {v:?}"),
    }
}

fn codegen_unit(tcx: TyCtxt<'_>, cgu_name: Symbol) -> WhizzlerModule {
    let cgu = tcx.codegen_unit(cgu_name);
    let mono_items = cgu.items_in_deterministic_order(tcx);
    let mut mcx = ModuleCx::new(tcx);
    mcx.reserve_mono_items(mono_items.len());
    if let Some(dbg) = mcx.module.decls.debug.as_mut() {
        dbg.name = format!("{}.{}", dbg.name, cgu_name);
    }
    let is_compiler_builtins = tcx.is_compiler_builtins(rustc_hir::def_id::LOCAL_CRATE);
    let mut private: Vec<String> = Vec::new();
    let mut lto_private: Vec<String> = Vec::new();
    let lto = lto_role(tcx);
    let mut is_naked: Vec<bool> = vec![false; mono_items.len()];

    // Declare all functions of this CGU with their final linkage first so
    // calls between them are direct and local.
    for (idx, &(item, data)) in mono_items.iter().enumerate() {
        if let MonoItem::Fn(instance) = item {
            let attrs = tcx.codegen_instance_attrs(instance.def);
            // A naked function is defined by the module's assembly.
            if attrs.flags.contains(CodegenFnAttrFlags::NAKED) {
                is_naked[idx] = true;
                mcx.declare_instance_with_attrs(instance, crate::backend::ir::Linkage::Import, &attrs);
                continue;
            }
            let linkage = linkage_for(data.linkage, data.visibility, is_compiler_builtins);
            let id = mcx.declare_instance_with_attrs(instance, linkage, &attrs);
            if data.linkage == RLinkage::External && !is_compiler_builtins
                && (data.visibility == Visibility::Hidden || !matches!(lto, crate::lto::Role::None))
                && crate_private(tcx, instance)
            {
                let name = &mcx.module.decls.func(id).name;
                if data.visibility == Visibility::Hidden {
                    private.push(name.clone());
                }
                if !matches!(lto, crate::lto::Role::None) {
                    lto_private.push(name.clone());
                }
            }
        }
    }

    for (idx, (item, data)) in mono_items.into_iter().enumerate() {
        match item {
            MonoItem::Fn(instance) if is_naked[idx] => {
                crate::asm::codegen_naked_fn(&mut mcx, instance, data.linkage, data.visibility)
            }
            MonoItem::Fn(instance) => crate::base::codegen_fn(&mut mcx, instance),
            MonoItem::Static(def_id) => {
                crate::constant::codegen_static(&mut mcx, def_id);
                // Statics only this crate names: the whole-program step
                // makes read-only those nothing writes, and on Win64 local.
                if !matches!(lto, crate::lto::Role::None) && !is_compiler_builtins
                    && tcx.sess.opts.cg.link_dead_code != Some(true)
                    && def_id.as_local().is_some_and(|id| !tcx.effective_visibilities(()).is_exported(id))
                    && matches!(data.linkage, RLinkage::Internal | RLinkage::External)
                {
                    let instance = rustc_middle::ty::Instance::mono(tcx, def_id);
                    let attrs = tcx.codegen_fn_attrs(def_id);
                    if attrs.link_section.is_none() && !attrs.flags.contains(CodegenFnAttrFlags::THREAD_LOCAL)
                        && crate_private(tcx, instance)
                    {
                        let name = crate::instance_symbol_name(tcx, instance);
                        lto_private.push(name.to_owned());
                        let cell = format!("__imp_{name}");
                        if mcx.module.decls.data_by_name(&cell).is_some_and(|id| mcx.module.decls.data(id).linkage != crate::backend::ir::Linkage::Import) {
                            lto_private.push(cell);
                        }
                    }
                }
            }
            MonoItem::GlobalAsm(item_id) => crate::asm::codegen_global_asm(&mut mcx, item_id),
        }
    }
    crate::shims::maybe_create_entry_wrapper(&mut mcx, cgu.is_primary());
    mcx.finalize_constants();
    // What the assembly names is referenced from another object.
    for name in &mcx.asm_syms {
        use crate::backend::ir::Linkage;
        let decls = &mut mcx.module.decls;
        if let Some(f) = decls.func_by_name(name) && decls.func(f).linkage == Linkage::Local {
            decls.funcs[f.index()].linkage = Linkage::Hidden;
        }
        if let Some(d) = decls.data_by_name(name) && decls.data(d).linkage == Linkage::Local {
            decls.datas[d.index()].linkage = Linkage::Hidden;
        }
    }

    let whole_crate = tcx.collect_and_partition_mono_items(()).codegen_units.len() == 1;
    let mut m = WhizzlerModule::new(mcx.module, compile_options(tcx));
    m.asm = std::mem::take(&mut mcx.asm);
    m.asm_syms = std::mem::take(&mut mcx.asm_syms);
    if !m.asm.is_empty() && tcx.sess.opts.output_types.contains_key(&OutputType::Object) {
        use rustc_target::spec::BinaryFormat;
        m.assembly_linker = match tcx.sess.target.binary_format {
            BinaryFormat::Elf => {
                let name = format!("rust-lld{}", std::env::consts::EXE_SUFFIX);
                Some(tcx.sess.get_tools_search_paths(false).iter().map(|p| p.join(&name))
                    .find(|p| p.is_file()).unwrap_or_else(|| PathBuf::from(name)))
            }
            BinaryFormat::Coff if tcx.sess.target.llvm_target == "x86_64-pc-windows-gnu" => {
                Some(std::env::var_os("CC").unwrap_or_else(|| "gcc".into()).into())
            }
            BinaryFormat::Coff if tcx.sess.target.llvm_target == "x86_64-pc-windows-msvc" => {
                tcx.dcx().fatal("whizzler cannot combine the separate assembly object for x86_64-pc-windows-msvc with --emit=obj");
            }
            BinaryFormat::MachO => Some(std::env::var_os("CC").unwrap_or_else(|| "cc".into()).into()),
            _ => None,
        };
    }
    m.crate_private = private;
    m.lto = lto;
    m.lto_private = lto_private;
    m.whole_crate = whole_crate;
    m
}


/// Strip a 16-hex-char crate disambiguator/SVH segment from a CGU name
/// (e.g. `whizzle_desktop.7e852a542bbab59e-cgu.00` -> `whizzle_desktop-cgu.00`)
/// so per-function `body_cache` snapshots remain findable across edits that
/// change the crate hash. Soundness is preserved because every restored
/// function is verified against its full cryptographic `blake3` key.
fn body_cache_unit_name(name: &str) -> std::borrow::Cow<'_, str> {
    if let Some((prefix, rest)) = name.split_once('.')
        && let Some((hash, suffix)) = rest.split_once('-')
        && hash.len() == 16
        && hash.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return std::borrow::Cow::Owned(format!("{prefix}-{suffix}"));
    }
    std::borrow::Cow::Borrowed(name)
}

fn level_number(l: crate::backend::OptLevel) -> u8 {
    match l {
        crate::backend::OptLevel::O0 => 0,
        crate::backend::OptLevel::O1 => 1,
        crate::backend::OptLevel::O2 => 2,
        crate::backend::OptLevel::O3 => 3,
    }
}

/// Whether a library's module is written for the whole-program mode before
/// the optimizer runs (see `whole_program`).
fn emit_unoptimized_for_lto(module: &WhizzlerModule) -> bool {
    matches!(module.opts.opt_level, crate::backend::OptLevel::O0) || crate::env_flag("WHIZZLER_LTO_RAW")
}

/// Where the store keeps the object of this module's whole-program step
/// (see `crate::lto`), and the hint to leave with it: for an executable
/// about to link its dependencies' modules, in a build that has a cache.
/// The key is everything the step reads: the dependencies' modules (their
/// bytes), this module as the sidecars print one, the names the step makes
/// local or keeps, the assembly, the options, and the identity of rustc
/// and of the plugin (`__WHIZZLER_LTO_CACHE_ID`).
fn whole_program_cache(module: &WhizzlerModule, name: &str) -> Option<(PathBuf, PathBuf)> {
    let crate::lto::Role::Link { paths, .. } = module.lto else { return None };
    if !module.whole_crate || module.dump_ir {
        return None;
    }
    crate::lto::cache_root()?;
    let t = Instant::now();
    let deps = crate::lto::deps_key(paths)?;
    let id = std::env::var_os("__WHIZZLER_LTO_CACHE_ID")?;
    let lto = std::env::var_os("WHIZZLER_LTO").unwrap_or_default();
    let key = whole_program_key(module, name, id.as_encoded_bytes(), lto.as_encoded_bytes())?;
    let found = crate::lto::cache_paths(&deps, &key, crate::lto::cache_generation_hint());
    if crate::env_flag("WHIZZLER_TIME") {
        eprintln!("[whizzler] {name}: whole-program key in {:?}", t.elapsed());
    }
    found
}

/// The part of [`whole_program_cache`]'s key that is not the dependencies'
/// modules: `cache_id` is the compiler's identity, `lto` the mode's
/// setting. A dylib's export contract is in it: the same module internalizes
/// differently under another contract, and an executable not at all alike.
fn whole_program_key(module: &WhizzlerModule, name: &str, cache_id: &[u8], lto: &[u8]) -> Option<String> {
    let crate::lto::Role::Link { localize_statics, exports, .. } = module.lto else { return None };
    let mut k = crate::lto::Key::new();
    k.field(b"whizzler-whole-program 1");
    k.field(cache_id);
    k.field(lto);
    k.field(name.as_bytes());
    k.field(&[u8::from(*localize_statics)]);
    // (Nothing for an executable: its keys stay what they were.)
    if let Some(exports) = exports {
        exports.key_into(&mut k);
    }
    let o = &module.opts;
    k.field(format!("{:?}", (&o.triple, level_number(o.opt_level), o.verify, o.function_sections, &o.import_redirects, &o.system_alloc, o.inline_policy, o.tls)).as_bytes());
    for list in [&module.crate_private, &module.lto_private, &module.asm_syms] {
        k.field(&(list.len() as u64).to_le_bytes());
        for n in list {
            k.field(n.as_bytes());
        }
    }
    k.field(&(module.asm.len() as u64).to_le_bytes());
    for (sym, text) in &module.asm {
        k.field(sym.as_bytes());
        k.field(text.as_bytes());
    }
    let own_digest = whizzler_ir::body_cache::module_digest(&module.module, "whizzler-whole-program-own 1")?;
    k.field(&own_digest);
    Some(k.hex())
}

struct MergedModules {
    paths: Vec<PathBuf>,
    helpers: Vec<&'static crate::lto::AssemblyHelper>,
}

static MERGED: std::sync::Mutex<MergedModules> = std::sync::Mutex::new(MergedModules { paths: Vec::new(), helpers: Vec::new() });

/// The modules (`.whizzler-lto` paths) of [`MERGED`].
pub(crate) fn merged_lto_module_paths() -> Vec<PathBuf> {
    MERGED.lock().unwrap().paths.clone()
}

fn remember_merged(paths: &[PathBuf], helpers: &'static [crate::lto::AssemblyHelper]) {
    let mut merged = MERGED.lock().unwrap();
    for helper in helpers {
        if paths.contains(&helper.module) && !merged.paths.contains(&helper.module) {
            merged.helpers.push(helper);
        }
    }
    merged.paths.extend_from_slice(paths);
}

pub(crate) fn lto_assembly_objects(outputs: &rustc_session::config::OutputFilenames) -> Result<Vec<CompiledModule>, String> {
    let helpers = std::mem::take(&mut MERGED.lock().unwrap().helpers);
    helpers.into_iter().enumerate().map(|(i, helper)| {
        let name = format!("whizzler-lto-asm.{i}");
        let object = outputs.temp_path_for_cgu(OutputType::Object, &name);
        std::fs::write(&object, &helper.bytes).map_err(|e| format!("cannot write {}: {e}", object.display()))?;
        Ok(CompiledModule {
            name,
            kind: ModuleKind::Regular,
            object: None,
            global_asm_object: Some(object),
            dwarf_object: None,
            bytecode: None,
            assembly: None,
            llvm_ir: None,
        })
    }).collect()
}

/// What [`deferred_objects`] needs, found while the `TyCtxt` is there.
static DEFERRED: std::sync::Mutex<Option<(Vec<(String, PathBuf)>, crate::backend::CompileOptions)>> = std::sync::Mutex::new(None);

/// Notes the dependencies whose rlibs carry no native code (see
/// `crate::lto`, "libraries without native code").
pub(crate) fn note_deferred_deps(tcx: TyCtxt<'_>) {
    let deps = crate::lto::deferred_deps(tcx);
    if !deps.is_empty() {
        *DEFERRED.lock().unwrap() = Some((deps, compile_options(tcx)));
    }
}

/// The objects of the dependencies whose rlibs carry no native code and
/// that the whole-program step did not link: compiled from their modules
/// (or taken from an earlier link's), to be linked as this crate's own.
pub(crate) fn deferred_objects(outputs: &rustc_session::config::OutputFilenames) -> Result<Vec<CompiledModule>, String> {
    let Some((deps, opts)) = DEFERRED.lock().unwrap().take() else { return Ok(Vec::new()) };
    let merged = std::mem::take(&mut MERGED.lock().unwrap().paths);
    let todo: Vec<(String, PathBuf, PathBuf)> = deps
        .into_iter()
        .filter(|(_, module)| !merged.contains(module))
        .enumerate()
        .map(|(i, (krate, module))| {
            let object = outputs.temp_path_for_cgu(OutputType::Object, &format!("whizzler-deferred.{krate}.{i}"));
            (krate, module, object)
        })
        .collect();
    if todo.is_empty() {
        return Ok(Vec::new());
    }
    let t0 = Instant::now();
    // A few modules at once (most are small, and a large one fans out per
    // function by itself); the ones another process is compiling (see
    // `lto::native_object`) come last, when it has likely finished.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let later: std::sync::Mutex<Vec<usize>> = Default::default();
    let failed: std::sync::Mutex<Option<String>> = Default::default();
    let config = std::env::var_os("__WHIZZLER_CONFIG_ID");
    let one = |i: usize, wait: bool| {
        let (krate, module, object) = &todo[i];
        let t = Instant::now();
        match crate::lto::native_object(module, &opts, object, wait, config.as_deref()) {
            Ok(true) => {
                if crate::env_flag("WHIZZLER_TIME") {
                    eprintln!("[whizzler] native code of `{krate}` from {} in {:?}", module.display(), t.elapsed());
                }
            }
            Ok(false) => later.lock().unwrap().push(i),
            Err(e) => {
                failed.lock().unwrap().get_or_insert(e);
            }
        }
    };
    // All of them, and the threads of the modules they compile, are within
    // what this rustc was given.
    crate::backend::ir::threads::run(4.min(todo.len()), || {
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= todo.len() || failed.lock().unwrap().is_some() {
                break;
            }
            one(i, false);
        }
    });
    for i in std::mem::take(&mut *later.lock().unwrap()) {
        one(i, true);
    }
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    if crate::env_flag("WHIZZLER_TIME") {
        eprintln!("[whizzler] native code of {} dependencies in {:?}", todo.len(), t0.elapsed());
    }
    Ok(todo
        .into_iter()
        .enumerate()
        .map(|(i, (krate, _, object))| CompiledModule {
            name: format!("whizzler-deferred.{krate}.{i}"),
            kind: ModuleKind::Regular,
            object: Some(object),
            global_asm_object: None,
            dwarf_object: None,
            bytecode: None,
            assembly: None,
            llvm_ir: None,
        })
        .collect())
}

/// The whole-program step (see `crate::lto`) of a whole-crate module.
fn whole_program(module: &mut WhizzlerModule, name: &str, cache: &mut Option<(PathBuf, PathBuf)>) -> Result<(), String> {
    use crate::backend::ir::Linkage;
    if !module.whole_crate {
        return Ok(());
    }
    let t0 = Instant::now();
    match module.lto {
        crate::lto::Role::None => {}
        // Written by `emit_module`, once the module went through inlining
        // and the early pipeline; as it is here when the optimizer will not
        // run, or (`WHIZZLER_LTO_RAW=1`) to compare with the executable doing
        // all of the work.
        crate::lto::Role::Write(path) => {
            if emit_unoptimized_for_lto(module) {
                crate::lto::write_sidecar_module(path, &module.module, &module.lto_private, &module.asm_syms, level_number(module.opts.opt_level))?;
                if crate::env_flag("WHIZZLER_TIME") {
                    eprintln!("[whizzler] {name}: wrote LTO module {} in {:?}", path.display(), t0.elapsed());
                }
            }
        }
        crate::lto::Role::Link { paths, helpers, localize_statics, exports } => {
            // Debugging aid (with WHIZZLER_LTO_NO_INTERNALIZE=1): link only the
            // dependencies whose path contains one of these words.
            let only: Option<Vec<String>> = std::env::var("WHIZZLER_LTO_ONLY").ok().map(|v| v.split(',').map(str::to_string).collect());
            let paths: Vec<_> = paths.iter().filter(|p| only.as_ref().is_none_or(|o| o.iter().any(|w| p.to_string_lossy().contains(w.as_str())))).cloned().collect();
            // A module this plugin cannot read (written by another version,
            // into a target directory cargo considers up to date): when the
            // mode was not asked for by name, the executable is linked the
            // usual way, from the objects the rlibs always carry.
            // What the executable's own code names is what it can reach
            // of the dependencies; a dylib's export contract, what other
            // images can (the walk's roots, and so in the key of the
            // pruned selection, see `lto::pruned::root_key`).
            let decls = &module.module.decls;
            let mut own = decls.funcs.iter().map(|d| d.name.as_str())
                .chain(decls.datas.iter().map(|d| d.name.as_str()))
                .chain(module.asm_syms.iter().map(String::as_str))
                .chain(exports.iter().flat_map(|e| e.names()).map(String::as_str));
            let (loaded, actual_key) = match crate::lto::take_or_read(&paths, &mut own) {
                Ok(loaded) => loaded,
                Err(e) if crate::lto::lenient() => {
                    if crate::env_flag("WHIZZLER_TIME") {
                        eprintln!("[whizzler] {name}: no whole-program step: {e}");
                    }
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            // A hint may have predicted an object that disappeared or failed
            // validation. Only publish under the generation actually compiled.
            if let Some((object, _)) = cache
                && object.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()) != actual_key.as_deref()
            {
                *cache = None;
            }
            let t1 = t0.elapsed();
            let private_cap = module.lto_private.len() + loaded.iter().map(|l| l.private.len()).sum::<usize>();
            let asm_cap = module.asm_syms.len() + loaded.iter().map(|l| l.asm_syms.len()).sum::<usize>();
            let mut private = FxHashSet::with_capacity_and_hasher(private_cap, Default::default());
            private.extend(module.lto_private.drain(..));
            let mut asm_syms = FxHashSet::with_capacity_and_hasher(asm_cap, Default::default());
            asm_syms.extend(module.asm_syms.iter().cloned());
            let own = std::mem::take(&mut module.module);
            let mut parts = Vec::with_capacity(1 + loaded.len());
            parts.push(own);
            let level = level_number(module.opts.opt_level);
            for mut l in loaded {
                // Each crate keeps its own level (the whizzler-built std is
                // compiled at O2).
                if l.level < level {
                    for b in l.module.bodies.iter_mut().flatten() {
                        b.opt_cap = l.level;
                    }
                }
                private.extend(l.private);
                asm_syms.extend(l.asm_syms);
                parts.push(l.module);
            }
            let n = parts.len();
            let mut m = crate::backend::ir::try_merge_modules(parts)?;
            if !crate::env_flag("WHIZZLER_NO_CONST_MERGE") {
                crate::backend::ir::merge_identical_consts(&mut m);
            }
            let mut internalized = 0;
            // (Read once: the lookup was 2% of this step for carnet's bench.)
            let internalize = !crate::env_flag("WHIZZLER_LTO_NO_INTERNALIZE");
            let exports = exports.as_ref();
            for (i, d) in m.decls.funcs.iter_mut().enumerate() {
                if internalize && matches!(d.linkage, Linkage::Hidden | Linkage::Export)
                    && m.bodies.get(i).is_some_and(|b| b.is_some())
                    && crate::lto::internalizable(&d.name, &private, &asm_syms, exports)
                {
                    d.linkage = Linkage::Local;
                    internalized += 1;
                }
            }
            // Rust statics and MinGW's companion import cells have the
            // same closed set of users once the Rust modules are linked.
            if internalize && *localize_statics && only.is_none() {
                for d in &m.decls.datas {
                    if matches!(d.linkage, Linkage::Hidden | Linkage::Export)
                        && crate::lto::internalizable(&d.name, &private, &asm_syms, exports)
                    {
                        module.opts.private_statics.push(d.name.clone());
                    }
                }
            }
            // (Not with `WHIZZLER_LTO_ONLY`: the dependencies left out may
            // write them.)
            let frozen = if internalize && only.is_none() {
                crate::lto::freeze_unwritten_statics(&mut m, &private, &asm_syms, exports)
            } else {
                0
            };
            m.decls.whole_program = true;
            remember_merged(&paths, helpers);
            module.module = m;
            module.opts.threads = 0;
            if crate::env_flag("WHIZZLER_TIME") {
                let kind = exports.map_or(String::new(), |e| format!(", dylib exporting {}", e.names().len()));
                eprintln!(
                    "[whizzler] {name}: whole program of {n} crates ({} fns, {internalized} made local, {frozen} statics read-only{kind}): read {t1:?}, linked {:?}",
                    module.module.defined_funcs().count(),
                    t0.elapsed()
                );
            }
        }
    }
    Ok(())
}

/// MinGW binutils cannot open paths beyond MAX_PATH, even when Rust can.
/// Keep Cargo's artifact names and working directory (used by .include), but
/// hand the tools short temporary filenames when a codegen unit needs them.
fn run_object_tool(
    cmd: &mut std::process::Command,
    inputs: &[&Path],
    output: &Path,
) -> std::io::Result<std::process::Output> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let long_path = |p: &Path| std::path::absolute(p).is_ok_and(|abs| abs.as_os_str().encode_wide().count() >= 260);
        if long_path(output) || inputs.iter().any(|p| long_path(p)) {
            let dir = rustc_fs_util::TempDirBuilder::new().prefix("whizzler-asm").tempdir_in(std::env::temp_dir())?;
            let staged = dir.path().join("out.o");
            cmd.arg("-o").arg(&staged);
            for (i, input) in inputs.iter().enumerate() {
                let mut file = dir.path().join(i.to_string());
                if let Some(ext) = input.extension() {
                    file.set_extension(ext);
                }
                std::fs::copy(input, &file)?;
                cmd.arg(file);
            }
            let result = cmd.output()?;
            if result.status.success() {
                std::fs::copy(staged, output)?;
            }
            return Ok(result);
        }
    }
    cmd.arg("-o").arg(output).args(inputs).output()
}

pub(crate) fn assembler_command(triple: &str, cc: Option<OsString>) -> Command {
    let msvc = triple == "x86_64-pc-windows-msvc";
    let target_apple = triple.contains("apple");
    // Clang must produce COFF for MSVC even when the host uses ELF.
    // Apple targets and macOS's default `cc` are also clang and take `-target`.
    let (program, target_flag) = match cc {
        Some(cc) => (cc, msvc || target_apple),
        None if msvc => ("clang".into(), true),
        None => match (!target_apple).then(|| cross_assembler(triple)).flatten() {
            Some(found) => found,
            None if cfg!(all(windows, target_env = "msvc")) => ("clang".into(), target_apple),
            None if cfg!(windows) => ("gcc".into(), target_apple),
            None => ("cc".into(), cfg!(target_vendor = "apple") || target_apple),
        },
    };
    let mut cmd = Command::new(program);
    if target_flag {
        cmd.arg("-target").arg(triple);
    }
    cmd
}

/// Whether `triple` names another architecture or OS than the host's, so the
/// host's own C compiler would assemble for the wrong machine.
fn is_cross(triple: &str) -> bool {
    let arch = match triple.split('-').next().unwrap_or("") {
        "arm64" => "aarch64",
        a => a,
    };
    let os = ["windows", "linux", "macos", "freebsd", "netbsd", "openbsd", "android"]
        .into_iter()
        .find(|os| triple.contains(os))
        .or(triple.contains("darwin").then_some("macos"));
    arch != std::env::consts::ARCH || os.is_some_and(|os| os != std::env::consts::OS)
}

/// The C compiler configured for `triple`, in the order of the `cc` crate:
/// `CC_<triple>` (also with `_` for `-`), `TARGET_CC` when cross compiling,
/// then `CC`.
pub(crate) fn target_c_compiler(triple: &str, var: impl Fn(&str) -> Option<OsString>) -> Option<OsString> {
    var(&format!("CC_{triple}"))
        .or_else(|| var(&format!("CC_{}", triple.replace('-', "_"))))
        .or_else(|| if is_cross(triple) { var("TARGET_CC") } else { None })
        .or_else(|| var("CC"))
}

fn on_path(program: &str) -> bool {
    let exe = format!("{program}{}", std::env::consts::EXE_SUFFIX);
    std::env::var_os("PATH").is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(&exe).is_file()))
}

/// When cross compiling: a GCC for the target on `PATH` (as distributions
/// name them), else clang, which needs `-target`.
fn cross_assembler(triple: &str) -> Option<(OsString, bool)> {
    if !is_cross(triple) {
        return None;
    }
    let arch = triple.split('-').next()?;
    let mut names = vec![format!("{triple}-gcc")];
    if triple.contains("windows") {
        names.push(format!("{arch}-w64-mingw32-gcc"));
    } else if triple.contains("linux") {
        names.extend([format!("{arch}-linux-gnu-gcc"), format!("{arch}-linux-musl-gcc")]);
    }
    if let Some(gcc) = names.into_iter().find(|name| on_path(name)) {
        return Some((gcc.into(), false));
    }
    on_path("clang").then(|| ("clang".into(), true))
}

/// The CGUs of the crate linked into one module (rustc's local ThinLTO,
/// `-C lto`), named after the first CGU in name order.
fn link_codegen_units(dcx: rustc_errors::DiagCtxtHandle<'_>, modules: Vec<(String, WhizzlerModule)>) -> (String, WhizzlerModule) {
    let t0 = Instant::now();
    let mut parts = Vec::new();
    let mut opts = None;
    let mut dump_ir = false;
    let mut private = FxHashSet::default();
    let mut asm_syms: Vec<String> = Vec::new();
    let mut lto = &crate::lto::Role::None;
    let mut lto_private: Vec<String> = Vec::new();
    let mut assembly_linker = None;
    for (name, m) in modules {
        opts.get_or_insert(m.opts);
        assembly_linker = assembly_linker.or(m.assembly_linker);
        dump_ir |= m.dump_ir;
        private.extend(m.crate_private);
        asm_syms.extend(m.asm_syms);
        if !matches!(m.lto, crate::lto::Role::None) {
            lto = m.lto;
        }
        lto_private.extend(m.lto_private);
        parts.push((name, m.module, m.asm));
    }
    // The CGUs arrive in the order their codegen finished: merge them
    // in name order, so that the module (function numbering, hence
    // every tie the optimizer breaks by index) does not depend on
    // thread timing. Nor do the lists of names written next to the
    // module in the whole-program mode.
    parts.sort_by(|a, b| a.0.cmp(&b.0));
    lto_private.sort();
    asm_syms.sort();
    let asm: Vec<(String, String)> = parts.iter_mut().flat_map(|p| std::mem::take(&mut p.2)).collect();
    let (mut names, parts): (Vec<_>, Vec<_>) = parts.into_iter().map(|p| (p.0, p.1)).unzip();
    let mut module = crate::backend::ir::try_merge_modules(parts).unwrap_or_else(|err| dcx.fatal(err));
    // Each CGU brought its own copy of the constants it mentions.
    if !crate::env_flag("WHIZZLER_NO_CONST_MERGE") {
        crate::backend::ir::merge_identical_consts(&mut module);
    }
    // Every CGU of the crate is in the module: what only they could
    // reference is local now (dead once inlined everywhere, and free to
    // change its calling convention).
    if !crate::env_flag("WHIZZLER_NO_INTERNALIZE") {
        for (i, d) in module.decls.funcs.iter_mut().enumerate() {
            if d.linkage == crate::backend::ir::Linkage::Hidden
                && module.bodies.get(i).is_some_and(|b| b.is_some())
                && private.contains(&d.name)
                && asm_syms.binary_search(&d.name).is_err()
            {
                d.linkage = crate::backend::ir::Linkage::Local;
            }
        }
    }
    let mut opts = opts.expect("no modules");
    opts.threads = 0;
    if crate::env_flag("WHIZZLER_TIME") {
        eprintln!("[whizzler] linked {} CGUs into one module in {:?}", names.len(), t0.elapsed());
    }
    let mut fm = WhizzlerModule::new(module, opts);
    fm.dump_ir = dump_ir;
    fm.asm = asm;
    fm.asm_syms = asm_syms;
    fm.assembly_linker = assembly_linker;
    fm.lto = lto;
    fm.lto_private = lto_private;
    fm.whole_crate = true;
    (names.swap_remove(0), fm)
}

/// Assembles the module's assembly text (`global_asm!` and the wrappers of
/// out-of-line `asm!` blocks, each wrapper once) with the system assembler
/// into an object next to the module's own.
fn assemble_text(
    output_filenames: &rustc_session::config::OutputFilenames,
    name: &str,
    module: &WhizzlerModule,
) -> Result<Option<PathBuf>, String> {
    let asm = &module.asm;
    if asm.is_empty() {
        return Ok(None);
    }
    let mut text = String::new();
    let mut seen = FxHashSet::default();
    for (sym, t) in asm {
        if sym.is_empty() || seen.insert(sym) {
            text.push_str(t);
            text.push('\n');
        }
    }
    let triple = &module.opts.triple;
    if triple.contains("-apple-") {
        // Without MH_SUBSECTIONS_VIA_SYMBOLS ld64 cannot coalesce the weak
        // wrappers that several CGUs each define, and reports duplicates.
        // LLVM ends every Mach-O file with this too.
        text.push_str("\t.subsections_via_symbols\n");
    }
    // Role::Write excludes incremental builds, which restore the name `asm.o`.
    let generated = matches!(module.lto, crate::lto::Role::Write(_))
        && module.whole_crate && module.assembly_linker.is_none()
        && triple.starts_with("x86_64-") && triple.contains("-linux-")
        && module.asm_syms.is_empty() && asm.iter().all(|(sym, _)| sym.starts_with("__whizzler_asm_x86_"));
    let extension = if generated { crate::lto::GENERATED_ASM_EXT } else { "asm.o" };
    let object = output_filenames.temp_path_ext_for_cgu(extension, name);
    let source = output_filenames.temp_path_ext_for_cgu("asm.s", name);
    std::fs::write(&source, text).map_err(|e| format!("error writing assembly file: {e}"))?;
    let mut cmd = assembler_command(triple, target_c_compiler(triple, |v| std::env::var_os(v)));
    let out = run_object_tool(cmd.arg("-c"), &[&source], &object)
        .map_err(|e| format!("cannot run the system assembler for {name}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "the system assembler failed on the assembly of {name} ({}):\n{}",
            source.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let _ = std::fs::remove_file(&source);
    Ok(Some(object))
}

/// rustc publishes the regular object for --emit=obj. Put the assembly in
/// that object before it is copied to its final name. The whole-program
/// cache holds just the ordinary object, for both link and object builds.
fn finish_assembly(
    output: &rustc_session::config::OutputFilenames,
    name: &str,
    object: &std::path::Path,
    assembly: Option<PathBuf>,
    linker: Option<&std::path::Path>,
    triple: &str,
    save_temps: bool,
) -> Result<Option<PathBuf>, String> {
    let (Some(asm), Some(linker)) = (&assembly, linker) else { return Ok(assembly) };
    let joined = output.temp_path_ext_for_cgu("joined.o", name);
    let mut cmd = std::process::Command::new(linker);
    if triple.contains("-apple-") {
        // A private external may be referenced by a different CGU or by
        // the eventual C linker. ld -r localizes it unless asked to keep it.
        cmd.args(["-target", triple, "-nostdlib", "-Wl,-r,-keep_private_externs"]);
    } else if triple == "x86_64-pc-windows-gnu" {
        cmd.args(["-nostdlib", "-r"]);
    } else {
        cmd.args(["-flavor", "gnu", "-r"]);
    }
    let out = run_object_tool(&mut cmd, &[object, asm], &joined)
        .map_err(|e| format!("cannot run {} to combine the objects for {name}: {e}", linker.display()))?;
    if !out.status.success() {
        return Err(format!("cannot combine the objects for {name}: {}", String::from_utf8_lossy(&out.stderr)));
    }
    std::fs::rename(&joined, object).map_err(|e| format!("cannot publish the combined object for {name}: {e}"))?;
    if !save_temps {
        let _ = std::fs::remove_file(asm);
    }
    Ok(None)
}

/// The CGUs of an optimized crate that stay separate (`lto = "off"`) each
/// copy the bodies they share, which makes a large unwinding program much
/// larger for hardly any speed. Only where this is measured: AArch64 macOS.
fn inline_policy(module: &WhizzlerModule) -> crate::backend::InlinePolicy {
    if matches!(module.opts.inline_policy, crate::backend::InlinePolicy::Size | crate::backend::InlinePolicy::MinSize) {
        return module.opts.inline_policy;
    }
    let decls = &module.module.decls;
    let triple = &module.opts.triple;
    let measured = (triple.starts_with("arm64") || triple.starts_with("aarch64")) && triple.contains("-apple-macosx");
    if measured
        && !module.whole_crate
        && !decls.whole_program
        && decls.unwind
        && matches!(module.opts.opt_level, crate::backend::OptLevel::O3)
    {
        crate::backend::InlinePolicy::ShareCallees
    } else {
        crate::backend::InlinePolicy::Default
    }
}

fn emit_module(
    output_filenames: &rustc_session::config::OutputFilenames,
    save_temps: bool,
    prof: &SelfProfilerRef,
    module: WhizzlerModule,
    kind: ModuleKind,
    name: String,
) -> Result<CompiledModule, String> {
    let mut module = module;
    let mut cache = whole_program_cache(&module, &name);
    if let Some((object, hint)) = &cache {
        let tmp_file = output_filenames.temp_path_for_cgu(OutputType::Object, &name);
        if let Some(len) = crate::lto::cache_get(object, &tmp_file) {
            // Its age is what `whizzler store gc` goes by.
            let _ = std::fs::File::options().write(true).open(object).and_then(|f| f.set_modified(std::time::SystemTime::now()));
            crate::lto::cache_note(object, hint);
            if let crate::lto::Role::Link { paths, helpers, .. } = module.lto {
                remember_merged(paths, helpers);
            }
            let asm_object = assemble_text(output_filenames, &name, &module)?;
            let asm_object = finish_assembly(output_filenames, &name, &tmp_file, asm_object, module.assembly_linker.as_deref(), &module.opts.triple, save_temps)?;
            if crate::env_flag("WHIZZLER_TIME") {
                eprintln!("[whizzler] cgu {name}: whole program from the store, {len} bytes");
            }
            return Ok(CompiledModule {
                name,
                kind,
                object: Some(tmp_file),
                global_asm_object: asm_object,
                dwarf_object: None,
                bytecode: None,
                assembly: None,
                llvm_ir: None,
            });
        }
        // A failed copy can leave a partial or read-only output behind.
        let _ = std::fs::remove_file(&tmp_file);
    }
    whole_program(&mut module, &name, &mut cache)?;
    module.opts.inline_policy = inline_policy(&module);
    let t0 = Instant::now();
    if module.dump_ir {
        eprintln!("; ===== module {name} =====\n{}", module.module);
    }
    let n_funcs = module.module.defined_funcs().count();
    let is_whole_program = module.module.decls.whole_program;
    let asm_object = assemble_text(output_filenames, &name, &module)?;
    // A library's module for the whole-program mode: what the optimizer
    // made of it before the late pipeline.
    let stub = crate::lto::deferred_stub_marker().filter(|_| module.whole_crate && !module.dump_ir && module.assembly_linker.is_none());
    let hooked = module.whole_crate && matches!(module.lto, crate::lto::Role::Write(_)) && !emit_unoptimized_for_lto(&module);
    let mut library = match module.lto {
        crate::lto::Role::Write(path) if hooked && !module.dump_ir => {
            crate::lto::library::Entry::for_module(
                &module.module, &module.opts, &name, stub.as_deref(), &module.lto_private, &module.asm_syms,
            ).map(|entry| (entry, path))
        }
        _ => None,
    };
    let want_digest = library.is_some();
    let written_digest: std::cell::Cell<Option<[u8; 32]>> = std::cell::Cell::new(None);
    let write_lto = |m: &crate::backend::ir::Module| {
        let crate::lto::Role::Write(path) = module.lto else { return Err("missing library module path".into()) };
        let t = Instant::now();
        let target = stub.as_ref().map(|_| module.opts.triple.as_str());
        let (id, digest) = crate::lto::write_as_with_digest(
            path,
            m,
            &module.lto_private,
            &module.asm_syms,
            level_number(module.opts.opt_level),
            target,
            want_digest,
        )?;
        written_digest.set(digest);
        if crate::env_flag("WHIZZLER_TIME") {
            eprintln!("[whizzler] {name}: wrote LTO module {} in {:?}", path.display(), t.elapsed());
        }
        Ok::<_, String>(id)
    };
    let tmp_file = output_filenames.temp_path_for_cgu(OutputType::Object, &name);
    let mut obj_written = false;
    let bytes = if let Some(bytes) = library.as_ref().and_then(|(entry, path)| entry.restore(path)) {
        library = None;
        if crate::env_flag("WHIZZLER_TIME") {
            eprintln!("[whizzler] {name}: reused optimized library IR");
        }
        bytes
    } else if let (true, Some(marker)) = (hooked, stub.as_deref()) {
        let mut write_stub = |m: &crate::backend::ir::Module| write_lto(m).map(|id| format!("{marker}_{id}"));
        prof.generic_activity_with_arg("whizzler compile module", &*name)
            .run(|| crate::backend::compile_module_deferred_with_marker(module.module, &module.opts, &mut write_stub))
            .map_err(|e| format!("whizzler failed to compile {name}: {e}"))?
    } else {
        let mut written = Ok(());
        let mut hook = |m: &crate::backend::ir::Module| written = write_lto(m).map(drop);
        let hook: Option<&mut dyn FnMut(&crate::backend::ir::Module)> = if hooked { Some(&mut hook) } else { None };
        let cache_cgu = body_cache_unit_name(&name);
        let body_cache = cache.as_ref().filter(|_| is_whole_program).and_then(|(object, _)| {
            let mut key = crate::lto::Key::new();
            key.field(std::env::var_os("__WHIZZLER_LTO_CACHE_ID")?.as_encoded_bytes());
            key.field(module.opts.triple.as_bytes());
            key.field(cache_cgu.as_bytes());
            Some(object.with_file_name(format!("{}.bodies", key.hex())))
        }).or_else(|| {
            let root = crate::lto::cache_root()?;
            let id = std::env::var_os("__WHIZZLER_LTO_CACHE_ID")?;
            let mut key = crate::lto::Key::new();
            key.field(b"whizzler-dev-bodies-v1");
            key.field(id.as_encoded_bytes());
            key.field(module.opts.triple.as_bytes());
            key.field(&[
                level_number(module.opts.opt_level),
                u8::from(module.module.decls.unwind),
            ]);
            key.field(cache_cgu.as_bytes());
            let dir = root.join("bodies");
            let _ = std::fs::create_dir_all(&dir);
            Some(dir.join(format!("{}.bodies", key.hex())))
        });
        let mut write_err: Option<std::io::Error> = None;
        let (bytes, _) = prof.generic_activity_with_arg("whizzler compile module", &*name)
            .run(|| whizzler_ir::body_cache::with_body_cache(body_cache, || {
                let res = crate::backend::compile_module_hooked(module.module, &module.opts, hook);
                if let Ok((bytes, _)) = &res {
                    if let (Some((object, hint)), true) = (&cache, is_whole_program) {
                        crate::lto::cache_put(object, hint, bytes);
                    }
                    // Overlap writing the object file to disk with any
                    // background FunctionCache publish threads.
                    match std::fs::write(&tmp_file, bytes) {
                        Ok(()) => obj_written = true,
                        Err(e) => write_err = Some(e),
                    }
                }
                res
            }))
            .map_err(|e| format!("whizzler failed to compile {name}: {e}"))?;
        if let Some(e) = write_err {
            return Err(format!("error writing object file: {e}"));
        }
        written?;
        bytes
    };
    if let Some((entry, path)) = library {
        if let Some(digest) = written_digest.get() {
            entry.publish_with_digest(&digest, &bytes);
        } else {
            entry.publish(path, &bytes);
        }
    }
    if !obj_written {
        std::fs::write(&tmp_file, &bytes).map_err(|e| format!("error writing object file: {e}"))?;
    }
    let asm_object = finish_assembly(output_filenames, &name, &tmp_file, asm_object, module.assembly_linker.as_deref(), &module.opts.triple, save_temps)?;
    if crate::env_flag("WHIZZLER_TIME") {
        eprintln!("[whizzler] cgu {name}: {n_funcs} fns, {} bytes, backend {:?}", bytes.len(), t0.elapsed());
    }
    Ok(CompiledModule {
        name,
        kind,
        object: Some(tmp_file),
        global_asm_object: asm_object,
        dwarf_object: None,
        bytecode: None,
        assembly: None,
        llvm_ir: None,
    })
}

#[derive(Copy, Clone)]
pub(crate) struct WhizzlerDriver;

impl ExtraBackendMethods for WhizzlerDriver {
    type Module = WhizzlerModule;

    fn codegen_allocator<'tcx>(&self, tcx: TyCtxt<'tcx>, _module_name: &str, methods: &[AllocatorMethod]) -> WhizzlerModule {
        let mut mcx = ModuleCx::new(tcx);
        crate::shims::codegen_allocator(&mut mcx, methods);
        WhizzlerModule::new(mcx.module, compile_options(tcx))
    }

    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        _bitcode_needed: bool,
    ) -> (ModuleCodegen<WhizzlerModule>, u64) {
        let start_time = Instant::now();
        let dep_node = tcx.codegen_unit(cgu_name).codegen_dep_node(tcx);
        let (module, _) = tcx.dep_graph.with_task(
            dep_node,
            tcx,
            || {
                let ahead = LOWERED.lock().unwrap().as_mut().and_then(|l| l.remove(&cgu_name));
                let m = ahead.unwrap_or_else(|| codegen_unit(tcx, cgu_name));
                ModuleCodegen::new_regular(cgu_name.as_str().to_owned(), m)
            },
            Some(rustc_middle::dep_graph::hash_result),
        );
        let elapsed = start_time.elapsed();
        if crate::env_flag("WHIZZLER_TIME") {
            eprintln!("[whizzler] cgu {cgu_name}: MIR->IR {elapsed:?}");
        }
        (module, elapsed.as_nanos() as u64)
    }
}

fn run_thin_lto_impl(
    prof: &SelfProfilerRef,
    dcx: rustc_errors::DiagCtxtHandle<'_>,
    modules: Vec<ThinLtoInput<WhizzlerDriver>>,
) -> (Vec<ThinModule<WhizzlerDriver>>, Vec<WorkProduct>) {
    let _timer = prof.generic_activity("whizzler_link_cgus");
    let inputs = modules.into_iter().map(|input| {
        let ThinLtoInput::Red { name, buffer: SerializedModule::Local(buf) } = input else {
            dcx.fatal("rustc_codegen_whizzler: cached LTO modules are not supported");
        };
        (name, buf.0.into_inner().unwrap().expect("module taken twice"))
    }).collect();
    let (name, fm) = link_codegen_units(dcx, inputs);
    let merged = WhizzlerBuffer(std::sync::Mutex::new(Some(fm)));
    let name = std::ffi::CString::new(name).unwrap();
    let shared = Arc::new(ThinShared { data: (), modules: vec![SerializedModule::Local(merged)], module_names: vec![name] });
    (vec![ThinModule { shared, idx: 0 }], vec![])
}

impl WriteBackendMethods for WhizzlerDriver {
    type Module = WhizzlerModule;
    type ModuleBuffer = WhizzlerBuffer;
    type TargetMachine = ();
    type ThinData = ();

    #[cfg(whizzler_rustc_1_102)]
    fn target_machine_factory(&self, _sess: &Session) -> TargetMachineFactoryFn<Self> {
        Arc::new(|_, _| ())
    }

    #[cfg(not(whizzler_rustc_1_102))]
    fn target_machine_factory(&self, _sess: &Session, _opt_level: OptLevel) -> TargetMachineFactoryFn<Self> {
        Arc::new(|_, _| ())
    }

    /// `-C lto=fat` (cargo's `lto = true`): every CGU of the crate, and its
    /// allocator shim, in one module, which the whole-program step (see
    /// `crate::lto`) links with its dependencies' whizzler IR. What has none
    /// is linked from its rlib (`crate::lto::relink_upstream_objects`).
    fn optimize_and_codegen_fat_lto(
        sess: &Session,
        cgcx: &CodegenContext,
        shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<FatLtoInput<Self>>,
    ) -> CompiledModule {
        let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
        let dcx = dcx.handle();
        let _timer = sess.prof.generic_activity("whizzler_link_cgus");
        let inputs = modules.into_iter().map(|input| match input {
            FatLtoInput::InMemory(m) => (m.name, m.module_llvm),
            FatLtoInput::Serialized { .. } => dcx.fatal("rustc_codegen_whizzler: cached LTO modules are not supported"),
        }).collect();
        let (name, module) = link_codegen_units(dcx, inputs);
        emit_module(&cgcx.output_filenames, cgcx.save_temps, &sess.prof, module, ModuleKind::Regular, name)
            .unwrap_or_else(|err| dcx.fatal(err))
    }

    #[cfg(whizzler_rustc_1_102)]
    fn run_thin_lto(
        _cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        _incr_comp_session: Option<&BorrowedIncrCompSession>,
        dcx: rustc_errors::DiagCtxtHandle<'_>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        run_thin_lto_impl(prof, dcx, modules)
    }

    #[cfg(not(whizzler_rustc_1_102))]
    fn run_thin_lto(
        _cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        dcx: rustc_errors::DiagCtxtHandle<'_>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        run_thin_lto_impl(prof, dcx, modules)
    }

    fn optimize(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _module: &mut ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) {
    }

    fn optimize_and_codegen_thin(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        thin: ThinModule<Self>,
    ) -> CompiledModule {
        let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
        let SerializedModule::Local(buf) = &thin.shared.modules[thin.idx] else { unreachable!() };
        let module = buf.0.lock().unwrap().take().expect("module taken twice");
        emit_module(&cgcx.output_filenames, cgcx.save_temps, prof, module, ModuleKind::Regular, thin.name().to_owned())
            .unwrap_or_else(|err| dcx.handle().fatal(err))
    }

    fn codegen(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        module: ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) -> CompiledModule {
        let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
        emit_module(&cgcx.output_filenames, cgcx.save_temps, prof, module.module_llvm, module.kind, module.name)
            .unwrap_or_else(|err| dcx.handle().fatal(err))
    }

    fn serialize_module(module: Self::Module, _is_thin: bool) -> Self::ModuleBuffer {
        WhizzlerBuffer(std::sync::Mutex::new(Some(module)))
    }
}
