//! `rustc_codegen_whizzler`: a rustc codegen backend that lowers MIR to whizzler IR
//! and compiles it with the whizzler backend.
//!
//! Usage:
//! ```text
//! RUSTFLAGS="-Zcodegen-backend=/path/to/librustc_codegen_whizzler.dylib -Cpanic=abort" cargo +nightly build
//! ```
//!
//! Environment knobs:
//! * `WHIZZLER_DUMP_IR=1`      print the whizzler IR of every function to stderr (before optimization)
//! * `WHIZZLER_DUMP_FILTER=s`  only dump functions whose symbol contains `s`
//! * `WHIZZLER_VERIFY=1`       run the IR verifier (always on in debug builds of this crate)
//! * `WHIZZLER_OPT=0..3`       override the optimization level
//! * `WHIZZLER_TIME=1`         print per-CGU timings
//! * `WHIZZLER_TIMINGS_LOG=f`  append this crate's backend phases to `f` (`whizzler timings`)
//! * `WHIZZLER_NO_ALLOC_REDIRECT=1`   an executable calls the `__rust_alloc` shim, not `__rdl_alloc`
//! * `WHIZZLER_NO_ALLOC_FAST_PATH=1`  no direct `malloc`/`free`/`realloc` (64-bit Apple targets)
//! * `WHIZZLER_EXPORT_RUST_SYMBOLS=1`  Mach-O executables keep exporting mangled Rust names
//! * `WHIZZLER_KEEP_LOCAL_LABELS=1`    Mach-O executables keep std's `GCC_except_table` labels and the aliases of folded functions

#![feature(rustc_private)]
#![allow(clippy::too_many_arguments)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_ssa;
extern crate rustc_const_eval;
extern crate rustc_data_structures;
extern crate rustc_errors;
#[cfg(windows)]
extern crate rustc_fs_util;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

// Prevents duplicating functions and statics that are already part of the host rustc process.
#[allow(unused_extern_crates)]
extern crate rustc_driver;

mod abi;
mod asm;
mod backend;
mod base;
mod constant;
mod delta;
mod driver;
mod intrinsics;
mod lto;
mod num;
mod place;
mod prune;
mod shims;
mod simd;
mod timings;

use std::any::Any;

use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo, TargetConfig};
use rustc_data_structures::unord::UnordSet;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::OutputFilenames;
use rustc_session::{CodegenBackendInit, EarlySession, IncrCompSession, Session};
use rustc_span::{Symbol, sym};
use rustc_target::spec::{Arch, Env, Os};

pub struct WhizzlerCodegenBackend;

/// Reset per-invocation static caches before starting another compilation inside
/// a resident `whizzlerd` daemon process.
pub fn reset_daemon_state() {
    driver::reset_state();
    lto::reset_state();
    timings::reset_state();
}

/// A value computed once per compilation. A `OnceLock` would keep the first
/// crate's value for every later crate `whizzlerd` compiles in the same
/// process (an rlib's LTO module written next to another crate's rlib, an
/// executable never linked whole); this one is cleared by
/// [`reset_daemon_state`]. Each value is leaked, one per compilation, so
/// callers keep the `&'static` a `OnceLock` gave them.
pub(crate) struct PerCompile<T: 'static>(std::sync::Mutex<Option<&'static T>>);

impl<T: 'static> PerCompile<T> {
    pub(crate) const fn new() -> Self {
        Self(std::sync::Mutex::new(None))
    }

    fn slot(&self) -> std::sync::MutexGuard<'_, Option<&'static T>> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn get(&self) -> Option<&'static T> {
        *self.slot()
    }

    pub(crate) fn get_or_init(&self, f: impl FnOnce() -> T) -> &'static T {
        if let Some(v) = self.get() {
            return v;
        }
        // Computed outside the lock: `f` may read other per-compilation values.
        let v = f();
        *self.slot().get_or_insert_with(|| Box::leak(Box::new(v)))
    }

    /// Like `OnceLock::set`: the first value of the compilation stays.
    pub(crate) fn set(&self, v: T) {
        self.slot().get_or_insert_with(|| Box::leak(Box::new(v)));
    }

    pub(crate) fn reset(&self) {
        *self.slot() = None;
    }
}

/// Enable the in-RAM per-function body cache for resident `whizzlerd` compiles so
/// unchanged functions skip optimization, codegen, and disk snapshot I/O completely.
pub fn enable_ram_body_cache() {
    whizzler_ir::body_cache::enable_ram_cache();
}

/// Fast-path hot-patch compilation called from `whizzlerd`'s `Callbacks::after_analysis`.
/// Returns `Ok(true)` if hot-patch bundles were emitted directly (caller may return
/// `Compilation::Stop`), or `Ok(false)` to fall back to normal full codegen.
pub fn compile_hotpatch_direct(tcx: TyCtxt<'_>, patch_dir: &str) -> Result<bool, String> {
    driver::compile_hotpatch_direct(tcx, patch_dir)
}

/// Build a RAM-cached `FileLoader` that prunes untouched `.rs` function bodies
/// to `{ loop {} }` for fast single-file edits in `whizzlerd`.
pub fn make_pruning_file_loader(
    changed_files: &[std::path::PathBuf],
) -> Box<dyn rustc_span::source_map::FileLoader + Send + Sync> {
    Box::new(prune::PruningFileLoader::new(changed_files))
}

/// Incremental delta compilation called from `whizzlerd`'s `Callbacks::after_analysis`.
/// Returns `Ok(true)` if a body-only delta `.o` (or clean no-op) was emitted and the
/// daemon should stop before `.rmeta`/mono-walk/`.rlib`, or `Ok(false)` to continue
/// with a full compile (after refreshing `.whizzler-abi`, unless `pruned` is true).
pub fn try_compile_delta(
    tcx: TyCtxt<'_>,
    rlib_path: &std::path::Path,
    changed_files: &[std::path::PathBuf],
    pruned: bool,
) -> Result<bool, String> {
    delta::try_compile_delta(tcx, rlib_path, changed_files, pruned)
}

/// In-memory `.rmeta` cache for `whizzlerd`: avoids re-opening, parsing `ar`
/// archives, and remapping `std` + dependency metadata on every hot-patch edit.
/// Keyed by `(path, mtime, file_len)` so rebuilt dependencies invalidate cleanly.
struct CachingMetadataLoader;

type RmetaKey = (std::path::PathBuf, Option<std::time::SystemTime>, u64);

fn rmeta_cache() -> &'static std::sync::RwLock<rustc_hash::FxHashMap<RmetaKey, std::sync::Arc<Vec<u8>>>> {
    static CACHE: std::sync::OnceLock<
        std::sync::RwLock<rustc_hash::FxHashMap<RmetaKey, std::sync::Arc<Vec<u8>>>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::RwLock::new(rustc_hash::FxHashMap::default()))
}

impl CachingMetadataLoader {
    fn load_cached(
        path: &std::path::Path,
        loader: impl FnOnce() -> Result<rustc_data_structures::owned_slice::OwnedSlice, String>,
    ) -> Result<rustc_data_structures::owned_slice::OwnedSlice, String> {
        let key = std::fs::metadata(path)
            .ok()
            .map(|m| (path.to_path_buf(), m.modified().ok(), m.len()));
        if let Some(ref k) = key
            && let Ok(guard) = rmeta_cache().read()
            && let Some(bytes) = guard.get(k)
        {
            return Ok(rustc_data_structures::owned_slice::slice_owned(
                std::sync::Arc::clone(bytes),
                |v| v.as_slice(),
            ));
        }
        let slice = loader()?;
        if let Some(k) = key {
            let arc = std::sync::Arc::new(slice.to_vec());
            if let Ok(mut guard) = rmeta_cache().write() {
                guard.insert(k, std::sync::Arc::clone(&arc));
            }
            return Ok(rustc_data_structures::owned_slice::slice_owned(arc, |v| v.as_slice()));
        }
        Ok(slice)
    }
}

impl rustc_metadata::creader::MetadataLoader for CachingMetadataLoader {
    fn get_rlib_metadata(
        &self,
        target: &rustc_target::spec::Target,
        path: &std::path::Path,
    ) -> Result<rustc_data_structures::owned_slice::OwnedSlice, String> {
        let inner = rustc_codegen_ssa::back::metadata::DefaultMetadataLoader;
        Self::load_cached(path, || inner.get_rlib_metadata(target, path))
    }

    fn get_dylib_metadata(
        &self,
        target: &rustc_target::spec::Target,
        path: &std::path::Path,
    ) -> Result<rustc_data_structures::owned_slice::OwnedSlice, String> {
        let inner = rustc_codegen_ssa::back::metadata::DefaultMetadataLoader;
        Self::load_cached(path, || inner.get_dylib_metadata(target, path))
    }
}

/// Whether `target` uses the x86-64 Win64 ABI and COFF format (`x86_64-pc-windows-gnu`
/// or `x86_64-pc-windows-msvc`).
/// The imports `llvm.wasm.memory.size.i32` and `llvm.wasm.memory.grow.i32`
/// become; the wasm backend (`whizzler_wasm::lower`) emits `memory.size` and
/// `memory.grow` for their calls.
pub(crate) const WASM_MEMORY_SIZE: &str = "__whizzler_wasm_memory_size";
pub(crate) const WASM_MEMORY_GROW: &str = "__whizzler_wasm_memory_grow";

/// A symbol name as the object file spells it. A name that starts with `\x01` asks for no platform mangling
/// (bindgen writes `#[link_name = "\u{1}aws_lc_0_44_0_EVP_sha256"]`): LLVM drops the marker, and so must this backend,
/// or the linker looks for a symbol whose first byte is 0x01. Mach-O writers add the `_` themselves, so there the
/// marker and that underscore go together.
pub(crate) fn link_name<'a>(tcx: TyCtxt<'_>, name: &'a str) -> &'a str {
    match name.strip_prefix('\u{1}') {
        None => name,
        Some(raw) if tcx.sess.target.is_like_darwin => raw.strip_prefix('_').unwrap_or(name),
        Some(raw) => raw,
    }
}

pub(crate) fn is_win64(target: &rustc_target::spec::Target) -> bool {
    target.arch == Arch::X86_64 && target.is_like_windows
}

#[inline]
pub(crate) fn layout_align(layout: rustc_middle::ty::layout::TyAndLayout<'_>) -> rustc_abi::Align {
    #[cfg(whizzler_rustc_1_102)]
    {
        layout.align
    }
    #[cfg(not(whizzler_rustc_1_102))]
    {
        *layout.align
    }
}

impl CodegenBackend for WhizzlerCodegenBackend {
    fn name(&self) -> &'static str {
        "whizzler"
    }

    fn metadata_loader(&self) -> Box<rustc_metadata::creader::MetadataLoaderDyn> {
        Box::new(CachingMetadataLoader)
    }

    fn init(&mut self, sess: &EarlySession) -> CodegenBackendInit {
        use rustc_session::config::LtoCli;
        // `-C lto` (cargo's `lto = true`, "fat", "thin") is whizzler's
        // whole-program mode (see `lto`): the crate that links reads the
        // whizzler IR its dependencies wrote next to their rlibs (cargo builds
        // them with `-C linker-plugin-lto`) and links what has none (the
        // prebuilt std) from its rlib.
        match (sess.target.requires_lto, sess.early_lto()) {
            (true, _) => sess.dcx().fatal("rustc_codegen_whizzler does not support targets that require LTO"),
            (false, LtoCli::Yes | LtoCli::Fat | LtoCli::NoParam | LtoCli::Thin) if sess.opts.incremental.is_some() => {
                sess.dcx().fatal("rustc_codegen_whizzler: `-C lto` needs a non-incremental build (set `incremental = false` in the profile)")
            }
            (false, _) => {}
        }
        // Refuse targets whizzler has no ABI / object format for before any
        // code is generated.
        if let Err(e) = backend::check_target(&sess.target.llvm_target) {
            sess.dcx().fatal(format!("rustc_codegen_whizzler: {e}"));
        }
        if sess.target.arch == Arch::Wasm32 {
            if sess.opts.cg.panic.unwrap_or(sess.target.panic_strategy).unwinds() {
                sess.dcx().fatal("rustc_codegen_whizzler: wasm32 panic=unwind requires LLVM; use -Cpanic=abort with whizzler");
            }
            let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
            let atomics = sess.target.features
                .split(',')
                .chain(sess.opts.cg.target_feature.split(','))
                .rev()
                .find_map(|f| match f {
                    "+atomics" => Some(true),
                    "-atomics" => Some(false),
                    _ => None,
                })
                .unwrap_or(cpu == "bleeding-edge");
            if atomics {
                sess.dcx().fatal("rustc_codegen_whizzler: wasm32 +atomics requires LLVM; whizzler only supports unshared memory");
            }
        }
        // Exploit mitigations whizzler does not implement must not vanish
        // silently: say which ones the code compiled here lacks.
        for missing in unsupported_mitigations(&sess.opts) {
            sess.dcx().warn(format!(
                "rustc_codegen_whizzler: {missing} is not implemented by the whizzler backend; this crate's code is built without it (use `whizzler build --llvm`, or drop the flag)"
            ));
        }
        // rustc's jobserver client (`jobserver::Proxy`) has installed the
        // `jobserver` crate's `SIGUSR1` handler, which neither restarts
        // reads nor resets itself: macOS cannot report that, so say it.
        backend::ir::threads::trust_existing_sigusr1();
        CodegenBackendInit {
            global_backend_features: vec![],
            replaced_intrinsics: vec![],
            fallback_intrinsics: vec![sym::type_id_eq],
            thin_lto_supported: driver::crate_wide_opt(sess.opts.incremental.is_some()),
        }
    }

    fn target_config(&self, sess: &EarlySession) -> TargetConfig {
        let target_features = match sess.target.arch {
            Arch::AArch64 => match &sess.target.os {
                Os::MacOs => vec![sym::neon, sym::aes, sym::sha2, sym::sha3, Symbol::intern("fp-armv8"), Symbol::intern("fp16"), Symbol::intern("lse")],
                Os::IOs | Os::TvOs | Os::WatchOs | Os::VisionOs => {
                    let mut features = vec![sym::neon, sym::aes, sym::sha2, Symbol::intern("fp-armv8")];
                    if sess.target.env == Env::Sim || sess.target.os == Os::VisionOs {
                        features.push(Symbol::intern("lse"));
                    }
                    features
                }
                Os::None => vec![],
                _ => vec![sym::neon, Symbol::intern("fp-armv8")],
            },
            // The x86-64 baseline. (The backend itself uses up to SSE4.2,
            // but `core::arch` code selected by wider features would call
            // LLVM intrinsics the frontend does not know.)
            Arch::X86_64 => vec![Symbol::intern("x87"), Symbol::intern("fxsr"), Symbol::intern("sse"), sym::sse2],
            Arch::Wasm32 => {
                let mut features = vec![
                    Symbol::intern("bulk-memory"),
                    Symbol::intern("multivalue"),
                    Symbol::intern("mutable-globals"),
                    Symbol::intern("nontrapping-fptoint"),
                    Symbol::intern("reference-types"),
                    Symbol::intern("sign-ext"),
                ];
                // One answer for `cfg(target_feature = "simd128")` and the
                // vectorizers (`base.rs` reads it back from the session).
                if wasm_simd_enabled(sess) {
                    features.push(Symbol::intern("simd128"));
                }
                features
            }
            _ => vec![],
        };
        TargetConfig {
            internal_target_features: UnordSet::from_iter(target_features),
            has_reliable_f16: false,
            has_reliable_f16_math: false,
            has_reliable_f16b: false,
            has_reliable_f128: false,
            has_reliable_f128_math: false,
        }
    }

    fn print_version(&self) {
        println!("whizzler backend version: {}", env!("CARGO_PKG_VERSION"));
    }

    fn has_mnemonic(&self, _sess: &Session, mnemonic: &str) -> bool {
        mnemonic == "ret"
    }

    fn provide(&self, providers: &mut rustc_middle::util::Providers) {
        let _ = DEFAULT_PARTITION.set(providers.queries.collect_and_partition_mono_items);
        providers.queries.collect_and_partition_mono_items = partition_mono_items;
    }

    fn target_cpu(&self, sess: &Session) -> String {
        match sess.opts.cg.target_cpu {
            Some(ref name) => name,
            None => sess.target.cpu.as_ref(),
        }
        .to_owned()
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        naming_whizzler(tcx.dcx(), || codegen_crate_inner(tcx))
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&IncrCompSession>,
        outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        naming_whizzler(sess.dcx(), || join_codegen_inner(ongoing_codegen, sess, incr_comp_session, outputs, crate_info))
    }


    fn link(
        &self,
        sess: &Session,
        compiled_modules: CompiledModules,
        mut crate_info: CrateInfo,
        metadata: rustc_metadata::EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        let link_started = timings::enabled().then(|| (crate_info.local_crate_name.to_string(), timings::now_micros()));
        hide_rust_symbols_of_executable(sess, &mut crate_info);
        lto::relink_upstream_objects(sess, &mut crate_info);
        let strip_list = strip_local_labels(sess, &mut crate_info, &compiled_modules, outputs);
        rustc_codegen_ssa::back::link::link_binary(
            sess,
            &rustc_codegen_ssa::back::archive::ArArchiveBuilderBuilder,
            compiled_modules,
            crate_info,
            metadata,
            outputs,
            self.name(),
        );
        if let Some(p) = strip_list {
            let _ = std::fs::remove_file(p);
        }
        if let Some((krate, start)) = link_started {
            timings::linked(&krate, start);
        }
    }
}

fn codegen_crate_inner(tcx: TyCtxt<'_>) -> Box<dyn Any> {
    if let Err(e) = lto::check_cli_crate_types(tcx.sess, tcx.crate_types()) {
        tcx.dcx().fatal(e);
    }
    // For the tests of what `whizzler` does when the plugin panics.
    if std::env::var("WHIZZLER_TEST_PANIC").is_ok_and(|c| c == tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str()) {
        panic!("WHIZZLER_TEST_PANIC: asked to panic in this crate");
    }
    if tcx.sess.target.llvm_target == "x86_64-pc-windows-msvc"
        && tcx.sess.panic_strategy().unwinds()
        && !env_flag("WHIZZLER_NO_UNWIND")
    {
        tcx.sess.dcx().warn(
            "rustc_codegen_whizzler: panic=unwind (__CxxFrameHandler3 funclets) is not yet implemented for x86_64-pc-windows-msvc; cleanup pads are omitted (build with -Cpanic=abort)",
        );
    }
    if timings::enabled() {
        timings::backend_started(tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str());
    }
    driver::note_deferred_deps(tcx);
    if let lto::Role::Link { paths, .. } = driver::lto_role(tcx)
        && std::env::var_os("WHIZZLER_LTO_ONLY").is_none() {
            // The crate's source, as rustc hashed it while reading: all
            // the cache needs to guess that nothing changed.
            let mut hint = lto::Key::new();
            for f in tcx.sess.source_map().files().iter().filter(|f| f.cnum == rustc_hir::def_id::LOCAL_CRATE) {
                hint.field(format!("{:?}", f.src_hash).as_bytes());
            }
            let program = format!("{:x}", tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64());
            lto::prefetch(paths, hint.hex(), program);
        }
    driver::lower_ahead(tcx);
    Box::new(rustc_codegen_ssa::base::codegen_crate(driver::WhizzlerDriver, tcx))
}

fn join_codegen_inner(
    ongoing_codegen: Box<dyn Any>,
    sess: &Session,
    incr_comp_session: Option<&IncrCompSession>,
    outputs: &OutputFilenames,
    crate_info: &CrateInfo,
) -> (CompiledModules, WorkProductMap) {
    let (mut modules, products) = ongoing_codegen
        .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<driver::WhizzlerDriver>>()
        .unwrap()
        .join(sess, incr_comp_session, crate_info);
    // The native code of the dependencies that left it to this link.
    match driver::deferred_objects(outputs) {
        Ok(more) => modules.modules.extend(more),
        Err(e) => lto::missing_native_code(sess, e),
    }
    match driver::lto_assembly_objects(outputs) {
        Ok(more) => modules.modules.extend(more),
        Err(e) => sess.dcx().fatal(e),
    }
    timings::backend_done();
    (modules, products)
}

/// Runs the backend's part of rustc, so that every fatal error raised in it names the backend: `whizzler` compiles a crate
/// with LLVM instead when what failed names `rustc_codegen_whizzler`, whatever error it was.
fn naming_whizzler<R>(dcx: rustc_errors::DiagCtxtHandle<'_>, f: impl FnOnce() -> R) -> R {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) => {
            if payload.is::<rustc_span::fatal_error::FatalErrorMarker>() {
                dcx.note("the error above was raised by rustc_codegen_whizzler");
            }
            std::panic::resume_unwind(payload)
        }
    }
}

/// The hardening flags of `opts` whose code generation whizzler lacks. The
/// linker-level ones (`relro-level`, PIE, NX stack, `/DYNAMICBASE`,
/// `/NXCOMPAT`) are rustc's linker arguments and apply as with LLVM;
/// overflow checks and debug assertions are MIR, which whizzler compiles.
fn unsupported_mitigations(opts: &rustc_session::config::Options) -> Vec<&'static str> {
    use rustc_session::config::{CFGuard, CFProtection};
    // `-Z stack-protector` is implemented (`whizzler_codegen::stack_protect`).
    let mut missing = Vec::new();
    if opts.cg.control_flow_guard != CFGuard::Disabled {
        missing.push("-C control-flow-guard");
    }
    if opts.unstable_opts.cf_protection != CFProtection::None {
        missing.push("-Z cf-protection");
    }
    if opts.unstable_opts.branch_protection.is_some() {
        missing.push("-Z branch-protection");
    }
    if !opts.unstable_opts.sanitizer.is_empty() {
        missing.push("-Z sanitizer");
    }
    missing
}

/// For optimized, stripped executables, use the archive prepared from the
/// exact same sysroot at backend build time. The original rlib remains the
/// source of types, crate metadata and native library declarations.

/// Symbols the symbol table of an executable does not need; the linker is
/// given a strip list for them (`-non_global_symbols_strip_list`, names
/// and wildcard patterns):
///
/// * The LLVM-built objects (std's) name every LSDA with a local
///   `GCC_except_tableN` label, and ld copies each into the executable's
///   symbol table: about 36 bytes of `__LINKEDIT` per table, naming no
///   code (backtraces only use function names). whizzler's own tables are
///   linker-private already.
/// * A function folded into an identical one keeps its name as an alias
///   when other objects can reference it: a second name for one address,
///   about 120 bytes each ([`folded_aliases`]).
///
/// Executables on Mach-O only, and not when the user passes strip options;
/// `WHIZZLER_KEEP_LOCAL_LABELS=1` keeps them. Returns the list file, to
/// remove after the link.
fn strip_local_labels(
    sess: &Session,
    crate_info: &mut CrateInfo,
    compiled_modules: &CompiledModules,
    outputs: &OutputFilenames,
) -> Option<std::path::PathBuf> {
    use rustc_structures::{CrateType, NativeLibKind};
    if !sess.target.is_like_darwin
        || crate_info.crate_types.is_empty()
        || crate_info.crate_types.iter().any(|&t| t != CrateType::Executable)
        || env_flag("WHIZZLER_KEEP_LOCAL_LABELS")
        || sess.opts.cg.link_args.iter().any(|a| a.contains("strip_list"))
    {
        return None;
    }
    let path = outputs.with_extension("whizzler-strip-list");
    let mut list = b"GCC_except_table*\n".to_vec();
    // Skip scanning every .rlib symbol table on unoptimized dev builds: whizzler
    // does not run identical code folding at OptLevel::No, and scanning hundreds
    // of .rlib archives costs >1s on every dev edit just to strip std aliases.
    if sess.opts.optimize != rustc_session::config::OptLevel::No {
        for name in folded_aliases(crate_info, compiled_modules) {
            list.extend_from_slice(&name);
            list.push(b'\n');
        }
    }
    // `-Wl,` splits at commas.
    if path.to_str().is_none_or(|p| p.contains(',')) || std::fs::write(&path, list).is_err() {
        return None;
    }
    for arg in ["-non_global_symbols_strip_list", path.to_str().unwrap()] {
        crate_info.used_libraries.push(rustc_codegen_ssa::NativeLib {
            kind: NativeLibKind::LinkArg,
            name: Symbol::intern(arg),
            cfg: None,
            verbatim: false,
            dll_imports: Vec::new(),
        });
    }
    Some(path)
}

/// The names identical code folding left as aliases in the objects of this
/// link (the crate's own and its dependencies', std's included: LLVM
/// merges functions too): text symbols other objects can reference, at the
/// address of an earlier symbol of their object. Reading the symbol tables
/// takes 1 to 2 ms (`WHIZZLER_TIME=1` prints it). A backtrace names that
/// address once whichever name the table has. A name that is also a local
/// function of some object (a private copy of the same item) is kept: the
/// list goes by name.
fn folded_aliases(crate_info: &CrateInfo, compiled_modules: &CompiledModules) -> Vec<Vec<u8>> {
    use object::read::archive::ArchiveFile;
    use object::{Object as _, ObjectSymbol as _, SymbolKind};
    use rustc_data_structures::fx::FxHashSet as Set;
    use std::hash::Hasher as _;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h = rustc_hash::FxHasher::default();
        h.write(bytes);
        h.finish()
    }

    fn scan_object_text_symbols(data: &[u8], aliases: &mut Vec<Vec<u8>>, local_hashes: &mut Set<u64>) {
        let Ok(file) = object::File::parse(data) else { return };
        let mut seen: Set<(Option<object::SectionIndex>, u64)> = Set::default();
        for s in file.symbols() {
            // A weak definition is not folded, and the linker may take
            // another object's: it is no alias, and keeps no address named.
            if !s.is_definition() || s.kind() != SymbolKind::Text || s.is_weak() {
                continue;
            }
            let Ok(name) = s.name_bytes() else { continue };
            // Linker-private and assembler-local names are not in the
            // linked table: they keep no address named.
            if name.is_empty() || name[0] == b'l' || name[0] == b'L' {
                continue;
            }
            let first = seen.insert((s.section_index(), s.address()));
            if s.is_local() {
                local_hashes.insert(hash_bytes(name));
            } else if !first && !name.iter().any(|c| b"*?[\\\n".contains(c)) {
                aliases.push(name.to_vec());
            }
        }
    }

    fn scan_exact_locals(data: &[u8], suspect: &Set<&[u8]>, confirmed: &mut Set<Vec<u8>>) {
        let Ok(file) = object::File::parse(data) else { return };
        for s in file.symbols() {
            if !s.is_definition() || s.kind() != SymbolKind::Text || s.is_weak() || !s.is_local() {
                continue;
            }
            let Ok(name) = s.name_bytes() else { continue };
            if name.is_empty() || name[0] == b'l' || name[0] == b'L' {
                continue;
            }
            if suspect.contains(name) {
                confirmed.insert(name.to_vec());
            }
        }
    }

    let map = |p: &std::path::Path| {
        let file = std::fs::File::open(p).ok()?;
        // The file is an input of this link: nothing writes to it now.
        unsafe { rustc_data_structures::memmap::Mmap::map(file) }.ok()
    };

    let start = std::time::Instant::now();
    // `(is_rlib, path)` in deterministic order.
    let mut inputs: Vec<(bool, &std::path::Path)> = Vec::with_capacity(
        compiled_modules.modules.len() + crate_info.used_crates.len(),
    );
    for m in &compiled_modules.modules {
        if let Some(p) = m.object.as_deref() {
            inputs.push((false, p));
        }
    }
    for &cnum in &crate_info.used_crates {
        if let Some(rlib) = crate_info.used_crate_source.get(&cnum).and_then(|s| s.rlib.as_ref()) {
            inputs.push((true, rlib.as_path()));
        }
    }

    let scan_input = |(is_rlib, path): (bool, &std::path::Path)| -> (Vec<Vec<u8>>, Set<u64>) {
        let mut aliases = Vec::new();
        let mut local_hashes = Set::default();
        let Some(data) = map(path) else { return (aliases, local_hashes) };
        if !is_rlib {
            scan_object_text_symbols(&data, &mut aliases, &mut local_hashes);
        } else if let Ok(archive) = ArchiveFile::parse(&*data) {
            for member in archive.members().flatten() {
                if member.name().ends_with(b".o")
                    && let Ok(obj) = member.data(&*data)
                {
                    scan_object_text_symbols(obj, &mut aliases, &mut local_hashes);
                }
            }
        }
        (aliases, local_hashes)
    };

    let results: Vec<(Vec<Vec<u8>>, Set<u64>)> = if inputs.len() >= 2 && whizzler_ir::threads::limit() > 1 {
        let n = inputs.len();
        let slots: Vec<std::sync::Mutex<Option<(Vec<Vec<u8>>, Set<u64>)>>> =
            (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        whizzler_ir::threads::run(n, || loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                break;
            }
            let res = scan_input(inputs[k]);
            *slots[k].lock().unwrap() = Some(res);
        });
        slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
    } else {
        inputs.iter().copied().map(scan_input).collect()
    };

    let mut aliases = Vec::new();
    let mut local_hashes = Set::default();
    for (a, lh) in &results {
        aliases.extend(a.iter().cloned());
        local_hashes.extend(lh.iter().copied());
    }

    // Only verify exact byte equality for aliases whose 64-bit hash matched a
    // local text symbol, avoiding heap allocations for the tens of thousands of
    // non-matching local symbols across std and dependencies.
    let suspect_hashes: Set<u64> = aliases
        .iter()
        .map(|n| hash_bytes(n))
        .filter(|h| local_hashes.contains(h))
        .collect();
    if !suspect_hashes.is_empty() {
        let suspect: Set<&[u8]> = aliases
            .iter()
            .filter(|n| suspect_hashes.contains(&hash_bytes(n)))
            .map(Vec::as_slice)
            .collect();
        let mut confirmed = Set::default();
        for (&(is_rlib, path), (_, lh)) in inputs.iter().zip(&results) {
            if !suspect_hashes.iter().any(|h| lh.contains(h)) {
                continue;
            }
            let Some(data) = map(path) else { continue };
            if !is_rlib {
                scan_exact_locals(&data, &suspect, &mut confirmed);
            } else if let Ok(archive) = ArchiveFile::parse(&*data) {
                for member in archive.members().flatten() {
                    if member.name().ends_with(b".o")
                        && let Ok(obj) = member.data(&*data)
                    {
                        scan_exact_locals(obj, &suspect, &mut confirmed);
                    }
                }
            }
        }
        aliases.retain(|n| !confirmed.contains(n));
    }

    if env_flag("WHIZZLER_TIME") {
        eprintln!("whizzler: {} folded aliases found in {:?}", aliases.len(), start.elapsed());
    }
    aliases
}

/// A Mach-O executable exports every external symbol it defines: each
/// mangled Rust name gets a node in the export trie although nothing can
/// import it (fat LTO makes them all internal). The linker is told not to
/// export Rust-mangled names; they stay in the symbol table, as local
/// symbols, so backtraces still name them. Unmangled names (`main`,
/// `#[no_mangle]`, C and C++ symbols) stay exported.
fn hide_rust_symbols_of_executable(sess: &Session, crate_info: &mut CrateInfo) {
    use rustc_structures::{CrateType, NativeLibKind};
    if !sess.target.is_like_darwin
        || crate_info.crate_types.is_empty()
        || crate_info.crate_types.iter().any(|&t| t != CrateType::Executable)
        || sess.opts.unstable_opts.export_executable_symbols
        || env_flag("WHIZZLER_EXPORT_RUST_SYMBOLS")
    {
        return;
    }
    // Whoever passes export options of their own decides.
    if sess.opts.cg.link_args.iter().any(|a| a.contains("export") || a.contains("rdynamic")) {
        return;
    }
    // v0: `_R` then the first tag of the path; legacy: `_ZN..17h<hash>E`,
    // the hash being 16 hexadecimal characters.
    let patterns = ["__R[CMXYNIB]*".to_string(), format!("__ZN*17h{}E", "[0-9a-f]".repeat(16))];
    for p in patterns {
        for arg in ["-unexported_symbol", &p] {
            crate_info.used_libraries.push(rustc_codegen_ssa::NativeLib {
                kind: NativeLibKind::LinkArg,
                name: Symbol::intern(arg),
                cfg: None,
                verbatim: false,
                dll_imports: Vec::new(),
            });
        }
    }
}

/// Entry point for a hot-plugged codegen backend (`-Zcodegen-backend=...`).
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    Box::new(WhizzlerCodegenBackend)
}

/// Whether wasm32 code may use SIMD128: `-Ctarget-feature=+simd128` (or
/// `+relaxed-simd`, or `-Ctarget-cpu=bleeding-edge`), the last of
/// `+simd128`/`-simd128` winning, as with LLVM. Off by default, like the
/// wasm32 targets' base features. `WHIZZLER_WASM_SIMD=1`/`0` overrides it.
pub(crate) fn wasm_simd_enabled(sess: &EarlySession) -> bool {
    if let Some(v) = std::env::var_os("WHIZZLER_WASM_SIMD") {
        return !v.is_empty() && v != "0";
    }
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    let mut on = cpu == "bleeding-edge";
    for f in sess.target.features.split(',').chain(sess.opts.cg.target_feature.split(',')) {
        match f.trim() {
            "+simd128" | "+relaxed-simd" => on = true,
            "-simd128" => on = false,
            _ => {}
        }
    }
    on
}

pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

#[allow(dead_code)]
pub(crate) fn symbol_to_string(s: Symbol) -> String {
    s.as_str().to_string()
}

/// Canonicalizes a `rustc` symbol name for whizzler IR.
///
/// Rust/LLVM marks verbatim object symbol names (notably `bindgen`'s
/// `#[link_name = "\u{1}__ZN..."]` on Mach-O, `"\u{1}_ZN..."` on ELF, and
/// `"\u{1}?..."` on Windows MSVC) with a leading `\x01` byte so the target's
/// leading-underscore prefix is not applied.
///
/// * On targets without a leading underscore (ELF, 64-bit COFF, Wasm), `\x01`
///   is stripped directly so `\x01foo` and `foo` unify to one IR symbol.
/// * On Mach-O (which prepends `_` to normal symbols), `\x01_foo` unifies with
///   normal symbol `foo` (both emit `_foo`), while `\x01foo` without a leading
///   underscore keeps its `\x01` marker so `whizzler-object` emits `foo` verbatim.
pub(crate) fn canonical_symbol_name_for_target(name: &str, darwin: bool) -> &str {
    let Some(raw) = name.strip_prefix('\x01') else {
        return name;
    };
    if darwin {
        raw.strip_prefix('_').unwrap_or(name)
    } else {
        raw
    }
}

pub(crate) fn canonical_symbol_name<'a>(tcx: TyCtxt<'_>, name: &'a str) -> &'a str {
    canonical_symbol_name_for_target(name, tcx.sess.target.is_like_darwin)
}

/// Canonical whizzler IR symbol name of a monomorphized instance.
#[inline]
pub(crate) fn instance_symbol_name<'tcx>(tcx: TyCtxt<'tcx>, instance: rustc_middle::ty::Instance<'tcx>) -> &'tcx str {
    canonical_symbol_name(tcx, tcx.symbol_name(instance).name)
}

/// Assembler spelling of a canonical whizzler IR symbol name.
#[inline]
pub(crate) fn asm_symbol_name(name: &str, darwin: bool) -> String {
    if let Some(raw) = name.strip_prefix('\x01') {
        raw.to_string()
    } else if darwin {
        format!("_{name}")
    } else {
        name.to_string()
    }
}

type PartitionFn = for<'tcx> fn(TyCtxt<'tcx>, ()) -> rustc_middle::mono::MonoItemPartitions<'tcx>;

/// rustc's `collect_and_partition_mono_items`.
static DEFAULT_PARTITION: std::sync::OnceLock<PartitionFn> = std::sync::OnceLock::new();

/// rustc's partitioning, except for a library that writes its module for
/// the whole-program mode (see `lto`) while rustc will not link its CGUs
/// into one (`-C linker-plugin-lto`, what cargo passes the dependencies of
/// a `lto = true` profile): its CGUs become one, so that the module holds
/// the whole crate (and is optimized as one, as without the flag).
fn partition_mono_items(tcx: TyCtxt<'_>, (): ()) -> rustc_middle::mono::MonoItemPartitions<'_> {
    use rustc_middle::mono::{CodegenUnit, MonoItemPartitions};
    let parts = DEFAULT_PARTITION.get().expect("rustc's partitioning")(tcx, ());
    let sess = tcx.sess;
    if parts.codegen_units.len() <= 1
        || !sess.opts.cg.linker_plugin_lto.enabled()
        || !matches!(driver::lto_role(tcx), lto::Role::Write(_))
    {
        return parts;
    }
    let mut one = CodegenUnit::new(parts.codegen_units[0].name());
    for cgu in parts.codegen_units {
        one.items_mut().extend(cgu.items().iter().map(|(k, v)| (*k, *v)));
    }
    one.compute_size_estimate();
    one.make_primary();
    MonoItemPartitions { codegen_units: tcx.arena.alloc_from_iter([one]), all_mono_items: parts.all_mono_items }
}
