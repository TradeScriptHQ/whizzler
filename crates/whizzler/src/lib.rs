//! whizzler facade: IR module in, object file out.
//!
//! ```text
//! verify -> whizzler_opt::optimize_module -> verify -> per-function codegen
//! (parallel, one CodegenContext per thread) -> object writer
//! ```

use std::sync::atomic::{AtomicUsize, Ordering};

mod generic_cache;

pub use whizzler_codegen as codegen;
pub use whizzler_codegen::{CodegenError, CompiledFunction, TargetIsa, TlsModel, TlsOptions, Triple};
pub use whizzler_ir as ir;
pub use whizzler_opt::{InlinePolicy, OptLevel};

#[derive(Clone, Debug)]
pub struct CompileOptions {
    /// LLVM-style target triple, e.g. `aarch64-apple-darwin` or `arm64-apple-macosx11.0.0`.
    pub triple: String,
    pub opt_level: OptLevel,
    /// Run the IR verifier before and after optimization.
    pub verify: bool,
    /// Worker threads for per-function work (0 = available parallelism).
    pub threads: usize,
    /// Put each function in its own section (enables dead-stripping). On
    /// Mach-O every object uses `MH_SUBSECTIONS_VIA_SYMBOLS`, which gives
    /// the same effect, so this flag is currently a no-op there.
    pub function_sections: bool,
    /// `(wrapper, target)` symbol names: calls of the imported `wrapper`
    /// go straight to `target` (after optimization, which knows the
    /// wrappers by name). For wrappers the caller knows to only forward,
    /// such as the allocator shim of the crate being linked.
    pub import_redirects: Vec<(String, String)>,
    /// The allocator entry points, when they are known to end in the C
    /// allocator: calls whose alignment is known to be small enough (after
    /// optimization) call the C function directly.
    pub system_alloc: Option<SystemAlloc>,
    /// Rust statics visible to other input modules but private to the final
    /// executable. Resolve them after optimization to preserve its inlining
    /// decisions for code that remains live.
    pub private_statics: Vec<String>,
    /// How freely shared bodies are copied (see [`InlinePolicy`]).
    pub inline_policy: InlinePolicy,
    /// ELF thread-local models the output allows (the default, general dynamic, is always valid).
    pub tls: TlsOptions,
}

/// Allocator entry points that end in the C allocator the way Rust's
/// `System` does on Unix: `malloc(size)` / `realloc(ptr, new_size)` when
/// `align <= 16 && align <= size`, `free(ptr)` always.
#[derive(Clone, Debug)]
pub struct SystemAlloc {
    /// Symbol names of `alloc(size, align)`, `dealloc(ptr, size, align)`
    /// and `realloc(ptr, old_size, align, new_size)`.
    pub names: [String; 3],
    /// The alignment `malloc` gives blocks of every size (16 on Apple
    /// platforms; 1 when only `align <= size` is known to be enough, and
    /// then a constant size is needed for alignments above 1: a size of
    /// zero is not allowed by the entry points' contract).
    pub malloc_align: u64,
}

impl Default for CompileOptions {
    fn default() -> Self {
        CompileOptions {
            triple: Triple::host().text,
            opt_level: OptLevel::O0,
            verify: false,
            threads: 0,
            function_sections: true,
            import_redirects: Vec::new(),
            private_statics: Vec::new(),
            inline_policy: InlinePolicy::Default,
            system_alloc: None,
            tls: TlsOptions::default(),
        }
    }
}

#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

impl From<CodegenError> for Error {
    fn from(e: CodegenError) -> Self {
        Error(e.to_string())
    }
}

/// Looks up the instruction-set backend for `triple`.
pub fn lookup_isa(triple: &str) -> Result<Box<dyn TargetIsa>, Error> {
    lookup_isa_with_tls(triple, TlsOptions::default())
}

/// [`lookup_isa`] for an output whose thread-locals may use the models `tls` allows.
pub fn lookup_isa_with_tls(triple: &str, tls: TlsOptions) -> Result<Box<dyn TargetIsa>, Error> {
    use codegen::{Arch, OperatingSystem as Os};
    let t = Triple::parse(triple).map_err(Error)?;
    // One arm per supported (architecture, OS) pair: a target without its
    // own ABI and object-format support must be refused, not compiled with
    // another platform's conventions.
    match (t.arch, t.os) {
        (Arch::Aarch64, Os::Darwin | Os::Linux) => Ok(whizzler_aarch64::isa(t)),
        (Arch::X86_64, Os::Darwin | Os::Linux) => Ok(whizzler_x86_64::isa_with_tls(t, tls)),
        _ => Err(Error(format!(
            "target `{triple}` is not supported by whizzler yet (supported: aarch64-apple-darwin, aarch64-unknown-linux-gnu, aarch64-unknown-linux-musl, x86_64-apple-darwin, x86_64-unknown-linux-gnu, x86_64-unknown-linux-musl, wasm32-unknown-unknown, wasm32-wasip1)"
        ))),
    }
}

static OPT_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CODEGEN_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Time spent optimizing and generating code (instruction selection to
/// object file) by the compilations of this process so far, summed over
/// threads: the phases `whizzler timings` reports.
pub fn phase_times() -> (std::time::Duration, std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    (std::time::Duration::from_nanos(OPT_NANOS.load(Relaxed)), std::time::Duration::from_nanos(CODEGEN_NANOS.load(Relaxed)))
}

static PHASE_TIMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns on [`phase_times`] for this process. Off by default: a build that
/// does not ask for them reads no clock for them.
pub fn enable_phase_times() {
    PHASE_TIMES.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// When the phase starts, if [`phase_times`] are on.
fn phase_start() -> Option<std::time::Instant> {
    PHASE_TIMES.load(std::sync::atomic::Ordering::Relaxed).then(std::time::Instant::now)
}

fn add_phase_time(counter: &std::sync::atomic::AtomicU64, since: Option<std::time::Instant>) {
    if let Some(since) = since {
        let nanos = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
        counter.fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Statistics of one [`compile_module_with_stats`] run.
#[derive(Clone, Debug, Default)]
pub struct CompileStats {
    pub functions: usize,
    /// IR instructions placed in function layouts (after optimization).
    pub ir_insts: usize,
    pub machine_insts: usize,
    pub code_bytes: usize,
    pub threads_used: usize,
}

/// Optimizes and compiles `module`, returning the bytes of a relocatable
/// object file for `opts.triple`.
pub fn compile_module(module: ir::Module, opts: &CompileOptions) -> Result<Vec<u8>, Error> {
    compile_module_with_stats(module, opts).map(|(o, _)| o)
}

pub fn compile_module_with_stats(module: ir::Module, opts: &CompileOptions) -> Result<(Vec<u8>, CompileStats), Error> {
    compile_module_hooked(module, opts, None)
}

/// [`compile_module_with_stats`]; `after_inline` sees the module between
/// the optimizer's two phases (see `whizzler_opt::optimize_module_hooked`).
pub fn compile_module_hooked(
    mut module: ir::Module,
    opts: &CompileOptions,
    after_inline: Option<&mut dyn FnMut(&ir::Module)>,
) -> Result<(Vec<u8>, CompileStats), Error> {
    let isa = lookup_isa_with_tls(&opts.triple, opts.tls)?;
    // `WHIZZLER_TIME=1`: the wall time of each phase, to stderr.
    let time = std::env::var_os("WHIZZLER_TIME").is_some_and(|v| !v.is_empty() && v != "0");
    let mut clock = std::time::Instant::now();
    let mut phases: Vec<(&str, std::time::Duration)> = Vec::new();
    let mut lap = |name: &'static str| {
        if time {
            let now = std::time::Instant::now();
            phases.push((name, now - clock));
            clock = now;
        }
    };
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(e.to_string()))?;
    }
    let started = phase_start();
    whizzler_opt::optimize_module_hooked_for_target(&mut module, opts.opt_level, after_inline, &opts.triple, opts.inline_policy);
    add_phase_time(&OPT_NANOS, started);
    lap("optimize");
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(format!("after optimization: {e}")))?;
    }
    if module.decls.unwind {
        for body in module.bodies.iter_mut().flatten() {
            ir::unwind::split_unwind_edges(body);
        }
    }
    if let Some(sa) = &opts.system_alloc {
        call_system_allocator(&mut module, sa);
    }
    for (from, to) in &opts.import_redirects {
        module.decls.redirect_import(from, to);
    }
    if !opts.private_statics.is_empty() {
        for name in &opts.private_statics {
            if let Some(id) = module.decls.data_by_name(name) {
                module.decls.datas[id.index()].linkage = ir::Linkage::Local;
            }
        }
        whizzler_opt::inline::remove_dead_functions(&mut module);
    }
    lap("prepare");
    let started = phase_start();
    let (funcs, dirty, mut stats) = compile_functions_tracked(&*isa, &module, opts.threads)?;
    lap("codegen");
    let object_opts = whizzler_object::ObjectOptions { unwind_info: true, fold_identical: opts.opt_level != OptLevel::O0 };
    let obj = whizzler_object::write_object(isa.triple(), &module.decls, &funcs, &object_opts)
        .map_err(|e| Error(e.to_string()))?;
    if let Ok(patch_dir) = std::env::var("WHIZZLER_HOTPATCH_DIR")
        && !patch_dir.is_empty()
    {
        emit_hotpatch_object(&patch_dir, isa.triple(), &module.decls, &funcs, &dirty);
    }
    add_phase_time(&CODEGEN_NANOS, started);
    lap("object");
    stats.code_bytes = funcs.iter().map(|(_, f)| f.code.len()).sum();
    // The object is written: a large module and its code are freed on
    // another thread (55 ms for carnet's bench executable, on the thread
    // the link waits for). If the thread cannot be started, the closure
    // is dropped here.
    if funcs.len() >= 2048 {
        let _ = std::thread::Builder::new().spawn(move || drop((funcs, module)));
    } else {
        drop(funcs);
        drop(module);
    }
    if time {
        lap("free");
        let text: Vec<String> = phases.iter().map(|(n, d)| format!("{n} {:.1}", d.as_secs_f64() * 1e3)).collect();
        eprintln!("[whizzler] phases (ms): {}", text.join(", "));
    }
    Ok((obj, stats))
}

/// Fast hot-patch-only compilation path used by `whizzlerd` inside `after_analysis`:
/// optimizes and compiles only the hot-patch module and writes `.patch.jit`/`.patch.o`/`.patch.syms`,
/// completely skipping full-crate object emission.
pub fn compile_hotpatch_module(
    mut module: ir::Module,
    opts: &CompileOptions,
    patch_dir: &str,
) -> Result<(), Error> {
    let isa = lookup_isa_with_tls(&opts.triple, opts.tls)?;
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(e.to_string()))?;
    }
    whizzler_opt::optimize_module_hooked_for_target(&mut module, opts.opt_level, None, &opts.triple, opts.inline_policy);
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(format!("after optimization: {e}")))?;
    }
    if module.decls.unwind {
        for body in module.bodies.iter_mut().flatten() {
            ir::unwind::split_unwind_edges(body);
        }
    }
    if let Some(sa) = &opts.system_alloc {
        call_system_allocator(&mut module, sa);
    }
    for (from, to) in &opts.import_redirects {
        module.decls.redirect_import(from, to);
    }
    let (funcs, dirty, _stats) = compile_functions_tracked(&*isa, &module, opts.threads)?;
    emit_hotpatch_object(patch_dir, isa.triple(), &module.decls, &funcs, &dirty);
    Ok(())
}

/// Emit the stub after the sidecar writer supplies its content-dependent
/// symbol. The archive and the sidecar can then be checked as a pair.
pub fn compile_module_deferred_with_marker(
    mut module: ir::Module,
    opts: &CompileOptions,
    after_inline: &mut dyn FnMut(&ir::Module) -> Result<String, String>,
) -> Result<Vec<u8>, Error> {
    let isa = lookup_isa(&opts.triple)?;
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(e.to_string()))?;
    }
    let mut marker = Err("deferred module was not written".to_owned());
    let started = phase_start();
    module.decls.x86_64 = opts.triple.starts_with("x86_64-");
    whizzler_opt::optimize_module_early(&mut module, opts.opt_level, &mut |m| marker = after_inline(m));
    add_phase_time(&OPT_NANOS, started);
    stub_object(&*isa, &marker.map_err(Error)?)
}

pub const DEFERRED_SYMBOL_PREFIX: &str = "__whizzler_deferred_native_code_";

/// Read the archive index, including when its sidecar is missing.
/// Reading individual archive ranges avoids loading object code or metadata.
pub fn deferred_symbol(rlib: &std::path::Path, crate_marker: Option<&str>) -> Option<String> {
    use object::read::{ReadCache, archive::ArchiveFile};
    let file = ReadCache::new(std::fs::File::open(rlib).ok()?);
    let archive = ArchiveFile::parse(&file).ok()?;
    archive.symbols().ok()??.flatten().find_map(|symbol| {
        let name = std::str::from_utf8(symbol.name()).ok()?;
        // Mach-O decorates the marker with a leading underscore. AMD64 COFF
        // records its IR spelling directly in the archive index.
        let name = [name, name.strip_prefix('_')?].into_iter().find(|s| s.starts_with(DEFERRED_SYMBOL_PREFIX))?;
        let matches_crate = crate_marker.is_none_or(|marker| {
            name == marker || name.strip_prefix(marker).and_then(|s| s.strip_prefix('_'))
                .is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
        });
        matches_crate.then(|| name.to_owned())
    })
}

/// The object [`compile_module_deferred`] returns.
pub fn stub_object(isa: &dyn TargetIsa, marker: &str) -> Result<Vec<u8>, Error> {
    let mut stub = ir::Module::new();
    stub.decls.ptr_32 = isa.pointer_bytes() == 4;
    let id = stub.decls.declare_data(marker, ir::Linkage::Export, ir::DataKind::ReadOnly);
    stub.decls.define_data(id, 1, vec![0], Vec::new());
    let object_opts = whizzler_object::ObjectOptions { unwind_info: true, fold_identical: false };
    whizzler_object::write_object(isa.triple(), &stub.decls, &[], &object_opts).map_err(|e| Error(e.to_string()))
}

/// See [`CompileOptions::system_alloc`].
fn call_system_allocator(module: &mut ir::Module, sa: &SystemAlloc) {
    use ir::{InstData, Linkage, Signature, Type};
    let (names, malloc_align) = (&sa.names, sa.malloc_align.max(1));
    const LIBC: [&str; 3] = ["malloc", "free", "realloc"];
    let signature = |k| match k {
        0 => Signature::new(&[Type::PTR], &[Type::PTR]),
        1 => Signature::new(&[Type::PTR], &[]),
        _ => Signature::new(&[Type::PTR, Type::PTR], &[Type::PTR]),
    };
    let ids = [0, 1, 2].map(|k| {
        // A CGU may only take the symbol's address, or have its own local
        // definition with this spelling. Such a declaration cannot serve as
        // the target of the C allocator call.
        let d = &module.decls;
        let wrapper = d.func_by_name(&names[k]).filter(|&id| d.func(id).linkage == Linkage::Import)?;
        if d.data_by_name(LIBC[k]).is_some()
            || d.func_by_name(LIBC[k]).is_some_and(|id| {
                let target = d.func(id);
                target.linkage != Linkage::Import || target.sig != signature(k)
            })
        {
            return None;
        }
        Some(wrapper)
    });
    if ids.iter().all(|i| i.is_none()) {
        return;
    }
    let mut libc: [Option<ir::FuncId>; 3] = [None; 3];
    let decls = &mut module.decls;
    let mut todo: Vec<(ir::Inst, usize)> = Vec::new();
    for body in module.bodies.iter_mut().flatten() {
        todo.clear();
        for (_, i) in body.layout_insts() {
            let InstData::Call { callee, args } = *body.inst(i) else { continue };
            let Some(k) = ids.iter().position(|&x| x == Some(callee)) else { continue };
            let a = body.list(args);
            let cst = |v: ir::Value| match body.value_inst_data(body.resolve(v)) {
                Some(&InstData::Iconst { imm, .. }) => Some(imm as u64),
                _ => None,
            };
            let small = |align: ir::Value, size: ir::Value| {
                let Some(al @ (1 | 2 | 4 | 8 | 16)) = cst(align) else { return false };
                if al <= malloc_align || cst(size).is_some_and(|s| s >= al) {
                    return true;
                }
                // GlobalAlloc requires a nonzero size. An array's byte count
                // divisible by its alignment therefore meets glibc's size test.
                match body.value_inst_data(size) {
                    Some(&InstData::Binary { op: ir::BinaryOp::Ishl, args: [_, bits] }) =>
                        cst(bits).is_some_and(|b| (b & 63) >= u64::from(al.trailing_zeros())),
                    Some(&InstData::Binary { op: ir::BinaryOp::Imul | ir::BinaryOp::Band, args }) =>
                        args.into_iter().any(|v| cst(v).is_some_and(|k| k.is_multiple_of(al))),
                    _ => false,
                }
            };
            let ok = match k {
                0 => a.len() == 2 && body.num_results(i) == 1 && small(a[1], a[0]),
                1 => a.len() == 3 && body.num_results(i) == 0,
                _ => a.len() == 4 && body.num_results(i) == 1 && small(a[2], a[3]),
            };
            if ok {
                todo.push((i, k));
            }
        }
        for &(i, k) in &todo {
            let InstData::Call { callee: old, args } = *body.inst(i) else { unreachable!() };
            let a = body.list(args);
            let (vals, n): ([ir::Value; 2], usize) = match k {
                0 => ([a[0], a[0]], 1),
                1 => ([a[0], a[0]], 1),
                _ => ([a[0], a[3]], 2),
            };
            let id = *libc[k].get_or_insert_with(|| {
                let id = decls.declare_func(LIBC[k], signature(k), Linkage::Import);
                let nounwind = decls.func(old).nounwind;
                decls.funcs[id.index()].nounwind |= nounwind;
                id
            });
            let args = body.make_list(&vals[..n]);
            body.insts[i.index()] = InstData::Call { callee: id, args };
        }
    }
}

/// Runs the optimizer on `module` (exposed for tools and benchmarks).
pub fn optimize_module(module: &mut ir::Module, level: OptLevel) {
    whizzler_opt::optimize_module(module, level);
}

impl CompileStats {
}

static HOTPATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

fn emit_hotpatch_object(
    patch_dir: &str,
    triple: &codegen::Triple,
    decls: &ir::ModuleDecls,
    funcs: &[(ir::FuncId, CompiledFunction)],
    dirty: &[bool],
) {
    let mut keep = vec![false; decls.funcs.len()];
    let mut work: Vec<ir::FuncId> = Vec::new();
    let mut exported: Vec<&str> = Vec::new();
    let by_id: std::collections::HashMap<ir::FuncId, usize> =
        funcs.iter().enumerate().map(|(i, (id, _))| (*id, i)).collect();

    for ((id, _), &is_dirty) in funcs.iter().zip(dirty.iter()) {
        if !is_dirty {
            continue;
        }
        let d = decls.func(*id);
        if d.linkage == ir::Linkage::Export && d.name.starts_with("__whizzler_hp_") {
            keep[id.index()] = true;
            work.push(*id);
            exported.push(d.name.as_str());
        }
    }
    if exported.is_empty() {
        return;
    }
    // Include any local helpers transitively called by the hot-patched functions.
    while let Some(id) = work.pop() {
        let Some(&idx) = by_id.get(&id) else { continue };
        for r in &funcs[idx].1.relocs {
            if let codegen::RelocTarget::Func(callee) = r.target
                && !keep[callee.index()]
                && by_id.contains_key(&callee)
                && decls.func(callee).linkage == ir::Linkage::Local
            {
                keep[callee.index()] = true;
                work.push(callee);
            }
        }
    }
    let dirty_funcs: Vec<(ir::FuncId, CompiledFunction)> = funcs
        .iter()
        .filter(|(id, _)| keep[id.index()])
        .map(|(id, cf)| (*id, cf.clone()))
        .collect();
    // Prune DataDecls not transitively referenced by dirty_funcs so unrelated
    // vtables/closures in the same CGU don't pull missing local symbols into patch.o.
    let mut keep_data = vec![false; decls.datas.len()];
    let mut data_work: Vec<ir::DataId> = Vec::new();
    for (_, cf) in &dirty_funcs {
        for r in &cf.relocs {
            if let codegen::RelocTarget::Data(d) = r.target && !keep_data[d.index()] {
                keep_data[d.index()] = true;
                data_work.push(d);
            }
        }
    }
    while let Some(d) = data_work.pop() {
        for r in &decls.data(d).relocs {
            if let ir::Symbol::Data(dep) = r.target && !keep_data[dep.index()] {
                keep_data[dep.index()] = true;
                data_work.push(dep);
            }
        }
    }
    let mut patch_decls = decls.clone();
    for (i, d) in patch_decls.datas.iter_mut().enumerate() {
        if !keep_data[i] {
            d.linkage = ir::Linkage::Import;
            d.bytes.clear();
            d.relocs.clear();
            d.used = false;
        }
    }
    let opts = whizzler_object::ObjectOptions { unwind_info: true, fold_identical: false };
    let Ok(bytes) = whizzler_object::write_object(triple, &patch_decls, &dirty_funcs, &opts) else {
        return;
    };
    let dir = std::path::Path::new(patch_dir);
    let _ = std::fs::create_dir_all(dir);
    let seq = HOTPATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let stem = format!("{}-{seq}", std::process::id());
    let _ = std::fs::write(dir.join(format!("{stem}.patch.o")), bytes);
    let _ = std::fs::write(dir.join(format!("{stem}.patch.syms")), exported.join("\n"));
    if triple.arch == codegen::Arch::Aarch64
        && let Some(jit_bytes) = build_jit_patch_bundle(&patch_decls, &dirty_funcs, &keep_data)
    {
        let _ = std::fs::write(dir.join(format!("{stem}.patch.jit")), jit_bytes);
    }
}

fn build_jit_patch_bundle(
    decls: &ir::ModuleDecls,
    funcs: &[(ir::FuncId, CompiledFunction)],
    keep_data: &[bool],
) -> Option<Vec<u8>> {
    use codegen::{RelocKind, RelocTarget};
    use std::collections::HashMap;

    let mut func_index: HashMap<ir::FuncId, u32> = HashMap::new();
    for (i, (id, _)) in funcs.iter().enumerate() {
        func_index.insert(*id, i as u32);
    }
    let mut kept_datas: Vec<ir::DataId> = Vec::new();
    let mut data_index: HashMap<ir::DataId, u32> = HashMap::new();
    for (i, &k) in keep_data.iter().enumerate() {
        if k {
            let id = ir::DataId::new(i);
            data_index.insert(id, kept_datas.len() as u32);
            kept_datas.push(id);
        }
    }
    let mut ext_syms: Vec<String> = Vec::new();
    let mut ext_index: HashMap<String, u32> = HashMap::new();
    let mut intern_ext = |name: &str| -> u32 {
        let clean = name;
        if let Some(&idx) = ext_index.get(clean) {
            return idx;
        }
        let idx = ext_syms.len() as u32;
        ext_syms.push(clean.to_string());
        ext_index.insert(clean.to_string(), idx);
        idx
    };

    let mut fn_relocs: Vec<Vec<(u32, u8, u8, u32, i64)>> = Vec::with_capacity(funcs.len());
    for (_, cf) in funcs {
        let mut out = Vec::with_capacity(cf.relocs.len());
        for r in &cf.relocs {
            let kind: u8 = match r.kind {
                RelocKind::Arm64Call26 => 1,
                RelocKind::Arm64Page21 => 2,
                RelocKind::Arm64PageOff12 => 3,
                RelocKind::Arm64GotPage21 => 4,
                RelocKind::Arm64GotPageOff12 => 5,
                RelocKind::Abs64 => 6,
                _ => return None,
            };
            let (t_kind, t_idx): (u8, u32) = match r.target {
                RelocTarget::Func(f) => {
                    if let Some(&idx) = func_index.get(&f) {
                        (0, idx)
                    } else {
                        (2, intern_ext(&decls.func(f).name))
                    }
                }
                RelocTarget::Data(d) => {
                    if let Some(&idx) = data_index.get(&d) {
                        (1, idx)
                    } else {
                        (2, intern_ext(&decls.data(d).name))
                    }
                }
                RelocTarget::LibCall(lc) => (2, intern_ext(lc.symbol_name())),
                _ => return None,
            };
            out.push((r.offset, kind, t_kind, t_idx, r.addend));
        }
        fn_relocs.push(out);
    }

    let mut data_relocs: Vec<Vec<(u32, u8, u32, i64)>> = Vec::with_capacity(kept_datas.len());
    for &did in &kept_datas {
        let d = decls.data(did);
        let mut out = Vec::with_capacity(d.relocs.len());
        for r in &d.relocs {
            let (t_kind, t_idx): (u8, u32) = match r.target {
                ir::Symbol::Func(f) => {
                    if let Some(&idx) = func_index.get(&f) {
                        (0, idx)
                    } else {
                        (2, intern_ext(&decls.func(f).name))
                    }
                }
                ir::Symbol::Data(dep) => {
                    if let Some(&idx) = data_index.get(&dep) {
                        (1, idx)
                    } else {
                        (2, intern_ext(&decls.data(dep).name))
                    }
                }
            };
            out.push((r.offset, t_kind, t_idx, r.addend));
        }
        data_relocs.push(out);
    }

    let mut buf = Vec::with_capacity(4096);
    buf.extend_from_slice(b"WJ1\0");
    buf.extend_from_slice(&(funcs.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(kept_datas.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(ext_syms.len() as u32).to_le_bytes());
    for sym in &ext_syms {
        buf.extend_from_slice(&(sym.len() as u32).to_le_bytes());
        buf.extend_from_slice(sym.as_bytes());
    }
    for (di, &did) in kept_datas.iter().enumerate() {
        let d = decls.data(did);
        buf.extend_from_slice(&(d.align.max(1) as u32).to_le_bytes());
        buf.extend_from_slice(&(d.bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&d.bytes);
        let rels = &data_relocs[di];
        buf.extend_from_slice(&(rels.len() as u32).to_le_bytes());
        for &(off, tk, ti, add) in rels {
            buf.extend_from_slice(&off.to_le_bytes());
            buf.push(tk);
            buf.extend_from_slice(&ti.to_le_bytes());
            buf.extend_from_slice(&add.to_le_bytes());
        }
    }
    for (fi, (fid, cf)) in funcs.iter().enumerate() {
        let d = decls.func(*fid);
        let is_export = u8::from(d.linkage == ir::Linkage::Export && d.name.starts_with("__whizzler_hp_"));
        buf.extend_from_slice(&(d.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(d.name.as_bytes());
        buf.push(is_export);
        buf.extend_from_slice(&(cf.code.len() as u32).to_le_bytes());
        buf.extend_from_slice(&cf.code);
        let rels = &fn_relocs[fi];
        buf.extend_from_slice(&(rels.len() as u32).to_le_bytes());
        for &(off, kind, tk, ti, add) in rels {
            buf.extend_from_slice(&off.to_le_bytes());
            buf.push(kind);
            buf.push(tk);
            buf.extend_from_slice(&ti.to_le_bytes());
            buf.extend_from_slice(&add.to_le_bytes());
        }
    }
    Some(buf)
}

/// Compiles every defined function of `module` (in parallel when worth it).
/// Results are in `FuncId` order.
pub fn compile_functions(
    isa: &dyn TargetIsa,
    module: &ir::Module,
    threads: usize,
) -> Result<(Vec<(ir::FuncId, CompiledFunction)>, CompileStats), Error> {
    let (funcs, _, stats) = compile_functions_tracked(isa, module, threads)?;
    Ok((funcs, stats))
}

fn compile_functions_tracked(
    isa: &dyn TargetIsa,
    module: &ir::Module,
    threads: usize,
) -> Result<(Vec<(ir::FuncId, CompiledFunction)>, Vec<bool>, CompileStats), Error> {
    let work: Vec<(ir::FuncId, &ir::Function)> = module.defined_funcs().collect();
    let sizes: Vec<usize> = work.iter().map(|(_, f)| f.num_live_insts()).collect();
    let total: usize = sizes.iter().sum();
    let max_threads = if threads == 0 { ir::threads::limit() } else { threads };
    let nthreads = max_threads.min(work.len()).min(1 + total / 2000).max(1);
    let mut stats = CompileStats { functions: work.len(), ir_insts: total, threads_used: nthreads, ..Default::default() };
    let decls = &module.decls;
    let mut out: Vec<Option<Result<(CompiledFunction, bool), CodegenError>>> = (0..work.len()).map(|_| None).collect();
    let cache = isa.cache_features().and_then(|features| {
        ir::body_cache::FunctionCache::open(module, "codegen", || (isa.name(), &isa.triple().text, features))
    });
    let gcache = generic_cache::global();
    let gcache_hits = AtomicUsize::new(0);
    let gcache_misses = AtomicUsize::new(0);
    let compile = |k: usize, ctx: &mut codegen::CodegenContext| {
        let (id, f) = work[k];
        let key = cache.as_ref().and_then(|c| c.key(f, decls));
        if let (Some(c), Some(key)) = (&cache, key)
            && let Some(compiled) = c.restore(id, key) {
            return Ok((compiled, false));
        }
        let canon = gcache.and_then(|_| generic_cache::GenericCache::canonicalize_default(isa, decls, f));
        if let (Some(gc), Some(canon)) = (gcache, canon.as_ref())
            && let Some(compiled) = gc.lookup(canon)
        {
            gcache_hits.fetch_add(1, Ordering::Relaxed);
            if let (Some(c), Some(key)) = (&cache, key) {
                c.record(id, key, &compiled);
            }
            return Ok((compiled, true));
        }
        if canon.is_some() {
            gcache_misses.fetch_add(1, Ordering::Relaxed);
        }
        let compiled = isa.compile_function(decls, f, ctx)?;
        if let (Some(gc), Some(canon)) = (gcache, canon.as_ref()) {
            gc.store(canon, &compiled);
        }
        if let (Some(c), Some(key)) = (&cache, key) {
            c.record(id, key, &compiled);
        }
        Ok((compiled, true))
    };
    if nthreads <= 1 {
        let mut ctx = codegen::CodegenContext::new();
        for (k, result) in out.iter_mut().enumerate() {
            *result = Some(compile(k, &mut ctx));
        }
    } else {
        let mut order: Vec<usize> = (0..work.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(sizes[k]));
        let next = AtomicUsize::new(0);
        let results = std::sync::Mutex::new(Vec::with_capacity(work.len()));
        let worker = || {
            let mut ctx = codegen::CodegenContext::new();
            let mut local = Vec::new();
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= order.len() {
                    break;
                }
                let k = order[i];
                local.push((k, compile(k, &mut ctx)));
            }
            results.lock().unwrap().append(&mut local);
        };
        if threads == 0 {
            stats.threads_used = ir::threads::run(nthreads, worker);
        } else {
            ir::threads::run_exactly(nthreads, worker);
        }
        for (k, r) in results.into_inner().unwrap() {
            out[k] = Some(r);
        }
    }
    let mut funcs = Vec::with_capacity(work.len());
    let mut dirty = Vec::with_capacity(work.len());
    for (k, r) in out.into_iter().enumerate() {
        let (cf, is_dirty) = r.unwrap()?;
        stats.machine_insts += cf.num_insts as usize;
        funcs.push((work[k].0, cf));
        dirty.push(is_dirty);
    }
    if let Some(c) = cache { c.publish(); }
    let hits = gcache_hits.load(Ordering::Relaxed);
    let misses = gcache_misses.load(Ordering::Relaxed);
    if (hits > 0 || misses > 0)
        && std::env::var_os("WHIZZLER_GENERIC_CACHE_STATS").is_some_and(|v| !v.is_empty() && v != "0")
    {
        eprintln!("[whizzler] generic-cache: {hits} hits, {misses} misses ({:.1}%)", 100.0 * hits as f64 / (hits + misses) as f64);
    }
    Ok((funcs, dirty, stats))
}
