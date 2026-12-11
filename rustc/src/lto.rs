//! Whole-program mode (`WHIZZLER_LTO=1`; `whizzler` sets `WHIZZLER_LTO=auto` for
//! release profiles), whizzler's equivalent of fat LTO.
//!
//! * A library (an `rlib`, also when the same compilation makes a
//!   `staticlib` or a `cdylib` of it) writes its crate module next to the
//!   rlib (`lib<name>.whizzler-lto`), with the names of the functions only Rust code
//!   can reference: the module as it is between the optimizer's two phases
//!   (inlined into, through the early pipeline, each body marked
//!   `pre_opt`), so that the executable does not redo that work. With
//!   `WHIZZLER_LTO_RAW=1`, the module before the optimizer ran.
//! * An executable loads the modules of all its Rust dependencies, links
//!   them with its own into one module, makes local every function that
//!   only Rust code references (not the entry point, `#[no_mangle]`, std's
//!   internal symbols, what assembly names), then optimizes and compiles
//!   that module with whizzler's per-function parallelism. Its own code
//!   inlines the libraries' functions; a library's body only takes a callee
//!   that became local with one call site; constant propagation,
//!   dead-function removal and identical-code folding cross crates. The
//!   dependencies' own objects stay in their rlibs: the linker only loads
//!   an archive member for an undefined symbol, and the module defines
//!   everything they did.
//!
//! * A Rust `dylib`, with `WHIZZLER_DYLIB_LTO=1`, does what an executable does
//!   with the crates it links statically (its dependency format; the
//!   dylibs it links dynamically stay boundaries), under its export
//!   contract ([`Exports`]: what rustc lists for the linker as the dylib's
//!   exported symbols, metadata symbol included). Those names are roots of
//!   the walk that selects bodies, and are never made local; every other
//!   function only Rust code references is.
//!
//! * A WebAssembly `cdylib` does what an executable does, under the
//!   contract of its exports (`#[no_mangle]`, `#[export_name]`, what its
//!   dependencies export): those names stay roots and keep their linkage.
//!
//! * `-C lto` (cargo's `lto = true`, "fat" or "thin") turns the mode on for
//!   the crate that links, as `WHIZZLER_LTO=1` does, but quietly falls back
//!   like `WHIZZLER_LTO=auto`; cargo builds its dependencies with
//!   `-C linker-plugin-lto`, which makes a library write its module (its
//!   CGUs then become one, see `partition_mono_items`). rustc links no Rust
//!   object of an rlib under `-C lto`: the ones whose code the step did not
//!   merge are linked again from their rlibs ([`relink_upstream_objects`]).
//!
//! Crates without such a file (the prebuilt std, LLVM-compiled crates) are
//! boundaries. A boundary that is not from the sysroot can reference a
//! dependency's function or static. For an executable, the step reads what
//! the boundary's objects leave undefined and keeps those names as they
//! are (roots, never local), so the boundary links against the module and
//! the rest of the program is still optimized whole. A dylib with such a
//! boundary is built without the whole-program step.

pub(crate) mod library;
mod pruned;

use std::path::{Path, PathBuf};

use rustc_hir::def_id::LOCAL_CRATE;
use rustc_middle::ty::TyCtxt;
use rustc_structures::CrateType;

use crate::backend::ir;

const MAGIC: &str = "whizzler-lto 2";
const MAGIC_BIN: &str = "whizzler-lto 3";
const MAGIC_WIRE: &str = "whizzler-lto 5";
pub(crate) const GENERATED_ASM_EXT: &str = "whizzler-helpers.asm.o";

#[derive(Clone, Debug)]
pub(crate) struct AssemblyHelper {
    pub module: PathBuf,
    pub bytes: Box<[u8]>,
}

/// What the whole-program mode asks of a module.
#[derive(Clone, Debug, Default)]
pub(crate) enum Role {
    #[default]
    None,
    /// Write the crate module to this path.
    Write(PathBuf),
    /// Link the modules at these paths into the crate module.
    ///
    /// `exports` is `None` for an executable: nothing outside the program
    /// names a function only Rust code references. A Rust `dylib` gives the
    /// names other images link against ([`Exports`]): they stay roots of
    /// the reachability walk and keep their linkage.
    Link { paths: Vec<PathBuf>, helpers: Vec<AssemblyHelper>, localize_statics: bool, exports: Option<Exports> },
}

/// The export contract of a Rust `dylib` linked by the whole-program step
/// (`WHIZZLER_DYLIB_LTO=1`): what rustc hands the linker as the dylib's
/// exported symbols (`CrateInfo::exported_symbols`), i.e. the Rust-level
/// exports of this crate and of every crate it links statically (public
/// items, what their inline and generic functions reach, shared generics),
/// the `#[no_mangle]`/`extern` symbols, and the crate metadata symbol.
/// Sorted and deduplicated: it is part of the cache keys.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Exports(Vec<String>);

impl Exports {
    pub(crate) fn new(names: impl IntoIterator<Item = String>) -> Exports {
        let mut names: Vec<String> = names.into_iter().filter(|n| !n.is_empty()).collect();
        names.sort_unstable();
        names.dedup();
        Exports(names)
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.0.binary_search_by(|n| n.as_str().cmp(name)).is_ok()
    }

    pub(crate) fn names(&self) -> &[String] {
        &self.0
    }

    /// Adds the contract to a cache key.
    pub(crate) fn key_into(&self, k: &mut Key) {
        k.field(b"dylib exports 1");
        k.field(&(self.0.len() as u64).to_le_bytes());
        for n in &self.0 {
            k.field(n.as_bytes());
        }
    }
}

/// Whether the whole-program step may make the definition `name` local:
/// only Rust code references it (`private`), no assembly names it, and,
/// in a Rust `dylib`, it is not part of the export contract.
pub(crate) fn internalizable<S: std::hash::BuildHasher>(
    name: &str,
    private: &std::collections::HashSet<String, S>,
    asm_syms: &std::collections::HashSet<String, S>,
    exports: Option<&Exports>,
) -> bool {
    private.contains(name) && !asm_syms.contains(name) && !exports.is_some_and(|e| e.contains(name))
}

/// The largest zeroed static [`freeze_unwritten_statics`] moves to
/// read-only data.
const MAX_FROZEN_ZEROED: usize = 256;

/// Makes read-only the statics of a whole program that nothing writes
/// (LLVM's `globalopt` does the same): a Rust-private, writable or zeroed
/// static whose address is only ever the address of a plain or atomic
/// load, or the source of a copy, in a function the program can run, and
/// is held by no data it can reach. Its loads then fold to its contents,
/// and what they guarded goes: std's alloc-error `HOOK` (never set: the
/// default hook is called directly), `Backtrace`'s and `std_detect`'s
/// caches on wasm. The atomic loads of such a static become plain loads:
/// no store publishes anything through it. Returns how many statics
/// changed.
pub(crate) fn freeze_unwritten_statics<S: std::hash::BuildHasher>(
    m: &mut ir::Module,
    private: &std::collections::HashSet<String, S>,
    asm_syms: &std::collections::HashSet<String, S>,
    exports: Option<&Exports>,
) -> usize {
    use ir::{DataKind, InstData, Linkage, MemFlags, MemOpKind, Symbol};
    if crate::env_flag("WHIZZLER_NO_FREEZE_STATICS") {
        return 0;
    }
    let datas = &m.decls.datas;
    let mut frozen: Vec<bool> = datas
        .iter()
        .map(|d| {
            // (A large zeroed one would take its size in the file.)
            (d.kind == DataKind::Writable || (d.kind == DataKind::Zeroed && d.bytes.len() <= MAX_FROZEN_ZEROED))
                && d.section.is_none()
                && matches!(d.linkage, Linkage::Local | Linkage::Hidden | Linkage::Export)
                && (d.linkage == Linkage::Local || internalizable(&d.name, private, asm_syms, exports))
        })
        .collect();
    // What the program can run (LLVM's `globaldce` before `globalopt`): a
    // store in a function nothing calls (std's `set_output_capture`, for
    // the test harness) writes nothing.
    let (live_f, live_d) = compute_live_symbols(m);
    // An address held in data can be loaded and written through.
    for (_, d) in datas.iter().enumerate().filter(|(i, _)| live_d[*i]) {
        for r in &d.relocs {
            if let Symbol::Data(t) = r.target {
                frozen[t.index()] = false;
            }
        }
    }
    if !frozen.contains(&true) {
        return 0;
    }
    // Every use of each address must only read through it.
    let mut bad = Vec::new();
    for f in m.bodies.iter().enumerate().filter(|(i, _)| live_f[*i]).filter_map(|(_, b)| b.as_ref()) {
        let target = |v: ir::Value| match *f.inst(f.value_inst(v)?) {
            InstData::SymbolAddr { sym: Symbol::Data(d), .. } if frozen[d.index()] => Some(d),
            _ => None,
        };
        for (_, inst) in f.layout_insts() {
            let reads = |v: ir::Value| match *f.inst(inst) {
                // A volatile load is an access the program performs, not
                // a read to fold (LLVM's `globalopt` keeps those too).
                InstData::Load { addr, flags, .. } => !flags.contains(MemFlags::VOLATILE) && f.resolve(addr) == f.resolve(v),
                InstData::AtomicLoad { addr, .. } => f.resolve(addr) == f.resolve(v),
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, src, len] } => {
                    let v = f.resolve(v);
                    f.resolve(src) == v && f.resolve(dst) != v && f.resolve(len) != v
                }
                _ => false,
            };
            f.for_each_arg(inst, |v| {
                if let Some(d) = target(v)
                    && !reads(v)
                {
                    bad.push(d);
                }
            });
        }
    }
    for d in bad {
        frozen[d.index()] = false;
    }
    let mut count = 0;
    for (d, _) in frozen.iter().enumerate().filter(|(_, f)| **f) {
        let dd = &mut m.decls.datas[d];
        if dd.kind == DataKind::Zeroed {
            dd.bytes.iter_mut().for_each(|b| *b = 0);
        }
        dd.kind = DataKind::ReadOnly;
        // Constant folding only reads a definition no other object can
        // replace; only Rust code names it.
        if dd.linkage == Linkage::Export {
            dd.linkage = Linkage::Hidden;
        }
        count += 1;
    }
    if count == 0 {
        return 0;
    }
    for f in m.bodies.iter_mut().flatten() {
        let loads: Vec<_> = f
            .layout_insts()
            .filter_map(|(_, inst)| match *f.inst(inst) {
                InstData::AtomicLoad { ty, addr, .. } => match *f.inst(f.value_inst(addr)?) {
                    InstData::SymbolAddr { sym: Symbol::Data(d), .. } if frozen[d.index()] => Some((inst, ty, addr)),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        for (inst, ty, addr) in loads {
            *f.inst_mut(inst) = InstData::Load { ty, flags: MemFlags::NOTRAP.with(MemFlags::ALIGNED), addr, offset: 0 };
        }
    }
    count
}

/// The functions and data the roots of a whole program reach (what
/// another object can name, the personality routine, Mach-O
/// initializers): through calls, addresses taken and relocations.
fn compute_live_symbols(m: &ir::Module) -> (Vec<bool>, Vec<bool>) {
    use ir::{InstData, Linkage, Symbol};
    let decls = &m.decls;
    let mut live_f = vec![false; decls.funcs.len()];
    let mut live_d = vec![false; decls.datas.len()];
    let mut work = Vec::new();
    let personality = decls.personality.or_else(|| decls.func_by_name("rust_eh_personality"));
    for (i, d) in decls.funcs.iter().enumerate() {
        if d.linkage != Linkage::Local || personality.is_some_and(|p| p.index() == i) {
            work.push(Symbol::Func(ir::FuncId::new(i)));
        }
    }
    for (i, d) in decls.datas.iter().enumerate() {
        if d.is_root() {
            work.push(Symbol::Data(ir::DataId::new(i)));
        }
    }
    while let Some(sym) = work.pop() {
        match sym {
            Symbol::Func(g) => {
                if std::mem::replace(&mut live_f[g.index()], true) {
                    continue;
                }
                let Some(f) = m.bodies.get(g.index()).and_then(Option::as_ref) else { continue };
                for (_, inst) in f.layout_insts() {
                    match *f.inst(inst) {
                        InstData::Call { callee, .. } => work.push(Symbol::Func(callee)),
                        InstData::SymbolAddr { sym, .. } => work.push(sym),
                        InstData::TlsAddr { data } => work.push(Symbol::Data(data)),
                        _ => {}
                    }
                }
            }
            Symbol::Data(d) => {
                if !std::mem::replace(&mut live_d[d.index()], true) {
                    work.extend(decls.datas[d.index()].relocs.iter().map(|r| r.target));
                }
            }
        }
    }
    (live_f, live_d)
}

pub(crate) fn enabled() -> bool {
    crate::env_flag("WHIZZLER_LTO")
}

/// `-C lto` (`yes`, `fat`, `thin`): what cargo passes the crate that links
/// for a profile with `lto = true`, "fat" or "thin". The whole-program
/// mode is on for it, as with `WHIZZLER_LTO=1`, but a dependency without
/// whizzler IR only means building without the step (as `WHIZZLER_LTO=auto`).
pub(crate) fn cli_requested(sess: &rustc_session::Session) -> bool {
    use rustc_session::config::LtoCli;
    matches!(sess.opts.cg.lto, LtoCli::Yes | LtoCli::Fat | LtoCli::NoParam | LtoCli::Thin)
}

/// The crate types `-C lto` is supported for: an executable, and a
/// WebAssembly `cdylib`. Under `-C lto` rustc links no Rust object of an
/// rlib, and the objects whizzler links again ([`relink_upstream_objects`])
/// are archives the linker takes members from only for undefined symbols.
/// An executable needs nothing else; a wasm32 `cdylib`'s exports are
/// `--export` arguments, which make the linker take those members. A
/// native `cdylib` or `dylib` would lose the `#[no_mangle]` and `#[used]`
/// items of dependencies nothing references (rustc's `symbols.o`, which
/// holds them, is not made under LTO), and a `staticlib` is an archive,
/// which no linker argument reaches.
pub(crate) fn check_cli_crate_types(sess: &rustc_session::Session, types: &[CrateType]) -> Result<(), String> {
    if !cli_requested(sess) {
        return Ok(());
    }
    let wasm = sess.target.arch == rustc_target::spec::Arch::Wasm32;
    match types.iter().find(|&&t| !(t == CrateType::Executable || t == CrateType::Rlib || (t == CrateType::Cdylib && wasm))) {
        None => Ok(()),
        Some(t) => Err(format!(
            "rustc_codegen_whizzler: `-C lto` is supported for executables{} only, not for a `{t}`; \
             build without it (cargo: `lto = false`) or with `WHIZZLER_LTO=1`",
            if wasm { " and cdylibs" } else { " (and wasm32 cdylibs)" },
        )),
    }
}

/// Read the generated assembly member separately, or reject any assembly
/// that cannot accompany the merged Rust module.
fn assembly_helper(rlib: &Path, ir: &Path, allow_helpers: bool) -> Result<Option<Box<[u8]>>, ()> {
    use object::read::{ReadCache, archive::ArchiveFile};
    use std::io::{BufRead, Read};
    let mut line = String::new();
    let f = std::fs::File::open(ir).map_err(|_| ())?;
    std::io::BufReader::new(f).take(1024).read_line(&mut line).map_err(|_| ())?;
    if parse_header(line.trim_end_matches('\n')).is_none_or(|h| h.asm > 0) {
        return Err(());
    }
    let f = std::fs::File::open(rlib).map_err(|_| ())?;
    let file = ReadCache::new(f);
    let archive = ArchiveFile::parse(&file).map_err(|_| ())?;
    let mut helper = None;
    for member in archive.members() {
        let member = member.map_err(|_| ())?;
        if !member.name().ends_with(b".asm.o") {
            continue;
        }
        if !allow_helpers || !member.name().ends_with(GENERATED_ASM_EXT.as_bytes()) || helper.is_some() {
            return Err(());
        }
        let bytes = member.data(&file).map_err(|_| ())?;
        if !self_contained_helpers(bytes) {
            return Err(());
        }
        helper = Some(bytes.into());
    }
    Ok(helper)
}

fn self_contained_helpers(bytes: &[u8]) -> bool {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget, SectionFlags, SymbolKind, elf};
    let Ok(file) = object::File::parse(bytes) else { return false };
    if file.format() != object::BinaryFormat::Elf || file.architecture() != object::Architecture::X86_64
        || file.kind() != object::ObjectKind::Relocatable
    {
        return false;
    }
    let mut text = rustc_hash::FxHashSet::default();
    for sym in file.symbols() {
        if matches!(sym.kind(), SymbolKind::File | SymbolKind::Section) {
            continue;
        }
        if sym.kind() != SymbolKind::Text || !sym.is_weak() || !sym.is_definition() {
            return false;
        }
        let Ok(name) = sym.name() else { return false };
        let Some(index) = sym.section_index() else { return false };
        let Ok(section) = file.section_by_index(index) else { return false };
        if !name.starts_with("__whizzler_asm_x86_") || section.name().ok().and_then(|s| s.strip_prefix(".text.")) != Some(name)
            || !matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_GROUP) != 0)
        {
            return false;
        }
        text.insert(index);
    }
    // A helper must have no references into the Rust code or data being
    // merged. Its unwind records may refer back to its own text sections.
    !text.is_empty() && file.sections().all(|section| {
        let name = section.name().ok();
        let alloc = matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_ALLOC) != 0);
        (!alloc || section.size() == 0 || text.contains(&section.index()) || matches!(name, Some(".eh_frame" | ".note.gnu.property")))
            && section.relocations().all(|(_, reloc)| name == Some(".eh_frame") && match reloc.target() {
                RelocationTarget::Section(index) => text.contains(&index),
                RelocationTarget::Symbol(index) => file.symbol_by_index(index).ok().and_then(|s| s.section_index()).is_some_and(|s| text.contains(&s)),
                _ => false,
            })
    })
}

/// Whether a library writes its module for a dependent that asked for LTO:
/// cargo builds the dependencies of a `lto = true` profile with
/// `-C linker-plugin-lto` (only for that dependent) or with bitcode
/// embedded (for it and others), and every other one with
/// `-C embed-bitcode=no`.
fn bitcode_requested(sess: &rustc_session::Session) -> bool {
    sess.opts.cg.linker_plugin_lto.enabled()
        || (sess.opts.cg.embed_bitcode && std::env::var_os("CARGO_CRATE_NAME").is_some())
}

/// A module the step cannot use leaves the crate to be built the usual
/// way, without a word: under `whizzler`'s automatic mode and under `-C lto`
/// (`WHIZZLER_LTO=1` asks for the step by name and fails instead).
pub(crate) fn lenient() -> bool {
    is_auto_mode() || !enabled()
}

/// `WHIZZLER_DYLIB_LTO=1`: a Rust `dylib` (with `WHIZZLER_LTO` on) links the
/// modules of the crates it links statically, like an executable, under
/// its export contract ([`Exports`]).
pub(crate) fn dylib_enabled() -> bool {
    crate::env_flag("WHIZZLER_DYLIB_LTO")
}

/// The export contract of this `dylib` or `cdylib` (see [`Exports`]).
fn dylib_exports(tcx: TyCtxt<'_>, crate_type: CrateType) -> Exports {
    let info = rustc_codegen_ssa::CrateInfo::new(tcx, tcx.sess.target.cpu.to_string());
    let listed = info.exported_symbols.get(&crate_type).into_iter().flatten();
    let names = listed.flat_map(|e| {
        std::iter::once(crate::canonical_symbol_name(tcx, &e.name).to_string())
            .chain(e.link_name.as_deref().map(|n| crate::canonical_symbol_name(tcx, n).to_string()))
    });
    // (Listed already, outside wasm: the metadata section must survive.)
    let metadata = rustc_middle::middle::exported_symbols::metadata_symbol_name(tcx);
    Exports::new(names.chain(std::iter::once(metadata)))
}

/// `WHIZZLER_LTO=auto`, what `whizzler` sets for a release build whose profile
/// does not ask for LTO: the mode is on for executables, not for test
/// harnesses (a package can have dozens, each one the whole program
/// again), and an executable that cannot use it is built without a word.
/// Only for the targets where the mode is measured and tested
/// ([`auto_target`]); elsewhere `WHIZZLER_LTO=1` asks for it.
pub(crate) fn is_auto_mode() -> bool {
    std::env::var("WHIZZLER_LTO").is_ok_and(|v| v == "auto")
}

/// Targets supported by automatic release whole-program compilation.
fn auto_target(target: &rustc_target::spec::Target) -> bool {
    use rustc_target::spec::{Arch, Env, Os};
    deferred_target(target)
        || (matches!(target.os, Os::Linux) && matches!(target.env, Env::Gnu | Env::Musl) && matches!(target.arch, Arch::AArch64 | Arch::X86_64))
        || target.arch == Arch::Wasm32
}

/// Targets where the frontend can also defer native rlib code generation.
fn deferred_target(target: &rustc_target::spec::Target) -> bool {
    target.is_like_darwin || crate::is_win64(target)
}

fn sidecar(rlib: &Path) -> PathBuf {
    rlib.with_extension("whizzler-lto")
}

/// The role of this crate's (whole-crate) module.
pub(crate) fn role(tcx: TyCtxt<'_>) -> Role {
    let types = tcx.crate_types();
    // A library: an rlib, alone or with the other forms cargo's
    // `crate-type` asks of the same compilation (`["staticlib", "rlib"]`,
    // `["cdylib", "rlib"]`: one object for all of them). What a Rust
    // dependent links is the rlib, and the module goes next to it.
    let library = types.contains(&CrateType::Rlib) && !types.contains(&CrateType::Executable);
    if library {
        let name = tcx.crate_name(LOCAL_CRATE);
        // A module left by an earlier build must not outlive this rlib.
        if let rustc_session::config::OutFileName::Real(p) =
            rustc_session::output::filename_for_input(tcx.sess, CrateType::Rlib, name, tcx.output_filenames(()))
        {
            let _ = std::fs::remove_file(sidecar(&p));
        }
    }
    let asked = enabled() || cli_requested(tcx.sess) || (library && bitcode_requested(tcx.sess));
    let dev_lazy = crate::env_flag("WHIZZLER_DEV_LAZY");
    if !asked || (!dev_lazy && tcx.sess.opts.optimize == rustc_session::config::OptLevel::No) || tcx.sess.opts.incremental.is_some() {
        return Role::None;
    }
    if is_auto_mode() && !auto_target(&tcx.sess.target) {
        return Role::None;
    }
    if library {
        if tcx.is_compiler_builtins(LOCAL_CRATE) || rustc_attr_ir::find_attr!(tcx, crate, NoBuiltins) {
            return Role::None;
        }
        let name = tcx.crate_name(LOCAL_CRATE);
        let out = rustc_session::output::filename_for_input(tcx.sess, CrateType::Rlib, name, tcx.output_filenames(()));
        return match out {
            rustc_session::config::OutFileName::Real(p) => {
                if deferred_library(tcx) {
                    let name = format!("{}_{:x}", tcx.crate_name(LOCAL_CRATE), tcx.stable_crate_id(LOCAL_CRATE).as_u64());
                    *STUB.lock().unwrap() = Some(stub_marker(&name));
                }
                Role::Write(sidecar(&p))
            }
            _ => Role::None,
        };
    }
    let dylib = types == [CrateType::Dylib] && dylib_enabled();
    // A WebAssembly `cdylib` (a module whose exports JavaScript or a host
    // calls) is a whole program under the contract of its exports.
    let cdylib = types == [CrateType::Cdylib] && tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32;
    if !dylib && !cdylib && (types != [CrateType::Executable] || (is_auto_mode() && tcx.sess.opts.test)) {
        return Role::None;
    }
    let crate_type = if dylib { CrateType::Dylib } else if cdylib { CrateType::Cdylib } else { CrateType::Executable };
    use rustc_middle::middle::dependency_format::Linkage;
    let formats = tcx.dependency_formats(());
    let Some(list) = formats.get(&crate_type) else { return Role::None };
    let mut deps = Vec::new();
    let mut boundaries = Vec::new();
    let mut helpers = Vec::new();
    let allow_helpers = tcx.sess.target.os == rustc_target::spec::Os::Linux
        && tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
        && tcx.sess.opts.output_types.should_link()
        && !tcx.sess.opts.output_types.contains_key(&rustc_session::config::OutputType::Object)
        && drops_upstream_objects(tcx.sess);
    let sysroot_libs = tcx.sess.opts.sysroot.path().join("lib").join("rustlib");
    for &cnum in tcx.crates(()) {
        match list.get(cnum) {
            Some(Linkage::Static) => {}
            Some(Linkage::NotLinked) | None => continue,
            // A dylib's dynamic dependencies (and the crates they carry)
            // are other images, linked before this one: they resolve none
            // of its symbols, and it only declares theirs.
            Some(Linkage::Dynamic | Linkage::IncludedFromDylib) if dylib => continue,
            Some(_) => return warn_lto_fallback(tcx, "a dependency is linked dynamically"),
        }
        let src = tcx.used_crate_source(cnum);
        let Some(rlib) = src.rlib.as_ref() else { continue };
        let ir = sidecar(rlib);
        if ir.is_file() {
            if cli_requested(tcx.sess) {
                match assembly_helper(rlib, &ir, allow_helpers) {
                    Ok(Some(bytes)) => helpers.push(AssemblyHelper { module: ir.clone(), bytes }),
                    Ok(None) => {}
                    Err(()) => return warn_lto_fallback(tcx, &format!("crate `{}` has assembly", tcx.crate_name(cnum))),
                }
            }
            deps.push(ir);
        } else if !(rlib.starts_with(&sysroot_libs) || tcx.is_compiler_builtins(cnum)) {
            // A crate the standard backend compiled (this backend refused it): a boundary, like the sysroot's.
            boundaries.push((rlib.clone(), tcx.crate_name(cnum)));
        }
    }
    deps.sort();
    helpers.sort_unstable_by(|a, b| a.module.cmp(&b.module));
    if deps.is_empty() { return Role::None; }
    if let Some((_, name)) = boundaries.first().filter(|_| dylib || cdylib) {
        return warn_lto_fallback(tcx, &format!("crate `{name}` has no whizzler IR"));
    }
    // What the boundaries name stays what it is for them: a root of the walk that selects bodies, and never made
    // local. Their objects then find every function and static they reference in the program's one module, and
    // the rest of the program is still optimized whole (one LLVM-compiled dependency used to turn the step off).
    // What rustc's `symbols.o` names for an executable (every dependency's C-level and `#[used]` symbols: the
    // `#[no_mangle]` functions that C or C++ inside an rlib calls, as V8 calls temporal_capi) must be defined,
    // and global, in the program's one module. One the step pruned or made local sends the linker to the crate's
    // own object for it, which defines everything else of that object a second time (deno's dcore: libm's statics).
    let linked: Vec<String> = if dylib || cdylib {
        Vec::new()
    } else {
        let info = rustc_codegen_ssa::CrateInfo::new(tcx, tcx.sess.target.cpu.to_string());
        info.linked_symbols.get(&crate_type).into_iter().flatten().map(|(n, _)| crate::canonical_symbol_name(tcx, n).to_string()).collect()
    };
    let boundary_names = if boundaries.is_empty() && linked.is_empty() {
        None
    } else {
        let mut names = linked;
        for (rlib, name) in &boundaries {
            match undefined_symbols(rlib, tcx.sess.target.is_like_darwin) {
                Some(found) => names.extend(found),
                None => return warn_lto_fallback(tcx, &format!("crate `{name}` has no whizzler IR, and its objects cannot be read")),
            }
        }
        Some(Exports::new(names))
    };
    if dylib || cdylib {
        // Statics keep their linkage: the export contract names data too,
        // and a dylib's import cells are not this step's to fold.
        return Role::Link { paths: deps, helpers, localize_statics: false, exports: Some(dylib_exports(tcx, crate_type)) };
    }
    let localize_statics = crate::is_win64(&tcx.sess.target)
        && tcx.sess.opts.debuginfo == rustc_session::config::DebugInfo::None
        && tcx.sess.opts.cg.link_dead_code != Some(true)
        && !tcx.sess.opts.unstable_opts.export_executable_symbols
        && tcx.sess.opts.cg.link_args.is_empty();
    Role::Link { paths: deps, helpers, localize_statics: localize_statics && boundaries.is_empty(), exports: boundary_names }
}

/// The names the objects of `rlib` reference and do not define (as the module spells them: without Mach-O's
/// leading underscore). `None` when a member that should be an object cannot be read.
fn undefined_symbols(rlib: &Path, darwin: bool) -> Option<Vec<String>> {
    use object::read::{ReadCache, archive::ArchiveFile};
    use object::{Object as _, ObjectSymbol as _};
    let file = ReadCache::new(std::fs::File::open(rlib).ok()?);
    let archive = ArchiveFile::parse(&file).ok()?;
    let mut names = rustc_hash::FxHashSet::default();
    for member in archive.members() {
        let member = member.ok()?;
        let name = member.name();
        // The metadata and the stub that says where it is are not code.
        if name == b"lib.rmeta" || name == b"lib.rmeta-link" || !(name.ends_with(b".o") || name.ends_with(b".obj")) {
            continue;
        }
        let object = object::File::parse(member.data(&file).ok()?).ok()?;
        for symbol in object.symbols() {
            if !symbol.is_undefined() {
                continue;
            }
            let Ok(name) = symbol.name() else { continue };
            let name = if darwin { name.strip_prefix('_').unwrap_or(name) } else { name };
            if !name.is_empty() {
                names.insert(name.to_string());
            }
        }
    }
    Some(names.into_iter().collect())
}

// ---- libraries without native code ----
//
// Under `whizzler` (`WHIZZLER_LTO=auto`) the executable compiles the libraries'
// bodies again from their modules, and the objects in the rlibs are never
// loaded: making them was close to half of a library's backend time. So a
// plain rlib stops once its module is written, and its object is a stub
// that only defines a marker symbol. The module says so in its header, the
// rlib by that symbol in its symbol table.
//
// Whatever links such an rlib without the whole-program step (a test
// harness, a proc-macro, a dylib, a cdylib, a staticlib, an executable
// that fell back to its dependencies' objects) compiles the module into
// the object the library would have made ([`native_object`], kept next
// to the rlib for the next link) and links it as one of its own objects.
//
// Only when `whizzler`'s wrapper says so for this unit (`__WHIZZLER_LAZY_LIB`):
// it knows that no crate compiled by another backend can link the rlib
// (proc-macros and build scripts are LLVM's; see its
// `Invocation::deferred_side`). So not under plain cargo, not when the mode
// is asked for by name (`WHIZZLER_LTO=1`), not for host code, and
// `WHIZZLER_LAZY_LIBS=0` turns it off. Nor when the same compilation makes
// another form of the library, or the object itself is asked for
// (`--emit=obj`).

/// The marker symbol of this library's stub object, when its native code
/// is deferred.
static STUB: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

use crate::backend::{deferred_symbol, DEFERRED_SYMBOL_PREFIX};

fn stub_marker(name: &str) -> String {
    format!("{DEFERRED_SYMBOL_PREFIX}{name}")
}

/// See [`STUB`].
pub(crate) fn deferred_stub_marker() -> Option<String> {
    STUB.lock().unwrap().clone()
}

/// Clear per-invocation LTO caches between resident daemon compilations.
pub(crate) fn reset_state() {
    if let Ok(mut g) = STUB.lock() {
        *g = None;
    }
    if let Ok(mut g) = PREFETCH.lock() {
        *g = None;
    }
    ARCHIVE_IDS.reset();
    PROGRAM.reset();
    HINT.reset();
}

fn deferred_library(tcx: TyCtxt<'_>) -> bool {
    use rustc_session::config::OutputType;
    is_auto_mode()
        && deferred_target(&tcx.sess.target)
        && std::env::var_os("__WHIZZLER_LAZY_LIB").is_some()
        && !tcx.sess.opts.cg.save_temps
        && tcx.crate_types() == [CrateType::Rlib]
        && !std::env::var("WHIZZLER_LAZY_LIBS").is_ok_and(|v| v == "0")
        && !crate::env_flag("WHIZZLER_LTO_RAW")
        && tcx.sess.opts.output_types.keys().all(|t| matches!(t, OutputType::Exe | OutputType::Metadata | OutputType::DepInfo))
}

/// Empty identity denotes the old header, in which only the stub's crate
/// name and stable id were recorded in the archive.
fn deferred_identity(path: &Path) -> Option<String> {
    use std::io::{BufRead, Read};
    let mut line = String::new();
    std::io::BufReader::new(std::fs::File::open(path).ok()?).take(1024).read_line(&mut line).ok()?;
    parse_header(line.strip_suffix('\n')?)?.deferred.map(str::to_owned)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Text,
    Bin,
    Wire,
}

struct Header<'a> {
    format: Format,
    private: usize,
    asm: usize,
    level: u8,
    // Some("") denotes a deferred sidecar predating content identities.
    deferred: Option<&'a str>,
    target: Option<&'a str>,
}

fn parse_header(line: &str) -> Option<Header<'_>> {
    let (format, rest) = if let Some(r) = line.strip_prefix(MAGIC_WIRE) {
        (Format::Wire, r)
    } else if let Some(r) = line.strip_prefix(MAGIC_BIN) {
        (Format::Bin, r)
    } else if let Some(r) = line.strip_prefix(MAGIC) {
        (Format::Text, r)
    } else {
        return None;
    };
    let mut fields = rest.strip_prefix(' ')?.split_ascii_whitespace();
    let private = fields.next()?.parse().ok()?;
    let asm = fields.next()?.parse().ok()?;
    let level = fields.next()?.parse::<u8>().ok().filter(|&n| n <= 3)?;
    let (deferred, target) = match fields.next() {
        None | Some("0") => (None, None),
        Some("1") => {
            let field = fields.next();
            let (id, target) = if let Some(id) = field.and_then(|s| s.strip_prefix("id=")) {
                if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) { return None; }
                (id, Some(fields.next()?))
            } else {
                ("", field)
            };
            let target = match target {
                Some(t) => Some(t.strip_prefix("target=").filter(|t| !t.is_empty() && !t.contains('='))?),
                None => None,
            };
            (Some(id), target)
        }
        _ => return None,
    };
    if fields.next().is_some() { return None; }
    Some(Header { format, private, asm, level, deferred, target })
}

// The rlib's symbol table selects the sidecar generation required by this
// rustc invocation. Keep it through prefetch, native fallback and cache hits:
// the target directory can receive another complete sidecar in the meantime.
static ARCHIVE_IDS: crate::PerCompile<rustc_hash::FxHashMap<PathBuf, String>> = crate::PerCompile::new();

fn archive_id(path: &Path) -> Option<&str> {
    ARCHIVE_IDS.get()?.get(path).map(String::as_str)
}

/// The dependencies this crate links statically whose rlibs carry no
/// native code: (crate name, module). Empty for a crate that links
/// nothing (an rlib).
pub(crate) fn deferred_deps(tcx: TyCtxt<'_>) -> Vec<(String, PathBuf)> {
    use rustc_middle::middle::dependency_format::Linkage;
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    if !deferred_target(&tcx.sess.target) || !tcx.sess.opts.output_types.should_link() || tcx.crate_types() == [CrateType::Rlib] {
        return out;
    }
    let mut archive_ids = rustc_hash::FxHashMap::default();
    let formats = tcx.dependency_formats(());
    for ty in tcx.crate_types().iter().filter(|t| **t != CrateType::Rlib) {
        let Some(list) = formats.get(ty) else { continue };
        for &cnum in tcx.crates(()) {
            if !matches!(list.get(cnum), Some(Linkage::Static)) {
                continue;
            }
            let src = tcx.used_crate_source(cnum);
            let Some(rlib) = src.rlib.as_ref() else { continue };
            let ir = sidecar(rlib);
            if rlib.starts_with(tcx.sess.opts.sysroot.path()) || out.iter().any(|(_, p)| *p == ir) {
                continue;
            }
            let marker = stub_marker(&format!("{}_{:x}", tcx.crate_name(cnum), tcx.stable_crate_id(cnum).as_u64()));
            if let Some(actual) = deferred_symbol(rlib, Some(&marker)) {
                let Some(id) = deferred_identity(&ir).filter(|id| {
                    if id.is_empty() { actual == marker } else { actual == format!("{marker}_{id}") }
                }) else {
                    missing_native_code(tcx.sess, format!("{} requires a matching deferred module at {}", rlib.display(), ir.display()));
                };
                archive_ids.insert(ir.clone(), id);
                out.push((tcx.crate_name(cnum).to_string(), ir));
            }
        }
    }
    ARCHIVE_IDS.set(archive_ids);
    out.sort();
    out
}

/// Rustdoc links doctests outside the rustc wrapper. Notify the owning whizzler
/// invocation directly so it can rebuild the producers with native code.
pub(crate) fn missing_native_code(sess: &rustc_session::Session, why: String) -> ! {
    use std::io::Write;
    if let Some(log) = std::env::var_os("__WHIZZLER_SESSION")
        && let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(log) {
        let _ = f.write_all(b"repair\tdeferred library\n");
    }
    sess.dcx().fatal(why)
}

/// Writes at `out` the object of the library whose module is at `module`
/// (an rlib without native code): what the library's own compilation
/// would have made of it. Kept next to the module under a name that holds
/// the module and compiler configuration digests, for other links.
///
/// Cargo links several crates at once (the tests of a package), and each
/// needs the same libraries: a lock file next to the module makes one of
/// them compile it. Without `wait`, a module another process is compiling
/// is left for later (`Ok(false)`): there are others to compile meanwhile.
pub(crate) fn native_object(module: &Path, base: &crate::backend::CompileOptions, out: &Path, wait: bool, config: Option<&std::ffi::OsStr>) -> Result<bool, String> {
    let scan = scan(module, true)?;
    let mut key = Key::new();
    key.field(scan.raw_bytes());
    key.field(base.triple.as_bytes());
    key.field(&[base.verify as u8, base.function_sections as u8, base.inline_policy as u8]);
    // The configuration includes the plugin identity and backend flags.
    // Outside the whizzler driver no such identity is available.
    if let Some(id) = config {
        key.field(id.as_encoded_bytes());
    }
    let kept = module.with_extension(format!("whizzler-native-{}.o", key.hex()));
    let take = || config.is_some() && cache_get(&kept, out).is_some();
    if take() {
        return Ok(true);
    }
    // A lock that cannot be had (a filesystem without them) only costs
    // work done twice: the object is renamed into place whole.
    let lock = std::fs::File::options().create(true).truncate(false).write(true).open(module.with_extension("whizzler-native.lock")).ok();
    if let Some(l) = &lock {
        if wait {
            let _ = l.lock();
        } else if matches!(l.try_lock(), Err(std::fs::TryLockError::WouldBlock)) {
            return Ok(false);
        }
        if take() {
            return Ok(true);
        }
    }
    let target = scan.target.clone();
    let level = scan.level;
    let m = scan.into_module().map_err(|e| format!("{}: {e}", module.display()))?;
    let mut opts = base.clone();
    if let Some(target) = target {
        opts.triple = target;
    }
    opts.opt_level = match level {
        0 => crate::backend::OptLevel::O0,
        1 => crate::backend::OptLevel::O1,
        2 => crate::backend::OptLevel::O2,
        _ => crate::backend::OptLevel::O3,
    };
    // What a library is compiled with (see `driver::compile_options`).
    opts.import_redirects = Vec::new();
    opts.system_alloc = None;
    opts.threads = 0;
    let bytes = crate::backend::compile_module(m, &opts).map_err(|e| format!("whizzler failed to compile {}: {e}", module.display()))?;
    std::fs::write(out, &bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    if config.is_none() {
        return Ok(true);
    }
    // The objects of the module's earlier versions go; errors here are
    // not errors of the build.
    if let (Some(dir), Some(stem)) = (module.parent(), module.file_stem().and_then(|s| s.to_str())) {
        let prefix = format!("{stem}.whizzler-native-");
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                if e.path() != kept && e.file_name().to_str().is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".o")) {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
    }
    let _ = store_object(&kept, &bytes);
    drop(lock);
    Ok(true)
}

fn warn_lto_fallback(tcx: TyCtxt<'_>, why: &str) -> Role {
    if lenient() {
        return Role::None;
    }
    tcx.sess.dcx().warn(format!("WHIZZLER_LTO: {why}: building without the whole-program step"));
    Role::None
}

/// Writes `module` (with the names of the functions only Rust code
/// references, and the ones assembly names) to `path`.
pub(crate) fn write_sidecar_module(path: &Path, module: &ir::Module, private: &[String], asm_syms: &[String], level: u8) -> Result<(), String> {
    write_sidecar_module_for_target(path, module, private, asm_syms, level, None).map(drop)
}

fn module_identity_bin<'a>(
    header: &str,
    target: &str,
    names: impl Iterator<Item = &'a [u8]>,
    payload: &[u8],
) -> String {
    use std::fmt::Write as _;
    let mut h = blake3::Hasher::new();
    let mut feed = |data: &[u8]| {
        h.update(&(data.len() as u64).to_le_bytes());
        h.update(data);
    };
    feed(header.as_bytes());
    feed(target.as_bytes());
    for name in names {
        feed(name);
    }
    feed(payload);
    let digest = h.finalize();
    let mut hex = String::with_capacity(32);
    for b in &digest.as_bytes()[..16] {
        write!(hex, "{b:02x}").unwrap();
    }
    hex
}

/// Return the identity to include in the archive symbol. The header also
/// records the producer's target for native fallback.
pub(crate) fn write_sidecar_module_for_target(path: &Path, module: &ir::Module, private: &[String], asm_syms: &[String], level: u8, deferred_target: Option<&str>) -> Result<String, String> {
    write_as_with_digest(path, module, private, asm_syms, level, deferred_target, false).map(|(id, _)| id)
}

fn sha256_two_slices(a: &[u8], b: &[u8]) -> Option<[u8; 32]> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn CC_SHA256_Init(c: *mut u8) -> i32;
            fn CC_SHA256_Update(c: *mut u8, data: *const u8, len: u32) -> i32;
            fn CC_SHA256_Final(md: *mut u8, c: *mut u8) -> i32;
        }
        // `CC_SHA256_CTX` is 104 bytes on macOS; use a 256-byte 8-byte-aligned buffer.
        let mut ctx = [0u64; 32];
        let mut digest = [0u8; 32];
        // SAFETY: CommonCrypto SHA-256 context initialized and updated with live slices.
        unsafe {
            if CC_SHA256_Init(ctx.as_mut_ptr().cast()) == 0 {
                return None;
            }
            for slice in [a, b] {
                for chunk in slice.chunks(u32::MAX as usize) {
                    if CC_SHA256_Update(ctx.as_mut_ptr().cast(), chunk.as_ptr(), chunk.len() as u32) == 0 {
                        return None;
                    }
                }
            }
            if CC_SHA256_Final(digest.as_mut_ptr(), ctx.as_mut_ptr().cast()) == 0 {
                return None;
            }
        }
        Some(digest)
    }
    #[cfg(not(target_os = "macos"))]
    {
        use std::io::Read as _;
        rustc_span::SourceFileHash::new(rustc_span::SourceFileHashAlgorithm::Sha256, a.chain(b))
            .ok()
            .and_then(|h| h.hash_bytes().try_into().ok())
    }
}

/// Like [`write_as`], optionally computing the on-disk SHA-256 digest in memory
/// so the library cache can publish without re-reading the written sidecar.
pub(crate) fn write_as_with_digest(
    path: &Path,
    module: &ir::Module,
    private: &[String],
    asm_syms: &[String],
    level: u8,
    deferred_target: Option<&str>,
    compute_sha256: bool,
) -> Result<(String, Option<[u8; 32]>), String> {
    use std::fmt::Write as _;
    use std::io::Write as _;
    let mut id = String::new();
    let tmp = path.with_extension(format!("whizzler-lto.tmp{}", std::process::id()));
    let payload = whizzler_ir::sidecar::encode_wire_module(module)
        .map_err(|e| format!("cannot encode {}: {e}", path.display()))?;
    let mut framed = Vec::new();
    whizzler_ir::sidecar::append_binary_body(&mut framed, &payload)
        .map_err(|e| format!("cannot compress {}: {e}", path.display()))?;
    drop(payload);
    let mut header = format!("{MAGIC_WIRE} {} {} {level}", private.len(), asm_syms.len());
    if let Some(target) = deferred_target {
        id = module_identity_bin(
            &header,
            target,
            private.iter().chain(asm_syms).map(|s| s.as_bytes()),
            &framed,
        );
        write!(header, " 1 id={id} target={target}").unwrap();
    }
    header.push('\n');
    let extra_name_bytes: usize = private.iter().chain(asm_syms).map(|n| n.len() + 1).sum();
    header.reserve(extra_name_bytes);
    for n in private.iter().chain(asm_syms) {
        header.push_str(n);
        header.push('\n');
    }
    let digest = if compute_sha256 && header.len().saturating_add(framed.len()) <= library::MAX_RECORD {
        sha256_two_slices(header.as_bytes(), &framed)
    } else {
        None
    };
    let save = || -> std::io::Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(header.as_bytes())?;
        f.write_all(&framed)?;
        std::fs::rename(&tmp, path)
    };
    if let Err(e) = save() {
        let _ = std::fs::remove_file(tmp);
        return Err(format!("cannot write {}: {e}", path.display()));
    }
    Ok((id, digest))
}

pub(crate) struct Loaded {
    pub module: ir::Module,
    pub private: Vec<String>,
    pub asm_syms: Vec<String>,
    /// The crate's optimization level (1 to 3).
    pub level: u8,
}

// ---- reading the dependencies' modules ----
//
// A program uses a part of what its dependencies define (carnet's perf
// bench: a third of the functions of its 362 crates), and the optimizer
// drops the rest as soon as it has the whole module. Parsing those bodies
// and linking them into the module was most of the cost of reading: so
// the text of each module is only cut into its top-level items at first
// (`scan`, while rustc works on the executable's own code), what the
// program can reach is marked on the names (`Scans::live`: the same walk
// as the optimizer's, on a graph that can only be larger), and a function
// that is not reached is parsed as its declaration.

/// A symbol a module's text names.
struct Sym {
    /// Hash of the name (two names with one hash are one node: more is
    /// reached, never less).
    hash: u64,
    /// The module's own (a `local` symbol that is not a mangled function:
    /// `merge_modules` makes one function of the local copies of those).
    own: bool,
    /// Defined here, and another object can name it once the program is
    /// linked: not a function the whole-program step makes local.
    root: bool,
}

/// A function a module defines.
struct FuncItem {
    sym: u32,
    /// The symbols the body names.
    refs: Vec<u32>,
}

enum ScanPayload {
    Binary {
        wire: bool,
        bytes: Vec<u8>,
        /// Where the binary payload (`[index_len][BinIndex][bodies]`) begins in `bytes`.
        body_start: usize,
        /// Where the concatenated body bytes begin in `bytes` (set when `index` is `Some`).
        bodies_offset: usize,
        index: Option<whizzler_ir::sidecar::BinIndex>,
    },
}

struct Scan {
    payload: ScanPayload,
    private: Vec<String>,
    asm_syms: Vec<String>,
    level: u8,
    target: Option<String>,
    syms: Vec<Sym>,
    funcs: Vec<FuncItem>,
    /// The data objects defined here: the symbol, what its relocations name.
    datas: Vec<(u32, Vec<u32>)>,
}

impl Scan {
    fn raw_bytes(&self) -> &[u8] {
        match &self.payload {
            ScanPayload::Binary { bytes, .. } => bytes,
        }
    }

    fn raw_len(&self) -> usize {
        self.raw_bytes().len()
    }

    fn into_module(self) -> Result<ir::Module, String> {
        self.into_module_inner(true)
    }

    pub(super) fn into_module_for_merge(self) -> Result<ir::Module, String> {
        self.into_module_inner(false)
    }

    fn into_module_inner(self, rebuild_indices: bool) -> Result<ir::Module, String> {
        match self.payload {
            ScanPayload::Binary { wire, bytes, body_start, bodies_offset, index } => {
                if let Some(index) = index {
                    let raw_bodies = bytes.get(bodies_offset..).ok_or_else(|| "truncated binary LTO module".to_string())?;
                    if wire {
                        whizzler_ir::sidecar::decode_wire_indexed_module(index, raw_bodies, None, rebuild_indices)
                    } else {
                        whizzler_ir::sidecar::decode_indexed_module(index, raw_bodies, None)
                    }
                } else if wire {
                    let (index, raw_bodies) = whizzler_ir::sidecar::decode_wire_index(&bytes[body_start..])
                        .map_err(|e| e.to_string())?;
                    whizzler_ir::sidecar::decode_wire_indexed_module(index, raw_bodies, None, rebuild_indices)
                } else {
                    whizzler_ir::sidecar::decode_binary_module(&bytes[body_start..])
                }.map_err(|e| e.to_string())
            }
        }
    }
}

#[inline]
fn name_hash(name: &str) -> u64 {
    use std::hash::Hasher;
    let mut h = rustc_hash::FxHasher::default();
    h.write(name.as_bytes());
    h.finish()
}

fn is_mangled(name: &str) -> bool {
    name.starts_with("_R") || name.starts_with("_ZN")
}

fn intern<'a>(table: &mut rustc_hash::FxHashMap<&'a str, u32>, syms: &mut Vec<Sym>, name: &'a str) -> u32 {
    *table.entry(name).or_insert_with(|| {
        syms.push(Sym { hash: name_hash(name), own: false, root: false });
        syms.len() as u32 - 1
    })
}

fn name_count(private: usize, asm: usize, remaining_bytes: usize) -> Option<usize> {
    // Each declared name needs at least its newline.
    private.checked_add(asm).filter(|&count| count <= remaining_bytes)
}

fn scan(path: &Path, eager: bool) -> Result<Scan, String> {
    let (bytes, _) = read_bytes(path, false)?;
    scan_bytes_inner(path, bytes, eager, true)
}

/// The key describes exactly the bytes passed to the scanner, including
/// when another compiler replaces the path while we are reading it.
fn read_bytes(path: &Path, keyed: bool) -> Result<(Vec<u8>, Option<String>), String> {
    read_bytes_for(path, keyed, archive_id(path))
}

fn verify_wire_deferred(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let bad = || format!("{}: not a whizzler LTO module", path.display());
    let Some(nl) = bytes.iter().position(|&b| b == b'\n') else {
        return Ok(());
    };
    let Ok(header_str) = std::str::from_utf8(&bytes[..nl]) else {
        return Ok(());
    };
    let Some(h) = parse_header(header_str) else {
        return Ok(());
    };
    if h.format != Format::Wire {
        return Ok(());
    }
    let Some(id) = h.deferred.filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let rest = &bytes[nl + 1..];
    let count = name_count(h.private, h.asm, rest.len()).ok_or_else(bad)?;
    let names_len = if count == 0 {
        0
    } else {
        let mut pos = 0usize;
        for _ in 0..count {
            let nl = rest[pos..].iter().position(|&b| b == b'\n').ok_or_else(bad)?;
            pos += nl + 1;
        }
        pos
    };
    let (names, payload) = rest.split_at(names_len);
    let name_slices = names.split(|&b| b == b'\n').take(count);
    let prefix = header_str.split_once(" 1 id=").ok_or_else(bad)?.0;
    let target = h.target.ok_or_else(bad)?;
    let expected = module_identity_bin(prefix, target, name_slices, payload);
    if id != expected {
        return Err(format!("{}: deferred module contents do not match the header", path.display()));
    }
    Ok(())
}

fn read_bytes_for(path: &Path, keyed: bool, expected: Option<&str>) -> Result<(Vec<u8>, Option<String>), String> {
    let err = |e| format!("cannot read {}: {e}", path.display());
    let bytes = std::fs::read(path).map_err(err)?;
    let key = if keyed || expected.is_some() {
        let header = bytes.split(|&b| b == b'\n').next().unwrap_or_default();
        let id = std::str::from_utf8(header).ok().and_then(parse_header).and_then(|h| h.deferred);
        if expected.is_some() && id != expected {
            return Err(format!("{}: deferred module no longer matches its rlib", path.display()));
        }
        keyed.then(|| match id {
            Some(id) if !id.is_empty() => format!("deferred-{id}"),
            _ => file_key(&bytes),
        })
    } else { None };
    verify_wire_deferred(path, &bytes)?;
    let bytes = whizzler_ir::sidecar::decode(bytes).map_err(err)?;
    Ok((bytes, key))
}


fn scan_bytes(path: &Path, bytes: Vec<u8>, eager: bool) -> Result<Scan, String> {
    scan_bytes_inner(path, bytes, eager, false)
}

fn scan_bytes_inner(path: &Path, bytes: Vec<u8>, eager: bool, wire_deferred_verified: bool) -> Result<Scan, String> {
    let bad = || format!("{}: not a whizzler LTO module", path.display());
    let nl = bytes.iter().position(|&b| b == b'\n').ok_or_else(bad)?;
    let header_str = std::str::from_utf8(&bytes[..nl]).map_err(|_| bad())?;
    let Header { format, private: np, asm: na, level, deferred, target } = parse_header(header_str).ok_or_else(bad)?;
    if format == Format::Text {
        return Err(format!("{}: a text module of an older whizzler (rebuild it)", path.display()));
    }
    let wire = format == Format::Wire;
    let mut pos = nl + 1;
    let count = name_count(np, na, bytes.len() - pos).ok_or_else(bad)?;
    let mut names = Vec::new();
    for _ in 0..count {
        let end = bytes[pos..].iter().position(|&b| b == b'\n').map(|n| pos + n).ok_or_else(bad)?;
        let name = std::str::from_utf8(&bytes[pos..end]).map_err(|_| bad())?;
        names.push(name.to_string());
        pos = end + 1;
    }
    let asm_syms = names.split_off(np);
    let private = names;
    let body_start = pos;
    if let Some(id) = deferred.filter(|s| !s.is_empty()) {
        if wire {
            if !wire_deferred_verified {
                return Err(format!("{}: unverified deferred wire module", path.display()));
            }
        } else {
            let prefix = header_str.split_once(" 1 id=").ok_or_else(bad)?.0;
            let expected = module_identity_bin(
                prefix,
                target.ok_or_else(bad)?,
                private.iter().chain(&asm_syms).map(|s| s.as_bytes()),
                &bytes[body_start..],
            );
            if id != expected {
                return Err(format!("{}: deferred module contents do not match the header", path.display()));
            }
        }
    }
    let target = target.map(str::to_owned);
    if eager {
        return Ok(Scan {
            payload: ScanPayload::Binary { wire, bytes, body_start, bodies_offset: 0, index: None },
            private,
            asm_syms,
            level,
            target,
            syms: Vec::new(),
            funcs: Vec::new(),
            datas: Vec::new(),
        });
    }
    let (index, raw_bodies) = if wire {
        whizzler_ir::sidecar::decode_wire_index(&bytes[body_start..]).map_err(|_| bad())?
    } else {
        whizzler_ir::sidecar::decode_binary_index(&bytes[body_start..]).map_err(|_| bad())?
    };
    let bodies_offset = bytes.len() - raw_bodies.len();
    let internal: rustc_hash::FxHashSet<&str> = private.iter().map(|n| n.as_str()).collect();
    let mut table: rustc_hash::FxHashMap<&str, u32> = Default::default();
    let mut syms: Vec<Sym> = Vec::with_capacity(index.decls.funcs.len() + index.decls.datas.len());
    let mut func_sym: Vec<u32> = Vec::with_capacity(index.decls.funcs.len());
    for d in &index.decls.funcs {
        let id = intern(&mut table, &mut syms, &d.name);
        syms[id as usize].own = d.linkage == ir::Linkage::Local && !is_mangled(&d.name);
        func_sym.push(id);
    }
    let mut data_sym: Vec<u32> = Vec::with_capacity(index.decls.datas.len());
    let mut datas = Vec::new();
    for d in &index.decls.datas {
        let id = intern(&mut table, &mut syms, &d.name);
        let s = &mut syms[id as usize];
        s.own = d.linkage == ir::Linkage::Local;
        s.root |= d.linkage.is_definition() && d.is_root();
        data_sym.push(id);
    }
    for (di, d) in index.decls.datas.iter().enumerate() {
        if d.linkage.is_definition() {
            let refs = d.relocs.iter().map(|r| match r.target {
                ir::Symbol::Func(f) => func_sym.get(f.index()).copied().ok_or_else(bad),
                ir::Symbol::Data(da) => data_sym.get(da.index()).copied().ok_or_else(bad),
            }).collect::<Result<_, _>>()?;
            datas.push((data_sym[di], refs));
        }
    }
    let mut funcs = Vec::with_capacity(index.funcs.len());
    for entry in &index.funcs {
        let fi = entry.id.index();
        let d = index.decls.funcs.get(fi).ok_or_else(bad)?;
        let sid = func_sym[fi];
        let s = &mut syms[sid as usize];
        s.root |= match d.linkage {
            ir::Linkage::Local => false,
            ir::Linkage::Hidden | ir::Linkage::Export => !internal.contains(d.name.as_str()),
            _ => true,
        };
        let mut refs = Vec::with_capacity(entry.func_refs.len() + entry.data_refs.len());
        for &fr in &entry.func_refs {
            refs.push(*func_sym.get(fr.index()).ok_or_else(bad)?);
        }
        for &dr in &entry.data_refs {
            refs.push(*data_sym.get(dr.index()).ok_or_else(bad)?);
        }
        funcs.push(FuncItem { sym: sid, refs });
    }
    if let Some(p) = index.decls.personality {
        let sid = *func_sym.get(p.index()).ok_or_else(bad)?;
        syms[sid as usize].root = true;
    }
    for name in &asm_syms {
        let id = intern(&mut table, &mut syms, name);
        syms[id as usize].root = true;
    }
    Ok(Scan {
        payload: ScanPayload::Binary { wire, bytes, body_start, bodies_offset, index: Some(index) },
        private,
        asm_syms,
        level,
        target,
        syms,
        funcs,
        datas,
    })
}


/// The modules of a program's dependencies, scanned.
pub(crate) struct Scans {
    files: Vec<Scan>,
    /// Per file and symbol, its node.
    nodes: Vec<Vec<u32>>,
    /// The node of a name that is not a module's own.
    by_name: rustc_hash::FxHashMap<u64, u32>,
    /// Per node: the functions (file, index) and data objects that define it.
    defs: Vec<SmallVec<[(u32, u32, bool); 1]>>,
    roots: Vec<u32>,
}

use smallvec::SmallVec;

/// `f(index, item)` for every item, on the threads this rustc was given
/// (`ir::threads`), the results in the order of the items (`None`: `f`
/// panicked). The items are the dependencies' modules, one file each: a
/// thread per file was three times 370 threads for carnet's bench, each one
/// new to the allocator.
fn par_map<T: Send, R: Send>(items: Vec<T>, f: impl Fn(usize, T) -> R + Sync) -> Vec<Option<R>> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let n = items.len();
    let items: Vec<Mutex<Option<T>>> = items.into_iter().map(|t| Mutex::new(Some(t))).collect();
    let out: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let work = || {
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                break;
            }
            let Some(item) = items[k].lock().unwrap().take() else { continue };
            if let Ok(r) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(k, item))) {
                *out[k].lock().unwrap() = Some(r);
            }
        }
    };
    ir::threads::run(n, work);
    out.into_iter().map(|m| m.into_inner().ok().flatten()).collect()
}

fn make_scans(files: Vec<Scan>) -> Scans {
    let mut by_name: rustc_hash::FxHashMap<u64, u32> = Default::default();
    let mut nodes: Vec<Vec<u32>> = Vec::with_capacity(files.len());
    let mut n = 0u32;
    let mut roots = Vec::new();
    for f in &files {
        let mut of = Vec::with_capacity(f.syms.len());
        for s in &f.syms {
            let id = if s.own {
                n += 1;
                n - 1
            } else {
                *by_name.entry(s.hash).or_insert_with(|| {
                    n += 1;
                    n - 1
                })
            };
            if s.root {
                roots.push(id);
            }
            of.push(id);
        }
        nodes.push(of);
    }
    let mut defs: Vec<SmallVec<[(u32, u32, bool); 1]>> = vec![SmallVec::new(); n as usize];
    for (fi, f) in files.iter().enumerate() {
        for (k, item) in f.funcs.iter().enumerate() {
            defs[nodes[fi][item.sym as usize] as usize].push((fi as u32, k as u32, true));
        }
        for (k, (sym, _)) in f.datas.iter().enumerate() {
            defs[nodes[fi][*sym as usize] as usize].push((fi as u32, k as u32, false));
        }
    }
    Scans { files, nodes, by_name, defs, roots }
}

impl Scans {
    /// The nodes the program reaches: from the roots of the modules and
    /// from `own`, the names the executable's own module declares.
    fn compute_live_symbols(&self, own: &mut dyn Iterator<Item = &str>) -> Vec<bool> {
        let mut live = vec![false; self.defs.len()];
        let mut work: Vec<u32> = Vec::new();
        for &r in &self.roots {
            if !std::mem::replace(&mut live[r as usize], true) {
                work.push(r);
            }
        }
        for name in own {
            if let Some(&r) = self.by_name.get(&name_hash(name))
                && !std::mem::replace(&mut live[r as usize], true)
            {
                work.push(r);
            }
        }
        while let Some(x) = work.pop() {
            for &(fi, k, func) in &self.defs[x as usize] {
                let f = &self.files[fi as usize];
                let refs = if func { &f.funcs[k as usize].refs } else { &f.datas[k as usize].1 };
                for &r in refs {
                    let y = self.nodes[fi as usize][r as usize];
                    if !std::mem::replace(&mut live[y as usize], true) {
                        work.push(y);
                    }
                }
            }
        }
        live
    }

    /// Parses the modules, in parallel: the functions the program reaches
    /// (see [`Scans::live`]) with their bodies, the others as declarations.
    /// `WHIZZLER_LTO_NO_PRUNE=1` (a debugging aid) parses every body;
    /// `WHIZZLER_LTO_PRUNE=1` takes this path whatever the size of the
    /// modules (see [`EAGER_MAX`]).
    fn load(self, own: &[&str], snapshot: Option<pruned::Location>) -> Result<Vec<Loaded>, String> {
        let live = if crate::env_flag("WHIZZLER_LTO_NO_PRUNE") || crate::env_flag("WHIZZLER_LTO_NO_INTERNALIZE") { None } else { Some(self.compute_live_symbols(&mut own.iter().copied())) };
        self.parse(live, snapshot.map(|s| (s, pruned::root_key(own))))
    }

    fn parse(self, live: Option<Vec<bool>>, snapshot: Option<(pruned::Location, [u8; 32])>) -> Result<Vec<Loaded>, String> {
        let (live, nodes) = (&live, &self.nodes);
        let packer = pruned::Packer::new();
        let results = par_map(self.files, |fi, f| {
            let dead = |item: &FuncItem| live.as_ref().is_some_and(|l| !l[nodes[fi][item.sym as usize] as usize]);
            let Scan { payload, private, asm_syms, level, funcs, .. } = f;
            match payload {
                ScanPayload::Binary { wire, bytes, body_start, bodies_offset, index } => {
                    let (idx, raw_bodies) = match index {
                        Some(idx) => (idx, bytes.get(bodies_offset..).ok_or_else(|| "truncated binary LTO module".to_string())?),
                        None if wire => whizzler_ir::sidecar::decode_wire_index(&bytes[body_start..]).map_err(|e| format!("a whizzler LTO module: {e}"))?,
                        None => whizzler_ir::sidecar::decode_binary_index(&bytes[body_start..]).map_err(|e| format!("a whizzler LTO module: {e}"))?,
                    };
                    let keep: Vec<bool> = if live.is_some() && funcs.len() == idx.funcs.len() {
                        funcs.iter().map(|item| !dead(item)).collect()
                    } else {
                        vec![true; idx.funcs.len()]
                    };
                    let block = snapshot.as_ref().and_then(|_| {
                        if wire {
                            packer.block_wire(&private, &asm_syms, level, &idx.decls, &idx.funcs, raw_bodies, &keep)
                        } else {
                            packer.block_binary(&private, &asm_syms, level, &idx.decls, &idx.funcs, raw_bodies, &keep)
                        }
                    });
                    let module = if wire {
                        whizzler_ir::sidecar::decode_wire_indexed_module(idx, raw_bodies, Some(&keep), false)
                    } else {
                        whizzler_ir::sidecar::decode_indexed_module(idx, raw_bodies, Some(&keep))
                    }
                    .map_err(|e| format!("a whizzler LTO module: {e}"))?;
                    Ok((Loaded { module, private, asm_syms, level }, block))
                }
            }
        }).into_iter().map(|r| r.unwrap_or_else(|| Err("reading a whizzler LTO module panicked".into())))
            .collect::<Result<Vec<_>, String>>()?;
        let (modules, blocks): (Vec<_>, Vec<_>) = results.into_iter().unzip();
        if let Some((snapshot, roots)) = snapshot && let Some(blocks) = blocks.into_iter().collect() {
            snapshot.write(roots, blocks);
        }
        Ok(modules)
    }
}

/// The dependencies' modules, as the prefetch thread leaves them.
enum Deps {
    /// Parsed, every body.
    Parsed(Vec<Loaded>),
    /// Scanned: parsed once the executable's own module says what it
    /// reaches.
    Scanned(Scans),
}

/// Up to this much text, the modules are parsed whole by the prefetch
/// thread: that is hidden behind rustc's work on the executable's own
/// code (on synbench, 105 ms of reading behind 110 ms of mono item
/// collection), where parsing what is reached afterwards is not (half of
/// those 105 ms). Above, there is more to skip than that work hides
/// (carnet's perf bench: 636 MB, two thirds of it not reached).
const EAGER_MAX: u64 = 64 << 20;

/// Reads the modules at `paths` for [`prefetch`].
fn fetch(paths: &[PathBuf], keyed: bool, eager_max: u64) -> Result<(Option<String>, Deps), String> {
    let read = par_map(paths.iter().collect(), |_, path| read_bytes(path, keyed));
    let mut inputs = Vec::with_capacity(paths.len());
    let mut size = 0u64;
    let mut keys = Key::new();
    keys.field(MAGIC.as_bytes());
    for (path, input) in paths.iter().zip(read) {
        let (bytes, key) = input.ok_or("reading a whizzler LTO module panicked")??;
        size = size.saturating_add(bytes.len() as u64);
        if let Some(key) = key { keys.field(key.as_bytes()); }
        inputs.push((path, bytes));
    }
    let eager = !crate::env_flag("WHIZZLER_LTO_PRUNE") && !crate::env_flag("WHIZZLER_DEV_LAZY") && size <= eager_max;
    let files = par_map(inputs, |_, (p, bytes)| scan_bytes_inner(p, bytes, eager, true))
        .into_iter().map(|r| r.unwrap_or_else(|| Err("scanning a whizzler LTO module panicked".into())))
        .collect::<Result<_, _>>()?;
    let scans = make_scans(files);
    let deps = if eager { Deps::Parsed(scans.parse(None, None)?) } else { Deps::Scanned(scans) };
    Ok((keyed.then(|| keys.hex()), deps))
}

/// What the prefetch thread found.
struct Fetched {
    /// The key of the dependencies' modules, when the build has a cache.
    deps_key: Option<String>,
    inputs: Inputs,
}

enum Inputs {
    ObjectHint,
    Pruned(pruned::Snapshot),
    Fresh(Result<Deps, String>),
}

enum Fetch {
    Running(std::thread::JoinHandle<Fetched>),
    Done(Fetched),
    /// This rustc had no thread to spare: whoever needs the modules reads
    /// them.
    Deferred(Request),
}

/// What [`prefetch`] is asked for.
#[derive(Clone)]
struct Request {
    paths: Vec<PathBuf>,
    hint: String,
    program: String,
}

impl Request {
    fn fetch(self) -> Fetched {
        let Request { paths, hint, program } = self;
        let root = cache_root();
        if let Some(root) = &root {
            let object_hint = std::fs::read_to_string(hint_path(root, &hint)).ok();
            let selection = std::fs::read_to_string(pruned::Location::cache_generation_hint(root, &program)).ok();
            if (object_hint.is_some() || selection.is_some()) && let Some(key) = deps_key_of(&paths) {
                if object_hint.as_deref() == Some(&key) {
                    return Fetched { deps_key: Some(key), inputs: Inputs::ObjectHint };
                }
                if selection.as_deref() == Some(&key)
                    && let Some(snapshot) = pruned::Location::for_deps(&key).and_then(|loc| loc.read(paths.len()))
                {
                    return Fetched { deps_key: Some(key), inputs: Inputs::Pruned(snapshot) };
                }
            }
        }
        match fetch(&paths, root.is_some(), EAGER_MAX) {
            Ok((deps_key, deps)) => Fetched { deps_key, inputs: Inputs::Fresh(Ok(deps)) },
            Err(e) => Fetched { deps_key: None, inputs: Inputs::Fresh(Err(e)) },
        }
    }
}

impl Fetch {
    fn wait(self) -> Fetched {
        match self {
            Fetch::Running(h) => h.join().unwrap_or_else(|_| Fetched { deps_key: None, inputs: Inputs::Fresh(Err("reading a whizzler LTO module panicked".into())) }),
            Fetch::Done(f) => f,
            Fetch::Deferred(request) => request.fetch(),
        }
    }
}

/// The executable across source edits, and its current source generation.
static PROGRAM: crate::PerCompile<String> = crate::PerCompile::new();
static HINT: crate::PerCompile<String> = crate::PerCompile::new();

pub(crate) fn cache_generation_hint() -> &'static str {
    HINT.get().map_or("none", |h| h.as_str())
}

static PREFETCH: std::sync::Mutex<Option<(Vec<PathBuf>, Fetch)>> = std::sync::Mutex::new(None);

/// Starts reading and scanning the modules at `paths` on another thread, while rustc
/// collects and lowers the executable's own code (see [`EAGER_MAX`]), if
/// it has a thread to spare (`ir::threads`). If not, [`take_or_read`] does it.
/// With a cache ([`cache_root`]) the thread also hashes the files: while
/// it scans them, or, when the last build of the same source (`hint`)
/// left its result in the cache, before, and then it only scans them if
/// they are not the ones that build read.
pub(crate) fn prefetch(paths: &[PathBuf], hint: String, program: String) {
    PROGRAM.set(program.clone());
    HINT.set(hint.clone());
    let request = Request { paths: paths.to_vec(), hint, program };
    let ahead = request.clone();
    let fetch = match ir::threads::try_spawn(|| ahead.fetch()) {
        Some(thread) => Fetch::Running(thread),
        None => Fetch::Deferred(request),
    };
    *PREFETCH.lock().unwrap() = Some((paths.to_vec(), fetch));
}

/// The modules at `paths` (scanned ahead when they are the same files),
/// with the bodies a program can reach whose own module declares the
/// names `own`.
pub(crate) fn take_or_read(paths: &[PathBuf], own: &mut dyn Iterator<Item = &str>) -> Result<(Vec<Loaded>, Option<String>), String> {
    let pending = PREFETCH.lock().unwrap().take();
    let prepared = pending.filter(|(p, _)| p == paths).map(|(_, f)| f.wait());
    let own: Vec<_> = own.collect();
    let (key, deps) = match prepared {
        Some(Fetched { deps_key, inputs: Inputs::Fresh(result) }) => (deps_key, result?),
        Some(Fetched { deps_key, inputs: Inputs::Pruned(snapshot) }) => {
            if snapshot.roots == pruned::root_key(&own) && let Some(loaded) = snapshot.parse(paths) {
                if crate::env_flag("WHIZZLER_TIME") { eprintln!("[whizzler] reused pruned dependency modules"); }
                return Ok((loaded, deps_key));
            }
            drop(snapshot);
            fetch(paths, cache_root().is_some(), EAGER_MAX)?
        }
        _ => fetch(paths, cache_root().is_some(), 0)?,
    };
    let loaded = match deps {
        Deps::Parsed(loaded) => loaded,
        Deps::Scanned(scans) => {
            let large = scans.files.iter().map(|f| f.raw_len() as u64).sum::<u64>() > EAGER_MAX;
            let snapshot = key.as_deref().filter(|_| large).and_then(pruned::Location::for_deps);
            scans.load(&own, snapshot)?
        }
    };
    Ok((loaded, key))
}

// ---- the cache of the whole-program step ----
//
// The step's result (the object of the whole program) only depends on the
// executable's own module, the dependencies' modules, the options and the
// compiler. `whizzler` gives the plugin a directory of its store
// (`__WHIZZLER_LTO_CACHE`) and the identity of rustc and of the plugin
// (`__WHIZZLER_LTO_CACHE_ID`); the object is kept there as
// `<key of the dependencies' modules>/<key of the rest>.o`. A second
// project with the same program, or a project built again in a new target
// directory, takes the object from there: rustc still runs for the
// executable (its key in the store holds the project's path), but the
// optimizer and the code generator do not.

/// The cache directory, when this build has one. A knob of the plugin this
/// list does not know (a debugging aid, a pass switch) turns the cache off:
/// what it changes or prints is not in the key.
pub(crate) fn cache_root() -> Option<PathBuf> {
    const KNOWN: &[&str] = &[
        "WHIZZLER_LTO", "WHIZZLER_DYLIB_LTO", "WHIZZLER_LAZY_LIBS", "WHIZZLER_DEV_LAZY", "WHIZZLER_TIME", "WHIZZLER_STORE", "WHIZZLER_STORE_NO_CLONE", "WHIZZLER_STORE_VERIFY", "WHIZZLER_HOME", "WHIZZLER_BACKEND",
        "WHIZZLER_ALLOW_UNTRUSTED_BACKEND", "WHIZZLER_CARGO", "WHIZZLER_RUSTC",
        "WHIZZLER_THREADS", "WHIZZLER_VERBOSE", "WHIZZLER_KEY_TRACE", "WHIZZLER_NO_PROBE_CACHE", "WHIZZLER_BUILD_STD", "WHIZZLER_EXPERIMENTAL_WINDOWS",
        // These configure Cargo's native compiler cache or the Docker linker
        // and runner. The cached object precedes native assembly and linking.
        "WHIZZLER_NATIVE_CACHE", "WHIZZLER_LINUX_ARCH", "WHIZZLER_LINUX_CC", "WHIZZLER_LINUX_RUN",
        "WHIZZLER_LINUX_CONTAINER", "WHIZZLER_LINUX_IMAGE", "WHIZZLER_LINUX_MOUNTS",
        // How many threads run, not what they compile.
        "WHIZZLER_POWER", "WHIZZLER_JOBS", "WHIZZLER_SCHEDULER", "WHIZZLER_CODEGEN_THREADS",
        // Where `whizzler timings` collects events.
        "WHIZZLER_TIMINGS_LOG", "WHIZZLER_OPT_TIME",
        // Where `whizzler watch` collects changed-function patch objects.
        "WHIZZLER_HOTPATCH_DIR", "WHIZZLER_HOTPATCH_SOCK", "WHIZZLER_WATCH_RECORD",
        "WHIZZLER_PREWARM_DEBOUNCE_MS",
        // Cross-crate generic codegen cache, daemon pool, and link patcher.
        "WHIZZLER_GENERIC_CACHE", "WHIZZLER_GENERIC_CACHE_STATS",
        "WHIZZLER_DAEMON", "WHIZZLER_NO_DAEMON", "WHIZZLER_DAEMON_WORKERS",
        "WHIZZLER_PATCH_LINK", "WHIZZLER_PATCH_LINK_LOG",
        "WHIZZLER_BUILD_SCRIPT_CACHE", "WHIZZLER_BUILD_SCRIPT_CACHE_LOG",
        "WHIZZLER_STORE_PACK", "WHIZZLER_UPSTREAM_STORE",
        "WHIZZLER_RELOCATE_WORKSPACE", "WHIZZLER_KEEP_INCREMENTAL",
    ];
    // Re-read per CGU instead of caching in a process-global OnceLock:
    // resident `whizzlerd` workers serve multiple builds whose env vars
    // (such as `__WHIZZLER_LTO_CACHE` or diagnostic flags) can differ.
    let dir = std::env::var_os("__WHIZZLER_LTO_CACHE").filter(|d| !d.is_empty())?;
    std::env::var_os("__WHIZZLER_LTO_CACHE_ID")?;
    if std::env::vars_os().any(|(k, _)| k.to_str().is_none_or(|k| k.starts_with("WHIZZLER_") && !KNOWN.contains(&k))) {
        return None;
    }
    Some(PathBuf::from(dir))
}

/// A 128-bit hash (two SipHash passes with different prefixes), in hex.
pub(crate) struct Key(std::hash::DefaultHasher, std::hash::DefaultHasher);

impl Key {
    pub(crate) fn new() -> Key {
        use std::hash::Hasher;
        let (a, mut b) = (std::hash::DefaultHasher::new(), std::hash::DefaultHasher::new());
        b.write(b"whizzler-lto-cache second half");
        Key(a, b)
    }

    /// Adds one field, with its length: fields do not run into each other.
    pub(crate) fn field(&mut self, data: &[u8]) {
        use std::hash::Hasher;
        for h in [&mut self.0, &mut self.1] {
            h.write_u64(data.len() as u64);
            h.write(data);
        }
    }

    pub(crate) fn hex(&self) -> String {
        use std::hash::Hasher;
        format!("{:016x}{:016x}", self.0.finish(), self.1.finish())
    }
}

/// The key of the modules at `paths`: their contents, in this order (the
/// order they are linked in). `None` if one cannot be read.
fn file_key(bytes: &[u8]) -> String {
    let mut k = Key::new();
    k.field(bytes);
    k.hex()
}

fn deps_key_of(paths: &[PathBuf]) -> Option<String> {
    let hashes: Vec<Option<String>> = par_map(paths.iter().collect(), |_, p| {
        // The stub names this identity. A cache miss validates the body
        // in `scan` before compiling it. A hit uses the object for that
        // exact generation, so the IR need not be read again.
        let id = deferred_identity(p);
        let expected = archive_id(p);
        if expected.is_some() && expected != id.as_deref() { return None; }
        if let Some(id) = id.filter(|id| !id.is_empty()) {
            return Some(format!("deferred-{id}"));
        }
        Some(file_key(&std::fs::read(p).ok()?))
    })
    .into_iter()
    .map(|h| h.flatten())
    .collect();
    let mut k = Key::new();
    k.field(MAGIC.as_bytes());
    for h in hashes {
        k.field(h?.as_bytes());
    }
    Some(k.hex())
}

/// The key of the modules at `paths` (from the prefetch thread when it
/// hashed these files), when the build has a cache.
pub(crate) fn deps_key(paths: &[PathBuf]) -> Option<String> {
    cache_root()?;
    let mut slot = PREFETCH.lock().unwrap();
    if let Some((p, f)) = slot.take() {
        // (The key alone does not need the modules read.)
        if p == paths && !matches!(f, Fetch::Deferred(_)) {
            let fetched = f.wait();
            let key = fetched.deps_key.clone();
            *slot = Some((p, Fetch::Done(fetched)));
            return key.or_else(|| deps_key_of(paths));
        }
        *slot = Some((p, f));
    }
    drop(slot);
    deps_key_of(paths)
}

fn hint_path(root: &Path, hint: &str) -> PathBuf {
    root.join("hints").join(hint)
}

/// Where the object for these keys is kept, and the file that tells the
/// next build of the same source (`hint`) which dependencies' modules gave
/// it.
pub(crate) fn cache_paths(deps_key: &str, own_key: &str, hint: &str) -> Option<(PathBuf, PathBuf)> {
    let root = cache_root()?;
    Some((root.join(deps_key).join(format!("{own_key}.o")), hint_path(&root, hint)))
}

/// Leaves the hint for the object at `object`.
pub(crate) fn cache_note(object: &Path, hint: &Path) {
    let deps_key = object.parent().and_then(|d| d.file_name()).and_then(|n| n.to_str()).unwrap_or_default();
    if std::fs::read_to_string(hint).is_ok_and(|old| old == deps_key) {
        return;
    }
    let tmp = hint.with_extension(format!("tmp{}", std::process::id()));
    if hint.parent().is_some_and(|d| std::fs::create_dir_all(d).is_ok()) && std::fs::write(&tmp, deps_key).is_ok() {
        let _ = std::fs::rename(&tmp, hint);
    }
}

/// whizzler's object writer finishes ELF files with their section headers and
/// Mach-O and COFF files with their symbol string table. The parser bounds
/// checks the ELF headers. Its string tables are lazy: reading the first
/// entry checks the range of the entire table against the mapped slice.
fn complete_object(bytes: &[u8]) -> bool {
    use object::{File, Object as _, ObjectKind};
    let Ok(file) = File::parse(bytes) else { return false };
    if file.kind() != ObjectKind::Relocatable {
        return false;
    }
    match file {
        File::Elf64(f) => !f.elf_section_table().is_empty(),
        File::MachO64(f) => f.macho_symbol_table().strings().get(0).is_ok(),
        File::Coff(f) => f.coff_symbol_table().strings().get(0).is_ok(),
        _ => false,
    }
}

/// Restore the object to rustc's private output and check that it is
/// complete before handing it to the linker. A miss goes through codegen,
/// which atomically replaces a damaged entry in the store.
pub(crate) fn cache_get(object: &Path, out: &Path) -> Option<u64> {
    let _ = std::fs::remove_file(out);
    let len = std::fs::copy(object, out).ok()?.checked_sub(32)?;
    let file = std::fs::File::options().read(true).write(true).open(out).ok()?;
    {
        // The private copy cannot change under validation, even if a concurrent
        // writer replaces the entry. Release the mapping before truncating.
        let bytes = unsafe { rustc_data_structures::memmap::Mmap::map(file.try_clone().ok()?) }.ok()?;
        let (payload, digest) = bytes.split_at_checked(usize::try_from(len).ok()?)?;
        if blake3::hash(payload).as_bytes() != digest || !complete_object(payload) {
            return None;
        }
    }
    file.set_len(len).ok()?;
    Some(len)
}

/// Publish the payload and its checksum as one generation, so a reader
/// cannot see a digest belonging to a different object.
pub(crate) fn store_object(object: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let tmp = object.with_extension(format!("tmp{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let mut f = std::fs::File::create_new(&tmp)?;
    let result = (|| {
        f.write_all(bytes)?;
        f.write_all(blake3::hash(bytes).as_bytes())?;
        drop(f);
        std::fs::rename(&tmp, object)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(tmp);
    }
    result
}

pub(crate) fn cache_put(object: &Path, hint: &Path, bytes: &[u8]) {
    if let Some(dir) = object.parent()
        && std::fs::create_dir_all(dir).is_ok()
        && store_object(object, bytes).is_ok()
    {
        cache_note(object, hint);
    }
}

fn drops_upstream_objects(sess: &rustc_session::Session) -> bool {
    use rustc_session::config::Lto;
    match sess.lto() {
        Lto::Fat => true,
        Lto::Thin => !sess.opts.cg.linker_plugin_lto.enabled(),
        _ => false,
    }
}

/// Under `-C lto` (fat, or thin without `-C linker-plugin-lto`) rustc links
/// none of the Rust objects of the rlibs: it expects the crate's own
/// object to hold the whole program. whizzler's holds what the whole-program
/// step merged (the crates whose modules it read); the others (the
/// prebuilt std, a crate without whizzler IR, or all of them when the step
/// did not run) are linked from their rlibs as usual, after the crate's
/// objects. A GNU-style ELF linker reads them as a group: rustc's object
/// that breaks the cycles inside std is not made under LTO either.
pub(crate) fn relink_upstream_objects(sess: &rustc_session::Session, info: &mut rustc_codegen_ssa::CrateInfo) {
    use rustc_middle::middle::dependency_format::Linkage;
    use rustc_structures::NativeLibKind;
    if !drops_upstream_objects(sess) {
        return;
    }
    let merged = crate::driver::merged_lto_module_paths();
    let mut rlibs: Vec<PathBuf> = Vec::new();
    for ty in info.crate_types.iter().filter(|t| **t != CrateType::Rlib) {
        let Some(list) = info.dependency_formats.get(ty) else { continue };
        for &cnum in &info.used_crates {
            if list.get(cnum) != Some(&Linkage::Static)
                || info.compiler_builtins == Some(cnum)
                || info.is_no_builtins.contains(&cnum)
            {
                // (rustc links those itself, LTO or not.)
                continue;
            }
            let Some(rlib) = info.used_crate_source.get(&cnum).and_then(|s| s.rlib.clone()) else { continue };
            if merged.contains(&sidecar(&rlib)) || rlibs.contains(&rlib) {
                continue;
            }
            rlibs.push(rlib);
        }
    }
    if rlibs.is_empty() {
        return;
    }
    let target = &sess.target;
    // (GNU ld for ELF and for MinGW's COFF; not wasm-ld, ld64 or link.exe.)
    let group = target.arch != rustc_target::spec::Arch::Wasm32
        && (target.binary_format == rustc_target::spec::BinaryFormat::Elf
            || (target.binary_format == rustc_target::spec::BinaryFormat::Coff && !target.is_like_msvc));
    let arg = |a: &str| rustc_codegen_ssa::NativeLib {
        kind: NativeLibKind::LinkArg,
        name: rustc_span::Symbol::intern(a),
        cfg: None,
        verbatim: false,
        dll_imports: Vec::new(),
    };
    if group {
        info.used_libraries.push(arg("--start-group"));
    }
    for rlib in &rlibs {
        info.used_libraries.push(arg(&rlib.to_string_lossy()));
    }
    if group {
        info.used_libraries.push(arg("--end-group"));
    }
}
