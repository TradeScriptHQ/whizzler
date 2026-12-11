//! # whizzler-object
//!
//! Writes relocatable object files from compiled functions and data
//! declarations. The entry point ([`write_object`]) is format-agnostic;
//! each binary format has its own module (Mach-O, ELF, COFF).
//!
//! Symbol names in whizzler IR are C-level names (what rustc's `symbol_name`
//! returns); the writer adds the platform prefix (`_` on Mach-O), except
//! for verbatim names prefixed with `\x01` (LLVM/rustc `#[link_name = "\u{1}..."]`),
//! which emit the suffix literally without a platform prefix.

use whizzler_codegen::{BinaryFormat, CompiledFunction, RelocKind, RelocTarget, Triple};
use whizzler_ir::{FuncId, ModuleDecls};

mod codesign;
mod dwarf;
mod elf;
mod fold;
mod local_names;
mod macho;
pub mod patch;
mod symbols;

/// Splits a whizzler IR symbol name into `(raw_name, is_verbatim)`.
///
/// Rust/LLVM marks verbatim object symbol names (such as `bindgen`'s
/// `#[link_name = "\u{1}__ZN..."]` on Mach-O or `"\u{1}_ZN..."` on ELF) with
/// a leading `\x01` byte. The marker is never part of the emitted object
/// symbol name, and suppresses the platform leading underscore on Mach-O.
#[inline]
pub(crate) fn parse_symbol_name(name: &str) -> (&str, bool) {
    match name.strip_prefix('\x01') {
        Some(raw) => (raw, true),
        None => (name, false),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjectError(pub String);

impl std::fmt::Display for ObjectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "object writer: {}", self.0)
    }
}
impl std::error::Error for ObjectError {}

#[derive(Clone, Debug, Default)]
pub struct ObjectOptions {
    /// Emit unwind tables (compact unwind on Mach-O, `.eh_frame` on ELF,
    /// `.pdata` / `.xdata` on COFF).
    pub unwind_info: bool,
    /// Identical code folding: functions with the same machine code share
    /// one body, and identical anonymous constants one copy (Mach-O,
    /// ELF, AMD64 COFF and WebAssembly; off for unoptimized builds, where
    /// every function keeps its own code).
    pub fold_identical: bool,
}

/// Cleanup-only tables contain a byte header and ULEB128 fields. Keep the
/// usual word alignment for tables that reference catch types.
fn lsda_align(table: &[u8]) -> u64 {
    if table.starts_with(&[0xff, 0xff, 0x01]) { 1 } else { 4 }
}

/// Writes an object file for `triple` containing the compiled `funcs` and
/// every data object defined in `decls`. Functions declared in `decls` but
/// not present in `funcs` become undefined (imported) symbols.
pub fn write_object(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    if !matches!(triple.format, BinaryFormat::Elf | BinaryFormat::Wasm)
        && (decls.funcs.iter().any(|f| f.linkage == whizzler_ir::Linkage::WeakImport)
            || decls.datas.iter().any(|d| d.linkage == whizzler_ir::Linkage::WeakImport))
    {
        return Err(ObjectError(format!("weak imports require ELF or Wasm (target format {:?})", triple.format)));
    }
    if triple.format != BinaryFormat::Wasm {
        check_bounds(decls, funcs)?;
    }
    match triple.format {
        BinaryFormat::MachO => macho::write(triple, decls, funcs, opts),
        BinaryFormat::Elf => elf::write(triple, decls, funcs, opts),
        // Windows objects are written by LLVM: whizzler builds Windows targets with the standard backend.
        BinaryFormat::Coff => Err(ObjectError("COFF objects are not written by this backend".into())),
        // WebAssembly objects are written by LLVM: whizzler builds wasm32 targets with the standard backend.
        BinaryFormat::Wasm => Err(ObjectError("WebAssembly objects are not written by this backend".into())),
    }
}

/// Rejects input that would make a writer index out of bounds (and panic),
/// or emit an object whose relocations patch bytes outside their section:
/// function and data ids must name declarations, and every relocated field
/// must lie inside its function's code or its data object's bytes.
fn check_bounds(decls: &ModuleDecls, funcs: &[(FuncId, CompiledFunction)]) -> Result<(), ObjectError> {
    let func_ok = |f: FuncId| f.index() < decls.funcs.len();
    let data_ok = |d: whizzler_ir::DataId| d.index() < decls.datas.len();
    let inside = |offset: u32, width: u64, len: usize| u64::from(offset) + width <= len as u64;
    for (id, cf) in funcs {
        if !func_ok(*id) {
            return Err(ObjectError(format!("compiled function {} is not declared", id.index())));
        }
        let name = &decls.func(*id).name;
        for r in &cf.relocs {
            let width = if r.kind == RelocKind::Abs64 { 8 } else { 4 };
            if !inside(r.offset, width, cf.code.len()) {
                return Err(ObjectError(format!("{name}: relocation at {:#x} is outside the function ({} bytes)", r.offset, cf.code.len())));
            }
            let target_ok = match r.target {
                RelocTarget::Func(f) => func_ok(f),
                RelocTarget::Data(d) => data_ok(d),
                _ => true,
            };
            if !target_ok {
                return Err(ObjectError(format!("{name}: relocation at {:#x} names an undeclared symbol", r.offset)));
            }
        }
    }
    for d in &decls.datas {
        for r in &d.relocs {
            if !inside(r.offset, 8, d.bytes.len()) {
                return Err(ObjectError(format!("{}: relocation at {:#x} is outside the data ({} bytes)", d.name, r.offset, d.bytes.len())));
            }
            let target_ok = match r.target {
                whizzler_ir::Symbol::Func(f) => func_ok(f),
                whizzler_ir::Symbol::Data(t) => data_ok(t),
            };
            if !target_ok {
                return Err(ObjectError(format!("{}: relocation at {:#x} names an undeclared symbol", d.name, r.offset)));
            }
        }
    }
    Ok(())
}
