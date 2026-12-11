//! ELF64 relocatable objects (AArch64 and x86-64 Linux) on top of the
//! `object` crate.
//!
//! * Every function and data object gets its own section (`.text.<name>`,
//!   `.rodata.<name>`, ...), so `--gc-sections` drops what the link does not
//!   reach. `Weak` definitions are weak symbols without a COMDAT group (the
//!   `object` crate leaves relocation sections out of groups, which GNU ld
//!   rejects): the linker binds every reference to one copy and garbage
//!   collection drops the sections of the others.
//! * Symbols carry no prefix. `Import` declarations only become undefined
//!   symbols when a relocation refers to them (`symbols.rs`).
//! * Unwind information is `.eh_frame` (see [`eh_frame`]). Functions with
//!   landing pads (`panic=unwind`) get their LSDA in
//!   `.gcc_except_table.<name>` and a CIE that names the personality routine.
//! * `.note.GNU-stack` marks the stack non-executable.

use whizzler_codegen::{Arch, CompiledFunction, RelocKind, Triple, UnwindInfo};
use whizzler_ir::{DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use object::write::{Object, Relocation, SectionId, StandardSection, Symbol, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind, SymbolScope, elf,
};

use crate::symbols::Symbols;
use crate::fold::{ANON_DATA_PREFIX, fold_identical};
use crate::{ObjectError, ObjectOptions};

fn scope_of(l: Linkage) -> (SymbolScope, bool) {
    match l {
        Linkage::Export | Linkage::Import => (SymbolScope::Dynamic, false),
        Linkage::Hidden => (SymbolScope::Linkage, false),
        Linkage::Local => (SymbolScope::Compilation, false),
        Linkage::Weak | Linkage::WeakImport => (SymbolScope::Dynamic, true),
    }
}

/// The section type the linker and loader expect of the `.init_array`
/// family, as LLVM gives it.
fn elf_array_type(name: &str) -> Option<u32> {
    let is = |base: &str| name == base || name.strip_prefix(base).is_some_and(|rest| rest.starts_with('.'));
    if is(".init_array") {
        Some(elf::SHT_INIT_ARRAY)
    } else if is(".fini_array") {
        Some(elf::SHT_FINI_ARRAY)
    } else if is(".preinit_array") {
        Some(elf::SHT_PREINIT_ARRAY)
    } else {
        None
    }
}

pub(crate) fn write(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let x86 = match triple.arch {
        Arch::Aarch64 => false,
        Arch::X86_64 => true,
        #[allow(unreachable_patterns)]
        _ => return Err(ObjectError(format!("ELF for {:?} is not supported yet", triple.arch))),
    };
    let arch = if x86 { Architecture::X86_64 } else { Architecture::Aarch64 };
    let abs64 = if x86 { elf::R_X86_64_64 } else { elf::R_AARCH64_ABS64 };
    let mut obj = Object::new(BinaryFormat::Elf, arch, Endianness::Little);
    let mut syms = Symbols::new(decls, SymbolScope::Unknown);

    let (fcanon, dcanon) = fold_identical(decls, funcs, opts.fold_identical);
    let local_names = crate::local_names::local_names(decls, funcs, &fcanon);

    // Functions: one section each.
    let mut func_sec: Vec<SectionId> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        let d = decls.func(*id);
        if syms.funcs[id.index()].is_some() {
            return Err(ObjectError(format!("function {} compiled twice", d.name)));
        }
        let rep = fcanon[k] as usize;
        if rep != k && d.linkage == Linkage::Local {
            // Folded: references go to the representative.
            syms.funcs[id.index()] = syms.funcs[funcs[rep].0.index()];
            func_sec.push(func_sec[rep]);
            continue;
        }
        let (scope, weak) = scope_of(d.linkage);
        let raw_name = crate::parse_symbol_name(local_names.get(id).copied().unwrap_or(&d.name)).0;
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        syms.funcs[id.index()] = Some(sym);
        if rep != k {
            // Folded: an alias of the representative.
            obj.set_symbol_data(sym, func_sec[rep], 0, cf.code.len() as u64);
            func_sec.push(func_sec[rep]);
            continue;
        }
        if let Some(name) = d.section.as_deref() {
            if name.is_empty() {
                return Err(ObjectError(format!("link_section \"\" on `{}`: empty section name", d.name)));
            }
            let sec = obj.add_section(Vec::new(), name.as_bytes().to_vec(), SectionKind::Text);
            obj.section_mut(sec).flags = object::SectionFlags::Elf {
                sh_flags: u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR),
            };
            obj.set_section_data(sec, cf.code.as_slice(), cf.align.max(4) as u64);
            obj.set_symbol_data(sym, sec, 0, cf.code.len() as u64);
            func_sec.push(sec);
            continue;
        }
        let sec = obj.add_subsection(StandardSection::Text, crate::parse_symbol_name(&d.name).0.as_bytes());
        obj.set_section_data(sec, cf.code.as_slice(), cf.align.max(4) as u64);
        obj.set_symbol_data(sym, sec, 0, cf.code.len() as u64);
        func_sec.push(sec);
    }

    // Data objects: one section each, except those a `#[link_section]` puts
    // in a section of its name.
    let mut data_sec: Vec<Option<SectionId>> = vec![None; decls.datas.len()];
    let mut data_base: Vec<u64> = vec![0; decls.datas.len()];
    let mut section_writable: rustc_hash::FxHashMap<&str, bool> = Default::default();
    let mut section_used: rustc_hash::FxHashMap<&str, bool> = Default::default();
    for d in decls.datas.iter().filter(|d| d.linkage.is_definition()) {
        if let Some(name) = d.section.as_deref() {
            let writable = matches!(d.kind, DataKind::Writable | DataKind::Zeroed) || !d.relocs.is_empty();
            *section_writable.entry(name).or_insert(false) |= writable;
            *section_used.entry(name).or_insert(false) |= d.used;
        }
    }
    let mut named_secs: rustc_hash::FxHashMap<&str, SectionId> = Default::default();
    for (i, d) in decls.datas.iter().enumerate() {
        if !d.linkage.is_definition() {
            continue;
        }
        if dcanon[i] != i as u32 {
            // Folded: references go to the representative.
            syms.datas[i] = syms.datas[dcanon[i] as usize];
            continue;
        }
        let tls = d.kind == DataKind::ThreadLocal;
        let align = d.align.max(1) as u64;
        // An anonymous allocation has no symbol of its own (it would end up
        // in the linked symbol table): it is the start of its section.
        if d.linkage == Linkage::Local
            && d.section.is_none()
            && !d.used
            && d.name.starts_with(ANON_DATA_PREFIX)
            && matches!(d.kind, DataKind::ReadOnly | DataKind::Writable)
            && !d.bytes.is_empty()
        {
            let std = match d.kind {
                DataKind::ReadOnly if d.relocs.is_empty() => StandardSection::ReadOnlyData,
                DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
                _ => StandardSection::Data,
            };
            let sec = obj.add_subsection(std, d.name.as_bytes());
            obj.set_section_data(sec, d.bytes.as_slice(), align);
            syms.datas[i] = Some(obj.section_symbol(sec));
            data_sec[i] = Some(sec);
            continue;
        }
        let (scope, weak) = scope_of(d.linkage);
        let raw_name = crate::parse_symbol_name(&d.name).0;
        let sym = obj.add_symbol(Symbol {
            name: raw_name.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: if tls { SymbolKind::Tls } else { SymbolKind::Data },
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        syms.datas[i] = Some(sym);
        if let Some(name) = d.section.as_deref() {
            if tls {
                return Err(ObjectError(format!("link_section \"{name}\" on `{}`: not supported on a thread-local static", d.name)));
            }
            if d.kind.is_macho_initializer() {
                return Err(ObjectError(format!("link_section \"{name}\" on `{}`: Mach-O initializers require a Mach-O target", d.name)));
            }
            if name.is_empty() {
                return Err(ObjectError(format!("link_section \"\" on `{}`: empty section name", d.name)));
            }
            let sec = *named_secs.entry(name).or_insert_with(|| {
                let writable = section_writable.get(name).copied().unwrap_or(false);
                let kind = match elf_array_type(name) {
                    Some(sh_type) => SectionKind::Elf(sh_type),
                    None if writable => SectionKind::Data,
                    None => SectionKind::ReadOnlyData,
                };
                let sec = obj.add_section(Vec::new(), name.as_bytes().to_vec(), kind);
                let mut sh_flags = u64::from(elf::SHF_ALLOC);
                if writable {
                    sh_flags |= u64::from(elf::SHF_WRITE);
                }
                if section_used.get(name).copied().unwrap_or(false) {
                    sh_flags |= u64::from(elf::SHF_GNU_RETAIN);
                }
                obj.section_mut(sec).flags = object::SectionFlags::Elf { sh_flags };
                sec
            });
            data_base[i] = obj.add_symbol_data(sym, sec, d.bytes.as_slice(), align);
            data_sec[i] = Some(sec);
            continue;
        }
        let all_zero = d.relocs.is_empty() && d.bytes.iter().all(|&b| b == 0);
        let std = match d.kind {
            DataKind::ReadOnly if d.relocs.is_empty() => StandardSection::ReadOnlyData,
            DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
            DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => return Err(ObjectError("Mach-O initializers require a Mach-O target".into())),
            DataKind::Writable => StandardSection::Data,
            DataKind::Zeroed => StandardSection::UninitializedData,
            DataKind::ThreadLocal if all_zero => StandardSection::UninitializedTls,
            DataKind::ThreadLocal => StandardSection::Tls,
        };
        let sec = obj.add_subsection(std, raw_name.as_bytes());
        if d.used {
            let mut sh_flags = u64::from(elf::SHF_ALLOC | elf::SHF_GNU_RETAIN);
            if matches!(std, StandardSection::Data | StandardSection::UninitializedData | StandardSection::Tls | StandardSection::UninitializedTls) {
                sh_flags |= u64::from(elf::SHF_WRITE);
            }
            if matches!(std, StandardSection::Tls | StandardSection::UninitializedTls) {
                sh_flags |= u64::from(elf::SHF_TLS);
            }
            obj.section_mut(sec).flags = object::SectionFlags::Elf { sh_flags };
        }
        if matches!(std, StandardSection::UninitializedData | StandardSection::UninitializedTls) {
            obj.add_symbol_bss(sym, sec, d.bytes.len() as u64, align);
        } else {
            obj.set_section_data(sec, d.bytes.as_slice(), align);
            obj.set_symbol_data(sym, sec, 0, d.bytes.len() as u64);
        }
        data_sec[i] = Some(sec);
    }

    // Code relocations.
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        for r in &cf.relocs {
            let at = r.offset as usize;
            let word = cf.code.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).unwrap_or(0);
            let (r_type, addend) = if x86 {
                // The 32-bit fields end their instruction: the value is
                // relative to the address after the field.
                (x86_64_reloc(r.kind, &cf.code, at), if matches!(r.kind, RelocKind::Abs64 | RelocKind::X86TpOff32) { r.addend } else { r.addend - 4 })
            } else {
                (aarch64_reloc(r.kind, word), r.addend)
            };
            let r_type = r_type
                .ok_or_else(|| ObjectError(format!("{}: relocation {:?} on {word:#010x} has no ELF form", decls.func(*id).name, r.kind)))?;
            let symbol = syms.target(&mut obj, r.target);
            obj.add_relocation(
                func_sec[k],
                Relocation { offset: r.offset as u64, symbol, addend, flags: RelocationFlags::Elf { r_type } },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Data relocations.
    for (i, d) in decls.datas.iter().enumerate() {
        let Some(sec) = data_sec[i] else { continue };
        for r in &d.relocs {
            let symbol = match r.target {
                IrSymbol::Func(f) => syms.func(&mut obj, f),
                IrSymbol::Data(t) => syms.data(&mut obj, t),
            };
            obj.add_relocation(
                sec,
                Relocation {
                    offset: data_base[i] + r.offset as u64,
                    symbol,
                    addend: r.addend,
                    flags: RelocationFlags::Elf { r_type: abs64 },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    if opts.unwind_info && !funcs.is_empty() {
        eh_frame(&mut obj, decls, &mut syms, funcs, &func_sec, &fcanon, x86)?;
    }

    if let Some(dbg) = &decls.debug {
        let mut at: rustc_hash::FxHashMap<whizzler_ir::FuncId, usize> =
            rustc_hash::FxHashMap::with_capacity_and_hasher(funcs.len(), Default::default());
        for (k, (id, _)) in funcs.iter().enumerate() {
            if fcanon[k] == k as u32 {
                at.insert(*id, k);
            }
        }
        let ranges: Vec<_> = dbg
            .funcs
            .iter()
            .filter_map(|f| {
                let k = *at.get(&f.func)?;
                let sym = syms.funcs[f.func.index()]?;
                Some(crate::dwarf::DebugRange { sym, addend: 0, size: funcs[k].1.code.len() as u64, func: f, rows: &funcs[k].1.lines })
            })
            .collect();
        crate::dwarf::emit(&mut obj, dbg, &ranges, None)?;
    }

    // Non-executable stack.
    obj.add_section(Vec::new(), b".note.GNU-stack".to_vec(), SectionKind::Other);

    obj.write().map_err(|e| ObjectError(e.to_string()))
}

/// The ELF relocation type for `kind` applied to the instruction `word`.
/// The ISA's relocation kinds name the field being patched; ELF further
/// splits them by instruction (`bl` vs `b`, `add` vs the scaled offset of a
/// load/store).
fn aarch64_reloc(kind: RelocKind, word: u32) -> Option<u32> {
    Some(match kind {
        RelocKind::Arm64Call26 => {
            if word >> 31 == 1 {
                elf::R_AARCH64_CALL26
            } else {
                elf::R_AARCH64_JUMP26
            }
        }
        RelocKind::Arm64Page21 => elf::R_AARCH64_ADR_PREL_PG_HI21,
        RelocKind::Arm64PageOff12 => {
            if word & 0x1f00_0000 == 0x1100_0000 {
                elf::R_AARCH64_ADD_ABS_LO12_NC
            } else if word & 0x3b00_0000 == 0x3900_0000 {
                // Load/store with a scaled unsigned offset: the scale is
                // the access size (SIMD&FP 128-bit: size 00, opc 1x).
                let size = word >> 30;
                let vector = word & (1 << 26) != 0;
                match (size, vector && word & (1 << 23) != 0) {
                    (0, true) => elf::R_AARCH64_LDST128_ABS_LO12_NC,
                    (0, false) => elf::R_AARCH64_LDST8_ABS_LO12_NC,
                    (1, _) => elf::R_AARCH64_LDST16_ABS_LO12_NC,
                    (2, _) => elf::R_AARCH64_LDST32_ABS_LO12_NC,
                    _ => elf::R_AARCH64_LDST64_ABS_LO12_NC,
                }
            } else {
                return None;
            }
        }
        RelocKind::Arm64GotPage21 => elf::R_AARCH64_ADR_GOT_PAGE,
        RelocKind::Arm64GotPageOff12 => elf::R_AARCH64_LD64_GOT_LO12_NC,
        RelocKind::Arm64TlsDescPage21 => elf::R_AARCH64_TLSDESC_ADR_PAGE21,
        RelocKind::Arm64TlsDescLd64Lo12 => elf::R_AARCH64_TLSDESC_LD64_LO12,
        RelocKind::Arm64TlsDescAddLo12 => elf::R_AARCH64_TLSDESC_ADD_LO12,
        RelocKind::Arm64TlsDescCall => elf::R_AARCH64_TLSDESC_CALL,
        RelocKind::Abs64 => elf::R_AARCH64_ABS64,
        // Mach-O thread-local variable descriptors.
        RelocKind::Arm64TlvPage21 | RelocKind::Arm64TlvPageOff12 => return None,
        #[allow(unreachable_patterns)]
        _ => return None,
    })
}

/// The ELF relocation type for the x86-64 `kind` whose 32-bit field is at
/// `at` in `code`.
fn x86_64_reloc(kind: RelocKind, code: &[u8], at: usize) -> Option<u32> {
    Some(match kind {
        // Through the PLT when the callee is not in the link unit.
        RelocKind::X86CallPc32 => elf::R_X86_64_PLT32,
        RelocKind::X86PcRel32 => elf::R_X86_64_PC32,
        // `mov r64, [rip + sym@GOTPCREL]` with a REX prefix: the linker may
        // relax it to a `lea` when the symbol binds locally.
        RelocKind::X86GotPcRel32 => {
            if at >= 3 && code[at - 2] == 0x8B && code[at - 3] & 0xF8 == 0x48 && code[at - 1] & 0xC7 == 0x05 {
                elf::R_X86_64_REX_GOTPCRELX
            } else {
                elf::R_X86_64_GOTPCREL
            }
        }
        RelocKind::X86TlsGd => elf::R_X86_64_TLSGD,
        RelocKind::X86TpOff32 => elf::R_X86_64_TPOFF32,
        RelocKind::X86GotTpOff32 => elf::R_X86_64_GOTTPOFF,
        RelocKind::Abs64 => elf::R_X86_64_64,
        // Mach-O thread-local variable descriptors, AArch64 kinds.
        _ => return None,
    })
}

// ------------------------------------------------------------- .eh_frame

const DW_CFA_NOP: u8 = 0x00;
const DW_CFA_ADVANCE_LOC: u8 = 0x40;
const DW_CFA_OFFSET: u8 = 0x80;
const DW_CFA_OFFSET_EXTENDED: u8 = 0x05;
const DW_CFA_DEF_CFA: u8 = 0x0c;
const DW_CFA_DEF_CFA_REGISTER: u8 = 0x0d;
const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0e;
/// DW_EH_PE_pcrel | DW_EH_PE_sdata4
const PTR_ENC: u8 = 0x1b;
/// DW_EH_PE_indirect | DW_EH_PE_pcrel | DW_EH_PE_sdata4
const PERSONALITY_ENC: u8 = 0x9b;
const DW_SP: u8 = 31;
const DW_FP: u8 = 29;
const DW_LR: u8 = 30;
/// Code is 4-byte instructions; saved registers are 8-byte slots below the CFA.
const CODE_ALIGN: u8 = 4;
const DATA_ALIGN: i64 = -8;

fn push_uleb128(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// `reg` is saved at CFA - `below` (a positive multiple of 8).
fn cfa_offset(out: &mut Vec<u8>, reg: u8, below: u32) {
    let factored = (below as i64 / -DATA_ALIGN) as u64;
    if reg < 64 {
        out.push(DW_CFA_OFFSET | reg);
    } else {
        out.push(DW_CFA_OFFSET_EXTENDED);
        push_uleb128(out, reg as u64);
    }
    push_uleb128(out, factored);
}

/// The DWARF register number of the first register of a callee-saved pair
/// (and its partner right after it): x19..x28, then d8..d15 (v8 is 72).
const PAIRS: [(u32, u8); 9] =
    [(0x001, 19), (0x002, 21), (0x004, 23), (0x008, 25), (0x010, 27), (0x100, 72), (0x200, 74), (0x400, 76), (0x800, 78)];

/// The call frame instructions of an AArch64 function, from its compact
/// unwind encoding. The backend's frames have one shape (`emit.rs`, the same
/// one Mach-O compact unwind's FRAME mode describes), so the encoding is the
/// whole frame description:
///
/// ```text
///   stp  b_n, a_n, [sp, #-(16 + cs)]!     // or stp x29, x30, [sp, #-16]!
///   stp  b_k, a_k, [sp, #cs - 16(k+1)]    // remaining pairs, k = 0..n-1
///   stp  x29, x30, [sp, #cs]
///   add  x29, sp, #cs                     // CFA = x29 + 16 from here on
/// ```
///
/// Pair k is saved with `a` at fp - 16k - 8 and `b` at fp - 16k - 16. Each
/// prologue instruction gets its own row, so the tables are exact at every
/// instruction but the epilogue (which compact unwind does not describe
/// either).
fn aarch64_cfi(enc: u32) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    match enc & 0x0f00_0000 {
        // Frameless leaf with no stack: the CIE's `CFA = sp` holds throughout.
        0x0200_0000 if enc & 0x00ff_f000 == 0 => return Some(out),
        0x0400_0000 => {}
        _ => return None,
    }
    let pairs: Vec<u8> = PAIRS.iter().filter(|(bit, _)| enc & bit != 0).map(|&(_, r)| r).collect();
    let n = pairs.len() as u32;
    let cs = 16 * n;
    let save_pair = |out: &mut Vec<u8>, k: u32| {
        let a = pairs[k as usize];
        cfa_offset(out, a, 24 + 16 * k);
        cfa_offset(out, a + 1, 32 + 16 * k);
    };
    let save_fp_lr = |out: &mut Vec<u8>| {
        cfa_offset(out, DW_FP, 16);
        cfa_offset(out, DW_LR, 8);
    };
    // After the first instruction: sp moved by the whole register area.
    out.push(DW_CFA_ADVANCE_LOC | 1);
    out.push(DW_CFA_DEF_CFA_OFFSET);
    push_uleb128(&mut out, (16 + cs) as u64);
    if n == 0 {
        save_fp_lr(&mut out);
    } else {
        save_pair(&mut out, n - 1);
        for k in 0..n - 1 {
            out.push(DW_CFA_ADVANCE_LOC | 1);
            save_pair(&mut out, k);
        }
        out.push(DW_CFA_ADVANCE_LOC | 1);
        save_fp_lr(&mut out);
    }
    // After `add x29, sp, #cs`.
    out.push(DW_CFA_ADVANCE_LOC | 1);
    out.push(DW_CFA_DEF_CFA);
    push_uleb128(&mut out, DW_FP as u64);
    push_uleb128(&mut out, 16);
    Some(out)
}

/// x86-64 DWARF register numbers.
const DW_X86_RBP: u8 = 6;
const DW_X86_RSP: u8 = 7;
const DW_X86_RA: u8 = 16;

/// The call frame instructions of an x86-64 function, from its compact
/// unwind encoding (`whizzler-x86_64/src/emit.rs`: the frames have one shape,
/// which Mach-O's RBP_FRAME mode describes):
///
/// ```text
///   push rbp                 // 1 byte
///   mov  rbp, rsp            // 3 bytes; CFA = rbp + 16 from here on
///   push r_0 ... push r_n-1  // callee-saved: rbx (1 byte), r12..r15 (2 bytes)
/// ```
///
/// `r_j` is saved at rbp - 8(j + 1). The encoding lists the registers last
/// pushed first. Each prologue instruction gets its own row; the epilogue
/// is not described (as in compact unwind).
fn x86_64_cfi(enc: u32) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    match enc & 0x0f00_0000 {
        // Frameless, nothing but the return address on the stack: the
        // CIE's `CFA = rsp + 8` holds throughout.
        0x0200_0000 if enc & 0x00ff_ffff == 0x0001_0000 => return Some(out),
        0x0100_0000 => {}
        _ => return None,
    }
    // After `push rbp`.
    out.push(DW_CFA_ADVANCE_LOC | 1);
    out.push(DW_CFA_DEF_CFA_OFFSET);
    push_uleb128(&mut out, 16);
    cfa_offset(&mut out, DW_X86_RBP, 16);
    // After `mov rbp, rsp`.
    out.push(DW_CFA_ADVANCE_LOC | 3);
    out.push(DW_CFA_DEF_CFA_REGISTER);
    push_uleb128(&mut out, DW_X86_RBP as u64);
    let n = (enc >> 16) & 0xff;
    if n > 5 {
        return None;
    }
    for j in 0..n {
        let (reg, push_len) = match (enc >> (3 * (n - 1 - j))) & 7 {
            1 => (3, 1),
            2 => (12, 2),
            3 => (13, 2),
            4 => (14, 2),
            5 => (15, 2),
            _ => return None,
        };
        out.push(DW_CFA_ADVANCE_LOC | push_len);
        cfa_offset(&mut out, reg, 16 + 8 * (j + 1));
    }
    Some(out)
}

fn pad_to_8_bytes(out: &mut Vec<u8>, start: usize) {
    while (out.len() - start) % 8 != 0 {
        out.push(DW_CFA_NOP);
    }
}

/// Appends a CIE with the common call frame setup (`CFA = sp`; on x86-64
/// `CFA = rsp + 8` with the return address at CFA - 8). With
/// `personality`, the augmentation is "zPLR" and the offset of the
/// personality pointer (to relocate) is returned; otherwise it is "zR".
fn emit_cie(data: &mut Vec<u8>, personality: bool, x86: bool) -> Option<u64> {
    let start = data.len();
    let mut at = None;
    data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
    data.extend_from_slice(&0u32.to_le_bytes()); // CIE id
    data.push(1); // version
    data.extend_from_slice(if personality { &b"zPLR\0"[..] } else { &b"zR\0"[..] });
    push_uleb128(data, if x86 { 1 } else { CODE_ALIGN as u64 });
    data.push((DATA_ALIGN & 0x7f) as u8); // sleb128(-8)
    push_uleb128(data, if x86 { DW_X86_RA } else { DW_LR } as u64); // return address register
    if personality {
        push_uleb128(data, 7); // augmentation data length
        data.push(PERSONALITY_ENC);
        at = Some(data.len() as u64);
        data.extend_from_slice(&0u32.to_le_bytes()); // personality pointer slot (relocated)
        data.push(PTR_ENC); // LSDA pointers
    } else {
        push_uleb128(data, 1); // augmentation data length
    }
    data.push(PTR_ENC); // FDE pointers
    data.push(DW_CFA_DEF_CFA);
    if x86 {
        push_uleb128(data, DW_X86_RSP as u64);
        push_uleb128(data, 8);
        cfa_offset(data, DW_X86_RA, 8);
    } else {
        push_uleb128(data, DW_SP as u64);
        push_uleb128(data, 0);
    }
    pad_to_8_bytes(data, start);
    let len = (data.len() - start - 4) as u32;
    data[start..start + 4].copy_from_slice(&len.to_le_bytes());
    at
}

/// Writes `.eh_frame`: a CIE and an FDE per function. FDEs address their
/// function through its section symbol (pc-relative, `R_AARCH64_PREL32` /
/// `R_X86_64_PC32`),
/// so the linker drops the FDE along with a discarded function section.
///
/// Functions with landing pads (`panic=unwind`) use a second CIE with the
/// augmentation "zPLR": it names the personality routine through a pointer
/// slot (`DW.ref.<personality>`, a hidden weak data object like the ones
/// GCC and LLVM emit, so the read-only `.eh_frame` needs no dynamic
/// relocation), and each FDE points to the function's LSDA, which lives in
/// a garbage-collectable section shared by functions with identical tables.
fn eh_frame<'a>(
    obj: &mut Object<'a>,
    decls: &ModuleDecls,
    syms: &mut Symbols<'_>,
    funcs: &'a [(FuncId, CompiledFunction)],
    func_sec: &[SectionId],
    fcanon: &[u32],
    x86: bool,
) -> Result<(), ObjectError> {
    let mut data: Vec<u8> = Vec::with_capacity(32 + 40 * funcs.len());
    emit_cie(&mut data, false, x86);
    let has_lsda = |cf: &CompiledFunction| !cf.lsda.is_empty() && matches!(cf.unwind, UnwindInfo::CompactUnwind(_));
    let lsda_cie = data.len();
    let personality_at = if funcs.iter().any(|(_, cf)| has_lsda(cf)) { emit_cie(&mut data, true, x86) } else { None };

    let mut tables = rustc_hash::FxHashMap::default();
    // (offset in .eh_frame, section the 32-bit pc-relative field points to)
    let mut relocs: Vec<(u64, SectionId)> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            // Folded: the representative's FDE covers it.
            continue;
        }
        let UnwindInfo::CompactUnwind(enc) = cf.unwind else { continue };
        let Some(cfi) = (if x86 { x86_64_cfi(enc) } else { aarch64_cfi(enc) }) else {
            return Err(ObjectError(format!("unwind encoding {enc:#x} has no DWARF form")));
        };
        let lsda = has_lsda(cf);
        let start = data.len();
        let cie_at = if lsda { lsda_cie } else { 0 };
        data.extend_from_slice(&0u32.to_le_bytes()); // length, patched below
        data.extend_from_slice(&((start + 4 - cie_at) as u32).to_le_bytes()); // distance back to the CIE
        relocs.push((data.len() as u64, func_sec[k]));
        data.extend_from_slice(&0u32.to_le_bytes()); // pc begin (relocated)
        data.extend_from_slice(&(cf.code.len() as u32).to_le_bytes()); // pc range
        if lsda {
            // whizzler encodes call sites relative to their function. Equal tables
            // have no function-specific relocation and can share one section.
            let et = *tables.entry(cf.lsda.as_slice()).or_insert_with(|| {
                let mut name = b".gcc_except_table.".to_vec();
                name.extend_from_slice(decls.func(*id).name.as_bytes());
                let et = obj.add_section(Vec::new(), name, SectionKind::ReadOnlyData);
                obj.set_section_data(et, cf.lsda.as_slice(), crate::lsda_align(&cf.lsda));
                et
            });
            data.push(4); // augmentation data length
            relocs.push((data.len() as u64, et));
            data.extend_from_slice(&0u32.to_le_bytes()); // LSDA (relocated)
        } else {
            data.push(0); // augmentation data length
        }
        data.extend_from_slice(&cfi);
        pad_to_8_bytes(&mut data, start);
        let len = (data.len() - start - 4) as u32;
        data[start..start + 4].copy_from_slice(&len.to_le_bytes());
    }
    let sec = obj.add_section(Vec::new(), b".eh_frame".to_vec(), SectionKind::ReadOnlyData);
    obj.set_section_data(sec, data, 8);
    let prel32 = RelocationFlags::Elf { r_type: if x86 { elf::R_X86_64_PC32 } else { elf::R_AARCH64_PREL32 } };
    let abs64 = RelocationFlags::Elf { r_type: if x86 { elf::R_X86_64_64 } else { elf::R_AARCH64_ABS64 } };
    // Relocations in address order: GNU ld reads `.eh_frame` and its
    // relocations in one pass (out of order, it gives up on `.eh_frame_hdr`).
    if let Some(at) = personality_at {
        let personality = match decls.personality.or_else(|| decls.func_by_name("rust_eh_personality")) {
            Some(p) => syms.func(obj, p),
            None => obj.add_symbol(Symbol {
                name: b"rust_eh_personality".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: SymbolScope::Unknown,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            }),
        };
        let mut name = b"DW.ref.".to_vec();
        name.extend_from_slice(&obj.symbol(personality).name);
        // One slot per object; the linker binds every reference to one
        // copy (weak, hidden), which also lets it merge the CIEs.
        let slot = obj.add_symbol(Symbol {
            name: name.clone(),
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: SymbolScope::Linkage,
            weak: true,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        let slot_sec = obj.add_subsection(StandardSection::Data, &name);
        obj.add_symbol_data(slot, slot_sec, &[0; 8], 8);
        obj.add_relocation(
            slot_sec,
            Relocation { offset: 0, symbol: personality, addend: 0, flags: abs64 },
        )
        .map_err(|e| ObjectError(e.to_string()))?;
        obj.add_relocation(sec, Relocation { offset: at, symbol: slot, addend: 0, flags: prel32 })
            .map_err(|e| ObjectError(e.to_string()))?;
    }
    for (at, target) in relocs {
        let symbol = obj.section_symbol(target);
        obj.add_relocation(sec, Relocation { offset: at, symbol, addend: 0, flags: prel32 })
            .map_err(|e| ObjectError(e.to_string()))?;
    }
    Ok(())
}
