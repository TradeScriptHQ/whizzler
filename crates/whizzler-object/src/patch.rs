//! In-place Mach-O ARM64 executable binary patcher (M4).
//!
//! When only a small set of `.o` files changed during a dev rebuild (for example,
//! editing a few functions in `whizzle-desktop` or `whizzle-collaboration-server`
//! while all ~595 dependency `.rlib`s are unchanged), running `ld64` from scratch
//! re-reads and re-links hundreds of megabytes of unchanged inputs.
//!
//! This module patches the previously linked Mach-O ARM64 executable directly:
//! - Functions whose new machine code fits inside their existing `__TEXT,__text`
//!   slot are overwritten in-place (zero binary growth, zero `__LINKEDIT` shift).
//! - Functions that grew (or reference updated local read-only constants/strings)
//!   are placed in a 16 KiB page-aligned `__WHIZZLER_P` executable segment
//!   inserted before `__LINKEDIT`, with a 4-byte ARM64 `B` (or 16-byte indirect)
//!   trampoline written at the original function entry point.
//! - On macOS, the ad-hoc `LC_CODE_SIGNATURE` is refreshed via `codesign` so
//!   Apple Silicon AMFI accepts the patched executable immediately.
//!
//! Everything is strictly **fail-closed**: any unsupported relocation, unresolved
//! external symbol, new exported symbol, or changed mutable data layout returns
//! [`PatchOutcome::Fallback`] without modifying the binary so the caller can
//! fall back transparently to the system linker.

use std::path::Path;
use std::process::Command;

use object::macho;
use rustc_hash::FxHashMap;

use crate::ObjectError;

const PAGE_SIZE: u64 = 0x4000; // 16 KiB on Apple Silicon (arm64)
const ARM64_NOP: u32 = 0xD503_201F;
const PATCH_SEGNAME: [u8; 16] = *b"__WHIZZLER_P\0\0\0\0";
const PATCH_SECTNAME: [u8; 16] = *b"__patch\0\0\0\0\0\0\0\0\0";
const PATCH_DATA_SEGNAME: [u8; 16] = *b"__WHIZZLER_D\0\0\0\0";
const PATCH_DATA_SECTNAME: [u8; 16] = *b"__const\0\0\0\0\0\0\0\0\0";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchReport {
    pub functions_unchanged: usize,
    pub functions_patched_in_place: usize,
    pub functions_trampolined: usize,
    pub patch_segment_bytes: u64,
    pub code_signature_updated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchOutcome {
    Patched(PatchReport),
    Fallback(String),
}

// ---------------------------------------------------------------------------
// Little-endian binary helpers
// ---------------------------------------------------------------------------

#[inline]
fn rd_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("out-of-bounds u32 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(bytes))
}

#[inline]
fn rd_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let bytes: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("out-of-bounds u64 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(bytes))
}

#[inline]
fn wr_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn wr_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn wr_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

fn cstr_from_fixed(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

fn cstr_at(buf: &[u8], off: usize) -> &str {
    let Some(slice) = buf.get(off..) else {
        return "";
    };
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    std::str::from_utf8(&slice[..end]).unwrap_or("")
}

// ---------------------------------------------------------------------------
// Mach-O ARM64 executable representation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SegInfo {
    name: String,
    vmaddr: u64,
    fileoff: u64,
    filesize: u64,
}

#[derive(Debug, Clone)]
struct SectInfo {
    segname: String,
    sectname: String,
    addr: u64,
    size: u64,
    offset: u32,
    flags: u32,
    reserved1: u32,
    reserved2: u32,
}

#[derive(Debug, Clone)]
struct TextSlot {
    vmaddr: u64,
    fileoff: usize,
    slot_size: usize,
}

struct ExeInfo {
    ncmds: u32,
    sizeofcmds: u32,
    first_section_fileoff: u64,
    text_vmaddr: u64,
    segments: Vec<SegInfo>,
    linkedit_idx: usize,
    existing_patch_seg_idx: Option<usize>,
    /// Defined non-STAB symbols -> vmaddr.
    sym_addrs: FxHashMap<String, u64>,
    /// Defined symbols in `__TEXT,__text` -> (vmaddr, fileoff, slot_size).
    text_slots: FxHashMap<String, TextSlot>,
    /// Indirectly bound `__TEXT,__stubs` symbols -> stub vmaddr.
    stub_addrs: FxHashMap<String, u64>,
    /// Indirectly bound `__got` (`S_NON_LAZY_SYMBOL_POINTERS`) symbols -> GOT slot vmaddr.
    got_addrs: FxHashMap<String, u64>,
}

fn parse_executable(buf: &[u8]) -> Result<ExeInfo, String> {
    if buf.len() < 32 {
        return Err("binary too small for mach_header_64".into());
    }
    let magic = rd_u32(buf, 0)?;
    if magic != macho::MH_MAGIC_64 {
        return Err(format!("not a 64-bit little-endian Mach-O (magic {magic:#x})"));
    }
    let cputype = rd_u32(buf, 4)?;
    if cputype != macho::CPU_TYPE_ARM64 {
        return Err(format!("not ARM64 Mach-O (cputype {cputype:#x})"));
    }
    let filetype = rd_u32(buf, 12)?;
    if filetype != macho::MH_EXECUTE {
        return Err(format!("not an executable Mach-O (filetype {filetype:#x})"));
    }
    let ncmds = rd_u32(buf, 16)?;
    let sizeofcmds = rd_u32(buf, 20)?;
    if 32 + sizeofcmds as usize > buf.len() {
        return Err("load commands exceed file size".into());
    }

    let mut segments = Vec::new();
    let mut sections: Vec<SectInfo> = Vec::new();
    let mut first_section_fileoff = u64::MAX;
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut strsize = 0usize;
    let mut indirectsymoff = 0usize;
    let mut nindirectsyms = 0usize;

    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = rd_u32(buf, pos)?;
        let cmdsize = rd_u32(buf, pos + 4)? as usize;
        if cmdsize < 8 || pos + cmdsize > 32 + sizeofcmds as usize {
            return Err(format!("invalid load command size {cmdsize} at {pos:#x}"));
        }
        match cmd {
            macho::LC_SEGMENT_64 => {
                if cmdsize < 72 {
                    return Err("truncated LC_SEGMENT_64".into());
                }
                let name = cstr_from_fixed(&buf[pos + 8..pos + 24]).to_string();
                let vmaddr = rd_u64(buf, pos + 24)?;
                let fileoff = rd_u64(buf, pos + 40)?;
                let filesize = rd_u64(buf, pos + 48)?;
                let nsects = rd_u32(buf, pos + 64)?;
                segments.push(SegInfo { name, vmaddr, fileoff, filesize });
                let mut spos = pos + 72;
                for _ in 0..nsects {
                    if spos + 80 > pos + cmdsize {
                        return Err("truncated section_64".into());
                    }
                    let sectname = cstr_from_fixed(&buf[spos..spos + 16]).to_string();
                    let segname = cstr_from_fixed(&buf[spos + 16..spos + 32]).to_string();
                    let addr = rd_u64(buf, spos + 32)?;
                    let size = rd_u64(buf, spos + 40)?;
                    let offset = rd_u32(buf, spos + 48)?;
                    let flags = rd_u32(buf, spos + 64)?;
                    let reserved1 = rd_u32(buf, spos + 68)?;
                    let reserved2 = rd_u32(buf, spos + 72)?;
                    if offset != 0 && (offset as u64) < first_section_fileoff {
                        first_section_fileoff = offset as u64;
                    }
                    sections.push(SectInfo { segname, sectname, addr, size, offset, flags, reserved1, reserved2 });
                    spos += 80;
                }
            }
            macho::LC_SYMTAB => {
                symoff = rd_u32(buf, pos + 8)? as usize;
                nsyms = rd_u32(buf, pos + 12)? as usize;
                stroff = rd_u32(buf, pos + 16)? as usize;
                strsize = rd_u32(buf, pos + 20)? as usize;
            }
            macho::LC_DYSYMTAB => {
                indirectsymoff = rd_u32(buf, pos + 56)? as usize;
                nindirectsyms = rd_u32(buf, pos + 60)? as usize;
            }
            _ => {}
        }
        pos += cmdsize;
    }

    let linkedit_idx = segments
        .iter()
        .position(|s| s.name == "__LINKEDIT")
        .ok_or_else(|| "executable has no __LINKEDIT segment".to_string())?;
    let existing_patch_seg_idx = segments.iter().position(|s| s.name == "__WHIZZLER_P");

    // Locate 1-based section index of `__TEXT,__text`
    let text_sect_idx = sections
        .iter()
        .position(|s| s.segname == "__TEXT" && s.sectname == "__text")
        .ok_or_else(|| "executable has no __TEXT,__text section".to_string())?;
    let text_sect = &sections[text_sect_idx];
    let text_sect_num = (text_sect_idx + 1) as u8;

    // Parse LC_SYMTAB
    let mut sym_addrs = FxHashMap::default();
    let mut sym_names_by_idx: Vec<String> = Vec::with_capacity(nsyms);
    let mut text_syms: Vec<(u64, String)> = Vec::new();

    if nsyms > 0 && symoff + nsyms * 16 <= buf.len() && stroff + strsize <= buf.len() {
        for i in 0..nsyms {
            let off = symoff + i * 16;
            let n_strx = rd_u32(buf, off)? as usize;
            let n_type = buf[off + 4];
            let n_sect = buf[off + 5];
            let n_value = rd_u64(buf, off + 8)?;
            let name = if n_strx < strsize { cstr_at(buf, stroff + n_strx).to_string() } else { String::new() };
            if (n_type & macho::N_STAB) == 0 && (n_type & macho::N_TYPE) == macho::N_SECT && !name.is_empty() {
                sym_addrs.insert(name.clone(), n_value);
                if n_sect == text_sect_num && n_value >= text_sect.addr && n_value < text_sect.addr + text_sect.size {
                    text_syms.push((n_value, name.clone()));
                }
            }
            sym_names_by_idx.push(name);
        }
    }

    // Compute slot sizes in __TEXT,__text by sorting defined symbols by address
    text_syms.sort_by_key(|(addr, _)| *addr);
    let text_end = text_sect.addr + text_sect.size;
    let mut text_slots = FxHashMap::default();
    for i in 0..text_syms.len() {
        let (addr, ref name) = text_syms[i];
        // Find next strictly greater address (handles aliased symbols at the same address)
        let mut next_addr = text_end;
        for &(a, _) in &text_syms[i + 1..] {
            if a > addr {
                next_addr = a;
                break;
            }
        }
        let slot_size = (next_addr - addr) as usize;
        let fileoff = text_sect.offset as usize + (addr - text_sect.addr) as usize;
        text_slots.insert(name.clone(), TextSlot { vmaddr: addr, fileoff, slot_size });
    }

    // Parse indirect symbol table for __TEXT,__stubs and __got (S_NON_LAZY_SYMBOL_POINTERS)
    let mut stub_addrs = FxHashMap::default();
    let mut got_addrs = FxHashMap::default();
    if nindirectsyms > 0 && indirectsymoff + nindirectsyms * 4 <= buf.len() {
        for sect in &sections {
            let stype = sect.flags & macho::SECTION_TYPE;
            if stype == macho::S_SYMBOL_STUBS && sect.reserved2 > 0 {
                let stride = sect.reserved2 as u64;
                let count = (sect.size / stride) as usize;
                let start = sect.reserved1 as usize;
                for i in 0..count {
                    if start + i >= nindirectsyms {
                        break;
                    }
                    let sym_idx = rd_u32(buf, indirectsymoff + (start + i) * 4)? as usize;
                    if let Some(name) = sym_names_by_idx.get(sym_idx)
                        && !name.is_empty()
                    {
                        stub_addrs.insert(name.clone(), sect.addr + (i as u64) * stride);
                    }
                }
            } else if stype == macho::S_NON_LAZY_SYMBOL_POINTERS {
                let count = (sect.size / 8) as usize;
                let start = sect.reserved1 as usize;
                for i in 0..count {
                    if start + i >= nindirectsyms {
                        break;
                    }
                    let sym_idx = rd_u32(buf, indirectsymoff + (start + i) * 4)? as usize;
                    if let Some(name) = sym_names_by_idx.get(sym_idx)
                        && !name.is_empty()
                    {
                        got_addrs.insert(name.clone(), sect.addr + (i as u64) * 8);
                    }
                }
            }
        }
    }

    let text_vmaddr = segments
        .iter()
        .find(|s| s.name == "__TEXT")
        .map(|s| s.vmaddr)
        .ok_or_else(|| "executable has no __TEXT segment".to_string())?;

    Ok(ExeInfo {
        ncmds,
        sizeofcmds,
        first_section_fileoff,
        text_vmaddr,
        segments,
        linkedit_idx,
        existing_patch_seg_idx,
        sym_addrs,
        text_slots,
        stub_addrs,
        got_addrs,
    })
}

// ---------------------------------------------------------------------------
// Relocatable `.o` Mach-O ARM64 parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ObjReloc {
    /// Offset within the function's code slice.
    offset: usize,
    r_type: u8,
    r_length: u8,
    r_pcrel: bool,
    target: ObjRelocTarget,
    addend: i64,
}

#[derive(Debug, Clone)]
enum ObjRelocTarget {
    /// External/named symbol (from the `.o` symbol table).
    Symbol(String),
    /// Local symbol inside a read-only section of the same `.o` file: `(sect_idx_0based, offset_in_sect)`.
    LocalRodata { sect_idx: usize, offset: usize },
    /// Local symbol inside a relocatable const data section (`__DATA,__const`) of the same `.o` file.
    LocalConstData { sect_idx: usize, offset: usize },
    /// Local text symbol inside the same `.o` file.
    LocalText(String),
}

#[derive(Debug, Clone)]
struct ObjFunc {
    name: String,
    code: Vec<u8>,
    relocs: Vec<ObjReloc>,
    /// True if any relocation targets local rodata or local const data in this `.o` file.
    uses_local_rodata: bool,
    /// True if any relocation targets local `__DATA,__const` in this `.o` file.
    uses_local_const_data: bool,
}

#[derive(Debug, Clone)]
struct ObjRodataSect {
    sect_idx: usize,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
struct DataReloc {
    /// 8-byte aligned offset within the `__DATA,__const` section.
    offset: usize,
    target: ObjRelocTarget,
    addend: i64,
}

#[derive(Debug, Clone)]
struct ObjConstDataSect {
    sect_idx: usize,
    bytes: Vec<u8>,
    relocs: Vec<DataReloc>,
}

struct ParsedObject {
    funcs: Vec<ObjFunc>,
    rodata_sects: Vec<ObjRodataSect>,
    const_data_sects: Vec<ObjConstDataSect>,
}

fn is_rodata_section(segname: &str, sectname: &str) -> bool {
    segname == "__TEXT"
        && matches!(
            sectname,
            "__const" | "__cstring" | "__literal4" | "__literal8" | "__literal16"
        )
}

fn is_const_data_section(segname: &str, sectname: &str) -> bool {
    (segname == "__DATA" || segname == "__DATA_CONST") && sectname == "__const"
}

fn is_ignorable_section(segname: &str, sectname: &str) -> bool {
    segname == "__DWARF"
        || sectname == "__compact_unwind"
        || sectname == "__eh_frame"
        || sectname == "__gcc_except_tab"
        || sectname == "__llvm_addrsig"
        || sectname == "__cg_profile"
}

fn parse_object_file(buf: &[u8]) -> Result<ParsedObject, String> {
    if buf.len() < 32 {
        return Err("object file too small".into());
    }
    if rd_u32(buf, 0)? != macho::MH_MAGIC_64 {
        return Err("object file is not 64-bit Mach-O".into());
    }
    if rd_u32(buf, 4)? != macho::CPU_TYPE_ARM64 {
        return Err("object file is not ARM64".into());
    }
    if rd_u32(buf, 12)? != macho::MH_OBJECT {
        return Err("input is not a relocatable Mach-O object".into());
    }

    let ncmds = rd_u32(buf, 16)?;
    let _sizeofcmds = rd_u32(buf, 20)?;
    let mut sections: Vec<(String, String, u64, u64, usize, usize, usize)> = Vec::new();
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut strsize = 0usize;

    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = rd_u32(buf, pos)?;
        let cmdsize = rd_u32(buf, pos + 4)? as usize;
        match cmd {
            macho::LC_SEGMENT_64 => {
                let nsects = rd_u32(buf, pos + 64)?;
                let mut spos = pos + 72;
                for _ in 0..nsects {
                    let sectname = cstr_from_fixed(&buf[spos..spos + 16]).to_string();
                    let segname = cstr_from_fixed(&buf[spos + 16..spos + 32]).to_string();
                    let addr = rd_u64(buf, spos + 32)?;
                    let size = rd_u64(buf, spos + 40)?;
                    let offset = rd_u32(buf, spos + 48)? as usize;
                    let reloff = rd_u32(buf, spos + 56)? as usize;
                    let nreloc = rd_u32(buf, spos + 60)? as usize;
                    sections.push((segname, sectname, addr, size, offset, reloff, nreloc));
                    spos += 80;
                }
            }
            macho::LC_SYMTAB => {
                symoff = rd_u32(buf, pos + 8)? as usize;
                nsyms = rd_u32(buf, pos + 12)? as usize;
                stroff = rd_u32(buf, pos + 16)? as usize;
                strsize = rd_u32(buf, pos + 20)? as usize;
            }
            _ => {}
        }
        pos += cmdsize;
    }

    // Parse symbols
    struct ObjSym {
        name: String,
        n_type: u8,
        n_sect: u8, // 1-based
        n_value: u64,
    }
    let mut syms = Vec::with_capacity(nsyms);
    for i in 0..nsyms {
        let off = symoff + i * 16;
        let n_strx = rd_u32(buf, off)? as usize;
        let n_type = buf[off + 4];
        let n_sect = buf[off + 5];
        let n_value = rd_u64(buf, off + 8)?;
        let name = if n_strx < strsize { cstr_at(buf, stroff + n_strx).to_string() } else { String::new() };
        syms.push(ObjSym { name, n_type, n_sect, n_value });
    }

    // Check sections: allow __TEXT,__text, read-only __TEXT sections, and relocatable __DATA,__const;
    // bail fail-closed on mutable __DATA/__bss or any unknown non-empty section.
    let mut text_sect_idx: Option<usize> = None;
    let mut rodata_sects = Vec::new();
    let mut const_data_indices: Vec<usize> = Vec::new();
    for (idx, (seg, sect, _addr, size, offset, _reloff, nreloc)) in sections.iter().enumerate() {
        if seg == "__TEXT" && sect == "__text" {
            text_sect_idx = Some(idx);
        } else if is_rodata_section(seg, sect) {
            if *nreloc > 0 {
                return Err(format!("read-only section {seg},{sect} has relocations"));
            }
            let bytes = buf
                .get(*offset..*offset + *size as usize)
                .ok_or_else(|| format!("rodata section {seg},{sect} out of bounds"))?
                .to_vec();
            rodata_sects.push(ObjRodataSect { sect_idx: idx, bytes });
        } else if is_const_data_section(seg, sect) {
            if *size > 0 {
                const_data_indices.push(idx);
            }
        } else if is_ignorable_section(seg, sect) {
            // Debug/unwind metadata: ignored for dev patching.
        } else if *size > 0 {
            return Err(format!("unsupported non-empty section {seg},{sect} ({size} bytes)"));
        }
    }

    let Some(text_idx) = text_sect_idx else {
        return Ok(ParsedObject { funcs: Vec::new(), rodata_sects, const_data_sects: Vec::new() });
    };
    let (_, _, text_addr, text_size, text_off, text_reloff, text_nreloc) = sections[text_idx];
    let text_bytes = buf
        .get(text_off..text_off + text_size as usize)
        .ok_or_else(|| "__TEXT,__text out of bounds".to_string())?;
    let text_sect_num = (text_idx + 1) as u8;

    // Collect functions defined in __TEXT,__text (skipping Mach-O assembler-local `ltmp*` / `L*` labels)
    let mut text_defs: Vec<(usize, String)> = Vec::new();
    for s in &syms {
        if (s.n_type & macho::N_STAB) == 0 && (s.n_type & macho::N_TYPE) == macho::N_SECT && s.n_sect == text_sect_num {
            if s.n_value >= text_addr
                && s.n_value <= text_addr + text_size
                && !s.name.is_empty()
                && !s.name.starts_with("ltmp")
                && !s.name.starts_with('L')
            {
                text_defs.push(((s.n_value - text_addr) as usize, s.name.clone()));
            }
        }
    }
    text_defs.sort_by_key(|(off, _)| *off);

    // Parse relocatable __DATA,__const sections and their 64-bit ARM64_RELOC_UNSIGNED relocations
    let mut const_data_sects = Vec::with_capacity(const_data_indices.len());
    for cidx in const_data_indices {
        let (ref cseg, ref csect, _caddr, csize, coff, creloff, cnreloc) = sections[cidx];
        let cbytes = buf
            .get(coff..coff + csize as usize)
            .ok_or_else(|| format!("const data section {cseg},{csect} out of bounds"))?
            .to_vec();
        let mut drelocs = Vec::with_capacity(cnreloc);
        for i in 0..cnreloc {
            let roff = creloff + i * 8;
            let r_address = rd_u32(buf, roff)? as usize;
            let r_info = rd_u32(buf, roff + 4)?;
            let r_symbolnum = (r_info & 0x00FF_FFFF) as usize;
            let r_pcrel = ((r_info >> 24) & 1) != 0;
            let r_length = ((r_info >> 25) & 3) as u8;
            let r_extern = ((r_info >> 27) & 1) != 0;
            let r_type = ((r_info >> 28) & 0xF) as u8;

            if r_type != macho::ARM64_RELOC_UNSIGNED || r_length != 3 || r_pcrel {
                return Err(format!(
                    "unsupported relocation in {cseg},{csect}: type={r_type} len={r_length} pcrel={r_pcrel}"
                ));
            }
            if (r_address & 7) != 0 || r_address + 8 > cbytes.len() {
                return Err(format!(
                    "unaligned or out-of-bounds 64-bit relocation at {r_address:#x} in {cseg},{csect}"
                ));
            }
            let inline_val = rd_u64(&cbytes, r_address)?;
            let (target, addend) = if r_extern {
                let sym = syms
                    .get(r_symbolnum)
                    .ok_or_else(|| format!("data reloc symbol index {r_symbolnum} out of bounds"))?;
                let tgt = if (sym.n_type & macho::N_TYPE) == macho::N_SECT && sym.n_sect > 0 {
                    let sidx = (sym.n_sect - 1) as usize;
                    let (ref seg, ref sect, saddr, _, _, _, _) = sections[sidx];
                    if is_rodata_section(seg, sect) {
                        ObjRelocTarget::LocalRodata {
                            sect_idx: sidx,
                            offset: (sym.n_value - saddr) as usize,
                        }
                    } else if is_const_data_section(seg, sect) {
                        ObjRelocTarget::LocalConstData {
                            sect_idx: sidx,
                            offset: (sym.n_value - saddr) as usize,
                        }
                    } else if sidx == text_idx {
                        ObjRelocTarget::LocalText(sym.name.clone())
                    } else {
                        ObjRelocTarget::Symbol(sym.name.clone())
                    }
                } else {
                    ObjRelocTarget::Symbol(sym.name.clone())
                };
                (tgt, inline_val as i64)
            } else {
                if r_symbolnum == 0 || r_symbolnum > sections.len() {
                    return Err(format!("non-extern data reloc section {r_symbolnum} out of bounds"));
                }
                let sidx = r_symbolnum - 1;
                let (ref seg, ref sect, saddr, _, _, _, _) = sections[sidx];
                if inline_val < saddr {
                    return Err(format!(
                        "non-extern data reloc value {inline_val:#x} below section {seg},{sect} addr {saddr:#x}"
                    ));
                }
                let off_in_sect = (inline_val - saddr) as usize;
                let tgt = if is_rodata_section(seg, sect) {
                    ObjRelocTarget::LocalRodata { sect_idx: sidx, offset: off_in_sect }
                } else if is_const_data_section(seg, sect) {
                    ObjRelocTarget::LocalConstData { sect_idx: sidx, offset: off_in_sect }
                } else if sidx == text_idx {
                    let fname = text_defs
                        .iter()
                        .find(|(off, _)| *off == off_in_sect)
                        .map(|(_, name)| name.clone())
                        .ok_or_else(|| format!("non-extern data reloc into __text+{off_in_sect:#x} has no symbol"))?;
                    ObjRelocTarget::LocalText(fname)
                } else {
                    return Err(format!("unsupported non-extern data reloc targeting {seg},{sect}"));
                };
                (tgt, 0i64)
            };
            drelocs.push(DataReloc { offset: r_address, target, addend });
        }
        drelocs.sort_by_key(|r| r.offset);
        const_data_sects.push(ObjConstDataSect { sect_idx: cidx, bytes: cbytes, relocs: drelocs });
    }

    // Parse raw Mach-O relocations on __TEXT,__text (handling ARM64_RELOC_ADDEND pairs)
    // Note: Mach-O stores relocations in reverse order of address, and ARM64_RELOC_ADDEND
    // immediately precedes the relocation it modifies in the relocation table.
    struct RawReloc {
        r_addr: usize,
        r_type: u8,
        r_length: u8,
        r_pcrel: bool,
        target: ObjRelocTarget,
        addend: i64,
    }
    let mut raw_relocs: Vec<RawReloc> = Vec::new();
    let mut pending_addend: i64 = 0;

    for i in 0..text_nreloc {
        let roff = text_reloff + i * 8;
        let r_address = rd_u32(buf, roff)? as usize;
        let r_info = rd_u32(buf, roff + 4)?;
        let r_symbolnum = (r_info & 0x00FF_FFFF) as usize;
        let r_pcrel = ((r_info >> 24) & 1) != 0;
        let r_length = ((r_info >> 25) & 3) as u8;
        let r_extern = ((r_info >> 27) & 1) != 0;
        let r_type = ((r_info >> 28) & 0xF) as u8;

        if r_type == macho::ARM64_RELOC_ADDEND {
            // 24-bit signed addend in r_symbolnum
            let raw = (r_symbolnum as i32) << 8 >> 8;
            pending_addend = raw as i64;
            continue;
        }

        let addend = pending_addend;
        pending_addend = 0;

        let target = if r_extern {
            let sym = syms.get(r_symbolnum).ok_or_else(|| format!("reloc symbol index {r_symbolnum} out of bounds"))?;
            if (sym.n_type & macho::N_TYPE) == macho::N_SECT && sym.n_sect > 0 {
                let sidx = (sym.n_sect - 1) as usize;
                let (ref seg, ref sect, saddr, _, _, _, _) = sections[sidx];
                if is_rodata_section(seg, sect) {
                    ObjRelocTarget::LocalRodata {
                        sect_idx: sidx,
                        offset: (sym.n_value - saddr) as usize,
                    }
                } else if is_const_data_section(seg, sect) {
                    ObjRelocTarget::LocalConstData {
                        sect_idx: sidx,
                        offset: (sym.n_value - saddr) as usize,
                    }
                } else if sidx == text_idx {
                    ObjRelocTarget::LocalText(sym.name.clone())
                } else {
                    ObjRelocTarget::Symbol(sym.name.clone())
                }
            } else {
                ObjRelocTarget::Symbol(sym.name.clone())
            }
        } else {
            // Non-extern (section-relative) relocation: r_symbolnum is 1-based section index
            if r_symbolnum == 0 || r_symbolnum > sections.len() {
                return Err(format!("non-extern reloc section {r_symbolnum} out of bounds"));
            }
            let sidx = r_symbolnum - 1;
            let (ref seg, ref sect, _, _, _, _, _) = sections[sidx];
            if is_rodata_section(seg, sect) {
                ObjRelocTarget::LocalRodata { sect_idx: sidx, offset: 0 }
            } else if is_const_data_section(seg, sect) {
                ObjRelocTarget::LocalConstData { sect_idx: sidx, offset: 0 }
            } else {
                return Err(format!("unsupported non-extern reloc targeting {seg},{sect}"));
            }
        };

        raw_relocs.push(RawReloc { r_addr: r_address, r_type, r_length, r_pcrel, target, addend });
    }

    // Slice functions and attach their relocations
    let mut funcs = Vec::with_capacity(text_defs.len());
    for i in 0..text_defs.len() {
        let (start, ref name) = text_defs[i];
        let mut end = text_bytes.len();
        for &(next_off, _) in &text_defs[i + 1..] {
            if next_off > start {
                end = next_off;
                break;
            }
        }
        let code = text_bytes[start..end].to_vec();
        let mut relocs = Vec::new();
        let mut uses_local_rodata = false;
        let mut uses_local_const_data = false;
        for rr in &raw_relocs {
            if rr.r_addr >= start && rr.r_addr < end {
                if matches!(rr.target, ObjRelocTarget::LocalRodata { .. }) {
                    uses_local_rodata = true;
                }
                if matches!(rr.target, ObjRelocTarget::LocalConstData { .. }) {
                    uses_local_const_data = true;
                }
                relocs.push(ObjReloc {
                    offset: rr.r_addr - start,
                    r_type: rr.r_type,
                    r_length: rr.r_length,
                    r_pcrel: rr.r_pcrel,
                    target: rr.target.clone(),
                    addend: rr.addend,
                });
            }
        }
        funcs.push(ObjFunc { name: name.clone(), code, relocs, uses_local_rodata, uses_local_const_data });
    }

    Ok(ParsedObject { funcs, rodata_sects, const_data_sects })
}

// ---------------------------------------------------------------------------
// ARM64 relocation application
// ---------------------------------------------------------------------------

fn resolve_target_addr(
    target: &ObjRelocTarget,
    r_type: u8,
    addend: i64,
    exe: &ExeInfo,
    rodata_base_addrs: &FxHashMap<usize, u64>,
    const_data_base_addrs: &FxHashMap<usize, u64>,
    new_func_addrs: &FxHashMap<String, u64>,
) -> Result<u64, String> {
    let base = match target {
        ObjRelocTarget::LocalRodata { sect_idx, offset } => {
            let sect_base = rodata_base_addrs
                .get(sect_idx)
                .ok_or_else(|| format!("missing placed rodata section {sect_idx}"))?;
            sect_base + (*offset as u64)
        }
        ObjRelocTarget::LocalConstData { sect_idx, offset } => {
            let sect_base = const_data_base_addrs
                .get(sect_idx)
                .ok_or_else(|| format!("missing placed const data section {sect_idx}"))?;
            sect_base + (*offset as u64)
        }
        ObjRelocTarget::LocalText(name) => new_func_addrs
            .get(name)
            .or_else(|| exe.sym_addrs.get(name))
            .copied()
            .ok_or_else(|| format!("unresolved local text symbol `{name}`"))?,
        ObjRelocTarget::Symbol(name) => match r_type {
            macho::ARM64_RELOC_GOT_LOAD_PAGE21 | macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12 => exe
                .got_addrs
                .get(name)
                .or_else(|| new_func_addrs.get(name))
                .or_else(|| exe.sym_addrs.get(name))
                .copied()
                .ok_or_else(|| format!("unresolved GOT symbol `{name}`"))?,
            macho::ARM64_RELOC_BRANCH26 | macho::ARM64_RELOC_UNSIGNED => new_func_addrs
                .get(name)
                .or_else(|| exe.sym_addrs.get(name))
                .or_else(|| exe.stub_addrs.get(name))
                .copied()
                .ok_or_else(|| format!("unresolved symbol `{name}`"))?,
            _ => new_func_addrs
                .get(name)
                .or_else(|| exe.sym_addrs.get(name))
                .copied()
                .ok_or_else(|| format!("unresolved symbol `{name}`"))?,
        },
    };
    let signed = (base as i128) + (addend as i128);
    if signed < 0 {
        return Err(format!("negative relocated address {signed}"));
    }
    Ok(signed as u64)
}

struct BranchIslandPool<'a> {
    binary: &'a mut [u8],
    seg_fileoff: usize,
    seg_vmaddr: u64,
    cursor: usize,
    end: usize,
    islands: FxHashMap<u64, u64>,
}

impl<'a> BranchIslandPool<'a> {
    fn get_or_alloc(&mut self, target: u64) -> Result<u64, String> {
        if let Some(&addr) = self.islands.get(&target) {
            return Ok(addr);
        }
        if self.cursor + 16 > self.end {
            return Err("branch island pool exhausted".into());
        }
        let rel = self.cursor;
        self.cursor += 16;
        let off = self.seg_fileoff + rel;
        // `LDR X16, .+8; BR X16; .quad target`
        wr_u32(self.binary, off, 0x5800_0050);
        wr_u32(self.binary, off + 4, 0xD61F_0200);
        wr_u64(self.binary, off + 8, target);
        let vmaddr = self.seg_vmaddr + rel as u64;
        self.islands.insert(target, vmaddr);
        Ok(vmaddr)
    }
}

fn apply_arm64_relocs(
    code: &mut [u8],
    func_vmaddr: u64,
    relocs: &[ObjReloc],
    exe: &ExeInfo,
    rodata_base_addrs: &FxHashMap<usize, u64>,
    const_data_base_addrs: &FxHashMap<usize, u64>,
    new_func_addrs: &FxHashMap<String, u64>,
    mut branch_islands: Option<&mut BranchIslandPool<'_>>,
) -> Result<(), String> {
    for r in relocs {
        if r.offset + 4 > code.len() {
            return Err(format!("relocation at {:#x} outside code ({})", r.offset, code.len()));
        }
        let target = resolve_target_addr(
            &r.target,
            r.r_type,
            r.addend,
            exe,
            rodata_base_addrs,
            const_data_base_addrs,
            new_func_addrs,
        )?;
        let pc = func_vmaddr + r.offset as u64;
        let insn = rd_u32(code, r.offset)?;

        let patched = match r.r_type {
            macho::ARM64_RELOC_BRANCH26 => {
                let mut eff_target = target;
                let mut delta = (eff_target as i128) - (pc as i128);
                if (delta & 3) != 0 {
                    return Err(format!("unaligned BRANCH26 delta {delta}"));
                }
                let mut imm26 = delta >> 2;
                if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                    if let Some(pool) = branch_islands.as_deref_mut() {
                        eff_target = pool.get_or_alloc(target)?;
                        delta = (eff_target as i128) - (pc as i128);
                        imm26 = delta >> 2;
                    }
                    if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                        return Err(format!("BRANCH26 target out of ±128 MiB range ({delta})"));
                    }
                }
                (insn & 0xFC00_0000) | ((imm26 as u32) & 0x03FF_FFFF)
            }
            macho::ARM64_RELOC_PAGE21 | macho::ARM64_RELOC_GOT_LOAD_PAGE21 => {
                let target_page = (target & !0xFFF) as i128;
                let pc_page = (pc & !0xFFF) as i128;
                let page_delta = (target_page - pc_page) >> 12;
                if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
                    return Err(format!("PAGE21 target out of ±4 GiB range ({page_delta})"));
                }
                let imm = (page_delta as u32) & 0x001F_FFFF;
                let immlo = (imm & 3) << 29;
                let immhi = ((imm >> 2) & 0x7_FFFF) << 5;
                (insn & 0x9F00_001F) | immlo | immhi
            }
            macho::ARM64_RELOC_PAGEOFF12 | macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12 => {
                let page_off = (target & 0xFFF) as u32;
                // Standard ld64 GOT relaxation: when a GOT_LOAD target is defined directly inside
                // the executable (not in __got), relax `LDR Xd, [Xn, #off]` to `ADD Xd, Xn, #off`.
                let relaxed_got = r.r_type == macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12
                    && matches!(&r.target, ObjRelocTarget::Symbol(name) if !exe.got_addrs.contains_key(name));
                if relaxed_got {
                    if (insn & 0xFFC0_0000) != 0xF940_0000 {
                        return Err(format!(
                            "cannot relax non-LDR64 GOT_LOAD_PAGEOFF12 instruction {insn:#010x}"
                        ));
                    }
                    0x9100_0000 | (page_off << 10) | (insn & 0x0000_03FF)
                } else {
                    let shift: u32 = if (insn & 0x1F80_0000) == 0x1100_0000 {
                        // ADD/SUB immediate
                        0
                    } else if (insn & 0x3B00_0000) == 0x3900_0000 {
                        // LDR/STR unsigned offset
                        let size = (insn >> 30) & 3;
                        let is_fp = (insn & 0x0400_0000) != 0;
                        let opc_hi = (insn & 0x0080_0000) != 0;
                        if is_fp && size == 0 && opc_hi {
                            4 // 128-bit Q-register
                        } else {
                            size
                        }
                    } else {
                        return Err(format!("unsupported PAGEOFF12 instruction encoding {insn:#010x}"));
                    };
                    if (page_off & ((1 << shift) - 1)) != 0 {
                        return Err(format!("unaligned PAGEOFF12 offset {page_off:#x} for shift {shift}"));
                    }
                    let imm12 = (page_off >> shift) & 0xFFF;
                    (insn & 0xFFC0_03FF) | (imm12 << 10)
                }
            }
            other => {
                return Err(format!("unsupported ARM64 relocation type {other} (len={}, pcrel={})", r.r_length, r.r_pcrel));
            }
        };
        wr_u32(code, r.offset, patched);
    }
    Ok(())
}

/// Encode an ARM64 trampoline at `from_addr` jumping to `to_addr`.
fn encode_trampoline(from_addr: u64, to_addr: u64, slot_size: usize) -> Result<Vec<u8>, String> {
    let delta = (to_addr as i128) - (from_addr as i128);
    if (delta & 3) == 0 && (-(1 << 27)..(1 << 27)).contains(&delta) && slot_size >= 4 {
        let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
        let b_insn = 0x1400_0000 | imm26; // `B <imm26>`
        return Ok(b_insn.to_le_bytes().to_vec());
    }
    if slot_size >= 16 {
        // `LDR X16, #8; BR X16; .quad to_addr`
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&0x5800_0050u32.to_le_bytes()); // LDR X16, .+8
        out.extend_from_slice(&0xD61F_0200u32.to_le_bytes()); // BR X16
        out.extend_from_slice(&to_addr.to_le_bytes());
        return Ok(out);
    }
    Err(format!("function slot too small ({slot_size} bytes) for trampoline from {from_addr:#x} to {to_addr:#x}"))
}

// ---------------------------------------------------------------------------
// Mach-O __WHIZZLER_P segment insertion (shifts __LINKEDIT cleanly)
// ---------------------------------------------------------------------------

struct PatchSegments {
    code_vmaddr: u64,
    code_fileoff: usize,
    code_seg_size: u64,
    data_seg: Option<(usize, u64, usize, u64)>, // (seg_idx, vmaddr, fileoff, seg_size)
}

fn encode_segment_cmd(
    segname: &[u8; 16],
    sectname: &[u8; 16],
    vmaddr: u64,
    fileoff: usize,
    seg_size: u64,
    prot: u32,
    sect_flags: u32,
) -> Vec<u8> {
    let mut cmd_bytes = vec![0u8; 72 + 80];
    wr_u32(&mut cmd_bytes, 0, macho::LC_SEGMENT_64);
    wr_u32(&mut cmd_bytes, 4, (72 + 80) as u32);
    cmd_bytes[8..24].copy_from_slice(segname);
    wr_u64(&mut cmd_bytes, 24, vmaddr);
    wr_u64(&mut cmd_bytes, 32, seg_size);
    wr_u64(&mut cmd_bytes, 40, fileoff as u64);
    wr_u64(&mut cmd_bytes, 48, seg_size);
    wr_u32(&mut cmd_bytes, 56, prot); // maxprot
    wr_u32(&mut cmd_bytes, 60, prot); // initprot
    wr_u32(&mut cmd_bytes, 64, 1); // nsects
    wr_u32(&mut cmd_bytes, 68, 0); // flags

    // section_64 at offset 72
    cmd_bytes[72..88].copy_from_slice(sectname);
    cmd_bytes[88..104].copy_from_slice(segname);
    wr_u64(&mut cmd_bytes, 104, vmaddr);
    wr_u64(&mut cmd_bytes, 112, seg_size);
    wr_u32(&mut cmd_bytes, 120, fileoff as u32);
    wr_u32(&mut cmd_bytes, 124, 4); // align = 2^4 = 16 bytes
    wr_u32(&mut cmd_bytes, 128, 0); // reloff
    wr_u32(&mut cmd_bytes, 132, 0); // nreloc
    wr_u32(&mut cmd_bytes, 136, sect_flags);
    cmd_bytes
}

/// Shift all `__LINKEDIT`-pointing load command file offsets by `delta` bytes,
/// insert (or expand) `__WHIZZLER_P` (`R-X`) and optionally `__WHIZZLER_D` (`RW-`)
/// right before `__LINKEDIT`.
fn ensure_patch_segments(
    buf: &mut Vec<u8>,
    exe: &ExeInfo,
    needed_code_bytes: usize,
    needed_data_bytes: usize,
) -> Result<PatchSegments, String> {
    let code_seg_size = align_up(needed_code_bytes as u64, PAGE_SIZE).max(PAGE_SIZE);
    let data_seg_size = if needed_data_bytes > 0 {
        align_up(needed_data_bytes as u64, PAGE_SIZE).max(PAGE_SIZE)
    } else {
        0
    };
    let linkedit = &exe.segments[exe.linkedit_idx];

    if let Some(pidx) = exe.existing_patch_seg_idx {
        if needed_data_bytes > 0 {
            return Err("cannot add __WHIZZLER_D to an already-patched binary; falling back to full link".into());
        }
        let pseg = &exe.segments[pidx];
        if (needed_code_bytes as u64) <= pseg.filesize {
            // Reuse existing __WHIZZLER_P segment with zero shifting!
            let foff = pseg.fileoff as usize;
            buf[foff..foff + pseg.filesize as usize].fill(0);
            return Ok(PatchSegments {
                code_vmaddr: pseg.vmaddr,
                code_fileoff: foff,
                code_seg_size: pseg.filesize,
                data_seg: None,
            });
        }
        return Err("existing __WHIZZLER_P segment is too small; falling back to full link".into());
    }

    let added_segs: u32 = if data_seg_size > 0 { 2 } else { 1 };
    let new_cmd_size = (72 + 80) * added_segs as usize;
    let header_end = 32 + exe.sizeofcmds as usize;
    if header_end + new_cmd_size > exe.first_section_fileoff as usize {
        return Err(format!(
            "not enough Mach-O header padding ({} bytes free, need {new_cmd_size})",
            exe.first_section_fileoff as usize - header_end
        ));
    }

    let code_vmaddr = linkedit.vmaddr;
    let code_fileoff = linkedit.fileoff as usize;
    let delta = code_seg_size + data_seg_size;

    // 1. Shift every load command that references file offsets >= linkedit.fileoff,
    //    and remember `__LINKEDIT`'s load-command position so new segments are inserted before it
    //    (keeping LC_SEGMENT_64 commands strictly ordered by vmaddr and fileoff for dyld).
    let mut linkedit_cmd_pos: Option<usize> = None;
    let mut pos = 32usize;
    for _ in 0..exe.ncmds {
        let cmd = rd_u32(buf, pos)?;
        let cmdsize = rd_u32(buf, pos + 4)? as usize;
        match cmd {
            macho::LC_SEGMENT_64 => {
                let name = cstr_from_fixed(&buf[pos + 8..pos + 24]);
                if name == "__LINKEDIT" {
                    linkedit_cmd_pos = Some(pos);
                    let vm = rd_u64(buf, pos + 24)?;
                    let fo = rd_u64(buf, pos + 40)?;
                    wr_u64(buf, pos + 24, vm + delta);
                    wr_u64(buf, pos + 40, fo + delta);
                }
            }
            macho::LC_SYMTAB => {
                for field_off in [8usize, 16usize] {
                    let v = rd_u32(buf, pos + field_off)?;
                    if v != 0 && (v as u64) >= linkedit.fileoff {
                        wr_u32(buf, pos + field_off, v + delta as u32);
                    }
                }
            }
            macho::LC_DYSYMTAB => {
                for field_off in [32usize, 40, 48, 56, 64, 72] {
                    let v = rd_u32(buf, pos + field_off)?;
                    if v != 0 && (v as u64) >= linkedit.fileoff {
                        wr_u32(buf, pos + field_off, v + delta as u32);
                    }
                }
            }
            macho::LC_DYLD_INFO | macho::LC_DYLD_INFO_ONLY => {
                for field_off in [8usize, 16, 24, 32, 40] {
                    let v = rd_u32(buf, pos + field_off)?;
                    if v != 0 && (v as u64) >= linkedit.fileoff {
                        wr_u32(buf, pos + field_off, v + delta as u32);
                    }
                }
            }
            macho::LC_CODE_SIGNATURE
            | macho::LC_SEGMENT_SPLIT_INFO
            | macho::LC_FUNCTION_STARTS
            | macho::LC_DATA_IN_CODE
            | macho::LC_DYLIB_CODE_SIGN_DRS
            | macho::LC_LINKER_OPTIMIZATION_HINT
            | macho::LC_DYLD_EXPORTS_TRIE
            | macho::LC_DYLD_CHAINED_FIXUPS => {
                let dataoff = rd_u32(buf, pos + 8)?;
                if dataoff != 0 && (dataoff as u64) >= linkedit.fileoff {
                    wr_u32(buf, pos + 8, dataoff + delta as u32);
                }
            }
            _ => {}
        }
        pos += cmdsize;
    }

    // 2. Insert LC_SEGMENT_64 commands (__WHIZZLER_P and optionally __WHIZZLER_D)
    //    immediately before `__LINKEDIT` in the load command table.
    let insert_cmd_pos = linkedit_cmd_pos.ok_or_else(|| "missing __LINKEDIT load command".to_string())?;
    buf.copy_within(insert_cmd_pos..header_end, insert_cmd_pos + new_cmd_size);

    let p_cmd = encode_segment_cmd(
        &PATCH_SEGNAME,
        &PATCH_SECTNAME,
        code_vmaddr,
        code_fileoff,
        code_seg_size,
        macho::VM_PROT_READ | macho::VM_PROT_EXECUTE,
        macho::S_REGULAR | macho::S_ATTR_SOME_INSTRUCTIONS,
    );
    buf[insert_cmd_pos..insert_cmd_pos + 152].copy_from_slice(&p_cmd);

    let data_seg = if data_seg_size > 0 {
        let data_vmaddr = code_vmaddr + code_seg_size;
        let data_fileoff = code_fileoff + code_seg_size as usize;
        let d_cmd = encode_segment_cmd(
            &PATCH_DATA_SEGNAME,
            &PATCH_DATA_SECTNAME,
            data_vmaddr,
            data_fileoff,
            data_seg_size,
            macho::VM_PROT_READ | macho::VM_PROT_WRITE,
            macho::S_REGULAR,
        );
        buf[insert_cmd_pos + 152..insert_cmd_pos + 304].copy_from_slice(&d_cmd);
        Some((exe.linkedit_idx + 1, data_vmaddr, data_fileoff, data_seg_size))
    } else {
        None
    };

    // 3. Update mach_header_64 ncmds and sizeofcmds
    wr_u32(buf, 16, exe.ncmds + added_segs);
    wr_u32(buf, 20, exe.sizeofcmds + new_cmd_size as u32);

    // 4. Insert `delta` zero bytes at `code_fileoff` (shifting __LINKEDIT down)
    let tail = buf.split_off(code_fileoff);
    buf.resize(code_fileoff + delta as usize, 0);
    buf.extend_from_slice(&tail);

    Ok(PatchSegments { code_vmaddr, code_fileoff, code_seg_size, data_seg })
}

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Insert `blob` into `__LINKEDIT` immediately before `LC_CODE_SIGNATURE` (or at EOF),
/// updating `LC_CODE_SIGNATURE.dataoff` and `__LINKEDIT.filesize/vmsize`, and return
/// the file offset where `blob` was placed.
fn insert_linkedit_blob(buf: &mut Vec<u8>, blob: &[u8]) -> Result<u32, String> {
    let ncmds = rd_u32(buf, 16)?;
    let mut linkedit_cmd_pos: Option<usize> = None;
    let mut codesig_cmd_pos: Option<usize> = None;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = rd_u32(buf, pos)?;
        let cmdsize = rd_u32(buf, pos + 4)? as usize;
        if cmd == macho::LC_SEGMENT_64 && cstr_from_fixed(&buf[pos + 8..pos + 24]) == "__LINKEDIT" {
            linkedit_cmd_pos = Some(pos);
        } else if cmd == macho::LC_CODE_SIGNATURE {
            codesig_cmd_pos = Some(pos);
        }
        pos += cmdsize;
    }
    let le_pos = linkedit_cmd_pos.ok_or_else(|| "missing __LINKEDIT during rebase insert".to_string())?;
    let le_foff = rd_u64(buf, le_pos + 40)?;
    let le_fsize = rd_u64(buf, le_pos + 48)?;

    // Pad blob to 16 bytes so LC_CODE_SIGNATURE stays 16-byte aligned.
    let padded_len = align_up(blob.len() as u64, 16) as usize;
    let insert_off = if let Some(cs_pos) = codesig_cmd_pos {
        let cs_off = rd_u32(buf, cs_pos + 8)? as usize;
        if cs_off == 0 || (cs_off as u64) < le_foff || cs_off > buf.len() {
            return Err("invalid LC_CODE_SIGNATURE offset".into());
        }
        wr_u32(buf, cs_pos + 8, (cs_off + padded_len) as u32);
        cs_off
    } else {
        buf.len()
    };

    let tail = buf.split_off(insert_off);
    buf.extend_from_slice(blob);
    buf.resize(insert_off + padded_len, 0);
    buf.extend_from_slice(&tail);

    let new_fsize = le_fsize + padded_len as u64;
    wr_u64(buf, le_pos + 48, new_fsize);
    wr_u64(buf, le_pos + 32, align_up(new_fsize, PAGE_SIZE));
    Ok(insert_off as u32)
}

/// Write relocated 64-bit pointers into `__WHIZZLER_D` and register them with dyld
/// (supporting both `LC_DYLD_INFO_ONLY`/`LC_DYLD_INFO` and `LC_DYLD_CHAINED_FIXUPS`).
fn apply_const_data_rebases(
    buf: &mut Vec<u8>,
    old_seg_count: usize,
    d_seg_idx: usize,
    d_vmaddr: u64,
    d_fileoff: usize,
    d_seg_size: u64,
    text_vmaddr: u64,
    rebases: &[(usize, u64)], // sorted (offset_in_whizzler_d, target_vmaddr)
) -> Result<(), String> {
    if rebases.is_empty() {
        return Ok(());
    }
    let ncmds = rd_u32(buf, 16)?;
    let mut dyld_info_pos: Option<usize> = None;
    let mut chained_fixups_pos: Option<usize> = None;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = rd_u32(buf, pos)?;
        let cmdsize = rd_u32(buf, pos + 4)? as usize;
        match cmd {
            macho::LC_DYLD_INFO | macho::LC_DYLD_INFO_ONLY => dyld_info_pos = Some(pos),
            macho::LC_DYLD_CHAINED_FIXUPS => chained_fixups_pos = Some(pos),
            _ => {}
        }
        pos += cmdsize;
    }

    if let Some(di_pos) = dyld_info_pos {
        if d_seg_idx >= 16 {
            return Err(format!("__WHIZZLER_D segment index {d_seg_idx} exceeds LC_DYLD_INFO limit (15)"));
        }
        // Write raw unslid 64-bit target vmaddrs directly into __WHIZZLER_D
        for &(off, target_vmaddr) in rebases {
            wr_u64(buf, d_fileoff + off, target_vmaddr);
        }

        // Read existing rebase opcode stream (already shifted), strip trailing REBASE_OPCODE_DONE (0x00)
        let old_off = rd_u32(buf, di_pos + 8)? as usize;
        let old_size = rd_u32(buf, di_pos + 12)? as usize;
        let mut stream = if old_off != 0 && old_size != 0 {
            let mut s = buf
                .get(old_off..old_off + old_size)
                .ok_or_else(|| "LC_DYLD_INFO rebase stream out of bounds".to_string())?
                .to_vec();
            while s.last() == Some(&0) {
                s.pop();
            }
            s
        } else {
            Vec::new()
        };

        // Append REBASE_OPCODE_SET_TYPE_IMM(POINTER=1) + segment + sorted offsets
        stream.push(0x11); // REBASE_OPCODE_SET_TYPE_IMM | REBASE_TYPE_POINTER (1)
        stream.push(0x20 | (d_seg_idx as u8)); // REBASE_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB
        push_uleb128(&mut stream, rebases[0].0 as u64);
        let mut prev_end = rebases[0].0;
        let mut i = 0usize;
        while i < rebases.len() {
            let off = rebases[i].0;
            if i > 0 {
                if off < prev_end {
                    return Err("unsorted or overlapping const-data rebases".into());
                }
                let gap = off - prev_end;
                if gap > 0 {
                    stream.push(0x30); // REBASE_OPCODE_ADD_ADDR_ULEB
                    push_uleb128(&mut stream, gap as u64);
                }
            }
            // Coalesce contiguous 8-byte pointers
            let mut run = 1usize;
            while i + run < rebases.len() && rebases[i + run].0 == off + run * 8 {
                run += 1;
            }
            if run <= 15 {
                stream.push(0x50 | (run as u8)); // REBASE_OPCODE_DO_REBASE_IMM_TIMES
            } else {
                stream.push(0x60); // REBASE_OPCODE_DO_REBASE_ULEB_TIMES
                push_uleb128(&mut stream, run as u64);
            }
            prev_end = off + run * 8;
            i += run;
        }
        stream.push(0x00); // REBASE_OPCODE_DONE

        let new_size = stream.len() as u32;
        let new_off = insert_linkedit_blob(buf, &stream)?;
        wr_u32(buf, di_pos + 8, new_off);
        wr_u32(buf, di_pos + 12, new_size);
        return Ok(());
    }

    if let Some(cf_pos) = chained_fixups_pos {
        const DYLD_CHAINED_PTR_64_OFFSET: u16 = 6;
        const DYLD_CHAINED_PTR_START_NONE: u16 = 0xFFFF;
        let page_count = (d_seg_size / PAGE_SIZE) as usize;
        if page_count > u16::MAX as usize {
            return Err("__WHIZZLER_D exceeds chained fixups page_count limit".into());
        }

        // Group rebases by 16 KiB page and encode DYLD_CHAINED_PTR_64_OFFSET chains into __WHIZZLER_D
        let mut page_starts = vec![DYLD_CHAINED_PTR_START_NONE; page_count];
        let mut i = 0usize;
        while i < rebases.len() {
            let page = rebases[i].0 / (PAGE_SIZE as usize);
            if page >= page_count {
                return Err("rebase offset exceeds __WHIZZLER_D segment size".into());
            }
            page_starts[page] = (rebases[i].0 % (PAGE_SIZE as usize)) as u16;
            let mut j = i;
            while j < rebases.len() && (rebases[j].0 / (PAGE_SIZE as usize)) == page {
                j += 1;
            }
            for k in i..j {
                let (off, target_vmaddr) = rebases[k];
                if target_vmaddr < text_vmaddr {
                    return Err(format!("rebase target {target_vmaddr:#x} below __TEXT {text_vmaddr:#x}"));
                }
                let target_off = target_vmaddr - text_vmaddr;
                if target_off >= (1u64 << 36) {
                    return Err(format!("rebase target offset {target_off:#x} exceeds 36-bit chained ptr"));
                }
                let next_units = if k + 1 < j {
                    let delta = rebases[k + 1].0 - off;
                    if (delta & 3) != 0 || (delta / 4) > 0xFFF {
                        return Err(format!("chained fixup delta {delta} out of range"));
                    }
                    (delta / 4) as u64
                } else {
                    0u64
                };
                let word = (target_off & 0x000F_FFFF_FFFF) | ((next_units & 0xFFF) << 51);
                wr_u64(buf, d_fileoff + off, word);
            }
            i = j;
        }

        // Rebuild LC_DYLD_CHAINED_FIXUPS blob with new seg_count = old_seg_count + 2
        let old_off = rd_u32(buf, cf_pos + 8)? as usize;
        let old_size = rd_u32(buf, cf_pos + 12)? as usize;
        let old = buf
            .get(old_off..old_off + old_size)
            .ok_or_else(|| "LC_DYLD_CHAINED_FIXUPS out of bounds".to_string())?
            .to_vec();
        if old.len() < 28 {
            return Err("truncated dyld_chained_fixups_header".into());
        }
        let fixups_ver = rd_u32(&old, 0)?;
        let starts_off = rd_u32(&old, 4)? as usize;
        let imports_off = rd_u32(&old, 8)? as usize;
        let symbols_off = rd_u32(&old, 12)? as usize;
        let imports_count = rd_u32(&old, 16)?;
        let imports_format = rd_u32(&old, 20)?;
        let symbols_format = rd_u32(&old, 24)?;
        if fixups_ver != 0 || starts_off >= old.len() || imports_off > old.len() || symbols_off > old.len() {
            return Err("unsupported dyld_chained_fixups_header layout".into());
        }
        let old_scount = rd_u32(&old, starts_off)? as usize;
        if old_scount > old_seg_count || d_seg_idx < old_scount - 1 {
            return Err(format!("unexpected chained fixups seg_count {old_scount}"));
        }
        let new_scount = old_seg_count + 2; // +__WHIZZLER_P +__WHIZZLER_D
        let mut out = Vec::with_capacity(old.len() + 64 + page_count * 2);
        // Header (28 bytes, aligned to 32)
        out.resize(32, 0);
        let new_starts_off = 32usize;
        // starts_in_image header: seg_count (4) + new_scount * 4, aligned to 4
        let seg_table_len = 4 + new_scount * 4;
        out.resize(new_starts_off + seg_table_len, 0);
        wr_u32(&mut out, new_starts_off, new_scount as u32);

        // Copy each existing segment's starts_in_segment
        for sidx in 0..old_scount {
            let rel = rd_u32(&old, starts_off + 4 + sidx * 4)? as usize;
            if rel == 0 {
                continue;
            }
            let src = starts_off + rel;
            let sz = rd_u32(&old, src)? as usize;
            if src + sz > old.len() {
                return Err("truncated dyld_chained_starts_in_segment".into());
            }
            let dst_rel = out.len() - new_starts_off;
            wr_u32(&mut out, new_starts_off + 4 + sidx * 4, dst_rel as u32);
            out.extend_from_slice(&old[src..src + sz]);
            while (out.len() & 3) != 0 {
                out.push(0);
            }
        }

        // Append dyld_chained_starts_in_segment for __WHIZZLER_D at d_seg_idx
        let d_rel = out.len() - new_starts_off;
        wr_u32(&mut out, new_starts_off + 4 + d_seg_idx * 4, d_rel as u32);
        let seg_struct_size = align_up((22 + page_count * 2) as u64, 4) as usize;
        let seg_pos = out.len();
        out.resize(seg_pos + seg_struct_size, 0);
        wr_u32(&mut out, seg_pos, seg_struct_size as u32);
        wr_u16(&mut out, seg_pos + 4, PAGE_SIZE as u16);
        wr_u16(&mut out, seg_pos + 6, DYLD_CHAINED_PTR_64_OFFSET);
        wr_u64(&mut out, seg_pos + 8, d_vmaddr - text_vmaddr);
        wr_u32(&mut out, seg_pos + 16, 0); // max_valid_pointer
        wr_u16(&mut out, seg_pos + 20, page_count as u16);
        for (p, &ps) in page_starts.iter().enumerate() {
            wr_u16(&mut out, seg_pos + 22 + p * 2, ps);
        }

        // Copy imports + symbols verbatim after starts
        while (out.len() & 7) != 0 {
            out.push(0);
        }
        let new_imports_off = out.len();
        let tail_start = imports_off.min(symbols_off);
        let new_symbols_off = new_imports_off + (symbols_off - tail_start);
        let adj_imports_off = new_imports_off + (imports_off - tail_start);
        out.extend_from_slice(&old[tail_start..]);

        // Fill header
        wr_u32(&mut out, 0, fixups_ver);
        wr_u32(&mut out, 4, new_starts_off as u32);
        wr_u32(&mut out, 8, adj_imports_off as u32);
        wr_u32(&mut out, 12, new_symbols_off as u32);
        wr_u32(&mut out, 16, imports_count);
        wr_u32(&mut out, 20, imports_format);
        wr_u32(&mut out, 24, symbols_format);

        let new_size = out.len() as u32;
        let new_off = insert_linkedit_blob(buf, &out)?;
        wr_u32(buf, cf_pos + 8, new_off);
        wr_u32(buf, cf_pos + 12, new_size);
        return Ok(());
    }

    Err("binary has neither LC_DYLD_INFO(_ONLY) nor LC_DYLD_CHAINED_FIXUPS for __DATA,__const rebases".into())
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Attempt to patch `binary_path` in-place using `changed_objects`.
///
/// Never leaves `binary_path` partially written: all work happens in memory,
/// and the file is written + re-signed only after every function and relocation
/// succeeds.
pub fn patch_macho_arm64(binary_path: &Path, changed_objects: &[&Path]) -> Result<PatchOutcome, ObjectError> {
    patch_macho_arm64_with_roots(binary_path, changed_objects, &[])
}

/// [`patch_macho_arm64`], failing closed when a function in `required_roots`
/// (the functions a delta object replaces, with or without the Mach-O `_`
/// prefix) has no slot in the executable's `__TEXT,__text`.
pub fn patch_macho_arm64_with_roots(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
) -> Result<PatchOutcome, ObjectError> {
    if changed_objects.is_empty() {
        return Ok(PatchOutcome::Fallback("no changed object files".into()));
    }

    let mut binary = std::fs::read(binary_path)
        .map_err(|e| ObjectError(format!("read {}: {e}", binary_path.display())))?;

    let exe = match parse_executable(&binary) {
        Ok(info) => info,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    for &root in required_roots {
        if root.is_empty() {
            continue;
        }
        let found = exe.text_slots.contains_key(root)
            || exe.text_slots.contains_key(&format!("_{root}"))
            || root.strip_prefix('_').is_some_and(|s| exe.text_slots.contains_key(s));
        if !found {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` not in executable __TEXT,__text"
            )));
        }
    }

    // Parse all changed .o files first (fail-closed)
    let mut parsed_objs = Vec::with_capacity(changed_objects.len());
    for obj_path in changed_objects {
        let obj_bytes = match std::fs::read(obj_path) {
            Ok(b) => b,
            Err(e) => return Ok(PatchOutcome::Fallback(format!("read {}: {e}", obj_path.display()))),
        };
        match parse_object_file(&obj_bytes) {
            Ok(p) => parsed_objs.push(p),
            Err(reason) => return Ok(PatchOutcome::Fallback(format!("{}: {reason}", obj_path.display()))),
        }
    }

    // Classify every function in the changed objects:
    // - unchanged (identical bytes at existing slot)
    // - in-place overwrite (fits in existing slot, no local rodata or new-func deps)
    // - placed in __WHIZZLER_P (grew, uses local rodata, or is a newly defined helper/closure)
    let mut unchanged = 0usize;
    struct PendingInPlace {
        fileoff: usize,
        slot_size: usize,
        bytes: Vec<u8>,
    }
    struct PendingPlaced {
        obj_idx: usize,
        func_idx: usize,
        /// `Some((vmaddr, fileoff, slot_size))` if replacing an existing function (needs trampoline);
        /// `None` if a brand-new helper/monomorphized function defined in this `.o`.
        trampoline_from: Option<(u64, usize, usize)>,
    }
    let mut in_place_patches: Vec<PendingInPlace> = Vec::new();
    let mut placed: Vec<PendingPlaced> = Vec::new();
    let empty_rodata = FxHashMap::default();
    let empty_new_funcs = FxHashMap::default();

    // First collect names of all newly defined functions (not in exe.text_slots)
    let mut has_new_funcs = false;
    for pobj in &parsed_objs {
        for func in &pobj.funcs {
            if !exe.text_slots.contains_key(&func.name) {
                has_new_funcs = true;
            }
        }
    }

    for (obj_idx, pobj) in parsed_objs.iter().enumerate() {
        for (func_idx, func) in pobj.funcs.iter().enumerate() {
            let Some(slot) = exe.text_slots.get(&func.name) else {
                placed.push(PendingPlaced {
                    obj_idx,
                    func_idx,
                    trampoline_from: None,
                });
                continue;
            };

            if !func.uses_local_rodata
                && !func.uses_local_const_data
                && !has_new_funcs
                && func.code.len() <= slot.slot_size
            {
                let mut relocated = func.code.clone();
                if let Err(reason) = apply_arm64_relocs(
                    &mut relocated,
                    slot.vmaddr,
                    &func.relocs,
                    &exe,
                    &empty_rodata,
                    &empty_rodata,
                    &empty_new_funcs,
                    None,
                ) {
                    return Ok(PatchOutcome::Fallback(format!("{}: {reason}", func.name)));
                }
                let existing = &binary[slot.fileoff..slot.fileoff + relocated.len()];
                if existing == relocated.as_slice() {
                    unchanged += 1;
                    continue;
                }
                in_place_patches.push(PendingInPlace {
                    fileoff: slot.fileoff,
                    slot_size: slot.slot_size,
                    bytes: relocated,
                });
            } else {
                placed.push(PendingPlaced {
                    obj_idx,
                    func_idx,
                    trampoline_from: Some((slot.vmaddr, slot.fileoff, slot.slot_size)),
                });
            }
        }
    }

    // Apply in-place patches
    for p in &in_place_patches {
        binary[p.fileoff..p.fileoff + p.bytes.len()].copy_from_slice(&p.bytes);
        // Pad remaining slot bytes with ARM64 NOPs
        let mut pad_off = p.fileoff + p.bytes.len();
        while pad_off + 4 <= p.fileoff + p.slot_size {
            wr_u32(&mut binary, pad_off, ARM64_NOP);
            pad_off += 4;
        }
    }

    // Apply placed patches (trampolined + newly defined helper functions) via __WHIZZLER_P (+ __WHIZZLER_D)
    let mut patch_segment_bytes = 0u64;
    let mut trampolined_count = 0usize;
    if !placed.is_empty() {
        let mut code_cursor = 0usize;
        let mut data_cursor = 0usize;
        let mut rodata_offsets: Vec<FxHashMap<usize, usize>> = vec![FxHashMap::default(); parsed_objs.len()];
        let mut const_data_offsets: Vec<FxHashMap<usize, usize>> = vec![FxHashMap::default(); parsed_objs.len()];
        let mut needed_rodata: Vec<bool> = vec![false; parsed_objs.len()];
        let mut needed_const_data: Vec<bool> = vec![false; parsed_objs.len()];
        for t in &placed {
            let func = &parsed_objs[t.obj_idx].funcs[t.func_idx];
            if func.uses_local_rodata {
                needed_rodata[t.obj_idx] = true;
            }
            if func.uses_local_const_data {
                needed_const_data[t.obj_idx] = true;
                // __DATA,__const relocations often point into local __TEXT,__const/__cstring
                needed_rodata[t.obj_idx] = true;
            }
        }
        for (obj_idx, needed) in needed_rodata.iter().enumerate() {
            if *needed {
                for rsect in &parsed_objs[obj_idx].rodata_sects {
                    code_cursor = align_up(code_cursor as u64, 16) as usize;
                    rodata_offsets[obj_idx].insert(rsect.sect_idx, code_cursor);
                    code_cursor += rsect.bytes.len();
                }
            }
        }
        for (obj_idx, needed) in needed_const_data.iter().enumerate() {
            if *needed {
                for csect in &parsed_objs[obj_idx].const_data_sects {
                    data_cursor = align_up(data_cursor as u64, 16) as usize;
                    const_data_offsets[obj_idx].insert(csect.sect_idx, data_cursor);
                    data_cursor += csect.bytes.len();
                }
            }
        }
        let mut func_offsets = Vec::with_capacity(placed.len());
        for t in &placed {
            code_cursor = align_up(code_cursor as u64, 4) as usize;
            func_offsets.push(code_cursor);
            code_cursor += parsed_objs[t.obj_idx].funcs[t.func_idx].code.len();
        }
        // Reserve 16-byte ARM64 branch islands for BRANCH26 targets > ±128 MiB away
        // (common in large >128 MiB debug binaries like Whizzle Desktop).
        let max_branch_islands: usize = placed
            .iter()
            .map(|t| {
                parsed_objs[t.obj_idx].funcs[t.func_idx]
                    .relocs
                    .iter()
                    .filter(|r| r.r_type == macho::ARM64_RELOC_BRANCH26)
                    .count()
            })
            .sum();
        let island_start = align_up(code_cursor as u64, 8) as usize;
        let island_end = island_start + max_branch_islands * 16;
        code_cursor = island_end;

        let segs = match ensure_patch_segments(&mut binary, &exe, code_cursor, data_cursor) {
            Ok(v) => v,
            Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
        };
        patch_segment_bytes = segs.code_seg_size + segs.data_seg.map_or(0, |d| d.3);

        // Copy rodata into __WHIZZLER_P and compute their final vmaddrs
        let mut rodata_addrs: Vec<FxHashMap<usize, u64>> = vec![FxHashMap::default(); parsed_objs.len()];
        for (obj_idx, needed) in needed_rodata.iter().enumerate() {
            if *needed {
                for rsect in &parsed_objs[obj_idx].rodata_sects {
                    let rel_off = rodata_offsets[obj_idx][&rsect.sect_idx];
                    binary[segs.code_fileoff + rel_off..segs.code_fileoff + rel_off + rsect.bytes.len()]
                        .copy_from_slice(&rsect.bytes);
                    rodata_addrs[obj_idx].insert(rsect.sect_idx, segs.code_vmaddr + rel_off as u64);
                }
            }
        }

        // Compute final vmaddrs for __DATA,__const sections in __WHIZZLER_D
        let mut const_data_addrs: Vec<FxHashMap<usize, u64>> = vec![FxHashMap::default(); parsed_objs.len()];
        if let Some((_, d_vmaddr, d_fileoff, _)) = segs.data_seg {
            for (obj_idx, needed) in needed_const_data.iter().enumerate() {
                if *needed {
                    for csect in &parsed_objs[obj_idx].const_data_sects {
                        let rel_off = const_data_offsets[obj_idx][&csect.sect_idx];
                        binary[d_fileoff + rel_off..d_fileoff + rel_off + csect.bytes.len()]
                            .copy_from_slice(&csect.bytes);
                        const_data_addrs[obj_idx].insert(csect.sect_idx, d_vmaddr + rel_off as u64);
                    }
                }
            }
        }

        // Build address table for all newly placed functions so they can call each other
        // and be referenced from __DATA,__const vtables
        let mut new_func_addrs: FxHashMap<String, u64> = FxHashMap::default();
        for (idx, t) in placed.iter().enumerate() {
            let func = &parsed_objs[t.obj_idx].funcs[t.func_idx];
            if t.trampoline_from.is_none() {
                new_func_addrs.insert(func.name.clone(), segs.code_vmaddr + func_offsets[idx] as u64);
            }
        }

        // Resolve __DATA,__const 64-bit relocations and register dyld rebases for __WHIZZLER_D
        if let Some((d_seg_idx, d_vmaddr, d_fileoff, d_seg_size)) = segs.data_seg {
            let mut rebases: Vec<(usize, u64)> = Vec::new();
            for (obj_idx, needed) in needed_const_data.iter().enumerate() {
                if !*needed {
                    continue;
                }
                for csect in &parsed_objs[obj_idx].const_data_sects {
                    let sect_rel_off = const_data_offsets[obj_idx][&csect.sect_idx];
                    for dr in &csect.relocs {
                        let target_addr = match resolve_target_addr(
                            &dr.target,
                            macho::ARM64_RELOC_UNSIGNED,
                            dr.addend,
                            &exe,
                            &rodata_addrs[obj_idx],
                            &const_data_addrs[obj_idx],
                            &new_func_addrs,
                        ) {
                            Ok(a) => a,
                            Err(reason) => return Ok(PatchOutcome::Fallback(format!("__DATA,__const: {reason}"))),
                        };
                        rebases.push((sect_rel_off + dr.offset, target_addr));
                    }
                }
            }
            rebases.sort_by_key(|(off, _)| *off);
            if let Err(reason) = apply_const_data_rebases(
                &mut binary,
                exe.segments.len(),
                d_seg_idx,
                d_vmaddr,
                d_fileoff,
                d_seg_size,
                exe.text_vmaddr,
                &rebases,
            ) {
                return Ok(PatchOutcome::Fallback(reason));
            }
        }

        // Copy & relocate each placed function, and patch entry trampolines for replaced ones
        let mut island_pool = BranchIslandPool {
            binary: &mut binary,
            seg_fileoff: segs.code_fileoff,
            seg_vmaddr: segs.code_vmaddr,
            cursor: island_start,
            end: island_end,
            islands: FxHashMap::default(),
        };
        for (idx, t) in placed.iter().enumerate() {
            let func = &parsed_objs[t.obj_idx].funcs[t.func_idx];
            let rel_off = func_offsets[idx];
            let new_vmaddr = segs.code_vmaddr + rel_off as u64;
            let mut relocated = func.code.clone();
            if let Err(reason) = apply_arm64_relocs(
                &mut relocated,
                new_vmaddr,
                &func.relocs,
                &exe,
                &rodata_addrs[t.obj_idx],
                &const_data_addrs[t.obj_idx],
                &new_func_addrs,
                Some(&mut island_pool),
            ) {
                return Ok(PatchOutcome::Fallback(format!("{}: {reason}", func.name)));
            }
            island_pool.binary[segs.code_fileoff + rel_off..segs.code_fileoff + rel_off + relocated.len()]
                .copy_from_slice(&relocated);
            if let Some((old_vmaddr, old_fileoff, old_slot_size)) = t.trampoline_from {
                let tramp = match encode_trampoline(old_vmaddr, new_vmaddr, old_slot_size) {
                    Ok(b) => b,
                    Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
                };
                island_pool.binary[old_fileoff..old_fileoff + tramp.len()].copy_from_slice(&tramp);
                trampolined_count += 1;
            }
        }
    }

    // Write patched binary atomically (write to temp + rename, preserving executable permissions)
    let tmp_path = binary_path.with_extension("whizzler-patching");
    std::fs::write(&tmp_path, &binary)
        .map_err(|e| ObjectError(format!("write {}: {e}", tmp_path.display())))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(binary_path) {
            let _ = std::fs::set_permissions(&tmp_path, meta.permissions());
        } else {
            let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o755));
        }
    }

    // Refresh ad-hoc code signature on macOS so Apple Silicon AMFI accepts the binary
    let mut code_signature_updated = false;
    if cfg!(target_os = "macos") {
        let status = Command::new("/usr/bin/codesign")
            .args(["--force", "--sign", "-"])
            .arg(&tmp_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        match status {
            Ok(s) if s.success() => code_signature_updated = true,
            _ => {
                let _ = std::fs::remove_file(&tmp_path);
                return Ok(PatchOutcome::Fallback("codesign --force --sign - failed".into()));
            }
        }
    }

    std::fs::rename(&tmp_path, binary_path)
        .map_err(|e| ObjectError(format!("rename {} -> {}: {e}", tmp_path.display(), binary_path.display())))?;

    Ok(PatchOutcome::Patched(PatchReport {
        functions_unchanged: unchanged,
        functions_patched_in_place: in_place_patches.len(),
        functions_trampolined: trampolined_count,
        patch_segment_bytes,
        code_signature_updated,
    }))
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "whizzler-patch-test-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn run_ok(cmd: &mut Command) -> String {
        let out = cmd.output().expect("spawn command");
        assert!(
            out.status.success(),
            "command failed: {:?}\nstdout: {}\nstderr: {}",
            cmd,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        String::from_utf8_lossy(&out.stdout).to_string()
    }

    #[test]
    fn patches_function_in_place_and_executes() {
        let dir = temp_dir("inplace");
        let main_c = dir.join("main.c");
        let helper_c = dir.join("helper.c");
        let main_o = dir.join("main.o");
        let helper_o = dir.join("helper.o");
        let bin = dir.join("app");

        std::fs::write(
            &main_c,
            "#include <stdio.h>\nint compute(int x);\nint main(void) { printf(\"%d\\n\", compute(20)); return 0; }\n",
        )
        .unwrap();
        std::fs::write(&helper_c, "int compute(int x) { return x + 1; }\n").unwrap();

        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&main_c).arg("-o").arg(&main_o));
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        run_ok(
            Command::new("cc")
                .arg("-Wl,-headerpad,0x200")
                .arg(&main_o)
                .arg(&helper_o)
                .arg("-o")
                .arg(&bin),
        );
        assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "21");

        // Edit compute to return x + 22 (same size -> in-place patch!)
        std::fs::write(&helper_c, "int compute(int x) { return x + 22; }\n").unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

        let outcome = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
        match outcome {
            PatchOutcome::Patched(r) => {
                assert_eq!(r.functions_patched_in_place, 1);
                assert_eq!(r.functions_trampolined, 0);
                assert_eq!(r.patch_segment_bytes, 0);
                assert!(r.code_signature_updated);
            }
            PatchOutcome::Fallback(reason) => panic!("expected Patched, got Fallback: {reason}"),
        }
        assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "42");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn patches_growing_function_with_trampoline_and_cstring() {
        let dir = temp_dir("trampoline");
        let main_c = dir.join("main.c");
        let helper_c = dir.join("helper.c");
        let main_o = dir.join("main.o");
        let helper_o = dir.join("helper.o");
        let bin = dir.join("app");

        std::fs::write(
            &main_c,
            "#include <stdio.h>\nint greet(int x);\nint main(void) { int r = greet(7); printf(\"%d\\n\", r); return 0; }\n",
        )
        .unwrap();
        std::fs::write(
            &helper_c,
            "#include <stdio.h>\nint greet(int x) { puts(\"v1\"); return x + 1; }\n",
        )
        .unwrap();

        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&main_c).arg("-o").arg(&main_o));
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        run_ok(
            Command::new("cc")
                .arg("-Wl,-headerpad,0x200")
                .arg(&main_o)
                .arg(&helper_o)
                .arg("-o")
                .arg(&bin),
        );
        assert_eq!(run_ok(&mut Command::new(&bin)), "v1\n8\n");

        // Grow greet significantly AND change its string literal (triggers __WHIZZLER_P + trampoline + stub call to _puts!)
        std::fs::write(
            &helper_c,
            "#include <stdio.h>\nint greet(int x) {\n  int a = x * 2;\n  int b = a + 3;\n  int c = b * 4;\n  puts(\"hello-from-patched-segment\");\n  return c + x;\n}\n",
        )
        .unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

        let outcome = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
        match outcome {
            PatchOutcome::Patched(r) => {
                assert_eq!(r.functions_trampolined, 1);
                assert!(r.patch_segment_bytes >= PAGE_SIZE);
                assert!(r.code_signature_updated);
            }
            PatchOutcome::Fallback(reason) => panic!("expected Patched, got Fallback: {reason}"),
        }
        assert_eq!(run_ok(&mut Command::new(&bin)), "hello-from-patched-segment\n75\n");

        // Patch a second time reusing __WHIZZLER_P without growing the binary again!
        std::fs::write(
            &helper_c,
            "#include <stdio.h>\nint greet(int x) {\n  puts(\"patched-twice\");\n  return x * 10;\n}\n",
        )
        .unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        let outcome2 = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
        assert!(matches!(outcome2, PatchOutcome::Patched(_)));
        assert_eq!(run_ok(&mut Command::new(&bin)), "patched-twice\n70\n");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fails_closed_when_new_symbol_added() {
        let dir = temp_dir("fallback");
        let main_c = dir.join("main.c");
        let helper_c = dir.join("helper.c");
        let main_o = dir.join("main.o");
        let helper_o = dir.join("helper.o");
        let bin = dir.join("app");

        std::fs::write(&main_c, "int compute(int x);\nint main(void) { return compute(1) - 2; }\n").unwrap();
        std::fs::write(&helper_c, "int compute(int x) { return x + 1; }\n").unwrap();

        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&main_c).arg("-o").arg(&main_o));
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        run_ok(
            Command::new("cc")
                .arg("-Wl,-headerpad,0x200")
                .arg(&main_o)
                .arg(&helper_o)
                .arg("-o")
                .arg(&bin),
        );

        // Call an unresolved external symbol not in the executable -> must return Fallback
        std::fs::write(
            &helper_c,
            "extern int nonexistent_external_fn(int x);\nint compute(int x) { return nonexistent_external_fn(x); }\n",
        )
        .unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

        let outcome = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
        assert!(matches!(outcome, PatchOutcome::Fallback(_)), "got {outcome:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn required_roots_pass_when_present_and_fail_closed_when_missing() {
        let dir = temp_dir("roots");
        let main_c = dir.join("main.c");
        let helper_c = dir.join("helper.c");
        let main_o = dir.join("main.o");
        let helper_o = dir.join("helper.o");
        let bin = dir.join("app");

        std::fs::write(
            &main_c,
            "#include <stdio.h>\nint compute(int x);\nint main(void) { printf(\"%d\\n\", compute(20)); return 0; }\n",
        )
        .unwrap();
        std::fs::write(&helper_c, "int compute(int x) { return x + 1; }\n").unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&main_c).arg("-o").arg(&main_o));
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        run_ok(
            Command::new("cc")
                .arg("-Wl,-headerpad,0x200")
                .arg(&main_o)
                .arg(&helper_o)
                .arg("-o")
                .arg(&bin),
        );
        std::fs::write(&helper_c, "int compute(int x) { return x + 22; }\n").unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

        // A root the executable never linked fails closed and leaves the binary untouched.
        let before = std::fs::read(&bin).unwrap();
        let outcome = patch_macho_arm64_with_roots(&bin, &[helper_o.as_path()], &["compute", "missing_root"]).unwrap();
        match outcome {
            PatchOutcome::Fallback(reason) => assert!(reason.contains("`missing_root`"), "{reason}"),
            PatchOutcome::Patched(_) => panic!("expected Fallback for a missing required root"),
        }
        assert_eq!(std::fs::read(&bin).unwrap(), before);
        assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "21");

        // Roots with and without the Mach-O `_` prefix pass; empty ones are skipped.
        let outcome = patch_macho_arm64_with_roots(&bin, &[helper_o.as_path()], &["compute", "_compute", ""]).unwrap();
        match outcome {
            PatchOutcome::Patched(r) => assert_eq!(r.functions_patched_in_place, 1),
            PatchOutcome::Fallback(reason) => panic!("expected Patched, got Fallback: {reason}"),
        }
        assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "42");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn patches_const_data_pointer_tables_for_both_dyld_info_and_chained_fixups() {
        for (tag, minos) in [("dyldinfo", "-mmacosx-version-min=11.0"), ("chained", "-mmacosx-version-min=14.0")] {
            let dir = temp_dir(&format!("constdata-{tag}"));
            let main_c = dir.join("main.c");
            let helper_c = dir.join("helper.c");
            let main_o = dir.join("main.o");
            let helper_o = dir.join("helper.o");
            let bin = dir.join("app");

            std::fs::write(
                &main_c,
                "#include <stdio.h>\nconst char* lookup(int idx);\nint main(void) { printf(\"%s|%s\\n\", lookup(0), lookup(1)); return 0; }\n",
            )
            .unwrap();
            std::fs::write(
                &helper_c,
                "static const char* const TABLE[2] = { \"orig-a\", \"orig-b\" };\nconst char* lookup(int idx) { return TABLE[idx & 1]; }\n",
            )
            .unwrap();

            run_ok(Command::new("cc").args(["-O0", minos, "-c"]).arg(&main_c).arg("-o").arg(&main_o));
            run_ok(Command::new("cc").args(["-O0", minos, "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
            run_ok(
                Command::new("cc")
                    .args([minos, "-Wl,-headerpad,0x200"])
                    .arg(&main_o)
                    .arg(&helper_o)
                    .arg("-o")
                    .arg(&bin),
            );
            assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "orig-a|orig-b");

            // Edit the __DATA,__const pointer table + add a local helper function pointer!
            std::fs::write(
                &helper_c,
                "static const char* v2_tag(void) { return \"fn-v2\"; }\n\
                 static const char* (*const FN_PTR)(void) = v2_tag;\n\
                 static const char* const TABLE[2] = { \"patched-alpha-longer\", \"patched-beta-longer\" };\n\
                 const char* lookup(int idx) { return idx == 0 ? TABLE[0] : FN_PTR(); }\n",
            )
            .unwrap();
            run_ok(Command::new("cc").args(["-O0", minos, "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

            let outcome = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
            match outcome {
                PatchOutcome::Patched(r) => {
                    assert_eq!(r.functions_trampolined, 1, "tag={tag}");
                    assert!(r.patch_segment_bytes >= 2 * PAGE_SIZE, "tag={tag} seg={}", r.patch_segment_bytes);
                    assert!(r.code_signature_updated, "tag={tag}");
                }
                PatchOutcome::Fallback(reason) => panic!("tag={tag}: expected Patched, got Fallback: {reason}"),
            }
            assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "patched-alpha-longer|fn-v2");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
