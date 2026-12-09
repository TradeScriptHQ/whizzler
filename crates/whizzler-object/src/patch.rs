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

    Ok(ExeInfo {
        ncmds,
        sizeofcmds,
        first_section_fileoff,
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
    /// Local text symbol inside the same `.o` file.
    LocalText(String),
}

#[derive(Debug, Clone)]
struct ObjFunc {
    name: String,
    code: Vec<u8>,
    relocs: Vec<ObjReloc>,
    /// True if any relocation targets local rodata in this `.o` file.
    uses_local_rodata: bool,
}

#[derive(Debug, Clone)]
struct ObjRodataSect {
    sect_idx: usize,
    bytes: Vec<u8>,
}

struct ParsedObject {
    funcs: Vec<ObjFunc>,
    rodata_sects: Vec<ObjRodataSect>,
}

fn is_rodata_section(segname: &str, sectname: &str) -> bool {
    segname == "__TEXT"
        && matches!(
            sectname,
            "__const" | "__cstring" | "__literal4" | "__literal8" | "__literal16"
        )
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

    // Check sections: bail on mutable data or sections with relocations in data
    let mut text_sect_idx: Option<usize> = None;
    let mut rodata_sects = Vec::new();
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
        } else if is_ignorable_section(seg, sect) {
            // Debug/unwind metadata: ignored for dev patching.
        } else if *size > 0 {
            return Err(format!("unsupported non-empty section {seg},{sect} ({size} bytes)"));
        }
    }

    let Some(text_idx) = text_sect_idx else {
        return Ok(ParsedObject { funcs: Vec::new(), rodata_sects });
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
        for rr in &raw_relocs {
            if rr.r_addr >= start && rr.r_addr < end {
                if matches!(rr.target, ObjRelocTarget::LocalRodata { .. }) {
                    uses_local_rodata = true;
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
        funcs.push(ObjFunc { name: name.clone(), code, relocs, uses_local_rodata });
    }

    Ok(ParsedObject { funcs, rodata_sects })
}

// ---------------------------------------------------------------------------
// ARM64 relocation application
// ---------------------------------------------------------------------------

fn resolve_target_addr(
    reloc: &ObjReloc,
    exe: &ExeInfo,
    rodata_base_addrs: &FxHashMap<usize, u64>,
    new_func_addrs: &FxHashMap<String, u64>,
) -> Result<u64, String> {
    let base = match &reloc.target {
        ObjRelocTarget::LocalRodata { sect_idx, offset } => {
            let sect_base = rodata_base_addrs
                .get(sect_idx)
                .ok_or_else(|| format!("missing placed rodata section {sect_idx}"))?;
            sect_base + (*offset as u64)
        }
        ObjRelocTarget::LocalText(name) => new_func_addrs
            .get(name)
            .or_else(|| exe.sym_addrs.get(name))
            .copied()
            .ok_or_else(|| format!("unresolved local text symbol `{name}`"))?,
        ObjRelocTarget::Symbol(name) => match reloc.r_type {
            macho::ARM64_RELOC_GOT_LOAD_PAGE21 | macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12 => *exe
                .got_addrs
                .get(name)
                .ok_or_else(|| format!("unresolved GOT symbol `{name}`"))?,
            macho::ARM64_RELOC_BRANCH26 => new_func_addrs
                .get(name)
                .or_else(|| exe.sym_addrs.get(name))
                .or_else(|| exe.stub_addrs.get(name))
                .copied()
                .ok_or_else(|| format!("unresolved branch target `{name}`"))?,
            _ => new_func_addrs
                .get(name)
                .or_else(|| exe.sym_addrs.get(name))
                .copied()
                .ok_or_else(|| format!("unresolved symbol `{name}`"))?,
        },
    };
    let signed = (base as i128) + (reloc.addend as i128);
    if signed < 0 {
        return Err(format!("negative relocated address {signed}"));
    }
    Ok(signed as u64)
}

fn apply_arm64_relocs(
    code: &mut [u8],
    func_vmaddr: u64,
    relocs: &[ObjReloc],
    exe: &ExeInfo,
    rodata_base_addrs: &FxHashMap<usize, u64>,
    new_func_addrs: &FxHashMap<String, u64>,
) -> Result<(), String> {
    for r in relocs {
        if r.offset + 4 > code.len() {
            return Err(format!("relocation at {:#x} outside code ({})", r.offset, code.len()));
        }
        let target = resolve_target_addr(r, exe, rodata_base_addrs, new_func_addrs)?;
        let pc = func_vmaddr + r.offset as u64;
        let insn = rd_u32(code, r.offset)?;

        let patched = match r.r_type {
            macho::ARM64_RELOC_BRANCH26 => {
                let delta = (target as i128) - (pc as i128);
                if (delta & 3) != 0 {
                    return Err(format!("unaligned BRANCH26 delta {delta}"));
                }
                let imm26 = delta >> 2;
                if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                    return Err(format!("BRANCH26 target out of ±128 MiB range ({delta})"));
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

/// Shift all `__LINKEDIT`-pointing load command file offsets by `delta` bytes,
/// insert (or expand) the `__WHIZZLER_P` segment right before `__LINKEDIT`,
/// and return `(patch_vmaddr, patch_fileoff)`.
fn ensure_patch_segment(
    buf: &mut Vec<u8>,
    exe: &ExeInfo,
    needed_bytes: usize,
) -> Result<(u64, usize, u64), String> {
    let seg_size = align_up(needed_bytes as u64, PAGE_SIZE).max(PAGE_SIZE);
    let linkedit = &exe.segments[exe.linkedit_idx];

    if let Some(pidx) = exe.existing_patch_seg_idx {
        let pseg = &exe.segments[pidx];
        if (needed_bytes as u64) <= pseg.filesize {
            // Reuse existing __WHIZZLER_P segment with zero shifting!
            let foff = pseg.fileoff as usize;
            buf[foff..foff + pseg.filesize as usize].fill(0);
            return Ok((pseg.vmaddr, foff, pseg.filesize));
        }
        return Err("existing __WHIZZLER_P segment is too small; falling back to full link".into());
    }

    // Need room in header padding for LC_SEGMENT_64 (72) + section_64 (80) = 152 bytes.
    let new_cmd_size = 72 + 80;
    let header_end = 32 + exe.sizeofcmds as usize;
    if header_end + new_cmd_size > exe.first_section_fileoff as usize {
        return Err(format!(
            "not enough Mach-O header padding ({} bytes free, need {new_cmd_size})",
            exe.first_section_fileoff as usize - header_end
        ));
    }

    let patch_vmaddr = linkedit.vmaddr;
    let patch_fileoff = linkedit.fileoff as usize;

    // 1. Shift every load command that references file offsets >= linkedit.fileoff
    let delta = seg_size;
    let mut pos = 32usize;
    for _ in 0..exe.ncmds {
        let cmd = rd_u32(buf, pos)?;
        let cmdsize = rd_u32(buf, pos + 4)? as usize;
        match cmd {
            macho::LC_SEGMENT_64 => {
                let name = cstr_from_fixed(&buf[pos + 8..pos + 24]);
                if name == "__LINKEDIT" {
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

    // 2. Append the new LC_SEGMENT_64 (__WHIZZLER_P) + section_64 (__patch) at header_end
    let mut cmd_bytes = vec![0u8; new_cmd_size];
    wr_u32(&mut cmd_bytes, 0, macho::LC_SEGMENT_64);
    wr_u32(&mut cmd_bytes, 4, new_cmd_size as u32);
    cmd_bytes[8..24].copy_from_slice(&PATCH_SEGNAME);
    wr_u64(&mut cmd_bytes, 24, patch_vmaddr);
    wr_u64(&mut cmd_bytes, 32, seg_size);
    wr_u64(&mut cmd_bytes, 40, patch_fileoff as u64);
    wr_u64(&mut cmd_bytes, 48, seg_size);
    wr_u32(&mut cmd_bytes, 56, macho::VM_PROT_READ | macho::VM_PROT_EXECUTE); // maxprot
    wr_u32(&mut cmd_bytes, 60, macho::VM_PROT_READ | macho::VM_PROT_EXECUTE); // initprot
    wr_u32(&mut cmd_bytes, 64, 1); // nsects
    wr_u32(&mut cmd_bytes, 68, 0); // flags

    // section_64 at offset 72
    cmd_bytes[72..88].copy_from_slice(&PATCH_SECTNAME);
    cmd_bytes[88..104].copy_from_slice(&PATCH_SEGNAME);
    wr_u64(&mut cmd_bytes, 104, patch_vmaddr);
    wr_u64(&mut cmd_bytes, 112, seg_size);
    wr_u32(&mut cmd_bytes, 120, patch_fileoff as u32);
    wr_u32(&mut cmd_bytes, 124, 4); // align = 2^4 = 16 bytes
    wr_u32(&mut cmd_bytes, 128, 0); // reloff
    wr_u32(&mut cmd_bytes, 132, 0); // nreloc
    wr_u32(&mut cmd_bytes, 136, macho::S_REGULAR | macho::S_ATTR_SOME_INSTRUCTIONS); // flags
    buf[header_end..header_end + new_cmd_size].copy_from_slice(&cmd_bytes);

    // 3. Update mach_header_64 ncmds and sizeofcmds
    wr_u32(buf, 16, exe.ncmds + 1);
    wr_u32(buf, 20, exe.sizeofcmds + new_cmd_size as u32);

    // 4. Insert `seg_size` zero bytes at `patch_fileoff` (shifting __LINKEDIT down)
    let tail = buf.split_off(patch_fileoff);
    buf.resize(patch_fileoff + seg_size as usize, 0);
    buf.extend_from_slice(&tail);

    Ok((patch_vmaddr, patch_fileoff, seg_size))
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
    if changed_objects.is_empty() {
        return Ok(PatchOutcome::Fallback("no changed object files".into()));
    }

    let mut binary = std::fs::read(binary_path)
        .map_err(|e| ObjectError(format!("read {}: {e}", binary_path.display())))?;

    let exe = match parse_executable(&binary) {
        Ok(info) => info,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };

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

            if !func.uses_local_rodata && !has_new_funcs && func.code.len() <= slot.slot_size {
                let mut relocated = func.code.clone();
                if let Err(reason) = apply_arm64_relocs(
                    &mut relocated,
                    slot.vmaddr,
                    &func.relocs,
                    &exe,
                    &empty_rodata,
                    &empty_new_funcs,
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

    // Apply placed patches (trampolined + newly defined helper functions) via __WHIZZLER_P segment
    let mut patch_segment_bytes = 0u64;
    let mut trampolined_count = 0usize;
    if !placed.is_empty() {
        let mut cursor = 0usize;
        let mut rodata_offsets: Vec<FxHashMap<usize, usize>> = vec![FxHashMap::default(); parsed_objs.len()];
        let mut needed_objs: Vec<bool> = vec![false; parsed_objs.len()];
        for t in &placed {
            if parsed_objs[t.obj_idx].funcs[t.func_idx].uses_local_rodata {
                needed_objs[t.obj_idx] = true;
            }
        }
        for (obj_idx, needed) in needed_objs.iter().enumerate() {
            if *needed {
                for rsect in &parsed_objs[obj_idx].rodata_sects {
                    cursor = align_up(cursor as u64, 16) as usize;
                    rodata_offsets[obj_idx].insert(rsect.sect_idx, cursor);
                    cursor += rsect.bytes.len();
                }
            }
        }
        let mut func_offsets = Vec::with_capacity(placed.len());
        for t in &placed {
            cursor = align_up(cursor as u64, 4) as usize;
            func_offsets.push(cursor);
            cursor += parsed_objs[t.obj_idx].funcs[t.func_idx].code.len();
        }

        let (patch_vmaddr, patch_fileoff, seg_size) = match ensure_patch_segment(&mut binary, &exe, cursor) {
            Ok(v) => v,
            Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
        };
        patch_segment_bytes = seg_size;

        // Copy rodata into __WHIZZLER_P and compute their final vmaddrs
        let mut rodata_addrs: Vec<FxHashMap<usize, u64>> = vec![FxHashMap::default(); parsed_objs.len()];
        for (obj_idx, needed) in needed_objs.iter().enumerate() {
            if *needed {
                for rsect in &parsed_objs[obj_idx].rodata_sects {
                    let rel_off = rodata_offsets[obj_idx][&rsect.sect_idx];
                    binary[patch_fileoff + rel_off..patch_fileoff + rel_off + rsect.bytes.len()]
                        .copy_from_slice(&rsect.bytes);
                    rodata_addrs[obj_idx].insert(rsect.sect_idx, patch_vmaddr + rel_off as u64);
                }
            }
        }

        // Build address table for all newly placed functions so they can call each other
        let mut new_func_addrs: FxHashMap<String, u64> = FxHashMap::default();
        for (idx, t) in placed.iter().enumerate() {
            let func = &parsed_objs[t.obj_idx].funcs[t.func_idx];
            if t.trampoline_from.is_none() {
                new_func_addrs.insert(func.name.clone(), patch_vmaddr + func_offsets[idx] as u64);
            }
        }

        // Copy & relocate each placed function, and patch entry trampolines for replaced ones
        for (idx, t) in placed.iter().enumerate() {
            let func = &parsed_objs[t.obj_idx].funcs[t.func_idx];
            let rel_off = func_offsets[idx];
            let new_vmaddr = patch_vmaddr + rel_off as u64;
            let mut relocated = func.code.clone();
            if let Err(reason) = apply_arm64_relocs(
                &mut relocated,
                new_vmaddr,
                &func.relocs,
                &exe,
                &rodata_addrs[t.obj_idx],
                &new_func_addrs,
            ) {
                return Ok(PatchOutcome::Fallback(format!("{}: {reason}", func.name)));
            }
            binary[patch_fileoff + rel_off..patch_fileoff + rel_off + relocated.len()].copy_from_slice(&relocated);
            if let Some((old_vmaddr, old_fileoff, old_slot_size)) = t.trampoline_from {
                let tramp = match encode_trampoline(old_vmaddr, new_vmaddr, old_slot_size) {
                    Ok(b) => b,
                    Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
                };
                binary[old_fileoff..old_fileoff + tramp.len()].copy_from_slice(&tramp);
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
}
