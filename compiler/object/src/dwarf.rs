//! DWARF line tables (version 4): `.debug_line`, and a compile unit in
//! `.debug_info` / `.debug_abbrev` with one subprogram per function (name,
//! address range, declaration line). Strings are inline (`DW_FORM_string`),
//! so no `.debug_str` and no relocations into it.
//!
//! On ELF each function is its own line-table sequence (its own section:
//! the linker is free to move or drop it). On Mach-O, where the functions
//! are at known offsets of one text section, the functions that follow
//! each other share a sequence, as LLVM writes it: one `DW_LNE_set_address`
//! (and its relocation) and one `DW_LNE_end_sequence` per run instead of
//! per function. A function's rows start with its own line (the
//! prologue); the first row of its code after that is marked
//! `prologue_end`, where a debugger stops for a breakpoint on the function.
//! Rows have file, line and column.

use whizzler_ir::{DebugFunc, DebugInfo};
use object::write::{Object, Relocation, SectionId, SymbolId};
use object::{BinaryFormat, RelocationEncoding, RelocationFlags, RelocationKind, SectionKind};

use crate::ObjectError;

/// A function with code of its own in the object.
pub(crate) struct DebugRange<'a> {
    /// The function starts at `sym + addend`. Mach-O: the text section's
    /// symbol and the function's offset (readers of the object take the
    /// addresses as written, without applying relocations).
    pub sym: SymbolId,
    pub addend: i64,
    pub size: u64,
    pub func: &'a DebugFunc,
    /// `(code offset, packed location)` rows, by increasing offset (see
    /// [`whizzler_ir::pack_loc`]); the function's own line covers the code
    /// before the first row.
    pub rows: &'a [(u32, u64)],
}

fn push_uleb128(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

fn push_sleb128(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        if done {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

#[inline]
fn push_cstr(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    if !bytes.contains(&0) {
        out.extend_from_slice(bytes);
    } else {
        out.extend(bytes.iter().copied().filter(|&b| b != 0));
    }
    out.push(0);
}

fn absolute_reloc_flags(size: u8) -> RelocationFlags {
    RelocationFlags::Generic { kind: RelocationKind::Absolute, encoding: RelocationEncoding::Generic, size }
}

// The special opcodes of the line program: one byte appends a row after
// advancing the address by `(op - OPCODE_BASE) / LINE_RANGE` and the line
// by `LINE_BASE + (op - OPCODE_BASE) % LINE_RANGE`.
const LINE_BASE: i8 = -5;
const LINE_RANGE: u32 = 14;
const OPCODE_BASE: u32 = 13;
/// What `DW_LNS_const_add_pc` adds to the address.
const CONST_ADD_PC: u32 = (255 - OPCODE_BASE) / LINE_RANGE;

/// The state of the line-number machine within one sequence.
struct Seq {
    file: u32,
    ln: u32,
    col: u32,
    /// The address, from the start of the sequence.
    at: u64,
}

impl Seq {
    fn new() -> Seq {
        Seq { file: 1, ln: 1, col: 0, at: 0 }
    }
}

/// Whether a function's own location is a row (see [`line_rows`]).
fn has_valid_header_loc(files: u32, head: u64) -> bool {
    let (file, line, _) = whizzler_ir::unpack_loc(head);
    line != 0 && file < files
}

/// The rows `(code offset, packed location)` of a function that starts
/// `base` bytes into the sequence. `head` is the function's own location
/// (its row is at offset 0; no line: none). A location in none of the
/// unit's `files` is no location.
fn line_rows(line: &mut Vec<u8>, seq: &mut Seq, files: u32, base: u64, head: u64, rows: impl Iterator<Item = (u32, u64)>) {
    // Rows written: the first one of the code (the one after the
    // function's own) ends the prologue.
    let mut written = 0u32;
    let body = u32::from(has_valid_header_loc(files, head));
    for (k, (off, loc)) in std::iter::once((0, head)).chain(rows).enumerate() {
        let (f, l, c) = whizzler_ir::unpack_loc(loc);
        if l == 0 || f >= files {
            continue;
        }
        // (The row that ends the prologue is written even where it
        // repeats the function's own: a debugger stops there. The first
        // row of a function is written even where it repeats the last
        // one of the function before it.)
        let prologue_end = k != 0 && written == body;
        if written != 0 && !prologue_end && f + 1 == seq.file && l == seq.ln && c == seq.col {
            continue;
        }
        if f + 1 != seq.file {
            line.push(4); // DW_LNS_set_file
            push_uleb128(line, f as u64 + 1);
            seq.file = f + 1;
        }
        if c != seq.col {
            line.push(5); // DW_LNS_set_column
            push_uleb128(line, c as u64);
            seq.col = c;
        }
        if prologue_end {
            line.push(10); // DW_LNS_set_prologue_end
        }
        written += 1;
        let mut step = l as i64 - seq.ln as i64 - i64::from(LINE_BASE);
        seq.ln = l;
        if !(0..i64::from(LINE_RANGE)).contains(&step) {
            line.push(3); // DW_LNS_advance_line
            push_sleb128(line, step + i64::from(LINE_BASE));
            step = -i64::from(LINE_BASE);
        }
        let step = step as u32;
        let mut pc = (base + u64::from(off)).saturating_sub(seq.at);
        seq.at += pc;
        // The furthest a special opcode advances the address with `step`.
        let reach = u64::from((255 - OPCODE_BASE - step) / LINE_RANGE);
        if pc > reach {
            if (u64::from(CONST_ADD_PC)..=u64::from(CONST_ADD_PC) + reach).contains(&pc) {
                line.push(8); // DW_LNS_const_add_pc
                pc -= u64::from(CONST_ADD_PC);
            } else {
                line.push(2); // DW_LNS_advance_pc
                push_uleb128(line, pc);
                pc = 0;
            }
        }
        line.push((u64::from(OPCODE_BASE + step) + u64::from(LINE_RANGE) * pc) as u8);
    }
}

/// The end of the sequence, `end` bytes from its start.
fn line_end(line: &mut Vec<u8>, seq: &Seq, end: u64) {
    line.push(2);
    push_uleb128(line, end.saturating_sub(seq.at));
    line.extend_from_slice(&[0, 1, 1]); // DW_LNE_end_sequence
}


/// The sequences of `fns`, and where each `DW_LNE_set_address` takes the
/// address of `(symbol, addend)`. `shared`: the functions are at offsets
/// of one symbol, and those that follow each other share a sequence. (A
/// function without a line of its own starts a sequence: its first bytes
/// are then no line, not the last line of the function before it.)
fn line_program(line: &mut Vec<u8>, relocs: &mut Vec<(u64, SymbolId, i64)>, files: u32, fns: &[DebugRange], shared: bool) {
    let mut order: Vec<usize> = (0..fns.len()).collect();
    if shared {
        order.sort_by_key(|&k| fns[k].addend);
    }
    // The open sequence: its symbol and start, its state, and where its
    // last function ends.
    let mut open: Option<(SymbolId, i64, Seq, i64)> = None;
    for k in order {
        let r = &fns[k];
        let head = whizzler_ir::pack_loc(r.func.file, r.func.line, 0);
        let joins = shared
            && has_valid_header_loc(files, head)
            && open.as_ref().is_some_and(|&(sym, _, _, end)| sym == r.sym && r.addend >= end);
        if !joins {
            if let Some((_, start, seq, end)) = open.take() {
                line_end(line, &seq, (end - start) as u64);
            }
            line.extend_from_slice(&[0, 9, 2]); // DW_LNE_set_address
            relocs.push((line.len() as u64, r.sym, r.addend));
            line.extend_from_slice(&[0; 8]);
            open = Some((r.sym, r.addend, Seq::new(), r.addend));
        }
        let (_, start, seq, end) = open.as_mut().unwrap();
        line_rows(line, seq, files, (r.addend - *start) as u64, head, r.rows.iter().copied());
        *end = r.addend + r.size as i64;
    }
    if let Some((_, start, seq, end)) = open {
        line_end(line, &seq, (end - start) as u64);
    }
}

/// `cu_range`: start (symbol and addend) and size of the code all the
/// functions are in, when it is one range (Mach-O: lldb finds the unit of
/// an address by it).
pub(crate) fn emit(
    obj: &mut Object,
    dbg: &DebugInfo,
    fns: &[DebugRange],
    cu_range: Option<(SymbolId, i64, u64)>,
) -> Result<(), ObjectError> {
    if fns.is_empty() {
        return Ok(());
    }
    let macho = obj.format() == BinaryFormat::MachO;
    let section = |obj: &mut Object, name: &str| -> SectionId {
        if macho {
            obj.add_section(b"__DWARF".to_vec(), format!("__debug_{name}").into_bytes(), SectionKind::Debug)
        } else {
            obj.add_section(Vec::new(), format!(".debug_{name}").into_bytes(), SectionKind::Debug)
        }
    };
    let abbrev_sec = section(obj, "abbrev");
    let info_sec = section(obj, "info");
    let line_sec = section(obj, "line");
    let err = |e: object::write::Error| ObjectError(e.to_string());

    // ---- .debug_abbrev
    #[rustfmt::skip]
    let mut abbrev: Vec<u8> = vec![
        // 1: DW_TAG_compile_unit, has children
        1, 0x11, 1,
        0x25, 0x08, // producer, string
        0x13, 0x05, // language, data2
        0x03, 0x08, // name, string
        0x1b, 0x08, // comp_dir, string
        0x10, 0x17, // stmt_list, sec_offset
    ];
    if cu_range.is_some() {
        abbrev.extend_from_slice(&[0x11, 0x01, 0x12, 0x06]); // low_pc, addr; high_pc, data4
    }
    #[rustfmt::skip]
    abbrev.extend_from_slice(&[
        0, 0,
        // 2: DW_TAG_subprogram, no children
        2, 0x2e, 0,
        0x11, 0x01, // low_pc, addr
        0x12, 0x06, // high_pc, data4 (size)
        0x03, 0x08, // name, string
        0x6e, 0x08, // linkage_name, string
        0x3a, 0x0f, // decl_file, udata
        0x3b, 0x0f, // decl_line, udata
        0, 0,
        0,
    ]);
    obj.append_section_data(abbrev_sec, &abbrev, 1);

    // ---- .debug_line
    let line_cap = 64
        + dbg.files.iter().map(|f| f.len() + 4).sum::<usize>()
        + fns.iter().map(|r| 24 + r.rows.len() * 4).sum::<usize>();
    let mut line = Vec::with_capacity(line_cap);
    line.extend_from_slice(&[0; 4]); // unit_length
    line.extend_from_slice(&4u16.to_le_bytes());
    line.extend_from_slice(&[0; 4]); // header_length
    line.extend_from_slice(&[1, 1, 1, LINE_BASE as u8, LINE_RANGE as u8, OPCODE_BASE as u8]);
    line.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    line.push(0); // no include directories: names are relative to comp_dir
    for f in &dbg.files {
        push_cstr(&mut line, f);
        line.extend_from_slice(&[0, 0, 0]);
    }
    line.push(0);
    let header_len = (line.len() - 10) as u32;
    line[6..10].copy_from_slice(&header_len.to_le_bytes());
    let mut line_relocs = Vec::with_capacity(fns.len());
    line_program(&mut line, &mut line_relocs, dbg.files.len() as u32, fns, cu_range.is_some());
    let len = (line.len() - 4) as u32;
    line[0..4].copy_from_slice(&len.to_le_bytes());
    obj.append_section_data(line_sec, &line, 1);
    for (at, sym, addend) in line_relocs {
        obj.add_relocation(line_sec, Relocation { offset: at, symbol: sym, addend, flags: absolute_reloc_flags(64) }).map_err(err)?;
    }

    // ---- .debug_info
    let info_cap = 128
        + dbg.producer.len()
        + dbg.name.len()
        + dbg.comp_dir.len()
        + fns.iter().map(|r| 24 + r.func.name.len() + r.func.linkage_name.len()).sum::<usize>();
    let mut info = Vec::with_capacity(info_cap);
    info.extend_from_slice(&[0; 4]); // unit_length
    info.extend_from_slice(&4u16.to_le_bytes());
    let abbrev_at = info.len() as u64;
    info.extend_from_slice(&[0; 4]); // abbrev offset
    info.push(8); // address size
    info.push(1);
    push_cstr(&mut info, &dbg.producer);
    info.extend_from_slice(&0x1cu16.to_le_bytes()); // DW_LANG_Rust
    push_cstr(&mut info, &dbg.name);
    push_cstr(&mut info, &dbg.comp_dir);
    let stmt_at = info.len() as u64;
    info.extend_from_slice(&[0; 4]);
    let mut info_relocs = Vec::with_capacity(fns.len() + 1);
    if let Some((sym, addend, size)) = cu_range {
        info_relocs.push((info.len() as u64, sym, addend));
        info.extend_from_slice(&[0; 8]);
        info.extend_from_slice(&(size as u32).to_le_bytes());
    }
    for r in fns {
        info.push(2);
        info_relocs.push((info.len() as u64, r.sym, r.addend));
        info.extend_from_slice(&[0; 8]);
        info.extend_from_slice(&(r.size as u32).to_le_bytes());
        push_cstr(&mut info, &r.func.name);
        push_cstr(&mut info, crate::parse_symbol_name(&r.func.linkage_name).0);
        // (0: no file, for an index that is none of the unit's files.)
        push_uleb128(&mut info, if (r.func.file as usize) < dbg.files.len() { r.func.file as u64 + 1 } else { 0 });
        push_uleb128(&mut info, r.func.line as u64);
    }
    info.push(0); // end of the unit's children
    let len = (info.len() - 4) as u32;
    info[0..4].copy_from_slice(&len.to_le_bytes());
    obj.append_section_data(info_sec, &info, 1);
    for (at, sym, addend) in info_relocs {
        obj.add_relocation(info_sec, Relocation { offset: at, symbol: sym, addend, flags: absolute_reloc_flags(64) }).map_err(err)?;
    }
    if !macho {
        // Section offsets are relocated on ELF and COFF (the linker
        // concatenates the sections); Mach-O keeps them as written.
        let a = obj.section_symbol(abbrev_sec);
        let l = obj.section_symbol(line_sec);
        obj.add_relocation(info_sec, Relocation { offset: abbrev_at, symbol: a, addend: 0, flags: absolute_reloc_flags(32) }).map_err(err)?;
        obj.add_relocation(info_sec, Relocation { offset: stmt_at, symbol: l, addend: 0, flags: absolute_reloc_flags(32) }).map_err(err)?;
    }
    Ok(())
}
