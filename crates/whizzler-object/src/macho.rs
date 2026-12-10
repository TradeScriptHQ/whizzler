//! Mach-O (arm64) object writing on top of the `object` crate.

use whizzler_codegen::{ApplePlatform, Arch, CompiledFunction, RelocKind, RelocTarget, Triple, UnwindInfo};
use whizzler_ir::{DataKind, FuncId, Linkage, ModuleDecls, Symbol as IrSymbol};
use object::write::{MachOBuildVersion, Object, Relocation, SectionId, StandardSection, Symbol, SymbolId, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationEncoding, RelocationFlags, RelocationKind, SectionKind, SymbolFlags,
    SymbolKind, SymbolScope, macho,
};
use rustc_hash::FxHashMap;

use crate::fold::{ANON_DATA_PREFIX, content_keys, fold_identical};
use crate::{ObjectError, ObjectOptions};

fn scope_of(l: Linkage) -> (SymbolScope, bool) {
    match l {
        Linkage::Export | Linkage::Import => (SymbolScope::Dynamic, false),
        Linkage::Hidden => (SymbolScope::Linkage, false),
        Linkage::Local => (SymbolScope::Compilation, false),
        Linkage::WeakImport => unreachable!("weak imports require ELF"),
        Linkage::Weak => (SymbolScope::Dynamic, true),
    }
}

/// Mach-O relocation type of an x86-64 relocation kind.
fn x86_reloc_type(kind: RelocKind) -> Option<u8> {
    Some(match kind {
        RelocKind::X86CallPc32 => macho::X86_64_RELOC_BRANCH,
        RelocKind::X86PcRel32 => macho::X86_64_RELOC_SIGNED,
        RelocKind::X86GotPcRel32 => macho::X86_64_RELOC_GOT_LOAD,
        RelocKind::X86TlvPcRel32 => macho::X86_64_RELOC_TLV,
        _ => return None,
    })
}

/// `prefix` and 22 digits of 6 bits: the object's string table is sorted.
fn keyed_name(prefix: &[u8], key: u128) -> Vec<u8> {
    const DIGITS: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    let mut name = Vec::with_capacity(prefix.len() + 22);
    name.extend_from_slice(prefix);
    name.extend((0..22).map(|n| DIGITS[(key >> (6 * n)) as usize & 63]));
    name
}

/// A `#[link_section]` of a data object: `SEG,sect[,type[,attrs[,stub]]]`.
struct SectionSpec {
    segment: Vec<u8>,
    name: Vec<u8>,
    flags: u32,
    zerofill: bool,
}

fn parse_section(spec: &str, data: &str) -> Result<SectionSpec, ObjectError> {
    let err = |msg: String| ObjectError(format!("link_section \"{spec}\" on `{data}`: {msg}"));
    let mut fields = spec.split(',').map(str::trim);
    let segment = fields.next().unwrap_or("");
    let Some(name) = fields.next() else {
        return Err(err("expected `segment,section`".to_string()));
    };
    for (what, s) in [("segment", segment), ("section", name)] {
        if s.is_empty() {
            return Err(err(format!("empty {what} name")));
        }
        if s.len() > 16 {
            return Err(err(format!("{what} name `{s}` is longer than 16 bytes")));
        }
    }
    let ty = fields.next().unwrap_or("");
    let attrs = fields.next().unwrap_or("");
    if fields.next().is_some_and(|s| !s.is_empty()) {
        return Err(err("a stub size is only valid for symbol stub sections, which are not supported".to_string()));
    }
    let ty = match ty {
        "" | "regular" => macho::S_REGULAR,
        "zerofill" => macho::S_ZEROFILL,
        "cstring_literals" => macho::S_CSTRING_LITERALS,
        "mod_init_funcs" => macho::S_MOD_INIT_FUNC_POINTERS,
        t if t.starts_with("thread_local") => {
            return Err(err(format!("section type `{t}` is not supported for statics (use #[thread_local])")));
        }
        t => return Err(err(format!("unknown or unsupported section type `{t}`"))),
    };
    let mut flags = ty;
    for a in attrs.split('+').map(str::trim).filter(|a| !a.is_empty() && *a != "none") {
        flags |= match a {
            "no_dead_strip" => macho::S_ATTR_NO_DEAD_STRIP,
            "live_support" => macho::S_ATTR_LIVE_SUPPORT,
            "pure_instructions" => macho::S_ATTR_PURE_INSTRUCTIONS,
            "some_instructions" => macho::S_ATTR_SOME_INSTRUCTIONS,
            "strip_static_syms" => macho::S_ATTR_STRIP_STATIC_SYMS,
            "no_toc" => macho::S_ATTR_NO_TOC,
            "self_modifying_code" => macho::S_ATTR_SELF_MODIFYING_CODE,
            "debug" => macho::S_ATTR_DEBUG,
            "ext_reloc" => macho::S_ATTR_EXT_RELOC,
            "loc_reloc" => macho::S_ATTR_LOC_RELOC,
            a => return Err(err(format!("unknown section attribute `{a}`"))),
        };
    }
    Ok(SectionSpec {
        segment: segment.as_bytes().to_vec(),
        name: name.as_bytes().to_vec(),
        flags,
        zerofill: ty == macho::S_ZEROFILL,
    })
}

pub(crate) fn write(
    triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    opts: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let x86 = triple.arch == Arch::X86_64;
    let arch = if x86 { Architecture::X86_64 } else { Architecture::Aarch64 };
    let mut obj = Object::new(BinaryFormat::MachO, arch, Endianness::Little);
    obj.set_subsections_via_symbols();
    let mut bv = MachOBuildVersion::default();
    let platform = triple.apple_platform.ok_or_else(|| ObjectError(format!("missing Mach-O platform for {triple}")))?;
    bv.platform = match platform {
        ApplePlatform::MacOS => macho::PLATFORM_MACOS,
        ApplePlatform::MacCatalyst => macho::PLATFORM_MACCATALYST,
        ApplePlatform::IOS => macho::PLATFORM_IOS,
        ApplePlatform::IOSSimulator => macho::PLATFORM_IOSSIMULATOR,
        ApplePlatform::TvOS => macho::PLATFORM_TVOS,
        ApplePlatform::TvOSSimulator => macho::PLATFORM_TVOSSIMULATOR,
        ApplePlatform::VisionOS => macho::PLATFORM_XROS,
        ApplePlatform::VisionOSSimulator => macho::PLATFORM_XROSSIMULATOR,
        ApplePlatform::WatchOS => macho::PLATFORM_WATCHOS,
        ApplePlatform::WatchOSSimulator => macho::PLATFORM_WATCHOSSIMULATOR,
    };
    let (maj, min, patch) = triple.os_version.unwrap_or_else(|| platform.default_version(triple.arch));
    bv.minos = ((maj as u32) << 16) | ((min as u32) << 8) | patch as u32;
    // Relocatable objects do not use an SDK. ld records its SDK at final link.
    bv.sdk = 0;
    obj.set_macho_build_version(bv);

    let text = obj.section_id(StandardSection::Text);

    // Function symbols.
    let mut defined = vec![false; decls.funcs.len()];
    for (id, _) in funcs {
        if defined[id.index()] {
            return Err(ObjectError(format!("function {} compiled twice", decls.func(*id).name)));
        }
        defined[id.index()] = true;
    }
    let (fcanon, dcanon) = fold_identical(decls, funcs, opts.fold_identical);
    let local_names = crate::local_names::local_names(decls, funcs, &fcanon);
    // A folded local function has no symbol of its own: references go to
    // its representative. Other folded functions are aliases of it.
    let mut folded_local = vec![FuncId::INVALID; decls.funcs.len()];
    for (k, (id, _)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 && decls.func(*id).linkage == Linkage::Local {
            folded_local[id.index()] = funcs[fcanon[k] as usize].0;
        }
    }
    // What a relocation of this object names. A declaration nothing here
    // refers to gets no undefined symbol: the linker would have to look
    // each one up, and a whole program declares every function of every
    // crate (carnet's bench: 340 000 such symbols, 75 MB of names, around
    // 9 500 functions).
    let mut used_f = vec![false; decls.funcs.len()];
    let mut used_d = vec![false; decls.datas.len()];
    // Only implicit runtime references look up their symbol by name.
    let mut runtime_names = FxHashMap::default();
    runtime_names.insert("rust_eh_personality", None);
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        for r in &cf.relocs {
            match r.target {
                RelocTarget::Func(f) => used_f[f.index()] = true,
                RelocTarget::Data(d) => used_d[d.index()] = true,
                RelocTarget::LibCall(call) => {
                    runtime_names.insert(call.symbol_name(), None);
                }
                RelocTarget::WasmStackPointer | RelocTarget::WasmIndirectTable | RelocTarget::WasmType(_) | RelocTarget::WasmUmulhi64 => {}
            }
        }
    }
    for d in decls.datas.iter().filter(|d| d.linkage != Linkage::Import) {
        for r in &d.relocs {
            match r.target {
                IrSymbol::Func(f) => used_f[f.index()] = true,
                IrSymbol::Data(t) => used_d[t.index()] = true,
            }
        }
    }
    if let Some(p) = decls.personality {
        used_f[p.index()] = true;
    }
    let max_name_len = runtime_names.keys().map(|name| name.len()).max().unwrap();
    let mut record_name = |name: &str, sym: SymbolId| {
        if name.len() <= max_name_len && let Some(entry) = runtime_names.get_mut(name) {
            *entry = Some(sym);
        }
    };
    let mut func_syms = Vec::with_capacity(decls.funcs.len());
    for (i, d) in decls.funcs.iter().enumerate() {
        if folded_local[i].is_valid() || !(defined[i] || used_f[i]) {
            func_syms.push(None);
            continue;
        }
        let (scope, weak) = if defined[i] { scope_of(d.linkage) } else { (SymbolScope::Dynamic, false) };
        // ld suffix-compresses the final string table. Put the slow-path
        // marker before the full Mach-O name so its source function can
        // refer to the same string. Keep debug and public names intact.
        let parent = d.name.strip_suffix(".slow").and_then(|p| {
            if defined[i]
                && decls.whole_program
                && decls.debug.is_none()
                && d.linkage == Linkage::Local
                && d.inline == whizzler_ir::InlineHint::Never
            {
                decls.func_by_name(p).filter(|id| defined[id.index()]).map(|id| (p, id))
            } else {
                None
            }
        });
        let symbol_name = local_names.get(&FuncId::new(i)).copied().unwrap_or(&d.name);
        let (raw_symbol_name, verbatim) = crate::parse_symbol_name(symbol_name);
        let linker_private = d.linkage == Linkage::Local
            && decls.debug.is_none()
            && (d.name.starts_with("whizzler.cold.args.") || d.name.starts_with("whizzler.shared."));
        let name = if linker_private || (verbatim && parent.is_none()) {
            Vec::new()
        } else {
            parent.map_or_else(|| raw_symbol_name.as_bytes().to_vec(), |(parent, parent_id)| {
                let parent = local_names.get(&parent_id).copied().unwrap_or(parent);
                let (parent_raw, parent_verbatim) = crate::parse_symbol_name(parent);
                if parent_verbatim {
                    format!("slow.{parent_raw}").into_bytes()
                } else {
                    format!("slow._{parent_raw}").into_bytes()
                }
            })
        };
        let sym = obj.add_symbol(Symbol {
            name,
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        // Compiler-generated forwarding functions need atoms for dead
        // stripping but no additional name in the linked symbol table.
        if linker_private {
            let sname = &mut obj.symbol_mut(sym).name;
            sname.reserve_exact(2 + symbol_name.len());
            sname.extend_from_slice(b"l_");
            sname.extend_from_slice(symbol_name.as_bytes());
        } else if verbatim && parent.is_none() {
            // Verbatim `\x01` symbols bypass `object`'s automatic Mach-O `_` prefix.
            obj.symbol_mut(sym).name = raw_symbol_name.as_bytes().to_vec();
        }
        record_name(&d.name, sym);
        func_syms.push(Some(sym));
    }
    for (i, d) in decls.funcs.iter().enumerate() {
        let rep = folded_local[i];
        if rep.is_valid() {
            let sym = func_syms[rep.index()].expect("representative has a symbol");
            func_syms[i] = Some(sym);
            record_name(&d.name, sym);
        }
    }
    let func_sym = |f: FuncId| func_syms[f.index()].expect("a function that is defined or referenced has a symbol");
    // Data symbols. An anonymous constant with a content key is a weak
    // private-extern definition named after the key: the linker keeps one
    // copy of those of all the objects it links, and the `l` prefix
    // (linker-private) keeps the name out of the linked symbol table.
    let keys = if opts.fold_identical && std::env::var_os("WHIZZLER_NO_CONST_KEYS").is_none() {
        content_keys(decls, &dcanon)
    } else {
        vec![None; decls.datas.len()]
    };
    let mut by_key: FxHashMap<u128, usize> = FxHashMap::with_capacity_and_hasher(decls.datas.len(), Default::default());
    // Not folded, but has the key of an earlier constant.
    let mut same_key = vec![false; decls.datas.len()];
    let mut data_sym: Vec<Option<SymbolId>> = Vec::with_capacity(decls.datas.len());
    for (i, d) in decls.datas.iter().enumerate() {
        if d.linkage == Linkage::Import && !used_d[i] {
            data_sym.push(None);
            continue;
        }
        let folded = dcanon[i] != i as u32;
        let first = if folded { Some(dcanon[i] as usize) } else { keys[i].and_then(|k| by_key.get(&k).copied()) };
        if let Some(first) = first {
            same_key[i] = !folded;
            let sym = data_sym[first];
            if let Some(sym) = sym {
                record_name(&d.name, sym);
            }
            data_sym.push(sym);
            continue;
        }
        let tls = d.kind == DataKind::ThreadLocal;
        let (scope, weak) = if d.linkage == Linkage::Import { (SymbolScope::Dynamic, false) } else { scope_of(d.linkage) };
        // Only shorten names local to this object. The weak content-key
        // names must also coalesce with constants from older objects.
        let local_suffix = if keys[i].is_none()
            && d.section.is_none()
            && d.linkage == Linkage::Local
            && d.kind == DataKind::ReadOnly
            && decls.debug.is_none()
        {
            d.name.strip_prefix(ANON_DATA_PREFIX)
        } else {
            None
        };
        let anon_private = keys[i].is_none()
            && d.section.is_none()
            && !d.used
            && local_suffix.is_none()
            && d.linkage == Linkage::Local
            && d.name.starts_with(ANON_DATA_PREFIX);
        let (raw_data_name, verbatim) = crate::parse_symbol_name(&d.name);
        let sym = obj.add_symbol(Symbol {
            // add_symbol mangles and indexes nonempty names. Skip that work
            // when supplying a linker-private or verbatim `\x01` spelling below.
            name: if keys[i].is_some() || local_suffix.is_some() || anon_private || verbatim {
                Vec::new()
            } else {
                raw_data_name.as_bytes().to_vec()
            },
            value: 0,
            size: 0,
            kind: if tls { SymbolKind::Tls } else { SymbolKind::Data },
            scope,
            weak,
            section: SymbolSection::Undefined,
            flags: if d.used { SymbolFlags::MachO { n_desc: macho::N_NO_DEAD_STRIP } } else { SymbolFlags::None },
        });
        if let Some(k) = keys[i] {
            by_key.insert(k, i);
            let s = obj.symbol_mut(sym);
            s.name = keyed_name(b"l_whizzler.c.", k);
            s.scope = SymbolScope::Linkage;
            s.weak = true;
        } else if let Some(suffix) = local_suffix {
            let name = &mut obj.symbol_mut(sym).name;
            name.reserve_exact(3 + suffix.len());
            name.extend_from_slice(b"lA.");
            name.extend_from_slice(suffix.as_bytes());
        } else if anon_private {
            let name = &mut obj.symbol_mut(sym).name;
            name.reserve_exact(2 + d.name.len());
            name.extend_from_slice(b"l_");
            name.extend_from_slice(d.name.as_bytes());
        } else if verbatim {
            obj.symbol_mut(sym).name = raw_data_name.as_bytes().to_vec();
        }
        record_name(&d.name, sym);
        data_sym.push(Some(sym));
    }
    let data_sym = |d: usize| data_sym[d].expect("a data object that is defined or referenced has a symbol");

    // Named sections (`#[link_section]` on functions or statics, and
    // `__mod_init_func` initializers), keyed by `(segment, section)`.
    let mut named_secs: FxHashMap<(Vec<u8>, Vec<u8>), (SectionId, u32)> = FxHashMap::default();
    let mut get_named_section = |obj: &mut Object<'_>, segment: &[u8], name: &[u8], flags: u32, kind: SectionKind, err_ctx: &str| -> Result<SectionId, ObjectError> {
        let key = (segment.to_vec(), name.to_vec());
        match named_secs.get_mut(&key) {
            Some((sec, existing_flags)) => {
                if (*existing_flags & macho::SECTION_TYPE) != (flags & macho::SECTION_TYPE) {
                    return Err(ObjectError(format!(
                        "{err_ctx}: section {},{} is also requested with a different type",
                        String::from_utf8_lossy(&key.0),
                        String::from_utf8_lossy(&key.1),
                    )));
                }
                let merged = *existing_flags | flags;
                if merged != *existing_flags {
                    *existing_flags = merged;
                    obj.section_mut(*sec).flags = object::SectionFlags::MachO { flags: merged };
                }
                Ok(*sec)
            }
            None => {
                let sec = obj.add_section(key.0.clone(), key.1.clone(), kind);
                obj.section_mut(sec).flags = object::SectionFlags::MachO { flags };
                named_secs.insert(key, (sec, flags));
                Ok(sec)
            }
        }
    };

    // Code. Build the `__text` buffer once with exact pre-sized capacity
    // instead of growing `object`'s internal section buffer incrementally.
    let mut text_cap = 0usize;
    let mut text_align = 4u64;
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] == k as u32 && decls.func(*id).section.is_none() {
            let align = cf.align.max(4) as usize;
            let rem = text_cap % align;
            if rem != 0 {
                text_cap += align - rem;
            }
            text_cap += cf.code.len().max(1);
            text_align = text_align.max(align as u64);
        }
    }
    let mut text_data = Vec::with_capacity(text_cap);
    let mut func_off: Vec<(u64, u64)> = Vec::with_capacity(funcs.len());
    let mut func_sec: Vec<SectionId> = Vec::with_capacity(funcs.len());
    for (k, (id, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            let (off, len) = func_off[fcanon[k] as usize];
            let sec = func_sec[fcanon[k] as usize];
            if !folded_local[id.index()].is_valid() {
                obj.set_symbol_data(func_sym(*id), sec, off, len);
            }
            func_off.push((off, len));
            func_sec.push(sec);
            continue;
        }
        let align = cf.align.max(4) as usize;
        if let Some(spec) = decls.func(*id).section.as_deref() {
            let parsed = parse_section(spec, &decls.func(*id).name)?;
            if parsed.zerofill {
                return Err(ObjectError(format!("link_section \"{spec}\" on `{}`: a zerofill section cannot hold code", decls.func(*id).name)));
            }
            let flags = parsed.flags | macho::S_ATTR_PURE_INSTRUCTIONS | macho::S_ATTR_SOME_INSTRUCTIONS;
            let sec = get_named_section(
                &mut obj,
                &parsed.segment,
                &parsed.name,
                flags,
                SectionKind::Text,
                &format!("link_section \"{spec}\" on `{}`", decls.func(*id).name),
            )?;
            let code_slice: &[u8] = if cf.code.is_empty() { &[0] } else { &cf.code };
            let off = obj.add_symbol_data(func_sym(*id), sec, code_slice, align as u64);
            func_off.push((off, cf.code.len() as u64));
            func_sec.push(sec);
            continue;
        }
        let rem = text_data.len() % align;
        if rem != 0 {
            text_data.resize(text_data.len() + (align - rem), 0);
        }
        let off = text_data.len() as u64;
        // Each symbol needs a distinct subsection, even with no instructions.
        let len = cf.code.len().max(1);
        text_data.extend_from_slice(&cf.code);
        text_data.resize(off as usize + len, 0);
        obj.set_symbol_data(func_sym(*id), text, off, len as u64);
        func_off.push((off, cf.code.len() as u64));
        func_sec.push(text);
    }
    if !text_data.is_empty() {
        obj.set_section_data(text, text_data, text_align);
    }

    // Data contents.
    let mut data_off: Vec<Option<(SectionId, u64)>> = vec![None; decls.datas.len()];
    // Constants without relocations (`__TEXT,__const`) go by decreasing
    // alignment: no padding between a string and the table after it.
    let mut order: Vec<usize> = (0..decls.datas.len()).collect();
    order.sort_by_key(|&i| {
        let d = &decls.datas[i];
        std::cmp::Reverse(if d.kind == DataKind::ReadOnly && d.relocs.is_empty() { d.align.max(1) } else { u32::MAX })
    });
    // Each alignment has a `__TEXT,__const` section of its own (the
    // linker concatenates the sections of that name, in this order). The
    // linker keeps an atom at its address modulo the alignment of its
    // section: with one section, of alignment 16 as soon as one constant
    // needs it, each run of strings the linker removed (dead, or merged
    // with another object's copy) left up to 15 bytes of padding before
    // the next string.
    let mut const_secs: Vec<(u64, SectionId)> = Vec::new();
    for i in order {
        let d = &decls.datas[i];
        if d.linkage == Linkage::Import || dcanon[i] != i as u32 || same_key[i] {
            continue;
        }
        let align = d.align.max(1) as u64;
        let all_zero = d.relocs.is_empty() && d.bytes.iter().all(|&b| b == 0);
        if let Some(spec) = &d.section {
            if d.kind == DataKind::ThreadLocal || d.kind.is_macho_initializer() {
                return Err(ObjectError(format!("link_section \"{spec}\" on `{}`: not supported for a {} object", d.name, d.kind.name())));
            }
            let parsed = parse_section(spec, &d.name)?;
            let flags = parsed.flags | if d.used { macho::S_ATTR_NO_DEAD_STRIP } else { 0 };
            let kind = if parsed.zerofill {
                SectionKind::UninitializedData
            } else if parsed.segment == b"__TEXT" {
                SectionKind::ReadOnlyData
            } else {
                SectionKind::Data
            };
            let sec = get_named_section(
                &mut obj,
                &parsed.segment,
                &parsed.name,
                flags,
                kind,
                &format!("link_section \"{spec}\" on `{}`", d.name),
            )?;
            let off = if parsed.zerofill {
                if !all_zero {
                    return Err(ObjectError(format!("link_section \"{spec}\" on `{}`: a zerofill section cannot hold initialized data or relocations", d.name)));
                }
                obj.add_symbol_bss(data_sym(i), sec, d.bytes.len() as u64, align)
            } else {
                obj.add_symbol_data(data_sym(i), sec, &d.bytes, align)
            };
            data_off[i] = Some((sec, off));
            continue;
        }
        let sec = match d.kind {
            DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => {
                let segment: &[u8] = if d.kind == DataKind::MachOConstInitFuncs {
                    b"__DATA_CONST"
                } else {
                    b"__DATA"
                };
                let sec = get_named_section(
                    &mut obj,
                    segment,
                    b"__mod_init_func",
                    macho::S_MOD_INIT_FUNC_POINTERS,
                    SectionKind::Data,
                    &format!("link_section on `{}`", d.name),
                )?;
                let off = obj.add_symbol_data(data_sym(i), sec, &d.bytes, align);
                data_off[i] = Some((sec, off));
                continue;
            }
            DataKind::ReadOnly if d.relocs.is_empty() => StandardSection::ReadOnlyData,
            DataKind::ReadOnly => StandardSection::ReadOnlyDataWithRel,
            DataKind::Writable => StandardSection::Data,
            DataKind::Zeroed => StandardSection::UninitializedData,
            DataKind::ThreadLocal if all_zero => StandardSection::UninitializedTls,
            DataKind::ThreadLocal => StandardSection::Tls,
        };
        let sec_id = if sec == StandardSection::ReadOnlyData {
            match const_secs.iter().find(|s| s.0 == align) {
                Some(s) => s.1,
                None => {
                    let id = obj.add_section(b"__TEXT".to_vec(), b"__const".to_vec(), SectionKind::ReadOnlyData);
                    const_secs.push((align, id));
                    id
                }
            }
        } else {
            obj.section_id(sec)
        };
        let off = if matches!(sec, StandardSection::UninitializedData | StandardSection::UninitializedTls) {
            obj.add_symbol_bss(data_sym(i), sec_id, d.bytes.len() as u64, align)
        } else {
            obj.add_symbol_data(data_sym(i), sec_id, &d.bytes, align)
        };
        data_off[i] = Some((sec_id, off));
    }

    // Library-call symbols (memcpy, __udivti3, ...), shared with
    // same-named declarations.
    let mut sym_for = |obj: &mut Object<'_>, t: RelocTarget| -> SymbolId {
        match t {
            RelocTarget::Func(f) => func_sym(f),
            RelocTarget::Data(d) => data_sym(d.index()),
            RelocTarget::LibCall(lc) => {
                let n = lc.symbol_name();
                *runtime_names.get_mut(n).unwrap().get_or_insert_with(|| {
                    obj.add_symbol(Symbol {
                        name: n.as_bytes().to_vec(),
                        value: 0,
                        size: 0,
                        kind: SymbolKind::Text,
                        scope: SymbolScope::Dynamic,
                        weak: false,
                        section: SymbolSection::Undefined,
                        flags: SymbolFlags::None,
                    })
                })
            }
            RelocTarget::WasmStackPointer | RelocTarget::WasmIndirectTable | RelocTarget::WasmType(_) | RelocTarget::WasmUmulhi64 => {
                unreachable!("Wasm relocation target in Mach-O writer")
            }
        }
    };

    // Code relocations.
    for (k, (_, cf)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        let sec = func_sec[k];
        let base = func_off[k].0;
        for r in &cf.relocs {
            let symbol = sym_for(&mut obj, r.target);
            if let Some(r_type) = x86_reloc_type(r.kind) {
                // RIP-relative 32-bit field ending the instruction: the
                // addend is relative to the end of the field.
                obj.add_relocation(
                    sec,
                    Relocation {
                        offset: base + r.offset as u64,
                        symbol,
                        addend: r.addend - 4,
                        flags: RelocationFlags::MachO { r_type, r_pcrel: true, r_length: 2 },
                    },
                )
                .map_err(|e| ObjectError(e.to_string()))?;
                continue;
            }
            let (r_type, r_pcrel) = match r.kind {
                RelocKind::Arm64Call26 => (macho::ARM64_RELOC_BRANCH26, true),
                RelocKind::Arm64Page21 => (macho::ARM64_RELOC_PAGE21, true),
                RelocKind::Arm64PageOff12 => (macho::ARM64_RELOC_PAGEOFF12, false),
                RelocKind::Arm64GotPage21 => (macho::ARM64_RELOC_GOT_LOAD_PAGE21, true),
                RelocKind::Arm64GotPageOff12 => (macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12, false),
                RelocKind::Arm64TlvPage21 => (macho::ARM64_RELOC_TLVP_LOAD_PAGE21, true),
                RelocKind::Arm64TlvPageOff12 => (macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, false),
                RelocKind::Abs64 => (macho::ARM64_RELOC_UNSIGNED, false),
                k => return Err(ObjectError(format!("relocation {k:?} in an arm64 object"))),
            };
            let r_length = if r.kind == RelocKind::Abs64 { 3 } else { 2 };
            if r.addend != 0
                && !matches!(r.kind, RelocKind::Arm64Call26 | RelocKind::Arm64Page21 | RelocKind::Arm64PageOff12)
            {
                return Err(ObjectError(format!("addend not supported on {:?}", r.kind)));
            }
            obj.add_relocation(
                sec,
                Relocation {
                    offset: base + r.offset as u64,
                    symbol,
                    addend: r.addend,
                    flags: RelocationFlags::MachO { r_type, r_pcrel, r_length },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Data relocations.
    for (i, d) in decls.datas.iter().enumerate() {
        let Some((sec, off)) = data_off[i] else { continue };
        for r in &d.relocs {
            let symbol = match r.target {
                IrSymbol::Func(f) => func_sym(f),
                IrSymbol::Data(t) => data_sym(t.index()),
            };
            obj.add_relocation(
                sec,
                Relocation {
                    offset: off + r.offset as u64,
                    symbol,
                    addend: r.addend,
                    flags: RelocationFlags::Generic {
                        kind: RelocationKind::Absolute,
                        encoding: RelocationEncoding::Generic,
                        size: 64,
                    },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    // Compact unwind.
    if opts.unwind_info && !funcs.is_empty() {
        let cu = obj.add_section(b"__LD".to_vec(), b"__compact_unwind".to_vec(), SectionKind::Debug);
        let text_sym = obj.section_symbol(text);
        // Functions with landing pads: their LSDAs go to
        // `__TEXT,__gcc_except_tab`, and the unwind entry names the
        // personality routine and the LSDA.
        const UNWIND_HAS_LSDA: u32 = 0x4000_0000;
        let mut lsda_relocs: Vec<(u64, usize)> = Vec::new();
        let mut personality_relocs: Vec<u64> = Vec::new();
        let mut data = Vec::with_capacity(funcs.len() * 32);
        let mut relocs = Vec::with_capacity(funcs.len());
        for (k, (id, cf)) in funcs.iter().enumerate() {
            if fcanon[k] != k as u32 {
                continue;
            }
            let UnwindInfo::CompactUnwind(mut enc) = cf.unwind else { continue };
            let (off, len) = func_off[k];
            // Mach-O section-symbol relocations store an object-wide address
            // (section_addr + off), whereas `object` writes the addend as-is.
            // `__text` always starts at address 0, so a section relocation
            // works there; custom `#[link_section]` sections do not, so target
            // the function's own symbol with addend 0 instead.
            let (symbol, addend) = if func_sec[k] == text {
                (text_sym, off as i64)
            } else {
                (func_sym(*id), 0)
            };
            relocs.push((data.len() as u64, symbol, addend));
            if !cf.lsda.is_empty() {
                enc |= UNWIND_HAS_LSDA;
                personality_relocs.push(data.len() as u64 + 16);
                lsda_relocs.push((data.len() as u64 + 24, k));
            }
            data.extend_from_slice(&0u64.to_le_bytes());
            data.extend_from_slice(&(len as u32).to_le_bytes());
            data.extend_from_slice(&enc.to_le_bytes());
            data.extend_from_slice(&0u64.to_le_bytes());
            data.extend_from_slice(&0u64.to_le_bytes());
        }
        obj.set_section_data(cu, data, 8);
        if !lsda_relocs.is_empty() {
            let et = obj.add_section(b"__TEXT".to_vec(), b"__gcc_except_tab".to_vec(), SectionKind::ReadOnlyData);
            let personality = match decls.personality {
                Some(p) => func_sym(p),
                None => match runtime_names["rust_eh_personality"] {
                    Some(s) => s,
                    None => obj.add_symbol(Symbol {
                        name: b"rust_eh_personality".to_vec(),
                        value: 0,
                        size: 0,
                        kind: SymbolKind::Text,
                        scope: SymbolScope::Dynamic,
                        weak: false,
                        section: SymbolSection::Undefined,
                        flags: SymbolFlags::None,
                    }),
                },
            };
            let abs = RelocationFlags::Generic {
                kind: RelocationKind::Absolute,
                encoding: RelocationEncoding::Generic,
                size: 64,
            };
            // Call-site and landing-pad offsets are relative to each function.
            // Equal tables can use one atom even when their functions differ.
            let keyed = opts.fold_identical && std::env::var_os("WHIZZLER_NO_LSDA_KEYS").is_none();
            let mut tables = FxHashMap::with_capacity_and_hasher(lsda_relocs.len(), Default::default());
            for (at, k) in lsda_relocs {
                let table = funcs[k].1.lsda.as_slice();
                // The tables have no relocations: another object's table
                // with the same bytes is the same table.
                let sym = *tables.entry(table).or_insert_with(|| {
                    let sym = obj.add_symbol(Symbol {
                        name: Vec::new(),
                        value: 0,
                        size: 0,
                        kind: SymbolKind::Data,
                        scope: SymbolScope::Compilation,
                        weak: false,
                        section: SymbolSection::Undefined,
                        flags: SymbolFlags::None,
                    });
                    // Linker-private: not in the linked symbol table.
                    let s = obj.symbol_mut(sym);
                    if keyed {
                        s.name = keyed_name(b"l_whizzler.e.", crate::fold::bytes_key(table));
                        s.scope = SymbolScope::Linkage;
                        s.weak = true;
                    } else {
                        s.name = format!("lGCC_except_table{k}").into_bytes();
                    }
                    obj.add_symbol_data(sym, et, table, crate::lsda_align(table));
                    sym
                });
                obj.add_relocation(cu, Relocation { offset: at, symbol: sym, addend: 0, flags: abs })
                    .map_err(|e| ObjectError(e.to_string()))?;
            }
            for at in personality_relocs {
                obj.add_relocation(cu, Relocation { offset: at, symbol: personality, addend: 0, flags: abs })
                    .map_err(|e| ObjectError(e.to_string()))?;
            }
        }
        for (at, symbol, addend) in relocs {
            obj.add_relocation(
                cu,
                Relocation {
                    offset: at,
                    symbol,
                    addend,
                    flags: RelocationFlags::Generic {
                        kind: RelocationKind::Absolute,
                        encoding: RelocationEncoding::Generic,
                        size: 64,
                    },
                },
            )
            .map_err(|e| ObjectError(e.to_string()))?;
        }
    }

    if let Some(dbg) = &decls.debug {
        let dbg_text = obj.section_symbol(text);
        let mut at: FxHashMap<FuncId, usize> = FxHashMap::with_capacity_and_hasher(funcs.len(), Default::default());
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
                let (sym, addend) = if func_sec[k] == text {
                    (dbg_text, func_off[k].0 as i64)
                } else {
                    (func_sym(f.func), 0)
                };
                Some(crate::dwarf::DebugRange { sym, addend, size: funcs[k].1.code.len() as u64, func: f, rows: &funcs[k].1.lines })
            })
            .collect();
        let text_ranges = ranges.iter().filter(|r| r.sym == dbg_text);
        let lo = text_ranges.clone().map(|r| r.addend).min().unwrap_or(0);
        let hi = text_ranges.map(|r| r.addend + r.size as i64).max().unwrap_or(0);
        crate::dwarf::emit(&mut obj, dbg, &ranges, Some((dbg_text, lo, (hi - lo) as u64)))?;
    }

    obj.write().map_err(|e| ObjectError(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget};
    use whizzler_ir::{DebugFunc, DebugInfo, FuncDecl, InlineHint, Signature};

    fn make_func(name: &str, section: Option<&str>) -> FuncDecl {
        FuncDecl {
            name: name.to_string(),
            sig: Signature::default(),
            linkage: Linkage::Export,
            inline: InlineHint::None,
            cold: false,
            noreturn: false,
            nounwind: false,
            drop_glue: false,
            wasm_import: None,
            section: section.map(str::to_string),
        }
    }

    fn make_compiled(code: &[u8]) -> CompiledFunction {
        CompiledFunction {
            code: code.to_vec(),
            align: 4,
            unwind: UnwindInfo::CompactUnwind(0x0200_0000),
            ..CompiledFunction::default()
        }
    }

    #[test]
    fn custom_link_section_unwind_and_debug_use_function_symbols() {
        let triple = Triple::parse("aarch64-apple-darwin").unwrap();
        let mut decls = ModuleDecls::default();
        decls.funcs.push(make_func("normal_fn", None));
        decls.funcs.push(make_func("startup_first", Some("__TEXT,__text_startup")));
        decls.funcs.push(make_func("startup_second", Some("__TEXT,__text_startup")));
        decls.debug = Some(Box::new(DebugInfo {
            producer: "whizzler".into(),
            name: "test.rs".into(),
            comp_dir: "/tmp".into(),
            files: vec!["test.rs".into()],
            funcs: vec![
                DebugFunc { func: FuncId::new(0), name: "normal_fn".into(), linkage_name: "normal_fn".into(), file: 0, line: 1 },
                DebugFunc { func: FuncId::new(1), name: "startup_first".into(), linkage_name: "startup_first".into(), file: 0, line: 2 },
                DebugFunc { func: FuncId::new(2), name: "startup_second".into(), linkage_name: "startup_second".into(), file: 0, line: 3 },
            ],
        }));

        let funcs = vec![
            (FuncId::new(0), make_compiled(&[0xc0, 0x03, 0x5f, 0xd6])),
            (FuncId::new(1), make_compiled(&[0x1f, 0x20, 0x03, 0xd5, 0xc0, 0x03, 0x5f, 0xd6])),
            (FuncId::new(2), make_compiled(&[0x1f, 0x20, 0x03, 0xd5, 0x1f, 0x20, 0x03, 0xd5, 0xc0, 0x03, 0x5f, 0xd6])),
        ];
        let opts = ObjectOptions { unwind_info: true, fold_identical: false };
        let bytes = write(&triple, &decls, &funcs, &opts).unwrap();
        let parsed = object::File::parse(&*bytes).unwrap();

        let startup_sec = parsed.section_by_name("__text_startup").expect("__text_startup section");
        assert!(startup_sec.address() > 0, "__text_startup must have non-zero section address");

        // Compact unwind: custom-section functions must target their own symbol with addend 0,
        // never a section relocation into `__text_startup`.
        let cu = parsed.section_by_name("__compact_unwind").expect("__compact_unwind section");
        let mut cu_syms = Vec::new();
        for (_, rel) in cu.relocations() {
            match rel.target() {
                RelocationTarget::Section(sec_idx) => {
                    assert_ne!(sec_idx, startup_sec.index(), "__compact_unwind must not use section relocation for __text_startup");
                }
                RelocationTarget::Symbol(sym_idx) => {
                    let name = parsed.symbol_by_index(sym_idx).unwrap().name().unwrap().to_string();
                    assert_eq!(rel.addend(), 0, "symbol relocation for {name} must have addend 0");
                    cu_syms.push(name);
                }
                other => panic!("unexpected relocation target: {other:?}"),
            }
        }
        cu_syms.sort();
        assert_eq!(cu_syms, vec!["_startup_first", "_startup_second"]);

        // DWARF debug_info and debug_line must likewise target the function symbols, not __text_startup.
        for sec_name in ["__debug_info", "__debug_line"] {
            let sec = parsed.section_by_name(sec_name).unwrap_or_else(|| panic!("missing {sec_name}"));
            let mut dbg_syms = Vec::new();
            for (_, rel) in sec.relocations() {
                match rel.target() {
                    RelocationTarget::Section(sec_idx) => {
                        assert_ne!(sec_idx, startup_sec.index(), "{sec_name} must not use section relocation for __text_startup");
                    }
                    RelocationTarget::Symbol(sym_idx) => {
                        let name = parsed.symbol_by_index(sym_idx).unwrap().name().unwrap().to_string();
                        assert_eq!(rel.addend(), 0, "{sec_name} symbol relocation for {name} must have addend 0");
                        dbg_syms.push(name);
                    }
                    other => panic!("unexpected relocation target in {sec_name}: {other:?}"),
                }
            }
            dbg_syms.sort();
            assert_eq!(dbg_syms, vec!["_startup_first", "_startup_second"], "{sec_name} relocations");
        }
    }
}
