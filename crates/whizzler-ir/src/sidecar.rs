//! Lossless storage for whole-program IR bodies (both legacy text and
//! binary `whizzler-lto 3`). The header and symbol names stay readable without
//! inflating the body (including on cache hits).

use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use bincode::Options;

use crate::{BitSet, DataId, FuncId, Function, InstData, Module, ModuleDecls, Symbol, ValueDef, ValueList};

const TAG: &[u8] = b"\xffLZ4";
// LZ4 blocks have an external size. Bound each allocation made from disk
// data. Larger modules can always use the original text representation.
const MAX_BODY: usize = 64 << 20;
const MIN_BODY: usize = 16 << 10;
const CHUNKED: &[u8] = b"\xffLZB";
const RAW: &[u8] = b"\xffRAW";
const CHUNK: usize = 1 << 20;
const MAX_CHUNKED: usize = 256 << 20;

fn write_chunks(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    out.write_all(CHUNKED)?;
    out.write_all(&(bytes.len() as u32).to_le_bytes())?;
    let mut buffer = vec![0; lz4_flex::block::get_maximum_output_size(CHUNK)];
    for chunk in bytes.chunks(CHUNK) {
        let len = lz4_flex::block::compress_into(chunk, &mut buffer).map_err(io::Error::other)?;
        let payload = if len < chunk.len() { &buffer[..len] } else { chunk };
        out.write_all(&(payload.len() as u32).to_le_bytes())?;
        out.write_all(payload)?;
    }
    Ok(())
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid whizzler IR sidecar")
}

fn read_size(input: &mut &[u8]) -> io::Result<usize> {
    let (size, rest) = input.split_first_chunk::<4>().ok_or_else(invalid)?;
    *input = rest;
    Ok(u32::from_le_bytes(*size) as usize)
}

fn read_chunks(header: &[u8], mut input: &[u8]) -> io::Result<Vec<u8>> {
    let size = read_size(&mut input)?;
    if size > MAX_CHUNKED || size > input.len().saturating_mul(255) {
        return Err(invalid());
    }
    let mut text = Vec::with_capacity(header.len().checked_add(size).ok_or_else(invalid)?);
    text.extend_from_slice(header);
    let mut remaining = size;
    while remaining > 0 {
        let chunk = remaining.min(CHUNK);
        let packed = read_size(&mut input)?;
        let (block, rest) = input.split_at_checked(packed).ok_or_else(invalid)?;
        input = rest;
        if packed == chunk {
            text.extend_from_slice(block);
        } else {
            if packed > chunk || chunk > packed.saturating_mul(255) {
                return Err(invalid());
            }
            let start = text.len();
            text.resize(start + chunk, 0);
            if lz4_flex::block::decompress_into(block, &mut text[start..]).map_err(|_| invalid())? != chunk {
                return Err(invalid());
            }
        }
        remaining -= chunk;
    }
    if !input.is_empty() {
        return Err(invalid());
    }
    Ok(text)
}

/// Write a binary payload, always prefixed with a `0xff` marker (`\xffLZ4`,
/// `\xffLZB`, or `\xffRAW`) so `decode` locates the exact boundary after the
/// UTF-8 header and name lines even if the payload contains `0xff` bytes.
pub fn write_binary_body(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    write_raw_body(out, bytes, true)
}

/// Like [`write_binary_body`], compressing directly into `out` to avoid an
/// intermediate compressed buffer copy on the common LZ4 path.
pub fn append_binary_body(out: &mut Vec<u8>, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_BODY && bytes.len() <= MAX_CHUNKED {
        return write_chunks(out, bytes);
    }
    if (MIN_BODY..=MAX_BODY).contains(&bytes.len()) {
        let base = out.len();
        let max_out = lz4_flex::block::get_maximum_output_size(bytes.len());
        out.reserve(TAG.len() + 4 + max_out);
        out.extend_from_slice(TAG);
        out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        let data_start = out.len();
        out.resize(data_start + max_out, 0);
        let compressed_len = lz4_flex::block::compress_into(bytes, &mut out[data_start..]).map_err(io::Error::other)?;
        if TAG.len() + 4 + compressed_len < bytes.len() {
            out.truncate(data_start + compressed_len);
            return Ok(());
        }
        out.truncate(base);
    }
    out.extend_from_slice(RAW);
    out.extend_from_slice(bytes);
    Ok(())
}

fn write_raw_body(out: &mut impl Write, bytes: &[u8], tag_raw: bool) -> io::Result<()> {
    if bytes.len() > MAX_BODY && bytes.len() <= MAX_CHUNKED {
        return write_chunks(out, bytes);
    }
    if (MIN_BODY..=MAX_BODY).contains(&bytes.len()) {
        let block = lz4_flex::block::compress_prepend_size(bytes);
        if block.len() + TAG.len() < bytes.len() {
            out.write_all(TAG)?;
            return out.write_all(&block);
        }
    }
    if tag_raw {
        out.write_all(RAW)?;
    }
    out.write_all(bytes)
}

/// Return the original header, names and IR for raw text, raw binary, and
/// either LZ4 encoding.
pub fn decode(data: Vec<u8>) -> io::Result<Vec<u8>> {
    decode_split(data).map(|(bytes, _)| bytes)
}

/// Like [`decode`], also returning the byte offset where the decoded body
/// begins (immediately after the header and symbol name lines).
pub fn decode_split(data: Vec<u8>) -> io::Result<(Vec<u8>, usize)> {
    let binary = data.starts_with(b"whizzler-lto 3 ") || data.starts_with(b"whizzler-lto 5 ");
    // 0xff cannot occur in the UTF-8 header or symbol names.
    let Some(i) = data.iter().position(|&b| b == 0xff) else {
        return if binary { Err(invalid()) } else { Ok((data, 0)) };
    };
    if i == 0 || data[i - 1] != b'\n' {
        return Err(invalid());
    }
    if binary {
        let prefix = std::str::from_utf8(&data[..i]).map_err(|_| invalid())?;
        let (header, names) = prefix.split_once('\n').ok_or_else(invalid)?;
        let mut counts = header.split_ascii_whitespace().skip(2);
        let mut count = || counts.next().and_then(|n| n.parse::<usize>().ok()).ok_or_else(invalid);
        let expected = count()?.checked_add(count()?).ok_or_else(invalid)?;
        if names.bytes().filter(|&b| b == b'\n').count() != expected {
            return Err(invalid());
        }
    }
    if let Some(raw) = data[i..].strip_prefix(RAW) {
        let mut out = Vec::with_capacity(i + raw.len());
        out.extend_from_slice(&data[..i]);
        out.extend_from_slice(raw);
        return Ok((out, i));
    }
    if let Some(blocks) = data[i..].strip_prefix(CHUNKED) {
        return Ok((read_chunks(&data[..i], blocks)?, i));
    }
    let block = data[i..].strip_prefix(TAG).ok_or_else(invalid)?;
    let (size, body) = lz4_flex::block::uncompressed_size(block).map_err(|_| invalid())?;
    if size > MAX_BODY || size > body.len().saturating_mul(255) {
        return Err(invalid());
    }
    let mut text = data[..i].to_vec();
    text.resize(i.checked_add(size).ok_or_else(invalid)?, 0);
    let written = lz4_flex::block::decompress_into(body, &mut text[i..]).map_err(|_| invalid())?;
    if written != size {
        return Err(invalid());
    }
    Ok((text, i))
}

/// Index entry for one defined function in a binary `whizzler-lto 3` module.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct BinFuncEntry {
    pub id: FuncId,
    pub func_refs: Vec<FuncId>,
    pub data_refs: Vec<DataId>,
    pub offset: u32,
    pub len: u32,
}

/// Header section of a binary `whizzler-lto 3` module: declarations plus
/// per-function symbol references and byte ranges into the body blob.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BinIndex {
    pub decls: ModuleDecls,
    pub funcs: Vec<BinFuncEntry>,
}

#[derive(serde::Serialize)]
struct BinIndexRef<'a> {
    decls: &'a ModuleDecls,
    funcs: &'a [BinFuncEntry],
}

fn collect_body_refs(f: &Function) -> (Vec<FuncId>, Vec<DataId>) {
    let mut func_refs = Vec::new();
    let mut data_refs = Vec::new();
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::Call { callee, .. } => func_refs.push(callee),
            InstData::SymbolAddr { sym: Symbol::Func(id), .. } => func_refs.push(id),
            InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => data_refs.push(id),
            _ => {}
        }
    }
    func_refs.sort_unstable();
    func_refs.dedup();
    data_refs.sort_unstable();
    data_refs.dedup();
    (func_refs, data_refs)
}

fn decode_binary<T: serde::de::DeserializeOwned>(mut bytes: &[u8]) -> io::Result<T> {
    let len = bytes.len() as u64;
    // In bincode 1.3 the slice-based deserialize ignores the byte limit.
    let value = bincode::DefaultOptions::new()
        .with_limit(len.min(MAX_CHUNKED as u64))
        .deserialize_from(&mut bytes)
        .map_err(|_| invalid())?;
    if !bytes.is_empty() {
        return Err(invalid());
    }
    Ok(value)
}

fn body_range(entry: &BinFuncEntry) -> io::Result<std::ops::Range<usize>> {
    let start = entry.offset as usize;
    let end = start.checked_add(entry.len as usize).ok_or_else(invalid)?;
    Ok(start..end)
}

/// Decode and validate the index before any bodies are deserialized.
pub fn decode_binary_index(payload: &[u8]) -> io::Result<(BinIndex, &[u8])> {
    let (len_bytes, rest) = payload.split_first_chunk::<4>().ok_or_else(invalid)?;
    let index_len = u32::from_le_bytes(*len_bytes) as usize;
    let (index_slice, bodies) = rest.split_at_checked(index_len).ok_or_else(invalid)?;
    let index: BinIndex = decode_binary(index_slice)?;
    let decls = &index.decls;
    let func_in_bounds = |id: FuncId| id.index() < decls.funcs.len();
    let data_in_bounds = |id: DataId| id.index() < decls.datas.len();
    if crate::verify::check_decls(decls).is_err()
        || decls.personality.is_some_and(|id| !func_in_bounds(id))
        || decls.debug.as_ref().is_some_and(|d| d.funcs.iter().any(|f| !func_in_bounds(f.func)))
        || decls.datas.iter().flat_map(|d| &d.relocs).any(|r| match r.target {
            Symbol::Func(id) => !func_in_bounds(id),
            Symbol::Data(id) => !data_in_bounds(id),
        })
    {
        return Err(invalid());
    }

    let mut seen = BitSet::new(decls.funcs.len());
    let mut end = 0;
    for entry in &index.funcs {
        let range = body_range(entry)?;
        // Both writers pack the bodies consecutively in index order.
        if range.start != end || range.is_empty() || range.end > bodies.len()
            || !func_in_bounds(entry.id) || !seen.insert(entry.id.index())
            || !entry.func_refs.iter().copied().all(func_in_bounds)
            || !entry.data_refs.iter().copied().all(data_in_bounds)
        {
            return Err(invalid());
        }
        end = range.end;
    }
    if end != bodies.len() {
        return Err(invalid());
    }
    Ok((index, bodies))
}

fn decode_binary_func(bodies: &[u8], entry: &BinFuncEntry, decls: &ModuleDecls) -> io::Result<Function> {
    let slice = bodies.get(body_range(entry)?).ok_or_else(invalid)?;
    let body: Function = decode_binary(slice)?;
    let decl = decls.funcs.get(entry.id.index()).ok_or_else(invalid)?;
    if body.name != decl.name || body.sig != decl.sig || body.layout.is_empty()
        || body.insts.len() != body.results.len()
        // bincode restores any index: every later reader trusts them.
        || crate::verify::check_indices(&body, Some(decls)).is_err()
    {
        return Err(invalid());
    }
    let mut blocks = BitSet::new(body.blocks.len());
    let mut insts = BitSet::new(body.insts.len());
    for block in &body.layout {
        let data = body.blocks.get(block.index()).ok_or_else(invalid)?;
        if !blocks.insert(block.index()) {
            return Err(invalid());
        }
        for inst in &data.insts {
            if inst.index() >= body.insts.len() || !insts.insert(inst.index()) {
                return Err(invalid());
            }
        }
    }
    // A tampered summary can otherwise hide references during dependency pruning.
    let (func_refs, data_refs) = collect_body_refs(&body);
    if func_refs != entry.func_refs || data_refs != entry.data_refs {
        return Err(invalid());
    }
    Ok(body)
}

/// Build a pruned payload containing only entries where `keep[i]` is true.
/// Check the complete payload size before allocating or copying any body bytes.
pub fn encode_pruned_binary(
    decls: &ModuleDecls,
    funcs: &[BinFuncEntry],
    bodies: &[u8],
    keep: &[bool],
    max_bytes: usize,
) -> io::Result<Vec<u8>> {
    if funcs.len() != keep.len() {
        return Err(invalid());
    }
    let mut entries = Vec::new();
    let mut total_bodies = 0usize;
    for (entry, &live) in funcs.iter().zip(keep) {
        if live {
            let offset = u32::try_from(total_bodies).map_err(|_| invalid())?;
            total_bodies = total_bodies.checked_add(entry.len as usize).ok_or_else(invalid)?;
            if total_bodies > max_bytes || body_range(entry)?.end > bodies.len() {
                return Err(invalid());
            }
            entries.push(BinFuncEntry { offset, ..entry.clone() });
        }
    }
    let index = BinIndexRef { decls, funcs: &entries };
    let options = bincode::DefaultOptions::new();
    let index_len = u32::try_from(options.serialized_size(&index).map_err(io::Error::other)?).map_err(|_| invalid())?;
    let size = 4usize.checked_add(index_len as usize)
        .and_then(|n| n.checked_add(total_bodies))
        .filter(|&n| n <= max_bytes)
        .ok_or_else(invalid)?;
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(&index_len.to_le_bytes());
    options.serialize_into(&mut out, &index).map_err(io::Error::other)?;
    for (entry, &live) in funcs.iter().zip(keep) {
        if live {
            out.extend_from_slice(&bodies[body_range(entry)?]);
        }
    }
    Ok(out)
}

/// Reconstruct a full [`Module`] from a `whizzler-lto 3` payload.
pub fn decode_binary_module(payload: &[u8]) -> io::Result<Module> {
    let (index, bodies) = decode_binary_index(payload)?;
    decode_indexed_module(index, bodies, None)
}

/// Reconstruct a module from its validated index, optionally skipping dead bodies.
pub fn decode_indexed_module(mut index: BinIndex, bodies: &[u8], keep: Option<&[bool]>) -> io::Result<Module> {
    if keep.is_some_and(|keep| keep.len() != index.funcs.len()) {
        return Err(invalid());
    }
    index.decls.rebuild_indices();
    let mut module_bodies: Vec<Option<Function>> = vec![None; index.decls.funcs.len()];
    for (i, entry) in index.funcs.iter().enumerate() {
        if keep.is_none_or(|keep| keep[i]) {
            let slot = module_bodies.get_mut(entry.id.index()).ok_or_else(invalid)?;
            *slot = Some(decode_binary_func(bodies, entry, &index.decls)?);
        }
    }
    Ok(Module { decls: index.decls, bodies: module_bodies })
}

// ---- compact fixed-width binary codec (`whizzler-lto 4`) ----

fn write_wire_index(out: &mut Vec<u8>, decls: &ModuleDecls, entries: &[BinFuncEntry]) {
    write_wire_index_to(
        &mut crate::wire::Writer::new(out),
        decls,
        entries.len(),
        entries.iter().map(|entry| (entry, entry.offset)),
    );
}

fn write_wire_entries_to<'a, const COUNT: bool>(
    w: &mut crate::wire::Writer<'_, COUNT>,
    count: usize,
    entries: impl Iterator<Item = (&'a BinFuncEntry, u32)>,
) {
    w.len(count);
    let mut prev_id = 0u32;
    for (entry, offset) in entries {
        w.vars32(entry.id.0.wrapping_sub(prev_id) as i32);
        prev_id = entry.id.0.wrapping_add(1);
        w.varu32(offset);
        w.varu32(entry.len);
        w.len(entry.func_refs.len());
        let mut prev_f = 0u32;
        for fr in &entry.func_refs {
            w.vars32(fr.0.wrapping_sub(prev_f) as i32);
            prev_f = fr.0.wrapping_add(1);
        }
        w.len(entry.data_refs.len());
        let mut prev_d = 0u32;
        for dr in &entry.data_refs {
            w.vars32(dr.0.wrapping_sub(prev_d) as i32);
            prev_d = dr.0.wrapping_add(1);
        }
    }
}

fn write_wire_index_to<'a, const COUNT: bool>(
    w: &mut crate::wire::Writer<'_, COUNT>,
    decls: &ModuleDecls,
    count: usize,
    entries: impl Iterator<Item = (&'a BinFuncEntry, u32)>,
) {
    crate::wire::write_module_decls(w, decls);
    write_wire_entries_to(w, count, entries);
}

fn read_wire_index(bytes: &[u8]) -> io::Result<BinIndex> {
    let mut r = crate::wire::Reader::new(bytes);
    let decls = crate::wire::read_module_decls(&mut r)?;
    let (n, mut funcs) = r.vec(5)?;
    let mut prev_id = 0u32;
    for _ in 0..n {
        let id_val = prev_id.wrapping_add(r.vars32()? as u32);
        prev_id = id_val.wrapping_add(1);
        let id = FuncId(id_val);
        let offset = r.varu32()?;
        let len = r.varu32()?;
        let (nf, mut func_refs) = r.vec(1)?;
        let mut prev_f = 0u32;
        for _ in 0..nf {
            let v = prev_f.wrapping_add(r.vars32()? as u32);
            prev_f = v.wrapping_add(1);
            func_refs.push(FuncId(v));
        }
        let (nd, mut data_refs) = r.vec(1)?;
        let mut prev_d = 0u32;
        for _ in 0..nd {
            let v = prev_d.wrapping_add(r.vars32()? as u32);
            prev_d = v.wrapping_add(1);
            data_refs.push(DataId(v));
        }
        funcs.push(BinFuncEntry { id, func_refs, data_refs, offset, len });
    }
    if !r.is_empty() {
        return Err(invalid());
    }
    Ok(BinIndex { decls, funcs })
}

fn validate_wire_index(index: &BinIndex, bodies_len: usize) -> io::Result<()> {
    let decls = &index.decls;
    let func_in_bounds = |id: FuncId| id.index() < decls.funcs.len();
    let data_in_bounds = |id: DataId| id.index() < decls.datas.len();
    if crate::verify::check_decls(decls).is_err()
        || decls.personality.is_some_and(|id| !func_in_bounds(id))
        || decls.debug.as_ref().is_some_and(|d| d.funcs.iter().any(|f| !func_in_bounds(f.func)))
        || decls.datas.iter().flat_map(|d| &d.relocs).any(|r| match r.target {
            Symbol::Func(id) => !func_in_bounds(id),
            Symbol::Data(id) => !data_in_bounds(id),
        })
    {
        return Err(invalid());
    }
    let mut seen = BitSet::new(decls.funcs.len());
    let mut end = 0;
    for entry in &index.funcs {
        let range = body_range(entry)?;
        if range.start != end
            || range.is_empty()
            || range.end > bodies_len
            || !func_in_bounds(entry.id)
            || !seen.insert(entry.id.index())
            || !entry.func_refs.iter().copied().all(func_in_bounds)
            || !entry.data_refs.iter().copied().all(data_in_bounds)
            || entry.func_refs.windows(2).any(|w| w[0] >= w[1])
            || entry.data_refs.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid());
        }
        end = range.end;
    }
    if end != bodies_len {
        return Err(invalid());
    }
    Ok(())
}

/// Encode `module` into the compact `whizzler-lto 4` payload (`[index_len][wire BinIndex][bodies]`).
pub fn encode_wire_module(module: &Module) -> io::Result<Vec<u8>> {
    let work: Vec<(FuncId, &Function)> = module.defined_funcs().collect();
    let n = work.len();
    const CHUNK_FUNCS: usize = 32;

    let encode_chunk = |chunk: &[(FuncId, &Function)]| -> io::Result<(Vec<BinFuncEntry>, Vec<u8>)> {
        let mut entries = Vec::with_capacity(chunk.len());
        let mut blob = Vec::with_capacity(chunk.len() * 192);
        for &(id, f) in chunk {
            let (func_refs, data_refs) = collect_body_refs(f);
            let start = blob.len();
            let mut w = crate::wire::Writer::new(&mut blob);
            crate::wire::write_function(&mut w, f, false);
            let len = blob.len() - start;
            let offset = u32::try_from(start).map_err(|_| io::Error::other("wire LTO bodies exceed 4 GiB"))?;
            let len = u32::try_from(len).map_err(|_| io::Error::other("wire LTO function exceeds 4 GiB"))?;
            entries.push(BinFuncEntry { id, func_refs, data_refs, offset, len });
        }
        Ok((entries, blob))
    };

    let (decls_bytes, entries, blobs, total_bodies) = if n >= 64 && crate::threads::limit() > 1 {
        let chunks: Vec<&[(FuncId, &Function)]> = work.chunks(CHUNK_FUNCS).collect();
        let num_chunks = chunks.len();
        let slots: Vec<std::sync::Mutex<Option<io::Result<(Vec<BinFuncEntry>, Vec<u8>)>>>> =
            (0..num_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        let decls_slot: std::sync::Mutex<Option<Vec<u8>>> = std::sync::Mutex::new(None);
        // Task 0 encodes `module.decls` concurrently with the function chunks.
        let total_tasks = num_chunks + 1;
        let next = AtomicUsize::new(0);
        crate::threads::run(total_tasks, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= total_tasks {
                    break;
                }
                if k == 0 {
                    let mut buf = Vec::with_capacity(module.decls.funcs.len() * 64 + module.decls.datas.len() * 64);
                    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut buf), &module.decls);
                    *decls_slot.lock().unwrap() = Some(buf);
                } else {
                    let idx = k - 1;
                    let res = encode_chunk(chunks[idx]);
                    *slots[idx].lock().unwrap() = Some(res);
                }
            }
        });
        let decls_bytes = decls_slot.into_inner().unwrap().unwrap();
        let mut entries = Vec::with_capacity(n);
        let mut blobs = Vec::with_capacity(num_chunks);
        let mut total_bodies = 0usize;
        for slot in slots {
            let (mut chunk_entries, blob) = slot.into_inner().unwrap().unwrap()?;
            let base = u32::try_from(total_bodies).map_err(|_| io::Error::other("wire LTO bodies exceed 4 GiB"))?;
            total_bodies = total_bodies.checked_add(blob.len()).ok_or_else(|| io::Error::other("wire LTO bodies exceed 4 GiB"))?;
            if total_bodies > u32::MAX as usize {
                return Err(io::Error::other("wire LTO bodies exceed 4 GiB"));
            }
            for e in &mut chunk_entries {
                e.offset += base;
            }
            entries.extend(chunk_entries);
            blobs.push(blob);
        }
        (Some(decls_bytes), entries, blobs, total_bodies)
    } else {
        let (entries, blob) = encode_chunk(&work)?;
        let total = blob.len();
        (None, entries, vec![blob], total)
    };

    let mut out = if let Some(decls_bytes) = decls_bytes {
        let mut out = Vec::with_capacity(4 + decls_bytes.len() + entries.len() * 16 + total_bodies);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&decls_bytes);
        write_wire_entries_to(
            &mut crate::wire::Writer::new(&mut out),
            entries.len(),
            entries.iter().map(|entry| (entry, entry.offset)),
        );
        out
    } else {
        let mut out = Vec::with_capacity(4 + module.decls.funcs.len() * 64 + total_bodies);
        out.extend_from_slice(&0u32.to_le_bytes());
        write_wire_index(&mut out, &module.decls, &entries);
        out
    };
    let index_len = out.len() - 4;
    if index_len > u32::MAX as usize {
        return Err(io::Error::other("wire LTO index exceeds 4 GiB"));
    }
    out[..4].copy_from_slice(&(index_len as u32).to_le_bytes());
    out.reserve(total_bodies);
    for blob in blobs {
        out.extend_from_slice(&blob);
    }
    Ok(out)
}

/// Decode and validate a `whizzler-lto 4` index before any bodies are deserialized.
pub fn decode_wire_index(payload: &[u8]) -> io::Result<(BinIndex, &[u8])> {
    let (len_bytes, rest) = payload.split_first_chunk::<4>().ok_or_else(invalid)?;
    let index_len = u32::from_le_bytes(*len_bytes) as usize;
    let (index_slice, bodies) = rest.split_at_checked(index_len).ok_or_else(invalid)?;
    let index = read_wire_index(index_slice)?;
    validate_wire_index(&index, bodies.len())?;
    Ok((index, bodies))
}

#[derive(Default)]
struct WireDecodeScratch {
    blocks: BitSet,
    insts: BitSet,
    aliases: Vec<u8>,
    frefs: Vec<FuncId>,
    drefs: Vec<DataId>,
}

fn decode_wire_func(
    bodies: &[u8],
    entry: &BinFuncEntry,
    decls: &ModuleDecls,
    scratch: &mut WireDecodeScratch,
) -> io::Result<Function> {
    let slice = bodies.get(body_range(entry)?).ok_or_else(invalid)?;
    let decl = decls.funcs.get(entry.id.index()).ok_or_else(invalid)?;
    let mut r = crate::wire::Reader::new(slice);
    let (body, has_alias) = crate::wire::read_function(&mut r, Some((decl.name.clone(), decl.sig.clone())))?;
    if body.ptr_32 != decls.ptr_32 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "whizzler sidecar function and module pointer widths differ"));
    }
    if !r.is_empty() || body.layout.is_empty() || body.insts.len() != body.results.len() {
        return Err(invalid());
    }
    validate_wire_value_ranges(&body, has_alias, &mut scratch.aliases)?;
    scratch.blocks.reset(body.blocks.len());
    scratch.insts.reset(body.insts.len());
    scratch.frefs.clear();
    scratch.drefs.clear();
    for block in &body.layout {
        let data = body.blocks.get(block.index()).ok_or_else(invalid)?;
        if !scratch.blocks.insert(block.index()) {
            return Err(invalid());
        }
        for inst in &data.insts {
            let idx = inst.index();
            if idx >= body.insts.len() || !scratch.insts.insert(idx) {
                return Err(invalid());
            }
            match body.insts[idx] {
                InstData::Call { callee, .. } => scratch.frefs.push(callee),
                InstData::SymbolAddr { sym: Symbol::Func(id), .. } => scratch.frefs.push(id),
                InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => {
                    scratch.drefs.push(id);
                }
                _ => {}
            }
        }
    }
    scratch.frefs.sort_unstable();
    scratch.frefs.dedup();
    scratch.drefs.sort_unstable();
    scratch.drefs.dedup();
    // A tampered summary can otherwise hide references during dependency pruning.
    if scratch.frefs != entry.func_refs || scratch.drefs != entry.data_refs {
        return Err(invalid());
    }
    Ok(body)
}

fn validate_wire_value_ranges(body: &Function, has_alias: bool, aliases: &mut Vec<u8>) -> io::Result<()> {
    let list_in_bounds = |list: ValueList| {
        list.start.checked_add(list.len).is_some_and(|end| end as usize <= body.pool.len())
    };
    for inst in &body.insts {
        let valid = match *inst {
            InstData::Call { args, .. } | InstData::CallIndirect { args, .. } | InstData::Return { args } => {
                list_in_bounds(args)
            }
            InstData::Jump { dest } => list_in_bounds(dest.args),
            InstData::Brif { then_dest, else_dest, .. } => {
                list_in_bounds(then_dest.args) && list_in_bounds(else_dest.args)
            }
            InstData::Invoke { normal, unwind, .. } => {
                list_in_bounds(normal.args) && list_in_bounds(unwind.args)
            }
            _ => true,
        };
        if !valid {
            return Err(invalid());
        }
    }
    for table in &body.switches {
        if !list_in_bounds(table.default.args)
            || table.cases.iter().any(|(_, call)| !list_in_bounds(call.args))
        {
            return Err(invalid());
        }
    }
    if body.results.iter().any(|res| {
        res.first.checked_add(u32::from(res.len)).is_none_or(|end| end as usize > body.values.len())
    }) {
        return Err(invalid());
    }

    if !has_alias {
        return Ok(());
    }

    // Mark each chain while walking it, then mark the whole chain as validated.
    // Shared tails are checked once, even when aliases point forward.
    const UNVISITED: u8 = 0;
    const VISITING: u8 = 1;
    const VALIDATED: u8 = 2;
    aliases.clear();
    aliases.resize(body.values.len(), UNVISITED);
    for (start, data) in body.values.iter().enumerate() {
        if !matches!(data.def, ValueDef::Alias(_)) || aliases[start] == VALIDATED {
            continue;
        }
        let mut index = start;
        loop {
            let state = aliases.get_mut(index).ok_or_else(invalid)?;
            let ValueDef::Alias(next) = body.values[index].def else { break };
            if *state == VALIDATED {
                break;
            }
            if *state == VISITING {
                return Err(invalid());
            }
            *state = VISITING;
            index = next.index();
        }
        index = start;
        while aliases[index] == VISITING {
            aliases[index] = VALIDATED;
            let ValueDef::Alias(next) = body.values[index].def else { unreachable!() };
            index = next.index();
        }
    }
    Ok(())
}

/// Build a pruned `whizzler-lto 4` payload containing only entries where `keep[i]` is true.
pub fn encode_pruned_wire(
    decls: &ModuleDecls,
    funcs: &[BinFuncEntry],
    bodies: &[u8],
    keep: &[bool],
    max_bytes: usize,
) -> io::Result<Vec<u8>> {
    if funcs.len() != keep.len() {
        return Err(invalid());
    }
    let kept = funcs.iter().zip(keep).filter_map(|(entry, &live)| live.then_some(entry));
    let mut total_bodies = 0u32;
    let mut count = 0;
    for entry in kept.clone() {
        total_bodies = total_bodies.checked_add(entry.len).ok_or_else(invalid)?;
        if total_bodies as usize > max_bytes || body_range(entry)?.end > bodies.len() {
            return Err(invalid());
        }
        count += 1;
    }
    let entries = kept.clone().scan(0u32, |offset, entry| {
        let start = *offset;
        *offset += entry.len;
        Some((entry, start))
    });
    let mut unused = Vec::new();
    let mut counter = crate::wire::Writer::counting(&mut unused);
    write_wire_index_to(&mut counter, decls, count, entries.clone());
    let index_len = u32::try_from(counter.encoded_len()).map_err(|_| invalid())?;
    let total = 4usize.checked_add(index_len as usize)
        .and_then(|n| n.checked_add(total_bodies as usize))
        .filter(|&n| n <= max_bytes)
        .ok_or_else(invalid)?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&index_len.to_le_bytes());
    write_wire_index_to(&mut crate::wire::Writer::new(&mut out), decls, count, entries);
    for entry in kept {
        out.extend_from_slice(&bodies[body_range(entry)?]);
    }
    Ok(out)
}

/// Reconstruct a module from its validated `whizzler-lto 4` index, optionally
/// skipping dead bodies and optionally skipping symbol-name index rebuilds
/// (e.g. when the module is passed straight into [`crate::merge_modules`]).
pub fn decode_wire_indexed_module(
    mut index: BinIndex,
    bodies: &[u8],
    keep: Option<&[bool]>,
    rebuild_indices: bool,
) -> io::Result<Module> {
    if keep.is_some_and(|keep| keep.len() != index.funcs.len()) {
        return Err(invalid());
    }
    let num_funcs = index.decls.funcs.len();
    if num_funcs > crate::wire::MAX_DECODE_BYTES / std::mem::size_of::<Option<Function>>() {
        return Err(invalid());
    }
    if rebuild_indices {
        index.decls.rebuild_indices();
    }
    let mut module_bodies: Vec<Option<Function>> = vec![None; num_funcs];
    let live: Vec<usize> = match keep {
        Some(keep) => (0..index.funcs.len()).filter(|&i| keep[i]).collect(),
        None => (0..index.funcs.len()).collect(),
    };
    if live.len() >= 64 && crate::threads::limit() > 1 {
        const CHUNK_FUNCS: usize = 32;
        let chunks: Vec<&[usize]> = live.chunks(CHUNK_FUNCS).collect();
        let num_chunks = chunks.len();
        let slots: Vec<std::sync::Mutex<Option<io::Result<Vec<(FuncId, Function)>>>>> =
            (0..num_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        let decls = &index.decls;
        let entries = &index.funcs;
        crate::threads::run(num_chunks, || {
            let mut scratch = WireDecodeScratch::default();
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= num_chunks {
                    break;
                }
                let chunk = chunks[k];
                let mut decoded = Vec::with_capacity(chunk.len());
                let mut err = None;
                for &i in chunk {
                    let entry = &entries[i];
                    match decode_wire_func(bodies, entry, decls, &mut scratch) {
                        Ok(body) => decoded.push((entry.id, body)),
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                *slots[k].lock().unwrap() = Some(match err {
                    Some(e) => Err(e),
                    None => Ok(decoded),
                });
            }
        });
        for slot in slots {
            for (id, body) in slot.into_inner().unwrap().unwrap()? {
                let slot = module_bodies.get_mut(id.index()).ok_or_else(invalid)?;
                *slot = Some(body);
            }
        }
    } else {
        let mut scratch = WireDecodeScratch::default();
        for i in live {
            let entry = &index.funcs[i];
            let slot = module_bodies.get_mut(entry.id.index()).ok_or_else(invalid)?;
            *slot = Some(decode_wire_func(bodies, entry, &index.decls, &mut scratch)?);
        }
    }
    Ok(Module { decls: index.decls, bodies: module_bodies })
}
