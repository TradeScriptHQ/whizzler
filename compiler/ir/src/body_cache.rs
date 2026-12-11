//! Snapshots of per-function whole-program work. Each caller provides the
//! phase-specific inputs after inlining or before machine code generation.
//! The body key also covers SSA numbering, layout and unused table entries.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::JoinHandle;

use crate::{FuncId, Function, InstData, Module, ModuleDecls, Symbol};
use bincode::Options;
use rustc_hash::{FxHashMap, FxHashSet};

static RAM_CACHE_ENABLED: AtomicBool = AtomicBool::new(false);

/// Enable in-RAM per-function body caching (used by the resident `whizzlerd` daemon).
/// Eliminates disk I/O, LZ4 compression, and bincode snapshot round-trips across
/// repeated compilations, and tracks even small hot-patchable functions so unchanged
/// functions skip both optimization and codegen completely.
pub fn enable_ram_cache() {
    RAM_CACHE_ENABLED.store(true, Ordering::Relaxed);
}

pub fn is_ram_cache_enabled() -> bool {
    RAM_CACHE_ENABLED.load(Ordering::Relaxed)
}

fn ram_cache_enabled() -> bool {
    is_ram_cache_enabled()
}

fn ram_snapshots() -> &'static Mutex<FxHashMap<PathBuf, Arc<FxHashMap<FuncId, Entry>>>> {
    static SNAPSHOTS: OnceLock<Mutex<FxHashMap<PathBuf, Arc<FxHashMap<FuncId, Entry>>>>> =
        OnceLock::new();
    SNAPSHOTS.get_or_init(|| Mutex::new(FxHashMap::default()))
}

struct Scope {
    path: PathBuf,
    prefetched: FxHashMap<String, JoinHandle<Option<FxHashMap<FuncId, Entry>>>>,
    pending_publishes: FxHashMap<String, JoinHandle<()>>,
}

impl Scope {
    fn new(path: PathBuf) -> Self {
        let mut prefetched = FxHashMap::default();
        let ram = ram_cache_enabled();
        // Prefetch existing phase snapshots in the background while earlier
        // phases run so edit builds do not stall on disk I/O + LZ4 + bincode.
        for ext in ["early", "bodies", "codegen"] {
            let p = path.with_extension(ext);
            if ram
                && ram_snapshots()
                    .lock()
                    .ok()
                    .is_some_and(|g| g.contains_key(&p))
            {
                continue;
            }
            if p.is_file()
                && let Ok(handle) = std::thread::Builder::new()
                    .name(format!("whizzler-cache-read-{ext}"))
                    .spawn(move || read_snapshot(&p))
            {
                prefetched.insert(ext.to_string(), handle);
            }
        }
        Self {
            path,
            prefetched,
            pending_publishes: FxHashMap::default(),
        }
    }

    fn finish(self) {
        for (_, h) in self.prefetched {
            let _ = h.join();
        }
        for (_, h) in self.pending_publishes {
            let _ = h.join();
        }
    }
}

thread_local! {
    static SCOPE: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

/// The rustc driver supplies a store generation for this compiler, target,
/// crate and set of dependency modules. Other optimizer callers run normally.
pub fn with_body_cache<R>(path: Option<PathBuf>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Scope>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(current) = SCOPE.replace(self.0.take()) {
                current.finish();
            }
        }
    }
    let next = path.map(Scope::new);
    let _restore = Restore(SCOPE.replace(next));
    f()
}

type Digest = [u8; 32];
#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct Entry {
    key: Digest,
    #[serde(with = "serde_bytes")]
    body: Vec<u8>,
}
const MAX_BYTES: u64 = 256 << 20;
// 0xff is reserved by bincode's variable-length integer encoding, so no
// legacy snapshot (which starts with a map length) has this prefix.
const PACKED: &[u8] = b"\xffLZ4";

#[derive(Default)]
struct Changes {
    bytes: usize,
    entries: BTreeMap<FuncId, Entry>,
    // Keep the same prefix of function IDs regardless of worker completion order.
    cutoff: Option<FuncId>,
}

impl Changes {
    fn insert(&mut self, id: FuncId, entry: Entry, budget: usize) {
        // Upper bounds for bincode's u32 ID, digest and byte-string length.
        let cost = |e: &Entry| 5 + 32 + 9 + e.body.len();
        if self.cutoff.is_some_and(|first| id >= first) || cost(&entry) > budget {
            return;
        }
        self.bytes += cost(&entry);
        if let Some(old) = self.entries.insert(id, entry) {
            self.bytes -= cost(&old);
        }
        while self.bytes > budget {
            let (evicted, old) = self.entries.pop_last().unwrap();
            self.cutoff = Some(evicted);
            self.bytes -= cost(&old);
        }
    }
}

// Reserve the map length in the serialized snapshot.
const ENTRY_BUDGET: usize = MAX_BYTES as usize - 9;

pub struct FunctionCache {
    path: PathBuf,
    extension: String,
    common: blake3::Hasher,
    /// Lazily computed per-`DataId` hashes (only referenced data decls are hashed).
    data: Vec<OnceLock<Digest>>,
    previous: Arc<FxHashMap<FuncId, Entry>>,
    changed: Mutex<Changes>,
}

fn hash_value(value: &impl serde::Serialize) -> Digest {
    use std::io::{BufWriter, Write};
    let mut digest = blake3::Hasher::new();
    let mut writer = BufWriter::with_capacity(4096, &mut digest);
    bincode::DefaultOptions::new()
        .serialize_into(&mut writer, value)
        .expect("in-memory IR serialization");
    writer.flush().expect("blake3 flush");
    drop(writer);
    *digest.finalize().as_bytes()
}

fn hash_data_decl(d: &crate::DataDecl) -> Digest {
    let mut buf = Vec::with_capacity(32 + d.name.len() + d.bytes.len() + d.relocs.len() * 20);
    let mut w = crate::wire::Writer::new(&mut buf);
    crate::wire::write_data_decl(&mut w, d);
    *blake3::hash(&buf).as_bytes()
}

fn hash_function_with(f: &Function, buf: &mut Vec<u8>) -> Digest {
    buf.clear();
    let mut w = crate::wire::Writer::new(buf);
    crate::wire::write_function(&mut w, f, true);
    let digest = *blake3::hash(buf).as_bytes();
    trim_hash_buffer(buf);
    digest
}

fn trim_hash_buffer(buf: &mut Vec<u8>) {
    if buf.capacity() > (4 << 20) {
        buf.clear();
        buf.shrink_to(64 << 10);
    }
}

#[derive(Default)]
struct KeyScratch {
    buf: Vec<u8>,
    seen: FxHashSet<crate::DataId>,
    work: Vec<crate::DataId>,
}

struct RetainScratch<'a>(&'a mut KeyScratch);

impl Drop for RetainScratch<'_> {
    fn drop(&mut self) {
        const MAX_RETAINED_IDS: usize = 64 << 10;
        let scratch = &mut *self.0;
        trim_hash_buffer(&mut scratch.buf);
        if scratch.seen.capacity() > MAX_RETAINED_IDS {
            scratch.seen = FxHashSet::default();
        }
        if scratch.work.capacity() > MAX_RETAINED_IDS {
            scratch.work = Vec::new();
        }
    }
}

thread_local! {
    static KEY_SCRATCH: RefCell<KeyScratch> = RefCell::new(KeyScratch::default());
}

/// Fingerprint the original IR, including SSA numbering and unused entries
/// that the text printer can omit. Parallelizes per-function hashing for
/// large modules while remaining independent of thread count.
pub fn module_digest(module: &Module, context: impl serde::Serialize) -> Option<[u8; 32]> {
    let mut digest = blake3::Hasher::new();
    digest.update(b"whizzler-module-digest-v2");
    let ctx_bytes = bincode::DefaultOptions::new().with_fixint_encoding().serialize(&context).ok()?;
    digest.update(&(ctx_bytes.len() as u64).to_le_bytes());
    digest.update(&ctx_bytes);

    let defined: Vec<(usize, &Function)> = module
        .bodies
        .iter()
        .enumerate()
        .filter_map(|(i, b)| b.as_ref().map(|f| (i, f)))
        .collect();
    if defined.len() >= 64 && crate::threads::limit() > 1 {
        const CHUNK: usize = 32;
        let chunks: Vec<&[(usize, &Function)]> = defined.chunks(CHUNK).collect();
        let num_chunks = chunks.len();
        let slots: Vec<Mutex<Vec<(usize, Digest)>>> =
            (0..num_chunks).map(|_| Mutex::new(Vec::new())).collect();
        let decls_slot: Mutex<Option<Vec<u8>>> = Mutex::new(None);
        // Task 0 encodes `module.decls` concurrently with body hashing chunks.
        let total_tasks = num_chunks + 1;
        let next = AtomicUsize::new(0);
        crate::threads::run(total_tasks, || {
            let mut buf = Vec::with_capacity(8192);
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= total_tasks {
                    break;
                }
                if k == 0 {
                    let mut decls_buf = Vec::with_capacity(module.decls.funcs.len() * 64 + module.decls.datas.len() * 64);
                    {
                        let mut w = crate::wire::Writer::new(&mut decls_buf);
                        crate::wire::write_module_decls(&mut w, &module.decls);
                    }
                    *decls_slot.lock().unwrap() = Some(decls_buf);
                } else {
                    let idx_chunk = k - 1;
                    let chunk = chunks[idx_chunk];
                    let mut out = Vec::with_capacity(chunk.len());
                    for &(idx, f) in chunk {
                        out.push((idx, hash_function_with(f, &mut buf)));
                    }
                    *slots[idx_chunk].lock().unwrap() = out;
                }
            }
        });
        let decls_buf = decls_slot.into_inner().unwrap().unwrap();
        digest.update(&(decls_buf.len() as u64).to_le_bytes());
        digest.update(&decls_buf);
        drop(decls_buf);

        digest.update(&(module.bodies.len() as u64).to_le_bytes());
        let mut body_digests: Vec<Option<Digest>> = vec![None; module.bodies.len()];
        for slot in slots {
            for (idx, d) in slot.into_inner().unwrap() {
                body_digests[idx] = Some(d);
            }
        }
        for slot in body_digests {
            match slot {
                Some(d) => {
                    digest.update(&[1]);
                    digest.update(&d);
                }
                None => {
                    digest.update(&[0]);
                }
            }
        }
    } else {
        let mut decls_buf = Vec::with_capacity(module.decls.funcs.len() * 64 + module.decls.datas.len() * 64);
        {
            let mut w = crate::wire::Writer::new(&mut decls_buf);
            crate::wire::write_module_decls(&mut w, &module.decls);
        }
        digest.update(&(decls_buf.len() as u64).to_le_bytes());
        digest.update(&decls_buf);
        drop(decls_buf);

        digest.update(&(module.bodies.len() as u64).to_le_bytes());
        let mut buf = Vec::with_capacity(4096);
        for body in &module.bodies {
            match body {
                Some(f) => {
                    digest.update(&[1]);
                    digest.update(&hash_function_with(f, &mut buf));
                }
                None => {
                    digest.update(&[0]);
                }
            }
        }
    }
    Some(*digest.finalize().as_bytes())
}

impl FunctionCache {
    pub fn open<C: serde::Serialize>(
        module: &Module,
        extension: &str,
        context: impl FnOnce() -> C,
    ) -> Option<Self> {
        let (path, prefetched) = SCOPE.with_borrow_mut(|scope| {
            let scope = scope.as_mut()?;
            // Wait if an earlier publish for this same extension is still running.
            if let Some(h) = scope.pending_publishes.remove(extension) {
                let _ = h.join();
            }
            let prefetched = scope.prefetched.remove(extension);
            Some((scope.path.with_extension(extension), prefetched))
        })?;
        struct Prefetch(Option<JoinHandle<Option<FxHashMap<FuncId, Entry>>>>);
        impl Drop for Prefetch {
            fn drop(&mut self) {
                if let Some(h) = self.0.take() {
                    let _ = h.join();
                }
            }
        }
        let mut prefetched = Prefetch(prefetched);
        let ram = ram_cache_enabled();
        let min_funcs = if ram {
            1
        } else if module.decls.whole_program {
            512
        } else {
            32
        };
        if module.defined_funcs().count() < min_funcs {
            return None;
        }
        let d = &module.decls;
        // The declaration and summary of every callee, including those an
        // indirect call may resolve to while being optimized.
        let mut common = blake3::Hasher::new();
        common.update(b"whizzler-fn-cache-v4");
        common.update(path.file_name()?.as_encoded_bytes());
        common.update(&hash_value(&context()));
        let mut common_buf = Vec::with_capacity(64 + d.home.len() * 4 + d.funcs.len() * 64);
        {
            let mut w = crate::wire::Writer::new(&mut common_buf);
            let flags = (d.unwind as u8)
                | ((d.unreachable_traps as u8) << 1)
                | ((d.no_trap_after_noreturn as u8) << 2)
                | ((d.personality.is_some() as u8) << 3)
                | ((d.ptr_32 as u8) << 4)
                | ((d.wasm_simd as u8) << 5)
                | ((d.whole_program as u8) << 6)
                | ((d.debug.is_some() as u8) << 7);
            w.u8(flags);
            if let Some(p) = d.personality {
                w.varu32(p.0);
            }
            w.u32_slice(&d.home);
            w.len(d.funcs.len());
            for f in &d.funcs {
                crate::wire::write_func_decl(&mut w, f);
            }
        }
        common.update(blake3::hash(&common_buf).as_bytes());
        let data = (0..d.datas.len()).map(|_| OnceLock::new()).collect();
        let previous: Arc<FxHashMap<FuncId, Entry>> = if ram
            && let Some(cached) = ram_snapshots().lock().ok().and_then(|g| g.get(&path).cloned())
        {
            cached
        } else {
            let map = match prefetched.0.take() {
                Some(h) => h.join().ok().flatten().unwrap_or_default(),
                None => read_snapshot(&path).unwrap_or_default(),
            };
            Arc::new(map)
        };
        Some(Self {
            path,
            extension: extension.to_string(),
            common,
            data,
            previous,
            changed: Default::default(),
        })
    }

    pub fn key(&self, f: &Function, decls: &ModuleDecls) -> Option<Digest> {
        let min_insts = if ram_cache_enabled() { 1 } else { 32 };
        if f.insts.len() < min_insts {
            return None;
        }
        let key = |scratch: &mut KeyScratch| {
            let guard = RetainScratch(scratch);
            let scratch = &mut *guard.0;
            let mut h = self.common.clone();
            h.update(&hash_function_with(f, &mut scratch.buf));
            // Late passes can read the data a symbol_addr names, and fold a
            // load of a relocation into a new symbol_addr. Include the entire
            // reachable data graph, even when a particular pass reads less.
            scratch.seen.clear();
            scratch.work.clear();
            for d in &f.insts {
                if let InstData::SymbolAddr {
                    sym: Symbol::Data(id),
                    ..
                }
                | InstData::TlsAddr { data: id } = d
                    && scratch.seen.insert(*id)
                {
                    scratch.work.push(*id);
                }
            }
            while let Some(id) = scratch.work.pop() {
                h.update(&id.0.to_le_bytes());
                // Removed instructions can retain a reference to a stripped
                // trailing data declaration. Such a body is simply uncached.
                let slot = self.data.get(id.index())?;
                let digest = slot.get_or_init(|| hash_data_decl(decls.data(id)));
                h.update(digest);
                for r in &decls.data(id).relocs {
                    if let Symbol::Data(dep) = r.target
                        && scratch.seen.insert(dep)
                    {
                        scratch.work.push(dep);
                    }
                }
            }
            Some(*h.finalize().as_bytes())
        };
        KEY_SCRATCH.try_with(|scratch| key(&mut scratch.borrow_mut()))
            .unwrap_or_else(|_| key(&mut KeyScratch::default()))
    }

    pub fn restore<T: serde::de::DeserializeOwned>(&self, id: FuncId, key: Digest) -> Option<T> {
        let saved = self.previous.get(&id)?;
        if saved.key != key {
            return None;
        }
        bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_BYTES)
            .deserialize(&saved.body)
            .ok()
    }

    pub fn record(&self, id: FuncId, key: Digest, f: &impl serde::Serialize) {
        let mut body = Vec::new();
        if bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .serialize_into(&mut body, f)
            .is_ok()
        {
            self.changed.lock().unwrap().insert(id, Entry { key, body }, ENTRY_BUDGET);
        }
    }

    pub fn publish(self) {
        let changes = self.changed.into_inner().unwrap();
        if ram_cache_enabled() {
            if changes.entries.is_empty() {
                return;
            }
            let mut merged = (*self.previous).clone();
            for (id, entry) in changes.entries {
                merged.insert(id, entry);
            }
            if let Ok(mut g) = ram_snapshots().lock() {
                g.insert(self.path, Arc::new(merged));
            }
            return;
        }
        // A handful of misses costs less to redo than replacing a large snapshot.
        if changes.entries.len() <= self.previous.len() / 100 && changes.cutoff.is_none() {
            return;
        }
        let path = self.path;
        let previous = Arc::try_unwrap(self.previous).unwrap_or_else(|a| (*a).clone());
        let extension = self.extension;
        let fallback = SCOPE.with_borrow_mut(|scope| {
            let Some(scope) = scope.as_mut() else {
                return Some((path, changes, previous));
            };
            if let Some(prev) = scope.pending_publishes.remove(&extension) {
                let _ = prev.join();
            }
            match std::thread::Builder::new()
                .name(format!("whizzler-cache-write-{extension}"))
                .spawn(move || publish_sync(path, changes, previous))
            {
                Ok(handle) => {
                    scope.pending_publishes.insert(extension, handle);
                    None
                }
                Err(_) => None,
            }
        });
        if let Some((path, changes, previous)) = fallback {
            publish_sync(path, changes, previous);
        }
    }
}

fn publish_sync(path: PathBuf, mut changes: Changes, previous: FxHashMap<FuncId, Entry>) {
    use std::io::Write;
    for (id, entry) in previous {
        if !changes.entries.contains_key(&id) {
            changes.insert(id, entry, ENTRY_BUDGET);
        }
    }
    let Ok(bytes) = bincode::DefaultOptions::new()
        .with_limit(MAX_BYTES)
        .serialize(&changes.entries)
    else {
        return;
    };
    drop(changes);
    let Some(dir) = path.parent() else {
        return;
    };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let tmp = path.with_extension(format!(
        "tmp{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let save = || -> std::io::Result<()> {
        let mut out = std::fs::File::create_new(&tmp)?;
        let payload = pack_snapshot(bytes);
        out.write_all(blake3::hash(&payload).as_bytes())?;
        out.write_all(&payload)?;
        drop(out);
        std::fs::rename(&tmp, &path)
    };
    if save().is_err() {
        let _ = std::fs::remove_file(tmp);
    }
}

fn pack_snapshot(bytes: Vec<u8>) -> Vec<u8> {
    if bytes.len() < 16 << 10 {
        return bytes;
    }
    let mut packed = Vec::with_capacity(
        PACKED.len() + 4 + lz4_flex::block::get_maximum_output_size(bytes.len()),
    );
    packed.extend_from_slice(PACKED);
    packed.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    let header = packed.len();
    packed.resize(packed.capacity(), 0);
    let Ok(len) = lz4_flex::block::compress_into(&bytes, &mut packed[header..]) else {
        return bytes;
    };
    packed.truncate(header + len);
    if packed.len() < bytes.len() { packed } else { bytes }
}

fn read_snapshot(path: &std::path::Path) -> Option<FxHashMap<FuncId, Entry>> {
    use std::io::Read;
    let file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if !(32..=MAX_BYTES + 32).contains(&len) {
        return None;
    }
    let mut bytes = Vec::with_capacity(len as usize);
    file.take(len).read_to_end(&mut bytes).ok()?;
    let (digest, payload) = bytes.split_at_checked(32)?;
    if digest != blake3::hash(payload).as_bytes() {
        return None;
    }
    let decoded;
    let payload = if let Some(block) = payload.strip_prefix(PACKED) {
        let (size, data) = lz4_flex::block::uncompressed_size(block).ok()?;
        if size as u64 > MAX_BYTES || size > data.len().saturating_mul(255) {
            return None;
        }
        decoded = lz4_flex::block::decompress(data, size).ok()?;
        if decoded.len() != size {
            return None;
        }
        &decoded
    } else {
        payload
    };
    bincode::DefaultOptions::new()
        .with_limit(MAX_BYTES)
        .deserialize(payload)
        .ok()
}
