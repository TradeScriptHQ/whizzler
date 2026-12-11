//! The text of the dependency modules that a previous large link kept.
//! A source edit can use the same selection when both its roots and the
//! dependency generation match. Each block is ordinary, parseable whizzler IR.
use super::{Loaded, par_map, scan_bytes};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

type Digest = [u8; 32];
const MAX_PACKED: usize = 256 << 20;
// Dependency key, root key and trailing checksum.
const ENVELOPE: usize = 3 * 32;

pub(super) struct Snapshot {
    pub(super) roots: Digest,
    bytes: Vec<u8>,
    blocks: Vec<std::ops::Range<usize>>,
}

impl Snapshot {
    pub(super) fn parse(&self, paths: &[PathBuf]) -> Option<Vec<Loaded>> {
        par_map(paths.iter().collect(), |i, path| {
            let bytes = whizzler_ir::sidecar::decode(self.bytes[self.blocks[i].clone()].to_vec()).ok()?;
            let f = scan_bytes(path, bytes, true).ok()?;
            let private = f.private.clone();
            let asm_syms = f.asm_syms.clone();
            let level = f.level;
            let module = f.into_module_for_merge().ok()?;
            Some(Loaded { module, private, asm_syms, level })
        })
        .into_iter()
        .map(Option::flatten)
        .collect()
    }
}

pub(super) struct Location {
    path: PathBuf,
    hint: PathBuf,
    key: Digest,
}

impl Location {
    pub(super) fn new(root: &Path, deps: &str, program: &str, compiler: &std::ffi::OsStr) -> Self {
        let mut hash = blake3::Hasher::new();
        hash.update(b"whizzler pruned dependencies 1");
        hash.update(blake3::hash(compiler.as_encoded_bytes()).as_bytes());
        hash.update(deps.as_bytes());
        hash.update(program.as_bytes());
        let key = *hash.finalize().as_bytes();
        let path = root.join(deps).join(format!("{}.pruned", blake3::Hash::from(key)));
        Self { path, hint: Self::cache_generation_hint(root, program), key }
    }

    pub(super) fn cache_generation_hint(root: &Path, program: &str) -> PathBuf {
        root.join("hints").join(format!("pruned-{program}"))
    }

    pub(super) fn for_deps(deps: &str) -> Option<Self> {
        Some(Self::new(&super::cache_root()?, deps, super::PROGRAM.get()?, &std::env::var_os("__WHIZZLER_LTO_CACHE_ID")?))
    }

    pub(super) fn read(&self, count: usize) -> Option<Snapshot> {
        let file = std::fs::File::open(&self.path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if !(ENVELOPE..=MAX_PACKED).contains(&len) {
            return None;
        }
        let mut bytes = Vec::with_capacity(len);
        file.take(len as u64).read_to_end(&mut bytes).ok()?;
        let (payload, digest) = bytes.split_at_checked(len - 32)?;
        if blake3::hash(payload).as_bytes() != digest {
            return None;
        }
        let (key, rest) = payload.split_first_chunk::<32>()?;
        if *key != self.key {
            return None;
        }
        let (&roots, mut rest) = rest.split_first_chunk::<32>()?;
        let mut blocks = Vec::with_capacity(count);
        for _ in 0..count {
            let (len, tail) = rest.split_first_chunk::<8>()?;
            let (block, tail) = tail.split_at_checked(usize::try_from(u64::from_le_bytes(*len)).ok()?)?;
            let end = payload.len() - tail.len();
            blocks.push(end - block.len()..end);
            rest = tail;
        }
        if !rest.is_empty() {
            return None;
        }
        Some(Snapshot { roots, bytes, blocks })
    }

    pub(super) fn write(&self, roots: Digest, blocks: Vec<Vec<u8>>) {
        let len = blocks.iter().try_fold(64usize, |len, b| len.checked_add(8)?.checked_add(b.len()));
        let Some(len) = len.filter(|n| *n <= MAX_PACKED - 32) else { return };
        let mut payload = Vec::with_capacity(len);
        payload.extend_from_slice(&self.key);
        payload.extend_from_slice(&roots);
        for b in blocks {
            payload.extend_from_slice(&(b.len() as u64).to_le_bytes());
            payload.extend_from_slice(&b);
        }
        if let Some(parent) = self.path.parent()
            && std::fs::create_dir_all(parent).is_ok()
            && super::store_object(&self.path, &payload).is_ok()
        {
            super::cache_note(&self.path, &self.hint);
        }
    }
}

/// Bound the compressed blocks retained by the workers, including frame lengths.
pub(super) struct Packer(AtomicUsize);

impl Packer {
    pub(super) fn new() -> Self {
        Self(AtomicUsize::new(MAX_PACKED - ENVELOPE))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn block_binary(
        &self,
        private: &[String],
        asm_syms: &[String],
        level: u8,
        decls: &whizzler_ir::ModuleDecls,
        funcs: &[whizzler_ir::sidecar::BinFuncEntry],
        raw_bodies: &[u8],
        keep: &[bool],
    ) -> Option<Vec<u8>> {
        if self.0.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let header = format!("{} {} {} {}\n", super::MAGIC_BIN, private.len(), asm_syms.len(), level);
        let names = private.iter().chain(asm_syms);
        let prefix_len = names.clone().try_fold(header.len(), |len, name| len.checked_add(name.len())?.checked_add(1))?;
        // Reserve the snapshot envelope, block length, and binary marker.
        let max_payload = (MAX_PACKED - ENVELOPE - 8 - 4).checked_sub(prefix_len)?;
        let payload = whizzler_ir::sidecar::encode_pruned_binary(decls, funcs, raw_bodies, keep, max_payload).ok()?;
        let mut bytes = header.into_bytes();
        for n in names {
            bytes.extend_from_slice(n.as_bytes());
            bytes.push(b'\n');
        }
        whizzler_ir::sidecar::write_binary_body(&mut bytes, &payload).ok()?;
        self.charge(bytes)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn block_wire(
        &self,
        private: &[String],
        asm_syms: &[String],
        level: u8,
        decls: &whizzler_ir::ModuleDecls,
        funcs: &[whizzler_ir::sidecar::BinFuncEntry],
        raw_bodies: &[u8],
        keep: &[bool],
    ) -> Option<Vec<u8>> {
        if self.0.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let header = format!("{} {} {} {}\n", super::MAGIC_WIRE, private.len(), asm_syms.len(), level);
        let names = private.iter().chain(asm_syms);
        let prefix_len = names.clone().try_fold(header.len(), |len, name| len.checked_add(name.len())?.checked_add(1))?;
        let max_payload = (MAX_PACKED - ENVELOPE - 8 - 4).checked_sub(prefix_len)?;
        let payload = whizzler_ir::sidecar::encode_pruned_wire(decls, funcs, raw_bodies, keep, max_payload).ok()?;
        let mut bytes = header.into_bytes();
        for n in names {
            bytes.extend_from_slice(n.as_bytes());
            bytes.push(b'\n');
        }
        whizzler_ir::sidecar::write_binary_body(&mut bytes, &payload).ok()?;
        self.charge(bytes)
    }

    fn charge(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        let cost = bytes.len() + 8;
        let before = self.0.update(Ordering::Relaxed, Ordering::Relaxed, |left| left.saturating_sub(cost));
        (cost <= before).then_some(bytes)
    }
}

pub(super) fn root_key(names: &[&str]) -> Digest {
    let mut h = blake3::Hasher::new();
    for name in names {
        h.update(&(name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
    }
    *h.finalize().as_bytes()
}
