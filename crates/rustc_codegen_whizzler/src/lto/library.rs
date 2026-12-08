//! Rustc regenerates a local library's metadata for the current checkout.
//! When lowering produced identical IR, reuse the backend's two outputs
//! together. Native assembly and archive creation still run as usual.
use std::fs::{self, File};
use std::io::{Read, Write};
use rustc_span::{SourceFileHash, SourceFileHashAlgorithm};
use std::path::{Path, PathBuf};

pub(super) const MAX_RECORD: usize = 256 << 20;
const OVERHEAD: usize = 32 + 32 + 32; // input digest, IR blob address, record checksum

pub(crate) struct Entry {
    path: PathBuf,
    blobs: PathBuf,
    input: [u8; 32],
}

impl Entry {
    pub(crate) fn for_module(
        module: &whizzler_ir::Module,
        opts: &crate::backend::CompileOptions,
        name: &str,
        marker: Option<&str>,
        private: &[String],
        assembly_symbols: &[String],
    ) -> Option<Self> {
        let crate::backend::CompileOptions {
            triple, opt_level, verify, threads, function_sections, private_statics, import_redirects, inline_policy, system_alloc, tls,
        } = opts;
        if *verify || !cfg!(feature = "backend") {
            return None;
        }
        let root = super::cache_root()?;
        let compiler = std::env::var_os("__WHIZZLER_LTO_CACHE_ID")?;
        let mut slot = super::Key::new();
        slot.field(compiler.as_encoded_bytes());
        slot.field(triple.as_bytes());
        slot.field(name.as_bytes());
        let path = root.join("libraries").join(format!("{}.library", slot.hex()));
        // One slot per crate, compiler and target. Its digest covers the
        // complete input even when different variants share that slot.
        let allocator = system_alloc.as_ref().map(|crate::backend::SystemAlloc { names, malloc_align }| (names, malloc_align));
        let tls = (tls.shared, tls.local_definitions, tls.model as u8);
        let options = (triple, *opt_level as u8, threads, function_sections, private_statics, import_redirects, *inline_policy as u8, allocator, tls);
        let input = whizzler_ir::body_cache::module_digest(
            module,
            ("whizzler library outputs v2", compiler.as_encoded_bytes(), name, options, marker, private, assembly_symbols),
        )?;
        Some(Self { path, blobs: root.parent()?.join("blobs"), input })
    }

    pub(crate) fn restore(&self, sidecar: &Path) -> Option<Vec<u8>> {
        let mut file = File::open(&self.path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if !(OVERHEAD..=MAX_RECORD).contains(&len) {
            return None;
        }
        let mut key = [0; 32];
        file.read_exact(&mut key).ok()?;
        if key != self.input {
            return None;
        }
        let mut bytes = Vec::with_capacity(len - key.len());
        file.take((len - key.len()) as u64).read_to_end(&mut bytes).ok()?;
        let (payload, checksum) = bytes.split_at_checked(len - key.len() - 32)?;
        let mut hash = blake3::Hasher::new();
        if hash.update(&key).update(payload).finalize().as_bytes() != checksum {
            return None;
        }
        let (digest, object) = payload.split_first_chunk::<32>()?;
        // The wrapper places the original sidecar in its SHA-256 blob
        // store after rustc exits. If the unit was never stored or GC
        // reclaimed it, compile normally.
        let blob = File::open(self.blob_path(digest)).ok()?;
        let size = usize::try_from(blob.metadata().ok()?.len()).ok()?;
        if size > MAX_RECORD {
            return None;
        }
        let mut ir = Vec::with_capacity(size);
        blob.take(size as u64 + 1).read_to_end(&mut ir).ok()?;
        if ir.len() != size || SourceFileHash::new_in_memory(SourceFileHashAlgorithm::Sha256, &ir).hash_bytes() != digest {
            return None;
        }
        let tmp = sidecar.with_extension(format!("library.tmp{}", std::process::id()));
        let mut file = File::create_new(&tmp).ok()?;
        let written = file.write_all(&ir);
        drop(file);
        if written.and_then(|_| fs::rename(&tmp, sidecar)).is_err() {
            let _ = fs::remove_file(tmp);
            return None;
        }
        let _ = File::options().write(true).open(&self.path)
            .and_then(|f| f.set_modified(std::time::SystemTime::now()));
        Some(object.to_vec())
    }

    fn blob_path(&self, digest: &[u8]) -> PathBuf {
        use std::fmt::Write;
        let mut name = String::with_capacity(64);
        for byte in digest {
            write!(name, "{byte:02x}").unwrap();
        }
        self.blobs.join(&name[..2]).join(name)
    }

    pub(crate) fn publish(&self, sidecar: &Path, object: &[u8]) {
        if object.len() > MAX_RECORD - OVERHEAD {
            return;
        }
        let Ok(file) = File::open(sidecar) else { return };
        let Ok(metadata) = file.metadata() else { return };
        if metadata.len() > MAX_RECORD as u64 {
            return;
        }
        let Ok(digest) = SourceFileHash::new(SourceFileHashAlgorithm::Sha256, file.take(MAX_RECORD as u64 + 1)) else { return };
        self.publish_with_digest(digest.hash_bytes(), object);
    }

    pub(crate) fn publish_with_digest(&self, digest: &[u8], object: &[u8]) {
        if object.len() > MAX_RECORD - OVERHEAD {
            return;
        }
        let mut payload = Vec::with_capacity(64 + object.len());
        payload.extend_from_slice(&self.input);
        payload.extend_from_slice(digest);
        payload.extend_from_slice(object);
        if let Some(dir) = self.path.parent()
            && fs::create_dir_all(dir).is_ok()
        {
            let _ = super::store_object(&self.path, &payload);
        }
    }
}
