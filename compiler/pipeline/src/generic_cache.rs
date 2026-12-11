//! Cross-crate monomorphized generic codegen cache (M3).
//!
//! Different crates in a workspace (and across workspaces) routinely monomorphize
//! identical generic functions (`Vec::push`, `HashMap::insert`, `serde_json`,
//! `tokio`, `axum` handlers, `core::fmt`). Unlike per-crate `body_cache` (which
//! keys by crate-local `FuncId`), this cache canonicalizes every crate-local
//! `FuncId`, `DataId`, and debug `file` index into dense per-function slots
//! `0..N` in deterministic instruction order, hashes the canonical IR + target
//! ISA + referenced declaration metadata, and stores the canonicalized
//! [`CompiledFunction`] in both an in-RAM cache and a content-addressed on-disk
//! directory (`$WHIZZLER_GENERIC_CACHE` or `$WHIZZLER_STORE/v1/generics`).
//!
//! Fail-closed invariants:
//! - Every `ModuleDecls` flag and callee/data attribute read by `whizzler-aarch64`
//!   and `whizzler-x86_64` is hashed into the key (including `decl.name` for any
//!   `__whizzler_*` intrinsic).
//! - Libcall sentinel `FuncId`s (`func_id_libcall(id).is_some()`) are preserved
//!   verbatim and never remapped.
//! - On-disk entries carry a 32-byte `blake3` integrity header and are written
//!   atomically via temp-file + rename; any corrupt or truncated entry fails
//!   closed and falls through to fresh codegen.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use bincode::Options;
use rustc_hash::FxHashMap;
use whizzler_codegen::{CompiledFunction, RelocTarget, TargetIsa};
use whizzler_ir as ir;

const DOMAIN: &[u8] = b"whizzler-generic-cache-v1";
const MIN_LIVE_INSTS: usize = 24;
const RAM_MIN_LIVE_INSTS: usize = 8;
const MAX_ENTRY_BYTES: u64 = 16 << 20;

pub(crate) type Digest = [u8; 32];

/// Canonicalized key and symbol/file rebinding tables for one function.
pub(crate) struct CanonicalFn {
    pub key: Digest,
    live_insts: usize,
    func_map: Vec<ir::FuncId>,
    data_map: Vec<ir::DataId>,
    file_map: Vec<u32>,
    func_slots: FxHashMap<ir::FuncId, u32>,
    data_slots: FxHashMap<ir::DataId, u32>,
    file_slots: FxHashMap<u32, u32>,
}

pub(crate) struct GenericCache {
    root: Option<PathBuf>,
    ram: RwLock<FxHashMap<Digest, Arc<CompiledFunction>>>,
    buckets_ready: [AtomicBool; 256],
}

static GLOBAL: OnceLock<Option<GenericCache>> = OnceLock::new();

pub(crate) fn global() -> Option<&'static GenericCache> {
    GLOBAL
        .get_or_init(|| {
            if std::env::var_os("WHIZZLER_GENERIC_CACHE").is_some_and(|v| v == "0") {
                return None;
            }
            let root = resolve_cache_dir();
            Some(GenericCache {
                root,
                ram: RwLock::new(FxHashMap::default()),
                buckets_ready: std::array::from_fn(|_| AtomicBool::new(false)),
            })
        })
        .as_ref()
}

fn resolve_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("WHIZZLER_GENERIC_CACHE")
        && !dir.is_empty()
        && dir != "0"
        && dir != "1"
    {
        return Some(PathBuf::from(dir));
    }
    if let Some(store) = std::env::var_os("WHIZZLER_STORE")
        && !store.is_empty()
    {
        return Some(PathBuf::from(store).join("v1").join("generics"));
    }
    if let Some(home) = std::env::var_os("WHIZZLER_HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home).join("store").join("v1").join("generics"));
    }
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".whizzler").join("store").join("v1").join("generics"))
}

impl GenericCache {
    #[cfg(test)]
    fn with_dir(root: Option<PathBuf>) -> Self {
        Self {
            root,
            ram: RwLock::new(FxHashMap::default()),
            buckets_ready: std::array::from_fn(|_| AtomicBool::new(false)),
        }
    }

    pub(crate) fn canonicalize(
        isa: &dyn TargetIsa,
        decls: &ir::ModuleDecls,
        f: &ir::Function,
        min_insts: usize,
    ) -> Option<CanonicalFn> {
        let features = isa.cache_features()?;
        let live_insts = f.num_live_insts();
        if live_insts < min_insts {
            return None;
        }
        // Reject Wasm functions with module-level indirect table/signature couplings
        // until Wasm relocation rebinding is tested separately.
        if isa.triple().arch == whizzler_codegen::Arch::Wasm32 {
            return None;
        }

        let mut func_map: Vec<ir::FuncId> = Vec::new();
        let mut func_slots: FxHashMap<ir::FuncId, u32> = FxHashMap::default();
        let mut data_map: Vec<ir::DataId> = Vec::new();
        let mut data_slots: FxHashMap<ir::DataId, u32> = FxHashMap::default();
        let mut file_map: Vec<u32> = Vec::new();
        let mut file_slots: FxHashMap<u32, u32> = FxHashMap::default();

        let intern_func = |id: ir::FuncId,
                           map: &mut Vec<ir::FuncId>,
                           slots: &mut FxHashMap<ir::FuncId, u32>|
         -> Option<ir::FuncId> {
            if whizzler_codegen::legalize::func_id_libcall(id).is_some() {
                return Some(id);
            }
            if id.index() >= decls.funcs.len() {
                return None;
            }
            let slot = *slots.entry(id).or_insert_with(|| {
                let s = map.len() as u32;
                map.push(id);
                s
            });
            Some(ir::FuncId::new(slot as usize))
        };

        let intern_data = |id: ir::DataId,
                           map: &mut Vec<ir::DataId>,
                           slots: &mut FxHashMap<ir::DataId, u32>|
         -> Option<ir::DataId> {
            if id.index() >= decls.datas.len() {
                return None;
            }
            let slot = *slots.entry(id).or_insert_with(|| {
                let s = map.len() as u32;
                map.push(id);
                s
            });
            Some(ir::DataId::new(slot as usize))
        };

        // Build a canonicalized clone of `f` with dense FuncSlot/DataSlot/FileSlot indices.
        // Scrub `canon.name` since mangled Rust names embed crate disambiguator hashes
        // and do not affect machine codegen.
        let mut canon = f.clone();
        canon.name.clear();
        for inst in &mut canon.insts {
            match inst {
                ir::InstData::Call { callee, .. } => {
                    *callee = intern_func(*callee, &mut func_map, &mut func_slots)?;
                }
                ir::InstData::SymbolAddr { sym, .. } => match sym {
                    ir::Symbol::Func(id) => {
                        *id = intern_func(*id, &mut func_map, &mut func_slots)?;
                    }
                    ir::Symbol::Data(id) => {
                        *id = intern_data(*id, &mut data_map, &mut data_slots)?;
                    }
                },
                ir::InstData::TlsAddr { data } => {
                    *data = intern_data(*data, &mut data_map, &mut data_slots)?;
                }
                _ => {}
            }
        }
        for loc in &mut canon.locs {
            if *loc != 0 {
                let (file, line, col) = ir::unpack_loc(*loc);
                let slot = *file_slots.entry(file).or_insert_with(|| {
                    let s = file_map.len() as u32;
                    file_map.push(file);
                    s
                });
                *loc = ir::pack_loc(slot, line, col);
            }
        }

        let mut hasher = blake3::Hasher::new();
        hasher.update(DOMAIN);
        hasher.update(isa.name().as_bytes());
        hasher.update(&[0]);
        hasher.update(isa.triple().text.as_bytes());
        hasher.update(&[0]);
        let feat_bytes = bincode::DefaultOptions::new().serialize(&features).ok()?;
        hasher.update(&(feat_bytes.len() as u32).to_le_bytes());
        hasher.update(&feat_bytes);

        // Module-level codegen flags.
        let flags = (decls.unwind as u8)
            | ((decls.unreachable_traps as u8) << 1)
            | ((decls.no_trap_after_noreturn as u8) << 2)
            | ((decls.personality.is_some() as u8) << 3)
            | ((decls.ptr_32 as u8) << 4)
            | ((decls.wasm_simd as u8) << 5)
            | ((decls.debug.is_some() as u8) << 6)
            | ((decls.x86_64 as u8) << 7);
        hasher.update(&[flags]);

        // Referenced FuncDecl metadata (everything that affects machine codegen;
        // omit ordinary mangled symbol names, but ALWAYS hash `__whizzler_*`
        // intrinsic names which backends dispatch on).
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(&(func_map.len() as u32).to_le_bytes());
        for &id in &func_map {
            let fd = decls.func(id);
            let mut scrubbed = fd.clone();
            if !scrubbed.name.starts_with("__whizzler_") {
                scrubbed.name.clear();
            }
            ir::encode_func_decl_into(&mut buf, &scrubbed);
        }
        buf.extend_from_slice(&(data_map.len() as u32).to_le_bytes());
        for &id in &data_map {
            let dd = decls.data(id);
            buf.push(dd.linkage as u8);
            buf.push(dd.kind as u8);
            buf.extend_from_slice(&dd.align.to_le_bytes());
            let sec = dd.section.as_deref().unwrap_or("");
            buf.extend_from_slice(&(sec.len() as u32).to_le_bytes());
            buf.extend_from_slice(sec.as_bytes());
        }
        ir::encode_function_into(&mut buf, &canon);
        hasher.update(&(buf.len() as u64).to_le_bytes());
        hasher.update(&buf);

        Some(CanonicalFn {
            key: *hasher.finalize().as_bytes(),
            live_insts,
            func_map,
            data_map,
            file_map,
            func_slots,
            data_slots,
            file_slots,
        })
    }

    pub(crate) fn canonicalize_default(
        isa: &dyn TargetIsa,
        decls: &ir::ModuleDecls,
        f: &ir::Function,
    ) -> Option<CanonicalFn> {
        let min_insts = if ir::body_cache::is_ram_cache_enabled() {
            RAM_MIN_LIVE_INSTS
        } else {
            MIN_LIVE_INSTS
        };
        Self::canonicalize(isa, decls, f, min_insts)
    }

    pub(crate) fn lookup(&self, canon: &CanonicalFn) -> Option<CompiledFunction> {
        if let Ok(guard) = self.ram.read()
            && let Some(cached) = guard.get(&canon.key)
        {
            return rebind_compiled(cached, canon);
        }
        if canon.live_insts < MIN_LIVE_INSTS {
            return None;
        }
        let root = self.root.as_deref()?;
        let path = blob_path(root, &canon.key);
        let raw = std::fs::read(&path).ok()?;
        if raw.len() < 32 {
            return None;
        }
        let (checksum, payload) = raw.split_at(32);
        if blake3::hash(payload).as_bytes() != checksum {
            return None;
        }
        let cf: CompiledFunction = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_ENTRY_BYTES)
            .deserialize(payload)
            .ok()?;
        let arc = Arc::new(cf);
        let rebound = rebind_compiled(&arc, canon)?;
        if let Ok(mut guard) = self.ram.write() {
            guard.insert(canon.key, arc);
        }
        Some(rebound)
    }

    pub(crate) fn store(&self, canon: &CanonicalFn, compiled: &CompiledFunction) {
        let Some(portable) = canonicalize_compiled(compiled, canon) else {
            return;
        };
        let arc = Arc::new(portable);
        if let Ok(mut guard) = self.ram.write() {
            guard.insert(canon.key, Arc::clone(&arc));
        }
        if canon.live_insts < MIN_LIVE_INSTS {
            return;
        }
        let Some(root) = self.root.as_deref() else {
            return;
        };
        let path = blob_path(root, &canon.key);
        if path.is_file() {
            return;
        }
        let Ok(payload) = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_ENTRY_BYTES)
            .serialize(&*arc)
        else {
            return;
        };
        let bucket = canon.key[0] as usize;
        if !self.buckets_ready[bucket].load(Ordering::Relaxed) {
            if let Some(parent) = path.parent()
                && std::fs::create_dir_all(parent).is_err()
            {
                return;
            }
            self.buckets_ready[bucket].store(true, Ordering::Relaxed);
        }
        static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);
        let tmp = path.with_extension(format!(
            "tmp-{}-{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let write_res = (|| -> std::io::Result<()> {
            let mut f = std::fs::File::create_new(&tmp)?;
            f.write_all(blake3::hash(&payload).as_bytes())?;
            f.write_all(&payload)?;
            drop(f);
            std::fs::rename(&tmp, &path)
        })();
        if write_res.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

fn blob_path(root: &Path, key: &Digest) -> PathBuf {
    let mut hex = String::with_capacity(64);
    for b in key {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    root.join(&hex[..2]).join(format!("{hex}.cf"))
}

fn canonicalize_compiled(cf: &CompiledFunction, canon: &CanonicalFn) -> Option<CompiledFunction> {
    let mut out = cf.clone();
    for r in &mut out.relocs {
        match &mut r.target {
            RelocTarget::Func(id) => {
                if whizzler_codegen::legalize::func_id_libcall(*id).is_none() {
                    let &slot = canon.func_slots.get(id)?;
                    *id = ir::FuncId::new(slot as usize);
                }
            }
            RelocTarget::Data(id) => {
                let &slot = canon.data_slots.get(id)?;
                *id = ir::DataId::new(slot as usize);
            }
            RelocTarget::LibCall(_) => {}
            _ => return None,
        }
    }
    for (_, loc) in &mut out.lines {
        if *loc != 0 {
            let (file, line, col) = ir::unpack_loc(*loc);
            let &slot = canon.file_slots.get(&file)?;
            *loc = ir::pack_loc(slot, line, col);
        }
    }
    Some(out)
}

fn rebind_compiled(cf: &CompiledFunction, canon: &CanonicalFn) -> Option<CompiledFunction> {
    let mut out = cf.clone();
    for r in &mut out.relocs {
        match &mut r.target {
            RelocTarget::Func(id) => {
                if whizzler_codegen::legalize::func_id_libcall(*id).is_none() {
                    let &real = canon.func_map.get(id.index())?;
                    *id = real;
                }
            }
            RelocTarget::Data(id) => {
                let &real = canon.data_map.get(id.index())?;
                *id = real;
            }
            RelocTarget::LibCall(_) => {}
            _ => return None,
        }
    }
    for (_, loc) in &mut out.lines {
        if *loc != 0 {
            let (slot, line, col) = ir::unpack_loc(*loc);
            let &real_file = canon.file_map.get(slot as usize)?;
            *loc = ir::pack_loc(real_file, line, col);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::{BinaryOp, Linkage, Module, Signature, Type};

    fn build_module_with_offsets(
        pad_funcs: usize,
        pad_datas: usize,
        callee_name: &str,
        callee_linkage: Linkage,
        callee_noreturn: bool,
        file_id: u32,
    ) -> (Module, ir::FuncId) {
        let mut m = Module::new();
        for i in 0..pad_funcs {
            m.decls.declare_func(
                &format!("pad_fn_{i}"),
                Signature::new(&[], &[]),
                Linkage::Import,
            );
        }
        for i in 0..pad_datas {
            m.decls.declare_data(&format!("pad_data_{i}"), Linkage::Import, ir::DataKind::ReadOnly);
        }
        let callee = m.decls.declare_func(
            callee_name,
            Signature::new(&[Type::I64], &[Type::I64]),
            callee_linkage,
        );
        m.decls.funcs[callee.index()].noreturn = callee_noreturn;
        let data = m.decls.declare_data("const_table", Linkage::Local, ir::DataKind::ReadOnly);
        m.decls.define_data(data, 8, vec![1, 2, 3, 4, 5, 6, 7, 8], vec![]);

        let sig = Signature::new(&[Type::I64], &[Type::I64]);
        let fid = m.decls.declare_func("generic_inst", sig.clone(), Linkage::Export);
        let mut f = ir::Function::new("generic_inst", sig);
        let entry = f.create_block();
        f.layout.push(entry);
        let x = f.append_block_param(entry, Type::I64);
        let emit = |f: &mut ir::Function, data: ir::InstData, tys: &[Type]| -> ir::Inst {
            let inst = f.make_inst(data, tys);
            f.append_inst(entry, inst);
            inst
        };
        let mut acc = x;
        for step in 0..10 {
            let k_inst = emit(&mut f, ir::InstData::Iconst { ty: Type::I64, imm: (step + 1) as i64 }, &[Type::I64]);
            f.set_loc(k_inst, ir::pack_loc(file_id, 10 + step as u32, 1));
            let k = f.first_result(k_inst);
            let add_inst = emit(&mut f, ir::InstData::Binary { op: BinaryOp::Iadd, args: [acc, k] }, &[Type::I64]);
            acc = f.first_result(add_inst);
        }
        let ptr_inst = emit(&mut f, ir::InstData::SymbolAddr { sym: ir::Symbol::Data(data), offset: 0 }, &[Type::PTR]);
        let ptr = f.first_result(ptr_inst);
        let load_inst = emit(&mut f, ir::InstData::Load { ty: Type::I64, addr: ptr, offset: 0, flags: ir::MemFlags::default() }, &[Type::I64]);
        let loaded = f.first_result(load_inst);
        let sum_inst = emit(&mut f, ir::InstData::Binary { op: BinaryOp::Iadd, args: [acc, loaded] }, &[Type::I64]);
        let sum = f.first_result(sum_inst);
        let args = f.make_list(&[sum]);
        let call = emit(&mut f, ir::InstData::Call { callee, args }, &[Type::I64]);
        let res = f.first_result(call);
        let ret_args = f.make_list(&[res]);
        emit(&mut f, ir::InstData::Return { args: ret_args }, &[]);
        m.define_func(fid, f);
        (m, fid)
    }

    #[test]
    fn cross_crate_generic_cache_hits_and_produces_bit_identical_output() {
        let isa = crate::lookup_isa("aarch64-apple-darwin").unwrap();
        let tmp = std::env::temp_dir().join(format!("whizzler-gcache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);

        let (m1, fid1) = build_module_with_offsets(0, 0, "crate_a_helper", Linkage::Import, false, 3);
        let (m2, fid2) = build_module_with_offsets(17, 11, "crate_b_helper", Linkage::Import, false, 99);

        let f1 = m1.body(fid1).unwrap();
        let f2 = m2.body(fid2).unwrap();

        let c1 = GenericCache::canonicalize(&*isa, &m1.decls, f1, 1).unwrap();
        let c2 = GenericCache::canonicalize(&*isa, &m2.decls, f2, 1).unwrap();
        assert_eq!(c1.key, c2.key, "identical generic IR across crates must share canonical key");

        let mut ctx = whizzler_codegen::CodegenContext::new();
        let fresh1 = isa.compile_function(&m1.decls, f1, &mut ctx).unwrap();
        let fresh2 = isa.compile_function(&m2.decls, f2, &mut ctx).unwrap();

        // Store from crate A, then restore in crate B via a fresh GenericCache (forcing disk read).
        let writer_cache = GenericCache::with_dir(Some(tmp.clone()));
        writer_cache.store(&c1, &fresh1);

        let reader_cache = GenericCache::with_dir(Some(tmp.clone()));
        let restored2 = reader_cache.lookup(&c2).expect("must hit on-disk generic cache");

        assert_eq!(restored2.code, fresh2.code, "machine code bytes must be bit-identical");
        assert_eq!(restored2.relocs, fresh2.relocs, "rebound relocs must match crate B exactly");
        assert_eq!(restored2.align, fresh2.align);
        assert_eq!(restored2.unwind, fresh2.unwind);
        assert_eq!(restored2.lsda, fresh2.lsda);
        assert_eq!(restored2.lines, fresh2.lines, "rebound debug line file IDs must match crate B");

        // Fail-closed: corrupting the on-disk blob must return None.
        let p = blob_path(&tmp, &c2.key);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[40] ^= 0xff;
        std::fs::write(&p, bytes).unwrap();
        let corrupt_reader = GenericCache::with_dir(Some(tmp.clone()));
        assert!(corrupt_reader.lookup(&c2).is_none(), "corrupted blob must fail closed");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn generic_cache_key_changes_on_callee_linkage_noreturn_or_intrinsic_name() {
        let isa = crate::lookup_isa("aarch64-apple-darwin").unwrap();
        let (m_base, fid_base) = build_module_with_offsets(0, 0, "helper", Linkage::Import, false, 1);
        let (m_link, fid_link) = build_module_with_offsets(0, 0, "helper", Linkage::Local, false, 1);
        let (m_noret, fid_noret) = build_module_with_offsets(0, 0, "helper", Linkage::Import, true, 1);
        let (m_intr, fid_intr) = build_module_with_offsets(0, 0, "__whizzler_a64_custom", Linkage::Import, false, 1);

        let k_base = GenericCache::canonicalize(&*isa, &m_base.decls, m_base.body(fid_base).unwrap(), 1).unwrap().key;
        let k_link = GenericCache::canonicalize(&*isa, &m_link.decls, m_link.body(fid_link).unwrap(), 1).unwrap().key;
        let k_noret = GenericCache::canonicalize(&*isa, &m_noret.decls, m_noret.body(fid_noret).unwrap(), 1).unwrap().key;
        let k_intr = GenericCache::canonicalize(&*isa, &m_intr.decls, m_intr.body(fid_intr).unwrap(), 1).unwrap().key;

        assert_ne!(k_base, k_link);
        assert_ne!(k_base, k_noret);
        assert_ne!(k_base, k_intr);
    }

    #[test]
    fn small_functions_cache_in_ram_only_without_disk_writes() {
        let isa = crate::lookup_isa("aarch64-apple-darwin").unwrap();
        let tmp = std::env::temp_dir().join(format!("whizzler-gcache-small-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);

        let mut m = Module::new();
        let sig = Signature::new(&[Type::I64], &[Type::I64]);
        let fid = m.decls.declare_func("tiny_fn", sig.clone(), Linkage::Export);
        let mut f = ir::Function::new("tiny_fn", sig);
        let entry = f.create_block();
        f.layout.push(entry);
        let x = f.append_block_param(entry, Type::I64);
        let k_inst = f.make_inst(ir::InstData::Iconst { ty: Type::I64, imm: 7 }, &[Type::I64]);
        f.append_inst(entry, k_inst);
        let k = f.first_result(k_inst);
        let add = f.make_inst(ir::InstData::Binary { op: BinaryOp::Iadd, args: [x, k] }, &[Type::I64]);
        f.append_inst(entry, add);
        let res = f.first_result(add);
        let ret_args = f.make_list(&[res]);
        let ret = f.make_inst(ir::InstData::Return { args: ret_args }, &[]);
        f.append_inst(entry, ret);
        m.define_func(fid, f);

        let f_ref = m.body(fid).unwrap();
        assert!(f_ref.num_live_insts() < MIN_LIVE_INSTS);
        let canon = GenericCache::canonicalize(&*isa, &m.decls, f_ref, 1).unwrap();
        let mut ctx = whizzler_codegen::CodegenContext::new();
        let fresh = isa.compile_function(&m.decls, f_ref, &mut ctx).unwrap();

        let cache = GenericCache::with_dir(Some(tmp.clone()));
        cache.store(&canon, &fresh);
        assert!(cache.lookup(&canon).is_some(), "small fn must hit in-RAM cache");
        assert!(!blob_path(&tmp, &canon.key).exists(), "small fn must not write a disk blob");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
