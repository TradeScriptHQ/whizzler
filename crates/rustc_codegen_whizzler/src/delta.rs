//! Incremental delta-compile path for `whizzlerd` (`Callbacks::after_analysis`).
//!
//! On warm dev builds of macOS ARM64 workspace `.rlib` crates, `try_compile_delta`
//! compares the crate's pre-computed HIR owner hashes against the
//! `.whizzler-abi` baseline written by the last full compile:
//!
//! - **Fast path (O(N) hash check, zero `fn_sig`/`layout_of` on unchanged items):**
//!   Walks HIR owners once and checks `hir_owner_nodes(owner_id).opt_hash` against
//!   the baseline. Unchanged functions skip all `TyCtxt` ABI/layout queries.
//! - Only the 1..=32 functions whose `opt_hash` changed are checked for ABI
//!   stability (`sig_hash`, eligibility, and `async fn` coroutine `(size, align)`),
//!   lowered into `<rlib>.whizzler-delta.o` + `.whizzler-delta.roots`, and emitted
//!   via `Compilation::Stop` — skipping `.rmeta`, mono-walk, CGU partitioning, and
//!   `.rlib` archiving.
//! - On any interface, signature, generic, `#[inline]`, `const`/`static`, ADT,
//!   or `async fn` coroutine layout change, this refreshes `.whizzler-abi`,
//!   deletes any stale delta sidecars, and returns `Ok(false)` (`Compilation::Continue`).

use std::collections::BTreeMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rustc_attr_ir::InlineAttr;
use rustc_hash::{FxHashMap, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LOCAL_CRATE, LocalDefId};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::ty::{
    GenericParamDefKind, Instance, InstanceKind, PseudoCanonicalInput, TyCtxt, TypingEnv,
};
use rustc_session::config::OptLevel;
use rustc_target::spec::Arch;

use crate::base::ModuleCx;

const ABI_VERSION: &str = "whizzler-abi-v2";
const MAX_DELTA_ROOTS: usize = 32;

fn trace(msg: &str) {
    if std::env::var_os("WHIZZLER_DELTA_TRACE").as_deref() == Some(std::ffi::OsStr::new("1")) {
        eprintln!("[whizzler-delta] {msg}");
    }
}

fn delta_dir_for(rlib: &Path) -> PathBuf {
    let base = rlib
        .ancestors()
        .find(|a| a.file_name().is_some_and(|n| n == "debug" || n == "release"))
        .or_else(|| rlib.parent())
        .unwrap_or_else(|| Path::new("."));
    base.join(".whizzler-delta")
}

fn sidecar_path(rlib: &Path, suffix: &str) -> PathBuf {
    let name = rlib.file_name().and_then(|n| n.to_str()).unwrap_or("lib");
    delta_dir_for(rlib).join(format!("{name}.{suffix}"))
}

fn base_rlib_path(rlib: &Path) -> PathBuf {
    sidecar_path(rlib, "whizzler-base-rlib")
}

fn abi_path(rlib: &Path) -> PathBuf {
    sidecar_path(rlib, "whizzler-abi")
}

fn delta_obj_path(rlib: &Path) -> PathBuf {
    sidecar_path(rlib, "whizzler-delta.o")
}

fn delta_roots_path(rlib: &Path) -> PathBuf {
    sidecar_path(rlib, "whizzler-delta.roots")
}

fn remove_delta_sidecars(rlib: &Path) {
    let _ = fs::remove_file(delta_obj_path(rlib));
    let _ = fs::remove_file(delta_roots_path(rlib));
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = PathBuf::from(format!("{}.tmp-{}", path.display(), std::process::id()));
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

/// Deterministic 64-bit FNV-1a hasher (stable across processes and runs).
struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_str(&mut self, s: &str) {
        self.write_u64(s.len() as u64);
        self.write_bytes(s.as_bytes());
    }

    fn finish_hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

impl Hasher for Fnv64 {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        self.write_bytes(bytes);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Entry {
    sig_hash: String,
    body_hash: String,
    /// `Some((size, align))` for `async fn`s whose coroutine layout is tracked.
    async_layout: Option<(u64, u64)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CrateAbiSnapshot {
    /// Hash of crate header + all non-eligible owners (structs, enums, traits, impls,
    /// generics, `#[inline]`, `const`, `static`, and `DefKind::Mod` children).
    non_fn_iface_hash: String,
    entries: BTreeMap<String, Entry>,
}

impl CrateAbiSnapshot {
    fn serialize(&self) -> String {
        let mut out = String::with_capacity(self.entries.len() * 80 + 64);
        out.push_str(ABI_VERSION);
        out.push('\n');
        out.push_str("iface ");
        out.push_str(&self.non_fn_iface_hash);
        out.push('\n');
        for (key, e) in &self.entries {
            match e.async_layout {
                Some((sz, al)) => {
                    out.push_str(&format!("async {key} {sz} {al} {} {}\n", e.sig_hash, e.body_hash));
                }
                None => {
                    out.push_str(&format!("fn {key} {} {}\n", e.sig_hash, e.body_hash));
                }
            }
        }
        out
    }

    fn parse(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        if lines.next()?.trim() != ABI_VERSION {
            return None;
        }
        let iface_line = lines.next()?;
        let non_fn_iface_hash = iface_line.strip_prefix("iface ")?.trim().to_string();
        let mut entries = BTreeMap::new();
        for line in lines {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts.as_slice() {
                ["fn", key, sig_hash, body_hash] => {
                    entries.insert(
                        (*key).to_string(),
                        Entry {
                            sig_hash: (*sig_hash).to_string(),
                            body_hash: (*body_hash).to_string(),
                            async_layout: None,
                        },
                    );
                }
                ["async", key, sz, al, sig_hash, body_hash] => {
                    let sz = sz.parse::<u64>().ok()?;
                    let al = al.parse::<u64>().ok()?;
                    entries.insert(
                        (*key).to_string(),
                        Entry {
                            sig_hash: (*sig_hash).to_string(),
                            body_hash: (*body_hash).to_string(),
                            async_layout: Some((sz, al)),
                        },
                    );
                }
                _ => return None,
            }
        }
        Some(Self {
            non_fn_iface_hash,
            entries,
        })
    }
}

/// Returns true if `def_id` or any ancestor `impl` introduces type or const generic parameters.
/// Lifetime parameters alone do not cause monomorphization and remain delta-eligible.
fn has_type_or_const_generics(tcx: TyCtxt<'_>, def_id: DefId) -> bool {
    let mut current = Some(def_id);
    while let Some(id) = current {
        let generics = tcx.generics_of(id);
        for param in &generics.own_params {
            if matches!(param.kind, GenericParamDefKind::Type { .. } | GenericParamDefKind::Const { .. }) {
                return true;
            }
        }
        current = generics.parent;
    }
    false
}

/// Single O(N) pass over `tcx.mir_keys(())` mapping each `async fn` `LocalDefId` to its
/// unique coroutine `LocalDefId` (`None` if multiple coroutines belong to the same fn).
fn build_async_coro_map(tcx: TyCtxt<'_>, mir_keys: &[LocalDefId]) -> FxHashMap<LocalDefId, Option<LocalDefId>> {
    let mut map: FxHashMap<LocalDefId, Option<LocalDefId>> = FxHashMap::default();
    for &key in mir_keys {
        if tcx.coroutine_kind(key.to_def_id()).is_none() {
            continue;
        }
        // Walk up to the enclosing `Fn` / `AssocFn` owner.
        let mut cur = tcx.opt_parent(key.to_def_id());
        while let Some(p) = cur {
            if !p.is_local() {
                break;
            }
            let local_p = p.expect_local();
            if matches!(tcx.def_kind(p), DefKind::Fn | DefKind::AssocFn) {
                map.entry(local_p)
                    .and_modify(|slot| *slot = None) // multiple coroutines -> fail closed
                    .or_insert(Some(key));
                break;
            }
            cur = tcx.opt_parent(p);
        }
    }
    map
}

fn coroutine_layout(tcx: TyCtxt<'_>, coro: LocalDefId) -> Option<(u64, u64)> {
    let ty = tcx.type_of(coro.to_def_id()).skip_binder();
    let input = PseudoCanonicalInput {
        typing_env: TypingEnv::fully_monomorphized(),
        value: ty,
    };
    let layout = tcx.layout_of(input).ok()?;
    Some((layout.size.bytes(), layout.align.bytes()))
}

fn is_descendant_of(tcx: TyCtxt<'_>, child: DefId, ancestor: DefId) -> bool {
    let mut cur = tcx.opt_parent(child);
    while let Some(p) = cur {
        if p == ancestor {
            return true;
        }
        if !p.is_local() {
            return false;
        }
        cur = tcx.opt_parent(p);
    }
    false
}

fn owner_key(tcx: TyCtxt<'_>, owner_id: rustc_hir::OwnerId) -> String {
    let dph = tcx.def_path_hash(owner_id.def_id.to_def_id());
    format!("{:016x}{:016x}", dph.0.split().0.as_u64(), dph.0.split().1.as_u64())
}

fn hash_crate_header(tcx: TyCtxt<'_>, iface: &mut Fnv64) {
    iface.write_str(ABI_VERSION);
    iface.write_str(tcx.crate_name(LOCAL_CRATE).as_str());
    for ct in tcx.crate_types() {
        iface.write_str(&format!("{ct:?}"));
    }
    iface.write_str(&format!("{:?}", tcx.sess.opts.optimize));
}

fn hash_non_eligible_owner(
    tcx: TyCtxt<'_>,
    key: &str,
    owner_id: rustc_hir::OwnerId,
    kind: DefKind,
    nodes_hash: rustc_data_structures::fingerprint::Fingerprint,
    iface: &mut Fnv64,
) {
    let def_id = owner_id.def_id.to_def_id();
    iface.write_str(key);
    iface.write_str(&format!("{kind:?}"));
    if kind == DefKind::Mod {
        iface.write_str(&format!("{:?}", tcx.visibility(def_id)));
        for child in tcx.module_children_local(owner_id.def_id) {
            iface.write_str(&format!("child|{}|{:?}|{:?}", child.ident.name, child.res, child.vis));
        }
    } else {
        nodes_hash.hash(iface);
    }
}

fn compute_fn_sig_hash(tcx: TyCtxt<'_>, def_id: DefId) -> String {
    let attrs = tcx.codegen_fn_attrs(def_id);
    let mut h = Fnv64::new();
    h.write_str(&format!("{:?}", tcx.fn_sig(def_id).skip_binder()));
    h.write_str(&format!("{:?}", tcx.visibility(def_id)));
    h.write_str(&format!(
        "{:?}|{:?}|{:?}|{:?}|{:?}",
        attrs.flags, attrs.inline, attrs.symbol_name, attrs.link_section, attrs.linkage
    ));
    h.write_str(&format!("{:?}", tcx.asyncness(def_id)));
    h.finish_hex()
}

fn is_delta_eligible_fn(tcx: TyCtxt<'_>, def_id: DefId, kind: DefKind) -> bool {
    if !matches!(kind, DefKind::Fn | DefKind::AssocFn) {
        return false;
    }
    if has_type_or_const_generics(tcx, def_id) || tcx.is_const_fn(def_id) {
        return false;
    }
    let attrs = tcx.codegen_fn_attrs(def_id);
    let inline_ok = matches!(attrs.inline, InlineAttr::None | InlineAttr::Never);
    let flags_ok = !attrs.flags.contains(CodegenFnAttrFlags::NAKED)
        && !attrs.flags.contains(CodegenFnAttrFlags::TRACK_CALLER);
    inline_ok && flags_ok
}

fn hash_fingerprint_hex(fp: rustc_data_structures::fingerprint::Fingerprint) -> String {
    let mut bh = Fnv64::new();
    fp.hash(&mut bh);
    bh.finish_hex()
}

fn sorted_owners(tcx: TyCtxt<'_>) -> Vec<(String, rustc_hir::OwnerId)> {
    let mut owners: Vec<(String, rustc_hir::OwnerId)> = tcx
        .hir_crate_items(())
        .owners()
        .map(|owner_id| (owner_key(tcx, owner_id), owner_id))
        .collect();
    owners.sort_by(|a, b| a.0.cmp(&b.0));
    owners
}

/// Build a full `CrateAbiSnapshot` (used ONLY when saving a fresh baseline after a miss).
fn build_full_snapshot(tcx: TyCtxt<'_>, owners: &[(String, rustc_hir::OwnerId)]) -> Option<CrateAbiSnapshot> {
    let mir_keys: Vec<LocalDefId> = tcx.mir_keys(()).iter().copied().collect();
    let coro_map = build_async_coro_map(tcx, &mir_keys);

    let mut iface = Fnv64::new();
    hash_crate_header(tcx, &mut iface);
    let mut entries = BTreeMap::new();

    for (key, owner_id) in owners {
        let local_def_id = owner_id.def_id;
        let def_id = local_def_id.to_def_id();
        let kind = tcx.def_kind(def_id);
        let nodes_hash = tcx.hir_owner_nodes(*owner_id).opt_hash?;

        let mut eligible = false;
        let mut async_layout = None;
        if is_delta_eligible_fn(tcx, def_id, kind) {
            if tcx.asyncness(def_id).is_async() {
                if let Some(&Some(coro)) = coro_map.get(&local_def_id)
                    && let Some(layout) = coroutine_layout(tcx, coro)
                {
                    eligible = true;
                    async_layout = Some(layout);
                }
            } else {
                eligible = true;
            }
        }

        if eligible {
            entries.insert(
                key.clone(),
                Entry {
                    sig_hash: compute_fn_sig_hash(tcx, def_id),
                    body_hash: hash_fingerprint_hex(nodes_hash),
                    async_layout,
                },
            );
        } else {
            hash_non_eligible_owner(tcx, key, *owner_id, kind, nodes_hash, &mut iface);
        }
    }

    Some(CrateAbiSnapshot {
        non_fn_iface_hash: iface.finish_hex(),
        entries,
    })
}

/// Fast-path diff against an existing `prev` baseline:
/// - Unchanged eligible functions (`opt_hash == prev_entry.body_hash`) skip ALL `TyCtxt`
///   queries (`fn_sig`, `generics_of`, `codegen_fn_attrs`, `asyncness`, `layout_of`).
/// - Only the `0..=MAX_DELTA_ROOTS` changed functions are checked for ABI/layout stability.
/// Returns `Ok(dirty_list)` on a clean body-only match, or `Err(reason)` to fall back.
fn fast_diff_against_baseline(
    tcx: TyCtxt<'_>,
    owners: &[(String, rustc_hir::OwnerId)],
    prev: &CrateAbiSnapshot,
) -> Result<Vec<(LocalDefId, Option<LocalDefId>)>, String> {
    let mut iface = Fnv64::new();
    hash_crate_header(tcx, &mut iface);

    let mut seen_eligible = 0usize;
    let mut changed: Vec<(LocalDefId, &Entry)> = Vec::new();

    for (key, owner_id) in owners {
        let nodes_hash = tcx
            .hir_owner_nodes(*owner_id)
            .opt_hash
            .ok_or_else(|| "missing HIR opt_hash".to_string())?;
        if let Some(prev_entry) = prev.entries.get(key) {
            seen_eligible += 1;
            let curr_body = hash_fingerprint_hex(nodes_hash);
            if curr_body != prev_entry.body_hash {
                if changed.len() >= MAX_DELTA_ROOTS {
                    return Err(format!("more than {MAX_DELTA_ROOTS} dirty functions"));
                }
                changed.push((owner_id.def_id, prev_entry));
            }
        } else {
            let kind = tcx.def_kind(owner_id.def_id.to_def_id());
            hash_non_eligible_owner(tcx, key, *owner_id, kind, nodes_hash, &mut iface);
        }
    }

    if seen_eligible != prev.entries.len() {
        return Err(format!(
            "eligible fn count changed ({seen_eligible} vs {})",
            prev.entries.len()
        ));
    }
    let curr_iface = iface.finish_hex();
    if curr_iface != prev.non_fn_iface_hash {
        return Err(format!(
            "iface changed ({} vs {})",
            prev.non_fn_iface_hash, curr_iface
        ));
    }

    if changed.is_empty() {
        return Ok(Vec::new());
    }

    // Lazily build the O(N) coroutine map ONLY if at least one dirty function is `async fn`.
    let mut coro_map: Option<FxHashMap<LocalDefId, Option<LocalDefId>>> = None;
    let mut dirty_defs: Vec<(LocalDefId, Option<LocalDefId>)> = Vec::with_capacity(changed.len());

    for (local_def_id, prev_entry) in changed {
        let def_id = local_def_id.to_def_id();
        let kind = tcx.def_kind(def_id);
        if !is_delta_eligible_fn(tcx, def_id, kind) {
            return Err("edited fn is no longer delta-eligible".to_string());
        }
        let curr_sig = compute_fn_sig_hash(tcx, def_id);
        if curr_sig != prev_entry.sig_hash {
            return Err("edited fn signature or attrs changed".to_string());
        }
        if tcx.asyncness(def_id).is_async() {
            let map = coro_map.get_or_insert_with(|| {
                let mir_keys: Vec<LocalDefId> = tcx.mir_keys(()).iter().copied().collect();
                build_async_coro_map(tcx, &mir_keys)
            });
            let Some(&Some(coro)) = map.get(&local_def_id) else {
                return Err("edited async fn coroutine not unique".to_string());
            };
            let Some(layout) = coroutine_layout(tcx, coro) else {
                return Err("edited async fn coroutine layout unavailable".to_string());
            };
            if prev_entry.async_layout != Some(layout) {
                return Err(format!(
                    "async coroutine layout changed ({:?} -> {:?})",
                    prev_entry.async_layout,
                    Some(layout)
                ));
            }
            dirty_defs.push((local_def_id, Some(coro)));
        } else {
            if prev_entry.async_layout.is_some() {
                return Err("fn asyncness changed".to_string());
            }
            dirty_defs.push((local_def_id, None));
        }
    }

    Ok(dirty_defs)
}

/// Entry point called from `whizzlerd`'s `Callbacks::after_analysis` when `delta_rlib` is set.
///
/// Returns:
/// - `Ok(true)` if a delta `.o` (or clean no-op) was handled and `whizzlerd` should return `Compilation::Stop`.
/// - `Ok(false)` to fall through to normal full compilation (`Compilation::Continue`).
/// - `Err(msg)` if the crate has compilation errors.
pub(crate) fn try_compile_delta(tcx: TyCtxt<'_>, rlib_path: &Path) -> Result<bool, String> {
    if tcx.dcx().has_errors().is_some() {
        return Err("compilation had errors".to_string());
    }
    if !tcx.sess.target.is_like_darwin
        || tcx.sess.target.arch != Arch::AArch64
        || tcx.sess.opts.optimize != OptLevel::No
    {
        return Ok(false);
    }

    let t0 = Instant::now();
    let owners = sorted_owners(tcx);
    let abi_file = abi_path(rlib_path);

    let save_baseline_and_continue = |reason: &str| -> Result<bool, String> {
        let t_snap = Instant::now();
        if let Some(curr) = build_full_snapshot(tcx, &owners) {
            let _ = write_atomic(&abi_file, curr.serialize().as_bytes());
        }
        remove_delta_sidecars(rlib_path);
        trace(&format!(
            "miss: {reason} (saved baseline in {:.1}ms)",
            t_snap.elapsed().as_secs_f64() * 1e3
        ));
        Ok(false)
    };

    if !base_rlib_path(rlib_path).is_file() {
        return save_baseline_and_continue("no baseline .whizzler-base-rlib yet");
    }
    let Ok(prev_text) = fs::read_to_string(&abi_file) else {
        return save_baseline_and_continue("no baseline .whizzler-abi");
    };
    let Some(prev) = CrateAbiSnapshot::parse(&prev_text) else {
        return save_baseline_and_continue("failed to parse .whizzler-abi");
    };

    let dirty_defs = match fast_diff_against_baseline(tcx, &owners, &prev) {
        Ok(d) => d,
        Err(reason) => return save_baseline_and_continue(&reason),
    };
    let diff_ms = t0.elapsed().as_secs_f64() * 1e3;

    if dirty_defs.is_empty() {
        remove_delta_sidecars(rlib_path);
        trace(&format!("hit: 0 dirty fns (diff={diff_ms:.1}ms)"));
        return Ok(true);
    }

    // Collect dirty root instances and any child closures inside them.
    let t_lower = Instant::now();
    let mir_keys: Vec<LocalDefId> = tcx.mir_keys(()).iter().copied().collect();
    let mut roots: Vec<Instance<'_>> = Vec::new();
    let mut child_closures: Vec<Instance<'_>> = Vec::new();
    let mut dirty_owner_ids: Vec<DefId> = Vec::new();

    for (owner_def, coro_opt) in dirty_defs {
        let owner_id = owner_def.to_def_id();
        dirty_owner_ids.push(owner_id);
        if let Some(coro_def) = coro_opt {
            let coro_ty = tcx.normalize_erasing_regions(
                TypingEnv::fully_monomorphized(),
                tcx.type_of(coro_def.to_def_id()).instantiate_identity(),
            );
            if let rustc_middle::ty::TyKind::Coroutine(cid, cargs) = *coro_ty.kind() {
                roots.push(Instance::new_raw(cid, cargs));
            } else {
                return save_baseline_and_continue("unexpected non-coroutine type for async fn");
            }
            roots.push(Instance::mono(tcx, owner_id));
        } else {
            roots.push(Instance::mono(tcx, owner_id));
        }
        for &mk in &mir_keys {
            if tcx.def_kind(mk) == DefKind::Closure
                && tcx.coroutine_kind(mk.to_def_id()).is_none()
                && is_descendant_of(tcx, mk.to_def_id(), owner_id)
            {
                let closure_ty = tcx.normalize_erasing_regions(
                    TypingEnv::fully_monomorphized(),
                    tcx.type_of(mk.to_def_id()).instantiate_identity(),
                );
                if let rustc_middle::ty::TyKind::Closure(cid, cargs) = *closure_ty.kind() {
                    child_closures.push(Instance::new_raw(cid, cargs));
                }
            }
        }
    }

    let mut mcx = ModuleCx::new(tcx);
    let mut lowered: FxHashSet<Instance<'_>> = FxHashSet::default();
    let mut worklist: Vec<Instance<'_>> = Vec::new();
    let mut root_symbols: Vec<String> = Vec::new();

    for inst in roots {
        if !lowered.insert(inst) {
            continue;
        }
        let attrs = tcx.codegen_instance_attrs(inst.def);
        if attrs.flags.contains(CodegenFnAttrFlags::NAKED) {
            return save_baseline_and_continue("naked root fn");
        }
        root_symbols.push(crate::instance_symbol_name(tcx, inst).to_string());
        mcx.declare_instance_with_attrs(inst, crate::backend::ir::Linkage::Export, &attrs);
        worklist.push(inst);
    }

    for inst in child_closures {
        if !lowered.insert(inst) {
            continue;
        }
        let attrs = tcx.codegen_instance_attrs(inst.def);
        if attrs.flags.contains(CodegenFnAttrFlags::NAKED) {
            return save_baseline_and_continue("naked child closure");
        }
        mcx.declare_instance_with_attrs(inst, crate::backend::ir::Linkage::Local, &attrs);
        worklist.push(inst);
    }

    while let Some(inst) = worklist.pop() {
        crate::base::codegen_fn(&mut mcx, inst);
        if !mcx.asm.is_empty() {
            return save_baseline_and_continue("inline asm in delta fn");
        }
        let pending: Vec<(Instance<'_>, crate::backend::ir::FuncId)> = mcx
            .instances
            .iter()
            .filter_map(|(&callee, &fid)| {
                if lowered.contains(&callee) {
                    return None;
                }
                if matches!(callee.def, InstanceKind::Virtual(..)) {
                    return None;
                }
                let def_id = callee.def_id();
                if tcx.is_foreign_item(def_id) {
                    return None;
                }
                let needs_local_def = matches!(callee.def, InstanceKind::Shim(_))
                    || (def_id.is_local()
                        && tcx.def_kind(def_id) == DefKind::Closure
                        && dirty_owner_ids.iter().any(|&root_id| is_descendant_of(tcx, def_id, root_id)));
                if !needs_local_def {
                    return None;
                }
                if matches!(callee.def, InstanceKind::Item(_)) && !tcx.is_mir_available(def_id) {
                    return None;
                }
                Some((callee, fid))
            })
            .collect();

        for (callee, fid) in pending {
            let attrs = tcx.codegen_instance_attrs(callee.def);
            if attrs.flags.contains(CodegenFnAttrFlags::NAKED) {
                return save_baseline_and_continue("naked callee");
            }
            mcx.module.decls.funcs[fid.index()].linkage = crate::backend::ir::Linkage::Local;
            lowered.insert(callee);
            worklist.push(callee);
        }
    }

    mcx.finalize_constants();
    let lower_ms = t_lower.elapsed().as_secs_f64() * 1e3;

    let t_cg = Instant::now();
    let opts = crate::driver::compile_options(tcx);
    let obj_bytes = match crate::backend::compile_module(mcx.module, &opts) {
        Ok(b) => b,
        Err(e) => return save_baseline_and_continue(&format!("compile_module failed: {e}")),
    };
    let cg_ms = t_cg.elapsed().as_secs_f64() * 1e3;

    let roots_text = root_symbols.join("\n") + "\n";
    if write_atomic(&delta_obj_path(rlib_path), &obj_bytes).is_err()
        || write_atomic(&delta_roots_path(rlib_path), roots_text.as_bytes()).is_err()
    {
        return save_baseline_and_continue("failed to write delta sidecars");
    }

    trace(&format!(
        "hit: emitted {} root(s) ({} bytes) in {:.1}ms (diff={diff_ms:.1}ms, lower={lower_ms:.1}ms, codegen={cg_ms:.1}ms)",
        root_symbols.len(),
        obj_bytes.len(),
        t0.elapsed().as_secs_f64() * 1e3
    ));
    Ok(true)
}
