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
//! - On any interface, signature, generic, `#[inline]`, `-> impl Trait`, `const`/`static`,
//!   ADT, or `async fn` coroutine layout change, this refreshes `.whizzler-abi`,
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
    GenericParamDefKind, Instance, InstanceKind, PseudoCanonicalInput, TyCtxt, TypeVisitableExt, TypingEnv,
};
use rustc_session::config::OptLevel;
use rustc_target::spec::Arch;

use crate::base::ModuleCx;

// v9: hash `DefKind::Impl` by its span-free semantic header (self type, trait
// header, generics, predicates, and non-private/non-fn associated items) rather
// than the full `impl { ... }` source snippet, so body-only edits to methods
// inside an `impl` block do not invalidate the enclosing `Impl` owner.
const ABI_VERSION: &str = "whizzler-abi-v9";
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
    /// Per-owner hash of every non-eligible owner so pruned fast-edits can verify
    /// non-eligible items inside `changed_files` individually without hashing
    /// untouched pruned files.
    non_fn_entries: BTreeMap<String, String>,
    /// Number of HIR owners per canonical source file path so pruned fast-edits
    /// detect added/removed items inside `changed_files` without false misses
    /// from nested items dropped inside pruned untouched function bodies.
    file_owner_counts: BTreeMap<String, usize>,
    /// Map of private, non-async delta-eligible function key -> canonical file path,
    /// so deleting a private helper function in an edited file can fast-patch too.
    private_fn_files: BTreeMap<String, String>,
}

impl CrateAbiSnapshot {
    fn serialize(&self) -> String {
        let mut out = String::with_capacity(
            (self.entries.len() + self.non_fn_entries.len()) * 80 + 64,
        );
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
        for (key, hash) in &self.non_fn_entries {
            out.push_str(&format!("other {key} {hash}\n"));
        }
        for (path, count) in &self.file_owner_counts {
            out.push_str(&format!("file {count} {path}\n"));
        }
        for (key, path) in &self.private_fn_files {
            out.push_str(&format!("pfn {key} {path}\n"));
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
        let mut non_fn_entries = BTreeMap::new();
        let mut file_owner_counts = BTreeMap::new();
        let mut private_fn_files = BTreeMap::new();
        for line in lines {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("file ") {
                let (cnt_str, path_str) = rest.split_once(' ')?;
                let cnt = cnt_str.parse::<usize>().ok()?;
                file_owner_counts.insert(path_str.to_string(), cnt);
                continue;
            }
            if let Some(rest) = line.strip_prefix("pfn ") {
                let (key_str, path_str) = rest.split_once(' ')?;
                private_fn_files.insert(key_str.to_string(), path_str.to_string());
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
                ["other", key, hash] => {
                    non_fn_entries.insert((*key).to_string(), (*hash).to_string());
                }
                _ => return None,
            }
        }
        Some(Self {
            non_fn_iface_hash,
            entries,
            non_fn_entries,
            file_owner_counts,
            private_fn_files,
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
fn build_async_coroutine_map(tcx: TyCtxt<'_>, mir_keys: &[LocalDefId]) -> FxHashMap<LocalDefId, Option<LocalDefId>> {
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
    // Include upstream crate SVH hashes so rebuilding an upstream workspace crate
    // automatically invalidates stale baselines instead of risking E0460.
    let mut deps: Vec<(String, String)> = tcx
        .crates(())
        .iter()
        .map(|&cnum| {
            (
                tcx.crate_name(cnum).as_str().to_string(),
                format!("{:?}", tcx.crate_hash(cnum)),
            )
        })
        .collect();
    deps.sort();
    for (name, hash) in deps {
        iface.write_str(&name);
        iface.write_str(&hash);
    }
}

fn hash_non_eligible_owner(
    tcx: TyCtxt<'_>,
    key: &str,
    owner_id: rustc_hir::OwnerId,
    kind: DefKind,
    content_hash: &str,
    iface: &mut Fnv64,
) -> String {
    let mut single = Fnv64::new();
    let def_id = owner_id.def_id.to_def_id();
    for h in [iface as &mut Fnv64, &mut single] {
        h.write_str(key);
        h.write_str(&format!("{kind:?}"));
        if kind == DefKind::Mod {
            h.write_str(&format!("{:?}", tcx.visibility(def_id)));
            for child in tcx.module_children_local(owner_id.def_id) {
                match child.res.opt_def_id() {
                    Some(did) => {
                        h.write_str(&format!(
                            "child|{}|{}|{:?}|{:?}",
                            child.ident.name,
                            child.res.descr(),
                            tcx.def_path_hash(did),
                            child.vis
                        ));
                    }
                    None => {
                        h.write_str(&format!("child|{}|{:?}|{:?}", child.ident.name, child.res, child.vis));
                    }
                }
            }
        } else if let DefKind::Impl { of_trait } = kind {
            // Hash the `impl` header semantically (span-free) rather than using
            // `content_hash` (which spans the whole `impl { ... }` block and
            // includes every child method body). Each child `AssocFn`/`AssocConst`/
            // `AssocType` is its own HIR owner and is hashed independently.
            h.write_str(&format!("{:?}", tcx.type_of(def_id).instantiate_identity()));
            if of_trait {
                let hdr = tcx.impl_trait_header(def_id);
                h.write_str(&format!(
                    "trait|{:?}|{:?}|{:?}|{:?}",
                    hdr.trait_ref.instantiate_identity(),
                    hdr.polarity,
                    hdr.safety,
                    hdr.constness,
                ));
            }
            for param in &tcx.generics_of(def_id).own_params {
                h.write_str(&format!("gp|{}|{}|{:?}", param.name, param.index, param.kind));
            }
            if let rustc_hir::ItemKind::Impl(imp) = tcx.hir_expect_item(owner_id.def_id).kind {
                let wc_span = imp.generics.where_clause_span.source_callsite();
                if let Ok(wc_snip) = tcx.sess.source_map().span_to_snippet(wc_span)
                    && !wc_snip.is_empty()
                {
                    h.write_str("wc|");
                    h.write_str(&wc_snip);
                }
            }
            for item in tcx.associated_items(def_id).in_definition_order() {
                // Skip private inherent methods so adding/deleting private helper
                // methods inside an `impl` block remains delta-eligible (tracked
                // by `entries` + `file_owner_counts`).
                let is_private_fn = !of_trait
                    && item.is_fn()
                    && !matches!(item.visibility(tcx), rustc_middle::ty::Visibility::Public);
                if !is_private_fn {
                    h.write_str(&format!(
                        "assoc|{:?}|{:?}|{:?}|{:?}",
                        item.opt_name(),
                        item.kind,
                        tcx.def_path_hash(item.def_id),
                        item.visibility(tcx),
                    ));
                }
            }
        } else {
            h.write_str(content_hash);
        }
    }
    single.finish_hex()
}

fn compute_fn_sig_hash(tcx: TyCtxt<'_>, def_id: DefId) -> String {
    let attrs = tcx.codegen_fn_attrs(def_id);
    let mut h = Fnv64::new();
    let erased_sig = tcx.instantiate_bound_regions_with_erased(tcx.fn_sig(def_id).skip_binder());
    h.write_str(&format!("{erased_sig:?}"));
    match tcx.visibility(def_id) {
        rustc_middle::ty::Visibility::Public => h.write_str("Public"),
        rustc_middle::ty::Visibility::Restricted(parent) => {
            h.write_str(&format!("Restricted({:?})", tcx.def_path_hash(parent.into())));
        }
    }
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
    // `-> impl Trait` (also nested, as in `Option<impl Iterator>`, and in trait impls): the body picks the hidden
    // type, and callers are compiled against it (its layout, and direct calls to its methods). The signature only
    // names the opaque type, so `sig_hash` cannot see the hidden type change: a delta of this body alone would leave
    // every caller reading the new value as the old type. `async fn` returns an opaque future too, but its callers
    // only move it and poll it through the coroutine, which the delta recompiles and whose layout is checked.
    if !tcx.asyncness(def_id).is_async() && tcx.fn_sig(def_id).skip_binder().skip_binder().output().has_opaque_types() {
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

/// Span-offset-independent content hash for a HIR owner. Uses the owner's
/// source snippet (`hir_span_with_body().source_callsite()`) so inserting or
/// deleting lines above an item (or switching between cold non-incremental and
/// pruned incremental builds) never changes unrelated items' hashes.
fn owner_content_hash(tcx: TyCtxt<'_>, owner_id: rustc_hir::OwnerId) -> Option<String> {
    let sm = tcx.sess.source_map();
    let hir_id = tcx.local_def_id_to_hir_id(owner_id.def_id);
    let body_span = tcx.hir_span_with_body(hir_id).source_callsite();
    if let Ok(snippet) = sm.span_to_snippet(body_span)
        && !snippet.is_empty()
    {
        let mut h = Fnv64::new();
        h.write_str(&snippet);
        return Some(h.finish_hex());
    }
    let kind = tcx.def_kind(owner_id.def_id.to_def_id());
    if kind == DefKind::Use
        && let rustc_hir::ItemKind::Use(tree) = tcx.hir_expect_item(owner_id.def_id).kind
    {
        let mut h = Fnv64::new();
        h.write_str("synth-use");
        for seg in tree.prefix.segments {
            h.write_str(seg.ident.name.as_str());
        }
        return Some(h.finish_hex());
    }
    if kind == DefKind::ExternCrate
        && let rustc_hir::ItemKind::ExternCrate(orig, ident) = tcx.hir_expect_item(owner_id.def_id).kind
    {
        let mut h = Fnv64::new();
        h.write_str(&format!("synth-extern|{orig:?}|{}", ident.name));
        return Some(h.finish_hex());
    }
    let fp = tcx.hir_owner_nodes(owner_id).opt_hash?;
    Some(hash_fingerprint_hex(fp))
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

fn owner_canonical_file(
    tcx: TyCtxt<'_>,
    owner_id: rustc_hir::OwnerId,
    file_cache: &mut FxHashMap<rustc_span::SourceFileHash, Option<String>>,
) -> Option<String> {
    let span = tcx.def_span(owner_id.def_id).source_callsite();
    let sf = tcx.sess.source_map().lookup_source_file(span.lo());
    if let Some(cached) = file_cache.get(&sf.src_hash) {
        return cached.clone();
    }
    let resolved = match &sf.name {
        rustc_span::FileName::Real(real) => real.local_path().map(|p| {
            std::fs::canonicalize(p)
                .unwrap_or_else(|_| p.to_path_buf())
                .to_string_lossy()
                .into_owned()
        }),
        _ => None,
    };
    file_cache.insert(sf.src_hash, resolved.clone());
    resolved
}

/// Build a full `CrateAbiSnapshot` (used ONLY when saving a fresh baseline after a miss).
fn build_full_snapshot(tcx: TyCtxt<'_>, owners: &[(String, rustc_hir::OwnerId)]) -> Option<CrateAbiSnapshot> {
    let mir_keys: Vec<LocalDefId> = tcx.mir_keys(()).iter().copied().collect();
    let coro_map = build_async_coroutine_map(tcx, &mir_keys);

    let mut iface = Fnv64::new();
    hash_crate_header(tcx, &mut iface);
    let mut entries = BTreeMap::new();
    let mut non_fn_entries = BTreeMap::new();
    let mut file_owner_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut private_fn_files: BTreeMap<String, String> = BTreeMap::new();
    let mut file_cache: FxHashMap<rustc_span::SourceFileHash, Option<String>> = FxHashMap::default();

    for (key, owner_id) in owners {
        let canon_file = owner_canonical_file(tcx, *owner_id, &mut file_cache);
        if let Some(ref path_str) = canon_file {
            *file_owner_counts.entry(path_str.clone()).or_insert(0) += 1;
        }
        let local_def_id = owner_id.def_id;
        let def_id = local_def_id.to_def_id();
        let kind = tcx.def_kind(def_id);
        let content_hash = owner_content_hash(tcx, *owner_id)?;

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
            if async_layout.is_none()
                && !matches!(tcx.visibility(def_id), rustc_middle::ty::Visibility::Public)
                && let Some(path_str) = canon_file
            {
                private_fn_files.insert(key.clone(), path_str);
            }
            entries.insert(
                key.clone(),
                Entry {
                    sig_hash: compute_fn_sig_hash(tcx, def_id),
                    body_hash: content_hash,
                    async_layout,
                },
            );
        } else {
            let single = hash_non_eligible_owner(tcx, key, *owner_id, kind, &content_hash, &mut iface);
            non_fn_entries.insert(key.clone(), single);
        }
    }

    Some(CrateAbiSnapshot {
        non_fn_iface_hash: iface.finish_hex(),
        entries,
        non_fn_entries,
        file_owner_counts,
        private_fn_files,
    })
}

/// Fast-path diff against an existing `prev` baseline:
/// - Unchanged eligible functions (`opt_hash == prev_entry.body_hash`) skip ALL `TyCtxt`
///   queries (`fn_sig`, `generics_of`, `codegen_fn_attrs`, `asyncness`, `layout_of`).
/// - When `pruned` is true and `changed_files` is non-empty, only owners belonging to
///   `changed_files` are hash-compared (untouched files had their bodies pruned to
///   `{ loop {} }`), while per-file owner counts and per-owner non-fn hashes inside
///   `changed_files` are strictly verified.
/// - Only the `0..=MAX_DELTA_ROOTS` changed functions are checked for ABI/layout stability.
/// Returns `Ok(dirty_list)` on a clean body-only match, or `Err(reason)` to fall back.
fn fast_diff_against_baseline(
    tcx: TyCtxt<'_>,
    owners: &[(String, rustc_hir::OwnerId)],
    prev: &CrateAbiSnapshot,
    changed_files: &[PathBuf],
    pruned: bool,
) -> Result<(Vec<(LocalDefId, Option<LocalDefId>)>, FxHashSet<DefId>), String> {
    let mut changed: Vec<(LocalDefId, &Entry)> = Vec::new();
    let mut new_private_fn_ids: FxHashSet<DefId> = FxHashSet::default();

    if pruned && !changed_files.is_empty() {
        let mut changed_canon: FxHashSet<String> = FxHashSet::default();
        for p in changed_files {
            let c = std::fs::canonicalize(p)
                .unwrap_or_else(|_| p.clone())
                .to_string_lossy()
                .into_owned();
            changed_canon.insert(c);
        }
        let mut file_cache: FxHashMap<rustc_span::SourceFileHash, Option<String>> = FxHashMap::default();
        let mut seen_per_file: FxHashMap<String, usize> = FxHashMap::default();
        let mut new_private_fns_per_file: FxHashMap<String, usize> = FxHashMap::default();
        let mut dummy_iface = Fnv64::new();

        for (key, owner_id) in owners {
            let Some(file_str) = owner_canonical_file(tcx, *owner_id, &mut file_cache) else {
                continue;
            };
            if !changed_canon.contains(&file_str) {
                continue;
            }
            *seen_per_file.entry(file_str.clone()).or_insert(0) += 1;

            let content_hash = owner_content_hash(tcx, *owner_id)
                .ok_or_else(|| "missing HIR content hash".to_string())?;
            if let Some(prev_entry) = prev.entries.get(key) {
                if content_hash != prev_entry.body_hash {
                    if changed.len() >= MAX_DELTA_ROOTS {
                        return Err(format!("more than {MAX_DELTA_ROOTS} dirty functions"));
                    }
                    changed.push((owner_id.def_id, prev_entry));
                }
            } else if let Some(prev_other_hash) = prev.non_fn_entries.get(key) {
                let kind = tcx.def_kind(owner_id.def_id.to_def_id());
                if kind == DefKind::Mod {
                    continue;
                }
                let curr_hash = hash_non_eligible_owner(
                    tcx,
                    key,
                    *owner_id,
                    kind,
                    &content_hash,
                    &mut dummy_iface,
                );
                if curr_hash != *prev_other_hash {
                    return Err(format!(
                        "non-eligible item changed in edited file: {:?} {}",
                        kind,
                        tcx.def_path_str(owner_id.def_id.to_def_id())
                    ));
                }
            } else {
                // Allow newly added private, non-async, delta-eligible helper
                // functions/methods in the edited file: they cannot affect any
                // external crate's ABI, and `delta.rs`'s transitive worklist +
                // `patch.rs`'s `__WHIZZLER_P` segment place them alongside the
                // edited caller.
                let def_id = owner_id.def_id.to_def_id();
                let kind = tcx.def_kind(def_id);
                if is_delta_eligible_fn(tcx, def_id, kind)
                    && !tcx.asyncness(def_id).is_async()
                    && !matches!(tcx.visibility(def_id), rustc_middle::ty::Visibility::Public)
                {
                    new_private_fn_ids.insert(def_id);
                    *new_private_fns_per_file.entry(file_str).or_insert(0) += 1;
                } else {
                    return Err("new owner added in edited file".to_string());
                }
            }
        }

        let mut seen_keys: FxHashSet<&str> = FxHashSet::default();
        for (key, _) in owners {
            seen_keys.insert(key.as_str());
        }
        for cf in &changed_canon {
            let expected = prev.file_owner_counts.get(cf).copied().unwrap_or(0);
            let added = new_private_fns_per_file.get(cf).copied().unwrap_or(0);
            let deleted = prev
                .private_fn_files
                .iter()
                .filter(|(k, p)| *p == cf && !seen_keys.contains(k.as_str()))
                .count();
            let actual = seen_per_file.get(cf).copied().unwrap_or(0);
            if actual + deleted != expected + added {
                return Err(format!(
                    "owner count changed in {cf} ({actual} vs {})",
                    expected + added - deleted.min(expected + added)
                ));
            }
        }
    } else {
        let mut iface = Fnv64::new();
        hash_crate_header(tcx, &mut iface);

        let mut seen_eligible = 0usize;

        for (key, owner_id) in owners {
            let content_hash = owner_content_hash(tcx, *owner_id)
                .ok_or_else(|| "missing HIR content hash".to_string())?;
            if let Some(prev_entry) = prev.entries.get(key) {
                seen_eligible += 1;
                if content_hash != prev_entry.body_hash {
                    if changed.len() >= MAX_DELTA_ROOTS {
                        return Err(format!("more than {MAX_DELTA_ROOTS} dirty functions"));
                    }
                    changed.push((owner_id.def_id, prev_entry));
                }
            } else {
                let kind = tcx.def_kind(owner_id.def_id.to_def_id());
                let _ = hash_non_eligible_owner(tcx, key, *owner_id, kind, &content_hash, &mut iface);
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
    }

    if changed.is_empty() {
        return Ok((Vec::new(), new_private_fn_ids));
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
            return Err(format!(
                "edited fn signature or attrs changed ({})",
                tcx.def_path_str(def_id)
            ));
        }
        if tcx.asyncness(def_id).is_async() {
            let map = coro_map.get_or_insert_with(|| {
                let mir_keys: Vec<LocalDefId> = tcx.mir_keys(()).iter().copied().collect();
                build_async_coroutine_map(tcx, &mir_keys)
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

    Ok((dirty_defs, new_private_fn_ids))
}

/// Entry point called from `whizzlerd`'s `Callbacks::after_analysis` when `delta_rlib` is set.
///
/// Returns:
/// - `Ok(true)` if a delta `.o` (or clean no-op) was handled and `whizzlerd` should return `Compilation::Stop`.
/// - `Ok(false)` to fall through to normal full compilation (`Compilation::Continue`).
/// - `Err(msg)` if the crate has compilation errors.
pub(crate) fn try_compile_delta(
    tcx: TyCtxt<'_>,
    rlib_path: &Path,
    changed_files: &[PathBuf],
    pruned: bool,
) -> Result<bool, String> {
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
        remove_delta_sidecars(rlib_path);
        if pruned {
            // NEVER overwrite .whizzler-abi from a pruned compilation!
            eprintln!("[whizzler-delta] pruned miss: {reason}");
            return Ok(false);
        }
        let t_snap = Instant::now();
        if let Some(curr) = build_full_snapshot(tcx, &owners) {
            let _ = write_atomic(&abi_file, curr.serialize().as_bytes());
        }
        trace(&format!(
            "miss: {reason} (saved baseline in {:.1}ms)",
            t_snap.elapsed().as_secs_f64() * 1e3
        ));
        Ok(false)
    };

    let is_rlib = rlib_path.extension().and_then(|e| e.to_str()) == Some("rlib");
    if is_rlib && !base_rlib_path(rlib_path).is_file() {
        return save_baseline_and_continue("no baseline .whizzler-base-rlib yet");
    }
    let Ok(prev_text) = fs::read_to_string(&abi_file) else {
        return save_baseline_and_continue("no baseline .whizzler-abi");
    };
    let Some(prev) = CrateAbiSnapshot::parse(&prev_text) else {
        return save_baseline_and_continue("failed to parse .whizzler-abi");
    };

    let (dirty_defs, new_private_fn_ids) = match fast_diff_against_baseline(tcx, &owners, &prev, changed_files, pruned) {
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
                        && (new_private_fn_ids.contains(&def_id)
                            || (tcx.def_kind(def_id) == DefKind::Closure
                                && (dirty_owner_ids.iter().any(|&root_id| is_descendant_of(tcx, def_id, root_id))
                                    || new_private_fn_ids.iter().any(|&helper_id| is_descendant_of(tcx, def_id, helper_id))))));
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
