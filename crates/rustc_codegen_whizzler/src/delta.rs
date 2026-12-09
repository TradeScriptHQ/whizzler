//! Incremental delta-compile path for `whizzlerd` (`Callbacks::after_analysis`).
//!
//! On warm dev builds of macOS ARM64 workspace `.rlib` crates, `try_compile_delta`
//! compares the crate's pre-computed HIR interface and body hashes against the
//! `.whizzler-abi` baseline written by the last full compile:
//!
//! - If only 1..=32 non-generic, non-`#[inline]`, non-`const` function bodies
//!   (including `async fn` bodies whose coroutine `(size, align)` is unchanged)
//!   differ from the baseline `.rlib`, this lowers ONLY those dirty roots (plus
//!   their child closures and transitive generic/shim callees) into
//!   `<rlib>.whizzler-delta.o` + `<rlib>.whizzler-delta.roots` and returns
//!   `Ok(true)` so `whizzlerd` returns `Compilation::Stop` — skipping `.rmeta`,
//!   full mono-walk, CGU partitioning, and `.rlib` archiving.
//! - On any interface, signature, generic, `#[inline]`, `const`/`static`, ADT,
//!   or `async fn` coroutine layout change, this refreshes `.whizzler-abi`,
//!   deletes any stale delta sidecars, and returns `Ok(false)` (`Compilation::Continue`).

use std::collections::BTreeMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use rustc_attr_ir::InlineAttr;
use rustc_hash::FxHashSet;
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LOCAL_CRATE, LocalDefId};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::ty::{GenericParamDefKind, Instance, InstanceKind, PseudoCanonicalInput, TyCtxt, TypingEnv};
use rustc_session::config::OptLevel;
use rustc_target::spec::Arch;

use crate::base::ModuleCx;

const ABI_VERSION: &str = "whizzler-abi-v1";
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
    body_hash: String,
    /// `Some((size, align))` for `async fn`s whose coroutine layout is tracked.
    async_layout: Option<(u64, u64)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CrateAbiSnapshot {
    iface_hash: String,
    entries: BTreeMap<String, Entry>,
}

impl CrateAbiSnapshot {
    fn serialize(&self) -> String {
        let mut out = String::with_capacity(self.entries.len() * 64 + 64);
        out.push_str(ABI_VERSION);
        out.push('\n');
        out.push_str("iface ");
        out.push_str(&self.iface_hash);
        out.push('\n');
        for (key, e) in &self.entries {
            match e.async_layout {
                Some((sz, al)) => {
                    out.push_str(&format!("async {key} {sz} {al} {}\n", e.body_hash));
                }
                None => {
                    out.push_str(&format!("fn {key} {}\n", e.body_hash));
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
        let iface_hash = iface_line.strip_prefix("iface ")?.trim().to_string();
        let mut entries = BTreeMap::new();
        for line in lines {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts.as_slice() {
                ["fn", key, body_hash] => {
                    entries.insert(
                        (*key).to_string(),
                        Entry {
                            body_hash: (*body_hash).to_string(),
                            async_layout: None,
                        },
                    );
                }
                ["async", key, sz, al, body_hash] => {
                    let sz = sz.parse::<u64>().ok()?;
                    let al = al.parse::<u64>().ok()?;
                    entries.insert(
                        (*key).to_string(),
                        Entry {
                            body_hash: (*body_hash).to_string(),
                            async_layout: Some((sz, al)),
                        },
                    );
                }
                _ => return None,
            }
        }
        Some(Self { iface_hash, entries })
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

/// Find the coroutine `LocalDefId` belonging to an `async fn` `owner_def_id`, if unique.
fn find_async_coroutine(tcx: TyCtxt<'_>, owner_def_id: LocalDefId, mir_keys: &[LocalDefId]) -> Option<LocalDefId> {
    let target = owner_def_id.to_def_id();
    let mut found = None;
    for &key in mir_keys {
        if tcx.coroutine_kind(key.to_def_id()).is_some() {
            let mut cur = tcx.opt_parent(key.to_def_id());
            while let Some(p) = cur {
                if p == target {
                    if found.is_some() {
                        // Multiple coroutines inside one async fn: fail closed.
                        return None;
                    }
                    found = Some(key);
                    break;
                }
                if !p.is_local() {
                    break;
                }
                cur = tcx.opt_parent(p);
            }
        }
    }
    found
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

fn build_snapshot<'tcx>(
    tcx: TyCtxt<'tcx>,
) -> Option<(CrateAbiSnapshot, BTreeMap<String, (LocalDefId, Option<LocalDefId>)>)> {
    let mir_keys: Vec<LocalDefId> = tcx.mir_keys(()).iter().copied().collect();

    // Sort all HIR owners deterministically by DefPathHash so iface_hash is order-independent.
    let mut owners: Vec<(String, rustc_hir::OwnerId)> = tcx
        .hir_crate_items(())
        .owners()
        .map(|owner_id| {
            let dph = tcx.def_path_hash(owner_id.def_id.to_def_id());
            (format!("{:016x}{:016x}", dph.0.split().0.as_u64(), dph.0.split().1.as_u64()), owner_id)
        })
        .collect();
    owners.sort_by(|a, b| a.0.cmp(&b.0));

    let mut iface = Fnv64::new();
    iface.write_str(ABI_VERSION);
    iface.write_str(tcx.crate_name(LOCAL_CRATE).as_str());
    for ct in tcx.crate_types() {
        iface.write_str(&format!("{ct:?}"));
    }
    iface.write_str(&format!("{:?}", tcx.sess.opts.optimize));

    let mut entries = BTreeMap::new();
    let mut key_to_def = BTreeMap::new();

    for (key, owner_id) in owners {
        let local_def_id = owner_id.def_id;
        let def_id = local_def_id.to_def_id();
        let kind = tcx.def_kind(def_id);
        let nodes_hash = tcx.hir_owner_nodes(owner_id).opt_hash?;

        iface.write_str(&key);
        iface.write_str(&format!("{kind:?}"));

        let is_fn_kind = matches!(kind, DefKind::Fn | DefKind::AssocFn);
        let mut eligible = false;
        let mut coro_opt = None;
        let mut async_layout = None;

        if is_fn_kind && !has_type_or_const_generics(tcx, def_id) && !tcx.is_const_fn(def_id) {
            let attrs = tcx.codegen_fn_attrs(def_id);
            let inline_ok = matches!(attrs.inline, InlineAttr::None | InlineAttr::Never);
            let flags_ok = !attrs.flags.contains(CodegenFnAttrFlags::NAKED)
                && !attrs.flags.contains(CodegenFnAttrFlags::TRACK_CALLER);
            if inline_ok && flags_ok {
                if tcx.asyncness(def_id).is_async() {
                    if let Some(coro) = find_async_coroutine(tcx, local_def_id, &mir_keys)
                        && let Some(layout) = coroutine_layout(tcx, coro)
                    {
                        eligible = true;
                        coro_opt = Some(coro);
                        async_layout = Some(layout);
                    }
                } else {
                    eligible = true;
                }
            }
        }

        if eligible {
            // Fold resolved signature + visibility + semantic codegen attrs (no Spans!) into iface_hash
            // so any signature, attribute, or imported-type change affecting this function's ABI forces a full compile.
            let attrs = tcx.codegen_fn_attrs(def_id);
            iface.write_str(&format!("{:?}", tcx.fn_sig(def_id).skip_binder()));
            iface.write_str(&format!("{:?}", tcx.visibility(def_id)));
            iface.write_str(&format!(
                "{:?}|{:?}|{:?}|{:?}|{:?}",
                attrs.flags, attrs.inline, attrs.symbol_name, attrs.link_section, attrs.linkage
            ));
            iface.write_str(&format!("{:?}", tcx.asyncness(def_id)));
            let mut bh = Fnv64::new();
            nodes_hash.hash(&mut bh);
            entries.insert(
                key.clone(),
                Entry {
                    body_hash: bh.finish_hex(),
                    async_layout,
                },
            );
            key_to_def.insert(key, (local_def_id, coro_opt));
        } else if kind == DefKind::Mod {
            // A module's `nodes_hash` includes its outer file Span, which shifts whenever any function
            // body in that file changes length. Hash its visibility and resolved children (including
            // `use` re-exports) instead; every item inside the module is also hashed by its own owner.
            iface.write_str(&format!("{:?}", tcx.visibility(def_id)));
            for child in tcx.module_children_local(owner_id.def_id) {
                iface.write_str(&format!(
                    "child|{}|{:?}|{:?}",
                    child.ident.name, child.res, child.vis
                ));
            }
        } else {
            // Any other non-eligible item (struct/enum/trait/impl/generic/inline/const/static/etc.)
            // folds its full HIR hash into iface_hash so any edit forces a full compile.
            nodes_hash.hash(&mut iface);
        }
    }

    Some((
        CrateAbiSnapshot {
            iface_hash: iface.finish_hex(),
            entries,
        },
        key_to_def,
    ))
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

    let Some((curr, key_to_def)) = build_snapshot(tcx) else {
        trace("miss: build_snapshot returned None");
        remove_delta_sidecars(rlib_path);
        return Ok(false);
    };
    let abi_file = abi_path(rlib_path);

    let save_baseline_and_continue = || -> Result<bool, String> {
        let _ = write_atomic(&abi_file, curr.serialize().as_bytes());
        remove_delta_sidecars(rlib_path);
        Ok(false)
    };

    if !base_rlib_path(rlib_path).is_file() {
        trace("miss: no baseline .whizzler-base.rlib yet");
        return save_baseline_and_continue();
    }
    let Ok(prev_text) = fs::read_to_string(&abi_file) else {
        trace("miss: no baseline .whizzler-abi");
        return save_baseline_and_continue();
    };
    let Some(prev) = CrateAbiSnapshot::parse(&prev_text) else {
        trace("miss: failed to parse .whizzler-abi");
        return save_baseline_and_continue();
    };

    if prev.iface_hash != curr.iface_hash || prev.entries.len() != curr.entries.len() {
        trace(&format!(
            "miss: iface changed ({} vs {}, entries {} vs {})",
            prev.iface_hash,
            curr.iface_hash,
            prev.entries.len(),
            curr.entries.len()
        ));
        return save_baseline_and_continue();
    }

    let mut dirty_keys: Vec<&String> = Vec::new();
    for (key, curr_entry) in &curr.entries {
        let Some(prev_entry) = prev.entries.get(key) else {
            return save_baseline_and_continue();
        };
        // If an async fn's coroutine size or align changed, downstream callers must recompile.
        if curr_entry.async_layout != prev_entry.async_layout {
            trace(&format!(
                "miss: async layout changed for {key}: {:?} -> {:?}",
                prev_entry.async_layout, curr_entry.async_layout
            ));
            return save_baseline_and_continue();
        }
        if curr_entry.body_hash != prev_entry.body_hash {
            dirty_keys.push(key);
        }
    }

    if dirty_keys.is_empty() {
        // 0 functions differ from the baseline .rlib (e.g. comment edit or reverted edit).
        remove_delta_sidecars(rlib_path);
        return Ok(true);
    }

    if dirty_keys.len() > MAX_DELTA_ROOTS {
        return save_baseline_and_continue();
    }

    // Collect dirty root instances and any child closures inside them.
    let mir_keys: Vec<LocalDefId> = tcx.mir_keys(()).iter().copied().collect();
    let mut roots: Vec<Instance<'_>> = Vec::new();
    let mut child_closures: Vec<Instance<'_>> = Vec::new();
    let mut dirty_owner_ids: Vec<DefId> = Vec::new();

    for key in &dirty_keys {
        let Some(&(owner_def, coro_opt)) = key_to_def.get(*key) else {
            return save_baseline_and_continue();
        };
        let owner_id = owner_def.to_def_id();
        dirty_owner_ids.push(owner_id);
        if let Some(coro_def) = coro_opt {
            // For async fn, normalize/erase regions on the coroutine type so its GenericArgs
            // form a valid monomorphized Instance.
            let coro_ty = tcx.normalize_erasing_regions(
                TypingEnv::fully_monomorphized(),
                tcx.type_of(coro_def.to_def_id()).instantiate_identity(),
            );
            if let rustc_middle::ty::TyKind::Coroutine(cid, cargs) = *coro_ty.kind() {
                roots.push(Instance::new_raw(cid, cargs));
            } else {
                return save_baseline_and_continue();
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
            return save_baseline_and_continue();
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
            return save_baseline_and_continue();
        }
        mcx.declare_instance_with_attrs(inst, crate::backend::ir::Linkage::Local, &attrs);
        worklist.push(inst);
    }

    // Lower roots + child closures + any transitive generic/shim callees they reference.
    // Unchanged non-generic local functions stay Linkage::Import so patch.rs resolves them
    // straight to the executable's existing LC_SYMTAB addresses.
    while let Some(inst) = worklist.pop() {
        crate::base::codegen_fn(&mut mcx, inst);
        if !mcx.asm.is_empty() {
            return save_baseline_and_continue();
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
                // Only lower child closures of the dirty roots and compiler-synthesized shims
                // directly; leave already-linked crate/dependency functions and generics as
                // Linkage::Import so patch.rs resolves them straight to exe.sym_addrs without
                // pulling megabytes of transitive generics into the delta `.o`.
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
                return save_baseline_and_continue();
            }
            mcx.module.decls.funcs[fid.index()].linkage = crate::backend::ir::Linkage::Local;
            lowered.insert(callee);
            worklist.push(callee);
        }
    }

    mcx.finalize_constants();
    let opts = crate::driver::compile_options(tcx);
    let obj_bytes = match crate::backend::compile_module(mcx.module, &opts) {
        Ok(b) => b,
        Err(e) => {
            trace(&format!("miss: compile_module failed: {e}"));
            return save_baseline_and_continue();
        }
    };

    let roots_text = root_symbols.join("\n") + "\n";
    if write_atomic(&delta_obj_path(rlib_path), &obj_bytes).is_err()
        || write_atomic(&delta_roots_path(rlib_path), roots_text.as_bytes()).is_err()
    {
        trace("miss: failed to write delta sidecars");
        return save_baseline_and_continue();
    }

    trace(&format!("hit: emitted {} root(s) ({} bytes)", root_symbols.len(), obj_bytes.len()));
    Ok(true)
}
