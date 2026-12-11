//! Zero-Cargo fast-edit bypass for `whizzler build` on Apple Silicon (`TS-995`).
//!
//! Records the workspace crate compilation graph (`fast-crates/*.json`), linked
//! executables (`fast-bins/*.json`), and build manifests (`fast-state.json`)
//! under `<profile>/.whizzler-delta/`.
//!
//! On subsequent `whizzler build` runs, checks manifest and `.d` source mtimes
//! in ~5ms. When only `.rs` file(s) inside ONE workspace library changed since
//! the last full build, invokes `whizzlerd` directly (with adaptive `-Z threads`
//! and `FileLoader` AST body-pruning of untouched `.rs` files) and patches the
//! target executable in-place via `TS-994` (`mmap` + incremental codesign).
//!
//! Fail-closed: any manifest change, multi-crate edit, non-`.rs` edit, deleted
//! file, compile error, ABI/macro/signature change, or patcher fallback deletes
//! stale sidecars and transparently falls through to normal Cargo.

use std::ffi::OsStr;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

use whizzler_object::patch::{
    PatchOutcome, patch_macho_arm64_with_roots, patch_macho_arm64_with_roots_and_symbol_index,
    prepare_patchable_base,
};

fn trace(msg: &str) {
    if std::env::var_os("WHIZZLER_FAST_EDIT_TRACE").as_deref() == Some(OsStr::new("1")) {
        eprintln!("[whizzler-fast-edit] {msg}");
    }
}

pub fn delta_dir_for_profile(profile_dir: &Path) -> PathBuf {
    profile_dir.join(".whizzler-delta")
}

fn delta_dir_for_artifact(artifact: &Path) -> PathBuf {
    let base = artifact
        .ancestors()
        .find(|a| a.file_name().is_some_and(|n| n == "debug" || n == "release"))
        .or_else(|| artifact.parent())
        .unwrap_or_else(|| Path::new("."));
    base.join(".whizzler-delta")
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

fn cow_clone(src: &Path, dst: &Path) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    unsafe extern "C" {
        fn clonefile(
            src: *const libc::c_char,
            dst: *const libc::c_char,
            flags: u32,
        ) -> libc::c_int;
    }
    if let (Ok(c_src), Ok(c_dst)) = (
        CString::new(src.as_os_str().as_bytes()),
        CString::new(dst.as_os_str().as_bytes()),
    ) {
        let _ = fs::remove_file(dst);
        // SAFETY: both paths are valid NUL-terminated C strings.
        if unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) } == 0 {
            return Ok(());
        }
    }
    let _ = fs::remove_file(dst);
    fs::copy(src, dst).map(|_| ())
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileStamp {
    path: PathBuf,
    mtime_nanos: u128,
    size: u64,
}

fn stamp_file(path: &Path) -> Option<FileStamp> {
    let meta = fs::metadata(path).ok()?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some(FileStamp {
        path: path.to_path_buf(),
        mtime_nanos,
        size: meta.size(),
    })
}

impl FileStamp {
    fn to_json(&self) -> serde_json::Value {
        serde_json::json!([
            self.path.to_string_lossy(),
            self.mtime_nanos.to_string(),
            self.size,
        ])
    }

    fn from_json(v: &serde_json::Value) -> Option<Self> {
        let arr = v.as_array()?;
        let path = PathBuf::from(arr.first()?.as_str()?);
        let mtime_nanos = arr.get(1)?.as_str()?.parse::<u128>().ok()?;
        let size = arr.get(2)?.as_u64()?;
        Some(Self {
            path,
            mtime_nanos,
            size,
        })
    }

    /// Returns `Some(true)` if unchanged, `Some(false)` if modified, `None` if missing.
    fn check(&self) -> Option<bool> {
        let curr = stamp_file(&self.path)?;
        Some(curr.mtime_nanos == self.mtime_nanos && curr.size == self.size)
    }
}

/// Parse a rustc Makefile `.d` dep-info file into its deduplicated input file paths.
fn parse_dep_info_files(dep_info_path: &Path, cwd: &Path) -> Option<Vec<PathBuf>> {
    let text = fs::read_to_string(dep_info_path).ok()?;
    parse_dep_info_str(&text, cwd)
}

fn parse_dep_info_str(text: &str, cwd: &Path) -> Option<Vec<PathBuf>> {
    // Join Makefile line continuations (`\\\n`).
    let mut joined = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'\n') {
            chars.next();
            joined.push(' ');
        } else if c == '\\' && chars.peek() == Some(&'\r') {
            chars.next();
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            joined.push(' ');
        } else {
            joined.push(c);
        }
    }

    // First rule line (`<target>: <dep1> <dep2> ...`) lists all source/include inputs.
    let first_line = joined.lines().find(|l| l.contains(':'))?;
    // Find the first unescaped `:` followed by whitespace or EOL (avoids Windows drive letters).
    let bytes = first_line.as_bytes();
    let mut colon_pos = None;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b':' && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace()) {
            colon_pos = Some(i);
            break;
        }
        i += 1;
    }
    let rhs = &first_line[colon_pos? + 1..];

    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut cur = String::new();
    let mut it = rhs.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\\' {
            if let Some(&next) = it.peek()
                && (next == ' ' || next == '\\' || next == ':')
            {
                cur.push(next);
                it.next();
                continue;
            }
            cur.push(c);
        } else if c.is_whitespace() {
            if !cur.is_empty() {
                let p = PathBuf::from(&cur);
                let abs = if p.is_absolute() { p } else { cwd.join(p) };
                if seen.insert(abs.clone()) {
                    out.push(abs);
                }
                cur.clear();
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        let p = PathBuf::from(&cur);
        let abs = if p.is_absolute() { p } else { cwd.join(p) };
        if seen.insert(abs.clone()) {
            out.push(abs);
        }
    }
    Some(out)
}

/// Strip any `-Zthreads=...` / `-Z threads=...` arguments so fast-edit can inject
/// adaptive thread count.
fn strip_threads_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-Z" {
            if let Some(next) = args.get(i + 1)
                && next.starts_with("threads=")
            {
                i += 2;
                continue;
            }
        } else if a.starts_with("-Zthreads=") {
            i += 1;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    out
}

/// Derive `<profile>/<bin_name>` from either:
/// - `<profile>/deps/<bin_name>-<16hex>` (classic Cargo layout)
/// - `<profile>/build/<pkg>/<hash>/out/<bin_name>` (Cargo `-Z build-dir-layout`)
fn derive_profile_bin(output: &Path) -> Option<PathBuf> {
    let parent = output.parent()?;
    let fname = output.file_name()?.to_str()?;
    if parent.file_name().and_then(|n| n.to_str()) == Some("deps") {
        let profile_dir = parent.parent()?;
        let (stem, hash) = fname.rsplit_once('-')?;
        if stem.is_empty() || hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let hyphen = profile_dir.join(stem.replace('_', "-"));
        if hyphen.is_file() {
            return Some(hyphen);
        }
        return Some(profile_dir.join(stem));
    }
    if parent.file_name().and_then(|n| n.to_str()) == Some("out") {
        // <profile>/build/<pkg>/<hash>/out/<bin_name>
        let hash_dir = parent.parent()?;
        let pkg_dir = hash_dir.parent()?;
        let build_dir = pkg_dir.parent()?;
        if build_dir.file_name().and_then(|n| n.to_str()) == Some("build")
            && let Some(profile_dir) = build_dir.parent()
        {
            let hyphen = profile_dir.join(fname.replace('_', "-"));
            if hyphen.is_file() {
                return Some(hyphen);
            }
            if let Some(pkg) = pkg_dir.file_name().and_then(|n| n.to_str()) {
                let pkg_bin = profile_dir.join(pkg);
                if pkg_bin.is_file() {
                    return Some(pkg_bin);
                }
            }
            return Some(profile_dir.join(fname));
        }
    }
    None
}

/// Record a workspace library crate's baseline metadata after a full incremental build.
/// Called from `wrapper.rs` when `!hit && exit == 0 && delta.is_some()`.
pub fn record_crate(
    rlib: &Path,
    dep_info: &Path,
    cwd: &str,
    rargs: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    bootstrap: bool,
) {
    let Some(rlib_name) = rlib.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let Some(dep_files) = parse_dep_info_files(dep_info, Path::new(cwd)) else {
        return;
    };
    let mut baseline_files = Vec::with_capacity(dep_files.len());
    for p in dep_files {
        if let Some(st) = stamp_file(&p) {
            baseline_files.push(st);
        }
    }
    if baseline_files.is_empty() {
        return;
    }

    let mut all_args = Vec::with_capacity(rargs.len() + extra.len());
    all_args.extend_from_slice(rargs);
    all_args.extend_from_slice(extra);
    let clean_args = strip_threads_args(&all_args);

    let mut env: Vec<(String, String)> = Vec::new();
    for (k, v) in std::env::vars() {
        if matches!(
            k.as_str(),
            "__WHIZZLER_WRAPPER"
                | "RUSTC_WRAPPER"
                | "RUSTC_WORKSPACE_WRAPPER"
                | "CARGO_MAKEFLAGS"
                | "MAKEFLAGS"
        ) {
            continue;
        }
        env.push((k, v));
    }
    if let Some(sdk) = sdkroot {
        env.push(("SDKROOT".to_string(), sdk.to_string()));
    }
    if bootstrap {
        env.push(("RUSTC_BOOTSTRAP".to_string(), "1".to_string()));
    }

    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").ok();
    let workspace_root = std::env::var("__WHIZZLER_WORKSPACE_ROOT").ok();
    let config_id = std::env::var("__WHIZZLER_CONFIG_ID").ok();

    let payload = serde_json::json!({
        "rlib": rlib.to_string_lossy(),
        "dep_info": dep_info.to_string_lossy(),
        "cwd": cwd,
        "args": clean_args,
        "env": env,
        "manifest_dir": manifest_dir,
        "workspace_root": workspace_root,
        "config_id": config_id,
        "baseline_files": baseline_files.iter().map(FileStamp::to_json).collect::<Vec<_>>(),
    });
    let path = delta_dir_for_artifact(rlib)
        .join("fast-crates")
        .join(format!("{rlib_name}.json"));
    if let Ok(bytes) = serde_json::to_vec(&payload) {
        let _ = write_atomic(&path, &bytes);
    }
}

/// Record a linked executable's metadata after a full `ld64` link saves `prev_bin`.
/// Called from `patch_link.rs`.
pub fn record_bin(output: &Path, prev_bin: &Path, rlibs: &[PathBuf]) {
    let Some(bin_name) = output.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let prep_bin = prev_bin.with_extension("prev.prepared");
    let profile_bin = derive_profile_bin(output);
    let config_id = std::env::var("__WHIZZLER_CONFIG_ID").ok();

    let payload = serde_json::json!({
        "output": output.to_string_lossy(),
        "profile_bin": profile_bin.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "prev_bin": prev_bin.to_string_lossy(),
        "prep_bin": prep_bin.to_string_lossy(),
        "rlibs": rlibs.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
        "config_id": config_id,
    });
    let path = delta_dir_for_artifact(output)
        .join("fast-bins")
        .join(format!("{bin_name}.json"));
    if let Ok(bytes) = serde_json::to_vec(&payload) {
        let _ = write_atomic(&path, &bytes);
    }
}

/// Record top-level build state (`config_id`, `cargo_args`, `cwd`, manifest stamps)
/// after a successful Cargo `build`/`b` run in `front.rs`.
pub fn record_build_state(
    profile_dir: &Path,
    config_id: &str,
    cargo_args: &[String],
    cwd: &Path,
    workspace_root: Option<&Path>,
) {
    let delta_dir = delta_dir_for_profile(profile_dir);
    let crates_dir = delta_dir.join("fast-crates");
    if !crates_dir.is_dir() {
        return;
    }

    let mut manifest_paths = std::collections::BTreeSet::new();
    if let Some(root) = workspace_root {
        manifest_paths.insert(root.join("Cargo.toml"));
        manifest_paths.insert(root.join("Cargo.lock"));
    }
    manifest_paths.insert(cwd.join("Cargo.toml"));
    manifest_paths.insert(cwd.join("Cargo.lock"));

    if let Ok(entries) = fs::read_dir(&crates_dir) {
        for entry in entries.flatten() {
            if let Ok(bytes) = fs::read(entry.path())
                && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes)
                && let Some(mdir) = v.get("manifest_dir").and_then(|x| x.as_str())
            {
                let md = PathBuf::from(mdir);
                manifest_paths.insert(md.join("Cargo.toml"));
                let build_rs = md.join("build.rs");
                if build_rs.is_file() {
                    manifest_paths.insert(build_rs);
                }
            }
        }
    }

    let manifests: Vec<serde_json::Value> = manifest_paths
        .iter()
        .filter_map(|p| stamp_file(p).map(|st| st.to_json()))
        .collect();

    let payload = serde_json::json!({
        "config_id": config_id,
        "cargo_args": cargo_args,
        "cwd": cwd.to_string_lossy(),
        "manifests": manifests,
    });
    if let Ok(bytes) = serde_json::to_vec(&payload) {
        let _ = write_atomic(&delta_dir.join("fast-state.json"), &bytes);
    }
}

struct CrateRecord {
    rlib: PathBuf,
    cwd: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    baseline_files: Vec<FileStamp>,
}

impl CrateRecord {
    fn from_file(path: &Path) -> Option<Self> {
        let bytes = fs::read(path).ok()?;
        let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        let rlib = PathBuf::from(v.get("rlib")?.as_str()?);
        let cwd = v.get("cwd")?.as_str()?.to_string();
        let args = v
            .get("args")?
            .as_array()?
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect();
        let env = v
            .get("env")?
            .as_array()?
            .iter()
            .filter_map(|pair| {
                let a = pair.as_array()?;
                Some((
                    a.first()?.as_str()?.to_string(),
                    a.get(1)?.as_str()?.to_string(),
                ))
            })
            .collect();
        let baseline_files = v
            .get("baseline_files")?
            .as_array()?
            .iter()
            .map(FileStamp::from_json)
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            rlib,
            cwd,
            args,
            env,
            baseline_files,
        })
    }
}

struct BinRecord {
    output: PathBuf,
    profile_bin: Option<PathBuf>,
    prev_bin: PathBuf,
    prep_bin: PathBuf,
    rlibs: Vec<PathBuf>,
}

impl BinRecord {
    fn from_file(path: &Path) -> Option<Self> {
        let bytes = fs::read(path).ok()?;
        let v: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        let output = PathBuf::from(v.get("output")?.as_str()?);
        let profile_bin = v
            .get("profile_bin")
            .and_then(|x| x.as_str())
            .map(PathBuf::from);
        let prev_bin = PathBuf::from(v.get("prev_bin")?.as_str()?);
        let prep_bin = PathBuf::from(v.get("prep_bin")?.as_str()?);
        let rlibs = v
            .get("rlibs")?
            .as_array()?
            .iter()
            .filter_map(|x| x.as_str().map(PathBuf::from))
            .collect();
        Some(Self {
            output,
            profile_bin,
            prev_bin,
            prep_bin,
            rlibs,
        })
    }
}

fn remove_delta_sidecars(delta_dir: &Path, rlib: &Path) {
    let name = rlib.file_name().and_then(|n| n.to_str()).unwrap_or("lib");
    let _ = fs::remove_file(delta_dir.join(format!("{name}.whizzler-delta.o")));
    let _ = fs::remove_file(delta_dir.join(format!("{name}.whizzler-delta.roots")));
}

fn update_profile_bin(deps_bin: &Path, profile_bin: &Path) -> std::io::Result<()> {
    let tmp = profile_bin.with_extension(format!("whizzler-fast-{}", std::process::id()));
    let _ = fs::remove_file(&tmp);
    if fs::hard_link(deps_bin, &tmp).is_err() {
        cow_clone(deps_bin, &tmp)?;
    }
    fs::rename(&tmp, profile_bin).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

/// Attempt a zero-Cargo fast edit in ~5ms + direct `whizzlerd` + TS-994 mmap patch.
/// Returns `Some(0)` if the edit was compiled and patched cleanly, or `None` to fall
/// straight through to normal Cargo.
pub fn try_fast_edit(
    profile_dir: &Path,
    config_id: &str,
    cargo_args: &[String],
    cwd: &Path,
    allow_nightly_flags: bool,
    patcher_refused: &mut bool,
) -> Option<i32> {
    if std::env::var_os("WHIZZLER_FAST_EDIT").as_deref() == Some(OsStr::new("0"))
        || std::env::var_os("WHIZZLER_DELTA").as_deref() == Some(OsStr::new("0"))
    {
        return None;
    }

    let t0 = Instant::now();
    let delta_dir = delta_dir_for_profile(profile_dir);
    let state_bytes = fs::read(delta_dir.join("fast-state.json")).ok()?;
    let state: serde_json::Value = serde_json::from_slice(&state_bytes).ok()?;

    if state.get("config_id").and_then(|x| x.as_str()) != Some(config_id) {
        trace("miss: config_id changed");
        return None;
    }
    if state.get("cwd").and_then(|x| x.as_str()) != Some(cwd.to_string_lossy().as_ref()) {
        trace("miss: cwd changed");
        return None;
    }
    let strip_j = |args: &[&str]| -> Vec<String> {
        let mut out = Vec::with_capacity(args.len());
        let mut i = 0;
        while i < args.len() {
            if args[i] == "-j" {
                i += 2;
                continue;
            }
            if args[i].starts_with("-j") && args[i][2..].bytes().all(|b| b.is_ascii_digit()) {
                i += 1;
                continue;
            }
            out.push(args[i].to_string());
            i += 1;
        }
        out
    };
    let prev_raw: Vec<&str> = state
        .get("cargo_args")?
        .as_array()?
        .iter()
        .filter_map(|x| x.as_str())
        .collect();
    let curr_raw: Vec<&str> = cargo_args.iter().map(String::as_str).collect();
    if strip_j(&prev_raw) != strip_j(&curr_raw) {
        trace("miss: cargo_args changed");
        return None;
    }

    // Verify all manifests (`Cargo.toml`, `Cargo.lock`, `build.rs`) are unchanged.
    for mv in state.get("manifests")?.as_array()? {
        let st = FileStamp::from_json(mv)?;
        if st.check() != Some(true) {
            trace(&format!("miss: manifest changed ({})", st.path.display()));
            return None;
        }
    }

    // Scan recorded workspace crates for modified `.rs` files (up to 4 dirty crates).
    const MAX_DIRTY_CRATES: usize = 4;
    let crates_dir = delta_dir.join("fast-crates");
    let mut dirty: Vec<(CrateRecord, Vec<PathBuf>)> = Vec::new();
    for entry in fs::read_dir(&crates_dir).ok()?.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let rec = CrateRecord::from_file(&path)?;
        let mut changed_files = Vec::new();
        for st in &rec.baseline_files {
            match st.check() {
                Some(true) => {}
                Some(false) => {
                    if st.path.extension().and_then(|e| e.to_str()) != Some("rs") {
                        trace(&format!(
                            "miss: non-.rs input changed ({})",
                            st.path.display()
                        ));
                        return None;
                    }
                    changed_files.push(st.path.clone());
                }
                None => {
                    trace(&format!("miss: input deleted ({})", st.path.display()));
                    return None;
                }
            }
        }
        if !changed_files.is_empty() {
            if dirty.len() >= MAX_DIRTY_CRATES {
                trace("miss: too many crates modified");
                return None;
            }
            dirty.push((rec, changed_files));
        }
    }

    if dirty.is_empty() {
        trace("miss: 0 modified .rs files");
        return None;
    }

    // Find all linked executables that depend on any dirty crate, and verify
    // every dirty crate is linked by at least one recorded executable.
    let dirty_canons: Vec<PathBuf> = dirty
        .iter()
        .map(|(rec, _)| fs::canonicalize(&rec.rlib).unwrap_or_else(|_| rec.rlib.clone()))
        .collect();
    let bins_dir = delta_dir.join("fast-bins");
    let mut target_bins = Vec::new();
    let mut crate_covered = vec![false; dirty.len()];
    for entry in fs::read_dir(&bins_dir).ok()?.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Some(bin) = BinRecord::from_file(&path)
            && bin.prev_bin.is_file()
        {
            let bin_out_canon = fs::canonicalize(&bin.output).unwrap_or_else(|_| bin.output.clone());
            let bin_rlibs: Vec<PathBuf> = bin
                .rlibs
                .iter()
                .map(|r| fs::canonicalize(r).unwrap_or_else(|_| r.clone()))
                .collect();
            let mut matched_any = false;
            for (idx, ((rec, _), canon)) in dirty.iter().zip(&dirty_canons).enumerate() {
                if bin.output == rec.rlib
                    || bin_out_canon == *canon
                    || bin.rlibs.iter().any(|r| *r == rec.rlib)
                    || bin_rlibs.iter().any(|c| c == canon)
                {
                    crate_covered[idx] = true;
                    matched_any = true;
                }
            }
            if matched_any {
                target_bins.push(bin);
            }
        }
    }
    if target_bins.is_empty() || crate_covered.iter().any(|&c| !c) {
        trace("miss: no matching target executable in fast-bins");
        return None;
    }

    // Adaptive `-Zthreads` for fast edits: divide available parallelism across dirty crates.
    let per_crate_threads = if allow_nightly_flags {
        let total = std::env::var("WHIZZLER_THREADS")
            .ok()
            .filter(|v| !v.is_empty())
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().clamp(4, 12))
                    .unwrap_or(8)
            });
        (total / dirty.len()).max(2)
    } else {
        1
    };

    let prune_untouched =
        std::env::var_os("WHIZZLER_PRUNE").as_deref() != Some(OsStr::new("0"));
    let t_compile = Instant::now();

    let cleanup_all = || {
        for (rec, _) in &dirty {
            remove_delta_sidecars(&delta_dir, &rec.rlib);
        }
    };

    let results: Vec<Option<crate::daemon::CompileResult>> = if dirty.len() == 1 {
        let (rec, changed_files) = &dirty[0];
        let mut args = rec.args.clone();
        if allow_nightly_flags && per_crate_threads > 1 {
            args.push(format!("-Zthreads={per_crate_threads}"));
        }
        vec![crate::daemon::try_compile_fast(
            &rec.cwd,
            &args,
            &rec.env,
            &rec.rlib,
            changed_files,
            prune_untouched,
        )]
    } else {
        std::thread::scope(|s| {
            let handles: Vec<_> = dirty
                .iter()
                .map(|(rec, changed_files)| {
                    s.spawn(move || {
                        let mut args = rec.args.clone();
                        if allow_nightly_flags && per_crate_threads > 1 {
                            args.push(format!("-Zthreads={per_crate_threads}"));
                        }
                        crate::daemon::try_compile_fast(
                            &rec.cwd,
                            &args,
                            &rec.env,
                            &rec.rlib,
                            changed_files,
                            prune_untouched,
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().ok().flatten()).collect()
        })
    };
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1000.0;

    for (res_opt, (_, changed_files)) in results.iter().zip(&dirty) {
        let Some(res) = res_opt else {
            cleanup_all();
            return None;
        };
        if res.exit_code != 0 || !res.delta_hit {
            cleanup_all();
            let stderr_preview = String::from_utf8_lossy(&res.stderr);
            let log_text = format!(
                "exit={} delta_hit={} compile_ms={:.1} prune={prune_untouched}\nchanged={changed_files:?}\nstderr:\n{}\n",
                res.exit_code,
                res.delta_hit,
                compile_ms,
                stderr_preview.chars().take(4000).collect::<String>(),
            );
            let _ = fs::write(delta_dir.join("last-fast-edit.log"), log_text);
            trace(&format!(
                "miss: whizzlerd exit={} delta_hit={} compile_ms={:.1}",
                res.exit_code, res.delta_hit, compile_ms
            ));
            return None;
        }
    }

    let t_patch = Instant::now();
    let mut delta_objs: Vec<PathBuf> = Vec::new();
    let mut roots: Vec<String> = Vec::new();
    for (rec, _) in &dirty {
        let rlib_name = rec
            .rlib
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("lib");
        let delta_obj = delta_dir.join(format!("{rlib_name}.whizzler-delta.o"));
        let delta_roots_file = delta_dir.join(format!("{rlib_name}.whizzler-delta.roots"));
        if delta_obj.is_file() && delta_roots_file.is_file() {
            let crate_roots: Vec<String> = fs::read_to_string(&delta_roots_file)
                .ok()?
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect();
            if !crate_roots.is_empty() {
                delta_objs.push(delta_obj);
                roots.extend(crate_roots);
            }
        }
    }

    for bin in &target_bins {
        let tmp_out = bin
            .output
            .with_extension(format!("whizzler-fast-{}", std::process::id()));
        if roots.is_empty() {
            // 0 dirty functions (e.g. comment edit or reverted back to baseline):
            // clone clean baseline binary in <1ms.
            if cow_clone(&bin.prev_bin, &tmp_out).is_err()
                || fs::rename(&tmp_out, &bin.output).is_err()
            {
                let _ = fs::remove_file(&tmp_out);
                cleanup_all();
                return None;
            }
            if let Some(ref pbin) = bin.profile_bin
                && pbin.parent().is_some_and(Path::is_dir)
                && update_profile_bin(&bin.output, pbin).is_err()
            {
                cleanup_all();
                return None;
            }
            continue;
        }

        let symidx_path = bin.prep_bin.with_extension("prepared.symidx");
        if !bin.prep_bin.is_file() || !symidx_path.is_file() {
            let _ = prepare_patchable_base(&bin.prev_bin, &bin.prep_bin);
        }
        let used_prep = bin.prep_bin.is_file();
        let base_bin = if used_prep {
            &bin.prep_bin
        } else {
            &bin.prev_bin
        };
        if cow_clone(base_bin, &tmp_out).is_err() {
            cleanup_all();
            return None;
        }
        let obj_refs: Vec<&Path> = delta_objs.iter().map(PathBuf::as_path).collect();
        let root_refs: Vec<&str> = roots.iter().map(String::as_str).collect();
        let symidx_opt = (used_prep && symidx_path.is_file()).then_some(symidx_path.as_path());
        let mut outcome = patch_macho_arm64_with_roots_and_symbol_index(&tmp_out, &obj_refs, &root_refs, symidx_opt, true);
        if used_prep && matches!(outcome, Ok(PatchOutcome::Fallback(_))) {
            let _ = fs::remove_file(&tmp_out);
            if cow_clone(&bin.prev_bin, &tmp_out).is_ok() {
                outcome = patch_macho_arm64_with_roots(&tmp_out, &obj_refs, &root_refs);
            }
        }
        match outcome {
            Ok(PatchOutcome::Patched(_)) => {
                if fs::rename(&tmp_out, &bin.output).is_err() {
                    let _ = fs::remove_file(&tmp_out);
                    cleanup_all();
                    return None;
                }
                if let Some(ref pbin) = bin.profile_bin
                    && pbin.parent().is_some_and(Path::is_dir)
                    && update_profile_bin(&bin.output, pbin).is_err()
                {
                    cleanup_all();
                    return None;
                }
            }
            Ok(PatchOutcome::Fallback(reason)) => {
                let _ = fs::remove_file(&tmp_out);
                cleanup_all();
                let _ = fs::write(
                    delta_dir.join("last-fast-edit.log"),
                    format!("patcher_fallback: {reason}\ncompile_ms={compile_ms:.1}\nroots={roots:?}\n"),
                );
                trace(&format!("miss: patcher fallback ({reason})"));
                // `patch_link.rs` checks the same roots against the same binary: a
                // delta link would fail the same way, delete the rlib and make cargo
                // run twice.
                *patcher_refused = true;
                return None;
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_out);
                cleanup_all();
                let _ = fs::write(
                    delta_dir.join("last-fast-edit.log"),
                    format!("patcher_error: {e}\ncompile_ms={compile_ms:.1}\nroots={roots:?}\n"),
                );
                trace(&format!("miss: patcher error ({e})"));
                return None;
            }
        }
    }
    let patch_ms = t_patch.elapsed().as_secs_f64() * 1000.0;
    let total_s = t0.elapsed().as_secs_f64();
    let label = target_bins
        .first()
        .and_then(|b| {
            b.profile_bin
                .as_ref()
                .unwrap_or(&b.output)
                .file_name()
                .and_then(|n| n.to_str())
        })
        .unwrap_or("binary");
    eprintln!(
        "whizzler: fast-patched {label} in {total_s:.2}s (compile={compile_ms:.0}ms, patch={patch_ms:.0}ms, {} root(s))",
        roots.len()
    );
    Some(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dep_info_with_escaped_spaces_and_continuations() {
        let text = "/tmp/target/debug/deps/foo.rlib: src/lib.rs \\\n  src/my\\ file.rs /abs/path.rs\n\nsrc/lib.rs:\nsrc/my\\ file.rs:\n";
        let files = parse_dep_info_str(text, Path::new("/work")).unwrap();
        assert_eq!(
            files,
            vec![
                PathBuf::from("/work/src/lib.rs"),
                PathBuf::from("/work/src/my file.rs"),
                PathBuf::from("/abs/path.rs"),
            ]
        );
    }

    #[test]
    fn derives_profile_bin_from_hashed_deps_executable() {
        let p = Path::new("/repo/target/debug/deps/whizzle_desktop-0123456789abcdef");
        assert_eq!(
            derive_profile_bin(p),
            Some(PathBuf::from("/repo/target/debug/whizzle_desktop"))
        );
        assert_eq!(
            derive_profile_bin(Path::new("/repo/target/debug/whizzle_desktop")),
            None
        );
    }

    #[test]
    fn strips_threads_flags_from_recorded_args() {
        let args: Vec<String> = [
            "--crate-name",
            "foo",
            "-Zthreads=2",
            "-Z",
            "threads=4",
            "-Cdebuginfo=2",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        assert_eq!(
            strip_threads_args(&args),
            vec!["--crate-name", "foo", "-Cdebuginfo=2"]
        );
    }
}
