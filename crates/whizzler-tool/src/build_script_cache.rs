//! Automatic build-script (`build.rs`) execution cache (`OUT_DIR` + `cargo:` directives).
//!
//! When `whizzler` compiles or restores a `build_script_*` binary, `wrapper::run`
//! calls [`wrap_binary`] to move the real binary to `<bin>.whizzler-real` and
//! install a 2-line POSIX shell wrapper at `<bin>` that invokes:
//!
//! ```text
//! whizzler --whizzler-build-script <abs_real_bin> <abs_store_root> "$@"
//! ```
//!
//! When Cargo executes the build script:
//! 1. We hash `<real_bin>` + Cargo/toolchain env vars (`CARGO_FEATURE_*`,
//!    `CARGO_CFG_*`, `CARGO_PKG_*`, `DEP_*`, `TARGET`, `OPT_LEVEL`, etc.).
//! 2. On a store lookup, we verify every `cargo:rerun-if-changed` file/dir hash
//!    and every `cargo:rerun-if-env-changed` env var value recorded by the first
//!    run (or the crate's manifest directory when no `rerun-if-changed` was
//!    emitted).
//! 3. On a hit, we restore `OUT_DIR` via zero-copy APFS `clonefile` (or copy),
//!    substitute `OUT_DIR` / `CARGO_MANIFEST_DIR` placeholders in `stdout` and
//!    any small text files that embedded `OUT_DIR`, print `stdout`, and exit 0 —
//!    skipping `cmake`, `cc`, `bindgen`, `tauri-build`, etc. completely.
//! 4. On any miss, error, or non-relocatable binary output, we run `<real_bin>`
//!    directly (fail-closed).

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::sha256::Sha256;

const OUT_DIR_TOKEN: &str = "@@WHIZZLER_OUT_DIR@@";
const MANIFEST_DIR_TOKEN: &str = "@@WHIZZLER_MANIFEST_DIR@@";
const MAX_OUT_DIR_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB cap per build script
const MAX_TEXT_SCAN_BYTES: u64 = 2 * 1024 * 1024; // 2 MiB max for OUT_DIR text scan
const MAX_DEFAULT_DIR_FILES: usize = 500;
const MAX_DEFAULT_DIR_BYTES: u64 = 50 * 1024 * 1024;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
}

fn cow_copy_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    let _ = fs::remove_file(dst);
    #[cfg(target_os = "macos")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        if let (Ok(c_src), Ok(c_dst)) = (
            CString::new(src.as_os_str().as_bytes()),
            CString::new(dst.as_os_str().as_bytes()),
        ) {
            // SAFETY: both paths are valid NUL-terminated C strings.
            if unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) } == 0 {
                return Ok(());
            }
        }
    }
    fs::copy(src, dst).map(|_| ())
}

fn shell_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Replace a compiled/restored `build_script_*` binary with a 2-line shell
/// wrapper that delegates execution to `whizzler --whizzler-build-script`.
pub fn wrap_binary(bin_path: &Path, store_root: &Path) {
    if std::env::var_os("WHIZZLER_BUILD_SCRIPT_CACHE").as_deref() == Some(OsStr::new("0")) {
        return;
    }
    let Ok(whizzler_exe) = std::env::current_exe() else {
        return;
    };
    if whizzler_exe.file_name().and_then(|n| n.to_str()) != Some("whizzler") {
        return;
    }
    if !bin_path.is_file() {
        return;
    }
    // Avoid double-wrapping if already a shell wrapper
    if let Ok(head) = fs::read(bin_path)
        && head.starts_with(b"#!/bin/sh\nexec ")
    {
        return;
    }
    let mut real_os = bin_path.as_os_str().to_os_string();
    real_os.push(".whizzler-real");
    let real_path = PathBuf::from(real_os);

    let abs_real = fs::canonicalize(bin_path.parent().unwrap_or_else(|| Path::new(".")))
        .unwrap_or_else(|_| bin_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf())
        .join(real_path.file_name().unwrap_or_default());
    let abs_store = std::path::absolute(store_root).unwrap_or_else(|_| store_root.to_path_buf());

    if fs::rename(bin_path, &real_path).is_err() {
        return;
    }
    let script = format!(
        "#!/bin/sh\nexec {} --whizzler-build-script {} {} \"$@\"\n",
        shell_quote(&whizzler_exe.to_string_lossy()),
        shell_quote(&abs_real.to_string_lossy()),
        shell_quote(&abs_store.to_string_lossy()),
    );
    if fs::write(bin_path, script).is_err()
        || fs::set_permissions(bin_path, fs::Permissions::from_mode(0o755)).is_err()
    {
        // Roll back cleanly so Cargo can still execute the real binary.
        let _ = fs::rename(&real_path, bin_path);
    }
}

fn log_enabled() -> bool {
    std::env::var_os("WHIZZLER_BUILD_SCRIPT_CACHE_LOG").as_deref() == Some(OsStr::new("1"))
}

fn sha256_file(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Some(h.hex())
}

/// Recursively hash a file or directory (excluding `target` and `.git`).
/// Returns `None` if it exceeds `max_files` or `max_bytes`.
fn hash_path(path: &Path, max_files: usize, max_bytes: u64) -> Option<String> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some("MISSING".to_string()),
        Err(_) => return None,
    };
    if meta.is_symlink() {
        let target = fs::read_link(path).ok()?;
        let mut h = Sha256::new();
        h.field("symlink");
        h.field(target.to_string_lossy().as_bytes());
        return Some(h.hex());
    }
    if meta.is_file() {
        if meta.len() > max_bytes {
            return None;
        }
        return sha256_file(path);
    }
    if !meta.is_dir() {
        return None;
    }

    let mut files: Vec<(String, PathBuf)> = Vec::new();
    let mut stack = vec![(String::new(), path.to_path_buf())];
    let mut total_bytes = 0u64;
    while let Some((rel, dir)) = stack.pop() {
        let entries = fs::read_dir(&dir).ok()?;
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            if name_s == "target" || name_s == ".git" {
                continue;
            }
            let child_rel = if rel.is_empty() {
                name_s.into_owned()
            } else {
                format!("{rel}/{name_s}")
            };
            let child_path = entry.path();
            let cmeta = fs::symlink_metadata(&child_path).ok()?;
            if cmeta.is_dir() {
                stack.push((child_rel, child_path));
            } else if cmeta.is_file() {
                total_bytes += cmeta.len();
                if files.len() >= max_files || total_bytes > max_bytes {
                    return None;
                }
                files.push((child_rel, child_path));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut h = Sha256::new();
    h.field("dir-v1");
    for (rel, fpath) in files {
        h.field(rel.as_bytes());
        let bytes = fs::read(&fpath).ok()?;
        h.field(&bytes);
    }
    Some(h.hex())
}

fn is_keyed_env_var(k: &str) -> bool {
    k.starts_with("CARGO_FEATURE_")
        || k.starts_with("CARGO_CFG_")
        || k.starts_with("CARGO_PKG_")
        || k.starts_with("DEP_")
        || matches!(
            k,
            "TARGET"
                | "HOST"
                | "OPT_LEVEL"
                | "DEBUG"
                | "PROFILE"
                | "RUSTC"
                | "RUSTC_LINKER"
                | "CC"
                | "CXX"
                | "AR"
                | "CFLAGS"
                | "CXXFLAGS"
                | "LDFLAGS"
                | "SDKROOT"
                | "MACOSX_DEPLOYMENT_TARGET"
                | "IPHONEOS_DEPLOYMENT_TARGET"
                | "PKG_CONFIG_PATH"
                | "PKG_CONFIG_SYSROOT_DIR"
                | "OPENSSL_DIR"
                | "OPENSSL_STATIC"
                | "LIBSQLITE3_SYS_USE_PKG_CONFIG"
                | "CMAKE_GENERATOR"
                | "CMAKE_TOOLCHAIN_FILE"
        )
}

fn compute_pre_key(real_bin: &Path) -> Option<String> {
    let bin_hash = sha256_file(real_bin)?;
    let mut h = Sha256::new();
    h.field("whizzler-build-script-cache-v1");
    h.field(bin_hash.as_bytes());

    let mut env_vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| is_keyed_env_var(k))
        .collect();
    env_vars.sort_by(|a, b| a.0.cmp(&b.0));
    for (k, v) in env_vars {
        h.field(k.as_bytes());
        // `DEP_*` variables often point to an upstream crate's OUT_DIR (e.g. include dir);
        // hash the directory/file contents instead of its ephemeral path so fresh targets hit.
        if k.starts_with("DEP_") {
            let p = Path::new(&v);
            if p.is_absolute() && p.exists() {
                if let Some(content_hash) = hash_path(p, 200, 32 * 1024 * 1024) {
                    h.field(b"path-content");
                    h.field(content_hash.as_bytes());
                    continue;
                }
            }
        }
        h.field(v.as_bytes());
    }
    Some(h.hex())
}

#[derive(Debug)]
struct BuildScriptManifest {
    /// `rerun-if-changed` entries: `(path_spec, sha256_or_missing)`.
    /// Relative paths are resolved against `CARGO_MANIFEST_DIR`.
    rerun_paths: BTreeMap<String, String>,
    /// `rerun-if-env-changed` entries: `(var_name, Option<value>)`.
    rerun_envs: BTreeMap<String, Option<String>>,
    /// If true, no `rerun-if-changed` was emitted, so `manifest_dir_hash` covers the crate dir.
    default_manifest_dir: bool,
    manifest_dir_hash: Option<String>,
    /// Tokenized stdout (`OUT_DIR` -> `OUT_DIR_TOKEN`, `CARGO_MANIFEST_DIR` -> `MANIFEST_DIR_TOKEN`).
    stdout_tokenized: String,
    /// Relative paths inside `out/` that contain `OUT_DIR_TOKEN` and need substitution on restore.
    rewrite_files: Vec<String>,
}

impl BuildScriptManifest {
    fn to_json(&self) -> String {
        serde_json::json!({
            "version": 1,
            "rerun_paths": self.rerun_paths,
            "rerun_envs": self.rerun_envs,
            "default_manifest_dir": self.default_manifest_dir,
            "manifest_dir_hash": self.manifest_dir_hash,
            "stdout_tokenized": self.stdout_tokenized,
            "rewrite_files": self.rewrite_files,
        })
        .to_string()
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        if v.get("version")?.as_u64()? != 1 {
            return None;
        }
        let mut rerun_paths = BTreeMap::new();
        for (k, val) in v.get("rerun_paths")?.as_object()? {
            rerun_paths.insert(k.clone(), val.as_str()?.to_string());
        }
        let mut rerun_envs = BTreeMap::new();
        for (k, val) in v.get("rerun_envs")?.as_object()? {
            rerun_envs.insert(k.clone(), val.as_str().map(str::to_string));
        }
        let default_manifest_dir = v.get("default_manifest_dir")?.as_bool()?;
        let manifest_dir_hash = v.get("manifest_dir_hash").and_then(|x| x.as_str()).map(str::to_string);
        let stdout_tokenized = v.get("stdout_tokenized")?.as_str()?.to_string();
        let rewrite_files = v
            .get("rewrite_files")?
            .as_array()?
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect();
        Some(Self {
            rerun_paths,
            rerun_envs,
            default_manifest_dir,
            manifest_dir_hash,
            stdout_tokenized,
            rewrite_files,
        })
    }
}

fn resolve_rerun_path(spec: &str, manifest_dir: &Path) -> PathBuf {
    let p = Path::new(spec);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        manifest_dir.join(p)
    }
}

fn manifest_matches(m: &BuildScriptManifest, manifest_dir: &Path) -> bool {
    for (var, expected) in &m.rerun_envs {
        let actual = std::env::var(var).ok();
        if &actual != expected {
            return false;
        }
    }
    if m.default_manifest_dir {
        let Some(expected) = m.manifest_dir_hash.as_deref() else {
            return false;
        };
        let Some(actual) = hash_path(manifest_dir, MAX_DEFAULT_DIR_FILES, MAX_DEFAULT_DIR_BYTES) else {
            return false;
        };
        if actual != expected {
            return false;
        }
    } else {
        for (spec, expected) in &m.rerun_paths {
            let resolved = resolve_rerun_path(spec, manifest_dir);
            let Some(actual) = hash_path(&resolved, 2000, MAX_OUT_DIR_BYTES) else {
                return false;
            };
            if actual != *expected {
                return false;
            }
        }
    }
    true
}

fn restore_out_dir(
    cached_out: &Path,
    dest_out: &Path,
    rewrite_files: &[String],
    out_dir_str: &str,
    manifest_dir_str: &str,
) -> std::io::Result<()> {
    fs::create_dir_all(dest_out)?;
    let mut stack = vec![(String::new(), cached_out.to_path_buf())];
    while let Some((rel, dir)) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            let child_rel = if rel.is_empty() {
                name_s.into_owned()
            } else {
                format!("{rel}/{name_s}")
            };
            let src_path = entry.path();
            let dst_path = dest_out.join(&child_rel);
            let meta = fs::symlink_metadata(&src_path)?;
            if meta.is_symlink() {
                let target = fs::read_link(&src_path)?;
                if let Some(parent) = dst_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                let _ = fs::remove_file(&dst_path);
                std::os::unix::fs::symlink(target, &dst_path)?;
            } else if meta.is_dir() {
                fs::create_dir_all(&dst_path)?;
                stack.push((child_rel, src_path));
            } else if meta.is_file() {
                if rewrite_files.iter().any(|r| r == &child_rel) {
                    let text = fs::read_to_string(&src_path)?;
                    let restored = text
                        .replace(OUT_DIR_TOKEN, out_dir_str)
                        .replace(MANIFEST_DIR_TOKEN, manifest_dir_str);
                    if let Some(parent) = dst_path.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&dst_path, restored)?;
                } else {
                    cow_copy_file(&src_path, &dst_path)?;
                }
            }
        }
    }
    Ok(())
}

/// Snapshot `src_out` into `dst_out`, detecting any files that embed `out_dir_str`.
/// Returns `Ok(Some(rewrite_files))` if cacheable, `Ok(None)` if too large or a
/// binary file embeds `out_dir_str` (fail-closed).
fn snapshot_out_dir(
    src_out: &Path,
    dst_out: &Path,
    out_dir_str: &str,
    manifest_dir_str: &str,
) -> std::io::Result<Option<Vec<String>>> {
    fs::create_dir_all(dst_out)?;
    let mut total_bytes = 0u64;
    let mut rewrite_files = Vec::new();
    let out_needle = out_dir_str.as_bytes();
    let mut stack = vec![(String::new(), src_out.to_path_buf())];

    while let Some((rel, dir)) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name_s = name.to_string_lossy();
            let child_rel = if rel.is_empty() {
                name_s.into_owned()
            } else {
                format!("{rel}/{name_s}")
            };
            let src_path = entry.path();
            let dst_path = dst_out.join(&child_rel);
            let meta = fs::symlink_metadata(&src_path)?;
            if meta.is_symlink() {
                let target = fs::read_link(&src_path)?;
                if target.to_string_lossy().contains(out_dir_str) {
                    return Ok(None); // non-relocatable symlink
                }
                if let Some(parent) = dst_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                std::os::unix::fs::symlink(target, &dst_path)?;
            } else if meta.is_dir() {
                fs::create_dir_all(&dst_path)?;
                stack.push((child_rel, src_path));
            } else if meta.is_file() {
                total_bytes += meta.len();
                if total_bytes > MAX_OUT_DIR_BYTES {
                    return Ok(None);
                }
                if !out_needle.is_empty() && meta.len() <= MAX_TEXT_SCAN_BYTES {
                    let bytes = fs::read(&src_path)?;
                    if memchr::memmem::find(&bytes, out_needle).is_some() {
                        if let Ok(text) = std::str::from_utf8(&bytes) {
                            let tokenized = text
                                .replace(out_dir_str, OUT_DIR_TOKEN)
                                .replace(manifest_dir_str, MANIFEST_DIR_TOKEN);
                            if let Some(parent) = dst_path.parent() {
                                fs::create_dir_all(parent)?;
                            }
                            fs::write(&dst_path, tokenized)?;
                            rewrite_files.push(child_rel);
                            continue;
                        } else {
                            // Binary file embeds absolute OUT_DIR -> fail closed
                            return Ok(None);
                        }
                    }
                }
                cow_copy_file(&src_path, &dst_path)?;
            }
        }
    }
    Ok(Some(rewrite_files))
}

fn parse_cargo_directives(stdout: &str) -> (Vec<String>, Vec<String>) {
    let mut rerun_paths = Vec::new();
    let mut rerun_envs = Vec::new();
    for line in stdout.lines() {
        let rest = line
            .strip_prefix("cargo::")
            .or_else(|| line.strip_prefix("cargo:"));
        let Some(rest) = rest else { continue };
        if let Some(p) = rest.strip_prefix("rerun-if-changed=") {
            rerun_paths.push(p.to_string());
        } else if let Some(v) = rest.strip_prefix("rerun-if-env-changed=") {
            rerun_envs.push(v.to_string());
        }
    }
    (rerun_paths, rerun_envs)
}

fn run_real_passthrough(real_bin: &Path, extra_args: &[String]) -> i32 {
    match Command::new(real_bin).args(extra_args).status() {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => {
            eprintln!("whizzler: cannot run build script {}: {e}", real_bin.display());
            1
        }
    }
}

fn set_mtime_nofollow(path: &Path, target: SystemTime) {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let Ok(dur) = target.duration_since(UNIX_EPOCH) else {
        return;
    };
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return;
    };
    let ts = libc::timespec {
        tv_sec: dur.as_secs() as libc::time_t,
        tv_nsec: dur.subsec_nanos() as libc::c_long,
    };
    let times = [ts, ts];
    // SAFETY: `c_path` is NUL-terminated and `times` is a valid 2-element array.
    unsafe {
        libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), times.as_ptr(), libc::AT_SYMLINK_NOFOLLOW);
    }
}

fn clamp_path_mtime_recursive(path: &Path, cutoff: SystemTime, target: SystemTime) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return;
    };
    if meta.is_dir() {
        if let Ok(rd) = fs::read_dir(path) {
            for entry in rd.flatten() {
                clamp_path_mtime_recursive(&entry.path(), cutoff, target);
            }
        }
    }
    if meta.modified().ok().is_some_and(|m| m >= cutoff) {
        set_mtime_nofollow(path, target);
    }
}

/// If a build script creates or restores a file/directory inside `OUT_DIR` and
/// emits `cargo::rerun-if-changed=<that path>` (e.g. `cef-dll-sys` extracting
/// `out/cef_macos_aarch64`), its mtime is newer than Cargo's `invoked.timestamp`
/// (written *before* the build script started), forcing Cargo to re-run the
/// build script on the very next no-op build. Clamping those newly written
/// `OUT_DIR` paths to `started_at - 2s` makes the next build fresh while still
/// re-running if anything modifies or deletes them later.
fn clamp_out_dir_rerun_paths(stdout_str: &str, out_dir: &Path, manifest_dir: &Path, started_at: SystemTime) {
    let target = started_at.checked_sub(Duration::from_secs(2)).unwrap_or(UNIX_EPOCH);
    let (raw_paths, _) = parse_cargo_directives(stdout_str);
    for spec in raw_paths {
        let resolved = resolve_rerun_path(&spec, manifest_dir);
        if resolved.starts_with(out_dir) {
            clamp_path_mtime_recursive(&resolved, started_at, target);
        }
    }
}

/// Entry point for `whizzler --whizzler-build-script <real_bin> <store_root> [args...]`.
pub fn run(args: &[String]) -> i32 {
    let Some(real_bin) = args.first().map(PathBuf::from) else {
        return 2;
    };
    let Some(store_root) = args.get(1).map(PathBuf::from) else {
        return 2;
    };
    let extra_args = if args.len() > 2 { &args[2..] } else { &[] };

    if std::env::var_os("WHIZZLER_BUILD_SCRIPT_CACHE").as_deref() == Some(OsStr::new("0")) {
        return run_real_passthrough(&real_bin, extra_args);
    }
    let (Ok(out_dir_str), Ok(manifest_dir_str)) =
        (std::env::var("OUT_DIR"), std::env::var("CARGO_MANIFEST_DIR"))
    else {
        return run_real_passthrough(&real_bin, extra_args);
    };
    let out_dir = PathBuf::from(&out_dir_str);
    let manifest_dir = PathBuf::from(&manifest_dir_str);
    let pkg_name = std::env::var("CARGO_PKG_NAME").unwrap_or_else(|_| "unknown".to_string());

    let Some(key) = compute_pre_key(&real_bin) else {
        return run_real_passthrough(&real_bin, extra_args);
    };

    let entry_dir = store_root.join("v1/build-scripts").join(&key);
    let manifest_file = entry_dir.join("manifest.json");
    let cached_out = entry_dir.join("out");
    let t0 = Instant::now();
    let started_at = SystemTime::now();

    // 1. Try cache hit
    if let Ok(mbytes) = fs::read(&manifest_file)
        && let Some(m) = BuildScriptManifest::from_bytes(&mbytes)
        && cached_out.is_dir()
        && manifest_matches(&m, &manifest_dir)
    {
        if restore_out_dir(&cached_out, &out_dir, &m.rewrite_files, &out_dir_str, &manifest_dir_str).is_ok() {
            let stdout = m
                .stdout_tokenized
                .replace(OUT_DIR_TOKEN, &out_dir_str)
                .replace(MANIFEST_DIR_TOKEN, &manifest_dir_str);
            clamp_out_dir_rerun_paths(&stdout, &out_dir, &manifest_dir, started_at);
            let _ = std::io::stdout().write_all(stdout.as_bytes());
            let _ = std::io::stdout().flush();
            if log_enabled() {
                eprintln!(
                    "[whizzler-bs-cache] HIT {pkg_name} in {:.1}ms",
                    t0.elapsed().as_secs_f64() * 1000.0
                );
            }
            return 0;
        }
    }

    // 2. Cache miss -> run real build script, capturing stdout while inheriting stderr
    let output = match Command::new(&real_bin)
        .args(extra_args)
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            eprintln!("whizzler: cannot run build script {}: {e}", real_bin.display());
            return 1;
        }
    };

    let _ = std::io::stdout().write_all(&output.stdout);
    let _ = std::io::stdout().flush();
    let code = output.status.code().unwrap_or(1);
    if code != 0 {
        return code;
    }

    // 3. Clamp self-referential OUT_DIR rerun-if-changed mtimes and store result atomically
    if let Ok(stdout_str) = std::str::from_utf8(&output.stdout) {
        clamp_out_dir_rerun_paths(stdout_str, &out_dir, &manifest_dir, started_at);
        let (raw_paths, raw_envs) = parse_cargo_directives(stdout_str);
        let mut rerun_paths = BTreeMap::new();
        let mut cacheable = true;
        let default_manifest_dir = raw_paths.is_empty();
        let mut manifest_dir_hash = None;

        if default_manifest_dir {
            if let Some(h) = hash_path(&manifest_dir, MAX_DEFAULT_DIR_FILES, MAX_DEFAULT_DIR_BYTES) {
                manifest_dir_hash = Some(h);
            } else {
                cacheable = false;
            }
        } else {
            for spec in raw_paths {
                let resolved = resolve_rerun_path(&spec, &manifest_dir);
                // Ignore self-referential OUT_DIR paths
                if resolved.starts_with(&out_dir) {
                    continue;
                }
                if let Some(h) = hash_path(&resolved, 2000, MAX_OUT_DIR_BYTES) {
                    rerun_paths.insert(spec, h);
                } else {
                    cacheable = false;
                    break;
                }
            }
        }

        let mut rerun_envs = BTreeMap::new();
        for var in raw_envs {
            rerun_envs.insert(var.clone(), std::env::var(&var).ok());
        }

        if cacheable && out_dir.is_dir() {
            let parent = entry_dir.parent().unwrap();
            let _ = fs::create_dir_all(parent);
            let tmp_dir = parent.join(format!(".tmp-{key}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&tmp_dir);
            let tmp_out = tmp_dir.join("out");
            if let Ok(Some(rewrite_files)) =
                snapshot_out_dir(&out_dir, &tmp_out, &out_dir_str, &manifest_dir_str)
            {
                let stdout_tokenized = stdout_str
                    .replace(&out_dir_str, OUT_DIR_TOKEN)
                    .replace(&manifest_dir_str, MANIFEST_DIR_TOKEN);
                let manifest = BuildScriptManifest {
                    rerun_paths,
                    rerun_envs,
                    default_manifest_dir,
                    manifest_dir_hash,
                    stdout_tokenized,
                    rewrite_files,
                };
                if fs::write(tmp_dir.join("manifest.json"), manifest.to_json()).is_ok() {
                    let _ = fs::remove_dir_all(&entry_dir);
                    if fs::rename(&tmp_dir, &entry_dir).is_ok() && log_enabled() {
                        eprintln!(
                            "[whizzler-bs-cache] STORED {pkg_name} in {:.1}ms",
                            t0.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                }
            }
            let _ = fs::remove_dir_all(&tmp_dir);
        }
    }

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("whizzler-bs-cache-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn caches_and_restores_out_dir_and_rewrites_paths() {
        let dir = temp_dir("roundtrip");
        let store = dir.join("store");
        let manifest_dir = dir.join("crate");
        let out1 = dir.join("out1");
        let out2 = dir.join("out2");
        fs::create_dir_all(&manifest_dir).unwrap();
        fs::create_dir_all(&out1).unwrap();
        fs::create_dir_all(&out2).unwrap();

        let watched = manifest_dir.join("input.txt");
        fs::write(&watched, "v1").unwrap();

        // Simulate a build script that writes a generated `.rs` file embedding OUT_DIR
        // and a binary `.a` blob, and prints cargo directives.
        fs::write(out1.join("gen.rs"), format!("pub const P: &str = \"{}\";\n", out1.display())).unwrap();
        fs::write(out1.join("libfoo.a"), b"!<arch>\nfake-static-lib").unwrap();

        let stdout_v1 = format!(
            "cargo:rerun-if-changed=input.txt\ncargo:rerun-if-env-changed=MY_BS_FLAG\ncargo:rustc-link-search=native={}\n",
            out1.display()
        );
        let (paths, envs) = parse_cargo_directives(&stdout_v1);
        assert_eq!(paths, vec!["input.txt"]);
        assert_eq!(envs, vec!["MY_BS_FLAG"]);

        let cached_out = store.join("entry/out");
        let rewrite = snapshot_out_dir(&out1, &cached_out, &out1.to_string_lossy(), &manifest_dir.to_string_lossy())
            .unwrap()
            .expect("cacheable");
        assert_eq!(rewrite, vec!["gen.rs"]);

        let mut rerun_paths = BTreeMap::new();
        rerun_paths.insert("input.txt".into(), hash_path(&watched, 100, 1024).unwrap());
        let mut rerun_envs = BTreeMap::new();
        rerun_envs.insert("MY_BS_FLAG".into(), None);

        let m = BuildScriptManifest {
            rerun_paths,
            rerun_envs,
            default_manifest_dir: false,
            manifest_dir_hash: None,
            stdout_tokenized: stdout_v1.replace(&out1.to_string_lossy().as_ref(), OUT_DIR_TOKEN),
            rewrite_files: rewrite,
        };
        assert!(manifest_matches(&m, &manifest_dir));

        // Restore into a brand-new OUT_DIR (`out2`) and verify rewriting + binary blob copy
        restore_out_dir(
            &cached_out,
            &out2,
            &m.rewrite_files,
            &out2.to_string_lossy(),
            &manifest_dir.to_string_lossy(),
        )
        .unwrap();
        let gen2 = fs::read_to_string(out2.join("gen.rs")).unwrap();
        assert!(gen2.contains(&out2.to_string_lossy().to_string()), "gen2={gen2}");
        assert_eq!(fs::read(out2.join("libfoo.a")).unwrap(), b"!<arch>\nfake-static-lib");

        // Editing the watched file must invalidate the cache entry
        fs::write(&watched, "v2").unwrap();
        assert!(!manifest_matches(&m, &manifest_dir));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clamps_self_referential_out_dir_rerun_mtimes_below_start_time() {
        let dir = temp_dir("clamp-out-dir");
        let manifest_dir = dir.join("crate");
        let out_dir = dir.join("out");
        let extracted = out_dir.join("cef_macos_aarch64");
        fs::create_dir_all(&manifest_dir).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        let outside = manifest_dir.join("build.rs");
        fs::write(&outside, "fn main() {}").unwrap();
        let started_at = SystemTime::now();

        // Simulate a build script extracting files inside OUT_DIR after Cargo wrote invoked.timestamp.
        std::thread::sleep(Duration::from_millis(20));
        fs::create_dir_all(&extracted).unwrap();
        let inner = extracted.join("archive.json");
        fs::write(&inner, "{}").unwrap();
        let outside_after = fs::metadata(&outside).unwrap().modified().unwrap();

        let stdout = format!(
            "cargo::rerun-if-changed=build.rs\ncargo::rerun-if-changed={}\n",
            extracted.display()
        );
        clamp_out_dir_rerun_paths(&stdout, &out_dir, &manifest_dir, started_at);

        assert!(fs::metadata(&extracted).unwrap().modified().unwrap() < started_at);
        assert!(fs::metadata(&inner).unwrap().modified().unwrap() < started_at);
        assert_eq!(fs::metadata(&outside).unwrap().modified().unwrap(), outside_after);

        let _ = fs::remove_dir_all(&dir);
    }
}
