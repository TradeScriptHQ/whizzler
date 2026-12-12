//! In-place Mach-O ARM64 linker wrapper (M4).
//!
//! When `whizzler` compiles a macOS ARM64 dev executable, `wrapper::link_step`
//! sets `-Clinker=<whizzler>`, `-Clink-arg=-Wl,-headerpad,0x200`, and
//! `__WHIZZLER_LINKER=<real_cc>`. `rustc` then invokes us as the linker.
//!
//! On the first link (or whenever any `.rlib`, `.a`, `.dylib`, or flag changes),
//! we invoke the real linker and save:
//! - `<output>.whizzler-prev`: a zero-copy APFS `clonefile` snapshot of the binary
//! - `<output>.whizzler-link.json`: a manifest of non-object input fingerprints and
//!   per-`.o` SHA-256 hashes
//!
//! On subsequent dev rebuilds where only `.o` file(s) changed, we clone
//! `<output>.whizzler-prev` -> `<output>` and call
//! `whizzler_object::patch::patch_macho_arm64` to patch the binary in-place
//! and re-sign it, bypassing `ld64` completely. Any non-patchable change falls
//! back transparently to the real linker.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, UNIX_EPOCH};

use whizzler_object::patch::{PatchOutcome, patch_macho_arm64_with_roots, prepare_patchable_base};

use crate::sha256::Sha256;

#[derive(Debug, Clone, PartialEq, Eq)]
struct RlibManifest {
    size: u64,
    mtime_nanos: u128,
    ctime_nanos: i128,
    ino: u64,
    dev: u64,
    /// `Some(members)` for pure-Rust `.rlib` archives diffed member-by-member;
    /// `None` for opaque native-bundling `.rlib`s (e.g. `ring`, `zstd-sys`) that
    /// skip parsing when stat-unchanged and fail closed to `ld64` if modified.
    members: Option<BTreeMap<String, String>>,
}

#[derive(Debug, PartialEq, Eq)]
struct LinkManifest {
    static_fingerprint: String,
    objects: BTreeMap<String, String>,     // direct .o full path -> sha256 hex
    rlibs: BTreeMap<String, RlibManifest>, // target/ .rlib path -> RlibManifest
}

impl LinkManifest {
    fn to_json(&self) -> String {
        let rlibs: serde_json::Map<String, serde_json::Value> = self
            .rlibs
            .iter()
            .map(|(path, r)| {
                let members_val = match &r.members {
                    Some(m) => serde_json::json!(m),
                    None => serde_json::Value::Null,
                };
                (
                    path.clone(),
                    serde_json::json!({
                        "size": r.size,
                        "mtime_nanos": r.mtime_nanos.to_string(),
                        "ctime_nanos": r.ctime_nanos.to_string(),
                        "ino": r.ino,
                        "dev": r.dev,
                        "members": members_val,
                    }),
                )
            })
            .collect();
        serde_json::json!({
            "version": 4,
            "static_fingerprint": self.static_fingerprint,
            "objects": self.objects,
            "rlibs": rlibs,
        })
        .to_string()
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        if v.get("version")?.as_u64()? != 4 {
            return None;
        }
        let static_fingerprint = v.get("static_fingerprint")?.as_str()?.to_string();
        let obj_map = v.get("objects")?.as_object()?;
        let mut objects = BTreeMap::new();
        for (k, val) in obj_map {
            objects.insert(k.clone(), val.as_str()?.to_string());
        }
        let rlib_map = v.get("rlibs")?.as_object()?;
        let mut rlibs = BTreeMap::new();
        for (path, val) in rlib_map {
            let size = val.get("size")?.as_u64()?;
            let mtime_nanos = val.get("mtime_nanos")?.as_str()?.parse::<u128>().ok()?;
            let ctime_nanos = val.get("ctime_nanos")?.as_str()?.parse::<i128>().ok()?;
            let ino = val.get("ino")?.as_u64()?;
            let dev = val.get("dev")?.as_u64()?;
            let members = match val.get("members")? {
                serde_json::Value::Null => None,
                serde_json::Value::Object(mem_map) => {
                    let mut m = BTreeMap::new();
                    for (mk, mv) in mem_map {
                        m.insert(mk.clone(), mv.as_str()?.to_string());
                    }
                    Some(m)
                }
                _ => return None,
            };
            rlibs.insert(
                path.clone(),
                RlibManifest { size, mtime_nanos, ctime_nanos, ino, dev, members },
            );
        }
        Some(Self { static_fingerprint, objects, rlibs })
    }
}

/// Find the profile/target root (`debug`, `release`, or `target`) containing `output`.
fn find_target_root(output: &Path) -> Option<PathBuf> {
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    // Check logical ancestors first so symlinked profile dirs (e.g. `target/debug -> /Volumes/.../gitcoder-target-debug`)
    // still resolve to their canonical profile directory.
    for anc in parent.ancestors() {
        if anc.file_name().is_some_and(|n| n == "debug" || n == "release" || n == "target") {
            return Some(fs::canonicalize(anc).unwrap_or_else(|_| anc.to_path_buf()));
        }
    }
    let abs = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
    for anc in abs.ancestors() {
        if anc.file_name().is_some_and(|n| n == "debug" || n == "release" || n == "target") {
            return Some(anc.to_path_buf());
        }
        if anc.file_name().is_some_and(|n| n == "deps" || n == "build" || n == "examples")
            && let Some(p) = anc.parent()
        {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn is_target_rlib(path: &Path, target_root: Option<&Path>) -> bool {
    let Some(root) = target_root else { return false };
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    canon.starts_with(root)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    size: u64,
    mtime_nanos: u128,
    ctime_nanos: i128,
    ino: u64,
    dev: u64,
}

fn file_stat(path: &Path) -> Option<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::metadata(path).ok()?;
    let mtime_nanos = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
    let ctime_nanos = (meta.ctime() as i128) * 1_000_000_000 + (meta.ctime_nsec() as i128);
    Some(FileIdentity {
        size: meta.len(),
        mtime_nanos,
        ctime_nanos,
        ino: meta.ino(),
        dev: meta.dev(),
    })
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.hex()
}

/// Fail-closed Unix `ar` archive parser for `.rlib` files.
/// Handles standard 16-byte names, BSD `#1/<len>` extended names (used by macOS `ar`/rustc),
/// and GNU `/` / `//` long names. Skips symbol tables and `lib.rmeta`; returns `None` on
/// malformed archives or unexpected non-`.o` binary members.
fn parse_ar_objects(data: &[u8]) -> Option<Vec<(String, &[u8])>> {
    const MAGIC: &[u8; 8] = b"!<arch>\n";
    if data.len() < MAGIC.len() || &data[..8] != MAGIC {
        return None;
    }
    let mut pos = 8usize;
    let mut gnu_names: Option<&[u8]> = None;
    let mut objects = Vec::new();

    while pos < data.len() {
        if pos + 60 > data.len() {
            return None;
        }
        let hdr = &data[pos..pos + 60];
        if &hdr[58..60] != b"`\n" {
            return None;
        }
        let raw_name = std::str::from_utf8(&hdr[0..16]).ok()?.trim_end_matches(' ');
        let size_str = std::str::from_utf8(&hdr[48..58]).ok()?.trim();
        let size: usize = size_str.parse().ok()?;
        let body_start = pos + 60;
        let body_end = body_start.checked_add(size)?;
        if body_end > data.len() {
            return None;
        }
        let body = &data[body_start..body_end];
        // Unix `ar` pads odd-sized members with a single `\n` byte.
        pos = body_end.checked_add(size & 1)?;

        let (name, payload): (String, &[u8]) = if let Some(rest) = raw_name.strip_prefix("#1/") {
            let ext_len: usize = rest.parse().ok()?;
            if ext_len > body.len() {
                return None;
            }
            let name_bytes = &body[..ext_len];
            let trimmed = match name_bytes.iter().position(|&b| b == 0) {
                Some(z) => &name_bytes[..z],
                None => name_bytes,
            };
            let s = std::str::from_utf8(trimmed).ok()?.to_string();
            (s, &body[ext_len..])
        } else if raw_name == "//" {
            gnu_names = Some(body);
            continue;
        } else if raw_name == "/" {
            continue;
        } else if let Some(off_str) = raw_name.strip_prefix('/') {
            let off: usize = off_str.parse().ok()?;
            let table = gnu_names?;
            if off >= table.len() {
                return None;
            }
            let tail = &table[off..];
            let end = tail.iter().position(|&b| b == b'/' || b == b'\n').unwrap_or(tail.len());
            let s = std::str::from_utf8(&tail[..end]).ok()?.to_string();
            (s, body)
        } else {
            let s = raw_name.trim_end_matches('/').to_string();
            (s, body)
        };

        if name.is_empty() {
            return None;
        }
        if name == "lib.rmeta"
            || name == "lib.rmeta-link"
            || name.starts_with("__.SYMDEF")
            || name.ends_with(".rmeta")
        {
            continue;
        }
        if name.ends_with(".o") {
            // Reject duplicate member names (fail closed so BTreeMap never collapses distinct objects).
            if objects.iter().any(|(existing, _): &(String, &[u8])| existing == &name) {
                return None;
            }
            objects.push((name, payload));
        } else {
            // Unexpected native/archive member inside .rlib: fail closed to ld64.
            return None;
        }
    }
    Some(objects)
}

/// Normalize a direct `.o` path into a stable key across incremental sessions:
/// - `.../rustcXXXXXX/symbols.o` -> `"symbols.o"`
/// - `<dir>/<crate>.<cgu_hash>.<session_hash>.rcgu.o` -> `<dir>/<crate>.<cgu_hash>.rcgu.o`
/// Non-incremental CGU names (`<crate>.<hash>-cgu.<idx>.rcgu.o`) keep their `<idx>` intact.
fn direct_obj_key(path: &Path) -> String {
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if fname == "symbols.o" {
        return "symbols.o".to_string();
    }
    let stable = rlib_member_key(fname);
    if stable != fname {
        return match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.join(stable).to_string_lossy().into_owned(),
            _ => stable,
        };
    }
    path.to_string_lossy().into_owned()
}

/// Normalize an `.rlib` member `.o` name across incremental sessions:
/// - Incremental CGU: `<crate>.<cgu_hash>.<session_hash>.rcgu.o` (3 dot parts, middle does NOT end
///   with `-cgu`) -> `<crate>.<cgu_hash>.rcgu.o`.
/// - Non-incremental CGU: `<crate>.<crate>.<hash>-cgu.<idx>.rcgu.o` (or `<crate>.<hash>-cgu.<idx>.rcgu.o`)
///   keeps `<idx>` intact so multi-CGU crates never collide.
fn rlib_member_key(name: &str) -> String {
    if let Some(stem) = name.strip_suffix(".rcgu.o") {
        let parts: Vec<&str> = stem.split('.').collect();
        if parts.len() == 3 && !parts[1].ends_with("-cgu") {
            return format!("{}.{}.rcgu.o", parts[0], parts[1]);
        }
    }
    name.to_string()
}

fn index_rlib(path: &Path) -> Option<RlibManifest> {
    let id = file_stat(path)?;
    let bytes = fs::read(path).ok()?;
    let members = parse_ar_objects(&bytes).and_then(|objs| {
        let mut map = BTreeMap::new();
        for (name, payload) in objs {
            if map.insert(rlib_member_key(&name), sha256_bytes(payload)).is_some() {
                return None;
            }
        }
        Some(map)
    });
    Some(RlibManifest {
        size: id.size,
        mtime_nanos: id.mtime_nanos,
        ctime_nanos: id.ctime_nanos,
        ino: id.ino,
        dev: id.dev,
        members,
    })
}

struct TempExtractDir(PathBuf);

impl TempExtractDir {
    fn new(output: &Path) -> Option<Self> {
        let base = patch_cache_dir(output);
        let _ = fs::create_dir_all(&base);
        let nonce = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = base.join(format!("extract-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&dir).ok()?;
        Some(Self(dir))
    }
}

impl Drop for TempExtractDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

unsafe extern "C" {
    fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
}

/// Instant APFS copy-on-write clone, falling back to regular `fs::copy`.
fn cow_clone(src: &Path, dst: &Path) -> std::io::Result<()> {
    let _ = fs::remove_file(dst);
    if let (Ok(c_src), Ok(c_dst)) = (
        CString::new(src.as_os_str().as_bytes()),
        CString::new(dst.as_os_str().as_bytes()),
    ) {
        // SAFETY: both paths are valid NUL-terminated C strings.
        let rc = unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) };
        if rc == 0 {
            return Ok(());
        }
    }
    fs::copy(src, dst).map(|_| ())
}

/// Expand `@response_file` arguments (used by `rustc` on macOS for linker args).
/// Fails closed (`None`) if a response file cannot be read.
fn expand_response_args(args: &[String]) -> Option<Vec<String>> {
    let mut out = Vec::with_capacity(args.len());
    for arg in args {
        if let Some(path) = arg.strip_prefix('@') {
            let text = fs::read_to_string(path).ok()?;
            for line in text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                // `rustc` quotes response-file entries with `"..."` when needed.
                let unquoted = if trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2 {
                    trimmed[1..trimmed.len() - 1].replace("\\\"", "\"").replace("\\\\", "\\")
                } else {
                    trimmed.to_string()
                };
                out.push(unquoted);
            }
            continue;
        }
        out.push(arg.clone());
    }
    Some(out)
}

fn sha256_file(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Some(h.hex())
}

struct ParsedLinkArgs {
    output: PathBuf,
    is_executable: bool,
    objects: Vec<PathBuf>,
    rlibs: Vec<PathBuf>,
    static_fingerprint: String,
}

fn parse_link_args(raw_args: &[String]) -> Option<ParsedLinkArgs> {
    let expanded = expand_response_args(raw_args)?;
    let mut output: Option<PathBuf> = None;
    // First pass: find `-o <output>` so we know the target root before classifying `.rlib`s.
    let mut j = 0usize;
    while j < expanded.len() {
        let arg = &expanded[j];
        if arg == "-o" {
            if let Some(next) = expanded.get(j + 1) {
                output = Some(PathBuf::from(next));
                j += 2;
                continue;
            }
        } else if let Some(rest) = arg.strip_prefix("-o")
            && !rest.is_empty()
        {
            output = Some(PathBuf::from(rest));
        }
        j += 1;
    }
    let output = output?;
    let target_root = find_target_root(&output);

    let mut is_executable = true;
    let mut objects = Vec::new();
    let mut rlibs = Vec::new();
    let mut h = Sha256::new();
    h.field("whizzler-patch-link-v3");

    let mut i = 0usize;
    while i < expanded.len() {
        let arg = &expanded[i];
        if arg == "-o" {
            if let Some(next) = expanded.get(i + 1) {
                h.field("-o");
                h.field(next);
                i += 2;
                continue;
            }
        } else if let Some(rest) = arg.strip_prefix("-o")
            && !rest.is_empty()
        {
            h.field("-o");
            h.field(rest);
            i += 1;
            continue;
        }

        if matches!(
            arg.as_str(),
            "-dylib" | "-dynamiclib" | "-bundle" | "-r" | "-Wl,-dylib" | "-Wl,-bundle" | "-Wl,-r"
        ) {
            is_executable = false;
        }

        if arg.starts_with("-Wl,-oso_prefix,") {
            i += 1;
            continue;
        }
        // Direct `.o` object files (crate CGUs) are tracked individually for diffing.
        // Normalize `symbols.o` and ephemeral incremental session suffixes in `static_fingerprint`.
        if arg.ends_with(".o") && !arg.starts_with('-') {
            h.field("direct-o");
            h.field(&direct_obj_key(Path::new(arg)));
            objects.push(PathBuf::from(arg));
        } else if arg.ends_with(".rlib")
            && !arg.starts_with('-')
            && is_target_rlib(Path::new(arg), target_root.as_deref())
        {
            h.field("target-rlib");
            h.field(arg);
            rlibs.push(PathBuf::from(arg));
        } else {
            h.field(arg);
            // Fingerprint explicit external library/archive inputs by full stat identity (fail closed if unreadable).
            let explicit_lib = if let Some(fl) = arg.strip_prefix("-Wl,-force_load,") {
                Some(Path::new(fl))
            } else if !arg.starts_with('-')
                && (arg.ends_with(".rlib")
                    || arg.ends_with(".a")
                    || arg.ends_with(".dylib")
                    || arg.ends_with(".tbd"))
            {
                Some(Path::new(arg))
            } else {
                None
            };
            if let Some(lib_path) = explicit_lib {
                let id = file_stat(lib_path)?;
                h.field(&id.size.to_string());
                h.field(&id.mtime_nanos.to_string());
                h.field(&id.ctime_nanos.to_string());
                h.field(&id.ino.to_string());
                h.field(&id.dev.to_string());
            }
        }
        i += 1;
    }

    Some(ParsedLinkArgs {
        output,
        is_executable,
        objects,
        rlibs,
        static_fingerprint: h.hex(),
    })
}

fn patch_cache_dir(output: &Path) -> PathBuf {
    if let Some(root) = find_target_root(output) {
        return root.join(".whizzler-patch");
    }
    std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".whizzler/patch-cache"))
        .unwrap_or_else(|| std::env::temp_dir().join("whizzler-patch-cache"))
}

fn cache_key(output: &Path) -> String {
    let abs_parent = fs::canonicalize(output.parent().unwrap_or_else(|| Path::new(".")))
        .unwrap_or_else(|_| output.parent().unwrap_or_else(|| Path::new(".")).to_path_buf());
    let full = abs_parent.join(output.file_name().unwrap_or_default());
    let mut h = Sha256::new();
    h.field(full.as_os_str().as_bytes());
    h.hex()[..24].to_string()
}

fn prev_binary_path(output: &Path) -> PathBuf {
    let dir = patch_cache_dir(output);
    let _ = fs::create_dir_all(&dir);
    dir.join(format!("{}.prev", cache_key(output)))
}

fn manifest_path(output: &Path) -> PathBuf {
    let dir = patch_cache_dir(output);
    let _ = fs::create_dir_all(&dir);
    dir.join(format!("{}.json", cache_key(output)))
}

fn log_enabled() -> bool {
    std::env::var_os("WHIZZLER_PATCH_LINK_LOG").as_deref() == Some(std::ffi::OsStr::new("1"))
}

/// Exit code of a link that refused to hand `ld64` `.rlib`s a delta compile
/// left stale (see `fail_delta_closed`).
const DELTA_FALLBACK_EXIT_CODE: i32 = 86;

// Delta sidecars live in `<profile>/.whizzler-delta/` so Cargo's pre-compile
// `out/` cleanup never wipes them.
fn delta_dir_for(rlib: &Path) -> PathBuf {
    let base = rlib
        .ancestors()
        .find(|a| a.file_name().is_some_and(|n| n == "debug" || n == "release"))
        .or_else(|| rlib.parent())
        .unwrap_or_else(|| Path::new("."));
    base.join(".whizzler-delta")
}

fn delta_sidecar_path(rlib: &Path, suffix: &str) -> PathBuf {
    let name = rlib.file_name().and_then(|n| n.to_str()).unwrap_or("lib");
    delta_dir_for(rlib).join(format!("{name}.{suffix}"))
}

fn delta_obj_path(rlib: &Path) -> PathBuf {
    delta_sidecar_path(rlib, "whizzler-delta.o")
}

fn delta_roots_path(rlib: &Path) -> PathBuf {
    delta_sidecar_path(rlib, "whizzler-delta.roots")
}

fn delta_abi_path(rlib: &Path) -> PathBuf {
    delta_sidecar_path(rlib, "whizzler-abi")
}

/// Every `.rlib` input with a delta object beside it, whether or not the
/// rest of the arguments parse.
fn delta_rlibs_in(args: &[String]) -> Vec<PathBuf> {
    let expanded = expand_response_args(args);
    let mut out: Vec<PathBuf> = Vec::new();
    for arg in expanded.as_deref().unwrap_or(args) {
        if arg.ends_with(".rlib") && !arg.starts_with('-') {
            let rlib = PathBuf::from(arg);
            if delta_obj_path(&rlib).is_file() && !out.contains(&rlib) {
                out.push(rlib);
            }
        }
    }
    out
}

/// The non-empty lines of a `.whizzler-delta.roots` file; `None` if it cannot be read.
fn read_delta_roots(path: &Path) -> Option<Vec<String>> {
    let text = fs::read_to_string(path).ok()?;
    Some(text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect())
}

/// A delta patch that was not applied never reaches `ld64`: the `.rlib`s on
/// disk are stale. Deletes each one with its sidecars, so cargo compiles the
/// crate whole on the next run, and marks the session so `front.rs` runs that
/// build at once with `WHIZZLER_DELTA=0`.
fn fail_delta_closed(delta_rlibs: &[PathBuf], session: Option<&Path>) -> i32 {
    for rlib in delta_rlibs {
        let _ = fs::remove_file(delta_obj_path(rlib));
        let _ = fs::remove_file(delta_roots_path(rlib));
        let _ = fs::remove_file(delta_abi_path(rlib));
        for ext in ["rlib", "rmeta", "d", "abi"] {
            let _ = fs::remove_file(delta_sidecar_path(rlib, &format!("whizzler-base-{ext}")));
        }
        let _ = fs::remove_file(rlib);
    }
    if let Some(session) = session {
        let list: String = delta_rlibs.iter().map(|r| format!("{}\n", r.display())).collect();
        let _ = fs::write(crate::front::delta_fallback_file(session), list);
    }
    eprintln!(
        "whizzler: delta patch could not be applied; removed {} stale .rlib(s) so cargo compiles them again",
        delta_rlibs.len()
    );
    DELTA_FALLBACK_EXIT_CODE
}

fn run_real_linker(real_linker: &str, args: &[String]) -> i32 {
    match Command::new(real_linker)
        .args(args)
        .env_remove("__WHIZZLER_LINKER")
        .status()
    {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => {
            eprintln!("whizzler: cannot run linker {real_linker}: {e}");
            1
        }
    }
}

pub fn run(args: &[String]) -> i32 {
    let Some(real_linker) = std::env::var("__WHIZZLER_LINKER").ok().filter(|s| !s.is_empty()) else {
        eprintln!("whizzler: __WHIZZLER_LINKER is not set");
        return 1;
    };

    let t0 = Instant::now();
    let parsed = parse_link_args(args);
    // `.rlib`s a delta compile left stale, a `.whizzler-delta.o` standing in
    // for each: patched in, or the link fails closed below.
    let delta_rlibs = delta_rlibs_in(args);

    if let Some(ref p) = parsed
        && p.is_executable
        && !p.objects.is_empty()
    {
        let prev_bin = prev_binary_path(&p.output);
        let prep_bin = prev_bin.with_extension("prev.prepared");
        let _ = fs::remove_file(&prep_bin);
        let mpath = manifest_path(&p.output);
        if !prev_bin.is_file() {
            if log_enabled() {
                eprintln!("[whizzler-patch-link] cold link (no snapshot at {})", prev_bin.display());
            }
        } else if let Ok(mbytes) = fs::read(&mpath)
            && let Some(prev_manifest) = LinkManifest::from_bytes(&mbytes)
        {
            if prev_manifest.static_fingerprint != p.static_fingerprint {
                if log_enabled() {
                    eprintln!("[whizzler-patch-link] full link (static inputs/flags changed)");
                }
            } else {
                // Diff current `.o` files against the clean unpatched base manifest.
                // Exact key-set match only (no `.values().any()`); any removed/renamed object or
                // changed `symbols.o` fails closed to `ld64`.
                let mut changed_paths: Vec<PathBuf> = Vec::new();
                let mut all_hashed = p.objects.len() == prev_manifest.objects.len();
                if all_hashed {
                    for obj in &p.objects {
                        let is_symbols = obj.file_name().and_then(|n| n.to_str()) == Some("symbols.o");
                        let key = direct_obj_key(obj);
                        let Some(prev_hash) = prev_manifest.objects.get(&key) else {
                            all_hashed = false;
                            break;
                        };
                        let Some(hash) = sha256_file(obj) else {
                            all_hashed = false;
                            break;
                        };
                        if hash != *prev_hash {
                            if is_symbols {
                                all_hashed = false;
                                break;
                            }
                            changed_paths.push(obj.clone());
                        }
                    }
                }

                // Diff target/ `.rlib` archives against the clean base manifest:
                // unchanged full stat identity skips parsing (0ms); changed `.rlib`s are unpacked
                // to extract only modified `*.o` members. Exact member-name set match is required.
                let mut extract_dir: Option<TempExtractDir> = None;
                let mut extract_idx = 0usize;
                let mut required_roots: Vec<String> = Vec::new();
                // A delta `.rlib` that is not a target `.rlib` would be skipped below: fail closed.
                if all_hashed
                    && (p.rlibs.len() != prev_manifest.rlibs.len() || !delta_rlibs.iter().all(|d| p.rlibs.contains(d)))
                {
                    all_hashed = false;
                }
                if all_hashed {
                    for rlib in &p.rlibs {
                        let key = rlib.to_string_lossy().into_owned();
                        let Some(id) = file_stat(rlib) else {
                            all_hashed = false;
                            break;
                        };
                        let Some(prev_rlib) = prev_manifest.rlibs.get(&key) else {
                            all_hashed = false;
                            break;
                        };
                        // A delta compile moved only this `.rlib`'s mtime: its bytes are the
                        // base's, and the delta object beside it is the change (0ms, no parse).
                        if delta_rlibs.contains(rlib) {
                            if prev_rlib.size != id.size || changed_paths.len() >= 32 {
                                all_hashed = false;
                                break;
                            }
                            let Some(roots) = read_delta_roots(&delta_roots_path(rlib)) else {
                                all_hashed = false;
                                break;
                            };
                            required_roots.extend(roots);
                            changed_paths.push(delta_obj_path(rlib));
                            continue;
                        }
                        if prev_rlib.size == id.size
                            && prev_rlib.mtime_nanos == id.mtime_nanos
                            && prev_rlib.ctime_nanos == id.ctime_nanos
                            && prev_rlib.ino == id.ino
                            && prev_rlib.dev == id.dev
                        {
                            continue;
                        }
                        // An opaque native-bundling `.rlib` changed: fail closed to ld64.
                        let Some(prev_members) = &prev_rlib.members else {
                            all_hashed = false;
                            break;
                        };
                        let Ok(bytes) = fs::read(rlib) else {
                            all_hashed = false;
                            break;
                        };
                        let Some(objs) = parse_ar_objects(&bytes) else {
                            all_hashed = false;
                            break;
                        };
                        if objs.len() != prev_members.len() {
                            all_hashed = false;
                            break;
                        }
                        for (name, payload) in objs {
                            let mkey = rlib_member_key(&name);
                            let Some(prev_hash) = prev_members.get(&mkey) else {
                                // Member added/renamed/removed: fail closed to ld64.
                                all_hashed = false;
                                break;
                            };
                            let hash = sha256_bytes(payload);
                            if hash != *prev_hash {
                                if changed_paths.len() >= 32 {
                                    all_hashed = false;
                                    break;
                                }
                                let dir = match extract_dir.as_ref() {
                                    Some(d) => d,
                                    None => match TempExtractDir::new(&p.output) {
                                        Some(d) => extract_dir.insert(d),
                                        None => {
                                            all_hashed = false;
                                            break;
                                        }
                                    },
                                };
                                let out_obj = dir.0.join(format!("m{extract_idx}.o"));
                                extract_idx += 1;
                                if fs::write(&out_obj, payload).is_err() {
                                    all_hashed = false;
                                    break;
                                }
                                changed_paths.push(out_obj);
                            }
                        }
                        if !all_hashed {
                            break;
                        }
                    }
                }

                if log_enabled() && (!all_hashed || changed_paths.len() > 32) {
                    eprintln!(
                        "[whizzler-patch-link] full link (all_hashed={all_hashed}, changed_o={})",
                        changed_paths.len()
                    );
                }

                // Zero changed `.o` files across all direct objects and target `.rlib`s:
                // every linker input is byte-for-byte identical to the base snapshot, so
                // cloning `prev_bin` directly skips `ld64` in <1ms.
                if all_hashed && changed_paths.is_empty() {
                    if cow_clone(&prev_bin, &p.output).is_ok() {
                        if log_enabled() {
                            eprintln!(
                                "[whizzler-patch-link] unchanged {} in {:.1}ms (cloned snapshot, 0 changed .o)",
                                p.output.display(),
                                t0.elapsed().as_secs_f64() * 1000.0,
                            );
                        }
                        return 0;
                    }
                }

                // Always patch onto a fresh APFS clonefile inode of the prepared base
                // (`prev_bin.prepared`, lazily created on edit 1 with a pre-reserved 1 MiB
                // `__WHIZZLER_P` segment) so edits 2..N patch in-place via `mmap` + incremental
                // `LC_CODE_SIGNATURE` re-hashing without shifting `__LINKEDIT` or hitting stale
                // macOS AMFI vnode csblob caches.
                if all_hashed && !changed_paths.is_empty() && changed_paths.len() <= 32 {
                    let prep_bin = prev_bin.with_extension("prev.prepared");
                    if !prep_bin.is_file() {
                        let _ = prepare_patchable_base(&prev_bin, &prep_bin);
                    }
                    let base_bin = if prep_bin.is_file() { &prep_bin } else { &prev_bin };
                    let used_prep = prep_bin.is_file();
                    let tmp_out = p.output.with_extension(format!("whizzler-patch-{}", std::process::id()));
                    if cow_clone(base_bin, &tmp_out).is_ok() {
                        let refs: Vec<&Path> = changed_paths.iter().map(PathBuf::as_path).collect();
                        let root_refs: Vec<&str> = required_roots.iter().map(String::as_str).collect();
                        let t_patch = Instant::now();
                        let mut outcome = patch_macho_arm64_with_roots(&tmp_out, &refs, &root_refs);
                        // If the prepared base fell back (e.g. __DATA,__const needs __WHIZZLER_D
                        // or >1 MiB __WHIZZLER_P), retry once on the clean unpatched `prev_bin`.
                        if used_prep && matches!(outcome, Ok(PatchOutcome::Fallback(_))) {
                            let _ = fs::remove_file(&tmp_out);
                            if cow_clone(&prev_bin, &tmp_out).is_ok() {
                                outcome = patch_macho_arm64_with_roots(&tmp_out, &refs, &root_refs);
                            }
                        }
                        let patch_ms = t_patch.elapsed().as_secs_f64() * 1000.0;
                        match outcome {
                            Ok(PatchOutcome::Patched(report)) => {
                                if fs::rename(&tmp_out, &p.output).is_ok() {
                                    if log_enabled() {
                                        eprintln!(
                                            "[whizzler-patch-link] patched {} in {:.1}ms (patch={patch_ms:.1}ms, unchanged={}, in_place={}, trampolined={}, seg={}B)",
                                            p.output.display(),
                                            t0.elapsed().as_secs_f64() * 1000.0,
                                            report.functions_unchanged,
                                            report.functions_patched_in_place,
                                            report.functions_trampolined,
                                            report.patch_segment_bytes,
                                        );
                                    }
                                    return 0;
                                }
                                let _ = fs::remove_file(&tmp_out);
                            }
                            Ok(PatchOutcome::Fallback(reason)) => {
                                let _ = fs::remove_file(&tmp_out);
                                if log_enabled() {
                                    eprintln!("[whizzler-patch-link] fallback to ld64 ({reason})");
                                }
                            }
                            Err(e) => {
                                let _ = fs::remove_file(&tmp_out);
                                if log_enabled() {
                                    eprintln!("[whizzler-patch-link] fallback on error ({e})");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Every path that patched returned above: a delta that was not applied
    // must not reach `ld64`, which would link the stale `.rlib`s.
    if !delta_rlibs.is_empty() {
        let session = std::env::var_os("__WHIZZLER_SESSION").filter(|s| !s.is_empty()).map(PathBuf::from);
        return fail_delta_closed(&delta_rlibs, session.as_deref());
    }

    // Full link via the real system linker
    let rc = run_real_linker(&real_linker, args);
    if rc == 0
        && let Some(p) = parsed
        && p.is_executable
        && !p.objects.is_empty()
        && p.output.is_file()
    {
        let prev_bin = prev_binary_path(&p.output);
        let prep_bin = prev_bin.with_extension("prev.prepared");
        let _ = fs::remove_file(&prep_bin);
        let mpath = manifest_path(&p.output);
        // Index all `.o` and `target/` `.rlib` inputs BEFORE touching `prev_bin` or `mpath`
        // so a failed index can never leave `prev_bin` and `mpath` desynced.
        let mut objects = BTreeMap::new();
        let mut ok = true;
        for obj in &p.objects {
            let key = direct_obj_key(obj);
            if let Some(hash) = sha256_file(obj) {
                if objects.insert(key, hash).is_some() {
                    ok = false;
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        let rlibs = if ok && !p.rlibs.is_empty() {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 8))
                .unwrap_or(4)
                .min(p.rlibs.len());
            let chunk_size = p.rlibs.len().div_ceil(workers);
            let results: Vec<Vec<(String, Option<RlibManifest>)>> = std::thread::scope(|s| {
                let handles: Vec<_> = p
                    .rlibs
                    .chunks(chunk_size)
                    .map(|chunk| {
                        s.spawn(move || {
                            chunk
                                .iter()
                                .map(|rlib| (rlib.to_string_lossy().into_owned(), index_rlib(rlib)))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
            });
            let mut map = BTreeMap::new();
            for batch in results {
                for (key, entry) in batch {
                    if let Some(m) = entry {
                        if map.insert(key, m).is_some() {
                            ok = false;
                            break;
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            map
        } else {
            BTreeMap::new()
        };

        // Atomically replace `prev_bin` and `mpath` via temp files + rename; on any failure,
        // unlink both so no stale snapshot/manifest pair can survive.
        let mut saved = false;
        if ok {
            let pid = std::process::id();
            let tmp_bin = prev_bin.with_extension(format!("prev.tmp-{pid}"));
            let tmp_manifest = mpath.with_extension(format!("json.tmp-{pid}"));
            let manifest = LinkManifest {
                static_fingerprint: p.static_fingerprint,
                objects,
                rlibs,
            };
            if cow_clone(&p.output, &tmp_bin).is_ok()
                && fs::write(&tmp_manifest, manifest.to_json()).is_ok()
                && fs::rename(&tmp_bin, &prev_bin).is_ok()
                && fs::rename(&tmp_manifest, &mpath).is_ok()
            {
                saved = true;
                crate::fast_edit::record_bin(&p.output, &prev_bin, &p.rlibs);
                // Pre-prepare `.prev.prepared` + `.prepared.symidx` + rebase padding in the
                // background so Edit #1 hits the fast mmap path immediately without a ~7s stall.
                if let Ok(exe) = std::env::current_exe() {
                    let prep_bin = prev_bin.with_extension("prev.prepared");
                    let _ = Command::new(exe)
                        .arg("--whizzler-prepare-base")
                        .arg(&prev_bin)
                        .arg(&prep_bin)
                        .env_remove("__WHIZZLER_LINKER")
                        .env_remove("__WHIZZLER_WRAPPER")
                        .stdin(std::process::Stdio::null())
                        .stdout(std::process::Stdio::null())
                        .stderr(std::process::Stdio::null())
                        .spawn();
                }
                if log_enabled() {
                    eprintln!(
                        "[whizzler-patch-link] full link {} in {:.1}ms (saved snapshot, {} .o, {} .rlib)",
                        p.output.display(),
                        t0.elapsed().as_secs_f64() * 1000.0,
                        manifest.objects.len(),
                        manifest.rlibs.len(),
                    );
                }
            } else {
                let _ = fs::remove_file(&tmp_bin);
                let _ = fs::remove_file(&tmp_manifest);
            }
        }
        if !saved {
            let _ = fs::remove_file(&mpath);
            let _ = fs::remove_file(&prev_bin);
            if log_enabled() {
                eprintln!("[whizzler-patch-link] snapshot skipped (ok={ok})");
            }
        }
    }
    rc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ar_member(name: &str, body: &[u8], bsd_extended: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let (hdr_name, payload): (String, Vec<u8>) = if bsd_extended {
            let mut p = name.as_bytes().to_vec();
            while p.len() % 4 != 0 {
                p.push(0);
            }
            let ext_len = p.len();
            p.extend_from_slice(body);
            (format!("#1/{ext_len}"), p)
        } else {
            (name.to_string(), body.to_vec())
        };
        let header = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            hdr_name, "0", "0", "0", "100644", payload.len()
        );
        assert_eq!(header.len(), 60);
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&payload);
        if payload.len() % 2 == 1 {
            out.push(b'\n');
        }
        out
    }

    #[test]
    fn parse_ar_objects_handles_standard_bsd_and_skips_metadata() {
        let mut buf = b"!<arch>\n".to_vec();
        buf.extend_from_slice(&ar_member("__.SYMDEF SORTED", b"symtab", true));
        buf.extend_from_slice(&ar_member("lib.rmeta", b"meta-bytes", false));
        buf.extend_from_slice(&ar_member("foo.rcgu.o", b"odd", false)); // odd length tests padding
        buf.extend_from_slice(&ar_member("very_long_crate_name.1234567890abcdef.rcgu.o", b"macho", true));

        let parsed = parse_ar_objects(&buf).expect("valid ar");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0], ("foo.rcgu.o".to_string(), b"odd".as_slice()));
        assert_eq!(
            parsed[1],
            ("very_long_crate_name.1234567890abcdef.rcgu.o".to_string(), b"macho".as_slice())
        );
    }

    #[test]
    fn parse_ar_objects_fails_closed_on_unexpected_member() {
        let mut buf = b"!<arch>\n".to_vec();
        buf.extend_from_slice(&ar_member("foo.rcgu.o", b"obj", false));
        buf.extend_from_slice(&ar_member("libnative.a", b"native", false));
        assert!(parse_ar_objects(&buf).is_none());
    }

    #[test]
    fn parse_ar_objects_fails_closed_on_duplicate_or_empty_member() {
        let mut dup = b"!<arch>\n".to_vec();
        dup.extend_from_slice(&ar_member("foo.rcgu.o", b"obj1", false));
        dup.extend_from_slice(&ar_member("foo.rcgu.o", b"obj2", false));
        assert!(parse_ar_objects(&dup).is_none());

        let mut empty = b"!<arch>\n".to_vec();
        empty.extend_from_slice(&ar_member("", b"obj", false));
        assert!(parse_ar_objects(&empty).is_none());
    }

    #[test]
    fn link_manifest_v4_round_trip_with_opaque_rlib() {
        let mut objects = BTreeMap::new();
        objects.insert("/tmp/target/debug/deps/bin.rcgu.o".to_string(), "aaa".to_string());
        let mut members = BTreeMap::new();
        members.insert("lib.0.rcgu.o".to_string(), "bbb".to_string());
        let mut rlibs = BTreeMap::new();
        rlibs.insert(
            "/tmp/target/debug/deps/libfoo.rlib".to_string(),
            RlibManifest {
                size: 1234,
                mtime_nanos: 9876543210,
                ctime_nanos: 9876543211,
                ino: 42,
                dev: 7,
                members: Some(members),
            },
        );
        rlibs.insert(
            "/tmp/target/debug/deps/libring.rlib".to_string(),
            RlibManifest {
                size: 5678,
                mtime_nanos: 1111111111,
                ctime_nanos: 1111111112,
                ino: 99,
                dev: 7,
                members: None,
            },
        );
        let m = LinkManifest { static_fingerprint: "fp".to_string(), objects, rlibs };
        let parsed = LinkManifest::from_bytes(m.to_json().as_bytes()).expect("round-trip");
        assert_eq!(parsed, m);
    }

    #[test]
    fn index_rlib_marks_native_bundling_archive_opaque() {
        let dir = crate::store::test_dir("patch-link-opaque-rlib");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("libnative.rlib");
        let mut buf = b"!<arch>\n".to_vec();
        buf.extend_from_slice(&ar_member("foo.rcgu.o", b"obj", false));
        buf.extend_from_slice(&ar_member("libbundled.a", b"native", false));
        fs::write(&path, &buf).unwrap();

        let indexed = index_rlib(&path).expect("stat-only opaque manifest");
        assert!(indexed.members.is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn target_rlib_classification_excludes_sysroot() {
        let dir = crate::store::test_dir("patch-link-rlib-class");
        let debug_dir = dir.join("target/debug");
        let deps_dir = debug_dir.join("deps");
        let sysroot_dir = dir.join("rustup/lib");
        fs::create_dir_all(&deps_dir).unwrap();
        fs::create_dir_all(&sysroot_dir).unwrap();
        let out = debug_dir.join("app");
        let target_rlib = deps_dir.join("libapp_lib.rlib");
        let sysroot_rlib = sysroot_dir.join("libstd.rlib");
        fs::write(&target_rlib, b"").unwrap();
        fs::write(&sysroot_rlib, b"").unwrap();

        let root = find_target_root(&out);
        assert!(is_target_root_ok(&target_rlib, &sysroot_rlib, root.as_deref()));
        let _ = fs::remove_dir_all(&dir);
    }

    fn is_target_root_ok(target_rlib: &Path, sysroot_rlib: &Path, root: Option<&Path>) -> bool {
        is_target_rlib(target_rlib, root) && !is_target_rlib(sysroot_rlib, root)
    }

    #[test]
    fn cgu_key_preserves_non_incremental_indices_and_strips_incremental_session() {
        assert_eq!(
            rlib_member_key("anyhow-8c9f.anyhow.7f7ffe-cgu.0.rcgu.o"),
            "anyhow-8c9f.anyhow.7f7ffe-cgu.0.rcgu.o"
        );
        assert_eq!(
            rlib_member_key("anyhow-8c9f.anyhow.7f7ffe-cgu.1.rcgu.o"),
            "anyhow-8c9f.anyhow.7f7ffe-cgu.1.rcgu.o"
        );
        assert_eq!(
            rlib_member_key("d.b0557599-cgu.0.rcgu.o"),
            "d.b0557599-cgu.0.rcgu.o"
        );
        assert_eq!(
            rlib_member_key("whizzle_desktop_lib-9988.02guplj461w5qp9474dq6x5lr.1ey808y.rcgu.o"),
            "whizzle_desktop_lib-9988.02guplj461w5qp9474dq6x5lr.rcgu.o"
        );
        assert_eq!(
            direct_obj_key(Path::new("/tmp/out/app.02guplj461w5.1ey808y.rcgu.o")),
            "/tmp/out/app.02guplj461w5.rcgu.o"
        );
        assert_eq!(
            direct_obj_key(Path::new("/tmp/out/app.b0557599-cgu.0.rcgu.o")),
            "/tmp/out/app.b0557599-cgu.0.rcgu.o"
        );
    }

    #[test]
    fn delta_sidecars_are_named_after_the_rlib() {
        let rlib = Path::new("/tmp/target/debug/deps/libfoo-1234.rlib");
        assert_eq!(
            delta_obj_path(rlib),
            PathBuf::from("/tmp/target/debug/.whizzler-delta/libfoo-1234.rlib.whizzler-delta.o")
        );
        assert_eq!(
            delta_roots_path(rlib),
            PathBuf::from("/tmp/target/debug/.whizzler-delta/libfoo-1234.rlib.whizzler-delta.roots")
        );
        assert_eq!(
            delta_abi_path(rlib),
            PathBuf::from("/tmp/target/debug/.whizzler-delta/libfoo-1234.rlib.whizzler-abi")
        );
        assert_eq!(
            crate::front::delta_fallback_file(Path::new("/tmp/s/session.log")),
            PathBuf::from("/tmp/s/session.delta-fallback")
        );
    }

    #[test]
    fn delta_rlibs_found_through_response_files_and_roots_read_fail_closed() {
        let dir = crate::store::test_dir("patch-link-delta-scan");
        let delta = dir.join("libdelta.rlib");
        let plain = dir.join("libplain.rlib");
        fs::write(&delta, b"").unwrap();
        fs::write(&plain, b"").unwrap();
        fs::create_dir_all(delta_dir_for(&delta)).unwrap();
        fs::write(delta_obj_path(&delta), b"").unwrap();
        let rsp = dir.join("link.rsp");
        fs::write(&rsp, format!("{}\n\"{}\"\n", plain.display(), delta.display())).unwrap();
        let args = vec!["-o".to_string(), dir.join("app").display().to_string(), format!("@{}", rsp.display())];
        assert_eq!(delta_rlibs_in(&args), vec![delta.clone()]);

        let roots = delta_roots_path(&delta);
        assert_eq!(read_delta_roots(&roots), None);
        fs::write(&roots, "_foo::bar\n\n  baz  \n").unwrap();
        assert_eq!(read_delta_roots(&roots), Some(vec!["_foo::bar".to_string(), "baz".to_string()]));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn delta_fallback_deletes_stale_rlib_and_sidecars_and_marks_session() {
        let dir = crate::store::test_dir("patch-link-delta-fallback");
        let stale = dir.join("libstale.rlib");
        let other = dir.join("libother.rlib");
        fs::create_dir_all(delta_dir_for(&stale)).unwrap();
        let sidecars = [delta_obj_path(&stale), delta_roots_path(&stale), delta_abi_path(&stale)];
        for p in sidecars.iter().chain([&stale, &other]) {
            fs::write(p, b"x").unwrap();
        }
        let session = dir.join("session.log");

        assert_eq!(fail_delta_closed(&[stale.clone()], Some(&session)), DELTA_FALLBACK_EXIT_CODE);
        assert!(!stale.exists(), "stale .rlib must be deleted so cargo recompiles it");
        for p in &sidecars {
            assert!(!p.exists(), "{} must be deleted", p.display());
        }
        assert!(other.is_file());
        let marker = crate::front::delta_fallback_file(&session);
        assert!(marker.is_file());
        assert!(fs::read_to_string(&marker).unwrap().contains("libstale.rlib"));

        // Without a session there is no marker, and the link still fails closed.
        fs::write(&stale, b"x").unwrap();
        fs::remove_file(&marker).unwrap();
        assert_eq!(fail_delta_closed(&[stale.clone()], None), DELTA_FALLBACK_EXIT_CODE);
        assert!(!stale.exists());
        assert!(!marker.exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
