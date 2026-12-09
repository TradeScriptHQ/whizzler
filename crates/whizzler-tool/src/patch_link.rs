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

use whizzler_object::patch::{PatchOutcome, patch_macho_arm64};

use crate::sha256::Sha256;

#[derive(Debug)]
struct LinkManifest {
    static_fingerprint: String,
    objects: BTreeMap<String, String>, // file_name -> sha256 hex
}

impl LinkManifest {
    fn to_json(&self) -> String {
        serde_json::json!({
            "version": 1,
            "static_fingerprint": self.static_fingerprint,
            "objects": self.objects,
        })
        .to_string()
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        if v.get("version")?.as_u64()? != 1 {
            return None;
        }
        let static_fingerprint = v.get("static_fingerprint")?.as_str()?.to_string();
        let obj_map = v.get("objects")?.as_object()?;
        let mut objects = BTreeMap::new();
        for (k, val) in obj_map {
            objects.insert(k.clone(), val.as_str()?.to_string());
        }
        Some(Self { static_fingerprint, objects })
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
fn expand_response_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    for arg in args {
        if let Some(path) = arg.strip_prefix('@')
            && let Ok(text) = fs::read_to_string(path)
        {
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
    out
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
    static_fingerprint: String,
}

fn parse_link_args(raw_args: &[String]) -> Option<ParsedLinkArgs> {
    let expanded = expand_response_args(raw_args);
    let mut output: Option<PathBuf> = None;
    let mut is_executable = true;
    let mut objects = Vec::new();
    let mut h = Sha256::new();
    h.field("whizzler-patch-link-v1");

    let mut i = 0usize;
    while i < expanded.len() {
        let arg = &expanded[i];
        if arg == "-o" {
            if let Some(next) = expanded.get(i + 1) {
                output = Some(PathBuf::from(next));
                h.field("-o");
                h.field(next);
                i += 2;
                continue;
            }
        } else if let Some(rest) = arg.strip_prefix("-o")
            && !rest.is_empty()
        {
            output = Some(PathBuf::from(rest));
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
        // Direct `.o` object files (crate CGUs) are tracked individually for diffing
        if arg.ends_with(".o") && !arg.starts_with('-') {
            objects.push(PathBuf::from(arg));
        } else {
            h.field(arg);
            // If this argument is an existing input library/archive, fingerprint its (size, mtime)
            if !arg.starts_with('-')
                && (arg.ends_with(".rlib")
                    || arg.ends_with(".a")
                    || arg.ends_with(".dylib")
                    || arg.ends_with(".tbd"))
                && let Ok(meta) = fs::metadata(arg)
            {
                h.field(&meta.len().to_string());
                if let Ok(mtime) = meta.modified()
                    && let Ok(dur) = mtime.duration_since(UNIX_EPOCH)
                {
                    h.field(&dur.as_nanos().to_string());
                }
            }
        }
        i += 1;
    }

    Some(ParsedLinkArgs {
        output: output?,
        is_executable,
        objects,
        static_fingerprint: h.hex(),
    })
}

fn patch_cache_dir(output: &Path) -> PathBuf {
    let abs = fs::canonicalize(output.parent().unwrap_or_else(|| Path::new(".")))
        .unwrap_or_else(|_| output.parent().unwrap_or_else(|| Path::new(".")).to_path_buf());
    // Walk up past `build/<crate>/<hash>/out` or `deps` to the profile/target root
    // so Cargo's per-unit `out/` cleanup never deletes our snapshot, while staying
    // on the same APFS volume for instant zero-copy `clonefile`.
    for anc in abs.ancestors() {
        if anc.file_name().is_some_and(|n| n == "debug" || n == "release" || n == "target") {
            return anc.join(".whizzler-patch");
        }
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

    if let Some(ref p) = parsed
        && p.is_executable
        && !p.objects.is_empty()
    {
        let prev_bin = prev_binary_path(&p.output);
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
                // Hash current `.o` files and find which ones changed
                let mut current_objects = BTreeMap::new();
                let mut changed_paths: Vec<PathBuf> = Vec::new();
                let mut all_hashed = true;
                for obj in &p.objects {
                    let Some(hash) = sha256_file(obj) else {
                        all_hashed = false;
                        break;
                    };
                    let key = obj.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
                    let is_unchanged = prev_manifest.objects.get(&key).is_some_and(|h| h == &hash)
                        || prev_manifest.objects.values().any(|h| h == &hash);
                    if !is_unchanged && key != "symbols.o" {
                        changed_paths.push(obj.clone());
                    }
                    current_objects.insert(key, hash);
                }

                if log_enabled() && (changed_paths.is_empty() || !all_hashed || changed_paths.len() > 32) {
                    eprintln!(
                        "[whizzler-patch-link] full link (all_hashed={all_hashed}, changed_o={})",
                        changed_paths.len()
                    );
                }

                if all_hashed && !changed_paths.is_empty() && changed_paths.len() <= 32 {
                    if cow_clone(&prev_bin, &p.output).is_ok() {
                        let refs: Vec<&Path> = changed_paths.iter().map(PathBuf::as_path).collect();
                        match patch_macho_arm64(&p.output, &refs) {
                            Ok(PatchOutcome::Patched(report)) => {
                                let _ = cow_clone(&p.output, &prev_bin);
                                let new_manifest = LinkManifest {
                                    static_fingerprint: p.static_fingerprint.clone(),
                                    objects: current_objects,
                                };
                                let _ = fs::write(&mpath, new_manifest.to_json());
                                if log_enabled() {
                                    eprintln!(
                                        "[whizzler-patch-link] patched {} in {:.1}ms (unchanged={}, in_place={}, trampolined={}, seg={}B)",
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
                            Ok(PatchOutcome::Fallback(reason)) => {
                                let _ = fs::remove_file(&p.output);
                                if log_enabled() {
                                    eprintln!("[whizzler-patch-link] fallback to ld64 ({reason})");
                                }
                            }
                            Err(e) => {
                                let _ = fs::remove_file(&p.output);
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

    // Full link via the real system linker
    let rc = run_real_linker(&real_linker, args);
    if rc == 0
        && let Some(p) = parsed
        && p.is_executable
        && !p.objects.is_empty()
        && p.output.is_file()
    {
        let prev_bin = prev_binary_path(&p.output);
        let mpath = manifest_path(&p.output);
        if cow_clone(&p.output, &prev_bin).is_ok() {
            let mut objects = BTreeMap::new();
            let mut ok = true;
            for obj in &p.objects {
                if let Some(hash) = sha256_file(obj) {
                    let key = obj.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
                    objects.insert(key, hash);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let manifest = LinkManifest {
                    static_fingerprint: p.static_fingerprint,
                    objects,
                };
                let _ = fs::write(&mpath, manifest.to_json());
                if log_enabled() {
                    eprintln!(
                        "[whizzler-patch-link] full link {} in {:.1}ms (saved snapshot, {} .o files)",
                        p.output.display(),
                        t0.elapsed().as_secs_f64() * 1000.0,
                        manifest.objects.len(),
                    );
                }
            }
        }
    }
    rc
}
