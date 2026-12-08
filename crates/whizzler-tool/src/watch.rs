//! `whizzler watch`: live function hot-patching loop.
//!
//! 1. Builds the target binary once with exported dynamic symbols and records the
//!    leaf crate's exact `rustc` invocation via `WHIZZLER_WATCH_RECORD`.
//! 2. Launches the binary with `WHIZZLER_HOTPATCH_SOCK` pointing to a Unix socket.
//! 3. Watches `.rs` files under `src/`; on save, replays `rustc` directly with
//!    `--emit=obj` (skipping Cargo startup AND full binary linking), links any
//!    emitted `.patch.o` files into a tiny `.dylib`/`.so`, and sends the patch
//!    path + symbol list over the socket so the running process hot-swaps live.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

struct RecordedRustc {
    cwd: String,
    program: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
}

impl RecordedRustc {
    fn from_json(bytes: &[u8]) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        let cwd = v.get("cwd")?.as_str()?.to_string();
        let program = v.get("program")?.as_str()?.to_string();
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
                Some((a.first()?.as_str()?.to_string(), a.get(1)?.as_str()?.to_string()))
            })
            .collect();
        Some(Self { cwd, program, args, env })
    }
}

fn usage() -> i32 {
    eprintln!(
        "usage: whizzler watch [--bin NAME] [--release] [--crate-dir DIR] [-- <app args>]\n\n\
         Builds the binary, runs it with WHIZZLER_HOTPATCH_SOCK, and live-patches\n\
         changed `whizzler_hotpatch::hotpatch_fn!` functions into the running process on save."
    );
    2
}

fn snapshot_rs_files(root: &Path) -> BTreeMap<PathBuf, (SystemTime, u64)> {
    let mut out = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                if path.file_name().is_some_and(|n| n == "target" || n == ".git") {
                    continue;
                }
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                if let Ok(mtime) = meta.modified() {
                    out.insert(path, (mtime, meta.len()));
                }
            }
        }
    }
    out
}

fn find_binary(crate_dir: &Path, bin_name: Option<&str>, release: bool) -> Option<PathBuf> {
    let target_root = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate_dir.join("target"));
    let profile_dir = target_root.join(if release { "release" } else { "debug" });
    if let Some(name) = bin_name {
        let p = profile_dir.join(name);
        return p.is_file().then_some(p);
    }
    let toml = std::fs::read_to_string(crate_dir.join("Cargo.toml")).ok()?;
    for line in toml.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("name") {
            let rest = rest.trim().strip_prefix('=')?.trim().trim_matches('"');
            let p = profile_dir.join(rest);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(unix)]
fn replay_rustc_patch(rec: &RecordedRustc, patch_dir: &Path) -> Result<(), i32> {
    let obj_out = patch_dir.join("obj");
    let _ = std::fs::create_dir_all(&obj_out);

    let mut args = Vec::with_capacity(rec.args.len());
    let mut i = 0;
    while i < rec.args.len() {
        let a = &rec.args[i];
        if a.starts_with("--emit=") {
            // Skip linking completely: only emit object code (which triggers WHIZZLER_HOTPATCH_DIR).
            args.push("--emit=obj".to_string());
            i += 1;
        } else if a == "--emit" {
            args.push("--emit=obj".to_string());
            i += 2;
        } else if a == "--out-dir" {
            args.push("--out-dir".to_string());
            args.push(obj_out.to_string_lossy().into_owned());
            i += 2;
        } else if a.starts_with("--out-dir=") {
            args.push(format!("--out-dir={}", obj_out.display()));
            i += 1;
        } else if a.starts_with("--error-format=") || a.starts_with("--json=") {
            i += 1;
        } else if a == "--error-format" || a == "--json" {
            i += 2;
        } else {
            args.push(a.clone());
            i += 1;
        }
    }

    let mut cmd = Command::new(&rec.program);
    if !rec.cwd.is_empty() {
        cmd.current_dir(&rec.cwd);
    }
    cmd.args(&args);
    for (k, v) in &rec.env {
        cmd.env(k, v);
    }
    cmd.env("WHIZZLER_HOTPATCH_DIR", patch_dir);
    let status = cmd.status().map_err(|_| 1)?;
    if status.success() { Ok(()) } else { Err(status.code().unwrap_or(1)) }
}

#[cfg(unix)]
fn link_patch_dylib(objs: &[PathBuf], out_dylib: &Path) -> Result<(), String> {
    let mut cmd = if cfg!(target_os = "macos") {
        let mut c = Command::new("clang");
        c.args(["-dynamiclib", "-undefined", "dynamic_lookup", "-o"]);
        c.arg(out_dylib);
        c
    } else {
        let mut c = Command::new("cc");
        c.args(["-shared", "-o"]);
        c.arg(out_dylib);
        c
    };
    for obj in objs {
        cmd.arg(obj);
    }
    let out = cmd.output().map_err(|e| format!("failed to run linker: {e}"))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    Ok(())
}

#[cfg(unix)]
fn send_jit_patch(sock_path: &Path, jit_path: &Path) -> Result<String, String> {
    let mut stream = std::os::unix::net::UnixStream::connect(sock_path)
        .map_err(|e| format!("connect {}: {e}", sock_path.display()))?;
    let msg = format!("JIT\t{}\n", jit_path.display());
    stream.write_all(msg.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(stream);
    let mut reply = String::new();
    reader.read_line(&mut reply).map_err(|e| e.to_string())?;
    Ok(reply.trim().to_string())
}

#[cfg(unix)]
fn send_patch(sock_path: &Path, dylib_path: &Path, syms: &[String]) -> Result<String, String> {
    let mut stream = std::os::unix::net::UnixStream::connect(sock_path)
        .map_err(|e| format!("connect {}: {e}", sock_path.display()))?;
    let msg = format!("{}\t{}\n", dylib_path.display(), syms.join(","));
    stream.write_all(msg.as_bytes()).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(stream);
    let mut reply = String::new();
    reader.read_line(&mut reply).map_err(|e| e.to_string())?;
    Ok(reply.trim().to_string())
}

#[cfg(not(unix))]
pub fn cmd(_args: &[String]) -> i32 {
    eprintln!("whizzler watch: hot-patching is currently supported on Unix (macOS / Linux) hosts only");
    1
}

#[cfg(unix)]
pub fn cmd(args: &[String]) -> i32 {
    let mut bin_name: Option<String> = None;
    let mut crate_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut release = false;
    let mut app_args: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return usage(),
            "--release" => release = true,
            "--bin" => {
                i += 1;
                let Some(v) = args.get(i) else { return usage(); };
                bin_name = Some(v.clone());
            }
            "--crate-dir" => {
                i += 1;
                let Some(v) = args.get(i) else { return usage(); };
                crate_dir = PathBuf::from(v);
            }
            "--" => {
                app_args.extend_from_slice(&args[i + 1..]);
                break;
            }
            other => {
                eprintln!("whizzler watch: unknown option `{other}`");
                return usage();
            }
        }
        i += 1;
    }

    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("whizzler watch: cannot locate whizzler binary: {e}");
            return 1;
        }
    };

    let pid = std::process::id();
    let record_path = std::env::temp_dir().join(format!("whizzler-watch-cmd-{pid}.json"));
    let _ = std::fs::remove_file(&record_path);

    let build_once = |patch_dir: Option<&Path>, record: bool| -> Result<(), i32> {
        let mut c = Command::new(&exe);
        c.current_dir(&crate_dir);
        c.arg("build");
        if release {
            c.arg("--release");
        }
        if let Some(ref b) = bin_name {
            c.args(["--bin", b]);
        }
        let mut rustflags = std::env::var("RUSTFLAGS").unwrap_or_default();
        let export_flag = if cfg!(target_os = "macos") {
            "-C link-arg=-Wl,-export_dynamic"
        } else {
            "-C link-arg=-rdynamic"
        };
        if !rustflags.contains(export_flag) {
            if !rustflags.is_empty() {
                rustflags.push(' ');
            }
            rustflags.push_str(export_flag);
        }
        c.env("RUSTFLAGS", rustflags);
        if record {
            c.env("WHIZZLER_WATCH_RECORD", &record_path);
        }
        if let Some(dir) = patch_dir {
            c.env("WHIZZLER_HOTPATCH_DIR", dir);
        }
        let status = c.status().map_err(|_| 1)?;
        if status.success() { Ok(()) } else { Err(status.code().unwrap_or(1)) }
    };

    eprintln!("whizzler watch: initial build...");
    if let Err(code) = build_once(None, true) {
        return code;
    }
    let recorded: Option<RecordedRustc> = std::fs::read(&record_path)
        .ok()
        .and_then(|b| RecordedRustc::from_json(&b));
    let _ = std::fs::remove_file(&record_path);
    if recorded.is_some() {
        eprintln!("whizzler watch: direct rustc fast-path active (skipping cargo + full link on edits)");
    }

    let Some(bin_path) = find_binary(&crate_dir, bin_name.as_deref(), release) else {
        eprintln!("whizzler watch: could not locate built binary (pass --bin NAME)");
        return 1;
    };

    let sock_path = std::env::temp_dir().join(format!("whizzler-hp-{pid}.sock"));
    let _ = std::fs::remove_file(&sock_path);

    let mut child = match Command::new(&bin_path)
        .args(&app_args)
        .env("WHIZZLER_HOTPATCH_SOCK", &sock_path)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("whizzler watch: failed to launch {}: {e}", bin_path.display());
            return 1;
        }
    };
    eprintln!("whizzler watch: running {} (socket {})", bin_path.display(), sock_path.display());

    let src_dir = crate_dir.join("src");
    let mut prev = snapshot_rs_files(&src_dir);
    let mut patch_gen = 0usize;

    loop {
        if let Ok(Some(status)) = child.try_wait() {
            let _ = std::fs::remove_file(&sock_path);
            return status.code().unwrap_or(0);
        }
        std::thread::sleep(Duration::from_millis(20));
        let now = snapshot_rs_files(&src_dir);
        if now == prev {
            continue;
        }
        prev = now;
        patch_gen += 1;
        let t0 = Instant::now();
        let patch_dir = std::env::temp_dir().join(format!("whizzler-patch-{pid}-{patch_gen}"));
        let _ = std::fs::remove_dir_all(&patch_dir);

        let compile_res = if let Some(ref rec) = recorded {
            replay_rustc_patch(rec, &patch_dir)
        } else {
            build_once(Some(&patch_dir), false)
        };
        if compile_res.is_err() {
            eprintln!("whizzler watch: build failed, waiting for next edit...");
            continue;
        }
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut objs = Vec::new();
        let mut jits = Vec::new();
        let mut syms = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&patch_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".patch.o")) {
                    objs.push(p);
                } else if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".patch.jit")) {
                    jits.push(p);
                } else if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with(".patch.syms")) {
                    if let Ok(text) = std::fs::read_to_string(&p) {
                        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                            syms.push(line.to_string());
                        }
                    }
                }
            }
        }
        if objs.is_empty() || syms.is_empty() {
            eprintln!("whizzler watch: no hot-patchable functions changed ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
            let _ = std::fs::remove_dir_all(&patch_dir);
            continue;
        }

        // Fast path: load .patch.jit directly into MAP_JIT memory (no clang, no dlopen/syspolicyd!).
        if !jits.is_empty() && jits.len() == objs.len() {
            let t_jit = Instant::now();
            let mut all_ok = true;
            let mut total_patched = 0usize;
            for jp in &jits {
                match send_jit_patch(&sock_path, jp) {
                    Ok(reply) if reply.starts_with("OK ") => {
                        total_patched += reply[3..].trim().parse::<usize>().unwrap_or(0);
                    }
                    other => {
                        eprintln!("whizzler watch: MAP_JIT fallback ({other:?}), using .dylib");
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok && total_patched > 0 {
                eprintln!(
                    "whizzler watch: hot-patched via MAP_JIT (OK {total_patched}) in {:.0} ms (rustc {:.0} ms, jit {:.1} ms)",
                    t0.elapsed().as_secs_f64() * 1e3,
                    compile_ms,
                    t_jit.elapsed().as_secs_f64() * 1e3
                );
                let _ = std::fs::remove_dir_all(&patch_dir);
                continue;
            }
        }

        let t_link = Instant::now();
        let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let dylib = patch_dir.join(format!("patch_{patch_gen}.{ext}"));
        if let Err(e) = link_patch_dylib(&objs, &dylib) {
            eprintln!("whizzler watch: patch link failed: {e}");
            continue;
        }
        let link_ms = t_link.elapsed().as_secs_f64() * 1e3;

        match send_patch(&sock_path, &dylib, &syms) {
            Ok(reply) => {
                eprintln!(
                    "whizzler watch: hot-patched ({reply}) in {:.0} ms (rustc {:.0} ms, link {:.1} ms)",
                    t0.elapsed().as_secs_f64() * 1e3,
                    compile_ms,
                    link_ms
                );
            }
            Err(e) => eprintln!("whizzler watch: failed to deliver patch: {e}"),
        }
    }
}
