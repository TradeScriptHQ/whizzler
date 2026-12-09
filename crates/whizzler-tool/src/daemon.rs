//! Multi-worker resident `whizzlerd` pool for `whizzler build` (M2).
//!
//! Each worker slot `0..N` in `$WHIZZLER_HOME/daemon/` has a lockfile
//! (`worker-<i>.lock`) and Unix socket (`worker-<i>.sock`). Parallel Cargo
//! `rustc` wrapper invocations acquire a free slot via non-blocking `flock`,
//! spawn a detached `whizzlerd --idle-secs 300` on demand if that slot isn't
//! running yet, and run the compilation in-process with exact `stdout`/`stderr`
//! capture.
//!
//! Fail-closed: if `whizzlerd` is missing, `WHIZZLER_DAEMON=0`, all slots are
//! busy, the invocation uses LTO/LLVM/probes, or the worker disconnects, this
//! returns `None` so `wrapper.rs` falls straight back to spawning `rustc`.

#[cfg(unix)]
use std::fs::{self, File, OpenOptions};
#[cfg(unix)]
use std::io::{BufRead, BufReader, Write};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(unix)]
use std::os::unix::process::CommandExt;
#[cfg(unix)]
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::{Command, Stdio};
#[cfg(unix)]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(unix)]
fn pool_dir() -> PathBuf {
    crate::store::whizzler_home().join("daemon")
}

#[cfg(unix)]
fn find_whizzlerd() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("WHIZZLERD_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("whizzlerd");
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    let installed = crate::store::whizzler_home().join("bin").join("whizzlerd");
    installed.is_file().then_some(installed)
}

#[cfg(unix)]
fn worker_count() -> usize {
    if let Ok(v) = std::env::var("WHIZZLER_DAEMON_WORKERS")
        && let Ok(n) = v.parse::<usize>()
        && n > 0
    {
        return n.min(32);
    }
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 12))
        .unwrap_or(4)
}

#[cfg(unix)]
fn is_eligible(compiler: &[String], args: &[String], extra: &[String]) -> bool {
    if std::env::var_os("WHIZZLER_DAEMON").is_some_and(|v| v == "0") {
        return false;
    }
    if compiler.len() != 1 {
        return false;
    }
    let bin = Path::new(&compiler[0])
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if bin != "rustc" {
        return false;
    }
    // Only route compilations that actually use the whizzler codegen backend.
    let uses_whizzler = extra.iter().any(|a| a.contains("codegen-backend="));
    if !uses_whizzler {
        return false;
    }
    // Skip probe invocations and LTO/linker-plugin-lto invocations (fail closed).
    let mut prev_c = false;
    for a in args.iter().chain(extra.iter()) {
        if matches!(a.as_str(), "--version" | "-vV" | "-V" | "-h" | "--help" | "--print")
            || a.starts_with("--print=")
            || a.starts_with("-Clto")
            || a.starts_with("-Clinker-plugin-lto")
        {
            return false;
        }
        if prev_c && (a == "lto" || a.starts_with("lto=") || a.starts_with("linker-plugin-lto")) {
            return false;
        }
        prev_c = a == "-C";
    }
    true
}

#[cfg(unix)]
struct SlotLock {
    _file: File,
    sock_path: PathBuf,
}

#[cfg(unix)]
fn try_acquire_slot(dir: &Path, workers: usize) -> Option<SlotLock> {
    let start = (std::process::id() as usize) % workers;
    for offset in 0..workers {
        let idx = (start + offset) % workers;
        let lock_path = dir.join(format!("worker-{idx}.lock"));
        let Ok(file) = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)
        else {
            continue;
        };
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Some(SlotLock {
                _file: file,
                sock_path: dir.join(format!("worker-{idx}.sock")),
            });
        }
    }
    None
}

#[cfg(unix)]
fn connect_or_spawn(whizzlerd: &Path, sock_path: &Path) -> Option<UnixStream> {
    if let Ok(stream) = UnixStream::connect(sock_path) {
        return Some(stream);
    }
    let _ = fs::remove_file(sock_path);
    let mut cmd = Command::new(whizzlerd);
    cmd.arg("--sock")
        .arg(sock_path)
        .arg("--idle-secs")
        .arg("300")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    // Start the detached worker with a clean baseline env so request env vars
    // (CARGO_*, OUT_DIR, RUSTC_BOOTSTRAP, SDKROOT) never leak between crates.
    cmd.env_clear();
    for key in [
        "PATH",
        "HOME",
        "TMPDIR",
        "USER",
        "LANG",
        "LC_ALL",
        "RUSTUP_HOME",
        "CARGO_HOME",
        "WHIZZLER_HOME",
        "WHIZZLER_STORE",
        "WHIZZLER_GENERIC_CACHE",
        "WHIZZLER_GENERIC_CACHE_STATS",
        "WHIZZLER_TIME",
    ] {
        if let Some(val) = std::env::var_os(key) {
            cmd.env(key, val);
        }
    }
    // Detach into its own session so the warm worker survives after `whizzler build` exits.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }

    let mut child = cmd.spawn().ok()?;
    let stdout = child.stdout.take()?;
    let mut ready = String::new();
    let mut reader = BufReader::new(stdout);
    reader.read_line(&mut ready).ok()?;
    drop(reader);
    if ready.trim() != "READY" {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }
    UnixStream::connect(sock_path).ok()
}

/// What a warm `whizzlerd` worker made of one `rustc` invocation.
#[derive(Debug)]
pub struct CompileResult {
    pub exit_code: i32,
    pub stderr: Vec<u8>,
    pub stdout: Vec<u8>,
    /// The worker compiled only what changed, into the delta beside the
    /// `delta_rlib` it was given: rustc's outputs are the previous
    /// build's.
    pub delta_hit: bool,
}

/// Try to compile a single `rustc` invocation through a warm `whizzlerd` pool
/// worker, streaming `stderr` lines live to `on_stderr_line` so Cargo receives
/// `emit=metadata` artifact notifications immediately and pipelines downstream
/// crates while codegen runs.
#[cfg(unix)]
pub fn try_compile_streaming(
    compiler: &[String],
    args: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    bootstrap: bool,
    delta_rlib: Option<&Path>,
    mut on_stderr_line: impl FnMut(&[u8]),
) -> Option<CompileResult> {
    if !is_eligible(compiler, args, extra) {
        return None;
    }
    let whizzlerd = find_whizzlerd()?;
    let dir = pool_dir();
    if crate::store::create_private_dir_all(&dir).is_err() {
        return None;
    }
    let slot = try_acquire_slot(&dir, worker_count())?;
    let stream = connect_or_spawn(&whizzlerd, &slot.sock_path)?;

    static REQ_SEQ: AtomicUsize = AtomicUsize::new(0);
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let stdout_path = dir.join(format!("io-{pid}-{seq}.out"));
    let stderr_path = dir.join(format!("io-{pid}-{seq}.err"));
    let _ = fs::File::create(&stderr_path);

    struct Cleanup(PathBuf, PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
            let _ = fs::remove_file(&self.1);
        }
    }
    let _cleanup = Cleanup(stdout_path.clone(), stderr_path.clone());

    let cwd = std::env::current_dir()
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();

    let mut all_args = Vec::with_capacity(args.len() + extra.len());
    all_args.extend_from_slice(args);
    all_args.extend_from_slice(extra);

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

    let mut req = serde_json::json!({
        "cwd": cwd,
        "args": all_args,
        "env": env,
        "strip_incremental": false,
        "stdout_path": stdout_path.to_string_lossy(),
        "stderr_path": stderr_path.to_string_lossy(),
    });
    if let Some(rlib) = delta_rlib {
        req["delta_rlib"] = serde_json::Value::from(rlib.to_string_lossy());
    }
    let mut line = serde_json::to_string(&req).ok()?;
    line.push('\n');

    let mut writer = stream;
    if writer.write_all(line.as_bytes()).is_err() || writer.flush().is_err() {
        let _ = fs::remove_file(&slot.sock_path);
        return None;
    }

    // Read the completion reply on a helper thread while tailing `stderr_path`
    // live on the caller thread so Cargo receives `emit=metadata` immediately.
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done_bg = done.clone();
    let resp_handle = std::thread::spawn(move || {
        let mut reader = BufReader::new(writer);
        let mut resp = String::new();
        let n = reader.read_line(&mut resp).ok().unwrap_or(0);
        done_bg.store(true, Ordering::Release);
        if n == 0 { None } else { Some(resp) }
    });

    let mut err_reader = fs::File::open(&stderr_path).ok();
    let mut stderr_all = Vec::new();
    let mut pending = Vec::new();
    let mut buf = [0u8; 8192];
    let mut drain_new = |err_file: &mut Option<File>,
                         pending: &mut Vec<u8>,
                         stderr_all: &mut Vec<u8>,
                         on_line: &mut dyn FnMut(&[u8]),
                         flush_partial: bool| {
        if let Some(f) = err_file.as_mut() {
            loop {
                match std::io::Read::read(f, &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        stderr_all.extend_from_slice(&buf[..n]);
                        pending.extend_from_slice(&buf[..n]);
                    }
                }
            }
        }
        let mut start = 0;
        while let Some(pos) = pending[start..].iter().position(|&b| b == b'\n') {
            let end = start + pos + 1;
            on_line(&pending[start..end]);
            start = end;
        }
        if start > 0 {
            pending.drain(..start);
        }
        if flush_partial && !pending.is_empty() {
            on_line(pending);
            pending.clear();
        }
    };

    while !done.load(Ordering::Acquire) {
        let before = stderr_all.len();
        drain_new(&mut err_reader, &mut pending, &mut stderr_all, &mut on_stderr_line, false);
        if stderr_all.len() == before {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    let resp = match resp_handle.join().ok().flatten() {
        Some(r) => r,
        None => {
            let _ = fs::remove_file(&slot.sock_path);
            return None;
        }
    };
    drain_new(&mut err_reader, &mut pending, &mut stderr_all, &mut on_stderr_line, true);

    let v: serde_json::Value = serde_json::from_str(resp.trim()).ok()?;
    let exit_code = v.get("exit_code").and_then(|x| x.as_i64())? as i32;
    // Exit code 101 means an internal panic in rustc_driver; fall back to fresh rustc
    // only if we have not already streamed output to Cargo.
    if exit_code == 101 && stderr_all.is_empty() {
        return None;
    }

    let delta_hit = v.get("delta_hit").and_then(|x| x.as_bool()).unwrap_or(false);
    let stdout = fs::read(&stdout_path).unwrap_or_default();
    Some(CompileResult { exit_code, stderr: stderr_all, stdout, delta_hit })
}

/// Try to compile a single `rustc` invocation through a warm `whizzlerd` pool
/// worker. Returns `Some(result)` on success (including Rust compile errors
/// with non-zero exit codes), or `None` to fall back cleanly to spawning
/// `rustc`. `delta_rlib`: the rlib of a warm incremental library, which the
/// worker may compile as a delta of its previous build.
#[cfg(unix)]
pub fn try_compile(
    compiler: &[String],
    args: &[String],
    extra: &[String],
    sdkroot: Option<&str>,
    bootstrap: bool,
    delta_rlib: Option<&Path>,
) -> Option<CompileResult> {
    try_compile_streaming(compiler, args, extra, sdkroot, bootstrap, delta_rlib, |_| {})
}

/// Compile a recorded workspace crate directly through a warm `whizzlerd` worker
/// for the zero-Cargo fast-edit bypass (`TS-995`), optionally pruning untouched
/// `.rs` function bodies via `PruningFileLoader`.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn try_compile_fast(
    cwd: &str,
    args: &[String],
    env: &[(String, String)],
    delta_rlib: &Path,
    changed_files: &[PathBuf],
    prune_untouched: bool,
) -> Option<CompileResult> {
    if std::env::var_os("WHIZZLER_DAEMON").is_some_and(|v| v == "0") {
        return None;
    }
    let whizzlerd = find_whizzlerd()?;
    let dir = pool_dir();
    if crate::store::create_private_dir_all(&dir).is_err() {
        return None;
    }
    let slot = try_acquire_slot(&dir, worker_count())?;
    let stream = connect_or_spawn(&whizzlerd, &slot.sock_path)?;

    static FAST_SEQ: AtomicUsize = AtomicUsize::new(0);
    let seq = FAST_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let stdout_path = dir.join(format!("fast-{pid}-{seq}.out"));
    let stderr_path = dir.join(format!("fast-{pid}-{seq}.err"));

    struct Cleanup(PathBuf, PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
            let _ = fs::remove_file(&self.1);
        }
    }
    let _cleanup = Cleanup(stdout_path.clone(), stderr_path.clone());

    let changed_strs: Vec<String> = changed_files
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let filtered_env: Vec<(&str, &str)> = env
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "CARGO_MAKEFLAGS" | "MAKEFLAGS"))
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let req = serde_json::json!({
        "cwd": cwd,
        "args": args,
        "env": filtered_env,
        "delta_rlib": delta_rlib.to_string_lossy(),
        "changed_files": changed_strs,
        "prune_untouched": prune_untouched,
        "strip_incremental": prune_untouched,
        "stdout_path": stdout_path.to_string_lossy(),
        "stderr_path": stderr_path.to_string_lossy(),
    });
    let mut line = serde_json::to_string(&req).ok()?;
    line.push('\n');

    let mut reader = BufReader::new(stream);
    if reader.get_mut().write_all(line.as_bytes()).is_err()
        || reader.get_mut().flush().is_err()
    {
        let _ = fs::remove_file(&slot.sock_path);
        return None;
    }

    let mut resp = String::new();
    if reader.read_line(&mut resp).ok()? == 0 {
        let _ = fs::remove_file(&slot.sock_path);
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(resp.trim()).ok()?;
    let exit_code = v.get("exit_code").and_then(|x| x.as_i64())? as i32;
    if exit_code == 101 {
        return None;
    }
    let delta_hit = v.get("delta_hit").and_then(|x| x.as_bool()).unwrap_or(false);
    let stdout = fs::read(&stdout_path).unwrap_or_default();
    let stderr = fs::read(&stderr_path).unwrap_or_default();
    Some(CompileResult { exit_code, stderr, stdout, delta_hit })
}

#[cfg(not(unix))]
pub fn try_compile(
    _compiler: &[String],
    _args: &[String],
    _extra: &[String],
    _sdkroot: Option<&str>,
    _bootstrap: bool,
    _delta_rlib: Option<&std::path::Path>,
) -> Option<CompileResult> {
    None
}

#[cfg(unix)]
pub fn cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("status") => {
            let dir = pool_dir();
            let mut active = 0usize;
            if let Ok(entries) = fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().is_some_and(|e| e == "sock")
                        && let Ok(mut s) = UnixStream::connect(&p)
                    {
                        let _ = s.write_all(b"PING\n");
                        let _ = s.flush();
                        let mut r = BufReader::new(s);
                        let mut line = String::new();
                        if r.read_line(&mut line).is_ok() && line.contains("\"pong\":true") {
                            active += 1;
                        }
                    }
                }
            }
            println!(
                "whizzlerd: {active} warm worker(s) running (pool dir {}, max {})",
                dir.display(),
                worker_count()
            );
            0
        }
        Some("stop") => {
            let dir = pool_dir();
            let mut stopped = 0usize;
            if let Ok(entries) = fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.extension().is_some_and(|e| e == "sock") {
                        if let Ok(mut s) = UnixStream::connect(&p) {
                            let _ = s.write_all(b"SHUTDOWN\n");
                            let _ = s.flush();
                            stopped += 1;
                        }
                        let _ = fs::remove_file(&p);
                    }
                }
            }
            println!("whizzlerd: stopped {stopped} worker(s)");
            0
        }
        _ => {
            eprintln!("usage: whizzler daemon status | stop");
            2
        }
    }
}

#[cfg(not(unix))]
pub fn cmd(_args: &[String]) -> i32 {
    eprintln!("whizzler daemon is currently supported on Unix hosts only");
    1
}
