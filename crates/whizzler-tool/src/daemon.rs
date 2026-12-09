//! Multi-worker resident `whizzlerd` pool for `whizzler build` (M2).
//!
//! Each worker slot `0..N` in `$WHIZZLER_HOME/daemon/` has a lockfile
//! (`worker-<i>.lock`) and Unix socket (`worker-<i>.sock`; in a short
//! directory of its own when the path there is too long for a socket, see
//! `make_sock_dir`). Parallel Cargo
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

/// The longest socket name in a pool: that of the last of `worker_count`'s
/// at most 32 slots.
#[cfg(unix)]
const LONGEST_SOCK_NAME: &str = "worker-31.sock";

/// The longest path a Unix socket can be bound or connected at: `sun_path`
/// holds it and a NUL (104 bytes in all on macOS, 108 on Linux).
#[cfg(unix)]
fn max_sock_path_len() -> usize {
    // SAFETY: `sockaddr_un` is plain data, for which all zeroes is a value.
    let addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    addr.sun_path.len() - 1
}

/// Do the sockets of a pool fit in `dir`?
#[cfg(unix)]
fn sock_fits(dir: &Path) -> bool {
    dir.join(LONGEST_SOCK_NAME).as_os_str().len() <= max_sock_path_len()
}

/// Where the sockets of a pool go when they do not fit beside its
/// lockfiles: `/tmp`, or failing that the system's temporary directory
/// (per user on macOS).
#[cfg(unix)]
fn sock_roots() -> Vec<PathBuf> {
    let mut roots = vec![PathBuf::from("/tmp")];
    let temp = std::env::temp_dir();
    if temp.components().ne(roots[0].components()) {
        roots.push(temp);
    }
    roots
}

/// `whizzler-<uid>`: a directory in a shared root that is the user's own.
#[cfg(unix)]
fn user_dir_name() -> String {
    // SAFETY: `geteuid` has no preconditions and cannot fail.
    format!("whizzler-{}", unsafe { libc::geteuid() })
}

/// The name of the short directory for the sockets of the pool in `pool`
/// (absolute): one per `WHIZZLER_HOME`.
#[cfg(unix)]
fn sock_key(pool: &Path) -> String {
    use std::os::unix::ffi::OsStrExt;
    crate::sha256::hex_of(pool.as_os_str().as_bytes())[..16].to_string()
}

/// The directory for the sockets of the pool in `pool`, made if need be.
/// That is `pool` itself when the longest socket path there fits in a
/// `sockaddr_un`. Otherwise (a long `WHIZZLER_HOME`, such as one under
/// macOS's `/var/folders/…/T/`, where `whizzlerd` could not listen) it is
/// `<root>/whizzler-<uid>/<hash of pool>` in the first of `roots` where it
/// fits and both directories are private to the user
/// (`private_tmp::user_dir_in`). The error says why there is none.
#[cfg(unix)]
fn make_sock_dir(pool: &Path, roots: &[PathBuf]) -> Result<PathBuf, String> {
    let pool = std::path::absolute(pool).map_err(|e| format!("{}: {e}", pool.display()))?;
    if sock_fits(&pool) {
        crate::store::create_private_dir_all(&pool).map_err(|e| format!("{}: {e}", pool.display()))?;
        return Ok(pool);
    }
    let (user, key) = (user_dir_name(), sock_key(&pool));
    let mut why = format!(
        "a socket in {} would be longer than {} bytes",
        pool.display(),
        max_sock_path_len()
    );
    for root in roots {
        let dir = root.join(&user).join(&key);
        if !sock_fits(&dir) {
            why.push_str(&format!("; so would one in {}", dir.display()));
            continue;
        }
        let made = crate::private_tmp::user_dir_in(root, &user)
            .and_then(|user_dir| crate::private_tmp::user_dir_in(&user_dir, &key));
        match made {
            Ok(dir) => return Ok(dir),
            Err(e) => why.push_str(&format!("; cannot use {}: {e}", dir.display())),
        }
    }
    Err(why)
}

/// The directories `make_sock_dir(pool, roots)` may have put sockets in:
/// `pool`, or else the short directories for it that are there and the
/// user's own. Nothing is created.
#[cfg(unix)]
fn sock_dirs(pool: &Path, roots: &[PathBuf]) -> Vec<PathBuf> {
    let pool = std::path::absolute(pool).unwrap_or_else(|_| pool.to_path_buf());
    if sock_fits(&pool) {
        return vec![pool];
    }
    let (user, key) = (user_dir_name(), sock_key(&pool));
    roots
        .iter()
        .map(|root| root.join(&user).join(&key))
        .filter(|dir| sock_fits(dir) && crate::private_tmp::check_user_dir(dir).is_ok())
        .collect()
}

/// The sockets in `dirs`.
#[cfg(unix)]
fn sockets(dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut socks = Vec::new();
    for dir in dirs {
        if let Ok(entries) = fs::read_dir(dir) {
            socks.extend(entries.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "sock")));
        }
    }
    socks
}

/// The session log line (`__WHIZZLER_SESSION`) that says why `whizzlerd`
/// could not listen: `nodaemon\t<why>`.
pub(crate) const NO_DAEMON: &str = "nodaemon";

/// Says, once, that `whizzlerd` could not listen and why, so builds go on
/// without it: rustc compiles each crate afresh and the fast-edit path
/// (`fast_edit.rs`, `delta.rs`) never engages. Under `whizzler build` it
/// goes to the session log, from which `front.rs` says it once after the
/// build, however many wrappers saw it (and cargo does not replay it on
/// later builds, as it would a wrapper's stderr); otherwise to stderr.
pub(crate) fn warn_cannot_listen(why: &str) {
    use std::io::Write as _;
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let why = why.replace(['\t', '\r', '\n'], " ");
    if let Some(session) = std::env::var_os("__WHIZZLER_SESSION").filter(|s| !s.is_empty())
        && let Ok(mut log) = std::fs::File::options().create(true).append(true).open(session)
    {
        let _ = log.write_all(format!("{NO_DAEMON}\t{why}\n").as_bytes());
        return;
    }
    eprintln!("whizzler: warning: whizzlerd cannot listen ({why}); building without it, so edits are not fast-patched");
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
    let socks = make_sock_dir(dir, &sock_roots()).map_err(|why| warn_cannot_listen(&why)).ok()?;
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
                sock_path: socks.join(format!("worker-{idx}.sock")),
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
    spawn_worker(whizzlerd, sock_path).map_err(|why| warn_cannot_listen(&why)).ok()
}

/// Starts a detached `whizzlerd` listening on `sock_path` and connects to
/// it, or says why it is not listening.
#[cfg(unix)]
fn spawn_worker(whizzlerd: &Path, sock_path: &Path) -> Result<UnixStream, String> {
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

    let mut child = cmd.spawn().map_err(|e| format!("cannot run {}: {e}", whizzlerd.display()))?;
    let stdout = child.stdout.take().ok_or("no pipe from whizzlerd")?;
    let mut ready = String::new();
    let read = BufReader::new(stdout).read_line(&mut ready);
    if ready.trim() != "READY" {
        let _ = child.kill();
        let status = child.wait();
        // `whizzlerd` that cannot listen says why on the line `READY` would be on.
        if let Some(why) = ready.trim().strip_prefix("ERROR ") {
            return Err(why.to_string());
        }
        let ended = match (read, status) {
            (Err(e), _) => format!("cannot read from it: {e}"),
            (Ok(0), Ok(status)) => format!("it exited ({status})"),
            (Ok(0), Err(_)) => "it exited".to_string(),
            (Ok(_), _) => format!("it said {:?}", ready.trim()),
        };
        return Err(format!("{} did not listen on {}: {ended}", whizzlerd.display(), sock_path.display()));
    }
    UnixStream::connect(sock_path).map_err(|e| format!("cannot connect to {}: {e}", sock_path.display()))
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
            let dirs = sock_dirs(&dir, &sock_roots());
            let mut active = 0usize;
            for p in sockets(&dirs) {
                if let Ok(mut s) = UnixStream::connect(&p) {
                    let _ = s.write_all(b"PING\n");
                    let _ = s.flush();
                    let mut r = BufReader::new(s);
                    let mut line = String::new();
                    if r.read_line(&mut line).is_ok() && line.contains("\"pong\":true") {
                        active += 1;
                    }
                }
            }
            let elsewhere: Vec<String> =
                dirs.iter().filter(|d| !d.ends_with(&dir)).map(|d| d.display().to_string()).collect();
            let socks =
                if elsewhere.is_empty() { String::new() } else { format!(", sockets in {}", elsewhere.join(", ")) };
            println!(
                "whizzlerd: {active} warm worker(s) running (pool dir {}{socks}, max {})",
                dir.display(),
                worker_count()
            );
            0
        }
        Some("stop") => {
            let mut stopped = 0usize;
            for p in sockets(&sock_dirs(&pool_dir(), &sock_roots())) {
                if let Ok(mut s) = UnixStream::connect(&p) {
                    let _ = s.write_all(b"SHUTDOWN\n");
                    let _ = s.flush();
                    stopped += 1;
                }
                let _ = fs::remove_file(&p);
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

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixListener;

    #[test]
    fn the_socket_path_limit_is_the_platforms() {
        #[cfg(target_os = "macos")]
        assert_eq!(max_sock_path_len(), 103);
        #[cfg(target_os = "linux")]
        assert_eq!(max_sock_path_len(), 107);
        // A socket at the limit binds; one byte longer does not.
        let dir = PathBuf::from(format!("/tmp/whizzler-tool-test-{}-sock-limit", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let at = |len: usize| {
            let prefix = format!("{}/", dir.display());
            PathBuf::from(format!("{prefix}{}", "s".repeat(len - prefix.len())))
        };
        let longest = at(max_sock_path_len());
        assert_eq!(longest.as_os_str().len(), max_sock_path_len());
        drop(UnixListener::bind(&longest).unwrap());
        assert!(UnixListener::bind(at(max_sock_path_len() + 1)).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn short_homes_keep_their_sockets_beside_the_lockfiles() {
        let pool = Path::new("/Users/someone/.whizzler/daemon");
        assert!(sock_fits(pool));
        assert_eq!(sock_dirs(pool, &sock_roots()), [pool]);
    }

    /// The home `fast_edit_gate.rs` builds in, under macOS's `$TMPDIR`, put
    /// the daemon's sockets at 109 bytes: `whizzlerd` could not listen.
    #[test]
    fn long_homes_get_sockets_that_fit() {
        let home = crate::store::test_dir("sock-long-home").join("whizzler-fast-edit-gate-123456789").join("x".repeat(40)).join("home");
        let pool = home.join("daemon");
        assert!(pool.join(LONGEST_SOCK_NAME).as_os_str().len() > max_sock_path_len());
        assert!(UnixListener::bind(pool.join(LONGEST_SOCK_NAME)).is_err());

        let roots = sock_roots();
        let dir = make_sock_dir(&pool, &roots).unwrap();
        assert_eq!(dir.parent().unwrap(), Path::new("/tmp").join(user_dir_name()));
        let sock = dir.join(LONGEST_SOCK_NAME);
        assert!(sock.as_os_str().len() <= max_sock_path_len(), "{} is too long", sock.display());
        for d in [dir.parent().unwrap(), &dir] {
            assert_eq!(fs::symlink_metadata(d).unwrap().permissions().mode() & 0o777, 0o700, "{}", d.display());
        }
        // The pool's own directory is made by `try_compile`, not here.
        assert!(!pool.exists());

        // A worker can listen there, and `whizzler daemon stop` finds it.
        let listener = UnixListener::bind(&sock).unwrap();
        UnixStream::connect(&sock).unwrap();
        assert!(sockets(&sock_dirs(&pool, &roots)).contains(&sock));
        drop(listener);

        // The same directory for the same home, another for another home.
        assert_eq!(make_sock_dir(&pool, &roots).unwrap(), dir);
        let other = make_sock_dir(&home.join("other").join("daemon"), &roots).unwrap();
        assert_ne!(other, dir);
        for d in [&dir, &other] {
            fs::remove_dir_all(d).unwrap();
        }
        fs::remove_dir_all(crate::store::test_dir("sock-long-home")).unwrap();
    }

    #[test]
    fn a_per_user_directory_someone_else_could_use_is_passed_over() {
        let base = PathBuf::from(format!("/tmp/whizzler-tool-test-{}-sock-roots", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let (bad, good) = (base.join("a"), base.join("b"));
        for root in [&bad, &good] {
            fs::create_dir_all(root).unwrap();
            fs::set_permissions(root, fs::Permissions::from_mode(0o700)).unwrap();
        }
        // Group and others can write in it: another user could swap the sockets.
        fs::create_dir(bad.join(user_dir_name())).unwrap();
        fs::set_permissions(bad.join(user_dir_name()), fs::Permissions::from_mode(0o777)).unwrap();
        let pool = crate::store::test_dir("sock-roots").join("y".repeat(100)).join("daemon");
        let roots = [bad.clone(), good.clone()];
        let dir = make_sock_dir(&pool, &roots).unwrap();
        assert!(dir.starts_with(good.join(user_dir_name())), "{}", dir.display());
        assert_eq!(sock_dirs(&pool, &roots), [dir]);
        // With nowhere to go, the error says why.
        let why = make_sock_dir(&pool, &roots[..1]).unwrap_err();
        assert!(why.contains("longer than") && why.contains("not a directory private"), "{why}");
        fs::remove_dir_all(&base).unwrap();
        fs::remove_dir_all(crate::store::test_dir("sock-roots")).unwrap();
    }
}
