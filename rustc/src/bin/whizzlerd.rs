//! `whizzlerd`: resident Rust compiler daemon for `whizzler watch`.
//!
//! Keeps `librustc_driver` and `WhizzlerCodegenBackend` warm in RAM so repeated
//! single-function hot-patch compilations avoid `rustc` process spawn, `dyld`
//! loading, and `dlopen` of the codegen backend plugin.
//!
//! Protocol: newline-delimited JSON over a Unix domain socket (`--sock PATH`).
//! Request:
//!   {"cwd":"...","args":[...],"env":[["K","V"],...],"patch_dir":"..."}
//! Response:
//!   {"ok":true,"exit_code":0,"compile_ms":6.2}

#![feature(rustc_private)]

extern crate rustc_driver;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_session;

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::time::Instant;

struct DaemonCallbacks {
    patch_dir: Option<String>,
    delta_rlib: Option<String>,
    changed_files: Vec<PathBuf>,
    prune_untouched: bool,
    delta_hit: bool,
    prewarm: bool,
    direct_err: Option<String>,
    started: Instant,
    #[cfg(unix)]
    early_reply: Option<std::os::unix::net::UnixStream>,
    /// Set before any reply goes out, so [`watch_client`] lets the client hang up after it.
    #[cfg(unix)]
    answered: std::sync::Arc<std::sync::atomic::AtomicBool>,
    replied_early: bool,
}

impl rustc_driver::Callbacks for DaemonCallbacks {
    fn config(&mut self, config: &mut rustc_interface::interface::Config) {
        config.make_codegen_backend = Some(Box::new(|_opts| {
            Box::new(rustc_codegen_whizzler::WhizzlerCodegenBackend)
        }));
        if self.prune_untouched && !self.changed_files.is_empty() {
            config.file_loader = Some(rustc_codegen_whizzler::make_pruning_file_loader(
                &self.changed_files,
            ));
        }
    }

    fn after_analysis<'tcx>(
        &mut self,
        _compiler: &rustc_interface::interface::Compiler,
        tcx: rustc_middle::ty::TyCtxt<'tcx>,
    ) -> rustc_driver::Compilation {
        if self.prewarm {
            // Speculative background pre-warm: keep librustc_driver, .rmeta cache,
            // and OS pages hot in RAM without running codegen or writing patch files.
            return rustc_driver::Compilation::Stop;
        }
        if let Some(ref patch_dir) = self.patch_dir {
            match rustc_codegen_whizzler::compile_hotpatch_direct(tcx, patch_dir) {
                Ok(true) => return rustc_driver::Compilation::Stop,
                Ok(false) => return rustc_driver::Compilation::Continue,
                Err(e) => {
                    self.direct_err = Some(e);
                    return rustc_driver::Compilation::Stop;
                }
            }
        }
        if let Some(ref delta_rlib) = self.delta_rlib {
            let pruned = self.prune_untouched && !self.changed_files.is_empty();
            match rustc_codegen_whizzler::try_compile_delta(
                tcx,
                std::path::Path::new(delta_rlib),
                &self.changed_files,
                pruned,
            ) {
                Ok(true) => {
                    self.delta_hit = true;
                    #[cfg(unix)]
                    if let Some(mut stream) = self.early_reply.take() {
                        self.answered.store(true, std::sync::atomic::Ordering::Release);
                        let _ = std::io::stdout().flush();
                        let _ = std::io::stderr().flush();
                        let ms = self.started.elapsed().as_secs_f64() * 1e3;
                        let msg = format!(
                            "{{\"ok\":true,\"exit_code\":0,\"compile_ms\":{ms:.2},\"delta_hit\":true}}\n"
                        );
                        if stream.write_all(msg.as_bytes()).is_ok() && stream.flush().is_ok() {
                            self.replied_early = true;
                        }
                    }
                    return rustc_driver::Compilation::Stop;
                }
                Ok(false) => {
                    if pruned {
                        // Never continue codegen with pruned bodies; fail closed so
                        // `whizzler build` falls back cleanly to normal Cargo.
                        self.direct_err = Some("pruned delta miss".to_string());
                        return rustc_driver::Compilation::Stop;
                    }
                    return rustc_driver::Compilation::Continue;
                }
                Err(e) => {
                    self.direct_err = Some(e);
                    return rustc_driver::Compilation::Stop;
                }
            }
        }
        rustc_driver::Compilation::Continue
    }
}

struct CompileRequest {
    cwd: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    patch_dir: Option<String>,
    delta_rlib: Option<String>,
    changed_files: Vec<PathBuf>,
    prune_untouched: bool,
    strip_incremental: bool,
    prewarm: bool,
    stdout_path: Option<String>,
    stderr_path: Option<String>,
}

impl CompileRequest {
    fn from_json(line: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(line).map_err(|e| format!("invalid json: {e}"))?;
        let cwd = v
            .get("cwd")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let args = v
            .get("args")
            .and_then(|x| x.as_array())
            .ok_or_else(|| "missing `args` array".to_string())?
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect();
        let env = v
            .get("env")
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|pair| {
                        let a = pair.as_array()?;
                        Some((a.first()?.as_str()?.to_string(), a.get(1)?.as_str()?.to_string()))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let patch_dir = v
            .get("patch_dir")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let delta_rlib = v
            .get("delta_rlib")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let changed_files = v
            .get("changed_files")
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(PathBuf::from))
                    .collect()
            })
            .unwrap_or_default();
        let prune_untouched = v
            .get("prune_untouched")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let strip_incremental = v
            .get("strip_incremental")
            .and_then(|x| x.as_bool())
            .unwrap_or(patch_dir.is_some() || prune_untouched);
        let prewarm = v
            .get("prewarm")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let stdout_path = v
            .get("stdout_path")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let stderr_path = v
            .get("stderr_path")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        Ok(Self {
            cwd,
            args,
            env,
            patch_dir,
            delta_rlib,
            changed_files,
            prune_untouched,
            strip_incremental,
            prewarm,
            stdout_path,
            stderr_path,
        })
    }
}

fn pruned_incremental_dir(rlib: &str) -> PathBuf {
    // Place pruned incremental state on fast internal NVMe rather than a potentially
    // slow external target volume (`serialize_dep_graph` drops from ~6.3s to <1s).
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in rlib.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let root = std::env::var_os("WHIZZLER_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".whizzler")))
        .unwrap_or_else(std::env::temp_dir);
    root.join("pruned-incr").join(format!("{h:016x}"))
}

/// Finalize any `s-*-working` incremental session directories under `incr_root`
/// after `Callbacks::after_analysis` returns `Compilation::Stop` (which skips
/// `rustc_interface`'s `Linker::link` -> `finalize_session_directory`).
fn finalize_pruned_incremental_sessions(incr_root: &std::path::Path) {
    let Ok(crate_dirs) = std::fs::read_dir(incr_root) else {
        return;
    };
    for crate_entry in crate_dirs.flatten() {
        let crate_dir = crate_entry.path();
        if !crate_dir.is_dir() {
            continue;
        }
        let Ok(sessions) = std::fs::read_dir(&crate_dir) else {
            continue;
        };
        let mut working = Vec::new();
        let mut old_finalized = Vec::new();
        for sess in sessions.flatten() {
            let p = sess.path();
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.ends_with("-working") && p.is_dir() {
                working.push(p);
            } else if name.starts_with("s-") && !name.ends_with(".lock") && p.is_dir() {
                old_finalized.push(p);
            }
        }
        if working.is_empty() {
            continue;
        }
        // `rustc_incremental` expects a 25-char lowercase base-36 SVH suffix.
        let mut newly_finalized = false;
        for w in working {
            let Some(name) = w.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let prefix = &name[..name.len() - "working".len()];
            let finalized = crate_dir.join(format!("{prefix}0000000000000000000000000"));
            if std::fs::rename(&w, &finalized).is_ok() {
                newly_finalized = true;
            }
        }
        if newly_finalized {
            for old in old_finalized {
                let _ = std::fs::remove_dir_all(&old);
            }
        }
    }
}

fn prepare_rustc_args(req: &CompileRequest) -> Vec<String> {
    let is_hotpatch = req.patch_dir.is_some();
    let is_pruned = req.prune_untouched && !req.changed_files.is_empty();
    let mut out = Vec::with_capacity(req.args.len() + 8);
    out.push("rustc".to_string());
    let mut i = 0;
    while i < req.args.len() {
        let a = &req.args[i];
        // We inject WhizzlerCodegenBackend directly via Callbacks::config so rustc
        // never dlopens librustc_codegen_whizzler.dylib on each compile.
        if a == "-Z" {
            if let Some(next) = req.args.get(i + 1)
                && next.starts_with("codegen-backend=")
            {
                i += 2;
                continue;
            }
        } else if a.starts_with("-Zcodegen-backend=") {
            i += 1;
            continue;
        }
        // In pruned fast-edit mode, strip existing --cap-lints so we can pass
        // --cap-lints=allow (preventing `#![deny(unused_variables)]` on `{ loop {} }`).
        if is_pruned {
            if a == "--cap-lints" {
                i += 2;
                continue;
            } else if a.starts_with("--cap-lints=") {
                i += 1;
                continue;
            }
        }
        // In hot-patch or pruned fast-edit mode, skip incremental dep-graph disk
        // serialization so pruned HIR never pollutes Cargo's incremental cache.
        if req.strip_incremental || is_hotpatch || is_pruned {
            let skip_c_val = |v: &str| {
                ((req.strip_incremental || is_pruned) && v.starts_with("incremental="))
                    || (is_hotpatch
                        && (v.starts_with("debuginfo=")
                            || v.starts_with("split-debuginfo=")
                            || v.starts_with("codegen-units=")))
            };
            if a == "-C" {
                if let Some(next) = req.args.get(i + 1)
                    && skip_c_val(next)
                {
                    i += 2;
                    continue;
                }
            } else if let Some(rest) = a.strip_prefix("-C")
                && skip_c_val(rest)
            {
                i += 1;
                continue;
            }
        }
        out.push(a.clone());
        i += 1;
    }
    if is_pruned {
        out.push("--cap-lints=allow".to_string());
        if let Some(ref rlib) = req.delta_rlib {
            let pruned_incr = pruned_incremental_dir(rlib);
            let _ = std::fs::create_dir_all(&pruned_incr);
            out.push(format!("-Cincremental={}", pruned_incr.display()));
        }
    }
    if is_hotpatch {
        out.push("-C".to_string());
        out.push("debuginfo=0".to_string());
        out.push("-C".to_string());
        out.push("codegen-units=1".to_string());
    }
    out
}

#[cfg(unix)]
struct StdioRedirect {
    saved_stdout: Option<libc::c_int>,
    saved_stderr: Option<libc::c_int>,
}

#[cfg(unix)]
impl StdioRedirect {
    fn install(stdout_path: Option<&str>, stderr_path: Option<&str>) -> Self {
        use std::os::unix::io::IntoRawFd;
        let redirect_fd = |target_fd: libc::c_int, path: &str| -> Option<libc::c_int> {
            let file = std::fs::File::create(path).ok()?;
            let new_fd = file.into_raw_fd();
            let saved = unsafe { libc::dup(target_fd) };
            if saved < 0 {
                unsafe { libc::close(new_fd) };
                return None;
            }
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            if unsafe { libc::dup2(new_fd, target_fd) } < 0 {
                unsafe {
                    libc::close(new_fd);
                    libc::close(saved);
                }
                return None;
            }
            unsafe { libc::close(new_fd) };
            Some(saved)
        };
        let saved_stdout = stdout_path.and_then(|p| redirect_fd(libc::STDOUT_FILENO, p));
        let saved_stderr = stderr_path.and_then(|p| redirect_fd(libc::STDERR_FILENO, p));
        Self {
            saved_stdout,
            saved_stderr,
        }
    }
}

#[cfg(unix)]
impl Drop for StdioRedirect {
    fn drop(&mut self) {
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
        if let Some(fd) = self.saved_stdout.take() {
            unsafe {
                libc::dup2(fd, libc::STDOUT_FILENO);
                libc::close(fd);
            }
        }
        if let Some(fd) = self.saved_stderr.take() {
            unsafe {
                libc::dup2(fd, libc::STDERR_FILENO);
                libc::close(fd);
            }
        }
    }
}

fn handle_compile(
    req: CompileRequest,
    #[cfg(unix)] early_reply: Option<std::os::unix::net::UnixStream>,
    #[cfg(unix)] answered: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> (bool, i32, f64, bool, bool) {
    let t0 = Instant::now();

    if !req.cwd.is_empty() {
        let target = PathBuf::from(&req.cwd);
        if std::env::current_dir().ok().as_ref() != Some(&target) {
            let _ = std::env::set_current_dir(&target);
        }
    }

    // Apply request environment variables while daemon is single-threaded
    // between compilations, and save previous values so we can restore them.
    let mut saved: Vec<(String, Option<String>)> = Vec::with_capacity(req.env.len() + 1);
    for (k, v) in &req.env {
        saved.push((k.clone(), std::env::var(k).ok()));
        unsafe { std::env::set_var(k, v) };
    }
    if let Some(ref pd) = req.patch_dir {
        saved.push(("WHIZZLER_HOTPATCH_DIR".to_string(), std::env::var("WHIZZLER_HOTPATCH_DIR").ok()));
        unsafe { std::env::set_var("WHIZZLER_HOTPATCH_DIR", pd) };
    }

    rustc_codegen_whizzler::reset_daemon_state();
    let rustc_args = prepare_rustc_args(&req);

    #[cfg(unix)]
    let _stdio = StdioRedirect::install(req.stdout_path.as_deref(), req.stderr_path.as_deref());

    let patch_dir = req.patch_dir.clone();
    let delta_rlib = req.delta_rlib.clone();
    let changed_files = req.changed_files.clone();
    let prune_untouched = req.prune_untouched;
    let prewarm = req.prewarm;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let mut callbacks = DaemonCallbacks {
            patch_dir,
            delta_rlib,
            changed_files,
            prune_untouched,
            delta_hit: false,
            prewarm,
            direct_err: None,
            started: t0,
            #[cfg(unix)]
            early_reply,
            #[cfg(unix)]
            answered,
            replied_early: false,
        };
        let res = rustc_driver::catch_fatal_errors(|| {
            rustc_driver::compiler_entrypoint(&rustc_args, &mut callbacks);
        });
        (res, callbacks.direct_err, callbacks.delta_hit, callbacks.replied_early)
    }));

    #[cfg(unix)]
    drop(_stdio);

    // Restore environment variables in reverse order.
    for (k, prev) in saved.into_iter().rev() {
        match prev {
            Some(v) => unsafe { std::env::set_var(&k, v) },
            None => unsafe { std::env::remove_var(&k) },
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    match result {
        Ok((Ok(()), None, delta_hit, replied_early)) => {
            if delta_hit
                && req.prune_untouched
                && !req.changed_files.is_empty()
                && let Some(ref rlib) = req.delta_rlib
            {
                let incr_dir = pruned_incremental_dir(rlib);
                let _ = std::thread::spawn(move || finalize_pruned_incremental_sessions(&incr_dir));
            }
            (true, 0, elapsed_ms, delta_hit, replied_early)
        }
        Ok((_, Some(_), _, replied_early)) | Ok((Err(_), _, _, replied_early)) => {
            (false, 1, elapsed_ms, false, replied_early)
        }
        Err(_) => (false, 101, elapsed_ms, false, false),
    }
}

/// Whether the client at the other end of `stream` has hung up. Never blocks and never
/// consumes what the client sent.
#[cfg(unix)]
fn client_hung_up(stream: &std::os::unix::net::UnixStream, wait_ms: libc::c_int) -> bool {
    use std::os::unix::io::AsRawFd;
    let fd = stream.as_raw_fd();
    let mut poll = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
    if unsafe { libc::poll(&mut poll, 1, wait_ms) } <= 0 {
        return false;
    }
    if poll.revents & (libc::POLLHUP | libc::POLLERR) != 0 {
        return true;
    }
    let mut byte = 0u8;
    let read = unsafe {
        libc::recv(fd, (&raw mut byte).cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT)
    };
    match read {
        0 => true,
        n if n > 0 => {
            // More than its request (no client sends that): look again after the wait
            // instead of spinning on a socket that stays readable.
            std::thread::sleep(std::time::Duration::from_millis(wait_ms.max(0) as u64));
            false
        }
        _ => {
            let kind = std::io::Error::last_os_error().kind();
            !matches!(kind, std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted)
        }
    }
}

/// Stops this worker when the client of the compile it is running hangs up before the reply.
///
/// Every client (`whizzler build`'s rustc wrapper, the fast-edit bypass, `whizzler watch`)
/// waits for the reply, so a hang-up before it means the client was killed: Ctrl-C, or a dev
/// loop that restarts `whizzler build` when a file changes. rustc cannot be stopped partway,
/// so the worker would finish the abandoned compile and keep writing into `target/` while
/// the next build already runs (and that build's wrapper can take this slot, then wait behind
/// it). The worker exits instead, taking the request's output files the client would have
/// removed; the pool spawns a new worker on the slot's next request.
#[cfg(unix)]
fn watch_client(
    stream: &std::os::unix::net::UnixStream,
    answered: std::sync::Arc<std::sync::atomic::AtomicBool>,
    request_files: Vec<String>,
    sock_path: PathBuf,
) {
    use std::sync::atomic::Ordering;
    let Ok(stream) = stream.try_clone() else { return };
    let _ = std::thread::Builder::new()
        .name("whizzlerd-client".into())
        .spawn(move || {
            while !answered.load(Ordering::Acquire) {
                if !client_hung_up(&stream, 100) {
                    continue;
                }
                // A client may hang up once it has its reply, and only then.
                if answered.load(Ordering::Acquire) {
                    return;
                }
                for file in &request_files {
                    let _ = std::fs::remove_file(file);
                }
                let _ = std::fs::remove_file(&sock_path);
                unsafe { libc::_exit(0) };
            }
        });
}

#[cfg(unix)]
fn spawn_parent_watchdog(parent_pid: i32, sock_path: PathBuf) {
    let _ = std::thread::Builder::new()
        .name("whizzlerd-watchdog".into())
        .spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(500));
            let alive = unsafe { libc::kill(parent_pid, 0) == 0 };
            if !alive {
                let _ = std::fs::remove_file(&sock_path);
                std::process::exit(0);
            }
        });
}

#[cfg(unix)]
fn spawn_idle_watchdog(
    idle_secs: u64,
    sock_path: PathBuf,
    last_activity: std::sync::Arc<std::sync::atomic::AtomicU64>,
    busy: std::sync::Arc<std::sync::atomic::AtomicBool>,
) {
    use std::sync::atomic::Ordering;
    let _ = std::thread::Builder::new()
        .name("whizzlerd-idle".into())
        .spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(2));
            if busy.load(Ordering::Relaxed) {
                continue;
            }
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let last = last_activity.load(Ordering::Relaxed);
            if now.saturating_sub(last) >= idle_secs {
                let _ = std::fs::remove_file(&sock_path);
                std::process::exit(0);
            }
        });
}

#[cfg(unix)]
fn main() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    let args: Vec<String> = std::env::args().collect();
    let mut sock_path: Option<PathBuf> = std::env::var_os("WHIZZLERD_SOCK").map(PathBuf::from);
    let mut parent_pid: Option<i32> = None;
    let mut idle_secs: Option<u64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--sock" => {
                i += 1;
                sock_path = args.get(i).map(PathBuf::from);
            }
            "--parent-pid" => {
                i += 1;
                parent_pid = args.get(i).and_then(|s| s.parse::<i32>().ok());
            }
            "--idle-secs" => {
                i += 1;
                idle_secs = args.get(i).and_then(|s| s.parse::<u64>().ok()).filter(|&n| n > 0);
            }
            "-h" | "--help" => {
                eprintln!("usage: whizzlerd --sock PATH [--parent-pid PID] [--idle-secs N]");
                std::process::exit(0);
            }
            other => {
                eprintln!("whizzlerd: unknown argument `{other}`");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let Some(sock_path) = sock_path else {
        eprintln!("whizzlerd: --sock PATH is required");
        std::process::exit(2);
    };

    if let Some(parent) = sock_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::remove_file(&sock_path);
    let listener = match std::os::unix::net::UnixListener::bind(&sock_path) {
        Ok(l) => l,
        Err(e) => {
            let why = format!("failed to bind {}: {e}", sock_path.display());
            eprintln!("whizzlerd: {why}");
            // Where `READY` would be, for the `whizzler` waiting on it (whose
            // pool workers' stderr goes nowhere).
            println!("ERROR {why}");
            std::process::exit(1);
        }
    };

    if let Some(ppid) = parent_pid {
        spawn_parent_watchdog(ppid, sock_path.clone());
    }
    let now_secs = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    };
    let last_activity = std::sync::Arc::new(AtomicU64::new(now_secs()));
    let busy = std::sync::Arc::new(AtomicBool::new(false));
    if let Some(secs) = idle_secs {
        spawn_idle_watchdog(secs, sock_path.clone(), last_activity.clone(), busy.clone());
    }

    rustc_codegen_whizzler::enable_ram_body_cache();

    // Signal readiness to parent (`whizzler watch` / `daemon` pool) with zero polling delay.
    println!("READY");
    let _ = std::io::stdout().flush();

    for stream in listener.incoming().flatten() {
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    last_activity.store(now_secs(), Ordering::Relaxed);
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if trimmed == "PING" {
                        let _ = reader.get_mut().write_all(b"{\"ok\":true,\"pong\":true}\n");
                        let _ = reader.get_mut().flush();
                        continue;
                    }
                    if trimmed == "SHUTDOWN" {
                        let _ = std::fs::remove_file(&sock_path);
                        let _ = reader.get_mut().write_all(b"{\"ok\":true}\n");
                        let _ = reader.get_mut().flush();
                        std::process::exit(0);
                    }
                    busy.store(true, Ordering::Relaxed);
                    let mut already_replied = false;
                    let answered = std::sync::Arc::new(AtomicBool::new(false));
                    let reply = match CompileRequest::from_json(trimmed) {
                        Ok(req) => {
                            let early = if req.delta_rlib.is_some() {
                                reader.get_ref().try_clone().ok()
                            } else {
                                None
                            };
                            let request_files =
                                req.stdout_path.iter().chain(&req.stderr_path).cloned().collect();
                            watch_client(reader.get_ref(), answered.clone(), request_files, sock_path.clone());
                            let (ok, exit_code, compile_ms, delta_hit, replied_early) =
                                handle_compile(req, early, answered.clone());
                            already_replied = replied_early;
                            format!(
                                "{{\"ok\":{ok},\"exit_code\":{exit_code},\"compile_ms\":{compile_ms:.2},\"delta_hit\":{delta_hit}}}\n"
                            )
                        }
                        Err(e) => {
                            let msg = serde_json::to_string(&e).unwrap_or_else(|_| "\"bad request\"".into());
                            format!("{{\"ok\":false,\"exit_code\":2,\"error\":{msg}}}\n")
                        }
                    };
                    answered.store(true, Ordering::Release);
                    busy.store(false, Ordering::Relaxed);
                    last_activity.store(now_secs(), Ordering::Relaxed);
                    if !already_replied
                        && (reader.get_mut().write_all(reply.as_bytes()).is_err()
                            || reader.get_mut().flush().is_err())
                    {
                        break;
                    }
                }
            }
        }
    }

    let _ = std::fs::remove_file(&sock_path);
}

#[cfg(not(unix))]
fn main() {
    eprintln!("whizzlerd is currently supported on Unix hosts only");
    std::process::exit(1);
}

#[cfg(all(test, unix))]
mod tests {
    use super::client_hung_up;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    #[test]
    fn a_client_has_hung_up_only_once_it_closes_its_end() {
        let (worker, mut client) = UnixStream::pair().unwrap();
        assert!(!client_hung_up(&worker, 0));
        assert!(!client_hung_up(&worker, 20));

        // Bytes from a client still connected are not a hang-up, and are left to be read.
        client.write_all(b"PING\n").unwrap();
        assert!(!client_hung_up(&worker, 0));
        let mut line = [0u8; 5];
        (&worker).read_exact(&mut line).unwrap();
        assert_eq!(&line, b"PING\n");

        drop(client);
        assert!(client_hung_up(&worker, 100));
    }
}
