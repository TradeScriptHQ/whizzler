//! `whizzler watch`: live function hot-patching loop.
//!
//! 1. Builds the target binary once with exported dynamic symbols and records the
//!    leaf crate's exact `rustc` invocation via `WHIZZLER_WATCH_RECORD`.
//! 2. Launches the binary with `WHIZZLER_HOTPATCH_SOCK` pointing to a Unix socket,
//!    and starts the resident `whizzlerd` compiler daemon (if installed) to keep
//!    `rustc_driver` and `WhizzlerCodegenBackend` warm in RAM.
//! 3. Watches `.rs` files under `src/` (via `kqueue` on macOS, poll fallback elsewhere);
//!    on save, compiles via `whizzlerd` (~9 ms) with fail-closed fallback to direct
//!    `rustc --emit=obj` (~25-30 ms) or full `whizzler build`, and loads the emitted
//!    `.patch.jit` bundle directly into `MAP_JIT` memory (~0.1 ms).

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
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
        "usage: whizzler watch [--bin NAME] [--release] [--crate-dir DIR] [--prewarm-dir DIR] [-- <app args>]\n\n\
         Builds the binary, runs it with WHIZZLER_HOTPATCH_SOCK, and live-patches\n\
         changed `whizzler_hotpatch::hotpatch_fn!` functions into the running process on save.\n\
         Pass --prewarm-dir (auto-detected for Tauri `src-tauri` crates) to speculatively keep\n\
         `whizzlerd` warm in RAM while editing frontend files."
    );
    2
}

fn snapshot_files_with_exts(root: &Path, exts: &[&str]) -> BTreeMap<PathBuf, (SystemTime, u64)> {
    let mut out = BTreeMap::new();
    if !root.is_dir() {
        return out;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_dir() {
                if path.file_name().is_some_and(|n| {
                    n == "target" || n == ".git" || n == "node_modules" || n == "dist"
                }) {
                    continue;
                }
                stack.push(path);
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| exts.contains(&e))
            {
                if let Ok(mtime) = meta.modified() {
                    out.insert(path, (mtime, meta.len()));
                }
            }
        }
    }
    out
}

fn snapshot_rs_files(root: &Path) -> BTreeMap<PathBuf, (SystemTime, u64)> {
    snapshot_files_with_exts(root, &["rs"])
}

const FRONTEND_EXTS: &[&str] = &["ts", "tsx", "js", "jsx", "css"];

fn detect_prewarm_dir(crate_dir: &Path, explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.is_dir().then_some(p);
    }
    // Tauri layout: `apps/desktop/src-tauri` -> sibling `apps/desktop/src`.
    let canon = std::fs::canonicalize(crate_dir).unwrap_or_else(|_| crate_dir.to_path_buf());
    if canon.file_name().is_some_and(|n| n == "src-tauri") {
        let sibling = canon.parent()?.join("src");
        if sibling.is_dir() {
            return Some(sibling);
        }
    }
    None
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
fn prepare_replay_args(rec: &RecordedRustc, obj_out: &Path) -> Vec<String> {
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
    args
}

#[cfg(unix)]
fn replay_rustc_patch(rec: &RecordedRustc, patch_dir: &Path) -> Result<(), i32> {
    let obj_out = patch_dir.join("obj");
    let _ = std::fs::create_dir_all(&obj_out);
    let args = prepare_replay_args(rec, &obj_out);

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
fn find_whizzlerd(exe: &Path) -> Option<PathBuf> {
    if std::env::var_os("WHIZZLER_NO_DAEMON").is_some_and(|v| !v.is_empty() && v != "0") {
        return None;
    }
    if let Some(p) = std::env::var_os("WHIZZLERD_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(dir) = exe.parent() {
        let sibling = dir.join("whizzlerd");
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let installed = PathBuf::from(home).join(".whizzler").join("bin").join("whizzlerd");
        if installed.is_file() {
            return Some(installed);
        }
    }
    None
}

#[cfg(unix)]
struct DaemonClient {
    child: Child,
    sock_path: PathBuf,
    reader: BufReader<std::os::unix::net::UnixStream>,
}

#[cfg(unix)]
impl DaemonClient {
    fn start(whizzlerd: &Path, sock_path: PathBuf, parent_pid: u32) -> Result<Self, String> {
        let _ = std::fs::remove_file(&sock_path);
        let mut child = Command::new(whizzlerd)
            .arg("--sock")
            .arg(&sock_path)
            .arg("--parent-pid")
            .arg(parent_pid.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("spawn {}: {e}", whizzlerd.display()))?;

        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            return Err("whizzlerd missing stdout pipe".to_string());
        };
        let mut ready_reader = BufReader::new(stdout);
        let mut ready = String::new();
        ready_reader
            .read_line(&mut ready)
            .map_err(|e| format!("read whizzlerd READY: {e}"))?;
        if ready.trim() != "READY" {
            let _ = child.kill();
            return Err(format!("whizzlerd did not report READY (got {:?})", ready.trim()));
        }

        let stream = std::os::unix::net::UnixStream::connect(&sock_path)
            .map_err(|e| format!("connect {}: {e}", sock_path.display()))?;
        Ok(Self {
            child,
            sock_path,
            reader: BufReader::new(stream),
        })
    }

    /// Returns `Ok(Ok(compile_ms))` on success, `Ok(Err(code))` on Rust compile error,
    /// or `Err(transport_err)` if the daemon itself failed/disconnected (triggering fallback).
    fn compile(
        &mut self,
        rec: &RecordedRustc,
        patch_dir: Option<&Path>,
        obj_out: &Path,
    ) -> Result<Result<f64, i32>, String> {
        self.send_request(rec, patch_dir, obj_out, false)
    }

    fn prewarm(&mut self, rec: &RecordedRustc, obj_out: &Path) -> Result<Result<f64, i32>, String> {
        self.send_request(rec, None, obj_out, true)
    }

    fn send_request(
        &mut self,
        rec: &RecordedRustc,
        patch_dir: Option<&Path>,
        obj_out: &Path,
        prewarm: bool,
    ) -> Result<Result<f64, i32>, String> {
        let _ = std::fs::create_dir_all(obj_out);
        let args = prepare_replay_args(rec, obj_out);
        let req = serde_json::json!({
            "cwd": rec.cwd,
            "args": args,
            "env": rec.env,
            "patch_dir": patch_dir.map(|p| p.to_string_lossy().into_owned()),
            "strip_incremental": true,
            "prewarm": prewarm,
        });
        let mut line = serde_json::to_string(&req).map_err(|e| e.to_string())?;
        line.push('\n');
        self.reader
            .get_mut()
            .write_all(line.as_bytes())
            .map_err(|e| format!("write to whizzlerd: {e}"))?;
        self.reader
            .get_mut()
            .flush()
            .map_err(|e| format!("flush whizzlerd: {e}"))?;

        let mut resp = String::new();
        let n = self
            .reader
            .read_line(&mut resp)
            .map_err(|e| format!("read from whizzlerd: {e}"))?;
        if n == 0 {
            return Err("whizzlerd closed connection".to_string());
        }
        let v: serde_json::Value =
            serde_json::from_str(resp.trim()).map_err(|e| format!("bad whizzlerd json: {e}"))?;
        let ok = v.get("ok").and_then(|x| x.as_bool()).unwrap_or(false);
        let code = v.get("exit_code").and_then(|x| x.as_i64()).unwrap_or(1) as i32;
        let compile_ms = v.get("compile_ms").and_then(|x| x.as_f64()).unwrap_or(0.0);
        if ok {
            Ok(Ok(compile_ms))
        } else {
            Ok(Err(code))
        }
    }
}

#[cfg(unix)]
impl Drop for DaemonClient {
    fn drop(&mut self) {
        let _ = self.reader.get_mut().write_all(b"SHUTDOWN\n");
        let _ = self.reader.get_mut().flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.sock_path);
    }
}

#[cfg(target_os = "macos")]
struct DirWatcher {
    kq: libc::c_int,
    fds: Vec<libc::c_int>,
}

#[cfg(target_os = "macos")]
impl DirWatcher {
    fn new(root: &Path, cargo_toml: &Path, prewarm_dir: Option<&Path>) -> Option<Self> {
        let kq = unsafe { libc::kqueue() };
        if kq < 0 {
            return None;
        }
        let mut w = Self { kq, fds: Vec::new() };
        w.sync(root, cargo_toml, prewarm_dir);
        Some(w)
    }

    fn clear_fds(&mut self) {
        for fd in self.fds.drain(..) {
            unsafe { libc::close(fd) };
        }
    }

    fn watch_path(&mut self, path: &Path) {
        let Ok(c_path) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) else {
            return;
        };
        let fd = unsafe { libc::open(c_path.as_ptr(), libc::O_EVTONLY) };
        if fd < 0 {
            return;
        }
        let ev = libc::kevent {
            ident: fd as usize,
            filter: libc::EVFILT_VNODE,
            flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_CLEAR,
            fflags: libc::NOTE_WRITE
                | libc::NOTE_EXTEND
                | libc::NOTE_ATTRIB
                | libc::NOTE_RENAME
                | libc::NOTE_DELETE
                | libc::NOTE_REVOKE,
            data: 0,
            udata: std::ptr::null_mut(),
        };
        let rc = unsafe {
            libc::kevent(
                self.kq,
                &ev,
                1,
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
            )
        };
        if rc == 0 {
            self.fds.push(fd);
        } else {
            unsafe { libc::close(fd) };
        }
    }

    fn sync(&mut self, root: &Path, cargo_toml: &Path, prewarm_dir: Option<&Path>) {
        self.clear_fds();
        if cargo_toml.is_file() {
            self.watch_path(cargo_toml);
        }
        self.watch_tree(root, &["rs"], 512);
        if let Some(fe) = prewarm_dir {
            // Watch frontend directories (and up to 256 files) to wake on UI saves
            // for speculative whizzlerd pre-warming without exhausting fd limits.
            self.watch_tree(fe, FRONTEND_EXTS, 256);
        }
    }

    fn watch_tree(&mut self, root: &Path, exts: &[&str], max_fds: usize) {
        let start = self.fds.len();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            if self.fds.len() - start >= max_fds || !dir.is_dir() {
                continue;
            }
            self.watch_path(&dir);
            let Ok(entries) = std::fs::read_dir(&dir) else { continue };
            for entry in entries.flatten() {
                if self.fds.len() - start >= max_fds {
                    break;
                }
                let path = entry.path();
                let Ok(meta) = entry.metadata() else { continue };
                if meta.is_dir() {
                    if path.file_name().is_some_and(|n| {
                        n == "target" || n == ".git" || n == "node_modules" || n == "dist"
                    }) {
                        continue;
                    }
                    stack.push(path);
                } else if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| exts.contains(&e))
                {
                    self.watch_path(&path);
                }
            }
        }
    }

    fn wait(&self, timeout: Duration) -> bool {
        let mut out: [libc::kevent; 16] = unsafe { std::mem::zeroed() };
        let ts = libc::timespec {
            tv_sec: timeout.as_secs() as libc::time_t,
            tv_nsec: timeout.subsec_nanos() as libc::c_long,
        };
        let n = unsafe {
            libc::kevent(
                self.kq,
                std::ptr::null(),
                0,
                out.as_mut_ptr(),
                out.len() as libc::c_int,
                &ts,
            )
        };
        n > 0
    }
}

#[cfg(target_os = "macos")]
impl Drop for DirWatcher {
    fn drop(&mut self) {
        self.clear_fds();
        unsafe { libc::close(self.kq) };
    }
}

#[cfg(unix)]
fn file_stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len()))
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
    let mut prewarm_arg: Option<PathBuf> = None;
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
            "--prewarm-dir" => {
                i += 1;
                let Some(v) = args.get(i) else { return usage(); };
                prewarm_arg = Some(PathBuf::from(v));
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
    let mut recorded: Option<RecordedRustc> = std::fs::read(&record_path)
        .ok()
        .and_then(|b| RecordedRustc::from_json(&b));
    let _ = std::fs::remove_file(&record_path);

    let mut daemon: Option<DaemonClient> = if recorded.is_some() {
        if let Some(whizzlerd) = find_whizzlerd(&exe) {
            let daemon_sock = std::env::temp_dir().join(format!("whizzlerd-{pid}.sock"));
            match DaemonClient::start(&whizzlerd, daemon_sock, pid) {
                Ok(mut d) => {
                    // Warm up librustc_driver, .rmeta cache, and seed the in-RAM per-function
                    // body_cache before the user's first edit so unchanged functions skip
                    // optimization and codegen immediately.
                    if let Some(ref rec) = recorded {
                        let warm_dir = std::env::temp_dir().join(format!("whizzler-warm-{pid}"));
                        let warm_obj = warm_dir.join("obj");
                        let _ = d.compile(rec, Some(&warm_dir), &warm_obj);
                        let _ = std::fs::remove_dir_all(&warm_dir);
                    }
                    eprintln!("whizzler watch: resident whizzlerd daemon active (warm in-process rustc + RAM body_cache)");
                    Some(d)
                }
                Err(e) => {
                    eprintln!("whizzler watch: whizzlerd unavailable ({e}), falling back to direct rustc");
                    None
                }
            }
        } else {
            None
        }
    } else {
        None
    };
    if daemon.is_none() && recorded.is_some() {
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
    let cargo_toml = crate_dir.join("Cargo.toml");
    let prewarm_dir = detect_prewarm_dir(&crate_dir, prewarm_arg);
    if let Some(ref fe) = prewarm_dir
        && daemon.is_some()
    {
        eprintln!("whizzler watch: speculative frontend pre-warming active on {}", fe.display());
    }
    let prewarm_debounce = Duration::from_millis(
        std::env::var("WHIZZLER_PREWARM_DEBOUNCE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(10_000),
    );
    let mut last_daemon_touch = Instant::now();
    let mut prev = snapshot_rs_files(&src_dir);
    let mut prev_fe = prewarm_dir
        .as_deref()
        .map(|d| snapshot_files_with_exts(d, FRONTEND_EXTS))
        .unwrap_or_default();
    let mut prev_toml = file_stamp(&cargo_toml);
    let mut patch_gen = 0usize;

    #[cfg(target_os = "macos")]
    let mut watcher = DirWatcher::new(&src_dir, &cargo_toml, prewarm_dir.as_deref());

    loop {
        if let Ok(Some(status)) = child.try_wait() {
            let _ = std::fs::remove_file(&sock_path);
            return status.code().unwrap_or(0);
        }

        #[cfg(target_os = "macos")]
        {
            if let Some(ref w) = watcher {
                let _ = w.wait(Duration::from_millis(200));
            } else {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            std::thread::sleep(Duration::from_millis(20));
        }

        // Fail closed if Cargo.toml changed: re-run full whizzler build & re-record rustc args.
        let now_toml = file_stamp(&cargo_toml);
        if now_toml != prev_toml {
            prev_toml = now_toml;
            eprintln!("whizzler watch: Cargo.toml changed, running full rebuild...");
            if build_once(None, true).is_ok() {
                recorded = std::fs::read(&record_path)
                    .ok()
                    .and_then(|b| RecordedRustc::from_json(&b));
                let _ = std::fs::remove_file(&record_path);
            }
            #[cfg(target_os = "macos")]
            if let Some(ref mut w) = watcher {
                w.sync(&src_dir, &cargo_toml, prewarm_dir.as_deref());
            }
            prev = snapshot_rs_files(&src_dir);
            continue;
        }

        let now = snapshot_rs_files(&src_dir);
        if now == prev {
            // No Rust edits: check if a frontend file changed to speculatively pre-warm whizzlerd.
            if let Some(ref fe) = prewarm_dir {
                let now_fe = snapshot_files_with_exts(fe, FRONTEND_EXTS);
                if now_fe != prev_fe {
                    prev_fe = now_fe;
                    if last_daemon_touch.elapsed() >= prewarm_debounce
                        && let (Some(d), Some(rec)) = (daemon.as_mut(), recorded.as_ref())
                    {
                        let warm_dir = std::env::temp_dir().join(format!("whizzler-prewarm-{pid}"));
                        match d.prewarm(rec, &warm_dir) {
                            Ok(Ok(ms)) => {
                                eprintln!("whizzler watch: pre-warmed whizzlerd on frontend edit ({ms:.1} ms)");
                                last_daemon_touch = Instant::now();
                            }
                            Ok(Err(_)) => {
                                last_daemon_touch = Instant::now();
                            }
                            Err(_) => {
                                daemon = None;
                            }
                        }
                        let _ = std::fs::remove_dir_all(&warm_dir);
                    }
                }
            }
            continue;
        }
        prev = now;
        last_daemon_touch = Instant::now();
        #[cfg(target_os = "macos")]
        if let Some(ref mut w) = watcher {
            w.sync(&src_dir, &cargo_toml, prewarm_dir.as_deref());
        }

        patch_gen += 1;
        let t0 = Instant::now();
        let patch_dir = std::env::temp_dir().join(format!("whizzler-patch-{pid}-{patch_gen}"));
        let _ = std::fs::remove_dir_all(&patch_dir);

        let mut used_daemon = false;
        let compile_res = if let (Some(d), Some(rec)) = (daemon.as_mut(), recorded.as_ref()) {
            let obj_out = patch_dir.join("obj");
            match d.compile(rec, Some(&patch_dir), &obj_out) {
                Ok(Ok(_daemon_ms)) => {
                    used_daemon = true;
                    Ok(())
                }
                Ok(Err(code)) => {
                    used_daemon = true;
                    Err(code)
                }
                Err(e) => {
                    eprintln!("whizzler watch: whizzlerd disconnected ({e}), falling back to direct rustc");
                    daemon = None;
                    replay_rustc_patch(rec, &patch_dir)
                }
            }
        } else if let Some(ref rec) = recorded {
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
            eprintln!("whizzler watch: no hot-patchable functions changed ({:.1} ms)", t0.elapsed().as_secs_f64() * 1e3);
            let _ = std::fs::remove_dir_all(&patch_dir);
            continue;
        }

        let compiler_label = if used_daemon { "whizzlerd" } else { "rustc" };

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
                    "whizzler watch: hot-patched via MAP_JIT (OK {total_patched}) in {:.1} ms ({compiler_label} {:.1} ms, jit {:.1} ms)",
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
                    "whizzler watch: hot-patched ({reply}) in {:.1} ms ({compiler_label} {:.1} ms, link {:.1} ms)",
                    t0.elapsed().as_secs_f64() * 1e3,
                    compile_ms,
                    link_ms
                );
            }
            Err(e) => eprintln!("whizzler watch: failed to deliver patch: {e}"),
        }
    }
}
