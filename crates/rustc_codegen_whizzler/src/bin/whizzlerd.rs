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
    prewarm: bool,
    direct_err: Option<String>,
}

impl rustc_driver::Callbacks for DaemonCallbacks {
    fn config(&mut self, config: &mut rustc_interface::interface::Config) {
        config.make_codegen_backend = Some(Box::new(|_opts| {
            Box::new(rustc_codegen_whizzler::WhizzlerCodegenBackend)
        }));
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
        rustc_driver::Compilation::Continue
    }
}

struct CompileRequest {
    cwd: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
    patch_dir: Option<String>,
    strip_incremental: bool,
    prewarm: bool,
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
        let strip_incremental = v
            .get("strip_incremental")
            .and_then(|x| x.as_bool())
            .unwrap_or(true);
        let prewarm = v
            .get("prewarm")
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        Ok(Self {
            cwd,
            args,
            env,
            patch_dir,
            strip_incremental,
            prewarm,
        })
    }
}

fn prepare_rustc_args(req: &CompileRequest) -> Vec<String> {
    let is_hotpatch = req.patch_dir.is_some();
    let mut out = Vec::with_capacity(req.args.len() + 6);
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
        // In hot-patch replay mode, skip incremental dep-graph disk serialization
        // (~2-3 ms per edit), DWARF debuginfo emission (~1-2 ms), and multi-CGU
        // partitioning since whizzler's own body_cache tracks dirty functions.
        if req.strip_incremental || is_hotpatch {
            let skip_c_val = |v: &str| {
                (req.strip_incremental && v.starts_with("incremental="))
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
    if is_hotpatch {
        out.push("-C".to_string());
        out.push("debuginfo=0".to_string());
        out.push("-C".to_string());
        out.push("codegen-units=1".to_string());
    }
    out
}

fn handle_compile(req: CompileRequest) -> (bool, i32, f64) {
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

    let patch_dir = req.patch_dir.clone();
    let prewarm = req.prewarm;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut callbacks = DaemonCallbacks {
            patch_dir,
            prewarm,
            direct_err: None,
        };
        let res = rustc_driver::catch_fatal_errors(|| {
            rustc_driver::compiler_entrypoint(&rustc_args, &mut callbacks);
        });
        (res, callbacks.direct_err)
    }));

    // Restore environment variables in reverse order.
    for (k, prev) in saved.into_iter().rev() {
        match prev {
            Some(v) => unsafe { std::env::set_var(&k, v) },
            None => unsafe { std::env::remove_var(&k) },
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    match result {
        Ok((Ok(()), None)) => (true, 0, elapsed_ms),
        Ok((_, Some(_))) | Ok((Err(_), _)) => (false, 1, elapsed_ms),
        Err(_) => (false, 101, elapsed_ms),
    }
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
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut sock_path: Option<PathBuf> = std::env::var_os("WHIZZLERD_SOCK").map(PathBuf::from);
    let mut parent_pid: Option<i32> = None;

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
            "-h" | "--help" => {
                eprintln!("usage: whizzlerd --sock PATH [--parent-pid PID]");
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

    let _ = std::fs::remove_file(&sock_path);
    let listener = match std::os::unix::net::UnixListener::bind(&sock_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("whizzlerd: failed to bind {}: {e}", sock_path.display());
            std::process::exit(1);
        }
    };

    if let Some(ppid) = parent_pid {
        spawn_parent_watchdog(ppid, sock_path.clone());
    }

    rustc_codegen_whizzler::enable_ram_body_cache();

    // Signal readiness to parent (`whizzler watch`) with zero polling delay.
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
                        let _ = reader.get_mut().write_all(b"{\"ok\":true}\n");
                        let _ = reader.get_mut().flush();
                        let _ = std::fs::remove_file(&sock_path);
                        std::process::exit(0);
                    }
                    let reply = match CompileRequest::from_json(trimmed) {
                        Ok(req) => {
                            let (ok, exit_code, compile_ms) = handle_compile(req);
                            format!(
                                "{{\"ok\":{ok},\"exit_code\":{exit_code},\"compile_ms\":{compile_ms:.2}}}\n"
                            )
                        }
                        Err(e) => {
                            let msg = serde_json::to_string(&e).unwrap_or_else(|_| "\"bad request\"".into());
                            format!("{{\"ok\":false,\"exit_code\":2,\"error\":{msg}}}\n")
                        }
                    };
                    if reader.get_mut().write_all(reply.as_bytes()).is_err()
                        || reader.get_mut().flush().is_err()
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
