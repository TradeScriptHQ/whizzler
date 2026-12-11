//! `whizzler` command-line driver.
//!
//! Cargo front-end (see `front.rs`, `wrapper.rs`, `store.rs`):
//!
//! ```text
//! whizzler build | run | test | check | ... [cargo args] [--llvm] [--unwind] [--no-store] [--host-macros]
//!             [--power auto|eco|max]
//! whizzler <any other cargo command>    # passed to cargo unchanged
//! whizzler store status | gc | verify | path | config  # the shared build store
//! whizzler du [DIR]                     # real disk use of a target dir
//! whizzler setup [--backend PATH]       # install plugin + binary in ~/.whizzler
//! whizzler doctor                       # check that installation
//! whizzler self-update [--version V | --nightly] [--check]  # install a GitHub release
//! whizzler --whizzler-version              # whizzler's version, commit and channel
//! whizzler timings [--html PATH] [-- ARGS]       # where a build's time goes
//! ```

#[cfg(unix)]
mod build_script_cache;
mod clean;
mod daemon;
mod doctor;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod fast_edit;
#[cfg(target_os = "macos")]
mod framework;
mod front;
mod install;
#[cfg(unix)]
mod native_cache;
#[cfg(unix)]
mod native_objects;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod patch_link;
mod power;
mod private_tmp;
mod remote;
mod replay;
mod scheduler;
mod self_update;
mod sha256;
mod store;
mod timings;
mod watch;
mod wrapper;

use std::process::{Command, ExitCode};


/// Collapse parent components without resolving symbolic links.
fn usage() -> ExitCode {
    eprintln!(
        "whizzler: cargo, with an LLVM-free backend and a shared build store\n\n\
         usage:\n  whizzler build | run | test | check | install | doc | clippy ... [cargo args]\n\
         \x20     --llvm       compile with LLVM instead of the whizzler backend\n\
         \x20     --unwind     compile the units without panic=abort with whizzler too (the default\n\
         \x20                  unless the profile says panic = \"abort\")\n\
         \x20     --no-store   do not read or write the shared store\n\
         \x20     --host-macros  compile proc-macros and host libraries with whizzler too (Apple Arm64\n\
         \x20                  and Linux glibc hosts; also WHIZZLER_HOST_MACROS=1; one that rustc cannot\n\
         \x20                  load goes back to LLVM)\n\
         \x20     --power auto|eco|max  how much of the machine to use (also WHIZZLER_POWER): auto leaves\n\
         \x20                  4 cores free, and is eco on battery: half the P-cores, low clocks\n\
         \x20 whizzler <any other cargo command>   (passed to cargo unchanged)\n\
         \x20 whizzler store status | gc [--older-than DAYS] [--max-size N[K|M|G]] [--all] | verify [--dry-run] | serve [--addr HOST:PORT] | path\n\
         \x20 whizzler store config [set [--project [DIR]] PATH | unset [--project [DIR]]]\n\
         \x20 whizzler du [DIR]                     real disk use of a target dir\n\
         \x20 whizzler setup [--backend PATH]       install the plugin and whizzler under ~/.whizzler\n\
         \x20 whizzler doctor                       check the installation (exits with 1 if it is broken)\n\
         \x20 whizzler self-update [--version vX.Y.Z | --nightly] [--check] [--force]\n\
         \x20                                    install the latest (or that) release from GitHub in ~/.whizzler\n\
         \x20 whizzler --whizzler-version              whizzler's version, commit and release channel\n\
         \x20 whizzler timings [--release] [--html PATH] [--json] [--top N] [-- cargo build args]\n\
         \x20                                    build with per-crate timings: store hits, phases, critical path\n\n\
         environment: WHIZZLER_STORE (overrides $WHIZZLER_HOME/config.toml; default ~/.whizzler/store), WHIZZLER_HOME, WHIZZLER_BACKEND, WHIZZLER_THREADS,\n\
         \x20 WHIZZLER_JOBS (cargo's -j), WHIZZLER_CODEGEN_THREADS (per rustc), WHIZZLER_SCHEDULER=0 (do not\n\
         \x20 share the CPU budget with the other builds of the machine),\n\
         \x20 WHIZZLER_BUILD_STD=1 (build and run: compile std with whizzler too, once per toolchain and flags)\n\
         \x20 WHIZZLER_NATIVE_CACHE=0 (do not cache C/C++ objects; 1: without ccache even if it is installed),\n\
         \x20 WHIZZLER_STORE_VERIFY=1 (quarantine store entries that fail verification, and say so),\n\
         \x20 WHIZZLER_ALLOW_UNTRUSTED_BACKEND=1 (load a plugin that other users could have replaced)"
    );
    ExitCode::from(2)
}

fn rustc_like(arg: &str) -> bool {
    let name = std::path::Path::new(arg).file_name().and_then(|n| n.to_str()).unwrap_or("");
    if cfg!(windows) {
        name.eq_ignore_ascii_case("rustc.exe") || name.eq_ignore_ascii_case("clippy-driver.exe")
    } else {
        matches!(name, "rustc" | "clippy-driver")
    }
}

#[test]
fn wrapper_recognizes_native_compiler_names() {
    assert!(rustc_like(&format!("bin/rustc{}", std::env::consts::EXE_SUFFIX)));
    assert_eq!(rustc_like("bin/Rustc.EXE"), cfg!(windows));
    assert_eq!(rustc_like("bin/CLIPPY-driver.Exe"), cfg!(windows));
    assert!(!rustc_like("bin/rustc.exe.bak"));
}

fn child_exit_code(code: i32) -> ExitCode {
    #[cfg(windows)]
    {
        use std::os::windows::process::ExitCodeExt;
        // ExitStatus::code exposes the DWORD as i32, including NTSTATUS
        // failures with the high bit set. Preserve all 32 bits for Cargo.
        ExitCode::from_raw(code as u32)
    }
    #[cfg(not(windows))]
    {
        ExitCode::from(code.clamp(0, 255) as u8)
    }
}


fn main() -> ExitCode {
    let mut args = std::env::args_os();
    let argv0 = args.next();
    #[cfg(unix)]
    if let Some(status) = argv0.as_deref().and_then(|name| native_cache::run(name, &mut args)) {
        return ExitCode::from(status);
    }
    let mut args = args.peekable();
    // Cargo starts rustdoc with options, and rustc wrappers with the compiler path.
    if let Some(rustdoc) = std::env::var_os("__WHIZZLER_RUSTDOC")
        && args.peek().is_some_and(|arg| arg.as_encoded_bytes().starts_with(b"-"))
    {
        return child_exit_code(wrapper::run_rustdoc(&rustdoc, args.collect()));
    }
    let valid_name = argv0.as_deref().is_none_or(|name| name.to_str().is_some());
    let Some(argv) = valid_name.then(|| args.map(|arg| arg.into_string().ok()).collect::<Option<Vec<String>>>()).flatten() else {
        // An argument that is not Unicode: nothing here can parse or key
        // it. Run what we stand in for (rustc as a wrapper, cargo otherwise).
        let mut args = std::env::args_os().skip(1);
        let compiler = if std::env::var_os("__WHIZZLER_WRAPPER").is_some() { args.next() } else { None };
        let status = Command::new(compiler.as_deref().unwrap_or(std::ffi::OsStr::new("cargo"))).args(args).status();
        return child_exit_code(status.ok().and_then(|s| s.code()).unwrap_or(1));
    };
    // Build-script execution cache wrapper (`build_script_*` binaries delegate here).
    #[cfg(unix)]
    if argv.first().map(String::as_str) == Some("--whizzler-build-script") {
        return child_exit_code(build_script_cache::run(&argv[1..]));
    }
    // Detached async replay recorder (`whizzler __record-replay <job-file>`).
    if argv.first().map(String::as_str) == Some("__record-replay")
        && let Some(job_path) = argv.get(1)
    {
        return child_exit_code(replay::run_worker(std::path::Path::new(job_path)));
    }
    // Detached background base-binary preparer (`whizzler --whizzler-prepare-base <src> <dst>`).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if argv.first().map(String::as_str) == Some("--whizzler-prepare-base")
        && let (Some(src), Some(dst)) = (argv.get(1), argv.get(2))
    {
        let _ = whizzler_object::patch::prepare_patchable_base(
            std::path::Path::new(src),
            std::path::Path::new(dst),
        );
        return ExitCode::SUCCESS;
    }
    // When rustc invokes us as `-Clinker=<whizzler>` for in-place Mach-O patching (M4).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if std::env::var_os("__WHIZZLER_LINKER").is_some()
        && !argv.first().is_some_and(|arg| rustc_like(arg))
    {
        return child_exit_code(patch_link::run(&argv));
    }
    // Cargo runs us as `whizzler <rustc> <args>` during a `whizzler build`.
    if std::env::var_os("__WHIZZLER_WRAPPER").is_some() && argv.first().is_some_and(|arg| rustc_like(arg)) {
        return child_exit_code(wrapper::run(&argv));
    }
    match argv.first().map(String::as_str) {
        None | Some("-h" | "--help") => return usage(),
        Some("help") if argv.len() == 1 => return usage(),
        Some("store") => return child_exit_code(front::run_store(&argv[1..])),
        Some("du") => return child_exit_code(front::run_disk_usage(&argv[1..])),
        Some("doctor") => return child_exit_code(doctor::run(&argv[1..])),
        Some("self-update") => return child_exit_code(self_update::run(&argv[1..])),
        Some("--whizzler-version") => {
            println!("{}", self_update::BuildInfo::current().describe());
            return ExitCode::SUCCESS;
        }
        Some("setup") => return child_exit_code(front::run_setup(&argv[1..])),
        Some("timings") => return child_exit_code(timings::run(&argv[1..])),
        Some("watch") => return child_exit_code(watch::run(&argv[1..])),
        Some("daemon") => return child_exit_code(daemon::run(&argv[1..])),
        Some(tc) if tc.len() > 1 && tc.starts_with('+') && argv.get(1).map(String::as_str) == Some("timings") => {
            let args: Vec<String> = std::iter::once(tc.to_string()).chain(argv[2..].iter().cloned()).collect();
            return child_exit_code(timings::run(&args));
        }
        Some(_) => child_exit_code(front::cargo(&argv)),
    }
}
