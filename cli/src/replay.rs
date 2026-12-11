// Added by Ataraxy Labs, 2026. Licensed as the rest of this tree (LICENSE-*).
//! Whole-build replay for `whizzler build`.
//!
//! A build whose inputs match an earlier successful build puts that build's artifacts back into the target directory
//! without starting cargo. A second checkout of the same commit (a git worktree, an agent's copy, a fresh clone on the
//! same machine) then costs a read of git's index and a few hard links instead of hundreds of rustc processes, each of
//! which the per-unit store would answer one at a time. Whether the checkout is clean is answered by
//! [`crate::clean`] from the index and the files, with `git status` only when it cannot tell.
//!
//! ## The key
//!
//! Everything that can change what cargo produces, hashed in one pass before cargo would start:
//!
//! * the tree: the commit HEAD names (read from git's files), for a clean work tree only (an edit loop's dirty tree is neither replayed nor
//!   recorded), and where in the tree cargo runs (the tree's id names a checkout's content wherever it is);
//! * the command: cargo's arguments as whizzler passes them, the profile and targets;
//! * the compiler: `rustc -vV`, whizzler's own binary, and the compilation config the wrapper fingerprints
//!   ([`crate::front`]'s `config_id`: backend, unwinding, host code and the `WHIZZLER_*` codegen settings);
//! * the environment cargo, rustc and build scripts read (`CARGO_*`, `RUSTFLAGS`, C toolchain variables, `PATH`, ...);
//! * cargo's configuration files from the invocation directory up, and `$CARGO_HOME`'s;
//! * the machine: OS, architecture and `/etc/os-release`.
//!
//! ## What a record holds, and what is checked again
//!
//! The artifacts cargo wrote into the profile directory (binaries and uplifted libraries; not dep-info, which names
//! the checkout's paths), each kept in the store by content. Also what the key cannot see, compared on every replay:
//! the files rustc read that git does not hold (ignored or outside the tree, except the registry, git checkouts and
//! the toolchain, which the lockfile and the compiler already name), the absolute paths build scripts asked to be
//! watched (`rerun-if-changed`), and the environment variables build scripts or `env!` read. A record whose artifacts
//! still contain the checkout's own path is bound to that checkout.
//!
//! `WHIZZLER_REPLAY=0` turns replay off.

use crate::clean::Verdict;
use crate::sha256::Sha256;
use crate::store::Output;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime};

const FORMAT: &str = "whizzler-replay-v2";

/// Environment variables that can change what a build produces, besides the ones a build script or `env!` declared
/// (those are recorded and compared on replay).
fn shapes_build(name: &str) -> bool {
    const EXACT: &[&str] = &[
        "PATH", "RUSTFLAGS", "RUSTDOCFLAGS", "RUSTC", "RUSTDOC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTUP_TOOLCHAIN",
        "CC", "CXX", "AR", "LD", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "SOURCE_DATE_EPOCH", "SDKROOT", "LIBRARY_PATH",
        "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "MACOSX_DEPLOYMENT_TARGET", "OPENSSL_DIR", "OPENSSL_STATIC", "LD_RUN_PATH", "TOOLCHAINS",
    ];
    const PREFIX: &[&str] = &["CARGO_", "RUSTC_", "RUST_", "PKG_CONFIG", "CC_", "CXX_", "AR_", "CFLAGS_", "CXXFLAGS_", "TARGET_", "HOST_", "WHIZZLER_"];
    const NOT: &[&str] = &[
        "WHIZZLER_TIMINGS_LOG", "WHIZZLER_VERBOSE", "WHIZZLER_REPLAY", "WHIZZLER_REPLAY_TRACE", "WHIZZLER_REPLAY_SYNC", "WHIZZLER_DELTA", "WHIZZLER_DELTA_TRACE", "WHIZZLER_KEY_TRACE", "WHIZZLER_UPSTREAM_STORE",
        "WHIZZLER_FAST_EDIT", "WHIZZLER_FAST_EDIT_TRACE", "WHIZZLER_PRUNE", "WHIZZLER_DAEMON", "WHIZZLER_DAEMON_WORKERS", "WHIZZLER_BUILD_SCRIPT_CACHE",
        "CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR",
        "CARGO_TERM_COLOR", "CARGO_TERM_PROGRESS_WHEN", "CARGO_TERM_PROGRESS_WIDTH",
        "CARGO_TERM_VERBOSE", "CARGO_TERM_QUIET", "RUST_LOG", "RUST_BACKTRACE", "RUST_LIB_BACKTRACE",
    ];
    !NOT.contains(&name) && (EXACT.contains(&name) || PREFIX.iter().any(|p| name.starts_with(p)))
}

/// Arguments that change what cargo prints or where it writes in ways a replay does not reproduce.
fn replayable_args(cargo: &[String]) -> bool {
    !cargo.iter().any(|a| {
        let a = a.as_str();
        a.starts_with("--message-format") || a.starts_with("--unit-graph") || a.starts_with("--build-plan") || a.starts_with("--timings")
            || a.starts_with("--artifact-dir") || a.starts_with("--out-dir") || a.starts_with("--manifest-path")
            || a == "-Z" || a.starts_with("-Z") || a == "--help" || a == "-h"
            || a == "-v" || a == "-vv" || a == "--verbose"
    })
}

/// A planned replay of one `whizzler build`: its key, and where its artifacts go.
pub struct Replay {
    key: String,
    /// The same key with the checkout's root in it, for a record whose artifacts name the checkout.
    bound_key: String,
    store_root: PathBuf,
    git_root: PathBuf,
    /// Where relative paths in cargo's dep-info start.
    ws_root: PathBuf,
    target_dir: PathBuf,
    profile_dir: PathBuf,
    profile: String,
    quiet: bool,
    plan_ms: f64,
    /// How the tree was found clean, for `WHIZZLER_REPLAY_TRACE`.
    clean_note: String,
    head: Option<String>,
    /// The record of an earlier build with this key, and where it is, if there is one.
    found: Option<(PathBuf, Record)>,
}

fn trace(msg: &str) {
    if std::env::var_os("WHIZZLER_REPLAY_TRACE").is_some() {
        eprintln!("whizzler: replay: {msg}");
    }
}

fn run_git(dir: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let out = Command::new("git").arg("-C").arg(dir).args(args).stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
    out.status.success().then_some(out.stdout)
}

/// The git directory of the work tree holding `start`: its `.git`, or where a worktree's `.git` file points.
fn git_dir(start: &Path) -> Option<PathBuf> {
    let dot = start.ancestors().map(|d| d.join(".git")).find(|p| p.exists())?;
    if !dot.is_file() {
        return Some(dot);
    }
    let text = fs::read_to_string(&dot).ok()?;
    let p = PathBuf::from(text.trim().strip_prefix("gitdir:")?.trim());
    Some(if p.is_absolute() { p } else { dot.parent()?.join(p) })
}

/// Whether `git status` finds the work tree clean, but for what is under the target directory. `None` when git fails.
fn status_clean(git_root: &Path, target_rel: Option<&[u8]>) -> Option<bool> {
    let status = run_git(git_root, &["status", "--porcelain=v2", "-z", "--untracked-files=normal", "--no-renames"])?;
    Some(status.split(|&b| b == 0).filter(|e| !e.is_empty()).all(|entry| {
        let Some(path) = entry.strip_prefix(b"? ") else { return false };
        let path = path.strip_suffix(b"/").unwrap_or(path);
        target_rel.is_some_and(|t| path == t || (path.starts_with(t) && path.get(t.len()) == Some(&b'/')))
    }))
}

/// The path, with its parent's symbolic links resolved when it does not exist yet.
fn real_path(p: &Path) -> Option<PathBuf> {
    p.canonicalize().ok().or_else(|| Some(p.parent()?.canonicalize().ok()?.join(p.file_name()?)))
}

/// The commit HEAD names, read from git's own files (a worktree's `.git` file, a symbolic ref, packed refs) without
/// starting git.
fn head_commit(start: &Path) -> Option<String> {
    let gitdir = git_dir(start)?;
    let head = fs::read_to_string(gitdir.join("HEAD")).ok()?;
    let Some(name) = head.trim().strip_prefix("ref:").map(str::trim) else { return Some(head.trim().to_string()) };
    let common = match fs::read_to_string(gitdir.join("commondir")) {
        Ok(c) => {
            let p = PathBuf::from(c.trim());
            if p.is_absolute() { p } else { gitdir.join(p) }
        }
        Err(_) => gitdir.clone(),
    };
    for dir in [&gitdir, &common] {
        if let Ok(sha) = fs::read_to_string(dir.join(name)) {
            return Some(sha.trim().to_string());
        }
    }
    let packed = fs::read_to_string(common.join("packed-refs")).ok()?;
    packed.lines().find_map(|l| l.split_once(' ').filter(|(_, n)| *n == name).map(|(sha, _)| sha.to_string()))
}

fn file_sha(path: &Path) -> io::Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.hex())
}

/// The directory cargo writes this profile's artifacts to, when whizzler can know it without asking cargo: no config file
/// may name a target directory.
fn profile_dir(target_dir: &Path, profile: &str, targets: &[String]) -> Option<PathBuf> {
    let dir = match profile {
        "dev" | "test" => "debug",
        "bench" => "release",
        other => other,
    };
    match targets {
        [] => Some(target_dir.join(dir)),
        [one] => Some(target_dir.join(one).join(dir)),
        _ => None,
    }
}

impl Replay {
    /// The replay of this build, or `None` when it cannot have one (not a `build`, an output format a replay does not
    /// print, no git work tree, a target directory only cargo knows, ...).
    pub fn plan(parsed: &crate::front::CargoArgs, cwd: &Path, store_root: &Path, config: &str, rustc_version: &str) -> Option<Replay> {
        let began = Instant::now();
        if std::env::var("WHIZZLER_REPLAY").is_ok_and(|v| v == "0") || parsed.no_store || parsed.timings_log.is_some() {
            return None;
        }
        if !matches!(parsed.subcommand.as_deref(), Some("build" | "b")) || !replayable_args(&parsed.cargo) {
            return None;
        }
        let ws_root = crate::front::workspace_root(cwd)?;
        let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
        let named_target = parsed.cargo.iter().any(|a| a.starts_with("--target-dir"));
        if named_target || crate::front::config_names_target_dir(cwd) {
            return None;
        }
        let target_dir = match var("CARGO_TARGET_DIR").or_else(|| var("CARGO_BUILD_TARGET_DIR")) {
            Some(dir) => cwd.join(dir),
            None => ws_root.join("target"),
        };
        let profile_dir = profile_dir(&target_dir, &parsed.profile, &parsed.targets)?;
        // A target directory that has built this commit goes to cargo, whatever it holds: an edit loop, a changed
        // variable or a changed ignored file is cargo's to see, and cargo tracks them all. Replay is for a target that
        // has not built this commit (a new checkout, `rm -rf target`, HEAD moved). No git process runs.
        let head = head_commit(cwd);
        let head_file = profile_dir.join(".whizzler-replay-head");
        if head.is_some() && fs::read_to_string(&head_file).ok().as_deref() == head.as_deref() {
            return None;
        }
        // The commit names the tree (a second checkout of the same commit replays; two commits with one tree do not).
        let commit = head.clone()?;
        let git_root = cwd.ancestors().find(|d| d.join(".git").exists())?.canonicalize().ok()?;
        let cwd_real = cwd.canonicalize().ok()?;
        let mut h = Sha256::new();
        h.field(FORMAT);
        h.field(&commit);
        h.field(cwd_real.strip_prefix(&git_root).ok()?.to_string_lossy().as_bytes());
        // The lockfile names every dependency's version. Without one cargo resolves them again, perhaps to others; one
        // git ignores is not in the commit, so its bytes are.
        h.field("Cargo.lock");
        h.update(&fs::read(ws_root.join("Cargo.lock")).ok()?);
        let mut args = parsed.cargo.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            h.field(arg);
            // `--config <file>`: what the file says, not only its name
            let value = if arg == "--config" { args.clone().next() } else { arg.strip_prefix("--config=") };
            if let Some(v) = value
                && let Ok(text) = fs::read(cwd.join(v))
            {
                h.field("config file");
                h.update(&text);
            }
        }
        h.field(&parsed.profile);
        for t in &parsed.targets {
            h.field(t);
        }
        h.field(rustc_version);
        h.field(config);
        let exe = std::env::current_exe().ok()?;
        let md = fs::metadata(&exe).ok()?;
        h.field(&format!("{} {} {:?}", exe.display(), md.len(), md.modified().ok()));
        let env: BTreeMap<OsString, OsString> = std::env::vars_os().filter(|(k, _)| k.to_str().is_some_and(shapes_build)).collect();
        for (k, v) in &env {
            h.field(k.to_string_lossy().as_bytes());
            h.field(v.to_string_lossy().as_bytes());
        }
        let cargo_home = var("CARGO_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")));
        // Cargo's configuration from the invocation directory up and in $CARGO_HOME, by content (a file git ignores is
        // not in the commit): inside the tree named by where in the tree, outside it by its path.
        let configs = cwd_real.ancestors().map(|d| d.join(".cargo")).chain(cargo_home.iter().cloned());
        for dir in configs {
            for name in ["config.toml", "config"] {
                let path = dir.join(name);
                if let Ok(text) = fs::read(&path) {
                    let shown = path.strip_prefix(&git_root).map_or_else(|_| path.to_string_lossy().into_owned(), |r| format!("ws:{}", r.display()));
                    h.field(shown.as_bytes());
                    h.update(&text);
                }
            }
        }
        h.field(std::env::consts::OS);
        h.field(std::env::consts::ARCH);
        if let Ok(os) = fs::read("/etc/os-release") {
            h.update(&os);
        }
        let key = h.hex();
        let mut b = Sha256::new();
        b.field(&key);
        b.field(git_root.to_string_lossy().as_bytes());
        let mut replay = Replay {
            key,
            bound_key: b.hex(),
            store_root: store_root.to_path_buf(),
            git_root,
            ws_root,
            target_dir,
            profile_dir,
            profile: parsed.profile.clone(),
            quiet: parsed.quiet,
            plan_ms: 0.0,
            clean_note: String::new(),
            head,
            found: None,
        };
        replay.found = [&replay.key, &replay.bound_key]
            .into_iter()
            .map(|k| replay.record_path(k))
            .find_map(|p| fs::read_to_string(&p).ok().and_then(|t| Record::parse(&t)).map(|r| (p, r)));
        // Only a clean tree is replayed (and recorded): the commit then names every file the checkout holds, wherever
        // it is. A record names the commit's tree, which lets the index answer without starting git.
        let checked = Instant::now();
        let target_rel = real_path(&replay.target_dir).and_then(|t| t.strip_prefix(&replay.git_root).ok().map(|r| r.as_os_str().as_bytes().to_vec()));
        let (verdict, hashed) = match (replay.found.as_ref().and_then(|(_, r)| r.tree.as_deref()), git_dir(cwd)) {
            (Some(tree), Some(gd)) => crate::clean::check(&replay.git_root, &gd, tree, target_rel.as_slice()),
            _ => (Verdict::Unknown, 0),
        };
        let clean = match verdict {
            Verdict::Clean => true,
            Verdict::Never => false,
            Verdict::Unknown => status_clean(&replay.git_root, target_rel.as_deref())?,
        };
        if !clean {
            // the builds that follow at this commit (an edit loop) go to cargo without this check
            let _ = fs::create_dir_all(&replay.profile_dir).and_then(|_| fs::write(&head_file, &commit));
            return None;
        }
        replay.clean_note = match verdict {
            Verdict::Clean => format!("clean by the index in {:.1} ms, {hashed} file(s) hashed", checked.elapsed().as_secs_f64() * 1e3),
            _ => format!("clean by git status in {:.1} ms", checked.elapsed().as_secs_f64() * 1e3),
        };
        replay.plan_ms = began.elapsed().as_secs_f64() * 1e3;
        Some(replay)
    }

    fn record_path(&self, key: &str) -> PathBuf {
        self.store_root.join("replay").join(&key[..2]).join(key)
    }

    /// An artifact kept by its content in the store's unified `v1/blobs/` pool,
    /// avoiding duplicate blob storage between unit builds and whole-build replay.
    fn blob_path(&self, sha: &str) -> PathBuf {
        self.store_root.join("v1").join("blobs").join(&sha[..2]).join(sha)
    }

    /// Put the artifacts of an earlier build with this key back, and say so as cargo would. `None` when there is no
    /// such build, or something the key cannot see has changed since: then cargo builds.
    pub fn try_replay(&self) -> Option<i32> {
        let t = Instant::now();
        let (record_path, rec) = self.found.as_ref()?;
        for (name, value) in &rec.env {
            if std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()) != *value {
                trace(&format!("not replayed: {name} differs from the recorded build"));
                return None;
            }
        }
        for (path, recorded) in &rec.inputs {
            let real = match path.strip_prefix("ws:") {
                Some(rel) => self.git_root.join(rel),
                None => PathBuf::from(path),
            };
            if input_value(&real, &self.target_dir).as_ref() != Some(recorded) {
                trace(&format!("not replayed: {} differs from the recorded build", real.display()));
                return None;
            }
        }
        // A blob that is not the size it was kept at is not the build's: build instead (`WHIZZLER_STORE_VERIFY=1` also
        // checks the content, as for the rest of the store).
        for a in &rec.artifacts {
            let blob = self.blob_path(&a.sha);
            if fs::metadata(&blob).map(|m| m.len()).ok() != Some(a.size)
                || (crate::store::verify_on_read() && file_sha(&blob).ok().as_deref() != Some(a.sha.as_str()))
            {
                trace(&format!("not replayed: {} is damaged", blob.display()));
                return None;
            }
        }
        let checked = t.elapsed();
        fs::create_dir_all(&self.profile_dir).ok()?;
        for a in &rec.artifacts {
            let blob = self.blob_path(&a.sha);
            let dest = self.profile_dir.join(&a.rel);
            let tmp = self.profile_dir.join(format!(".whizzler-replay-{}-{}-{}", std::process::id(), nonce(), a.rel));
            // Copy-on-write clone (APFS clonefile / Linux FICLONE), falling back
            // to a plain copy. Never hard-link into the store: post-build tools
            // (`chmod +w`, `codesign`, `strip`, `patchelf`) mutate the artifact
            // in place, which through a hard link corrupts the shared store blob
            // for every other checkout on the machine.
            use std::os::unix::fs::PermissionsExt;
            crate::store::clone_or_copy(&blob, &tmp).ok()?;
            if fs::set_permissions(&tmp, fs::Permissions::from_mode(if a.exec { 0o755 } else { 0o644 })).is_err() {
                let _ = fs::remove_file(&tmp);
                return None;
            }
            if fs::rename(&tmp, &dest).is_err() {
                let _ = fs::remove_file(&tmp);
                return None;
            }
        }
        // later builds at this commit go to cargo; the record was used now (`whizzler store gc` ages records by use)
        if let Some(h) = &self.head {
            let _ = fs::write(self.profile_dir.join(".whizzler-replay-head"), h);
        }
        let _ = fs::File::options().write(true).open(record_path).and_then(|f| f.set_modified(SystemTime::now()));
        if std::env::var_os("WHIZZLER_REPLAY_TRACE").is_some() {
            eprintln!(
                "whizzler: replay: plan {:.1} ms ({}), checks {:.1} ms, artifacts {:.1} ms",
                self.plan_ms,
                self.clean_note,
                checked.as_secs_f64() * 1e3,
                (t.elapsed() - checked).as_secs_f64() * 1e3
            );
        }
        if !self.quiet {
            eprintln!(
                "    Finished `{}` profile target(s) in {:.2}s (whizzler: replayed a build of this tree, {} artifact(s))",
                if self.profile == "dev" { "dev" } else { &self.profile },
                t.elapsed().as_secs_f64(),
                rec.artifacts.len()
            );
        }
        Some(0)
    }

    /// After a successful build: the builds that follow at this commit go to cargo, and the build is kept for replay
    /// with the artifacts cargo names. `list` runs the same command with `--message-format=json` (everything fresh
    /// now) and returns what cargo printed. A build that replaced a record whose inputs differed records again: the
    /// latest build of a key wins.
    pub fn after_build(&self, list: impl FnOnce() -> Option<String>) {
        if let Some(h) = &self.head {
            let _ = fs::write(self.profile_dir.join(".whizzler-replay-head"), h);
        }
        let t = Instant::now();
        let Some(json) = list() else { return trace("not recorded: cargo did not list the artifacts") };
        let names = artifact_names(&json, &self.profile_dir);
        if names.is_empty() {
            return trace("not recorded: cargo named no artifact in the profile directory");
        }
        match self.record_build_artifacts(&names, None) {
            Ok(()) => trace(&format!("recorded {} artifact(s) in {:.1} ms", names.len(), t.elapsed().as_secs_f64() * 1e3)),
            Err(e) => trace(&format!("not recorded: {e}")),
        }
    }

    /// Spawn a detached background worker (`whizzler __record-replay <job>`) so `whizzler build` returns immediately
    /// without waiting for cargo metadata re-listing, dep-info scanning, or artifact hashing.
    #[cfg(unix)]
    pub fn spawn_after_build(&self, cmd: &Command) -> bool {
        use std::os::unix::process::CommandExt;

        if let Some(h) = &self.head {
            let _ = fs::write(self.profile_dir.join(".whizzler-replay-head"), h);
        }
        let Ok(exe) = std::env::current_exe() else {
            trace("async record skipped: cannot locate current_exe");
            return false;
        };
        let tmp_dir = self.store_root.join("v1").join("tmp");
        if crate::store::create_private_dir_all(&tmp_dir).is_err() {
            return false;
        }
        let job = ReplayJob::from_replay(self, cmd);
        let job_path = tmp_dir.join(format!("replay-job-{}-{}.json", std::process::id(), nonce()));
        let Ok(mut f) = crate::store::create_private_file(&job_path) else {
            return false;
        };
        if f.write_all(job.to_json().as_bytes()).is_err() {
            let _ = fs::remove_file(&job_path);
            return false;
        }
        drop(f);

        let mut worker = Command::new(&exe);
        worker
            .arg("__record-replay")
            .arg(&job_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null());
        if std::env::var_os("WHIZZLER_REPLAY_TRACE").is_none() {
            worker.stderr(Stdio::null());
        }
        // SAFETY: `setsid()` is async-signal-safe; detaches the recorder into its own session.
        unsafe {
            worker.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        match worker.spawn() {
            Ok(_child) => {
                trace(&format!("spawned async recorder ({})", job_path.display()));
                true
            }
            Err(e) => {
                let _ = fs::remove_file(&job_path);
                trace(&format!("async record spawn failed: {e}"));
                false
            }
        }
    }

    fn is_still_clean(&self) -> bool {
        let Some(expected_head) = self.head.as_deref() else {
            return false;
        };
        if head_commit(&self.git_root).as_deref() != Some(expected_head) {
            return false;
        }
        let target_rel = real_path(&self.target_dir)
            .and_then(|t| t.strip_prefix(&self.git_root).ok().map(|r| r.as_os_str().as_bytes().to_vec()));
        status_clean(&self.git_root, target_rel.as_deref()) == Some(true)
    }

    fn record_build_artifacts(&self, names: &[String], async_guard: Option<&AsyncGuard>) -> Result<(), String> {
        let root = self.git_root.to_string_lossy().into_owned();
        if let Some(g) = async_guard {
            g.verify_artifacts(&self.profile_dir, names)?;
        }
        let (inputs, env) = self.unseen_inputs(names, async_guard.map(|g| g.build_finished_nanos))?;
        let mut artifacts = Vec::new();
        let mut bound = false;
        for name in names {
            let (out, has_root) = self.ingest(&self.profile_dir.join(name), name, root.as_bytes()).map_err(|e| format!("{name}: {e}"))?;
            bound |= has_root;
            artifacts.push(out);
        }
        // the commit's tree, which a later checkout's index is compared with
        let tree = self
            .head
            .as_deref()
            .and_then(|c| run_git(&self.git_root, &["rev-parse", "--verify", "--quiet", &format!("{c}^{{tree}}")]))
            .map(|o| String::from_utf8_lossy(&o).trim().to_string())
            .filter(|t| is_git_oid(t));
        if let Some(g) = async_guard {
            if !self.is_still_clean() {
                return Err("work tree or HEAD changed during async recording".to_string());
            }
            g.verify_artifacts(&self.profile_dir, names)?;
        }
        let rec = Record { tree, artifacts, inputs, env };
        let path = self.record_path(if bound { &self.bound_key } else { &self.key });
        let write = || -> io::Result<()> {
            crate::store::create_private_dir_all(path.parent().unwrap())?;
            let tmp = path.with_extension(format!("tmp-{}-{}", std::process::id(), nonce()));
            crate::store::create_private_file(&tmp)?.write_all(rec.to_text().as_bytes())?;
            fs::rename(&tmp, &path).inspect_err(|_| {
                let _ = fs::remove_file(&tmp);
            })
        };
        write().map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Keep one artifact as a read-only blob named by its content, in one pass over it: hash, copy, and look for the
    /// checkout's own path (an artifact that holds it is bound to the checkout). On macOS, tries an instant APFS
    /// `clonefile(CLONE_NOFOLLOW)` snapshot first (unless `WHIZZLER_STORE_NO_CLONE=1`) and refreshes its mtime so
    /// concurrent rebuilds cannot tear the bytes and `store gc` never sees a stale timestamp.
    fn ingest(&self, path: &Path, name: &str, root: &[u8]) -> io::Result<(Output, bool)> {
        use std::os::unix::fs::PermissionsExt;
        struct TempGuard(Option<PathBuf>);
        impl Drop for TempGuard {
            fn drop(&mut self) {
                if let Some(p) = &self.0 {
                    let _ = fs::remove_file(p);
                }
            }
        }

        let md = fs::metadata(path)?;
        let exec = md.permissions().mode() & 0o111 != 0;
        let dir = self.store_root.join("v1").join("tmp");
        crate::store::create_private_dir_all(&dir)?;
        let tmp = dir.join(format!(".replay-{}-{}", std::process::id(), nonce()));
        let mut guard = TempGuard(Some(tmp.clone()));

        let mut cloned = false;
        #[cfg(target_os = "macos")]
        {
            if std::env::var("WHIZZLER_STORE_NO_CLONE").ok().as_deref() != Some("1")
                && try_clonefile(path, &tmp)
            {
                // Refresh mtime so a cloned blob never enters v1/blobs/ older than gc's blob_grace.
                if let Ok(f) = fs::OpenOptions::new().write(true).open(&tmp) {
                    let _ = f.set_modified(SystemTime::now());
                }
                cloned = true;
            }
        }

        let scan_file = |src_path: &Path, mut dst_opt: Option<&mut fs::File>| -> io::Result<(String, bool, u64)> {
            let mut src = fs::File::open(src_path)?;
            let mut h = Sha256::new();
            let mut buf = vec![0u8; 1 << 20];
            let mut edge: Vec<u8> = Vec::new();
            let mut has_root = false;
            let mut total = 0u64;
            loop {
                let n = src.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                let chunk = &buf[..n];
                total += n as u64;
                h.update(chunk);
                if let Some(dst) = dst_opt.as_deref_mut() {
                    dst.write_all(chunk)?;
                }
                if !has_root && !root.is_empty() {
                    edge.extend_from_slice(&chunk[..chunk.len().min(root.len() - 1)]);
                    has_root = memchr::memmem::find(&edge, root).is_some() || memchr::memmem::find(chunk, root).is_some();
                    edge.clear();
                    edge.extend_from_slice(&chunk[chunk.len().saturating_sub(root.len() - 1)..]);
                }
            }
            Ok((h.hex(), has_root, total))
        };

        let (sha, has_root, size) = if cloned {
            scan_file(&tmp, None)?
        } else {
            let mut dst = crate::store::create_private_file(&tmp)?;
            scan_file(path, Some(&mut dst))?
        };
        let blob = self.blob_path(&sha);
        if !blob.exists() {
            crate::store::create_private_dir_all(blob.parent().unwrap())?;
            fs::set_permissions(&tmp, fs::Permissions::from_mode(if exec { 0o555 } else { 0o444 }))?;
            fs::rename(&tmp, &blob)?;
            guard.0 = None;
        }
        Ok((Output { rel: name.to_string(), sha, size, exec }, has_root))
    }

    /// What the key cannot see, in every target layout cargo has used: the files the artifacts were built from that
    /// git does not hold, and the environment variables the build read.
    fn unseen_inputs(&self, names: &[String], max_mtime_nanos: Option<u128>) -> Result<(Vec<(String, String)>, Vec<(String, Option<String>)>), String> {
        let tracked: std::collections::HashSet<Vec<u8>> = run_git(&self.git_root, &["ls-files", "-z"])
            .ok_or("git ls-files failed")?
            .split(|&b| b == 0)
            .filter(|p| !p.is_empty())
            .map(<[u8]>::to_vec)
            .collect();
        // Files: cargo's dep-info beside each top-level artifact names every file it was built from, the files build
        // scripts watch included, by absolute path. An artifact without one cannot be vouched for.
        let mut paths: BTreeSet<PathBuf> = BTreeSet::new();
        for name in names {
            let stem = Path::new(name).file_stem().ok_or("an artifact without a name")?;
            let mut d = stem.to_os_string();
            d.push(".d");
            let text = fs::read_to_string(self.profile_dir.join(&d)).map_err(|e| format!("cargo's dep-info for {name}: {e}"))?;
            for line in text.lines() {
                let Some((_, deps)) = line.split_once(": ") else { continue };
                for dep in split_deps(deps) {
                    let dep = PathBuf::from(dep);
                    if dep.is_absolute() {
                        paths.insert(dep);
                    } else if self.ws_root.join(&dep).exists() {
                        paths.insert(self.ws_root.join(dep));
                    } else {
                        return Err(format!("{} in cargo's dep-info has no known base", dep.display()));
                    }
                }
            }
        }
        // Variables: rustc's dep-info for each unit names those env! and option_env! read (deps/ in cargo's old
        // layout, build/<package>/<hash>/out/ in the new one); build scripts name theirs with rerun-if-env-changed
        // (build/<package>-<hash>/output, or build/<package>/<hash>/run/stdout). Names from stale units only make a
        // replay more careful.
        let mut env: BTreeMap<String, Option<String>> = BTreeMap::new();
        let mut keep_var = |name: &str| {
            // what cargo or whizzler set comes from the manifests and the key
            if !name.is_empty() && !name.starts_with("CARGO_") && !name.starts_with("__WHIZZLER_") {
                env.insert(name.to_string(), std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()));
            }
        };
        let mut dirs = vec![self.profile_dir.clone()];
        while let Some(dir) = dirs.pop() {
            for e in fs::read_dir(&dir).into_iter().flatten().flatten() {
                let Ok(ft) = e.file_type() else { continue };
                let p = e.path();
                if ft.is_dir() {
                    if e.file_name() != "incremental" {
                        dirs.push(p);
                    }
                    continue;
                }
                let script = (e.file_name() == "output" || e.file_name() == "stdout") && p.components().any(|c| c.as_os_str() == "build");
                if !(script || p.extension().is_some_and(|x| x == "d")) {
                    continue;
                }
                let Ok(text) = fs::read_to_string(&p) else { continue };
                for line in text.lines() {
                    if let Some(dep) = line.strip_prefix("# env-dep:") {
                        keep_var(dep.split('=').next().unwrap_or_default());
                    } else if let Some(name) = line.strip_prefix("cargo::rerun-if-env-changed=").or_else(|| line.strip_prefix("cargo:rerun-if-env-changed=")) {
                        keep_var(name.trim());
                    }
                }
            }
        }
        let home = std::env::var_os("CARGO_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")));
        let target = real_path(&self.target_dir).unwrap_or_else(|| self.target_dir.clone());
        let immutable = |p: &Path| {
            p.starts_with(&target)
                || home.as_ref().is_some_and(|h| p.starts_with(h.join("registry")) || p.starts_with(h.join("git")))
                || (p.components().any(|c| c.as_os_str() == "toolchains") && {
                    let s = p.to_string_lossy();
                    s.contains("/rustup/") || s.contains("/.rustup/")
                })
        };
        let mut inputs = Vec::new();
        for p in paths {
            let p = real_path(&p).unwrap_or(p);
            if immutable(&p) {
                continue;
            }
            let name = match p.strip_prefix(&self.git_root) {
                Ok(rel) if tracked.contains(rel.as_os_str().as_bytes()) => continue,
                Ok(rel) => format!("ws:{}", rel.display()),
                Err(_) => p.to_string_lossy().into_owned(),
            };
            if let Some(cutoff) = max_mtime_nanos
                && let Ok(meta) = fs::metadata(&p)
                && let Ok(mt) = meta.modified()
                && let Ok(dur) = mt.duration_since(std::time::UNIX_EPOCH)
                && dur.as_nanos() >= cutoff
            {
                return Err(format!("unseen input {} changed after build finished", p.display()));
            }
            let value = input_value(&p, &self.target_dir).ok_or_else(|| format!("cannot read {}", p.display()))?;
            inputs.push((name, value));
        }
        Ok((inputs, env.into_iter().collect()))
    }
}

/// The artifacts cargo's JSON names in the profile directory (binaries, uplifted libraries; never dep-info).
fn artifact_names(cargo_json: &str, profile_dir: &Path) -> Vec<String> {
    let dir = profile_dir.canonicalize().unwrap_or_else(|_| profile_dir.to_path_buf());
    let mut names = Vec::new();
    for line in cargo_json.lines().filter(|l| l.contains("\"compiler-artifact\"")) {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue };
        for f in v["filenames"].as_array().into_iter().flatten().filter_map(|f| f.as_str()) {
            let p = Path::new(f);
            let parent = p.parent().map(|d| d.canonicalize().unwrap_or_else(|_| d.to_path_buf()));
            if parent.as_deref() == Some(dir.as_path())
                && let Some(n) = p.file_name().and_then(|n| n.to_str())
                && !n.ends_with(".d")
                && !n.starts_with('.')
                && !names.iter().any(|x: &String| x == n)
            {
                names.push(n.to_string());
            }
        }
    }
    names
}

/// What an input is now: its content's SHA-256, `dir:` and a digest of everything under it, or `-` when there is
/// nothing there. `None` when it cannot be read, or is a directory too large to hash on every replay.
fn input_value(path: &Path, target_dir: &Path) -> Option<String> {
    match fs::metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Some("-".to_string()),
        Err(_) => None,
        Ok(md) if md.is_dir() => dir_digest(path, target_dir).map(|d| format!("dir:{d}")),
        Ok(_) => file_sha(path).ok(),
    }
}

/// Every name, link and file content under a directory (but a target directory and `.git`), in one digest.
fn dir_digest(root: &Path, target_dir: &Path) -> Option<String> {
    let mut entries: Vec<(PathBuf, String)> = Vec::new();
    let mut dirs = vec![PathBuf::new()];
    let mut bytes = 0u64;
    while let Some(rel) = dirs.pop() {
        for e in fs::read_dir(root.join(&rel)).ok()? {
            let e = e.ok()?;
            let rel = rel.join(e.file_name());
            let full = root.join(&rel);
            let ft = e.file_type().ok()?;
            if ft.is_dir() {
                if e.file_name() != ".git" && full != target_dir {
                    dirs.push(rel.clone());
                    entries.push((rel, "d".to_string()));
                }
            } else if ft.is_symlink() {
                entries.push((rel, format!("l{}", fs::read_link(&full).ok()?.display())));
            } else {
                bytes += e.metadata().ok()?.len();
                entries.push((rel, file_sha(&full).ok()?));
            }
            if entries.len() > 20_000 || bytes > 1 << 30 {
                return None;
            }
        }
    }
    entries.sort();
    let mut h = Sha256::new();
    for (p, v) in &entries {
        h.field(p.to_string_lossy().as_bytes());
        h.field(v);
    }
    Some(h.hex())
}

/// A temporary name no other process picks.
fn nonce() -> u128 {
    SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos())
}


/// The replay part of a store, for `whizzler store verify` and `gc`: every record (where, when last used, size, and the
/// blobs it names when it parses) and every blob (where, its name, when written, size). Temporary files left by a
/// crash appear as blobs with an empty name, which no record names.
pub(crate) struct Kept {
    pub records: Vec<(PathBuf, SystemTime, u64, Option<Vec<String>>)>,
    pub blobs: Vec<(PathBuf, String, SystemTime, u64)>,
}

pub(crate) fn scan_replay_store(store_root: &Path) -> Kept {
    let root = store_root.join("replay");
    let mut kept = Kept { records: Vec::new(), blobs: Vec::new() };
    let entries = |dir: &Path| fs::read_dir(dir).into_iter().flatten().flatten().collect::<Vec<_>>();
    for shard in entries(&root) {
        let is_blobs = shard.file_name() == "blobs";
        for sub in entries(&shard.path()) {
            let files = if is_blobs && sub.file_type().is_ok_and(|t| t.is_dir()) { entries(&sub.path()) } else { vec![sub] };
            for f in files {
                let Ok(md) = f.metadata() else { continue };
                if !md.is_file() {
                    continue;
                }
                let (path, when, len) = (f.path(), md.modified().unwrap_or(SystemTime::UNIX_EPOCH), md.len());
                let name = f.file_name().to_string_lossy().into_owned();
                if is_blobs {
                    kept.blobs.push((path, if crate::store::valid_blob_id(&name) { name } else { String::new() }, when, len));
                } else if crate::store::valid_blob_id(&name) {
                    let shas = fs::read_to_string(&path).ok().and_then(|t| Record::parse(&t)).map(|r| r.artifacts.into_iter().map(|a| a.sha).collect());
                    kept.records.push((path, when, len, shas));
                } else {
                    kept.blobs.push((path, String::new(), when, len));
                }
            }
        }
    }
    kept
}

/// Whether a blob still holds the content its name says.
pub(crate) fn blob_intact(path: &Path, name: &str) -> io::Result<bool> {
    file_sha(path).map(|sha| sha == name)
}

/// The paths of one dep-info line's right-hand side (`\ ` is a space inside a path).
fn split_deps(deps: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = deps.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&' ') => {
                cur.push(' ');
                chars.next();
            }
            ' ' => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn is_git_oid(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// One build's record: its commit's tree, its artifacts, and what to compare before replaying them.
#[derive(Debug, PartialEq, Eq)]
struct Record {
    tree: Option<String>,
    artifacts: Vec<Output>,
    inputs: Vec<(String, String)>,
    env: Vec<(String, Option<String>)>,
}

impl Record {
    fn to_text(&self) -> String {
        let mut s = format!("{FORMAT}\n");
        if let Some(t) = &self.tree {
            s += &format!("tree\t{t}\n");
        }
        for a in &self.artifacts {
            s += &format!("artifact\t{}\t{}\t{}\t{}\n", escape_record_field(&a.rel), a.sha, a.size, if a.exec { "x" } else { "-" });
        }
        for (p, sha) in &self.inputs {
            s += &format!("input\t{}\t{sha}\n", escape_record_field(p));
        }
        for (name, value) in &self.env {
            match value {
                Some(v) => s += &format!("env\t{}\t={}\n", escape_record_field(name), escape_record_field(v)),
                None => s += &format!("env\t{}\t-\n", escape_record_field(name)),
            }
        }
        s
    }

    fn parse(text: &str) -> Option<Record> {
        let mut lines = text.lines();
        if lines.next()? != FORMAT {
            return None;
        }
        let mut rec = Record { tree: None, artifacts: vec![], inputs: vec![], env: vec![] };
        for line in lines {
            let f: Vec<&str> = line.split('\t').collect();
            match f.as_slice() {
                ["tree", t] if is_git_oid(t) => rec.tree = Some(t.to_string()),
                ["artifact", rel, sha, size, exec] => {
                    let rel = unescape_record_field(rel);
                    // a name inside the profile directory, and a blob name that cannot lead out of the store
                    if rel.is_empty() || rel.contains('/') || rel.starts_with('.') || !crate::store::valid_blob_id(sha) {
                        return None;
                    }
                    rec.artifacts.push(Output { rel, sha: sha.to_string(), size: size.parse().ok()?, exec: *exec == "x" })
                }
                ["input", path, value]
                    if *value == "-" || crate::store::valid_blob_id(value) || value.strip_prefix("dir:").is_some_and(crate::store::valid_blob_id) =>
                {
                    rec.inputs.push((unescape_record_field(path), value.to_string()))
                }
                ["env", name, value] => rec.env.push((unescape_record_field(name), value.strip_prefix('=').map(unescape_record_field))),
                _ => return None,
            }
        }
        (!rec.artifacts.is_empty()).then_some(rec)
    }
}

fn escape_record_field(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\t', "\\t").replace('\n', "\\n")
}

fn unescape_record_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some(other) => out.push(other),
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(target_os = "macos")]
fn try_clonefile(src: &Path, dst: &Path) -> bool {
    use std::ffi::CString;
    const CLONE_NOFOLLOW: u32 = 0x0001;
    unsafe extern "C" {
        fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
    }
    let (Ok(c_src), Ok(c_dst)) = (
        CString::new(src.as_os_str().as_bytes()),
        CString::new(dst.as_os_str().as_bytes()),
    ) else {
        return false;
    };
    let _ = fs::remove_file(dst);
    // SAFETY: both paths are NUL-terminated C strings.
    unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), CLONE_NOFOLLOW) == 0 }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ArtifactSnap {
    dev: u64,
    ino: u64,
    size: u64,
    mtime_nanos: u128,
    ctime_nanos: i128,
}

fn stat_artifact(path: &Path) -> Option<ArtifactSnap> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let mtime_nanos = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    let ctime_nanos = (meta.ctime() as i128) * 1_000_000_000 + (meta.ctime_nsec() as i128);
    Some(ArtifactSnap {
        dev: meta.dev(),
        ino: meta.ino(),
        size: meta.len(),
        mtime_nanos,
        ctime_nanos,
    })
}

fn snapshot_profile_dir(profile_dir: &Path) -> BTreeMap<String, ArtifactSnap> {
    let mut map = BTreeMap::new();
    for entry in fs::read_dir(profile_dir).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(snap) = stat_artifact(&entry.path()) {
            map.insert(name, snap);
        }
    }
    map
}

struct AsyncGuard {
    build_finished_nanos: u128,
    profile_snapshot: BTreeMap<String, ArtifactSnap>,
}

impl AsyncGuard {
    fn verify_artifacts(&self, profile_dir: &Path, names: &[String]) -> Result<(), String> {
        for name in names {
            let expected = self
                .profile_snapshot
                .get(name)
                .ok_or_else(|| format!("artifact {name} was not present when build finished"))?;
            let current = stat_artifact(&profile_dir.join(name))
                .ok_or_else(|| format!("artifact {name} disappeared during async recording"))?;
            if current.dev != expected.dev
                || current.size != expected.size
                || current.mtime_nanos != expected.mtime_nanos
            {
                return Err(format!(
                    "artifact {name} was modified after build finished (expected size={} mtime={}, got size={} mtime={})",
                    expected.size, expected.mtime_nanos, current.size, current.mtime_nanos
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ReplayJob {
    key: String,
    bound_key: String,
    store_root: PathBuf,
    git_root: PathBuf,
    ws_root: PathBuf,
    target_dir: PathBuf,
    profile_dir: PathBuf,
    profile: String,
    head: Option<String>,
    build_finished_nanos: u128,
    profile_snapshot: BTreeMap<String, ArtifactSnap>,
    cargo_program: String,
    cargo_args: Vec<String>,
    cargo_env: Vec<(String, Option<String>)>,
    cargo_cwd: Option<PathBuf>,
}

impl ReplayJob {
    #[cfg(unix)]
    fn from_replay(r: &Replay, cmd: &Command) -> Self {
        let mut cargo_env: Vec<(String, Option<String>)> = cmd
            .get_envs()
            .filter_map(|(k, v)| {
                let k = k.to_str()?.to_string();
                if k == "__WHIZZLER_SESSION" {
                    return None;
                }
                let v = match v {
                    Some(val) => Some(val.to_str()?.to_string()),
                    None => None,
                };
                Some((k, v))
            })
            .collect();
        // Explicitly unset `__WHIZZLER_SESSION` so the detached worker never recreates a deleted session dir.
        cargo_env.push(("__WHIZZLER_SESSION".to_string(), None));
        let build_finished_nanos = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let profile_snapshot = snapshot_profile_dir(&r.profile_dir);
        Self {
            key: r.key.clone(),
            bound_key: r.bound_key.clone(),
            store_root: r.store_root.clone(),
            git_root: r.git_root.clone(),
            ws_root: r.ws_root.clone(),
            target_dir: r.target_dir.clone(),
            profile_dir: r.profile_dir.clone(),
            profile: r.profile.clone(),
            head: r.head.clone(),
            build_finished_nanos,
            profile_snapshot,
            cargo_program: cmd.get_program().to_string_lossy().into_owned(),
            cargo_args: cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect(),
            cargo_env,
            cargo_cwd: cmd.get_current_dir().map(Path::to_path_buf),
        }
    }

    fn to_json(&self) -> String {
        let env_json: Vec<serde_json::Value> = self
            .cargo_env
            .iter()
            .map(|(k, v)| serde_json::json!([k, v]))
            .collect();
        let snap_json: serde_json::Map<String, serde_json::Value> = self
            .profile_snapshot
            .iter()
            .map(|(k, s)| {
                (
                    k.clone(),
                    serde_json::json!({
                        "dev": s.dev,
                        "ino": s.ino,
                        "size": s.size,
                        "mtime_nanos": s.mtime_nanos.to_string(),
                        "ctime_nanos": s.ctime_nanos.to_string(),
                    }),
                )
            })
            .collect();
        serde_json::json!({
            "version": 2,
            "key": self.key,
            "bound_key": self.bound_key,
            "store_root": self.store_root.to_string_lossy(),
            "git_root": self.git_root.to_string_lossy(),
            "ws_root": self.ws_root.to_string_lossy(),
            "target_dir": self.target_dir.to_string_lossy(),
            "profile_dir": self.profile_dir.to_string_lossy(),
            "profile": self.profile,
            "head": self.head,
            "build_finished_nanos": self.build_finished_nanos.to_string(),
            "profile_snapshot": snap_json,
            "cargo_program": self.cargo_program,
            "cargo_args": self.cargo_args,
            "cargo_env": env_json,
            "cargo_cwd": self.cargo_cwd.as_ref().map(|p| p.to_string_lossy().into_owned()),
        })
        .to_string()
    }

    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
        if v.get("version")?.as_u64()? != 2 {
            return None;
        }
        let s = |k: &str| v.get(k)?.as_str().map(str::to_string);
        let p = |k: &str| s(k).map(PathBuf::from);
        let build_finished_nanos = s("build_finished_nanos")?.parse::<u128>().ok()?;
        let mut profile_snapshot = BTreeMap::new();
        for (name, val) in v.get("profile_snapshot")?.as_object()? {
            profile_snapshot.insert(
                name.clone(),
                ArtifactSnap {
                    dev: val.get("dev")?.as_u64()?,
                    ino: val.get("ino")?.as_u64()?,
                    size: val.get("size")?.as_u64()?,
                    mtime_nanos: val.get("mtime_nanos")?.as_str()?.parse::<u128>().ok()?,
                    ctime_nanos: val.get("ctime_nanos")?.as_str()?.parse::<i128>().ok()?,
                },
            );
        }
        let cargo_args = v
            .get("cargo_args")?
            .as_array()?
            .iter()
            .map(|x| x.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()?;
        let cargo_env = v
            .get("cargo_env")?
            .as_array()?
            .iter()
            .map(|pair| {
                let arr = pair.as_array()?;
                let k = arr.first()?.as_str()?.to_string();
                let val = match arr.get(1)? {
                    serde_json::Value::Null => None,
                    serde_json::Value::String(s) => Some(s.clone()),
                    _ => return None,
                };
                Some((k, val))
            })
            .collect::<Option<Vec<_>>>()?;
        let head = match v.get("head") {
            Some(serde_json::Value::String(h)) => Some(h.clone()),
            _ => None,
        };
        let cargo_cwd = match v.get("cargo_cwd") {
            Some(serde_json::Value::String(d)) => Some(PathBuf::from(d)),
            _ => None,
        };
        Some(Self {
            key: s("key")?,
            bound_key: s("bound_key")?,
            store_root: p("store_root")?,
            git_root: p("git_root")?,
            ws_root: p("ws_root")?,
            target_dir: p("target_dir")?,
            profile_dir: p("profile_dir")?,
            profile: s("profile")?,
            head,
            build_finished_nanos,
            profile_snapshot,
            cargo_program: s("cargo_program")?,
            cargo_args,
            cargo_env,
            cargo_cwd,
        })
    }

    fn into_parts(self) -> (Replay, Command, AsyncGuard) {
        let mut q = Command::new(&self.cargo_program);
        q.args(&self.cargo_args).arg("--message-format=json-render-diagnostics");
        for (k, v) in &self.cargo_env {
            match v {
                Some(val) => {
                    q.env(k, val);
                }
                None => {
                    q.env_remove(k);
                }
            }
        }
        if let Some(d) = &self.cargo_cwd {
            q.current_dir(d);
        }
        let guard = AsyncGuard {
            build_finished_nanos: self.build_finished_nanos,
            profile_snapshot: self.profile_snapshot,
        };
        let replay = Replay {
            key: self.key,
            bound_key: self.bound_key,
            store_root: self.store_root,
            git_root: self.git_root,
            ws_root: self.ws_root,
            target_dir: self.target_dir,
            profile_dir: self.profile_dir,
            profile: self.profile,
            quiet: true,
            plan_ms: 0.0,
            clean_note: String::new(),
            head: self.head,
            found: None,
        };
        (replay, q, guard)
    }
}

/// Entry point for the detached `whizzler __record-replay <job-file>` background worker.
pub fn run_worker(job_path: &Path) -> i32 {
    struct RemoveOnDrop(PathBuf);
    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    let _cleanup = RemoveOnDrop(job_path.to_path_buf());

    let Ok(bytes) = fs::read(job_path) else {
        trace("async worker: cannot read job file");
        return 1;
    };
    let Some(job) = ReplayJob::from_bytes(&bytes) else {
        trace("async worker: malformed job file");
        return 1;
    };

    // Per-target_dir non-blocking lock in `v1/locks/` (outside `v1/tmp/` so `store gc` never unlinks it).
    #[cfg(unix)]
    let _lock = {
        use std::os::unix::io::AsRawFd;
        let lock_dir = job.store_root.join("v1").join("locks");
        let _ = crate::store::create_private_dir_all(&lock_dir);
        let mut th = Sha256::new();
        th.field(job.target_dir.to_string_lossy().as_bytes());
        let lock_path = lock_dir.join(format!("replay-{}.lock", &th.hex()[..24]));
        match fs::OpenOptions::new().create(true).read(true).write(true).open(&lock_path) {
            Ok(file) => {
                // SAFETY: `file` is a valid open file descriptor.
                if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
                    trace("async worker: another recorder holds this target's lock, exiting");
                    return 0;
                }
                Some(file)
            }
            Err(_) => None,
        }
    };

    let (replay, mut q, guard) = job.into_parts();
    let t = Instant::now();
    if !replay.is_still_clean() {
        trace("async worker: aborted before list (HEAD or work tree changed)");
        return 0;
    }
    let Some(json) = q
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
    else {
        trace("async worker: cargo did not list artifacts");
        return 0;
    };
    let names = artifact_names(&json, &replay.profile_dir);
    if names.is_empty() {
        trace("async worker: cargo named no artifact in the profile directory");
        return 0;
    }
    match replay.record_build_artifacts(&names, Some(&guard)) {
        Ok(()) => trace(&format!(
            "async worker: recorded {} artifact(s) in {:.1} ms",
            names.len(),
            t.elapsed().as_secs_f64() * 1e3
        )),
        Err(e) => trace(&format!("async worker: not recorded: {e}")),
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_job_round_trip() {
        let mut snap = BTreeMap::new();
        snap.insert(
            "demo".into(),
            ArtifactSnap { dev: 1, ino: 2, size: 3, mtime_nanos: 4, ctime_nanos: 5 },
        );
        let job = ReplayJob {
            key: "aa".repeat(32),
            bound_key: "bb".repeat(32),
            store_root: PathBuf::from("/tmp/store"),
            git_root: PathBuf::from("/tmp/repo"),
            ws_root: PathBuf::from("/tmp/repo"),
            target_dir: PathBuf::from("/tmp/repo/target"),
            profile_dir: PathBuf::from("/tmp/repo/target/debug"),
            profile: "dev".into(),
            head: Some("cc".repeat(20)),
            build_finished_nanos: 123456789,
            profile_snapshot: snap,
            cargo_program: "cargo".into(),
            cargo_args: vec!["build".into(), "-p".into(), "demo".into()],
            cargo_env: vec![("RUSTC_WRAPPER".into(), Some("/bin/whizzler".into())), ("__WHIZZLER_SESSION".into(), None)],
            cargo_cwd: Some(PathBuf::from("/tmp/repo")),
        };
        let parsed = ReplayJob::from_bytes(job.to_json().as_bytes()).expect("round-trip");
        assert_eq!(parsed, job);
    }

    #[test]
    fn async_guard_rejects_mutated_artifact() {
        let dir = crate::store::test_dir("replay-mutated-artifact");
        let bin = dir.join("app");
        fs::write(&bin, b"v1").unwrap();
        let guard = AsyncGuard {
            build_finished_nanos: 0,
            profile_snapshot: snapshot_profile_dir(&dir),
        };
        assert!(guard.verify_artifacts(&dir, &["app".into()]).is_ok());
        // Overwrite with different content (simulates Build 2 or post-build strip/codesign).
        fs::write(&bin, b"v2-mutated").unwrap();
        assert!(guard.verify_artifacts(&dir, &["app".into()]).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_replay_aborts_fail_closed_when_tree_becomes_dirty() {
        let dir = crate::store::test_dir("replay-dirty-abort");
        let repo = dir.join("repo");
        let store = dir.join("store");
        let profile = repo.join("target/debug");
        fs::create_dir_all(&profile).unwrap();
        assert!(Command::new("git").args(["init", "-q"]).current_dir(&repo).status().unwrap().success());
        assert!(Command::new("git").args(["config", "user.email", "t@t"]).current_dir(&repo).status().unwrap().success());
        assert!(Command::new("git").args(["config", "user.name", "t"]).current_dir(&repo).status().unwrap().success());
        fs::write(repo.join("a.txt"), "v1").unwrap();
        assert!(Command::new("git").args(["add", "a.txt"]).current_dir(&repo).status().unwrap().success());
        assert!(Command::new("git").args(["commit", "-q", "-m", "init"]).current_dir(&repo).status().unwrap().success());
        let head = head_commit(&repo).expect("head commit");

        let replay = Replay {
            key: "11".repeat(32),
            bound_key: "22".repeat(32),
            store_root: store.clone(),
            git_root: repo.clone(),
            ws_root: repo.clone(),
            target_dir: repo.join("target"),
            profile_dir: profile.clone(),
            profile: "dev".into(),
            quiet: true,
            plan_ms: 0.0,
            clean_note: String::new(),
            head: Some(head),
            found: None,
        };
        assert!(replay.is_still_clean());

        // Mutate a tracked file: fail-closed check must now reject recording.
        fs::write(repo.join("a.txt"), "v2-dirty").unwrap();
        assert!(!replay.is_still_clean());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_record_reads_back_as_written() {
        let rec = Record {
            tree: Some("ef".repeat(20)),
            artifacts: vec![Output { rel: "rg".into(), sha: "ab".repeat(32), size: 42, exec: true }],
            inputs: vec![("ws:gen/out.rs".into(), "cd".repeat(32)), ("/usr/include/zlib.h".into(), "-".into())],
            env: vec![("OPENSSL_DIR".into(), Some("/opt/ssl\tx".into())), ("NOPE".into(), None)],
        };
        assert_eq!(Record::parse(&rec.to_text()), Some(rec));
    }

    #[test]
    fn a_record_never_writes_outside_the_profile_directory_or_reads_outside_the_store() {
        let text = format!("{FORMAT}\nartifact\t../escape\t{}\t1\tx\n", "ab".repeat(32));
        assert_eq!(Record::parse(&text), None);
        let text = format!("{FORMAT}\nartifact\tbin\t../../../../etc/{}\t1\tx\n", "ab".repeat(28));
        assert_eq!(Record::parse(&text), None);
        let text = format!("{FORMAT}\nartifact\tbin\t{}\t1\tx\ninput\tws:assets\tdir:{}\n", "ab".repeat(32), "cd".repeat(32));
        assert!(Record::parse(&text).is_some());
        let text = format!("{FORMAT}\nartifact\tbin\t{}\t1\tx\ninput\tws:assets\t../x\n", "ab".repeat(32));
        assert_eq!(Record::parse(&text), None);
    }

    #[test]
    fn dep_info_paths_keep_their_escaped_spaces() {
        assert_eq!(split_deps("/a/b.rs /c/with\\ space.rs  /d.rs"), vec!["/a/b.rs", "/c/with space.rs", "/d.rs"]);
    }

    #[test]
    fn only_what_shapes_a_build_is_in_the_key() {
        assert!(shapes_build("RUSTFLAGS") && shapes_build("CARGO_PROFILE_RELEASE_LTO") && shapes_build("CC_x86_64_unknown_linux_gnu"));
        assert!(!shapes_build("PWD") && !shapes_build("TERM") && !shapes_build("CARGO_TERM_COLOR") && !shapes_build("WHIZZLER_TIMINGS_LOG"));
    }

    #[test]
    fn output_formats_a_replay_does_not_print_are_not_replayed() {
        assert!(replayable_args(&["build".into(), "--release".into(), "--bin".into(), "rg".into()]));
        assert!(!replayable_args(&["build".into(), "--message-format=json".into()]));
        assert!(!replayable_args(&["build".into(), "--timings".into()]));
    }
}
