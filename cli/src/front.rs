//! `whizzler <cargo command>`: cargo, with the whizzler backend and the shared
//! build store.
//!
//! Every command line cargo accepts is accepted: `whizzler` runs the real
//! cargo with the same arguments. For the commands that compile it also
//! installs itself as `RUSTC_WRAPPER` (see `wrapper.rs`), which is where the
//! backend is chosen and the store is consulted. Everything else (`fmt`,
//! `metadata`, `add`, third-party subcommands, ...) is handed to cargo
//! untouched.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use crate::install::Json;
use crate::power::{self, Budget, Host, JobSettings, Jobs, Machine, Mode};
use crate::scheduler;
use crate::sha256::Sha256;
use crate::store::{self, GcOpts, Store, format_bytes};
use crate::wrapper::{WHIZZLER_TARGETS, HOST_TARGET};

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) const PLUGIN: &str = "librustc_codegen_whizzler.dylib";
#[cfg(target_os = "linux")]
pub(crate) const PLUGIN: &str = "librustc_codegen_whizzler.so";

/// Can whizzler compile the host's proc-macros (`--host-macros`) here: the
/// shared libraries rustc loads into itself.
const HOST_MACRO_HOST: bool = cfg!(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_env = "gnu", any(target_arch = "aarch64", target_arch = "x86_64")),
));

/// The file cargo builds the plugin as, and `whizzler setup` installs, on a
/// host running `os` ([`std::env::consts::OS`]).
pub(crate) fn plugin_file_name(os: &str) -> &'static str {
    match os {
        "windows" => "rustc_codegen_whizzler.dll",
        "macos" | "ios" => "librustc_codegen_whizzler.dylib",
        _ => "librustc_codegen_whizzler.so",
    }
}

/// How `whizzler` treats a cargo subcommand.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Produces code that ships: whizzler backend + store.
    Codegen,
    /// Test and bench harnesses (they catch panics): whizzler backend +
    /// store, always unwinding.
    Tests,
    /// Compiles without (target) code generation: store only.
    Check,
    /// Does not compile, or is not cargo's own: passed through.
    Plain,
}

pub fn kind_of(subcommand: &str) -> Kind {
    match subcommand {
        "build" | "b" | "run" | "r" | "rustc" | "install" => Kind::Codegen,
        "test" | "t" | "bench" => Kind::Tests,
        "check" | "c" | "clippy" | "doc" | "d" | "rustdoc" | "fix" | "package" | "publish" => Kind::Check,
        _ => Kind::Plain,
    }
}

/// Global options affecting Cargo configuration discovery.
#[derive(Debug, Default, PartialEq, Eq, Clone)]
pub struct ConfigArgs {
    overrides: Vec<String>,
    directory: Option<PathBuf>,
    unstable: Vec<String>,
}

/// A cargo command line, split into what `whizzler` consumes and what cargo
/// gets.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CargoArgs {
    pub toolchain: Option<String>,
    pub subcommand: Option<String>,
    /// Everything for cargo, in order, without whizzler's own flags.
    pub cargo: Vec<String>,
    pub llvm: bool,
    pub unwind: bool,
    pub no_store: bool,
    /// `--host-macros`: compile proc-macros and host libraries with whizzler
    /// too (also `WHIZZLER_HOST_MACROS=1`).
    pub host_macros: bool,
    /// `--lazy`: demand-driven whole-program codegen for dev builds (skip
    /// library native codegen and tree-shake unreachable functions at link).
    pub dev_lazy: bool,
    pub quiet: bool,
    pub profile: String,
    pub targets: Vec<String>,
    /// `--power`.
    pub power: Option<String>,
    /// `-j` / `--jobs`, which cargo gets too.
    pub jobs: Option<String>,
    /// Where the subcommand is in `cargo`.
    pub subcommand_at: usize,
    /// Global options needed to query the same configuration as the build.
    pub config_args: ConfigArgs,
    /// The directory of the package the command is about, when it is not
    /// the current one: `--manifest-path`, or `install --path`.
    pub project: Option<PathBuf>,
    /// `whizzler timings`: the event log cargo and every process it starts
    /// get as `WHIZZLER_TIMINGS_LOG` (set on the child, not on this process).
    pub timings_log: Option<PathBuf>,
}

pub fn parse_cargo_args(args: &[String]) -> CargoArgs {
    let mut out = CargoArgs { profile: "dev".into(), ..CargoArgs::default() };
    let mut args = args;
    let mut install_path = None;
    if let Some(t) = args.first().and_then(|a| a.strip_prefix('+')) {
        out.toolchain = Some(t.to_string());
        args = &args[1..];
    }
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        i += 1;
        if a == "--" {
            // The rest belongs to the program / test harness.
            out.cargo.push(a.to_string());
            out.cargo.extend(args[i..].iter().cloned());
            break;
        }
        let value_of = |flag: &str, i: &mut usize| -> Option<String> {
            if let Some(v) = a.strip_prefix(flag).and_then(|r| r.strip_prefix('=')) {
                return Some(v.to_string());
            }
            if flag.len() == 2 && let Some(v) = a.strip_prefix(flag).filter(|v| !v.is_empty()) {
                return Some(v.to_string());
            }
            if a == flag {
                let v = args.get(*i).cloned();
                // The value stays in place for cargo; the loop must skip it.
                *i += v.is_some() as usize;
                return v;
            }
            None
        };
        match a {
            "--llvm" => out.llvm = true,
            "--unwind" => out.unwind = true,
            "--no-store" => out.no_store = true,
            "--host-macros" => out.host_macros = true,
            "--lazy" => out.dev_lazy = true,
            "--power" => {
                // (A missing value is refused like a wrong one.)
                out.power = Some(args.get(i).cloned().unwrap_or_default());
                i += 1;
            }
            _ if a.starts_with("--power=") => out.power = a.strip_prefix("--power=").map(str::to_string),
            _ => {
                let before = i;
                if let Some(v) = value_of("--config", &mut i) {
                    out.config_args.overrides.push(v);
                } else if let Some(v) = value_of("-C", &mut i) {
                    out.config_args.directory = Some(v.into());
                } else if let Some(v) = value_of("-Z", &mut i) {
                    out.config_args.unstable.push(v);
                } else if out.subcommand.is_none() {
                    // Other global options that take a value.
                    if matches!(a, "--color" | "--explain") {
                        i += 1;
                    } else if !a.starts_with('-') {
                        out.subcommand = Some(a.to_string());
                        out.subcommand_at = out.cargo.len();
                    }
                } else if a == "--release" || a == "-r" {
                    out.profile = "release".into();
                } else if let Some(p) = value_of("--profile", &mut i) {
                    out.profile = p;
                } else if let Some(t) = value_of("--target", &mut i) {
                    out.targets.push(t);
                } else if let Some(j) = value_of("--jobs", &mut i).or_else(|| value_of("-j", &mut i)) {
                    out.jobs = Some(j);
                } else if let Some(m) = value_of("--manifest-path", &mut i).or_else(|| value_of("-m", &mut i)) {
                    out.project = Path::new(&m).parent().map(Path::to_path_buf);
                } else if let Some(p) = value_of("--path", &mut i) {
                    install_path = Some(PathBuf::from(p));
                }
                if a == "-q" || a == "--quiet" {
                    out.quiet = true;
                }
                out.cargo.push(a.to_string());
                out.cargo.extend(args[before..i.min(args.len())].iter().cloned());
            }
        }
    }
    if matches!(out.subcommand.as_deref(), Some("install")) {
        if out.profile == "dev" {
            out.profile = "release".into();
        }
        if out.cargo.iter().any(|a| a == "--debug") {
            out.profile = "dev".into();
        }
        out.project = install_path;
    }
    if matches!(out.subcommand.as_deref(), Some("bench")) && out.profile == "dev" {
        out.profile = "bench".into();
    }
    out
}

#[derive(Default)]
struct Profile<'a> {
    panic: Option<&'a str>,
    lto: Option<&'a str>,
    release: bool,
}

fn profile_settings<'a>(manifest: Option<&'a toml_edit::Document<impl AsRef<str>>>, mut name: &'a str) -> Profile<'a> {
    let profiles = manifest.and_then(|doc| doc.get("profile"));
    let mut settings = Profile::default();
    let mut release = None;
    for _ in 0..8 {
        release = release.or(match name {
            "release" | "bench" => Some(true),
            "dev" | "test" => Some(false),
            _ => None,
        });
        let Some(profile) = profiles.and_then(|p| p.get(name)) else { break };
        settings.panic = settings.panic.or_else(|| profile.get("panic").and_then(|v| v.as_str()));
        settings.lto = settings.lto.or_else(|| {
            let lto = profile.get("lto")?;
            lto.as_str().or_else(|| lto.as_bool().map(|b| if b { "true" } else { "false" }))
        });
        let Some(parent) = profile.get("inherits").and_then(|v| v.as_str()) else { break };
        name = parent;
    }
    settings.release = release.unwrap_or(false);
    settings
}

fn invocation_dir(parsed: &CargoArgs) -> PathBuf {
    let mut dir = std::env::current_dir().unwrap_or_default();
    dir.extend(&parsed.config_args.directory);
    fs::canonicalize(&dir).unwrap_or(dir)
}

/// Does a cargo configuration file that applies from `cwd` (its `.cargo`
/// directories and `CARGO_HOME`) contain one of `needles`?
fn cargo_config_mentions_from(cwd: &Path, needles: &[&str]) -> bool {
    let cargo_home = std::env::var_os("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
    let dirs = cwd.ancestors().map(|d| d.join(".cargo")).chain(std::iter::once(cargo_home));
    for dir in dirs {
        for name in ["config.toml", "config"] {
            if fs::read_to_string(dir.join(name)).is_ok_and(|t| needles.iter().any(|n| t.contains(n))) {
                return true;
            }
        }
    }
    false
}

/// Does a cargo config file name a target directory? Then only cargo knows where the artifacts go.
pub(crate) fn config_names_target_dir(cwd: &Path) -> bool {
    cargo_config_mentions_from(cwd, &["target-dir"])
}

/// Cargo's `build.jobs`, `CARGO_BUILD_JOBS` included. As for the targets
/// ([`effective_targets`]), plain files are read here; `--config` and included
/// files are cargo's to resolve. `?`: cargo could not.
fn config_jobs(args: &CargoArgs, tc: &Toolchain) -> Option<String> {
    let unknown = || Some("?".to_string());
    let Ok(place) = ConfigPlace::from_args(args) else { return unknown() };
    let query = || match query_config(tc, &args.config_args, &place, "build.jobs") {
        Ok(Some(Json::Num(jobs) | Json::Str(jobs))) => Some(jobs),
        Ok(None) => None,
        _ => unknown(),
    };
    if !args.config_args.overrides.is_empty() {
        // (They win over the variable.)
        return query();
    }
    if let Some(jobs) = std::env::var("CARGO_BUILD_JOBS").ok().filter(|v| !v.trim().is_empty()) {
        return Some(jobs);
    }
    for dir in place.dirs() {
        let path = config_file(&dir);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return query(),
        };
        let Ok(doc) = toml_edit::Document::parse(text) else { return query() };
        // A file's own value wins over the ones it includes.
        if let Some(jobs) = doc.get("build").and_then(|b| b.get("jobs")) {
            return jobs.as_integer().map(|n| n.to_string()).or_else(|| jobs.as_str().map(str::to_string)).or_else(query);
        }
        if doc.contains_key("include") {
            return query();
        }
    }
    None
}

/// What `--power`, `-j` and their variables come to.
fn power_plan(parsed: &CargoArgs, tc: &Toolchain) -> Result<(Budget, Jobs), String> {
    let var = |name: &str| std::env::var(name).ok();
    let mode = Mode::choose(parsed.power.as_deref(), var("WHIZZLER_POWER").as_deref(), crate::power::unattended(&var))?;
    let budget = Budget::for_mode(mode, &Host).with_threads(var("WHIZZLER_THREADS").as_deref())?;
    let whizzler = var("WHIZZLER_JOBS").filter(|v| !v.trim().is_empty());
    let cargo = if parsed.jobs.is_some() || whizzler.is_some() { None } else { config_jobs(parsed, tc) };
    let settings = JobSettings {
        flag: parsed.jobs.as_deref(),
        whizzler: whizzler.as_deref(),
        cargo: cargo.as_deref(),
        jobserver: power::inherited_jobserver(|name| var(name).filter(|v| !v.is_empty())),
    };
    let jobs = Jobs::choose(&settings, &budget, Host.cores())?;
    Ok((budget, jobs))
}

/// `CARGO_ENCODED_RUSTDOCFLAGS` that makes rustdoc compile the doc tests
/// with the backend `plugin`, keeping the flags the user gave (`encoded`:
/// that variable, `plain`: `RUSTDOCFLAGS`, which it replaces). None when
/// the flags come from a cargo config, which a variable would override.
/// The boolean indicates whether whizzler added a backend of its own.
fn doctest_flags(encoded: Option<&str>, plain: Option<&str>, in_config: bool, plugin: &str) -> Option<(String, bool)> {
    let mut flags: Vec<&str> = match (encoded, plain) {
        (Some(e), _) => e.split('\x1f').collect(),
        (None, Some(p)) => p.split_whitespace().collect(),
        (None, None) if in_config => return None,
        (None, None) => Vec::new(),
    };
    if flags.iter().any(|f| f.starts_with("-Zcodegen-backend") || *f == "codegen-backend" || f.starts_with("codegen-backend=")) {
        // The user chose a backend for the doc tests.
        return Some((flags.join("\x1f"), false));
    }
    let backend = format!("-Zcodegen-backend={plugin}");
    flags.push(&backend);
    Some((flags.join("\x1f"), true))
}

/// Drop the backend flag whizzler added if this rustdoc invocation unwinds
/// for MSVC or wasm32. Cargo's rustdoc flags apply to every selected target.
pub(super) fn gate_doctest_backend(args: &mut Vec<OsString>, backend_flag: &OsStr, host: &str) {
    let mut target = host;
    let mut panic_abort = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let Some(arg) = arg.to_str() else { continue };
        let explicit_target = match arg {
            "--target" => iter.next().and_then(|value| value.to_str()),
            _ => arg.strip_prefix("--target="),
        };
        if let Some(value) = explicit_target {
            target = value;
            continue;
        }
        let codegen = match arg {
            "-C" | "--codegen" => iter.next().and_then(|value| value.to_str()),
            _ => arg.strip_prefix("-C").or_else(|| arg.strip_prefix("--codegen=")),
        };
        if let Some(value) = codegen.and_then(|option| option.strip_prefix("panic=")) {
            panic_abort = value == "abort";
        }
    }
    if !crate::wrapper::allows_whizzler_unwind(target, panic_abort, false)
        && let Some(index) = args.iter().rposition(|arg| arg == backend_flag)
    {
        args.remove(index);
    }
}

pub(crate) fn read_manifest(dir: &Path) -> Option<toml_edit::Document<String>> {
    toml_edit::Document::parse(fs::read_to_string(dir.join("Cargo.toml")).ok()?).ok()
}

/// The workspace manifest above the package, or the nearest manifest when
/// the package is standalone. Reuse the package manifest for root selection.
fn workspace_manifest<'a>(start: &Path, project: Option<&'a toml_edit::Document<String>>) -> Option<Cow<'a, toml_edit::Document<String>>> {
    let mut nearest = project.map(Cow::Borrowed);
    if project.is_some_and(|doc| doc.contains_key("workspace")) {
        return nearest;
    }
    for dir in start.ancestors().skip(1) {
        if let Some(doc) = read_manifest(dir) {
            if doc.contains_key("workspace") {
                return Some(Cow::Owned(doc));
            }
            nearest.get_or_insert(Cow::Owned(doc));
        }
    }
    nearest
}

/// The root of the workspace of the package in `start`, the way
/// [`workspace_manifest`] finds its manifest. Canonical. What counts is
/// that the workspace's crates are below it: a root that is too high up
/// only means that fewer checkouts share units.
pub(crate) fn workspace_root(start: &Path) -> Option<PathBuf> {
    let mut nearest = None;
    for dir in start.ancestors() {
        if let Some(doc) = read_manifest(dir) {
            if doc.contains_key("workspace") {
                nearest = Some(dir);
                break;
            }
            nearest.get_or_insert(dir);
        }
    }
    nearest?.canonicalize().ok()
}

/// Where `cwd`'s Cargo target directory is expected to live, for diagnostic
/// checks (`whizzler doctor`, `whizzler store status`). Not called on the build
/// hot path.
pub(crate) fn project_target_dir(cwd: &Path) -> PathBuf {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(dir) = var("CARGO_TARGET_DIR").or_else(|| var("CARGO_BUILD_TARGET_DIR")) {
        return cwd.join(dir);
    }
    workspace_root(cwd).map(|root| root.join("target")).unwrap_or_else(|| cwd.to_path_buf())
}

/// Is this the first build of its profile in a target directory cargo has
/// not used yet? Not when a config file names that directory: only cargo
/// knows where it is.
fn cold_target(parsed: &CargoArgs, cwd: &Path, root: &Path) -> bool {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if var("CARGO_BUILD_BUILD_DIR").is_some()
        || parsed.config_args.overrides.iter().any(|o| o.contains("-dir") || Path::new(o).is_file())
        || cargo_config_mentions_from(cwd, &["target-dir", "build-dir"])
    {
        return false;
    }
    let env = var("CARGO_TARGET_DIR").or_else(|| var("CARGO_BUILD_TARGET_DIR")).map(PathBuf::from);
    let target = target_dir_arg(&parsed.cargo).or(env).map_or_else(|| root.join("target"), |dir| cwd.join(dir));
    cold_profile(&target, &parsed.profile, &parsed.targets)
}

/// The value of cargo's `--target-dir`.
fn target_dir_arg(args: &[String]) -> Option<PathBuf> {
    let mut args = args.iter().take_while(|a| *a != "--");
    let mut found = None;
    while let Some(arg) = args.next() {
        if arg == "--target-dir" {
            found = args.next().map(PathBuf::from);
        } else if let Some(dir) = arg.strip_prefix("--target-dir=") {
            found = Some(PathBuf::from(dir));
        }
    }
    found
}

/// Resolve the active Cargo profile directory (`<target>/debug`, etc.) for the
/// zero-Cargo fast-edit bypass on macOS ARM64 dev builds.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn fast_edit_profile_dir(parsed: &CargoArgs, cwd: &Path, root: Option<&Path>) -> Option<PathBuf> {
    if !matches!(parsed.subcommand.as_deref(), Some("build" | "b")) {
        return None;
    }
    if parsed.profile != "dev" || !parsed.targets.is_empty() {
        return None;
    }
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if var("CARGO_BUILD_BUILD_DIR").is_some()
        || parsed.config_args.overrides.iter().any(|o| o.contains("-dir") || Path::new(o).is_file())
        || cargo_config_mentions_from(cwd, &["target-dir", "build-dir"])
    {
        return None;
    }
    let env = var("CARGO_TARGET_DIR")
        .or_else(|| var("CARGO_BUILD_TARGET_DIR"))
        .map(PathBuf::from);
    let target = target_dir_arg(&parsed.cargo)
        .or(env)
        .map(|dir| cwd.join(dir))
        .or_else(|| root.map(|r| r.join("target")))?;
    Some(target.join("debug"))
}

fn cold_profile(target: &Path, profile: &str, triples: &[String]) -> bool {
    let name = match profile {
        "dev" | "test" => "debug",
        "bench" => "release",
        name => name,
    };
    // Cargo prepares the host's directory too when it builds for a target.
    if triples.is_empty() {
        return !target.join(name).exists();
    }
    // A target specification's directory is named after the file.
    triples.iter().all(|t| Path::new(t).file_stem().is_some_and(|stem| !target.join(if t.ends_with(".json") { stem } else { OsStr::new(t) }).join(name).exists()))
}

/// Why a toolchain was taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Source {
    /// `WHIZZLER_CARGO`.
    WhizzlerCargo,
    /// `+toolchain`.
    Argument,
    /// `RUSTUP_TOOLCHAIN`.
    Env,
    /// The project's `rust-toolchain.toml` / `rust-toolchain`.
    Project,
    /// rustup's default toolchain (`settings.toml`).
    Default,
    /// The one `whizzler setup` recorded in the plugin's marker.
    Marker,
    /// The installed one the plugin links against.
    Plugin,
    /// rustup's floating `nightly`.
    Nightly,
    /// Whatever rustup picks here.
    Rustup,
}

impl Source {
    /// The user named this toolchain.
    pub(crate) fn chosen(self) -> bool {
        matches!(self, Source::WhizzlerCargo | Source::Argument | Source::Env | Source::Project)
    }
}

pub(crate) struct Toolchain {
    cargo: PathBuf,
    pub(crate) rustc: PathBuf,
    /// `rustc -vV`.
    pub(crate) version: String,
    pub(crate) source: Source,
}

impl Toolchain {
    fn new(cargo: PathBuf, rustc: PathBuf, source: Source) -> Option<Toolchain> {
        let version = rustc_version(&rustc)?;
        cargo_works(&cargo).then_some(Toolchain { cargo, rustc, version, source })
    }

    fn in_dir(dir: &Path, source: Source) -> Option<Toolchain> {
        Toolchain::new(tool_in(dir, "cargo"), tool_in(dir, "rustc"), source)
    }

    pub(crate) fn sysroot(&self) -> &Path {
        self.rustc.parent().and_then(Path::parent).unwrap_or(Path::new(""))
    }

    /// rustup's name for it, without the host.
    pub(crate) fn name(&self) -> Option<String> {
        let dir = self.sysroot();
        if dir.parent()?.file_name()? != "toolchains" {
            return None;
        }
        let name = dir.file_name()?.to_str()?;
        Some(name.strip_suffix(HOST_TARGET).and_then(|n| n.strip_suffix('-')).unwrap_or(name).to_owned())
    }

    /// The name that will still mean this rustc after a `rustup update`:
    /// `nightly` is named by the date of its channel manifest, `stable` by
    /// its release version.
    fn pinned_name(&self) -> Option<String> {
        let name = self.name()?;
        if name == "nightly" {
            let manifest = fs::read_to_string(self.sysroot().join("lib/rustlib/multirust-channel-manifest.toml")).unwrap_or_default();
            let date = manifest.lines().take(10).find_map(|l| l.strip_prefix("date = \"")?.strip_suffix('"'));
            return Some(date.map_or(name, |date| format!("nightly-{date}")));
        }
        if name == "stable" {
            return Some(self.release().map_or(name, str::to_owned));
        }
        Some(name)
    }

    pub(crate) fn release(&self) -> Option<&str> {
        self.version.lines().find_map(|l| l.strip_prefix("release: ")).map(str::trim).filter(|r| !r.is_empty())
    }

    /// Whether this is the rustc whose internals (`rustc_driver-<hash>`) a
    /// plugin links against.
    fn has_driver(&self, driver: &str) -> bool {
        if has_driver(self.sysroot(), driver) {
            return true;
        }
        // Another rustc's library is there: no need to ask.
        if has_driver(self.sysroot(), "rustc_driver-") {
            return false;
        }
        // `WHIZZLER_RUSTC` can be a launcher, outside of its toolchain.
        let out = Command::new(&self.rustc).args(["--print", "sysroot"]).output().ok().filter(|o| o.status.success());
        out.and_then(|o| String::from_utf8(o.stdout).ok()).is_some_and(|s| has_driver(Path::new(s.trim_end()), driver))
    }

    pub(crate) fn nightly(&self) -> bool {
        self.version.lines().any(|l| l.starts_with("release:") && (l.contains("nightly") || l.contains("dev")))
    }

    pub(crate) fn host(&self) -> &str {
        self.version.lines().find_map(|l| l.strip_prefix("host: ")).unwrap_or("")
    }
}

fn home() -> PathBuf {
    std::env::home_dir().unwrap_or_default()
}

/// The rustup proxy, which resolves the toolchain the way `cargo` does for
/// the user. Not the first `cargo` on PATH: that may be another shim.
pub(super) fn rustup_proxy_path(tool: &str) -> PathBuf {
    let cargo_home = std::env::var_os("CARGO_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".cargo"));
    let p = cargo_home.join("bin").join(format!("{tool}{}", std::env::consts::EXE_SUFFIX));
    if p.exists() { p } else { PathBuf::from(tool) }
}

/// One line printed by `xcrun <args>`, an existing absolute path.
pub(super) fn xcrun(args: &[&str]) -> Option<String> {
    let out = Command::new("/usr/bin/xcrun").args(args).stderr(Stdio::null()).output().ok()?;
    let line = String::from_utf8(out.stdout).ok()?.trim_end().to_string();
    (out.status.success() && line.starts_with('/') && !line.contains('\n') && Path::new(&line).exists()).then_some(line)
}

/// What every link step of the build would ask `xcrun` (see
/// `wrapper::link_step`): the compiler driver behind `/usr/bin/cc`, when
/// that is the `cc` rustc would run, and the macOS SDK, when `SDKROOT`
/// does not name one already. Asked on two threads while cargo starts,
/// and left in a file next to the session log: cargo is not kept waiting,
/// and a link step that comes before the answers runs as it always did.
struct LinkTools(Option<(PathBuf, std::sync::Arc<std::sync::Mutex<bool>>)>);

impl LinkTools {
    fn find(session: &Path) -> LinkTools {
        if !cfg!(target_os = "macos") || !Path::new("/usr/bin/xcrun").exists() {
            return LinkTools(None);
        }
        let file = crate::wrapper::link_tools_file(session);
        let out = file.clone();
        // Set once the build is over: the answers are not wanted any more.
        let over = std::sync::Arc::new(std::sync::Mutex::new(false));
        let build_over = over.clone();
        std::thread::spawn(move || {
            let path = std::env::var_os("PATH").unwrap_or_default();
            let first_cc = std::env::split_paths(&path).map(|d| d.join("cc")).find(|p| p.is_file());
            let shim = first_cc.as_deref() == Some(Path::new("/usr/bin/cc"));
            let cc = std::thread::spawn(move || if shim { xcrun(&["-f", "cc"]) } else { None });
            let sdk = if std::env::var_os("SDKROOT").is_some() { None } else { xcrun(&["--sdk", "macosx", "--show-sdk-path"]) };
            let cc = cc.join().ok().flatten();
            let Ok(over) = build_over.lock() else { return };
            if *over {
                return;
            }
            // Written whole, then renamed: a wrapper reads both answers or none.
            let tmp = out.with_extension("link-tmp");
            if fs::write(&tmp, format!("{}\n{}\n", cc.unwrap_or_default(), sdk.unwrap_or_default())).is_ok() {
                let _ = fs::rename(&tmp, &out);
            }
        });
        LinkTools(Some((file, over)))
    }

    /// The build is over. Does not wait for `xcrun` (a build with nothing
    /// to do is over before it answers).
    fn remove(self) {
        if let Some((file, over)) = self.0
            && let Ok(mut over) = over.lock()
        {
            *over = true;
            let _ = fs::remove_file(file);
        }
    }
}

fn tool_in(dir: &Path, name: &str) -> PathBuf {
    dir.join("bin").join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

fn rustc_version(rustc: &Path) -> Option<String> {
    tool_version(rustc, "rustc", |v| v.contains("host: "))
}

fn cargo_works(cargo: &Path) -> bool {
    tool_version(cargo, "cargo", |v| v.starts_with("cargo ")).is_some()
}

/// What `<tool> -vV` prints, if it is `valid`.
fn tool_version(tool: &Path, name: &str, valid: fn(&str) -> bool) -> Option<String> {
    // `rustc -vV` costs ~20 ms: remember it per binary. (Not executable any
    // more: the same length and time, other permissions.) Another binary
    // renamed over this one can have the same length and time (written in
    // the same clock tick): its inode and change time tell them apart.
    let md = fs::metadata(tool).ok()?;
    let mut h = Sha256::new();
    h.field(tool.as_os_str().as_encoded_bytes());
    h.field(format!("{} {:?} {:?}", md.len(), md.modified().ok(), md.permissions()));
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        h.field(format!("{} {} {}.{}", md.dev(), md.ino(), md.ctime(), md.ctime_nsec()));
    }
    let cache = store::whizzler_home().join("cache").join(format!("{name}-{}", &h.hex()[..24]));
    // What is cached is checked like what the tool prints: a write cut short leaves nothing to trust.
    if let Ok(v) = fs::read_to_string(&cache)
        && valid(&v)
    {
        return Some(v);
    }
    let out = Command::new(tool).arg("-vV").output().ok()?;
    let v = String::from_utf8(out.stdout).ok().filter(|v| out.status.success() && valid(v))?;
    let _ = fs::create_dir_all(cache.parent().unwrap());
    // written whole, then renamed into place
    let tmp = cache.with_extension(format!("tmp-{}", std::process::id()));
    if fs::write(&tmp, &v).and_then(|_| fs::rename(&tmp, &cache)).is_err() {
        let _ = fs::remove_file(&tmp);
    }
    Some(v)
}

/// The toolchain file rustup would obey in `dir`, and what it asks for.
pub(crate) fn project_toolchain(dir: &Path) -> Option<(PathBuf, String)> {
    dir.ancestors().flat_map(|d| [d.join("rust-toolchain"), d.join("rust-toolchain.toml")]).find_map(|file| {
        let text = fs::read_to_string(&file).ok()?;
        let channel = match toml_edit::Document::parse(text.as_str()) {
            Ok(doc) => {
                let get = |key| doc.get("toolchain").and_then(|t| t.get(key)).and_then(|v| v.as_str()).map(str::to_owned);
                get("channel").or_else(|| get("path"))?
            }
            // The old format: just the name.
            Err(_) => text.lines().next()?.trim().to_owned(),
        };
        Some((file, channel))
    })
}

fn rustup_default_toolchain(rustup_home: &Path) -> Option<String> {
    let text = fs::read_to_string(rustup_home.join("settings.toml")).ok()?;
    let doc = toml_edit::Document::parse(text.as_str()).ok()?;
    doc.get("default_toolchain")?.as_str().map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned)
}

/// The toolchain to build with: `+name` if given, else the active project's
/// or rustup default's when a plugin matches it, else the one a plugin was
/// installed for, else nightly, else whatever rustup picks here.
pub(crate) fn find_toolchain(explicit: Option<&str>) -> Result<Toolchain, String> {
    find_toolchain_in(explicit, &std::env::current_dir().unwrap_or_default())
}

fn find_toolchain_in(explicit: Option<&str>, dir: &Path) -> Result<Toolchain, String> {
    let plugins = find_plugins();
    let project = project_toolchain(dir).map(|(_, ch)| ch);
    find_toolchain_for(explicit, &plugins, project.as_deref())
}

pub(crate) fn rustup_home() -> PathBuf {
    std::env::var_os("RUSTUP_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".rustup"))
}

fn toolchain_from_env(rustup_home: &Path, plugins: &[PathBuf]) -> Option<String> {
    let name = std::env::var("RUSTUP_TOOLCHAIN").ok().filter(|name| !name.is_empty())?;
    if name.contains("nightly") {
        return Some(name);
    }
    let tc = toolchain_dirs(rustup_home, &name).iter().find_map(|dir| Toolchain::in_dir(dir, Source::Env))?;
    plugins.iter().any(|p| plugin_mismatch(p, &tc).is_none()).then_some(name)
}

/// Whether the environment names the toolchain, which may not work.
pub(crate) fn toolchain_chosen() -> bool {
    std::env::var_os("WHIZZLER_CARGO").is_some() || toolchain_from_env(&rustup_home(), &find_plugins()).is_some()
}

pub(crate) fn toolchain_installed(rustup_home: &Path, name: &str) -> bool {
    toolchain_dirs(rustup_home, name).iter().any(|dir| Toolchain::in_dir(dir, Source::Marker).is_some())
}

fn find_toolchain_for(explicit: Option<&str>, plugins: &[PathBuf], project_channel: Option<&str>) -> Result<Toolchain, String> {
    if let Some(cargo) = std::env::var_os("WHIZZLER_CARGO").map(PathBuf::from) {
        let rustc = std::env::var_os("WHIZZLER_RUSTC").map(PathBuf::from).unwrap_or_else(|| cargo.with_file_name(format!("rustc{}", std::env::consts::EXE_SUFFIX)));
        return Toolchain::new(cargo, rustc, Source::WhizzlerCargo).ok_or_else(|| "WHIZZLER_CARGO / WHIZZLER_RUSTC do not point to a working toolchain".to_string());
    }
    let home = rustup_home();
    // Like rustup itself, an explicit `+toolchain` wins, then RUSTUP_TOOLCHAIN.
    // Without this, a newer `nightly-<host>` directory installed next to a
    // pinned nightly would silently replace the rustc the plugin was built for.
    let from_env = toolchain_from_env(&home, plugins);
    let selected = explicit.map(|n| (n, Source::Argument)).or(from_env.as_deref().map(|n| (n, Source::Env)));
    find_rustup_toolchain(&home, selected, plugins, project_channel)
}

/// The directories rustup's toolchain `name` can have.
fn toolchain_dirs(rustup_home: &Path, name: &str) -> [PathBuf; 2] {
    [format!("{name}-{HOST_TARGET}"), name.to_string()].map(|dir| rustup_home.join("toolchains").join(dir))
}

/// What keeps the installed toolchain `name` from being used: the tool it
/// lacks. None if it works, or is not installed at all.
pub(crate) fn missing_tool(rustup_home: &Path, name: &str) -> Option<&'static str> {
    let dir = toolchain_dirs(rustup_home, name).into_iter().find(|dir| dir.is_dir())?;
    if rustc_version(&tool_in(&dir, "rustc")).is_none() {
        return Some("rustc");
    }
    (!cargo_works(&tool_in(&dir, "cargo"))).then_some("cargo")
}

fn find_rustup_toolchain(rustup_home: &Path, selected: Option<(&str, Source)>, plugins: &[PathBuf], project_channel: Option<&str>) -> Result<Toolchain, String> {
    let direct = |name: &str, source: Source| toolchain_dirs(rustup_home, name).iter().find_map(|dir| Toolchain::in_dir(dir, source));
    let via_rustup = |name: Option<&str>, source: Source| {
        let which = |tool: &str| {
            let mut c = Command::new(rustup_proxy_path("rustup"));
            c.args(["which", tool]);
            if let Some(n) = name {
                c.args(["--toolchain", n]);
            }
            let out = c.output().ok().filter(|o| o.status.success())?;
            Some(PathBuf::from(String::from_utf8(out.stdout).ok()?.trim()))
        };
        Toolchain::new(which("cargo")?, which("rustc")?, source)
    };
    if let Some((name, source)) = selected {
        return direct(name, source).or_else(|| via_rustup(Some(name), source)).ok_or_else(|| match missing_tool(rustup_home, name) {
            Some(tool) => format!("toolchain `{name}` has no working {tool}"),
            None => format!("toolchain `{name}` not found"),
        });
    }
    let matching_plugin = |tc: &Toolchain| plugins.iter().find(|p| plugin_mismatch(p, tc).is_none());
    // Project `rust-toolchain.toml` / `rust-toolchain` when one of our plugins
    // matches it (e.g. a nightly-2026-11-13 project when both stable and
    // nightly plugins are installed).
    if let Some(channel) = project_channel
        && let Some(tc) = direct(channel, Source::Project)
        && matching_plugin(&tc).is_some()
    {
        return Ok(tc);
    }
    // Rustup's default toolchain when one of our plugins matches it. If the
    // default is floating (`stable`/`nightly`) and the matching plugin's
    // pinned toolchain is also installed, prefer the pinned one so a
    // concurrent `rustup update` cannot shift it.
    if let Some(default) = rustup_default_toolchain(rustup_home)
        && let Some(tc) = direct(&default, Source::Default)
        && let Some(plugin) = matching_plugin(&tc)
    {
        let floating = matches!(tc.name().as_deref(), Some("stable" | "nightly" | "beta"));
        if floating
            && let Some(marker) = Marker::read(plugin)
            && marker.built_for(&tc)
            && let Some(pinned) = marker.toolchain.as_deref()
            && !matches!(pinned, "stable" | "nightly" | "beta")
            && let Some(pinned_tc) = direct(pinned, Source::Marker)
        {
            return Ok(pinned_tc);
        }
        return Ok(tc);
    }
    // Only if it is installed (no rustup, which would install it): the
    // plugin's rustc stays there when `rustup update` replaces `nightly`/`stable`.
    for plugin in plugins {
        let pinned = Marker::read(plugin).and_then(|m| m.toolchain);
        if let Some(tc) = pinned.and_then(|name| direct(&name, Source::Marker)) {
            return Ok(tc);
        }
    }
    let tc = direct("nightly", Source::Nightly).or_else(|| via_rustup(None, Source::Rustup));
    // A plugin without such a marker, or whose toolchain has another name now.
    if !plugins.is_empty() && tc.as_ref().is_none_or(|tc| matching_plugin(tc).is_none()) {
        for plugin in plugins {
            if let Some(tc) = plugin_driver(plugin).and_then(|driver| toolchain_with_driver(rustup_home, &driver)) {
                return Ok(tc);
            }
        }
    }
    tc.or_else(|| direct("stable", Source::Default))
        .ok_or_else(|| "no Rust toolchain found (is rustup installed?)".to_string())
}

/// The installed toolchain that has `driver`, under the name that lasts.
fn toolchain_with_driver(rustup_home: &Path, driver: &str) -> Option<Toolchain> {
    let mut dirs: Vec<PathBuf> = fs::read_dir(rustup_home.join("toolchains")).ok()?.flatten().map(|e| e.path()).collect();
    dirs.retain(|dir| has_driver(dir, driver));
    dirs.sort_by_key(|dir| {
        let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let pinned = name.starts_with("nightly-2") || name.as_bytes().first().is_some_and(u8::is_ascii_digit);
        (!pinned, name)
    });
    dirs.iter().find_map(|dir| Toolchain::in_dir(dir, Source::Plugin))
}

fn has_driver(sysroot: &Path, driver: &str) -> bool {
    // (The DLL is in `bin`.)
    ["lib", "bin"].iter().filter_map(|d| fs::read_dir(sysroot.join(d)).ok()).flat_map(|rd| rd.flatten())
        .any(|e| e.file_name().to_string_lossy().contains(driver))
}

/// The `DT_NEEDED` entries of a 64-bit little-endian ELF shared object
/// (Linux Arm64 and x64), the libraries the dynamic loader opens with it.
/// None: not such an ELF file, or a malformed one.
fn elf_needed(data: &[u8]) -> Option<Vec<&str>> {
    const PT_LOAD: u32 = 1;
    const PT_DYNAMIC: u32 = 2;
    const DT_NULL: u64 = 0;
    const DT_NEEDED: u64 = 1;
    const DT_STRTAB: u64 = 5;
    const DT_STRSZ: u64 = 10;
    // ELF magic, ELFCLASS64, ELFDATA2LSB.
    if data.get(..6)? != b"\x7fELF\x02\x01" {
        return None;
    }
    let u16_at = |at: usize| Some(u16::from_le_bytes(data.get(at..at.checked_add(2)?)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(data.get(at..at.checked_add(4)?)?.try_into().ok()?));
    let u64_at = |at: usize| Some(u64::from_le_bytes(data.get(at..at.checked_add(8)?)?.try_into().ok()?));
    let (phoff, phentsize, phnum) = (usize::try_from(u64_at(0x20)?).ok()?, usize::from(u16_at(0x36)?), usize::from(u16_at(0x38)?));
    if phentsize < 0x38 {
        return None;
    }
    let mut loads = Vec::new();
    let mut dynamic = None;
    for i in 0..phnum {
        let ph = phoff.checked_add(i.checked_mul(phentsize)?)?;
        let (offset, vaddr, filesz) = (
            u64_at(ph.checked_add(0x08)?)?,
            u64_at(ph.checked_add(0x10)?)?,
            u64_at(ph.checked_add(0x20)?)?,
        );
        match u32_at(ph)? {
            PT_LOAD => loads.push((vaddr, offset, filesz)),
            PT_DYNAMIC => dynamic = Some((offset, filesz)),
            _ => {}
        }
    }
    let (dyn_offset, dyn_size) = dynamic?;
    // `DT_STRTAB` is an address: where the segment that holds it is in the file.
    let file_offset = |addr: u64| {
        loads.iter().find(|&&(vaddr, _, size)| addr >= vaddr && addr - vaddr < size).and_then(|&(vaddr, offset, _)| {
            usize::try_from((addr - vaddr).checked_add(offset)?).ok()
        })
    };
    let (mut needed, mut strtab, mut strsz) = (Vec::new(), None, None);
    let start = usize::try_from(dyn_offset).ok()?;
    let dyn_end = start.checked_add(usize::try_from(dyn_size).ok()?)?;
    let mut entry = start;
    while entry.checked_add(16).is_some_and(|end| end <= dyn_end) {
        match (u64_at(entry)?, u64_at(entry + 8)?) {
            (DT_NULL, _) => break,
            (DT_NEEDED, name) => needed.push(name),
            (DT_STRTAB, addr) => strtab = Some(addr),
            (DT_STRSZ, sz) => strsz = Some(sz),
            _ => {}
        }
        entry += 16;
    }
    let strtab = file_offset(strtab?)?;
    let strtab_slice = match strsz {
        Some(sz) => data.get(strtab..strtab.checked_add(usize::try_from(sz).ok()?)?)?,
        None => data.get(strtab..)?,
    };
    needed.into_iter().map(|name| {
        let rest = strtab_slice.get(usize::try_from(name).ok()?..)?;
        std::str::from_utf8(&rest[..memchr::memchr(0, rest)?]).ok()
    }).collect()
}

/// `rustc_driver-<hash>` from the ELF plugin's `librustc_driver-<hash>.so`
/// dependency.
fn elf_plugin_driver(data: &[u8]) -> Option<String> {
    elf_needed(data)?.into_iter().find_map(|lib| {
        let driver = lib.strip_prefix("lib")?.strip_suffix(".so")?;
        let hash = driver.strip_prefix("rustc_driver-")?;
        (hash.len() >= 8 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| driver.to_owned())
    })
}

fn scan_plugin_driver(data: &[u8]) -> Option<String> {
    // An ELF plugin says exactly: its dynamic section (never fall back to a
    // raw byte scan on ELF files). Mach-O and PE: the name is near the start.
    if data.starts_with(b"\x7fELF") {
        return elf_plugin_driver(data);
    }
    const PREFIX: &[u8] = b"rustc_driver-";
    let find_in = |slice: &[u8]| {
        memchr::memmem::find_iter(slice, PREFIX).find_map(|at| {
            let hash = data[at + PREFIX.len()..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
            (hash >= 8).then(|| String::from_utf8_lossy(&data[at..at + PREFIX.len() + hash]).into_owned())
        })
    };
    // Mach-O LC_LOAD_DYLIB and ELF dynamic headers sit near the start of the
    // plugin; scan the first 64 KiB before scanning the entire ~10 MB image.
    let head = data.len().min(64 << 10);
    find_in(&data[..head]).or_else(|| if head < data.len() { find_in(data) } else { None })
}

fn plugin_meta_key(canon: &Path, md: &fs::Metadata) -> Option<String> {
    #[cfg(unix)]
    {
        let mut h = Sha256::new();
        h.field("whizzler-plugin-meta-v2");
        #[cfg(target_arch = "x86_64")]
        h.field("blake3");
        #[cfg(not(target_arch = "x86_64"))]
        h.field("sha256");
        h.field(canon.as_os_str().as_encoded_bytes());
        h.field(md.dev().to_string());
        h.field(md.ino().to_string());
        h.field(md.len().to_string());
        h.field(format!("{}:{}", md.mtime(), md.mtime_nsec()));
        h.field(format!("{}:{}", md.ctime(), md.ctime_nsec()));
        Some(h.hex())
    }
    #[cfg(not(unix))]
    {
        let _ = (canon, md);
        None
    }
}

fn valid_plugin_digest(digest: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        digest.strip_prefix("blake3-").is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
    }
}

fn compute_plugin_digest(data: &[u8]) -> String {
    #[cfg(target_arch = "x86_64")]
    {
        format!("blake3-{}", blake3::hash(data).to_hex())
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        crate::sha256::hex_of(data)
    }
}

type PluginInfoMap = HashMap<String, (Option<String>, String)>;

/// Returns `(rustc_driver_name, backend_digest)` for `plugin`, reading the
/// ~10 MB shared library at most once on a miss and zero times when the
/// plugin is settled and matches `$WHIZZLER_HOME/cache/plugin-meta-v1-*`.
fn plugin_info(plugin: &Path) -> std::io::Result<(Option<String>, String)> {
    static CACHE: Mutex<Option<PluginInfoMap>> = Mutex::new(None);
    let started = SystemTime::now();
    let canon = plugin.canonicalize().unwrap_or_else(|_| plugin.to_path_buf());
    let md = fs::metadata(&canon)?;
    let settled = store::settled(&md, started);
    let meta_key = if settled { plugin_meta_key(&canon, &md) } else { None };
    let cache_file = |key: &str| store::whizzler_home().join("cache").join(format!("plugin-meta-v1-{}", &key[..24.min(key.len())]));
    if let Some(ref key) = meta_key {
        if let Some(entry) = CACHE.lock().unwrap().as_ref().and_then(|m| m.get(key)).cloned() {
            return Ok(entry);
        }
        let cache_path = cache_file(key);
        if let Ok(text) = fs::read_to_string(&cache_path)
            && let Some(rest) = text.trim_end_matches('\n').strip_prefix("v1\t")
        {
            let mut parts = rest.split('\t');
            if let (Some(k), Some(digest), Some(driver), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
                && k == key
                && valid_plugin_digest(digest)
            {
                let driver = (!driver.is_empty()).then(|| driver.to_string());
                let digest = digest.to_string();
                CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key.clone(), (driver.clone(), digest.clone()));
                return Ok((driver, digest));
            }
        }
    }
    let data = fs::read(&canon)?;
    let driver = scan_plugin_driver(&data);
    let digest = compute_plugin_digest(&data);
    if let Some(key) = meta_key
        && fs::metadata(&canon).ok().and_then(|now| plugin_meta_key(&canon, &now)).as_deref() == Some(key.as_str())
    {
        CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(key.clone(), (driver.clone(), digest.clone()));
        let cache_path = cache_file(&key);
        let driver_str = driver.as_deref().unwrap_or("");
        if !driver_str.contains(['\t', '\n', '\r']) {
            let _ = crate::wrapper::write_artifact_record(&cache_path, &format!("v1\t{key}\t{digest}\t{driver_str}\n"));
        }
    }
    Ok((driver, digest))
}

/// The compiler library the plugin links against, `rustc_driver-<hash>`: the
/// hash is another one in every build of rustc.
fn plugin_driver(plugin: &Path) -> Option<String> {
    plugin_info(plugin).ok().and_then(|(driver, _)| driver)
}

/// Why `plugin` does not load into the rustc of `tc`: for builds and for
/// `whizzler doctor`. A marker that names this rustc is not enough, the plugin
/// may have been replaced under it.
pub(crate) fn plugin_mismatch(plugin: &Path, tc: &Toolchain) -> Option<String> {
    let line = |v: &str| v.lines().next().unwrap_or("?").to_string();
    let marker = Marker::read(plugin);
    if let Some(m) = &marker && !m.built_for(tc) {
        return Some(format!("the whizzler plugin was built for `{}`, not `{}`", line(&m.version), line(&tc.version)));
    }
    let driver = plugin_driver(plugin).filter(|driver| !tc.has_driver(driver))?;
    Some(match marker {
        Some(_) => format!("the whizzler plugin links against another rustc than its marker says ({driver})"),
        None => format!("the whizzler plugin was built for another rustc ({driver}) than `{}`", line(&tc.version)),
    })
}

/// Whether `plugin` links against this rustc, whatever the marker says.
/// None: the plugin does not say what it links against.
pub(crate) fn plugin_links_to(plugin: &Path, tc: &Toolchain) -> Option<bool> {
    plugin_driver(plugin).map(|driver| tc.has_driver(&driver))
}

/// All whizzler plugins in `$WHIZZLER_HOME/backend`: the top-level plugin plus any
/// per-toolchain subdirectories (`backend/<toolchain>/<PLUGIN>`), in
/// deterministic order.
fn installed_plugins(backend_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let top = backend_dir.join(PLUGIN);
    if top.is_file() {
        out.push(top);
    }
    if let Ok(rd) = fs::read_dir(backend_dir) {
        let mut subdirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        subdirs.sort();
        for dir in subdirs {
            let candidate = dir.join(PLUGIN);
            if candidate.is_file() {
                out.push(candidate);
            }
        }
    }
    out
}

/// Every discovered whizzler plugin, in priority order: `WHIZZLER_BACKEND` alone if
/// set, otherwise installed plugins under `$WHIZZLER_HOME/backend/` and any
/// plugin built next to the `whizzler` binary. An explicit `WHIZZLER_HOME` prefers
/// its installed plugins over a sibling next to `whizzler`.
pub(crate) fn find_plugins() -> Vec<PathBuf> {
    if let Some(p) = std::env::var_os("WHIZZLER_BACKEND").map(PathBuf::from) {
        return p.is_file().then_some(p).into_iter().collect();
    }
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.canonicalize().ok()).and_then(|e| e.parent().map(Path::to_path_buf));
    let sibling = exe_dir.map(|d| d.join(PLUGIN)).filter(|p| p.is_file());
    let installed = installed_plugins(&store::whizzler_home().join("backend"));
    let mut all = Vec::with_capacity(installed.len() + usize::from(sibling.is_some()));
    if std::env::var_os("WHIZZLER_HOME").is_some() {
        all.extend(installed);
        all.extend(sibling);
    } else {
        all.extend(sibling);
        all.extend(installed);
    }
    let mut seen = HashSet::new();
    all.retain(|p| seen.insert(p.canonicalize().unwrap_or_else(|_| p.clone())));
    all
}

/// The best whizzler plugin for `tc`: one whose marker and `rustc_driver-<hash>`
/// match `tc`, falling back to the primary installed plugin so callers can
/// report a clear mismatch.
pub(crate) fn find_plugin_for(tc: &Toolchain) -> Option<PathBuf> {
    let plugins = find_plugins();
    let matching: Vec<&PathBuf> = plugins.iter().filter(|p| plugin_mismatch(p, tc).is_none()).collect();
    if let Some(&with_marker) = matching.iter().find(|p| Marker::read(p).is_some()) {
        return Some(with_marker.clone());
    }
    if let Some(&matched) = matching.first() {
        return Some(matched.clone());
    }
    plugins.into_iter().next()
}

pub(crate) fn allow_untrusted_plugin() -> bool {
    std::env::var_os("WHIZZLER_ALLOW_UNTRUSTED_BACKEND").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Where the plugin at `path` really is (every symbolic link resolved), if
/// no other local user could replace it there; otherwise why. Each
/// component of the path, and of every link target met on the way, is
/// inspected in turn: the file and every directory it is reached through
/// must belong to this user or to root, and must not be writable by others:
/// by every user (a sticky directory like `/tmp` excepted, where only an
/// entry's owner can rename it) or by a group other users can be in (only
/// root's group and this user's private group are trusted). Anything that
/// cannot be inspected is untrusted. Load the returned path, not `path`: no
/// one else can change what it leads to.
#[cfg(unix)]
pub(crate) fn trusted_plugin(path: &Path) -> Result<PathBuf, String> {
    // SAFETY: neither call has preconditions or can fail.
    let euid = unsafe { libc::geteuid() };
    resolve_trusted(path, false, euid, &|gid| gid == 0)
        .map_err(|why| format!("the whizzler plugin is untrusted: {why}"))
}

#[cfg(not(unix))]
pub(crate) fn trusted_plugin(path: &Path) -> Result<PathBuf, String> {
    Ok(path.to_path_buf())
}

/// Why another local user could replace the plugin at `path`, or `None`
/// (see [`trusted_plugin`]).
pub(crate) fn untrusted_plugin(path: &Path) -> Option<String> {
    trusted_plugin(path).err()
}

/// Why another local user could change what is in the directory `dir`, or
/// the resolved trusted path (the rules of [`trusted_plugin`]).
#[cfg(unix)]
pub(crate) fn trusted_dir(dir: &Path) -> Result<PathBuf, String> {
    // SAFETY: as in `trusted_plugin`.
    let euid = unsafe { libc::geteuid() };
    resolve_trusted(dir, true, euid, &|gid| gid == 0)
}

#[cfg(not(unix))]
pub(crate) fn trusted_dir(dir: &Path) -> Result<PathBuf, String> {
    Ok(dir.to_path_buf())
}

/// Why another local user could change what is in the directory `dir`, or
/// `None` (the rules of [`trusted_plugin`]).
#[cfg(all(test, unix))]
pub(crate) fn untrusted_dir(dir: &Path) -> Option<String> {
    trusted_dir(dir).err()
}

/// [`trusted_plugin`] (`want_dir`: of a directory) for the user `euid`,
/// `trusted_group` saying which groups may write.
#[cfg(unix)]
fn resolve_trusted(path: &Path, want_dir: bool, euid: u32, trusted_group: &dyn Fn(u32) -> bool) -> Result<PathBuf, String> {
    use std::path::Component;
    let check = |p: &Path, md: &fs::Metadata| -> Result<(), String> {
        let mode = md.mode();
        let dir = md.is_dir();
        let sticky = dir && mode & 0o1000 != 0;
        let what = if dir { "the directory " } else { "" };
        if md.uid() != euid && md.uid() != 0 {
            Err(format!("{what}{} belongs to another user (uid {})", p.display(), md.uid()))
        } else if mode & 0o002 != 0 && !sticky {
            Err(format!("{what}{} is writable by every user (mode {:o})", p.display(), mode & 0o7777))
        } else if mode & 0o020 != 0 && !sticky && !trusted_group(md.gid()) {
            Err(format!("{what}{} is writable by group {}, which other users can be in (mode {:o})", p.display(), md.gid(), mode & 0o7777))
        } else {
            Ok(())
        }
    };
    let inspect = |p: &Path| fs::symlink_metadata(p).map_err(|e| format!("cannot inspect {}: {e}", p.display()));
    enum Part {
        Root,
        Up,
        Name(std::ffi::OsString),
    }
    // What is left to walk, next component last.
    let push = |todo: &mut Vec<Part>, p: &Path| {
        let parts: Vec<Part> = p.components().filter_map(|c| match c {
            Component::RootDir => Some(Part::Root),
            Component::ParentDir => Some(Part::Up),
            Component::Normal(name) => Some(Part::Name(name.to_os_string())),
            _ => None,
        }).collect();
        todo.extend(parts.into_iter().rev());
    };
    let abs = std::path::absolute(path).map_err(|e| format!("cannot inspect {}: {e}", path.display()))?;
    let mut todo = Vec::new();
    push(&mut todo, &abs);
    let mut resolved = PathBuf::from("/");
    let mut last = None;
    let mut links = 0;
    while let Some(part) = todo.pop() {
        match part {
            Part::Root => {
                resolved = PathBuf::from("/");
                let md = inspect(&resolved)?;
                check(&resolved, &md)?;
                last = Some(md);
            }
            // `resolved` has no links left: its parent was checked on the way.
            Part::Up => {
                resolved.pop();
                last = Some(inspect(&resolved)?);
            }
            Part::Name(name) => {
                let next = resolved.join(name);
                let md = inspect(&next)?;
                if md.file_type().is_symlink() {
                    // Even in a sticky directory, another user can create a
                    // symlink pointing anywhere; only trust links owned by
                    // this user or root.
                    if md.uid() != euid && md.uid() != 0 {
                        return Err(format!("symbolic link {} belongs to another user (uid {})", next.display(), md.uid()));
                    }
                    links += 1;
                    if links > 40 {
                        return Err(format!("too many symbolic links in {}", path.display()));
                    }
                    let target = fs::read_link(&next).map_err(|e| format!("cannot inspect {}: {e}", next.display()))?;
                    push(&mut todo, &target);
                    continue;
                }
                check(&next, &md)?;
                if !md.is_dir() && !todo.is_empty() {
                    return Err(format!("{} is not a directory", next.display()));
                }
                resolved = next;
                last = Some(md);
            }
        }
    }
    match last {
        Some(md) if md.is_dir() == want_dir && (want_dir || md.is_file()) => Ok(resolved),
        _ if want_dir => Err(format!("{} is not a directory", resolved.display())),
        _ => Err(format!("{} is not a regular file", resolved.display())),
    }
}

/// Digest of the backend plugin, cached by settled file metadata when possible.
fn backend_digest(plugin: &Path) -> std::io::Result<String> {
    plugin_info(plugin).map(|(_, digest)| digest)
}

pub(crate) fn version_marker(plugin: &Path) -> PathBuf {
    plugin.with_extension("rustc-version")
}

/// Where cargo looks for its configuration.
struct ConfigPlace {
    cwd: PathBuf,
    cargo_home: PathBuf,
    /// None: only `cargo_home`.
    start: Option<PathBuf>,
}

impl ConfigPlace {
    fn from_args(args: &CargoArgs) -> Result<ConfigPlace, String> {
        let mut cwd = std::env::current_dir().map_err(|e| e.to_string())?;
        if let Some(dir) = &args.config_args.directory {
            cwd = cwd.join(dir).canonicalize().map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let cargo_home = std::env::var_os("CARGO_HOME").map(|p| cwd.join(p)).unwrap_or_else(|| home().join(".cargo"));
        let start = if args.subcommand.as_deref() == Some("install") {
            // Registry installs ignore local config. Path installs start at the package.
            args.project.as_ref().map(|p| cwd.join(p).canonicalize()).transpose().map_err(|e| e.to_string())?
        } else {
            Some(cwd.clone())
        };
        Ok(ConfigPlace { cwd, cargo_home, start })
    }

    /// The directories that can have a configuration file, nearest first.
    fn dirs(&self) -> impl Iterator<Item = PathBuf> {
        self.start.iter().flat_map(|p| p.ancestors().map(|d| d.join(".cargo"))).chain(std::iter::once(self.cargo_home.clone()))
    }
}

/// As in cargo, `config` hides `config.toml`.
pub(crate) fn config_file(dir: &Path) -> PathBuf {
    let legacy = dir.join("config");
    if legacy.exists() { legacy } else { dir.join("config.toml") }
}

/// What `whizzler setup` writes next to the plugin: `rustc -vV` of the rustc it
/// was built for (the commit is in there), and rustup's name for that
/// toolchain as a last line, `toolchain: nightly-2026-11-13`. Older markers,
/// and those of a toolchain that is not rustup's, have no such line.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Marker {
    pub(crate) version: String,
    pub(crate) toolchain: Option<String>,
}

impl Marker {
    pub(crate) fn read(plugin: &Path) -> Option<Marker> {
        fs::read_to_string(version_marker(plugin)).ok().map(|text| Marker::parse(&text))
    }

    fn parse(text: &str) -> Marker {
        let name = |l: &str| l.strip_prefix("toolchain:").map(|n| n.trim().to_owned());
        Marker {
            version: text.lines().filter(|l| name(l).is_none()).flat_map(|l| [l, "\n"]).collect(),
            toolchain: text.lines().find_map(name).filter(|n| !n.is_empty()),
        }
    }

    fn to_text(&self) -> String {
        let mut text = format!("{}\n", self.version.trim_end());
        if let Some(name) = &self.toolchain {
            text += &format!("toolchain: {name}\n");
        }
        text
    }

    pub(crate) fn built_for(&self, tc: &Toolchain) -> bool {
        self.version.trim_end().lines().eq(tc.version.trim_end().lines())
    }
}

/// Cargo resolves config from its invocation directory, regardless of --manifest-path.
/// Read simple target settings in-process. Cargo handles merged arrays, includes
/// and --config overrides, which can themselves be paths or TOML expressions.
fn effective_targets(args: &CargoArgs, tc: &Toolchain) -> Result<Vec<String>, String> {
    if !args.targets.is_empty() {
        return Ok(args.targets.clone());
    }
    let place = ConfigPlace::from_args(args)?;
    let query = || query_targets(tc, &args.config_args, &place);
    if !args.config_args.overrides.is_empty() {
        return query();
    }

    let env_target = std::env::var_os("CARGO_BUILD_TARGET");
    match read_targets(place.dirs(), env_target.as_deref())? {
        Some(targets) => Ok(targets),
        None => query(),
    }
}

/// `None` leaves resolution to Cargo. A list may have more entries in a
/// lower-priority config, so finish walking the hierarchy before using it.
fn read_targets(dirs: impl Iterator<Item = PathBuf>, env_target: Option<&OsStr>) -> Result<Option<Vec<String>>, String> {
    let mut array_targets = None;
    for dir in dirs {
        let path = config_file(&dir);
        let data = match fs::read_to_string(&path) {
            Ok(data) => data,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) if array_targets.is_some() => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let doc = match toml_edit::Document::parse(data) {
            Ok(doc) => doc,
            Err(_) if array_targets.is_some() => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let target = doc.get("build").and_then(|b| b.get("target"));
        if array_targets.is_none() && let Some(target) = target.and_then(|t| t.as_str()) {
            return Ok(Some(vec![env_target.and_then(OsStr::to_str).unwrap_or(target).to_owned()]));
        }
        if doc.contains_key("include") {
            return Ok(None);
        }
        if let Some(target) = target {
            if array_targets.is_some() || env_target.is_some() {
                return Ok(None);
            }
            let Some(array) = target.as_array() else { return Ok(None) };
            let Some(values) = array.iter().map(|v| v.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>() else { return Ok(None) };
            array_targets = Some(values);
        }
    }
    let targets = array_targets.unwrap_or_else(|| env_target.and_then(OsStr::to_str).into_iter().map(str::to_owned).collect());
    Ok(Some(targets))
}

/// The value cargo itself gives `key`.
fn query_config(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace, key: &str) -> Result<Option<Json>, String> {
    config_output(tc, opts, place, key, "--format=json-value")?.map(|text| Json::parse(&text).ok_or_else(|| format!("expected JSON for Cargo {key}"))).transpose()
}

fn config_output(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace, key: &str, format: &str) -> Result<Option<String>, String> {
    let ConfigPlace { cwd, cargo_home, start } = place;
    let start = start.as_deref();
    let mut query = Command::new(&tc.cargo);
    query.current_dir(start.unwrap_or(Path::new("/"))).env("CARGO_HOME", cargo_home);
    if !tc.nightly() || crate::wrapper::rustc_bootstrap_disabled() {
        query.env("RUSTC_BOOTSTRAP", "1");
    }
    for flag in &opts.unstable {
        query.arg("-Z").arg(flag);
    }
    for value in &opts.overrides {
        // Cargo resolves --config paths relative to the invocation directory,
        // even when an install discovers config from a different directory.
        query.arg("--config");
        let path = cwd.join(value);
        if start != Some(cwd) && path.is_file() {
            query.arg(path);
        } else {
            query.arg(value);
        }
    }
    let output = query.args(["-Zunstable-options", "config", "get", key, format, "--color=never"])
        .output().map_err(|e| format!("querying Cargo {key}: {e}"))?;
    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        if err.lines().any(|l| l == format!("error: config value `{key}` is not set")) {
            return Ok(None);
        }
        return Err(format!("querying Cargo {key}: {}", err.trim()));
    }
    Ok(Some(String::from_utf8_lossy(&output.stdout).into_owned()))
}

fn query_targets(tc: &Toolchain, opts: &ConfigArgs, place: &ConfigPlace) -> Result<Vec<String>, String> {
    match query_config(tc, opts, place, "build.target")? {
        None => Ok(Vec::new()),
        Some(Json::Str(target)) => Ok(vec![target]),
        Some(Json::Arr(targets)) => targets.into_iter().map(|t| match t {
            Json::Str(target) => Ok(target),
            _ => Err("expected a string in Cargo build.target".into()),
        }).collect(),
        _ => Err("expected a string or array in Cargo build.target".into()),
    }
}

/// Why a build is LLVM's.
#[derive(Debug, PartialEq, Eq)]
enum Llvm {
    /// Nothing to generate.
    NoCode,
    /// The user asked for it, or the target is not one of whizzler's.
    Expected(String),
    /// The plugin is missing or not this rustc's: `whizzler doctor`.
    Broken(String),
}

impl From<String> for Llvm {
    fn from(why: String) -> Llvm {
        Llvm::Expected(why)
    }
}

/// Why a rustc whose host is `host` cannot load the plugin this `whizzler`
/// goes with: the plugin is built for the machine `whizzler` runs on.
pub(crate) fn host_mismatch(host: &str) -> Option<String> {
    if !crate::wrapper::host_supported(HOST_TARGET) {
        return Some(format!("the whizzler plugin does not run on {HOST_TARGET} hosts"));
    }
    (host != HOST_TARGET).then(|| format!("the whizzler plugin requires a {HOST_TARGET} host (host is {host})"))
}

/// The backend and effective target list for this build, or why LLVM is used.
fn choose_backend(args: &CargoArgs, kind: Kind, tc: &Toolchain) -> Result<(PathBuf, Vec<String>), Llvm> {
    if args.llvm {
        return Err(Llvm::Expected("--llvm".into()));
    }
    if crate::wrapper::rustc_bootstrap_disabled() {
        return Err(Llvm::Expected("RUSTC_BOOTSTRAP=-1 disables -Zcodegen-backend".into()));
    }
    match kind {
        Kind::Codegen | Kind::Tests => {}
        _ => return Err(Llvm::NoCode),
    }
    let toolchain = |why: String| if tc.source.chosen() { Llvm::Expected(why) } else { Llvm::Broken(why) };
    if let Some(why) = host_mismatch(tc.host()) {
        return Err(toolchain(why));
    }
    let mut targets = effective_targets(args, tc)?;
    for t in &mut targets {
        if t == "host-tuple" {
            *t = tc.host().to_owned();
        }
    }
    if let Some(t) = targets.iter().find(|t| !crate::wrapper::supported_target(t)) {
        return Err(Llvm::Expected(format!("the whizzler backend only targets {} (not {t})", WHIZZLER_TARGETS.join(", "))));
    }
    let plugin = find_plugin_for(tc).ok_or_else(|| Llvm::Broken("the whizzler plugin is missing".into()))?;
    // rustc runs the plugin's code: one that another user could have
    // replaced is not loaded unless the user says so. rustc gets the path
    // that was checked, with no link left in it that could be swapped.
    let checked = match trusted_plugin(&plugin) {
        Ok(checked) => checked,
        Err(why) => {
            if !allow_untrusted_plugin() {
                return Err(Llvm::Broken(format!("{why}: not loading it (set WHIZZLER_ALLOW_UNTRUSTED_BACKEND=1 to load it anyway)")));
            }
            eprintln!("whizzler: warning: {why}; loading it because WHIZZLER_ALLOW_UNTRUSTED_BACKEND is set");
            plugin.clone()
        }
    };
    // The plugin links against rustc's internals: it only loads into the
    // exact rustc it was built for.
    if let Some(why) = plugin_mismatch(&plugin, tc) {
        return Err(Llvm::Broken(why));
    }
    Ok((checked, targets))
}

/// `WHIZZLER_BUILD_STD=1`: the cargo arguments that also build the standard
/// library (`-Zbuild-std`) with the profile of the build, so that whizzler
/// compiles it too. The store shares it like any dependency: one build per
/// toolchain, target and set of flags, whatever the project.
///
/// Opt-in: measured on synbench and realworld, a whizzler-built std makes the
/// binary larger and slower than the toolchain's LLVM-built one today.
fn build_std_args(parsed: &CargoArgs, tc: &Toolchain, targets: &[String]) -> Result<Vec<String>, String> {
    if !tc.nightly() {
        return Err("requires a nightly toolchain".into());
    }
    if !matches!(parsed.subcommand.as_deref(), Some("build" | "b" | "run" | "r")) {
        return Err("only for `build` and `run`".into());
    }
    if parsed.cargo.iter().any(|a| a.starts_with("-Zbuild-std") || a == "build-std") {
        return Ok(parsed.cargo.clone());
    }
    let sysroot = tc.rustc.parent().and_then(Path::parent).unwrap_or(Path::new(""));
    if !sysroot.join("lib/rustlib/src/rust/library/std/Cargo.toml").exists() {
        return Err("the toolchain has no `rust-src` component (`rustup component add rust-src`)".into());
    }
    // WebAssembly only aborts: `panic_unwind` does not build there, and
    // cargo builds what the program needs from `std,panic_abort`. One
    // `-Zbuild-std` list serves every target of the build, so wasm32 next
    // to a native target (which needs `panic_unwind`) has none that fits.
    let all = || targets.iter().map(String::as_str).chain(targets.is_empty().then_some(tc.host()));
    let wasm = all().filter(|t| t.starts_with("wasm32")).count();
    if wasm != 0 && wasm != all().count() {
        return Err("wasm32 and native targets in one build (build them separately)".into());
    }
    let crates = if wasm != 0 { "std,panic_abort" } else { "std,panic_unwind,panic_abort" };
    let mut extra = vec![format!("-Zbuild-std={crates}")];
    if targets.is_empty() {
        // `-Zbuild-std` needs an explicit target: the binary goes to
        // `target/<triple>/<profile>` instead of `target/<profile>`.
        extra.push(format!("--target={}", tc.host()));
    }
    // After the subcommand, before the program's own arguments.
    let mut args = parsed.cargo.clone();
    let end = args.iter().position(|a| a == "--").unwrap_or(args.len());
    args.splice(end..end, extra);
    Ok(args)
}

/// The line that says a whole build is LLVM's because the installation is
/// broken.
fn broken_warning(why: &str) -> String {
    format!("whizzler: warning: {why}: compiling everything with LLVM (`whizzler doctor` says what is wrong, `whizzler setup` installs the plugin again)")
}

/// `__WHIZZLER_THREADS` (or `__WHIZZLER_LLVM_THREADS`) for this build: none,
/// rustc's default. `threads` is the mode's number, or `WHIZZLER_THREADS`'s when
/// that is set (`asked`). A build LLVM got by accident does not pay for the
/// parallel frontend too.
fn frontend_threads(threads: usize, asked: bool, broken: bool) -> Option<usize> {
    if broken && !asked { Some(1) } else { (threads > 1).then_some(threads) }
}

/// The line that says a crate is compiled with LLVM because the whizzler
/// backend failed on it: now (`earlier` false) or in a build before this
/// one. A panic of the plugin is named as such, with its message.
fn fallback_warning(krate: &str, reason: &str, earlier: bool) -> String {
    // A proc-macro compiled by whizzler (`--host-macros`) that rustc could
    // not load or run: it goes back to LLVM with its host libraries.
    if let Some(what) = reason.strip_prefix(crate::wrapper::HOST_REASON) {
        let what = format!("the proc-macro `{krate}`, compiled by the whizzler backend, {what}");
        return if earlier {
            format!("whizzler: warning: {what} in an earlier build: `{krate}` and the host libraries it links are compiled with LLVM")
        } else {
            format!("whizzler: warning: {what}: using LLVM for it and for the host libraries it links, and continuing the build")
        };
    }
    let what = match reason.strip_prefix(crate::wrapper::PANIC_REASON) {
        Some(p) => format!("the whizzler backend panicked on `{krate}` ({p})"),
        None => format!("the whizzler backend cannot compile `{krate}` yet ({reason})"),
    };
    if earlier {
        format!("whizzler: warning: {what} in an earlier build: `{krate}` is compiled with LLVM")
    } else {
        format!("whizzler: warning: {what}: using LLVM for that crate and continuing the build")
    }
}

fn cross_device_note(text: &str) -> Option<String> {
    let store = text
        .lines()
        .find_map(|line| line.strip_prefix("exdev\t"))
        .filter(|s| !s.is_empty())?;
    Some(format!(
        "whizzler: note: store ({store}) and target are on different filesystems; reflinks disabled — move store with 'whizzler store config set --project <path>'"
    ))
}

fn summarize_session_log(text: &str) -> Option<String> {
    let (mut hits, mut hit_bytes, mut hit_ms, mut misses, mut stored, mut copied) = (0u64, 0u64, 0u64, 0u64, 0u64, false);
    let (mut native_hits, mut native_misses) = (0u64, 0u64);
    for line in text.lines() {
        let mut fields = line.split('\t');
        let (Some(kind), Some(_), Some(bytes), Some(ms), Some(detail), None) =
            (fields.next(), fields.next(), fields.next(), fields.next(), fields.next(), fields.next())
        else { continue };
        match kind {
            "hit" => {
                hits += 1;
                hit_bytes += bytes.parse::<u64>().unwrap_or(0);
                hit_ms += ms.parse::<u64>().unwrap_or(0);
                copied |= detail == "copy";
            }
            "miss" => {
                misses += 1;
                stored += detail.starts_with("stored") as u64;
            }
            "cc-hit" => native_hits += 1,
            "cc-miss" => native_misses += 1,
            _ => {}
        }
    }
    if hits + misses == 0 {
        return None;
    }
    let how = if copied { "copied" } else { "cloned, no extra disk" };
    let mut s = format!("whizzler: {hits} unit{} from the store", if hits == 1 { "" } else { "s" });
    if hits > 0 {
        s += &format!(" ({} {how}; {:.1} s of rustc skipped)", format_bytes(hit_bytes), hit_ms as f64 / 1000.0);
    }
    s += &format!(", {misses} compiled ({stored} added to the store)");
    if native_hits + native_misses > 0 {
        s += &format!("; C/C++: {native_hits} objects reused, {native_misses} compiled");
    }
    Some(s)
}

/// Runs cargo for `args` (everything after `whizzler`). Returns the exit code.
pub fn cargo(args: &[String]) -> i32 {
    cargo_with_timings_log(args, None)
}

/// [`cargo`], with `WHIZZLER_TIMINGS_LOG` set to `timings_log` in the
/// environment of cargo (and so of every process it starts).
pub fn cargo_with_timings_log(args: &[String], timings_log: Option<&Path>) -> i32 {
    let mut parsed = parse_cargo_args(args);
    parsed.timings_log = timings_log.map(Path::to_path_buf);
    let kind = parsed.subcommand.as_deref().map_or(Kind::Plain, kind_of);
    if kind == Kind::Plain {
        // Nothing to accelerate: this is exactly `cargo <args>`.
        // (With every argument as given: `--llvm` may mean something to a
        // third-party subcommand.)
        let mut cmd = Command::new(rustup_proxy_path("cargo"));
        if let Some(log) = timings_log {
            cmd.env(crate::timings::ENV, log);
        }
        return cargo_exit_code(cmd.args(args).status());
    }
    if parsed.subcommand.as_deref() == Some("install") {
        // `install --path`: the project's release build, and a copy.
        if let Some(code) = crate::install::run(&parsed) {
            return code;
        }
    }
    run_cargo(&parsed, kind, false).code
}

/// What a cargo run left behind.
pub struct CargoRun {
    pub code: i32,
    /// cargo's standard output, when it was captured.
    pub stdout: String,
    /// `rustc -vV` of the toolchain that compiled.
    pub rustc_version: String,
}

/// Settings added by the wrapper are invisible to Cargo's command-line
/// fingerprint. The wrapper records this digest as an environment dependency
/// in every successful compilation's dep-info, including store hits.
fn compilation_config<'a>(
    inherited: impl Iterator<Item = (OsString, OsString)>,
    overrides: impl Iterator<Item = (&'a OsStr, Option<&'a OsStr>)>,
) -> String {
    // Not `__WHIZZLER_THREADS`: what rustc compiles with another number of
    // front-end threads is as good (the option is UNTRACKED there), and the
    // power mode sets it. A laptop that is unplugged does not build
    // everything again.
    const SETTINGS: &[&str] = &["__WHIZZLER_BACKEND_ID", "__WHIZZLER_UNWIND", "__WHIZZLER_CROSS"];
    // Only hashed when the option is on: the id of a build without it is
    // what it always was.
    const OPTIONS: &[&str] = &["__WHIZZLER_HOST_MACROS", "__WHIZZLER_RELOCATE", "__WHIZZLER_FORCE_UNWIND"];
    let codegen = |name: &str| {
        (name.starts_with("WHIZZLER_") || name.ends_with("_DEPLOYMENT_TARGET")) && crate::wrapper::tracks_env(name)
    };
    let keep = |name: &str| SETTINGS.contains(&name) || OPTIONS.contains(&name) || codegen(name);
    let mut vars: BTreeMap<String, OsString> = inherited.filter_map(|(name, value)| {
        let name = name.into_string().ok().filter(|name| keep(name))?;
        Some((name, value))
    }).collect();
    for (name, value) in overrides {
        let Some(name) = name.to_str().filter(|name| keep(name)) else { continue };
        if let Some(value) = value {
            vars.insert(name.to_owned(), value.to_owned());
        } else {
            vars.remove(name);
        }
    }
    let mut h = Sha256::new();
    h.field("whizzler-cargo-config-v3");
    for &name in SETTINGS {
        h.field(name);
        h.field(vars.get(name).and_then(|v| v.to_str()).unwrap_or_default());
    }
    for &name in OPTIONS {
        if let Some(value) = vars.get(name).and_then(|v| v.to_str()) {
            h.field(name);
            h.field(value);
        }
    }
    for (name, value) in vars {
        if codegen(&name) && let Some(value) = value.to_str() {
            h.field(name);
            h.field(value);
        }
    }
    h.hex()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RlibRoots {
    Library,
    Examples,
    LibraryAndExamples,
}

/// Fast check of whether a single package manifest unambiguously publishes an
/// rlib/lib target without invoking `cargo metadata`.
fn manifest_package_publishes_rlib(pkg_dir: &Path, doc: &toml_edit::Document<String>) -> Option<bool> {
    let pkg = doc.get("package")?.as_table()?;
    if let Some(lib) = doc.get("lib") {
        let lib = lib.as_table()?;
        if lib.get("required-features").is_some() {
            return None;
        }
        if lib.get("proc-macro").and_then(|v| v.as_bool()) == Some(true) {
            return Some(false);
        }
        let crate_types = lib.get("crate-type").or_else(|| lib.get("crate_type"));
        return match crate_types {
            None => Some(true),
            Some(item) => {
                let arr = item.as_array()?;
                let mut publishes = false;
                for v in arr {
                    let s = v.as_str()?;
                    if s == "lib" || s == "rlib" {
                        publishes = true;
                    }
                }
                Some(publishes)
            }
        };
    }
    let autolib = pkg.get("autolib").and_then(|v| v.as_bool()) != Some(false);
    Some(autolib && pkg_dir.join("src/lib.rs").is_file())
}

/// Fast local check for common `[lib]` and `--workspace` / virtual-workspace
/// manifests to avoid spawning `cargo metadata --no-deps --offline` (~19 ms).
/// Returns `None` whenever the manifest uses features, excludes, or globs that
/// Cargo itself should resolve.
fn fast_workspace_rlib_selection(dir: &Path, workspace: bool) -> Option<bool> {
    let doc = read_manifest(dir)?;
    let ws = doc.get("workspace").and_then(|w| w.as_table());
    if let Some(exclude) = ws.and_then(|w| w.get("exclude"))
        && !exclude.as_array()?.is_empty()
    {
        return None;
    }
    if !workspace && doc.get("package").is_some() && ws.is_none_or(|w| w.get("default-members").is_none()) {
        return manifest_package_publishes_rlib(dir, &doc);
    }
    let ws = ws?;
    if !workspace && (doc.get("package").is_some() || ws.get("default-members").is_some()) {
        return None;
    }
    let members = ws.get("members")?.as_array()?;
    for item in members {
        let pat = item.as_str()?.trim_end_matches('/');
        if !pat.contains(['*', '?', '[']) {
            let mdir = dir.join(pat);
            if let Some(mdoc) = read_manifest(&mdir)
                && manifest_package_publishes_rlib(&mdir, &mdoc) == Some(true)
            {
                return Some(true);
            }
        } else if let Some(prefix) = pat.strip_suffix("/*")
            && !prefix.contains(['*', '?', '['])
            && let Ok(entries) = fs::read_dir(dir.join(prefix))
        {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() || entry.file_name().to_str().is_none() {
                    continue;
                }
                if let Some(mdoc) = read_manifest(&path)
                    && manifest_package_publishes_rlib(&path, &mdoc) == Some(true)
                {
                    return Some(true);
                }
            }
        }
    }
    None
}

/// Cargo's local metadata already contains the selected workspace's packages,
/// default members and target kinds. Asking for --no-deps leaves registry
/// access, lockfile resolution and downloads to the actual build.
fn workspace_rlib_selection(tc: &Toolchain, dir: &Path, overrides: &[String], workspace: bool, packages: &[&str], roots: RlibRoots) -> Option<bool> {
    if workspace && !packages.is_empty() {
        return None;
    }
    if overrides.is_empty() && packages.is_empty() && roots == RlibRoots::Library
        && let Some(publishes) = fast_workspace_rlib_selection(dir, workspace)
    {
        return Some(publishes);
    }
    let metadata = workspace_metadata(tc, &dir.join("Cargo.toml"), overrides).ok()?;
    metadata_publishes_rlib(&metadata, workspace, packages, roots)
}

pub(crate) fn workspace_metadata(tc: &Toolchain, manifest: &Path, overrides: &[String]) -> Result<serde_json::Value, String> {
    let mut query = Command::new(&tc.cargo);
    for value in overrides {
        query.arg("--config").arg(value);
    }
    let output = query.env("RUSTC", &tc.rustc)
        .args(["metadata", "--format-version=1", "--no-deps", "--offline", "--manifest-path"])
        .arg(manifest).output().map_err(|e| format!("cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!("cargo metadata: {}", String::from_utf8_lossy(&output.stderr).trim()));
    }
    serde_json::from_slice(&output.stdout).map_err(|e| format!("cargo metadata: {e}"))
}

fn metadata_publishes_rlib(metadata: &serde_json::Value, workspace: bool, packages: &[&str], roots: RlibRoots) -> Option<bool> {
    let defaults = metadata["workspace_default_members"].as_array()?;
    let defaults: HashSet<_> = if !workspace && packages.is_empty() {
        defaults.iter().filter_map(|id| id.as_str()).collect()
    } else {
        HashSet::new()
    };
    let packages: HashSet<_> = packages.iter().copied().collect();
    let mut matched = HashSet::new();
    let mut publishes = false;
    for package in metadata["packages"].as_array()? {
        let name = package["name"].as_str()?;
        if !packages.is_empty() {
            if !packages.contains(&name) {
                continue;
            }
            matched.insert(name);
        } else if !workspace && !package["id"].as_str().is_some_and(|id| defaults.contains(id)) {
            continue;
        }
        for target in package["targets"].as_array()? {
            let kinds = target["kind"].as_array()?;
            if roots != RlibRoots::Library && kinds.iter().any(|k| k == "example")
                && target["crate_types"].as_array()?.iter().any(|ty| ty == "lib" || ty == "rlib")
            {
                // Cargo resolves example names, globs and required features.
                return None;
            }
            if roots != RlibRoots::Examples && kinds.iter().any(|k| k == "lib" || k == "rlib") {
                if target.get("required-features").is_some_and(|f| f.as_array().is_none_or(|a| !a.is_empty())) {
                    return None;
                }
                publishes = true;
            }
        }
    }
    // Globs, package IDs and non-workspace packages need Cargo's full selector.
    (packages.len() == matched.len()).then_some(publishes)
}

/// Decide simple root selections from the local manifest. A unit-graph
/// query would resolve the registry and download packages before the actual
/// build, even when its only question is whether src/lib.rs is a root.
fn local_rlib_selection(args: &[String], dir: &Path, manifest: Option<&toml_edit::Document<String>>, workspace_selection: impl FnOnce(bool, &[&str], RlibRoots) -> Option<bool>) -> Option<bool> {
    let mut args = args.iter().map(String::as_str);
    let mut executable_roots = false;
    let mut examples = false;
    let mut configured = false;
    let mut lib = false;
    let mut packages = Vec::new();
    let mut workspace = false;
    while let Some(arg) = args.next() {
        let (flag, inline) = arg.split_once('=').map_or((arg, None), |(k, v)| (k, Some(v)));
        let mut value = || inline.or_else(|| args.next());
        match flag {
            "build" | "b" | "--release" | "-r" | "--locked" | "--offline" | "--frozen" | "--quiet" | "-q"
            | "--all-features" | "--no-default-features" | "--verbose" | "-v" | "-vv"
            | "--keep-going" | "--ignore-rust-version" | "--timings" | "--future-incompat-report" if inline.is_none() => {}
            "--target" | "--target-dir" | "--jobs" | "-j" | "--features" | "-F" | "--profile" | "--message-format" | "--color"
                if value().is_some() => {}
            "--manifest-path" if Path::new(value()?).file_name()? == "Cargo.toml" => {}
            "--config" if value().is_some() => configured = true,
            // Cargo builds test and bench roots in test mode (including the
            // library harness). None publishes a standalone library.
            "--bins" | "--tests" | "--benches" if inline.is_none() => executable_roots = true,
            "--bin" | "--test" | "--bench" if value().is_some() => executable_roots = true,
            "--lib" if inline.is_none() => lib = true,
            "--examples" if inline.is_none() => examples = true,
            "--example" if value().is_some() => examples = true,
            "--all-targets" if inline.is_none() => { lib = true; examples = true; }
            "-p" | "--package" => packages.push(value()?),
            "--workspace" | "--all" if inline.is_none() => workspace = true,
            _ if arg.starts_with("-j") && arg.len() > 2 && arg[2..].bytes().all(|c| c.is_ascii_digit()) => {}
            // Short flags with an attached value, as Cargo accepts them.
            _ if arg.starts_with("-p") && arg.len() > 2 => packages.push(&arg[2..]),
            _ if arg.starts_with("-F") && arg.len() > 2 => {}
            _ => return None,
        }
    }
    if examples {
        let roots = if lib { RlibRoots::LibraryAndExamples } else { RlibRoots::Examples };
        return workspace_selection(workspace, &packages, roots);
    }
    if executable_roots && !lib {
        return Some(false);
    }
    // A command-line config can change Cargo's workspace interpretation.
    // Let Cargo read it from the original invocation directory.
    if configured || workspace || !packages.is_empty() {
        return workspace_selection(workspace, &packages, RlibRoots::Library);
    }
    let doc = manifest?;
    let package = doc.get("package").and_then(|p| p.as_table());
    if package.is_none() || doc.contains_key("lib") || doc.get("workspace").is_some_and(|w| w.get("default-members").is_some()) {
        return workspace_selection(false, &[], RlibRoots::Library);
    }
    let package = package?;
    let implicit = package.get("autolib").and_then(|v| v.as_bool()) != Some(false) && dir.join("src/lib.rs").is_file();
    Some(implicit)
}

/// Cargo can publish an rlib for use by plain rustc. Its whole dependency
/// closure needs native objects, including when Cargo reuses a dependency
/// from a previous executable build. Ask Cargo which targets it selected:
/// a workspace's default members and explicit package/target selectors can
/// both change the answer without changing any compiler arguments.
fn publishes_rlib(parsed: &CargoArgs, toolchain: &Toolchain, dir: &Path, manifest: Option<&toml_edit::Document<String>>) -> bool {
    match parsed.subcommand.as_deref() {
        Some("rustc") => return true, // arbitrary trailing rustc arguments
        Some("b" | "build") => {}
        _ => return false,
    }
    if let Some(publishes) = local_rlib_selection(&parsed.cargo, dir, manifest, |all, names, roots| workspace_rlib_selection(toolchain, dir, &parsed.config_args.overrides, all, names, roots)) {
        return publishes;
    }
    let mut query = Command::new(&toolchain.cargo);
    if !toolchain.nightly() {
        query.env("RUSTC_BOOTSTRAP", "1");
    }
    let graph = query.env("RUSTC", &toolchain.rustc).args(&parsed.cargo).args(["-Zunstable-options", "--unit-graph"]).output();
    let roots_publish = || -> Option<bool> {
        let output = graph.ok()?;
        if !output.status.success() {
            return None;
        }
        let graph: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
        let units = graph["units"].as_array()?;
        for index in graph["roots"].as_array()? {
            let unit = units.get(usize::try_from(index.as_u64()?).ok()?)?;
            if unit["mode"].as_str()? == "build" && unit["target"]["crate_types"].as_array()?.iter().any(|ty| ty == "lib" || ty == "rlib") {
                return Some(true);
            }
        }
        Some(false)
    };
    roots_publish().unwrap_or(true)
}

/// Where it is noted that the builds of the current directory with this
/// plugin have a unit LLVM links, and keep the native code of their
/// libraries (`WHIZZLER_LAZY_LIBS=0`).
fn eager_note_path(cmd: &Command, store_root: &Path) -> Option<PathBuf> {
    let backend = cmd.get_envs().find(|(k, _)| *k == "__WHIZZLER_BACKEND_ID")?.1?.to_owned();
    let cwd = std::env::current_dir().ok()?;
    let mut h = Sha256::new();
    h.field("whizzler-eager-libs");
    h.field(backend.to_string_lossy().as_bytes());
    h.field(cwd.to_string_lossy().as_bytes());
    Some(store_root.join("v1/eager").join(h.hex()))
}

/// The configuration id of the build `cmd` runs: from the effective
/// settings, such as the automatic WHIZZLER_LTO value, rather than just the
/// environment that launched this process.
fn config_id(cmd: &Command) -> String {
    compilation_config(std::env::vars_os(), cmd.get_envs())
}


/// A fresh private directory for one build's session, and the log in it.
/// The log's siblings (`wrapper::link_tools_file`, `wrapper::memo_dir`,
/// `delta_fallback_file`) are named after it, so they land in the same
/// directory.
fn private_session() -> Option<(crate::private_tmp::PrivateDir, PathBuf)> {
    let dir = crate::private_tmp::PrivateDir::new("session").ok()?;
    let log = dir.path().join("session.log");
    Some((dir, log))
}

/// The session log's sibling `patch_link.rs` leaves when a delta patch
/// could not be applied: it deleted the `.rlib`s the delta stood in for and
/// failed the link, and cargo is run once more with `WHIZZLER_DELTA=0`.
pub(crate) fn delta_fallback_file(session: &Path) -> PathBuf {
    session.with_extension("delta-fallback")
}

/// Whether the build failed on a delta patch that fell back (see
/// `delta_fallback_file`); takes the marker.
fn take_delta_fallback(session: Option<&Path>, status: &std::io::Result<std::process::ExitStatus>) -> bool {
    if status.as_ref().is_ok_and(|s| s.success()) {
        return false;
    }
    let Some(marker) = session.map(delta_fallback_file).filter(|m| m.is_file()) else {
        return false;
    };
    let _ = fs::remove_file(marker);
    true
}

/// Runs the cargo command `parsed` with the backend, the store and the
/// parallel frontend set up. A path install builds only its selected
/// binaries and consumes Cargo's JSON artifact messages.
pub fn run_cargo(parsed: &CargoArgs, kind: Kind, install_bins: bool) -> CargoRun {
    let note = |msg: &str| {
        if !parsed.quiet {
            eprintln!("whizzler: {msg}");
        }
    };
    let cwd = invocation_dir(parsed);
    let project_dir = parsed.project.as_ref().map_or_else(|| cwd.clone(), |p| cwd.join(p));
    let store_root = Store::resolve_root(&project_dir).path;
    let tc = match find_toolchain_in(parsed.toolchain.as_deref(), &cwd) {
        Ok(tc) => tc,
        Err(e) => {
            eprintln!("whizzler: {e}");
            return CargoRun { code: 101, stdout: String::new(), rustc_version: String::new() };
        }
    };
    let (budget, jobs) = match power_plan(parsed, &tc) {
        Ok(plan) => plan,
        Err(e) => {
            eprintln!("whizzler: {e}");
            return CargoRun { code: 101, stdout: String::new(), rustc_version: String::new() };
        }
    };
    // The session log, its link-tool answers and memos live in a fresh
    // private directory: a predictable name in a shared `/tmp` could be a
    // symlink planted by another user (see `private_tmp`).
    let session_dir = private_session();
    let session_path = session_dir.as_ref().map(|(_, log)| log.clone());
    let link_tools = session_path.as_deref().map_or(LinkTools(None), LinkTools::find);
    #[cfg(not(windows))]
    let session = session_path.as_deref();
    let read_log = || session.and_then(|path| fs::read_to_string(path).ok()).unwrap_or_default();
    let mut cmd = Command::new(&tc.cargo);
    if let Some(log) = &parsed.timings_log {
        cmd.env(crate::timings::ENV, log);
    }
    let mut cargo_args = parsed.cargo.clone();
    // Run the toolchain's binaries directly: no rustup proxy in front of
    // each of the hundreds of rustc processes.
    let bin = tc.rustc.parent().unwrap_or(Path::new(""));
    cmd.env("RUSTC", &tc.rustc);
    let rustdoc = bin.join(format!("rustdoc{}", std::env::consts::EXE_SUFFIX));
    cmd.env_remove("__WHIZZLER_RUSTDOC").env_remove("__WHIZZLER_RUSTDOC_BACKEND_FLAG");
    if rustdoc.exists() {
        cmd.env("RUSTDOC", &rustdoc);
    }
    if let Some(name) = bin.parent().and_then(|t| t.file_name()) {
        cmd.env("RUSTUP_TOOLCHAIN", name);
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    let path = std::env::join_paths(std::iter::once(bin.to_path_buf()).chain(std::env::split_paths(&path))).unwrap_or(path);
    #[cfg(windows)]
    cmd.env("PATH", path);
    #[cfg(unix)]
    crate::native_cache::configure(&mut cmd, path, parsed.no_store);
    if let Some(lib) = bin.parent().map(|t| t.join("lib")) {
        let old = std::env::var("DYLD_FALLBACK_LIBRARY_PATH").ok().filter(|v| !v.is_empty());
        let old = old.unwrap_or_else(|| format!("{}/lib:/usr/local/lib:/usr/lib", home().display()));
        cmd.env("DYLD_FALLBACK_LIBRARY_PATH", format!("{}:{old}", lib.display()));
    }

    // `install <crate>` (from a registry or a git repository): cargo builds
    // in a temporary directory it does not mark as a target directory,
    // which the wrapper needs to find to use the store. Give it one.
    let elsewhere = parsed.subcommand.as_deref() == Some("install") && parsed.project.is_none();
    let mut temp_target: Option<crate::private_tmp::PrivateDir> = None;
    let has_target_dir = || ["CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"].iter().any(|v| std::env::var_os(v).is_some())
        || parsed.cargo.iter().any(|a| a.starts_with("--target-dir") || a == "--list")
        || cargo_config_mentions_from(&cwd, &["target-dir", "build-dir"]);
    if elsewhere && !has_target_dir() {
        // Private and fresh: another user cannot pre-create it and swap
        // the binaries cargo is about to install.
        match crate::private_tmp::PrivateDir::new("install") {
            Ok(dir) => {
                cmd.env("CARGO_TARGET_DIR", dir.path());
                temp_target = Some(dir);
            }
            Err(e) => note(&format!("no private temporary target directory ({e}); cargo picks its own")),
        }
    }

    let mut rustc_id = Sha256::new();
    rustc_id.field(&tc.version);
    rustc_id.field(tc.rustc.as_os_str().as_encoded_bytes());
    let rustc_id = rustc_id.hex();
    cmd.env("__WHIZZLER_RUSTC_ID", &rustc_id);
    cmd.env("__WHIZZLER_HOST", tc.host());
    cmd.env("__WHIZZLER_RUSTC_COMMIT", tc.version.lines().find_map(|l| l.strip_prefix("commit-hash: ")).unwrap_or(""));
    cmd.env_remove("__WHIZZLER_CROSS").env_remove("__WHIZZLER_FORCE_UNWIND");
    // `--host-macros` / `WHIZZLER_HOST_MACROS=1`: proc-macros and host
    // libraries through whizzler too (see `wrapper.rs`, "Host code"). The
    // wrapper is told with `__WHIZZLER_HOST_MACROS`; the variable itself is
    // the front-end's, and the plugin never sees it.
    let host_macros = parsed.host_macros || std::env::var("WHIZZLER_HOST_MACROS").is_ok_and(|v| !v.is_empty() && v != "0");
    cmd.env_remove("WHIZZLER_HOST_MACROS").env_remove("__WHIZZLER_HOST_MACROS");
    // The store, the compiler and the plugin whose host code can go back
    // to LLVM during the build (`wrapper::host_generation`).
    let mut host_state = None;
    let mut broken = false;
    match choose_backend(parsed, kind, &tc) {
        Ok((plugin, targets)) => {
            // Cargo omits --target for build scripts and their host dependencies.
            if targets.iter().any(|t| t != tc.host()) {
                cmd.env("__WHIZZLER_CROSS", "1");
            }
            // The panic strategy stays what cargo makes it (unwinding by
            // default, and always for tests and benches). The wrapper only
            // needs to know which it is: in a `panic = "abort"` build, the
            // units that still unwind are host code and stay on LLVM.
            let var = format!("CARGO_PROFILE_{}_PANIC", parsed.profile.to_uppercase().replace('-', "_"));
            let mut dir = cwd.clone();
            if let Some(project) = &parsed.project {
                dir = dir.join(project);
            }
            // `install <crate>` builds a package from the registry or a git
            // repository: the manifest here says nothing about its profile.
            let project = (!elsewhere).then(|| read_manifest(&dir)).flatten();
            let manifest = (!elsewhere).then(|| workspace_manifest(&dir, project.as_ref())).flatten();
            let profile = profile_settings(manifest.as_deref(), &parsed.profile);
            let configured = std::env::var(&var).ok();
            let panic = configured.as_deref().or(profile.panic).unwrap_or("unwind");
            // The whizzler backend has no LTO. Left on, the crate that links
            // would go to LLVM and find no bitcode in its dependencies.
            let prefix = var.strip_suffix("_PANIC").unwrap_or(&var);
            let configured_lto = std::env::var(format!("{prefix}_LTO")).ok();
            let lto = configured_lto.as_deref().or(profile.lto);
            // The profile's LTO becomes whizzler's whole-program mode
            // (`WHIZZLER_LTO=1`): rustc itself is told nothing, and the
            // executable links its dependencies' whizzler IR. A release
            // profile that does not mention LTO gets the mode too
            // (`WHIZZLER_LTO=auto`: not for test harnesses, and without a
            // warning when a dependency has no IR); one that sets
            // `lto = false` or "off" does not, nor `lto = "thin"`: whizzler
            // has no thin LTO, and the whole program is one module its
            // backend optimizes on one thread (150s for whizzle-desktop's
            // executable), the opposite of what "thin" asks for. Each crate
            // is still optimized whole. `WHIZZLER_LTO` set by the user
            // decides either way (`WHIZZLER_LTO=0`: off).
            let dev_lazy = parsed.dev_lazy || std::env::var("WHIZZLER_DEV_LAZY").is_ok_and(|v| !v.is_empty() && v != "0");
            if dev_lazy {
                cmd.env("WHIZZLER_DEV_LAZY", "1");
            }
            if std::env::var_os("WHIZZLER_LTO").is_none() {
                match lto {
                    Some("false" | "off" | "thin") => {}
                    Some(_) => {
                        cmd.env("WHIZZLER_LTO", "1");
                    }
                    None if profile.release || dev_lazy => {
                        cmd.env("WHIZZLER_LTO", "auto");
                    }
                    None => {}
                }
            }
            // `false` is cargo's default: no `-C lto` flag, the same
            // command lines (and store keys) as a profile that does not
            // mention LTO. Not "off": `-C lto=off` changes what rustc
            // inlines across a crate's codegen units, and costs run time.
            if lto != Some("off") {
                cmd.env(format!("{prefix}_LTO"), "false");
                if kind == Kind::Tests {
                    cmd.env("CARGO_PROFILE_TEST_LTO", "false").env("CARGO_PROFILE_BENCH_LTO", "false");
                }
            }
            let lto_mode = cmd.get_envs().find(|(k, _)| *k == "WHIZZLER_LTO").and_then(|(_, v)| v.map(OsStr::to_owned)).or_else(|| std::env::var_os("WHIZZLER_LTO"));
            if lto_mode.as_deref() == Some(OsStr::new("auto"))
                && std::env::var_os("WHIZZLER_LAZY_LIBS").as_deref() != Some(OsStr::new("0"))
                && (targets.is_empty() || targets.iter().any(|t| t.contains("-apple-")))
                && !install_bins
                && publishes_rlib(parsed, &tc, &dir, project.as_ref()) {
                cmd.env("WHIZZLER_LAZY_LIBS", "0");
            }
            let msvc_target = targets.iter().map(String::as_str).chain(targets.is_empty().then_some(tc.host()))
                .any(|t| t == crate::wrapper::WINDOWS_MSVC);
            let wasm_target = targets.iter().any(|t| crate::wrapper::is_wasm32(t));
            if wasm_target && (panic != "abort" || kind == Kind::Tests) {
                note("wasm32 units without -Cpanic=abort use LLVM");
            }
            if msvc_target && !parsed.unwind && (panic != "abort" || kind == Kind::Tests) {
                note("x86_64-pc-windows-msvc unwinding is not supported by whizzler yet: pass -Cpanic=abort (or --unwind)");
            }
            if msvc_target && parsed.unwind {
                cmd.env("__WHIZZLER_FORCE_UNWIND", "1");
            }
            if panic != "abort" || kind == Kind::Tests || parsed.unwind {
                cmd.env("__WHIZZLER_UNWIND", "1");
            } else {
                cmd.env_remove("__WHIZZLER_UNWIND");
            }
            let hash = backend_digest(&plugin).unwrap_or_default();
            let backend_id = format!("whizzler:{hash}");
            cmd.env("__WHIZZLER_BACKEND", &plugin).env("__WHIZZLER_BACKEND_ID", &backend_id);
            if !tc.nightly() {
                cmd.env("__WHIZZLER_RUSTC_BOOTSTRAP", "1");
            } else {
                cmd.env_remove("__WHIZZLER_RUSTC_BOOTSTRAP");
            }
            // Host code is compiled for the machine that builds: the one
            // the plugin runs on (`choose_backend` checked the toolchain's).
            if host_macros && HOST_MACRO_HOST {
                let state = (store_root.clone(), rustc_id.clone(), backend_id);
                cmd.env("__WHIZZLER_HOST_MACROS", crate::wrapper::host_generation(&state.0, &state.1, &state.2));
                host_state = Some(state);
            } else if host_macros {
                note("--host-macros needs an Apple Arm64 or Linux (glibc, Arm64/x64) host: proc-macros and host libraries are compiled with LLVM");
            }
            // Doc tests: rustdoc compiles them itself, without the wrapper.
            if kind == Kind::Tests {
                let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
                let in_config = cargo_config_mentions_from(&cwd, &["rustdocflags"]);
                match doctest_flags(var("CARGO_ENCODED_RUSTDOCFLAGS").as_deref(), var("RUSTDOCFLAGS").as_deref(), in_config, &plugin.to_string_lossy()) {
                    Some((flags, added_backend)) => {
                        let mut forward_flags = true;
                        if added_backend && rustdoc.is_file() {
                            cmd.env("__WHIZZLER_RUSTDOC_BACKEND_FLAG", format!("-Zcodegen-backend={}", plugin.display()));
                        }
                        if added_backend && (wasm_target || (msvc_target && !parsed.unwind)) {
                            // LLVM doc tests need the native objects even
                            // when some libraries were built with panic=abort.
                            cmd.env("WHIZZLER_LAZY_LIBS", "0");
                            if rustdoc.is_file() && let Ok(exe) = std::env::current_exe() {
                                cmd.env("RUSTDOC", exe)
                                    .env("__WHIZZLER_RUSTDOC", &rustdoc);
                            } else {
                                note("cannot wrap rustdoc: doc tests are compiled with LLVM");
                                forward_flags = false;
                            }
                        }
                        // Another backend's doc tests link the libraries'
                        // own objects.
                        if !flags.split('\x1f').any(|f| f.strip_prefix("-Zcodegen-backend=") == Some(plugin.to_string_lossy().as_ref())) {
                            cmd.env("WHIZZLER_LAZY_LIBS", "0");
                        }
                        if forward_flags {
                            cmd.env("CARGO_ENCODED_RUSTDOCFLAGS", flags);
                        }
                    }
                    None => {
                        note("rustdocflags are set in a cargo config: doc tests are compiled with LLVM");
                        // They link the libraries' own objects.
                        cmd.env("WHIZZLER_LAZY_LIBS", "0");
                    }
                }
            }
            if !install_bins && std::env::var("WHIZZLER_BUILD_STD").is_ok_and(|v| !v.is_empty() && v != "0") {
                match build_std_args(parsed, &tc, &targets) {
                    Ok(args) => cargo_args = args,
                    Err(why) => note(&format!("WHIZZLER_BUILD_STD: {why}: linking the toolchain's std")),
                }
            }
        }
        Err(llvm) => {
            match &llvm {
                Llvm::NoCode => {}
                Llvm::Expected(why) => note(&format!("compiling with LLVM: {why}")),
                // Even with --quiet.
                Llvm::Broken(why) => {
                    eprintln!("{}", broken_warning(why));
                    broken = true;
                }
            }
            cmd.env_remove("__WHIZZLER_BACKEND").env_remove("__WHIZZLER_BACKEND_ID").env_remove("__WHIZZLER_RUSTC_BOOTSTRAP");
        }
    }
    if jobs.forward {
        // Right after the subcommand: what follows can be the program's.
        let at = parsed.subcommand_at + 1;
        cargo_args.splice(at..at, ["-j".to_string(), jobs.count.to_string()]);
    }
    cmd.args(&cargo_args);
    // Workspace crates are shared between checkouts (see `wrapper.rs`,
    // "Workspace crates"). Cargo's dev builds are incremental, and the
    // store takes none of those: the first build of a target directory has
    // no incremental cache to lose, so the wrapper does without one there.
    cmd.env_remove("__WHIZZLER_WORKSPACE_ROOT").env_remove("__WHIZZLER_COLD_TARGET").env_remove("__WHIZZLER_RELOCATE");
    let relocate = cfg!(unix) && !elsewhere && std::env::var("WHIZZLER_RELOCATE_WORKSPACE").map_or(true, |v| v != "0");
    if relocate {
        // What rustc writes depends on it: cargo must compile again when it
        // changes (see `compilation_config`).
        cmd.env("__WHIZZLER_RELOCATE", "1");
    }
    if relocate && !parsed.no_store {
        let start = parsed.project.as_ref().map_or_else(|| cwd.clone(), |p| cwd.join(p));
        if let Some(root) = workspace_root(&start) {
            let builds = matches!(parsed.subcommand.as_deref(), Some("build" | "b" | "run" | "r" | "test" | "t"));
            let chosen = ["CARGO_INCREMENTAL", "CARGO_BUILD_INCREMENTAL"].iter().any(|v| std::env::var_os(v).is_some());
            if builds && !chosen && cold_target(parsed, &cwd, &root) {
                cmd.env("__WHIZZLER_COLD_TARGET", "1");
            }
            cmd.env("__WHIZZLER_WORKSPACE_ROOT", root);
        }
    }
    // rustc's parallel frontend (nightly). Measured on cold release builds:
    // 19-26% less wall time for 13-24% more CPU with 4 threads, which is why
    // only `max` has 4 (see `power.rs`). rustc takes the extra threads from
    // its jobserver, so the machine is not oversubscribed.
    let asked = std::env::var("WHIZZLER_THREADS").is_ok_and(|v| !v.is_empty());
    let allow_nightly_flags = tc.nightly() && !crate::wrapper::rustc_bootstrap_disabled();
    for (name, threads) in [("__WHIZZLER_THREADS", budget.threads), ("__WHIZZLER_LLVM_THREADS", budget.llvm_threads)] {
        match frontend_threads(threads, asked, broken).filter(|_| allow_nightly_flags) {
            Some(threads) => cmd.env(name, threads.to_string()),
            None => cmd.env_remove(name),
        };
    }
    // Every build of the machine shares its cores. A number of jobs the user
    // asked for is theirs to have, if it is more than the mode's.
    let scheduled = if std::env::var("WHIZZLER_SCHEDULER").is_ok_and(|v| v == "0") {
        None
    } else {
        scheduler::Build::start(&store::whizzler_home().join("scheduler"), budget.jobs.max(jobs.count), jobs.count)
            .map(|build| build.with_jobserver(power::inherited_jobserver(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))))
            .ok()
    };
    match &scheduled {
        Some(build) => build.configure(&mut cmd),
        None => scheduler::disable(&mut cmd),
    }
    // The programs `run`, `test` and `bench` start are the user's: there,
    // only the compilers are clamped, by the wrapper.
    let clamp = budget.background && power::can_clamp();
    let runs_programs = matches!(parsed.subcommand.as_deref(), Some("run" | "r" | "test" | "t" | "bench"));
    cmd.env_remove("__WHIZZLER_CLAMP");
    if clamp && runs_programs {
        cmd.env("__WHIZZLER_CLAMP", "1");
    }
    if std::env::var_os("WHIZZLER_VERBOSE").is_some() {
        note(&format!("{} jobs, {} front-end thread(s){}", jobs.count, frontend_threads(budget.threads, asked, broken).unwrap_or(1), if clamp { ", utility QoS" } else { "" }));
    }
    // A unit LLVM links was found here by an earlier build (see below):
    // the libraries keep their native code.
    let eager_note = eager_note_path(&cmd, &store_root);
    if eager_note.as_ref().is_some_and(|p| p.exists()) && std::env::var_os("WHIZZLER_LAZY_LIBS").is_none() {
        cmd.env("WHIZZLER_LAZY_LIBS", "0");
    }
    let config = config_id(&cmd);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let fast_config = compilation_config(
        std::env::vars_os().filter(|(k, _)| {
            k != "__WHIZZLER_COLD_TARGET"
                && k != "WHIZZLER_FAST_EDIT_TRACE"
                && k != "WHIZZLER_DELTA_TRACE"
                && k != "WHIZZLER_PRUNE"
        }),
        cmd.get_envs()
            .filter(|(k, _)| *k != OsStr::new("__WHIZZLER_COLD_TARGET")),
    );
    let fast_ws_root = {
        let start = parsed.project.as_ref().map_or_else(|| cwd.clone(), |p| cwd.join(p));
        workspace_root(&start)
    };
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let fast_profile_dir = if temp_target.is_none() && !install_bins && !parsed.no_store {
        fast_edit_profile_dir(parsed, &cwd, fast_ws_root.as_deref())
    } else {
        None
    };
    // A build of a tree, toolchain and setting whizzler built before puts that build's artifacts back (see `replay.rs`).
    let replay = (temp_target.is_none() && !install_bins).then(|| crate::replay::Replay::plan(parsed, &cwd, &store_root, &config, &tc.version)).flatten();
    cmd.env("__WHIZZLER_CONFIG_ID", &config);
    match std::env::current_exe() {
        Ok(exe) => {
            if let Some(other) = std::env::var_os("RUSTC_WRAPPER").filter(|w| !w.is_empty()) {
                note(&format!("replacing RUSTC_WRAPPER={} for this build", other.to_string_lossy()));
            }
            if kind == Kind::Tests && rustdoc.exists() {
                cmd.env("RUSTDOC", &exe).env("__WHIZZLER_RUSTDOC", &rustdoc);
            }
            cmd.env("RUSTC_WRAPPER", exe).env("__WHIZZLER_WRAPPER", "1");
            cmd.env("__WHIZZLER_STORE", &store_root);
            if let Some(path) = session {
                cmd.env("__WHIZZLER_SESSION", path);
            } else {
                cmd.env_remove("__WHIZZLER_SESSION");
            }
            if parsed.no_store {
                cmd.env("__WHIZZLER_NO_STORE", "1");
            }
        }
        Err(e) => note(&format!("cannot find my own path ({e}): building without the store or the whizzler backend")),
    }
    // A crate the whizzler backend cannot compile yet fails the build once; the
    // wrapper records it, and cargo is run again with LLVM for that crate.
    let mut stdout = String::new();
    let mut spawn = |cmd: &mut Command| -> std::io::Result<std::process::ExitStatus> {
        let mut clamped = None;
        let cmd = if clamp && !runs_programs { clamped.insert(power::clamped(cmd)) } else { cmd };
        if install_bins {
            cmd.stdout(Stdio::piped());
        }
        let mut cargo = scheduler::Build::spawn(scheduled.as_ref(), cmd)?;
        stdout.clear();
        let read = cargo.child.stdout.take().map(|mut out| out.read_to_string(&mut stdout));
        let status = cargo.child.wait()?;
        read.transpose().map(|_| status)
    };
    if let Some(code) = replay.as_ref().and_then(crate::replay::Replay::try_replay) {
        if let Some(path) = session {
            let _ = fs::remove_file(path);
            let _ = fs::remove_dir_all(crate::wrapper::memo_dir(path));
            let _ = fs::remove_file(delta_fallback_file(path));
        }
        link_tools.remove();
        drop(scheduled);
        return CargoRun { code, stdout: String::new(), rustc_version: tc.version };
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let mut patcher_refused = false;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Some(ref pdir) = fast_profile_dir
        && let Some(code) = crate::fast_edit::try_fast_edit(pdir, &fast_config, &parsed.cargo, &cwd, allow_nightly_flags, &mut patcher_refused)
    {
        if let Some(path) = session {
            let _ = fs::remove_file(path);
            let _ = fs::remove_dir_all(crate::wrapper::memo_dir(path));
            let _ = fs::remove_file(delta_fallback_file(path));
        }
        link_tools.remove();
        drop(scheduled);
        return CargoRun { code, stdout: String::new(), rustc_version: tc.version };
    }
    // The patcher already refused this edit (an edited function the binary
    // does not link): compile whole at once instead of failing a delta link.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if patcher_refused {
        cmd.env("WHIZZLER_DELTA", "0");
    }
    let mut status = spawn(&mut cmd);
    let mut fallbacks = 0;
    let mut warned: Vec<String> = Vec::new();
    let mut log = read_log();
    let mut eager = false;
    let mut delta_retried = false;
    for _ in 0..100 {
        // A delta patch that could not be applied failed the link after
        // deleting the stale `.rlib`s: once, cargo compiles them whole.
        if !delta_retried && take_delta_fallback(session, &status) {
            delta_retried = true;
            eprintln!("whizzler: delta patch fell back; running full compile");
            cmd.env("WHIZZLER_DELTA", "0");
            status = spawn(&mut cmd);
            log = read_log();
            continue;
        }
        let new: Vec<&str> = log.lines().filter(|l| l.starts_with("fallback\t")).skip(fallbacks).collect();
        // A unit LLVM links needs the native code of its dependencies
        // (the wrapper's `Invocation::deferred_side`): once, the build
        // goes on with the libraries compiled whole, and the next builds
        // of this directory start that way.
        let persist_eager = log.lines().any(|l| l.starts_with("eager\t"));
        let wants_eager = !eager && (persist_eager || log.lines().any(|l| l.starts_with("repair\t")));
        if (new.is_empty() && !wants_eager) || status.as_ref().is_ok_and(|s| s.success()) {
            break;
        }
        if wants_eager {
            eager = true;
            cmd.env("WHIZZLER_LAZY_LIBS", "0");
            if persist_eager && let Some(p) = &eager_note {
                let _ = p.parent().map(fs::create_dir_all);
                let _ = fs::write(p, b"");
            }
            let config = config_id(&cmd);
            cmd.env("__WHIZZLER_CONFIG_ID", config);
        }
        for line in &new {
            let f: Vec<&str> = line.split('\t').collect();
            eprintln!("{}", fallback_warning(f[1], f.get(4).unwrap_or(&""), false));
            warned.push(f[1].to_string());
        }
        fallbacks += new.len();
        // Host code that went back to LLVM did compile: cargo only
        // compiles it again under another configuration id.
        if let Some((store, rustc_id, backend_id)) = &host_state {
            cmd.env("__WHIZZLER_HOST_MACROS", crate::wrapper::host_generation(store, rustc_id, backend_id));
            let config = config_id(&cmd);
            cmd.env("__WHIZZLER_CONFIG_ID", config);
        }
        status = spawn(&mut cmd);
        log = read_log();
    }
    // The units an earlier build gave up on are compiled with LLVM without
    // another attempt: say it in every build that has them.
    for line in log.lines().filter(|l| l.starts_with("llvm\t")) {
        let f: Vec<&str> = line.split('\t').collect();
        // A host library that went back to LLVM with a proc-macro: the
        // proc-macro's line says it.
        if f.get(4).is_some_and(|r| r.starts_with(crate::wrapper::HOST_LIB_REASON)) {
            continue;
        }
        if !warned.iter().any(|w| w == f[1]) {
            eprintln!("{}", fallback_warning(f[1], f.get(4).unwrap_or(&""), true));
            warned.push(f[1].to_string());
        }
    }
    // What `--host-macros` saw and did not act on (see `wrapper.rs`, "Host
    // code"), once per crate.
    if host_state.is_some() {
        let failed = !status.as_ref().is_ok_and(|s| s.success());
        let mut noted: Vec<String> = Vec::new();
        for line in log.lines().filter(|line| line.starts_with("host")) {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() != 5 || noted.iter().any(|n| n == line) {
                continue;
            }
            match f[0] {
                // rustc died once: something else may have killed it.
                "hostretry" => eprintln!("whizzler: note: rustc {} while compiling `{}`, and compiled it when run again: nothing is blamed", f[4], f[1]),
                // The crate fails the same way whoever compiled its proc-macros.
                "hostclear" => eprintln!(
                    "whizzler: note: `{}` fails the same way with proc-macros compiled by LLVM: the whizzler backend was not to blame, and the fallback is not remembered",
                    f[1]
                ),
                // A proc-macro that panics says what its author made it say,
                // whoever compiled it; a build that fails on one names the
                // option.
                "hostnote" if failed => eprintln!(
                    "whizzler: note: a proc-macro panicked while compiling `{}`; with --host-macros the whizzler backend compiled the proc-macros it can load ({}). If the panic is not the macro's own, build without the option to compare.",
                    f[1], f[4]
                ),
                _ => continue,
            }
            noted.push(line.to_string());
        }
    }
    // Wrappers whose `whizzlerd` could not listen: said once (and not again
    // if the fast-edit attempt above already said it).
    let no_daemon = format!("{}\t", crate::daemon::NO_DAEMON);
    if let Some(why) = log.lines().find_map(|line| line.strip_prefix(&no_daemon)) {
        crate::daemon::warn_cannot_listen(why);
    }
    let run = matches!(parsed.subcommand.as_deref(), Some("run" | "r"));
    if std::env::var_os("WHIZZLER_VERBOSE").is_some() {
        // One line per rustc invocation: hit / miss, crate, bytes, ms, detail.
        for line in log.lines() {
            eprintln!("whizzler:   {}", line.replace('\t', " "));
        }
    }
    if !parsed.quiet
        && !run
        && let Some(s) = summarize_session_log(&log)
    {
        eprintln!("{s}");
    }
    if !parsed.quiet
        && !run
        && let Some(note) = cross_device_note(&log)
    {
        eprintln!("{note}");
    }
    // Clean up session files and drop the scheduler BEFORE spawning a detached async replay worker
    // so the worker never inherits the scheduler `owner` FD or a stale `__WHIZZLER_SESSION`.
    let sync_replay = std::env::var("WHIZZLER_REPLAY_SYNC").is_ok_and(|v| v == "1");
    let build_ok = status.as_ref().is_ok_and(|s| s.success());
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if build_ok
        && let Some(ref pdir) = fast_profile_dir
    {
        crate::fast_edit::record_build_state(pdir, &fast_config, &parsed.cargo, &cwd, fast_ws_root.as_deref());
    }
    if build_ok && sync_replay && let Some(r) = &replay {
        r.after_build(|| {
            let mut q = Command::new(cmd.get_program());
            q.args(cmd.get_args()).arg("--message-format=json-render-diagnostics");
            for (k, v) in cmd.get_envs() {
                match v {
                    Some(v) => q.env(k, v),
                    None => q.env_remove(k),
                };
            }
            if let Some(d) = cmd.get_current_dir() {
                q.current_dir(d);
            }
            let out = q.stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
            out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
        });
    }
    if let Some(path) = session {
        let _ = fs::remove_file(path);
        let _ = fs::remove_dir_all(crate::wrapper::memo_dir(path));
        let _ = fs::remove_file(delta_fallback_file(path));
    }
    link_tools.remove();
    drop(scheduled);
    if build_ok && !sync_replay && let Some(r) = &replay {
        #[cfg(unix)]
        let spawned = r.spawn_after_build(&cmd);
        #[cfg(not(unix))]
        let spawned = false;
        if !spawned {
            r.after_build(|| {
                let mut q = Command::new(cmd.get_program());
                q.args(cmd.get_args()).arg("--message-format=json-render-diagnostics");
                for (k, v) in cmd.get_envs() {
                    if k == "__WHIZZLER_SESSION" {
                        q.env_remove(k);
                        continue;
                    }
                    match v {
                        Some(v) => q.env(k, v),
                        None => q.env_remove(k),
                    };
                }
                if let Some(d) = cmd.get_current_dir() {
                    q.current_dir(d);
                }
                let out = q.stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
                out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
            });
        }
    }
    // The store keeps what was compiled; dropping the directory removes it.
    drop(temp_target);
    CargoRun { code: cargo_exit_code(status), stdout, rustc_version: tc.version }
}

fn cargo_exit_code(status: std::io::Result<std::process::ExitStatus>) -> i32 {
    match status {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => {
            eprintln!("whizzler: cannot run cargo: {e}");
            127
        }
    }
}

fn parse_size(s: &str) -> Option<u64> {
    let s = s.trim();
    let (num, mult) = match s.chars().last()?.to_ascii_uppercase() {
        'K' => (&s[..s.len() - 1], 1_000),
        'M' => (&s[..s.len() - 1], 1_000_000),
        'G' => (&s[..s.len() - 1], 1_000_000_000),
        _ => (s, 1),
    };
    if let Ok(n) = num.parse::<u64>() {
        return n.checked_mul(mult);
    }
    let bytes = num.parse::<f64>().ok()? * mult as f64;
    (!bytes.is_sign_negative() && bytes < u64::MAX as f64).then_some(bytes as u64)
}

fn parse_age(s: &str) -> Option<Duration> {
    let s = s.trim();
    let days: f64 = s.strip_suffix('d').unwrap_or(s).parse().ok()?;
    if days.is_sign_negative() {
        return None;
    }
    Duration::try_from_secs_f64(days * 86400.0).ok()
}

fn store_config_usage(to_stderr: bool) {
    let text = "usage:\n  \
        whizzler store config                                show active store and config file\n  \
        whizzler store config set <PATH>                     set global store path\n  \
        whizzler store config set --project [DIR] <PATH>     set store path for a project directory (default: .)\n  \
        whizzler store config unset [--project [DIR]]        remove global or per-project store override";
    if to_stderr {
        eprintln!("{text}");
    } else {
        println!("{text}");
    }
}

fn run_store_config(args: &[String]) -> i32 {
    let home = store::whizzler_home();
    let cwd = std::env::current_dir().unwrap_or_default();
    let cfg_file = store::config_path(&home);
    match args.first().map(String::as_str) {
        None => {
            let env_store = std::env::var_os("WHIZZLER_STORE").filter(|s| !s.is_empty());
            let loaded = store::load_trusted_config_strict(&home);
            if let Err(ref why) = loaded {
                eprintln!("whizzler: warning: {why}");
            }
            let resolved = if let Some(s) = env_store {
                store::ResolvedStore { path: PathBuf::from(s), source: store::StoreSource::Env }
            } else if let Ok(Some((_, ref cfg))) = loaded {
                store::resolve_from_config(&home, &cwd, cfg)
            } else {
                store::ResolvedStore { path: home.join("store"), source: store::StoreSource::Default }
            };
            println!("store            {}", resolved.path.display());
            println!("source           {}", resolved.source.label());
            match loaded {
                Ok(Some((raw, _))) if raw.trim().is_empty() => {
                    println!("config           {} (empty)", cfg_file.display());
                }
                Ok(Some((raw, _))) => {
                    println!("config           {}", cfg_file.display());
                    println!("\n{}", raw.trim_end());
                }
                Ok(None) => {
                    println!("config           {} (not set)", cfg_file.display());
                }
                Err(_) => {
                    println!("config           {} (ignored)", cfg_file.display());
                }
            }
            0
        }
        Some("-h" | "--help") => {
            store_config_usage(false);
            0
        }
        Some("set") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") {
                store_config_usage(false);
                return 0;
            }
            let (project_dir, store_arg) = match rest {
                [path] if !path.starts_with('-') => (None, path.as_str()),
                [flag, path] if flag == "--project" && !path.starts_with('-') => (Some("."), path.as_str()),
                [flag, dir, path] if flag == "--project" && !dir.starts_with('-') && !path.starts_with('-') => {
                    (Some(dir.as_str()), path.as_str())
                }
                [flag, path] if flag.starts_with("--project=") && !path.starts_with('-') => {
                    (Some(&flag["--project=".len()..]), path.as_str())
                }
                [path, flag] if !path.starts_with('-') && flag == "--project" => (Some("."), path.as_str()),
                [path, flag] if !path.starts_with('-') && flag.starts_with("--project=") => {
                    (Some(&flag["--project=".len()..]), path.as_str())
                }
                _ => {
                    store_config_usage(true);
                    return 2;
                }
            };
            if store_arg.trim().is_empty() || project_dir.is_some_and(|d| d.trim().is_empty()) {
                store_config_usage(true);
                return 2;
            }
            if !home.is_absolute() {
                eprintln!(
                    "whizzler: cannot update {}: WHIZZLER_HOME ({}) must be an absolute path",
                    cfg_file.display(),
                    home.display()
                );
                return 1;
            }
            let mut cfg = match store::load_trusted_config_strict(&home) {
                Ok(Some((_, cfg))) => cfg,
                Ok(None) => store::StoreConfig::default(),
                Err(why) => {
                    eprintln!("whizzler: cannot update {}: {why}", cfg_file.display());
                    return 1;
                }
            };
            let resolved_store = store::resolve_cli_path(store_arg, &cwd);
            let Some(store_str) = resolved_store.to_str() else {
                eprintln!("whizzler: store path is not valid UTF-8: {}", resolved_store.display());
                return 1;
            };
            if let Some(dir_arg) = project_dir {
                let resolved_dir = store::resolve_cli_path(dir_arg, &cwd);
                let Some(dir_str) = resolved_dir.to_str() else {
                    eprintln!("whizzler: project path is not valid UTF-8: {}", resolved_dir.display());
                    return 1;
                };
                cfg.projects.retain(|k, _| store::canonicalize_project_key(k, &home) != resolved_dir);
                cfg.projects.insert(dir_str.to_owned(), store_str.to_owned());
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("whizzler: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("store for {} set to {}", resolved_dir.display(), resolved_store.display());
            } else {
                cfg.path = Some(store_str.to_owned());
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("whizzler: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("global store set to {}", resolved_store.display());
            }
            if std::env::var_os("WHIZZLER_STORE").is_some_and(|v| !v.is_empty()) {
                eprintln!("whizzler: note: WHIZZLER_STORE is set in the environment and overrides {}", cfg_file.display());
            }
            0
        }
        Some("unset") => {
            let rest = &args[1..];
            if rest.iter().any(|a| a == "-h" || a == "--help") {
                store_config_usage(false);
                return 0;
            }
            let project_dir = match rest {
                [] => None,
                [flag] if flag == "--project" => Some("."),
                [flag, dir] if flag == "--project" && !dir.starts_with('-') => Some(dir.as_str()),
                [flag] if flag.starts_with("--project=") => Some(&flag["--project=".len()..]),
                _ => {
                    store_config_usage(true);
                    return 2;
                }
            };
            if project_dir.is_some_and(|d| d.trim().is_empty()) {
                store_config_usage(true);
                return 2;
            }
            let mut cfg = match store::load_trusted_config_strict(&home) {
                Ok(Some((_, cfg))) => cfg,
                Ok(None) => {
                    println!("no store override configured");
                    return 0;
                }
                Err(why) => {
                    eprintln!("whizzler: cannot update {}: {why}", cfg_file.display());
                    return 1;
                }
            };
            if let Some(dir_arg) = project_dir {
                let resolved_dir = store::resolve_cli_path(dir_arg, &cwd);
                let before = cfg.projects.len();
                cfg.projects.retain(|k, _| store::canonicalize_project_key(k, &home) != resolved_dir);
                if cfg.projects.len() == before {
                    println!("no project store override configured for {}", resolved_dir.display());
                    return 0;
                }
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("whizzler: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("removed project store override for {}", resolved_dir.display());
            } else {
                if cfg.path.take().is_none() {
                    println!("no global store override configured");
                    return 0;
                }
                if let Err(e) = store::save_store_config(&home, &cfg) {
                    eprintln!("whizzler: cannot write {}: {e}", cfg_file.display());
                    return 1;
                }
                println!("removed global store override");
            }
            0
        }
        Some(_) => {
            store_config_usage(true);
            2
        }
    }
}

/// `whizzler store status | gc | verify | path | config`.
pub fn run_store(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("-h" | "--help") => {
            println!(
                "usage: whizzler store status | gc [--older-than DAYS] [--max-size N[K|M|G]] [--all] | verify [--dry-run] | path | config [set [--project [DIR]] PATH | unset [--project [DIR]]]"
            );
            return 0;
        }
        Some("config") => return run_store_config(&args[1..]),
        _ => {}
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    let resolved = Store::resolve_root(&cwd);
    let root = resolved.path;
    let open = || Store::open(&root).map_err(|e| eprintln!("whizzler: cannot open the store at {}: {e}", root.display()));
    match args.first().map(String::as_str) {
        Some("path") => println!("{}", root.display()),
        Some("status") | None => {
            let Ok(store) = open() else { return 1 };
            let st = store.status();
            println!("store            {} ({})", root.display(), resolved.source.label());
            println!("compiled units   {} ({} of manifests)", st.units, format_bytes(st.manifest_bytes));
            println!("files            {} ({})", st.blobs, format_bytes(st.blob_bytes));
            println!("reused           {} times, {:.1} s of rustc skipped", st.hits, st.hit_ms as f64 / 1000.0);
            println!("space saved      {} cloned into target dirs instead of rebuilt and stored again", format_bytes(st.hit_bytes_cloned));
            if st.hit_bytes_copied > 0 {
                println!("                 {} copied (the filesystem cannot clone, or the store is on another volume)", format_bytes(st.hit_bytes_copied));
            }
            println!("                 {} of the store shares its blocks with the target dir that built it", format_bytes(st.put_bytes_cloned));
            #[cfg(unix)]
            {
                let native = Store::new(&crate::native_objects::default_root()).status();
                println!(
                    "C/C++ objects    {} ({}), reused {} times, {:.1} s of compilation skipped",
                    native.units, format_bytes(native.blob_bytes + native.manifest_bytes), native.hits, native.hit_ms as f64 / 1000.0
                );
            }
            let target = project_target_dir(&cwd);
            if std::env::var_os("WHIZZLER_STORE_NO_CLONE").is_none() && store::different_filesystems(&root, &target) {
                println!(
                    "note             store and {} are on different filesystems; reflinks disabled",
                    target.display()
                );
                println!("                 move the store with `whizzler store config set --project <path>`");
            }
        }
        Some("gc") => {
            let mut opts = GcOpts { older_than: Some(Duration::from_secs(30 * 86400)), max_bytes: None, all: false, blob_grace: Duration::from_secs(3600) };
            let mut it = args[1..].iter();
            while let Some(a) = it.next() {
                let ok = match a.as_str() {
                    "--all" => {
                        opts.all = true;
                        true
                    }
                    "--older-than" => it.next().and_then(|s| parse_age(s)).map(|age| opts.older_than = Some(age)).is_some(),
                    "--max-size" => it.next().and_then(|s| parse_size(s)).map(|b| opts.max_bytes = Some(b)).is_some(),
                    _ => false,
                };
                if !ok {
                    eprintln!("usage: whizzler store gc [--older-than DAYS] [--max-size N[K|M|G]] [--all]");
                    return 2;
                }
            }
            let Ok(store) = open() else { return 1 };
            let r = store.gc(&opts);
            println!(
                "removed {} units and {} files ({}); {} units left ({})",
                r.units_removed,
                r.blobs_removed,
                format_bytes(r.bytes_freed),
                r.units_kept,
                format_bytes(r.bytes_left)
            );
            #[cfg(unix)]
            {
                let r = Store::new(&crate::native_objects::default_root()).gc(&opts);
                println!("removed {} C/C++ objects ({}); {} left ({})", r.units_removed, format_bytes(r.bytes_freed), r.units_kept, format_bytes(r.bytes_left));
            }
        }
        Some("serve") => {
            let mut addr = "127.0.0.1:7878".to_string();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--addr" if i + 1 < args.len() => {
                        addr = args[i + 1].clone();
                        i += 2;
                    }
                    a if a.starts_with("--addr=") => {
                        addr = a["--addr=".len()..].to_string();
                        i += 1;
                    }
                    _ => {
                        eprintln!("usage: whizzler store serve [--addr HOST:PORT]");
                        return 2;
                    }
                }
            }
            if let Err(e) = crate::remote::serve(&root, &addr) {
                eprintln!("whizzler: store serve: {e}");
                return 1;
            }
        }
        Some("verify") => {
            let dry_run = match &args[1..] {
                [] => false,
                [flag] if flag == "--dry-run" => true,
                _ => {
                    eprintln!("usage: whizzler store verify [--dry-run]");
                    return 2;
                }
            };
            let stores = vec![("store", root.clone())];
            #[cfg(unix)]
            let stores = [stores, vec![("C/C++ objects", crate::native_objects::default_root())]].concat();
            let (mut problems, mut moved, mut gone, mut left) = (0, 0, 0, 0);
            for (what, root) in stores {
                // A `v1` that is a link (even a dangling one) is a problem
                // `verify` reports, not an empty store. Only skip NotFound;
                // permission or I/O errors must fail the audit.
                match fs::symlink_metadata(root.join("v1")) {
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => {
                        eprintln!("whizzler: cannot inspect {}: {e}", root.join("v1").display());
                        problems += 1;
                        continue;
                    }
                    Ok(_) => {}
                }
                let r = Store::new(&root).verify(dry_run);
                for line in &r.problems {
                    eprintln!("whizzler: {line}");
                }
                problems += r.problems.len();
                moved += r.quarantined;
                gone += r.vanished;
                left += r.not_moved;
                println!(
                    "{what:<16} {}: {} files verified, {} damaged; {} units verified, {} damaged; {} quarantined",
                    root.display(), r.blobs_ok, r.blobs_bad, r.units_ok, r.units_bad, r.quarantined
                );
            }
            if problems > 0 {
                if dry_run {
                    eprintln!("whizzler: {problems} problem(s) found; run `whizzler store verify` to quarantine them");
                } else {
                    let mut summary = format!("whizzler: {problems} problem(s) found: {moved} moved to the quarantine");
                    if gone > 0 {
                        summary += &format!(", {gone} already gone");
                    }
                    if left > 0 {
                        summary += &format!(", {left} left in place (see above)");
                    }
                    eprintln!("{summary}; affected units will be rebuilt");
                }
                return 1;
            }

        }
        Some(other) => {
            eprintln!("whizzler store: unknown command `{other}` (status, gc, verify, path, config)");
            return 2;
        }
    }
    0
}

/// `whizzler du [DIR]`: what a directory really costs on disk, given that
/// cloned files share their blocks with the store.
pub fn run_disk_usage(args: &[String]) -> i32 {
    fn walk(dir: &Path, seen: &mut HashSet<(u64, u64)>, total: &mut (u64, u64, bool)) {
        // Windows has no inode to tell hard links apart.
        #[cfg(not(unix))]
        let _ = &seen;
        let Ok(rd) = fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let Ok(md) = fs::symlink_metadata(e.path()) else { continue };
            if md.is_dir() {
                walk(&e.path(), seen, total);
            } else if md.is_file() {
                #[cfg(unix)]
                if !seen.insert((md.dev(), md.ino())) { continue; }
                #[cfg(unix)]
                let allocated = md.blocks() * 512;
                total.0 += allocated;
                match store::private_size(&e.path()) {
                    Some(p) => total.1 += p.min(allocated),
                    None => {
                        total.1 += allocated;
                        total.2 = true;
                    }
                }
            }
        }
    }
    let dirs: Vec<PathBuf> = if args.is_empty() { vec![PathBuf::from("target")] } else { args.iter().map(PathBuf::from).collect() };
    for dir in dirs {
        let mut total = (0, 0, false);
        walk(&dir, &mut HashSet::new(), &mut total);
        #[cfg(windows)]
        println!("{}: {} across files", dir.display(), format_bytes(total.0));
        #[cfg(unix)]
        println!("{}: {} allocated across files, {} shared with clones, {} exclusive to individual files", dir.display(), format_bytes(total.0), format_bytes(total.0 - total.1), format_bytes(total.1));
        #[cfg(unix)]
        if total.2 {
            println!("  (this filesystem does not report shared blocks)");
        }
    }
    0
}

fn sanitize_slot(name: &str) -> Option<String> {
    let valid = !name.is_empty()
        && !name.starts_with(['-', '.'])
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'));
    valid.then(|| name.to_owned())
}

/// Where inside `backend_dir` to install a plugin built for `tc`. Keeps
/// `$WHIZZLER_HOME/backend/<PLUGIN>` as the primary slot, and places additional
/// plugins for other toolchains in `$WHIZZLER_HOME/backend/<toolchain>/<PLUGIN>`.
fn plugin_dest(backend_dir: &Path, source: &Path, tc: &Toolchain) -> PathBuf {
    if source.starts_with(backend_dir) {
        return source.to_path_buf();
    }
    let top = backend_dir.join(PLUGIN);
    let top_is_other = top.is_file()
        && !Marker::read(&top).is_some_and(|m| m.built_for(tc))
        && plugin_driver(&top).is_some_and(|d| !tc.has_driver(&d));
    if !top_is_other {
        return top;
    }
    // Reuse an existing per-toolchain slot if one already holds this toolchain.
    for existing in installed_plugins(backend_dir).into_iter().skip(1) {
        if plugin_mismatch(&existing, tc).is_none() || Marker::read(&existing).is_some_and(|m| m.built_for(tc)) {
            return existing;
        }
    }
    let slot = tc
        .pinned_name()
        .or_else(|| tc.name())
        .or_else(|| tc.release().map(str::to_owned))
        .and_then(|s| sanitize_slot(&s))
        .unwrap_or_else(|| "extra".to_owned());
    backend_dir.join(slot).join(PLUGIN)
}

/// `whizzler setup [--backend PATH]...`: installs the plugin(s) (and this binary)
/// under `~/.whizzler`, and records the toolchain each plugin was built for.
pub fn run_setup(args: &[String]) -> i32 {
    let mut explicit = Vec::new();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if arg == "--backend" {
            let Some(path) = it.next() else {
                eprintln!("usage: whizzler setup [--backend PATH/{PLUGIN}]");
                return 2;
            };
            explicit.push(PathBuf::from(path));
        } else if let Some(path) = arg.strip_prefix("--backend=") {
            explicit.push(PathBuf::from(path));
        } else {
            eprintln!("usage: whizzler setup [--backend PATH/{PLUGIN}]");
            return 2;
        }
    }
    let is_explicit = !explicit.is_empty();
    let plugins = if is_explicit { explicit } else { find_plugins() };
    if plugins.is_empty() {
        eprintln!("whizzler: {PLUGIN} not found. Build it in whizzler's checkout with\n  cargo build --release -p rustc_codegen_whizzler\nand pass --backend <path>.");
        return 1;
    }
    // Validate every source plugin up front before touching WHIZZLER_HOME.
    let mut sources = Vec::with_capacity(plugins.len());
    for plugin in &plugins {
        let checked = match trusted_plugin(plugin) {
            Ok(checked) => checked,
            Err(why) => {
                if !allow_untrusted_plugin() {
                    eprintln!("whizzler: {why}: not installing it (set WHIZZLER_ALLOW_UNTRUSTED_BACKEND=1 to install it anyway)");
                    return 1;
                }
                eprintln!("whizzler: warning: {why}; installing it because WHIZZLER_ALLOW_UNTRUSTED_BACKEND is set");
                plugin.clone()
            }
        };
        sources.push((plugin.clone(), checked));
    }
    // Where it goes must be no one else's to change either: builds load
    // whatever is there. Checked before anything is written, and we write
    // through the resolved trusted directories rather than the raw paths.
    let home = store::whizzler_home();
    let check_dest = |dir: PathBuf| -> Result<PathBuf, i32> {
        if let Err(e) = store::create_private_dir_all(&dir) {
            eprintln!("whizzler: setup failed: {}: {e}", dir.display());
            return Err(1);
        }
        match trusted_dir(&dir) {
            Ok(resolved) => Ok(resolved),
            Err(why) => {
                eprintln!(
                    "whizzler: {} is untrusted: {why}: not installing there (make it private to you, e.g. `chmod 700 {}`, or choose another WHIZZLER_HOME)",
                    dir.display(), dir.display()
                );
                Err(1)
            }
        }
    };
    let Ok(backend_dir) = check_dest(home.join("backend")) else { return 1 };
    let Ok(bin_dir) = check_dest(home.join("bin")) else { return 1 };

    let mut resolved = Vec::new();
    let mut skipped: Vec<(PathBuf, String)> = Vec::new();
    for (plugin, source) in sources {
        // What the plugin links against decides: the marker must not name the
        // toolchain of another rustc, whatever is selected here. When a
        // rustc_driver hash is present, prefer a pinned rustup toolchain over
        // a floating `stable`/`nightly` alias with the same driver.
        let mut tc = find_toolchain_for(None, std::slice::from_ref(&plugin), None);
        if let Some(driver) = plugin_driver(&plugin) {
            let matches_driver = tc.as_ref().is_ok_and(|tc| tc.has_driver(&driver));
            let floating = tc.as_ref().ok().and_then(Toolchain::name).is_some_and(|n| matches!(n.as_str(), "stable" | "nightly" | "beta"));
            if !matches_driver || floating {
                match toolchain_with_driver(&rustup_home(), &driver) {
                    Some(found) => tc = Ok(found),
                    None if !matches_driver => {
                        if is_explicit || plugins.len() == 1 {
                            eprintln!("whizzler: {} was built for a rustc that is not installed ({driver}). Install its toolchain, or build the plugin again.", plugin.display());
                            return 1;
                        }
                        skipped.push((plugin, driver));
                        continue;
                    }
                    None => {}
                }
            }
        }
        let tc = match tc {
            Ok(tc) => tc,
            Err(e) => {
                if is_explicit || plugins.len() == 1 {
                    eprintln!("whizzler: {e}");
                    return 1;
                }
                skipped.push((plugin, e));
                continue;
            }
        };
        resolved.push((source, tc));
    }
    if resolved.is_empty() {
        if let Some((plugin, driver)) = skipped.first() {
            eprintln!("whizzler: {} was built for a rustc that is not installed ({driver}). Install its toolchain, or build the plugin again.", plugin.display());
        } else {
            eprintln!("whizzler: no Rust toolchain found (is rustup installed?)");
        }
        return 1;
    }

    let bin = bin_dir.join(format!("whizzler{}", std::env::consts::EXE_SUFFIX));
    let mut installed = Vec::with_capacity(resolved.len());
    for (source, tc) in resolved {
        let marker = Marker { version: tc.version.clone(), toolchain: tc.pinned_name() };
        let dest = plugin_dest(&backend_dir, &source, &tc);
        let step = || -> std::io::Result<()> {
            if let Some(parent) = dest.parent() {
                store::create_private_dir_all(parent)?;
            }
            install_binary(&source, &dest)?;

            // Replaced in one go: a build that runs now reads one or the other.
            let tmp = store::temp_sibling(&version_marker(&dest));
            let written = store::create_private_file(&tmp).and_then(|mut f| std::io::Write::write_all(&mut f, marker.to_text().as_bytes()));
            if let Err(e) = written.and_then(|()| fs::rename(&tmp, version_marker(&dest))) {
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
            Ok(())
        };
        if let Err(e) = step() {
            eprintln!("whizzler: setup failed: {e}");
            return 1;
        }
        installed.push((dest, tc, marker));
    }
    let bin_step = || -> std::io::Result<Option<PathBuf>> {
        store::create_private_dir_all(&bin_dir)?;
        let exe = std::env::current_exe()?;
        install_binary(&exe, &bin)?;
        let daemon_name = format!("whizzlerd{}", std::env::consts::EXE_SUFFIX);
        let installed_daemon = if let Some(src_daemon) = exe.parent().map(|d| d.join(&daemon_name)).filter(|p| p.is_file()) {
            let dest_daemon = bin_dir.join(&daemon_name);
            let daemon_backend = match_daemon_backend(&src_daemon, &installed);
            install_daemon(&src_daemon, &dest_daemon, &backend_dir, daemon_backend)?;
            Some(dest_daemon)
        } else {
            None
        };
        Ok(installed_daemon)
    };
    let installed_daemon = match bin_step() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("whizzler: setup failed: {e}");
            return 1;
        }
    };
    let stopped_workers = crate::daemon::stop_all();
    for (dest, tc, marker) in &installed {
        println!("backend    {}\n           for {}", dest.display(), tc.version.lines().next().unwrap_or(""));
        match &marker.toolchain {
            Some(name) if tc.name().as_ref() == Some(name) => println!("toolchain  {name}"),
            // Floating `nightly` or `stable`, for now.
            Some(name) => println!("toolchain  {name}, not installed under that name: `rustup update` would replace it\n           {}", crate::doctor::install_hint(name)),
            None => println!("toolchain  {} (not rustup's)", tc.rustc.display()),
        }
    }
    for (plugin, driver) in &skipped {
        println!("backend    {} (skipped: matching rustc not installed, {driver})", plugin.display());
    }
    println!("whizzler      {}", bin.display());
    if let Some(d) = installed_daemon {
        println!("whizzlerd     {}", d.display());
    }
    if stopped_workers > 0 {
        println!("whizzlerd     stopped {stopped_workers} stale worker(s)");
    }
    for check in [crate::doctor::whizzler_on_path(), crate::doctor::ccache()].into_iter().flatten() {
        println!("{check}");
    }
    println!("store      {}", Store::default_root().display());
    0
}

fn install_binary(source: &Path, dest: &Path) -> std::io::Result<()> {
    if source.canonicalize()? == dest.canonicalize().unwrap_or_default() {
        return Ok(());
    }
    // Into a fresh file beside the destination, renamed over it: a build
    // that runs now loads the old file or the whole new one, and a link
    // planted at the destination is replaced rather than written through.
    let copy = |from: &Path, to: &Path| -> std::io::Result<()> {
        let tmp = store::temp_sibling(to);
        let result = store::copy_new(from, &tmp).and_then(|_| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::metadata(&tmp)?.permissions().mode();
                fs::set_permissions(&tmp, fs::Permissions::from_mode(mode & 0o755))?;
            }
            fs::rename(&tmp, to)
        });
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    };
    copy(source, dest)?;
    // The GNU release package keeps the matching DWARF beside each binary.
    #[cfg(windows)]
    {
        let debug = source.with_added_extension("debug");
        if debug.is_file() {
            copy(&debug, &dest.with_added_extension("debug"))?;
        }
    }
    Ok(())
}

/// Picks the installed backend plugin that matches `src_daemon`'s `rustc_driver`
/// hash, falling back to the first installed plugin if only one exists or the
/// driver hash cannot be read.
fn match_daemon_backend<'a>(src_daemon: &Path, installed: &'a [(PathBuf, Toolchain, Marker)]) -> Option<&'a Path> {
    let daemon_driver = fs::read(src_daemon).ok().and_then(|d| scan_plugin_driver(&d));
    if let Some(ref wanted) = daemon_driver
        && let Some((dest, _, _)) = installed
            .iter()
            .find(|(dest, _, _)| fs::read(dest).ok().and_then(|d| scan_plugin_driver(&d)).as_deref() == Some(wanted.as_str()))
    {
        return Some(dest.as_path());
    }
    installed.first().map(|(dest, _, _)| dest.as_path())
}

/// Computes the Mach-O `LC_LOAD_DYLIB` path for an installed `whizzlerd` in
/// `<home>/bin/whizzlerd` to load its matching backend plugin in
/// `<home>/backend/...`. Uses `@executable_path/../backend/<rel>` when the
/// plugin lives under `backend_dir` so the install stays relocatable.
fn desired_daemon_backend_load_path(backend_dir: &Path, plugin_dest: &Path) -> String {
    if let Ok(rel) = plugin_dest.strip_prefix(backend_dir) {
        format!("@executable_path/../backend/{}", rel.to_string_lossy())
    } else {
        plugin_dest.to_string_lossy().into_owned()
    }
}

/// Reads the `LC_LOAD_DYLIB` path for `librustc_codegen_whizzler.dylib` from a
/// 64-bit little-endian Mach-O binary, if present.
fn macho_backend_dylib_path(data: &[u8]) -> Option<String> {
    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const LC_LOAD_DYLIB: u32 = 0x0c;
    if data.len() < 32 || u32::from_le_bytes(data[0..4].try_into().ok()?) != MH_MAGIC_64 {
        return None;
    }
    let ncmds = u32::from_le_bytes(data[16..20].try_into().ok()?);
    let mut off = 32usize;
    for _ in 0..ncmds {
        if off + 8 > data.len() {
            break;
        }
        let cmd = u32::from_le_bytes(data[off..off + 4].try_into().ok()?);
        let cmdsize = u32::from_le_bytes(data[off + 4..off + 8].try_into().ok()?) as usize;
        if cmdsize < 8 || off + cmdsize > data.len() {
            break;
        }
        if cmd == LC_LOAD_DYLIB && cmdsize >= 24 {
            let name_off = u32::from_le_bytes(data[off + 8..off + 12].try_into().ok()?) as usize;
            if name_off < cmdsize {
                let raw = &data[off + name_off..off + cmdsize];
                let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                if let Ok(path) = std::str::from_utf8(&raw[..end])
                    && (path == "librustc_codegen_whizzler.dylib" || path.ends_with("/librustc_codegen_whizzler.dylib"))
                {
                    return Some(path.to_string());
                }
            }
        }
        off += cmdsize;
    }
    None
}

/// Installs `whizzlerd` to `dest`, and on macOS rewrites its `LC_LOAD_DYLIB`
/// entry for `librustc_codegen_whizzler.dylib` from the build-tree path to the
/// installed copy under `backend_dir` (plus an ad-hoc signature) before the
/// atomic rename.
fn install_daemon(source: &Path, dest: &Path, backend_dir: &Path, plugin_dest: Option<&Path>) -> std::io::Result<()> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (backend_dir, plugin_dest);
        return install_binary(source, dest);
    }

    #[cfg(target_os = "macos")]
    {
        let Some(plugin_dest) = plugin_dest else {
            return install_binary(source, dest);
        };
        let desired = desired_daemon_backend_load_path(backend_dir, plugin_dest);
        let same_file = source.canonicalize()? == dest.canonicalize().unwrap_or_default();
        let current = fs::read(source).ok().and_then(|d| macho_backend_dylib_path(&d));
        if same_file && current.as_deref() == Some(desired.as_str()) {
            return Ok(());
        }
        let tmp = store::temp_sibling(dest);
        let result = store::copy_new(source, &tmp).and_then(|_| {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&tmp)?.permissions().mode();
            fs::set_permissions(&tmp, fs::Permissions::from_mode(mode & 0o755))?;
            if let Some(old) = current.as_deref()
                && old != desired
            {
                let status = Command::new("install_name_tool")
                    .args(["-change", old, &desired])
                    .arg(&tmp)
                    .output()
                    .map_err(|e| std::io::Error::other(format!("install_name_tool failed to start: {e}")))?;
                if !status.status.success() {
                    return Err(std::io::Error::other(format!(
                        "install_name_tool failed: {}",
                        String::from_utf8_lossy(&status.stderr).trim()
                    )));
                }
                let sign = Command::new("codesign")
                    .args(["--force", "--sign", "-"])
                    .arg(&tmp)
                    .output()
                    .map_err(|e| std::io::Error::other(format!("codesign failed to start: {e}")))?;
                if !sign.status.success() {
                    return Err(std::io::Error::other(format!(
                        "codesign failed: {}",
                        String::from_utf8_lossy(&sign.stderr).trim()
                    )));
                }
            }
            fs::rename(&tmp, dest)
        });
        if result.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal 64-bit little-endian ELF shared object whose dynamic
    /// section needs `needed`: the string table is in a segment loaded at
    /// another address than its file offset, as in real ones.
    fn fake_elf(needed: &[&str], padding: usize) -> Vec<u8> {
        const VADDR: u64 = 0x10000;
        let phoff = 64usize;
        let strtab = phoff + 2 * 56 + padding;
        let mut strings = vec![0u8];
        let mut offsets = Vec::new();
        for (i, name) in needed.iter().enumerate() {
            // Symbol names first, as a linker writes them.
            strings.extend_from_slice(format!("_ZN4sym{i}rustc_driver-zz\0").as_bytes());
            offsets.push(strings.len() as u64);
            strings.extend_from_slice(name.as_bytes());
            strings.push(0);
        }
        let dynamic = (strtab + strings.len()).next_multiple_of(8);
        let mut entries: Vec<(u64, u64)> = offsets.iter().map(|&o| (1, o)).collect();
        entries.extend([(14, 0), (5, VADDR + strtab as u64), (0, 0)]);
        let end = dynamic + entries.len() * 16;
        let mut data = vec![0u8; end];
        data[..6].copy_from_slice(b"\x7fELF\x02\x01");
        data[0x10..0x12].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        data[0x20..0x28].copy_from_slice(&(phoff as u64).to_le_bytes());
        data[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        data[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        let ph = |data: &mut [u8], at: usize, kind: u32, offset: u64, vaddr: u64, size: u64| {
            data[at..at + 4].copy_from_slice(&kind.to_le_bytes());
            data[at + 0x08..at + 0x10].copy_from_slice(&offset.to_le_bytes());
            data[at + 0x10..at + 0x18].copy_from_slice(&vaddr.to_le_bytes());
            data[at + 0x20..at + 0x28].copy_from_slice(&size.to_le_bytes());
        };
        ph(&mut data, phoff, 1, 0, VADDR, end as u64);
        ph(&mut data, phoff + 56, 2, dynamic as u64, VADDR + dynamic as u64, (entries.len() * 16) as u64);
        data[strtab..strtab + strings.len()].copy_from_slice(&strings);
        for (i, (tag, value)) in entries.iter().enumerate() {
            let at = dynamic + i * 16;
            data[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            data[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        data
    }

    #[test]
    fn the_linux_plugin_is_a_shared_object() {
        assert_eq!(plugin_file_name("linux"), "librustc_codegen_whizzler.so");
        assert_eq!(plugin_file_name("macos"), "librustc_codegen_whizzler.dylib");
        assert_eq!(plugin_file_name("windows"), "rustc_codegen_whizzler.dll");
        assert_eq!(PLUGIN, plugin_file_name(std::env::consts::OS));
        #[cfg(target_os = "linux")]
        assert!(PLUGIN.ends_with(".so"));
    }

    #[test]
    fn elf_plugins_name_their_rustc_driver_in_the_dynamic_section() {
        const DRIVER: &str = "rustc_driver-0123456789abcdef";
        let libs = ["libstd-fedcba9876543210.so", &format!("lib{DRIVER}.so"), "libc.so.6"];
        for padding in [0, 128 << 10] {
            let elf = fake_elf(&libs, padding);
            assert_eq!(elf_needed(&elf), Some(libs.to_vec()));
            // Not the symbol names before it, even past the first 64 KiB.
            assert_eq!(elf_plugin_driver(&elf).as_deref(), Some(DRIVER));
            assert_eq!(scan_plugin_driver(&elf).as_deref(), Some(DRIVER));
        }
        // An ELF plugin without the driver, a truncated one, and Mach-O.
        let without = fake_elf(&["libstd-fedcba9876543210.so", "librustc_driver-xyz.so"], 0);
        assert_eq!(elf_plugin_driver(&without), None);
        let full = fake_elf(&libs, 0);
        for cut in [3, 16, 64, 100, full.len() - 20] {
            assert_eq!(elf_plugin_driver(&full[..cut]), None, "cut at {cut}");
        }
        let mut big_endian = full.clone();
        big_endian[5] = 2;
        assert_eq!(elf_needed(&big_endian), None);
        let macho = b"\xcf\xfa\xed\xfe....@rpath/librustc_driver-0123456789abcdef.dylib\0";
        assert_eq!(elf_needed(macho), None);
        assert_eq!(scan_plugin_driver(macho).as_deref(), Some(DRIVER));
    }

    #[test]
    fn an_elf_plugin_finds_the_toolchain_with_its_driver() {
        let home = store::test_dir("elf-driver");
        let lib = home.join("toolchains/nightly-2026-11-13-x86_64-unknown-linux-gnu/lib");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("librustc_driver-0123456789abcdef.so"), "").unwrap();
        let sysroot = lib.parent().unwrap();
        assert!(has_driver(sysroot, "rustc_driver-0123456789abcdef"));
        assert!(!has_driver(sysroot, "rustc_driver-fedcba9876543210"));
        let elf = fake_elf(&["librustc_driver-0123456789abcdef.so"], 0);
        assert!(has_driver(sysroot, &elf_plugin_driver(&elf).unwrap()));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn only_this_host_s_rustc_loads_the_plugin() {
        assert_eq!(host_mismatch(HOST_TARGET), None);
        let other = if HOST_TARGET == "x86_64-unknown-linux-gnu" { "aarch64-unknown-linux-gnu" } else { "x86_64-unknown-linux-gnu" };
        assert!(host_mismatch(other).unwrap().contains(&format!("requires a {HOST_TARGET} host (host is {other})")));
        for host in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            assert!(crate::wrapper::host_supported(host), "{host}");
            assert!(crate::wrapper::supported_target(host), "{host}");
        }
        for host in ["aarch64-unknown-linux-musl", "riscv64gc-unknown-linux-gnu", "x86_64-apple-darwin", "i686-unknown-linux-gnu"] {
            assert!(!crate::wrapper::host_supported(host), "{host}");
        }
        #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "aarch64"))]
        assert_eq!(HOST_TARGET, "aarch64-unknown-linux-gnu");
        #[cfg(all(target_os = "linux", target_env = "gnu", target_arch = "x86_64"))]
        assert_eq!(HOST_TARGET, "x86_64-unknown-linux-gnu");
    }

    #[cfg(unix)]
    #[test]
    fn plugins_other_users_could_replace_are_untrusted() {
        use std::os::unix::fs::PermissionsExt;
        let dir = store::test_dir("plugin-trust").canonicalize().unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        let md = fs::metadata(&dir).unwrap();
        let (uid, gid) = (md.uid(), md.gid());
        // The test's group stands for this user's private group.
        let own_group = |g: u32| g == gid || g == 0;
        let check = |path: &Path| resolve_trusted(path, false, uid, &own_group).err();
        let chmod = |path: &Path, mode| fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        chmod(&plugin, 0o644);
        assert_eq!(check(&plugin), None);
        assert_eq!(resolve_trusted(&plugin, false, uid, &own_group), Ok(plugin.clone()));
        if uid != 0 {
            assert!(resolve_trusted(&plugin, false, uid + 1, &own_group).unwrap_err().contains("belongs to another user"));
        }
        chmod(&plugin, 0o666);
        assert!(check(&plugin).unwrap().contains("writable by every user"));
        // The user's private group may write; a shared one (macOS's
        // `staff`) or another group may not.
        chmod(&plugin, 0o664);
        assert_eq!(check(&plugin), None);
        assert!(resolve_trusted(&plugin, false, uid, &|g| g == 0).unwrap_err().contains("writable by group"));
        chmod(&plugin, 0o644);
        // A directory above it that everyone can write to, unless it is sticky.
        chmod(&dir, 0o777);
        assert!(check(&plugin).unwrap().contains("the directory"));
        chmod(&dir, 0o1777);
        assert_eq!(check(&plugin), None);
        chmod(&dir, 0o755);
        // A trusted link to a plugin in an open directory, and an open
        // directory holding a link to a trusted plugin.
        let open = dir.join("open");
        fs::create_dir(&open).unwrap();
        chmod(&open, 0o777);
        let elsewhere = open.join(PLUGIN);
        fs::write(&elsewhere, "plugin").unwrap();
        chmod(&elsewhere, 0o644);
        let link = dir.join("link");
        std::os::unix::fs::symlink(&elsewhere, &link).unwrap();
        assert!(check(&link).unwrap().contains("open"));
        fs::remove_file(&elsewhere).unwrap();
        std::os::unix::fs::symlink(&plugin, &elsewhere).unwrap();
        assert!(check(&elsewhere).unwrap().contains("open"));
        // An intermediate link: `dir/via` -> `open/sub`, a directory others
        // could swap, even though the file it reaches is trusted.
        let sub = open.join("sub");
        fs::create_dir(&sub).unwrap();
        fs::write(sub.join(PLUGIN), "plugin").unwrap();
        std::os::unix::fs::symlink(&sub, dir.join("via")).unwrap();
        assert!(check(&dir.join("via").join(PLUGIN)).unwrap().contains("open"));
        // A relative link through a trusted directory resolves to the real
        // path, which is what rustc gets.
        chmod(&open, 0o755);
        std::os::unix::fs::symlink(format!("open/../open/sub/{PLUGIN}"), dir.join("relative")).unwrap();
        assert_eq!(resolve_trusted(&dir.join("relative"), false, uid, &own_group), Ok(sub.join(PLUGIN)));
        // What cannot be inspected is not trusted.
        assert!(check(&dir.join("missing")).unwrap().contains("cannot inspect"));
        std::os::unix::fs::symlink("loop", dir.join("loop")).unwrap();
        assert!(check(&dir.join("loop")).unwrap().contains("too many symbolic links"));
        assert!(check(&dir).unwrap().contains("not a regular file"));
        assert_eq!(resolve_trusted(&dir, true, uid, &own_group), Ok(dir.clone()));
        fs::remove_dir_all(dir).unwrap();
    }

    /// The usual places on this machine pass with the real rules: root's
    /// directories, `/tmp` (a link to `/private/tmp` on macOS), the temporary
    /// directory (under `/var`, a link to `/private/var` on macOS) and home.
    #[cfg(unix)]
    #[test]
    fn standard_directories_are_trusted() {
        let temp = std::env::temp_dir();
        for dir in [Path::new("/"), Path::new("/tmp"), temp.as_path()] {
            assert_eq!(untrusted_dir(dir), None, "{}", dir.display());
        }
        let dir = store::test_dir("plugin-trust-standard");
        let plugin = dir.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        assert_eq!(trusted_plugin(&plugin), Ok(plugin.canonicalize().unwrap()));
        fs::remove_dir_all(dir).unwrap();
        if let Some(home) = std::env::home_dir() {
            // CI homes can be anything; only check one that looks private.
            if fs::metadata(&home).is_ok_and(|md| md.uid() == unsafe { libc::geteuid() } && md.mode() & 0o022 == 0) {
                assert_eq!(untrusted_dir(&home), None);
            }
        }
    }

    #[test]
    fn plugin_driver_hash_crosses_the_prefix_boundary() {
        const DRIVER: &str = "rustc_driver-0123456789abcdef";
        let mut data = vec![0; (64 << 10) - "rustc_driver-0123456789".len()];
        data.extend_from_slice(DRIVER.as_bytes());
        data.push(0);
        assert_eq!(scan_plugin_driver(&data).as_deref(), Some(DRIVER));
    }

    #[test]
    fn session_files_live_in_a_fresh_private_directory() {
        let (dir, log) = private_session().unwrap();
        let tmp = std::env::temp_dir();
        // Not a guessable name straight in the shared temporary directory.
        assert_ne!(log.parent(), Some(tmp.as_path()));
        assert_eq!(log.parent(), Some(dir.path()));
        for sibling in [crate::wrapper::link_tools_file(&log), crate::wrapper::memo_dir(&log)] {
            assert_eq!(sibling.parent(), Some(dir.path()), "{}", sibling.display());
        }
        #[cfg(unix)]
        assert_eq!(fs::metadata(dir.path()).unwrap().mode() & 0o777, 0o700);
        let (other, _) = private_session().unwrap();
        assert_ne!(other.path(), dir.path());
        let path = dir.path().to_path_buf();
        drop(dir);
        assert!(!path.exists());
    }


    #[cfg(unix)]
    #[test]
    fn selected_rustup_toolchain_wins_over_a_newer_nightly_directory() {
        use std::os::unix::fs::PermissionsExt;
        let home = store::test_dir("rustup-selection");
        for (dir, release) in [("nightly", "1.102.0-nightly"), ("nightly-2026-11-13", "1.101.0-nightly")] {
            let bin = home.join("toolchains").join(format!("{dir}-{HOST_TARGET}")).join("bin");
            fs::create_dir_all(&bin).unwrap();
            let rustc = bin.join("rustc");
            fs::write(&rustc, format!("#!/bin/sh\necho 'rustc {release}'\necho 'host: {HOST_TARGET}'\necho 'release: {release}'\n")).unwrap();
            fs::set_permissions(&rustc, fs::Permissions::from_mode(0o755)).unwrap();
            fs::write(bin.join("cargo"), "#!/bin/sh\necho 'cargo 1.102.0-nightly'\n").unwrap();
            fs::set_permissions(bin.join("cargo"), fs::Permissions::from_mode(0o755)).unwrap();
        }
        let select = |name| find_rustup_toolchain(&home, Some((name, Source::Argument)), &[], None).unwrap();
        let pinned = select("nightly-2026-11-13");
        assert!(pinned.version.contains("release: 1.101.0-nightly"), "{}", pinned.version);
        let full = format!("nightly-2026-11-13-{HOST_TARGET}");
        assert!(select(&full).version.contains("1.101.0"));
        assert!(find_rustup_toolchain(&home, None, &[], None).unwrap().version.contains("1.102.0"));

        // The plugin's toolchain, under its full name or not, comes before a
        // newer `nightly`, and after a selected one.
        let plugin = home.join(PLUGIN);
        fs::write(&plugin, "plugin").unwrap();
        let mark = |toolchain: Option<&str>| {
            let marker = Marker { version: pinned.version.clone(), toolchain: toolchain.map(str::to_owned) };
            fs::write(version_marker(&plugin), marker.to_text()).unwrap();
        };
        let default = || find_rustup_toolchain(&home, None, std::slice::from_ref(&plugin), None).unwrap();
        for name in ["nightly-2026-11-13", &full] {
            mark(Some(name));
            let tc = default();
            assert_eq!((tc.source, tc.name().as_deref()), (Source::Marker, Some("nightly-2026-11-13")));
            assert_eq!(plugin_mismatch(&plugin, &tc), None);
        }
        let nightly = find_rustup_toolchain(&home, Some(("nightly", Source::Env)), std::slice::from_ref(&plugin), None).unwrap();
        assert_eq!(nightly.source, Source::Env);
        assert!(plugin_mismatch(&plugin, &nightly).unwrap().contains("built for `rustc 1.101.0-nightly`, not `rustc 1.102.0-nightly`"));
        // Not installed, or an older marker: `nightly`.
        for name in [Some("nightly-2026-11-01"), None] {
            mark(name);
            assert_eq!(default().source, Source::Nightly);
        }
        // Unless the plugin says which rustc it links against.
        let lib = pinned.sysroot().join("lib");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("librustc_driver-0123456789abcdef.dylib"), "").unwrap();
        fs::write(&plugin, b"rustc_driver-x \0@rpath/librustc_driver-0123456789abcdef.dylib\0").unwrap();
        assert_eq!((default().source, default().name().as_deref()), (Source::Plugin, Some("nightly-2026-11-13")));
        fs::remove_file(version_marker(&plugin)).unwrap();
        assert_eq!(default().source, Source::Plugin);
        assert!(plugin_mismatch(&plugin, &nightly).unwrap().contains("rustc_driver-0123456789abcdef"));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn markers_name_the_toolchain_and_the_older_ones_still_read() {
        let version = "rustc 1.102.0-nightly (8eb778d04 2026-11-12)\ncommit-hash: 8eb778d04094\nhost: h\n";
        let marker = Marker { version: version.into(), toolchain: Some("nightly-2026-11-13".into()) };
        assert_eq!(marker.to_text(), format!("{version}toolchain: nightly-2026-11-13\n"));
        assert_eq!(Marker::parse(&marker.to_text()), marker);
        assert_eq!(Marker::parse(version), Marker { version: version.into(), toolchain: None });
        assert_eq!(Marker::parse(&format!("{version}toolchain:\n")).toolchain, None);
        let tc = |version: &str| Toolchain { cargo: PathBuf::new(), rustc: PathBuf::new(), version: version.into(), source: Source::Nightly };
        assert!(marker.built_for(&tc(version)));
        assert!(!marker.built_for(&tc(&version.replace("8eb778d04094", "6181cc4f077f"))));
    }

    #[test]
    fn a_floating_nightly_is_recorded_under_its_date() {
        let home = store::test_dir("nightly-date");
        let dir = home.join("toolchains").join(format!("nightly-{HOST_TARGET}"));
        fs::create_dir_all(dir.join("lib/rustlib")).unwrap();
        let tc = Toolchain { cargo: PathBuf::new(), rustc: dir.join("bin/rustc"), version: String::new(), source: Source::Nightly };
        assert_eq!(tc.pinned_name().as_deref(), Some("nightly"));
        fs::write(dir.join("lib/rustlib/multirust-channel-manifest.toml"), "manifest-version = \"2\"\ndate = \"2026-11-29\"\n").unwrap();
        assert_eq!(tc.pinned_name().as_deref(), Some("nightly-2026-11-29"));
        assert_eq!(tc.name().as_deref(), Some("nightly"));
        fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn a_build_llvm_got_by_accident_has_one_frontend_thread() {
        assert_eq!(frontend_threads(4, false, false), Some(4));
        assert_eq!(frontend_threads(4, false, true), Some(1));
        assert_eq!(frontend_threads(1, false, true), Some(1));
        assert_eq!(frontend_threads(6, true, true), Some(6));
        assert_eq!(frontend_threads(1, true, true), None);
        assert_eq!(frontend_threads(1, true, false), None);
        assert_eq!(frontend_threads(1, false, false), None);
        let warning = broken_warning("the whizzler plugin is missing");
        assert!(warning.contains("whizzler doctor") && warning.contains("whizzler setup") && !warning.contains('\n'));
    }

    #[test]
    fn local_library_selection_skips_resolution_only_for_known_roots() {
        let dir = crate::store::test_dir("local-rlib");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(dir.join("Cargo.toml"), "[package]\nname='example'\nversion='1.0.0'\n").unwrap();
        let selection = |cmd: &str| local_rlib_selection(&cmd.split_whitespace().map(String::from).collect::<Vec<_>>(), &dir, read_manifest(&dir).as_ref(), |_, _, _| None);
        assert_eq!(selection("build --release -j4 --features=one,two"), Some(false));
        fs::write(dir.join("src/lib.rs"), "").unwrap();
        assert_eq!(selection("build -j 4 --manifest-path Cargo.toml --all-features"), Some(true));
        assert_eq!(selection("build --lib --bin test --offline"), Some(true));
        assert_eq!(selection("build -p example --bin test --target=x86_64-unknown-linux-gnu"), Some(false));
        assert_eq!(selection("b --bins --bin=other"), Some(false));
        assert_eq!(selection("build --tests --bench=perf --keep-going --timings"), Some(false));
        assert_eq!(selection("build --bins --config local.toml"), Some(false));
        assert_eq!(selection("build --config=local.toml --lib"), None);
        assert_eq!(selection("build --benches --lib"), Some(true));
        assert_eq!(selection("build --bench perf --example rlib"), None);
        assert_eq!(selection("build --all-targets --bins"), None);
        assert_eq!(selection("build --package=example"), None);
        assert_eq!(selection("build -pexample -Fone --bin test"), Some(false));
        for (flags, all, names, roots) in [
            ("build --workspace", true, vec![], RlibRoots::Library),
            ("build -p a --package=b", false, vec!["a", "b"], RlibRoots::Library),
            ("build -pa -Fone --package=b", false, vec!["a", "b"], RlibRoots::Library),
            ("build --config=mirror.toml --lib", false, vec![], RlibRoots::Library),
            ("build --bench perf --example foo", false, vec![], RlibRoots::Examples),
            ("build --lib --examples", false, vec![], RlibRoots::LibraryAndExamples),
            ("build --all-targets --bins", false, vec![], RlibRoots::LibraryAndExamples),
        ] {
            let args = flags.split_whitespace().map(String::from).collect::<Vec<_>>();
            assert_eq!(local_rlib_selection(&args, &dir, None, |w, p, r| Some(w == all && p == names && r == roots)), Some(true));
        }
        fs::write(dir.join("Cargo.toml"), "[package]\nautolib=false\n").unwrap();
        assert_eq!(selection("build"), Some(false));
        fs::write(dir.join("Cargo.toml"), "[package]\n[lib]\nproc-macro=true\n").unwrap();
        assert_eq!(selection("build"), None);
        fs::write(dir.join("Cargo.toml"), "[package]\n[workspace]\ndefault-members=['member']\n").unwrap();
        assert_eq!(selection("build"), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn gc_limits_reject_invalid_numbers() {
        assert_eq!(parse_size("0"), Some(0));
        assert_eq!(parse_size("1.25M"), Some(1_250_000));
        assert_eq!(parse_size("18446744073709551615"), Some(u64::MAX));
        assert_eq!(parse_size("18446744073709551K"), Some(18_446_744_073_709_551_000));
        for invalid in ["-1", "-1e-999", "NaN", "inf", "1e99G", "18446744073709551616", "18446744073709552K"] {
            assert_eq!(parse_size(invalid), None, "{invalid}");
        }
        assert_eq!(parse_age("0"), Some(Duration::ZERO));
        assert_eq!(parse_age("0.5d"), Some(Duration::from_secs(43200)));
        for invalid in ["-1", "-1e-999", "NaN", "inf", "1e99", "1dd"] {
            assert_eq!(parse_age(invalid), None, "{invalid}");
        }
    }

    fn parse(s: &str) -> CargoArgs {
        parse_cargo_args(&s.split_whitespace().map(str::to_string).collect::<Vec<_>>())
    }

    #[test]
    fn target_list_needs_cargo_only_when_resolution_is_ambiguous() {
        let root = std::env::temp_dir().join(format!("whizzler-config-list-{}", std::process::id()));
        let local = root.join("local");
        let parent = root.join("parent");
        fs::create_dir_all(&local).unwrap();
        fs::create_dir_all(&parent).unwrap();
        let read = |env| read_targets([local.clone(), parent.clone()].into_iter(), env).unwrap();

        let config = root.join("targets.toml");
        fs::write(&config, "build.target = ['one', 'two']").unwrap();
        #[cfg(windows)]
        fs::hard_link(&config, parent.join("config.toml")).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&config, parent.join("config.toml")).unwrap();
        assert_eq!(read(None).unwrap(), ["one", "two"]);
        assert!(read(Some(OsStr::new("three"))).is_none());

        fs::write(local.join("config"), "build.target = ['local']").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "include = ['other.toml']").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "build.target = 'scalar'").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "invalid = [").unwrap();
        assert!(read(None).is_none());
        fs::write(&config, "net.offline = true").unwrap();
        assert_eq!(read(None).unwrap(), ["local"]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cargo_fingerprint_tracks_backend_contents_and_codegen_settings() {
        let key = |pairs: &[(&str, &str)]| compilation_config(pairs.iter().map(|(k, v)| (k.into(), v.into())), std::iter::empty());
        let base = [("__WHIZZLER_BACKEND_ID", "whizzler:old"), ("WHIZZLER_LTO", "auto")];
        assert_eq!(key(&base), key(&[base[1], base[0]]));
        // Pinned again after the rename from flint, which renamed the hashed tag and variables (`flint-cargo-config-v3`,
        // `__FLINT_BACKEND_ID`, `FLINT_LTO`, …) and nothing else: spelled `flint`, these inputs give the old pin,
        // bdb15c54f1ffa6ce….
        assert_eq!(key(&base), "3c9d5a97987effe8f5990f07540086b87417f1a210d47620dd0373bd97cacfac");
        for extra in [
            ("__WHIZZLER_BACKEND_ID", "whizzler:new"),
            ("__WHIZZLER_UNWIND", "1"),
            ("__WHIZZLER_RELOCATE", "1"),
            ("WHIZZLER_OPT", "0"),
            ("WHIZZLER_LTO", "0"),
        ] {
            assert_ne!(key(&base), key(&[base[0], base[1], extra]), "{extra:?}");
        }
        assert_ne!(key(&base), key(&[("WHIZZLER_LTO", "auto")]));
        for extra in [
            ("WHIZZLER_HOME", "/elsewhere"), ("WHIZZLER_STORE", "/store"),
            ("WHIZZLER_VERBOSE", "1"), ("WHIZZLER_NATIVE_CACHE", "0"), ("WHIZZLER_HOST_MACROS", "1"),
            // A build unplugged half way goes on where it was.
            ("__WHIZZLER_THREADS", "4"), ("__WHIZZLER_LLVM_THREADS", "4"), ("WHIZZLER_THREADS", "4"),
            ("WHIZZLER_POWER", "eco"), ("WHIZZLER_JOBS", "2"), ("WHIZZLER_SCHEDULER", "0"), ("WHIZZLER_CODEGEN_THREADS", "2"),
        ] {
            assert_eq!(key(&base), key(&[base[0], base[1], extra]), "{extra:?}");
        }
        // `--host-macros` reaches cargo as what the wrapper is told: on or
        // off, and again when host code goes back to LLVM.
        let host = |generation| key(&[base[0], base[1], ("__WHIZZLER_HOST_MACROS", generation)]);
        assert_ne!(key(&base), host("1"));
        assert_ne!(host("1"), host("1-0123456789abcdef"));
    }

    #[test]
    fn cargo_fingerprint_applies_overrides_and_removals_before_hashing() {
        let inherited = [
            ("WHIZZLER_LTO", "auto"), ("__WHIZZLER_UNWIND", "1"), ("__WHIZZLER_HOST_MACROS", "1"),
            ("WHIZZLER_VERBOSE", "1"), ("MACOSX_DEPLOYMENT_TARGET", "14.0"), ("PATH", "inherited"),
        ];
        let mut cmd = Command::new("cargo");
        cmd.env("WHIZZLER_LTO", "0").env("MACOSX_DEPLOYMENT_TARGET", "15.0").env("PATH", "overridden")
            .env_remove("__WHIZZLER_UNWIND").env_remove("__WHIZZLER_HOST_MACROS");
        let env = |pairs: &[(&str, &str)]| pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).collect::<Vec<_>>();
        let expected = compilation_config(env(&[("WHIZZLER_LTO", "0"), ("MACOSX_DEPLOYMENT_TARGET", "15.0")]).into_iter(), std::iter::empty());
        assert_eq!(compilation_config(env(&inherited).into_iter(), cmd.get_envs()), expected);
        cmd.env("MACOSX_DEPLOYMENT_TARGET", "16.0");
        assert_ne!(compilation_config(env(&inherited).into_iter(), cmd.get_envs()), expected);
    }

    #[test]
    fn workspace_metadata_matches_default_members_and_package_selectors() {
        use serde_json::json;
        let metadata = json!({
            "workspace_default_members": ["member#bin"],
            "packages": [
                {"name": "app", "id": "member#bin", "targets": [{"kind": ["bin"], "crate_types": ["bin"]}]},
                {"name": "lib", "id": "member#lib", "targets": [{"kind": ["lib"], "crate_types": ["lib"]}]},
                {"name": "demo", "id": "member#example", "targets": [{"kind": ["example"], "crate_types": ["rlib"]}]},
            ],
        });
        assert_eq!(metadata_publishes_rlib(&metadata, false, &[], RlibRoots::Library), Some(false));
        assert_eq!(metadata_publishes_rlib(&metadata, true, &[], RlibRoots::Library), Some(true));
        assert_eq!(metadata_publishes_rlib(&metadata, false, &["lib", "app", "lib"], RlibRoots::Library), Some(true));
        assert_eq!(metadata_publishes_rlib(&metadata, false, &["lib", "absent"], RlibRoots::Library), None);
        assert_eq!(metadata_publishes_rlib(&metadata, false, &["demo"], RlibRoots::Examples), None);
    }

    #[test]
    fn fallbacks_say_what_failed_and_what_whizzler_does() {
        let plain = fallback_warning("crc", "inline assembly", false);
        assert_eq!(plain, "whizzler: warning: the whizzler backend cannot compile `crc` yet (inline assembly): using LLVM for that crate and continuing the build");
        let reason = format!("{}could not be loaded by rustc (can't find crate for `mac`, compiling `app`)", crate::wrapper::HOST_REASON);
        assert_eq!(
            fallback_warning("mac", &reason, false),
            "whizzler: warning: the proc-macro `mac`, compiled by the whizzler backend, could not be loaded by rustc (can't find crate for `mac`, compiling `app`): \
             using LLVM for it and for the host libraries it links, and continuing the build"
        );
        assert!(fallback_warning("mac", &reason, true).ends_with("in an earlier build: `mac` and the host libraries it links are compiled with LLVM"));
    }

    #[test]
    fn doc_tests_get_the_backend() {
        assert_eq!(doctest_flags(None, None, false, "/p/lib f.dylib"), Some(("-Zcodegen-backend=/p/lib f.dylib".into(), true)));
        // The user's flags stay, in either form; the encoded one wins, as in cargo.
        assert_eq!(doctest_flags(None, Some("--cfg docsrs  -Dwarnings"), true, "/p"), Some(("--cfg\x1fdocsrs\x1f-Dwarnings\x1f-Zcodegen-backend=/p".into(), true)));
        assert_eq!(doctest_flags(Some("--cfg\x1fa b"), Some("-Dwarnings"), false, "/p"), Some(("--cfg\x1fa b\x1f-Zcodegen-backend=/p".into(), true)));
        // A backend the user chose is not replaced.
        assert_eq!(doctest_flags(None, Some("-Zcodegen-backend=cranelift"), false, "/p"), Some(("-Zcodegen-backend=cranelift".into(), false)));
        // Flags from a cargo config would be lost behind a variable.
        assert_eq!(doctest_flags(None, None, true, "/p"), None);
    }

    #[test]
    fn doctest_backend_gate_uses_each_rustdoc_invocations_target_and_panic_strategy() {
        let backend_flag = "-Zcodegen-backend=/whizzler/plugin";
        let keeps_backend = |host, flags: &[&str]| {
            let mut args: Vec<OsString> = ["--test", "src/lib.rs"].into_iter()
                .chain(flags.iter().copied()).chain([backend_flag]).map(OsString::from).collect();
            gate_doctest_backend(&mut args, OsStr::new(backend_flag), host);
            assert_eq!(args[1], "src/lib.rs");
            args.iter().any(|arg| arg == backend_flag)
        };
        let msvc = crate::wrapper::WINDOWS_MSVC;
        let gnu = "x86_64-pc-windows-gnu";
        assert!(!keeps_backend(gnu, &["--target", msvc]));
        assert!(keeps_backend(msvc, &["--target", gnu]));
        assert!(!keeps_backend(msvc, &[]));
        assert!(keeps_backend(gnu, &["--target=x86_64-pc-windows-msvc", "-Cpanic=abort"]));
        assert!(keeps_backend(msvc, &["-C", "panic=abort"]));
        assert!(!keeps_backend(msvc, &["-Cpanic=abort", "--codegen=panic=unwind"]));
        assert!(!keeps_backend(gnu, &["--target=wasm32-unknown-unknown"]));
        assert!(keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=abort"]));
        assert!(!keeps_backend(gnu, &["--target=wasm32-wasip1", "-Cpanic=abort", "--codegen=panic=unwind"]));
    }

    #[test]
    fn whizzler_flags_are_removed_and_the_rest_is_cargo_s() {
        let a = parse("build --release --llvm -p foo --features a,b");
        assert_eq!(a.cargo, ["build", "--release", "-p", "foo", "--features", "a,b"]);
        assert!(a.llvm && !a.unwind && !a.host_macros && a.profile == "release");
        let a = parse("build --host-macros --release -- --host-macros");
        assert_eq!(a.cargo, ["build", "--release", "--", "--host-macros"]);
        assert!(a.host_macros);
        assert_eq!(a.subcommand.as_deref(), Some("build"));

        let a = parse("+stable -Z unstable-options --config x=1 test --profile=ci --target wasm32-wasip1 -q -- --llvm --nocapture");
        assert_eq!(a.toolchain.as_deref(), Some("stable"));
        assert_eq!(a.subcommand.as_deref(), Some("test"));
        assert_eq!(a.cargo.join(" "), "-Z unstable-options --config x=1 test --profile=ci --target wasm32-wasip1 -q -- --llvm --nocapture");
        assert!(!a.llvm, "arguments after -- belong to the test binary");
        assert_eq!((a.profile.as_str(), a.targets.as_slice(), a.quiet), ("ci", &["wasm32-wasip1".to_string()][..], true));

        let a = parse("run --profile bench-fast --target=aarch64-apple-darwin");
        assert_eq!((a.profile.as_str(), a.targets[0].as_str()), ("bench-fast", "aarch64-apple-darwin"));
        assert_eq!(a.cargo.join(" "), "run --profile bench-fast --target=aarch64-apple-darwin");
        assert_eq!(parse("--version").subcommand, None);
        assert_eq!(parse("install ripgrep").profile, "release");
        assert_eq!(parse("install ripgrep").project, None);
        let a = parse("install --path app --debug");
        assert_eq!((a.profile.as_str(), a.project.as_deref()), ("dev", Some(Path::new("app"))));
        assert_eq!(parse("install --path=app --profile fast").profile, "fast");
        for flag in ["--manifest-path sub/Cargo.toml", "-m sub/Cargo.toml", "-msub/Cargo.toml", "-m=sub/Cargo.toml"] {
            assert_eq!(parse(&format!("build {flag}")).project.as_deref(), Some(Path::new("sub")), "{flag}");
        }
        assert_eq!(parse("build --path x").project, None);
    }

    #[test]
    fn every_command_has_a_kind_and_unknown_ones_pass_through() {
        assert_eq!(kind_of("build"), Kind::Codegen);
        assert_eq!(kind_of("r"), Kind::Codegen);
        assert_eq!(kind_of("test"), Kind::Tests);
        assert_eq!(kind_of("clippy"), Kind::Check);
        for plain in ["fmt", "metadata", "add", "tree", "update", "nextest", "clean", "new", "publish-something"] {
            assert_eq!(kind_of(plain), Kind::Plain, "{plain}");
        }
    }

    #[test]
    fn build_std_adds_the_flag_and_a_target() {
        let tc = Toolchain {
            cargo: "/tc/bin/cargo".into(),
            rustc: "/tc/bin/rustc".into(),
            version: "host: aarch64-apple-darwin\nrelease: 1.102.0-nightly\n".into(),
            source: Source::Nightly,
        };
        // No rust-src in that toolchain.
        assert!(build_std_args(&parse("build --release"), &tc, &[]).is_err());
        let dir = std::env::temp_dir().join(format!("whizzler-build-std-{}", std::process::id()));
        let lib = dir.join("lib/rustlib/src/rust/library/std");
        fs::create_dir_all(&lib).unwrap();
        fs::write(lib.join("Cargo.toml"), "").unwrap();
        let tc = Toolchain { cargo: dir.join("bin/cargo"), rustc: dir.join("bin/rustc"), ..tc };
        let args = |s: &str| {
            let parsed = parse(s);
            build_std_args(&parsed, &tc, &parsed.targets).map(|a| a.join(" "))
        };
        let configured = build_std_args(&parse("build --release"), &tc, &["aarch64-apple-ios-sim".into()]).unwrap();
        assert!(!configured.iter().any(|a| a.starts_with("--target")));
        assert_eq!(args("build --release").unwrap(), "build --release -Zbuild-std=std,panic_unwind,panic_abort --target=aarch64-apple-darwin");
        assert_eq!(
            args("run --target aarch64-apple-darwin -- --flag x").unwrap(),
            "run --target aarch64-apple-darwin -Zbuild-std=std,panic_unwind,panic_abort -- --flag x"
        );
        assert_eq!(args("build -Zbuild-std=core --target x").unwrap(), "build -Zbuild-std=core --target x");
        let wasm = build_std_args(&parse("build --release"), &tc, &["wasm32-wasip1".into()]).unwrap();
        assert_eq!(wasm.join(" "), "build --release -Zbuild-std=std,panic_abort");
        // No `-Zbuild-std` list fits wasm32 and a native target at once:
        // `panic_unwind` does not build for wasm32, the native one needs it.
        let mixed = build_std_args(&parse("build"), &tc, &["wasm32-unknown-unknown".into(), "aarch64-apple-darwin".into()]);
        assert!(mixed.unwrap_err().contains("wasm32 and native"));
        let both = build_std_args(&parse("build"), &tc, &["wasm32-unknown-unknown".into(), "wasm32-wasip1".into()]).unwrap();
        assert_eq!(both.join(" "), "build -Zbuild-std=std,panic_abort");
        assert!(args("test").is_err() && args("install --path .").is_err());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn workspace_rlib_shortcut_defers_ancestor_exclusions_to_cargo() {
        let dir = store::test_dir("workspace-excluded-rlib");
        let lib = dir.join("crates/lib");
        fs::create_dir_all(lib.join("src")).unwrap();
        fs::write(lib.join("Cargo.toml"), "[package]\nname = 'lib'\nversion = '0.1.0'\n").unwrap();
        fs::write(lib.join("src/lib.rs"), "").unwrap();
        fs::create_dir_all(dir.join("app/src")).unwrap();
        fs::write(dir.join("app/Cargo.toml"), "[package]\nname = 'app'\nversion = '0.1.0'\n").unwrap();
        fs::write(dir.join("app/src/main.rs"), "fn main() {}").unwrap();

        let manifest = dir.join("Cargo.toml");
        let members = "[workspace]\nresolver = '3'\nmembers = ['app', 'crates/*']\n";
        fs::write(&manifest, format!("{members}exclude = []\n")).unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true), Some(true));
        fs::write(&manifest, format!("{members}exclude = ['crates']\n")).unwrap();
        assert_eq!(fast_workspace_rlib_selection(&dir, true), None);
        let tc = Toolchain {
            cargo: env!("CARGO").into(),
            rustc: option_env!("RUSTC").unwrap_or("rustc").into(),
            version: String::new(),
            source: Source::Nightly,
        };
        assert_eq!(workspace_rlib_selection(&tc, &dir, &[], true, &[], RlibRoots::Library), Some(false));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn workspace_root_and_cold_targets() {
        let dir = store::test_dir("workspace-root");
        let root = dir.join("ws");
        fs::create_dir_all(root.join("crates/a/src")).unwrap();
        fs::write(root.join("Cargo.toml"), "[workspace]\nmembers = [\"crates/a\"]\n").unwrap();
        fs::write(root.join("crates/a/Cargo.toml"), "[package]\nname = \"a\"\n").unwrap();
        let real = root.canonicalize().unwrap();
        for start in ["", "crates/a", "crates/a/src"] {
            assert_eq!(workspace_root(&root.join(start)), Some(real.clone()), "{start}");
        }
        let alone = dir.join("alone");
        fs::create_dir_all(&alone).unwrap();
        fs::write(alone.join("Cargo.toml"), "[package]\nname = \"b\"\n").unwrap();
        assert_eq!(workspace_root(&alone), Some(alone.canonicalize().unwrap()));

        let target = root.join("target");
        let triple = ["aarch64-apple-darwin".to_string()];
        assert!(cold_profile(&target, "dev", &[]) && cold_profile(&target, "release", &[]));
        fs::create_dir_all(target.join("debug")).unwrap();
        assert!(!cold_profile(&target, "dev", &[]) && !cold_profile(&target, "test", &[]) && cold_profile(&target, "release", &[]));
        assert!(cold_profile(&target, "dev", &triple));
        fs::create_dir_all(target.join("aarch64-apple-darwin/debug")).unwrap();
        assert!(!cold_profile(&target, "dev", &triple));
        let args = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        assert_eq!(target_dir_arg(&args("build --target-dir a")), Some("a".into()));
        assert_eq!(target_dir_arg(&args("run --target-dir=b -- --target-dir c")), Some("b".into()));
        assert_eq!(target_dir_arg(&args("build")), None);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn panic_strategy_comes_from_the_profile() {
        let manifest = toml_edit::Document::parse("\
            [profile.release]\npanic = 'abort' # no unwinding\nlto = true\n\
            [profile.'ci']\ninherits = 'release'\nlto = false\n\
            [profile.ship]\ninherits = 'release'\n\
            [profile.dev]\npanic = 'unwind'\n\
            [profile.fast]\ninherits = 'dev'\npanic = 'abort'\nlto = 'off'\n").unwrap();
        for (name, panic, lto, release) in [
            ("release", Some("abort"), Some("true"), true),
            ("ci", Some("abort"), Some("false"), true),
            ("ship", Some("abort"), Some("true"), true),
            ("dev", Some("unwind"), None, false),
            ("fast", Some("abort"), Some("off"), false),
            ("bench", None, None, true),
            ("test", None, None, false),
            ("unknown", None, None, false),
        ] {
            let profile = profile_settings(Some(&manifest), name);
            assert_eq!((profile.panic, profile.lto, profile.release), (panic, lto, release), "{name}");
        }
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_size("500M"), Some(500_000_000));
        assert_eq!(parse_size("2g"), Some(2_000_000_000));
        assert_eq!(parse_size("1024"), Some(1024));
        assert_eq!(parse_size("x"), None);
    }






    /// A tool replaced by another of the same length and modification time
    /// (renamed over it, as when a toolchain directory is moved) is asked
    /// again, not answered from the first one's cache.
    #[cfg(unix)]
    #[test]
    fn a_replaced_tool_is_not_answered_from_the_cache() {
        use std::os::unix::fs::PermissionsExt;
        let dir = crate::store::test_dir("tool-version-cache");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let script = |name: &str, hash: &str| {
            let path = dir.join(name);
            fs::write(&path, format!("#!/bin/sh\nprintf 'rustc 1.0.0 ({hash})\nhost: x\n'\n")).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
            path
        };
        let (rustc, other) = (script("rustc", "aaaaaaaaa"), script("other", "bbbbbbbbb"));
        assert!(rustc_version(&rustc).unwrap().contains("aaaaaaaaa"));
        // Same path, length and modification time; another file.
        let time = fs::metadata(&rustc).unwrap().modified().unwrap();
        fs::rename(&other, &rustc).unwrap();
        fs::File::options().write(true).open(&rustc).unwrap().set_modified(time).unwrap();
        assert!(rustc_version(&rustc).unwrap().contains("bbbbbbbbb"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cargo_config_mentions_from_follows_the_directory() {
        let dir = store::test_dir("config-mentions-from");
        let caller = dir.join("caller");
        let target = dir.join("other");
        fs::create_dir_all(&caller).unwrap();
        fs::create_dir_all(target.join(".cargo")).unwrap();
        fs::write(target.join(".cargo/config.toml"), "[build]\nrustdocflags = [\"--cfg\", \"docsrs\"]\n").unwrap();
        assert!(!cargo_config_mentions_from(&caller, &["rustdocflags"]));
        assert!(cargo_config_mentions_from(&target, &["rustdocflags"]));
        let parsed = parse("-Z unstable-options -C other build");
        assert_eq!(invocation_dir(&parsed), std::env::current_dir().unwrap().join("other"));
        let nested = caller.join("nested");
        fs::create_dir_all(&nested).unwrap();
        let up = format!("{}/nested/..", caller.display());
        assert_eq!(
            invocation_dir(&parse(&format!("-Z unstable-options -C {up} build"))),
            fs::canonicalize(&caller).unwrap()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn exdev_note_parses_session_log_once_and_does_not_affect_summary() {
        assert_eq!(cross_device_note(""), None);
        assert_eq!(cross_device_note("hit\tfoo\t1024\t10\tcloned\n"), None);
        assert_eq!(cross_device_note("exdev\t\n"), None);

        let log = "miss\ta\t0\t5\tstored\nexdev\t/mnt/ssd/whizzler-store\nexdev\t/mnt/ssd/whizzler-store\nhit\tb\t2048\t20\tcopy\n";
        let note = cross_device_note(log).expect("expected exdev note");
        assert_eq!(
            note,
            "whizzler: note: store (/mnt/ssd/whizzler-store) and target are on different filesystems; reflinks disabled — move store with 'whizzler store config set --project <path>'"
        );
        let summary = summarize_session_log(log).expect("expected summary");
        assert!(summary.contains("1 unit from the store"), "{summary}");
        assert!(summary.contains("1 compiled (1 added to the store)"), "{summary}");
    }

    #[test]
    fn macho_backend_dylib_path_reads_lc_load_dylib_and_computes_relocatable_path() {
        // Minimal 64-bit Mach-O header with two LC_LOAD_DYLIB commands:
        // first libSystem, second the build-tree librustc_codegen_whizzler.dylib.
        let mut buf = vec![0u8; 32];
        buf[0..4].copy_from_slice(&0xfeed_facfu32.to_le_bytes());
        buf[16..20].copy_from_slice(&2u32.to_le_bytes()); // ncmds = 2
        let push_load_dylib = |out: &mut Vec<u8>, path: &str| {
            let start = out.len();
            let mut cmd = Vec::new();
            cmd.extend_from_slice(&0x0cu32.to_le_bytes()); // LC_LOAD_DYLIB
            cmd.extend_from_slice(&0u32.to_le_bytes()); // cmdsize placeholder
            cmd.extend_from_slice(&24u32.to_le_bytes()); // name offset
            cmd.extend_from_slice(&[0u8; 12]); // timestamp, current_version, compat_version
            cmd.extend_from_slice(path.as_bytes());
            cmd.push(0);
            while cmd.len() % 8 != 0 {
                cmd.push(0);
            }
            let size = cmd.len() as u32;
            cmd[4..8].copy_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&cmd);
            let _ = start;
        };
        push_load_dylib(&mut buf, "/usr/lib/libSystem.B.dylib");
        let build_path = "/tmp/target/release/build/rustc_codegen_whizzler/abc/out/librustc_codegen_whizzler.dylib";
        push_load_dylib(&mut buf, build_path);
        assert_eq!(macho_backend_dylib_path(&buf).as_deref(), Some(build_path));

        let backend_dir = Path::new("/Users/me/.whizzler/backend");
        assert_eq!(
            desired_daemon_backend_load_path(backend_dir, &backend_dir.join("librustc_codegen_whizzler.dylib")),
            "@executable_path/../backend/librustc_codegen_whizzler.dylib"
        );
        assert_eq!(
            desired_daemon_backend_load_path(backend_dir, &backend_dir.join("nightly-2026/librustc_codegen_whizzler.dylib")),
            "@executable_path/../backend/nightly-2026/librustc_codegen_whizzler.dylib"
        );
    }
}
