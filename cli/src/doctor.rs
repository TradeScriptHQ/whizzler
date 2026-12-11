//! `whizzler doctor`: whether the installation works, and how to fix it.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::front::{self, Marker, Source, Toolchain, project_toolchain};
use crate::store::{self, ResolvedStore, Store, format_bytes};
use crate::wrapper::{self, HOST_TARGET};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Pass,
    /// whizzler works, less well than it could.
    Warn,
    /// Builds do not get the whizzler backend, or fail.
    Fail,
}

#[derive(Debug)]
pub struct Check {
    level: Level,
    what: &'static str,
    found: String,
    /// What to do about it.
    fix: Option<String>,
}

impl Check {
    fn new(level: Level, what: &'static str, found: impl Into<String>) -> Check {
        Check { level, what, found: found.into(), fix: None }
    }

    fn fix(mut self, fix: impl Into<String>) -> Check {
        self.fix = Some(fix.into());
        self
    }
}

impl fmt::Display for Check {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:<9}  {}", self.what, self.found)?;
        match &self.fix {
            Some(fix) => write!(f, "\n           {fix}"),
            None => Ok(()),
        }
    }
}

/// The first `name` on PATH that can be run.
fn on_path(name: &str) -> Option<PathBuf> {
    let dirs: Vec<PathBuf> = std::env::split_paths(&std::env::var_os("PATH")?).collect();
    #[cfg(unix)]
    return crate::native_cache::find(&dirs, name.as_ref());
    #[cfg(not(unix))]
    dirs.iter().map(|d| d.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))).find(|p| p.is_file())
}

fn path_hint(dir: &Path) -> String {
    let dir = dir.display();
    if cfg!(windows) {
        return format!("$env:Path = \"{dir};$env:Path\"");
    }
    let shell = std::env::var("SHELL").unwrap_or_default();
    match shell.rsplit('/').next() {
        Some("fish") => format!("fish_add_path --move {dir}"),
        Some(sh @ ("zsh" | "bash")) => format!("export PATH=\"{dir}:$PATH\"   # in ~/.{sh}rc"),
        _ => format!("export PATH=\"{dir}:$PATH\"   # in your shell's profile"),
    }
}

pub fn install_hint(toolchain: &str) -> String {
    format!("rustup toolchain install {toolchain} --profile minimal")
}

/// Is `whizzler` the one `whizzler setup` installed (or this one)?
pub fn whizzler_on_path() -> Option<Check> {
    const WHAT: &str = "PATH";
    let bin = store::whizzler_home().join("bin");
    let installed = bin.join(format!("whizzler{}", std::env::consts::EXE_SUFFIX));
    let installed_here = installed.is_file();
    let same = |a: &Path, b: &Path| a.canonicalize().is_ok_and(|a| b.canonicalize().is_ok_and(|b| a == b));
    Some(match on_path("whizzler") {
        Some(found) if installed_here && same(&found, &installed) => Check::new(Level::Pass, WHAT, found.display().to_string()),
        // Foundry has a `whizzler` too.
        Some(found) if installed_here => {
            Check::new(Level::Warn, WHAT, format!("`whizzler` is {}, not {}", found.display(), installed.display())).fix(path_hint(&bin))
        }
        None if installed_here => Check::new(Level::Warn, WHAT, format!("{} is not on PATH", bin.display())).fix(path_hint(&bin)),
        Some(found) if std::env::current_exe().is_ok_and(|exe| same(&found, &exe)) => {
            Check::new(Level::Pass, WHAT, format!("{} (not installed by `whizzler setup`)", found.display()))
        }
        Some(found) => Check::new(Level::Warn, WHAT, format!("`whizzler` is {}, another program", found.display())).fix("whizzler setup"),
        None => Check::new(Level::Warn, WHAT, "no `whizzler` on PATH").fix("whizzler setup"),
    })
}

/// ccache, for the C and C++ of build scripts, or the built-in cache that
/// takes its place (see `native_cache.rs`).
#[cfg(not(unix))]
pub fn ccache() -> Option<Check> {
    None
}

#[cfg(unix)]
pub fn ccache() -> Option<Check> {
    const WHAT: &str = "ccache";
    let built_in = |why: &str| Check::new(Level::Pass, WHAT, format!("{why}: C and C++ objects are cached in {}", crate::native_objects::default_root().display()));
    let setting = std::env::var_os("WHIZZLER_NATIVE_CACHE");
    Some(if setting.as_deref() == Some(std::ffi::OsStr::new("0")) {
        Check::new(Level::Pass, WHAT, "off (WHIZZLER_NATIVE_CACHE=0)")
    } else if setting.as_deref() == Some(std::ffi::OsStr::new("1")) {
        built_in("not used (WHIZZLER_NATIVE_CACHE=1)")
    } else if let Some(found) = on_path("ccache") {
        Check::new(Level::Pass, WHAT, found.display().to_string())
    } else {
        built_in("not on PATH")
    })
}

fn first_line(version: &str) -> &str {
    version.lines().next().unwrap_or("?")
}

/// What a build without `+toolchain` would use, and why.
fn toolchain(tc: &Result<Toolchain, String>, marker: Option<&Marker>) -> Check {
    const WHAT: &str = "toolchain";
    let install = "rustup toolchain install 1.100.1, then build the plugin and run `whizzler setup`";
    // Whatever a build gets instead: the plugin's toolchain is broken.
    if let Some(pinned) = marker.and_then(|m| m.toolchain.as_deref())
        && !front::toolchain_chosen()
        && let Some(tool) = front::missing_tool(&front::rustup_home(), pinned)
    {
        return Check::new(Level::Fail, WHAT, format!("the pinned {pinned} has no working {tool}"))
            .fix(format!("rustup toolchain uninstall {pinned} && {}", install_hint(pinned)));
    }
    let tc = match tc {
        Ok(tc) => tc,
        Err(why) => return Check::new(Level::Fail, WHAT, why).fix(install),
    };
    let name = tc.name().unwrap_or_else(|| tc.rustc.display().to_string());
    let why = match tc.source {
        Source::WhizzlerCargo => "WHIZZLER_CARGO",
        Source::Argument => "+toolchain",
        Source::Env => "RUSTUP_TOOLCHAIN",
        Source::Project => "project rust-toolchain",
        Source::Default => "rustup default",
        Source::Marker => "pinned by `whizzler setup`",
        Source::Plugin => "the one the plugin links against",
        Source::Nightly => "floating",
        Source::Rustup => "rustup's choice",
    };
    let found = format!("{name} ({why}): {}", first_line(&tc.version));
    if let Some(why) = front::host_mismatch(tc.host()) {
        return Check::new(Level::Fail, WHAT, format!("{found}: {why}")).fix(install);
    }
    let floating = matches!(name.as_str(), "nightly" | "stable" | "beta");
    if (matches!(tc.source, Source::Marker | Source::Project) && !floating) || tc.source.chosen() {
        return Check::new(Level::Pass, WHAT, found);
    }
    if tc.source == Source::Default {
        let pinned_ok = !floating
            || marker
                .and_then(|m| m.toolchain.as_deref())
                .is_some_and(|p| front::toolchain_installed(&front::rustup_home(), p));
        if pinned_ok {
            return Check::new(Level::Pass, WHAT, found);
        }
    }
    match marker.and_then(|m| m.toolchain.as_deref()) {
        Some(pinned) if pinned != name => Check::new(Level::Warn, WHAT, format!("{found}; the pinned {pinned} is not installed")).fix(install_hint(pinned)),
        _ => Check::new(Level::Warn, WHAT, format!("{found}; no pinned toolchain, `rustup update` can disable the plugin")).fix("whizzler setup"),
    }
}

fn project(tc: &Toolchain, dir: &Path) -> Option<Check> {
    const WHAT: &str = "project";
    let (file, channel) = project_toolchain(dir)?;
    let name = tc.name().unwrap_or_default();
    let found = format!("{} asks for {channel}", file.display());
    let full = format!("{name}-{HOST_TARGET}");
    let matches_release = tc.release().is_some_and(|r| channel == r || channel == format!("{r}-{HOST_TARGET}"));
    Some(if channel == name || channel == full || matches_release {
        Check::new(Level::Pass, WHAT, found)
    } else {
        Check::new(Level::Warn, WHAT, format!("{found}; `whizzler` builds with {}", if name.is_empty() { first_line(&tc.version) } else { &name }))
            .fix(format!("`whizzler +{channel} build` uses the project's (with LLVM, unless it is the plugin's rustc)"))
    })
}

fn plugin_label(path: &Path) -> String {
    if let Some(m) = Marker::read(path)
        && let Some(tc) = m.toolchain
    {
        return tc;
    }
    if let Some(parent) = path.parent().and_then(Path::file_name).and_then(|n| n.to_str())
        && parent != "backend"
    {
        return parent.to_owned();
    }
    path.display().to_string()
}

fn plugin(tc: &Result<Toolchain, String>, plugin: Option<&Path>, marker: Option<&Marker>, others: &[PathBuf]) -> Check {
    const WHAT: &str = "plugin";
    let build = "cargo build --release -p rustc_codegen_whizzler -p whizzler-tool && target/release/whizzler setup   # in whizzler's checkout";
    let Some(plugin) = plugin else {
        let found = match std::env::var_os("WHIZZLER_BACKEND") {
            Some(p) => format!("WHIZZLER_BACKEND: {} is not a file", Path::new(&p).display()),
            None => "not installed: everything is compiled with LLVM".into(),
        };
        return Check::new(Level::Fail, WHAT, found).fix(build);
    };
    let path = plugin.display();
    if let Some(why) = front::untrusted_plugin(plugin) {
        let level = if front::allow_untrusted_plugin() { Level::Warn } else { Level::Fail };
        return Check::new(level, WHAT, why)
            .fix("make the plugin and its directories writable by you only (chmod go-w), or set WHIZZLER_ALLOW_UNTRUSTED_BACKEND=1");
    }
    let Ok(tc) = tc else { return Check::new(Level::Fail, WHAT, format!("{path}: no rustc to load it")) };
    if let Some(why) = front::plugin_mismatch(plugin, tc) {
        let check = Check::new(Level::Fail, WHAT, format!("{path}: {why}"));
        // The marker is wrong, not the toolchain.
        if marker.is_some_and(|m| m.built_for(tc)) {
            return check.fix("whizzler setup");
        }
        return match marker.and_then(|m| m.toolchain.as_deref()) {
            Some(_) if tc.source.chosen() => check.fix("build without selecting a toolchain (RUSTUP_TOOLCHAIN, WHIZZLER_CARGO) to use the plugin's"),
            Some(pinned) if Some(pinned) != tc.name().as_deref() => check.fix(install_hint(pinned)),
            _ => check.fix(build),
        };
    }
    let extra = if others.is_empty() {
        String::new()
    } else {
        let labels: Vec<String> = others.iter().map(|p| plugin_label(p)).collect();
        format!(" (+{} other installed: {})", labels.len(), labels.join(", "))
    };
    match (front::plugin_links_to(plugin, tc), marker) {
        (_, Some(_)) => Check::new(Level::Pass, WHAT, format!("{path}, built for this rustc{extra}")),
        (Some(_), None) => Check::new(Level::Warn, WHAT, format!("{path}, built for this rustc, has no marker{extra}")).fix("whizzler setup"),
        (None, None) => Check::new(Level::Warn, WHAT, format!("{path} does not say which rustc it was built for{extra}")).fix("whizzler setup"),
    }
}

fn store_check(resolved: &ResolvedStore, target: Option<&Path>) -> Check {
    const WHAT: &str = "store";
    let path = resolved.path.display();
    let source = resolved.source.label();
    let usable = Store::open(&resolved.path).and_then(|store| store.check_writable().map(|()| store));
    match usable {
        Ok(store) => {
            let st = store.status();
            let summary = format!(
                "{path}: {} units, {} files ({}), reused {} times ({source})",
                st.units,
                st.blobs,
                format_bytes(st.blob_bytes),
                st.hits
            );
            if let Some(target) = target
                && std::env::var_os("WHIZZLER_STORE_NO_CLONE").is_none()
                && store::different_filesystems(&resolved.path, target)
            {
                Check::new(
                    Level::Warn,
                    WHAT,
                    format!("{summary}; store and {} are on different filesystems (reflinks disabled)", target.display()),
                )
                .fix("move the store onto the same filesystem: `whizzler store config set --project <path>` (or `whizzler store config set <path>`)")
            } else {
                Check::new(Level::Pass, WHAT, summary)
            }
        }
        Err(e) => Check::new(Level::Fail, WHAT, format!("cannot write to {path} ({source}): {e}"))
            .fix("fix its permissions, set WHIZZLER_STORE, or run `whizzler store config set <path>`"),
    }
}

/// The machine `whizzler` runs on, and what loads the plugin there.
fn host(host: &str, plugin: &str) -> Check {
    const WHAT: &str = "host";
    if wrapper::is_linux_gnu_host(host) {
        Check::new(Level::Pass, WHAT, format!("{host}: native Linux host, rustc loads {plugin}"))
    } else if wrapper::host_supported(host) {
        Check::new(Level::Pass, WHAT, format!("{host}: rustc loads {plugin}"))
    } else {
        Check::new(Level::Fail, WHAT, format!("{host}: the whizzler plugin does not run here, everything is compiled with LLVM"))
            .fix(format!("build on {}", wrapper::NATIVE_HOSTS.join(", ")))
    }
}

/// Linux hosts: rustc links with the system's C compiler driver (`cc`),
/// which a slim container image may not have.
fn linux_linker(host: &str, cc: Option<&Path>) -> Option<Check> {
    const WHAT: &str = "linker";
    wrapper::is_linux_gnu_host(host).then(|| match cc {
        Some(cc) => Check::new(Level::Pass, WHAT, cc.display().to_string()),
        None => Check::new(Level::Fail, WHAT, "no `cc` on PATH: rustc cannot link executables, build scripts or proc-macros")
            .fix("install a C toolchain (Debian/Ubuntu: apt install gcc libc6-dev; Fedora: dnf install gcc)"),
    })
}

/// `whizzler doctor`. Exits with 1 if the installation is broken.
pub fn run(args: &[String]) -> i32 {
    if !args.is_empty() {
        eprintln!("usage: whizzler doctor");
        return 2;
    }
    let tc = front::find_toolchain(None);
    let plugins = front::find_plugins();
    let found = match &tc {
        Ok(tc) => front::find_plugin_for(tc),
        Err(_) => plugins.first().cloned(),
    };
    let others: Vec<PathBuf> = plugins.into_iter().filter(|p| found.as_ref() != Some(p)).collect();
    let marker = found.as_deref().and_then(Marker::read);
    let mut checks: Vec<Check> = whizzler_on_path().into_iter().collect();
    checks.push(host(HOST_TARGET, front::plugin_file_name(std::env::consts::OS)));
    checks.push(toolchain(&tc, marker.as_ref()));
    if let (Ok(tc), Ok(dir)) = (&tc, std::env::current_dir()) {
        checks.extend(project(tc, &dir));
    }
    checks.push(plugin(&tc, found.as_deref(), marker.as_ref(), &others));
    checks.extend(linux_linker(HOST_TARGET, on_path("cc").as_deref()));
    checks.extend(ccache());
    let cwd = std::env::current_dir().unwrap_or_default();
    let resolved = Store::resolve_root(&cwd);
    let target = front::project_target_dir(&cwd);
    checks.push(store_check(&resolved, Some(&target)));
    for check in &checks {
        let level = match check.level {
            Level::Pass => "pass",
            Level::Warn => "warn",
            Level::Fail => "FAIL",
        };
        println!("{level}  {}", check.to_string().replace('\n', "\n      "));
    }
    let count = |level| checks.iter().filter(|c| c.level == level).count();
    let (warned, failed) = (count(Level::Warn), count(Level::Fail));
    match failed {
        0 => println!("\nwhizzler works ({warned} warning{}).", if warned == 1 { "" } else { "s" }),
        _ => println!("\nwhizzler is broken: {failed} failed, {warned} warning{}.", if warned == 1 { "" } else { "s" }),
    }
    (failed > 0) as i32
}

#[cfg(test)]
mod tests {
    use std::fs;
    use super::*;

    #[test]
    fn checks_print_on_one_line_and_the_fix_below() {
        assert_eq!(Check::new(Level::Pass, "store", "here").to_string(), "store      here");
        assert_eq!(Check::new(Level::Warn, "ccache", "no").fix("do").to_string(), "ccache     no\n           do");
    }

    #[test]
    fn linux_gnu_hosts_are_native_and_need_a_linker() {
        for linux in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
            let check = host(linux, "librustc_codegen_whizzler.so");
            assert_eq!(check.level, Level::Pass);
            assert!(check.to_string().contains("native Linux host") && check.to_string().contains(".so"), "{check}");
            assert_eq!(linux_linker(linux, Some(Path::new("/usr/bin/cc"))).unwrap().level, Level::Pass);
            let missing = linux_linker(linux, None).unwrap();
            assert_eq!(missing.level, Level::Fail);
            assert!(missing.to_string().contains("apt install gcc"), "{missing}");
        }
        assert_eq!(host("aarch64-apple-darwin", "librustc_codegen_whizzler.dylib").level, Level::Pass);
        assert!(linux_linker("aarch64-apple-darwin", None).is_none());
        for other in ["riscv64gc-unknown-linux-gnu", "aarch64-unknown-linux-musl", "x86_64-apple-darwin"] {
            let check = host(other, "p");
            assert_eq!(check.level, Level::Fail, "{other}");
            assert!(check.to_string().contains("aarch64-unknown-linux-gnu"), "{check}");
            assert!(linux_linker(other, None).is_none());
        }
    }

    #[test]
    fn the_store_probe_leaves_every_other_file_alone() {
        let root = store::test_dir("store-probe");
        let pid = std::process::id();
        let tmp = root.join("v1/tmp");
        fs::create_dir_all(&tmp).unwrap();
        // The names a probe or a build of this process could have had.
        let mine = [root.join(format!("doctor-{pid}")), tmp.join(format!("doctor-{pid}")), tmp.join(format!("{pid}-0"))];
        for file in &mine {
            fs::write(file, "mine").unwrap();
        }
        let resolved = ResolvedStore { path: root.clone(), source: store::StoreSource::Default };
        assert_eq!(store_check(&resolved, None).level, Level::Pass);
        for file in &mine {
            assert_eq!(fs::read_to_string(file).unwrap(), "mine");
        }
        assert_eq!(fs::read_dir(&tmp).unwrap().count(), 2);
        // Where the store writes, not its parent.
        fs::remove_dir_all(&tmp).unwrap();
        fs::write(&tmp, "").unwrap();
        assert_eq!(store_check(&resolved, None).level, Level::Fail);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_nearest_toolchain_file_is_the_project_s() {
        let dir = store::test_dir("project-toolchain");
        let inner = dir.join("a/b");
        fs::create_dir_all(&inner).unwrap();
        fs::write(dir.join("rust-toolchain.toml"), "[toolchain]\nchannel = \"1.90\"\n").unwrap();
        assert_eq!(project_toolchain(&inner), Some((dir.join("rust-toolchain.toml"), "1.90".into())));
        fs::write(dir.join("a/rust-toolchain"), "nightly-2026-11-13\n").unwrap();
        assert_eq!(project_toolchain(&inner), Some((dir.join("a/rust-toolchain"), "nightly-2026-11-13".into())));
        fs::remove_dir_all(dir).unwrap();
    }
}
