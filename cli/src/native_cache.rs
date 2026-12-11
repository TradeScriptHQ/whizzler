//! Let an object cache intercept compiler names resolved through Cargo's
//! PATH: ccache, or the built-in one (see `native_objects.rs`) without it.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::Read;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, symlink};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::native_objects;
use crate::sha256::Sha256;

const DRIVERS: &[&str] = &["cc", "c++", "clang", "clang++", "gcc", "g++"];
const CHECK: &str = "whizzler-ccache-compiler-check";
const CHECK_COMMAND: &str = "whizzler-ccache-compiler-check %compiler%";
const WRAPPERS: &str = "__WHIZZLER_NATIVE_WRAPPERS";
/// The directory, below the whizzler home's `cache`, of the alias directories.
pub(super) const WRAPPER_DIR: &str = "native-wrappers";
/// What the environment says about the toolchain.
pub(super) const TOOL_ENV: [&[&str]; 2] = [crate::wrapper::APPLE_TOOL_ENV, &["TOOLCHAINS", "DRIVERKIT_DEPLOYMENT_TARGET"]];
const XCODE_DEVELOPER: &str = "__WHIZZLER_NATIVE_DEVELOPER_DIR";
const XCODE_SDK: &str = "__WHIZZLER_NATIVE_SDKROOT";

pub(super) fn find(path: &[PathBuf], name: &OsStr) -> Option<PathBuf> {
    path.iter()
        .map(|dir| dir.join(name))
        .find(|file| fs::metadata(file).is_ok_and(|m| m.is_file() && m.mode() & 0o111 != 0))
        .and_then(|file| std::path::absolute(file).ok())
}

pub(super) fn configure(cmd: &mut Command, path: OsString, no_store: bool) {
    let inherited = std::env::var_os(WRAPPERS);
    let enabled = !no_store && std::env::var_os("WHIZZLER_NATIVE_CACHE").as_deref() != Some(OsStr::new("0"));
    cmd.env_remove(XCODE_DEVELOPER).env_remove(XCODE_SDK).env_remove(native_objects::STORE);
    if !enabled && inherited.is_none() {
        cmd.env("PATH", path);
        return;
    }
    let dirs: Vec<_> = std::env::split_paths(&path)
        .filter(|dir| Some(dir.as_os_str()) != inherited.as_deref())
        .collect();
    let path = if inherited.is_some() {
        cmd.env_remove(WRAPPERS);
        if std::env::var_os("CCACHE_COMPILERCHECK").as_deref() == Some(OsStr::new(CHECK_COMMAND)) {
            cmd.env_remove("CCACHE_COMPILERCHECK")
                .env_remove("CCACHE_NODIRECT");
        }
        std::env::join_paths(&dirs).unwrap_or(path)
    } else {
        path
    };
    let cache = find(&dirs, OsStr::new("ccache"));
    if enabled && (cache.is_none() || std::env::var_os("WHIZZLER_NATIVE_CACHE").as_deref() == Some(OsStr::new("1"))) {
        if let Ok(executable) = std::env::current_exe()
            && let Ok(root) = std::path::absolute(native_objects::default_root())
            && let Some(wrappers) = make_wrappers(&dirs, &executable)
            && let Ok(path) = std::env::join_paths(std::iter::once(&wrappers).chain(&dirs))
        {
            cmd.env(WRAPPERS, wrappers).env("PATH", path).env(native_objects::STORE, root);
            return;
        }
    } else if enabled
        && let Some(cache) = cache
        && respects_path(&cache, &path)
        && let Some(wrappers) = make_wrappers(&dirs, &cache)
        && let Ok(path) = std::env::join_paths(std::iter::once(&wrappers).chain(&dirs))
    {
        // Preprocess even on hits so the appearance of a previously absent
        // header affects the result. The check identifies the Xcode compiler
        // behind /usr/bin/cc without bypassing that launcher's SDK selection.
        cmd.env(WRAPPERS, wrappers)
            .env("PATH", path)
            .env("CCACHE_NODIRECT", "1")
            .env_remove("CCACHE_DIRECT")
            .env("CCACHE_COMPILERCHECK", CHECK_COMMAND);
        if let Some((developer, sdk)) = pinned_xcode() {
            cmd.env(XCODE_DEVELOPER, developer).env(XCODE_SDK, sdk);
        }
        return;
    }
    cmd.env("PATH", path);
}

fn respects_path(cache: &Path, path: &OsStr) -> bool {
    // These settings override standard ccache compiler lookup. Keep explicit
    // ccache configurations in charge instead of installing aliases.
    Command::new(cache)
        .env("PATH", path)
        .args(["--get-config=compiler", "--get-config=path"])
        .output()
        .is_ok_and(|out| out.status.success() && out.stdout == b"\n\n")
}

fn make_wrappers(path: &[PathBuf], cache: &Path) -> Option<PathBuf> {
    let executable = std::env::current_exe().ok()?;
    let cache_binary = cache.canonicalize().ok()?;
    let drivers: Vec<_> = DRIVERS
        .iter()
        .copied()
        .filter(|name| {
            let Some(compiler) = find(path, name.as_ref()).and_then(|p| p.canonicalize().ok())
            else {
                return false;
            };
            compiler != cache_binary && compiler_file(&compiler).is_some()
        })
        .collect();
    if drivers.is_empty() {
        return None;
    }
    // Stable paths keep PATH lookups reproducible across runs. ccache can
    // recognize its own symlinks and skip them when explicitly invoked.
    let mut hash = Sha256::new();
    hash.field(executable.as_os_str().as_encoded_bytes());
    hash.field(cache.as_os_str().as_encoded_bytes());
    for driver in &drivers {
        hash.field(driver);
    }
    let dir = std::path::absolute(crate::store::whizzler_home())
        .ok()?
        .join("cache")
        .join(WRAPPER_DIR)
        .join(hash.hex());
    let fresh = match crate::store::with_parent(&dir, || fs::DirBuilder::new().mode(0o700).create(&dir)) {
        Ok(()) => true,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => false,
        Err(_) => return None,
    };
    for (name, target) in drivers
        .into_iter()
        .map(|name| (name, cache))
        .chain([(CHECK, executable.as_path())])
    {
        if !ensure_alias(&dir.join(name), target, fresh) {
            return None;
        }
    }
    Some(dir)
}

fn ensure_alias(link: &Path, target: &Path, fresh: bool) -> bool {
    let matches = || fs::read_link(link).is_ok_and(|p| p == target);
    // Warm directories normally need a single readlink. Another process
    // may be populating a new directory at the same time.
    (!fresh && matches()) || symlink(target, link).is_ok() || matches()
}

/// Script-based launchers can dispatch to a compiler whose identity we
/// cannot check. Keep them in charge.
fn compiler_file(path: &Path) -> Option<fs::File> {
    if matches!(
        path.file_name()?.to_str()?,
        "ccache" | "sccache" | "distcc" | "icecc" | "cachepot" | "buildcache" | "kache"
    ) {
        return None;
    }
    let mut magic = [0; 2];
    let mut file = fs::File::open(path).ok()?;
    file.read_exact(&mut magic).ok()?;
    if &magic == b"#!" {
        return None;
    }
    Some(file)
}

fn pinned_xcode() -> Option<(OsString, OsString)> {
    if !cfg!(target_os = "macos")
        || ["TOOLCHAINS", "xcrun_nocache", "xcrun_log", "xcrun_verbose"]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
    {
        return None;
    }
    let developer = std::env::var_os("DEVELOPER_DIR")?;
    let sdk = std::env::var_os("SDKROOT")?;
    (Path::new(&developer).is_absolute() && Path::new(&sdk).is_absolute())
        .then_some((developer, sdk))
}

fn session_cc() -> Option<PathBuf> {
    let (developer, sdk) = pinned_xcode()?;
    // Cargo and build scripts can override the toolchain environment.
    if std::env::var_os(XCODE_DEVELOPER).as_ref() != Some(&developer)
        || std::env::var_os(XCODE_SDK).as_ref() != Some(&sdk)
        || !Path::new(&sdk).is_dir()
    {
        return None;
    }
    let session = PathBuf::from(std::env::var_os("__WHIZZLER_SESSION")?);
    let tools = fs::read_to_string(crate::wrapper::link_tools_file(&session)).ok()?;
    let cc = Path::new(&developer).join("Toolchains/XcodeDefault.xctoolchain/usr/bin/cc");
    // The linker lookup runs in parallel with Cargo and may not be ready.
    (Path::new(tools.lines().next()?) == cc)
        .then(|| cc.canonicalize().ok())
        .flatten()
}

#[cfg(target_os = "macos")]
fn xcode_sdk_identity(root: &Path, hash: &mut Sha256) -> Option<()> {
    let canonical = root.canonicalize().ok()?;
    hash.field(root.as_os_str().as_encoded_bytes());
    hash.field(canonical.as_os_str().as_encoded_bytes());
    // Xcode can replace an SDK at the same path. ccache preprocesses the
    // headers; include the SDK release and system build read by the driver.
    let mut settings = false;
    for name in ["SDKSettings.json", "SDKSettings.plist", "System/Library/CoreServices/SystemVersion.plist"] {
        hash.field(name);
        match fs::read(canonical.join(name)) {
            Ok(data) => {
                settings |= name.starts_with("SDKSettings.");
                hash.field(data);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => hash.field([]),
            Err(_) => return None,
        }
    }
    settings.then_some(())
}

pub(super) fn compiler_identity(compiler: &Path) -> Option<String> {
    let resolved = if cfg!(target_os = "macos") && compiler.parent() == Some(Path::new("/usr/bin"))
    {
        (compiler == Path::new("/usr/bin/cc"))
            .then(session_cc)
            .flatten()
            .or_else(|| {
                let driver = crate::front::xcrun(&["--find", compiler.file_name()?.to_str()?])?;
                Path::new(&driver).canonicalize().ok()
            })?
    } else {
        compiler.canonicalize().ok()?
    };
    let metadata = compiler_file(&resolved)?.metadata().ok()?;
    let mut hash = Sha256::new();
    hash.field("whizzler-native-compiler-v1");
    #[cfg(target_os = "macos")]
    if compiler.parent() == Some(Path::new("/usr/bin"))
        || resolved.ancestors().any(|p| p.extension() == Some(OsStr::new("xctoolchain")))
    {
        // Query the implicit SDK without setting SDKROOT for the actual
        // compilation: setting it can change the resulting object bytes.
        let root = std::env::var_os("SDKROOT").map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| crate::front::xcrun(&["--show-sdk-path"]).map(PathBuf::from))?;
        xcode_sdk_identity(&root, &mut hash)?;
    }
    hash.field(resolved.as_os_str().as_encoded_bytes());
    for value in [
        metadata.dev(),
        metadata.ino(),
        metadata.size(),
        metadata.mtime() as u64,
        metadata.mtime_nsec() as u64,
        metadata.ctime() as u64,
        metadata.ctime_nsec() as u64,
    ] {
        hash.field(value.to_le_bytes());
    }
    for &name in TOOL_ENV.iter().flat_map(|names| names.iter()) {
        hash.field(name);
        hash.field(
            std::env::var_os(name)
                .unwrap_or_default()
                .as_encoded_bytes(),
        );
    }
    Some(hash.hex())
}

/// Called by ccache with the original compiler path, where a failed check
/// makes ccache run the compiler without using the cache, or in the place of
/// a compiler. A build script can keep an alias's path (CMake does) and run
/// it in another environment: it is always a compiler.
pub(super) fn run(argv0: &OsStr, args: &mut impl Iterator<Item = OsString>) -> Option<u8> {
    let name = Path::new(argv0).file_name()?;
    if DRIVERS.iter().any(|driver| name == *driver) {
        return Some(native_objects::run(name, &args.collect::<Vec<_>>()));
    }
    if Path::new(argv0).file_name()? != CHECK || std::env::var_os(WRAPPERS).is_none() {
        return None;
    }
    let identity = args.next().and_then(|path| compiler_identity(Path::new(&path)));
    let Some(identity) = identity else {
        return Some(1);
    };
    println!("{identity}");
    Some(0)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_aliases_can_be_reused_and_never_replace_a_different_link() {
        let dir = crate::store::test_dir("native-alias");
        let alias = dir.join("cc");
        let cache = dir.join("ccache");
        assert!(ensure_alias(&alias, &cache, true));
        assert!(ensure_alias(&alias, &cache, false));
        assert!(ensure_alias(&alias, &cache, true), "another process installed the same alias");
        assert!(!ensure_alias(&alias, &dir.join("other"), false));
        assert_eq!(fs::read_link(alias).unwrap(), cache);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unrelated_invocations_keep_all_their_arguments() {
        let mut args = std::iter::once(OsString::from("build"));
        assert!(run(OsStr::new("whizzler"), &mut args).is_none());
        assert_eq!(args.next().as_deref(), Some(OsStr::new("build")));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sdk_replacement_at_the_same_path_changes_native_identity() {
        let sdk = crate::store::test_dir("sdk-identity");
        let fingerprint = || {
            let mut hash = Sha256::new();
            xcode_sdk_identity(&sdk, &mut hash)?;
            Some(hash.hex())
        };
        assert!(fingerprint().is_none());
        let settings = sdk.join("SDKSettings.json");
        fs::write(&settings, b"SDK build A").unwrap();
        let first = fingerprint().unwrap();
        fs::write(settings, b"SDK build B").unwrap();
        assert_ne!(fingerprint().unwrap(), first);
        fs::remove_dir_all(sdk).unwrap();
    }
}
