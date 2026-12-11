//! The built-in cache of C, C++ and assembly objects, for machines without
//! ccache. [`crate::native_cache`] puts aliases of this binary named `cc`,
//! `clang++`, ... first on Cargo's `PATH`; a build script that runs one
//! comes here.
//!
//! Only `<driver> -c <one source> -o <object>` with options known to have no
//! other input and no other output is cached. Anything else (links, several
//! sources, unknown options, a failing compiler) is the real compiler's,
//! with the arguments as given.
//!
//! The key covers the compiler, the options and the preprocessed source,
//! so a changed header, or one that appears where there was none, is
//! another key. Paths that differ from one worktree to the next (the target
//! directory, the working directory) are replaced in the key. An object
//! that turns out to contain one of them is kept under a second key, which
//! has the paths as they are.

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{IsTerminal, Write};
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime};

use crate::sha256::{self, Sha256};
use crate::store::{self, Manifest, Output, Store};

/// Set by the front-end: where the objects are.
pub(super) const STORE: &str = "__WHIZZLER_NATIVE_STORE";

pub fn default_root() -> PathBuf {
    store::whizzler_home().join("native-cache")
}

/// Variables that change what a compiler does in ways the key does not see.
const OPAQUE_ENV: &[&str] = &[
    "CCC_OVERRIDE_OPTIONS", "CC_PRINT_OPTIONS", "CC_PRINT_HEADERS", "CC_LOG_DIAGNOSTICS", "CC_PRINT_PROC_STAT",
    "GCC_COMPARE_DEBUG", "GCC_EXEC_PREFIX", "COMPILER_PATH", "DEPENDENCIES_OUTPUT", "SUNPRO_DEPENDENCIES",
];
const KEY_ENV: &[&str] = &["LANG", "LC_ALL", "LC_MESSAGES", "LC_CTYPE", "SOURCE_DATE_EPOCH"];

#[derive(Debug, PartialEq, Eq)]
struct Compile {
    source: String,
    output: PathBuf,
    /// The object describes its sources: paths, lines and file contents.
    debug: bool,
    /// Assembly that is not preprocessed.
    plain_asm: bool,
    /// The options without the source, the object and the dependency file.
    options: Vec<String>,
    /// The whole command with `-E` in the place of `-c -o object`.
    preprocess: Vec<String>,
}

/// `None` for every command the cache leaves alone.
fn parse(args: &[OsString]) -> Option<Compile> {
    let args = args.iter().map(|a| a.to_str()).collect::<Option<Vec<_>>>()?;
    let (mut source, mut output, mut compile, mut debug, mut language) = (None, None, false, false, None);
    let (mut deps, mut dep_file, mut dep_target, mut arch) = (false, false, false, false);
    let mut options: Vec<String> = Vec::new();
    // gcc then says which precompiled header it took in the place of an
    // include, instead of leaving its text out. Clang ignores the option.
    let mut preprocess = vec!["-E".to_string(), "-fpch-preprocess".to_string()];
    let mut it = args.iter().copied();
    while let Some(a) = it.next() {
        // Dependency files and the object's name do not reach the object.
        let mut in_key = true;
        let mut value = None;
        match a {
            "-c" if !compile => {
                compile = true;
                continue;
            }
            "-o" => {
                if output.replace(PathBuf::from(it.next()?)).is_some() {
                    return None;
                }
                continue;
            }
            "-MD" | "-MMD" | "-MP" => {
                deps |= a != "-MP";
                in_key = false;
            }
            "-MF" | "-MT" | "-MQ" => {
                dep_file |= a == "-MF";
                dep_target |= a != "-MF";
                in_key = false;
                value = Some(it.next()?);
            }
            "-I" | "-D" | "-U" | "-F" | "-isystem" | "-iquote" | "-idirafter" | "-iframework" | "-isysroot" | "--sysroot" | "-target" => {
                value = Some(it.next()?);
            }
            // Not `-imacros`: the preprocessed text does not name its files.
            "-include" => {
                let file = it.next()?;
                // The compiler would read a precompiled one in its place.
                if [".pch", ".gch"].iter().any(|ext| Path::new(&format!("{file}{ext}")).exists()) {
                    return None;
                }
                value = Some(file);
            }
            "-arch" if !arch => {
                arch = true;
                value = Some(it.next()?);
            }
            "-x" if source.is_none() && language.is_none() => {
                let l = it.next()?;
                if !matches!(l, "c" | "c++" | "assembler-with-cpp") {
                    return None;
                }
                language = Some(l);
                value = Some(l);
            }
            _ if a.starts_with('-') => {
                if !known_option(a) {
                    return None;
                }
                debug |= a.starts_with("-g") && a != "-g0";
            }
            _ if a.starts_with('@') || source.is_some() => return None,
            _ => {
                let ext = Path::new(a).extension()?.to_str()?;
                if language.is_none() && !matches!(ext, "c" | "cc" | "cpp" | "cxx" | "C" | "S" | "s") {
                    return None;
                }
                source = Some(a);
                preprocess.push(a.to_string());
                continue;
            }
        }
        for a in std::iter::once(a).chain(value) {
            if in_key {
                options.push(a.to_string());
            }
            preprocess.push(a.to_string());
        }
    }
    let (source, output) = (source?, output?);
    let plain_asm = language.is_none() && source.ends_with(".s");
    // Without an explicit name, `-E -MD` and `-c -MD` write different files.
    if !compile || (deps && !(dep_file && dep_target)) || (!deps && (dep_file || dep_target)) || (deps && plain_asm) {
        return None;
    }
    Some(Compile { source: source.to_string(), output, debug, plain_asm, options, preprocess })
}

/// An option in one argument, with no input but itself and the files that
/// preprocessing shows, and no output but the object.
fn known_option(a: &str) -> bool {
    const EXACT: &[&str] = &[
        "-w", "-ansi", "-pipe", "-pthread", "-nostdinc", "-nostdinc++", "-nobuiltininc", "-Qunused-arguments",
        "-Wa,--noexecstack", "-g", "-O", "-Os", "-Oz", "-Og", "-Ofast", "-undef",
    ];
    const PREFIX: &[&str] = &[
        "-D", "-U", "-I", "-F", "-isystem", "-iquote", "-idirafter", "-std=", "-stdlib=", "--std=", "--sysroot=",
        "--target=", "-pedantic", "-ggdb", "-gdwarf", "-gline-", "-gno-", "-gstrict-dwarf", "-gcolumn-info",
    ];
    // Plugins, modules, profiles, file lists, side outputs, and names made
    // from paths or at random.
    const OPAQUE_F: &[&str] = &[
        "-fmodule", "-fimplicit-module", "-fbuiltin-module", "-fprebuilt", "-fcxx-modules", "-fbuild-session", "-fpch",
        "-fplugin", "-fpass-plugin", "-fprofile", "-fauto-profile", "-fmemory-profile", "-fcoverage", "-ftest-coverage",
        "-fcs-profile", "-fbranch-prob", "-fsanitize", "-fxray", "-fsave-optimization", "-foptimization-record",
        "-fopt-info", "-fstack-usage", "-fcallgraph", "-fdump", "-ftime", "-fproc-stat", "-fcrash", "-fdiagnostics-add-output",
        "-fdiagnostics-set-output", "-fdiagnostics-format", "-fembed", "-frecord", "-fbasic-block", "-fsplit-", "-flto",
        "-fthin", "-fwpa", "-foffload", "-fopenmp", "-fcompare-debug", "-fdirectives-only", "-fpreprocessed", "-frewrite",
        "-fsyntax-only", "-fdriver-only", "-fdiagnostics-absolute", "-fdeps", "-frandom-seed", "-funique-internal", "-fno-integrated-as", "-fuse-cuid",
    ];
    EXACT.contains(&a)
        || PREFIX.iter().any(|p| a.len() > p.len() && a.starts_with(p))
        || matches!(a.as_bytes(), [b'-', b'g' | b'O', b'0'..=b'9'])
        // `-Wp,`, `-Wa,` and `-Wl,` pass options on.
        || (a.starts_with("-W") && !a.contains(','))
        || (a.starts_with("-f") && !OPAQUE_F.iter().any(|p| a.starts_with(p)))
        || (a.starts_with("-m") && a != "-mllvm" && !a.ends_with("=native") && !a.starts_with("-module"))
}

/// The absolute paths of this worktree, longest first, and what stands for
/// them in a shared key.
fn prefixes(cwd: &Path, debug: bool) -> Vec<(String, &'static str)> {
    let target = std::env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .map(|dir| crate::wrapper::find_target_dir(&dir).unwrap_or(dir));
    let mut found = Vec::new();
    let mut add = |path: &Path, name| {
        let deep = path.components().filter(|c| matches!(c, Component::Normal(_))).count() >= 2;
        for path in [Some(path.to_owned()), path.canonicalize().ok()].into_iter().flatten() {
            if let (true, Some(text)) = (deep, path.to_str())
                && !text.contains(['"', '\\'])
            {
                found.push((text.to_string(), name));
            }
        }
    };
    // Debug information names the working directory, and the files below it
    // relative to it.
    if let Some(target) = &target
        && !(debug && target.starts_with(cwd))
    {
        add(target, "$WHIZZLER{TARGET}");
    }
    if !debug {
        add(cwd, "$WHIZZLER{CWD}");
    }
    found.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
    found.dedup_by(|a, b| a.0 == b.0);
    found
}

fn relativize_prefixes(text: &str, prefixes: &[(String, &'static str)]) -> String {
    prefixes.iter().fold(text.to_string(), |text, (path, name)| text.replace(path.as_str(), name))
}

/// The file a line of preprocessor output names: `# 12 "path" 1 3`.
fn line_marker(line: &[u8]) -> Option<(&[u8], &[u8], &[u8])> {
    let rest = line.strip_prefix(b"# ").or_else(|| line.strip_prefix(b"#line "))?;
    let digits = rest.iter().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 || !rest[digits..].starts_with(b" \"") {
        return None;
    }
    let start = line.len() - rest.len() + digits + 2;
    let mut end = start;
    while *line.get(end)? != b'"' {
        end += if line[end] == b'\\' { 2 } else { 1 };
    }
    Some((&line[..start], &line[start..end], &line[end..]))
}

fn unescape(path: &[u8]) -> Option<String> {
    let mut out = Vec::with_capacity(path.len());
    let mut it = path.iter();
    while let Some(&b) = it.next() {
        match b {
            b'\\' => match it.next()? {
                c @ (b'\\' | b'"') => out.push(*c),
                _ => return None,
            },
            _ => out.push(b),
        }
    }
    String::from_utf8(out).ok()
}

/// Reads a file that preprocessing does not show, or takes a name from the
/// path of the source.
fn opaque_source(text: &[u8]) -> bool {
    [
        &b"incbin"[..], b".include", b"#embed", b"__builtin_FILE", b"__builtin_source_location", b"pch_preprocess",
        b"#pragma clang module", b"#pragma GCC pch",
    ]
    .iter()
    .any(|needle| memchr::memmem::find(text, needle).is_some())
}

/// The clock of the compilation, which the preprocessed text holds only as
/// it was a moment before. Those who name it are not cached.
fn names_the_clock(text: &[u8]) -> bool {
    [&b"__TIME__"[..], b"__DATE__"].iter().any(|needle| memchr::memmem::find(text, needle).is_some())
}

/// Tells a file from the one that takes its name, or its contents, later.
fn file_write_stamp(file: &Path) -> Option<(u64, u64, i64, i64)> {
    use std::os::unix::fs::MetadataExt;
    let md = fs::symlink_metadata(file).ok()?;
    Some((md.dev(), md.ino(), md.mtime(), md.mtime_nsec()))
}

struct Key {
    /// The same in every worktree.
    shared: String,
    /// With the paths as they are.
    exact: String,
    /// Every file the compiler reads.
    files: BTreeSet<PathBuf>,
    /// The names of those that debug information can hold, and whose paths
    /// the shared key replaces.
    moved: BTreeSet<OsString>,
}

fn compute_cache_key(c: &Compile, identity: &str, driver: &str, text: &[u8], prefixes: &[(String, &'static str)], cwd: &Path) -> Option<Key> {
    if opaque_source(text) {
        return None;
    }
    let mut keys = [Sha256::new(), Sha256::new()];
    let mut files = BTreeSet::from([cwd.join(&c.source)]);
    let mut moved = BTreeSet::new();
    let mut both = |bytes: &[u8]| keys.iter_mut().for_each(|h| h.field(bytes));
    both(b"whizzler-native-object-v1");
    both(identity.as_bytes());
    both(driver.as_bytes());
    both(&[c.debug as u8, c.plain_asm as u8]);
    for name in KEY_ENV {
        both(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
    }
    if c.debug {
        both(cwd.as_os_str().as_encoded_bytes());
        // Compilers take PWD for the name of the working directory when it
        // is one. Cargo leaves there the directory it was started in.
        let pwd = std::env::var_os("PWD").filter(|pwd| Path::new(pwd).canonicalize().ok() == cwd.canonicalize().ok());
        both(pwd.unwrap_or_default().as_encoded_bytes());
    }
    let [h_shared, h_exact] = &mut keys;
    // Diagnostics can name the working directory where no argument does.
    h_exact.field(cwd.as_os_str().as_encoded_bytes());
    for arg in std::iter::once(&c.source).chain(&c.options) {
        h_shared.field(relativize_prefixes(arg, prefixes));
        h_exact.field(arg);
    }
    let mut body: [Vec<u8>; 2] = [Vec::with_capacity(text.len()), Vec::with_capacity(text.len())];
    for line in text.split_inclusive(|&b| b == b'\n') {
        body[1].extend_from_slice(line);
        match (!c.plain_asm).then(|| line_marker(line)).flatten() {
            Some((before, path, after)) => {
                let path = unescape(path)?;
                body[0].extend_from_slice(before);
                let portable = relativize_prefixes(&path, prefixes);
                body[0].extend_from_slice(portable.as_bytes());
                if c.debug && portable != path {
                    moved.extend(Path::new(&path).file_name().map(OsStr::to_owned));
                }
                body[0].extend_from_slice(after);
                if !path.starts_with('<') && !path.is_empty() && !path.ends_with('/') {
                    files.insert(cwd.join(path));
                }
            }
            None => body[0].extend_from_slice(line),
        }
    }
    h_shared.field(&body[0]);
    h_exact.field(&body[1]);
    if c.debug {
        // Debug information holds columns and checksums that a comment
        // changes without changing the preprocessed text.
        // The order of the paths depends on the worktree, that of the
        // contents does not.
        let mut contents = files.iter().map(|f| fs::read(f).ok().map(|data| sha256::hex_of(&data))).collect::<Option<Vec<_>>>()?;
        contents.sort_unstable();
        for sha in contents {
            keys.iter_mut().for_each(|h| h.field(&sha));
        }
    }
    let [h_shared, h_exact] = keys;
    Some(Key { shared: h_shared.hex(), exact: h_exact.hex(), files, moved })
}

/// Where the compiler behind a name would have been found without the
/// aliases.
fn real_compiler(driver: &OsStr) -> Option<PathBuf> {
    let own = std::env::current_exe().ok().and_then(|p| p.canonicalize().ok());
    std::env::split_paths(&std::env::var_os("PATH")?)
        .filter(|dir| dir.parent().and_then(Path::file_name) != Some(OsStr::new(crate::native_cache::WRAPPER_DIR)))
        .filter_map(|dir| crate::native_cache::find(&[dir], driver))
        .find(|file| own.is_none() || file.canonicalize().ok() != own)
}

/// Stands in for the compiler `driver` of a build script.
pub(super) fn run(driver: &OsStr, args: &[OsString]) -> u8 {
    let Some(compiler) = real_compiler(driver) else {
        eprintln!("whizzler: {}: compiler not found", driver.display());
        return 127;
    };
    if let Some(status) = try_compile_cached(&compiler, driver, args) {
        return status;
    }
    let error = Command::new(&compiler).args(args).exec();
    eprintln!("whizzler: cannot run {}: {error}", compiler.display());
    127
}

/// `None`: nothing was done, the compiler is to be run with these arguments.
fn try_compile_cached(compiler: &Path, driver: &OsStr, args: &[OsString]) -> Option<u8> {
    let root = PathBuf::from(std::env::var_os(STORE).filter(|v| !v.is_empty())?);
    let started = SystemTime::now();
    let c = parse(args)?;
    // Colors and the width of a terminal are the compiler's business.
    if std::io::stderr().is_terminal() || OPAQUE_ENV.iter().any(|v| std::env::var_os(v).is_some()) {
        return None;
    }
    let cwd = std::env::current_dir().ok()?;
    let output = cwd.join(&c.output);
    // Not a device, a link to somewhere else or a missing directory.
    if !output.parent()?.is_dir() || fs::symlink_metadata(&output).is_ok_and(|md| !md.is_file()) {
        return None;
    }
    let identity = identity(compiler)?;
    let text = if c.plain_asm {
        fs::read(cwd.join(&c.source)).ok()?
    } else {
        let out = Command::new(compiler).args(&c.preprocess).stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
        out.status.success().then_some(out.stdout)?
    };
    let prefixes = prefixes(&cwd, c.debug);
    let key = compute_cache_key(&c, &identity, driver.to_str()?, &text, &prefixes, &cwd)?;
    drop(text);
    // The text has the macros' values: their names are in the sources.
    if !c.plain_asm
        && (c.options.iter().any(|o| names_the_clock(o.as_bytes()))
            || !key.files.iter().all(|f| fs::read(f).is_ok_and(|data| !names_the_clock(&data))))
    {
        return None;
    }
    let store = Store::new(&root).without_exdev_note();
    for key in [&key.shared, &key.exact] {
        if let Some(stderr) = restore(&store, key, &output) {
            log("cc-hit", &c.source, started);
            let _ = std::io::stderr().write_all(&stderr);
            return Some(0);
        }
    }

    let before = file_write_stamp(&output);
    let clock = Instant::now();
    let out = Command::new(compiler).args(args).stdin(Stdio::inherit()).output().ok()?;
    let _ = std::io::stdout().write_all(&out.stdout);
    let _ = std::io::stderr().write_all(&out.stderr);
    log("cc-miss", &c.source, started);
    if !out.status.success() {
        use std::os::unix::process::ExitStatusExt;
        return Some(out.status.code().unwrap_or_else(|| 128 + out.status.signal().unwrap_or(1)) as u8);
    }
    // The compiler read the files again after they were preprocessed.
    let unchanged = key.files.iter().all(|f| fs::metadata(f).is_ok_and(|md| store::settled(&md, started)));
    // An object that was there already is not this compilation's.
    let new = file_write_stamp(&output).is_some_and(|now| Some(now) != before);
    if out.stdout.is_empty() && unchanged && new {
        let _ = save(&store, &key, &prefixes, &output, &out.stderr, clock.elapsed().as_millis() as u64);
    }
    Some(0)
}

fn restore(store: &Store, key: &str, output: &Path) -> Option<Vec<u8>> {
    store.manifests(key).find_map(|(path, m)| {
        let [object] = m.outputs.as_slice() else { return None };
        let stderr = store.read_replay(&m.stderr).ok()?;
        let (_, method) = store.stage_output(object, output.to_owned(), &mut Vec::new()).ok()?.publish().ok()?;
        store.touch(&path);
        store.log_stat("hit", object.size, m.compile_ms, method);
        Some(stderr)
    })
}

fn save(store: &Store, key: &Key, prefixes: &[(String, &str)], output: &Path, stderr: &[u8], ms: u64) -> Option<()> {
    let md = fs::symlink_metadata(output).ok().filter(|md| md.is_file())?;
    let object = fs::read(output).ok()?;
    // Debug information can hold a path in two parts, cut anywhere.
    let described = key.moved.iter().any(|name| memchr::memmem::find(&object, name.as_encoded_bytes()).is_some());
    let local = described || prefixes.iter().any(|(path, _)| {
        let find = |bytes: &[u8]| memchr::memmem::find(bytes, path.as_bytes()).is_some();
        find(&object) || find(stderr)
    });
    let key = if local { &key.exact } else { &key.shared };
    let sha = sha256::hex_of(&object);
    let method = store.ingest_file(output, &sha).ok()?;
    let manifest = Manifest {
        crate_name: "native".into(),
        created: store::now_secs(),
        compile_ms: ms,
        outputs: vec![Output { rel: "object".into(), sha: sha.clone(), size: md.len(), exec: false }],
        stderr: store.ingest_replay(stderr).ok()?,
        ..Manifest::default()
    };
    store.write_manifest(key, &sha, &manifest).ok()?;
    store.log_stat("put", md.len(), ms, method);
    Some(())
}

fn log(kind: &str, source: &str, started: SystemTime) {
    let name = Path::new(source).file_name().unwrap_or_default().to_string_lossy().replace(['\t', '\n'], " ");
    if crate::timings::enabled() {
        let start = started.duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64);
        crate::timings::record_native(&name, start, kind == "cc-hit");
    }
    let Some(session) = std::env::var_os("__WHIZZLER_SESSION") else { return };
    if let Ok(mut f) = fs::File::options().append(true).create(true).open(session) {
        let _ = f.write_all(format!("{kind}\t{name}\t0\t0\t\n").as_bytes());
    }
}

/// What the compiler is, asked once per build: the answer takes several
/// processes, and a build runs hundreds of compilations.
fn identity(compiler: &Path) -> Option<String> {
    let memo = std::env::var_os("__WHIZZLER_SESSION").map(PathBuf::from).and_then(|session| {
        use std::os::unix::fs::MetadataExt;
        let md = fs::metadata(compiler).ok()?;
        let mut h = Sha256::new();
        h.field(compiler.as_os_str().as_encoded_bytes());
        for n in [md.dev(), md.ino(), md.size(), md.ctime() as u64, md.ctime_nsec() as u64] {
            h.field(n.to_le_bytes());
        }
        for name in crate::native_cache::TOOL_ENV.iter().flat_map(|names| names.iter()) {
            h.field(std::env::var_os(name).unwrap_or_default().as_encoded_bytes());
        }
        h.field(std::env::var_os("PATH").unwrap_or_default().as_encoded_bytes());
        h.field(std::env::var_os("HOME").unwrap_or_default().as_encoded_bytes());
        // `xcode-select --switch`
        h.field(fs::read_link("/var/db/xcode_select_link").unwrap_or_default().as_os_str().as_encoded_bytes());
        Some(crate::wrapper::memo_dir(&session).join(format!("cc-{}", h.hex())))
    });
    if let Some(text) = memo.as_ref().and_then(|file| fs::read_to_string(file).ok())
        && text.len() == 64
    {
        return Some(text);
    }
    let mut h = Sha256::new();
    h.field(crate::native_cache::compiler_identity(compiler)?);
    // The version, the default target, the helper programs' directory and
    // the configuration files the driver reads by itself.
    let out = Command::new(compiler).arg("-v").env("LC_ALL", "C").stdin(Stdio::null()).output().ok()?;
    if !out.status.success() {
        return None;
    }
    h.field(&out.stderr);
    for line in String::from_utf8_lossy(&out.stderr).lines() {
        if let Some(file) = line.strip_prefix("Configuration file: ") {
            h.field(fs::read(file).ok()?);
        }
    }
    if cfg!(not(target_os = "macos")) {
        // gcc's compilers and assembler are separate programs.
        for program in ["cc1", "cc1plus", "as"] {
            let out = Command::new(compiler).arg(format!("-print-prog-name={program}")).stdin(Stdio::null()).output().ok()?;
            let name = String::from_utf8(out.stdout).ok()?;
            let path: Vec<_> = std::env::split_paths(&std::env::var_os("PATH")?).collect();
            let found = crate::native_cache::find(&path, OsStr::new(name.trim()));
            if let Some(md) = found.and_then(|p| fs::metadata(p).ok()) {
                use std::os::unix::fs::MetadataExt;
                for n in [md.dev(), md.ino(), md.size(), md.mtime() as u64, md.ctime() as u64, md.ctime_nsec() as u64] {
                    h.field(n.to_le_bytes());
                }
            }
        }
    }
    let text = h.hex();
    if let Some(file) = memo {
        let _ = crate::wrapper::write_artifact_record(&file, &text);
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(line: &str) -> Option<Compile> {
        parse(&line.split_whitespace().map(OsString::from).collect::<Vec<_>>())
    }

    #[test]
    fn only_compilations_of_one_source_are_cached() {
        let c = parsed("-O3 -ffunction-sections -fPIC -gdwarf-2 -arch arm64 -I include -DX=1 -Wall -std=c11 -o out/a.o -c src/a.c").unwrap();
        assert_eq!((c.source.as_str(), c.output.as_path(), c.debug, c.plain_asm), ("src/a.c", Path::new("out/a.o"), true, false));
        assert!(c.preprocess.contains(&"-fpch-preprocess".to_string()));
        assert!(c.preprocess.contains(&"-E".to_string()) && !c.preprocess.iter().any(|a| a == "-c" || a == "-o"));
        assert!(!c.options.iter().any(|a| a == "src/a.c" || a == "out/a.o"));
        assert!(parsed("-g0 -Wa,--noexecstack -m64 -c -o a.o a.S").is_some_and(|c| !c.debug && !c.plain_asm));
        assert!(parsed("-c -o a.o a.s").unwrap().plain_asm);
        assert!(parsed("-x c++ -c -o a.o a.inc").is_some());
        for line in [
            "a.o b.o -o app", "-shared -o liba.so a.o", "-E a.c -o a.i", "-S -o a.s a.c", "-c a.c", "-c -o a.o", "-v",
            "-c -o a.o a.c b.c", "-c -o a.o -", "-c -o a.o @args", "-c -o a.o -x c -", "-c -o a.o a.m", "-c -o a.o a.c -x c++",
            "-c -o a.o a.c -save-temps", "-c -o a.o a.c -fmodules", "-c -o a.o a.c -fprofile-use=x", "-c -o a.o a.c -fplugin=x",
            "-c -o a.o a.c -march=native", "-c -o a.o a.c -gsplit-dwarf", "-c -o a.o a.c -Xclang -foo", "-c -o a.o a.c -mllvm -x",
            "-c -o a.o a.c -arch arm64 -arch x86_64", "-c -o a.o a.c -Wp,-MD,x", "-c -o a.o a.c -Wa,-a=x", "-c -o a.o a.c -specs=x",
            "-c -o a.o a.c --config=x", "-c -o a.o a.c --coverage", "-c -o a.o a.c -flto", "-c -o a.o a.c -B.", "-c -o a.o -o b.o a.c",
            "-c -o a.o a.c -O2,x", "-c -o a.o a.c -M", "-c -o a.o a.c -ivfsoverlay x", "-c -o a.o a.c -fsyntax-only",
            "-c -o a.o a.c -fdiagnostics-absolute-paths", "-c -o a.o a.c -imacros x.h",
        ] {
            assert_eq!(parsed(line), None, "{line}");
        }
    }

    #[test]
    fn dependency_files_need_their_names() {
        let c = parsed("-MD -MT x.o -MF x.d -c -o x.o x.c").unwrap();
        assert!(c.options.is_empty());
        assert!(c.preprocess.join(" ").contains("-MD -MT x.o -MF x.d"));
        assert!(parsed("-MMD -MP -MQ x.o -MF x.d -c -o x.o x.c").is_some());
        for line in ["-MD -c -o x.o x.c", "-MD -MF x.d -c -o x.o x.c", "-MF x.d -MT x.o -c -o x.o x.c", "-MD -MT x -MF x.d -c -o x.o x.s"] {
            assert_eq!(parsed(line), None, "{line}");
        }
    }

    #[test]
    fn keys_ignore_the_worktree_but_not_what_the_object_can_hold() {
        let hash = |worktree: &str, options: &str, text: &str| {
            let cwd = PathBuf::from(format!("/work/{worktree}/crate"));
            let target = format!("/work/{worktree}/target");
            let c = parsed(&format!("{options} -I{target}/gen -c -o {target}/x.o /dev/null.c")).unwrap();
            let mut prefixes = vec![(target, "$WHIZZLER{TARGET}")];
            if !c.debug {
                prefixes.push((cwd.to_str().unwrap().to_string(), "$WHIZZLER{CWD}"));
            }
            compute_cache_key(&c, "clang", "cc", text.as_bytes(), &prefixes, &cwd)
        };
        let text = |worktree: &str| format!("# 1 \"/work/{worktree}/target/gen/a.h\" 1\nint a;\n");
        let (one, two) = (hash("one", "-O2", &text("one")).unwrap(), hash("two", "-O2", &text("two")).unwrap());
        assert_eq!(one.shared, two.shared);
        assert_ne!(one.exact, two.exact);
        assert!(one.files.contains(Path::new("/work/one/target/gen/a.h")));
        assert_ne!(one.shared, hash("one", "-O3", &text("one")).unwrap().shared);
        assert_ne!(one.shared, hash("one", "-O2", &text("one").replace("int a", "int b")).unwrap().shared);
        // The exact key has the working directory, whatever the text names.
        let (one, two) = (hash("one", "-O2", "int a;\n").unwrap(), hash("two", "-O2", "int a;\n").unwrap());
        assert_eq!(one.shared, two.shared);
        assert_ne!(one.exact, two.exact);
        // A path in the program is part of it.
        let file = |worktree: &str| format!("char *f = \"/work/{worktree}/target/gen/a.h\";\n");
        assert_ne!(hash("one", "-O2", &file("one")).unwrap().shared, hash("two", "-O2", &file("two")).unwrap().shared);
        for text in ["asm(\".incbin \\\"x\\\"\");", "f(__builtin_FILE());", "#pragma GCC pch_preprocess \"x\""] {
            assert!(hash("one", "-O2", text).is_none(), "{text}");
        }
    }

    #[test]
    fn line_markers_name_files() {
        assert_eq!(line_marker(b"# 12 \"a b.h\" 1 3\n"), Some((&b"# 12 \""[..], &b"a b.h"[..], &b"\" 1 3\n"[..])));
        assert_eq!(line_marker(b"# 1 \"a\\\"b\"\n").unwrap().1, b"a\\\"b");
        for line in [&b"# comment \"x\"\n"[..], b"# 12\n", b"# 1 \"open\n", b"int x;\n"] {
            assert_eq!(line_marker(line), None);
        }
        assert_eq!(unescape(br#"a\"b\\c"#).as_deref(), Some(r#"a"b\c"#));
    }
}
