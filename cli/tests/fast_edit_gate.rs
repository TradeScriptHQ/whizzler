//! Fast-edit correctness gate: a `whizzler build` that patches the executable in
//! place (`fast_edit.rs`, `delta.rs`) must leave a program that does what a full
//! build of the same source does.
//!
//! Builds a two-crate workspace with `whizzler build` in a fresh `WHIZZLER_HOME`,
//! then edits it, rebuilds, and runs the executable after every step. The fast
//! path only exists on Apple Silicon, so the gate runs there (by CI, through
//! `cargo test --workspace`, after the release backend is built).

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// A directory holding `whizzler`, `whizzlerd` and the backend plugin, which
/// `whizzler setup` installs together: this test's own build, or the release one.
fn toolset_dir() -> PathBuf {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_whizzler"));
    let dir = bin.parent().expect("whizzler binary has a parent directory").to_path_buf();
    let mut candidates = vec![dir.clone()];
    if let Some(target_dir) = dir.parent() {
        candidates.push(target_dir.join("release"));
    }
    let complete = |d: &Path| {
        ["whizzler", "whizzlerd", "librustc_codegen_whizzler.dylib"].iter().all(|f| d.join(f).is_file())
    };
    candidates.iter().find(|d| complete(d)).cloned().unwrap_or_else(|| {
        panic!(
            "no directory holds whizzler, whizzlerd and librustc_codegen_whizzler.dylib (looked in {}); \
             build them first: cargo build --release -p rustc_codegen_whizzler -p whizzler-tool",
            candidates.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
        )
    })
}

/// A scratch directory, removed with its daemons when the test ends (or fails).
struct Scratch {
    root: PathBuf,
}

impl Scratch {
    fn new() -> Self {
        // Not `env::temp_dir()`: `whizzlerd` listens on `$WHIZZLER_HOME/daemon/worker-<i>.sock`, and under macOS's
        // `$TMPDIR` (`/var/folders/…/T/`) that path passes the 104-byte limit of a Unix socket path. The daemon then
        // cannot listen, and builds quietly go without the fast path this test is about.
        let root = PathBuf::from(format!("/tmp/whizzler-feg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("cargo-home")).unwrap();
        Scratch { root }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn ws(&self) -> PathBuf {
        self.root.join("ws")
    }

    /// `program`, with this scratch's whizzler home and a cargo home without the
    /// user's config (no `rustc-wrapper`), and none of the caller's build settings.
    fn command(&self, program: &Path) -> Command {
        let mut cmd = Command::new(program);
        for (k, _) in env::vars_os() {
            let k = k.to_string_lossy();
            if k.starts_with("WHIZZLER") || k.starts_with("__WHIZZLER") {
                cmd.env_remove(k.as_ref());
            }
        }
        for k in [
            "RUSTC",
            "RUSTC_WRAPPER",
            "RUSTC_WORKSPACE_WRAPPER",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_TARGET_DIR",
            "CARGO_BUILD_TARGET_DIR",
            "CARGO_BUILD_RUSTC_WRAPPER",
            "CARGO_INCREMENTAL",
        ] {
            cmd.env_remove(k);
        }
        let path = env::var_os("PATH").unwrap_or_default();
        let mut paths = vec![self.home().join("bin")];
        paths.extend(env::split_paths(&path));
        cmd.env("PATH", env::join_paths(paths).unwrap())
            .env("WHIZZLER_HOME", self.home())
            .env("CARGO_HOME", self.root.join("cargo-home"));
        cmd
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let whizzler = self.home().join("bin").join("whizzler");
        if whizzler.is_file() {
            let _ = self.command(&whizzler).args(["daemon", "stop"]).output();
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

const GEN_RS: &str = r#"pub fn nums() -> impl Iterator<Item = u32> {
    0u32..3
}

pub fn label() -> &'static str {
    "v1"
}

pub struct Tag;

impl Tag {
    #[inline(never)]
    pub fn name(&self) -> &'static str {
        "tag-v1"
    }
}
"#;

const USER_RS: &str = r#"pub fn run() {
    let mut out = Vec::new();
    for x in crate::gen::nums() {
        out.push(x);
        if out.len() > 8 {
            break;
        }
    }
    println!("{} {} {:?} other={:?}", crate::gen::label(), crate::gen::Tag.name(), out, other());
}

// Uses the type `nums()` is switched to below, so that type's code is already in
// the executable and a patch of `nums()` alone would apply.
fn other() -> Vec<u32> {
    let mut v = Vec::new();
    for x in std::iter::repeat(7u32).take(3) {
        v.push(x);
    }
    v
}
"#;

fn write_workspace(ws: &Path) {
    let files = [
        ("Cargo.toml", "[workspace]\nmembers = [\"lib\", \"app\"]\nresolver = \"2\"\n"),
        ("lib/Cargo.toml", "[package]\nname = \"gatelib\"\nversion = \"0.1.0\"\nedition = \"2021\"\n"),
        ("lib/src/lib.rs", "mod gen;\nmod user;\npub use user::run;\n"),
        ("lib/src/gen.rs", GEN_RS),
        ("lib/src/user.rs", USER_RS),
        (
            "app/Cargo.toml",
            "[package]\nname = \"gateapp\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\ngatelib = { path = \"../lib\" }\n",
        ),
        ("app/src/main.rs", "#[inline(never)]\nfn banner() -> &'static str {\n    \"bin-v1\"\n}\n\nfn main() {\n    print!(\"{} \", banner());\n    gatelib::run();\n}\n"),
    ];
    for (rel, content) in files {
        let p = ws.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, content).unwrap();
    }
}

fn edit(path: &Path, from: &str, to: &str) {
    let src = fs::read_to_string(path).unwrap();
    assert!(src.contains(from), "{} does not contain {from:?}", path.display());
    fs::write(path, src.replacen(from, to, 1)).unwrap();
}

#[test]
fn fast_edit_matches_a_full_build() {
    let tools = toolset_dir();
    let scratch = Scratch::new();
    let ws = scratch.ws();
    write_workspace(&ws);

    let setup = scratch
        .command(&tools.join("whizzler"))
        .arg("setup")
        .arg("--backend")
        .arg(tools.join("librustc_codegen_whizzler.dylib"))
        .output()
        .expect("spawn whizzler setup");
    assert!(setup.status.success(), "whizzler setup failed:\n{}", text(&setup));

    let whizzler = scratch.home().join("bin").join("whizzler");
    let build = || -> String {
        let out = scratch
            .command(&whizzler)
            .arg("build")
            // say why an edit was not fast-patched
            .env("WHIZZLER_FAST_EDIT_TRACE", "1")
            .env("WHIZZLER_DELTA_TRACE", "1")
            .current_dir(&ws)
            .output()
            .expect("spawn whizzler build");
        let log = text(&out);
        assert!(out.status.success(), "whizzler build failed:\n{log}");
        log
    };
    let run = || -> String {
        let exe = ws.join("target/debug/gateapp");
        let out = Command::new(&exe).output().unwrap_or_else(|e| panic!("run {}: {e}", exe.display()));
        assert!(out.status.success(), "{} failed:\n{}", exe.display(), text(&out));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    let gen_rs = ws.join("lib/src/gen.rs");
    let main_rs = ws.join("app/src/main.rs");

    build();
    assert_eq!(run(), "bin-v1 v1 tag-v1 [0, 1, 2] other=[7, 7, 7]", "full build");

    // Edit #1 right after the cold build: body-only edit to a method inside an `impl` block
    // must fast-patch without invalidating the enclosing `DefKind::Impl` owner.
    edit(&gen_rs, "\"tag-v1\"", "\"tag-v2\"");
    let log0 = build();
    assert!(log0.contains("fast-patched"), "first impl-method edit after cold build was not fast-patched:\n{log0}");
    assert_eq!(run(), "bin-v1 v1 tag-v2 [0, 1, 2] other=[7, 7, 7]", "first impl-method edit");

    // Binary crate edit: editing a non-generic function in `app/src/main.rs` must also fast-patch.
    edit(&main_rs, "\"bin-v1\"", "\"bin-v2\"");
    let log_bin = build();
    assert!(log_bin.contains("fast-patched"), "binary-crate edit was not fast-patched:\n{log_bin}");
    assert_eq!(run(), "bin-v2 v1 tag-v2 [0, 1, 2] other=[7, 7, 7]", "binary-crate edit:\n{log_bin}");

    // Edit a free function in the library crate.
    edit(&gen_rs, "\"v1\"", "\"v2\"");
    let log1 = build();
    assert!(log1.contains("fast-patched"), "free-fn edit was not fast-patched:\n{log1}");
    assert_eq!(run(), "bin-v2 v2 tag-v2 [0, 1, 2] other=[7, 7, 7]", "free-fn edit");
    edit(&gen_rs, "\"v2\"", "\"v3\"");
    let log = build();
    assert!(log.contains("fast-patched"), "a body-only edit was not fast-patched, so this gate tests nothing:\n{log}");
    assert_eq!(run(), "bin-v2 v3 tag-v2 [0, 1, 2] other=[7, 7, 7]", "fast-patched edit");

    // Only the hidden type behind `-> impl Iterator` changes. Its caller in `user.rs` is compiled
    // against `Range<u32>`, so patching `nums()` alone made it print `[3, 4, 5, 6]`.
    edit(&gen_rs, "0u32..3", "std::iter::repeat(7u32).take(3)");
    let log = build();
    assert_eq!(run(), "bin-v2 v3 tag-v2 [7, 7, 7] other=[7, 7, 7]", "edit of an `-> impl Trait` body:\n{log}");

    // And the fast path still works afterwards.
    edit(&gen_rs, "\"v3\"", "\"v4\"");
    let log = build();
    assert!(log.contains("fast-patched"), "body-only edit after the fallback was not fast-patched:\n{log}");
    assert_eq!(run(), "bin-v2 v4 tag-v2 [7, 7, 7] other=[7, 7, 7]", "fast-patched edit after the fallback");

    // Adding a brand-new private helper function and calling it from an edited function
    // must also fast-patch in place (placed into `__WHIZZLER_P` alongside the edited caller).
    edit(
        &gen_rs,
        "\"v4\"\n}",
        "helper_label()\n}\n\n#[inline(never)]\nfn helper_label() -> &'static str {\n    \"v5-helper\"\n}",
    );
    let log = build();
    assert!(log.contains("fast-patched"), "adding a new private helper fn was not fast-patched:\n{log}");
    assert_eq!(run(), "bin-v2 v5-helper tag-v2 [7, 7, 7] other=[7, 7, 7]", "fast-patched edit with new private helper");
}
