# Security & Integrity

`whizzler` shares compiled artifacts across workspaces, optionally fetches units from upstream mirrors, and loads a native codegen plugin into `rustc`. Every caching and patching layer is designed to **fail closed**—a damaged, tampered, or untrusted artifact is rejected and compiled fresh.

---

## Shared Store Integrity

Artifacts live in a content-addressed store (`v1/blobs/<shard>/<sha256>`, or LZ4-compressed under `v1/packed/<shard>/<sha256>` on copy-only filesystems), and each unit manifest records exact SHA-256 digests and byte sizes.

- **Verified before restore:** Every read checks digests and byte lengths. Missing, truncated, or modified entries fail closed as cache misses.
- **Copy-on-write isolation:** Artifacts enter and leave `target/` via APFS `clonefile` (macOS), reflinks (Btrfs/XFS/bcachefs), or copies—post-build tools (`strip`, `codesign`, `chmod`) never mutate shared store blobs. Immutable macOS build-time executables (`build_script_*`, `*.dylib`) are hardlinked read-only (`0555`) to preserve `syspolicyd` scan caches.
- **Generic cache verification:** Entries under `v1/generics/` carry a 32-byte `blake3` integrity header and are written atomically via temp-file + rename; corrupt entries fall back to fresh codegen.
- **Auditing & quarantine:** `whizzler store verify` rehashes store blobs, replay records, and native C/C++ cache entries, moving damaged entries, symlinks, or stray files to `<store>/v1/quarantine` (`--dry-run` reports without moving). `WHIZZLER_STORE_VERIFY=1` quarantines failing entries during normal builds.

### Filesystem & Path Hardening

- Store directories are created `0700` (owner-private); manifests and logs are created `0600` with `O_EXCL` and atomically renamed into place.
- Store reads use `O_NOFOLLOW` (and `CLONE_NOFOLLOW` on macOS) to block symlink traversal.
- Unit keys and blob digests must be strictly lowercase hex, preventing path traversal outside shard directories.

### Store Config Trust Boundary

Store locations (`[store] path` and `[store.projects]`) are loaded **only** from `$WHIZZLER_HOME/config.toml`—never from repository-local `.whizzler/config.toml` files. Local manifests are unsigned, so ignoring repo-local config prevents an untrusted checkout from redirecting builds to a poisoned store or pointing `store gc` at arbitrary paths.

On Unix, `config.toml` is ignored (falling back to `$WHIZZLER_HOME/store` with a warning) unless:
- `WHIZZLER_HOME` is an absolute path owned by `geteuid()` and not group/world-writable (`mode & 0o022 == 0`).
- `config.toml` opens with `O_NOFOLLOW` as a regular file (`nlink == 1`), owned by `geteuid()`, and not group/world-writable.

### Upstream Mirrors (`WHIZZLER_UPSTREAM_STORE`)

Every blob fetched from a mounted mirror or HTTP/HTTPS server (`whizzler store serve`) is SHA-256 verified against the manifest before ingest. Because manifests are not yet cryptographically signed, only point `WHIZZLER_UPSTREAM_STORE` at mirrors you control.

---

## Store Key Closure

A unit's key hashes every input that affects `rustc`'s output:
- `rustc` version/path and the content hash of `librustc_codegen_whizzler`.
- Compiler flags, `RUSTFLAGS`, and tracked Cargo environment variables.
- Content hashes of every source file `rustc` read and every `env!` variable queried.
- Build-script outputs and content-derived identities of every `--extern` dependency across the transitive graph.

Units depending on unverified or modified dependencies are never stored. As with Cargo fingerprints, keys cannot observe undeclared filesystem reads, network calls, or wall-clock reads inside `build.rs` or proc-macros.

---

## Plugin & Daemon Trust

- **Backend plugin ownership:** `whizzler` loads `librustc_codegen_whizzler` only if the dylib and every parent directory are owned by the current user or `root` and are not group/world-writable (`WHIZZLER_ALLOW_UNTRUSTED_BACKEND=1` overrides with a warning). `whizzler setup` refuses untrusted plugins and `whizzler doctor` reports `FAIL`.
- **Daemon isolation:** `whizzlerd` sockets and lockfiles live in owner-private `$WHIZZLER_HOME/daemon/` (or `/tmp/whizzler-<uid>/` when paths exceed Unix socket limits). `spawn_worker` sets `FD_CLOEXEC` on all inherited FDs `> 2` before `exec`, and `whizzler setup` stops stale workers and verifies worker identity.

---

## Binary Mitigations & Debug Info

| Mitigation | Status |
|---|---|
| Non-executable stack | ELF objects emit an empty `.note.GNU-stack` section. |
| PIE, RELRO, `/NXCOMPAT`, `/DYNAMICBASE` | Applied by `rustc`'s link step identically to LLVM. |
| Integer overflow & debug assertions | Lowered from `rustc` MIR as usual. |
| `-Z stack-protector=strong` / `all` | Implemented in [`compiler/codegen/src/stack_protect.rs`](../compiler/codegen/src/stack_protect.rs). |
| `-C control-flow-guard`, `-Z cf-protection`, `-Z branch-protection`, `-Z sanitizer` | Not implemented (backend warns); use `whizzler build --llvm`. |

### Stack Protector

```sh
RUSTFLAGS="-Zstack-protector=strong" whizzler build --release
```

Selected after optimization from each function's final IR: `strong` protects functions with a surviving stack slot (arrays, aggregates, address-taken locals, including inlined ones); `all` protects every returning function. Protected functions disable tail calls and verify a canary above all locals before returning (`__stack_chk_guard` via GOT on macOS & Linux AArch64; `%fs:0x28` on Linux x86_64; failure calls `__stack_chk_fail`).

### DWARF Line Tables

With `-Cdebuginfo` (dev profile or `debug = "line-tables-only"`), `whizzler-object` emits DWARF 4 `.debug_line` and minimal `.debug_info` records (Mach-O `__DWARF` / ELF `.debug_*`), preserved across whole-program LTO. Backtraces include `file:line:column` and `lldb` line breakpoints resolve; variable/type/inlined-frame DWARF records are not emitted yet.
