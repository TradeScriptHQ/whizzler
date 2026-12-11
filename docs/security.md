# Security

`whizzler` shares compiled artifacts across workspaces, optionally pulls prebuilt units from upstream mirrors, and loads a native codegen plugin into `rustc`. This document describes the integrity checks, filesystem isolation, trust boundaries, and binary exploit mitigations built into `whizzler`.

## Store Integrity & Isolation

Every cached artifact in the shared store is content-addressed by the SHA-256 digest of its bytes (`v1/blobs/<shard>/<sha256>` or LZ4-compressed under `v1/packed/<shard>/<sha256>`). Every unit manifest records the exact SHA-256 digest and byte size of each output it restores.

- **Verified on every read:** Before restoring files into `target/`, `whizzler` verifies digests and sizes. Any missing, truncated, or modified entry fails closed as a cache miss and triggers a fresh compile.
- **Copy-on-write isolation:** Blobs enter and leave `target/` via copy-on-write clones (APFS `clonefile` on macOS, reflinks on Btrfs/XFS/bcachefs) or copies, so post-build tools (`strip`, `codesign`, `chmod`) never mutate shared store blobs in place. On macOS, immutable build-time executables (`build_script_*` and `*.dylib`) are hardlinked read-only (`0555`) to preserve `syspolicyd` inode caches.
- **Store verification and quarantine:** `whizzler store verify` rehashes all store blobs, replay records, and native C/C++ cache entries, moving corrupted entries, symlinks, or stray files into `<store>/v1/quarantine` (or reporting only with `--dry-run`). Setting `WHIZZLER_STORE_VERIFY=1` quarantines failing entries during normal builds. Builds never read from quarantine; `whizzler store gc` removes aged quarantine entries.
- **Generic cache integrity:** Entries in the cross-crate generic codegen cache (`v1/generics/`) carry a 32-byte `blake3` integrity header and are written atomically via temp-file + rename. Corrupt or truncated entries fail closed to fresh codegen.

### Filesystem Permissions & Path Hardening

- Store directories are created private to the owner (`0700` on Unix).
- Manifests and logs are created with `O_EXCL` and `0600` permissions, then atomically renamed into place.
- Store files are opened with `O_NOFOLLOW` (and cloned with `CLONE_NOFOLLOW` on macOS) to prevent symlink traversal.
- Unit keys and blob IDs must be strictly lowercase hex digests, preventing path traversal outside shard directories.

### Store Configuration

Persistent store locations (`[store] path` and `[store.projects]`) are read **only** from `$WHIZZLER_HOME/config.toml`, never from repository-local or ancestor `.whizzler/config.toml` files:

- **Why repo-local config is rejected:** Local store manifests are not cryptographically signed; trust depends on the store living in a user-private directory. Honoring `.whizzler/config.toml` inside a cloned repository or shared parent directory would allow an untrusted repo or local attacker to redirect builds to a poisoned store or direct store GC at arbitrary paths.
- **Ownership and mode checks:** `config.toml` is ignored if `WHIZZLER_HOME` is relative. On Unix, `$WHIZZLER_HOME` must be owned by the current user (`geteuid()`) and not group- or world-writable (`mode & 0o022 == 0`). `config.toml` is opened with `O_NOFOLLOW` and accepted only if it is a regular file with `nlink == 1`, owned by `geteuid()`, and not group- or world-writable. Any failure falls back to `$WHIZZLER_HOME/store` with a warning.

### Upstream Mirrors (`WHIZZLER_UPSTREAM_STORE`)

When `WHIZZLER_UPSTREAM_STORE` points to a mounted directory or HTTP/HTTPS server (such as `whizzler store serve`):

- Every downloaded blob is SHA-256 verified against the digest recorded in the manifest before it is accepted or written to the local store.
- Tampered or truncated upstream responses are rejected and fall back to local compilation.
- Because manifests themselves are not yet signed, point `WHIZZLER_UPSTREAM_STORE` only at mirrors you control or trust.

### Store Key Closure

A unit's store key hashes every input that determines `rustc`'s output:
- `rustc` version and path, plus the content hash of the whizzler plugin.
- All compiler arguments, `RUSTFLAGS`, and Cargo environment variables for the crate.
- Content hashes of every source file `rustc` read and every `env!` variable it queried.
- Build-script outputs and the content-derived identity of every `--extern` dependency (covering the full transitive dependency graph).

Any dependency not built through `whizzler` or modified afterward lacks a valid identity; dependent units are not stored. Like Cargo fingerprints, keys cannot observe undeclared files, network requests, or wall-clock reads inside build scripts or proc-macros. System linkers, SDKs, and system libraries are keyed by path rather than content.

---

## Backend Plugin & Daemon Trust

- **Plugin ownership check:** `whizzler` loads `librustc_codegen_whizzler` into `rustc` only when the plugin file and every parent directory are owned by the current user or `root` and are not writable by group/others. If the check fails, builds fall back to LLVM and `whizzler doctor` reports `FAIL`. `whizzler setup` refuses to install an untrusted plugin. `WHIZZLER_ALLOW_UNTRUSTED_BACKEND=1` overrides this check with a warning.
- **Resident daemon (`whizzlerd`):** Worker sockets and lockfiles live in owner-private directories (`$WHIZZLER_HOME/daemon/`, or a user-owned `/tmp/whizzler-<uid>/` directory when `$WHIZZLER_HOME` exceeds Unix socket path limits). `whizzler setup` stops stale workers and verifies worker identity before reuse.

---

## Binary Exploit Mitigations

| Mitigation | Status |
|---|---|
| Non-executable stack | ELF objects emit an empty `.note.GNU-stack` section. |
| PIE, RELRO, `/NXCOMPAT`, `/DYNAMICBASE` | Applied by `rustc`'s link step identically to LLVM. |
| Integer overflow checks & debug assertions | Emitted in MIR by `rustc` and compiled by whizzler. |
| `-Z stack-protector=strong` / `all` | Implemented in `crates/whizzler-codegen/src/stack_protect.rs`. |
| `-C control-flow-guard`, `-Z cf-protection`, `-Z branch-protection`, `-Z sanitizer` | Not implemented; the backend warns for each. Use `whizzler build --llvm`. |

### Stack Protector Details

```sh
RUSTFLAGS="-Zstack-protector=strong" whizzler build --release
```

Protection is decided after optimization from each function's final IR:

- `strong`: protects functions that keep a stack slot (arrays, aggregates, address-taken locals, including inlined ones).
- `all`: protects every function that returns.
- `basic`: protects byte buffers of 8+ bytes (available in standalone `whizzler-ir` only).

The prologue stores the guard in a canary slot above all other locals; each return checks it and branches to a cold failure call on mismatch. Protected functions do not emit tail calls.

| Platform | Guard Source | Failure Handler |
|---|---|---|
| macOS (AArch64 & x86_64), Linux AArch64 | `__stack_chk_guard` (via GOT) | `__stack_chk_fail` |
| Linux x86_64 | `%fs:0x28` | `__stack_chk_fail` |

---

## Debug Information

With `-Cdebuginfo` (such as Cargo's `dev` profile or `debug = "line-tables-only"`), `whizzler-object` emits DWARF 4 line tables (`.debug_line` and minimal `.debug_info` compile units and subprograms) in Mach-O `__DWARF` and ELF `.debug_*` sections:

- Panic backtraces report `file:line:column` and breakpoints (`b file.rs:N`) resolve in `lldb`.
- Whole-program LTO builds preserve line tables when debug info is enabled.
- Variable, type, and inlined-frame DWARF records are not emitted yet.
- Without `-Cdebuginfo`, release outputs contain no debug sections.
