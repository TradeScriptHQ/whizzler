# Usage, Store & Replay Guide

`whizzler` wraps `cargo` transparently. Workspaces, `-p`, `--features`, profiles, `build.rs`, proc-macros, and `Cargo.lock` behave identically to Cargo.

---

## Cargo Commands & Whizzler Flags

| Commands | Behavior |
|---|---|
| `build`, `run`, `rustc`, `install` | LLVM-free backend (`rustc_codegen_whizzler`), shared store, `whizzlerd` daemon pool, parallel frontend (`-Zthreads`), and replay. |
| `test`, `bench` | Same as `build`, with unwinding enabled so test harnesses catch panics. |
| `check`, `clippy` | Shared store and parallel frontend (metadata only; no machine codegen). |
| `doc`, `rustdoc`, `fix`, `package`, `publish` | Shared store and parallel frontend (`rustdoc` HTML is not cached). |
| All other Cargo commands (`clean`, `fmt`, `tree`, `metadata`, `cargo-*`) | Forwarded straight to `cargo`. |

### Front-End Flags

Parsed and stripped before `cargo` runs:

| Flag | Effect |
|---|---|
| `--llvm` | Use LLVM instead of `rustc_codegen_whizzler` while keeping the shared store and parallel frontend. |
| `--no-store` | Skip reading from and writing to the shared build store. |
| `--unwind` | Compile non-`panic=abort` units with `whizzler` (enabled by default unless the profile sets `panic = "abort"`). |
| `--host-macros` | Also compile proc-macros and host libraries with `whizzler` (macOS ARM64 & Linux glibc; falls back to LLVM if unloadable). |
| `--power auto\|eco\|max` | Override CPU/thread budget (`auto` leaves cores free and switches to `eco` on battery; CI/headless Linux defaults to `max`). |

### Fail-Closed LLVM Fallback

`whizzler` automatically retries a crate with LLVM (and records it so future builds go straight to LLVM) when a target is unsupported, the plugin is missing/mismatched, a crate is a build script or proc-macro (without `--host-macros`), or a crate hits an unsupported construct.

---

## Built-In Tools

### `whizzler timings`

Profiles a build crate-by-crate: store hits, frontend/opt/codegen/link phases, C/C++ cache hits, parallelism, and critical path.

```sh
whizzler timings [--release] [--html report.html] [--json] [--top N] [--save-log FILE] [--from-log FILE] [-- <cargo args>]
```

### `whizzler store`

Manages the content-addressed machine-wide build store. Store path precedence:
1. `WHIZZLER_STORE`
2. Longest directory prefix under `[store.projects]` in `$WHIZZLER_HOME/config.toml`
3. `[store] path` in `$WHIZZLER_HOME/config.toml`
4. Default `$WHIZZLER_HOME/store` (`~/.whizzler/store`)

| Command | Purpose |
|---|---|
| `whizzler store status` | Size, unit count, active store source, cross-filesystem check, and reuse count. |
| `whizzler store path` | Print resolved store directory. |
| `whizzler store gc [--older-than DAYS] [--max-size N[K\|M\|G]] [--all]` | Evict old/excess units, prune unreferenced blobs, and clean native cache & quarantine. |
| `whizzler store verify [--dry-run]` | Rehash all blobs, replay records, and native cache entries; quarantine corrupt files. |
| `whizzler store serve [--addr HOST:PORT]` | Expose the local store read-only over HTTP/1.1 for `WHIZZLER_UPSTREAM_STORE`. |
| `whizzler store config [set\|unset [--project [DIR]] [PATH]]` | Inspect or edit global and per-project store paths in `$WHIZZLER_HOME/config.toml`. |

### `whizzler daemon`, `du`, `install`, `setup`, `doctor`, `self-update`

- `whizzler daemon status | stop`: inspect or shut down resident `whizzlerd` workers (workers start on demand and exit after 300 s idle).
- `whizzler du [DIR]`: report true exclusive disk usage on copy-on-write filesystems (APFS) where `du` overcounts cloned store blobs.
- `whizzler install --path DIR`: release-builds via `whizzler`, reuses the workspace store/target, installs binaries, and keeps Cargo's `.crates.toml`/`.crates2.json` in sync.
- `whizzler setup [--backend PATH]`: installs `whizzler`, `whizzlerd`, and the backend plugin under `~/.whizzler`, stopping stale workers.
- `whizzler doctor`: validates `PATH`, toolchain, plugin ownership/match, linker, native cache, and store health (exits `1` on any failure).
- `whizzler self-update [--version vX.Y.Z] [--check] [--force]`: downloads, SHA-256-verifies, and atomically installs a GitHub release.

---

## Whole-Build Replay & Caches

- **Whole-build replay (`cli/src/replay.rs`):** When `whizzler build` runs on a clean git tree whose commit, flags, toolchain, Cargo config, and tracked env vars match a prior build, `whizzler` restores artifacts via copy-on-write clones in milliseconds—for both debug and release builds. Recording runs asynchronously in a detached `whizzler __record-replay` worker (`WHIZZLER_REPLAY=0` disables; `WHIZZLER_REPLAY_SYNC=1` forces synchronous recording).
- **Workspace relocation:** Workspace roots are remapped to `/whizzler-workspace` in keys and debug info so separate git worktrees share compiled crates (`WHIZZLER_REPLAY` / `WHIZZLER_RELOCATE_WORKSPACE=0` disables).
- **Build-script & native C/C++ caches:** `build.rs` `OUT_DIR` outputs and `cargo:` directives are cached automatically (`WHIZZLER_BUILD_SCRIPT_CACHE=0` disables). C/C++ objects compiled by build scripts are cached in `$WHIZZLER_HOME/native-cache` or delegated to `ccache` when on `PATH` (`WHIZZLER_NATIVE_CACHE=0` disables; `1` forces built-in cache).
- **Multi-build CPU scheduler (`cli/src/scheduler.rs`):** Coordinates `-j` and `-Zthreads` across concurrent `whizzler` builds on the same machine via lock slots in `$WHIZZLER_HOME/scheduler/` (`WHIZZLER_SCHEDULER=0` disables).
