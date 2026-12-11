# CLI Reference

`whizzler` wraps Cargo's command line and invokes the real `cargo`. Workspaces, `-p`, features, profiles, build scripts, proc-macros, and lockfiles work identically to Cargo.

## Cargo Subcommands

| Command | Behavior |
|---|---|
| `build`, `run`, `rustc`, `install` | Uses the whizzler codegen backend, shared store, resident daemon pool, and parallel frontend (`-Zthreads`). |
| `test`, `bench` | Same as `build`, with unwinding enabled so test harnesses catch panics. |
| `check`, `clippy` | Uses the shared store and parallel frontend (no machine code generation). |
| `doc`, `rustdoc`, `fix`, `package`, `publish` | Uses the shared store and parallel frontend (`rustdoc` output itself is not cached). |
| All other Cargo commands (`clean`, `fmt`, `metadata`, `tree`, `add`, `update`, `new`, `vendor`, aliases, `cargo-*` plugins) | Passed directly to `cargo` unchanged. |

`whizzler +toolchain <cmd>` works the same way as Cargo's `+toolchain` override. Release executables use whizzler's whole-program LTO by default (see [docs/architecture.md](architecture.md#whole-program-lto)).

### Whizzler Flags

These flags are parsed and stripped by `whizzler` before Cargo runs:

| Flag | Effect |
|---|---|
| `--llvm` | Compile with LLVM instead of `rustc_codegen_whizzler` (the shared store and parallel frontend remain active). |
| `--no-store` | Disable reading from and writing to the shared build store. |
| `--unwind` | Compile units without `panic=abort` using whizzler (default unless the profile sets `panic = "abort"`). |
| `--host-macros` | Also compile proc-macros and host libraries with whizzler (macOS Apple Silicon and Linux glibc hosts). Same as `WHIZZLER_HOST_MACROS=1`. Falls back to LLVM if `rustc` cannot load a proc-macro. |
| `--power auto\|eco\|max` | Control CPU and thread budget. Overrides `WHIZZLER_POWER`. |

### Automatic LLVM Fallback

`whizzler` falls back to LLVM and logs a one-line reason when:
- `--llvm` is passed, the target is unsupported, or the backend plugin is missing or mismatched for the active `rustc`.
- A unit is a build script or proc-macro (unless `--host-macros` is enabled).
- A crate hits an unsupported construct in the whizzler backend. The crate is recorded in the store and retried immediately with LLVM; subsequent builds route it directly to LLVM.

---

## Built-In Subcommands

### `whizzler timings`

Runs `whizzler build` and reports per-crate store hits, frontend/backend/opt/codegen/link phase timings, native C/C++ cache hits, CPU usage, and critical path:

```sh
whizzler timings [--release] [--html PATH] [--json] [--top N] [--save-log FILE] [--from-log FILE] [-- <cargo build args>]
```

- `--html PATH`: write a self-contained timeline (Gantt) HTML report.
- `--json`: emit machine-readable JSON instead of the text summary.
- `--top N`: number of slowest crates to display (default `15`; `0` for all).
- `--save-log FILE` / `--from-log FILE`: save or replay raw timing event logs.

### `whizzler store`

Manages the machine-wide content-addressed build store. Active store root resolution order:

1. `WHIZZLER_STORE` (when non-empty)
2. Longest directory prefix match in `[store.projects]` in `$WHIZZLER_HOME/config.toml`
3. `[store] path` in `$WHIZZLER_HOME/config.toml`
4. Default `$WHIZZLER_HOME/store` (typically `~/.whizzler/store`)

Repository-local `.whizzler/config.toml` files are intentionally ignored (see [docs/security.md](security.md#store-configuration)).

| Command | Effect |
|---|---|
| `whizzler store status` | Show store size, unit count, active source, cross-filesystem check, and space saved (default subcommand). |
| `whizzler store gc [--older-than DAYS] [--max-size N[K\|M\|G]] [--all]` | Evict units unused for `DAYS` (default `30`) or above `--max-size`, prune unreferenced blobs, clean the C/C++ native cache, and age out quarantine entries. |
| `whizzler store verify [--dry-run]` | Rehash store blobs, replay records, and native cache entries; move damaged or tampered files to `<store>/v1/quarantine` (or report only with `--dry-run`). |
| `whizzler store serve [--addr HOST:PORT]` | Serve the local store read-only over HTTP/1.1 for use with `WHIZZLER_UPSTREAM_STORE`. |
| `whizzler store path` | Print the resolved store root path. |
| `whizzler store config` | Print the resolved store root, its source, and `$WHIZZLER_HOME/config.toml`. |
| `whizzler store config set [--project [DIR]] <PATH>` | Set the global `[store] path` or a per-project override (`DIR` defaults to `.`). |
| `whizzler store config unset [--project [DIR]]` | Remove the global or per-project store override. |

### `whizzler daemon`

Manages the resident `whizzlerd` compiler daemon pool (`$WHIZZLER_HOME/daemon/`):

```sh
whizzler daemon status   # show active whizzlerd worker slots
whizzler daemon stop     # stop all running whizzlerd workers
```

Workers start automatically on demand during builds and exit after being idle (`300` seconds by default).

### `whizzler watch`

Runs a live-reloading watch loop using `whizzlerd` and `whizzler-hotpatch`:

```sh
whizzler watch [--bin NAME] [--release] [--crate-dir DIR] [--prewarm-dir DIR] [-- <app args>]
```

Watches Rust sources, compiles changed functions via `whizzlerd`, and pushes patches to the running process over a Unix socket (`MAP_JIT` direct patching on macOS Apple Silicon, `dlopen` fallback elsewhere). Pass `--prewarm-dir` (auto-detected for Tauri `src-tauri` crates) to speculatively keep compiler state warm in memory.

### `whizzler du`

```sh
whizzler du [DIR]
```

Reports actual exclusive disk usage of a `target/` directory on copy-on-write filesystems such as APFS, where standard `du` overcounts cloned blobs.

### `whizzler install`

`whizzler install --path DIR` builds with `whizzler build --release`, reuses the workspace lockfile, `target/`, and store, copies binaries into `<root>/bin`, and updates `.crates.toml` and `.crates2.json` so `cargo install --list` and `cargo uninstall` stay in sync. Other forms (`whizzler install <crate>`, `--git`, etc.) run Cargo's own `install` with the whizzler backend and store (`WHIZZLER_CARGO_INSTALL=1` forces Cargo's path).

### `whizzler setup`, `doctor`, `self-update`, `--whizzler-version`

- `whizzler setup [--backend PATH]...`: installs `whizzler`, `whizzlerd`, and one or more backend plugins under `~/.whizzler`, stops stale daemon workers, and records each plugin's toolchain in a `.rustc-version` marker.
- `whizzler doctor`: checks `PATH`, toolchain resolution, plugin match and permissions, native C/C++ cache, linker (Linux), and store health. Exits `1` on any `FAIL`.
- `whizzler self-update [--version vX.Y.Z | --nightly] [--check] [--force]`: downloads a release archive and `SHA256SUMS.txt` from GitHub (`WHIZZLER_REPO`, default `TradeScriptHQ/whizzler`), verifies SHA-256, stages `setup`, and atomically swaps binaries and plugins.
- `whizzler --whizzler-version`: prints version, commit, release channel, and pinned toolchain.

---

## Power & CPU Scheduling

`--power <mode>` or `WHIZZLER_POWER=<mode>`:

| Mode | Cargo `-j` | `-Zthreads` | macOS QoS |
|---|---|---|---|
| `auto` (default, AC power) | `cores - min(4, cores / 4)` (all cores if `<= 4`) | `2` (`1` for LLVM units) | default |
| `auto` (battery) or `eco` | half of performance cores (min `1`) | `1` | utility |
| `max`, or `auto` in CI / headless Linux | all cores | `4` | default |

Explicit `-j` / `--jobs`, `WHIZZLER_JOBS`, `CARGO_BUILD_JOBS`, and `build.jobs` take precedence in that order. Concurrent `whizzler` builds on one machine coordinate CPU slots under `$WHIZZLER_HOME/scheduler/slots` (`WHIZZLER_SCHEDULER=0` disables shared scheduling).

---

## Toolchain Selection

Backend plugins link against a specific `rustc` version. `whizzler` selects the toolchain in order:

1. `WHIZZLER_CARGO` / `WHIZZLER_RUSTC`
2. `whizzler +toolchain ...`
3. `RUSTUP_TOOLCHAIN` (when nightly or matching an installed plugin)
4. Project `rust-toolchain.toml` / `rust-toolchain` (when matching an installed plugin)
5. `rustup` default toolchain (when matching an installed plugin)
6. A plugin's recorded `.rustc-version` toolchain (if installed)
7. `nightly`, or any installed toolchain a plugin links against
8. Whatever `rustup` selects in the current directory

For stable toolchains with a matching stable plugin, `whizzler` sets `RUSTC_BOOTSTRAP=1` only on wrapped `rustc`/`rustdoc` invocations that pass `-Zcodegen-backend=...` (and read-only internal Cargo config/unit-graph queries)—never on `build.rs`, user proc-macros, LLVM-fallback crates, or probes. Setting `RUSTC_BOOTSTRAP=-1` disables `-Zcodegen-backend` and `-Zthreads` and falls back to LLVM.

---

## Whole-Build Replay

When `whizzler build` runs on a clean git worktree for a commit already built on the same machine with matching arguments, toolchain, Cargo config, and environment:

- Replay applies only to `whizzler build` without `--target-dir`, `--message-format`, `--timings`, `--unit-graph`, `--build-plan`, `--artifact-dir`, `--out-dir`, `--manifest-path`, `-v`/`--verbose`, or `-Z`, with at most one `--target`, and no Cargo config overriding `target-dir`.
- The git worktree must be clean (no modified or untracked files; ignored files are allowed) and the workspace must have a `Cargo.lock`.
- Cleanliness is checked from the git index with parallel file hashing, falling back to `git status` for submodules, sparse/split indexes, or EOL filters.
- Before restoring artifacts, `whizzler` re-verifies all untracked/external dep-info files, build-script `rerun-if-changed` paths, and `rerun-if-env-changed` / `env!` variables recorded by the original build.
- Recording runs asynchronously after Cargo finishes in a detached `whizzler __record-replay` worker using copy-on-write snapshots so builds return with zero post-build wait (`WHIZZLER_REPLAY_SYNC=1` forces synchronous recording; `WHIZZLER_REPLAY=0` disables replay).

---

## Environment Variables

| Variable | Effect |
|---|---|
| `WHIZZLER_HOME` | Whizzler data directory (default `~/.whizzler`). |
| `WHIZZLER_STORE` | Override shared store root (takes precedence over `config.toml`). |
| `WHIZZLER_UPSTREAM_STORE` | Read-only upstream store (`<dir>`, `http://...`, or `https://...`) for read-through pulls; all blobs are SHA-256 verified on ingest. |
| `WHIZZLER_STORE_VERIFY=1` | Quarantine and report store entries that fail verification during builds. |
| `WHIZZLER_STORE_PACK=0` | Disable LZ4 blob compression on copy-only filesystems. |
| `WHIZZLER_BACKEND` | Explicit path to `librustc_codegen_whizzler.{dylib,so,dll}`. |
| `WHIZZLER_ALLOW_UNTRUSTED_BACKEND=1` | Allow loading a plugin writable by other users (prints a warning). |
| `WHIZZLER_CARGO`, `WHIZZLER_RUSTC` | Override `cargo` / `rustc` executable paths. |
| `WHIZZLER_POWER` | CPU budget: `auto`, `eco`, or `max`. |
| `WHIZZLER_JOBS` | Override Cargo `-j`. |
| `WHIZZLER_THREADS` | Override `rustc -Zthreads` (`1` disables the parallel frontend). |
| `WHIZZLER_CODEGEN_THREADS` | Maximum backend worker threads per `rustc` invocation. |
| `WHIZZLER_SCHEDULER=0` | Disable cross-build CPU slot sharing. |
| `WHIZZLER_NO_JOBSERVER_THREADS=1` | Limit each `rustc` to one backend thread under a pipe jobserver. |
| `WHIZZLER_DAEMON=0` | Disable the resident `whizzlerd` daemon pool. |
| `WHIZZLER_DAEMON_WORKERS` | Override the number of `whizzlerd` worker slots. |
| `WHIZZLER_GENERIC_CACHE` | `0` to disable cross-crate generic codegen caching, or a custom directory path (default `$WHIZZLER_STORE/v1/generics`). |
| `WHIZZLER_FAST_EDIT=0` / `WHIZZLER_FAST_EDIT_TRACE=1` | Disable zero-Cargo fast-edit bypass (macOS Apple Silicon) or trace its decisions. |
| `WHIZZLER_PRUNE=0` | Disable `PruningFileLoader` untouched-body pruning during fast edits. |
| `WHIZZLER_DELTA=0` / `WHIZZLER_DELTA_TRACE=1` | Disable delta compilation in `whizzlerd` or trace delta decisions. |
| `WHIZZLER_PATCH_LINK=0` / `WHIZZLER_PATCH_LINK_LOG=1` | Disable in-place Mach-O binary patching or log patcher outcomes. |
| `WHIZZLER_REPLAY=0` / `WHIZZLER_REPLAY_SYNC=1` / `WHIZZLER_REPLAY_TRACE=1` | Disable replay, force synchronous recording, or trace replay timing/skips. |
| `WHIZZLER_BUILD_SCRIPT_CACHE=0` | Disable automatic `build.rs` `OUT_DIR` caching. |
| `WHIZZLER_NATIVE_CACHE` | `0`: disable C/C++ object caching. `1`: force built-in cache even if `ccache` is installed. |
| `WHIZZLER_HOST_MACROS=1` | Compile proc-macros and host libraries with whizzler. |
| `WHIZZLER_BUILD_STD=1` | Compile `std` with whizzler (`-Zbuild-std`, requires `rust-src`). |
| `WHIZZLER_LTO` | `0` off, `1` on, `auto` (default for release executables). |
| `WHIZZLER_RELOCATE_WORKSPACE=0` | Disable `/whizzler-workspace` path remapping across worktrees. |
| `WHIZZLER_NO_PROBE_CACHE=1` | Bypass `$WHIZZLER_HOME/cache` for `rustc -vV` / `--print=cfg` probes. |
| `WHIZZLER_VERBOSE=1` | Log store hit/miss status and skip reasons per `rustc` invocation. |
| `WHIZZLER_KEY_TRACE=<dir>` | Write store key inputs for debugging cache misses. |

Backend compiler and optimizer debug knobs are documented in [docs/architecture.md](architecture.md#environment-variables).
