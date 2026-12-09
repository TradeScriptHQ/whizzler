# whizzler 

**Faster Rust builds without LLVM.** `whizzler` is a drop-in replacement for `cargo` that compiles Rust with an LLVM-free codegen backend (`rustc_codegen_whizzler`), keeps a resident compiler daemon pool (`whizzlerd`), shares every compiled crate in a content-addressed machine-wide store, and replays clean-tree builds across checkouts in milliseconds.

Your `Cargo.toml`, `Cargo.lock`, and workspace layout stay untouched.

```sh
whizzler build
whizzler build --release
whizzler test
whizzler check
whizzler timings -- -p my-app
```

---

## Measured Performance

Measured on **9 December 2026** on an **Apple M4 Pro (14 cores, 24 GB RAM, macOS 26.6)** against Whizzle's own monorepo. Every cold build started from a fresh clone, an empty `target/` directory, and an empty `whizzler` store with no external compiler cache. Cargo used the repo's pinned toolchain (`1.99.0`); `whizzler` used its pinned nightly (`nightly-2026-11-13`).

### Whizzle Desktop (`build -p whizzle-desktop`, debug — 759 crates, Tauri + CEF, 430 MB binary)

| | Cold build (0 store hits) | 1-line incremental edit | Post-build wait |
|---|---:|---:|---:|
| **cargo (LLVM)** | `245.7 s` | `57.0 s` | `0 s` |
| **whizzler** | **`154.7 s`** (`1.59×` faster) | **`22.2 – 26.9 s`** (`2.1 – 2.6×` faster) | **`0 s`** (async replay) |

**Where the time goes on Whizzle Desktop** (`whizzler timings` + `rustc -Z time-passes`):
- **Backend codegen (`whizzler`):** **`0.175 s`** (`1%` of a 1-line edit; `12.2 s` cold on the 177k-LOC `whizzle_desktop_lib` crate, with a **92.2%** cross-crate generic-cache hit rate across 5,238 CGUs).
- **Remaining edit time:** dominated by `rustc`'s frontend on the 177k-LOC library crate—`.rmeta` serialization (`6.4 s`), monomorphization walk & CGU partitioning (`5.0 s`), macro expansion (`2.5 s`), and `.rlib` archiving (`1.7 s`).
- **Linking:** `whizzler`'s M4 in-place Mach-O ARM64 patcher skips `ld64` in **`545 ms`** (vs `5.6 – 6.5 s` `ld64`) when object code is unchanged, and parses `437/438` `.rlib` archives (`1` native-bundling archive tracked as stat-only opaque). On observable edits inside the `430 MB` binary, `__DATA,__const` dyld rebasing succeeds and fails closed cleanly to `ld64` only when a `BRANCH26` jump exceeds ARM64's `±128 MiB` range (`-161.8 MB`—pending 12-byte PC-relative branch islands).

### Whizzle Sheets (`build --release -p whizzle-sheets` — 99-crate library)

| | Cold build | 1-line edit | Second checkout (warm store) |
|---|---:|---:|---:|
| **cargo (LLVM)** | `40.0 s` | `2.78 s` | `40.0 s` |
| **whizzler** | `41.4 s` | **`2.10 s`** (`1.32×` faster) | **`9.9 s`** (`4.0×` faster) |

### Second Checkout & Worktree Replay (`uv`, `--release --bin uv`, 16 vCPU Linux x86_64)

When this machine has already built a clean git commit with the same flags, toolchain, and environment, `whizzler build` restores the byte-for-byte identical artifacts directly from the store instead of invoking `rustc`:

| | Cargo | `whizzler` (1st build in new worktree) | `whizzler` (repeat after `rm -rf target`) |
|---|---:|---:|---:|
| **`uv` (`--release --bin uv`)** | `452.8 s` | **`0.36 s`** | **`17 ms`** |

Replay applies only to `whizzler build` on a clean git tree for relocatable artifacts (debug builds embed checkout paths and fall back to per-crate store hits instead). Replay recording runs in a detached background worker (`whizzler __record-replay`) using APFS `clonefile` snapshots and fail-closed cleanliness checks so builds return with zero post-build wait. Set `WHIZZLER_REPLAY=0` to disable replay or `WHIZZLER_REPLAY_SYNC=1` to record synchronously.

---

## How It Works

`whizzler` stacks six fail-closed layers on top of standard `cargo`:

1. **LLVM-free codegen backend (`rustc_codegen_whizzler`)** — Translates `rustc` MIR directly to Whizzle IR (`whizzler-ir`), runs fast SSA optimizations (`whizzler-opt`), and lowers to native AArch64 (`whizzler-aarch64`) or x86_64 (`whizzler-x86_64`) object files (`whizzler-object`).
2. **Resident compiler daemon pool (`whizzlerd`)** — Keeps warm compiler workers in RAM with an in-memory `.rmeta` cache, per-function `body_cache`, and cross-crate `generic_cache` (M2/M3) so repeated monomorphizations across crates are compiled once.
3. **Content-addressed machine-wide store** — Caches compiled crates, C/C++ native objects, and build-script outputs across all workspaces and git worktrees on the machine, with hardlinked/copy-on-write materialization and fail-closed verification.
4. **Detached async whole-build replay** — Snapshots clean-tree build artifacts asynchronously after Cargo finishes so new worktrees, CI agents, and post-`rm -rf target` rebuilds complete in milliseconds.
5. **In-place Mach-O ARM64 binary patcher (M4)** — Intercepts dev executable links on Apple Silicon, diffs direct `.o` files and `target/` `.rlib` archive members against an immutable base snapshot, patches functions and `__DATA,__const` pointer tables (with `LC_DYLD_INFO_ONLY` and `LC_DYLD_CHAINED_FIXUPS` rebases) in-place, and refreshes the ad-hoc code signature—falling back transparently to `ld64` on any unsupported case.
6. **Live hot-patching (`whizzler-hotpatch`)** — Experimental `MAP_JIT` direct machine-code hot-patching prototype for sub-50 ms live reloads on macOS ARM64.

---

## Build & Install from Source

`rust-toolchain.toml` pins the nightly toolchain `whizzler` requires; `rustup` installs it automatically on first build.

```sh
git clone https://github.com/TradeScriptHQ/whizzler.git
cd whizzler
cargo build --release -p rustc_codegen_whizzler -p whizzler-tool
target/release/whizzler setup --backend target/release/librustc_codegen_whizzler.dylib
whizzler doctor
```

Add `~/.whizzler/bin` to your `PATH`:

```sh
export PATH="$HOME/.whizzler/bin:$PATH"
```

---

## Common Commands

```sh
# Standard cargo workflows (any other cargo subcommand is passed through unchanged)
whizzler build [--release] [--llvm] [--no-store] [--power auto|eco|max]
whizzler check | test | run | clippy | doc | install

# Profile per-crate store hits, frontend/codegen/link phases, and critical path
whizzler timings [--release] [--html report.html] [--json] [--top 30] -- -p my-crate

# Inspect and manage the shared build store
whizzler store status
whizzler store gc [--older-than DAYS] [--max-size 10G] [--all]
whizzler store verify [--dry-run]
whizzler store path
whizzler du [target]

# Maintenance
whizzler doctor
whizzler self-update [--check] [--nightly]
whizzler --whizzler-version
```

### Key Environment Variables

| Variable | Effect |
|---|---|
| `WHIZZLER_STORE` | Override shared store location (default `~/.whizzler/store`) |
| `WHIZZLER_POWER` | CPU budget: `auto` (leaves 4 cores free, `eco` on battery), `eco`, or `max` |
| `WHIZZLER_JOBS` / `WHIZZLER_CODEGEN_THREADS` | Override Cargo `-j` or per-`rustc` codegen thread count |
| `WHIZZLER_REPLAY=0` / `WHIZZLER_REPLAY_SYNC=1` | Disable whole-build replay or force synchronous replay recording |
| `WHIZZLER_PATCH_LINK=0` / `WHIZZLER_PATCH_LINK_LOG=1` | Disable M4 in-place Mach-O patching or log patcher decisions |
| `WHIZZLER_BUILD_SCRIPT_CACHE=0` | Disable automatic `build.rs` `OUT_DIR` caching |
| `WHIZZLER_NATIVE_CACHE=0` | Disable built-in C/C++ object cache |
| `WHIZZLER_HOST_MACROS=1` | Compile proc-macros and host libraries with `whizzler` (falls back to LLVM if unloadable) |
| `WHIZZLER_BUILD_STD=1` | Compile `std` with `whizzler` once per toolchain and flag set |

---

## Workspace Layout

| Crate | Role |
|---|---|
| `crates/whizzler-tool` | `whizzler` CLI, `whizzlerd` daemon pool, shared store, replay, timings, M4 `patch_link` wrapper |
| `crates/rustc_codegen_whizzler` | `rustc` codegen backend plugin (MIR lowering, generic/body caches, driver) |
| `crates/whizzler` | Top-level compiler pipeline facade |
| `crates/whizzler-ir` | SSA intermediate representation |
| `crates/whizzler-opt` | Fast SSA optimization passes (SROA, CSE, GVN, inlining, etc.) |
| `crates/whizzler-codegen` | Target-independent instruction selection & register allocation infrastructure |
| `crates/whizzler-aarch64` | ARM64 (Apple Silicon & Linux AArch64) backend |
| `crates/whizzler-x86_64` | x86_64 backend |
| `crates/whizzler-object` | Mach-O / ELF / COFF emitter and M4 in-place Mach-O ARM64 binary patcher |
| `crates/whizzler-hotpatch` | Experimental `MAP_JIT` live function hot-patching runtime |

---

## Current Limitations

- **Static native libraries:** Crates that bundle static C/C++ archives may fall back to LLVM depending on platform/target (`uv` with `aws-lc` builds and runs on Linux x86_64).
- **M4 patch-link on `>128 MiB` binaries:** In-place patching handles functions, `.rlib` member diffs, and `__DATA,__const` dyld rebases, and fails closed to `ld64` when a `BRANCH26` jump spans more than `±128 MiB` (branch islands for `±4 GiB` range are next).
- **Build-script wrapper edge case:** Certain `whizzler test` targets (e.g., `whizzle-sheets`) can fail when a custom build script rejects the internal build-script wrapper argument; set `WHIZZLER_BUILD_SCRIPT_CACHE=0` as a workaround.

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Core soundness laws, caching invariants, and daemon/patcher design
- [docs/architecture.md](docs/architecture.md) — Compiler pipeline and backend internals
- [docs/cli.md](docs/cli.md) — Full CLI reference, store management, and replay details
- [docs/security.md](docs/security.md) & [SECURITY.md](SECURITY.md) — Trust model, store verification, and plugin checks
- [docs/f16.md](docs/f16.md) — `f16` / `f128` lowering notes

---

## License 

MIT; 
