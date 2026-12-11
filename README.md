<div align="center">

<img src="docs/assets/whizzler-icon.svg" alt="whizzler" width="112" height="112" />

<h1>whizzler</h1>

<p><em>by <a href="https://whizzle.io">Whizzle</a></em></p>

<p><strong>Compile Rust without LLVM. Sub-100&nbsp;ms dev edits. Millisecond worktree replays.</strong></p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/rust-stable%20%7C%20nightly-orange.svg?style=flat-square" alt="Rust Stable &amp; Nightly" />
  <img src="https://img.shields.io/badge/platforms-macOS%20ARM64%20%7C%20Linux%20x86__64%20%7C%20Linux%20ARM64-2ea44f.svg?style=flat-square" alt="Platforms" />
  <img src="https://img.shields.io/badge/version-0.1.3-111111.svg?style=flat-square" alt="Version" />
</p>

<p>
  <a href="#benchmarks">Benchmarks</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#cli--configuration">CLI &amp; Config</a> •
  <a href="#repository-layout">Architecture</a>
</p>

</div>

---

**`whizzler`** is a drop-in replacement for `cargo` powered by a custom, LLVM-free Rust codegen backend (`rustc_codegen_whizzler`), a resident compiler daemon pool (`whizzlerd`), a machine-wide copy-on-write build store, whole-build replay, and an in-place Mach-O ARM64 binary patcher.

Keep your existing `Cargo.toml`, `Cargo.lock`, and workspace untouched—just swap `cargo` for `whizzler`.

```sh
whizzler build              # fast dev build (sub-100 ms incremental edits on Apple Silicon)
whizzler build --release    # LLVM-free release build with whole-program LTO
whizzler test               # run tests through whizzler
whizzler timings --release  # inspect per-crate store hits, phases, and critical path
```

---

## Benchmarks

### 102 Popular Rust Repositories — Cold `--release` Builds
> **16 vCPU Linux x86_64** · empty `target/` and empty store · same `rustc` toolchain for both · **82 of 90** built faster with `whizzler` (**2.34×** faster overall, **30% less** peak RAM).

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="whizzler vs cargo cold release build benchmarks: 3,804s vs 8,906s (2.34x faster), 2,927 MB vs 4,195 MB peak RAM" width="760" />
</p>

| Repository | `cargo --release` | `whizzler --release` | Speedup |
|---|---:|---:|---:|
| **`biome`** | `835 s` | **`149 s`** | **5.6×** |
| **`ruff`** | `375 s` | **`74 s`** | **5.1×** |
| **`just`** | `62 s` | **`12 s`** | **5.2×** |
| **`uv`** | `453 s` | **`97 s`** | **4.7×** |
| **`zellij`** | `517 s` | **`116 s`** | **4.5×** |

### `ripgrep 16.0.0` — Apple M4 Pro (14-core, macOS)
> Same `rustc` toolchain for both, external compiler caches disabled, fresh isolated `WHIZZLER_HOME` per round.

| Scenario | `cargo` | `whizzler` | Result |
|---|---:|---:|---:|
| **Cold release build** | `8.93 s` | **`5.49 s`** | **1.63× faster** |
| **1-line edit in `rg` (release)** | `3.30 s` | **`1.24 s`** | **2.66× faster** |
| **1-line edit in `globset` (release)** | `4.59 s` | **`1.68 s`** | **2.73× faster** |
| **1-line edit in `globset` (debug, fast-patch)** | `0.82 s` | **`0.09 s`** | **~9× faster** |
| **`rm -rf target`, rebuild (debug or release)** | `4.60 – 9.25 s` | **`0.01 s`** | **whole-tree replay** |
| **Release binary size (`rg`)** | `6.7 MB` | **`4.4 MB`** | **34% smaller** |
| **Debug binary size (`rg`)** | `16.1 MB` | **`12.0 MB`** | **25% smaller** |

### Large Workspace — Whizzle Desktop (759 crates, Tauri + CEF, 430 MB binary)

| Scenario | `cargo` (LLVM) | `whizzler` | Speedup |
|---|---:|---:|---:|
| **Cold debug build (0 store hits)** | `245.7 s` | **`154.7 s`** | **1.59×** |
| **1-line incremental edit** | `57.0 s` | **`22.2 – 26.9 s`** | **2.1 – 2.6×** |
| **New worktree / `rm -rf target` (`uv` `--release`)** | `452.8 s` | **`0.02 – 0.36 s`** | **>1,000×** |

### Generated Code Speed — `ripgrep 16.0.0` (565 MB file, Apple M4 Pro)
> Release binary runtime (`rg` compiled by `cargo --release` vs `whizzler --release`, median of 10 runs, bit-identical output on every workload).

| Search Workload | `cargo` (LLVM) | `whizzler` | Speedup |
|---|---:|---:|---:|
| **Alternation (`unsafe\|unwrap\|expect\|panic!`)** | `220.7 ms` | **`168.2 ms`** | **23.8% faster** |
| **No match (pure scan)** | `102.7 ms` | **`78.8 ms`** | **23.3% faster** |
| **Literal (`PhantomData`)** | `90.4 ms` | **`80.7 ms`** | **10.7% faster** |
| **Class regex (`[A-Z][a-z]+Error\b`)** | `158.9 ms` | **`149.8 ms`** | **5.7% faster** |
| **Multi-file regex (`-n` over Rust std tree)** | `65.0 ms` | **`64.0 ms`** | **1.5% faster** |

Need LLVM's backend for a specific target or workload? Pass `--llvm` and keep `whizzler`'s shared store and replay cache.

---

## How It Works

Every `whizzler build` picks the fastest safe tier and **fails closed** to standard `rustc`, LLVM, or `ld64`/`ld` on any unsupported case:

```mermaid
flowchart TD
  CMD["whizzler build"]
  FAST["⚡ Tier 1: Fast-Edit Bypass (Apple Silicon dev)<br/>mtime check → pruned whizzlerd delta → in-place Mach-O mmap patch"]
  REPLAY["♻️ Tier 2: Whole-Build Replay<br/>clean git tree → CoW clone target/ in ~10 ms"]
  CARGO["📦 Tier 3: Cargo + Shared Store<br/>content-addressed units · build scripts · C/C++ objects"]
  DAEMON["🔥 Tier 4: Resident whizzlerd Pool<br/>warm librustc_driver + RAM body_cache + cross-crate generic_cache"]
  PIPE["⚙️ LLVM-Free Backend<br/>MIR → whizzler-ir → whizzler-opt → AArch64 / x86_64 → Object + LTO"]

  CMD -- "single-crate .rs body edit" --> FAST
  CMD -- "clean git tree hit" --> REPLAY
  CMD -- "cache miss" --> CARGO
  CARGO -- "store hit (CoW clone)" --> OUT["target/ artifacts"]
  CARGO -- "compile unit" --> DAEMON
  DAEMON --> PIPE
  PIPE --> OUT
  FAST -- "~90 ms" --> OUT
  REPLAY -- "~10 ms" --> OUT
```

### Key Layers

| Layer | What it eliminates |
|---|---|
| **LLVM-free backend (`compiler/`, `rustc/`)** | Replaces LLVM with a compact SSA IR (`whizzler-ir`), parallel SSA passes (`whizzler-opt`), direct AArch64 & x86_64 machine-code encoding, and whole-program LTO for release binaries. |
| **Resident daemon pool (`whizzlerd`)** | Eliminates repeated `rustc` process spawn and `dyld` loading, keeping `librustc_driver`, per-function `body_cache`, and cross-crate `generic_cache` warm in RAM. |
| **Zero-Cargo delta + Mach-O patcher (Apple Silicon)** | For `.rs` body edits in workspace libraries (including `impl` methods) or binaries, prunes untouched files, lowers only changed functions to a delta `.o`, and patches `__TEXT`/`__DATA,__const` + ad-hoc codesign in place without running Cargo or `ld64`. |
| **Machine-wide CoW store & async replay** | Shares compiled Rust crates, `build.rs` outputs, and C/C++ objects across every checkout and git worktree via APFS `clonefile` / Linux reflinks. Detached background recording restores clean trees in milliseconds with zero post-build wait. |
| **Fail-closed safety** | Any unsupported target, inline-asm/ABI change, proc-macro quirk, or patcher refusal falls back transparently to `rustc`/LLVM/`ld64`—never silently producing a broken binary. |

---

## Quick Start

### 1. Prerequisites

`whizzler` compiles regular **stable** and **nightly** Rust projects. Building the `rustc_codegen_whizzler` plugin itself from source requires the pinned Rust nightly toolchain (`nightly-2026-11-13`) with `rustc-dev`, `llvm-tools`, and `rust-src`:

```sh
rustup toolchain install nightly-2026-11-13 --component rustc-dev llvm-tools rust-src
```

### 2. Build & Install

```sh
git clone https://github.com/TradeScriptHQ/whizzler.git
cd whizzler
cargo +nightly-2026-11-13 build --release -p rustc_codegen_whizzler -p whizzler-cli
target/release/whizzler setup --backend target/release/librustc_codegen_whizzler.dylib
```

### 3. Add to `PATH` & Verify

```sh
export PATH="$HOME/.whizzler/bin:$PATH"
whizzler doctor
```

Now run `whizzler build`, `whizzler test`, or `whizzler timings` in any Rust repository.

---

## CLI & Configuration

Any standard Cargo command works (`build`, `run`, `test`, `check`, `clippy`, `doc`, `install`), and unrecognized subcommands pass straight through to `cargo`.

<details>
<summary><strong>All CLI Commands &amp; Flags</strong></summary>

```sh
# Cargo builds with whizzler flags
whizzler build [--release] [--llvm] [--unwind] [--no-store] [--host-macros] [--power auto|eco|max]

# Profiling & diagnostics
whizzler timings [--release] [--html report.html] [--json] [--top N] [-- <cargo args>]
whizzler doctor
whizzler du [target]
whizzler --whizzler-version

# Shared build store & daemon management
whizzler store status | path | verify [--dry-run]
whizzler store gc [--older-than DAYS] [--max-size 10G] [--all]
whizzler store config [set [--project [DIR]] PATH | unset [--project [DIR]]]
whizzler store serve [--addr HOST:PORT]
whizzler daemon stop

# Self-update
whizzler self-update [--version vX.Y.Z] [--check] [--force]
```

</details>

<details>
<summary><strong>Environment Variables</strong></summary>

| Variable | Effect |
|---|---|
| `WHIZZLER_HOME` | Override installation & state directory (default `~/.whizzler`) |
| `WHIZZLER_STORE` | Override shared build store path (default `$WHIZZLER_HOME/store`) |
| `WHIZZLER_POWER` | CPU budget: `auto` (leaves cores free; `eco` on battery), `eco`, or `max` |
| `WHIZZLER_JOBS` / `WHIZZLER_THREADS` | Override Cargo `-j` or per-`rustc` `-Zthreads` |
| `WHIZZLER_DAEMON=0` | Disable the resident `whizzlerd` worker pool |
| `WHIZZLER_FAST_EDIT=0` | Disable zero-Cargo Apple Silicon delta fast-edit bypass |
| `WHIZZLER_PATCH_LINK=0` | Disable in-place Mach-O ARM64 binary patching |
| `WHIZZLER_REPLAY=0` / `WHIZZLER_REPLAY_SYNC=1` | Disable whole-build replay or record synchronously |
| `WHIZZLER_DEV_LAZY=1` | Defer unused debug `.rlib` machine codegen until link time |
| `WHIZZLER_HOST_MACROS=1` | Compile proc-macros and host libraries with `whizzler` |
| `WHIZZLER_BUILD_STD=1` | Compile `std` with `whizzler` once per toolchain and flag set |

</details>

---

## Repository Layout

```text
whizzler/
├── cli/                    # whizzler-cli (bin: whizzler)
│                           #   Cargo front-end, RUSTC_WRAPPER, store, replay, fast-edit, patch-link
├── rustc/                  # rustc_codegen_whizzler (dylib + bin: whizzlerd)
│                           #   MIR lowering, daemon pool, body pruning, delta compile, LTO
├── compiler/
│   ├── pipeline/           # whizzler-compiler — top-level pipeline facade & cross-crate generic cache
│   ├── ir/                 # whizzler-ir — SSA IR, verifier, wire format, per-function body cache
│   ├── opt/                # whizzler-opt — inlining, SROA, CSE, DSE, LICM, stack coloring, vectorization
│   ├── codegen/            # whizzler-codegen — TargetIsa, i128 legalization, regalloc, stack protector
│   ├── object/             # whizzler-object — Mach-O/ELF/COFF emission, DWARF, ICF, codesign, ARM64 patcher
│   ├── aarch64/            # whizzler-aarch64 — Apple Silicon & Linux AArch64 backend
│   └── x86_64/             # whizzler-x86_64 — x86_64 System V backend
└── docs/
    ├── compiler-internals.md    # Pipeline, SSA IR, stack-slot lifetimes, LTO, daemon & delta patching
    ├── usage-and-store.md       # CLI commands, power budgets, CoW store, replay & timings
    ├── security-and-integrity.md # Trust model, store key closure, verification & stack protector
    └── extended-floats.md       # f16 / f128 representation and lowering notes
```

---

## License

MIT — see [LICENSE](LICENSE). Built by **[Whizzle](https://whizzle.io)** (`whizzle.io`).
