# whizzler

An LLVM-free Rust compiler backend, resident build daemon, and machine-wide build cache that works as a drop-in `cargo` front-end.

No `Cargo.toml`, `Cargo.lock`, or workspace changes required.

```sh
whizzler build
whizzler build --release
whizzler test
whizzler check
whizzler timings --release -- -p my-crate
```

---

## What It Does

`whizzler` accelerates both cold builds and edit-compile-run loops by replacing LLVM code generation and eliminating redundant compiler work across crates, checkouts, and worktrees:

```mermaid
flowchart LR
  CLI["whizzler CLI (cli/)"]
  FAST["Fast-Edit Bypass<br/>pruned delta + Mach-O patch"]
  REPLAY["Whole-Build Replay<br/>clean-tree CoW restore"]
  CARGO["Cargo + RUSTC_WRAPPER"]
  DAEMON["whizzlerd Pool (rustc/)<br/>warm rustc_driver + RAM cache"]
  COMP["Compiler Pipeline (compiler/)<br/>MIR → IR → Opt → AArch64 / x86_64 → Object"]
  STORE[("Shared Build Store<br/>units · generics · native · build scripts")]

  CLI -- "Apple Silicon dev edit" --> FAST
  CLI -- "clean git tree hit" --> REPLAY
  CLI -- "miss / full build" --> CARGO
  FAST --> DAEMON
  CARGO --> STORE
  CARGO --> DAEMON
  DAEMON --> COMP
  COMP --> STORE
```

- **Custom Rust codegen backend (`compiler/`, `rustc/`):** Lowers `rustc` MIR directly into a compact SSA IR (`whizzler-ir`), runs parallel SSA optimizations (`whizzler-opt`), and emits native AArch64 (`whizzler-aarch64`) or x86_64 (`whizzler-x86_64`) object files (`whizzler-object`) with whole-program LTO for release binaries.
- **Resident compiler daemon (`whizzlerd`):** Keeps warm `librustc_driver` workers in memory with per-function `body_cache` and cross-crate `generic_cache` so repeated monomorphizations compile once.
- **Sub-100 ms dev edits on Apple Silicon (`fast_edit` + `patch_link`):** For single-crate `.rs` body edits (both libraries and binaries, including methods inside `impl` blocks), `whizzler` bypasses Cargo, prunes untouched source files, lowers only the changed functions into a delta `.o`, and patches the Mach-O binary and its ad-hoc code signature in place.
- **Machine-wide content-addressed store & replay:** Caches compiled Rust crates, C/C++ objects, and `build.rs` outputs across workspaces using copy-on-write clones (APFS `clonefile` / Linux reflinks). Clean-tree builds (debug and release) replay asynchronously recorded outputs in milliseconds after `rm -rf target` or in fresh git worktrees.
- **Fail-closed everywhere:** Any unsupported target, ABI/signature change, proc-macro quirk, or patcher refusal falls back transparently to standard `rustc`, LLVM, or `ld64`/`ld`.

---

## Building & Installing from Source

Requires the pinned nightly toolchain (`nightly-2026-11-13`) with `rustc-dev`, `llvm-tools`, and `rust-src` components:

```sh
rustup toolchain install nightly-2026-11-13 --component rustc-dev llvm-tools rust-src

git clone https://github.com/TradeScriptHQ/whizzler.git
cd whizzler
cargo +nightly-2026-11-13 build --release -p rustc_codegen_whizzler -p whizzler-cli
target/release/whizzler setup --backend target/release/librustc_codegen_whizzler.dylib
```

Add `~/.whizzler/bin` to your `PATH` and verify the installation:

```sh
export PATH="$HOME/.whizzler/bin:$PATH"
whizzler doctor
```

---

## CLI Reference

Any Cargo subcommand works through `whizzler` (`build`, `run`, `test`, `check`, `clippy`, `doc`, `install`); unrecognized subcommands are forwarded directly to `cargo`.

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

# Updates
whizzler self-update [--version vX.Y.Z | --nightly] [--check] [--force]
```

### Key Environment Variables

| Variable | Purpose |
|---|---|
| `WHIZZLER_HOME` | Override installation/state directory (default `~/.whizzler`) |
| `WHIZZLER_STORE` | Override shared store path (default `$WHIZZLER_HOME/store`) |
| `WHIZZLER_POWER` | CPU budget: `auto` (leaves cores free, `eco` on battery), `eco`, or `max` |
| `WHIZZLER_JOBS` / `WHIZZLER_THREADS` | Override Cargo `-j` or `rustc` `-Zthreads` |
| `WHIZZLER_DAEMON=0` | Disable the resident `whizzlerd` pool |
| `WHIZZLER_FAST_EDIT=0` / `WHIZZLER_PATCH_LINK=0` | Disable zero-Cargo delta bypass or in-place Mach-O patching |
| `WHIZZLER_REPLAY=0` / `WHIZZLER_REPLAY_SYNC=1` | Disable whole-build replay or record synchronously |
| `WHIZZLER_DEV_LAZY=1` | Defer unused debug `.rlib` machine codegen until link time |
| `WHIZZLER_HOST_MACROS=1` | Compile proc-macros and host libraries with `whizzler` |
| `WHIZZLER_BUILD_STD=1` | Compile `std` with `whizzler` once per toolchain and flag set |

---

## Repository Structure

```text
whizzler/
├── cli/                    # whizzler-cli (bin: whizzler) — Cargo front-end, wrapper, store, replay, fast-edit, patch-link
├── rustc/                  # rustc_codegen_whizzler (dylib + bin: whizzlerd) — MIR lowering, delta compile, pruning, LTO
├── compiler/
│   ├── pipeline/           # whizzler-compiler — top-level pipeline facade and cross-crate generic cache
│   ├── ir/                 # whizzler-ir — SSA IR, verifier, wire format, per-function body cache
│   ├── opt/                # whizzler-opt — inlining, SROA, CSE, DSE, LICM, stack coloring, vectorization
│   ├── codegen/            # whizzler-codegen — TargetIsa, i128 legalization, regalloc, stack protector, line info
│   ├── object/             # whizzler-object — Mach-O/ELF/COFF emission, DWARF, ICF, codesign, ARM64 binary patcher
│   ├── aarch64/            # whizzler-aarch64 — Apple Silicon & Linux AArch64 backend
│   └── x86_64/             # whizzler-x86_64 — x86_64 System V backend
└── docs/
    ├── architecture.md     # Backend pipeline, stack-slot lifetimes, LTO & debug flags
    ├── cli.md              # Detailed CLI, store, and replay reference
    ├── security.md         # Trust model, store key closure, verification
    └── f16.md              # f16 / f128 lowering details
```

---

## License

MIT — see [LICENSE](LICENSE).
