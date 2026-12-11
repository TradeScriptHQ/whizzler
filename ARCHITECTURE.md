# Architecture

`whizzler` is a drop-in replacement for `cargo` that combines an LLVM-free Rust codegen backend (`rustc_codegen_whizzler`), a resident compiler daemon pool (`whizzlerd`), a content-addressed machine-wide build store, whole-build replay, and an in-place Mach-O ARM64 binary patcher. Workspaces keep their existing `Cargo.toml`, `Cargo.lock`, and crate layout unchanged.

---

## System Overview

```mermaid
flowchart TD
  CLI["whizzler CLI (whizzler-tool)<br/>Cargo front-end, flags, power &amp; scheduler"]
  FAST["Fast-Edit Bypass (fast_edit.rs)<br/>mtime check, zero-Cargo single-crate edits"]
  REPLAY["Whole-Build Replay (replay.rs)<br/>clean-tree lookup &amp; async __record-replay"]
  CARGO["Cargo + RUSTC_WRAPPER (wrapper.rs)<br/>per-unit key lookup, LLVM fallback, timings"]
  STORE[("Shared Store (store.rs)<br/>v1/blobs · v1/packed · v1/units · v1/generics<br/>build-script &amp; native C/C++ caches")]
  UPSTREAM[("Upstream Store (remote.rs)<br/>local dir or HTTP/HTTPS mirror<br/>SHA-256 verified on ingest")]
  DAEMON["whizzlerd Daemon Pool (daemon.rs)<br/>warm librustc_driver, RAM body_cache,<br/>PruningFileLoader &amp; delta compile"]
  BACKEND["rustc_codegen_whizzler<br/>MIR → whizzler-ir → whizzler-opt →<br/>generic_cache → whizzler-codegen →<br/>aarch64 / x86_64 → whizzler-object"]
  PATCH["In-Place Mach-O Patcher (patch_link.rs)<br/>__WHIZZLER_P / __WHIZZLER_D, .symidx,<br/>mmap patch + ad-hoc codesign (or ld64)"]
  OUT["Target Artifacts (target/)<br/>CoW-cloned, patched, or linked"]

  CLI -- "macOS ARM64 dev edit" --> FAST
  CLI -- "clean git tree" --> REPLAY
  CLI -- "miss / full build" --> CARGO
  FAST -- "pruned delta compile" --> DAEMON
  FAST -- "delta .o" --> PATCH
  REPLAY -- "hit: CoW restore" --> OUT
  CARGO -- "unit lookup" --> STORE
  STORE -- "hit: CoW clone" --> OUT
  STORE -- "miss (optional)" --> UPSTREAM
  UPSTREAM -- "verified blobs" --> STORE
  CARGO -- "compile unit" --> DAEMON
  DAEMON -- "in-process rustc" --> BACKEND
  CARGO -- "fallback spawn" --> BACKEND
  BACKEND -- "store outputs" --> STORE
  BACKEND -- "dev link" --> PATCH
  PATCH -- "patched binary" --> OUT
```

Every acceleration layer is **fail-closed**: any unsupported target, ABI change, signature mismatch, corrupt cache entry, or patcher refusal falls back cleanly to standard `rustc`, LLVM, or the system linker (`ld64`/`ld`).

---

## Workspace Crate Map

| Crate | Path | Responsibility |
|---|---|---|
| `whizzler-tool` | `crates/whizzler-tool` | `whizzler` CLI, Cargo front-end (`front.rs`), `RUSTC_WRAPPER` (`wrapper.rs`), shared store (`store.rs`), HTTP upstream/mirror (`remote.rs`), replay (`replay.rs`), daemon pool client (`daemon.rs`), fast-edit driver (`fast_edit.rs`), patch-link wrapper (`patch_link.rs`), build-script & native C/C++ caches (`build_script_cache.rs`, `native_cache.rs`), CPU scheduler (`scheduler.rs`, `power.rs`), `timings`, `watch`, `doctor`, `self-update`. |
| `rustc_codegen_whizzler` | `crates/rustc_codegen_whizzler` | `rustc` `-Zcodegen-backend` plugin and `whizzlerd` daemon binary (`src/bin/whizzlerd.rs`). Lowers MIR to `whizzler-ir` (`base.rs`, `place.rs`, `abi.rs`, `constant.rs`, `intrinsics.rs`, `simd.rs`, `asm.rs`, `asm_x86.rs`, `shims.rs`), runs whole-program LTO (`lto.rs`), delta compilation (`delta.rs`), and source body pruning (`prune.rs`). |
| `whizzler` | `crates/whizzler` | Top-level compiler pipeline facade (`compile_module`, `lookup_isa`) and cross-crate generic codegen cache (`generic_cache.rs`). |
| `whizzler-ir` | `crates/whizzler-ir` | Compact SSA intermediate representation with block parameters, flat `Vec` storage, `u32` entity handles, unified `InstData` effect queries, verifier (`verify.rs`), text printer (`print.rs`), wire format (`wire.rs`), and per-function snapshot cache (`body_cache.rs`). |
| `whizzler-opt` | `crates/whizzler-opt` | Target-independent SSA optimizer: bottom-up call-graph inlining, SROA, CSE, DSE, LICM, alias analysis, function attribute inference (`fnattr.rs`), devirtualization (`devirt.rs`), stack-slot coloring (`stackcolor.rs`), loop/SLP vectorization, and CFG simplification. |
| `whizzler-codegen` | `crates/whizzler-codegen` | Target-independent machine codegen infrastructure: `TargetIsa` trait (`isa.rs`), target triples (`triple.rs`), `i128` legalization (`legalize.rs`), register allocation (`regalloc.rs`), parallel moves (`moves.rs`), stack protector (`stack_protect.rs`), TLS lowering (`tls.rs`), and line info (`lines.rs`). |
| `whizzler-aarch64` | `crates/whizzler-aarch64` | ARM64 backend (Apple Silicon & Linux AArch64): instruction selection, Apple/AAPCS64 ABIs, scheduling, edge optimizations, and direct binary encoding. |
| `whizzler-x86_64` | `crates/whizzler-x86_64` | x86_64 backend (System V ABI): instruction selection, SIMD/inline-asm lowering, tail/edge optimizations, and direct binary encoding. |
| `whizzler-object` | `crates/whizzler-object` | Object file emission (Mach-O, ELF, COFF), DWARF line tables (`dwarf.rs`), identical-code folding (`fold.rs`), ad-hoc Mach-O codesigning (`codesign.rs`), and the in-place Mach-O ARM64 binary patcher (`patch.rs`). |
| `whizzler-hotpatch` | `crates/whizzler-hotpatch` | Runtime jump-table and Unix-socket hot-patch loader for `whizzler watch`, supporting direct `MAP_JIT` `.patch.jit` loading on macOS ARM64 and `dlopen` fallback. |

---

## Compilation Pipeline

### 1. Frontend & MIR Lowering (`rustc_codegen_whizzler`)

`rustc` handles parsing, macro expansion, type checking, borrow checking, MIR optimizations, monomorphization, and CGU partitioning. `rustc_codegen_whizzler` plugs in via `-Zcodegen-backend`:

- Lowers each CGU's monomorphized MIR items into a `whizzler_ir::Module`.
- Emits stack-slot lifetime markers (`lifetime_start` / `lifetime_end`) from MIR `StorageLive` / `StorageDead` when optimizing.
- Supports inline assembly (`asm.rs`, `asm_x86.rs`, `asm_x86_inline.rs`), portable SIMD and target intrinsics (`simd.rs`, `intrinsics.rs`), unwinding (`invoke` terminators and cleanup pads), and `#[used]` / `#[link_section]` attributes.
- Unsupported constructs fail loudly so `wrapper.rs` records the crate and retries with LLVM.

### 2. SSA IR & Per-Function Caching (`whizzler-ir`)

`whizzler-ir` is a Rust-only SSA IR using block parameters instead of phi nodes:

- Instructions are stored in flat `Vec` arenas indexed by `u32` handles (`entity.rs`).
- `InstData` (`inst.rs`) is the single source of truth for memory, synchronization, volatile, and trapping effects (`may_clobber_memory`, `stops_load_motion`, `is_volatile`).
- `Function::with_meta_from` preserves function-level metadata and source locations (`locs`) across IR rewrites.
- `wire.rs` serializes IR modules (with LZ4-compressed bodies) for whole-program LTO sidecars (`.whizzler-lto`).
- `body_cache.rs` snapshots per-function post-inline and pre-codegen work (in RAM when running inside `whizzlerd`, or on disk with background prefetching).

### 3. Optimization (`whizzler-opt`)

`whizzler_opt::optimize_module` runs bottom-up inlining over the call graph followed by a parallel per-function pass pipeline:

- **Scalar & CFG passes:** constant folding (`fold`), instcombine, CSE, equality propagation (`eqprop`), CFG simplification, jump threading (`thread`), if-conversion (`ifconv`), dead code elimination (`dce`).
- **Memory & aggregate passes:** SROA, stack slot forwarding (`slotfwd`), heap-to-stack (`heap2stack`), heap forwarding (`heapfwd`), DSE, `memcpy` optimization (`memcpyopt`), alias analysis (`alias`), and whole-CFG dataflow stack-slot coloring (`stackcolor`).
- **Interprocedural & loop passes:** function attribute inference (`fnattr`), IPCP, devirtualization (`devirt`), LICM, loop peeling/rotation/unrolling, dead-loop elimination (`deadloop`), and loop/SLP vectorization (`vectorize`, `slp`).

### 4. Cross-Crate Generic Cache (`crates/whizzler/src/generic_cache.rs`)

Because Rust crates repeatedly monomorphize identical generic functions (`Vec::push`, `HashMap::insert`, `serde_json`, `core::fmt`), `generic_cache.rs` caches compiled machine functions across crates and workspaces:

- Canonicalizes crate-local `FuncId`, `DataId`, and debug file indices into dense per-function slots in deterministic instruction order.
- Hashes the canonical IR, target ISA flags, and all referenced declaration metadata into a 32-byte digest.
- Stores `CompiledFunction` artifacts in both an in-RAM map and a `blake3`-verified content-addressed directory (`$WHIZZLER_GENERIC_CACHE` or `$WHIZZLER_STORE/v1/generics`), rebinding symbol IDs on hit.

### 5. Code Generation & Object Emission (`whizzler-codegen`, `whizzler-aarch64`, `whizzler-x86_64`, `whizzler-object`)

- `whizzler-codegen` runs `i128` legalization (`legalize.rs`, preserving debug line info), stack-protector insertion, and register allocation (`regalloc.rs`) per function across worker threads.
- `whizzler-aarch64` and `whizzler-x86_64` implement `TargetIsa`, performing instruction selection, ABI lowering, frame layout, and direct machine-code encoding without invoking an external assembler.
- `whizzler-object` emits Mach-O (with `MH_SUBSECTIONS_VIA_SYMBOLS`, `N_NO_DEAD_STRIP` / `S_ATTR_NO_DEAD_STRIP`), ELF (with `SHF_GNU_RETAIN`), and COFF objects, along with DWARF line tables and identical-code folding (`fold.rs`).

### 6. Whole-Program LTO (`crates/rustc_codegen_whizzler/src/lto.rs`)

For release executables (and optionally `dylib` targets via `WHIZZLER_DYLIB_LTO=1`), libraries write their serialized IR alongside each `.rlib` as `lib<name>.whizzler-lto`. At the final link step, the executable merges all available library IR modules, internalizes Rust-only symbols, runs crate-wide optimization and parallel codegen once, and caches the resulting object under the store's LTO namespace.

---

## Build Acceleration & Caching Layers

### Cargo Front-End & `RUSTC_WRAPPER` (`front.rs`, `wrapper.rs`)

`whizzler` parses its own flags (`--llvm`, `--no-store`, `--unwind`, `--host-macros`, `--power`) and invokes the real `cargo` with `RUSTC_WRAPPER` pointing back to `whizzler`:

- **Toolchain selection:** Resolves the matching `rustc` toolchain and plugin from `~/.whizzler/backend/` (supporting both pinned stable via scoped `RUSTC_BOOTSTRAP=1` on wrapped codegen units and pinned nightly).
- **Per-crate routing:** Build scripts and proc-macros default to LLVM (unless `--host-macros` / `WHIZZLER_HOST_MACROS=1` is set). Any crate that fails under the whizzler backend is recorded and retried transparently with LLVM.
- **Shared CPU scheduling (`power.rs`, `scheduler.rs`):** Coordinates `-j` and `-Zthreads` across concurrent builds on the same machine via lock slots in `$WHIZZLER_HOME/scheduler/slots`, adapting to AC/battery power and CI environments.

### Content-Addressed Shared Store (`store.rs`, `remote.rs`)

The machine-wide store defaults to `~/.whizzler/store` (overridable via `WHIZZLER_STORE` or `$WHIZZLER_HOME/config.toml`):

```text
<store>/v1/blobs/ab/<sha256>       uncompressed output blobs
<store>/v1/packed/ab/<sha256>      LZ4-compressed blobs (copy-only filesystems)
<store>/v1/units/ab/<K1>/<K2>      per-unit manifests keyed by full input SHA-256
<store>/v1/generics/ab/<blake3>    cross-crate canonicalized generic codegen cache
<store>/v1/quarantine/             entries that failed integrity verification
<store>/v1/stats.log               hit/miss accounting
```

- **Copy-on-write materialization:** Blobs enter and leave `target/` via APFS `clonefile` (macOS) or Linux reflinks (Btrfs/XFS/bcachefs) so builds never mutate shared store blobs. On copy-only filesystems, blobs are LZ4-compressed under `v1/packed/`. On macOS, immutable build-time executables (`build_script_*`, `*.dylib`) are hardlinked read-only (`0555`) to preserve `syspolicyd` inode scan caches.
- **Workspace relocation:** Workspace roots are remapped to `/whizzler-workspace` in keys and debug info (`WHIZZLER_RELOCATE_WORKSPACE=0` disables this), allowing separate git worktrees to share compiled crates.
- **Upstream mirrors (`remote.rs`):** Setting `WHIZZLER_UPSTREAM_STORE` to a local directory or `http://`/`https://` endpoint enables read-through pulls of prebuilt units; `whizzler store serve` exposes a local store over HTTP/1.1. Every fetched blob is SHA-256 verified before ingest.
- **Native & build-script caches:** `native_cache.rs` caches C/C++ objects compiled by build scripts (or delegates to `ccache` when present). `build_script_cache.rs` wraps `build_script_*` binaries to cache `OUT_DIR` outputs and `cargo:` directives keyed by binary hash, Cargo env vars, and `rerun-if-changed` / `rerun-if-env-changed` closure.

### Whole-Build Replay (`replay.rs`)

When `whizzler build` runs on a clean git worktree whose commit, Cargo arguments, toolchain, external Cargo config, and relevant environment variables match a prior build on the same machine:

- Cleanliness is verified from the git index (with parallel hashing of stat-uncertain files and `git status` fallback for submodules/sparse indexes).
- Dep-info files, build-script watched paths, and `env!` variables recorded during the original build are re-verified before restoring artifacts via CoW clones.
- Recording runs asynchronously after Cargo exits in a detached `whizzler __record-replay` worker using APFS `clonefile` snapshots so builds return immediately (`WHIZZLER_REPLAY_SYNC=1` forces synchronous recording; `WHIZZLER_REPLAY=0` disables replay).

---

## Resident Daemon & Fast-Edit Path

### `whizzlerd` Daemon Pool (`daemon.rs`, `bin/whizzlerd.rs`)

To eliminate repeated `rustc` process spawn, `dyld` loading, and plugin `dlopen` overhead, `whizzler` manages a pool of resident `whizzlerd` workers under `$WHIZZLER_HOME/daemon/`:

- Each worker slot owns a lockfile (`worker-<i>.lock`) and Unix domain socket (`worker-<i>.sock`, placed in a short temp directory if `$WHIZZLER_HOME` exceeds `sun_path` limits).
- Workers accept newline-delimited JSON compile requests, keep `librustc_driver`, `WhizzlerCodegenBackend`, in-RAM `body_cache`, and pruned-source caches warm in memory, and exit automatically after an idle timeout (`--idle-secs 300`).
- On `whizzler setup`, stale workers are stopped and worker identity is verified before reuse.

### Zero-Cargo Fast-Edit & Delta Compilation (`fast_edit.rs`, `delta.rs`, `prune.rs`)

On Apple Silicon dev builds, `whizzler` records the workspace crate graph, linked executables, and manifests under `<profile>/.whizzler-delta/`:

1. **Change detection (`fast_edit.rs`):** Checks manifest and `.d` source mtimes in a few milliseconds. When only `.rs` files in a workspace library changed, `whizzler` bypasses Cargo and sends the compile directly to `whizzlerd`.
2. **Untouched body pruning (`prune.rs`):** `PruningFileLoader` hooks `rustc_interface::interface::Config::file_loader` to replace bodies of untouched `.rs` files with `{ loop {} }` before lexing, macro expansion, and type checking (cached in RAM by `(path, mtime, len)`). Crate roots, changed files, macro-defining files, `async fn`, `const fn`, `-> impl Trait`, `#[inline]`, and trait defaults are never pruned.
3. **Delta compilation (`delta.rs`):** In `Callbacks::after_analysis`, `try_compile_delta` compares HIR owner hashes against the crate's `.whizzler-abi` baseline. When only 1–32 function bodies changed with stable ABI (or private helpers were added/deleted), only those functions are lowered to `<rlib>.whizzler-delta.o` + `.whizzler-delta.roots`. `whizzlerd` sends an early socket reply and returns `Compilation::Stop`—skipping `.rmeta` emission, full mono-walk, CGU partitioning, and `.rlib` archiving.
4. **Fail-closed fallback:** Any manifest edit, signature/ABI/macro/layout change, or compiler diagnostic clears stale sidecars and falls back transparently to normal Cargo.

### In-Place Mach-O ARM64 Binary Patching (`patch_link.rs`, `whizzler-object/src/patch.rs`)

For macOS ARM64 dev executables, `whizzler` intercepts linking (`-Clinker=<whizzler>`) and maintains a patchable base binary with pre-reserved `__WHIZZLER_P` (1 MiB executable) and `__WHIZZLER_D` (256 KiB read-only data) segments plus a `.symidx` binary-search symbol index:

- **In-place overwrite & trampolines:** Functions that fit inside their existing `__TEXT,__text` slot are overwritten directly. Functions that grew (or gained new local constants/data) are appended into `__WHIZZLER_P` / `__WHIZZLER_D` and reached via an ARM64 branch trampoline at the original entry point, avoiding `__LINKEDIT` shifts.
- **Relocations & fixups:** Resolves symbol relocations via `.symidx`, updates `__DATA,__const` pointer tables for both `LC_DYLD_INFO_ONLY` and `LC_DYLD_CHAINED_FIXUPS`, and refreshes the ad-hoc `LC_CODE_SIGNATURE` (`codesign.rs`) via `mmap` in-place patching.
- **Fail-closed fallback:** Any unsupported relocation, out-of-range branch (`> ±128 MiB`), new exported symbol, or changed native `.a`/`.dylib` input returns `PatchOutcome::Fallback` and invokes the real `ld64` linker.

### Live Hot-Patching (`whizzler-hotpatch`, `watch.rs`)

`whizzler watch` pairs `whizzlerd`'s direct hot-patch mode (`compile_hotpatch_direct`) with the `whizzler-hotpatch` runtime crate. On macOS ARM64, `.patch.jit` (`WJ1`) bundles are mapped directly into `MAP_JIT` executable memory, relocated with veneers/GOT slots, icache-flushed, and swapped into atomic jump-table pointers; non-ARM64 Unix targets fall back to `dlopen`/`dlsym`.

---

## Safety & Verification

- **IR verification:** `whizzler-ir/src/verify.rs` checks SSA dominance, type soundness, and terminator invariants. Enabled automatically in debug builds of the plugin, or explicitly via `WHIZZLER_VERIFY=1` and `WHIZZLER_VERIFY_EACH_PASS=1`.
- **Store hardening:** Store directories are created `0700` (manifests `0600`), files are written atomically via `O_EXCL` + rename, symlinks are refused on open, and blob/key identifiers must be lowercase hex digests. `whizzler store verify` rehashes the store and quarantines tampered or damaged entries.
- **Differential & fast-edit CI gates:** `.github/workflows/ci.yml` builds the release plugin and `whizzler-tool` and runs `cargo test --workspace --locked` and `cargo clippy --workspace --all-targets --locked` on `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`, and `aarch64-unknown-linux-gnu`. The test suite includes `differential_gate.rs` (comparing whizzler against LLVM on regression cases and randomized safe-Rust programs with per-pass IR verification) and `fast_edit_gate.rs`.

---

## Further Reading

- [docs/architecture.md](docs/architecture.md) — Backend internals, stack-slot lifetime contract, whole-program LTO options, and debug environment variables.
- [docs/cli.md](docs/cli.md) — Complete CLI reference, store configuration, replay rules, and environment variables.
- [docs/security.md](docs/security.md) & [SECURITY.md](SECURITY.md) — Trust model, store key closure, and plugin integrity checks.
- [docs/f16.md](docs/f16.md) — `f16` and `f128` lowering details.
