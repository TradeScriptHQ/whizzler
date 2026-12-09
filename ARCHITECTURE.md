# whizzler architecture: the one home

Status: living document, rewritten 7 Dec 2026 to unify whizzler's compiler backend, shared build store, and the 10x build-speed roadmap into one fixed-point model.
This file is a statement of **the whizzler we want**. The code is measured against it, never the other way round: where the code differs, the code is behind (Part II), and old patterns are named so no one builds on them (Part III).
Nothing else needs to be read to understand whizzler; deeper subsystem notes live in `docs/`.

**How to read it.** Part I is the model: what whizzler is for, how we think, the whole system, the laws, and the settled decisions that get Rust builds to 10x faster than Cargo on any repository. It describes the target and says nothing about today's code, apart from the dated baselines in section 6. Part II is a short table of where the code does not match the model yet. Part III lists signs of the old model so no one builds on leftovers. Part IV holds history.

**House style.** Plain words. Every rule gets a concrete example from a real crate or real build (Whizzle Desktop, Whizzle Sheets, `uv`, crates.io). Every law fails closed.

**How it changes.** A new ruling is written into Part I in place (with its date); what it replaces moves to Part III. Any code change that closes a gap updates Part II in the same commit. Pass lines (measured before/after numbers) live in the commit or pull request.

---

# Part I. The model

## 1. What whizzler is for

> **Whizzler turns any Rust repository's exact build inputs into machine artifacts whose behavior is a provable refinement of rustc + LLVM, evaluates every distinct unit at most once across machines and checkouts, and reaches the developer or agent in a fraction of Cargo's time — without changing `Cargo.toml`, `Cargo.lock`, or a single line of Rust. Everything else is accidental.**

Said another way: whizzler has two distinct jobs that compose cleanly without blurring together:

1. **The content-addressed store (never compile the same unit twice).** Every compiled crate, generic instantiation, native C/C++ object, and whole-build artifact is named by the exact cryptographic hash of every input that shaped it. Whether the build runs with whizzler's own backend or with `--llvm`, an unchanged unit is cloned in milliseconds — across local git worktrees, agent swarms, CI runners, and a signed public crates.io registry store.
2. **The Rust-only native backend (compile new code fast without LLVM).** For the small fraction of code that actually changed — or when compiling fresh — whizzler lowers Rust MIR directly to a compact SSA IR, runs only sound, high-return optimizations, encodes native machine code directly to Mach-O/ELF without an assembler, and patches changed functions directly into existing binaries.

What real repositories (Whizzle Desktop, `uv`, and adversarial audits) taught us:
- **Most of a "cold" Rust build is somebody else's code.** On Whizzle Desktop (595 crates), 550 crates (92%) are unmodified crates.io dependencies (`tokio`, `rustls`, `ring`, `serde`, `zstd`, `rusqlite`, `aws-lc-sys`), 16 more are Tauri from git, and only 29 are Whizzle's own. On `uv` (453s cold Cargo build), hundreds of crates are public dependencies. Speeding up codegen alone can never beat the `rustc` frontend floor (~2x cold); eliminating redundant compilation of crates.io dependencies and generics is what unlocks 10x+ on any repository.
- **Silent wrong code destroys trust faster than speed wins it.** In a compiler, a single silent miscompile (`255u8.checked_add(1)` returning `Some(0)`, or a stack local overwriting another local) costs more than ten thousand fast builds save. Every optimization and every cache hit must fail closed.
- **Debug edit loops and multi-worktree agent loops dominate developer time.** Re-linking a whole binary after editing one function body wastes seconds; rebuilding 100 unchanged crates in a fresh agent worktree wastes a minute.

## 2. How we think

**Subtract before adding.** Every cache layer, fallback guard, sentinel integer, or per-pass checklist is suspected of compensating for a missing single owner. Recover the owning invariant, land it once, and delete the compensations.

Example: instead of seven optimizer passes each writing their own list of which instructions block load/store motion — and each forgetting `AtomicLoad(Acquire)` or `Load(VOLATILE)` — `InstData` in `whizzler-ir` owns `may_clobber_memory()` and `stops_load_motion()`, and every pass queries that single truth.

**Fail closed (absence of proof is never proof of safety).**
- In the **optimizer**: an empty list of loop exits does not prove every exit is safe; an unvisited block parameter is not the same as an external pointer; a wider unsigned bound does not prove a narrower integer cannot overflow. Whenever a pass cannot positively prove a transformation preserves LLVM semantics, it leaves the instruction alone.
- In the **store and replay**: a missing dep-info file, an unknown `--manifest-path`, an unobserved environment variable, or a size/hash mismatch never produces a cache hit — it falls straight through to Cargo.

**Separate compiling from caching.** The shared store (`whizzler --llvm`) and the LLVM-free backend (`whizzler`) are orthogonal layers. The store delivers 100% LLVM parity plus multi-worktree and CI caching immediately; the backend earns its default status by passing differential verification against LLVM on every merge.

**One owner per truth.**
- One content-addressed blob store (`blobs/<sha256>`), copy-on-write on checkout — never hard-linked where a post-build tool (`codesign`, `strip`, `chmod +w`) can mutate a shared blob in place.
- One instruction-effect table on `whizzler-ir`.
- One metadata-preserving function constructor (`Function::with_meta_from`) so no lowering pass can ever drop `ptr_32`, `locs`, `stack_protector`, or `section`.
- Real Rust sum types (`Unvisited | External | Slot(u32) | Multi`) instead of overloaded sentinel integers (`u32::MAX`).

**Prove it against LLVM continuously.** Every merge to `main` passes CI (`cargo test --workspace` in `.github/workflows/ci.yml`): unit tests, a regression suite covering every previously found bug, and a seeded differential fuzzer compiling and executing randomized Rust programs with both LLVM and whizzler (with `WHIZZLER_VERIFY_EACH_PASS=1`).

## 3. The whole system, and what flows where

```mermaid
flowchart TD
  CLI["whizzler CLI / Cargo driver<br/>unchanged Cargo.toml & flags"]
  DAEMON["whizzlerd resident workspace daemon (M2)<br/>warm std/dep metadata, pipelined crates,<br/>cross-checkout jobserver"]
  STORE[("Unified content-addressed store<br/>unit manifests · generic cache (M3)<br/>C/C++ objects · replay records<br/>one CoW blobs/&lt;sha256&gt; pool")]
  CDN[("Signed public crates.io store (M1)<br/>quorum-attested prebuilt .rmeta + .whizzler-lto<br/>keyed by exact crate, features, target, flags")]
  FRONT["Frontend<br/>Today: rustc (parse, typeck, borrowck, MIR)<br/>Moonshot (M5): parallel frontend +<br/>speculative borrowck alongside codegen"]
  LOWER["Parallel MIR → whizzler IR (M3)<br/>deduplicated generic instances<br/>one Function::with_meta_from"]
  OPT["whizzler-opt<br/>sound, high-ROI passes only<br/>one InstData effect table<br/>fail-closed lattices"]
  CG["whizzler-codegen + ISA backends<br/>whizzler-aarch64 · whizzler-x86_64<br/>direct encoding, no assembler"]
  OBJ["whizzler-object<br/>Mach-O & ELF · #[used] & #[link_section]<br/>DWARF lines · incremental hot-patcher (M4)"]
  OUT["Target binaries & test executables<br/>CoW-cloned or patched in place"]

  CLI -- "build / test / check / run" --> DAEMON
  DAEMON -- "exact input hash lookup" --> STORE
  STORE -- "hit: CoW clone (ms)" --> OUT
  STORE -- "miss on crates.io unit" --> CDN
  CDN -- "verified signed artifact" --> STORE
  DAEMON -- "miss on changed user code" --> FRONT
  FRONT -- "MIR per item" --> LOWER
  LOWER -- "whizzler_ir::Module" --> OPT
  OPT -- "verified IR" --> CG
  CG -- "machine code + relocs" --> OBJ
  OBJ -- "store new blobs" --> STORE
  OBJ -- "full link or function hot-patch" --> OUT
```

What each layer owns:
- **CLI & resident daemon (`whizzler-tool`):** Intercepts Cargo invocations, resolves exact build identity (never trusting `mtime` or undocumented Cargo folder layouts), schedules builds across all checkouts on one machine, and keeps dependency metadata warm in memory so workspace crates pipeline without repeated process spawns.
- **Unified store (`store.rs` + `replay.rs` + `native_cache.rs`):** One content-addressed blob pool with copy-on-write (`clonefile` / `FICLONE`) materialization, full `verify` and `gc` coverage, and strict fail-closed input hashing. Never hard-links store blobs into mutable `target/` paths.
- **Signed public crates.io store (Milestone 1):** Pre-compiled, quorum-signed `.rmeta` and `.whizzler-lto` units for crates.io packages (built by multi-cloud CI runners), keyed by exact crate hash, enabled features, target triple, rustc version, and flags. Works for **any** Rust repository; exotic feature sets or custom `build.rs` scripts fall back seamlessly to local compilation.
- **Parallel MIR→IR & generic cache (Milestone 3):** Lowers MIR across worker threads and caches monomorphized generic functions (`Vec::push`, `serde_json`, `core::fmt`) by `(DefId, Substs)` across crates so no generic is lowered or optimized twice.
- **Optimizer (`whizzler-opt`) & IR (`whizzler-ir`):** Every pass obeys the single `InstData` effect contract and algebraic lattices. Passes are kept only if they are both provably sound (passing the differential fuzzer) and measurably worth their compile time.
- **Codegen & object writer (`whizzler-codegen`, `whizzler-aarch64`, `whizzler-x86_64`, `whizzler-object`):** Direct machine-code encoding with full support for `#[used]` (`N_NO_DEAD_STRIP` / `S_ATTR_NO_DEAD_STRIP` / `SHF_GNU_RETAIN`), custom `#[link_section]` on both statics and functions, and DWARF line info (including legalized `i128` functions). Milestone 4 extends `whizzler-object` into an incremental function-level patcher for sub-250ms edit loops.

## 4. The laws

1. **LLVM behavioral equivalence.** For every valid Rust program compiled with whizzler, observable behavior (stdout, exit code, panics, unwind cleanup, volatile ordering, linker sections, `#[used]` retention, FFI ABI) must match `rustc` + LLVM. Any unsupported feature (such as `asm!(..., options(may_unwind))` or `f128`) fails loudly so the wrapper falls back to LLVM — never silently miscompiles.
2. **Store isolation.** No build, test, or post-build tool (`chmod +w`, `codesign`, `strip`, `patchelf`) running on `target/` may ever be able to mutate a blob in the store. Every store read uses copy-on-write cloning or copying, never hard links to shared blobs.
3. **Complete input closure.** A cached unit or replay record is served only when every input that influenced it (source bytes, lockfile, Cargo configs, compiler version, codegen flags, env vars, untracked/external dep-info files) is hashed and matches. Missing evidence means cache miss.
4. **Single effect authority.** Optimizer passes do not maintain private copies of memory/sync/volatile/trap classification; they call `InstData`'s effect methods.
5. **Metadata preservation across IR transforms.** Any pass that constructs a replacement `Function` uses `Function::with_meta_from` and propagates instruction source locations (`loc`/`set_loc`).
6. **Continuous differential proof.** No change merges to `main` without passing `unit` and `diff` (LLVM-vs-whizzler regression + randomized safe-Rust differential fuzzer with `WHIZZLER_VERIFY_EACH_PASS=1`) in CI (`cargo test --workspace`, `.github/workflows/ci.yml`).

## 5. The 10x revamp roadmap (any Rust repository)

| Milestone | What changes | Primary bottleneck eliminated |
|---|---|---|
| **M0 — Soundness & structural baseline** | Fix all Round 1 & 2 miscompiles, unify `InstData` effects, algebraic `stack_color`, CoW replay, `#[used]`/`#[link_section]`, differential fuzzer in CI. | Trust blocker: makes whizzler safe to turn on everywhere. |
| **M1 — Signed public crates.io store** | Quorum-signed prebuilt crates.io units (keyed by crate + features + target + flags), streamed on cold miss into the local store. | Eliminates 75–95% of cold-build crates on any Rust repo (Whizzle Desktop: 550/595 crates; `uv`: hundreds). |
| **M2 — Resident workspace daemon (`whizzlerd`)** | Keep `std` & dependency `.rmeta` warm in RAM, pipeline crate metadata across workspace members, share one cross-checkout jobserver. | Eliminates repeated `rustc` spawns, metadata re-parsing, and serial crate-chain idling. |
| **M3 — Parallel MIR→IR & cross-crate generic cache** | Parallelize MIR lowering off `rustc`'s main thread; cache monomorphized generic bodies across crates in the store. | Cuts MIR→IR lowering time and eliminates duplicate generic codegen in `axum`/`serde`/`diesel`/`bevy` repos. |
| **M4 — Incremental function-level hot-patching** | Recompile only modified function bodies and patch directly into existing Mach-O/ELF binaries via `whizzler-object`. | Drops debug & release 1-line edit loops from `1.5–2.1s` → `100–250ms`. |
| **M5 — Parallel Rust frontend + speculative borrowck (moonshot)** | Multi-core parsing/typecheck straight to `whizzler-ir`, running borrow-checking in parallel with codegen (abort link on borrow error). | Breaks through the `rustc` frontend floor for 10x cold builds even on 100% first-party zero-cache code. |

## 6. Baselines and target pass lines

Measured baselines (9 Dec 2026, Apple M4 Pro 14-core, offline; Whizzle Desktop is a 595-crate Tauri + CEF app built in debug, Whizzle Sheets a 99-crate library built in release; `uv` and the last row from 7 Dec on Linux 16-core). Targets for the Whizzle rows are the speedups over Cargo set on 7 Dec for the same kind of workload.

| Workload | Cargo baseline | Whizzler today (9 Dec 2026) | Target after M1–M4 | Target after M5 |
|---|---|---|---|---|
| Whizzle Desktop cold debug build (fresh clone) | 245.7s | 599.6s (0.4x) | **6–9x** | **9–13x** |
| Whizzle Desktop debug edit (1 function) | 57.0s | 33.1s (1.7x) | **5–10x** | **> 10x** |
| Whizzle Desktop fresh clone, unchanged commit (warm store; debug artifacts hold their path, so no replay) | 245.7s | 197 – 242s (1.0 – 1.2x) | **25–75x** | **> 65x** |
| Whizzle Sheets cold release build (fresh clone) | 40.0s | 41.4s (1.0x) | **6–8x** | **8–13x** |
| Whizzle Sheets release edit (1 function, library, no LTO) | 2.78s | 2.10s (1.3x) | **25–50x** | **> 125x** |
| Whizzle Sheets fresh clone, unchanged commit (warm store; a library has nothing to replay) | 40.0s | 9.9s (4.0x) | **25–75x** | **> 65x** |
| `uv` cold release (Linux 16-core, fresh machine) | 452.8s | ~200s | **20 – 35s** (13–22x) | **10 – 20s** |
| 100k-LOC 100% first-party cold build (zero cache) | ~60s | ~28s | ~15s (M2+M3) | **5 – 7s** (9–12x) |

---

# Part II. Where the code stands

| Piece of the model | Status today | Proved by |
|---|---|---|
| Core IR & unified `InstData` effects (`whizzler-ir`) | **Yes.** `may_clobber_memory()`, `stops_load_motion()`, `is_volatile()`, `Function::with_meta_from()`, `loc()`/`set_loc()`, wire-serialized `FuncDecl::section` & `DataDecl::used`. | `cargo test -p whizzler-ir`, `differential_gate` |
| Sound `whizzler-opt` passes & algebraic lattices | **Yes (M0 complete).** Fixed `licm`, `heapfwd`, `alias`, `fnattr`, `deadloop`, `cse` cross-width `add_no_overflow`, `stack_color` `Src` sum type, `ifconv` volatile/trap barrier, `memcpyopt`/`slp`/`heapfwd` acquire barriers, `dse` no-fnattr `read_after`, `slotfwd` 32-bit sign-extension, `eqprop` wide switch keys. | `differential_gate` (`regression_suite_matches_llvm` + `differential_fuzz_safe_rust`) |
| `i128` legalization & debug line preservation (`whizzler-codegen`) | **Yes.** `legalize_i128` uses `Function::with_meta_from` and carries `f.locs` onto every lowered instruction. | `differential_gate`, `objdump --line-numbers` |
| Mach-O & ELF object emission (`whizzler-object`) | **Yes.** `#[used]` (`N_NO_DEAD_STRIP` + `S_ATTR_NO_DEAD_STRIP` on Mach-O; `SHF_GNU_RETAIN` on ELF) and `#[link_section]` on both statics and non-naked functions. | `differential_gate` (Mach-O & ELF) |
| `rustc_codegen_whizzler` lowering & shims | **Mostly.** Fixed macOS `no_std` `system_malloc_fast_path` (`std` check), x86 `cpuid` mnemonic/width check, `AtomicU128` C-bool / Linux `libatomic` fallback, `simd` masked gather/scatter trap safety, `rustc_codegen_whizzler` fallback notes on fatal errors, and `asm!` signed `const` / `may_unwind` / AArch64 frame fallback. Still pending: parallel MIR→IR lowering (M3). | `differential_gate`, Whizzle Desktop full debug build (763/763 units, 0 fallbacks) |
| Content-addressed store & CoW replay (`whizzler-tool`) | **Yes.** Fixed `replay.rs` dep-info/env tracking (`LD_RUN_PATH`, `TOOLCHAINS`), `--manifest-path` exclusion, CoW `clone_or_copy` (zero hard-link blob mutation), unified `replay` into the single `v1/blobs/` pool (`store verify` checks replay blob presence; `store gc` traces live replay SHAs in one sweep), `ctime`-based source change detection in `Unit::put`, and Linux `DLL_EXTENSION` in `HostRecord`. | `cargo test -p whizzler-tool --bin whizzler`, CoW replay isolation test |
| Continuous differential fuzzer gate (CI) | **Yes.** `differential_gate` runs the regression suite + seeded safe-Rust differential fuzzer with `WHIZZLER_VERIFY_EACH_PASS=1` against LLVM on every pull request and push to `main`. | `.github/workflows/ci.yml` (`cargo test --workspace`) |
| **M1** — Signed public crates.io store | **M1a + M1b landed.** Local/mounted AND HTTP/HTTPS read-only upstream store (`WHIZZLER_UPSTREAM_STORE=<dir|http://...|https://...>`) with mandatory SHA-256 verification on ingest, `whizzler store serve [--addr HOST:PORT]` built-in zero-dep HTTP/1.1 mirror server, and cross-machine `$CARGO_HOME` registry/git crate key portability (`registry_cargo_root`). Next (M1c): quorum signature verification + public crates.io runner pipeline. | `store::tests::upstream_store_read_through_and_rejects_tampered_blob`, `remote::tests::http_remote_store_serves_manifests_blobs_and_rejects_tampering`, `wrapper::tests::registry_crate_keys_match_across_different_cargo_homes` |
| **M2** — Resident workspace daemon (`whizzlerd`) | **Not started.** | — |
| **M3** — Parallel MIR→IR & cross-crate generic cache | **Not started.** (IR body cache exists in `whizzler-ir/src/body_cache.rs` as foundation.) | — |
| **M4** — Incremental function-level hot-patching | **Not started.** | — |
| **M5** — Parallel Rust frontend + speculative borrowck | **Not started (moonshot).** | — |

---

# Part III. Signs of the old model

Code or patterns with these shapes are leftovers — do not build on them; delete them when touching that area:

- **Per-pass memory/sync/volatile barrier lists** (`d.writes_memory()` alone where `d.may_clobber_memory()` or `d.stops_load_motion()` belongs).
- **Overloaded sentinel integers** (`u32::MAX` meaning both "unvisited" and "external" or "unknown").
- **Manual field-by-field copying of `Function` metadata** (`Function::new(...)` followed by copying two fields and forgetting the rest).
- **Hard-linking store blobs into `target/`** (`fs::hard_link` into mutable artifact directories).
- **Parallel blob directories outside `store/blobs/`** (`replay/blobs/` duplicating `store.rs`'s storage, verification, and GC).
- **Assuming Cargo's internal target directory layout** (`.fingerprint/`, `deps/`) instead of reading Cargo's dep-info and JSON artifact stream.
- **Skipping `std` / target checks on allocator or platform fast paths** (hardcoding `.dylib` or assuming `std` on macOS).
- **Substring-matching assembly templates** (`code.contains("cpuid")`) instead of parsing mnemonics.
- **Judging compiler readiness without running differential tests against LLVM** on every merge.

---

# Part IV. History

- **Earlier compiler (Rust-to-C):** archived on branch `archive/rust-to-c`.
- **Native LLVM-free backend + shared store (`7a0e615` – `aa230d7`):** MIR → `whizzler-ir` → `whizzler-opt` → `whizzler-aarch64`/`whizzler-x86_64` → `whizzler-object`, plus Cargo `RUSTC_WRAPPER` store and whole-build replay.
- **7 Dec 2026 (`ARCHITECTURE.md` rewrite):** established the fixed-point model, fail-closed laws, differential LLVM gate, and M0–M5 roadmap toward 10x Rust builds across arbitrary repositories.
