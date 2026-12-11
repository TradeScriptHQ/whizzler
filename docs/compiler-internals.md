# Compiler Internals

`whizzler` splits cleanly into three code areas: the Cargo front-end and cache (`cli/`), the `rustc` plugin and resident daemon (`rustc/`), and the standalone LLVM-free compiler pipeline (`compiler/`).

---

## Crate Architecture

| Path | Package | Responsibility |
|---|---|---|
| [`cli/`](../cli) | `whizzler-cli` | `whizzler` binary: Cargo front-end, `RUSTC_WRAPPER`, CoW store, whole-build replay, scheduler, `fast_edit`, `patch_link`, `timings`, `doctor`. |
| [`rustc/`](../rustc) | `rustc_codegen_whizzler` | `rustc` `-Zcodegen-backend` dylib and `whizzlerd` daemon: MIR lowering, whole-program LTO, `PruningFileLoader`, delta compilation. |
| [`compiler/pipeline/`](../compiler/pipeline) | `whizzler-compiler` | Pipeline driver (`compile_module`, `lookup_isa`) and cross-crate `generic_cache`. |
| [`compiler/ir/`](../compiler/ir) | `whizzler-ir` | Compact SSA IR with block parameters, flat `Vec` arenas, verifier, wire serializer, and per-function `body_cache`. |
| [`compiler/opt/`](../compiler/opt) | `whizzler-opt` | Target-independent optimizer: bottom-up inlining, SROA, CSE, DSE, LICM, devirtualization, stack coloring, loop/SLP vectorization. |
| [`compiler/codegen/`](../compiler/codegen) | `whizzler-codegen` | `TargetIsa` trait, target triples, `i128` legalization, register allocation, parallel moves, stack protector, line info. |
| [`compiler/aarch64/`](../compiler/aarch64) | `whizzler-aarch64` | Apple Silicon & Linux AArch64 instruction selection, ABI lowering, frame layout, and direct binary encoding. |
| [`compiler/x86_64/`](../compiler/x86_64) | `whizzler-x86_64` | x86_64 System V instruction selection, SIMD/inline-asm lowering, and direct binary encoding. |
| [`compiler/object/`](../compiler/object) | `whizzler-object` | Mach-O / ELF / COFF emission, DWARF line tables, ICF, ad-hoc codesigning, and in-place Mach-O ARM64 patching. |

---

## End-to-End Compilation Pipeline

```mermaid
flowchart TD
  RUSTC["rustc frontend<br/>parse · typeck · borrowck · MIR opts · monomorphization · CGUs"]
  LOWER["rustc/ (rustc_codegen_whizzler)<br/>MIR → whizzler-ir::Module"]
  OPT["compiler/opt (whizzler-opt)<br/>inlining · SROA · CSE · DSE · LICM · stackcolor · vectorize"]
  GCACHE["compiler/pipeline (generic_cache)<br/>canonicalized cross-crate machine-code cache"]
  CG["compiler/codegen + aarch64 / x86_64<br/>i128 legalization · regalloc · direct binary encoding"]
  OBJ["compiler/object (whizzler-object)<br/>Mach-O / ELF / COFF + DWARF line tables + ICF"]
  LINK["Linker (ld64 / ld / patch_link)"]

  RUSTC --> LOWER --> OPT --> GCACHE --> CG --> OBJ --> LINK
```

### Design Principles

- **Rust-only SSA IR:** Fixed-size instruction enum in flat arenas with `u32` handles, block parameters instead of phi nodes, and a single `invoke` terminator for unwinding.
- **Zero external assembler:** Instruction selection lowers directly to machine-code bytes in memory.
- **Cross-crate generic caching:** Identical monomorphizations (`Vec::push`, `HashMap::insert`, `core::fmt`, `serde`) are canonicalized, hashed with `blake3`, and reused across crates and workspaces.
- **Crate-wide & whole-program optimization:** Release executables merge library `.whizzler-lto` IR sidecars, internalize Rust-only symbols, optimize once, and compile functions in parallel.

---

## Stack-Slot Lifetime Contract

When optimizing, `rustc/` lowers MIR `StorageLive`/`StorageDead` into `lifetime_start ssN` and `lifetime_end ssN`. The inliner preserves callee markers and brackets byval copies and unmarked addressed callee slots (including unwind pads). Late in the pipeline, `stackcolor` (`compiler/opt/src/stackcolor.rs`) merges non-interfering slots and strips all markers before backend lowering.

**Invariants for optimization passes:**
- Markers are non-pure ordering barriers: never move a `lifetime_start` later, a `lifetime_end` earlier, or a memory access/call across its slot's marker.
- Never delete one `lifetime_start` while other starts for the same slot remain.
- Dropping `lifetime_end` markers—or all markers for a slot (`util::unmark_*`)—is always sound when a transform cannot preserve the boundary.
- `stackcolor` solves three whole-CFG fixed-point dataflow sets (*Open*, *Written*, *Read later*) with pointer provenance and escape tracking, then greedily colors up to 8,192 slots per function (largest first, alignment up to 16).

---

## Whole-Program LTO

Instead of LLVM LTO, `whizzler` serializes library IR (with LZ4-compressed bodies) to `lib<name>.whizzler-lto` next to each `.rlib`. Linking an executable merges all available sidecars, internalizes Rust-only symbols, runs crate-wide optimization + parallel codegen once, and caches the resulting object under `lto/`.

| Configuration | Behavior |
|---|---|
| Release profile (no `lto` key) | `WHIZZLER_LTO=auto`: enabled for executables on Darwin & Linux (AArch64 / x86_64), skipped for test harnesses. |
| `lto = true` / `"fat"` / `"thin"` | Forces `WHIZZLER_LTO=1`. |
| `lto = false` / `"off"` or `WHIZZLER_LTO=0` | Disables whole-program LTO. |
| `WHIZZLER_LTO_RAW=1` | Libraries emit unoptimized IR; the final link optimizes from scratch. |
| `WHIZZLER_DYLIB_LTO=1` | Enables whole-program LTO for Rust `dylib` targets. |
| `WHIZZLER_LAZY_LIBS=0` | Forces eager native `.o` emission in Darwin `.rlib`s instead of deferred stubs. |
| `WHIZZLER_DEV_LAZY=1` | Defers unused debug `.rlib` machine codegen until link time. |

---

## Resident Daemon, Delta Compile & Mach-O Patching

- **`whizzlerd` pool (`cli/src/daemon.rs`, `rustc/src/bin/whizzlerd.rs`):** Detached workers keep `librustc_driver`, `WhizzlerCodegenBackend`, in-RAM `body_cache`, and pruned source text warm for `--idle-secs 300`, closing inherited FDs (`> 2`) via `FD_CLOEXEC` before `exec`.
- **Fast-edit bypass (`cli/src/fast_edit.rs`, `rustc/src/delta.rs`, `rustc/src/prune.rs`):** On Apple Silicon dev builds, single-crate `.rs` edits (libraries—including methods inside `impl` blocks—and binaries) bypass Cargo. `PruningFileLoader` replaces untouched file bodies with `{ loop {} }`, `delta.rs` diffs HIR owners against `.whizzler-abi` (hashing `DefKind::Impl` by its span-free semantic header), lowers only changed functions into `.whizzler-delta.o`, and stops before `.rmeta`/`.rlib` emission.
- **In-place Mach-O patcher (`cli/src/patch_link.rs`, `compiler/object/src/patch.rs`):** Patches changed functions directly into `__TEXT,__text` or pre-reserved `__WHIZZLER_P` / `__WHIZZLER_D` segments with ARM64 branch trampolines, resolves relocations via `.symidx`, updates `__DATA,__const` fixups, and refreshes the ad-hoc code signature via `mmap`. Any unsupported case fails closed to `ld64`.

---

## Backend Debug & Bisection Flags

Changing any backend knob below alters the unit's store key so affected crates recompile automatically:

| Variable | Effect |
|---|---|
| `WHIZZLER_VERIFY=1` / `WHIZZLER_VERIFY_EACH_PASS=1` | Verify IR invariants (always on in debug plugin builds) or after every optimization pass. |
| `WHIZZLER_DUMP_IR=1` / `WHIZZLER_DUMP_MODULE=1` | Print IR before optimization or before codegen (`WHIZZLER_DUMP_FILTER=<substr>` narrows output). |
| `WHIZZLER_PRINT_AFTER=<pass>\|inline\|all` | Print IR after a pass (`WHIZZLER_PRINT_FUNC=<substr>` filters by function). |
| `WHIZZLER_OPT=0..3` / `WHIZZLER_OPT_DISABLE=a,b` | Override optimization level or disable specific passes when bisecting. |
| `WHIZZLER_TIME=1` / `WHIZZLER_OPT_TIME=1` | Print per-CGU backend or per-pass optimizer timings. |
| `WHIZZLER_FAST_EDIT_TRACE=1` / `WHIZZLER_DELTA_TRACE=1` / `WHIZZLER_PATCH_LINK_LOG=1` | Trace fast-edit, delta compilation, and in-place Mach-O patching decisions. |
| `WHIZZLER_TEST_PANIC=<crate>` | Inject a plugin panic in `<crate>` to test LLVM fallback behavior. |
