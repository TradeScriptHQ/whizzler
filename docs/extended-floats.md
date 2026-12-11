# Extended Floating Point (`f16` & `f128`)

## Scalar `f16` Representation & ABI

`whizzler-ir` models half-precision scalars as `f16` (16-bit storage in the floating-point register class):

- **AArch64 (`compiler/aarch64/`):** Uses 16-bit `H` registers for Rust and C scalar arguments, returns, and 2-byte homogeneous floating-point aggregate (HFA) members. On Darwin, variadic floating-point arguments pass on the stack (Rust requires explicit promotion to `f64` in variadic calls).
- **x86_64 (`compiler/x86_64/`):** Scalar `f16` emits an explicit unsupported diagnostic so `whizzler` falls back cleanly to LLVM. Vector `f16` conversion intrinsics (`x86_f16_convert` in `rustc/src/asm_x86.rs` and `rustc/src/simd.rs`) remain supported.

---

## AArch64 Lowering (`whizzler-aarch64`)

- **Native FP16 (Apple Silicon / `+fp16`):** Arithmetic, comparisons, rounding, square root, and fused multiply-add lower directly to ARMv8.2 FP16 instructions.
- **Promoted software path (`-Ctarget-feature=-fp16` or `WHIZZLER_AARCH64_FP16=0`):** Operations promote to `f32` and round back to `f16`.
- **Semantics:**
  - Bitwise sign operations preserve NaN payloads (including signaling NaNs) on both native and promoted paths.
  - `f16` ↔ `f64` conversions are direct (no double rounding through `f32`).
  - Float-to-integer casts saturate, including `i128` and `u128`.
  - Remainder and transcendental intrinsics lower to `f32` libcalls followed by `f16` rounding.

---

## Current Unsupported Scope

- **`f128`:** Unsupported on both AArch64 and x86_64; fails loudly so `whizzler` falls back transparently to LLVM.
- **General `f16` SIMD vectors:** Arbitrary half-precision vector arithmetic outside the supported x86 conversion intrinsics falls back to LLVM.

---

## Testing

Run the workspace test suite or exercise the promoted AArch64 path explicitly:

```sh
cargo test --workspace --locked
WHIZZLER_AARCH64_FP16=0 cargo test -p whizzler-aarch64 --locked
```
