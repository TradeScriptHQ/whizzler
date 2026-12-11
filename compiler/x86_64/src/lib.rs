//! # whizzler-x86_64
//!
//! The x86-64 backend of whizzler (System V on macOS/Linux, Win64 on Windows GNU/MSVC).
//!
//! Pipeline per function, the same as the AArch64 backend: (i128
//! legalization) -> instruction selection ([`lower`]) -> register
//! allocation (`whizzler_codegen::regalloc`) -> frame layout and encoding
//! ([`emit`]).
//!
//! * [`inst`]: machine instructions in three-address form; the emitter turns
//!   them into two-address x86 code (the allocator is asked to put the
//!   result in the first input's register; r11 / xmm15 are reserved for the
//!   cases where it could not). Fixed registers (rax/rdx for `div`/`mul`,
//!   `cl` for shifts, rax for `cmpxchg`) are physical operands surrounded by
//!   moves.
//! * [`abi`]: System V and Win64 argument classification.
//! * [`lower`]: instruction selection (`lea` address arithmetic, immediate
//!   and memory operands, compare/test + `jcc`/`setcc`/`cmov` fusion, SSE
//!   scalar floats, SSE vectors with a lane-wise fallback).
//! * [`emit`]: frame layout (rbp frames, described by a compact unwind
//!   encoding that the ELF writer turns into `.eh_frame`), allocator edits,
//!   encoding ([`encode`]), RIP-relative literal pool, call sites of
//!   invoking calls for the LSDA (`panic=unwind` on Mach-O, ELF and Windows GNU COFF).
//!
//! Darwin and Linux differ in two places: on ELF the address of an exported
//! symbol is loaded from the GOT (it can be preempted in a shared object),
//! and a thread-local is reached with the ELF model [`TlsOptions`] picks
//! (local exec, initial exec, or the general-dynamic `lea rdi, sym@TLSGD` /
//! `call __tls_get_addr`) instead of a Mach-O TLV descriptor.
//!
//! Baseline: x86-64-v2 (SSSE3, SSE4.1/4.2, POPCNT) for the code the backend
//! itself selects. Tests: `tests/encoding.rs` (bytes against the system
//! assembler) and `crates/whizzler/tests` run with
//! `WHIZZLER_TEST_TRIPLE=x86_64-apple-darwin` (Rosetta 2) or, for Linux,
//! `WHIZZLER_LINUX_ARCH=amd64 scripts/linux/test-e2e.sh` (a container).

/// Calls to functions with this prefix are single instructions the backend
/// emits in place of the call. CPUID/XGETBV use System V argument/result
/// registers and call clobbers; SSE min/max use ordinary vector operands:
///
/// * `__whizzler_x86_cpuid(leaf: i32, subleaf: i32) -> (i64, i64)`: `cpuid`;
///   the results are `eax | ebx << 32` and `ecx | edx << 32`.
/// * `__whizzler_x86_xgetbv(xcr: i32) -> i64`: `xgetbv`, `eax | edx << 32`.
/// * `__whizzler_x86_{min,max}{ps,ss,pd,sd}(v128, v128) -> v128`: native SSE
///   semantics, including second-operand NaNs/zeros and scalar upper lanes.
/// * `__whizzler_x86_cvt{,t}{ps,pd}2dq(v128) -> v128`: packed float-to-i32
///   conversions with native rounding, invalid-input and upper-lane behavior.
/// * `__whizzler_x86_cvt{,t}{ss,sd}2si{,64}(v128) -> i32|i64`: scalar float-to-int conversions.
/// * `__whizzler_x86_{rcp,rsqrt}{ps,ss}(v128) -> v128`: native estimates;
///   scalar forms preserve the source vector's upper lanes.
/// * `__whizzler_x86_cmp{ps,ss,pd,sd}_<predicate>(v128, v128) -> v128`:
///   native legacy SSE comparisons (predicates 0 through 7).
/// * `__whizzler_x86_ps{ll,rl,ra}{w,d,q}(v128, v128) -> v128`: SSE2 packed
///   shifts using the low 64 bits of the count (no arithmetic qword form).
/// * `__whizzler_x86_prefetch(i64, i32, i32, i32) -> ()`: non-faulting cache
///   hint with LLVM's address, read/write intent, locality and cache type.
pub const X86_INTRINSIC_PREFIX: &str = "__whizzler_x86_";

/// Calls to imports with this prefix are inline `asm!` blocks emitted in place ([`asm`]).
pub const X86_ASM_PREFIX: &str = "__whizzler_x86_asm_";

pub mod abi;
pub mod asm;
pub mod emit;
pub mod encode;
pub mod inst;
pub mod lower;
pub mod regs;

use whizzler_codegen::{CodegenContext, CodegenError, CompiledFunction, RegEnv, TargetIsa, TlsOptions, Triple};
use whizzler_ir::{Function, ModuleDecls};

/// The x86-64 ISA.
pub struct X64Isa {
    triple: Triple,
    env: RegEnv,
    darwin: bool,
    tls: TlsOptions,
}

#[derive(Default)]
struct Scratch {
    lower: lower::LowerCtx,
    emit: emit::EmitCtx,
}

impl X64Isa {
    pub fn new(triple: Triple) -> Self {
        let darwin = triple.is_darwin();
        let mut env = regs::reg_env();
        if triple.format == whizzler_codegen::BinaryFormat::Coff {
            // Win64 also preserves RSI and RDI. Keep volatile GPRs first.
            env.allocatable[0].retain(|r| !matches!(*r, regs::RSI | regs::RDI));
            env.allocatable[0].extend([regs::RSI, regs::RDI]);
            env.callee_saved = env.callee_saved.with(regs::RSI).with(regs::RDI);
            // XMM5 is the emitter's volatile scratch. Win64 preserves the
            // low 128 bits of XMM6..15, enough for every whizzler vector.
            env.allocatable[1] = (0..5).rev().chain(6..15).map(regs::xmm).collect();
            for r in 6..15 {
                env.callee_saved.insert(regs::xmm(r));
            }
        }
        X64Isa { triple, env, darwin, tls: TlsOptions::default() }
    }

    /// What thread-local accesses may assume about the output (ELF only).
    pub fn with_tls(mut self, tls: TlsOptions) -> Self {
        self.tls = tls;
        self
    }

    fn elf(&self) -> bool {
        self.triple.format == whizzler_codegen::BinaryFormat::Elf
    }
}

impl TargetIsa for X64Isa {
    fn name(&self) -> &'static str {
        "x86_64"
    }
    fn triple(&self) -> &Triple {
        &self.triple
    }
    fn cache_features(&self) -> Option<u64> {
        // SIMD features are encoded in the input IR. The triple selects the ABI.
        Some(if self.elf() { self.tls.cache_bits() } else { 0 })
    }
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
        if func.values.iter().any(|v| v.ty == whizzler_ir::Type::F16) || func.sig.params.iter().chain(&func.sig.returns).any(|p| p.ty == whizzler_ir::Type::F16) {
            return Err(CodegenError::Unsupported("scalar f16 lowering is not implemented on x86_64".into()));
        }
        // Unwind edges in the form the lowering expects (already the case
        // for modules compiled through `whizzler::compile_module`).
        let split = whizzler_ir::unwind::needs_unwind_split(func).then(|| {
            let mut f = func.clone();
            whizzler_ir::unwind::split_unwind_edges(&mut f);
            f
        });
        let func = split.as_ref().unwrap_or(func);
        let legal = whizzler_codegen::legalize::legalize_i128(func, decls, &mut ctx.legalize)?;
        let func = legal.as_ref().unwrap_or(func);
        // Stack protector: the canary checks are ordinary IR from here on;
        // the guard load and the canary's place in the frame are ours.
        let fail = if self.triple.is_msvc() {
            whizzler_codegen::stack_protect::FailHandler::SecurityCheckCookie
        } else {
            whizzler_codegen::stack_protect::FailHandler::StackChkFail
        };
        let protected = whizzler_codegen::stack_protect::protect(func, fail);
        let canary_slot = protected.as_ref().map(|(_, slot)| slot.0);
        let func = protected.as_ref().map_or(func, |(f, _)| f);
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let r = (|| {
            s.lower.win64 = self.triple.format == whizzler_codegen::BinaryFormat::Coff;
            s.lower.msvc = self.triple.is_msvc();
            s.lower.canary_slot = canary_slot;
            s.lower.tls = if self.elf() { Some(self.tls) } else { None };
            let mut l = lower::Lower { f: func, decls, c: &mut s.lower, darwin: self.darwin, cur_block: 0, cur_pos: 0 };
            l.run()?;
            emit::finish(&mut s.lower, &mut s.emit, &self.env, func, self.darwin)
        })();
        ctx.put_isa_scratch(s);
        r.map_err(|e| match e {
            CodegenError::Invalid(m) => CodegenError::Invalid(format!("{}: {m}", func.name)),
            CodegenError::Unsupported(m) => CodegenError::Unsupported(format!("{}: {m}", func.name)),
            CodegenError::RegAlloc(m) => CodegenError::RegAlloc(format!("{}: {m}", func.name)),
            CodegenError::Abi(m) => CodegenError::Abi(format!("{}: {m}", func.name)),
        })
    }
}

/// Creates the x86-64 ISA for `triple`.
pub fn isa(triple: Triple) -> Box<dyn TargetIsa> {
    Box::new(X64Isa::new(triple))
}

/// [`isa`] with the thread-local options of the output.
pub fn isa_with_tls(triple: Triple, tls: TlsOptions) -> Box<dyn TargetIsa> {
    Box::new(X64Isa::new(triple).with_tls(tls))
}

/// `WHIZZLER_NO_TAIL_CALLS=1` keeps calls in tail position as `call` + `ret`.
pub(crate) fn no_tail_calls() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_NO_TAIL_CALLS").is_ok_and(|v| v != "0"))
}
