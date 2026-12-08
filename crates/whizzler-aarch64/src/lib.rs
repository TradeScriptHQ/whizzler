//! # whizzler-aarch64
//!
//! The AArch64 backend of whizzler (Apple arm64 / DarwinPCS first; AAPCS64
//! ELF targets share almost everything).
//!
//! Pipeline per function: (i128 legalization) -> instruction selection
//! ([`lower`]) -> register allocation (`whizzler_codegen::regalloc`) -> frame
//! layout and encoding ([`emit`]). See `README.md` for the invariants.

/// Name prefix of the imported functions that stand for single aarch64
/// instructions without an IR operation (CRC32 and crypto extensions):
/// `__whizzler_a64_crc32x(i32, i64) -> i32`, `__whizzler_a64_sha256h(v128, v128,
/// v128) -> v128`, ... The backend emits the instruction in place of a call.
pub const A64_INTRINSIC_PREFIX: &str = "__whizzler_a64_";

/// `WHIZZLER_NO_NARROW_PEEPHOLE=1` turns off the narrow-operation cleanups:
/// the bit-width tracking that drops redundant `uxtb` / `uxth`
/// (`lower::Lower::known_width`), the merging of adjacent zero stores and
/// the `and` + `cbz` / `cbnz` to `tbz` / `tbnz` fold.
pub(crate) fn narrow_peephole() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("WHIZZLER_NO_NARROW_PEEPHOLE").is_ok_and(|v| v != "0"))
}

pub mod abi;
pub mod emit;
pub mod encode;
pub mod inst;
pub mod lower;
pub mod regs;

use whizzler_codegen::{CodegenContext, CodegenError, CompiledFunction, RegEnv, TargetIsa, Triple};
use whizzler_ir::{Function, ModuleDecls};

/// The AArch64 ISA.
pub struct Aarch64Isa {
    triple: Triple,
    env: RegEnv,
    platform: abi::Platform,
    /// LSE atomics (ARMv8.1): every Apple arm64 CPU has them; the baseline
    /// of the other targets is ARMv8.0. `WHIZZLER_AARCH64_LSE=0/1` overrides.
    lse: bool,
    crc: bool,
    fp16: bool,
    fp16_override: Option<bool>,
    /// x18 is free for the program: Linux, but not Android (shadow call
    /// stack); Darwin and Windows reserve it.
    x18: bool,
}

#[derive(Default)]
struct Scratch {
    lower: lower::LowerCtx,
    emit: emit::EmitCtx,
}

impl Aarch64Isa {
    pub fn new(triple: Triple) -> Self {
        use whizzler_codegen::ApplePlatform::*;
        let platform = match triple.os {
            whizzler_codegen::OperatingSystem::Darwin => abi::Platform::Darwin,
            whizzler_codegen::OperatingSystem::Windows => abi::Platform::Windows,
            _ => abi::Platform::Linux,
        };
        let apple_silicon = matches!(triple.apple_platform, Some(MacOS | MacCatalyst | IOSSimulator | TvOSSimulator | WatchOSSimulator | VisionOS | VisionOSSimulator));
        let lse = match std::env::var("WHIZZLER_AARCH64_LSE") {
            Ok(v) => v != "0",
            // iOS, tvOS and watchOS device targets have an Armv8.0 baseline.
            // Apple Silicon Macs (including simulators) and Vision Pro have LSE.
            Err(_) => apple_silicon,
        };
        let x18 = triple.os == whizzler_codegen::OperatingSystem::Linux && !triple.text.contains("android");
        let fp16_override = std::env::var("WHIZZLER_AARCH64_FP16").ok().map(|v| v != "0");
        Aarch64Isa { triple, env: regs::reg_env(x18), platform, lse, crc: apple_silicon, fp16: fp16_override.unwrap_or(apple_silicon), fp16_override, x18 }
    }
}

impl TargetIsa for Aarch64Isa {
    fn name(&self) -> &'static str {
        "aarch64"
    }
    fn triple(&self) -> &Triple {
        &self.triple
    }
    fn cache_features(&self) -> Option<u64> {
        Some(u64::from(self.lse) | u64::from(self.crc) << 1 | u64::from(self.x18) << 2 | u64::from(self.fp16) << 3)
    }
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError> {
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
        let fail = if self.platform == abi::Platform::Windows {
            whizzler_codegen::stack_protect::FailHandler::SecurityCheckCookie
        } else {
            whizzler_codegen::stack_protect::FailHandler::StackChkFail
        };
        let protected = whizzler_codegen::stack_protect::protect(func, fail);
        let canary_slot = protected.as_ref().map(|(_, slot)| slot.0);
        let func = protected.as_ref().map_or(func, |(f, _)| f);
        let mut s = ctx.take_isa_scratch::<Scratch>();
        let r = (|| {
            s.lower.ms_frame = self.platform == abi::Platform::Windows;
            s.lower.canary_slot = canary_slot;
            let mut l = lower::Lower { f: func, decls, c: &mut s.lower, platform: self.platform, lse: self.lse, crc: self.crc, fp16: self.fp16_override.unwrap_or_else(|| func.aarch64_fp16.unwrap_or(self.fp16)), x18: self.x18, cur_block: 0 };
            l.run()?;
            emit::finish(&mut s.lower, &mut s.emit, &self.env, func, decls)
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

/// Creates the AArch64 ISA for `triple`.
pub fn isa(triple: Triple) -> Box<dyn TargetIsa> {
    Box::new(Aarch64Isa::new(triple))
}

/// `WHIZZLER_NO_TAIL_CALLS=1` keeps calls in tail position as `bl` + `ret`.
pub(crate) fn no_tail_calls() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_NO_TAIL_CALLS").is_ok_and(|v| v != "0"))
}
