//! Apple arm64 (DarwinPCS) / AAPCS64 argument classification.
//!
//! * Integer/pointer arguments in x0-x7, floats in v0-v7, the rest on the
//!   stack. On Darwin stack arguments are packed at their natural size and
//!   alignment; standard AAPCS64 uses 8-byte slots.
//! * `ArgPurpose::StructReturn` goes in x8.
//! * C-variadic arguments (Darwin): always on the stack, 8-byte slots.
//! * Returns: integers in x0-x7 and floats in v0-v7, in order.
//! * `i128` takes two consecutive GPRs (no even-register alignment on
//!   Darwin) or a 16-byte aligned stack slot.
//! * `v128` (16-byte short vectors such as `uint8x16_t`) takes the next
//!   vector register (one q register, sharing the v0-v7 counter with
//!   floats) or a 16-byte aligned 16-byte stack slot; it is returned in the
//!   next vector register. Variadic `v128` arguments are not supported.
//! * Narrow (< 32-bit) integer arguments with `ArgExt` are extended to 32
//!   bits by the caller (Darwin); returns with `ArgExt` are extended by the
//!   callee.

use whizzler_codegen::{CodegenError, PReg};
use whizzler_ir::{ArgPurpose, Signature, Type};
use smallvec::SmallVec;

use crate::regs::{X8, fpr, gpr};

/// The platform's flavour of the AArch64 procedure call standard.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Platform {
    /// Apple arm64 (DarwinPCS).
    Darwin,
    /// Standard AAPCS64 (ELF).
    Linux,
    /// Windows on ARM: AAPCS64, except that a variadic function takes all
    /// its arguments as if they were integers (floats in x registers).
    Windows,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ArgLoc {
    Reg(PReg),
    /// Byte offset from the stack pointer at the call.
    Stack(u32),
    /// Low half in the first register, high half in the second (i128).
    RegPair(PReg, PReg),
    /// 16-byte slot (i128 on the stack).
    StackPair(u32),
}

#[derive(Clone, Debug, Default)]
pub struct AbiInfo {
    pub args: SmallVec<[ArgLoc; 8]>,
    pub rets: SmallVec<[ArgLoc; 2]>,
    /// Bytes of stack arguments (rounded up to 16).
    pub stack_size: u32,
}

fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

/// Classifies `sig` for a call passing `nargs` arguments (more than the
/// signature's params only for variadic calls; extra args use `extra_tys`).
pub fn classify(sig: &Signature, extra_tys: &[Type], platform: Platform) -> Result<AbiInfo, CodegenError> {
    if sig.call_conv == whizzler_ir::CallConv::SysV64 {
        return Err(CodegenError::Abi("sysv64 requires an x86-64 target".into()));
    }
    let darwin = platform == Platform::Darwin;
    // Windows: no argument of a variadic function, named or not, uses the
    // floating-point registers.
    let no_fp_regs = platform == Platform::Windows && sig.variadic_from.is_some();
    let mut info = AbiInfo::default();
    let (mut ngrn, mut nsrn, mut off) = (0u8, 0u8, 0u32);
    let nfixed = sig.variadic_from.map_or(sig.params.len(), |v| v as usize);
    let tys = sig.params.iter().map(|p| (p.ty, p.purpose)).chain(extra_tys.iter().map(|&t| (t, ArgPurpose::Normal)));
    let mut args = tys.enumerate();
    while let Some((i, (ty, purpose))) = args.next() {
        if matches!(purpose, ArgPurpose::ByVal { .. }) {
            return Err(CodegenError::Abi("stack by-value parameters require SysV x86-64".into()));
        }
        if let ArgPurpose::Aggregate { members, stride } = purpose {
            let n = usize::from(members);
            let stride = u32::from(stride);
            let Some(group) = sig.params.get(i..i + n) else {
                return Err(CodegenError::Abi("incomplete AArch64 composite argument".into()));
            };
            if !(1..=4).contains(&n) || !matches!(stride, 2 | 4 | 8 | 16)
                || group.iter().any(|p| p.ty.bytes() > stride || p.ty == Type::I128 || p.ty.uses_fp_regs() != ty.uses_fp_regs())
            {
                return Err(CodegenError::Abi("invalid AArch64 composite argument".into()));
            }
            // AAPCS64 stages B and C allocate the entire composite before
            // considering the next argument. Its members remain adjacent
            // in memory, even where a standalone scalar takes an 8-byte slot.
            let stack_vararg = darwin && i >= nfixed;
            let fp = ty.uses_fp_regs() && !no_fp_regs;
            let reg = if fp { &mut nsrn } else { &mut ngrn };
            if !stack_vararg && *reg + members <= 8 {
                for _ in group {
                    info.args.push(ArgLoc::Reg(if fp { fpr(*reg) } else { gpr(*reg) }));
                    *reg += 1;
                }
            } else {
                if !stack_vararg {
                    *reg = 8;
                }
                let slot_align = if darwin && !stack_vararg { stride } else { stride.max(8) };
                off = align_up(off, slot_align);
                for _ in group {
                    info.args.push(ArgLoc::Stack(off));
                    off += stride;
                }
                if !darwin || stack_vararg {
                    off = align_up(off, 8);
                }
            }
            if n > 1 {
                args.nth(n - 2);
            }
            continue;
        }
        if i >= nfixed && sig.variadic_from.is_some() && ty == Type::V128 {
            return Err(CodegenError::Unsupported("variadic v128 argument".into()));
        }
        if i >= nfixed && sig.variadic_from.is_some() && darwin {
            let (size, align) = if ty == Type::I128 { (16, 16) } else { (8, 8) };
            off = align_up(off, align);
            info.args.push(if ty == Type::I128 { ArgLoc::StackPair(off) } else { ArgLoc::Stack(off) });
            off += size;
            continue;
        }
        if purpose == ArgPurpose::StructReturn {
            info.args.push(ArgLoc::Reg(X8));
            continue;
        }
        if no_fp_regs && ty == Type::V128 {
            return Err(CodegenError::Unsupported("v128 argument of a variadic function".into()));
        }
        let fp = ty.uses_fp_regs() && !no_fp_regs;
        if ty == Type::I128 {
            // AAPCS64 starts a 16-byte-aligned argument at an even register;
            // Apple's ABI does not (clang passes `__int128` in x1:x2).
            if !darwin {
                ngrn = (ngrn + 1) & !1;
            }
            if ngrn + 2 <= 8 {
                info.args.push(ArgLoc::RegPair(gpr(ngrn), gpr(ngrn + 1)));
                ngrn += 2;
            } else {
                ngrn = 8;
                off = align_up(off, 16);
                info.args.push(ArgLoc::StackPair(off));
                off += 16;
            }
            continue;
        }
        let in_reg = if fp { nsrn < 8 } else { ngrn < 8 };
        if in_reg {
            if fp {
                info.args.push(ArgLoc::Reg(fpr(nsrn)));
                nsrn += 1;
            } else {
                info.args.push(ArgLoc::Reg(gpr(ngrn)));
                ngrn += 1;
            }
        } else {
            // 16-byte vectors: 16-byte aligned slot on both ABIs.
            let size = if darwin || ty == Type::V128 { ty.bytes() } else { 8 };
            off = align_up(off, size);
            info.args.push(ArgLoc::Stack(off));
            off += size;
        }
    }
    info.stack_size = align_up(off, 16);
    let (mut ri, mut rf) = (0u8, 0u8);
    for r in &sig.returns {
        if r.ty == Type::I128 {
            if ri + 2 > 8 {
                return Err(CodegenError::Abi("too many integer return values".into()));
            }
            info.rets.push(ArgLoc::RegPair(gpr(ri), gpr(ri + 1)));
            ri += 2;
        } else if r.ty.uses_fp_regs() {
            if rf >= 8 {
                return Err(CodegenError::Abi("more than 8 float return values".into()));
            }
            info.rets.push(ArgLoc::Reg(fpr(rf)));
            rf += 1;
        } else {
            if ri >= 8 {
                return Err(CodegenError::Abi("more than 8 integer return values".into()));
            }
            info.rets.push(ArgLoc::Reg(gpr(ri)));
            ri += 1;
        }
    }
    Ok(info)
}
