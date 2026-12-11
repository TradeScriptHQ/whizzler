//! AMD64 argument classification. Win64 allocates the first four arguments by
//! position (RCX/RDX/R8/R9 or XMM0–3) and reserves 32 bytes of home space.
//! rustc passes 1-, 2-, 4- and 8-byte C aggregates as integers, and larger
//! or odd-sized aggregates and C i128 arguments by reference.
//!
//! System V (Linux, macOS, BSDs):
//!
//! * Integer/pointer arguments in rdi, rsi, rdx, rcx, r8, r9; floats and
//!   16-byte vectors in xmm0-xmm7; the rest on the stack in 8-byte slots
//!   (16-byte aligned 16-byte slots for `i128` and `v128`).
//! * `ArgPurpose::StructReturn` is an ordinary first integer argument; the
//!   callee also returns the pointer in rax.
//! * `i128` takes two consecutive GPRs when two are left, otherwise a
//!   16-byte stack slot (the remaining GPR stays available).
//! * C-variadic calls pass arguments like fixed ones; `al` holds the number
//!   of vector registers used.
//! * Returns: integers in rax, rdx, rcx (the order LLVM uses), then r8, r9
//!   (whizzler-internal only); floats/vectors in xmm0-xmm3.
//! * Narrow (< 32-bit) integer arguments and returns with `ArgExt` are
//!   extended to 32 bits by the producer (what clang and LLVM do).

use whizzler_codegen::{CodegenError, PReg};
use whizzler_ir::{Signature, Type};
use smallvec::SmallVec;

use crate::regs::*;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ArgLoc {
    Reg(PReg),
    /// Byte offset from the stack pointer at the call.
    Stack(u32),
    /// Low half in the first register, high half in the second (i128).
    RegPair(PReg, PReg),
    RegStack(PReg, u32),
    /// 16-byte slot (i128 on the stack).
    StackPair(u32),
    /// The by-value object itself at this offset, with its unpadded size.
    StackValue { off: u32, size: u32 },
}

#[derive(Clone, Debug, Default)]
pub struct AbiInfo {
    pub args: SmallVec<[ArgLoc; 8]>,
    pub rets: SmallVec<[ArgLoc; 2]>,
    /// Bytes of stack arguments (rounded up to 16).
    pub stack_size: u32,
    pub stack_align: u32,
    /// Number of xmm registers used by arguments (`al` for variadic calls).
    pub num_xmm: u8,
}

pub const WIN_ARGS: [PReg; 4] = [RCX, RDX, R8, R9];
pub const INT_ARGS: [PReg; 6] = [RDI, RSI, RDX, RCX, R8, R9];
pub const INT_RETS: [PReg; 5] = [RAX, RDX, RCX, R8, R9];

fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

pub(crate) fn uses_win64(sig: &Signature, windows: bool) -> bool {
    windows && sig.call_conv != whizzler_ir::CallConv::SysV64
}

/// Classifies `sig` for a call; `extra_tys` are the types of variadic
/// arguments beyond the signature's parameters.
pub fn classify(sig: &Signature, extra_tys: &[Type], windows: bool) -> Result<AbiInfo, CodegenError> {
    let win64 = uses_win64(sig, windows);
    let mut info = AbiInfo::default();
    let (mut ni, mut nf, mut off) = (0usize, 0u8, 0u32);
    let tys = sig.params.iter().map(|p| p.ty).chain(extra_tys.iter().copied());
    // LLVM lowers Rust i128 into two consecutive Win64 argument positions,
    // including the r9/stack boundary. C's indirect i128 parameter is a
    // pointer here: the frontend applies rustc's FnAbi before classification.
    let mut position = 0;
    for (i, ty) in tys.enumerate() {
        if win64 {
            if sig.params.get(i).is_some_and(|p| matches!(p.purpose, whizzler_ir::ArgPurpose::ByVal { .. })) {
                return Err(CodegenError::Abi("SysV byval parameter on Win64".into()));
            }
            let loc = match (ty, position) {
                (Type::I128, 0..=2) => ArgLoc::RegPair(WIN_ARGS[position], WIN_ARGS[position + 1]),
                (Type::I128, 3) => ArgLoc::RegStack(R9, 32),
                (Type::I128, _) => ArgLoc::StackPair(8 * position as u32),
                (_, 0..=3) if ty.uses_fp_regs() && ty != Type::V128 => ArgLoc::Reg(xmm(position as u8)),
                (_, 0..=3) => ArgLoc::Reg(WIN_ARGS[position]),
                _ => ArgLoc::Stack(8 * position as u32),
            };
            info.args.push(loc);
            position += if ty == Type::I128 { 2 } else { 1 };
            continue;
        }
        if let Some(whizzler_ir::ArgPurpose::ByVal { size, align }) = sig.params.get(i).map(|p| p.purpose) {
            if ty != Type::PTR || !align.is_power_of_two() || size == 0 {
                return Err(CodegenError::Abi("invalid byval parameter".into()));
            }
            let align = align.max(8);
            off = off.checked_next_multiple_of(align).ok_or_else(|| CodegenError::Abi("byval offset too large".into()))?;
            info.args.push(ArgLoc::StackValue { off, size });
            off = off.checked_add(size).and_then(|n| n.checked_next_multiple_of(8))
                .filter(|&n| n <= i32::MAX as u32 - 16).ok_or_else(|| CodegenError::Abi("byval arguments too large".into()))?;
            info.stack_align = info.stack_align.max(align);
            continue;
        }
        if ty == Type::I128 {
            if ni + 2 <= INT_ARGS.len() {
                info.args.push(ArgLoc::RegPair(INT_ARGS[ni], INT_ARGS[ni + 1]));
                ni += 2;
            } else {
                off = align_up(off, 16);
                info.args.push(ArgLoc::StackPair(off));
                off += 16;
            }
            continue;
        }
        if ty.uses_fp_regs() {
            if nf < 8 {
                info.args.push(ArgLoc::Reg(xmm(nf)));
                nf += 1;
                continue;
            }
        } else if ni < INT_ARGS.len() {
            info.args.push(ArgLoc::Reg(INT_ARGS[ni]));
            ni += 1;
            continue;
        }
        let size = if ty == Type::V128 { 16 } else { 8 };
        off = align_up(off, size);
        info.args.push(ArgLoc::Stack(off));
        off += size;
    }
    info.stack_size = if win64 { align_up(8 * (position as u32).max(4), 16) } else { align_up(off, 16) };
    info.num_xmm = nf;
    let (mut ri, mut rf) = (0usize, 0u8);
    for r in &sig.returns {
        if r.ty == Type::I128 {
            if ri + 2 > INT_RETS.len() {
                return Err(CodegenError::Abi("too many integer return values".into()));
            }
            info.rets.push(ArgLoc::RegPair(INT_RETS[ri], INT_RETS[ri + 1]));
            ri += 2;
        } else if r.ty.uses_fp_regs() {
            if rf >= 4 {
                return Err(CodegenError::Abi("more than 4 float return values".into()));
            }
            info.rets.push(ArgLoc::Reg(xmm(rf)));
            rf += 1;
        } else {
            if ri >= INT_RETS.len() {
                return Err(CodegenError::Abi("more than 5 integer return values".into()));
            }
            info.rets.push(ArgLoc::Reg(INT_RETS[ri]));
            ri += 1;
        }
    }
    Ok(info)
}
