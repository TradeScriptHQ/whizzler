//! AArch64 register numbering and the allocator's register description.
//!
//! Physical register numbers: `0..=30` are x0-x30, `31` is the zero register
//! (XZR/WZR), `32..=63` are v0-v31, `64` is SP.

use whizzler_codegen::{PReg, PRegSet, Reg, RegEnv};

pub const XZR: PReg = PReg(31);
pub const SP: PReg = PReg(64);
pub const FP: PReg = PReg(29);
pub const LR: PReg = PReg(30);
/// Scratch registers reserved for the emitter (never allocated): x16 is the
/// parallel-move cycle breaker and general emission temp, x17 the address /
/// stack-to-stack temp. Both are also clobbered by linker veneers.
pub const X16: PReg = PReg(16);
pub const X17: PReg = PReg(17);
/// Indirect result (sret) register.
pub const X8: PReg = PReg(8);

#[inline]
pub const fn gpr(n: u8) -> PReg {
    PReg(n)
}
#[inline]
pub const fn fpr(n: u8) -> PReg {
    PReg(32 + n)
}
#[inline]
pub fn gpr_reg(n: u8) -> Reg {
    Reg::preg(gpr(n))
}
pub fn zero_reg() -> Reg {
    Reg::preg(XZR)
}
pub fn sp() -> Reg {
    Reg::preg(SP)
}

#[inline]
pub fn is_fpr(p: PReg) -> bool {
    (32..64).contains(&p.0)
}

/// Hardware register number (0-31) of a physical register.
#[inline]
pub fn hw_encoding(p: PReg) -> u32 {
    (p.0 & 31) as u32
}

/// Registers clobbered by a call (AAPCS64): x0-x17, lr, v0-v7, v16-v31
/// (v8-v15 are callee-saved in their low 64 bits only: see
/// [`partially_saved`] for 128-bit vector values), and x18 where it is an
/// ordinary temporary (`x18`) rather than the platform register.
pub fn caller_saved(x18: bool) -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for i in 0..=17 {
        s.insert(gpr(i));
    }
    if x18 {
        s.insert(gpr(18));
    }
    s.insert(LR);
    for i in (0..8).chain(16..32) {
        s.insert(fpr(i));
    }
    s
}

pub fn callee_saved() -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for i in 19..=28 {
        s.insert(gpr(i));
    }
    for i in 8..16 {
        s.insert(fpr(i));
    }
    s
}

/// v8-v15: calls preserve only their low 64 bits, so 128-bit vector values
/// never stay in them across a call.
pub fn partially_saved() -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for i in 8..16 {
        s.insert(fpr(i));
    }
    s
}

/// The allocator's registers. `x18`: the platform leaves x18 to the
/// program (Linux; Darwin, Windows and Android reserve it).
pub fn reg_env(x18: bool) -> RegEnv {
    let mut ints: Vec<PReg> = (9..=15).map(gpr).collect();
    if x18 {
        ints.push(gpr(18));
    }
    ints.push(gpr(8));
    ints.extend((0..8).rev().map(gpr));
    ints.extend((19..=28).map(gpr));
    let mut floats: Vec<PReg> = (16..32).map(fpr).collect();
    floats.extend((0..8).rev().map(fpr));
    floats.extend((8..16).map(fpr));
    RegEnv { allocatable: [ints, floats], callee_saved: callee_saved(), partially_saved: partially_saved() }
}

/// Allocatable-or-ABI register (appears as an allocator operand). x18
/// counts: where it is reserved, no instruction names it.
#[inline]
pub fn is_allocatable_preg(p: PReg) -> bool {
    p.0 < 64 && p != XZR && p != X16 && p != X17 && p != FP && p != LR
}

pub fn reg_name(p: PReg, is64: bool) -> String {
    if p == SP {
        return "sp".into();
    }
    if p == XZR {
        return if is64 { "xzr".into() } else { "wzr".into() };
    }
    if is_fpr(p) {
        format!("{}{}", if is64 { "d" } else { "s" }, p.0 - 32)
    } else {
        format!("{}{}", if is64 { "x" } else { "w" }, p.0)
    }
}
