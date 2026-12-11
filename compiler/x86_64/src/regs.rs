//! x86-64 register numbering and the allocator's register description.
//!
//! Physical register numbers: `0..=15` are the GPRs in hardware encoding
//! order (rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8-r15), `16..=31` are
//! xmm0-xmm15.

use whizzler_codegen::{PReg, PRegSet, Reg, RegEnv};

pub const RAX: PReg = PReg(0);
pub const RCX: PReg = PReg(1);
pub const RDX: PReg = PReg(2);
pub const RBX: PReg = PReg(3);
pub const RSP: PReg = PReg(4);
pub const RBP: PReg = PReg(5);
pub const RSI: PReg = PReg(6);
pub const RDI: PReg = PReg(7);
pub const R8: PReg = PReg(8);
pub const R9: PReg = PReg(9);
pub const R10: PReg = PReg(10);
/// Integer scratch register reserved for the emitter (never allocated):
/// parallel-move cycles, two-address fix-ups, pseudo-instruction temps.
pub const R11: PReg = PReg(11);
pub const R12: PReg = PReg(12);
pub const R13: PReg = PReg(13);
pub const R14: PReg = PReg(14);
pub const R15: PReg = PReg(15);
/// SSE scratch register reserved for the emitter (never allocated).
pub const XMM15: PReg = PReg(31);

#[inline]
pub const fn xmm(n: u8) -> PReg {
    PReg(16 + n)
}
#[inline]
pub fn preg_to_reg(p: PReg) -> Reg {
    Reg::preg(p)
}
#[inline]
pub fn is_xmm(p: PReg) -> bool {
    p.0 >= 16
}
/// Hardware register number (0-15).
#[inline]
pub fn hw_encoding(p: PReg) -> u8 {
    p.0 & 15
}

/// Registers a System V call may clobber.
pub fn caller_saved() -> PRegSet {
    call_clobbers(false)
}

/// Volatile GPRs and XMM registers of the selected ABI.
pub(crate) fn call_clobbers(win64: bool) -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for p in [RAX, RCX, RDX, R8, R9, R10, R11] {
        s.insert(p);
    }
    if !win64 {
        s.insert(RSI);
        s.insert(RDI);
    }
    for i in 0..if win64 { 6 } else { 16 } {
        s.insert(xmm(i));
    }
    s
}

/// Callee-saved GPRs in push order (rbp is the frame pointer).
pub const CALLEE_SAVED: [PReg; 5] = [RBX, R12, R13, R14, R15];

pub(crate) fn saved_gprs(win64: bool) -> &'static [PReg] {
    if win64 { &[RBX, R12, R13, R14, R15, RSI, RDI] } else { &CALLEE_SAVED }
}

pub fn callee_saved() -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for p in CALLEE_SAVED {
        s.insert(p);
    }
    s
}

pub fn reg_env() -> RegEnv {
    let ints = vec![RAX, RCX, RDX, RSI, RDI, R8, R9, R10, RBX, R14, R15, R12, R13];
    let mut floats: Vec<PReg> = (0..8).rev().map(xmm).collect();
    floats.extend((8..15).map(xmm));
    RegEnv { allocatable: [ints, floats], callee_saved: callee_saved(), partially_saved: PRegSet::EMPTY }
}

/// Allocatable-or-ABI register (appears as an allocator operand).
#[inline]
pub fn is_allocatable_preg(p: PReg) -> bool {
    p.0 < 32 && p != RSP && p != RBP && p != R11 && p != XMM15
}
