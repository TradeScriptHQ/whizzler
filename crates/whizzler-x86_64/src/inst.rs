//! x86-64 machine instructions (before and after register allocation).
//!
//! Instructions are created with virtual registers by `lower.rs` in a
//! three-address form (`rd = rn op rm`); after allocation `visit_operands`
//! rewrites them in place and `emit.rs` turns each one into real
//! two-address x86 code: `op rd, rm` when the allocator put `rd` in `rn`'s
//! register (it is asked to, see `INST_REUSE_HINT`), `mov rd, rn; op rd, rm`
//! otherwise, going through the reserved scratch registers (r11 / xmm15)
//! when `rd` shares a register with another input. Fixed-register
//! instructions (`div`, shifts by `cl`, `cmpxchg`) name rax/rdx/rcx as
//! physical operands; the lowering surrounds them with moves.

use whizzler_codegen::{OperandKind, PRegSet, Reg, RelocTarget};

use crate::regs::*;

/// Operand size of an integer instruction.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Sz {
    B,
    W,
    L,
    Q,
}

impl Sz {
    #[inline]
    pub fn bits(self) -> u32 {
        match self {
            Sz::B => 8,
            Sz::W => 16,
            Sz::L => 32,
            Sz::Q => 64,
        }
    }
    #[inline]
    pub fn bytes(self) -> u32 {
        self.bits() / 8
    }
    pub fn from_bits(bits: u32) -> Sz {
        match bits {
            8 => Sz::B,
            16 => Sz::W,
            32 => Sz::L,
            _ => Sz::Q,
        }
    }
    /// 32-bit operations for everything narrower than 64 bits.
    pub fn op(bits: u32) -> Sz {
        if bits > 32 { Sz::Q } else { Sz::L }
    }
}

/// Scalar float size.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum FSz {
    S,
    D,
}

/// Condition codes (hardware encoding), plus two compound float conditions.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Cc {
    O = 0,
    No = 1,
    B = 2,
    Ae = 3,
    E = 4,
    Ne = 5,
    Be = 6,
    A = 7,
    S = 8,
    Ns = 9,
    P = 10,
    Np = 11,
    L = 12,
    Ge = 13,
    Le = 14,
    G = 15,
    /// After `ucomis`: equal and ordered (`ZF && !PF`).
    FEq = 16,
    /// After `ucomis`: not equal or unordered (`!ZF || PF`).
    FNe = 17,
}

impl Cc {
    pub fn invert(self) -> Cc {
        use Cc::*;
        match self {
            O => No,
            No => O,
            B => Ae,
            Ae => B,
            E => Ne,
            Ne => E,
            Be => A,
            A => Be,
            S => Ns,
            Ns => S,
            P => Np,
            Np => P,
            L => Ge,
            Ge => L,
            Le => G,
            G => Le,
            FEq => FNe,
            FNe => FEq,
        }
    }
    #[inline]
    pub fn enc(self) -> u8 {
        debug_assert!((self as u8) < 16);
        self as u8
    }
}

/// Two-operand integer ALU ops (the value is the x86 opcode group number).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum AluOp {
    Add = 0,
    Or = 1,
    /// `adc` / `sbb` also read the carry flag.
    Adc = 2,
    Sbb = 3,
    And = 4,
    Sub = 5,
    Xor = 6,
    /// `imul r, r/m` (no 8-bit form).
    Imul = 8,
}

impl AluOp {
    pub fn commutes(self) -> bool {
        !matches!(self, AluOp::Sub | AluOp::Sbb)
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum UnOp {
    Neg,
    Not,
    Bswap,
}

/// Shift ops (the value is the opcode extension).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum ShOp {
    Rol = 0,
    Ror = 1,
    Shl = 4,
    Shr = 5,
    Sar = 7,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum BitOp {
    /// Count leading zeros (`bsr`, operand width when the input is 0).
    Clz,
    /// Count trailing zeros (`bsf`, operand width when the input is 0).
    Ctz,
    ClzNonZero,
    CtzNonZero,
    Popcnt,
}

/// Load kinds (destination width / extension).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum LoadOp {
    U8,
    U16,
    U32,
    S8L,
    S8Q,
    S16L,
    S16Q,
    S32Q,
    Q64,
    F32,
    F64,
    V128,
}

impl LoadOp {
    pub fn bytes(self) -> u32 {
        match self {
            LoadOp::U8 | LoadOp::S8L | LoadOp::S8Q => 1,
            LoadOp::U16 | LoadOp::S16L | LoadOp::S16Q => 2,
            LoadOp::U32 | LoadOp::S32Q | LoadOp::F32 => 4,
            LoadOp::Q64 | LoadOp::F64 => 8,
            LoadOp::V128 => 16,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum StoreOp {
    B8,
    W16,
    L32,
    Q64,
    F32,
    F64,
    V128,
}

/// Addressing modes.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AMode {
    /// `[base + disp]`
    Base { base: Reg, disp: i32 },
    /// `[base + index << shift + disp]`
    Index { base: Reg, index: Reg, shift: u8, disp: i32 },
    /// IR stack slot + offset (slots at or beyond the function's own are
    /// the lowering's scratch slots).
    Slot { slot: u32, off: i32 },
    /// IR stack slot with a scaled register index.
    SlotIndex { slot: u32, off: i32, index: Reg, shift: u8 },
    /// Outgoing argument area: `[rsp + off]`.
    OutArg { off: i32 },
    /// Incoming stack argument: offset from the caller's rsp at the call.
    InArg { off: i32 },
}

/// An SSE opcode: mandatory prefix (0, 0x66, 0xF2, 0xF3) in the top byte,
/// opcode bytes (with their 0F / 0F38 / 0F3A escapes) below.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct SseOp(pub u32);

impl SseOp {
    pub const fn new(pfx: u8, opc: u32) -> SseOp {
        SseOp((pfx as u32) << 24 | opc)
    }
    #[inline]
    pub fn pfx(self) -> u8 {
        (self.0 >> 24) as u8
    }
    #[inline]
    pub fn opc(self) -> u32 {
        self.0 & 0xff_ffff
    }
}

#[allow(dead_code)]
pub mod sse {
    use super::SseOp;
    const fn p(opc: u32) -> SseOp {
        SseOp::new(0x66, opc)
    }
    const fn n(opc: u32) -> SseOp {
        SseOp::new(0, opc)
    }
    const fn s(opc: u32) -> SseOp {
        SseOp::new(0xF3, opc)
    }
    const fn d(opc: u32) -> SseOp {
        SseOp::new(0xF2, opc)
    }
    pub const ADDSS: SseOp = s(0x0F58);
    pub const ADDSD: SseOp = d(0x0F58);
    pub const ADDPS: SseOp = n(0x0F58);
    pub const ADDPD: SseOp = p(0x0F58);
    /// SSE3: `[d0 + d1, s0 + s1]`.
    pub const HADDPD: SseOp = p(0x0F7C);
    pub const MULSS: SseOp = s(0x0F59);
    pub const MULSD: SseOp = d(0x0F59);
    pub const MULPS: SseOp = n(0x0F59);
    pub const MULPD: SseOp = p(0x0F59);
    pub const SUBSS: SseOp = s(0x0F5C);
    pub const SUBSD: SseOp = d(0x0F5C);
    pub const SUBPS: SseOp = n(0x0F5C);
    pub const SUBPD: SseOp = p(0x0F5C);
    pub const MINSS: SseOp = s(0x0F5D);
    pub const MINSD: SseOp = d(0x0F5D);
    pub const MINPS: SseOp = n(0x0F5D);
    pub const MINPD: SseOp = p(0x0F5D);
    pub const DIVSS: SseOp = s(0x0F5E);
    pub const DIVSD: SseOp = d(0x0F5E);
    pub const DIVPS: SseOp = n(0x0F5E);
    pub const DIVPD: SseOp = p(0x0F5E);
    pub const MAXSS: SseOp = s(0x0F5F);
    pub const MAXSD: SseOp = d(0x0F5F);
    pub const MAXPS: SseOp = n(0x0F5F);
    pub const MAXPD: SseOp = p(0x0F5F);
    pub const RCPPS: SseOp = n(0x0F53);
    pub const RCPSS: SseOp = s(0x0F53);
    pub const RSQRTPS: SseOp = n(0x0F52);
    pub const RSQRTSS: SseOp = s(0x0F52);
    pub const SQRTSS: SseOp = s(0x0F51);
    pub const SQRTSD: SseOp = d(0x0F51);
    pub const SQRTPS: SseOp = n(0x0F51);
    pub const SQRTPD: SseOp = p(0x0F51);
    pub const CVTSS2SD: SseOp = s(0x0F5A);
    pub const CVTSD2SS: SseOp = d(0x0F5A);
    pub const UCOMISS: SseOp = n(0x0F2E);
    pub const UCOMISD: SseOp = p(0x0F2E);
    pub const ANDPS: SseOp = n(0x0F54);
    pub const ANDNPS: SseOp = n(0x0F55);
    pub const ORPS: SseOp = n(0x0F56);
    pub const XORPS: SseOp = n(0x0F57);
    pub const MOVAPS: SseOp = n(0x0F28);
    pub const MOVUPS: SseOp = n(0x0F10);
    pub const MOVUPS_ST: SseOp = n(0x0F11);
    pub const MOVSS: SseOp = s(0x0F10);
    pub const MOVSS_ST: SseOp = s(0x0F11);
    pub const MOVSD: SseOp = d(0x0F10);
    pub const MOVSD_ST: SseOp = d(0x0F11);
    pub const MOVLHPS: SseOp = n(0x0F16);
    pub const MOVHLPS: SseOp = n(0x0F12);
    pub const UNPCKLPS: SseOp = n(0x0F14);
    pub const UNPCKHPS: SseOp = n(0x0F15);
    pub const ROUNDPS: SseOp = p(0x0F3A08);
    pub const ROUNDPD: SseOp = p(0x0F3A09);
    pub const ROUNDSS: SseOp = p(0x0F3A0A);
    pub const ROUNDSD: SseOp = p(0x0F3A0B);
    pub const PCLMULQDQ: SseOp = p(0x0F3A44);
    // AES-NI and SHA: reached only behind run-time feature detection, like PCLMULQDQ.
    pub const AESIMC: SseOp = p(0x0F38DB);
    pub const AESENC: SseOp = p(0x0F38DC);
    pub const AESENCLAST: SseOp = p(0x0F38DD);
    pub const AESDEC: SseOp = p(0x0F38DE);
    pub const AESDECLAST: SseOp = p(0x0F38DF);
    pub const AESKEYGENASSIST: SseOp = p(0x0F3ADF);
    pub const SHA1NEXTE: SseOp = n(0x0F38C8);
    pub const SHA1MSG1: SseOp = n(0x0F38C9);
    pub const SHA1MSG2: SseOp = n(0x0F38CA);
    pub const SHA256MSG1: SseOp = n(0x0F38CC);
    pub const SHA256MSG2: SseOp = n(0x0F38CD);
    pub const SHA1RNDS4: SseOp = n(0x0F3ACC);
    pub const CMPPS: SseOp = n(0x0FC2);
    pub const CMPPD: SseOp = p(0x0FC2);
    pub const CMPSS: SseOp = s(0x0FC2);
    pub const CMPSD: SseOp = d(0x0FC2);
    pub const SHUFPS: SseOp = n(0x0FC6);
    pub const SHUFPD: SseOp = p(0x0FC6);
    pub const CVTDQ2PS: SseOp = n(0x0F5B);
    pub const CVTTPS2DQ: SseOp = s(0x0F5B);
    pub const CVTPS2DQ: SseOp = p(0x0F5B);
    pub const CVTPD2DQ: SseOp = d(0x0FE6);
    pub const CVTTPD2DQ: SseOp = p(0x0FE6);
    pub const PXOR: SseOp = p(0x0FEF);
    pub const PAND: SseOp = p(0x0FDB);
    pub const PANDN: SseOp = p(0x0FDF);
    pub const POR: SseOp = p(0x0FEB);
    pub const PADDB: SseOp = p(0x0FFC);
    pub const PADDW: SseOp = p(0x0FFD);
    pub const PADDD: SseOp = p(0x0FFE);
    pub const PADDQ: SseOp = p(0x0FD4);
    pub const PSUBB: SseOp = p(0x0FF8);
    pub const PSUBW: SseOp = p(0x0FF9);
    pub const PSUBD: SseOp = p(0x0FFA);
    pub const PSUBQ: SseOp = p(0x0FFB);
    pub const PMULLW: SseOp = p(0x0FD5);
    pub const PMULLD: SseOp = p(0x0F3840);
    pub const PMULUDQ: SseOp = p(0x0FF4);
    pub const PCMPEQB: SseOp = p(0x0F74);
    pub const PCMPEQW: SseOp = p(0x0F75);
    pub const PCMPEQD: SseOp = p(0x0F76);
    pub const PCMPEQQ: SseOp = p(0x0F3829);
    pub const PCMPGTB: SseOp = p(0x0F64);
    pub const PCMPGTW: SseOp = p(0x0F65);
    pub const PCMPGTD: SseOp = p(0x0F66);
    pub const PCMPGTQ: SseOp = p(0x0F3837);
    pub const PMINUB: SseOp = p(0x0FDA);
    pub const PMAXUB: SseOp = p(0x0FDE);
    pub const PMINSW: SseOp = p(0x0FEA);
    pub const PMAXSW: SseOp = p(0x0FEE);
    pub const PMINSB: SseOp = p(0x0F3838);
    pub const PMINSD: SseOp = p(0x0F3839);
    pub const PMINUW: SseOp = p(0x0F383A);
    pub const PMINUD: SseOp = p(0x0F383B);
    pub const PMAXSB: SseOp = p(0x0F383C);
    pub const PMAXSD: SseOp = p(0x0F383D);
    pub const PMAXUW: SseOp = p(0x0F383E);
    pub const PMAXUD: SseOp = p(0x0F383F);
    pub const PMULHW: SseOp = p(0x0FE5);
    pub const PMULHUW: SseOp = p(0x0FE4);
    pub const PSHUFB: SseOp = p(0x0F3800);
    pub const PSHUFD: SseOp = p(0x0F70);
    pub const PSHUFLW: SseOp = d(0x0F70);
    pub const PSHUFHW: SseOp = s(0x0F70);
    pub const PUNPCKLBW: SseOp = p(0x0F60);
    pub const PUNPCKLWD: SseOp = p(0x0F61);
    pub const PUNPCKLDQ: SseOp = p(0x0F62);
    pub const PUNPCKLQDQ: SseOp = p(0x0F6C);
    pub const PUNPCKHBW: SseOp = p(0x0F68);
    pub const PUNPCKHWD: SseOp = p(0x0F69);
    pub const PUNPCKHDQ: SseOp = p(0x0F6A);
    pub const PUNPCKHQDQ: SseOp = p(0x0F6D);
    pub const PSADBW: SseOp = p(0x0FF6);
    pub const PALIGNR: SseOp = p(0x0F3A0F);
    /// Shift-by-immediate groups: `/n` goes in the ModRM reg field.
    pub const PSLLW: SseOp = p(0x0FF1);
    pub const PSLLD: SseOp = p(0x0FF2);
    pub const PSLLQ: SseOp = p(0x0FF3);
    pub const PSRLW: SseOp = p(0x0FD1);
    pub const PSRLD: SseOp = p(0x0FD2);
    pub const PSRLQ: SseOp = p(0x0FD3);
    pub const PSRAW: SseOp = p(0x0FE1);
    pub const PSRAD: SseOp = p(0x0FE2);
    pub const PSHIFTW: SseOp = p(0x0F71);
    pub const PSHIFTD: SseOp = p(0x0F72);
    pub const PSHIFTQ: SseOp = p(0x0F73);
    pub const PINSRB: SseOp = p(0x0F3A20);
    pub const PINSRW: SseOp = p(0x0FC4);
    pub const PINSRD: SseOp = p(0x0F3A22);
    pub const PEXTRB: SseOp = p(0x0F3A14);
    pub const PEXTRW: SseOp = p(0x0F3A15);
    pub const PEXTRD: SseOp = p(0x0F3A16);
    pub const INSERTPS: SseOp = p(0x0F3A21);
    pub const MOVMSKPS: SseOp = n(0x0F50);
    pub const MOVMSKPD: SseOp = p(0x0F50);
    pub const PMOVMSKB: SseOp = p(0x0FD7);
}

/// Atomic read-modify-write ops implemented with a `cmpxchg` loop.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RmwOp {
    And,
    Nand,
    Or,
    Xor,
    Smin,
    Smax,
    Umin,
    Umax,
}

/// Register uses/defs/clobbers of a call or return (side table).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct CallInfo {
    pub uses: PRegSet,
    pub defs: PRegSet,
    pub clobbers: PRegSet,
    /// `mov eax, n` before a variadic call (number of vector registers).
    pub vararg_xmm: Option<u8>,
    /// A direct target whose IR declaration rules out unwinding.
    pub nounwind: bool,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MemKind {
    Copy,
    Move,
    Set,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MInst {
    // ---------------------------------------------------------- integer
    /// 64-bit register copy.
    Mov { rd: Reg, rm: Reg },
    /// Materialize an integer constant (`sz` is L or Q).
    MovImm { sz: Sz, rd: Reg, value: u64 },
    /// rd = rn op rm. `flags`: the carry/overflow flags are read afterwards
    /// (no `lea` or `neg`+`add` substitutions).
    Alu { op: AluOp, sz: Sz, flags: bool, rd: Reg, rn: Reg, rm: Reg },
    /// rd = rn op imm
    AluImm { op: AluOp, sz: Sz, flags: bool, rd: Reg, rn: Reg, imm: i32 },
    /// rd = rn op [mem]
    AluMem { op: AluOp, sz: Sz, rd: Reg, rn: Reg, mem: AMode },
    /// [mem] = [mem] op imm, optionally with a LOCK prefix.
    AluMemImm { sz: Sz, op: AluOp, mem: AMode, imm: i32, locked: bool },
    /// rd = [mem] * imm (`sz` L or Q)
    ImulMemImm { sz: Sz, rd: Reg, mem: AMode, imm: i32 },
    Cmp { sz: Sz, rn: Reg, rm: Reg },
    CmpImm { sz: Sz, rn: Reg, imm: i32 },
    /// cmp [mem], imm
    CmpMemImm { sz: Sz, mem: AMode, imm: i32 },
    /// cmp rn, [mem]
    CmpMem { sz: Sz, rn: Reg, mem: AMode },
    Test { sz: Sz, rn: Reg, rm: Reg },
    /// test [mem], rn
    TestMem { sz: Sz, rn: Reg, mem: AMode },
    TestImm { sz: Sz, rn: Reg, imm: i32 },
    TestMemImm { sz: Sz, mem: AMode, imm: i32 },
    /// CF = bit `bit` of rn. Only a carry condition may consume this test.
    BtImm { rn: Reg, bit: u8 },
    /// CF = bit rm (modulo the width) of rn. Only a carry condition may
    /// consume this test.
    Bt { sz: Sz, rn: Reg, rm: Reg },
    Un { op: UnOp, sz: Sz, rd: Reg, rn: Reg },
    /// rd = rn shifted by `cl` (rcx is an implicit use).
    Shift { op: ShOp, sz: Sz, rd: Reg, rn: Reg },
    ShiftImm { op: ShOp, sz: Sz, rd: Reg, rn: Reg, amt: u8 },
    /// SHLD/SHRD: shift rn, taking new bits from rm. None uses CL.
    DoubleShift { left: bool, sz: Sz, rd: Reg, rn: Reg, rm: Reg, amt: Option<u8> },
    /// rd = address of `mem` (`sz` L or Q).
    Lea { sz: Sz, rd: Reg, mem: AMode },
    /// Zero/sign extension of the low `from` bits into a `to`-sized register
    /// (32-bit results zero the upper half).
    Ext { signed: bool, from: Sz, to: Sz, rd: Reg, rn: Reg },
    Load { op: LoadOp, rd: Reg, mem: AMode },
    LoadSymbol { op: LoadOp, rd: Reg, target: RelocTarget, offset: i32 },
    /// `mov rd, qword ptr fs:[disp]` (the stack-protector guard of the
    /// Linux thread control block).
    LoadFs { rd: Reg, disp: i32 },
    Store { op: StoreOp, rs: Reg, mem: AMode },
    StoreImm { sz: Sz, imm: i32, mem: AMode },
    /// rd = cc ? 1 : 0 (zero-extended to 32 bits)
    Setcc { cc: Cc, rd: Reg },
    /// rd = cc ? rn : rm
    Cmov { sz: Sz, cc: Cc, rd: Reg, rn: Reg, rm: Reg },
    /// rd = cc ? rn : rm on xmm registers (a branch over a move).
    FCmov { cc: Cc, rd: Reg, rn: Reg, rm: Reg },
    /// rdx = sign of rax (`cdq`/`cqo`)
    Cqo { sz: Sz },
    /// rax = rdx:rax / rm, rdx = rdx:rax % rm
    Div { signed: bool, sz: Sz, rm: Reg },
    /// rdx:rax = rax * rm
    Mul1 { signed: bool, sz: Sz, rm: Reg },
    Bit { op: BitOp, sz: Sz, rd: Reg, rn: Reg },

    // ------------------------------------------------- SSE scalar / vector
    /// Scalar float register copy.
    FMov { rd: Reg, rn: Reg },
    /// 128-bit register copy.
    VMov { rd: Reg, rn: Reg },
    /// Scalar float constant (literal pool; `xorps` for +0).
    FConst { sz: FSz, rd: Reg, bits: u64 },
    /// 128-bit constant (literal pool; `xorps` / `pcmpeqd` for 0 / all ones).
    VConst { rd: Reg, bits: [u64; 2] },
    /// Destructive SSE op: rd = rn op rm.
    VAlu { op: SseOp, comm: bool, rd: Reg, rn: Reg, rm: Reg },
    /// Destructive SSE op with an immediate: rd = op(rn, rm, imm).
    VAluImm { op: SseOp, rd: Reg, rn: Reg, rm: Reg, imm: u8 },
    /// rd = op(rn, [mem]) (the memory operand need not be aligned only for
    /// scalar ops; packed ops are used with 16-byte aligned memory).
    VAluMem { op: SseOp, rd: Reg, rn: Reg, mem: AMode },
    /// Non-destructive: rd = op(rn).
    VUn { op: SseOp, rd: Reg, rn: Reg },
    /// Non-destructive with immediate: rd = op(rn, imm) (`pshufd`, `roundsd`).
    VUnImm { op: SseOp, rd: Reg, rn: Reg, imm: u8 },
    /// rd = rn shifted by imm (`op` is a PSHIFT group, `ext` its /n).
    VShiftImm { op: SseOp, ext: u8, rd: Reg, rn: Reg, amt: u8 },
    /// rd = rn with lane `lane` = GPR rm (`size` = log2 lane bytes).
    VInsr { size: u8, rd: Reg, rn: Reg, rm: Reg, lane: u8 },
    /// rd (GPR, zero-extended) = lane `lane` of rn.
    VExtr { size: u8, rd: Reg, rn: Reg, lane: u8 },
    /// rd (GPR) = sign-bit mask of rn (`pmovmskb`, `movmskps`, `movmskpd`).
    VMovmsk { op: SseOp, rd: Reg, rn: Reg },
    /// rd = -rn (`abs`: |rn|).
    FNegAbs { abs: bool, sz: FSz, rd: Reg, rn: Reg },
    /// rd (early def) = copysign(rn, rm)
    FCopysign { sz: FSz, rd: Reg, rn: Reg, rm: Reg },
    /// rd (early def) = Rust `min`/`max` (NaN-ignoring, -0 < +0).
    FMinMax { max: bool, sz: FSz, rd: Reg, rn: Reg, rm: Reg },
    /// rd (early def) = round half away from zero.
    FRoundAway { sz: FSz, rd: Reg, rn: Reg },
    /// `ucomiss/ucomisd rn, rm`
    FCmp { sz: FSz, rn: Reg, rm: Reg },
    /// Signed int -> float (`isz` L or Q).
    IntToF { isz: Sz, fsz: FSz, rd: Reg, rn: Reg },
    /// Unsigned 64-bit int -> float.
    U64ToF { fsz: FSz, rd: Reg, rn: Reg },
    /// Saturating float -> int (NaN -> 0); `isz` L or Q.
    FToInt { signed: bool, isz: Sz, fsz: FSz, rd: Reg, rn: Reg },
    /// Native scalar float -> signed int (`cvt{,t}{ss,sd}2si`); `isz` L or Q.
    CvtFToSi { truncate: bool, isz: Sz, fsz: FSz, rd: Reg, rn: Reg },
    /// movd/movq xmm <- gpr (`sz` L or Q); zeroes the rest of the register.
    GprToXmm { sz: Sz, rd: Reg, rn: Reg },
    /// movd/movq gpr <- xmm
    XmmToGpr { sz: Sz, rd: Reg, rn: Reg },

    // ---------------------------------------------------------- atomics
    /// `lock cmpxchg [mem], rnew`: rax = expected in, old value out.
    LockCmpxchg { sz: Sz, mem: AMode, rnew: Reg },
    /// rd = old value of [mem]; [mem] += rs (`sub`: -= rs).
    LockXadd { sz: Sz, sub: bool, rd: Reg, rs: Reg, mem: AMode },
    /// rd = old value of [mem]; [mem] = rs.
    Xchg { sz: Sz, rd: Reg, rs: Reg, mem: AMode },
    /// rax (early def) = old value of [mem]; [mem] = op(old, rs), via a
    /// `cmpxchg` loop.
    AtomicRmwLoop { op: RmwOp, sz: Sz, mem: AMode, rs: Reg },
    Mfence,
    /// Non-faulting cache hint: ModRM extension 0=NTA, 1=T0, 2=T1, 3=T2.
    Prefetch { hint: u8, mem: AMode },

    // -------------------------------------------------------- addresses
    SymbolAddr { rd: Reg, target: RelocTarget, offset: i32, got: bool },
    /// rax = address of the thread-local `target`.
    TlsAddr { target: RelocTarget, info: u32 },
    /// rd = fs:[0] + offset of ELF thread-local `target`: local exec (`lea`) or initial exec (`add`, sets flags).
    TlsExec { rd: Reg, target: RelocTarget, initial: bool },
    StackAddr { rd: Reg, slot: u32, off: i32 },

    // ---------------------------------------------------------- control
    Call { target: RelocTarget, info: u32 },
    /// An instruction with the register interface of a call (see
    /// `X86_INTRINSIC_PREFIX`): 0 = `cpuid`, 1 = `xgetbv`.
    RawCall { kind: u8, info: u32 },
    /// Inline `asm!` code `LowerCtx::asm[idx]` with the register interface of `info`.
    Asm { idx: u32, info: u32 },
    CallInd { rn: Reg, info: u32 },
    Ret { info: u32 },
    /// Epilogue, then `jmp target`: a call in tail position.
    TailCall { target: RelocTarget, info: u32 },
    Jump { target: u32 },
    /// Ends a block right after its call: the call returns to `normal`
    /// (a block holding the result moves) or unwinds to the landing pad
    /// `pad`. Emitted as a jump to `normal`; records the call site.
    /// `noreturn`: the call never returns (the normal edge is dead).
    Invoke { normal: u32, pad: u32, catch: bool, noreturn: bool },
    CondBr { cc: Cc, taken: u32, not_taken: u32 },
    /// Indirect jump through an inline table; `idx` is in range, zero
    /// extended, and dead afterwards (the instruction overwrites it).
    JumpTable { idx: Reg, start: u32, len: u32 },
    /// rd = element `idx` (zero extended, in range) of a constant array
    /// after the code: `op`-sized elements of `table_values`.
    LoadTable { op: LoadOp, rd: Reg, idx: Reg, start: u32, len: u32 },
    /// `after_noreturn`: the instruction before it is a call that never
    /// returns; no code is emitted when that call is what precedes it.
    Trap { code: u16, after_noreturn: bool },
    /// One packed AVX2 operation with the emitter's volatile YMM scratch.
    Avx2Binary { opcode: u16, lo: Reg, hi: Option<Reg>, args: [Reg; 4] },
    Avx2Mem { opcode: u16, lo: Reg, hi: Option<Reg>, left: [Reg; 2], mem: AMode },
    Avx2Mask { rd: Reg, lo: Reg, hi: Reg },
    /// Inline memcpy/memmove/memset of `len` constant bytes. For `Set`,
    /// `src` holds the byte replicated to 64 bits.
    MemInline { kind: MemKind, dst: Reg, src: Reg, len: u32 },
}

const _: () = assert!(std::mem::size_of::<MInst>() <= 40);

impl MInst {
    /// Calls `f` for each register operand, in a fixed order, skipping
    /// physical registers the allocator does not manage. A def that wants
    /// to reuse an input's register comes first, that input second.
    pub fn visit_operands(&mut self, infos: &[CallInfo], f: &mut impl FnMut(&mut Reg, OperandKind)) {
        use OperandKind::*;
        let mut v = |r: &mut Reg, k: OperandKind| {
            if r.is_virtual() || is_ra_preg(r.to_preg()) {
                f(r, k)
            }
        };
        fn amode(m: &mut AMode, v: &mut dyn FnMut(&mut Reg, OperandKind)) {
            match m {
                AMode::Base { base, .. } => v(base, Use),
                AMode::Index { base, index, .. } => {
                    v(base, Use);
                    v(index, Use)
                }
                AMode::SlotIndex { index, .. } => v(index, Use),
                AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } => {}
            }
        }
        match self {
            MInst::Mov { rd, rm } => {
                v(rd, Def);
                v(rm, Use)
            }
            MInst::MovImm { rd, .. }
            | MInst::Setcc { rd, .. }
            | MInst::FConst { rd, .. }
            | MInst::VConst { rd, .. }
            | MInst::LoadSymbol { rd, .. }
            | MInst::LoadFs { rd, .. }
            | MInst::SymbolAddr { rd, .. }
            | MInst::TlsExec { rd, .. }
            | MInst::StackAddr { rd, .. } => v(rd, Def),
            MInst::Alu { rd, rn, rm, .. } | MInst::Cmov { rd, rn, rm, .. } | MInst::FCmov { rd, rn, rm, .. } | MInst::VAlu { rd, rn, rm, .. } | MInst::VAluImm { rd, rn, rm, .. } | MInst::VInsr { rd, rn, rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::AluImm { rd, rn, .. }
            | MInst::Un { rd, rn, .. }
            | MInst::ShiftImm { rd, rn, .. }
            | MInst::Ext { rd, rn, .. }
            | MInst::Bit { rd, rn, .. }
            | MInst::FMov { rd, rn }
            | MInst::VMov { rd, rn }
            | MInst::VUn { rd, rn, .. }
            | MInst::VUnImm { rd, rn, .. }
            | MInst::VShiftImm { rd, rn, .. }
            | MInst::VExtr { rd, rn, .. }
            | MInst::VMovmsk { rd, rn, .. }
            | MInst::FNegAbs { rd, rn, .. }
            | MInst::IntToF { rd, rn, .. }
            | MInst::U64ToF { rd, rn, .. }
            | MInst::FToInt { rd, rn, .. }
            | MInst::CvtFToSi { rd, rn, .. }
            | MInst::GprToXmm { rd, rn, .. }
            | MInst::XmmToGpr { rd, rn, .. } => {
                v(rd, Def);
                v(rn, Use)
            }
            MInst::AluMem { rd, rn, mem, .. } | MInst::VAluMem { rd, rn, mem, .. } => {
                v(rd, Def);
                v(rn, Use);
                amode(mem, &mut v)
            }
            MInst::Cmp { rn, rm, .. } | MInst::Test { rn, rm, .. } | MInst::Bt { rn, rm, .. } | MInst::FCmp { rn, rm, .. } => {
                v(rn, Use);
                v(rm, Use)
            }
            MInst::CmpImm { rn, .. } | MInst::TestImm { rn, .. } | MInst::BtImm { rn, .. } => v(rn, Use),
            MInst::AluMemImm { mem, .. } | MInst::TestMemImm { mem, .. } | MInst::CmpMemImm { mem, .. } | MInst::StoreImm { mem, .. } | MInst::Prefetch { mem, .. } => amode(mem, &mut v),
            MInst::CmpMem { rn, mem, .. } | MInst::TestMem { rn, mem, .. } => {
                v(rn, Use);
                amode(mem, &mut v)
            }
            MInst::Shift { rd, rn, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(&mut rr(RCX), Use)
            }
            MInst::DoubleShift { rd, rn, rm, amt, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use);
                if amt.is_none() { v(&mut rr(RCX), Use); }
            }
            MInst::Lea { rd, mem, .. } | MInst::ImulMemImm { rd, mem, .. } | MInst::Load { rd, mem, .. } => {
                v(rd, Def);
                amode(mem, &mut v)
            }
            MInst::Store { rs, mem, .. } => {
                v(rs, Use);
                amode(mem, &mut v)
            }
            MInst::Cqo { .. } => {
                v(&mut rr(RAX), Use);
                v(&mut rr(RDX), Def)
            }
            MInst::Div { rm, .. } => {
                v(&mut rr(RAX), Use);
                v(&mut rr(RDX), Use);
                v(rm, Use);
                v(&mut rr(RAX), Def);
                v(&mut rr(RDX), Def)
            }
            MInst::Mul1 { rm, .. } => {
                v(&mut rr(RAX), Use);
                v(rm, Use);
                v(&mut rr(RAX), Def);
                v(&mut rr(RDX), Def)
            }
            MInst::FCopysign { rd, rn, rm, .. } | MInst::FMinMax { rd, rn, rm, .. } => {
                v(rd, EarlyDef);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::FRoundAway { rd, rn, .. } => {
                v(rd, EarlyDef);
                v(rn, Use)
            }
            MInst::LockCmpxchg { mem, rnew, .. } => {
                v(&mut rr(RAX), Use);
                amode(mem, &mut v);
                v(rnew, Use);
                v(&mut rr(RAX), Def)
            }
            MInst::LockXadd { rd, rs, mem, .. } | MInst::Xchg { rd, rs, mem, .. } => {
                v(rd, Def);
                v(rs, Use);
                amode(mem, &mut v)
            }
            MInst::AtomicRmwLoop { mem, rs, .. } => {
                v(&mut rr(RAX), EarlyDef);
                amode(mem, &mut v);
                v(rs, Use)
            }
            MInst::Mfence | MInst::Jump { .. } | MInst::Invoke { .. } | MInst::Trap { .. } | MInst::CondBr { .. } => {}
            MInst::Call { info, .. }
            | MInst::RawCall { info, .. }
            | MInst::Asm { info, .. }
            | MInst::TlsAddr { info, .. }
            | MInst::Ret { info }
            | MInst::TailCall { info, .. } => {
                let ci = infos[*info as usize];
                for p in ci.uses.iter() {
                    v(&mut Reg::preg(p), Use)
                }
                for p in ci.defs.iter() {
                    v(&mut Reg::preg(p), Def)
                }
            }
            MInst::CallInd { rn, info } => {
                v(rn, Use);
                let ci = infos[*info as usize];
                for p in ci.uses.iter() {
                    v(&mut Reg::preg(p), Use)
                }
                for p in ci.defs.iter() {
                    v(&mut Reg::preg(p), Def)
                }
            }
            MInst::JumpTable { idx, .. } => v(idx, Use),
            MInst::LoadTable { rd, idx, .. } => {
                v(rd, Def);
                v(idx, Use)
            }
            MInst::Avx2Binary { lo, hi, args, .. } => {
                v(lo, Def);
                if let Some(hi) = hi { v(hi, Def); }
                for reg in args { v(reg, Use); }
            }
            MInst::Avx2Mem { lo, hi, left, mem, .. } => {
                v(lo, Def);
                if let Some(hi) = hi { v(hi, Def); }
                for reg in left { v(reg, Use); }
                amode(mem, &mut v);
            }
            MInst::Avx2Mask { rd, lo, hi } => { v(rd, Def); v(lo, Use); v(hi, Use); }
            MInst::MemInline { dst, src, .. } => {
                v(dst, Use);
                v(src, Use)
            }
        }
    }

    pub fn is_move(&self) -> bool {
        self.copy_regs().is_some()
    }

    pub(crate) fn copy_regs(&self) -> Option<(Reg, Reg)> {
        match *self {
            MInst::Mov { rd, rm } => Some((rd, rm)),
            MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => Some((rd, rn)),
            _ => None,
        }
    }

    /// Two-address instruction: the def (first operand) should share the
    /// register of the first input (second operand).
    pub fn wants_reuse(&self) -> bool {
        matches!(
            self,
            MInst::Alu { .. }
                | MInst::AluImm { .. }
                | MInst::AluMem { .. }
                | MInst::Un { .. }
                | MInst::Shift { .. }
                | MInst::ShiftImm { .. }
                | MInst::DoubleShift { .. }
                | MInst::Cmov { .. }
                | MInst::FCmov { .. }
                | MInst::VAlu { .. }
                | MInst::VAluImm { .. }
                | MInst::VAluMem { .. }
                | MInst::VShiftImm { .. }
                | MInst::VInsr { .. }
                | MInst::FNegAbs { .. }
        )
    }

    /// With [`MInst::wants_reuse`]: `rd` may take `rm`'s register as well
    /// as `rn`'s, because the emitter then swaps the inputs (`op rd, rn`).
    pub fn reuse_commutes(&self) -> bool {
        match self {
            MInst::Alu { op, .. } => op.commutes(),
            MInst::VAlu { comm, .. } => *comm,
            // `cmov` inverts its condition when `rd` holds `rn`.
            MInst::Cmov { cc, .. } => !matches!(cc, Cc::FEq | Cc::FNe),
            _ => false,
        }
    }

    pub fn clobbers(&self, infos: &[CallInfo]) -> Option<PRegSet> {
        match self {
            MInst::Call { info, .. } | MInst::RawCall { info, .. } | MInst::Asm { info, .. } | MInst::CallInd { info, .. } | MInst::TlsAddr { info, .. } => {
                Some(infos[*info as usize].clobbers)
            }
            _ => None,
        }
    }

    /// Reads the condition flags set by an earlier instruction.
    pub fn reads_flags(&self) -> bool {
        matches!(
            self,
            MInst::Setcc { .. }
                | MInst::Cmov { .. }
                | MInst::FCmov { .. }
                | MInst::CondBr { .. }
                | MInst::Alu { op: AluOp::Adc | AluOp::Sbb, .. }
                | MInst::AluImm { op: AluOp::Adc | AluOp::Sbb, .. }
        )
    }

    /// Leaves the condition flags untouched (so a flag-setting instruction
    /// before it still reaches a reader after it).
    pub fn keeps_flags(&self) -> bool {
        // The compound float predicate combines two SETcc bytes with AND/OR.
        if matches!(self, MInst::Setcc { cc: Cc::FEq | Cc::FNe, .. }) {
            return false;
        }
        matches!(
            self,
            MInst::Mov { .. }
                | MInst::MovImm { .. }
                | MInst::Lea { .. }
                | MInst::Ext { .. }
                | MInst::LoadSymbol { .. }
                | MInst::LoadFs { .. }
                | MInst::LoadTable { .. }
                | MInst::Load { .. }
                | MInst::Store { .. }
                | MInst::StoreImm { .. }
                | MInst::Prefetch { .. }
                | MInst::Setcc { .. }
                | MInst::Cmov { .. }
                | MInst::FCmov { .. }
                | MInst::FMov { .. }
                | MInst::VMov { .. }
                | MInst::FConst { .. }
                | MInst::VConst { .. }
                | MInst::SymbolAddr { .. }
                | MInst::TlsExec { initial: false, .. }
                | MInst::StackAddr { .. }
                | MInst::GprToXmm { .. }
                | MInst::XmmToGpr { .. }
        )
    }
}
