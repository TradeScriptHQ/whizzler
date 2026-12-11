//! x86-64 instruction encoding primitives: legacy prefix, REX, opcode,
//! ModRM, SIB, displacement, immediate.
//!
//! Registers are hardware numbers (0-15). An opcode is a `u32` holding its
//! bytes big-endian with the escapes included: `0x89`, `0x0FAF`, `0x0F3840`.

/// "No register" marker for [`Mem::base`] (RIP-relative) and [`Mem::index`].
pub const NONE: u8 = 0xff;

/// A memory operand `[base + index << shift + disp]`; `base == NONE` is
/// `[rip + disp32]`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Mem {
    pub base: u8,
    pub index: u8,
    pub shift: u8,
    pub disp: i32,
}

impl Mem {
    #[inline]
    pub fn base(base: u8, disp: i32) -> Mem {
        Mem { base, index: NONE, shift: 0, disp }
    }
    #[inline]
    pub fn rip() -> Mem {
        Mem { base: NONE, index: NONE, shift: 0, disp: 0 }
    }
    pub fn uses(&self, r: u8) -> bool {
        self.base == r || self.index == r
    }
}

#[inline]
fn emit_opcode(code: &mut Vec<u8>, opc: u32) {
    if opc > 0xffff {
        code.push((opc >> 16) as u8);
    }
    if opc > 0xff {
        code.push((opc >> 8) as u8);
    }
    code.push(opc as u8);
}

/// Register-register form: ModRM.reg = `reg`, ModRM.rm = `rm`. `pfx` is a
/// mandatory/operand-size prefix (0 for none), `w` is REX.W. `byte` forces
/// a REX prefix when an operand is one of spl/bpl/sil/dil: bit 0 says
/// `reg` is a byte register, bit 1 says `rm` is.
pub fn encode_rr(code: &mut Vec<u8>, pfx: u8, w: bool, opc: u32, reg: u8, rm: u8, byte: u8) {
    if pfx != 0 {
        code.push(pfx);
    }
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | (rm >> 3);
    let force = (byte & 1 != 0 && (4..8).contains(&reg)) || (byte & 2 != 0 && (4..8).contains(&rm));
    if rex != 0x40 || force {
        code.push(rex);
    }
    emit_opcode(code, opc);
    code.push(0xC0 | (reg & 7) << 3 | (rm & 7));
}

/// Register-memory form: ModRM.reg = `reg`, r/m = `m`. Returns the offset
/// of the 32-bit displacement for RIP-relative operands (to be patched or
/// relocated), 0 otherwise. `byte`: `reg` is a byte register.
pub fn encode_rm(code: &mut Vec<u8>, pfx: u8, w: bool, opc: u32, reg: u8, m: Mem, byte: bool) -> usize {
    if pfx != 0 {
        code.push(pfx);
    }
    let (b, x) = (if m.base == NONE { 0 } else { m.base >> 3 }, if m.index == NONE { 0 } else { m.index >> 3 });
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | x << 1 | b;
    if rex != 0x40 || (byte && (4..8).contains(&reg)) {
        code.push(rex);
    }
    emit_opcode(code, opc);
    modrm_mem(code, reg, m)
}

fn modrm_mem(code: &mut Vec<u8>, reg: u8, m: Mem) -> usize {
    let r = (reg & 7) << 3;
    if m.base == NONE {
        code.push(r | 5);
        let at = code.len();
        code.extend_from_slice(&m.disp.to_le_bytes());
        return at;
    }
    let base = m.base & 7;
    let md = if m.disp == 0 && base != 5 {
        0
    } else if (-128..=127).contains(&m.disp) {
        1
    } else {
        2
    };
    if m.index != NONE || base == 4 {
        debug_assert!(m.index != 4, "rsp cannot be an index register");
        code.push(md << 6 | r | 4);
        let idx = if m.index == NONE { 4 } else { m.index & 7 };
        code.push(m.shift << 6 | idx << 3 | base);
    } else {
        code.push(md << 6 | r | base);
    }
    match md {
        1 => code.push(m.disp as u8),
        2 => code.extend_from_slice(&m.disp.to_le_bytes()),
        _ => {}
    }
    0
}

/// Packed 256-bit VEX register form. The high byte of `op` selects
/// the opcode map. A reserved vvvv field is encoded by passing zero.
pub fn vex256_rr(code: &mut Vec<u8>, op: u16, prefix: u8, reg: u8, first: u8, rm: u8) {
    vex256_prefix(code, op, prefix, reg, first, rm, 0);
    code.push(0xc0 | (reg & 7) << 3 | (rm & 7));
}

pub fn vex256_rm(code: &mut Vec<u8>, op: u16, reg: u8, first: u8, mem: Mem) {
    let index = if mem.index == NONE { 0 } else { mem.index };
    vex256_prefix(code, op, 1, reg, first, mem.base, index);
    modrm_mem(code, reg, mem);
}

fn vex256_prefix(code: &mut Vec<u8>, op: u16, pp: u8, reg: u8, first: u8, rm: u8, index: u8) {
    let map = (op >> 8) as u8;
    let r = (!reg & 8) << 4;
    let bits = (!first & 15) << 3 | 4 | pp;
    if map == 1 && rm < 8 && index < 8 {
        code.extend_from_slice(&[0xc5, r | bits]);
    } else {
        code.extend_from_slice(&[0xc4, r | ((!index & 8) << 3) | ((!rm & 8) << 2) | map, bits]);
    }
    code.push(op as u8);
}

/// `[index << shift + disp32]` without a base register (for `lea`).
pub fn rm_index_only(code: &mut Vec<u8>, w: bool, opc: u32, reg: u8, index: u8, shift: u8, disp: i32) {
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | (index >> 3) << 1;
    if rex != 0x40 {
        code.push(rex);
    }
    emit_opcode(code, opc);
    code.push((reg & 7) << 3 | 4);
    code.push(shift << 6 | (index & 7) << 3 | 5);
    code.extend_from_slice(&disp.to_le_bytes());
}

#[inline]
pub fn emit_imm8(code: &mut Vec<u8>, v: i32) {
    code.push(v as u8);
}
#[inline]
pub fn emit_imm16(code: &mut Vec<u8>, v: i32) {
    code.extend_from_slice(&(v as u16).to_le_bytes());
}
#[inline]
pub fn emit_imm32(code: &mut Vec<u8>, v: i32) {
    code.extend_from_slice(&v.to_le_bytes());
}
#[inline]
pub fn emit_imm64(code: &mut Vec<u8>, v: u64) {
    code.extend_from_slice(&v.to_le_bytes());
}

/// Opcode with the register in its low 3 bits (`push`, `pop`, `mov r, imm`,
/// `bswap`).
pub fn op_plus_reg(code: &mut Vec<u8>, w: bool, opc: u32, reg: u8) {
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3);
    if rex != 0x40 {
        code.push(rex);
    }
    emit_opcode(code, opc + (reg & 7) as u32);
}
