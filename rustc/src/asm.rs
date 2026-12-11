//! Inline assembly on aarch64: a small assembler for straight-line templates.
//!
//! Each instruction of the template becomes a call to
//! `__whizzler_a64_raw_<encoding>_<fields>_<types>`, which the aarch64 backend
//! replaces by that one instruction (`whizzler_aarch64::A64_INTRINSIC_PREFIX`):
//! `<encoding>` is the instruction word with its register fields zero, and
//! `<fields>` names the field of each result (upper case) and argument
//! (lower case): `d` bits 0-4, `n` 5-9, `a` 10-14, `m` 16-20; a last
//! argument `t` is the old value of the first result's register, for
//! instructions that update it in place (`fcvtn2`).
//!
//! The operands of the `asm!` block are threaded through the instructions
//! as values: an instruction reads the current value of the operands it
//! uses and defines a new value for the ones it writes. That is what the
//! template computes as long as it is straight-line code; the register
//! allocator then picks the registers per instruction. Flags set by one
//! instruction and read by the next survive because the calls are adjacent
//! and the backend treats a raw instruction as clobbering the flags.
//!
//! Supported: scalar floating point arithmetic and conversions (`fsqrt`,
//! `fmadd`, `frintn`, `fcvt`, ...), integer arithmetic and logic on
//! registers and bitmask immediates, compares and conditional selects,
//! `mrs`/`msr`, barriers and hints, loads/stores through a base register,
//! and a few vector instructions (bitwise, compares, `shrn`, `fcvtl`,
//! `fcvtn`). Everything else (labels and branches, explicit registers,
//! exclusive load/store loops, directives) goes out of line, to the system
//! assembler: see [`codegen_out_of_line`], [`codegen_global_asm`] for
//! `global_asm!` and [`codegen_naked_fn`] for naked functions.

use whizzler_ir::{InstData, Type, Value};
use rustc_abi::BackendRepr;
use rustc_ast::InlineAsmTemplatePiece;
use rustc_middle::mir::InlineAsmOperand;
use rustc_target::asm::{AArch64InlineAsmRegClass, InlineAsmRegClass, InlineAsmRegOrRegClass};

use crate::base::{FunctionCx, codegen_operand, codegen_place};
use crate::place::{CPlace, CValue};

#[derive(Clone, Copy, PartialEq)]
enum Class {
    /// `reg`: x0-x30.
    Gpr,
    /// `vreg`: v0-v31.
    Vreg,
}

/// One operand of the `asm!` block.
enum Slot<'tcx> {
    Reg {
        /// Type the value travels in: i32/i64 in general registers,
        /// f32/f64/v128 in vector registers.
        carrier: Type,
        /// Current value (`None`: an output nothing has written yet).
        value: Option<Value>,
        out: Option<CPlace<'tcx>>,
    },
    Ignored,
}

/// One parsed operand of an instruction.
#[derive(Debug)]
enum Arg {
    /// `{op:modifier}suffix`
    Reg { op: usize, modifier: Option<char>, suffix: String },
    Imm(i64),
    /// `[{op}]`
    Mem(usize),
    Name(String),
}

/// An assembled instruction: the word and the operands in its fields.
struct Enc {
    word: u32,
    defs: Vec<(char, usize)>,
    uses: Vec<(char, usize)>,
}

const PH_OPEN: char = '\u{1}';
const PH_CLOSE: char = '\u{2}';

/// Translates the block if every instruction is supported. Returns false,
/// having emitted nothing that matters, to let the caller handle it.
pub(crate) fn try_codegen_aarch64<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    template: &[InlineAsmTemplatePiece],
    operands: &[InlineAsmOperand<'tcx>],
) -> bool {
    // Template text with placeholders marked, comments removed.
    let mut text = String::new();
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => text.push_str(s),
            InlineAsmTemplatePiece::Placeholder { operand_idx, modifier, .. } => {
                text.push(PH_OPEN);
                text.push_str(&operand_idx.to_string());
                text.push(':');
                if let Some(m) = modifier {
                    text.push(*m);
                }
                text.push(PH_CLOSE);
            }
        }
    }
    // Like LLVM's assemblers: on Darwin `;` starts a comment and `%%`
    // separates statements; elsewhere `;` separates them.
    let darwin = fx.tcx.sess.target.is_like_darwin;
    let text = strip_comments(&text, darwin);
    let text = if darwin { text.replace("%%", "\n") } else { text.replace(';', "\n") };
    let statements: Vec<&str> = text.split('\n').map(str::trim).filter(|s| !s.is_empty()).collect();
    if statements.is_empty() {
        return false;
    }
    // Operand classes and constants (no code yet).
    let mut kinds: Vec<Option<(Class, bool)>> = Vec::new(); // (class, is constant)
    let mut consts: Vec<Option<i64>> = Vec::new();
    for op in operands {
        let class = |reg: &InlineAsmRegOrRegClass| match reg {
            InlineAsmRegOrRegClass::RegClass(InlineAsmRegClass::AArch64(AArch64InlineAsmRegClass::reg)) => Some(Class::Gpr),
            InlineAsmRegOrRegClass::RegClass(InlineAsmRegClass::AArch64(
                AArch64InlineAsmRegClass::vreg | AArch64InlineAsmRegClass::vreg_low16,
            )) => Some(Class::Vreg),
            _ => None,
        };
        let (kind, c) = match op {
            // An explicit register: no placeholder can name it and none of
            // the supported instructions uses a register implicitly, so an
            // input or a clobber is just dropped (objc2's marker pins a
            // value to x0). An output would need the register's value.
            InlineAsmOperand::In { reg: InlineAsmRegOrRegClass::Reg(_), .. }
            | InlineAsmOperand::Out { reg: InlineAsmRegOrRegClass::Reg(_), place: None, .. }
            | InlineAsmOperand::InOut { reg: InlineAsmRegOrRegClass::Reg(_), out_place: None, .. } => (None, None),
            InlineAsmOperand::In { reg, .. } | InlineAsmOperand::Out { reg, .. } | InlineAsmOperand::InOut { reg, .. } => {
                let Some(c) = class(reg) else { return false };
                (Some((c, false)), None)
            }
            InlineAsmOperand::Const { value } => {
                let v = crate::constant::codegen_constant_operand(fx, value);
                if !v.layout().backend_repr.is_scalar() {
                    return false;
                }
                let v = v.load_scalar(fx);
                let Some(&InstData::Iconst { imm, .. }) = fx.bcx.func.value_inst_data(v) else { return false };
                (Some((Class::Gpr, true)), Some(const_operand_value(fx, value, imm) as i64))
            }
            InlineAsmOperand::SymFn { .. } | InlineAsmOperand::SymStatic { .. } | InlineAsmOperand::Label { .. } => return false,
        };
        kinds.push(kind);
        consts.push(c);
    }
    let class_of = |op: usize| kinds.get(op).copied().flatten().filter(|k| !k.1).map(|k| k.0);
    // Assemble everything first: nothing is emitted for a block with an
    // unsupported instruction.
    let mut encs = Vec::new();
    for st in &statements {
        let (mn, rest) = st.split_once(char::is_whitespace).unwrap_or((st, ""));
        let mut args = Vec::new();
        for a in split_operands(rest) {
            let Some(arg) = parse_arg(a, &consts) else { return false };
            args.push(arg);
        }
        let Some(enc) = assemble(&mn.to_ascii_lowercase(), &args, &class_of) else { return false };
        encs.push(enc);
    }
    // Operand values.
    let mut slots: Vec<Slot<'tcx>> = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let slot = match op {
            _ if kinds[i].is_none() => Slot::Ignored,
            InlineAsmOperand::Const { .. } => Slot::Ignored,
            InlineAsmOperand::In { value, .. } => {
                let v = codegen_operand(fx, value);
                let Some((carrier, v)) = to_carrier(fx, v, class_of(i).unwrap()) else { return false };
                Slot::Reg { carrier, value: Some(v), out: None }
            }
            InlineAsmOperand::InOut { in_value, out_place, .. } => {
                let v = codegen_operand(fx, in_value);
                let Some((carrier, v)) = to_carrier(fx, v, class_of(i).unwrap()) else { return false };
                let out = out_place.map(|p| codegen_place(fx, p));
                Slot::Reg { carrier, value: Some(v), out }
            }
            InlineAsmOperand::Out { place, .. } => {
                let class = class_of(i).unwrap();
                let out = place.map(|p| codegen_place(fx, p));
                let carrier = match &out {
                    Some(p) => match carrier_of(fx, p.layout(), class) {
                        Some(c) => c,
                        None => return false,
                    },
                    None if class == Class::Gpr => Type::I64,
                    None => Type::V128,
                };
                Slot::Reg { carrier, value: None, out }
            }
            _ => unreachable!(),
        };
        slots.push(slot);
    }
    // One call per instruction.
    for enc in encs {
        let mut fields = String::new();
        let mut types = String::new();
        let (mut params, mut rets, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for &(f, op) in &enc.defs {
            let Slot::Reg { carrier, .. } = slots[op] else { unreachable!() };
            fields.push(f.to_ascii_uppercase());
            types.push_str(&carrier.to_string());
            rets.push(carrier);
        }
        for &(f, op) in &enc.uses {
            let Slot::Reg { carrier, value, .. } = slots[op] else { unreachable!() };
            let v = match value {
                Some(v) => v,
                // Reading an output before writing it: any value will do.
                None => emit_zero_const(fx, carrier),
            };
            fields.push(f);
            types.push_str(&carrier.to_string());
            params.push(carrier);
            vals.push(v);
        }
        let name = format!("__whizzler_a64_raw_{:08x}_{fields}_{types}", enc.word);
        let results = fx.lib_call(&name, &params, &rets, &vals);
        for (&(_, op), r) in enc.defs.iter().zip(results) {
            let Slot::Reg { value, .. } = &mut slots[op] else { unreachable!() };
            *value = Some(r);
        }
    }
    // Outputs.
    for slot in slots {
        let Slot::Reg { carrier, value, out: Some(place), .. } = slot else { continue };
        let v = match value {
            Some(v) => v,
            None => emit_zero_const(fx, carrier),
        };
        let v = from_carrier(fx, v, place.layout());
        place.write_cvalue(fx, CValue::by_val(v, place.layout()));
    }
    true
}

/// A `const` operand's value as rustc writes it: at its type's width and signedness (`-1i8` is `-1`, not `255`, and
/// `u64::MAX` is not `-1`), from the constant's bits as the IR holds them.
pub(crate) fn const_operand_value<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, value: &rustc_middle::mir::ConstOperand<'tcx>, imm: i64) -> i128 {
    let ty = fx.monomorphize(value.const_.ty());
    let shift = 64 - fx.layout_of(ty).size.bits().clamp(1, 64) as u32;
    if ty.is_signed() { (((imm as u64) << shift) as i64 >> shift) as i128 } else { (((imm as u64) << shift) >> shift) as i128 }
}

fn strip_comments(text: &str, semicolon: bool) -> String {
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("/*") {
            rest = r.find("*/").map_or("", |e| &r[e + 2..]);
            out.push(' ');
        } else if rest.starts_with("//") || (semicolon && rest.starts_with(';')) {
            rest = rest.find('\n').map_or("", |e| &rest[e..]);
        } else {
            let c = rest.chars().next().unwrap();
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// Splits at commas outside brackets.
fn split_operands(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0, 0);
    for (i, c) in s.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = s[start..].trim();
    if !last.is_empty() || !out.is_empty() {
        out.push(last);
    }
    out
}

fn parse_int(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, s) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    // Up to 64 bits, kept as their two's complement value.
    let v = match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16).ok()?,
        None => s.parse::<u64>().ok()?,
    } as i64;
    Some(if neg { v.wrapping_neg() } else { v })
}

fn parse_arg(s: &str, consts: &[Option<i64>]) -> Option<Arg> {
    let placeholder = |s: &str| -> Option<(usize, Option<char>, String)> {
        let body = s.strip_prefix(PH_OPEN)?;
        let (inner, suffix) = body.split_once(PH_CLOSE)?;
        let (idx, modifier) = inner.split_once(':')?;
        Some((idx.parse().ok()?, modifier.chars().next(), suffix.trim().to_ascii_lowercase()))
    };
    let s = s.trim();
    if let Some(inner) = s.strip_prefix('[') {
        let (op, modifier, suffix) = placeholder(inner.strip_suffix(']')?.trim())?;
        return (suffix.is_empty() && matches!(modifier, None | Some('x')) && consts.get(op)?.is_none()).then_some(Arg::Mem(op));
    }
    let imm = s.strip_prefix('#').unwrap_or(s).trim();
    if let Some((op, modifier, suffix)) = placeholder(imm) {
        return match consts.get(op)? {
            Some(c) => suffix.is_empty().then_some(Arg::Imm(*c)),
            None if imm.len() == s.len() => Some(Arg::Reg { op, modifier, suffix }),
            None => None,
        };
    }
    if let Some(v) = parse_int(imm) {
        return Some(Arg::Imm(v));
    }
    let name = s.to_ascii_lowercase();
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')).then_some(Arg::Name(name))
}

fn cond_code(name: &str) -> Option<u32> {
    Some(match name {
        "eq" => 0,
        "ne" => 1,
        "cs" | "hs" => 2,
        "cc" | "lo" => 3,
        "mi" => 4,
        "pl" => 5,
        "vs" => 6,
        "vc" => 7,
        "hi" => 8,
        "ls" => 9,
        "ge" => 10,
        "lt" => 11,
        "gt" => 12,
        "le" => 13,
        "al" => 14,
        _ => return None,
    })
}

/// `(op0 - 2) : op1 : CRn : CRm : op2` of a system register.
fn sysreg(name: &str) -> Option<u32> {
    let enc = |op0: u32, op1: u32, crn: u32, crm: u32, op2: u32| ((op0 - 2) << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2;
    Some(match name {
        "nzcv" => enc(3, 3, 4, 2, 0),
        "daif" => enc(3, 3, 4, 2, 1),
        "dit" => enc(3, 3, 4, 2, 5),
        "fpcr" => enc(3, 3, 4, 4, 0),
        "fpsr" => enc(3, 3, 4, 4, 1),
        "tpidr_el0" => enc(3, 3, 13, 0, 2),
        "tpidrro_el0" => enc(3, 3, 13, 0, 3),
        "cntfrq_el0" => enc(3, 3, 14, 0, 0),
        "cntpct_el0" => enc(3, 3, 14, 0, 1),
        "cntvct_el0" => enc(3, 3, 14, 0, 2),
        "ctr_el0" => enc(3, 3, 0, 0, 1),
        "dczid_el0" => enc(3, 3, 0, 0, 7),
        "midr_el1" => enc(3, 0, 0, 0, 0),
        "id_aa64pfr0_el1" => enc(3, 0, 0, 4, 0),
        "id_aa64pfr1_el1" => enc(3, 0, 0, 4, 1),
        "id_aa64isar0_el1" => enc(3, 0, 0, 6, 0),
        "id_aa64isar1_el1" => enc(3, 0, 0, 6, 1),
        "id_aa64isar2_el1" => enc(3, 0, 0, 6, 2),
        "id_aa64mmfr2_el1" => enc(3, 0, 0, 7, 2),
        _ => {
            // s<op0>_<op1>_c<n>_c<m>_<op2>
            let mut it = name.strip_prefix('s')?.split('_');
            let op0: u32 = it.next()?.parse().ok()?;
            let op1: u32 = it.next()?.parse().ok()?;
            let crn: u32 = it.next()?.strip_prefix('c')?.parse().ok()?;
            let crm: u32 = it.next()?.strip_prefix('c')?.parse().ok()?;
            let op2: u32 = it.next()?.parse().ok()?;
            if it.next().is_some() || !(2..=3).contains(&op0) || op1 > 7 || crn > 15 || crm > 15 || op2 > 7 {
                return None;
            }
            enc(op0, op1, crn, crm, op2)
        }
    })
}

fn barrier_option(name: &str) -> Option<u32> {
    Some(match name {
        "sy" => 15,
        "st" => 14,
        "ld" => 13,
        "ish" => 11,
        "ishst" => 10,
        "ishld" => 9,
        "nsh" => 7,
        "nshst" => 6,
        "nshld" => 5,
        "osh" => 3,
        "oshst" => 2,
        "oshld" => 1,
        _ => return None,
    })
}

/// `N:immr:imms` of a bitmask immediate: a rotated run of ones repeated
/// every 2, 4, .. or 64 bits.
fn logical_imm(value: u64, wide: bool) -> Option<u32> {
    if !wide && value >> 32 != 0 {
        return None;
    }
    let v = if wide { value } else { value | (value << 32) };
    if v == 0 || v == u64::MAX {
        return None;
    }
    // The smallest element whose repetition gives `v`.
    let mut size = 64u32;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if v & mask != (v >> half) & mask {
            break;
        }
        size = half;
    }
    let mask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let e = v & mask;
    let ones = e.count_ones();
    for r in 0..size {
        let rot = if r == 0 { e } else { ((e >> r) | (e << (size - r))) & mask };
        if rot == (1u64 << ones) - 1 {
            let immr = (size - r) % size;
            let imms = (!(size * 2 - 1) & 0x3f) | (ones - 1);
            return Some((u32::from(size == 64) << 12) | (immr << 6) | imms);
        }
    }
    None
}

/// A general register operand: `Ok((operand, is 64-bit))`, or `Err(is
/// 64-bit)` for the zero register written out.
type Gpr = Result<(usize, bool), bool>;

fn assemble(mn: &str, args: &[Arg], class_of: &dyn Fn(usize) -> Option<Class>) -> Option<Enc> {
    let gpr = |a: &Arg| -> Option<Gpr> {
        match a {
            Arg::Reg { op, modifier, suffix } if suffix.is_empty() && class_of(*op) == Some(Class::Gpr) => match modifier {
                None | Some('x') => Some(Ok((*op, true))),
                Some('w') => Some(Ok((*op, false))),
                _ => None,
            },
            Arg::Name(n) if n == "xzr" => Some(Err(true)),
            Arg::Name(n) if n == "wzr" => Some(Err(false)),
            _ => None,
        }
    };
    // Scalar floating point register: (operand, ftype) with ftype 0 = s, 1 = d, 3 = h.
    let fpr = |a: &Arg| -> Option<(usize, u32)> {
        match a {
            Arg::Reg { op, modifier, suffix } if suffix.is_empty() && class_of(*op) == Some(Class::Vreg) => match modifier {
                Some('s') => Some((*op, 0)),
                Some('d') => Some((*op, 1)),
                Some('h') => Some((*op, 3)),
                _ => None,
            },
            _ => None,
        }
    };
    // Vector register with an arrangement: (operand, Q, size).
    let vec = |a: &Arg| -> Option<(usize, u32, u32)> {
        match a {
            Arg::Reg { op, modifier: None | Some('v'), suffix } if class_of(*op) == Some(Class::Vreg) => {
                let (q, size) = match suffix.as_str() {
                    ".16b" => (1, 0),
                    ".8b" => (0, 0),
                    ".8h" => (1, 1),
                    ".4h" => (0, 1),
                    ".4s" => (1, 2),
                    ".2s" => (0, 2),
                    ".2d" => (1, 3),
                    _ => return None,
                };
                Some((*op, q, size))
            }
            _ => None,
        }
    };
    let mem = |a: &Arg| match a {
        Arg::Mem(op) if class_of(*op) == Some(Class::Gpr) => Some(*op),
        _ => None,
    };
    let is64 = |g: &Gpr| match g {
        Ok((_, w)) | Err(w) => *w,
    };
    // Builds an encoding from general registers in fields; `Err` (the zero
    // register) sets the field to 31. All registers must have one width.
    let int = |base: u32, defs: &[(char, &Gpr)], uses: &[(char, &Gpr)], sized: bool| -> Option<Enc> {
        let wide = is64(defs.first().or(uses.first())?.1);
        if defs.iter().chain(uses).any(|(_, g)| is64(g) != wide) {
            return None;
        }
        let mut e = Enc { word: base | if sized && wide { 1 << 31 } else { 0 }, defs: Vec::new(), uses: Vec::new() };
        let shift = |f: char| match f {
            'd' => 0,
            'n' => 5,
            'a' => 10,
            _ => 16,
        };
        for (f, g) in defs {
            match g {
                Ok((op, _)) => e.defs.push((*f, *op)),
                Err(_) => e.word |= 31 << shift(*f),
            }
        }
        for (f, g) in uses {
            match g {
                Ok((op, _)) => e.uses.push((*f, *op)),
                Err(_) => e.word |= 31 << shift(*f),
            }
        }
        Some(e)
    };
    let plain = |word: u32| Some(Enc { word, defs: Vec::new(), uses: Vec::new() });
    let zr64: Gpr = Err(true);
    let zr32: Gpr = Err(false);
    let zr_like = |g: &Gpr| if is64(g) { zr64 } else { zr32 };

    match (mn, args) {
        // ---- hints and barriers
        ("nop", []) => plain(0xD503_201F),
        ("yield", []) => plain(0xD503_203F),
        ("sb", []) => plain(0xD503_30FF),
        ("csdb", []) => plain(0xD503_229F),
        ("isb", []) => plain(0xD503_3FDF),
        ("isb", [Arg::Name(n)]) if n == "sy" => plain(0xD503_3FDF),
        ("dsb", [Arg::Name(n)]) => plain(0xD503_309F | (barrier_option(n)? << 8)),
        ("dmb", [Arg::Name(n)]) => plain(0xD503_30BF | (barrier_option(n)? << 8)),

        // ---- system registers
        ("mrs", [d, Arg::Name(n)]) => match gpr(d)? {
            Ok((op, true)) => Some(Enc { word: 0xD530_0000 | (sysreg(n)? << 5), defs: vec![('d', op)], uses: Vec::new() }),
            _ => None,
        },
        ("msr", [Arg::Name(n), Arg::Imm(v)]) if (0..16).contains(v) => {
            let (op1, op2) = match n.as_str() {
                "dit" => (3, 2),
                "ssbs" => (3, 1),
                "tco" => (3, 4),
                _ => return None,
            };
            plain(0xD500_401F | (op1 << 16) | ((*v as u32) << 8) | (op2 << 5))
        }
        ("msr", [Arg::Name(n), t]) => match gpr(t)? {
            Ok((op, true)) => Some(Enc { word: 0xD510_0000 | (sysreg(n)? << 5), defs: Vec::new(), uses: vec![('d', op)] }),
            Err(true) => plain(0xD510_0000 | (sysreg(n)? << 5) | 31),
            _ => None,
        },

        // ---- scalar floating point
        ("fmov", [d, n]) if gpr(d).is_some() || gpr(n).is_some() => {
            // Between a general and a floating point register, bit for bit.
            if let (Some(Ok((od, wide))), Some((on, t))) = (gpr(d), fpr(n)) {
                let word = match (wide, t) {
                    (true, 1) => 0x9E66_0000,
                    (false, 0) => 0x1E26_0000,
                    _ => return None,
                };
                Some(Enc { word, defs: vec![('d', od)], uses: vec![('n', on)] })
            } else if let (Some((od, t)), Some(Ok((on, wide)))) = (fpr(d), gpr(n)) {
                let word = match (wide, t) {
                    (true, 1) => 0x9E67_0000,
                    (false, 0) => 0x1E27_0000,
                    _ => return None,
                };
                Some(Enc { word, defs: vec![('d', od)], uses: vec![('n', on)] })
            } else {
                None
            }
        }

        ("fmov" | "fabs" | "fneg" | "fsqrt" | "frintn" | "frintp" | "frintm" | "frintz" | "frinta" | "frintx" | "frinti", [d, n]) => {
            let ((od, td), (on, tn)) = (fpr(d)?, fpr(n)?);
            let opcode = match mn {
                "fmov" => 0,
                "fabs" => 1,
                "fneg" => 2,
                "fsqrt" => 3,
                "frintn" => 8,
                "frintp" => 9,
                "frintm" => 10,
                "frintz" => 11,
                "frinta" => 12,
                "frintx" => 14,
                _ => 15,
            };
            (td == tn).then(|| Enc { word: 0x1E20_4000 | (td << 22) | (opcode << 15), defs: vec![('d', od)], uses: vec![('n', on)] })
        }
        ("fcvt", [d, n]) => {
            let ((od, td), (on, tn)) = (fpr(d)?, fpr(n)?);
            let opcode = match td {
                0 => 4,
                1 => 5,
                _ => 7,
            };
            (td != tn).then(|| Enc { word: 0x1E20_4000 | (tn << 22) | (opcode << 15), defs: vec![('d', od)], uses: vec![('n', on)] })
        }
        ("fmul" | "fdiv" | "fadd" | "fsub" | "fmax" | "fmin" | "fmaxnm" | "fminnm" | "fnmul", [d, n, m]) => {
            let ((od, td), (on, tn), (om, tm)) = (fpr(d)?, fpr(n)?, fpr(m)?);
            let base = match mn {
                "fmul" => 0x1E20_0800,
                "fdiv" => 0x1E20_1800,
                "fadd" => 0x1E20_2800,
                "fsub" => 0x1E20_3800,
                "fmax" => 0x1E20_4800,
                "fmin" => 0x1E20_5800,
                "fmaxnm" => 0x1E20_6800,
                "fminnm" => 0x1E20_7800,
                _ => 0x1E20_8800,
            };
            (td == tn && td == tm).then(|| Enc { word: base | (td << 22), defs: vec![('d', od)], uses: vec![('n', on), ('m', om)] })
        }
        ("fmadd" | "fmsub" | "fnmadd" | "fnmsub", [d, n, m, a]) => {
            let ((od, td), (on, tn), (om, tm), (oa, ta)) = (fpr(d)?, fpr(n)?, fpr(m)?, fpr(a)?);
            let base = match mn {
                "fmadd" => 0x1F00_0000,
                "fmsub" => 0x1F00_8000,
                "fnmadd" => 0x1F20_0000,
                _ => 0x1F20_8000,
            };
            (td == tn && td == tm && td == ta)
                .then(|| Enc { word: base | (td << 22), defs: vec![('d', od)], uses: vec![('n', on), ('m', om), ('a', oa)] })
        }

        // ---- vectors
        ("and" | "orr" | "eor" | "bic" | "orn" | "cmeq" | "cmgt" | "cmge" | "cmhi" | "cmhs" | "add" | "sub", [d, n, m]) if vec(d).is_some() => {
            let ((od, qd, sd), (on, qn, sn), (om, qm, sm)) = (vec(d)?, vec(n)?, vec(m)?);
            let (base, sized) = match mn {
                "and" => (0x0E20_1C00, false),
                "orr" => (0x0EA0_1C00, false),
                "eor" => (0x2E20_1C00, false),
                "bic" => (0x0E60_1C00, false),
                "orn" => (0x0EE0_1C00, false),
                "cmeq" => (0x2E20_8C00, true),
                "cmgt" => (0x0E20_3400, true),
                "cmge" => (0x0E20_3C00, true),
                "cmhi" => (0x2E20_3400, true),
                "cmhs" => (0x2E20_3C00, true),
                "add" => (0x0E20_8400, true),
                _ => (0x2E20_8400, true),
            };
            // Bitwise operations exist on bytes only.
            ((qd, sd) == (qn, sn) && (qd, sd) == (qm, sm) && (sized || sd == 0)).then(|| Enc {
                word: base | (qd << 30) | if sized { sd << 22 } else { 0 },
                defs: vec![('d', od)],
                uses: vec![('n', on), ('m', om)],
            })
        }
        ("shrn", [d, n, Arg::Imm(k)]) => {
            let ((od, qd, sd), (on, qn, sn)) = (vec(d)?, vec(n)?);
            let esize = 8i64 << sd;
            (qd == 0 && qn == 1 && sn == sd + 1 && sd < 3 && (1..=esize).contains(k)).then(|| Enc {
                word: 0x0F00_8400 | (((2 * esize - *k) as u32) << 16),
                defs: vec![('d', od)],
                uses: vec![('n', on)],
            })
        }
        ("fcvtl" | "fcvtl2" | "fcvtn" | "fcvtn2", [d, n]) => {
            let ((od, qd, sd), (on, qn, sn)) = (vec(d)?, vec(n)?);
            let second = mn.ends_with('2');
            // The wide side has 4 s or 2 d lanes; the narrow side half that
            // width, in the low half or (`2` forms) the high half.
            let (wide, narrow) = if mn.starts_with("fcvtl") { ((qd, sd), (qn, sn)) } else { ((qn, sn), (qd, sd)) };
            if wide.0 != 1 || !(2..=3).contains(&wide.1) || narrow.1 + 1 != wide.1 || narrow.0 != u32::from(second) {
                return None;
            }
            let base = if mn.starts_with("fcvtl") { 0x0E21_7800 } else { 0x0E21_6800 };
            let word = base | (u32::from(second) << 30) | ((wide.1 - 2) << 22);
            let mut uses = vec![('n', on)];
            if mn == "fcvtn2" {
                // Keeps the low half of the destination.
                uses.push(('t', od));
            }
            Some(Enc { word, defs: vec![('d', od)], uses })
        }

        // ---- integer arithmetic and logic
        ("and" | "orr" | "eor" | "ands", [d, n, Arg::Imm(v)]) => {
            let base = match mn {
                "and" => 0x1200_0000,
                "orr" => 0x3200_0000,
                "eor" => 0x5200_0000,
                _ => 0x7200_0000,
            };
            let (d, n) = (gpr(d)?, gpr(n)?);
            let bits = logical_imm(*v as u64, is64(&d))?;
            // Register 31 is the stack pointer as the destination of all but `ands`.
            ((d.is_ok() || mn == "ands") && n.is_ok()).then(|| int(base | (bits << 10), &[('d', &d)], &[('n', &n)], true)).flatten()
        }
        ("tst", [n, Arg::Imm(v)]) => {
            let n = gpr(n)?;
            let bits = logical_imm(*v as u64, is64(&n))?;
            n.is_ok().then(|| int(0x7200_001F | (bits << 10), &[], &[('n', &n)], true)).flatten()
        }
        ("add" | "adds" | "sub" | "subs", [d, n, Arg::Imm(v)]) if (0..4096).contains(v) => {
            let base = match mn {
                "add" => 0x1100_0000,
                "adds" => 0x3100_0000,
                "sub" => 0x5100_0000,
                _ => 0x7100_0000,
            };
            // Register 31 is the stack pointer here: no zero register.
            let (d, n) = (gpr(d)?, gpr(n)?);
            (d.is_ok() && n.is_ok()).then(|| int(base | ((*v as u32) << 10), &[('d', &d)], &[('n', &n)], true)).flatten()
        }
        ("cmp" | "cmn", [n, Arg::Imm(v)]) if (0..4096).contains(v) => {
            let base = if mn == "cmp" { 0x7100_001F } else { 0x3100_001F };
            let n = gpr(n)?;
            n.is_ok().then(|| int(base | ((*v as u32) << 10), &[], &[('n', &n)], true)).flatten()
        }
        ("add" | "adds" | "sub" | "subs" | "and" | "ands" | "orr" | "eor" | "bic" | "bics" | "orn" | "eon" | "mul" | "udiv" | "sdiv" | "lsl"
        | "lsr" | "asr" | "ror" | "adc" | "adcs" | "sbc" | "sbcs", [d, n, m]) => {
            let base = match mn {
                "add" => 0x0B00_0000,
                "adds" => 0x2B00_0000,
                "sub" => 0x4B00_0000,
                "subs" => 0x6B00_0000,
                "and" => 0x0A00_0000,
                "orr" => 0x2A00_0000,
                "eor" => 0x4A00_0000,
                "ands" => 0x6A00_0000,
                "bic" => 0x0A20_0000,
                "orn" => 0x2A20_0000,
                "eon" => 0x4A20_0000,
                "bics" => 0x6A20_0000,
                "mul" => 0x1B00_7C00,
                "udiv" => 0x1AC0_0800,
                "sdiv" => 0x1AC0_0C00,
                "lsl" => 0x1AC0_2000,
                "lsr" => 0x1AC0_2400,
                "asr" => 0x1AC0_2800,
                "ror" => 0x1AC0_2C00,
                "adc" => 0x1A00_0000,
                "adcs" => 0x3A00_0000,
                "sbc" => 0x5A00_0000,
                _ => 0x7A00_0000,
            };
            int(base, &[('d', &gpr(d)?)], &[('n', &gpr(n)?), ('m', &gpr(m)?)], true)
        }
        ("crc32b" | "crc32h" | "crc32w" | "crc32x" | "crc32cb" | "crc32ch" | "crc32cw" | "crc32cx", [d, n, m]) => {
            let (d, n, m) = (gpr(d)?, gpr(n)?, gpr(m)?);
            let castagnoli = mn.starts_with("crc32c");
            let (sz, wide) = match mn.as_bytes()[mn.len() - 1] {
                b'b' => (0, false),
                b'h' => (1, false),
                b'w' => (2, false),
                _ => (3, true),
            };
            // crc32x wd, wn, xm: only the data register is 64-bit.
            if is64(&d) || is64(&n) || is64(&m) != wide || d.is_err() {
                return None;
            }
            let word = 0x1AC0_4000 | (u32::from(wide) << 31) | (u32::from(castagnoli) << 12) | (sz << 10);
            let mut e = int(word, &[('d', &d)], &[('n', &n)], false)?;
            match m {
                Ok((op, _)) => e.uses.push(('m', op)),
                Err(_) => e.word |= 31 << 16,
            }
            Some(e)
        }
        ("umulh" | "smulh", [d, n, m]) => {
            let base = if mn == "umulh" { 0x9BC0_7C00 } else { 0x9B40_7C00 };
            let (d, n, m) = (gpr(d)?, gpr(n)?, gpr(m)?);
            is64(&d).then(|| int(base, &[('d', &d)], &[('n', &n), ('m', &m)], false)).flatten()
        }
        ("cmp" | "cmn" | "tst", [n, m]) => {
            let base = match mn {
                "cmp" => 0x6B00_001F,
                "cmn" => 0x2B00_001F,
                _ => 0x6A00_001F,
            };
            int(base, &[], &[('n', &gpr(n)?), ('m', &gpr(m)?)], true)
        }
        // `mov fp, fp` and the like: a marker with no effect (objc2 puts
        // one after calls whose result the Objective-C runtime may claim).
        ("mov", [Arg::Name(a), Arg::Name(b)]) if a == b => {
            let n: u32 = match a.as_str() {
                "fp" => 29,
                "lr" => 30,
                r => r.strip_prefix('x')?.parse().ok().filter(|n| *n < 31)?,
            };
            plain(0xAA00_03E0 | (n << 16) | n)
        }
        ("mov", [d, Arg::Imm(v)]) => {
            let d = gpr(d)?;
            if (0..0x1_0000).contains(v) {
                int(0x5280_0000 | ((*v as u32) << 5), &[('d', &d)], &[], true)
            } else if (-0x1_0000..0).contains(v) {
                int(0x1280_0000 | (((!*v) as u32 & 0xffff) << 5), &[('d', &d)], &[], true)
            } else {
                None
            }
        }
        ("mov" | "mvn" | "neg" | "negs", [d, m]) => {
            let base = match mn {
                "mov" => 0x2A00_0000,
                "mvn" => 0x2A20_0000,
                "neg" => 0x4B00_0000,
                _ => 0x6B00_0000,
            };
            let (d, m) = (gpr(d)?, gpr(m)?);
            int(base, &[('d', &d)], &[('n', &zr_like(&d)), ('m', &m)], true)
        }
        ("clz" | "cls" | "rbit" | "rev", [d, n]) => {
            let (d, n) = (gpr(d)?, gpr(n)?);
            let base = match mn {
                "clz" => 0x5AC0_1000,
                "cls" => 0x5AC0_1400,
                "rbit" => 0x5AC0_0000,
                _ if is64(&d) => 0x5AC0_0C00,
                _ => 0x5AC0_0800,
            };
            int(base, &[('d', &d)], &[('n', &n)], true)
        }
        ("csel" | "csinc" | "csinv" | "csneg", [d, n, m, Arg::Name(c)]) => {
            let base = match mn {
                "csel" => 0x1A80_0000,
                "csinc" => 0x1A80_0400,
                "csinv" => 0x5A80_0000,
                _ => 0x5A80_0400,
            };
            int(base | (cond_code(c)? << 12), &[('d', &gpr(d)?)], &[('n', &gpr(n)?), ('m', &gpr(m)?)], true)
        }
        ("cset" | "csetm", [d, Arg::Name(c)]) => {
            let base = if mn == "cset" { 0x1A80_0400 } else { 0x5A80_0000 };
            let d = gpr(d)?;
            let z = zr_like(&d);
            int(base | ((cond_code(c)? ^ 1) << 12), &[('d', &d)], &[('n', &z), ('m', &z)], true)
        }
        ("cinc" | "cinv" | "cneg", [d, n, Arg::Name(c)]) => {
            let base = match mn {
                "cinc" => 0x1A80_0400,
                "cinv" => 0x5A80_0000,
                _ => 0x5A80_0400,
            };
            let (d, n) = (gpr(d)?, gpr(n)?);
            int(base | ((cond_code(c)? ^ 1) << 12), &[('d', &d)], &[('n', &n), ('m', &n)], true)
        }

        // ---- memory through a base register
        ("ldr" | "ldar", [t, m]) => {
            let (t, base) = (gpr(t)?, mem(m)?);
            let word = match (mn, is64(&t)) {
                ("ldr", true) => 0xF940_0000,
                ("ldr", false) => 0xB940_0000,
                (_, true) => 0xC8DF_FC00,
                (_, false) => 0x88DF_FC00,
            };
            int(word, &[('d', &t)], &[('n', &Ok((base, is64(&t))))], false)
        }
        ("ldrb" | "ldrh" | "ldarb" | "ldarh", [t, m]) => {
            let (t, base) = (gpr(t)?, mem(m)?);
            let word = match mn {
                "ldrb" => 0x3940_0000,
                "ldrh" => 0x7940_0000,
                "ldarb" => 0x08DF_FC00,
                _ => 0x48DF_FC00,
            };
            (!is64(&t)).then(|| int(word, &[('d', &t)], &[('n', &Ok((base, false)))], false)).flatten()
        }
        ("str" | "stlr", [t, m]) => {
            let (t, base) = (gpr(t)?, mem(m)?);
            let word = match (mn, is64(&t)) {
                ("str", true) => 0xF900_0000,
                ("str", false) => 0xB900_0000,
                (_, true) => 0xC89F_FC00,
                (_, false) => 0x889F_FC00,
            };
            int(word, &[], &[('d', &t), ('n', &Ok((base, is64(&t))))], false)
        }
        ("strb" | "strh" | "stlrb" | "stlrh", [t, m]) => {
            let (t, base) = (gpr(t)?, mem(m)?);
            let word = match mn {
                "strb" => 0x3900_0000,
                "strh" => 0x7900_0000,
                "stlrb" => 0x089F_FC00,
                _ => 0x489F_FC00,
            };
            (!is64(&t)).then(|| int(word, &[], &[('d', &t), ('n', &Ok((base, false)))], false)).flatten()
        }
        ("ldp", [t, t2, m]) => {
            let (t, t2, base) = (gpr(t)?, gpr(t2)?, mem(m)?);
            let word = if is64(&t) { 0xA940_0000 } else { 0x2940_0000 };
            // Two results: both must be operands, and different ones.
            let (Ok((a, _)), Ok((b, _))) = (t, t2) else { return None };
            (a != b && is64(&t) == is64(&t2)).then(|| int(word, &[('d', &t), ('a', &t2)], &[('n', &Ok((base, is64(&t))))], false)).flatten()
        }
        ("stp", [t, t2, m]) => {
            let (t, t2, base) = (gpr(t)?, gpr(t2)?, mem(m)?);
            let word = if is64(&t) { 0xA900_0000 } else { 0x2900_0000 };
            (is64(&t) == is64(&t2)).then(|| int(word, &[], &[('d', &t), ('a', &t2), ('n', &Ok((base, is64(&t))))], false)).flatten()
        }
        _ => None,
    }
}

/// The carrier type of a value of this layout in a register of `class`.
fn carrier_of<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, layout: rustc_abi::TyAndLayout<'tcx, rustc_middle::ty::Ty<'tcx>>, class: Class) -> Option<Type> {
    let bytes = layout.size.bytes();
    let float = match layout.backend_repr {
        BackendRepr::Scalar(s) => fx.scalar_type(s).is_float(),
        BackendRepr::SimdVector { .. } => false,
        _ => return None,
    };
    Some(match (class, bytes) {
        (Class::Gpr, 1 | 2 | 4) => Type::I32,
        (Class::Gpr, 8) => Type::I64,
        (Class::Vreg, 16) if !float => Type::V128,
        (Class::Vreg, 8) => Type::F64,
        (Class::Vreg, 1 | 2 | 4) => Type::F32,
        _ => return None,
    })
}

fn int_type_for_bits(bits: u32) -> Type {
    Type::int(bits).unwrap_or(Type::I64)
}

/// Converts an operand's value to its carrier type: narrow integers are
/// zero-extended, and values change between integer and float registers
/// bit for bit.
fn to_carrier<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>, class: Class) -> Option<(Type, Value)> {
    let carrier = carrier_of(fx, v.layout(), class)?;
    let mut x = v.load_scalar(fx);
    let ty = fx.bcx.value_type(x);
    if ty == carrier {
        return Some((carrier, x));
    }
    if carrier == Type::V128 {
        return None;
    }
    // To an integer of the value's size, widened to the carrier's size.
    if ty.is_float() {
        x = fx.bitcast_to(x, int_type_for_bits(ty.bits()));
    } else if ty.is_vector() {
        return None;
    }
    x = fx.bcx.int_cast(x, int_type_for_bits(carrier.bits()), false);
    Some((carrier, fx.bitcast_to(x, carrier)))
}

/// The inverse of [`to_carrier`] for an output of this layout.
fn from_carrier<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: Value, layout: rustc_abi::TyAndLayout<'tcx, rustc_middle::ty::Ty<'tcx>>) -> Value {
    let ty = match layout.backend_repr {
        BackendRepr::Scalar(s) => fx.scalar_type(s),
        // 8-byte vectors travel as an f64, like the rest of the plugin has them.
        _ if layout.size.bytes() == 8 => Type::F64,
        _ => Type::V128,
    };
    let from = fx.bcx.value_type(v);
    if from == ty {
        return v;
    }
    let mut x = fx.bitcast_to(v, int_type_for_bits(from.bits()));
    x = fx.bcx.int_cast(x, int_type_for_bits(ty.bits()), false);
    fx.bitcast_to(x, ty)
}

fn emit_zero_const(fx: &mut FunctionCx<'_, '_, '_>, ty: Type) -> Value {
    if ty == Type::V128 {
        let z = fx.bcx.fconst_bits(Type::F64, 0);
        fx.bcx.splat(whizzler_ir::VecShape::F64x2, z)
    } else if ty.is_float() {
        fx.bcx.fconst_bits(ty, 0)
    } else {
        fx.bcx.iconst(ty, 0)
    }
}

// ===================================================== out-of-line assembly
//
// Templates the instruction-by-instruction path cannot take (labels and
// branches, explicit registers, exclusive load/store loops, any instruction
// the small assembler does not know) are emitted as text: a wrapper function
// per `asm!` block, assembled by the system assembler together with the
// crate's `global_asm!` (see `driver::assemble_text`) and called with the
// address of a buffer holding the operands, 16 bytes each.
//
//     stp x29, x30, [sp, #-F]!      frame: fp, lr, buffer, x0 scratch,
//     mov x29, sp                   callee-saved registers the block uses
//     str x0, [x29, #16]
//     <save callee-saved operands>
//     <load the inputs from the buffer, x0 last>
//     <template>
//     <store the outputs to the buffer, through x0, with x30 as scratch>
//     <restore>; mov sp, x29; ldp x29, x30, [sp], #F; ret
//
// Explicit registers are honored as written; `reg`/`vreg` operands get
// registers no explicit operand names (each its own). Wrappers are named by
// a hash of their text and are weak and hidden: copies of one block in
// several objects merge.

/// Whether an aarch64 template reads the stack or frame pointer, the link register or its own address (`adr x0, .`),
/// which in a wrapper function are the wrapper's. A comment that names one only sends the block to LLVM.
fn reads_frame(body: &str) -> bool {
    let body = body.to_ascii_lowercase();
    body.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        .any(|t| matches!(t, "sp" | "wsp" | "x29" | "w29" | "fp" | "x30" | "w30" | "lr"))
        || body.lines().any(|l| {
            let l = l.trim();
            (l.starts_with("adr ") || l.starts_with("adrp ")) && l.split(',').nth(1).is_some_and(|a| a.trim() == ".")
        })
}

enum OolOp {
    Reg { class: Class, n: u32 },
    Text(String),
    Ignored,
}

/// Emits the block as a call to an assembled wrapper. Returns false (having
/// emitted nothing that matters) for what it does not support: targets
/// other than aarch64 Mach-O, ELF and COFF, `label` operands, thread-local
/// `sym` operands, predicate registers.
pub(crate) fn codegen_out_of_line<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    template: &[InlineAsmTemplatePiece],
    operands: &[InlineAsmOperand<'tcx>],
) -> bool {
    use std::fmt::Write;
    if fx.tcx.sess.target.arch != rustc_target::spec::Arch::AArch64 {
        return false;
    }
    let darwin = fx.tcx.sess.target.is_like_darwin;
    let coff = fx.tcx.sess.target.binary_format == rustc_target::spec::BinaryFormat::Coff;
    if !darwin && !coff && fx.tcx.sess.target.binary_format != rustc_target::spec::BinaryFormat::Elf {
        return false;
    }
    // Registers: explicit ones first, then one per class operand.
    let mut used = [0u32; 2];
    let mut ops: Vec<OolOp> = Vec::new();
    let mut pending: Vec<(usize, Class, bool)> = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let o = match op {
            InlineAsmOperand::In { reg, .. } | InlineAsmOperand::Out { reg, .. } | InlineAsmOperand::InOut { reg, .. } => {
                let clobber = matches!(op, InlineAsmOperand::Out { place: None, .. });
                match reg {
                    InlineAsmRegOrRegClass::RegClass(InlineAsmRegClass::AArch64(c)) => {
                        let (class, low16) = match c {
                            AArch64InlineAsmRegClass::reg => (Class::Gpr, false),
                            AArch64InlineAsmRegClass::vreg => (Class::Vreg, false),
                            AArch64InlineAsmRegClass::vreg_low16 => (Class::Vreg, true),
                            _ => return false,
                        };
                        pending.push((i, class, low16));
                        OolOp::Reg { class, n: 0 }
                    }
                    InlineAsmRegOrRegClass::Reg(r) => {
                        let name = r.name().to_string();
                        let num = |p: char| name.strip_prefix(p).and_then(|d| d.parse::<u32>().ok()).filter(|&n| n < 32);
                        match (num('x'), num('v')) {
                            (Some(n), _) if n != 29 && n != 31 => {
                                used[0] |= 1 << n;
                                OolOp::Reg { class: Class::Gpr, n }
                            }
                            (_, Some(n)) => {
                                used[1] |= 1 << n;
                                OolOp::Reg { class: Class::Vreg, n }
                            }
                            // Predicate registers and the like: nothing to
                            // preserve around a call.
                            _ if clobber => OolOp::Ignored,
                            _ => return false,
                        }
                    }
                    _ => return false,
                }
            }
            InlineAsmOperand::Const { value } => {
                let v = crate::constant::codegen_constant_operand(fx, value);
                if !v.layout().backend_repr.is_scalar() {
                    return false;
                }
                let v = v.load_scalar(fx);
                let Some(&InstData::Iconst { imm, .. }) = fx.bcx.func.value_inst_data(v) else { return false };
                OolOp::Text(const_operand_value(fx, value, imm).to_string())
            }
            InlineAsmOperand::SymFn { value } => {
                let ty = fx.monomorphize(value.const_.ty());
                let &rustc_middle::ty::FnDef(def_id, args) = ty.kind() else { return false };
                let Some(args) = args.no_bound_vars() else { return false };
                let f = rustc_middle::ty::Instance::expect_resolve(fx.tcx, rustc_middle::ty::TypingEnv::fully_monomorphized(), def_id, args, value.span);
                let name = crate::instance_symbol_name(fx.tcx, f);
                fx.mcx.asm_syms.push(name.to_string());
                OolOp::Text(crate::asm_symbol_name(name, darwin))
            }
            InlineAsmOperand::SymStatic { def_id } => {
                if fx.tcx.is_thread_local_static(*def_id) {
                    return false;
                }
                let name = crate::instance_symbol_name(fx.tcx, rustc_middle::ty::Instance::mono(fx.tcx, *def_id));
                fx.mcx.asm_syms.push(name.to_string());
                OolOp::Text(crate::asm_symbol_name(name, darwin))
            }
            InlineAsmOperand::Label { .. } => return false,
        };
        ops.push(o);
    }
    // Caller-saved registers first; x18, x19 and x29 are never handed out.
    const GPRS: [u32; 27] = [8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4, 5, 6, 7, 0, 16, 17, 20, 21, 22, 23, 24, 25, 26, 27, 28];
    const VREGS: [u32; 32] =
        [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    for (i, class, low16) in pending {
        let (pool, mask): (&[u32], &mut u32) = match class {
            Class::Gpr => (&GPRS, &mut used[0]),
            Class::Vreg => (&VREGS, &mut used[1]),
        };
        let Some(&n) = pool.iter().find(|&&n| *mask & (1 << n) == 0 && !(low16 && n >= 16)) else { return false };
        *mask |= 1 << n;
        ops[i] = OolOp::Reg { class, n };
    }
    // The template with its placeholders filled in.
    let mut body = String::new();
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => body.push_str(s),
            InlineAsmTemplatePiece::Placeholder { operand_idx, modifier, .. } => match &ops[*operand_idx] {
                OolOp::Reg { class: Class::Gpr, n } => {
                    let _ = write!(body, "{}{n}", if *modifier == Some('w') { 'w' } else { 'x' });
                }
                OolOp::Reg { class: Class::Vreg, n } => {
                    let _ = write!(body, "{}{n}", modifier.filter(|m| "bhsdq".contains(*m)).unwrap_or('v'));
                }
                OolOp::Text(t) => body.push_str(t),
                OolOp::Ignored => return false,
            },
        }
    }
    // Out of line, `sp`, `x29`, `x30` and the template's own address would be the wrapper's: LLVM compiles it.
    if reads_frame(&body) {
        return false;
    }
    // Operands by direction.
    let is_in = |i: usize| matches!(operands[i], InlineAsmOperand::In { .. } | InlineAsmOperand::InOut { .. });
    let is_out = |i: usize| {
        matches!(operands[i], InlineAsmOperand::Out { place: Some(_), .. } | InlineAsmOperand::InOut { out_place: Some(_), .. })
    };
    let reg_name = |class: Class, n: u32| match class {
        Class::Gpr => format!("x{n}"),
        Class::Vreg => format!("q{n}"),
    };
    let saved_g: Vec<u32> = (19..=28).filter(|n| used[0] & (1 << n) != 0).collect();
    let saved_v: Vec<u32> = (8..=15).filter(|n| used[1] & (1 << n) != 0).collect();
    let frame = (32 + 8 * (saved_g.len() + saved_v.len()) + 15) & !15;
    let mut w = String::new();
    let saves: Vec<String> = saved_g.iter().map(|n| format!("x{n}")).chain(saved_v.iter().map(|n| format!("d{n}"))).collect();
    let seh_save = |r: &str| if r.starts_with('d') { ".seh_save_freg" } else { ".seh_save_reg" };
    if coff {
        // Save everything relative to sp before establishing fp. The
        // unwinder first recovers sp even when the template adjusts it.
        let _ = writeln!(w, "\tstp x29, x30, [sp, #-{frame}]!\n\t.seh_save_fplr_x {frame}");
        for (k, r) in saves.iter().enumerate() {
            let off = 32 + 8 * k;
            let _ = writeln!(w, "\tstr {r}, [sp, #{off}]\n\t{} {r}, {off}", seh_save(r));
        }
        w.push_str("\tmov x29, sp\n\t.seh_set_fp\n\t.seh_endprologue\n\tstr x0, [x29, #16]\n");
    } else {
        let _ = writeln!(w, "\tstp x29, x30, [sp, #-{frame}]!\n\tmov x29, sp\n\tstr x0, [x29, #16]");
        for (k, r) in saves.iter().enumerate() {
            let _ = writeln!(w, "\tstr {r}, [x29, #{}]", 32 + 8 * k);
        }
    }
    let mut x0_in = None;
    for (i, op) in ops.iter().enumerate() {
        let OolOp::Reg { class, n } = *op else { continue };
        if !is_in(i) {
            continue;
        }
        if class == Class::Gpr && n == 0 {
            x0_in = Some(i);
        } else {
            let _ = writeln!(w, "\tldr {}, [x0, #{}]", reg_name(class, n), 16 * i);
        }
    }
    if let Some(i) = x0_in {
        let _ = writeln!(w, "\tldr x0, [x0, #{}]", 16 * i);
    }
    w.push_str(&body);
    w.push('\n');
    let any_out = (0..ops.len()).any(|i| is_out(i) && matches!(ops[i], OolOp::Reg { .. }));
    if any_out {
        let _ = writeln!(w, "\tstr x0, [x29, #24]\n\tldr x0, [x29, #16]");
        let mut x0_out = None;
        for (i, op) in ops.iter().enumerate() {
            let OolOp::Reg { class, n } = *op else { continue };
            if !is_out(i) {
                continue;
            }
            if class == Class::Gpr && n == 0 {
                x0_out = Some(i);
            } else {
                let _ = writeln!(w, "\tstr {}, [x0, #{}]", reg_name(class, n), 16 * i);
            }
        }
        if let Some(i) = x0_out {
            let _ = writeln!(w, "\tldr x30, [x29, #24]\n\tstr x30, [x0, #{}]", 16 * i);
        }
    }
    if coff {
        w.push_str("\t.seh_startepilogue\n\tmov sp, x29\n\t.seh_set_fp\n");
        for (k, r) in saves.iter().enumerate().rev() {
            let off = 32 + 8 * k;
            let _ = writeln!(w, "\tldr {r}, [sp, #{off}]\n\t{} {r}, {off}", seh_save(r));
        }
        let _ = writeln!(w, "\tldp x29, x30, [sp], #{frame}\n\t.seh_save_fplr_x {frame}\n\t.seh_endepilogue\n\tret");
    } else {
        for (k, r) in saves.iter().enumerate() {
            let _ = writeln!(w, "\tldr {r}, [x29, #{}]", 32 + 8 * k);
        }
        let _ = writeln!(w, "\tmov sp, x29\n\tldp x29, x30, [sp], #{frame}\n\tret");
    }
    let hash = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        w.hash(&mut h);
        h.finish()
    };
    let name = format!("__whizzler_asm_{hash:016x}");
    let sym = if darwin { format!("_{name}") } else { name.clone() };
    let text = if darwin {
        format!(
            "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 2\n{sym}:\n{w}"
        )
    } else if coff {
        format!("\t.section .text${sym},\"xr\",discard,{sym}\n\t.globl {sym}\n\t.p2align 2\n\t.seh_proc {sym}\n{sym}:\n{w}\t.seh_endproc\n")
    } else {
        format!(
            "\t.section .text.{sym},\"axG\",%progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},%function\n\t.p2align 2\n{sym}:\n{w}\t.size {sym}, .-{sym}\n"
        )
    };
    // The call: inputs into the buffer, outputs out of it.
    let buf = fx.create_stack_slot(16 * ops.len().max(1) as u32, 16);
    let mut outs = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let OolOp::Reg { class, .. } = ops[i] else { continue };
        let (input, output) = match op {
            InlineAsmOperand::In { value, .. } => (Some(value), None),
            InlineAsmOperand::InOut { in_value, out_place, .. } => (Some(in_value), *out_place),
            InlineAsmOperand::Out { place, .. } => (None, *place),
            _ => (None, None),
        };
        if let Some(value) = input {
            let v = codegen_operand(fx, value);
            let Some((carrier, mut v)) = to_carrier(fx, v, class) else { return false };
            // The wrapper loads the whole x register: no stale stack bytes
            // in its upper half.
            if class == Class::Gpr && carrier != Type::I64 {
                v = fx.bcx.int_cast(v, Type::I64, false);
            }
            buf.offset_i64(fx, 16 * i as i64).store(fx, v, whizzler_ir::MemFlags::default());
        }
        if let Some(place) = output {
            let place = codegen_place(fx, place);
            let Some(carrier) = carrier_of(fx, place.layout(), class) else { return false };
            outs.push((i, carrier, place));
        }
    }
    if !fx.mcx.asm.iter().any(|(n, _)| *n == name) {
        fx.mcx.asm.push((name.clone(), text));
    }
    let addr = buf.get_addr(fx);
    fx.lib_call(&name, &[Type::I64], &[], &[addr]);
    for (i, carrier, place) in outs {
        let v = buf.offset_i64(fx, 16 * i as i64).load(fx, carrier, whizzler_ir::MemFlags::default());
        let v = from_carrier(fx, v, place.layout());
        place.write_cvalue(fx, CValue::by_val(v, place.layout()));
    }
    true
}

/// `global_asm!`: the text, for the system assembler.
pub(crate) fn codegen_global_asm<'tcx>(mcx: &mut crate::base::ModuleCx<'tcx>, item_id: rustc_hir::ItemId) {
    use rustc_middle::ty::{self, Instance};
    let tcx = mcx.tcx;
    let item = tcx.hir_item(item_id);
    let rustc_hir::ItemKind::GlobalAsm { asm, .. } = item.kind else { unreachable!() };
    let darwin = tcx.sess.target.is_like_darwin;
    let x86_64 = tcx.sess.target.arch == rustc_target::spec::Arch::X86_64;
    let mut text = String::new();
    if x86_64 {
        text.push_str("\t.text\n");
        if !asm.options.contains(rustc_ast::InlineAsmOptions::ATT_SYNTAX) {
            text.push_str("\t.intel_syntax noprefix\n");
        }
    }
    for piece in asm.template {
        match piece {
            InlineAsmTemplatePiece::String(s) => text.push_str(s),
            InlineAsmTemplatePiece::Placeholder { operand_idx, span, .. } => match &asm.operands[*operand_idx].0 {
                rustc_hir::InlineAsmOperand::Const { anon_const } => match tcx.const_eval_poly(anon_const.def_id.to_def_id()) {
                    Ok(rustc_middle::mir::ConstValue::Scalar(rustc_middle::mir::interpret::Scalar::Int(int))) => {
                        let ty = tcx.typeck_body(anon_const.body).node_type(anon_const.hir_id);
                        let layout = tcx.layout_of(ty::TypingEnv::fully_monomorphized().as_query_input(ty)).unwrap();
                        text.push_str(&rustc_codegen_ssa::common::asm_const_to_str(tcx, *span, int, layout));
                    }
                    Ok(_) => tcx.dcx().span_fatal(*span, "unsupported global_asm! const operand"),
                    Err(_) => {}
                },
                rustc_hir::InlineAsmOperand::SymFn { expr } => {
                    let ty = tcx.typeck(item_id.owner_id).expr_ty(expr);
                    let &ty::FnDef(def_id, args) = ty.kind() else { tcx.dcx().span_fatal(*span, "asm sym is not a function") };
                    let instance = Instance::expect_resolve(tcx, ty::TypingEnv::fully_monomorphized(), def_id, args.no_bound_vars().unwrap(), expr.span);
                    let name = crate::instance_symbol_name(tcx, instance);
                    text.push_str(&crate::asm_symbol_name(name, darwin));
                    mcx.asm_syms.push(name.to_string());
                }
                rustc_hir::InlineAsmOperand::SymStatic { def_id, .. } => {
                    let instance = Instance::mono(tcx, *def_id);
                    let name = crate::instance_symbol_name(tcx, instance);
                    text.push_str(&crate::asm_symbol_name(name, darwin));
                    mcx.asm_syms.push(name.to_string());
                }
                _ => tcx.dcx().span_fatal(*span, "unsupported global_asm! operand"),
            },
        }
    }
    text.push('\n');
    if x86_64 { text.push_str("\t.att_syntax prefix\n"); }
    mcx.asm.push((String::new(), for_system_assembler(tcx, text)));
}

/// GNU as on x86 reads `/` as division, so a `// comment` after an instruction is an error there (LLVM's
/// assembler, which rustc uses, takes it as a comment). Comments are removed outside string literals; clang, the
/// assembler on Apple targets, reads them itself.
fn for_system_assembler(tcx: rustc_middle::ty::TyCtxt<'_>, text: String) -> String {
    let x86 = matches!(tcx.sess.target.arch, rustc_target::spec::Arch::X86 | rustc_target::spec::Arch::X86_64);
    if !x86 || tcx.sess.target.is_like_darwin || !text.contains("//") {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let (mut quoted, mut escaped, mut cut) = (false, false, line.len());
        let bytes = line.as_bytes();
        for i in 0..bytes.len() {
            match bytes[i] {
                _ if escaped => escaped = false,
                b'\\' if quoted => escaped = true,
                b'"' => quoted = !quoted,
                b'/' if !quoted && bytes.get(i + 1) == Some(&b'/') => {
                    cut = i;
                    break;
                }
                _ => {}
            }
        }
        out.push_str(&line[..cut]);
        if cut < line.len() && line.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

/// A naked function: its body is the template of its `naked_asm!` block,
/// emitted as text under the function's symbol. The symbol is always
/// visible to the linker (the callers are in the module's own object) and
/// hidden unless the function is exported.
pub(crate) fn codegen_naked_fn<'tcx>(
    mcx: &mut crate::base::ModuleCx<'tcx>,
    instance: rustc_middle::ty::Instance<'tcx>,
    linkage: rustc_attr_ir::Linkage,
    visibility: rustc_middle::mono::Visibility,
) {
    use std::fmt::Write;

    use rustc_attr_ir::Linkage;
    use rustc_middle::mir::interpret::Scalar;
    use rustc_middle::mir::{ConstValue, START_BLOCK, TerminatorKind};
    use rustc_middle::ty::{self, Instance};
    let tcx = mcx.tcx;
    let mir = tcx.instance_mir(instance.def);
    let TerminatorKind::InlineAsm { template, ref operands, options, .. } = mir.basic_blocks[START_BLOCK].terminator().kind else {
        tcx.dcx().fatal("a naked function must be one naked_asm! block")
    };
    let env = ty::TypingEnv::fully_monomorphized();
    let darwin = tcx.sess.target.is_like_darwin;
    let coff = tcx.sess.target.binary_format == rustc_target::spec::BinaryFormat::Coff;
    let win64 = crate::is_win64(&tcx.sess.target);
    if !darwin && !coff && tcx.sess.target.binary_format != rustc_target::spec::BinaryFormat::Elf {
        tcx.dcx().fatal("naked functions are not supported by rustc_codegen_whizzler on this target yet");
    }
    let sym = crate::asm_symbol_name(crate::instance_symbol_name(tcx, instance), darwin);
    let attrs = tcx.codegen_instance_attrs(instance.def);
    let align = attrs.alignment.map_or(if coff { 16 } else { 4 }, |a| a.bytes()).max(4);
    let weak = matches!(linkage, Linkage::WeakAny | Linkage::WeakODR | Linkage::LinkOnceAny | Linkage::LinkOnceODR);
    let hidden = linkage == Linkage::Internal || visibility == rustc_middle::mono::Visibility::Hidden;
    let mut text = String::new();
    if darwin {
        let _ = writeln!(text, "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}");
        if hidden {
            let _ = writeln!(text, "\t.private_extern {sym}");
        }
        if weak {
            let _ = writeln!(text, "\t.weak_definition {sym}");
        }
    } else if coff {
        let _ = writeln!(text, "\t.def {sym}\n\t.scl 2\n\t.type 32\n\t.endef");
        let function_sections = tcx.sess.opts.unstable_opts.function_sections.unwrap_or(tcx.sess.target.function_sections);
        if let Some(section) = attrs.link_section {
            let _ = writeln!(text, "\t.section {},\"xr\"", section.as_str());
        } else if function_sections {
            // Each function owns its COMDAT. A weak definition may occur in
            // several codegen units, while a strong duplicate is a link error.
            let selection = if weak { "discard" } else { "one_only" };
            if win64 {
                let _ = writeln!(text, "\t.section .text${sym},\"xr\"\n\t.linkonce {selection}");
            } else {
                let _ = writeln!(text, "\t.section .text${sym},\"xr\",{selection},{sym}");
            }
        } else {
            text.push_str("\t.text\n");
        }
        let _ = writeln!(text, "\t.{} {sym}", if weak && !win64 { "weak" } else { "globl" });
    } else {
        let _ = writeln!(text, "\t.pushsection .text.{sym},\"ax\",%progbits\n\t.{} {sym}", if weak { "weak" } else { "globl" });
        if hidden {
            let _ = writeln!(text, "\t.hidden {sym}");
        }
        let _ = writeln!(text, "\t.type {sym},%function");
    }
    let _ = writeln!(text, "\t.balign {align}\n{sym}:");
    let x86_64 = tcx.sess.target.arch == rustc_target::spec::Arch::X86_64;
    if x86_64_intel_naked(&tcx.sess.target.arch, options) {
        text.push_str("\t.intel_syntax noprefix\n");
    }
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => text.push_str(s),
            InlineAsmTemplatePiece::Placeholder { operand_idx, span, .. } => match &operands[*operand_idx] {
                InlineAsmOperand::Const { value } => {
                    let c = instance
                        .instantiate_mir_and_normalize_erasing_regions(tcx, env, ty::EarlyBinder::bind(tcx, value.const_))
                        .eval(tcx, env, value.span)
                        .expect("erroneous constant missed by mono item collection");
                    let ty = instance.instantiate_mir_and_normalize_erasing_regions(tcx, env, ty::EarlyBinder::bind(tcx, value.ty()));
                    let ConstValue::Scalar(Scalar::Int(int)) = c else {
                        tcx.dcx().span_fatal(*span, "unsupported naked_asm! const operand")
                    };
                    let layout = tcx.layout_of(env.as_query_input(ty)).unwrap();
                    text.push_str(&rustc_codegen_ssa::common::asm_const_to_str(tcx, *span, int, layout));
                }
                InlineAsmOperand::SymFn { value } => {
                    let ty = instance.instantiate_mir_and_normalize_erasing_regions(tcx, env, ty::EarlyBinder::bind(tcx, value.ty()));
                    let &ty::FnDef(def_id, args) = ty.kind() else { tcx.dcx().span_fatal(*span, "asm sym is not a function") };
                    let f = Instance::expect_resolve(tcx, env, def_id, args.no_bound_vars().unwrap(), value.span);
                    let name = crate::instance_symbol_name(tcx, f);
                    text.push_str(&crate::asm_symbol_name(name, darwin));
                    mcx.asm_syms.push(name.to_string());
                }
                InlineAsmOperand::SymStatic { def_id } => {
                    let name = crate::instance_symbol_name(tcx, Instance::mono(tcx, *def_id));
                    text.push_str(&crate::asm_symbol_name(name, darwin));
                    mcx.asm_syms.push(name.to_string());
                }
                _ => tcx.dcx().span_fatal(*span, "invalid operand for naked_asm!"),
            },
        }
    }
    text.push('\n');
    if x86_64 { text.push_str("\t.att_syntax prefix\n"); }
    if !darwin && !coff {
        let _ = writeln!(text, "\t.size {sym}, . - {sym}\n\t.popsection");
    }
    mcx.asm.push((String::new(), for_system_assembler(tcx, text)));
}

fn x86_64_intel_naked(arch: &rustc_target::spec::Arch, options: rustc_ast::InlineAsmOptions) -> bool {
    *arch == rustc_target::spec::Arch::X86_64 && !options.contains(rustc_ast::InlineAsmOptions::ATT_SYNTAX)
}


#[path = "asm_x86.rs"]
mod x86;
pub(crate) use x86::{codegen as codegen_x86, f16_convert as x86_f16_convert, native_routine as x86_native_routine, win64_compare_exchange_128};
