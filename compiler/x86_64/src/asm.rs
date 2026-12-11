//! Inline `asm!` blocks emitted in place; the callee-name format is in docs/engineering-notes.md ("Inline assembly on x86-64").

use whizzler_codegen::{PReg, PRegSet, RelocKind};
use whizzler_ir::Type;

use crate::regs::{R11, RBP, RSP, XMM15, xmm};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmArg {
    /// A value placed in this register before the code.
    Reg(Type, PReg),
    /// A `symbol_addr` that relocations of the code refer to.
    Sym,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsmReloc {
    pub offset: u32,
    pub kind: RelocKind,
    pub arg: usize,
    pub addend: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AsmDesc {
    pub code: Vec<u8>,
    pub args: Vec<AsmArg>,
    pub rets: Vec<(Type, PReg)>,
    pub clobbers: PRegSet,
    pub relocs: Vec<AsmReloc>,
    /// No `nostack`: the code may push, so it needs an aligned frame.
    pub stack: bool,
}

fn parse_type_tag(t: u8) -> Option<Type> {
    Some(match t {
        b'l' => Type::I32,
        b'q' => Type::I64,
        b's' => Type::F32,
        b'd' => Type::F64,
        b'v' => Type::V128,
        _ => return None,
    })
}

fn parse_preg(vector: bool, n: &str) -> Option<PReg> {
    let n: u8 = n.parse().ok().filter(|n| *n < 16)?;
    Some(if vector { xmm(n) } else { PReg(n) })
}

/// The emitter's scratch registers would be overwritten between the operand moves and the code.
fn value_reg(p: PReg) -> bool {
    p != RSP && p != RBP && p != R11 && p != XMM15
}

fn parse_signed_int(s: &str) -> Option<i64> {
    match s.strip_prefix('m') {
        Some(n) => n.parse::<i64>().ok().map(|n| -n),
        None => s.parse().ok(),
    }
}

/// Parses the part of the callee name after [`crate::X86_ASM_PREFIX`].
pub fn parse(desc: &str) -> Option<AsmDesc> {
    let mut tokens = desc.split('_');
    let hex = tokens.next()?.as_bytes();
    if hex.len() % 2 != 0 {
        return None;
    }
    let code = hex
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).ok()?, 16).ok())
        .collect::<Option<Vec<u8>>>()?;
    let mut d = AsmDesc { code, ..Default::default() };
    for tok in tokens {
        let (head, rest) = tok.split_at_checked(1)?;
        match head {
            "i" | "o" => {
                let ty = parse_type_tag(*rest.as_bytes().first()?)?;
                let p = parse_preg(ty.is_float() || ty == Type::V128, &rest[1..]).filter(|p| value_reg(*p))?;
                if head == "i" {
                    d.args.push(AsmArg::Reg(ty, p));
                } else {
                    d.rets.push((ty, p));
                }
            }
            "s" if rest.is_empty() => d.args.push(AsmArg::Sym),
            "k" => {
                let vector = match rest.as_bytes().first()? {
                    b'g' => false,
                    b'x' => true,
                    _ => return None,
                };
                let p = parse_preg(vector, &rest[1..]).filter(|p| *p != RSP && *p != RBP)?;
                d.clobbers.insert(p);
            }
            "r" => {
                let k = rest.find(|c: char| !c.is_ascii_digit())?;
                let offset: u32 = rest[..k].parse().ok()?;
                let kind = match rest.as_bytes()[k] {
                    b'c' => RelocKind::X86CallPc32,
                    b'p' => RelocKind::X86PcRel32,
                    b'g' => RelocKind::X86GotPcRel32,
                    _ => return None,
                };
                let (arg, addend) = rest[k + 1..].split_once('a')?;
                d.relocs.push(AsmReloc { offset, kind, arg: arg.parse().ok()?, addend: parse_signed_int(addend)? });
            }
            "t" if rest.is_empty() => d.stack = true,
            _ => return None,
        }
    }
    let fits = |r: &AsmReloc| r.offset as usize + 4 <= d.code.len() && d.args.get(r.arg) == Some(&AsmArg::Sym);
    d.relocs.iter().all(fits).then_some(d)
}
