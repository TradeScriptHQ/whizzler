//! x86-64 inline assembly, assembled by the system assembler and emitted in the function ([`inline`]); an assembled wrapper call is the fallback.
use super::*;
use rustc_ast::InlineAsmOptions;
use rustc_target::asm::X86InlineAsmRegClass;
use std::fmt::Write;

const GPRS: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];
const GPR32: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
const GPR16: [&str; 8] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"];
const GPR8: [&str; 8] = ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil"];
// Caller saved first; RSP and RBP are the frame's, R11 and XMM15 the x86-64 backend's scratch.
const POOL: [u32; 13] = [10, 8, 9, 1, 6, 7, 0, 2, 3, 12, 13, 14, 15];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VecWidth {
    Xmm,
    Ymm,
    Zmm,
}
impl VecWidth {
    fn bytes(self) -> usize {
        match self {
            Self::Xmm => 16,
            Self::Ymm => 32,
            Self::Zmm => 64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegKind {
    Gpr { byte: bool },
    Vec(VecWidth),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reg {
    kind: RegKind,
    n: u32,
}
impl Reg {
    fn is_vector(self) -> bool {
        matches!(self.kind, RegKind::Vec(_))
    }
    /// True for YMM/ZMM registers and upper AVX-512 registers (`16..31`).
    fn is_wide_vector(self) -> bool {
        matches!(self.kind, RegKind::Vec(VecWidth::Ymm | VecWidth::Zmm))
            || (self.is_vector() && self.n >= 16)
    }
    /// Vector load/store width used by the out-of-line wrapper.
    /// Upper registers `16..31` use 512-bit `vmovdqu64` (AVX-512F baseline, no AVX-512VL needed).
    fn transfer_width(self) -> Option<VecWidth> {
        match self.kind {
            RegKind::Gpr { .. } => None,
            RegKind::Vec(_) if self.n >= 16 => Some(VecWidth::Zmm),
            RegKind::Vec(w) => Some(w),
        }
    }
    fn transfer_bytes(self) -> usize {
        self.transfer_width().map_or(8, VecWidth::bytes)
    }
    fn slot_bytes(self) -> usize {
        self.transfer_width().map_or(16, VecWidth::bytes)
    }
    fn class(self) -> Class {
        if self.is_vector() { Class::Vreg } else { Class::Gpr }
    }
    fn name(self, modifier: Option<char>) -> Option<String> {
        match self.kind {
            RegKind::Vec(width) => {
                let prefix = match modifier {
                    None => match width {
                        VecWidth::Xmm => "xmm",
                        VecWidth::Ymm => "ymm",
                        VecWidth::Zmm => "zmm",
                    },
                    Some('x') => "xmm",
                    Some('y') => "ymm",
                    Some('z') => "zmm",
                    _ => return None,
                };
                Some(format!("{prefix}{}", self.n))
            }
            RegKind::Gpr { byte } => {
                let n = self.n as usize;
                Some(
                    match modifier.unwrap_or(if byte { 'l' } else { 'r' }) {
                        'r' => GPRS[n].into(),
                        'e' if n < 8 => GPR32[n].into(),
                        'e' => format!("r{n}d"),
                        'x' if n < 8 => GPR16[n].into(),
                        'x' => format!("r{n}w"),
                        'l' if n < 8 => GPR8[n].into(),
                        'l' => format!("r{n}b"),
                        'h' if n < 4 => ["ah", "ch", "dh", "bh"][n].into(),
                        _ => return None,
                    },
                )
            }
        }
    }
}
fn parse_explicit_register(name: &str) -> Option<Reg> {
    for (prefix, width) in [("xmm", VecWidth::Xmm), ("ymm", VecWidth::Ymm), ("zmm", VecWidth::Zmm)] {
        if let Some(n) = name.strip_prefix(prefix).and_then(|s| parse_reg_index(s, 32)) {
            return Some(Reg {
                kind: RegKind::Vec(width),
                n,
            });
        }
    }
    for n in 0..16 {
        let r = Reg {
            kind: RegKind::Gpr { byte: false },
            n,
        };
        if ['r', 'e', 'x', 'l']
            .iter()
            .any(|&m| r.name(Some(m)).as_deref() == Some(name))
        {
            return (n != 4 && n != 5).then_some(r);
        }
    }
    None
}
fn parse_reg_index(s: &str, limit: u32) -> Option<u32> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse::<u32>().ok())
        .flatten()
        .filter(|&n| n < limit)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Clobber {
    /// Tracked in `ops` (and `used` masks): GPR `0..15` or XMM `0..15`.
    Tracked(Reg),
    /// Upper vector register `16..31`: volatile on SysV & Win64 (not tracked in `ops`),
    /// but still occupies bit `n` in the vector `used` masks during allocation.
    UpperVec(u32),
    /// Volatile register not tracked by whizzler's x86-64 allocator (`st(0..7)`, `mm0..7`, `k0..7`, `tmm0..7`).
    Ignored,
}
/// Resolve an explicit register name for a clobber (`Out { place: None }`).
/// Wide vector clobbers on `0..15` (including from `clobber_abi`) alias `xmm0..15`
/// without forcing AVX/AVX-512 save/restore or `vzeroupper`.
fn explicit_clobber(name: &str) -> Option<Clobber> {
    if let Some(r) = parse_explicit_register(name) {
        return Some(match r.kind {
            RegKind::Vec(_) if r.n < 16 => Clobber::Tracked(Reg {
                kind: RegKind::Vec(VecWidth::Xmm),
                n: r.n,
            }),
            RegKind::Vec(_) => Clobber::UpperVec(r.n),
            RegKind::Gpr { .. } => Clobber::Tracked(r),
        });
    }
    if let Some(n) = ["ah", "ch", "dh", "bh"].iter().position(|&r| r == name) {
        return Some(Clobber::Tracked(Reg {
            kind: RegKind::Gpr { byte: false },
            n: n as u32,
        }));
    }
    if name
        .strip_prefix("st(")
        .and_then(|s| s.strip_suffix(')'))
        .and_then(|s| parse_reg_index(s, 8))
        .is_some()
    {
        return Some(Clobber::Ignored);
    }
    if ["mm", "k", "tmm"]
        .iter()
        .any(|p| name.strip_prefix(p).and_then(|s| parse_reg_index(s, 8)).is_some())
    {
        return Some(Clobber::Ignored);
    }
    None
}
#[derive(Clone, Debug, PartialEq)]
enum Op {
    Reg(Reg),
    Text(String),
    Ignored,
}
#[derive(Clone, Copy)]
struct Pending {
    idx: usize,
    kind: RegKind,
    abcd: bool,
    early: bool,
    late: bool,
}
fn mark_used_idx(vector: bool, n: u32, early: bool, late: bool, early_used: &mut [u32; 2], late_used: &mut [u32; 2]) {
    let bit = 1u32 << n;
    if early {
        early_used[vector as usize] |= bit;
    }
    if late {
        late_used[vector as usize] |= bit;
    }
}
fn mark_used(reg: Reg, early: bool, late: bool, early_used: &mut [u32; 2], late_used: &mut [u32; 2]) {
    mark_used_idx(reg.is_vector(), reg.n, early, late, early_used, late_used);
}
fn allocate_pending(
    ops: &mut [Op],
    mut pending: Vec<Pending>,
    mut early_used: [u32; 2],
    mut late_used: [u32; 2],
) -> bool {
    // Allocate narrower classes first (so 16-register ymm_reg/xmm_reg operands don't starve
    // behind 32-register zmm_reg operands), then operands live across both phases.
    pending.sort_by_key(|p| (p.kind == RegKind::Vec(VecWidth::Zmm), !(p.early && p.late), !p.abcd));
    for p in pending {
        let pool: Vec<u32> = match p.kind {
            RegKind::Vec(VecWidth::Zmm) => (0..32).collect(),
            RegKind::Vec(VecWidth::Ymm) => (0..16).collect(),
            RegKind::Vec(VecWidth::Xmm) => (0..15).collect(),
            RegKind::Gpr { .. } => POOL.into_iter().filter(|n| !p.abcd || *n < 4).collect(),
        };
        let v = matches!(p.kind, RegKind::Vec(_)) as usize;
        let conflict = (if p.early { early_used[v] } else { 0 })
            | (if p.late { late_used[v] } else { 0 });
        let both = early_used[v] | late_used[v];
        let Some(n) = pool
            .iter()
            .copied()
            .find(|n| both & (1u32 << n) == 0)
            .or_else(|| pool.into_iter().find(|n| conflict & (1u32 << n) == 0))
        else {
            return false;
        };
        let reg = Reg { kind: p.kind, n };
        mark_used(reg, p.early, p.late, &mut early_used, &mut late_used);
        ops[p.idx] = Op::Reg(reg);
    }
    true
}

/// Byte offsets of each operand's slot in the wrapper's buffer, plus total buffer size.
/// Operands that are neither inputs nor outputs (clobbers, consts, syms) take 0 bytes.
/// The wrapper uses unaligned moves (`movdqu`/`vmovdqu`/`vmovdqu64`), so 16-byte buffer
/// alignment is sufficient and avoids over-aligned frame realignment in callers.
fn buffer_layout(ops: &[Op], inputs: &[bool], outputs: &[bool]) -> (Vec<usize>, usize) {
    let mut offs = vec![0usize; ops.len()];
    let mut size = 0usize;
    for (i, op) in ops.iter().enumerate() {
        let Op::Reg(r) = op else { continue };
        if !inputs[i] && !outputs[i] {
            continue;
        }
        let slot = r.slot_bytes();
        size = size.next_multiple_of(slot);
        offs[i] = size;
        size += slot;
    }
    (offs, size.max(16))
}

/// Render the wrapper independently of rustc so register preservation and
/// input/output staging can be tested directly.
fn render_asm_wrapper(body: &str, ops: &[Op], inputs: &[bool], outputs: &[bool], att: bool, win64: bool) -> String {
    let buffer = if win64 { "rcx" } else { "rdi" };
    let (buf_offs, _) = buffer_layout(ops, inputs, outputs);
    let any_wide_vec = ops.iter().any(|o| matches!(o, Op::Reg(r) if r.is_wide_vector()));
    let preserved: &[u32] = if win64 { &[3, 6, 7, 12, 13, 14, 15] } else { &[3, 12, 13, 14, 15] };
    let saved: Vec<u32> = preserved.iter().copied()
        .filter(|n| {
            ops.iter()
                .any(|o| matches!(o, Op::Reg(r) if !r.is_vector() && r.n == *n))
        })
        .collect();
    // Buffer pointer at -8, callee saves from -16, then output staging.
    let vectors: Vec<_> = (6..16)
        .filter(|n| win64 && ops.iter().any(|op| matches!(op, Op::Reg(r) if r.is_vector() && r.n == *n)))
        .collect();
    let gp_end = 16 + 8 * saved.len();
    let vec_base = gp_end.next_multiple_of(16);
    let staging = if vectors.is_empty() { gp_end } else { vec_base + 16 * vectors.len() };
    let mut stage_cursor = staging;
    let mut stage_offs = vec![0usize; ops.len()];
    for (i, op) in ops.iter().enumerate() {
        let Op::Reg(r) = op else { continue };
        if !outputs[i] {
            continue;
        }
        stage_cursor += r.slot_bytes();
        stage_offs[i] = stage_cursor;
    }
    let shadow = if win64 { 32 } else { 0 };
    let frame = (stage_cursor + shadow).next_multiple_of(16);
    let mut w = if win64 {
        format!("\t.intel_syntax noprefix\n\tpush rbp\n\t.seh_pushreg rbp\n\tmov rbp, rsp\n\tsub rsp, {frame}\n\t.seh_stackalloc {frame}\n")
    } else {
        format!("\t.intel_syntax noprefix\n\t.cfi_startproc\n\tpush rbp\n\t.cfi_def_cfa_offset 16\n\t.cfi_offset rbp, -16\n\tmov rbp, rsp\n\t.cfi_def_cfa_register rbp\n\tsub rsp, {frame}\n")
    };
    for (k, n) in saved.iter().enumerate() {
        let off = 16 + 8 * k;
        let reg = GPRS[*n as usize];
        let _ = writeln!(w, "\tmov qword ptr [rbp - {off}], {reg}");
        if win64 {
            let _ = writeln!(w, "\t.seh_savereg {reg}, {}", frame - off);
        } else {
            let _ = writeln!(w, "\t.cfi_offset {reg}, -{}", off + 16);
        }
    }
    for (k, n) in vectors.iter().enumerate() {
        let off = vec_base + 16 * (k + 1);
        let _ = writeln!(w, "\tmovdqu xmmword ptr [rbp - {off}], xmm{n}\n\t.seh_savexmm xmm{n}, {}", frame - off);
    }
    if win64 { w.push_str("\t.seh_endprologue\n"); }
    let _ = writeln!(w, "\tmov qword ptr [rbp - 8], {buffer}");
    // Load the input that overwrites the buffer register last.
    for last in [false, true] {
        for (i, op) in ops.iter().enumerate() {
            let Op::Reg(r) = op else { continue };
            if !inputs[i] || (!r.is_vector() && GPRS[r.n as usize] == buffer) != last {
                continue;
            }
            let off = buf_offs[i];
            match r.transfer_width() {
                None => {
                    let _ = writeln!(w, "\tmov {}, qword ptr [{buffer} + {off}]", GPRS[r.n as usize]);
                }
                Some(VecWidth::Xmm) => {
                    let _ = writeln!(w, "\tmovdqu xmm{}, xmmword ptr [{buffer} + {off}]", r.n);
                }
                Some(VecWidth::Ymm) => {
                    let _ = writeln!(w, "\tvmovdqu ymm{}, ymmword ptr [{buffer} + {off}]", r.n);
                }
                Some(VecWidth::Zmm) => {
                    let _ = writeln!(w, "\tvmovdqu64 zmm{}, zmmword ptr [{buffer} + {off}]", r.n);
                }
            }
        }
    }
    if att {
        w.push_str("\t.att_syntax prefix\n");
    }
    w.push_str(body);
    w.push_str("\n\t.intel_syntax noprefix\n");
    // Save ALL outputs before borrowing a register to reload the buffer.
    for (i, op) in ops.iter().enumerate() {
        let Op::Reg(r) = op else { continue };
        if !outputs[i] {
            continue;
        }
        let off = stage_offs[i];
        match r.transfer_width() {
            None => {
                let _ = writeln!(w, "\tmov qword ptr [rbp - {off}], {}", GPRS[r.n as usize]);
            }
            Some(VecWidth::Xmm) => {
                let _ = writeln!(w, "\tmovdqu xmmword ptr [rbp - {off}], xmm{}", r.n);
            }
            Some(VecWidth::Ymm) => {
                let _ = writeln!(w, "\tvmovdqu ymmword ptr [rbp - {off}], ymm{}", r.n);
            }
            Some(VecWidth::Zmm) => {
                let _ = writeln!(w, "\tvmovdqu64 zmmword ptr [rbp - {off}], zmm{}", r.n);
            }
        }
    }
    if outputs.iter().any(|o| *o) {
        w.push_str("\tmov rax, qword ptr [rbp - 8]\n");
        for (i, op) in ops.iter().enumerate() {
            let Op::Reg(r) = op else { continue };
            if !outputs[i] {
                continue;
            }
            let off = stage_offs[i];
            let buf_off = buf_offs[i];
            for part in 0..(r.transfer_bytes() / 8) {
                let _ = writeln!(
                    w,
                    "\tmov rdx, qword ptr [rbp - {}]\n\tmov qword ptr [rax + {}], rdx",
                    off - 8 * part,
                    buf_off + 8 * part
                );
            }
        }
    }
    // Clear upper YMM/ZMM state before legacy SSE restores (Win64 xmm6..15) or return.
    if any_wide_vec {
        w.push_str("\tvzeroupper\n");
    }
    for (k, n) in vectors.iter().enumerate() {
        let off = vec_base + 16 * (k + 1);
        let _ = writeln!(w, "\tmovdqu xmm{n}, xmmword ptr [rbp - {off}]");
    }
    for (k, n) in saved.iter().enumerate().rev() {
        let reg = GPRS[*n as usize];
        let _ = writeln!(w, "\tmov {reg}, qword ptr [rbp - {}]", 16 + 8 * k);
        if !win64 { let _ = writeln!(w, "\t.cfi_restore {reg}"); }
    }
    if win64 {
        let _ = writeln!(w, "\tadd rsp, {frame}\n\tpop rbp\n\tret\n\t.att_syntax prefix");
    } else {
        w.push_str("\tmov rsp, rbp\n\tpop rbp\n\t.cfi_def_cfa rsp, 8\n\t.cfi_restore rbp\n\tret\n\t.cfi_endproc\n\t.att_syntax prefix\n");
    }
    w
}

/// A Win64 helper in its own `discard` COMDAT, with its unwind records.
/// For MSVC (assembled by clang) the COMDAT is named after the helper: clang
/// then makes `.pdata` / `.xdata` associative to it, so they go when the
/// linker keeps another object's copy. With `.linkonce` they are plain
/// sections, which lld-link refuses ("relocation against symbol in discarded
/// section"). GNU as only takes `.linkonce`.
fn coff_wrapper(sym: &str, body: &str, msvc: bool) -> String {
    let section = if msvc {
        format!("\t.section .text${sym},\"xr\",discard,{sym}\n")
    } else {
        format!("\t.section .text${sym},\"xr\"\n\t.linkonce discard\n")
    };
    format!("{section}\t.globl {sym}\n\t.p2align 4\n\t.seh_proc {sym}\n{sym}:\n{body}\n\t.seh_endproc\n")
}

pub(crate) fn codegen<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    template: &[InlineAsmTemplatePiece],
    operands: &[InlineAsmOperand<'tcx>],
    options: InlineAsmOptions,
    span: rustc_span::Span,
    allow_wrapper: bool,
) -> bool {
    if fx.tcx.sess.target.arch != rustc_target::spec::Arch::X86_64 {
        return false;
    }
    let darwin = fx.tcx.sess.target.is_like_darwin;
    let win64 = crate::is_win64(&fx.tcx.sess.target);
    if !darwin && !win64 && fx.tcx.sess.target.binary_format != rustc_target::spec::BinaryFormat::Elf {
        return false;
    }
    let mut early_used = [0u32; 2];
    let mut late_used = [0u32; 2];
    let mut ops = Vec::new();
    let mut pending = Vec::new();
    let mut syms = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let (early, late) = match op {
            InlineAsmOperand::In { .. } => (true, false),
            InlineAsmOperand::Out { late: true, .. } => (false, true),
            InlineAsmOperand::Out { late: false, .. } | InlineAsmOperand::InOut { .. } => {
                (true, true)
            }
            _ => (false, false),
        };
        let parsed = match op {
            InlineAsmOperand::In { reg, .. }
            | InlineAsmOperand::Out { reg, .. }
            | InlineAsmOperand::InOut { reg, .. } => match reg {
                InlineAsmRegOrRegClass::RegClass(InlineAsmRegClass::X86(c)) => {
                    let (kind, abcd) = match c {
                        X86InlineAsmRegClass::reg => (RegKind::Gpr { byte: false }, false),
                        X86InlineAsmRegClass::reg_abcd => (RegKind::Gpr { byte: false }, true),
                        X86InlineAsmRegClass::reg_byte => (RegKind::Gpr { byte: true }, false),
                        X86InlineAsmRegClass::xmm_reg => (RegKind::Vec(VecWidth::Xmm), false),
                        X86InlineAsmRegClass::ymm_reg => (RegKind::Vec(VecWidth::Ymm), false),
                        X86InlineAsmRegClass::zmm_reg => (RegKind::Vec(VecWidth::Zmm), false),
                        _ => return false,
                    };
                    pending.push(Pending {
                        idx: i,
                        kind,
                        abcd,
                        early,
                        late,
                    });
                    Op::Ignored
                }
                InlineAsmRegOrRegClass::Reg(r) => {
                    if matches!(op, InlineAsmOperand::Out { place: None, .. }) {
                        match explicit_clobber(&r.name()) {
                            Some(Clobber::Tracked(reg)) => {
                                mark_used(reg, early, late, &mut early_used, &mut late_used);
                                Op::Reg(reg)
                            }
                            Some(Clobber::UpperVec(n)) => {
                                mark_used_idx(true, n, early, late, &mut early_used, &mut late_used);
                                Op::Ignored
                            }
                            Some(Clobber::Ignored) => Op::Ignored,
                            None => return false,
                        }
                    } else {
                        let Some(reg) = parse_explicit_register(&r.name()) else {
                            return false;
                        };
                        mark_used(reg, early, late, &mut early_used, &mut late_used);
                        Op::Reg(reg)
                    }
                }
                _ => return false,
            },
            InlineAsmOperand::Const { value } => {
                let v = crate::constant::codegen_constant_operand(fx, value);
                if !v.layout().backend_repr.is_scalar() {
                    return false;
                }
                let v = v.load_scalar(fx);
                let Some(&InstData::Iconst { imm, .. }) = fx.bcx.func.value_inst_data(v) else {
                    return false;
                };
                Op::Text(crate::asm::const_operand_value(fx, value, imm).to_string())
            }
            InlineAsmOperand::SymFn { value } => {
                let ty = fx.monomorphize(value.const_.ty());
                let &rustc_middle::ty::FnDef(def_id, args) = ty.kind() else {
                    return false;
                };
                let Some(args) = args.no_bound_vars() else {
                    return false;
                };
                let f = rustc_middle::ty::Instance::expect_resolve(
                    fx.tcx,
                    rustc_middle::ty::TypingEnv::fully_monomorphized(),
                    def_id,
                    args,
                    value.span,
                );
                let name = crate::instance_symbol_name(fx.tcx, f);
                let text = crate::asm_symbol_name(name, darwin);
                syms.push(inline::Sym { text: text.clone(), name: name.to_string(), target: inline::SymTarget::Fn(f) });
                Op::Text(text)
            }
            InlineAsmOperand::SymStatic { def_id } => {
                if fx.tcx.is_thread_local_static(*def_id) {
                    return false;
                }
                let name = crate::instance_symbol_name(fx.tcx, rustc_middle::ty::Instance::mono(fx.tcx, *def_id));
                let text = crate::asm_symbol_name(name, darwin);
                syms.push(inline::Sym { text: text.clone(), name: name.to_string(), target: inline::SymTarget::Static(*def_id) });
                Op::Text(text)
            }
            InlineAsmOperand::Label { .. } => return false,
        };
        ops.push(parsed);
    }
    if !allocate_pending(&mut ops, pending, early_used, late_used) {
        return false;
    }
    let att = options.contains(InlineAsmOptions::ATT_SYNTAX);
    let mut body = String::new();
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => body.push_str(s),
            InlineAsmTemplatePiece::Placeholder {
                operand_idx,
                modifier,
                ..
            } => match &ops[*operand_idx] {
                Op::Reg(r) => {
                    let Some(name) = r.name(*modifier) else {
                        return false;
                    };
                    if att {
                        body.push('%');
                    }
                    body.push_str(&name);
                }
                Op::Text(t) => body.push_str(t),
                Op::Ignored => return false,
            },
        }
    }
    let inputs: Vec<_> = operands
        .iter()
        .map(|o| {
            matches!(
                o,
                InlineAsmOperand::In { .. } | InlineAsmOperand::InOut { .. }
            )
        })
        .collect();
    let outputs: Vec<_> = operands
        .iter()
        .map(|o| {
            matches!(
                o,
                InlineAsmOperand::Out { place: Some(_), .. }
                    | InlineAsmOperand::InOut {
                        out_place: Some(_),
                        ..
                    }
            )
        })
        .collect();
    // std's Windows fast-fail template spells the immediate with LLVM's
    // dollar escaping. GAS Intel syntax takes the unprefixed immediate.
    if win64 && !att && body.trim() == "int $$0x29" {
        body = "int 0x29".into();
    }
    let reason = match inline::codegen(fx, &body, att, &ops, operands, options, &syms) {
        inline::Outcome::Inlined => return true,
        inline::Outcome::Failed => return false,
        inline::Outcome::OutOfLine(_) if !allow_wrapper => return false,
        inline::Outcome::OutOfLine(reason) => reason,
    };
    // Out of line, `rsp`, `rbp` and the current address would be the wrapper's.
    if inline::reads_frame(&body) {
        fx.tcx.dcx().span_fatal(
            span,
            format!("rustc_codegen_whizzler cannot emit this `asm!` in place ({reason}), and it reads rsp, rbp or a rip-relative address that a wrapper function would change"),
        );
    }
    for s in &syms {
        fx.mcx.asm_syms.push(s.name.clone());
    }
    let w = render_asm_wrapper(&body, &ops, &inputs, &outputs, att, win64);
    let hash = {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        w.hash(&mut h);
        h.finish()
    };
    let name = format!("__whizzler_asm_x86_{hash:016x}");
    let sym = if darwin {
        format!("_{name}")
    } else {
        name.clone()
    };
    let text = if win64 {
        coff_wrapper(&sym, &w, fx.tcx.sess.target.is_like_msvc)
    } else if darwin {
        format!(
            "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 4\n{sym}:\n{w}"
        )
    } else {
        format!(
            "\t.section .text.{sym},\"axG\",@progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},@function\n\t.p2align 4\n{sym}:\n{w}\t.size {sym}, .-{sym}\n"
        )
    };
    enum OutKind {
        Scalar(Type),
        WideVec,
    }
    let (buf_offs, buf_size) = buffer_layout(&ops, &inputs, &outputs);
    let buf = fx.create_stack_slot(buf_size as u32, 16);
    let mut outs = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let Op::Reg(r) = ops[i] else { continue };
        let (input, output) = match op {
            InlineAsmOperand::In { value, .. } => (Some(value), None),
            InlineAsmOperand::InOut {
                in_value,
                out_place,
                ..
            } => (Some(in_value), *out_place),
            InlineAsmOperand::Out { place, .. } => (None, *place),
            _ => (None, None),
        };
        let slot = buf.offset_i64(fx, buf_offs[i] as i64);
        if let Some(value) = input {
            let v = codegen_operand(fx, value);
            let layout = v.layout();
            let bytes = layout.size.bytes();
            if let Some(width) = r.transfer_width() {
                let width_bytes = width.bytes() as u64;
                if bytes > width_bytes {
                    return false;
                }
                if bytes > 16 {
                    if !matches!(bytes, 32 | 64)
                        || !matches!(layout.backend_repr, BackendRepr::SimdVector { .. })
                    {
                        return false;
                    }
                    let (src_ptr, _) = v.force_stack(fx);
                    fx.emit_memcpy(slot, src_ptr, bytes, layout.align.bytes().min(16));
                    if bytes < width_bytes {
                        let z = emit_zero_const(fx, Type::V128);
                        let mut off = bytes;
                        while off < width_bytes {
                            slot.offset_i64(fx, off as i64)
                                .store(fx, z, whizzler_ir::MemFlags::default());
                            off += 16;
                        }
                    }
                } else {
                    let Some((carrier, v)) = to_carrier(fx, v, Class::Vreg) else {
                        return false;
                    };
                    if carrier != Type::V128 || width_bytes > 16 {
                        let z = emit_zero_const(fx, Type::V128);
                        let mut off = if carrier == Type::V128 { 16 } else { 0 };
                        while off < width_bytes {
                            slot.offset_i64(fx, off as i64)
                                .store(fx, z, whizzler_ir::MemFlags::default());
                            off += 16;
                        }
                    }
                    slot.store(fx, v, whizzler_ir::MemFlags::default());
                }
            } else {
                let Some((carrier, mut v)) = to_carrier(fx, v, Class::Gpr) else {
                    return false;
                };
                if carrier != Type::I64 {
                    v = fx.bcx.int_cast(v, Type::I64, false);
                }
                slot.store(fx, v, whizzler_ir::MemFlags::default());
            }
        }
        if let Some(place) = output {
            let place = codegen_place(fx, place);
            let layout = place.layout();
            let bytes = layout.size.bytes();
            let out_kind = if let Some(width) = r.transfer_width() {
                let width_bytes = width.bytes() as u64;
                if bytes > width_bytes {
                    return false;
                }
                if bytes > 16 {
                    if !matches!(bytes, 32 | 64)
                        || !matches!(layout.backend_repr, BackendRepr::SimdVector { .. })
                    {
                        return false;
                    }
                    OutKind::WideVec
                } else {
                    let Some(carrier) = carrier_of(fx, layout, Class::Vreg) else {
                        return false;
                    };
                    OutKind::Scalar(carrier)
                }
            } else {
                let Some(carrier) = carrier_of(fx, layout, Class::Gpr) else {
                    return false;
                };
                OutKind::Scalar(carrier)
            };
            outs.push((i, out_kind, place));
        }
    }
    if !fx.mcx.asm.iter().any(|(n, _)| *n == name) {
        fx.mcx.asm.push((name.clone(), text));
    }
    let addr = buf.get_addr(fx);
    fx.lib_call(&name, &[Type::I64], &[], &[addr]);
    for (i, out_kind, place) in outs {
        let slot = buf.offset_i64(fx, buf_offs[i] as i64);
        match out_kind {
            OutKind::Scalar(carrier) => {
                let v = slot.load(fx, carrier, whizzler_ir::MemFlags::default());
                let v = from_carrier(fx, v, place.layout());
                place.write_cvalue(fx, CValue::by_val(v, place.layout()));
            }
            OutKind::WideVec => {
                place.write_cvalue(fx, CValue::by_ref(slot, place.layout()));
            }
        }
    }
    true
}

#[path = "asm_x86_inline.rs"]
mod inline;


/// The MinGW x64 Rust target guarantees cmpxchg16b. Write the observed
/// pair back to expected on both paths, just like the outlined AArch64 CAS.
pub(crate) fn win64_compare_exchange_128(fx: &mut FunctionCx<'_, '_, '_>, ptr: Value, expected: Value, desired: Value) {
    const NAME: &str = "__whizzler_win64_cmpxchg16b";
    if !fx.mcx.asm.iter().any(|(name, _)| name == NAME) {
        let body = r#"
    .intel_syntax noprefix
    push rbx
    .seh_pushreg rbx
    .seh_endprologue
    mov r10, rcx
    mov r11, rdx
    mov rax, [r11]
    mov rdx, [r11 + 8]
    mov rbx, [r8]
    mov rcx, [r8 + 8]
    lock cmpxchg16b [r10]
    mov [r11], rax
    mov [r11 + 8], rdx
    pop rbx
    ret
    .att_syntax prefix
"#;
        fx.mcx.asm.push((NAME.into(), coff_wrapper(NAME, body, fx.tcx.sess.target.is_like_msvc)));
    }
    fx.lib_call(NAME, &[Type::PTR; 3], &[], &[ptr, expected, desired]);
}

/// Conversion of contiguous half/float lanes. Extension needs baseline x86
/// only; explicit F16C truncation uses packed chunks and a bounded scalar tail.
fn f16_body(from_half: bool, lanes: u64, rounding: u8, win64: bool) -> String {
    let mut s = String::from("\t.intel_syntax noprefix\n");
    let (src, dst, end) = if win64 {
        s.push_str("\t.seh_endprologue\n\tmov r10, rcx\n\tmov r11, rdx\n");
        ("r10", "r11", "")
    } else {
        s.push_str("\t.cfi_startproc\n");
        ("rdi", "rsi", "\t.cfi_endproc\n")
    };
    if from_half {
        // Baseline x86-64: simd_cast does not itself promise F16C. Every
        // binary16 value is exactly representable in f32; normalize the
        // ten-bit subnormal significand with BSR and preserve NaN payloads.
        let _ = writeln!(
            s,
            "\txor r9d, r9d\n2:\n\tmovzx eax, word ptr [{src} + r9*2]\n\tmov edx, eax\n\tand edx, 32768\n\tshl edx, 16\n\tand eax, 32767\n\tcmp eax, 31744\n\tjae 4f\n\tcmp eax, 1024\n\tjb 3f\n\tshl eax, 13\n\tadd eax, 939524096\n\tjmp 6f\n3:\n\ttest eax, eax\n\tjz 6f\n\tbsr ecx, eax\n\tlea r8d, [rcx + 103]\n\tshl r8d, 23\n\tneg ecx\n\tadd ecx, 23\n\tshl eax, cl\n\tand eax, 8388607\n\tor eax, r8d\n\tjmp 6f\n4:\n\tand eax, 1023\n\tshl eax, 13\n\tor eax, 2139095040\n6:\n\tor eax, edx\n\tmov dword ptr [{dst} + r9*4], eax\n\tinc r9\n\tcmp r9, {lanes}\n\tjb 2b\n\tret\n{end}\t.att_syntax prefix"
        );
        return s;
    }
    let mut i = 0;
    while i + 4 <= lanes {
        let _ = writeln!(s, "\tvmovups xmm0, xmmword ptr [{src} + {}]\n\tvcvtps2ph xmm0, xmm0, {rounding}\n\tvmovq qword ptr [{dst} + {}], xmm0", i * 4, i * 2);
        i += 4;
    }
    while i < lanes {
        let _ = writeln!(s, "\tvmovss xmm0, dword ptr [{src} + {}]\n\tvcvtps2ph xmm0, xmm0, {rounding}\n\tvmovd eax, xmm0\n\tmov word ptr [{dst} + {}], ax", i * 4, i * 2);
        i += 1;
    }
    let _ = writeln!(s, "\tvzeroupper\n\tret\n{end}\t.att_syntax prefix\n");
    s
}

pub(crate) fn f16_convert(
    fx: &mut FunctionCx<'_, '_, '_>,
    from_half: bool,
    lanes: u64,
    rounding: u8,
    src: Value,
    dst: Value,
) {
    let name = format!(
        "__whizzler_f16_{}_{}_{rounding}",
        if from_half { "extend" } else { "truncate" },
        lanes
    );
    if !fx.mcx.asm.iter().any(|(n, _)| *n == name) {
        let win64 = crate::is_win64(&fx.tcx.sess.target);
        let w = f16_body(from_half, lanes, rounding, win64);
        let darwin = fx.tcx.sess.target.is_like_darwin;
        let sym = if darwin {
            format!("_{name}")
        } else {
            name.clone()
        };
        let text = if win64 {
            coff_wrapper(&sym, &w, fx.tcx.sess.target.is_like_msvc)
        } else if darwin {
            format!(
                "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 4\n{sym}:\n{w}"
            )
        } else {
            format!(
                "\t.section .text.{sym},\"axG\",@progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},@function\n\t.p2align 4\n{sym}:\n{w}\t.size {sym}, .-{sym}\n"
            )
        };
        fx.mcx.asm.push((name.clone(), text));
    }
    fx.lib_call(&name, &[Type::PTR, Type::PTR], &[], &[src, dst]);
}

/// Adds the assembly routine `name` to the module once: a weak, hidden function, so every module that needs the
/// same routine carries a copy and the linker keeps one. `body` is the code from the first instruction to `ret`,
/// with its own syntax and CFI directives. System V targets (ELF and Mach-O).
pub(crate) fn native_routine(fx: &mut FunctionCx<'_, '_, '_>, name: &str, body: &str) {
    if fx.mcx.asm.iter().any(|(n, _)| n == name) {
        return;
    }
    let text = if fx.tcx.sess.target.is_like_darwin {
        let sym = format!("_{name}");
        format!("\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 4\n{sym}:\n{body}")
    } else {
        format!("\t.section .text.{name},\"axG\",@progbits,{name},comdat\n\t.weak {name}\n\t.hidden {name}\n\t.type {name},@function\n\t.p2align 4\n{name}:\n{body}\t.size {name}, .-{name}\n")
    };
    fx.mcx.asm.push((name.to_string(), text));
}
