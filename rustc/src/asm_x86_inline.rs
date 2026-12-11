//! `asm!` in place: the template, with its operands' registers, is assembled once by the system assembler, and its bytes and relocations travel to the x86-64 backend in the callee name of a call (`whizzler_x86_64::asm`).
use super::*;
use std::sync::{Arc, Mutex, OnceLock};

/// `whizzler_x86_64::X86_ASM_PREFIX`.
const PREFIX: &str = "__whizzler_x86_asm_";

pub(super) enum SymTarget<'tcx> {
    Fn(rustc_middle::ty::Instance<'tcx>),
    Static(rustc_span::def_id::DefId),
}

/// A `sym` operand: its spelling in the template, its symbol name, and what it names.
pub(super) struct Sym<'tcx> {
    pub text: String,
    pub name: String,
    pub target: SymTarget<'tcx>,
}

pub(super) enum Outcome {
    Inlined,
    /// An operand has no carrier type, after code for the operands was emitted.
    Failed,
    OutOfLine(&'static str),
}

#[derive(Debug, PartialEq)]
struct Assembled {
    code: Vec<u8>,
    /// (offset of the 32-bit field, kind `c`/`p`/`g`, symbol, ELF addend).
    relocs: Vec<(u32, char, String, i64)>,
}

/// The machine code of `text` alone, or why it cannot go in place.
fn assemble(triple: &str, text: &str) -> Result<Arc<Assembled>, &'static str> {
    type Cache = Mutex<rustc_hash::FxHashMap<(String, String), Result<Arc<Assembled>, &'static str>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let key = (triple.to_string(), text.to_string());
    if let Some(r) = CACHE.get_or_init(Default::default).lock().unwrap().get(&key) {
        return r.clone();
    }
    let r = run_assembler(triple, text).and_then(|o| extract_assembled_text(&o)).map(Arc::new);
    CACHE.get_or_init(Default::default).lock().unwrap().insert(key, r.clone());
    r
}

pub(crate) struct TempDir(std::path::PathBuf);

impl TempDir {
    pub(crate) fn new() -> Result<Self, &'static str> {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        let pid = std::process::id();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt as _;
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            builder
        };
        #[cfg(not(unix))]
        let builder = std::fs::DirBuilder::new();
        for _ in 0..32 {
            let mut h = RandomState::new().build_hasher();
            h.write_u64(N.fetch_add(1, Ordering::Relaxed));
            let path = base.join(format!("whizzler-inline-asm-{pid}-{:016x}", h.finish()));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => break,
            }
        }
        Err("cannot create temporary directory for inline assembly")
    }

}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_assembler(triple: &str, text: &str) -> Result<Vec<u8>, &'static str> {
    let dir = TempDir::new()?;
    let src = dir.0.join("in.s");
    let out = dir.0.join("out.o");
    std::fs::write(&src, text).map_err(|_| "cannot write temporary assembly file")?;
    let mut cmd = crate::driver::assembler_command(triple, crate::driver::target_c_compiler(triple, |v| std::env::var_os(v)));
    cmd.arg("-c").arg(&src).arg("-o").arg(&out);
    cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    let ok = cmd.status().map_err(|_| "no system assembler")?.success();
    let bytes = std::fs::read(&out);
    match bytes {
        Ok(b) if ok => Ok(b),
        _ => Err("the system assembler rejects the template alone"),
    }
}

/// One non-empty text section, no data, no symbol definitions, relocations only against undefined symbols.
fn extract_assembled_text(obj: &[u8]) -> Result<Assembled, &'static str> {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget, SectionKind, SymbolKind};
    let file = object::File::parse(obj).map_err(|_| "unreadable assembler output")?;
    let mut text = None;
    for s in file.sections() {
        match s.kind() {
            _ if s.size() == 0 => {}
            SectionKind::Text if text.is_none() => text = Some(s),
            SectionKind::Metadata | SectionKind::Note | SectionKind::Linker | SectionKind::Debug | SectionKind::DebugString | SectionKind::OtherString => {}
            _ => return Err("the template emits data or a second section"),
        }
    }
    if file.symbols().any(|s| s.section_index().is_some() && !matches!(s.kind(), SymbolKind::Section | SymbolKind::File)) {
        return Err("the template defines a symbol");
    }
    let Some(text) = text else { return Ok(Assembled { code: Vec::new(), relocs: Vec::new() }) };
    let code = text.data().map_err(|_| "unreadable assembler output")?.to_vec();
    let mut relocs = Vec::new();
    for (offset, r) in text.relocations() {
        let RelocationTarget::Symbol(idx) = r.target() else { return Err("a relocation that is not against a symbol") };
        let sym = file.symbol_by_index(idx).map_err(|_| "unreadable assembler output")?;
        let kind = match r.flags() {
            _ if r.size() != 32 || !sym.is_undefined() => return Err("a relocation that is not a 32-bit reference to an operand"),
            RelocationFlags::Elf { r_type: object::elf::R_X86_64_PC32 } => 'p',
            RelocationFlags::Elf { r_type: object::elf::R_X86_64_PLT32 } => 'c',
            RelocationFlags::Elf {
                r_type: object::elf::R_X86_64_GOTPCREL | object::elf::R_X86_64_GOTPCRELX | object::elf::R_X86_64_REX_GOTPCRELX,
            } => 'g',
            _ => return Err("a relocation kind the x86-64 backend does not emit"),
        };
        let name = sym.name().map_err(|_| "unreadable assembler output")?.to_string();
        relocs.push((u32::try_from(offset).map_err(|_| "template too large")?, kind, name, r.addend()));
    }
    Ok(Assembled { code, relocs })
}

/// Lowercase statements of a template, comments removed.
fn statements(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in body.to_ascii_lowercase().lines() {
        let mut line = line.to_string();
        while let Some(a) = line.find("/*") {
            let end = line[a..].find("*/").map_or(line.len(), |e| a + e + 2);
            line.replace_range(a..end, " ");
        }
        let cut = [line.find("//"), line.find('#')].into_iter().flatten().min().unwrap_or(line.len());
        out.extend(line[..cut].split(';').map(str::trim).filter(|s| !s.is_empty()).map(String::from));
    }
    out
}

fn tokens(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$'))).filter(|t| !t.is_empty())
}

const FRAME_POINTER: [&str; 4] = ["rbp", "ebp", "bp", "bpl"];
const STACK_POINTER: [&str; 4] = ["rsp", "esp", "sp", "spl"];

fn names_register(body: &str, regs: &[&str]) -> bool {
    statements(body).iter().any(|s| tokens(s).any(|t| regs.contains(&t.trim_start_matches('$'))))
}

fn is_asm_keyword_or_reg(t: &str) -> bool {
    let t = t.trim_start_matches('$');
    let numbered = |p: &str, max: u32| t.strip_prefix(p).and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| n < max);
    let gpr = |n: &str| n.strip_prefix('r').and_then(|n| n.trim_end_matches(['d', 'w', 'b']).parse::<u32>().ok()).is_some_and(|n| (8..16).contains(&n));
    GPRS.contains(&t) || GPR32.contains(&t) || GPR16.contains(&t) || GPR8.contains(&t) || gpr(t)
        || ["ah", "bh", "ch", "dh", "rip", "eip", "cs", "ds", "es", "fs", "gs", "ss", "st", "ptr", "offset", "byte", "word", "dword", "qword", "tbyte", "fword", "oword", "xmmword", "ymmword", "zmmword", "lock", "rep", "repe", "repz", "repne", "repnz", "notrack"].contains(&t)
        || numbered("xmm", 32) || numbered("ymm", 32) || numbered("zmm", 32) || numbered("mm", 8) || numbered("k", 8)
}

/// An operand naming a symbol or local label (`sym`, `1f`, `.Lx`), as opposed to registers and numbers.
fn is_symbolic_operand(t: &str) -> bool {
    let t = t.trim_start_matches('$');
    let label = t.len() > 1 && t[..t.len() - 1].bytes().all(|b| b.is_ascii_digit()) && t.ends_with(['f', 'b']);
    label || (t.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_' || c == '.') && t != "." && !is_asm_keyword_or_reg(t))
}

/// Strip leading `label:` prefixes from a trimmed assembly statement.
fn strip_labels(mut s: &str) -> &str {
    loop {
        let Some((head, tail)) = s.split_once(':') else { return s };
        let head = head.trim();
        if !head.is_empty() && head.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')) {
            s = tail.trim_start();
        } else {
            return s;
        }
    }
}

/// Reads `rsp`, `rbp` (any width), or the current address: a rip-relative operand without a symbol.
pub(super) fn reads_frame(body: &str) -> bool {
    names_register(body, &FRAME_POINTER) || names_register(body, &STACK_POINTER)
        || statements(body).iter().any(|s| {
            let s = strip_labels(s);
            let rest: Vec<&str> = tokens(s).skip_while(|t| is_asm_keyword_or_reg(t)).skip(1).collect();
            rest.iter().any(|t| matches!(*t, "rip" | "eip")) && !rest.iter().any(|t| is_symbolic_operand(t))
        })
}

fn encode_bytes_hex(code: &[u8]) -> String {
    code.iter().fold(String::with_capacity(code.len() * 2), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

pub(super) fn codegen<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    body: &str,
    att: bool,
    ops: &[Op],
    operands: &[InlineAsmOperand<'tcx>],
    options: InlineAsmOptions,
    syms: &[Sym<'tcx>],
) -> Outcome {
    if options.contains(InlineAsmOptions::MAY_UNWIND) {
        return Outcome::OutOfLine("it may unwind");
    }
    for (op, o) in ops.iter().zip(operands) {
        if matches!(op, Op::Reg(r) if r.is_wide_vector()) {
            return Outcome::OutOfLine("a wide vector operand");
        }
        let carries = matches!(o, InlineAsmOperand::In { .. } | InlineAsmOperand::InOut { .. } | InlineAsmOperand::Out { place: Some(_), .. });
        if carries && matches!(op, Op::Reg(r) if r.n == if r.is_vector() { 15 } else { 11 }) {
            return Outcome::OutOfLine("an operand is in r11 or xmm15");
        }
    }
    if statements(body).iter().any(|s| tokens(s).any(|t| matches!(t, ".align" | ".p2align" | ".balign" | ".org"))) {
        return Outcome::OutOfLine("the template aligns its code");
    }
    let text = format!(".intel_syntax noprefix\n{}{body}\n", if att { ".att_syntax prefix\n" } else { "" });
    let triple = rustc_codegen_ssa::back::versioned_llvm_target(fx.tcx.sess);
    let asm = match assemble(&triple, &text) {
        Ok(a) => a,
        Err(e) => return Outcome::OutOfLine(e),
    };
    if !asm.relocs.is_empty() && fx.tcx.sess.target.binary_format != rustc_target::spec::BinaryFormat::Elf {
        return Outcome::OutOfLine("symbol operands outside ELF");
    }
    let mut referenced: Vec<usize> = Vec::new();
    for (_, _, name, _) in &asm.relocs {
        let Some(k) = syms.iter().position(|s| s.text == *name) else {
            return Outcome::OutOfLine("the template names a symbol that is not an operand");
        };
        if !referenced.contains(&k) {
            referenced.push(k);
        }
    }
    let mut desc = format!("{PREFIX}{}", encode_bytes_hex(&asm.code));
    let (mut params, mut args, mut rets, mut outs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, op) in operands.iter().enumerate() {
        let Op::Reg(r) = ops[i] else { continue };
        let (input, output, clobbered) = match op {
            InlineAsmOperand::In { value, .. } => (Some(value), None, false),
            InlineAsmOperand::InOut { in_value, out_place, .. } => (Some(in_value), *out_place, out_place.is_none()),
            InlineAsmOperand::Out { place, .. } => (None, *place, place.is_none()),
            _ => (None, None, false),
        };
        let letter = |t: Type| match t {
            Type::F32 => 's',
            Type::F64 => 'd',
            Type::V128 => 'v',
            _ => 'q',
        };
        if let Some(value) = input {
            let v = codegen_operand(fx, value);
            let Some((carrier, mut v)) = to_carrier(fx, v, r.class()) else { return Outcome::Failed };
            let ty = if r.is_vector() { carrier } else { Type::I64 };
            if ty != carrier {
                v = fx.bcx.int_cast(v, ty, false);
            }
            let _ = write!(desc, "_i{}{}", letter(ty), r.n);
            params.push(ty);
            args.push(v);
        }
        if let Some(place) = output {
            let place = codegen_place(fx, place);
            let Some(carrier) = carrier_of(fx, place.layout(), r.class()) else { return Outcome::Failed };
            let ty = if r.is_vector() { carrier } else { Type::I64 };
            let _ = write!(desc, "_o{}{}", letter(ty), r.n);
            rets.push(ty);
            outs.push(place);
        } else if clobbered {
            let _ = write!(desc, "_k{}{}", if r.is_vector() { 'x' } else { 'g' }, r.n);
        }
    }
    for &k in &referenced {
        let sym = match syms[k].target {
            SymTarget::Fn(f) => whizzler_ir::Symbol::Func(fx.mcx.get_func(f)),
            SymTarget::Static(def_id) => whizzler_ir::Symbol::Data(crate::constant::data_id_for_static(fx.mcx, def_id, false)),
        };
        desc.push_str("_s");
        params.push(Type::PTR);
        args.push(fx.symbol_addr(sym));
    }
    let regs = args.len() - referenced.len();
    for (offset, kind, name, addend) in &asm.relocs {
        let arg = regs + referenced.iter().position(|&k| syms[k].text == *name).unwrap();
        // The backend's addend leaves out the 4-byte bias of a field that ends its instruction.
        let addend = addend + 4;
        let _ = write!(desc, "_r{offset}{kind}{arg}a{}{}", if addend < 0 { "m" } else { "" }, addend.unsigned_abs());
    }
    if !options.contains(InlineAsmOptions::NOSTACK) || names_register(body, &FRAME_POINTER) {
        desc.push_str("_t");
    }
    let results = fx.lib_call(&desc, &params, &rets, &args);
    for (v, place) in results.into_iter().zip(outs) {
        let v = from_carrier(fx, v, place.layout());
        place.write_cvalue(fx, CValue::by_val(v, place.layout()));
    }
    Outcome::Inlined
}
