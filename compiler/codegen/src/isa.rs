//! The ISA interface and its output: compiled functions with symbolic
//! relocations.

use std::any::Any;
use std::fmt;

use whizzler_ir::{DataId, FuncId, Function, ModuleDecls};

use crate::triple::Triple;

/// Runtime-library functions the backend may call on its own (memcpy for
/// large copies, i128 division, ...). Names are C-level symbol names; the
/// object writer adds the platform prefix (`_` on Mach-O).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum LibCall {
    Memcpy,
    Memmove,
    Memset,
    /// `u128 / u128` (compiler-builtins).
    Udivti3,
    /// `i128 / i128`
    Divti3,
    /// `u128 % u128`
    Umodti3,
    /// `i128 % i128`
    Modti3,
    /// f64 -> i128 (saturating in compiler-builtins' Rust implementation)
    FixDfTi,
    FixUnsDfTi,
    FixSfTi,
    FixUnsSfTi,
    FloatTiDf,
    FloatUnTiDf,
    FloatTiSf,
    FloatUnTiSf,
    /// Not a function: the `_tls_index` variable of a Windows image (the
    /// module's slot in the thread's TLS array).
    WinTlsIndex,
    /// MinGW stack probe, taking the frame size in rax.
    WinChkstk,
    /// MSVC x64 stack probe (`__chkstk`), taking the frame size in rax.
    WinChkstkMsvc,
    /// `__tls_get_addr`: the address of a thread-local variable (ELF
    /// general-dynamic TLS on x86-64); called by its own code sequence.
    TlsGetAddr,
    /// Not a function: the stack-protector guard `__stack_chk_guard`. A
    /// `call` of its reserved id is the guard load of
    /// [`crate::stack_protect`], which the ISA expands in place.
    StackChkGuard,
    /// `__stack_chk_fail()`: a stack-protector canary was overwritten.
    StackChkFail,
    /// Not a function: the Windows stack-protector guard
    /// `__security_cookie`.
    SecurityCookie,
    /// `__security_check_cookie(cookie)` (Windows MSVC).
    SecurityCheckCookie,
}

impl LibCall {
    pub fn symbol_name(self) -> &'static str {
        match self {
            LibCall::Memcpy => "memcpy",
            LibCall::Memmove => "memmove",
            LibCall::Memset => "memset",
            LibCall::Udivti3 => "__udivti3",
            LibCall::Divti3 => "__divti3",
            LibCall::Umodti3 => "__umodti3",
            LibCall::Modti3 => "__modti3",
            LibCall::FixDfTi => "__fixdfti",
            LibCall::FixUnsDfTi => "__fixunsdfti",
            LibCall::FixSfTi => "__fixsfti",
            LibCall::FixUnsSfTi => "__fixunssfti",
            LibCall::FloatTiDf => "__floattidf",
            LibCall::FloatUnTiDf => "__floatuntidf",
            LibCall::FloatTiSf => "__floattisf",
            LibCall::FloatUnTiSf => "__floatuntisf",
            LibCall::WinChkstk => "___chkstk_ms",
            LibCall::WinChkstkMsvc => "__chkstk",
            LibCall::WinTlsIndex => "_tls_index",
            LibCall::TlsGetAddr => "__tls_get_addr",
            LibCall::StackChkGuard => "__stack_chk_guard",
            LibCall::StackChkFail => "__stack_chk_fail",
            LibCall::SecurityCookie => "__security_cookie",
            LibCall::SecurityCheckCookie => "__security_check_cookie",
        }
    }

    /// The symbol names a data object, not a function.
    pub fn is_data(self) -> bool {
        matches!(self, LibCall::WinTlsIndex | LibCall::StackChkGuard | LibCall::SecurityCookie)
    }

    /// Calls never return.
    pub fn noreturn(self) -> bool {
        matches!(self, LibCall::StackChkFail)
    }
}

/// What a relocation points at.
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum RelocTarget {
    Func(FuncId),
    Data(DataId),
    LibCall(LibCall),
    /// WebAssembly `__stack_pointer` global.
    WasmStackPointer,
    /// WebAssembly `__indirect_function_table` table.
    WasmIndirectTable,
    /// WebAssembly indirect-call signature index (into the function's `Wasm` metadata).
    WasmType(u32),
    /// WebAssembly object-local unsigned 64x64->high64 multiply helper.
    WasmUmulhi64,
}

/// Relocation kinds. Names follow the instruction field being patched, not a
/// particular object format; the object writer maps them to e.g.
/// `ARM64_RELOC_*` (Mach-O) or `R_AARCH64_*` (ELF).
#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum RelocKind {
    /// AArch64 `bl`/`b` imm26.
    Arm64Call26,
    /// AArch64 `adrp` page of the symbol.
    Arm64Page21,
    /// AArch64 low 12 bits of the symbol address (`add`/`ldr`/`str` imm12).
    Arm64PageOff12,
    /// AArch64 `adrp` page of the symbol's GOT entry.
    Arm64GotPage21,
    /// AArch64 `ldr` offset of the symbol's GOT entry.
    Arm64GotPageOff12,
    /// AArch64 `adrp` page of a thread-local variable descriptor (Mach-O TLVP).
    Arm64TlvPage21,
    /// AArch64 `ldr` offset of a thread-local variable descriptor.
    Arm64TlvPageOff12,
    /// ELF TLS descriptor sequence (`adrp x0` / `ldr x1, [x0]` / `add x0` /
    /// `blr x1`): page of the descriptor, on the `adrp`.
    Arm64TlsDescPage21,
    /// ... offset of the descriptor, on the `ldr`.
    Arm64TlsDescLd64Lo12,
    /// ... offset of the descriptor, on the `add`.
    Arm64TlsDescAddLo12,
    /// ... marker on the `blr` (lets the linker relax the sequence).
    Arm64TlsDescCall,
    /// COFF: high 12 bits of the symbol's offset in its section (`add ..,
    /// lsl #12`); thread-local variables are addressed from the TLS block.
    Arm64SecRelHigh12A,
    /// COFF: low 12 bits of the symbol's offset in its section (`add`).
    Arm64SecRelLow12A,
    /// Absolute 64-bit address.
    Abs64,
    /// x86-64 `call`/`jmp` rel32 (through the PLT / a stub when needed).
    /// For the x86-64 kinds, `offset` is the position of the 32-bit field,
    /// which ends the instruction; `addend` is the symbol addend only (the
    /// object writer accounts for the 4-byte PC bias).
    X86CallPc32,
    /// x86-64 RIP-relative reference to the symbol (`lea`/`mov`).
    X86PcRel32,
    /// x86-64 RIP-relative load of the symbol's GOT entry (`mov r, [rip+got]`).
    X86GotPcRel32,
    /// x86-64 RIP-relative load of a thread-local variable descriptor
    /// (Mach-O TLV).
    X86TlvPcRel32,
    /// x86-64 ELF general-dynamic TLS: RIP-relative address of the
    /// variable's `tls_index` GOT entry, on the `lea rdi` of the
    /// `lea` / `call __tls_get_addr` sequence (which linkers relax).
    X86TlsGd,
    /// Win64 offset within the image TLS block.
    X86SecRel32,
    /// WebAssembly `R_WASM_FUNCTION_INDEX_LEB` (5-byte padded ULEB128).
    WasmFunctionIndexLeb,
    /// WebAssembly `R_WASM_TABLE_INDEX_SLEB` (5-byte padded SLEB128).
    WasmTableIndexSleb,
    /// WebAssembly `R_WASM_MEMORY_ADDR_LEB` (5-byte padded ULEB128, with addend).
    WasmMemoryAddrLeb,
    /// WebAssembly `R_WASM_MEMORY_ADDR_SLEB` (5-byte padded SLEB128, with addend).
    WasmMemoryAddrSleb,
    /// WebAssembly `R_WASM_TYPE_INDEX_LEB` (5-byte padded ULEB128).
    WasmTypeIndexLeb,
    /// WebAssembly `R_WASM_GLOBAL_INDEX_LEB` (5-byte padded ULEB128).
    WasmGlobalIndexLeb,
    /// WebAssembly `R_WASM_TABLE_NUMBER_LEB` (5-byte padded ULEB128).
    WasmTableNumberLeb,
    /// x86-64 ELF local-exec TLS: absolute thread-pointer offset (`lea r, [r + sym@TPOFF]`).
    X86TpOff32,
    /// x86-64 ELF initial-exec TLS: RIP-relative GOT entry of the offset (`add r, [rip + sym@GOTTPOFF]`).
    X86GotTpOff32,
}

#[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Reloc {
    /// Byte offset in the function's code.
    pub offset: u32,
    pub kind: RelocKind,
    pub target: RelocTarget,
    pub addend: i64,
}

/// Unwind information for one function.
#[derive(serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum UnwindInfo {
    #[default]
    None,
    /// Mach-O compact unwind encoding (`__LD,__compact_unwind`).
    CompactUnwind(u32),
    /// Win64 UNWIND_INFO followed in the object by optional handler data.
    WindowsX64 { record: Vec<u8>, code_len: u32 },
    /// Windows ARM64 frame encoding and byte offsets of return/tail-call
    /// epilogues in the final code. Each restores the same set of registers.
    WindowsArm64 { frame: u32, varargs_home: bool, reset_sp: bool, epilogues: Box<[u32]> },
    /// WebAssembly per-function metadata needed by the Wasm object writer.
    Wasm {
        indirect_sigs: Vec<whizzler_ir::Signature>,
        uses_stack_pointer: bool,
        uses_indirect_table: bool,
        uses_simd: bool,
    },
}

/// A literal shared by all loads of its low bits, at their widest width.
pub struct Literal {
    pub bits: u128,
    pub size: u32,
    pub offset: u32,
}

/// Append each literal at its natural alignment and record its code offset.
pub fn append_literals(code: &mut Vec<u8>, pool: &mut [Literal], padding: u8) -> u32 {
    let align = pool.iter().map(|c| c.size).max().unwrap_or(4);
    code.resize(code.len().next_multiple_of(align as usize), padding);
    // Widest first keeps every narrower entry naturally aligned.
    for size in [16, 8, 4] {
        for c in pool.iter_mut().filter(|c| c.size == size) {
            c.offset = code.len() as u32;
            code.extend_from_slice(&c.bits.to_le_bytes()[..size as usize]);
        }
    }
    align
}

/// Reuse a literal loaded at multiple widths, retaining its widest load.
pub fn intern_literal(pool: &mut Vec<Literal>, bits: u128, size: u32) -> u32 {
    let index = match pool.iter().position(|c| c.bits == bits) {
        Some(i) => {
            pool[i].size = pool[i].size.max(size);
            i
        }
        None => {
            pool.push(Literal { bits, size, offset: 0 });
            pool.len() - 1
        }
    };
    index as u32
}

/// The output of compiling one function.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Default)]
pub struct CompiledFunction {
    #[serde(with = "serde_bytes")]
    pub code: Vec<u8>,
    pub relocs: Vec<Reloc>,
    /// Required alignment of the code in bytes.
    pub align: u32,
    pub unwind: UnwindInfo,
    /// Number of machine instructions emitted (statistics).
    pub num_insts: u32,
    /// Language-specific data area for the personality routine (the
    /// call-site table of the function's unwind edges, see [`build_lsda`]);
    /// empty when the function has no landing pads.
    #[serde(with = "serde_bytes")]
    pub lsda: Vec<u8>,
    /// Line-table rows: `(code offset, packed source location)` by
    /// increasing offset; empty without debug info.
    pub lines: Vec<(u32, u64)>,
}

/// A call instruction with an unwind edge: byte offsets in the function's code.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CallSite {
    /// Offset of the call instruction.
    pub start: u32,
    /// Length of the call instruction.
    pub len: u32,
    /// Offset of the landing pad.
    pub pad: u32,
    /// The landing pad catches (stops the search phase); otherwise it is a
    /// cleanup.
    pub catch: bool,
}

/// Include a gap that cannot unwind in a neighbouring call site's range.
pub fn coalesce_call_sites(sites: &mut Vec<CallSite>, code_len: u32, mut non_call_gap: impl FnMut(u32, u32) -> bool) {
    sites.sort_unstable_by_key(|s| s.start);
    let mut kept = 0;
    let mut end = 0;
    for i in 0..sites.len() {
        let mut site = sites[i];
        let next_end = site.start + site.len;
        if non_call_gap(end, site.start) {
            if kept > 0 && (sites[kept - 1].pad, sites[kept - 1].catch) == (site.pad, site.catch) {
                sites[kept - 1].len = next_end - sites[kept - 1].start;
                end = next_end;
                continue;
            }
            site.start = end;
            site.len = next_end - end;
        }
        sites[kept] = site;
        kept += 1;
        end = next_end;
    }
    sites.truncate(kept);
    if let Some(last) = sites.last_mut()
        && non_call_gap(end, code_len)
    {
        last.len = code_len - last.start;
    }
}

fn push_uleb128(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

/// Builds the LSDA (`__gcc_except_tab` / `.gcc_except_table` contents) of a
/// function of `code_len` bytes in the format the Itanium personality
/// routines read (Rust's `rust_eh_personality` included): landing pads
/// relative to the function start, a call-site table in ULEB128 covering
/// the whole function (ranges without a landing pad say "keep unwinding";
/// an address missing from the table would mean "terminate"), and, for
/// catching pads, one action record with a catch-all type.
pub fn build_lsda(sites: &mut [CallSite], code_len: u32) -> Vec<u8> {
    const DW_EH_PE_OMIT: u8 = 0xff;
    const DW_EH_PE_ULEB128: u8 = 0x01;
    const DW_EH_PE_UDATA4: u8 = 0x03;
    sites.sort_by_key(|s| s.start);
    let any_catch = sites.iter().any(|s| s.catch);
    let mut cs = Vec::new();
    let mut at = 0u32;
    let entry = |cs: &mut Vec<u8>, start: u32, len: u32, pad: u32, action: u64| {
        push_uleb128(cs, start as u64);
        push_uleb128(cs, len as u64);
        push_uleb128(cs, pad as u64);
        push_uleb128(cs, action);
    };
    for s in sites.iter() {
        if s.start > at {
            entry(&mut cs, at, s.start - at, 0, 0);
        }
        entry(&mut cs, s.start, s.len, s.pad, if s.catch { 1 } else { 0 });
        at = s.start + s.len;
    }
    if code_len > at {
        entry(&mut cs, at, code_len - at, 0, 0);
    }
    // Action table: one record (type filter 1 = the catch-all, no next).
    let actions: &[u8] = if any_catch { &[1, 0] } else { &[] };
    // Type table: one null entry (catch-all), indexed back from its end.
    let types: &[u8] = if any_catch { &[0, 0, 0, 0] } else { &[] };
    let mut cs_len = Vec::new();
    push_uleb128(&mut cs_len, cs.len() as u64);
    let mut out = Vec::new();
    out.push(DW_EH_PE_OMIT); // landing pads are relative to the function start
    if any_catch {
        out.push(DW_EH_PE_UDATA4);
        push_uleb128(&mut out, (1 + cs_len.len() + cs.len() + actions.len() + types.len()) as u64);
    } else {
        out.push(DW_EH_PE_OMIT);
    }
    out.push(DW_EH_PE_ULEB128);
    out.extend_from_slice(&cs_len);
    out.extend_from_slice(&cs);
    out.extend_from_slice(actions);
    out.extend_from_slice(types);
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodegenError {
    /// The IR uses a feature this backend does not support (yet).
    Unsupported(String),
    /// The ABI cannot express the signature (e.g. too many return values).
    Abi(String),
    /// Malformed input or internal consistency failure.
    Invalid(String),
    /// The register allocator failed (too many simultaneously live fixed operands).
    RegAlloc(String),
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CodegenError::Unsupported(s) => write!(f, "unsupported: {s}"),
            CodegenError::Abi(s) => write!(f, "ABI error: {s}"),
            CodegenError::Invalid(s) => write!(f, "invalid input: {s}"),
            CodegenError::RegAlloc(s) => write!(f, "register allocation failed: {s}"),
        }
    }
}
impl std::error::Error for CodegenError {}

/// Per-thread scratch state reused across function compilations so the
/// steady state allocates (almost) nothing.
#[derive(Default)]
pub struct CodegenContext {
    isa_scratch: Option<Box<dyn Any + Send>>,
    /// Scratch for the i128 legalizer.
    pub legalize: crate::legalize::LegalizeScratch,
}

impl CodegenContext {
    pub fn new() -> Self {
        Self::default()
    }
    /// The ISA-specific scratch of type `T`, created on first use.
    pub fn isa_scratch<T: Any + Send + Default>(&mut self) -> &mut T {
        let fresh = match &self.isa_scratch {
            Some(b) => !b.is::<T>(),
            None => true,
        };
        if fresh {
            self.isa_scratch = Some(Box::new(T::default()));
        }
        self.isa_scratch.as_mut().unwrap().downcast_mut::<T>().unwrap()
    }
    /// Takes the ISA scratch out (so it can be borrowed alongside other
    /// fields); put it back with [`CodegenContext::put_isa_scratch`].
    pub fn take_isa_scratch<T: Any + Send + Default>(&mut self) -> Box<T> {
        match self.isa_scratch.take() {
            Some(b) => b.downcast::<T>().unwrap_or_default(),
            None => Box::default(),
        }
    }
    pub fn put_isa_scratch<T: Any + Send>(&mut self, b: Box<T>) {
        self.isa_scratch = Some(b);
    }
}

/// An instruction-set backend. Object safe; shared by all compilation
/// threads.
pub trait TargetIsa: Send + Sync {
    fn name(&self) -> &'static str;
    fn triple(&self) -> &Triple;
    /// Configuration beyond the triple that selects machine instructions.
    /// Backends opt into persistent code caching by providing this key.
    fn cache_features(&self) -> Option<u64> {
        None
    }
    fn pointer_bytes(&self) -> u32 {
        8
    }
    /// Compiles one function. `decls` describes every symbol the function
    /// may reference; it is shared read-only between threads.
    fn compile_function(
        &self,
        decls: &ModuleDecls,
        func: &Function,
        ctx: &mut CodegenContext,
    ) -> Result<CompiledFunction, CodegenError>;
}
