//! Register allocation driver, frame layout and machine-code emission.
//!
//! Frame layout (frame-pointer based; addresses grow upward):
//!
//! ```text
//!   incoming stack args        <- rbp + 16 + off
//!   return address             <- rbp + 8
//!   saved rbp                  <- rbp
//!   callee-saved pushes        <- rbp - 8, rbp - 16, ... (rbx, r12-r15)
//!   scratch slots, IR slots
//!   spill slots                (8-byte units from a 16-byte aligned base)
//!   outgoing stack args        <- rsp
//! ```
//!
//! Leaf functions that need no stack and no callee-saved registers get no
//! frame at all.
//!
//! Scratch registers: r11 and xmm15 are never allocated. r11 is the
//! parallel-move cycle breaker ([`Loc::Scratch`]) and the temp of
//! instruction expansions; allocator edits never use it as a temp (stack to
//! stack moves go through xmm15), so a cycle in progress is never disturbed.
//! Edits never change the condition flags.

use whizzler_codegen::{Literal, append_literals, intern_literal};
use whizzler_codegen::regalloc::{
    INST_IS_MOVE as INST_IS_MOVE_FLAG, INST_REUSE_COMMUTES as INST_REUSE_COMMUTES_FLAG, INST_REUSE_HINT as INST_REUSE_HINT_FLAG, INST_UNWINDS as INST_UNWINDS_FLAG, NO_CLOBBER as NO_CLOBBER_ID,
};
use whizzler_codegen::{
    CodegenError, CompiledFunction, Loc, Operand, OperandKind, PReg, RaFunc, RaOutput, Reg, RegAllocator, RegClass, RegEnv, Reloc,
    RelocKind, RelocTarget, UnwindInfo,
};
use whizzler_ir::Function;

use crate::encode::{self as enc, Mem};
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

mod call_sink;
mod edge_hoist;
mod tail_merge;

const NONE: u32 = u32::MAX;
const R11H: u8 = 11;

const RSPH: u8 = 4;
const RBPH: u8 = 5;

/// `WHIZZLER_DUMP_MIR=1` prints the machine code before register allocation.
fn dump_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WHIZZLER_DUMP_MIR").is_some())
}

#[derive(Copy, Clone, Debug)]
struct Fixup {
    /// Offset of the rel32 field.
    at: u32,
    label: u32,
    /// Target offset when `label` is NONE (the shared epilogue).
    target: u32,
    /// Jump-table entry: `target - base`; branches use `target - (at + 4)`.
    jt_base: u32,
    /// Ordinal of the branch among the function's branches to labels
    /// (NONE: a jump-table entry, a backward branch, a jump to the
    /// epilogue).
    ord: u32,
    kind: FixKind,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FixKind {
    /// A rel32 that stays one (a jump-table entry).
    Rel32,
    /// `E9 rel32`: becomes `EB rel8` when the target is near.
    Jmp32,
    /// `0F 8x rel32`: becomes `7x rel8` when the target is near.
    Jcc32,
    /// A rel8: `target - (at + 1)`.
    Rel8,
}

/// Per-thread emission scratch.
#[derive(Default)]
pub struct EmitCtx {
    seh_record: Vec<u8>,
    /// (offset of a call, packed source location): line-table rows.
    lines: Vec<(u32, u64)>,
    pub ra: RaFunc,
    pub ra_out: RaOutput,
    pub regalloc: RegAllocator,
    id_to_index: Vec<u32>,
    forward: Vec<u32>,
    label_off: Vec<u32>,
    fixups: Vec<Fixup>,
    relocs: Vec<Reloc>,
    code: Vec<u8>,
    slot_off: Vec<u32>,
    dce_uses: Vec<u32>,
    remat_def: Vec<u32>,
    /// Blocks with this id or a later one are the shared tails of
    /// [`tail_merge`]: the block before each falls into it, so they are
    /// never skipped.
    tails_from: u32,
    scratch_u32: Vec<u32>,
    scratch_bool: Vec<bool>,
    live_blocks: Vec<usize>,
    pool: Vec<Literal>,
    pool_fix: Vec<(u32, u32)>,
    value_tables: ValueTables,
    /// Calls, TLS sequences and explicit traps, in emission order. Branch
    /// relaxation remaps these offsets along with the protected calls.
    unwind_barriers: Vec<u32>,
    /// Branch relaxation scratch: `(start, end, target, fixup)` of every
    /// rel32 branch, which of them become short, the ends of those and
    /// the bytes removed up to each.
    rx_cands: Vec<(u32, u32, u32, u32)>,
    rx_short: Vec<bool>,
    rx_ends: Vec<u32>,
    rx_cum: Vec<u32>,
    /// `WHIZZLER_RELAX_VERIFY`: per branch ordinal, the forward branch is
    /// short (the function is emitted again that way and compared).
    short_br: Vec<bool>,
}

/// Constant arrays after the code, each distinct one once.
#[derive(Default)]
struct ValueTables {
    bytes: Vec<u8>,
    /// Where each array lies in `bytes`.
    arrays: Vec<(u32, u32)>,
    /// (offset of a rel32 in the code, its array's offset in `bytes`).
    fixups: Vec<(u32, u32)>,
}

impl ValueTables {
    const ALIGN: usize = 8;

    fn clear(&mut self) {
        self.bytes.clear();
        self.arrays.clear();
        self.fixups.clear();
    }

    fn push(&mut self, at: u32, values: &[u64], width: usize) {
        let start = self.bytes.len().next_multiple_of(width);
        let end = self.bytes.len();
        self.bytes.resize(start, 0);
        for v in values {
            self.bytes.extend_from_slice(&v.to_le_bytes()[..width]);
        }
        let (old, new) = self.bytes.split_at(start);
        let same = self.arrays.iter().find(|&&(o, n)| (o as usize).is_multiple_of(width) && &old[o as usize..(o + n) as usize] == new);
        let offset = if let Some(&(o, _)) = same {
            self.bytes.truncate(end);
            o
        } else {
            self.arrays.push((start as u32, (self.bytes.len() - start) as u32));
            start as u32
        };
        self.fixups.push((at, offset));
    }

    fn append(&self, code: &mut Vec<u8>) {
        if self.fixups.is_empty() {
            return;
        }
        let base = code.len().next_multiple_of(Self::ALIGN);
        code.resize(base, 0xCC);
        code.extend_from_slice(&self.bytes);
        for &(at, offset) in &self.fixups {
            let at = at as usize;
            let v = (base + offset as usize) as i64 - (at as i64 + 4);
            code[at..at + 4].copy_from_slice(&(v as i32).to_le_bytes());
        }
    }
}

struct Frame {
    win64: bool,
    msvc: bool,
    xscratch: u8,
    needs_frame: bool,
    /// Callee-saved registers in push order.
    saved: Vec<PReg>,
    /// Nonvolatile XMM registers and their offsets above the final rsp.
    saved_xmm: Vec<(u8, u32)>,
    /// Bytes below the callee-saved area.
    locals: u32,
    realign: u32,
    /// Offset of each 8-byte spill unit above the final rsp.
    spill_off: Vec<u32>,
}

struct Emitter<'a> {
    seh_record: &'a mut Vec<u8>,
    insts: &'a [MInst],
    infos: &'a [CallInfo],
    asm: &'a [(Vec<u8>, Vec<Reloc>)],
    call_locs: &'a [u64],
    /// Source location of each instruction (empty without debug info),
    /// and the location of the line-table row in effect.
    inst_locs: &'a [u64],
    cur_row: u64,
    lines: &'a mut Vec<(u32, u64)>,
    remat_def: &'a [u32],
    table_values: &'a [u64],
    value_tables: &'a mut ValueTables,
    code: &'a mut Vec<u8>,
    fixups: &'a mut Vec<Fixup>,
    relocs: &'a mut Vec<Reloc>,
    pool: &'a mut Vec<Literal>,
    pool_fix: &'a mut Vec<(u32, u32)>,
    unwind_barriers: &'a mut Vec<u32>,
    frame: &'a Frame,
    slot_off: &'a [u32],
    /// Offsets of the labels bound so far (NONE otherwise).
    bound: Vec<u32>,
    scratch_busy: bool,
    /// The flags are dead at the gap whose edits are being emitted: a
    /// rematerialized zero may be an `xor` (2-3 bytes instead of 5-6).
    gap_flags_live: bool,
    /// xmm15 holds the scratch value of a parallel move of floats.
    xscratch_busy: bool,
    rsp_bias: i32,
    num_insts: u32,
    darwin: bool,
    /// Offset and length of the call instruction emitted last.
    last_call: (u32, u32),
    /// (offset of the call, its length, landing pad label, catch) per
    /// unwind edge.
    call_sites: Vec<(u32, u32, u32, bool)>,
    /// Forward branches to emit with a rel8, by ordinal (empty: none;
    /// only for `WHIZZLER_RELAX_VERIFY`).
    short_br: &'a [bool],
    /// Ordinal of the next branch to a label.
    br_ord: u32,
    /// Offset of the first block that only traps, or NONE.
    trap_at: u32,
    /// Offset and length of the first epilogue emitted (`ret` included),
    /// or NONE.
    epilogue_at: u32,
    epilogue_len: u32,
    cold: bool,
    /// Code offset that nothing falls through to: the end of a `jmp`,
    /// `ret`, `ud2`, jump table or call that does not return.
    dead_end: u32,
    /// The register of the `setcc` emitted next was zeroed before the
    /// comparison it reads (see [`setcc_zero_first`]).
    setcc_zeroed: bool,
}

/// Shortest epilogue (bytes, `ret` included) kept in one copy: the returns
/// after the first jump to it (2 or 5 bytes). Shorter ones are repeated at
/// every return (a jump saves little, and costs a taken branch).
const SHARED_EPILOGUE_MIN: u32 = 8;

/// Stack-probe interval: the smallest guard page (4 KiB) on every target.
const STACK_PROBE_PAGE: u32 = 4096;
/// Bytes a prologue may leave between rsp and the last touched address.
/// The next `call` (or `push`) touches the stack again within a page.
const STACK_PROBE_MAX_UNPROBED: u32 = 1024;
/// Largest frame: rsp/rbp displacements are i32.
const X86_FRAME_MAX: u64 = 0x7fff_0000;

type R<T> = Result<T, CodegenError>;

fn internal_err<T>(s: impl Into<String>) -> R<T> {
    Err(CodegenError::Invalid(s.into()))
}

fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

/// Runs register allocation on the lowered function and emits machine code.
pub fn finish(lc: &mut LowerCtx, ec: &mut EmitCtx, env: &RegEnv, f: &Function, darwin: bool) -> R<CompiledFunction> {
    if dump_enabled() {
        eprintln!("== machine code of {} (before register allocation)", f.name);
        for mb in &lc.mblocks {
            eprintln!(
                "mblock {} params {:?} args {:?}",
                mb.id,
                &lc.params_pool[mb.params.0 as usize..mb.params.1 as usize],
                &lc.args_pool[mb.args.0 as usize..mb.args.1 as usize]
            );
            for i in mb.start..mb.end {
                eprintln!("  {i}: {:?}", lc.insts[i as usize]);
            }
        }
    }
    machine_dce(lc, &mut ec.dce_uses, &mut ec.scratch_bool, &mut ec.scratch_u32);
    build_regalloc_func(lc, ec)?;
    ec.regalloc.run(&ec.ra, env, &mut ec.ra_out).map_err(CodegenError::RegAlloc)?;
    apply_allocations(lc, &ec.ra_out);
    let frame = layout_frame(lc, ec, f)?;
    if lc.win64 && frame.realign > 0 {
        return Err(CodegenError::Unsupported("over-aligned Win64 frame".into()));
    }
    ec.tails_from = NONE;
    compute_forwarding(lc, ec);
    // Edge blocks whose moves can run before the branch into them become
    // lone jumps, which the forwarding then skips. (Without the loops of
    // the function, nothing says which moves would land on a back edge.)
    if edge_hoist::enabled()
        && !lc.loop_of.is_empty()
        && edge_hoist::hoist(lc, &ec.forward, &mut ec.ra_out.edits, edge_hoist::reloads()) > 0
    {
        compute_forwarding(lc, ec);
    }
    // Blocks that end the same way before a jump to the same block share
    // one copy of that end.
    let ids = lc.num_mblock_ids;
    if tail_merge::enabled() && tail_merge::merge(lc, &mut ec.forward, &mut ec.ra_out.edits, &mut ec.remat_def) > 0 {
        ec.tails_from = ids;
        compute_forwarding(lc, ec);
    }
    // Calls on the rare side of a loop branch go to the end.
    if call_sink::enabled() {
        call_sink::sink(lc, &ec.forward);
    }
    // One reverse walk per block, including through long runs of loads and
    // copies. The same liveness controls zero rematerialization at RA gaps.
    ec.scratch_bool.resize(lc.insts.len(), false);
    for mb in &lc.mblocks {
        let mut live = false;
        for i in (mb.start as usize..mb.end as usize).rev() {
            let mi = lc.insts[i];
            ec.scratch_bool[i] = live;
            live = mi.reads_flags() || (live && mi.keeps_flags());
        }
    }
    let slot_off = std::mem::take(&mut ec.slot_off);
    let mut short_br = std::mem::take(&mut ec.short_br);
    short_br.clear();
    let r = emit_relaxed(lc, ec, &frame, &slot_off, &mut short_br, darwin);
    ec.slot_off = slot_off;
    ec.short_br = short_br;
    let (num_insts, call_sites) = r?;
    let unwind = if lc.win64 {
        if frame.needs_frame {
            UnwindInfo::WindowsX64 { record: ec.seh_record.clone(), code_len: ec.code.len() as u32 }
        } else {
            UnwindInfo::None
        }
    } else {
        compact_unwind(&frame)
    };
    let mut align = 16;
    if !ec.pool.is_empty() {
        append_literals(&mut ec.code, &mut ec.pool, 0xCC);
        for &(at, idx) in ec.pool_fix.iter() {
            let at = at as usize;
            let v = i64::from(ec.pool[idx as usize].offset) - (at as i64 + 4);
            ec.code[at..at + 4].copy_from_slice(&(v as i32).to_le_bytes());
        }
    } else if ec.code.len() < 16 && ec.value_tables.fixups.is_empty() {
        align = 4;
    }
    ec.value_tables.append(&mut ec.code);
    // Landing pads: the call-site table (the pool after the code is never
    // a return address; the table covers it all the same).
    let mut lsda = Vec::new();
    if !call_sites.is_empty() {
        let mut sites = Vec::with_capacity(call_sites.len());
        for &(start, len, pad, catch) in call_sites.iter() {
            let pad = ec.label_off[ec.forward[pad as usize] as usize];
            if pad == NONE || start == NONE {
                return internal_err("landing pad without code");
            }
            sites.push(whizzler_codegen::CallSite { start, len, pad, catch });
        }
        whizzler_codegen::coalesce_call_sites(&mut sites, ec.code.len() as u32, |start, end| {
            let i = ec.unwind_barriers.partition_point(|&at| at < start);
            ec.unwind_barriers.get(i).is_none_or(|&at| at >= end)
        });
        lsda = whizzler_codegen::build_lsda(&mut sites, ec.code.len() as u32);
    }
    Ok(CompiledFunction {
        lines: std::mem::take(&mut ec.lines),
        code: std::mem::take(&mut ec.code),
        relocs: ec.relocs.clone(),
        align,
        // Also the frame description the ELF writer turns into `.eh_frame`.
        unwind,
        num_insts,
        lsda,
    })
}

type EmittedCallSites = Vec<(u32, u32, u32, bool)>;

/// Substitute physical registers and discard copies between GPRs known to
/// contain the same bits (notably two shifts loading the same count into CL).
fn apply_allocations(lc: &mut LowerCtx, ra: &RaOutput) {
    let distinct: [usize; 16] = std::array::from_fn(|i| i);
    let mut operand = 0;
    let mut edit = 0;
    for mb in &lc.mblocks {
        let mut contents = distinct;
        for i in mb.start..mb.end {
            let mi = &mut lc.insts[i as usize];
            if ra.edits.get(edit).is_some_and(|e| e.gap == i) {
                contents = distinct;
                while ra.edits.get(edit).is_some_and(|e| e.gap == i) { edit += 1; }
            }
            if mi.clobbers(&lc.call_infos).is_some() { contents = distinct; }
            let copy = matches!(mi, MInst::Mov { .. });
            mi.visit_operands(&lc.call_infos, &mut |r, kind| {
                if r.is_virtual() { *r = Reg::preg(ra.allocs[operand]); }
                if !copy && kind != OperandKind::Use && !is_xmm(r.to_preg()) {
                    contents[r.to_preg().index()] = distinct.len() + operand;
                }
                operand += 1;
            });
            if let MInst::Mov { rd, rm } = mi {
                let (d, s) = (rd.to_preg(), rm.to_preg());
                if !is_xmm(d) && !is_xmm(s) && is_allocatable_preg(d) && is_allocatable_preg(s) {
                    if contents[d.index()] == contents[s.index()] { *rm = *rd; }
                    contents[d.index()] = contents[s.index()];
                } else if !is_xmm(d) && is_allocatable_preg(d) {
                    contents[d.index()] = distinct.len() + operand - 1;
                }
            }
        }
    }
    debug_assert_eq!(operand, ra.allocs.len());
}

/// Emits the function, relaxes its branches and resolves them.
fn emit_relaxed(
    lc: &LowerCtx,
    ec: &mut EmitCtx,
    frame: &Frame,
    slot_off: &[u32],
    short_br: &mut Vec<bool>,
    darwin: bool,
) -> R<(u32, EmittedCallSites)> {
    let (num_insts, mut call_sites, num_branches) = emit_once(lc, ec, frame, slot_off, &[], darwin)?;
    if !relaxation_flags().0 {
        relax(ec, &mut call_sites);
    }
    resolve(ec)?;
    if relaxation_flags().1 {
        // The same function emitted with the same branches short must be
        // the same bytes.
        let code = ec.code.clone();
        let labels = ec.label_off.clone();
        let relocs: Vec<u32> = ec.relocs.iter().map(|r| r.offset).collect();
        short_br.clear();
        short_br.resize(num_branches as usize, false);
        for fx in ec.fixups.iter() {
            if fx.ord != NONE && fx.kind == FixKind::Rel8 {
                short_br[fx.ord as usize] = true;
            }
        }
        let again = emit_once(lc, ec, frame, slot_off, short_br, darwin)?;
        resolve(ec)?;
        let same = code == ec.code
            && labels == ec.label_off
            && relocs.iter().copied().eq(ec.relocs.iter().map(|r| r.offset))
            && call_sites == again.1
            && again.2 == num_branches;
        if !same {
            return internal_err(format!(
                "branch relaxation: compacted code ({} bytes) differs from the code emitted short ({} bytes)",
                code.len(),
                ec.code.len()
            ));
        }
    }
    Ok((num_insts, call_sites))
}

/// (`WHIZZLER_NO_RELAX`, `WHIZZLER_RELAX_VERIFY`).
fn relaxation_flags() -> (bool, bool) {
    static ENV: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| (std::env::var_os("WHIZZLER_NO_RELAX").is_some(), std::env::var_os("WHIZZLER_RELAX_VERIFY").is_some()))
}

/// One emission of the body: `(instructions, call sites, branches to labels)`.
fn emit_once(
    lc: &LowerCtx,
    ec: &mut EmitCtx,
    frame: &Frame,
    slot_off: &[u32],
    short_br: &[bool],
    darwin: bool,
) -> R<(u32, EmittedCallSites, u32)> {
    ec.code.clear();
    ec.fixups.clear();
    ec.relocs.clear();
    ec.pool.clear();
    ec.pool_fix.clear();
    ec.value_tables.clear();
    ec.unwind_barriers.clear();
    ec.lines.clear();
    ec.label_off.clear();
    ec.label_off.resize(lc.num_mblock_ids as usize, NONE);
    let mut em = Emitter {
        seh_record: &mut ec.seh_record,
        insts: &lc.insts,
        infos: &lc.call_infos,
        asm: &lc.asm,
        call_locs: &lc.call_locs,
        inst_locs: if lc.inst_locs.len() == lc.insts.len() { &lc.inst_locs } else { &[] },
        cur_row: 0,
        lines: &mut ec.lines,
        remat_def: &ec.remat_def,
        table_values: &lc.table_values,
        value_tables: &mut ec.value_tables,
        code: &mut ec.code,
        fixups: &mut ec.fixups,
        relocs: &mut ec.relocs,
        pool: &mut ec.pool,
        pool_fix: &mut ec.pool_fix,
        unwind_barriers: &mut ec.unwind_barriers,
        frame,
        slot_off,
        bound: vec![NONE; lc.num_mblock_ids as usize],
        scratch_busy: false,
        gap_flags_live: true,
        xscratch_busy: false,
        rsp_bias: 0,
        num_insts: 0,
        darwin,
        last_call: (NONE, 0),
        call_sites: Vec::new(),
        short_br,
        br_ord: 0,
        trap_at: NONE,
        epilogue_at: NONE,
        epilogue_len: 0,
        cold: false,
        dead_end: NONE,
        setcc_zeroed: false,
    };
    emit_body(&mut em, lc, &ec.ra_out, &ec.forward, &mut ec.label_off, &mut ec.live_blocks, &ec.scratch_bool)?;
    Ok((em.num_insts, std::mem::take(&mut em.call_sites), em.br_ord))
}

/// Branch relaxation. Every jump to a label or to the epilogue was emitted
/// with a rel32 unless it was a backward one within rel8 reach. Those whose
/// target is within rel8 reach once the others are short become short (to a
/// fixed point: shortening only brings targets closer), and the code is
/// compacted: every recorded offset moves down by the bytes removed before
/// it. (Jumps inside one instruction's code never span a branch.)
fn relax(ec: &mut EmitCtx, call_sites: &mut [(u32, u32, u32, bool)]) {
    let cands = &mut ec.rx_cands;
    cands.clear();
    for (k, fx) in ec.fixups.iter().enumerate() {
        let start = match fx.kind {
            FixKind::Jmp32 => fx.at - 1,
            FixKind::Jcc32 => fx.at - 2,
            _ => continue,
        };
        let target = if fx.label != NONE { ec.label_off[ec.forward[fx.label as usize] as usize] } else { fx.target };
        if target != NONE {
            cands.push((start, fx.at + 4, target, k as u32));
        }
    }
    if cands.is_empty() {
        return;
    }
    let (short, ends, cum) = (&mut ec.rx_short, &mut ec.rx_ends, &mut ec.rx_cum);
    short.clear();
    short.resize(cands.len(), false);
    ends.clear();
    cum.clear();
    // Bytes removed before offset `x`: those of the short branches that
    // end at or before it.
    fn removed(ends: &[u32], cum: &[u32], x: u32) -> u32 {
        let k = ends.partition_point(|&e| e <= x);
        if k == 0 { 0 } else { cum[k - 1] }
    }
    loop {
        let mut changed = false;
        for (i, &(start, end, target, _)) in cands.iter().enumerate() {
            if short[i] {
                continue;
            }
            let t = (target - removed(ends, cum, target)) as i64;
            let before = removed(ends, cum, start);
            // Forward: from the end of the long form (the target moves
            // down with it). Backward: from the end of the short form.
            let from = if target >= end { end - before } else { start - before + 2 };
            if (-128..=127).contains(&(t - from as i64)) {
                short[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        ends.clear();
        cum.clear();
        let mut total = 0;
        for (i, &(start, end, ..)) in cands.iter().enumerate() {
            if short[i] {
                total += end - start - 2;
                ends.push(end);
                cum.push(total);
            }
        }
    }
    if ends.is_empty() {
        return;
    }
    let (ends, cum) = (&ends[..], &cum[..]);
    let map = |x: &mut u32| {
        if *x != NONE {
            *x -= removed(ends, cum, *x);
        }
    };
    for fx in ec.fixups.iter_mut() {
        map(&mut fx.at);
        map(&mut fx.target);
        map(&mut fx.jt_base);
    }
    for l in ec.label_off.iter_mut() {
        map(l);
    }
    for r in ec.relocs.iter_mut() {
        map(&mut r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        map(&mut f.0);
    }
    for f in ec.value_tables.fixups.iter_mut() {
        map(&mut f.0);
    }
    for at in &mut ec.unwind_barriers {
        map(at);
    }
    for c in call_sites.iter_mut() {
        map(&mut c.0);
    }
    for l in ec.lines.iter_mut() {
        map(&mut l.0);
    }
    // In place: the bytes only move down.
    let code = &mut ec.code;
    let (mut w, mut prev) = (0usize, 0usize);
    for (i, &(start, end, _, k)) in cands.iter().enumerate() {
        if !short[i] {
            continue;
        }
        let start = start as usize;
        let fx = &mut ec.fixups[k as usize];
        // `E9` -> `EB`; `0F 8x` -> `7x`.
        let opcode = if fx.kind == FixKind::Jmp32 { 0xEB } else { code[start + 1] - 0x10 };
        code.copy_within(prev..start, w);
        w += start - prev;
        code[w] = opcode;
        code[w + 1] = 0;
        fx.at = w as u32 + 1;
        fx.kind = FixKind::Rel8;
        w += 2;
        prev = end as usize;
    }
    code.copy_within(prev.., w);
    w += code.len() - prev;
    code.truncate(w);
}

/// Writes the displacement of every branch and jump-table entry.
fn resolve(ec: &mut EmitCtx) -> R<()> {
    for fx in ec.fixups.iter() {
        let target = if fx.label != NONE { ec.label_off[ec.forward[fx.label as usize] as usize] } else { fx.target };
        if target == NONE {
            return internal_err(format!("unbound label {}", fx.label));
        }
        let at = fx.at as usize;
        if fx.kind == FixKind::Rel8 {
            let v = target as i64 - (at as i64 + 1);
            if !(-128..=127).contains(&v) {
                return internal_err("internal: short branch out of reach");
            }
            ec.code[at] = v as u8;
            continue;
        }
        let v = if fx.jt_base != NONE { target as i64 - fx.jt_base as i64 } else { target as i64 - (at as i64 + 4) };
        ec.code[at..at + 4].copy_from_slice(&(v as i32).to_le_bytes());
    }
    Ok(())
}

/// Side-effect-free instructions whose only effect is their register def.
fn is_pure_def(mi: &MInst) -> bool {
    match *mi {
        MInst::Alu { flags, .. } | MInst::AluImm { flags, .. } => !flags,
        MInst::Mov { .. }
        | MInst::MovImm { .. }
        | MInst::Un { .. }
        | MInst::ShiftImm { .. }
        | MInst::DoubleShift { .. }
        | MInst::Lea { .. }
        | MInst::Ext { .. }
        | MInst::FMov { .. }
        | MInst::VMov { .. }
        | MInst::FConst { .. }
        | MInst::VConst { .. }
        | MInst::VAlu { .. }
        | MInst::VAluImm { .. }
        | MInst::VUn { .. }
        | MInst::VUnImm { .. }
        | MInst::VShiftImm { .. }
        | MInst::VInsr { .. }
        | MInst::VExtr { .. }
        | MInst::GprToXmm { .. }
        | MInst::XmmToGpr { .. }
        | MInst::CvtFToSi { .. }
        | MInst::StackAddr { .. }
        | MInst::LoadTable { .. }
        | MInst::TlsExec { initial: false, .. }
        | MInst::SymbolAddr { .. } => true,
        _ => false,
    }
}

/// Upper bound on the number of significant bits, for instructions that
/// actually define the whole GPR. A narrow SSA type alone proves nothing.
fn unsigned_result(mi: MInst, widths: &[u32]) -> Option<(Reg, u32)> {
    let result = match mi {
        MInst::Mov { rd, rm } => (rd, widths[rm.as_vreg()?.index()]),
        MInst::MovImm { sz, rd, value } => (rd, sz.bits().min(64 - value.leading_zeros())),
        MInst::Ext { signed: false, from, rd, .. } => (rd, from.bits()),
        MInst::Setcc { rd, .. } => (rd, 1),
        MInst::Bit { rd, .. } => (rd, 7),
        MInst::VExtr { rd, size, .. } => (rd, 8 << size),
        MInst::Load { op, rd, .. } | MInst::LoadSymbol { op, rd, .. } | MInst::LoadTable { op, rd, .. } => (rd, match op {
            LoadOp::U8 => 8,
            LoadOp::U16 => 16,
            LoadOp::U32 | LoadOp::S8L | LoadOp::S16L => 32,
            _ => return None,
        }),
        MInst::AluImm { op: AluOp::And, sz: Sz::L | Sz::Q, rd, imm, .. } if imm >= 0 => (rd, 32 - imm.leading_zeros()),
        MInst::Alu { sz: Sz::L, rd, .. } | MInst::AluImm { sz: Sz::L, rd, .. } | MInst::AluMem { sz: Sz::L, rd, .. }
        | MInst::ImulMemImm { sz: Sz::L, rd, .. } | MInst::Un { sz: Sz::L, rd, .. } | MInst::Lea { sz: Sz::L, rd, .. } | MInst::Ext { to: Sz::L, rd, .. }
        | MInst::XmmToGpr { sz: Sz::L, rd, .. } | MInst::CvtFToSi { isz: Sz::L, rd, .. } | MInst::VMovmsk { rd, .. } => (rd, 32),
        MInst::ShiftImm { sz: Sz::L, rd, amt, .. } if amt & 31 != 0 => (rd, 32),
        _ => return None,
    };
    Some(result)
}

fn reads_only_result_flags(insts: &[MInst], dead: &[bool], start: usize, end: usize) -> bool {
    for i in start..end {
        if dead[i] { continue; }
        let mi = insts[i];
        if mi.reads_flags() {
            match mi {
                MInst::Setcc { cc, .. } | MInst::Cmov { cc, .. } | MInst::FCmov { cc, .. } | MInst::CondBr { cc, .. }
                    if matches!(cc, Cc::E | Cc::Ne | Cc::S | Cc::Ns | Cc::P | Cc::Np) => {}
                _ => return false,
            }
        }
        if !mi.keeps_flags() { break; }
    }
    true
}

/// Removes pure instructions whose virtual-register result is never used
/// (e.g. a constant materialized at its definition whose uses in later
/// blocks were all folded into immediates).
fn machine_dce(lc: &mut LowerCtx, uses: &mut Vec<u32>, dead: &mut Vec<bool>, widths: &mut Vec<u32>) {
    let nv = lc.vreg_class.len();
    uses.clear();
    uses.resize(nv, 0);
    widths.clear();
    widths.resize(nv, 64);
    let infos = std::mem::take(&mut lc.call_infos);
    for mi in lc.insts.iter_mut() {
        if let MInst::Ext { signed, from, rd, rn, .. } = *mi
            && let Some(v) = rn.as_vreg()
            && widths[v.index()] + u32::from(signed) <= from.bits()
        {
            *mi = MInst::Mov { rd, rm: rn };
        }
        if let Some((rd, bits)) = unsigned_result(*mi, widths) && let Some(v) = rd.as_vreg() {
            widths[v.index()] = bits;
        }
        mi.visit_operands(&infos, &mut |r, k| {
            if k == OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                uses[v.index()] += 1;
            }
        });
    }
    for &a in &lc.args_pool {
        uses[a.index()] += 1;
    }
    dead.clear();
    dead.resize(lc.insts.len(), false);
    let mut any = false;
    for i in (0..lc.insts.len()).rev() {
        let mut mi = lc.insts[i];
        if !is_pure_def(&mi) {
            continue;
        }
        let mut def = None;
        mi.visit_operands(&infos, &mut |r, k| {
            if k != OperandKind::Use {
                def = Some(*r);
            }
        });
        let Some(d) = def.and_then(|d| d.as_vreg()) else { continue };
        if uses[d.index()] != 0 {
            continue;
        }
        dead[i] = true;
        any = true;
        mi.visit_operands(&infos, &mut |r, k| {
            if k == OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                uses[v.index()] -= 1;
            }
        });
    }
    // Write a single-use result directly to its copy destination. Work on
    // SSA values so edge arguments and uses in other blocks also count.
    for mb in &lc.mblocks {
        for i in mb.start as usize..mb.end as usize {
            if dead[i] { continue; }
            let Some((dst, src)) = lc.insts[i].copy_regs() else { continue };
            let Some(v) = src.as_vreg() else { continue };
            if uses[v.index()] != 1 || dst.as_vreg().is_some_and(|d| lc.vreg_class[v.index()] != lc.vreg_class[d.index()]) {
                continue;
            }
            for j in (i.saturating_sub(4).max(mb.start as usize)..i).rev() {
                if dead[j] { continue; }
                let mut producer = lc.insts[j];
                if producer.clobbers(&infos).is_some() { break; }
                if producer.copy_regs() == Some((src, dst)) {
                    dead[j] = true;
                    dead[i] = true;
                    any = true;
                    break;
                }
                let mut found = false;
                let mut conflict = false;
                producer.visit_operands(&infos, &mut |r, kind| {
                    conflict |= *r == dst;
                    if *r == src && kind == OperandKind::Def {
                        *r = dst;
                        found = true;
                    }
                });
                if conflict { break; }
                if found {
                    lc.insts[j] = producer;
                    dead[i] = true;
                    any = true;
                    break;
                }
            }
        }
    }
    // A comparison equal to the previous one of its block, with only
    // flag-preserving instructions between that leave its operands alone
    // (two selects on one condition: `cmp; cmov; cmp; cmov`).
    for mb in lc.mblocks.iter() {
        let mut cur: Option<MInst> = None;
        let mut result_flags_only = false;
        for i in mb.start as usize..mb.end as usize {
            if dead[i] {
                continue;
            }
            let mut mi = lc.insts[i];
            match mi {
                MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. } | MInst::BtImm { .. } => {
                    if let MInst::CmpImm { sz, rn, imm: 0 } = mi {
                        mi = MInst::Test { sz, rn, rm: rn };
                    }
                    if cur == Some(mi) && (!result_flags_only || reads_only_result_flags(&lc.insts, dead, i + 1, mb.end as usize)) {
                        dead[i] = true;
                        any = true;
                    } else {
                        cur = Some(mi);
                        result_flags_only = false;
                    }
                }
                MInst::Alu { op, sz, rd, .. } | MInst::AluImm { op, sz, rd, .. } | MInst::AluMem { op, sz, rd, .. }
                    if matches!(op, AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Add | AluOp::Sub) => {
                    // Arithmetic agrees with TEST on ZF, SF and PF only.
                    // Keep the ALU form when those flags are live at emission.
                    result_flags_only = matches!(op, AluOp::Add | AluOp::Sub);
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                }
                _ if !mi.keeps_flags() => cur = None,
                _ => {
                    if let Some(c) = cur {
                        let (a, b) = match c {
                            MInst::Cmp { rn, rm, .. } | MInst::Test { rn, rm, .. } => (rn, rm),
                            MInst::CmpImm { rn, .. } | MInst::TestImm { rn, .. } | MInst::BtImm { rn, .. } => (rn, rn),
                            _ => unreachable!(),
                        };
                        let mut hit = false;
                        mi.visit_operands(&infos, &mut |r, k| hit |= k != OperandKind::Use && (*r == a || *r == b));
                        if hit {
                            cur = None;
                        }
                    }
                }
            }
        }
    }
    if peepholes() {
        any |= three_way_sbb(lc, &infos, uses, dead);
        any |= narrow_ext_tests(lc, &infos, uses, dead);
    }
    if !lc.volatile_imm_store && peepholes() {
        any |= merge_zero_stores(lc, &infos, dead);
    }
    lc.call_infos = infos;
    if !any {
        return;
    }
    let mut w = 0;
    for mb in lc.mblocks.iter_mut() {
        let start = w;
        for i in mb.start as usize..mb.end as usize {
            if !dead[i] {
                lc.insts[w] = lc.insts[i];
                w += 1;
            }
        }
        mb.start = start as u32;
        mb.end = w as u32;
    }
    lc.insts.truncate(w);
    whizzler_codegen::lines::compact_locs(&mut lc.inst_locs, dead, w);
}

/// `movzx r32, x8; test r32, r32` (or `cmp r32, imm` with an unsigned
/// immediate of the narrow width) when nothing else reads `r32`: `test
/// x8, x8` (`cmp x8, imm`). CF, ZF and PF agree between the widths; only
/// readers of those are allowed (not SF or OF).
fn narrow_ext_tests(lc: &mut LowerCtx, infos: &[CallInfo], uses: &mut [u32], dead: &mut [bool]) -> bool {
    let mut any = false;
    for mb in &lc.mblocks {
        let (start, end) = (mb.start as usize, mb.end as usize);
        for i in start..end {
            if dead[i] {
                continue;
            }
            let MInst::Ext { signed: false, from: from @ (Sz::B | Sz::W), to: Sz::L | Sz::Q, rd, rn } = lc.insts[i] else { continue };
            let (Some(d), Some(_)) = (rd.as_vreg(), rn.as_vreg()) else { continue };
            if !matches!(uses[d.index()], 1 | 2) {
                continue;
            }
            // The user, in this block, before anything redefines `rn`.
            let mut user = None;
            for j in i + 1..end.min(i + 8) {
                if dead[j] {
                    continue;
                }
                let mut mi = lc.insts[j];
                let mut reads = false;
                let mut redef = false;
                mi.visit_operands(infos, &mut |r, k| {
                    reads |= *r == rd && k == OperandKind::Use;
                    redef |= (*r == rn || *r == rd) && k != OperandKind::Use;
                });
                if reads {
                    user = Some(j);
                    break;
                }
                if redef {
                    break;
                }
            }
            let Some(j) = user else { continue };
            let narrow = match lc.insts[j] {
                MInst::Test { sz: Sz::L | Sz::Q, rn: a, rm: b } if a == rd && b == rd && uses[d.index()] == 2 => {
                    MInst::Test { sz: from, rn, rm: rn }
                }
                MInst::CmpImm { sz: Sz::L | Sz::Q, rn: a, imm } if a == rd && uses[d.index()] == 1 && imm >= 0 && u64::from(imm as u32) < 1u64 << from.bits() => {
                    MInst::CmpImm { sz: from, rn, imm }
                }
                _ => continue,
            };
            // Every reader of these flags, up to the next writer.
            let mut ok = true;
            for k in j + 1..end {
                if dead[k] {
                    continue;
                }
                let mi = lc.insts[k];
                if mi.reads_flags() {
                    ok &= match mi {
                        MInst::Setcc { cc, .. } | MInst::Cmov { cc, .. } | MInst::CondBr { cc, .. } => {
                            matches!(cc, Cc::B | Cc::Ae | Cc::E | Cc::Ne | Cc::Be | Cc::A | Cc::P | Cc::Np)
                        }
                        _ => false,
                    };
                }
                if !ok || !mi.keeps_flags() {
                    break;
                }
            }
            if !ok {
                continue;
            }
            lc.insts[j] = narrow;
            dead[i] = true;
            uses[d.index()] = 0;
            any = true;
        }
    }
    any
}

/// An unsigned three-way comparison, `(a > b) - (a < b)`: `seta r1;
/// setb r2; sub r1, r2` is `seta r1; sbb r1, 0`, the carry of the
/// comparison being `a < b` (`Ord::cmp` on unsigned integers).
fn three_way_sbb(lc: &mut LowerCtx, infos: &[CallInfo], uses: &mut [u32], dead: &mut [bool]) -> bool {
    let mut any = false;
    for mb in &lc.mblocks {
        let (start, end) = (mb.start as usize, mb.end as usize);
        for i in start..end {
            if dead[i] {
                continue;
            }
            let MInst::Alu { op: AluOp::Sub, sz, flags: false, rd, rn, rm } = lc.insts[i] else { continue };
            if rn == rm || rm.as_vreg().is_none_or(|v| uses[v.index()] != 1) {
                continue;
            }
            // Back to `setb rm` and then `seta rn`, over instructions that
            // keep the flags and leave both alone.
            let mut below = None;
            let mut ok = false;
            for j in (start..i).rev() {
                if dead[j] {
                    continue;
                }
                let mut mi = lc.insts[j];
                match (mi, below) {
                    (MInst::Setcc { cc: Cc::B, rd: r }, None) if r == rm => below = Some(j),
                    (MInst::Setcc { cc: Cc::A, rd: r }, Some(_)) if r == rn => {
                        ok = true;
                        break;
                    }
                    _ => {
                        if !mi.keeps_flags() || (mi.reads_flags() && !matches!(mi, MInst::Setcc { .. })) {
                            break;
                        }
                        let mut hit = false;
                        mi.visit_operands(infos, &mut |r, k| hit |= k != OperandKind::Use && (*r == rn || *r == rm));
                        if hit {
                            break;
                        }
                    }
                }
            }
            if let (true, Some(j)) = (ok, below) {
                dead[j] = true;
                uses[rm.as_vreg().unwrap().index()] = 0;
                lc.insts[i] = MInst::AluImm { op: AluOp::Sbb, sz, flags: false, rd, rn, imm: 0 };
                any = true;
            }
        }
    }
    any
}

/// `WHIZZLER_X86_NO_PEEPHOLE=1` turns off [`merge_zero_stores`], the zeroed
/// `setcc` destination (see [`setcc_zero_first`]), [`three_way_sbb`] and
/// [`narrow_ext_tests`].
fn peepholes() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("WHIZZLER_X86_NO_PEEPHOLE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// An addressing mode without its displacement, and the displacement.
/// Register bases must be virtual: a physical one may be rewritten by an
/// instruction that does not name it as an operand.
fn split_amode(m: AMode) -> Option<(AMode, i64)> {
    match m {
        AMode::Base { base, disp } => base.is_virtual().then_some((AMode::Base { base, disp: 0 }, disp.into())),
        AMode::Index { base, index, shift, disp } => {
            (base.is_virtual() && index.is_virtual()).then_some((AMode::Index { base, index, shift, disp: 0 }, disp.into()))
        }
        AMode::Slot { slot, off } => Some((AMode::Slot { slot, off: 0 }, off.into())),
        AMode::SlotIndex { .. } => None,
        AMode::OutArg { off } => Some((AMode::OutArg { off: 0 }, off.into())),
        AMode::InArg { off } => Some((AMode::InArg { off: 0 }, off.into())),
    }
}

/// A store writes eight zero bytes at `base + disp`. Returns the store of
/// eight zero bytes right below or above it that it can join: the next one
/// in `after` (the instructions that follow it) reached through
/// instructions that neither read nor write memory nor redefine the
/// address registers, and through stores to bytes surely apart from its
/// own. Only immediate stores and the stores of `zeros` (the vector
/// registers this pass made) are such stores: a `Store` of another
/// register may be an atomic one, which must stay after every plain store
/// that precedes it.
fn zero_partner(insts: &[MInst], dead: &[bool], infos: &[CallInfo], zeros: u32, after: std::ops::Range<usize>, base: AMode, disp: i64) -> Option<usize> {
    let apart = |m: AMode, size: i64| match split_amode(m) {
        Some((b, d)) if b == base => d + size <= disp || disp + 8 <= d,
        Some((AMode::Slot { .. }, _)) => matches!(base, AMode::Slot { .. }),
        _ => false,
    };
    for j in after {
        if dead[j] {
            continue;
        }
        let mut mi = insts[j];
        match mi {
            MInst::StoreImm { sz: Sz::Q, imm: 0, mem }
                if split_amode(mem).is_some_and(|(b, d)| b == base && (d == disp + 8 || d + 8 == disp)) =>
            {
                return Some(j);
            }
            MInst::StoreImm { sz, mem, .. } if apart(mem, sz.bytes().into()) => {}
            MInst::Store { op: StoreOp::V128, rs, mem } if rs.as_vreg().is_some_and(|v| v.0 >= zeros) && apart(mem, 16) => {}
            MInst::Store { op: StoreOp::F64, rs, mem } if rs.as_vreg().is_some_and(|v| v.0 >= zeros) && apart(mem, 8) => {}
            MInst::Store { op: StoreOp::F32, rs, mem } if rs.as_vreg().is_some_and(|v| v.0 >= zeros) && apart(mem, 4) => {}
            _ if is_pure_def(&mi) => {
                let mut redefines = false;
                mi.visit_operands(infos, &mut |r, k| {
                    redefines |= k != OperandKind::Use
                        && match base {
                            AMode::Base { base, .. } => *r == base,
                            AMode::Index { base, index, .. } => *r == base || *r == index,
                            _ => false,
                        };
                });
                if redefines {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Two stores of eight zero bytes to adjacent addresses become one store
/// of a zeroed vector register (`mov qword [rsp + 32], 0` twice is 18
/// bytes; `xorps xmm0, xmm0; movups [rsp + 32], xmm0` is 8). The first
/// store moves down to the second (see [`zero_partner`] for what it may
/// pass). The register serves the following pairs of the block up to the
/// next call, and its low half the lone zero stores of four or eight bytes
/// (`movsd` / `movss`, two or three bytes shorter than the immediate).
///
/// Not when the function has a volatile immediate store (the caller
/// checks): its width and its order with the others are observable.
fn merge_zero_stores(lc: &mut LowerCtx, infos: &[CallInfo], dead: &mut [bool]) -> bool {
    const WINDOW: usize = 16;
    let zeros = lc.vreg_class.len() as u32;
    let mut any = false;
    for bi in 0..lc.mblocks.len() {
        let (start, end) = (lc.mblocks[bi].start as usize, lc.mblocks[bi].end as usize);
        let mut zero: Option<Reg> = None;
        for i in start..end {
            if dead[i] {
                continue;
            }
            let mi = lc.insts[i];
            if mi.clobbers(infos).is_some() {
                zero = None;
                continue;
            }
            let MInst::StoreImm { sz, imm: 0, mem } = mi else { continue };
            let partner = (sz == Sz::Q)
                .then(|| split_amode(mem))
                .flatten()
                .and_then(|(base, disp)| Some((zero_partner(&lc.insts, dead, infos, zeros, i + 1..end.min(i + 1 + WINDOW), base, disp)?, disp)));
            if let Some((j, disp)) = partner {
                let MInst::StoreImm { mem: other, .. } = lc.insts[j] else { unreachable!() };
                let low = if split_amode(other).is_some_and(|(_, d)| d < disp) { other } else { mem };
                let rs = match zero {
                    Some(z) => {
                        dead[i] = true;
                        any = true;
                        z
                    }
                    None => {
                        let z = Reg::vreg(whizzler_codegen::VReg(lc.vreg_class.len() as u32));
                        lc.vreg_class.push(RegClass::Vector);
                        lc.insts[i] = MInst::VConst { rd: z, bits: [0, 0] };
                        zero = Some(z);
                        z
                    }
                };
                lc.insts[j] = MInst::Store { op: StoreOp::V128, rs, mem: low };
            } else if let Some(rs) = zero
                && matches!(sz, Sz::Q | Sz::L)
            {
                lc.insts[i] = MInst::Store { op: if sz == Sz::Q { StoreOp::F64 } else { StoreOp::F32 }, rs, mem };
            }
        }
    }
    any
}

fn terminator_successors(mi: &MInst, jt: &[u32], out: &mut smallvec::SmallVec<[u32; 4]>) {
    out.clear();
    match *mi {
        MInst::Jump { target } => out.push(target),
        MInst::Invoke { normal, pad, .. } => {
            out.push(normal);
            out.push(pad);
        }
        MInst::CondBr { taken, not_taken, .. } => {
            out.push(taken);
            if not_taken != taken {
                out.push(not_taken);
            }
        }
        MInst::JumpTable { start, len, .. } => {
            for &t in &jt[start as usize..(start + len) as usize] {
                if !out.contains(&t) {
                    out.push(t);
                }
            }
        }
        _ => {}
    }
}

fn build_regalloc_func(lc: &mut LowerCtx, ec: &mut EmitCtx) -> R<()> {
    let ra = &mut ec.ra;
    ra.clear();
    ra.vreg_class.extend_from_slice(&lc.vreg_class);
    let nv = lc.vreg_class.len();
    ra.remat.resize(nv, false);
    ec.remat_def.clear();
    ec.remat_def.resize(nv, NONE);
    for (i, mi) in lc.insts.iter().enumerate() {
        if let MInst::MovImm { rd, .. } | MInst::FConst { rd, .. } | MInst::VConst { rd, .. } | MInst::StackAddr { rd, .. } = *mi
            && let Some(v) = rd.as_vreg()
        {
            ra.remat[v.index()] = true;
            ec.remat_def[v.index()] = i as u32;
        }
    }
    ec.id_to_index.clear();
    ec.id_to_index.resize(lc.num_mblock_ids as usize, NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        ec.id_to_index[mb.id as usize] = li as u32;
    }
    let infos = std::mem::take(&mut lc.call_infos);
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    for mb in lc.mblocks.iter() {
        ra.begin_block();
        for &p in &lc.params_pool[mb.params.0 as usize..mb.params.1 as usize] {
            ra.add_param(p);
        }
        for i in mb.start..mb.end {
            let op_start = ra.operands.len() as u32;
            let mi = &mut lc.insts[i as usize];
            mi.visit_operands(&infos, &mut |r, k| ra.operands.push(Operand::new(*r, k)));
            let flags = if mi.is_move() {
                INST_IS_MOVE_FLAG
            } else if mi.wants_reuse() {
                if mi.reuse_commutes() { INST_REUSE_HINT_FLAG | INST_REUSE_COMMUTES_FLAG } else { INST_REUSE_HINT_FLAG }
            } else if matches!(mi, MInst::Invoke { .. }) {
                INST_UNWINDS_FLAG
            } else {
                0
            };
            let clobber = match mi.clobbers(&infos) {
                Some(s) => ra.add_clobber_set(s),
                None => NO_CLOBBER_ID,
            };
            ra.add_inst(op_start, flags, clobber);
        }
        if mb.start == mb.end {
            lc.call_infos = infos;
            return internal_err("empty machine block");
        }
        terminator_successors(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut succs);
        for &s in &succs {
            let li = ec.id_to_index[s as usize];
            if li == NONE {
                lc.call_infos = infos;
                return internal_err(format!("branch to unknown block id {s}"));
            }
            ra.add_succ(li);
        }
        for &a in &lc.args_pool[mb.args.0 as usize..mb.args.1 as usize] {
            ra.add_arg(a);
        }
    }
    lc.call_infos = infos;
    Ok(())
}

/// The stack slot an instruction addresses, if any.
fn slot_of(mi: &MInst) -> Option<u32> {
    match *mi {
        MInst::AluMem { mem, .. }
        | MInst::TestMemImm { mem, .. }
        | MInst::CmpMemImm { mem, .. }
        | MInst::CmpMem { mem, .. }
        | MInst::TestMem { mem, .. }
        | MInst::ImulMemImm { mem, .. }
        | MInst::Lea { mem, .. }
        | MInst::Load { mem, .. }
        | MInst::Store { mem, .. }
        | MInst::StoreImm { mem, .. }
        | MInst::Prefetch { mem, .. }
        | MInst::Avx2Mem { mem, .. }
        | MInst::VAluMem { mem, .. }
        | MInst::LockCmpxchg { mem, .. }
        | MInst::AluMemImm { mem, .. }
        | MInst::LockXadd { mem, .. }
        | MInst::Xchg { mem, .. }
        | MInst::AtomicRmwLoop { mem, .. } => match mem {
            AMode::Slot { slot, .. } | AMode::SlotIndex { slot, .. } => Some(slot),
            _ => None,
        },
        MInst::StackAddr { slot, .. } => Some(slot),
        _ => None,
    }
}

/// Frame layout, from the final rsp up: outgoing arguments, the spill
/// units and the stack slots, the callee-saved registers. An access is a
/// 4-byte `[rbp + disp8]` within 128 bytes below rbp, a 5-byte
/// `[rsp + disp8]` within 128 bytes above rsp, and 7 or 8 bytes elsewhere:
/// the spill groups and slots accessed most go into those two windows (the
/// one below rbp first), the others between them in their order.
fn layout_frame(lc: &LowerCtx, ec: &mut EmitCtx, f: &Function) -> R<Frame> {
    let win64 = crate::abi::uses_win64(&f.sig, lc.win64);
    // An explicit SysV call may overwrite registers that a Windows caller
    // expects back, even when this function allocated no value to them.
    let calls_sysv = lc.win64 && lc.call_infos.iter().any(|call| call.clobbers.contains(xmm(15)));
    let used = if win64 && calls_sysv { ec.ra_out.used.union(call_clobbers(false)) } else { ec.ra_out.used };
    let used = used.union(lc.asm_regs);
    // XMM5 is an incoming/outgoing SysV argument and may also be an inline-asm
    // operand on Win64. XMM15 is reserved in both register environments and
    // saved when the Windows ABI requires it.
    let xscratch = if win64 && !calls_sysv && !lc.asm_regs.contains(xmm(5)) { 5 } else { 15 };
    let used = if win64 && xscratch == 15 { used.with(xmm(15)) } else { used };
    let saved: Vec<PReg> = saved_gprs(win64).iter().copied().filter(|&p| used.contains(p)).collect();
    let mut outgoing = align_up(lc.outgoing_size, 16);
    let mut saved_xmm = Vec::new();
    if win64 {
        for r in 6..16 {
            if used.contains(xmm(r)) {
                saved_xmm.push((r, outgoing));
                outgoing += 16;
            }
        }
    }
    let nunits = ec.ra_out.num_spill_slots as usize;
    // Spill units: accesses, and whether unit s+1 goes with unit s (both
    // halves of a vector).
    let mut ucount = vec![0u32; nunits];
    let mut tied = vec![false; nunits];
    for e in &ec.ra_out.edits {
        for l in [e.from, e.to] {
            if let Loc::Stack(s) = l {
                let s = s as usize;
                if s < nunits {
                    ucount[s] += 1;
                    if e.class == RegClass::Vector && s + 1 < nunits {
                        tied[s] = true;
                    }
                }
            }
        }
    }
    let mut slots: Vec<(u32, u32)> = f.slots.iter().map(|s| (s.size, s.align)).chain(lc.extra_slots.iter().copied()).collect();
    if lc.win64 {
        for (size, align) in &mut slots {
            if *align > 16 {
                *size = size.checked_add(*align - 16).ok_or_else(|| CodegenError::Abi("stack slot too large".into()))?;
                *align = 16;
            }
        }
    }
    let mut scount = vec![0u32; slots.len()];
    for mi in &lc.insts {
        if let Some(sl) = slot_of(mi)
            && let Some(c) = scount.get_mut(sl as usize)
        {
            *c += 1;
        }
    }
    // Items: (accesses, size, align, spill group start or slot).
    enum It {
        Spill(usize, usize),
        Slot(usize),
    }
    let mut items: Vec<(u32, u32, u32, It)> = Vec::new();
    let mut u = 0;
    while u < nunits {
        let start = u;
        let mut c = ucount[u];
        while tied[u] && u + 1 < nunits {
            u += 1;
            c += ucount[u];
        }
        u += 1;
        items.push((c, 8 * (u - start) as u32, 8, It::Spill(start, u)));
    }
    // The stack-protector canary is placed above everything else (below).
    let canary = lc.canary_slot.map(|c| c as usize);
    for (i, &(size, align)) in slots.iter().enumerate() {
        if Some(i) != canary {
            items.push((scount[i], size, align.max(1), It::Slot(i)));
        }
    }
    let canary_bytes = if canary.is_some() { 8 } else { 0 };
    let max_align = slots.iter().map(|s| s.1.max(1)).fold(lc.outgoing_align, u32::max);
    let realign = if max_align > 16 { max_align } else { 0 };
    let too_big = || CodegenError::Abi(format!("stack frame of `{}` exceeds 2 GiB", f.name));
    let raw_sum = items.iter().try_fold(outgoing as u64, |o, &(_, size, align, _)| {
        if u64::from(align) > X86_FRAME_MAX {
            return None;
        }
        let next = o.checked_add(u64::from(size))?;
        (next <= X86_FRAME_MAX).then_some(next)
    });
    if raw_sum.is_none_or(|t| t + canary_bytes as u64 + 8 * saved.len() as u64 + u64::from(realign) > X86_FRAME_MAX) {
        return Err(too_big());
    }
    // 0: bottom window, 1: middle, 2: top window.
    let mut place = vec![1u8; items.len()];
    if !env_flag_frame_order() {
        let mut order: Vec<usize> = (0..items.len()).filter(|&i| items[i].0 > 0).collect();
        // Accesses per byte of window taken (8-byte units).
        order.sort_by_key(|&i| std::cmp::Reverse((items[i].0 as u64 * 64 / align_up(items[i].1.max(8), 8) as u64, items[i].0)));
        // The top window loses the callee-saved pushes and the padding
        // that aligns the frame (as estimated from the sizes; alignment
        // gaps may push the last items out).
        let align_up_u64 = |v: u64, a: u64| v.div_ceil(a) * a;
        let est = align_up_u64(items.iter().fold(outgoing as u64, |o, it| align_up_u64(o, it.2 as u64) + it.1 as u64), 8) + canary_bytes as u64;
        let pad = align_up_u64(est, 16) - est + if saved.len() % 2 == 1 { 8 } else { 0 };
        let mut top_cap: i64 = if realign == 0 { 128 - 8 * saved.len() as i64 - pad as i64 - canary_bytes as i64 } else { 0 };
        let mut bot_cap: i64 = 128 - outgoing as i64;
        for i in order {
            let sz = align_up_u64(items[i].1 as u64, items[i].2 as u64) as i64;
            if sz <= top_cap {
                top_cap -= sz;
                place[i] = 2;
            } else if sz <= bot_cap {
                bot_cap -= sz;
                place[i] = 0;
            }
        }
    }
    let mut seq: Vec<usize> = Vec::with_capacity(items.len());
    let mut bottom: Vec<usize> = (0..items.len()).filter(|&i| place[i] == 0).collect();
    bottom.sort_by_key(|&i| std::cmp::Reverse(items[i].0));
    seq.extend(bottom);
    seq.extend((0..items.len()).filter(|&i| place[i] == 1));
    let mut top: Vec<usize> = (0..items.len()).filter(|&i| place[i] == 2).collect();
    top.sort_by_key(|&i| items[i].0);
    seq.extend(top);
    let mut spill_off = vec![0u32; nunits];
    ec.slot_off.clear();
    ec.slot_off.resize(slots.len(), 0);
    // Every rsp/rbp-relative access takes an i32 displacement: a frame past
    // 2 GiB (or one whose layout overflows u32) is refused instead of
    // wrapping into a frame smaller than its slots.
    let total = seq.iter().try_fold(outgoing as u64, |o, &i| {
        let (_, size, align, _) = items[i];
        let end = (o.div_ceil(align as u64) * align as u64) + size as u64;
        (end <= X86_FRAME_MAX).then_some(end)
    });
    if total.is_none_or(|t| t + 8 + 16 + 8 * saved.len() as u64 + u64::from(realign) > X86_FRAME_MAX) {
        return Err(too_big());
    }
    let mut off = outgoing;
    for i in seq {
        let (_, size, align, ref it) = items[i];
        off = align_up(off, align);
        match *it {
            It::Spill(a, b) => {
                for (k, s) in (a..b).enumerate() {
                    spill_off[s] = off + 8 * k as u32;
                }
            }
            It::Slot(sl) => ec.slot_off[sl] = off,
        }
        off += size;
    }
    if let Some(c) = canary {
        // Highest slot, right below the callee-saved pushes, the saved rbp
        // and the return address: a buffer overflowing upward reaches it
        // first.
        off = align_up(off, 8);
        ec.slot_off[c] = off;
        off = off.checked_add(8).ok_or_else(|| CodegenError::Abi("stack frame too large".into()))?;
    }
    let needs_frame = lc.has_calls || off > 0 || !saved.is_empty();
    // After `push rbp` the stack is 16-byte aligned; keep it so below the
    // callee-saved pushes.
    let mut locals = align_up(off, 16);
    if needs_frame && saved.len() % 2 == 1 {
        locals += 8;
    }
    Ok(Frame { win64: lc.win64, msvc: lc.msvc, xscratch, needs_frame, saved, saved_xmm, locals, realign, spill_off })
}

/// `WHIZZLER_X86_FRAME_ORDER=1` keeps spill units and slots in their order (for A/B checks).
fn env_flag_frame_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WHIZZLER_X86_FRAME_ORDER").is_some_and(|v| v == "1"))
}

/// Mach-O compact unwind encoding (x86-64).
fn compact_unwind(fr: &Frame) -> UnwindInfo {
    if !fr.needs_frame {
        // UNWIND_X86_64_MODE_STACK_IMMD, stack size 8 (the return address).
        return UnwindInfo::CompactUnwind(0x0201_0000);
    }
    // UNWIND_X86_64_MODE_RBP_FRAME: the saved registers start at
    // rbp - 8 * offset, lowest address (last pushed) first.
    let n = fr.saved.len() as u32;
    let mut enc = 0x0100_0000 | n << 16;
    for (k, p) in fr.saved.iter().rev().enumerate() {
        let code = match p.0 {
            3 => 1,
            12 => 2,
            13 => 3,
            14 => 4,
            15 => 5,
            _ => 0,
        };
        enc |= code << (3 * k as u32);
    }
    UnwindInfo::CompactUnwind(enc)
}

/// Resolve jump chains in linear time. For a cycle, keep one block whose
/// unconditional jump will target itself. The entry is always an anchor.
fn resolve_jump_chains(direct: &[u32], forward: &mut [u32]) {
    const VISITING: u32 = NONE - 1;
    forward.fill(NONE);
    for id in 0..direct.len() {
        if forward[id] != NONE { continue; }
        let mut t = id;
        while forward[t] == NONE && direct[t] != NONE {
            forward[t] = VISITING;
            t = direct[t] as usize;
        }
        let target = match forward[t] {
            NONE => { forward[t] = t as u32; t as u32 }
            VISITING => t as u32,
            known => known,
        };
        let mut t = id;
        while forward[t] == VISITING {
            forward[t] = target;
            t = direct[t] as usize;
        }
    }
}

/// These instructions emit zero bytes after allocation.
fn elided_copy(mi: &MInst) -> bool {
    mi.copy_regs().is_some_and(|(d, s)| d == s)
        || matches!(mi, MInst::Cmov { rd, rn, rm, .. } if rd == rn && rd == rm)
}

/// Blocks consisting of a lone jump with no allocator moves are skipped;
/// branches to them go straight to their final target.
fn compute_forwarding(lc: &LowerCtx, ec: &mut EmitCtx) {
    let n = lc.num_mblock_ids as usize;
    ec.forward.resize(n, NONE);
    let edits = &ec.ra_out.edits;
    let tails_from = ec.tails_from;
    let direct = &mut ec.scratch_u32;
    direct.clear();
    direct.resize(n, NONE);
    // Blocks with edge moves are candidates for merging after jump threading.
    // (target, first edit, number of edits, id).
    let mut cands: smallvec::SmallVec<[(u32, u32, u32, u32); 16]> = smallvec::SmallVec::new();
    for mb in lc.mblocks.iter().skip(1) {
        let Some((last, body)) = lc.insts[mb.start as usize..mb.end as usize].split_last() else { continue };
        let MInst::Jump { target } = *last else { continue };
        if !body.iter().all(elided_copy) { continue; }
        let k = edits.partition_point(|e| e.gap < mb.start);
        let count = edits[k..].partition_point(|e| e.gap < mb.end);
        if count == 0 {
            // (A shared tail is fallen into: it stays where it is.)
            if mb.id < tails_from {
                direct[mb.id as usize] = target;
            }
        } else {
            cands.push((target, k as u32, count as u32, mb.id));
        }
    }
    resolve_jump_chains(direct, &mut ec.forward);
    for cand in &mut cands {
        cand.0 = ec.forward[cand.0 as usize];
    }
    if cands.len() < 2 {
        return;
    }
    // (Shared tails first in their run: they are kept.)
    cands.sort_unstable_by_key(|c| (c.0, c.2, c.3 < tails_from));
    let same = |a: &(u32, u32, u32, u32), b: &(u32, u32, u32, u32)| {
        a.0 == b.0
            && a.2 == b.2
            && (0..a.2 as usize).all(|j| {
                let (x, y) = (&edits[a.1 as usize + j], &edits[b.1 as usize + j]);
                x.from == y.from && x.to == y.to && x.class == y.class
            })
    };
    let mut merged = false;
    for i in 1..cands.len() {
        // The first block of the run with the same target and length
        // that has the same moves (it is kept: nothing is forwarded to a
        // forwarded block).
        let mut j = i;
        while j > 0 && cands[j - 1].0 == cands[i].0 && cands[j - 1].2 == cands[i].2 {
            j -= 1;
        }
        if cands[i].3 >= tails_from {
            continue;
        }
        if let Some(keep) = (j..i).find(|&k| direct[cands[k].3 as usize] == NONE && same(&cands[k], &cands[i])) {
            direct[cands[i].3 as usize] = cands[keep].3;
            merged = true;
        }
    }
    if merged {
        for forward in &mut ec.forward[..n] {
            let t = *forward as usize;
            // (Set by the merge: its target is a kept block, which
            // forwards nowhere.)
            if direct[t] != NONE && direct[direct[t] as usize] == NONE {
                *forward = direct[t];
            }
        }
    }
}

/// `cmp; setcc r8; movzx r32, r8` as `xor r32, r32; cmp; setcc r8`, one or
/// two bytes shorter, and the result no longer waits for the register's
/// previous value. `first` is the comparison and `next` the instruction
/// right after it, with no allocator edit between them. Returns the
/// hardware number of the register to zero before `first`.
///
/// * `first` only writes the flags, and all of them: nothing after it
///   reads a flag from before it, so the `xor` may change them.
/// * `first` does not read the register. Its previous value is then dead:
///   `setcc` overwrites it, and without an edit nothing else reads it in
///   between.
fn setcc_zero_first(mut first: MInst, next: MInst, infos: &[CallInfo]) -> Option<u8> {
    if !peepholes() {
        return None;
    }
    let MInst::Setcc { rd, .. } = next else { return None };
    if !matches!(
        first,
        MInst::Cmp { .. }
            | MInst::CmpImm { .. }
            | MInst::CmpMem { .. }
            | MInst::CmpMemImm { .. }
            | MInst::Test { .. }
            | MInst::TestImm { .. }
            | MInst::TestMem { .. }
            | MInst::TestMemImm { .. }
            | MInst::FCmp { .. }
    ) {
        return None;
    }
    let mut read = false;
    first.visit_operands(infos, &mut |r, _| read |= *r == rd);
    (!read).then(|| hw_encoding(rd.to_preg()))
}

fn emit_body(
    em: &mut Emitter<'_>,
    lc: &LowerCtx,
    ra: &RaOutput,
    forward: &[u32],
    label_off: &mut [u32],
    live: &mut Vec<usize>,
    flags_after: &[bool],
) -> R<()> {
    em.prologue();
    let edits = &ra.edits;
    live.clear();
    live.extend(lc.emit_seq.iter().map(|&li| li as usize).filter(|&li| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id));
    // The source location of each instruction: none without debug info,
    // and then nothing is looked up per instruction.
    let inst_locs = em.inst_locs;
    let dbg = !inst_locs.is_empty();
    for (pos, &li) in live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let mut ek = edits.partition_point(|e| e.gap < mb.start);
        em.cold = mb.cold;
        let (last, body) = lc.insts[mb.start as usize..mb.end as usize].split_last().unwrap();
        let bare_exit = matches!(last, MInst::Trap { .. } | MInst::Ret { .. })
            && edits.get(ek).is_none_or(|e| e.gap >= mb.end) && body.iter().all(elided_copy);
        // A block that only traps: one per function. Later ones are the
        // first one, when nothing falls through to them.
        if bare_exit && matches!(last, MInst::Trap { code, .. } if *code < whizzler_ir::TRAP_BRK_IMM)
        {
            if em.trap_at == NONE {
                em.trap_at = em.code.len() as u32;
            } else if em.no_fallthrough() {
                label_off[mb.id as usize] = em.trap_at;
                em.bound[mb.id as usize] = em.trap_at;
                continue;
            }
        }
        // A block that only returns, when nothing falls through to it, is
        // the epilogue emitted before: branches to it go there, instead
        // of to a jump to it (or to another copy of a short epilogue).
        if bare_exit && matches!(last, MInst::Ret { .. })
            && em.epilogue_at != NONE
            && em.no_fallthrough()
        {
            label_off[mb.id as usize] = em.epilogue_at;
            em.bound[mb.id as usize] = em.epilogue_at;
            continue;
        }
        label_off[mb.id as usize] = em.code.len() as u32;
        em.bound[mb.id as usize] = em.code.len() as u32;
        // A line-table row where the block starts, whatever the row before
        // it is: the first location of its instructions. (The prologue
        // keeps the function's line.)
        if dbg {
            em.cur_row = 0;
            let loc = inst_locs[mb.start as usize..mb.end as usize].iter().copied().find(|&l| l != 0).unwrap_or(0);
            if !em.code.is_empty() {
                em.emit_line_row(loc);
            }
        }
        let next = live.get(pos + 1).map_or(NONE, |&n| lc.mblocks[n].id);
        let mut packed = None;
        for i in mb.start..mb.end {
            em.scratch_busy = false;
            em.xscratch_busy = false;
            // A line-table row where the source location changes.
            if dbg {
                em.emit_line_row(inst_locs[i as usize]);
            }
            while ek < edits.len() && edits[ek].gap < i {
                ek += 1;
            }
            let mi = lc.insts[i as usize];
            let flags_live = flags_after[i as usize];
            em.gap_flags_live = mi.reads_flags() || (flags_live && mi.keeps_flags());
            while ek < edits.len() && edits[ek].gap == i {
                let e = edits[ek];
                em.emit_edit(e.from, e.to, e.class)?;
                ek += 1;
            }
            em.gap_flags_live = true;
            if matches!(mi, MInst::Avx2Binary { .. } | MInst::Avx2Mem { .. } | MInst::Avx2Mask { .. }) {
                // An edit can spill or move either half. At a block boundary
                // another predecessor can also supply different upper bits.
                let more = i + 1 < mb.end
                    && matches!(lc.insts[i as usize + 1], MInst::Avx2Binary { .. } | MInst::Avx2Mem { .. } | MInst::Avx2Mask { .. })
                    && edits.get(ek).is_none_or(|e| e.gap != i + 1);
                em.num_insts += 1;
                packed = em.emit_avx2_inst(mi, packed, more);
            } else {
                if i + 1 < mb.end
                    && edits.get(ek).is_none_or(|e| e.gap != i + 1)
                    && let Some(d) = setcc_zero_first(mi, lc.insts[i as usize + 1], &lc.call_infos)
                {
                    em.alu_group1_rr(6, Sz::L, d, d);
                    em.setcc_zeroed = true;
                }
                em.emit_inst(&mi, next, forward, &lc.jt_targets, flags_live)?;
                if em.frame.win64 && matches!(mi, MInst::Call { .. } | MInst::CallInd { .. }) {
                    // The Windows unwinder classifies a caller by its return PC.
                    // Keep a byte before an epilogue or a block boundary. These
                    // instructions always emit body code, even without RA edits.
                    let body_follows = i + 1 < mb.end && matches!(lc.insts[i as usize + 1],
                        MInst::Load { .. } | MInst::Store { .. } | MInst::StoreImm { .. }
                        | MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::CmpMem { .. } | MInst::CmpMemImm { .. }
                        | MInst::Test { .. } | MInst::TestImm { .. } | MInst::TestMem { .. } | MInst::TestMemImm { .. }
                        | MInst::Call { .. } | MInst::CallInd { .. });
                    if !body_follows { em.emit_u8(0x90); }
                }
            }
        }
    }
    Ok(())
}

impl Emitter<'_> {
    // ------------------------------------------------------- primitives

    #[inline]
    /// The instruction emitted last never continues to the next one.
    fn no_fallthrough(&self) -> bool {
        self.dead_end == self.code.len() as u32
    }

    /// A line-table row at the call being emitted.
    fn line_row(&mut self, info: u32) {
        if let Some(&loc) = self.call_locs.get(info as usize) {
            self.emit_line_row(loc);
        }
    }

    /// A line-table row for the code that follows, unless `loc` (none: 0)
    /// is already in effect.
    #[inline]
    fn emit_line_row(&mut self, loc: u64) {
        let at = self.code.len() as u32;
        whizzler_codegen::lines::line_row(self.lines, &mut self.cur_row, at, loc);
    }

    fn code_offset(&self) -> u32 {
        self.code.len() as u32
    }
    #[inline]
    fn emit_u8(&mut self, v: u8) {
        self.code.push(v);
    }

    /// 64-bit (`Q`) or 32-bit register copy.
    fn mov_rr(&mut self, sz: Sz, d: u8, s: u8) {
        enc::encode_rr(self.code, 0, sz == Sz::Q, 0x89, s, d, 0);
    }
    fn mov_ri(&mut self, d: u8, v: u64) {
        if v <= u32::MAX as u64 {
            enc::op_plus_reg(self.code, false, 0xB8, d);
            enc::emit_imm32(self.code, v as u32 as i32);
        } else if v as i64 == (v as i64 as i32) as i64 {
            enc::encode_rr(self.code, 0, true, 0xC7, 0, d, 0);
            enc::emit_imm32(self.code, v as i64 as i32);
        } else {
            enc::op_plus_reg(self.code, true, 0xB8, d);
            enc::emit_imm64(self.code, v);
        }
    }
    fn movaps(&mut self, d: u8, s: u8) {
        if d != s {
            enc::encode_rr(self.code, 0, false, 0x0F28, d, s, 0);
        }
    }
    /// SSE reg-reg: `op reg, rm`.
    fn emit_sse_rr(&mut self, op: SseOp, reg: u8, rm: u8) {
        enc::encode_rr(self.code, op.prefix(), false, op.opcode(), reg, rm, 0);
    }
    fn emit_sse_rm(&mut self, op: SseOp, reg: u8, m: Mem) {
        enc::encode_rm(self.code, op.prefix(), false, op.opcode(), reg, m, false);
    }
    /// Integer ALU `dst = dst op src`.
    fn alu_rr(&mut self, op: AluOp, sz: Sz, dst: u8, src: u8) {
        if op == AluOp::Imul {
            enc::encode_rr(self.code, 0, sz == Sz::Q, 0x0FAF, dst, src, 0);
        } else {
            self.alu_group1_rr(op as u8, sz, dst, src);
        }
    }
    /// `op r/m, r` of the classic ALU group (`n` = 0 add ... 7 cmp).
    fn alu_group1_rr(&mut self, n: u8, sz: Sz, rm: u8, reg: u8) {
        let (pfx, opc, byte) = match sz {
            Sz::B => (0, n << 3, 3),
            Sz::W => (0x66, n << 3 | 1, 0),
            _ => (0, n << 3 | 1, 0),
        };
        enc::encode_rr(self.code, pfx, sz == Sz::Q, opc as u32, reg, rm, byte);
    }
    fn alu_group1_ri(&mut self, n: u8, sz: Sz, rm: u8, imm: i32) {
        let short = sz != Sz::B && (-128..=127).contains(&imm);
        if rm == hw_encoding(RAX) && !short {
            self.accumulator_opcode(sz, n << 3 | 4);
        } else {
            let opcode = if short { 0x83 } else if sz == Sz::B { 0x80 } else { 0x81 };
            enc::encode_rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, n, rm, if sz == Sz::B { 2 } else { 0 });
        }
        self.sized_imm(if short { Sz::B } else { sz }, imm);
    }
    /// AL/AX/EAX/RAX immediate forms omit the ModRM byte.
    fn accumulator_opcode(&mut self, sz: Sz, byte_opcode: u8) {
        match sz {
            Sz::W => self.emit_u8(0x66),
            Sz::Q => self.emit_u8(0x48),
            _ => {}
        }
        self.emit_u8(byte_opcode + u8::from(sz != Sz::B));
    }
    fn sized_imm(&mut self, sz: Sz, imm: i32) {
        match sz {
            Sz::B => enc::emit_imm8(self.code, imm),
            Sz::W => enc::emit_imm16(self.code, imm),
            Sz::L | Sz::Q => enc::emit_imm32(self.code, imm),
        }
    }
    /// `op r, [m]` of the classic ALU group.
    fn alu_group1_rm(&mut self, n: u8, sz: Sz, reg: u8, m: Mem) {
        let (pfx, opc) = match sz {
            Sz::B => (0, n << 3 | 2),
            Sz::W => (0x66, n << 3 | 3),
            _ => (0, n << 3 | 3),
        };
        enc::encode_rm(self.code, pfx, sz == Sz::Q, opc as u32, reg, m, sz == Sz::B);
    }
    fn alu_group1_mi(&mut self, n: u8, sz: Sz, m: Mem, imm: i32) {
        match sz {
            Sz::B => {
                enc::encode_rm(self.code, 0, false, 0x80, n, m, false);
                enc::emit_imm8(self.code, imm);
            }
            _ => {
                let pfx = if sz == Sz::W { 0x66 } else { 0 };
                if (-128..=127).contains(&imm) {
                    enc::encode_rm(self.code, pfx, sz == Sz::Q, 0x83, n, m, false);
                    enc::emit_imm8(self.code, imm);
                } else {
                    enc::encode_rm(self.code, pfx, sz == Sz::Q, 0x81, n, m, false);
                    if sz == Sz::W { enc::emit_imm16(self.code, imm) } else { enc::emit_imm32(self.code, imm) }
                }
            }
        }
    }
    fn alu_ri(&mut self, op: AluOp, sz: Sz, dst: u8, imm: i32) {
        if op == AluOp::Imul {
            self.imul_rri(sz, dst, dst, imm);
        } else {
            self.alu_group1_ri(op as u8, sz, dst, imm);
        }
    }
    fn imul_rri(&mut self, sz: Sz, dst: u8, src: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            enc::encode_rr(self.code, 0, sz == Sz::Q, 0x6B, dst, src, 0);
            enc::emit_imm8(self.code, imm);
        } else {
            enc::encode_rr(self.code, 0, sz == Sz::Q, 0x69, dst, src, 0);
            enc::emit_imm32(self.code, imm);
        }
    }
    fn lea(&mut self, sz: Sz, d: u8, m: Mem) {
        // `lea d, [b]` (4 bytes with rsp, r12 or r13 as base) is `mov d, b`.
        if m.base != enc::NONE && m.base & 7 >= 4 && m.index == enc::NONE && m.disp == 0 && m.base != d {
            self.mov_rr(if sz == Sz::Q { Sz::Q } else { Sz::L }, d, m.base);
            return;
        }
        enc::encode_rm(self.code, 0, sz == Sz::Q, 0x8D, d, m, false);
    }
    /// 64-bit load / store of a GPR.
    fn load64(&mut self, d: u8, m: Mem) {
        enc::encode_rm(self.code, 0, true, 0x8B, d, m, false);
    }
    fn store64(&mut self, s: u8, m: Mem) {
        enc::encode_rm(self.code, 0, true, 0x89, s, m, false);
    }
    /// Returns the displacement offset for a RIP-relative operand.
    fn load_reg(&mut self, op: LoadOp, d: u8, m: Mem) -> usize {
        let c = &mut *self.code;
        match op {
            LoadOp::U8 => enc::encode_rm(c, 0, false, 0x0FB6, d, m, false),
            LoadOp::U16 => enc::encode_rm(c, 0, false, 0x0FB7, d, m, false),
            LoadOp::U32 => enc::encode_rm(c, 0, false, 0x8B, d, m, false),
            LoadOp::S8L => enc::encode_rm(c, 0, false, 0x0FBE, d, m, false),
            LoadOp::S8Q => enc::encode_rm(c, 0, true, 0x0FBE, d, m, false),
            LoadOp::S16L => enc::encode_rm(c, 0, false, 0x0FBF, d, m, false),
            LoadOp::S16Q => enc::encode_rm(c, 0, true, 0x0FBF, d, m, false),
            LoadOp::S32Q => enc::encode_rm(c, 0, true, 0x63, d, m, false),
            LoadOp::Q64 => enc::encode_rm(c, 0, true, 0x8B, d, m, false),
            LoadOp::F32 => enc::encode_rm(c, 0xF3, false, 0x0F10, d, m, false),
            LoadOp::F64 => enc::encode_rm(c, 0xF2, false, 0x0F10, d, m, false),
            LoadOp::V128 => enc::encode_rm(c, 0, false, 0x0F10, d, m, false),
        }
    }

    /// Store of the low `sz` bytes of a GPR.
    fn store(&mut self, sz: Sz, s: u8, m: Mem) {
        match sz {
            Sz::B => enc::encode_rm(self.code, 0, false, 0x88, s, m, true),
            Sz::W => enc::encode_rm(self.code, 0x66, false, 0x89, s, m, false),
            Sz::L => enc::encode_rm(self.code, 0, false, 0x89, s, m, false),
            Sz::Q => enc::encode_rm(self.code, 0, true, 0x89, s, m, false),
        };
    }
    /// Zero-extending load of `sz` bytes.
    fn load_zext(&mut self, sz: Sz, d: u8, m: Mem) {
        match sz {
            Sz::B => enc::encode_rm(self.code, 0, false, 0x0FB6, d, m, false),
            Sz::W => enc::encode_rm(self.code, 0, false, 0x0FB7, d, m, false),
            Sz::L => enc::encode_rm(self.code, 0, false, 0x8B, d, m, false),
            Sz::Q => enc::encode_rm(self.code, 0, true, 0x8B, d, m, false),
        };
    }
    fn store_imm(&mut self, sz: Sz, m: Mem, imm: i32) {
        match sz {
            Sz::B => {
                enc::encode_rm(self.code, 0, false, 0xC6, 0, m, false);
                enc::emit_imm8(self.code, imm);
            }
            Sz::W => {
                enc::encode_rm(self.code, 0x66, false, 0xC7, 0, m, false);
                enc::emit_imm16(self.code, imm);
            }
            _ => {
                enc::encode_rm(self.code, 0, sz == Sz::Q, 0xC7, 0, m, false);
                enc::emit_imm32(self.code, imm);
            }
        }
    }
    fn push(&mut self, r: u8) {
        enc::op_plus_reg(self.code, false, 0x50, r);
    }
    fn pop(&mut self, r: u8) {
        enc::op_plus_reg(self.code, false, 0x58, r);
    }
    /// `setcc r8` (simple conditions only).
    fn setcc(&mut self, cc: Cc, r: u8) {
        enc::encode_rr(self.code, 0, false, 0x0F90 + cc.encoding() as u32, 0, r, 2);
    }
    fn cmov(&mut self, sz: Sz, cc: Cc, d: u8, s: u8) {
        enc::encode_rr(self.code, 0, sz == Sz::Q, 0x0F40 + cc.encoding() as u32, d, s, 0);
    }
    /// Short conditional jump to a local label bound later with [`Self::bind_short_jump`].
    fn emit_short_jcc(&mut self, cc: Cc) -> usize {
        self.emit_u8(0x70 + cc.encoding());
        self.emit_u8(0);
        self.code.len()
    }
    fn emit_short_jmp(&mut self) -> usize {
        self.emit_u8(0xEB);
        self.emit_u8(0);
        self.code.len()
    }
    fn bind_short_jump(&mut self, j: usize) {
        let d = self.code.len() - j;
        debug_assert!(d < 128);
        self.code[j - 1] = d as u8;
    }
    /// Short backward jump to `target`.
    fn emit_short_jcc_back(&mut self, cc: Cc, target: usize) {
        let d = target as i64 - (self.code.len() as i64 + 2);
        debug_assert!(d >= -128);
        self.emit_u8(0x70 + cc.encoding());
        self.emit_u8(d as u8);
    }
    /// Jumps to local labels when the (possibly compound) condition holds;
    /// returns the jumps to bind.
    fn emit_short_jump_if(&mut self, cc: Cc) -> [usize; 2] {
        match cc {
            Cc::FNe => {
                let a = self.emit_short_jcc(Cc::Ne);
                let b = self.emit_short_jcc(Cc::P);
                [a, b]
            }
            Cc::FEq => {
                let over = self.emit_short_jcc(Cc::Ne);
                let a = self.emit_short_jcc(Cc::Np);
                self.bind_short_jump(over);
                [a, a]
            }
            c => {
                let a = self.emit_short_jcc(c);
                [a, a]
            }
        }
    }
    fn bind_short_jumps(&mut self, js: [usize; 2]) {
        self.bind_short_jump(js[0]);
        if js[1] != js[0] {
            self.bind_short_jump(js[1]);
        }
    }

    fn reloc(&mut self, at: usize, kind: RelocKind, target: RelocTarget, addend: i64) {
        self.relocs.push(Reloc { offset: at as u32, kind, target, addend });
    }

    fn sse_pool(&mut self, op: SseOp, reg: u8, bits: u128, size: u32) {
        let idx = intern_literal(self.pool, bits, size);
        let at = enc::encode_rm(self.code, op.prefix(), false, op.opcode(), reg, Mem::rip(), false);
        self.pool_fix.push((at as u32, idx));
    }

    fn finish_call(&mut self, start: u32, nounwind: bool) {
        if !nounwind {
            self.unwind_barriers.push(start);
        }
        self.last_call = (start, self.code_offset() - start);
    }

    // ------------------------------------------------------------ frame

    /// Memory operand for the frame location `off` bytes above the final rsp.
    fn rsp_mem(&self, off: i64) -> Mem {
        let f = self.frame;
        if f.needs_frame && f.realign == 0 {
            let d = off - (f.locals as i64 + 8 * f.saved.len() as i64);
            if (-128..=127).contains(&d) || off > 127 {
                return Mem::base(RBPH, d as i32);
            }
        }
        Mem::base(RSPH, off as i32 + self.rsp_bias)
    }
    fn spill(&self, s: u32) -> Mem {
        self.rsp_mem(self.frame.spill_off[s as usize] as i64)
    }
    fn amode(&self, m: AMode) -> Mem {
        match m {
            AMode::Base { base, disp } => Mem::base(hw_encoding(base.to_preg()), disp),
            AMode::Index { base, index, shift, disp } => {
                Mem { base: hw_encoding(base.to_preg()), index: hw_encoding(index.to_preg()), shift, disp }
            }
            AMode::Slot { slot, off } => self.rsp_mem(self.slot_off[slot as usize] as i64 + off as i64),
            AMode::SlotIndex { slot, off, index, shift } => {
                let base = self.rsp_mem(self.slot_off[slot as usize] as i64 + off as i64);
                Mem { index: hw_encoding(index.to_preg()), shift, ..base }
            }
            AMode::OutArg { off } => Mem::base(RSPH, off + self.rsp_bias),
            AMode::InArg { off } => {
                if self.frame.needs_frame {
                    Mem::base(RBPH, 16 + off)
                } else {
                    Mem::base(RSPH, 8 + off + self.rsp_bias)
                }
            }
        }
    }

    fn prologue(&mut self) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        if fr.win64 {
            self.win64_prologue();
            return;
        }
        self.push(RBPH);
        self.mov_rr(Sz::Q, RBPH, RSPH);
        for &p in &fr.saved {
            self.push(hw_encoding(p));
        }
        let mut n = fr.locals;
        // Stack-clash protection: rsp never moves more than a page below
        // the last address touched, so a large frame cannot jump over the
        // guard page into another mapping. The `push`es above and every
        // `call` touch the stack; the probes keep at most
        // `STACK_PROBE_MAX_UNPROBED` bytes untouched when the prologue ends.
        if n >= STACK_PROBE_PAGE {
            let pages = n / STACK_PROBE_PAGE;
            if pages <= 4 {
                for _ in 0..pages {
                    self.alu_group1_ri(5, Sz::Q, RSPH, STACK_PROBE_PAGE as i32);
                    self.probe_rsp();
                }
            } else {
                self.mov_ri(R11H, pages as u64);
                let top = self.code.len();
                self.alu_group1_ri(5, Sz::Q, RSPH, STACK_PROBE_PAGE as i32);
                self.probe_rsp();
                self.alu_group1_ri(5, Sz::L, R11H, 1);
                self.emit_short_jcc_back(Cc::Ne, top);
            }
            n -= pages * STACK_PROBE_PAGE;
        }
        if n > 0 {
            self.alu_group1_ri(5, Sz::Q, RSPH, n as i32);
        }
        // Realigning drops rsp by up to `realign - 16` more bytes.
        let slack = fr.realign.saturating_sub(16);
        if n > 0 && n + slack > STACK_PROBE_MAX_UNPROBED {
            self.probe_rsp();
            n = 0;
        }
        if fr.realign > 0 {
            if fr.realign > STACK_PROBE_PAGE {
                // mov r11, rsp ; and rsp, -align ; then touch every page
                // from the old rsp down to the new one:
                // top: sub r11, 4096 ; cmp r11, rsp ; cmovbe r11, rsp
                //      test [r11], r11 ; cmp r11, rsp ; jne top
                self.mov_rr(Sz::Q, R11H, RSPH);
                self.alu_group1_ri(4, Sz::Q, RSPH, -(fr.realign as i32));
                let top = self.code.len();
                self.alu_group1_ri(5, Sz::Q, R11H, STACK_PROBE_PAGE as i32);
                self.alu_group1_rr(7, Sz::Q, R11H, RSPH);
                self.cmov(Sz::Q, Cc::Be, R11H, RSPH);
                enc::encode_rm(self.code, 0, true, 0x85, R11H, Mem::base(R11H, 0), false);
                self.alu_group1_rr(7, Sz::Q, R11H, RSPH);
                self.emit_short_jcc_back(Cc::Ne, top);
            } else {
                self.alu_group1_ri(4, Sz::Q, RSPH, -(fr.realign as i32));
                if n + slack > STACK_PROBE_MAX_UNPROBED {
                    self.probe_rsp();
                }
            }
        }
    }

    /// `test [rsp], esp`: touches the page at rsp (a guard page faults).
    fn probe_rsp(&mut self) {
        enc::encode_rm(self.code, 0, false, 0x85, RSPH, Mem::base(RSPH, 0), false);
    }

    /// Encode unwind operations at the end of the instructions they describe.
    /// With a fixed rsp, unwind needs only the pushes and the stack allocation.
    fn win64_prologue(&mut self) {
        let fr = self.frame;
        let mut pushes = Vec::new();
        self.push(RBPH);
        pushes.push([self.code_offset() as u8, RBPH << 4]); // UWOP_PUSH_NONVOL
        self.mov_rr(Sz::Q, RBPH, RSPH);
        for &reg in &fr.saved {
            self.push(hw_encoding(reg));
            pushes.push([self.code_offset() as u8, hw_encoding(reg) << 4]);
        }
        let size = fr.locals;
        if size >= 4096 {
            self.mov_ri(hw_encoding(RAX), u64::from(size));
            self.unwind_barriers.push(self.code_offset());
            self.emit_u8(0xe8);
            let at = self.code.len();
            enc::emit_imm32(self.code, 0);
            let probe = if fr.msvc { whizzler_codegen::LibCall::WinChkstkMsvc } else { whizzler_codegen::LibCall::WinChkstk };
            self.reloc(at, RelocKind::X86CallPc32, RelocTarget::LibCall(probe), 0);
        }
        if size != 0 {
            self.alu_group1_ri(5, Sz::Q, RSPH, size as i32);
        }
        let allocation_end = self.code_offset() as u8;
        let mut saves = Vec::new();
        for &(reg, off) in &fr.saved_xmm {
            self.emit_sse_rm(sse::MOVUPS_ST, reg, self.rsp_mem(i64::from(off)));
            saves.push((self.code_offset() as u8, reg, off));
        }
        let end = self.code_offset() as u8;
        let rec = &mut self.seh_record;
        rec.clear();
        rec.extend_from_slice(&[1, end, 0, 0]); // version, prologue length, count, frame register
        for (pc, reg, offset) in saves.into_iter().rev() {
            if let Ok(scaled) = u16::try_from(offset / 16) {
                rec.extend_from_slice(&[pc, reg << 4 | 8]); // UWOP_SAVE_XMM128
                rec.extend_from_slice(&scaled.to_le_bytes());
            } else {
                rec.extend_from_slice(&[pc, reg << 4 | 9]); // UWOP_SAVE_XMM128_FAR
                rec.extend_from_slice(&offset.to_le_bytes());
            }
        }
        match size {
            0 => {}
            8..=128 => rec.extend_from_slice(&[allocation_end, (((size / 8 - 1) as u8) << 4) | 2]), // ALLOC_SMALL
            129..=524280 => {
                rec.extend_from_slice(&[allocation_end, 1]); // ALLOC_LARGE, scaled u16
                rec.extend_from_slice(&((size / 8) as u16).to_le_bytes());
            }
            _ => {
                rec.extend_from_slice(&[allocation_end, 0x11]); // ALLOC_LARGE, unscaled u32
                rec.extend_from_slice(&size.to_le_bytes());
            }
        }
        for op in pushes.into_iter().rev() {
            rec.extend_from_slice(&op);
        }
        rec[2] = ((rec.len() - 4) / 2) as u8;
        rec.resize(rec.len().next_multiple_of(4), 0);
    }

    fn epilogue(&mut self) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        if fr.win64 {
            for &(reg, off) in &fr.saved_xmm {
                self.emit_sse_rm(sse::MOVUPS, reg, self.rsp_mem(i64::from(off)));
            }
            // The x64 unwinder recognizes add rsp, imm; pop...; ret.
            if fr.locals > 0 { self.alu_group1_ri(0, Sz::Q, RSPH, fr.locals as i32); }
        } else if fr.locals > 0 || fr.realign > 0 {
            if fr.saved.is_empty() {
                self.mov_rr(Sz::Q, RSPH, RBPH);
            } else {
                self.lea(Sz::Q, RSPH, Mem::base(RBPH, -8 * fr.saved.len() as i32));
            }
        }
        for &p in fr.saved.iter().rev() {
            self.pop(hw_encoding(p));
        }
        self.pop(RBPH);
    }

    // ------------------------------------------------------------ edits

    fn emit_edit(&mut self, from: Loc, to: Loc, class: RegClass) -> R<()> {
        // The scratch location of a parallel move: r11, or xmm15 for floats
        // (a cycle of loop-carried floats then costs a `movaps` on the
        // back edge, not a trip through a general register and back).
        // 128-bit cycles go through a spill slot, never the scratch.
        let fscratch = class == RegClass::Float;
        let scratch = if fscratch { xmm(self.frame.xscratch) } else { R11 };
        let reg_of = |l: Loc| match l {
            Loc::Reg(p) => Some(p),
            Loc::Scratch => Some(scratch),
            _ => None,
        };
        if from == Loc::Scratch {
            if fscratch {
                self.xscratch_busy = false;
            } else {
                self.scratch_busy = false;
            }
        }
        if let Loc::Remat(v) = from {
            return self.emit_rematerialize(v, to, scratch);
        }
        match (reg_of(from), reg_of(to)) {
            (Some(a), Some(b)) => {
                match (is_xmm(a), is_xmm(b)) {
                    (false, false) => self.mov_rr(Sz::Q, hw_encoding(b), hw_encoding(a)),
                    (true, true) => self.movaps(hw_encoding(b), hw_encoding(a)),
                    // movq gpr <- xmm / xmm <- gpr (cycle through r11).
                    (true, false) => enc::encode_rr(self.code, 0x66, true, 0x0F7E, hw_encoding(a), hw_encoding(b), 0),
                    (false, true) => enc::encode_rr(self.code, 0x66, true, 0x0F6E, hw_encoding(b), hw_encoding(a), 0),
                }
            }
            (Some(a), None) => {
                let Loc::Stack(s) = to else { return internal_err("bad edit") };
                let m = self.spill(s);
                if !is_xmm(a) {
                    self.store64(hw_encoding(a), m);
                } else if class == RegClass::Vector {
                    self.emit_sse_rm(sse::MOVUPS_ST, hw_encoding(a), m);
                } else {
                    self.emit_sse_rm(sse::MOVSD_ST, hw_encoding(a), m);
                }
            }
            (None, Some(b)) => {
                let Loc::Stack(s) = from else { return internal_err("bad edit") };
                let m = self.spill(s);
                if !is_xmm(b) {
                    self.load64(hw_encoding(b), m);
                } else if class == RegClass::Vector {
                    self.emit_sse_rm(sse::MOVUPS, hw_encoding(b), m);
                } else {
                    self.emit_sse_rm(sse::MOVSD, hw_encoding(b), m);
                }
            }
            (None, None) => {
                let (Loc::Stack(s), Loc::Stack(d)) = (from, to) else { return internal_err("bad edit") };
                let (ms, md) = (self.spill(s), self.spill(d));
                if self.xscratch_busy {
                    // xmm15 is taken, so r11 is free (one scratch value at a time).
                    for half in 0..if class == RegClass::Vector { 2 } else { 1 } {
                        let (mut a, mut b) = (ms, md);
                        a.disp += 8 * half;
                        b.disp += 8 * half;
                        self.load64(R11H, a);
                        self.store64(R11H, b);
                    }
                } else if class == RegClass::Vector {
                    self.emit_sse_rm(sse::MOVUPS, self.frame.xscratch, ms);
                    self.emit_sse_rm(sse::MOVUPS_ST, self.frame.xscratch, md);
                } else {
                    // movq xmm15, [s]; movq [d], xmm15
                    enc::encode_rm(self.code, 0xF3, false, 0x0F7E, self.frame.xscratch, ms, false);
                    enc::encode_rm(self.code, 0x66, false, 0x0FD6, self.frame.xscratch, md, false);
                }
            }
        }
        if to == Loc::Scratch {
            if fscratch {
                self.xscratch_busy = true;
            } else {
                self.scratch_busy = true;
            }
        }
        Ok(())
    }

    /// Stores a 64-bit immediate without a temp register or flag changes.
    fn store_imm64(&mut self, m: Mem, v: u64) {
        if v as i64 == (v as i64 as i32) as i64 {
            self.store_imm(Sz::Q, m, v as i64 as i32);
        } else {
            self.store_imm(Sz::L, m, v as u32 as i32);
            let mut hi = m;
            hi.disp += 4;
            self.store_imm(Sz::L, hi, (v >> 32) as u32 as i32);
        }
    }

    /// Recomputes the rematerializable vreg `v` into `to` (flags untouched
    /// unless [`Self::gap_flags_live`] is false).
    fn emit_rematerialize(&mut self, v: u32, to: Loc, scratch: PReg) -> R<()> {
        let di = self.remat_def[v as usize];
        if di == NONE {
            return internal_err("rematerialization of a non-constant");
        }
        let to = if to == Loc::Scratch {
            if is_xmm(scratch) {
                self.xscratch_busy = true;
            } else {
                self.scratch_busy = true;
            }
            Loc::Reg(scratch)
        } else {
            to
        };
        match (self.insts[di as usize], to) {
            (MInst::MovImm { sz, value, .. }, Loc::Reg(p)) => {
                let value = if sz == Sz::L { value & 0xffff_ffff } else { value };
                if value == 0 && !self.gap_flags_live {
                    self.alu_group1_rr(6, Sz::L, hw_encoding(p), hw_encoding(p));
                } else {
                    self.mov_ri(hw_encoding(p), value);
                }
            }
            (MInst::MovImm { sz, value, .. }, Loc::Stack(s)) => {
                let value = if sz == Sz::L { value & 0xffff_ffff } else { value };
                let m = self.spill(s);
                self.store_imm64(m, value);
            }
            (MInst::FConst { sz, bits, .. }, Loc::Reg(p)) => {
                if is_xmm(p) {
                    self.emit_float_const(sz, hw_encoding(p), bits);
                } else {
                    self.mov_ri(hw_encoding(p), bits);
                }
            }
            (MInst::FConst { bits, .. }, Loc::Stack(s)) => {
                let m = self.spill(s);
                self.store_imm64(m, bits);
            }
            (MInst::VConst { bits, .. }, Loc::Reg(p)) => self.emit_vec_const(hw_encoding(p), bits),
            (MInst::VConst { bits, .. }, Loc::Stack(s)) if self.xscratch_busy => {
                let m = self.spill(s);
                let mut hi = m;
                hi.disp += 8;
                self.store_imm64(m, bits[0]);
                self.store_imm64(hi, bits[1]);
            }
            (MInst::VConst { bits, .. }, Loc::Stack(s)) => {
                self.emit_vec_const(self.frame.xscratch, bits);
                let m = self.spill(s);
                self.emit_sse_rm(sse::MOVUPS_ST, self.frame.xscratch, m);
            }
            (MInst::StackAddr { slot, off, .. }, Loc::Reg(p)) => {
                let m = self.amode(AMode::Slot { slot, off });
                self.lea(Sz::Q, hw_encoding(p), m);
            }
            (MInst::StackAddr { slot, off, .. }, Loc::Stack(s)) => {
                if self.scratch_busy {
                    self.push(R11H);
                    self.rsp_bias += 8;
                }
                let m = self.amode(AMode::Slot { slot, off });
                self.lea(Sz::Q, R11H, m);
                let d = self.spill(s);
                self.store64(R11H, d);
                if self.scratch_busy {
                    self.rsp_bias -= 8;
                    self.pop(R11H);
                }
            }
            _ => return internal_err("bad rematerialization"),
        }
        Ok(())
    }

    fn emit_float_const(&mut self, sz: FSz, rd: u8, bits: u64) {
        if bits == 0 {
            self.emit_sse_rr(sse::XORPS, rd, rd);
        } else {
            let op = if sz == FSz::S { sse::MOVSS } else { sse::MOVSD };
            self.sse_pool(op, rd, bits as u128, if sz == FSz::S { 4 } else { 8 });
        }
    }
    fn emit_vec_const(&mut self, rd: u8, bits: [u64; 2]) {
        if bits == [0, 0] {
            // One byte shorter than `pxor`, and a zeroing idiom like it.
            self.emit_sse_rr(sse::XORPS, rd, rd);
        } else if bits == [u64::MAX, u64::MAX] {
            self.emit_sse_rr(sse::PCMPEQD, rd, rd);
        } else {
            self.sse_pool(sse::MOVUPS, rd, bits[0] as u128 | (bits[1] as u128) << 64, 16);
        }
    }

    // ----------------------------------------------------- instructions

    /// `rd = rn; op(rd)` for a destructive integer op; `conflict`: another
    /// input of the op lives in `rd`'s register.
    fn two_addr(&mut self, sz: Sz, rd: u8, rn: u8, conflict: bool, op: impl FnOnce(&mut Self, u8)) {
        let msz = if sz == Sz::Q { Sz::Q } else { Sz::L };
        if rd == rn {
            op(self, rd);
        } else if !conflict {
            self.mov_rr(msz, rd, rn);
            op(self, rd);
        } else {
            self.mov_rr(msz, R11H, rn);
            op(self, R11H);
            self.mov_rr(Sz::Q, rd, R11H);
        }
    }
    /// Same for xmm registers (scratch xmm15).
    fn two_addr_xmm(&mut self, rd: u8, rn: u8, conflict: bool, op: impl FnOnce(&mut Self, u8)) {
        if rd == rn {
            op(self, rd);
        } else if !conflict {
            self.movaps(rd, rn);
            op(self, rd);
        } else {
            self.movaps(self.frame.xscratch, rn);
            op(self, self.frame.xscratch);
            self.movaps(rd, self.frame.xscratch);
        }
    }

    /// xmm15 = sign mask (`abs`: its complement) of every lane.
    fn sign_mask(&mut self, sz: FSz, abs: bool) {
        self.emit_sse_rr(sse::PCMPEQD, self.frame.xscratch, self.frame.xscratch);
        let (op, n) = if sz == FSz::D { (sse::PSHIFTQ, 63) } else { (sse::PSHIFTD, 31) };
        let (ext, amt) = if abs { (2, 1) } else { (6, n) };
        enc::encode_rr(self.code, op.prefix(), false, op.opcode(), ext, self.frame.xscratch, 0);
        self.emit_u8(amt);
    }

    /// The displacement field of a branch to `label` (or to the offset
    /// `target`), resolved once the code is laid out.
    fn branch_field(&mut self, label: u32, target: u32, ord: u32, kind: FixKind) {
        let at = self.code_offset();
        if kind == FixKind::Rel8 {
            self.emit_u8(0);
        } else {
            enc::emit_imm32(self.code, 0);
        }
        self.fixups.push(Fixup { at, label, target, jt_base: NONE, ord, kind });
    }
    /// The ordinal of the branch being emitted (NONE when it is a
    /// backward one), and whether it is a forward branch to emit short.
    fn next_branch_ordinal(&mut self, bound: u32) -> (u32, bool) {
        let ord = self.br_ord;
        self.br_ord += 1;
        if bound != NONE {
            return (NONE, false);
        }
        (ord, self.short_br.get(ord as usize).copied().unwrap_or(false))
    }
    /// `jmp` to a label, or to the offset `target` when `label` is NONE:
    /// short when the target is bound and near (relaxation makes the
    /// others short when they can be).
    fn jmp_to(&mut self, label: u32, target: u32, t: u32, ord: u32, short: bool) {
        let near = t != NONE && t as i64 - (self.code_offset() as i64 + 2) >= -128;
        if near || short {
            self.emit_u8(0xEB);
            self.branch_field(label, target, ord, FixKind::Rel8);
        } else {
            self.emit_u8(0xE9);
            self.branch_field(label, target, ord, FixKind::Jmp32);
        }
        self.dead_end = self.code_offset();
    }
    /// Jump to a block label.
    fn jmp_label(&mut self, label: u32, forward: &[u32]) {
        let t = self.bound[forward[label as usize] as usize];
        let (ord, short) = self.next_branch_ordinal(t);
        self.jmp_to(label, NONE, t, ord, short);
    }
    fn jcc_label(&mut self, cc: Cc, label: u32, forward: &[u32]) {
        match cc {
            Cc::FNe => {
                self.jcc_label(Cc::Ne, label, forward);
                self.jcc_label(Cc::P, label, forward);
                return;
            }
            Cc::FEq => {
                // `jne over; jnp label; over:`. The jump over spans a
                // branch that relaxation may shorten: its target is an
                // offset, resolved with the others.
                self.emit_u8(0x70 + Cc::Ne.encoding());
                let over = self.fixups.len();
                self.branch_field(NONE, NONE, NONE, FixKind::Rel8);
                self.jcc_label(Cc::Np, label, forward);
                self.fixups[over].target = self.code_offset();
                return;
            }
            _ => {}
        }
        let t = self.bound[forward[label as usize] as usize];
        let (ord, short) = self.next_branch_ordinal(t);
        let near = t != NONE && t as i64 - (self.code_offset() as i64 + 2) >= -128;
        if near || short {
            self.emit_u8(0x70 + cc.encoding());
            self.branch_field(label, NONE, ord, FixKind::Rel8);
        } else {
            self.emit_u8(0x0F);
            self.emit_u8(0x80 + cc.encoding());
            self.branch_field(label, NONE, ord, FixKind::Jcc32);
        }
    }

    fn emit_inst(&mut self, mi: &MInst, next: u32, forward: &[u32], jt: &[u32], flags_live: bool) -> R<()> {
        self.num_insts += 1;
        let h = |r: Reg| hw_encoding(r.to_preg());
        match *mi {
            MInst::Mov { rd, rm } => {
                if rd != rm {
                    self.mov_rr(Sz::Q, h(rd), h(rm));
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::MovImm { sz, rd, value } => {
                let value = if sz == Sz::L { value & 0xffff_ffff } else { value };
                if value == 0 && !flags_live {
                    self.alu_group1_rr(6, Sz::L, h(rd), h(rd));
                } else {
                    self.mov_ri(h(rd), value);
                }
            }
            MInst::Alu { op, sz, flags, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                if d == n {
                    self.alu_rr(op, sz, d, m);
                } else if d == m {
                    if op.commutes() {
                        self.alu_rr(op, sz, d, n);
                    } else if op == AluOp::Sub && !flags {
                        // rd = rn - rd
                        enc::encode_rr(self.code, 0, sz == Sz::Q, 0xF7, 3, d, 0);
                        self.alu_rr(AluOp::Add, sz, d, n);
                    } else {
                        self.mov_rr(sz, R11H, n);
                        self.alu_rr(op, sz, R11H, m);
                        self.mov_rr(Sz::Q, d, R11H);
                    }
                } else if op == AluOp::Add && !flags && !flags_live {
                    self.lea(sz, d, Mem { base: n, index: m, shift: 0, disp: 0 });
                } else {
                    self.mov_rr(sz, d, n);
                    self.alu_rr(op, sz, d, m);
                }
            }
            MInst::AluImm { op, sz, flags, rd, rn, imm } => {
                let (d, n) = (h(rd), h(rn));
                if op == AluOp::Imul {
                    self.imul_rri(sz, d, n, imm);
                } else if d != n && op == AluOp::Add && !flags && !flags_live {
                    self.lea(sz, d, Mem::base(n, imm));
                } else {
                    if d != n {
                        self.mov_rr(sz, d, n);
                    }
                    let step = match (op, imm) {
                        (AluOp::Add, 1) | (AluOp::Sub, -1) => Some(0),
                        (AluOp::Add, -1) | (AluOp::Sub, 1) => Some(1),
                        _ => None,
                    };
                    match step {
                        // `inc` / `dec` (one byte shorter): they leave the
                        // carry flag alone, and no one reads it.
                        Some(ext) if !flags && matches!(sz, Sz::L | Sz::Q) => {
                            enc::encode_rr(self.code, 0, sz == Sz::Q, 0xFF, ext, d, 0)
                        }
                        _ => self.alu_ri(op, sz, d, imm),
                    }
                }
            }
            MInst::AluMem { op, sz, rd, rn, mem } => {
                let m = self.amode(mem);
                let d = h(rd);
                self.two_addr(sz, d, h(rn), m.uses(d), |me, d| {
                    if op == AluOp::Imul {
                        enc::encode_rm(me.code, 0, sz == Sz::Q, 0x0FAF, d, m, false);
                    } else {
                        me.alu_group1_rm(op as u8, sz, d, m);
                    }
                });
            }
            MInst::AluMemImm { sz, op, mem, imm, locked } => {
                let m = self.amode(mem);
                if locked {
                    self.emit_u8(0xf0);
                }
                // No reader of this form needs CF, including fused atomic comparisons.
                if imm == 1 && matches!(op, AluOp::Add | AluOp::Sub) {
                    let opcode = if sz == Sz::B { 0xfe } else { 0xff };
                    enc::encode_rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q,
                        opcode, u8::from(op == AluOp::Sub), m, false);
                } else {
                    self.alu_group1_mi(op as u8, sz, m, imm);
                }
            }
            MInst::Cmp { sz, rn, rm } => self.alu_group1_rr(7, sz, h(rn), h(rm)),
            MInst::CmpImm { sz, rn, imm } => {
                if imm == 0 {
                    self.test_rr(sz, h(rn), h(rn));
                } else {
                    self.alu_group1_ri(7, sz, h(rn), imm);
                }
            }
            MInst::CmpMemImm { sz, mem, imm } => {
                let m = self.amode(mem);
                self.alu_group1_mi(7, sz, m, imm);
            }
            MInst::CmpMem { sz, rn, mem } => {
                let m = self.amode(mem);
                self.alu_group1_rm(7, sz, h(rn), m);
            }
            MInst::TestMem { sz, rn, mem } => {
                let m = self.amode(mem);
                let byte = sz == Sz::B;
                enc::encode_rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, if byte { 0x84 } else { 0x85 }, h(rn), m, byte);
            }
            MInst::ImulMemImm { sz, rd, mem, imm } => {
                let m = self.amode(mem);
                if (-128..=127).contains(&imm) {
                    enc::encode_rm(self.code, 0, sz == Sz::Q, 0x6b, h(rd), m, false);
                    enc::emit_imm8(self.code, imm);
                } else {
                    enc::encode_rm(self.code, 0, sz == Sz::Q, 0x69, h(rd), m, false);
                    enc::emit_imm32(self.code, imm);
                }
            }
            MInst::TestMemImm { sz, mem, imm } => {
                let m = self.amode(mem);
                let opcode = if sz == Sz::B { 0xf6 } else { 0xf7 };
                enc::encode_rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, 0, m, false);
                match sz {
                    Sz::B => enc::emit_imm8(self.code, imm),
                    Sz::W => enc::emit_imm16(self.code, imm),
                    _ => enc::emit_imm32(self.code, imm),
                }
            }
            MInst::Test { sz, rn, rm } => self.test_rr(sz, h(rn), h(rm)),
            MInst::BtImm { rn, bit } => {
                debug_assert!(bit < 64);
                enc::encode_rr(self.code, 0, bit >= 32, 0x0fba, 4, h(rn), 0);
                self.emit_u8(bit);
            }
            MInst::Bt { sz, rn, rm } => {
                debug_assert!(matches!(sz, Sz::L | Sz::Q));
                enc::encode_rr(self.code, 0, sz == Sz::Q, 0x0fa3, h(rm), h(rn), 0);
            }
            MInst::TestImm { sz, rn, imm } => {
                let r = h(rn);
                if r == hw_encoding(RAX) {
                    self.accumulator_opcode(sz, 0xa8);
                } else {
                    let byte = sz == Sz::B;
                    enc::encode_rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q,
                        if byte { 0xf6 } else { 0xf7 }, 0, r, if byte { 2 } else { 0 });
                }
                self.sized_imm(sz, imm);
            }
            MInst::Un { op, sz, rd, rn } => {
                self.two_addr(sz, h(rd), h(rn), false, |me, d| match op {
                    UnOp::Neg => enc::encode_rr(me.code, 0, sz == Sz::Q, 0xF7, 3, d, 0),
                    UnOp::Not => enc::encode_rr(me.code, 0, sz == Sz::Q, 0xF7, 2, d, 0),
                    UnOp::Bswap => enc::op_plus_reg(me.code, sz == Sz::Q, 0x0FC8, d),
                });
            }
            MInst::Shift { op, sz, rd, rn } => {
                let d = h(rd);
                // (`two_addr` goes through r11 when rd is rcx.)
                self.two_addr(sz, d, h(rn), d == 1, |me, d| me.shift_cl(op, sz, d));
            }
            MInst::DoubleShift { left, sz, rd, rn, rm, amt } => {
                let d = h(rd);
                let opcode = if left { 0x0fa4 } else { 0x0fac } + u32::from(amt.is_none());
                let conflict = d == h(rm) || (amt.is_none() && d == hw_encoding(RCX));
                self.two_addr(sz, d, h(rn), conflict, |me, dest| {
                    enc::encode_rr(me.code, 0, sz == Sz::Q, opcode, h(rm), dest, 0);
                    if let Some(count) = amt { me.emit_u8(count); }
                });
            }
            MInst::ShiftImm { op, sz, rd, rn, amt } => {
                let (d, n) = (h(rd), h(rn));
                if op == ShOp::Shl && d != n && (1..=3).contains(&amt) && matches!(sz, Sz::L | Sz::Q) {
                    if amt == 1 {
                        self.lea(sz, d, Mem { base: n, index: n, shift: 0, disp: 0 });
                    } else {
                        enc::rm_index_only(self.code, sz == Sz::Q, 0x8D, d, n, amt, 0);
                    }
                } else {
                    self.two_addr(sz, d, n, false, |me, d| me.shift_imm(op, sz, d, amt));
                }
            }
            MInst::Lea { sz, rd, mem } => {
                let m = self.amode(mem);
                self.lea(sz, h(rd), m);
            }
            MInst::Ext { signed, from, to, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                let w = to == Sz::Q;
                match (signed, from) {
                    (false, Sz::B) => enc::encode_rr(self.code, 0, false, 0x0FB6, d, n, 2),
                    (false, Sz::W) => enc::encode_rr(self.code, 0, false, 0x0FB7, d, n, 0),
                    (false, _) => enc::encode_rr(self.code, 0, false, 0x8B, d, n, 0),
                    (true, Sz::B) => enc::encode_rr(self.code, 0, w, 0x0FBE, d, n, 2),
                    (true, Sz::W) => enc::encode_rr(self.code, 0, w, 0x0FBF, d, n, 0),
                    (true, _) => enc::encode_rr(self.code, 0, true, 0x63, d, n, 0),
                }
            }
            MInst::Prefetch { hint, mem } => {
                let m = self.amode(mem);
                enc::encode_rm(self.code, 0, false, 0x0F18, hint, m, false);
            }
            MInst::Load { op, rd, mem } => {
                self.load_reg(op, h(rd), self.amode(mem));
            }
            MInst::LoadFs { rd, disp } => {
                // fs: REX.W 8B /r with a SIB of no base and no index: an
                // absolute disp32 in the fs segment.
                let d = h(rd);
                self.code.extend_from_slice(&[0x64, 0x48 | (d >> 3) << 2, 0x8B, (d & 7) << 3 | 4, 0x25]);
                self.code.extend_from_slice(&disp.to_le_bytes());
            }
            MInst::LoadSymbol { op, rd, target, offset } => {
                let at = self.load_reg(op, h(rd), Mem::rip());
                self.reloc(at, RelocKind::X86PcRel32, target, i64::from(offset));
            }
            MInst::Store { op, rs, mem } => {
                let m = self.amode(mem);
                let s = h(rs);
                match op {
                    StoreOp::B8 => self.store(Sz::B, s, m),
                    StoreOp::W16 => self.store(Sz::W, s, m),
                    StoreOp::L32 => self.store(Sz::L, s, m),
                    StoreOp::Q64 => self.store(Sz::Q, s, m),
                    StoreOp::F32 => self.emit_sse_rm(sse::MOVSS_ST, s, m),
                    StoreOp::F64 => self.emit_sse_rm(sse::MOVSD_ST, s, m),
                    StoreOp::V128 => self.emit_sse_rm(sse::MOVUPS_ST, s, m),
                }
            }
            MInst::StoreImm { sz, imm, mem } => {
                let m = self.amode(mem);
                self.store_imm(sz, m, imm);
            }
            MInst::Setcc { cc, rd } => {
                let d = h(rd);
                match cc {
                    Cc::FEq | Cc::FNe => {
                        let (c1, c2, opc) = if cc == Cc::FEq { (Cc::Np, Cc::E, 0x20) } else { (Cc::P, Cc::Ne, 0x08) };
                        self.setcc(c1, R11H);
                        self.setcc(c2, d);
                        enc::encode_rr(self.code, 0, false, opc, R11H, d, 3);
                    }
                    _ => self.setcc(cc, d),
                }
                if !std::mem::take(&mut self.setcc_zeroed) {
                    enc::encode_rr(self.code, 0, false, 0x0FB6, d, d, 2);
                }
            }
            MInst::Cmov { sz, cc, rd, rn, rm } => {
                let sz = if sz == Sz::Q { Sz::Q } else { Sz::L };
                let (d, mut x, mut y, mut cc) = (h(rd), h(rn), h(rm), cc);
                if x == y {
                    if d != x {
                        self.mov_rr(Sz::Q, d, x);
                    }
                    return Ok(());
                }
                if cc == Cc::FEq {
                    (x, y, cc) = (y, x, Cc::FNe);
                }
                if cc == Cc::FNe {
                    // d = (ne || p) ? x : y
                    let t = if d == y {
                        d
                    } else if d != x {
                        self.mov_rr(Sz::Q, d, y);
                        d
                    } else {
                        self.mov_rr(Sz::Q, R11H, y);
                        R11H
                    };
                    self.cmov(sz, Cc::Ne, t, x);
                    self.cmov(sz, Cc::P, t, x);
                    if t != d {
                        self.mov_rr(Sz::Q, d, t);
                    }
                } else if d == x {
                    self.cmov(sz, cc.invert(), d, y);
                } else {
                    if d != y {
                        self.mov_rr(Sz::Q, d, y);
                    }
                    self.cmov(sz, cc, d, x);
                }
            }
            MInst::FCmov { cc, rd, rn, rm } => {
                let (d, x, y) = (h(rd), h(rn), h(rm));
                if d == x {
                    let js = self.emit_short_jump_if(cc);
                    self.movaps(d, y);
                    self.bind_short_jumps(js);
                } else {
                    self.movaps(d, y);
                    let js = self.emit_short_jump_if(cc.invert());
                    self.movaps(d, x);
                    self.bind_short_jumps(js);
                }
            }
            MInst::Cqo { sz } => {
                if sz == Sz::Q {
                    self.emit_u8(0x48);
                }
                self.emit_u8(0x99);
            }
            MInst::Div { signed, sz, rm } => enc::encode_rr(self.code, 0, sz == Sz::Q, 0xF7, if signed { 7 } else { 6 }, h(rm), 0),
            MInst::Mul1 { signed, sz, rm } => enc::encode_rr(self.code, 0, sz == Sz::Q, 0xF7, if signed { 5 } else { 4 }, h(rm), 0),
            MInst::Bit { op, sz, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                let w = sz == Sz::Q;
                let bits = sz.bits();
                match op {
                    BitOp::Popcnt => enc::encode_rr(self.code, 0xF3, w, 0x0FB8, d, n, 0),
                    BitOp::CtzNonZero => enc::encode_rr(self.code, 0, w, 0x0FBC, d, n, 0),
                    BitOp::ClzNonZero => {
                        enc::encode_rr(self.code, 0, w, 0x0FBD, d, n, 0);
                        self.alu_group1_ri(6, Sz::L, d, bits as i32 - 1);
                    }
                    BitOp::Clz => {
                        enc::encode_rr(self.code, 0, w, 0x0FBD, d, n, 0);
                        self.mov_ri(R11H, 2 * bits as u64 - 1);
                        self.cmov(Sz::L, Cc::E, d, R11H);
                        self.alu_group1_ri(6, Sz::L, d, bits as i32 - 1);
                    }
                    BitOp::Ctz => {
                        enc::encode_rr(self.code, 0, w, 0x0FBC, d, n, 0);
                        self.mov_ri(R11H, bits as u64);
                        self.cmov(Sz::L, Cc::E, d, R11H);
                    }
                }
            }
            MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => {
                if rd != rn {
                    self.movaps(h(rd), h(rn));
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::FConst { sz, rd, bits } => self.emit_float_const(sz, h(rd), bits),
            MInst::VConst { rd, bits } => self.emit_vec_const(h(rd), bits),
            MInst::VAlu { op, comm, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                if d == m && d != n && comm {
                    self.emit_sse_rr(op, d, n);
                } else {
                    self.two_addr_xmm(d, n, d == m, |me, d| me.emit_sse_rr(op, d, m));
                }
            }
            MInst::VAluImm { op, rd, rn, rm, imm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.two_addr_xmm(d, n, d == m, |me, d| {
                    me.emit_sse_rr(op, d, m);
                    me.emit_u8(imm);
                });
            }
            MInst::VAluMem { op, rd, rn, mem } => {
                let m = self.amode(mem);
                self.two_addr_xmm(h(rd), h(rn), false, |me, d| me.emit_sse_rm(op, d, m));
            }
            MInst::VUn { op, rd, rn } => self.emit_sse_rr(op, h(rd), h(rn)),
            MInst::VUnImm { op, rd, rn, imm } => {
                self.emit_sse_rr(op, h(rd), h(rn));
                self.emit_u8(imm);
            }
            MInst::VShiftImm { op, ext, rd, rn, amt } => {
                self.two_addr_xmm(h(rd), h(rn), false, |me, d| {
                    enc::encode_rr(me.code, op.prefix(), false, op.opcode(), ext, d, 0);
                    me.emit_u8(amt);
                });
            }
            MInst::VInsr { size, rd, rn, rm, lane } => {
                let m = h(rm);
                self.two_addr_xmm(h(rd), h(rn), false, |me, d| {
                    let op = match size {
                        0 => sse::PINSRB,
                        1 => sse::PINSRW,
                        _ => sse::PINSRD,
                    };
                    enc::encode_rr(me.code, op.prefix(), size == 3, op.opcode(), d, m, 0);
                    me.emit_u8(lane);
                });
            }
            MInst::VExtr { size, rd, rn, lane } => {
                let (d, n) = (h(rd), h(rn));
                if lane == 0 && size >= 2 {
                    enc::encode_rr(self.code, 0x66, size == 3, 0x0F7E, n, d, 0);
                } else {
                    let op = match size {
                        0 => sse::PEXTRB,
                        1 => sse::PEXTRW,
                        _ => sse::PEXTRD,
                    };
                    enc::encode_rr(self.code, op.prefix(), size == 3, op.opcode(), n, d, 0);
                    self.emit_u8(lane);
                }
            }
            MInst::VMovmsk { op, rd, rn } => self.emit_sse_rr(op, h(rd), h(rn)),
            MInst::FNegAbs { abs, sz, rd, rn } => {
                self.sign_mask(sz, abs);
                let op = if abs { sse::ANDPS } else { sse::XORPS };
                let (d, n) = (h(rd), h(rn));
                self.movaps(d, n);
                self.emit_sse_rr(op, d, self.frame.xscratch);
            }
            MInst::FCopysign { sz, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.sign_mask(sz, false);
                self.movaps(d, self.frame.xscratch);
                self.emit_sse_rr(sse::ANDPS, d, m);
                self.emit_sse_rr(sse::ANDNPS, self.frame.xscratch, n);
                self.emit_sse_rr(sse::ORPS, d, self.frame.xscratch);
            }
            MInst::FMinMax { max, sz, rd, rn, rm } => {
                let (d, a, b) = (h(rd), h(rn), h(rm));
                let (cmp, op, sub) = match (sz, max) {
                    (FSz::S, false) => (sse::UCOMISS, sse::MINSS, sse::SUBSS),
                    (FSz::S, true) => (sse::UCOMISS, sse::MAXSS, sse::SUBSS),
                    (FSz::D, false) => (sse::UCOMISD, sse::MINSD, sse::SUBSD),
                    (FSz::D, true) => (sse::UCOMISD, sse::MAXSD, sse::SUBSD),
                };
                self.emit_sse_rr(cmp, a, b);
                let nan = self.emit_short_jcc(Cc::P);
                self.movaps(self.frame.xscratch, b);
                self.emit_sse_rr(op, self.frame.xscratch, a);
                self.movaps(d, a);
                self.emit_sse_rr(op, d, b);
                self.emit_sse_rr(if max { sse::ANDPS } else { sse::ORPS }, d, self.frame.xscratch);
                let done = self.emit_short_jmp();
                // A NaN operand: the other one; of two NaNs the first,
                // quieted, as the vector form and the reference do
                // (`a - 0` is `a`, quieted if it is a NaN).
                self.bind_short_jump(nan);
                self.emit_sse_rr(cmp, b, b);
                self.movaps(d, b);
                let done2 = self.emit_short_jcc(Cc::Np);
                self.emit_sse_rr(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
                self.movaps(d, a);
                self.emit_sse_rr(sub, d, self.frame.xscratch);
                self.bind_short_jump(done);
                self.bind_short_jump(done2);
            }
            MInst::FRoundAway { sz, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                self.sign_mask(sz, false);
                self.emit_sse_rr(sse::ANDPS, self.frame.xscratch, n);
                let (c, add, round) = match sz {
                    FSz::S => (0x3EFF_FFFFu64, sse::ADDSS, sse::ROUNDSS),
                    FSz::D => (0x3FDF_FFFF_FFFF_FFFFu64, sse::ADDSD, sse::ROUNDSD),
                };
                self.emit_float_const(sz, d, c);
                self.emit_sse_rr(sse::ORPS, d, self.frame.xscratch);
                self.emit_sse_rr(add, d, n);
                self.emit_sse_rr(round, d, d);
                self.emit_u8(0x0B);
            }
            MInst::FCmp { sz, rn, rm } => {
                self.emit_sse_rr(if sz == FSz::S { sse::UCOMISS } else { sse::UCOMISD }, h(rn), h(rm));
            }
            MInst::IntToF { isz, fsz, rd, rn } => {
                let d = h(rd);
                self.emit_sse_rr(sse::XORPS, d, d);
                self.emit_int_to_float(isz, fsz, d, h(rn));
            }
            MInst::U64ToF { fsz, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                self.emit_sse_rr(sse::XORPS, d, d);
                self.test_rr(Sz::Q, n, n);
                let big = self.emit_short_jcc(Cc::S);
                self.emit_int_to_float(Sz::Q, fsz, d, n);
                let done = self.emit_short_jmp();
                self.bind_short_jump(big);
                self.mov_rr(Sz::Q, R11H, n);
                self.shift_imm(ShOp::Shr, Sz::Q, R11H, 1);
                let even = self.emit_short_jcc(Cc::Ae);
                self.alu_group1_ri(1, Sz::Q, R11H, 1);
                self.bind_short_jump(even);
                self.emit_int_to_float(Sz::Q, fsz, d, R11H);
                self.emit_sse_rr(if fsz == FSz::S { sse::ADDSS } else { sse::ADDSD }, d, d);
                self.bind_short_jump(done);
            }
            MInst::FToInt { signed, isz, fsz, rd, rn } => self.emit_saturating_float_to_int(signed, isz, fsz, h(rd), h(rn)),
            MInst::CvtFToSi { truncate, isz, fsz, rd, rn } => self.emit_float_to_int(truncate, isz, fsz, h(rd), h(rn)),
            MInst::GprToXmm { sz, rd, rn } => enc::encode_rr(self.code, 0x66, sz == Sz::Q, 0x0F6E, h(rd), h(rn), 0),
            MInst::XmmToGpr { sz, rd, rn } => enc::encode_rr(self.code, 0x66, sz == Sz::Q, 0x0F7E, h(rn), h(rd), 0),

            MInst::LockCmpxchg { sz, mem, rnew } => {
                let m = self.amode(mem);
                self.lock_cmpxchg(sz, m, h(rnew));
            }
            MInst::LockXadd { sz, sub, rd, rs, mem } => {
                let m = self.amode(mem);
                self.mov_rr(Sz::Q, R11H, h(rs));
                if sub {
                    enc::encode_rr(self.code, 0, true, 0xF7, 3, R11H, 0);
                }
                self.emit_u8(0xF0);
                let (pfx, opc) = match sz {
                    Sz::B => (0, 0x0FC0),
                    Sz::W => (0x66, 0x0FC1),
                    _ => (0, 0x0FC1),
                };
                enc::encode_rm(self.code, pfx, sz == Sz::Q, opc, R11H, m, sz == Sz::B);
                self.mov_rr(Sz::Q, h(rd), R11H);
            }
            MInst::Xchg { sz, rd, rs, mem } => {
                let m = self.amode(mem);
                self.mov_rr(Sz::Q, R11H, h(rs));
                let (pfx, opc) = match sz {
                    Sz::B => (0, 0x86),
                    Sz::W => (0x66, 0x87),
                    _ => (0, 0x87),
                };
                enc::encode_rm(self.code, pfx, sz == Sz::Q, opc, R11H, m, sz == Sz::B);
                self.mov_rr(Sz::Q, h(rd), R11H);
            }
            MInst::AtomicRmwLoop { op, sz, mem, rs } => {
                let m = self.amode(mem);
                let s = h(rs);
                self.load_zext(sz, 0, m);
                let top = self.code.len();
                self.mov_rr(Sz::Q, R11H, 0);
                let osz = if sz == Sz::Q { Sz::Q } else { Sz::L };
                match op {
                    RmwOp::And => self.alu_group1_rr(4, osz, R11H, s),
                    RmwOp::Or => self.alu_group1_rr(1, osz, R11H, s),
                    RmwOp::Xor => self.alu_group1_rr(6, osz, R11H, s),
                    RmwOp::Nand => {
                        self.alu_group1_rr(4, osz, R11H, s);
                        enc::encode_rr(self.code, 0, osz == Sz::Q, 0xF7, 2, R11H, 0);
                    }
                    RmwOp::Smin | RmwOp::Smax | RmwOp::Umin | RmwOp::Umax => {
                        self.alu_group1_rr(7, sz, R11H, s);
                        let cc = match op {
                            RmwOp::Smin => Cc::G,
                            RmwOp::Smax => Cc::L,
                            RmwOp::Umin => Cc::A,
                            _ => Cc::B,
                        };
                        self.cmov(osz, cc, R11H, s);
                    }
                }
                self.lock_cmpxchg(sz, m, R11H);
                self.emit_short_jcc_back(Cc::Ne, top);
            }
            MInst::Mfence => self.code.extend_from_slice(&[0x0F, 0xAE, 0xF0]),

            MInst::SymbolAddr { rd, target, offset, got } => {
                let d = h(rd);
                if got {
                    let at = enc::encode_rm(self.code, 0, true, 0x8B, d, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86GotPcRel32, target, 0);
                    if offset != 0 {
                        self.lea(Sz::Q, d, Mem::base(d, offset));
                    }
                } else {
                    let at = enc::encode_rm(self.code, 0, true, 0x8D, d, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86PcRel32, target, offset as i64);
                }
            }
            MInst::TlsAddr { target, .. } => {
                self.unwind_barriers.push(self.code_offset());
                if self.frame.win64 {
                    // eax = module TLS slot, rcx = TEB.ThreadLocalStoragePointer.
                    let at = self.code.len() + 2;
                    self.code.extend_from_slice(&[0x8b, 0x05, 0, 0, 0, 0]);
                    self.reloc(at, RelocKind::X86PcRel32, RelocTarget::LibCall(whizzler_codegen::LibCall::WinTlsIndex), 0);
                    self.code.extend_from_slice(&[0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58, 0, 0, 0]);
                    self.code.extend_from_slice(&[0x48, 0x8b, 0x04, 0xc1]); // mov rax, [rcx+rax*8]
                    self.code.extend_from_slice(&[0x48, 0x8d, 0x80]); // lea rax, [rax+disp32]
                    let at = self.code.len();
                    enc::emit_imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86SecRel32, target, 0);
                } else if !self.darwin {
                    // ELF general dynamic, in the fixed 16-byte form linkers
                    // relax to initial-exec or local-exec in executables:
                    //   data16 lea rdi, [rip + sym@TLSGD]
                    //   data16 data16 rex.W call __tls_get_addr@PLT
                    self.code.extend_from_slice(&[0x66, 0x48, 0x8D, 0x3D]);
                    let at = self.code.len();
                    enc::emit_imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86TlsGd, target, 0);
                    self.code.extend_from_slice(&[0x66, 0x66, 0x48, 0xE8]);
                    let at = self.code.len();
                    enc::emit_imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86CallPc32, RelocTarget::LibCall(whizzler_codegen::LibCall::TlsGetAddr), 0);
                } else {
                    // mov rdi, [rip + sym@TLVP]; call [rdi]
                    let at = enc::encode_rm(self.code, 0, true, 0x8B, 7, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86TlvPcRel32, target, 0);
                    enc::encode_rm(self.code, 0, false, 0xFF, 2, Mem::base(7, 0), false);
                }
            }
            MInst::TlsExec { rd, target, initial } => {
                let d = h(rd);
                self.code.extend_from_slice(&[0x64, 0x48 | (d >> 3) << 2, 0x8B, (d & 7) << 3 | 4, 0x25, 0, 0, 0, 0]);
                if initial {
                    let at = enc::encode_rm(self.code, 0, true, 0x03, d, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86GotTpOff32, target, 0);
                } else {
                    // lea rd, [rd + disp32]: always a 32-bit displacement for the relocation.
                    self.code.extend_from_slice(&[0x48 | (d >> 3) << 2 | d >> 3, 0x8D, 0x80 | (d & 7) << 3 | (d & 7)]);
                    if d & 7 == 4 {
                        self.code.push(0x24);
                    }
                    let at = self.code.len();
                    enc::emit_imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86TpOff32, target, 0);
                }
            }
            MInst::StackAddr { rd, slot, off } => {
                let m = self.amode(AMode::Slot { slot, off });
                self.lea(Sz::Q, h(rd), m);
            }

            MInst::Call { target, info } => {
                if let Some(n) = self.infos[info as usize].vararg_xmm {
                    self.mov_ri(0, n as u64);
                }
                let start = self.code_offset();
                self.line_row(info);
                self.emit_u8(0xE8);
                let at = self.code.len();
                enc::emit_imm32(self.code, 0);
                self.reloc(at, RelocKind::X86CallPc32, target, 0);
                self.finish_call(start, self.infos[info as usize].nounwind);
            }
            // rbx is callee-saved and `cpuid` writes it: r8 keeps it.
            MInst::RawCall { kind: 0, .. } => {
                self.unwind_barriers.push(self.code_offset());
                let (leaf, subleaf) = if self.frame.win64 { (RCX, RDX) } else { (RDI, RSI) };
                self.mov_rr(Sz::L, hw_encoding(RAX), hw_encoding(leaf));
                self.mov_rr(Sz::L, hw_encoding(RCX), hw_encoding(subleaf));
                self.code.extend_from_slice(&[
                0x49, 0x89, 0xD8, // mov r8, rbx
                0x0F, 0xA2, // cpuid
                0x89, 0xC0, // mov eax, eax
                0x48, 0xC1, 0xE3, 0x20, // shl rbx, 32
                0x48, 0x09, 0xD8, // or rax, rbx
                0x89, 0xC9, // mov ecx, ecx
                0x48, 0xC1, 0xE2, 0x20, // shl rdx, 32
                0x48, 0x09, 0xCA, // or rdx, rcx
                0x4C, 0x89, 0xC3, // mov rbx, r8
                ]);
            }
            MInst::RawCall { .. } => {
                self.unwind_barriers.push(self.code_offset());
                if !self.frame.win64 { self.mov_rr(Sz::L, hw_encoding(RCX), hw_encoding(RDI)); }
                self.code.extend_from_slice(&[
                0x0F, 0x01, 0xD0, // xgetbv
                0x89, 0xC0, // mov eax, eax
                0x48, 0xC1, 0xE2, 0x20, // shl rdx, 32
                0x48, 0x09, 0xD0, // or rax, rdx
                ]);
            }
            MInst::Asm { idx, .. } => {
                self.unwind_barriers.push(self.code_offset());
                let (code, relocs) = &self.asm[idx as usize];
                let start = self.code.len();
                self.code.extend_from_slice(code);
                for r in relocs {
                    self.reloc(start + r.offset as usize, r.kind, r.target, r.addend);
                }
            }
            MInst::CallInd { rn, info } => {
                let mut r = h(rn);
                if let Some(n) = self.infos[info as usize].vararg_xmm {
                    if r == 0 {
                        self.mov_rr(Sz::Q, R11H, 0);
                        r = R11H;
                    }
                    self.mov_ri(0, n as u64);
                }
                let start = self.code_offset();
                self.line_row(info);
                enc::encode_rr(self.code, 0, false, 0xFF, 2, r, 0);
                self.finish_call(start, false);
            }
            MInst::Ret { .. } => {
                // One copy of a long epilogue: the returns after the first
                // jump to it.
                // A cold return can pay a taken branch as soon as even a
                // rel32 jump is no longer than the complete restore and RET.
                let min = if self.cold { 5 } else { SHARED_EPILOGUE_MIN };
                if self.epilogue_at != NONE && self.epilogue_len >= min {
                    self.jmp_to(NONE, self.epilogue_at, self.epilogue_at, NONE, false);
                } else {
                    let start = self.code_offset();
                    self.epilogue();
                    self.emit_u8(0xC3);
                    if self.epilogue_at == NONE {
                        self.epilogue_at = start;
                        self.epilogue_len = self.code_offset() - start;
                    }
                }
                self.dead_end = self.code_offset();
            }
            MInst::TailCall { target, .. } => {
                self.epilogue();
                self.emit_u8(0xE9);
                let at = self.code.len();
                enc::emit_imm32(self.code, 0);
                self.reloc(at, RelocKind::X86CallPc32, target, 0);
                self.dead_end = self.code_offset();
            }
            MInst::Jump { target } => {
                if forward[target as usize] != next {
                    self.jmp_label(target, forward);
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::Invoke { normal, pad, catch, noreturn } => {
                self.call_sites.push((self.last_call.0, self.last_call.1, pad, catch));
                let after_call = self.last_call.0 != NONE && self.last_call.0 + self.last_call.1 == self.code_offset();
                self.last_call = (NONE, 0);
                if noreturn && after_call {
                    // The normal edge is never taken.
                    self.dead_end = self.code_offset();
                    self.num_insts -= 1;
                } else if forward[normal as usize] != next {
                    self.jmp_label(normal, forward);
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::CondBr { cc, taken, not_taken } => {
                let (t, e) = (forward[taken as usize], forward[not_taken as usize]);
                if t == e {
                    if t != next {
                        self.jmp_label(taken, forward);
                    }
                } else if e == next {
                    self.jcc_label(cc, taken, forward);
                } else if t == next {
                    self.jcc_label(cc.invert(), not_taken, forward);
                } else {
                    self.jcc_label(cc, taken, forward);
                    self.jmp_label(not_taken, forward);
                }
            }
            MInst::JumpTable { idx, start, len } => {
                let r = h(idx);
                // lea r11, [rip + table]
                let at = enc::encode_rm(self.code, 0, true, 0x8D, R11H, Mem::rip(), false);
                // movsxd idx, dword [r11 + idx*4]; add idx, r11; jmp idx
                enc::encode_rm(self.code, 0, true, 0x63, r, Mem { base: R11H, index: r, shift: 2, disp: 0 }, false);
                self.alu_group1_rr(0, Sz::Q, r, R11H);
                enc::encode_rr(self.code, 0, false, 0xFF, 4, r, 0);
                let base = self.code_offset();
                let d = base as i32 - (at as i32 + 4);
                self.code[at..at + 4].copy_from_slice(&d.to_le_bytes());
                for k in start..start + len {
                    let at = self.code_offset();
                    enc::emit_imm32(self.code, 0);
                    self.fixups.push(Fixup { at, label: jt[k as usize], target: NONE, jt_base: base, ord: NONE, kind: FixKind::Rel32 });
                }
                self.dead_end = self.code_offset();
            }
            MInst::LoadTable { op, rd, idx, start, len } => {
                let (d, i) = (h(rd), h(idx));
                let base = if d == i { R11H } else { d };
                let at = enc::encode_rm(self.code, 0, true, 0x8D, base, Mem::rip(), false);
                let values = &self.table_values[start as usize..(start + len) as usize];
                let width = op.bytes();
                self.value_tables.push(at as u32, values, width as usize);
                self.load_reg(op, d, Mem { base, index: i, shift: width.trailing_zeros() as u8, disp: 0 });
            }
            MInst::Trap { after_noreturn, .. } => {
                // Nothing after a call that does not return (as LLVM does
                // for Rust): one instruction per panic site.
                if !(after_noreturn && self.last_call.0 != NONE && self.last_call.0 + self.last_call.1 == self.code_offset()) {
                    self.unwind_barriers.push(self.code_offset());
                    self.emit_u8(0x0F);
                    self.emit_u8(0x0B);
                } else {
                    self.num_insts -= 1;
                }
                self.dead_end = self.code_offset();
            }
            MInst::Avx2Binary { .. } | MInst::Avx2Mem { .. } | MInst::Avx2Mask { .. } => { self.emit_avx2_inst(*mi, None, false); }
            MInst::MemInline { kind, dst, src, len } => self.mem_inline(kind, h(dst), h(src), len as i32),
        }
        Ok(())
    }

    /// Two XMM halves also reside in the low register's YMM immediately
    /// after a binary operation. Reuse it through adjacent AVX2 instructions.
    fn emit_avx2_inst(&mut self, mi: MInst, packed: Option<(Reg, Reg)>, more: bool) -> Option<(Reg, Reg)> {
        let hwreg = |r: Reg| hw_encoding(r.to_preg());
        let scratch = self.frame.xscratch;
        let mut pack = |dst, lo: Reg, hi: Reg| {
            enc::vex256_rr(self.code, 0x338, 1, dst, hwreg(lo), hwreg(hi));
            self.emit_u8(1);
        };
        let result = match mi {
            MInst::Avx2Binary { opcode, lo, hi, args: [a, b, c, d] } => {
                let dest = hwreg(lo);
                let (left, right) = if packed == Some((a, b)) {
                    if packed == Some((c, d)) { (hwreg(a), hwreg(c)) }
                    else { pack(scratch, c, d); (hwreg(a), scratch) }
                } else if packed == Some((c, d)) {
                    pack(scratch, a, b);
                    (scratch, hwreg(c))
                } else {
                    pack(scratch, a, b);
                    pack(dest, c, d);
                    (scratch, dest)
                };
                enc::vex256_rr(self.code, opcode, 1, dest, left, right);
                if let Some(h) = hi {
                    enc::vex256_rr(self.code, 0x339, 1, dest, 0, hwreg(h));
                    self.emit_u8(1);
                }
                hi.filter(|&h| h != lo).map(|h| (lo, h))
            }
            MInst::Avx2Mem { opcode, lo, hi, left: [a, b], mem } => {
                let dest = hwreg(lo);
                let left = if packed == Some((a, b)) { hwreg(a) } else { pack(dest, a, b); dest };
                let mem = self.amode(mem);
                enc::vex256_rm(self.code, opcode, dest, left, mem);
                if let Some(h) = hi {
                    enc::vex256_rr(self.code, 0x339, 1, dest, 0, hwreg(h));
                    self.emit_u8(1);
                }
                hi.filter(|&h| h != lo).map(|h| (lo, h))
            }
            MInst::Avx2Mask { rd, lo, hi } => {
                let src = if packed == Some((lo, hi)) { hwreg(lo) } else { pack(scratch, lo, hi); scratch };
                enc::vex256_rr(self.code, 0x1d7, 1, hwreg(rd), 0, src);
                None
            }
            _ => unreachable!(),
        };
        if !more {
            self.code.extend_from_slice(&[0xc5, 0xf8, 0x77]); // vzeroupper
            return None;
        }
        result
    }

    fn test_rr(&mut self, sz: Sz, a: u8, b: u8) {
        let (pfx, opc, byte) = match sz {
            Sz::B => (0, 0x84, 3),
            Sz::W => (0x66, 0x85, 0),
            _ => (0, 0x85, 0),
        };
        enc::encode_rr(self.code, pfx, sz == Sz::Q, opc, b, a, byte);
    }
    fn shift_cl(&mut self, op: ShOp, sz: Sz, d: u8) {
        match sz {
            Sz::B => enc::encode_rr(self.code, 0, false, 0xD2, op as u8, d, 2),
            Sz::W => enc::encode_rr(self.code, 0x66, false, 0xD3, op as u8, d, 0),
            _ => enc::encode_rr(self.code, 0, sz == Sz::Q, 0xD3, op as u8, d, 0),
        }
    }
    fn shift_imm(&mut self, op: ShOp, sz: Sz, d: u8, amt: u8) {
        let opcode = if amt == 1 { 0xd0 } else { 0xc0 } + u32::from(sz != Sz::B);
        enc::encode_rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, op as u8, d, if sz == Sz::B { 2 } else { 0 });
        if amt != 1 {
            self.emit_u8(amt);
        }
    }
    fn emit_int_to_float(&mut self, isz: Sz, fsz: FSz, d: u8, n: u8) {
        enc::encode_rr(self.code, if fsz == FSz::S { 0xF3 } else { 0xF2 }, isz == Sz::Q, 0x0F2A, d, n, 0);
    }
    /// cvt{,t}ss2si / cvt{,t}sd2si
    fn emit_float_to_int(&mut self, truncate: bool, isz: Sz, fsz: FSz, d: u8, n: u8) {
        let opc = if truncate { 0x0F2C } else { 0x0F2D };
        enc::encode_rr(self.code, if fsz == FSz::S { 0xF3 } else { 0xF2 }, isz == Sz::Q, opc, d, n, 0);
    }
    /// cvttss2si / cvttsd2si
    fn emit_float_to_int_trunc(&mut self, isz: Sz, fsz: FSz, d: u8, n: u8) {
        self.emit_float_to_int(true, isz, fsz, d, n);
    }
    fn lock_cmpxchg(&mut self, sz: Sz, m: Mem, r: u8) {
        self.emit_u8(0xF0);
        let (pfx, opc) = match sz {
            Sz::B => (0, 0x0FB0),
            Sz::W => (0x66, 0x0FB1),
            _ => (0, 0x0FB1),
        };
        enc::encode_rm(self.code, pfx, sz == Sz::Q, opc, r, m, sz == Sz::B);
    }

    /// Saturating float -> int conversion with NaN -> 0 (Rust `as`).
    fn emit_saturating_float_to_int(&mut self, signed: bool, isz: Sz, fsz: FSz, d: u8, n: u8) {
        let ucomis = if fsz == FSz::S { sse::UCOMISS } else { sse::UCOMISD };
        if signed {
            self.emit_float_to_int_trunc(isz, fsz, d, n);
            // The "integer indefinite" result (INT_MIN) marks NaN/overflow.
            self.alu_group1_ri(7, isz, d, 1);
            let done = self.emit_short_jcc(Cc::No);
            self.emit_sse_rr(ucomis, n, n);
            let nan = self.emit_short_jcc(Cc::P);
            self.emit_sse_rr(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.emit_sse_rr(ucomis, n, self.frame.xscratch);
            let done2 = self.emit_short_jcc(Cc::Be);
            self.mov_ri(d, if isz == Sz::Q { i64::MAX as u64 } else { i32::MAX as u64 });
            let done3 = self.emit_short_jmp();
            self.bind_short_jump(nan);
            self.mov_ri(d, 0);
            self.bind_short_jump(done);
            self.bind_short_jump(done2);
            self.bind_short_jump(done3);
        } else if isz == Sz::L {
            self.emit_float_to_int_trunc(Sz::Q, fsz, d, n);
            self.mov_rr(Sz::L, R11H, d);
            self.alu_group1_rr(7, Sz::Q, R11H, d);
            let done = self.emit_short_jcc(Cc::E);
            self.emit_sse_rr(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.emit_sse_rr(ucomis, n, self.frame.xscratch);
            self.mov_ri(d, 0);
            let done2 = self.emit_short_jcc(Cc::Be);
            self.mov_ri(d, u32::MAX as u64);
            self.bind_short_jump(done);
            self.bind_short_jump(done2);
        } else {
            self.emit_float_to_int_trunc(Sz::Q, fsz, d, n);
            self.test_rr(Sz::Q, d, d);
            let done = self.emit_short_jcc(Cc::Ns);
            self.emit_sse_rr(ucomis, n, n);
            let zero = self.emit_short_jcc(Cc::P);
            // xmm15 = n - 2^63
            if fsz == FSz::S {
                self.mov_ri(R11H, 0xDF00_0000);
                enc::encode_rr(self.code, 0x66, false, 0x0F6E, self.frame.xscratch, R11H, 0);
                self.emit_sse_rr(sse::ADDSS, self.frame.xscratch, n);
                enc::encode_rr(self.code, 0x66, false, 0x0F7E, self.frame.xscratch, R11H, 0);
                self.test_rr(Sz::L, R11H, R11H);
            } else {
                self.mov_ri(R11H, 0xC3E0_0000_0000_0000);
                enc::encode_rr(self.code, 0x66, true, 0x0F6E, self.frame.xscratch, R11H, 0);
                self.emit_sse_rr(sse::ADDSD, self.frame.xscratch, n);
                enc::encode_rr(self.code, 0x66, true, 0x0F7E, self.frame.xscratch, R11H, 0);
                self.test_rr(Sz::Q, R11H, R11H);
            }
            let zero2 = self.emit_short_jcc(Cc::S);
            self.emit_float_to_int_trunc(Sz::Q, fsz, d, self.frame.xscratch);
            self.test_rr(Sz::Q, d, d);
            let max = self.emit_short_jcc(Cc::S);
            // btc d, 63
            enc::encode_rr(self.code, 0, true, 0x0FBA, 7, d, 0);
            self.emit_u8(63);
            let done2 = self.emit_short_jmp();
            self.bind_short_jump(max);
            self.mov_ri(d, u64::MAX);
            let done3 = self.emit_short_jmp();
            self.bind_short_jump(zero);
            self.bind_short_jump(zero2);
            self.mov_ri(d, 0);
            self.bind_short_jump(done);
            self.bind_short_jump(done2);
            self.bind_short_jump(done3);
        }
    }

    fn mem_inline(&mut self, kind: MemKind, dst: u8, src: u8, len: i32) {
        let d = |off: i32| Mem::base(dst, off);
        let s = |off: i32| Mem::base(src, off);
        match kind {
            MemKind::Copy => {
                let mut off = 0;
                while len - off >= 16 {
                    self.emit_sse_rm(sse::MOVUPS, self.frame.xscratch, s(off));
                    self.emit_sse_rm(sse::MOVUPS_ST, self.frame.xscratch, d(off));
                    off += 16;
                }
                let rem = len - off;
                if rem == 0 {
                    return;
                }
                if len >= 16 {
                    self.emit_sse_rm(sse::MOVUPS, self.frame.xscratch, s(len - 16));
                    self.emit_sse_rm(sse::MOVUPS_ST, self.frame.xscratch, d(len - 16));
                    return;
                }
                let sz = if rem >= 8 {
                    Sz::Q
                } else if rem >= 4 {
                    Sz::L
                } else if rem >= 2 {
                    Sz::W
                } else {
                    Sz::B
                };
                let n = sz.bytes() as i32;
                self.load_zext(sz, R11H, s(off));
                self.store(sz, R11H, d(off));
                if rem > n {
                    self.load_zext(sz, R11H, s(len - n));
                    self.store(sz, R11H, d(len - n));
                }
            }
            MemKind::Move => {
                // Everything is read before anything is written.
                if len == 16 {
                    self.emit_sse_rm(sse::MOVUPS, self.frame.xscratch, s(0));
                    self.emit_sse_rm(sse::MOVUPS_ST, self.frame.xscratch, d(0));
                } else if len >= 8 {
                    self.load_zext(Sz::Q, R11H, s(0));
                    enc::encode_rm(self.code, 0xF3, false, 0x0F7E, self.frame.xscratch, s(len - 8), false);
                    self.store(Sz::Q, R11H, d(0));
                    enc::encode_rm(self.code, 0x66, false, 0x0FD6, self.frame.xscratch, d(len - 8), false);
                } else if len >= 4 {
                    self.load_zext(Sz::L, R11H, s(0));
                    enc::encode_rm(self.code, 0x66, false, 0x0F6E, self.frame.xscratch, s(len - 4), false);
                    self.store(Sz::L, R11H, d(0));
                    enc::encode_rm(self.code, 0x66, false, 0x0F7E, self.frame.xscratch, d(len - 4), false);
                } else {
                    let sz = if len == 2 { Sz::W } else { Sz::B };
                    self.load_zext(sz, R11H, s(0));
                    self.store(sz, R11H, d(0));
                }
            }
            MemKind::Set => {
                if len >= 16 {
                    enc::encode_rr(self.code, 0x66, true, 0x0F6E, self.frame.xscratch, src, 0);
                    self.emit_sse_rr(sse::PUNPCKLQDQ, self.frame.xscratch, self.frame.xscratch);
                    let mut off = 0;
                    while len - off >= 16 {
                        self.emit_sse_rm(sse::MOVUPS_ST, self.frame.xscratch, d(off));
                        off += 16;
                    }
                    if off < len {
                        self.emit_sse_rm(sse::MOVUPS_ST, self.frame.xscratch, d(len - 16));
                    }
                    return;
                }
                let sz = if len >= 8 {
                    Sz::Q
                } else if len >= 4 {
                    Sz::L
                } else if len >= 2 {
                    Sz::W
                } else {
                    Sz::B
                };
                let n = sz.bytes() as i32;
                self.store(sz, src, d(0));
                if len > n {
                    self.store(sz, src, d(len - n));
                }
            }
        }
    }
}

