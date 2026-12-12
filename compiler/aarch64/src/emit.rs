//! Register allocation driver, frame layout and machine-code emission.
//!
//! Frame layout (Apple arm64, frame-pointer based; addresses grow upward):
//!
//! ```text
//!   incoming stack args        <- fp + 16 + off
//!   saved lr                   <- fp + 8
//!   saved fp                   <- fp
//!   callee-saved pairs         <- fp - 16, fp - 32, ... (x19/x20 first, then
//!                                 x21/x22, ..., d8/d9, ...; the order compact
//!                                 unwind's FRAME mode expects)
//!   IR stack slots
//!   spill slots                (8-byte units from a 16-byte aligned base;
//!                                 v128 values take 16-byte aligned pairs)
//!   outgoing stack args        <- sp
//! ```
//!
//! Leaf functions that need no stack and no callee-saved registers get no
//! frame at all.

use whizzler_codegen::{Literal, append_literals, intern_literal};
use whizzler_codegen::regalloc::{
    INST_IS_MOVE as INST_IS_MOVE_FLAG, INST_REUSE_HINT as INST_REUSE_HINT_FLAG, INST_UNWINDS as INST_UNWINDS_FLAG, NO_CLOBBER as NO_CLOBBER_ID,
};
use whizzler_codegen::{
    CodegenError, CompiledFunction, Edit, Loc, Operand, OperandKind, PReg, RaFunc, RaOutput, Reg, RegAllocator, RegClass, RegEnv, Reloc,
    RelocKind, RelocTarget, UnwindInfo,
};
use whizzler_ir::Function;

use crate::encode::*;
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

mod edge_csel;
mod edge_hoist;
mod sched;
mod value_tables;

const NONE: u32 = u32::MAX;
const NO_COPY: u8 = u8::MAX;

/// `WHIZZLER_DUMP_MIR=1` prints the machine code before register allocation.
fn dump_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("WHIZZLER_DUMP_MIR").is_some())
}

#[derive(Copy, Clone, Debug)]
enum FixKind {
    B26,
    B19,
    B14,
    /// Jump-table entry: `target - base` as a 32-bit word.
    Jt32 { base: u32 },
    /// Jump-table entry of one byte: `(target - base) / 4`, unsigned.
    /// `table` names the table (its `start`), to widen it if this fails.
    Jt8 { base: u32, table: u32 },
    /// Jump-table entry of two bytes: `(target - base) / 4`, signed.
    Jt16 { base: u32, table: u32 },
    /// `b` to the code offset in `label` (see `merge_jump_tails`).
    B26At,
    /// Conditional branches to the code offset in `label`.
    B19At,
    B14At,
    /// The instruction is gone.
    Gone,
}

#[derive(Copy, Clone, Debug)]
struct Fixup {
    at: u32,
    label: u32,
    kind: FixKind,
    /// The machine instruction being emitted ([`Emitter::at`]) when the
    /// branch was, or NONE: a bit test out of reach is emitted long on the
    /// next try (see `far_tests` in [`finish`]).
    src: u32,
}

impl FixKind {
    fn table_entry(self) -> Option<(u32, u32)> {
        match self {
            Self::Jt8 { base, .. } => Some((base, 1)),
            Self::Jt16 { base, .. } => Some((base, 2)),
            Self::Jt32 { base } => Some((base, 4)),
            _ => None,
        }
    }
}

impl Fixup {
    fn target(self, ec: &EmitCtx) -> Option<u32> {
        match self.kind {
            FixKind::Gone => None,
            FixKind::B26At | FixKind::B19At | FixKind::B14At => Some(self.label),
            _ => Some(ec.label_off[ec.forward[self.label as usize] as usize]),
        }
    }
}

fn word_at(code: &[u8], offset: u32) -> Option<u32> {
    Some(u32::from_le_bytes(*code.get(offset as usize..)?.first_chunk()?))
}

/// The indexed load in the four instructions immediately before a jump
/// table. Return its selector register and X/UXTW addressing option.
fn jump_table_index(code: &[u8], base: u32, width: u32) -> Option<(u32, u32)> {
    let adr = base.checked_sub(16)?;
    let load = word_at(code, adr + 4)?;
    let index = load >> 16 & 31;
    let extend = load >> 13 & 7;
    let (op, add) = match width {
        1 => (LoadOp::U8, enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2)),
        2 => (LoadOp::S16X, enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2)),
        _ => (LoadOp::S32, enc_alu_rrr(AluOp::Add, Size::X, 16, 16, 17)),
    };
    (matches!(extend, 2 | 3)
        && word_at(code, adr) == Some(enc_adr(16, 16))
        && load == enc_ldst_reg(ldst_base_load(op), 17, 16, index, extend, width > 1)
        && word_at(code, adr + 8) == Some(add)
        && word_at(code, adr + 12) == Some(enc_br(16)))
        .then_some((index, extend))
}

/// Per-thread emission scratch.
#[derive(Default)]
pub struct EmitCtx {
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
    /// Scratch of the pre-allocation scheduler.
    sched: sched::Scratch,
    /// Selects before conditional branches (see `edge_csel`), by gap.
    selects: Vec<edge_csel::Select>,
    /// vreg -> index of its constant-materializing definition (or NONE).
    remat_def: Vec<u32>,
    /// vreg -> it is an integer constant read only as a block argument of
    /// the block that defines it (see `const_arg_forward`).
    arg_only: Vec<bool>,
    scratch_u32: Vec<u32>,
    scratch_bool: Vec<bool>,
    live_blocks: Vec<usize>,
    /// Literal pool appended after the code.
    pool: Vec<Literal>,
    /// (offset of the literal load, pool index)
    pool_fix: Vec<(u32, u32)>,
    value_pool: value_tables::Pool,
    /// (offset of the call, landing pad label, catch) per unwind edge.
    call_sites: Vec<(u32, u32, bool)>,
    /// (offset of the call, packed source location): line-table rows.
    lines: Vec<(u32, u64)>,
    /// Windows ARM64 epilogue offsets. The extent includes the final branch.
    win_epilogues: Vec<u32>,
    win_epilogue_words: usize,
    /// (code offset, block flags: BLK_COLD / BLK_LOOP) of each emitted block,
    /// by offset (see `LowerCtx::cold_ids`).
    block_cold: Vec<(u32, u8)>,
    /// Reusable per-block incoming `IntConstants` table for DAG propagation.
    in_const: Vec<IntConstants>,
    /// Code offsets right after a call that does not return, in order.
    dead_ends: Vec<u32>,
    /// Some `MInst::Raw` emitted a branch to a register ([`is_branch_reg`]:
    /// `blr`, `blraa`, `br`...): unlike the calls whizzler emits (ABI calls, TLS
    /// calls), it may enter local code ([`calls_local_code`]).
    raw_branch_reg: bool,
    /// `merge_jump_tails`: per code word, 1 = removed, 2 = kept as the
    /// copy others jump into, 3 = not comparable (fixup, relocation).
    word_state: Vec<u8>,
    /// `merge_jump_tails`: (start, end of the removed words, end of the
    /// tail, end of its copy), by position.
    merges: Vec<(u32, u32, u32, u32)>,
    /// Reusable per-function buffers for `emit_body`.
    emit_bound: Vec<u32>,
    emit_npreds: Vec<u32>,
    emit_index_of: Vec<u32>,
    emit_pads: Vec<bool>,
    emit_tg: Vec<u32>,
    emit_prev_targets: Vec<u32>,
}

struct Frame {
    /// Pairs are stored lower register first (see `LowerCtx::ms_frame`).
    ms: bool,
    varargs_home: u32,
    needs_frame: bool,
    /// Callee-saved pairs in canonical order (first at fp-16).
    pairs: Vec<(PReg, PReg)>,
    cs_size: u32,
    /// Bytes below the callee-saved area.
    locals: u32,
    realign: u32,
    spill_base: u32,
}

/// Block flags stored in [`EmitCtx::block_cold`].
const BLK_COLD: u8 = 1;
const BLK_LOOP: u8 = 2;

/// Callee-saved register pairs saved and restored together in the frame
/// prologue/epilogue (`stp`/`ldp`), so using one makes its mate free.
const CALLEE_PAIRS: &[(PReg, PReg)] = &[
    (gpr(19), gpr(20)),
    (gpr(21), gpr(22)),
    (gpr(23), gpr(24)),
    (gpr(25), gpr(26)),
    (gpr(27), gpr(28)),
    (fpr(8), fpr(9)),
    (fpr(10), fpr(11)),
    (fpr(12), fpr(13)),
    (fpr(14), fpr(15)),
];

/// Full X-register values. Scratch, frame, link and stack registers may
/// change during instruction expansion and never enter this table.
#[derive(Copy, Clone, Default)]
struct IntConstants {
    known: u32,
    values: [u64; 29],
}

impl IntConstants {
    fn get(&self, r: PReg) -> Option<u64> {
        if r == XZR { return Some(0); }
        (r.0 < 29 && self.known & (1 << r.0) != 0).then(|| self.values[r.index()])
    }

    fn set(&mut self, r: PReg, value: Option<u64>) {
        if r.0 >= 29 || r == X16 || r == X17 { return; }
        if let Some(value) = value {
            self.values[r.index()] = value;
            self.known |= 1 << r.0;
        } else {
            self.known &= !(1 << r.0);
        }
    }

    fn intersect(&mut self, other: &Self) {
        let mut common = self.known & other.known;
        let mut keep = 0u32;
        while common != 0 {
            let i = common.trailing_zeros() as usize;
            if self.values[i] == other.values[i] {
                keep |= 1 << i;
            }
            common &= common - 1;
        }
        self.known = keep;
    }

    fn register_holding(&self, value: u64) -> Option<PReg> {
        let mut known = self.known;
        while known != 0 {
            let i = known.trailing_zeros() as usize;
            if self.values[i] == value { return Some(PReg(i as u8)); }
            known &= known - 1;
        }
        None
    }
}

struct Emitter<'a> {
    insts: &'a [MInst],
    infos: &'a [CallInfo],
    call_locs: &'a [u64],
    /// Source location of each instruction (empty without debug info),
    /// and the location of the line-table row in effect.
    inst_locs: &'a [u64],
    cur_row: u64,
    lines: &'a mut Vec<(u32, u64)>,
    win_epilogues: &'a mut Vec<u32>,
    remat_def: &'a [u32],
    arg_only: &'a [bool],
    /// Within a single-predecessor path, `copies[r]` is the register whose value
    /// `r` currently duplicates (NO_COPY if unknown). `copies_active` /
    /// `copy_sources` are bitmasks of destinations and sources in `copies`.
    copies: [u8; 64],
    copies_active: u64,
    copy_sources: u64,
    constants: IntConstants,
    pub removed_moves: u32,
    code: &'a mut Vec<u8>,
    fixups: &'a mut Vec<Fixup>,
    relocs: &'a mut Vec<Reloc>,
    frame: &'a Frame,
    slot_off: &'a [u32],
    /// Selects emitted before conditional branches, by gap.
    selects: &'a [edge_csel::Select],
    /// Every conditional branch hops over a `b` to its target.
    long_branches: bool,
    /// The bit tests that do, by [`Emitter::at`] (sorted): those out of
    /// reach on an earlier try (32 KB, where the others reach 1 MB).
    far_tests: &'a [u32],
    /// Jump tables (by `start`) whose entries are wider than a byte: 1 =
    /// two bytes, 2 = four.
    jt_wide: &'a [(u32, u8)],
    num_insts: u32,
    pool: &'a mut Vec<Literal>,
    pool_fix: &'a mut Vec<(u32, u32)>,
    /// Build 128-bit constants from GPRs instead of the literal pool (the
    /// pool would be out of `ldr` literal range).
    no_pool: bool,
    /// Offset of labels already placed (backward branch targets), or NONE.
    bound: Vec<u32>,
    /// `WHIZZLER_NO_BUMPED_ACCESS=1`: keep `add rn, rn, #k; ldur rt, [rn, #-k]`.
    no_bumped: bool,
    /// `WHIZZLER_NO_CONST_FORWARD=1`: keep `mov x9, #c; mov x21, x9; b`.
    no_const_forward: bool,
    /// The last compare emitted in this block, while its flags hold.
    last_cmp: Option<MInst>,
    /// Offset of the call instruction emitted last.
    last_call: u32,
    /// Offset of the first epilogue emitted, or NONE.
    epilogue_at: u32,
    /// Offset of the first epilogue emitted in a hot block, or NONE.
    hot_epilogue_at: u32,
    /// The block being emitted is cold.
    cold: bool,
    /// Returns in hot blocks that restore the frame themselves (see
    /// [`Emitter::shared_epilogue`]).
    hot_returns: u32,
    /// Offset of the first block that only traps, or NONE.
    trap_at: u32,
    /// Code offset that only a branch reaches (after a call that does not
    /// return), or NONE.
    dead_end: u32,
    call_sites: &'a mut Vec<(u32, u32, bool)>,
    block_cold: &'a mut Vec<(u32, u8)>,
    dead_ends: &'a mut Vec<u32>,
    raw_branch_reg: &'a mut bool,
    /// `Some((base, b))`: x16 holds `base + b` (see [`Emitter::far_pair_offset`]).
    far_base: Option<(u32, i64)>,
    /// x17 holds this register plus this signed displacement: a multiple
    /// of 4096 (see [`Emitter::address_page`]), or any value for a vector
    /// access to a far slot (see [`Emitter::materialize_far_vec_base`]).
    page_base: Option<(u32, i64)>,
    /// Per-function use counts of multi-instruction integer constants
    /// (`(bits, is_w, count)`) for literal-pool pricing.
    const_uses: smallvec::SmallVec<[(u64, bool, u16); 16]>,
    /// The instruction being emitted and the end of its block.
    at: u32,
    blk_end: u32,
}

/// `d` is the offset of an `ldp`/`stp` of `size`-byte registers.
#[inline]
fn pair_fits(d: i64, size: i64) -> bool {
    d % size == 0 && (-64 * size..64 * size).contains(&d)
}

/// `[base + d]` encodes as one `ldr`/`str` of `size` bytes (scaled
/// unsigned or unscaled signed displacement).
#[inline]
fn fits_ldst(d: i64, size: i64) -> bool {
    (d >= 0 && d % size == 0 && d / size < 4096) || (-256..256).contains(&d)
}

/// The base to address a pair at `sp + off` from, and the instructions
/// that set it: one `add`, of `off` or of the multiple of 4096 next to it.
fn far_base_of(off: i64, size: i64) -> (i64, u32) {
    if imm12(off as u64).is_some() {
        return (off, 1);
    }
    let m = (off + 2048) & !4095;
    if imm12(m as u64).is_some() && pair_fits(off - m, size) { (m, 1) } else { (off, 2) }
}

/// The instruction `w` leaves x16 and sp as they are, and what follows it
/// runs after it only: a load or store with a plain offset (not into
/// x16), or integer data processing into another register. Conservative:
/// false for everything else.
fn keeps_address_regs(w: u32, scratch: u32, base: u32) -> bool {
    // Direct branches preserve both registers. A successor may use this
    // fact only when this is its sole predecessor.
    if w & 0xfc00_0000 == 0x1400_0000 || w & 0xff00_0010 == 0x5400_0000
        || w & 0x7e00_0000 == 0x3400_0000 || w & 0x7e00_0000 == 0x3600_0000 {
        return true;
    }
    let (rt, rt2) = (w & 31, w >> 10 & 31);
    let gpr = w & (1 << 26) == 0;
    // A memory instruction's register 31 denotes ZR, never SP.
    let keeps = |r| r != scratch && (base == 31 || r != base);
    // ldp/stp, signed offset.
    if w & 0x3b80_0000 == 0x2900_0000 {
        return !gpr || (keeps(rt) && keeps(rt2));
    }
    // Unsigned scaled offset, unscaled offset, register offset.
    if w & 0x3b00_0000 == 0x3900_0000 || w & 0x3b20_0c00 == 0x3800_0000 || w & 0x3b20_0c00 == 0x3820_0800 {
        return !gpr || keeps(rt);
    }
    // Data processing, immediate or register: writes its rd only (31 may
    // be sp).
    if w & 0x1c00_0000 == 0x1000_0000 || w & 0x0e00_0000 == 0x0a00_0000 {
        return rt != scratch && rt != base;
    }
    false
}

/// Returns restore the frame where they stand: a branch to one shared copy
/// of the epilogue is a taken branch on the return path. Every return after
/// the first branches to the epilogue when it has at least this many
/// instructions, `ret` included.
/// Stack-probe interval: the smallest guard page (4 KiB) on every target.
const STACK_PROBE_PAGE: u32 = 4096;
/// Bytes a prologue may leave between sp and the last touched address.
const STACK_PROBE_MAX_UNPROBED: u32 = 1024;
/// `str xzr, [sp]`: touches the page at sp (a guard page faults).
const STR_XZR_SP: u32 = 0xf900_03ff;
/// `ldr xzr, [sp]`: non-destructive page probe (safe even if sp == saved x29).
const LDR_XZR_SP: u32 = 0xf940_03ff;
/// `cmp x16, x17` (`subs xzr, x16, x17`).
const CMP_X16_X17: u32 = 0xeb11_021f;
/// `csel x16, x16, x17, hi`.
const CSEL_X16_X16_X17_HI: u32 = 0x9a91_8210;

const SHARED_EPILOGUE_MIN: u32 = 5;
/// A return in a cold block branches to the epilogue emitted first when it
/// has at least this many instructions (`ldp x29, x30` and `ret`: the `b`
/// saves a word, and the path is not run).
const COLD_SHARED_EPILOGUE_MIN: u32 = 2;
/// A return in a hot block branches to the first hot epilogue when it has
/// at least this many instructions (a callee-saved pair or `sub sp` too)
/// and the function has `shared_epilogue_returns()` hot returns. The first
/// hot return keeps its copy, so a function with fewer returns (a test and
/// two exits) takes no extra branch.
const HOT_SHARED_EPILOGUE_MIN: u32 = 3;

/// Hot returns a function needs, at least, for those after the first to
/// share its epilogue (`WHIZZLER_SHARED_EPILOGUE_RETURNS=<n>`, tuning). 0
/// turns off the cold and the hot rules: only epilogues of
/// `SHARED_EPILOGUE_MIN` instructions are shared.
fn shared_epilogue_returns() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_SHARED_EPILOGUE_RETURNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}

type R<T> = Result<T, CodegenError>;

fn internal_err<T>(s: impl Into<String>) -> R<T> {
    Err(CodegenError::Invalid(s.into()))
}

fn align_up(v: u32, a: u32) -> u32 {
    v.next_multiple_of(a)
}

/// Runs register allocation on the lowered function and emits machine code.
pub fn finish(lc: &mut LowerCtx, ec: &mut EmitCtx, env: &RegEnv, f: &Function, decls: &whizzler_ir::ModuleDecls) -> R<CompiledFunction> {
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
    machine_dce(lc, &mut ec.dce_uses, &mut ec.scratch_bool);
    if sched::enabled() && !lc.loop_of.is_empty() {
        // Blocks of a loop that are not cold (the lowering's own blocks,
        // such as edge moves, are left alone).
        ec.scratch_bool.clear();
        let mut any_sched = false;
        for mb in &lc.mblocks {
            let yes = !lc.cold_ids.get(mb.id as usize).copied().unwrap_or(false)
                && lc.order.get(mb.id as usize).and_then(|b| lc.loop_of.get(b.index())).is_some_and(|&l| l != NONE);
            any_sched |= yes;
            ec.scratch_bool.push(yes);
        }
        if any_sched {
            let locs = if lc.inst_locs.len() == lc.insts.len() { &mut lc.inst_locs[..] } else { &mut [] };
            sched::schedule(&mut lc.insts, locs, &lc.mblocks, &ec.scratch_bool, &ec.dce_uses, &lc.vreg_class, &mut ec.sched);
        }
    }
    build_regalloc_func(lc, ec)?;
    ec.regalloc.set_callee_pairs(CALLEE_PAIRS, env);
    ec.regalloc.run(&ec.ra, env, &mut ec.ra_out).map_err(CodegenError::RegAlloc)?;
    // Rewrite virtual registers.
    {
        let allocs = &ec.ra_out.allocs;
        let mut k = 0usize;
        let infos = std::mem::take(&mut lc.call_infos);
        for i in 0..lc.insts.len() {
            lc.insts[i].visit_operands(&infos, &mut |r, _| {
                if r.is_virtual() {
                    *r = Reg::preg(allocs[k]);
                }
                k += 1;
            });
        }
        lc.call_infos = infos;
        debug_assert_eq!(k, allocs.len());
    }
    fold_result_copies(lc, &mut ec.ra_out.edits);
    let frame = layout_frame(lc, ec, f)?;
    compute_forwarding(lc, ec);
    // Moves of edge blocks into the branches before them; the blocks no
    // branch goes to any more are then skipped.
    let mut cached_live: Option<Vec<u64>> = None;
    if edge_hoist::enabled() {
        let mut dropped = Vec::new();
        if edge_hoist::hoist_with_live(lc, &ec.forward, &mut ec.ra_out.edits, &ec.remat_def, &ec.arg_only, &ec.slot_off, &mut dropped, &mut cached_live) > 0 {
            edge_hoist::drop_blocks(&mut ec.forward, &dropped);
        }
    }
    // Moves of edge blocks whose registers are live on the branch's other
    // side: selects before the branch.
    ec.selects.clear();
    if edge_csel::enabled() {
        let mut dropped = Vec::new();
        if edge_csel::convert_with_live(lc, &ec.forward, &mut ec.ra_out.edits, &ec.remat_def, &ec.arg_only, &ec.slot_off, &mut dropped, &mut ec.selects, cached_live.as_deref()) > 0 {
            edge_hoist::drop_blocks(&mut ec.forward, &dropped);
        }
    }
    // 0: short branches; 2: every conditional branch long.
    let mut long = 0u8;
    // A function of 32 KB to 1 MB: the bit tests (by `Emitter::at`) out
    // of their reach on an earlier try. Only they hop over a `b`; the other
    // bit tests and conditional branches keep one instruction.
    let mut far_tests: Vec<u32> = Vec::new();
    let mut no_pool = false;
    // Jump tables that need entries wider than a byte: (start, width level).
    let mut jt_wide: Vec<(u32, u8)> = Vec::new();
    loop {
        ec.code.clear();
        ec.fixups.clear();
        ec.relocs.clear();
        ec.pool.clear();
        ec.pool_fix.clear();
        ec.value_pool.clear();
        ec.call_sites.clear();
        ec.block_cold.clear();
        ec.dead_ends.clear();
        ec.raw_branch_reg = false;
        ec.lines.clear();
        ec.win_epilogues.clear();
        ec.win_epilogue_words = 2 + frame.pairs.len() + usize::from(frame.locals > 0 || frame.realign > 0);
        ec.label_off.clear();
        ec.label_off.resize(lc.num_mblock_ids as usize, NONE);
        let slot_off = std::mem::take(&mut ec.slot_off);
        let mut emit_bound = std::mem::take(&mut ec.emit_bound);
        emit_bound.clear();
        emit_bound.resize(lc.num_mblock_ids as usize, NONE);
        let mut emit_npreds = std::mem::take(&mut ec.emit_npreds);
        let mut emit_index_of = std::mem::take(&mut ec.emit_index_of);
        let mut emit_pads = std::mem::take(&mut ec.emit_pads);
        let mut emit_tg = std::mem::take(&mut ec.emit_tg);
        let mut emit_prev_targets = std::mem::take(&mut ec.emit_prev_targets);
        let mut em = Emitter {
            insts: &lc.insts,
            infos: &lc.call_infos,
            call_locs: &lc.call_locs,
            inst_locs: if lc.inst_locs.len() == lc.insts.len() { &lc.inst_locs } else { &[] },
            cur_row: 0,
            lines: &mut ec.lines,
            win_epilogues: &mut ec.win_epilogues,
            remat_def: &ec.remat_def,
            arg_only: &ec.arg_only,
            copies: [NO_COPY; 64],
            copies_active: 0,
            copy_sources: 0,
            constants: IntConstants::default(),
            removed_moves: 0,
            code: &mut ec.code,
            fixups: &mut ec.fixups,
            relocs: &mut ec.relocs,
            frame: &frame,
            slot_off: &slot_off,
            selects: &ec.selects,
            long_branches: long == 2,
            far_tests: &far_tests,
            jt_wide: &jt_wide,
            num_insts: 0,
            pool: &mut ec.pool,
            pool_fix: &mut ec.pool_fix,
            no_pool,
            bound: emit_bound,
            no_bumped: {
                static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *OFF.get_or_init(|| std::env::var_os("WHIZZLER_NO_BUMPED_ACCESS").is_some())
            },
            no_const_forward: {
                static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *OFF.get_or_init(|| std::env::var_os("WHIZZLER_NO_CONST_FORWARD").is_some())
            },
            last_cmp: None,
            last_call: NONE,
            epilogue_at: NONE,
            hot_epilogue_at: NONE,
            cold: false,
            hot_returns: 0,
            trap_at: NONE,
            dead_end: NONE,
            call_sites: &mut ec.call_sites,
            block_cold: &mut ec.block_cold,
            dead_ends: &mut ec.dead_ends,
            raw_branch_reg: &mut ec.raw_branch_reg,
            far_base: None,
            page_base: None,
            const_uses: smallvec::SmallVec::new(),
            at: 0,
            blk_end: 0,
        };
        let r = emit_body(
            &mut em,
            lc,
            &ec.ra_out,
            &ec.forward,
            &mut ec.label_off,
            &mut ec.live_blocks,
            &mut emit_npreds,
            &mut emit_index_of,
            &mut emit_pads,
            &mut emit_tg,
            &mut emit_prev_targets,
            &mut ec.in_const,
        );
        let mut num_insts = em.num_insts;
        ec.emit_bound = em.bound;
        ec.emit_npreds = emit_npreds;
        ec.emit_index_of = emit_index_of;
        ec.emit_pads = emit_pads;
        ec.emit_tg = emit_tg;
        ec.emit_prev_targets = emit_prev_targets;
        ec.slot_off = slot_off;
        r?;
        // (A long bit test hops over its `b`: the passes that do not expect
        // that stay off, as for long branches.)
        if !ec.fixups.is_empty() || ec.dead_ends.len() >= 2 {
            num_insts -= merge_jump_tails(ec, long != 0 || !far_tests.is_empty());
        }
        if !lc.jt_targets.is_empty() {
            num_insts -= fold_uniform_jump_tables(ec);
            num_insts -= value_tables::fold(ec, !frame.needs_frame, !no_pool);
            fold_small_jump_tables(ec, !lc.has_calls, &mut num_insts);
        }
        if long == 0 && far_tests.is_empty() && !ec.fixups.is_empty() {
            num_insts -= remove_fallthrough_jumps(ec);
        }
        if !frame.needs_frame && !ec.fixups.is_empty() {
            num_insts -= fold_leaf_returns(ec);
        }
        // Resolve fixups.
        let mut ok = true;
        // A branch out of reach that is not a short bit test.
        let mut all_long = false;
        // The short bit tests out of reach (their `Fixup::src`).
        let mut new_far: Vec<u32> = Vec::new();
        let mut widen: Vec<u32> = Vec::new();
        for fx in ec.fixups.iter() {
            let Some(target) = fx.target(ec) else { continue };
            if target == NONE {
                return internal_err(format!("unbound label {}", fx.label));
            }
            let at = fx.at as usize;
            match fx.kind {
                FixKind::Jt8 { base, table } => {
                    let d = target as i64 - base as i64;
                    if d & 3 == 0 && (0..1024).contains(&d) {
                        ec.code[at] = (d >> 2) as u8;
                    } else if widen.last() != Some(&table) {
                        widen.push(table);
                    }
                    continue;
                }
                FixKind::Jt16 { base, table } => {
                    let d = target as i64 - base as i64;
                    if d & 3 == 0 && (-(1 << 17)..1 << 17).contains(&d) {
                        ec.code[at..at + 2].copy_from_slice(&((d >> 2) as i16).to_le_bytes());
                    } else if widen.last() != Some(&table) {
                        widen.push(table);
                    }
                    continue;
                }
                _ => {}
            }
            let word = u32::from_le_bytes(ec.code[at..at + 4].try_into().unwrap());
            let new = match fx.kind {
                FixKind::B26 | FixKind::B26At | FixKind::B19 | FixKind::B14 | FixKind::B19At | FixKind::B14At => {
                    patch_branch(word, target as i64 - fx.at as i64)
                }
                FixKind::Jt32 { base } => Some((target as i64 - base as i64) as i32 as u32),
                FixKind::Jt8 { .. } | FixKind::Jt16 { .. } | FixKind::Gone => unreachable!(),
            };
            match new {
                Some(w) => ec.code[at..at + 4].copy_from_slice(&w.to_le_bytes()),
                None => {
                    ok = false;
                    if long == 0 && matches!(fx.kind, FixKind::B14 | FixKind::B14At) && fx.src != NONE {
                        // Look for the other bit tests out of reach.
                        new_far.push(fx.src);
                        continue;
                    }
                    all_long = true;
                    break;
                }
            }
        }
        if ok && !widen.is_empty() {
            // Some table's targets are out of reach of its entries: emit
            // again with those tables one size up.
            for t in widen {
                match jt_wide.iter_mut().find(|e| e.0 == t) {
                    Some(e) => e.1 += 1,
                    None => jt_wide.push((t, 1)),
                }
            }
            continue;
        }
        let mut align = 4;
        if ok && !ec.pool.is_empty() {
            align = append_literals(&mut ec.code, &mut ec.pool, 0);
            for &(at, idx) in ec.pool_fix.iter() {
                let at = at as usize;
                let word = u32::from_le_bytes(ec.code[at..at + 4].try_into().unwrap());
                match patch_literal(word, ec.pool[idx as usize].offset as i64 - at as i64) {
                    Some(w) => ec.code[at..at + 4].copy_from_slice(&w.to_le_bytes()),
                    None => {
                        if no_pool {
                            return internal_err("literal pool out of range");
                        }
                        no_pool = true;
                        break;
                    }
                }
            }
            if no_pool && !ec.pool.is_empty() {
                continue;
            }
        }
        if ok {
            let Some(value_align) = ec.value_pool.append(&mut ec.code) else {
                no_pool = true;
                continue;
            };
            align = align.max(value_align);
            let frame_code = compact_unwind(&frame);
            let unwind = if frame.ms && frame.needs_frame {
                ec.win_epilogues.sort_unstable();
                UnwindInfo::WindowsArm64 {
                    frame: frame_code,
                    varargs_home: frame.varargs_home != 0,
                    reset_sp: frame.locals > 0 || frame.realign > 0,
                    epilogues: ec.win_epilogues.as_slice().into(),
                }
            } else {
                UnwindInfo::CompactUnwind(frame_code)
            };
            let mut lsda = Vec::new();
            if !ec.call_sites.is_empty() {
                let mut sites = Vec::with_capacity(ec.call_sites.len());
                for &(start, pad, catch) in ec.call_sites.iter() {
                    let pad = ec.label_off[ec.forward[pad as usize] as usize];
                    if pad == NONE || start == NONE {
                        return internal_err("landing pad without code");
                    }
                    sites.push(whizzler_codegen::CallSite { start, len: 4, pad, catch });
                }
                // A BL to a nounwind definition cannot start a language
                // unwind. Other direct and indirect calls remain barriers.
                let mut nounwind: Vec<_> = ec.relocs.iter().filter_map(|r| match r.target {
                    RelocTarget::Func(id) if r.kind == RelocKind::Arm64Call26 && decls.func(id).nounwind => Some(r.offset),
                    _ => None,
                }).collect();
                nounwind.sort_unstable();
                whizzler_codegen::coalesce_call_sites(&mut sites, ec.code.len() as u32, |start, end| {
                    non_call_gap(&ec.code[start as usize..end as usize], start, &nounwind)
                });
                lsda = whizzler_codegen::build_lsda(&mut sites, ec.code.len() as u32);
            }
            let mut lines = std::mem::take(&mut ec.lines);
            if !lines.is_empty() {
                // Code moved after emission: back in address order.
                let end = ec.code.len() as u32;
                lines.retain(|l| l.0 < end);
                // Of a block's row and a call's at the same place, the
                // call's (pushed last) stays.
                lines.sort_by_key(|l| l.0);
                lines.reverse();
                lines.dedup_by_key(|l| l.0);
                lines.reverse();
            }
            return Ok(CompiledFunction {
                lines,
                code: std::mem::take(&mut ec.code),
                relocs: ec.relocs.clone(),
                align,
                unwind,
                num_insts,
                lsda,
            });
        }
        if long == 2 {
            return internal_err("branch out of range even with long branches");
        }
        // A function of 32 KB to 1 MB: only some bit tests are out of
        // reach, and only those hop over a `b` next time. (The set only
        // grows, so this ends; a test already in it cannot fail again as a
        // short one, but if it did every branch would go long.)
        let before = far_tests.len();
        if !all_long {
            far_tests.extend_from_slice(&new_far);
            far_tests.sort_unstable();
            far_tests.dedup();
        }
        if all_long || far_tests.len() == before {
            long = 2;
        }
    }
}

/// An instruction that does the same wherever it stands: no branch, no
/// PC-relative address, no trap (and no data word).
fn position_independent(w: u32) -> bool {
    !(w & 0x7c00_0000 == 0x1400_0000 // b, bl
        || w & 0xff00_0010 == 0x5400_0000 // b.cond
        || w & 0x7e00_0000 == 0x3400_0000 // cbz, cbnz
        || w & 0x7e00_0000 == 0x3600_0000 // tbz, tbnz
        || w & 0x1f00_0000 == 0x1000_0000 // adr, adrp
        || w & 0x3b00_0000 == 0x1800_0000 // ldr (literal)
        || w & 0xfe00_0000 == 0xd600_0000 // br, blr, ret
        || w & 0xff00_0000 == 0xd400_0000 // brk, svc
        || w >> 16 == 0) // udf
}

/// A64 data processing, loads/stores, and branches that do not set LR
/// cannot be the call site of a synchronous exception. Keep calls,
/// system instructions, traps and unknown encodings as range boundaries.
fn non_call_gap(code: &[u8], start: u32, nounwind: &[u32]) -> bool {
    code.as_chunks::<4>().0.iter().enumerate().all(|(i, bytes)| {
        let w = u32::from_le_bytes(*bytes);
        matches!((w >> 25) & 15, 4..=9 | 12..=15)
            || w & 0xfc00_0000 == 0x9400_0000 && nounwind.binary_search(&(start + 4 * i as u32)).is_ok()
            || w & 0xfc00_0000 == 0x1400_0000 // B
            || w & 0xff00_0010 == 0x5400_0000 // B.cond
            || w & 0x7e00_0000 == 0x3400_0000 // CBZ / CBNZ
            || w & 0x7e00_0000 == 0x3600_0000 // TBZ / TBNZ
            || w & 0xffff_fc1f == 0xd61f_0000 // BR
            || w & 0xffff_fc1f == 0xd65f_0000 // RET
    })
}

/// Nothing falls into the instruction at `at`: an unconditional branch, a
/// return or a trap stands before it, and it is not where a long
/// conditional branch (`b.cc +8; b far`, see `Emitter::cond_branch`)
/// continues: that one comes here without a label. (Branches with a label
/// still have a zero offset at this point.)
fn starts_run(code: &[u8], at: u32) -> bool {
    let word = |p: u32| u32::from_le_bytes(code[p as usize..p as usize + 4].try_into().unwrap());
    if at < 4 {
        return false;
    }
    let w = word(at - 4);
    if !(w & 0xfc00_0000 == 0x1400_0000 || w & 0xffff_fc1f == 0xd61f_0000 || w == RET || w & 0xffe0_001f == 0xd420_0000) {
        return false;
    }
    if at >= 8 && w & 0xfc00_0000 == 0x1400_0000 && is_long_branch_skip(word(at - 8)) {
        return false;
    }
    true
}

/// `c` is the conditional branch of a long one, `b.cc +8; b far` (see
/// `Emitter::cond_branch`): it hops over the `b` after it, to the next
/// instruction. (Branches with a label have a zero offset until the fixups
/// are resolved; no other conditional branch the emitter writes hops 8.)
fn is_long_branch_skip(c: u32) -> bool {
    ((c & 0xff00_0010 == 0x5400_0000 || c & 0x7e00_0000 == 0x3400_0000) && (c >> 5) & 0x7ffff == 2)
        || (c & 0x7e00_0000 == 0x3600_0000 && (c >> 5) & 0x3fff == 2)
}

/// `merge_jump_tails`: the words that are not comparable (state 3).
fn init_word_state(ec: &EmitCtx, state: &mut Vec<u8>) {
    state.clear();
    state.resize(ec.code.len() / 4, 0);
    // A call or a symbol address is the same wherever it stands when its
    // relocation and its landing pad are (state 4; `same_word` looks them
    // up by offset).
    let word = |at: u32| u32::from_le_bytes(ec.code[at as usize..at as usize + 4].try_into().unwrap());
    let sorted = reloc_tails()
        && ec.relocs.windows(2).all(|w| w[0].offset < w[1].offset)
        && ec.call_sites.windows(2).all(|w| w[0].0 < w[1].0)
        && ec.call_sites.last().is_none_or(|c| c.0 != NONE);
    for r in ec.relocs.iter() {
        let same_anywhere = sorted
            && match r.kind {
                RelocKind::Arm64Call26 => word(r.offset) & 0xfc00_0000 == 0x9400_0000,
                RelocKind::Arm64Page21 | RelocKind::Arm64PageOff12 => true,
                _ => false,
            };
        state[r.offset as usize / 4] = if same_anywhere { 4 } else { 3 };
    }
    for f in ec.fixups.iter() {
        state[f.at as usize / 4] = 3;
    }
    // An asynchronous stack walk can observe every instruction in
    // a Windows epilogue. Keep its restore sequence contiguous.
    for &start in &ec.win_epilogues {
        let first = start as usize / 4;
        state[first..first + ec.win_epilogue_words].fill(3);
    }
    for &(at, _) in ec.pool_fix.iter() {
        state[at as usize / 4] = 3;
    }
    for &(at, _, _) in ec.call_sites.iter() {
        if at != NONE && state[at as usize / 4] != 4 {
            state[at as usize / 4] = 3;
        }
    }
}

/// `WHIZZLER_NO_NORETURN_BLOCKS=1`: keep every copy of a block that ends
/// with a call that does not return.
fn noreturn_blocks() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("WHIZZLER_NO_NORETURN_BLOCKS").is_none())
}

/// `WHIZZLER_NO_RELOC_TAILS=1`: calls and symbol addresses end a shared tail.
fn reloc_tails() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("WHIZZLER_NO_RELOC_TAILS").is_none())
}

/// `merge_jump_tails`: the word at `xa` (to remove) does what the one at
/// `ya` (to keep) does: the same position-independent instruction, or the
/// same instruction with the same relocation and, for a call, the same
/// landing pad.
fn same_word(ec: &EmitCtx, state: &[u8], xa: u32, ya: u32) -> bool {
    let word = |at: u32| u32::from_le_bytes(ec.code[at as usize..at as usize + 4].try_into().unwrap());
    let w = word(xa);
    if w != word(ya) {
        return false;
    }
    match (state[xa as usize / 4], state[ya as usize / 4]) {
        (0, 0 | 2) => position_independent(w),
        (4, 4 | 5) => {
            let reloc = |at: u32| ec.relocs.binary_search_by_key(&at, |r| r.offset).ok().map(|k| ec.relocs[k]);
            let (Some(rx), Some(ry)) = (reloc(xa), reloc(ya)) else { return false };
            if rx.kind != ry.kind || rx.target != ry.target || rx.addend != ry.addend {
                return false;
            }
            let pad = |at: u32| {
                ec.call_sites.binary_search_by_key(&at, |c| c.0).ok().map(|k| {
                    let c = ec.call_sites[k];
                    (ec.label_off[ec.forward[c.1 as usize] as usize], c.2)
                })
            };
            pad(xa) == pad(ya)
        }
        _ => false,
    }
}

/// `merge_jump_tails`: the word at `ya` is the copy others jump into.
fn keep_word(state: &mut [u8], ya: u32) {
    let s = &mut state[ya as usize / 4];
    *s = if *s >= 4 { 5 } else { 2 };
}

/// Shortest tail two jumps to one target share for one of them to become
/// a jump into the other's (`WHIZZLER_SIBLING_TAIL=<n>`, tuning; 0: never).
/// Returns `(min, overridden)`. Outside loops, the default uses 2.
fn sibling_tail_min() -> (u32, bool) {
    static V: std::sync::OnceLock<(u32, bool)> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("WHIZZLER_SIBLING_TAIL").ok().and_then(|v| v.parse().ok()) {
        Some(n) => (n, true),
        None => (3, false),
    })
}

/// `WHIZZLER_SIBLING_COLD=<n>` (tuning): the minimum length in cold blocks
/// (0: the general one).
fn cold_tail_min_len() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_SIBLING_COLD").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

/// `WHIZZLER_SIBLING_WHOLE=0` (tuning): a tail that is only reached by
/// branches needs the minimum length too.
fn whole_tail_min_len() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_SIBLING_WHOLE").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

/// O(1) lookup for whether a code offset has a label or an incoming branch/pad,
/// replacing repeated linear scans of `label_off`, `fixups`, and `call_sites`.
struct TargetIndex {
    has_label: Vec<bool>,
    refs: Vec<u32>,
}

impl TargetIndex {
    #[inline]
    fn target_of(ec: &EmitCtx, g: Fixup) -> u32 {
        match g.kind {
            FixKind::Gone => NONE,
            FixKind::B26At | FixKind::B19At | FixKind::B14At => g.label,
            _ => ec.label_off[ec.forward[g.label as usize] as usize],
        }
    }

    fn build(ec: &EmitCtx) -> Self {
        let n = ec.code.len() / 4 + 1;
        let mut has_label = vec![false; n];
        for &off in &ec.label_off {
            if off != NONE {
                let w = off as usize / 4;
                if w < n {
                    has_label[w] = true;
                }
            }
        }
        let mut refs = vec![0u32; n];
        for &g in &ec.fixups {
            let t = Self::target_of(ec, g);
            if t != NONE {
                let w = t as usize / 4;
                if w < n {
                    refs[w] += 1;
                }
            }
        }
        for &(_, pad, _) in &ec.call_sites {
            let t = ec.label_off[ec.forward[pad as usize] as usize];
            if t != NONE {
                let w = t as usize / 4;
                if w < n {
                    refs[w] += 1;
                }
            }
        }
        Self { has_label, refs }
    }

    #[inline]
    fn has_label(&self, at: u32) -> bool {
        self.has_label.get(at as usize / 4).copied().unwrap_or(false)
    }

    #[inline]
    fn branched_to(&self, ec: &EmitCtx, skip: usize, at: u32) -> bool {
        let Some(&c) = self.refs.get(at as usize / 4) else { return false };
        let self_ref = u32::from(Self::target_of(ec, ec.fixups[skip]) == at);
        c > self_ref
    }

    #[inline]
    fn retarget(&mut self, old_t: u32, new_t: u32) {
        if old_t != NONE
            && let Some(c) = self.refs.get_mut(old_t as usize / 4)
        {
            *c -= 1;
        }
        if new_t != NONE
            && let Some(c) = self.refs.get_mut(new_t as usize / 4)
        {
            *c += 1;
        }
    }
}

/// Cross-jumping on the emitted code, for what the optimizer's tail
/// merging cannot see (instructions that are the same only once registers
/// are assigned, the allocator's moves, single instructions):
///
/// ```text
///         add x9, x9, #32            add x9, x9, #32      <- 2:
///     1:  ...                    1:  ...
///         add x9, x9, #32            b 2b
///         b 1b
/// ```
/// The instructions before a `b` that repeat the ones falling through
/// into its target are removed, and the `b` goes to that copy: the path
/// runs the same instructions, the jump among them. Labels inside the
/// removed code move to the copy; when nothing else reaches the `b`, it
/// goes too. Returns the number of instructions removed.
fn merge_jump_tails(ec: &mut EmitCtx, long: bool) -> u32 {
    const MAX_TAIL: u32 = 32;
    let word = |code: &[u8], at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
    let mut state = std::mem::take(&mut ec.word_state);
    let mut merges = std::mem::take(&mut ec.merges);
    let mut removed = 0u32;
    for pass in 0..2 {
    if pass > 0 {
        ec.fixups.retain(|f| !matches!(f.kind, FixKind::Gone));
    }
    merges.clear();
    let mut ready = false;
    let mut targets: Option<TargetIndex> = None;
    for i in 0..ec.fixups.len() {
        let fx = ec.fixups[i];
        let a = fx.at;
        let t = match fx.kind {
            FixKind::B26 => ec.label_off[ec.forward[fx.label as usize] as usize],
            FixKind::B26At => fx.label,
            _ => continue,
        };
        if word(&ec.code, a) & 0xfc00_0000 != 0x1400_0000 {
            continue;
        }
        if t == NONE || t == a || a < 4 || t < 4 || word(&ec.code, a - 4) != word(&ec.code, t - 4) {
            continue;
        }
        if !ready {
            ready = true;
            init_word_state(ec, &mut state);
        }
        let mut k = 0;
        while k < MAX_TAIL {
            let d = 4 * (k + 1);
            // The tail and its copy stay apart (and the `b` out of the copy).
            if a < d || t < d || (if t > a { t - a <= d } else { a - t < d }) {
                break;
            }
            if !same_word(ec, &state, a - d, t - d) {
                break;
            }
            k += 1;
        }
        if k == 0 {
            continue;
        }
        let ti = targets.get_or_insert_with(|| TargetIndex::build(ec));
        // The `b` is a block of its own that other code branches to (a
        // return after the first one is a `b` to the epilogue; a landing
        // pad that only jumps): those paths do not run the tail.
        let labeled = ti.has_label(a);
        if labeled && ti.branched_to(ec, i, a) {
            continue;
        }
        let start = a - 4 * k;
        for j in 1..=k {
            state[(a - 4 * j) as usize / 4] = 1;
            keep_word(&mut state, t - 4 * j);
        }
        // Nothing falls into the tail and no block starts at the `b`:
        // only the labels of the tail led to it.
        let closed = starts_run(&ec.code, start);
        if closed && !labeled {
            state[a as usize / 4] = 1;
            ti.retarget(t, NONE);
            ec.fixups[i].kind = FixKind::Gone;
            merges.push((start, a + 4, a, t));
        } else {
            let new_t = t - 4 * k;
            ti.retarget(t, new_t);
            ec.fixups[i].kind = FixKind::B26At;
            ec.fixups[i].label = new_t;
            merges.push((start, a, a, t));
        }
    }
    // Two jumps to one target after the same instructions (neither tail
    // falls into the target): the later one jumps into the earlier one's.
    //         ldr x0, [x19]              2:  ldr x0, [x19]
    //         mov x1, x20                    mov x1, x20
    //         add x2, sp, #16                add x2, sp, #16
    //         b 1f                           b 1f
    //         ...                            ...
    //         ldr x0, [x19]                  b 2b
    //         mov x1, x20
    //         add x2, sp, #16
    //         b 1f
    let (min, min_override) = sibling_tail_min();
    if min != 0 && ec.fixups.len() >= 2 {
        // (target, word before the jump, jump, fixup)
        let mut cand: Vec<(u32, u32, u32, u32)> = Vec::new();
        for (i, fx) in ec.fixups.iter().enumerate() {
            let a = fx.at;
            let t = match fx.kind {
                FixKind::B26 => ec.label_off[ec.forward[fx.label as usize] as usize],
                FixKind::B26At => fx.label,
                _ => continue,
            };
            if a < 4 || word(&ec.code, a) & 0xfc00_0000 != 0x1400_0000 {
                continue;
            }
            if ready && state[a as usize / 4 - 1] == 1 {
                continue;
            }
            let w = word(&ec.code, a - 4);
            if t != NONE && t != a {
                cand.push((t, w, a, i as u32));
            }
        }
        cand.sort_unstable();
        let mut any = false;
        let mut g = 0;
        while g < cand.len() {
            let mut e = g + 1;
            while e < cand.len() && cand[e].0 == cand[g].0 && cand[e].1 == cand[g].1 {
                e += 1;
            }
            if e - g < 2 {
                g = e;
                continue;
            }
            // The jumps of the group whose tails stay (the first one, and
            // each one that shares too little with those before it).
            let mut kept: smallvec::SmallVec<[u32; 8]> = smallvec::SmallVec::new();
            kept.push(cand[g].2);
            for &(_, _, a, i) in &cand[g + 1..e] {
                if !ready {
                    ready = true;
                    init_word_state(ec, &mut state);
                }
                // The kept tail that shares most with this one.
                let (mut k, mut a0) = (0, 0);
                for &b in kept.iter() {
                    let mut n = 0;
                    while n < MAX_TAIL {
                        let d = 4 * (n + 1);
                        if a < d || b < d {
                            break;
                        }
                        if !same_word(ec, &state, a - d, b - d) {
                            break;
                        }
                        n += 1;
                    }
                    if n > k {
                        (k, a0) = (n, b);
                    }
                }
                let start = a - 4 * k;
                let ti = targets.get_or_insert_with(|| TargetIndex::build(ec));
                let labeled = ti.has_label(a);
                // Nothing falls into the tail and no block starts at the
                // `b`: the tail is only reached by branches, which go to
                // the copy instead at no cost, whatever its length.
                let closed = k != 0 && whole_tail_min_len() != 0 && starts_run(&ec.code, start) && !labeled;
                // In a cold block the extra jump does not count; outside loops
                // a 2-instruction tail already saves code without hot-loop cost.
                let blk_flags = {
                    let b = ec.block_cold.partition_point(|x| x.0 <= a);
                    if b > 0 { ec.block_cold[b - 1].1 } else { 0 }
                };
                let min = if cold_tail_min_len() != 0 && blk_flags & BLK_COLD != 0 {
                    cold_tail_min_len()
                } else if !min_override && blk_flags & BLK_LOOP == 0 {
                    min.min(2)
                } else {
                    min
                };
                if k == 0 || (!closed && (k < min || (labeled && ti.branched_to(ec, i as usize, a)))) {
                    if kept.len() < 32 {
                        kept.push(a);
                    }
                    continue;
                }
                for j in 1..=k {
                    state[(a - 4 * j) as usize / 4] = 1;
                    keep_word(&mut state, a0 - 4 * j);
                }
                let old_t = TargetIndex::target_of(ec, ec.fixups[i as usize]);
                if closed {
                    state[a as usize / 4] = 1;
                    ti.retarget(old_t, NONE);
                    ec.fixups[i as usize].kind = FixKind::Gone;
                    merges.push((start, a + 4, a, a0));
                } else {
                    let new_t = a0 - 4 * k;
                    ti.retarget(old_t, new_t);
                    ec.fixups[i as usize].kind = FixKind::B26At;
                    ec.fixups[i as usize].label = new_t;
                    merges.push((start, a, a, a0));
                }
                any = true;
            }
            g = e;
        }
        if any {
            merges.sort_unstable();
        }
    }
    // Two blocks that end with the same call that does not return, after
    // the same instructions (the panic of one source line in several
    // inlined copies, the allocation failure of one layout): one stays,
    // the branches to the other go to it. When only a suffix of >= 2
    // instructions matches (e.g. shared argument setup + call with distinct
    // source locations), the suffix becomes a `b` to the kept copy's suffix.
    let mut added_fixups = false;
    if noreturn_blocks() && ec.dead_ends.len() >= 2 && ec.dead_ends.windows(2).all(|w| w[0] < w[1]) {
        if !ready {
            ready = true;
            init_word_state(ec, &mut state);
        }
        // Jump-table targets stay where the table reaches them.
        let mut jt: Vec<u32> = Vec::new();
        for f in ec.fixups.iter() {
            if matches!(f.kind, FixKind::Jt32 { .. } | FixKind::Jt8 { .. } | FixKind::Jt16 { .. }) {
                jt.push(ec.label_off[ec.forward[f.label as usize] as usize]);
            }
        }
        jt.sort_unstable();
        // (callee, end of the block, length of the block when nothing
        // falls into it and all of it is comparable, else 0)
        let mut ends: Vec<(u64, u32, u32)> = Vec::new();
        for &e in ec.dead_ends.iter() {
            if e < 8 || e as usize > ec.code.len() || state[e as usize / 4 - 1] != 4 {
                continue;
            }
            let Ok(r) = ec.relocs.binary_search_by_key(&(e - 4), |r| r.offset) else { continue };
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                (ec.relocs[r].kind, ec.relocs[r].target, ec.relocs[r].addend).hash(&mut h);
                h.finish()
            };
            let mut len = 0;
            for j in 1..=MAX_TAIL {
                let at = e - 4 * j;
                let st = state[at as usize / 4];
                if !(st == 4 || (st == 0 && position_independent(word(&ec.code, at)))) {
                    break;
                }
                if at < 4 {
                    break;
                }
                if starts_run(&ec.code, at) || ec.dead_ends.binary_search(&at).is_ok() {
                    len = j;
                    break;
                }
            }
            ends.push((key, e, len));
        }
        ends.sort_unstable();
        let mut any = false;
        let mut g = 0;
        while g < ends.len() {
            let mut e = g + 1;
            while e < ends.len() && ends[e].0 == ends[g].0 {
                e += 1;
            }
            if e - g < 2 {
                g = e;
                continue;
            }
            for x in g..e {
                let (_, ex, len) = ends[x];
                if len != 0 {
                    let start = ex - 4 * len;
                    let k = jt.partition_point(|&t| t < start);
                    if !(k < jt.len() && jt[k] < ex)
                        && let Some(ey) = ends[g..e].iter().take(64).map(|y| y.1).find(|&ey| {
                            ey != ex
                                && ey >= 4 * len
                                && ey.abs_diff(ex) >= 4 * len
                                && (1..=len).all(|j| same_word(ec, &state, ex - 4 * j, ey - 4 * j))
                        })
                    {
                        for j in 1..=len {
                            state[(ex - 4 * j) as usize / 4] = 1;
                            keep_word(&mut state, ey - 4 * j);
                        }
                        merges.push((start, ex, ex, ey));
                        any = true;
                        continue;
                    }
                }
                // Partial suffix merge: >= 2 trailing instructions (including
                // the noreturn `bl`) match another dead end. Replace the `bl`
                // with `b (ey - 4 * k)` and remove the `k - 1` words before it.
                if state[ex as usize / 4 - 1] != 4 {
                    continue;
                }
                let ti = targets.get_or_insert_with(|| TargetIndex::build(ec));
                if ti.has_label(ex - 4) {
                    continue;
                }
                let (mut best_k, mut best_ey) = (0u32, 0u32);
                for &(_, ey, _) in ends[g..e].iter().take(64) {
                    if ey == ex {
                        continue;
                    }
                    let dist = ey.abs_diff(ex);
                    let mut n = 0u32;
                    while n < MAX_TAIL {
                        let d = 4 * (n + 1);
                        if ex < d || ey < d || dist < d || !same_word(ec, &state, ex - d, ey - d) {
                            break;
                        }
                        n += 1;
                    }
                    if n > best_k {
                        (best_k, best_ey) = (n, ey);
                    }
                }
                if best_k < 2 {
                    continue;
                }
                let start = ex - 4 * best_k;
                let k = jt.partition_point(|&t| t < start);
                if k < jt.len() && jt[k] < ex {
                    continue;
                }
                for j in 2..=best_k {
                    state[(ex - 4 * j) as usize / 4] = 1;
                }
                // State 6: replaced `bl` with `b` (drop its reloc/call_site
                // and dead_end mark, keep the instruction slot).
                state[(ex - 4) as usize / 4] = 6;
                for j in 1..=best_k {
                    keep_word(&mut state, best_ey - 4 * j);
                }
                ec.code[(ex - 4) as usize..ex as usize].copy_from_slice(&enc_b(0).to_le_bytes());
                ec.fixups.push(Fixup { at: ex - 4, label: best_ey - 4 * best_k, kind: FixKind::B26At, src: NONE });
                added_fixups = true;
                merges.push((start, ex - 4, ex, best_ey));
                any = true;
            }
            g = e;
        }
        if any {
            merges.sort_unstable();
        }
    }
    drop(targets);
    if added_fixups {
        ec.fixups.sort_unstable_by_key(|f| f.at);
        ec.dead_ends.retain(|&d| d < 4 || state[d as usize / 4 - 1] != 6);
    }
    // The relocations and landing pads of removed calls go with them.
    if ready && !merges.is_empty() {
        ec.relocs.retain(|r| !matches!(state[r.offset as usize / 4], 1 | 6));
        ec.call_sites.retain(|c| c.0 == NONE || !matches!(state[c.0 as usize / 4], 1 | 6));
    }
    let mut pass_removed = remove_code(ec, &merges, &state);
    pass_removed += thread_jumps(ec, &mut state, &mut merges);
    // A conditional branch over a `b`, to the instruction after it (the
    // block between them went away: a shared trap or epilogue, a tail
    // removed above): the opposite branch to where the `b` goes.
    //     b.eq 1f; b L; 1:    =>    b.ne L
    merges.clear();
    let mut cond_targets: Option<TargetIndex> = None;
    let mut prev_fix: Option<usize> = None;
    for i in 0..ec.fixups.len() {
        let j = ec.fixups[i];
        if matches!(j.kind, FixKind::Gone) {
            continue;
        }
        let Some(pi) = prev_fix else {
            prev_fix = Some(i);
            continue;
        };
        prev_fix = Some(i);
        let c = ec.fixups[pi];
        if !matches!(c.kind, FixKind::B19 | FixKind::B19At | FixKind::B14 | FixKind::B14At) || c.at + 4 != j.at {
            continue;
        }
        let dest = match j.kind {
            FixKind::B26 => ec.label_off[ec.forward[j.label as usize] as usize],
            FixKind::B26At => j.label,
            _ => continue,
        };
        // (A block that is only the `b` goes with it when nothing else
        // leads there: its label then moves to the instruction after, which
        // nothing reaches by it. Not a `b` to itself, an endless loop.)
        if word(&ec.code, j.at) & 0xfc00_0000 != 0x1400_0000
            || c.target(ec) != Some(j.at + 4)
            || dest == NONE
            || dest == j.at
        {
            continue;
        }
        // (`tbz` reaches 32 KB.)
        let is_b14 = matches!(c.kind, FixKind::B14 | FixKind::B14At);
        if is_b14 && (dest as i64 - c.at as i64).abs() >= 1 << 14 {
            continue;
        }
        let ti = cond_targets.get_or_insert_with(|| TargetIndex::build(ec));
        if ti.has_label(j.at) && ti.branched_to(ec, i, j.at) {
            continue;
        }
        let w = word(&ec.code, c.at);
        // `b.cond`: the condition's low bit; `cbz`/`tbz`: the op bit.
        let w = if w & 0xff00_0010 == 0x5400_0000 { w ^ 1 } else { w ^ (1 << 24) };
        ec.code[c.at as usize..c.at as usize + 4].copy_from_slice(&w.to_le_bytes());
        ti.retarget(j.at + 4, dest);
        ti.retarget(dest, NONE);
        ec.fixups[pi].label = j.label;
        ec.fixups[pi].kind = match (is_b14, matches!(j.kind, FixKind::B26At)) {
            (true, true) => FixKind::B14At,
            (true, false) => FixKind::B14,
            (false, true) => FixKind::B19At,
            (false, false) => FixKind::B19,
        };
        ec.fixups[i].kind = FixKind::Gone;
        merges.push((j.at, j.at + 4, j.at, j.at));
    }
    if !merges.is_empty() {
        state.clear();
        state.resize(ec.code.len() / 4, 0);
        for m in merges.iter() {
            state[m.0 as usize / 4] = 1;
        }
        pass_removed += remove_code(ec, &merges, &state);
    }
    removed += pass_removed;
    if pass_removed == 0 {
        break;
    }
    }
    if !long {
        removed += chain_runs(ec, &mut state);
    }
    if !long {
        let guards = ccmp_guards();
        removed += fuse_ccmp(ec, &mut merges, &mut state, guards);
        if guards {
            removed += fuse_ccmp_guards(ec, &mut state);
        }
    }
    removed += fuse_pre_index(ec, &mut merges, &mut state);
    ec.word_state = state;
    ec.merges = merges;
    removed / 4
}

/// Branches to a `b` go where it goes, and a `b` nothing reaches any more
/// goes:
///
/// ```text
///         cbz x0, 1f                 cbz x0, 2f
///         ...                        ...
///         ret                        ret
///     1:  b 2f
/// ```
///
/// A block left with only its jump once emitted (its moves redundant by
/// copy propagation, its constants forwarded or dead, its code merged
/// into another tail) is one `compute_forwarding` could not skip. Going
/// to a `b` and going where it goes do the same. The `b` is then removed
/// when no branch, jump table or landing pad leads to it and nothing falls
/// into it ([`starts_run`]: a `b`, `br`, `ret` or `brk` before it, and not
/// the `b` of a long conditional branch). A conditional branch moves only
/// within half its reach: after this the code only gets shorter, but for
/// `chain_runs`, in a function shorter than any reach (and a bit test out
/// of reach after all is emitted long on the next try). Returns the number
/// of bytes removed.
fn thread_jumps(ec: &mut EmitCtx, state: &mut Vec<u8>, merges: &mut Vec<(u32, u32, u32, u32)>) -> u32 {
    let word = |code: &[u8], at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
    let target = |ec: &EmitCtx, f: &Fixup| match f.kind {
        FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label,
        _ => ec.label_off[ec.forward[f.label as usize] as usize],
    };
    let words = ec.code.len() / 4;
    // The fixup of the `b` at each word (NONE: none).
    let mut jump_at = vec![NONE; words];
    let mut any = false;
    for (k, f) in ec.fixups.iter().enumerate() {
        if matches!(f.kind, FixKind::B26 | FixKind::B26At) && word(&ec.code, f.at) & 0xfc00_0000 == 0x1400_0000 {
            jump_at[f.at as usize / 4] = k as u32;
            any = true;
        }
    }
    if !any {
        return 0;
    }
    let mut threaded = false;
    for i in 0..ec.fixups.len() {
        let f = ec.fixups[i];
        let reach: i64 = match f.kind {
            FixKind::B26 | FixKind::B26At => 1 << 26,
            FixKind::B19 | FixKind::B19At => 1 << 19,
            FixKind::B14 | FixKind::B14At => 1 << 14,
            _ => continue,
        };
        // Along a few `b`s in a row (a cycle of them never ends anyway).
        let (mut t, mut via) = (target(&*ec, &f), NONE);
        for _ in 0..8 {
            if t == NONE || t as usize / 4 >= words {
                break;
            }
            let g = jump_at[t as usize / 4];
            if g == NONE || g as usize == i {
                break;
            }
            let d = target(&*ec, &ec.fixups[g as usize]);
            if d == NONE || d == t {
                break;
            }
            (t, via) = (d, g);
        }
        if via == NONE || t == f.at || (t as i64 - f.at as i64).abs() >= reach {
            continue;
        }
        // The branch takes the last `b`'s target, as a label or an offset.
        let g = ec.fixups[via as usize];
        let at = matches!(g.kind, FixKind::B26At);
        ec.fixups[i].label = g.label;
        ec.fixups[i].kind = match f.kind {
            FixKind::B26 | FixKind::B26At => if at { FixKind::B26At } else { FixKind::B26 },
            FixKind::B19 | FixKind::B19At => if at { FixKind::B19At } else { FixKind::B19 },
            _ => if at { FixKind::B14At } else { FixKind::B14 },
        };
        threaded = true;
    }
    if !threaded {
        return 0;
    }
    // Decide in code order, accounting for each removed jump as we go.
    merges.clear();
    let mut ti = TargetIndex::build(ec);
    for (w, &g) in jump_at.iter().enumerate() {
        let at = 4 * w as u32;
        if g == NONE || !starts_run(&ec.code, at) || ti.branched_to(ec, g as usize, at) {
            continue;
        }
        let old_t = TargetIndex::target_of(ec, ec.fixups[g as usize]);
        ti.retarget(old_t, NONE);
        ec.fixups[g as usize].kind = FixKind::Gone;
        merges.push((at, at + 4, at, at));
    }
    if merges.is_empty() {
        return 0;
    }
    state.clear();
    state.resize(words, 0);
    for m in merges.iter() {
        state[m.0 as usize / 4] = 1;
    }
    remove_code(ec, merges.as_slice(), state.as_slice())
}

/// Block placement on the emitted code. A *run* is the code from one
/// instruction nothing falls into (it follows a `b`, `br`, `ret`, `brk` or
/// a jump table) up to the next: wherever it stands, it is entered by
/// branches only. A run some `b` at the end of another run goes to is
/// placed right after that run, and the `b` is removed:
///
/// ```text
///         cbz x0, 1f                 cbz x0, 1f
///         ...                        ...
///         b 2f                   2:  ldr x0, [x19]
///     1:  ...                        ...
///         ret                        ret
///     2:  ldr x0, [x19]          1:  ...
///         ...                        ret
///         ret
/// ```
/// The first run stays first, and so does a run holding a jump table or
/// one of its targets (a table reaches them by short forward offsets); a
/// run only moves to a jump within `MAX_DIST` of it.
/// Not with long branches (a conditional branch then hops over the `b`
/// after it). Returns the number of bytes removed.
fn chain_runs(ec: &mut EmitCtx, state: &mut Vec<u8>) -> u32 {
    const START: u8 = 1;
    const TABLE: u8 = 2;
    const FIXED: u8 = 4;
    const MOVED: u8 = 8;
    const GONE_W: u8 = 16;
    /// A run moves at most this far (bytes): hot code stays where the
    /// block order put it, away from the cold blocks at the end (without
    /// the limit realworld runs 0.8% more cycles; with 2048, 0.3%).
    const MAX_DIST: i64 = 128;
    let len = ec.code.len();
    let n = len / 4;
    // Keep every branch in reach (1 MiB for B19, 32 KiB when any B14 exists).
    if len % 4 != 0
        || len >= 1 << 20
        || (len >= 1 << 15 && ec.fixups.iter().any(|f| matches!(f.kind, FixKind::B14 | FixKind::B14At)))
    {
        return 0;
    }
    let word = |code: &[u8], i: usize| u32::from_le_bytes(code[4 * i..4 * i + 4].try_into().unwrap());
    let uncond = |w: u32| w & 0xfc00_0000 == 0x1400_0000 || w & 0xffff_fc1f == 0xd61f_0000 || w == RET || w & 0xffe0_001f == 0xd420_0000;
    let dest = |label_off: &[u32], forward: &[u32], f: &Fixup| match f.kind {
        FixKind::Gone => NONE,
        FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label,
        _ => label_off[forward[f.label as usize] as usize],
    };
    // (A call that does not return ends a run like an unconditional
    // branch: `WHIZZLER_NO_DEAD_END_RUNS=1` turns that off.)
    static NO_DEAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dead: &[u32] = if *NO_DEAD.get_or_init(|| std::env::var_os("WHIZZLER_NO_DEAD_END_RUNS").is_some()) || !ec.dead_ends.windows(2).all(|w| w[0] < w[1]) {
        &[]
    } else {
        &ec.dead_ends
    };
    // Some `b` goes to an instruction that follows an unconditional one?
    let any = ec.fixups.iter().any(|f| {
        matches!(f.kind, FixKind::B26 | FixKind::B26At) && {
            let t = dest(&ec.label_off, &ec.forward, f) as usize;
            t >= 4 && t < len && t % 4 == 0 && (uncond(word(&ec.code, t / 4 - 1)) || dead.binary_search(&(t as u32)).is_ok())
        }
    });
    if !any {
        return 0;
    }
    state.clear();
    state.resize(n, 0);
    let is_jt = |k: FixKind| matches!(k, FixKind::Jt32 { .. } | FixKind::Jt8 { .. } | FixKind::Jt16 { .. });
    for f in ec.fixups.iter() {
        if is_jt(f.kind) {
            state[f.at as usize / 4] |= TABLE;
        }
    }
    // Run starts (word indices), in order.
    let mut starts: Vec<u32> = Vec::new();
    let mut ended = true;
    let mut next_dead = 0;
    for (i, word_state) in state.iter_mut().enumerate() {
        if *word_state & TABLE != 0 {
            ended = true;
            continue;
        }
        if ended {
            *word_state |= START;
            starts.push(i as u32);
        }
        while next_dead < dead.len() && (dead[next_dead] as usize) < 4 * (i + 1) {
            next_dead += 1;
        }
        ended = uncond(word(&ec.code, i)) || (next_dead < dead.len() && dead[next_dead] as usize == 4 * (i + 1));
    }
    let nr = starts.len();
    let run_of = |starts: &[u32], i: usize| starts.partition_point(|&s| s as usize <= i) - 1;
    for f in ec.fixups.iter() {
        if is_jt(f.kind) {
            // The table's run and its targets' runs stay.
            state[starts[run_of(&starts, f.at as usize / 4)] as usize] |= FIXED;
            let t = dest(&ec.label_off, &ec.forward, f) as usize;
            if t < len {
                state[starts[run_of(&starts, t / 4)] as usize] |= FIXED;
            }
        }
    }
    // `WHIZZLER_NO_COLD_CHAINS=1`: cold runs keep to `MAX_DIST` too.
    static NO_COLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let cold_far = !*NO_COLD.get_or_init(|| std::env::var_os("WHIZZLER_NO_COLD_CHAINS").is_some());
    let block_cold = &ec.block_cold;
    let is_cold = |at: u32| {
        let b = block_cold.partition_point(|x| x.0 <= at);
        b > 0 && block_cold[b - 1].1 & BLK_COLD != 0
    };
    // Chains: `succ[k]` is the run placed after run `k`; `parent` (union
    // find) keeps them free of cycles.
    let mut parent: Vec<u32> = (0..nr as u32).collect();
    let mut succ: Vec<u32> = vec![NONE; nr];
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    let mut chained = 0u32;
    for i in 0..ec.fixups.len() {
        let f = ec.fixups[i];
        if !matches!(f.kind, FixKind::B26 | FixKind::B26At) {
            continue;
        }
        let a = f.at as usize / 4;
        let t = dest(&ec.label_off, &ec.forward, &f) as usize;
        if word(&ec.code, a) & 0xfc00_0000 != 0x1400_0000 || t >= len || t % 4 != 0 {
            continue;
        }
        let ti = t / 4;
        if ti == 0 || state[ti] & START == 0 || state[ti] & (FIXED | MOVED) != 0 {
            continue;
        }
        // (Cold code to cold code: any distance.)
        if (t as i64 - f.at as i64).abs() > MAX_DIST && !(cold_far && is_cold(f.at) && is_cold(t as u32)) {
            continue;
        }
        let (k, r) = (run_of(&starts, a), run_of(&starts, ti));
        let k_end = if k + 1 < nr { starts[k + 1] as usize } else { n };
        if a + 1 != k_end || succ[k] != NONE {
            continue;
        }
        let (pk, pr) = (find(&mut parent, k as u32), find(&mut parent, r as u32));
        if pk == pr {
            continue;
        }
        parent[pr as usize] = pk;
        succ[k] = r as u32;
        state[ti] |= MOVED;
        state[a] |= GONE_W;
        ec.fixups[i].kind = FixKind::Gone;
        chained += 1;
    }
    if chained == 0 {
        return 0;
    }
    // The new code, and where each old word went (a removed `b`: where the
    // run it went to now starts).
    let mut newpos: Vec<u32> = vec![0; n + 1];
    let mut out: Vec<u8> = Vec::with_capacity(len);
    for h in 0..nr {
        if state[starts[h] as usize] & MOVED != 0 {
            continue;
        }
        let mut r = h;
        loop {
            let (s, e) = (starts[r] as usize, if r + 1 < nr { starts[r + 1] as usize } else { n });
            for i in s..e {
                newpos[i] = out.len() as u32;
                if state[i] & GONE_W == 0 {
                    out.extend_from_slice(&ec.code[4 * i..4 * i + 4]);
                }
            }
            if succ[r] == NONE {
                break;
            }
            r = succ[r] as usize;
        }
    }
    newpos[n] = out.len() as u32;
    debug_assert_eq!(out.len() as u32, len as u32 - 4 * chained);
    let map = |p: u32| match newpos.get(p as usize / 4) {
        Some(&q) => q + p % 4,
        None => p - len as u32 + newpos[n],
    };
    for l in ec.label_off.iter_mut() {
        if *l != NONE {
            *l = map(*l);
        }
    }
    for f in ec.fixups.iter_mut() {
        match &mut f.kind {
            FixKind::Gone => continue,
            FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label = map(f.label),
            FixKind::Jt32 { base } | FixKind::Jt8 { base, .. } | FixKind::Jt16 { base, .. } => *base = map(*base),
            _ => {}
        }
        f.at = map(f.at);
    }
    for r in ec.relocs.iter_mut() {
        r.offset = map(r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        f.0 = map(f.0);
    }
    for c in ec.call_sites.iter_mut() {
        if c.0 != NONE {
            c.0 = map(c.0);
        }
    }
    for l in ec.lines.iter_mut() {
        l.0 = map(l.0);
    }
    for pos in &mut ec.win_epilogues {
        *pos = map(*pos);
    }
    for b in ec.block_cold.iter_mut() {
        b.0 = map(b.0);
    }
    ec.block_cold.sort_by_key(|b| b.0);
    ec.code = out;
    4 * chained
}

/// NZCV that makes each condition true (its inverse: false).
const NZCV_TRUE: [u32; 14] = [4, 0, 2, 0, 8, 0, 1, 0, 2, 0, 0, 8, 0, 4];

/// `WHIZZLER_NO_CCMP_GUARD=1`: no conditional compare for the loop guards
/// [`fuse_ccmp`] and [`fuse_ccmp_guards`] find beyond two branches around
/// a compare (a guard ending in a `b`, a guard in its own block).
fn ccmp_guards() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("WHIZZLER_NO_CCMP_GUARD").is_ok_and(|v| v != "0"))
}

/// The `ccmp` / `ccmn` (condition and NZCV zero) that compares what `w`
/// does: a `cmp` / `cmn` of two registers, or of a register and a constant
/// below 32.
fn ccmp_of(w: u32) -> Option<u32> {
    let (sf, rn) = (w & 0x8000_0000, w & 0x3e0);
    if w & 0x7fe0_fc1f == 0x6b00_001f {
        Some(0x7a40_0000 | sf | (w & 0x1f_0000) | rn)
    } else if w & 0x7fe0_fc1f == 0x2b00_001f {
        Some(0x3a40_0000 | sf | (w & 0x1f_0000) | rn)
    } else if (w & 0x7fc0_001f == 0x7100_001f || w & 0x7fc0_001f == 0x3100_001f) && (w >> 10) & 0xfff < 32 && rn != 0x3e0 {
        Some((if w & 0x4000_0000 != 0 { 0x7a40_0800 } else { 0x3a40_0800 }) | sf | ((w >> 10) & 0x1f) << 16 | rn)
    } else {
        None
    }
}

/// The code at `at` sets the flags before anything reads them: it does not
/// rely on the NZCV it is entered with. Straight-line code, and both ways
/// of a `cbz` / `tbz` and the way of a `b` that `jump` knows the target
/// of (NONE: out of the function, a tail call), for 64 instructions in
/// all; another branch, an instruction not known here or the end of the
/// code says no. A call `jump` knows to be one (a `bl` with a call
/// relocation: NONE), a trap, and a return when `ret_leaves` say yes
/// (NZCV does not survive a call). Any other `bl` (local code, which may
/// read the flags) and every `blr` say no. `ret_leaves`: no `bl` or raw
/// `blr` in the code calls local code ([`calls_local_code`]), so a `ret`
/// leaves the function; otherwise it may go back to local code after such
/// a call, which may read the flags.
fn flags_dead_at(code: &[u8], at: u32, ret_leaves: bool, jump: impl Fn(u32) -> Option<u32>) -> bool {
    fn dead(code: &[u8], mut p: u32, ret_leaves: bool, jump: &dyn Fn(u32) -> Option<u32>, budget: &mut u32) -> bool {
        loop {
            if *budget == 0 {
                return false;
            }
            *budget -= 1;
            let Some(w) = word_at(code, p) else { return false };
            if w & 0xfc00_0000 == 0x9400_0000 {
                // bl: a call only with a call relocation.
                return jump(p) == Some(NONE);
            }
            if w & 0xffff_fc1f == 0xd63f_0000 {
                // blr: not known to be a call.
                return false;
            }
            if w & 0xffff_fc1f == 0xd65f_0000 {
                // ret: out of the function, or back after a local `bl`.
                return ret_leaves;
            }
            if w & 0xffe0_001f == 0xd420_0000 {
                // brk
                return true;
            }
            if w & 0xfc00_0000 == 0x1400_0000 {
                // b
                match jump(p) {
                    Some(NONE) => return true,
                    Some(t) if t != p => {
                        p = t;
                        continue;
                    }
                    _ => return false,
                }
            }
            if w & 0x7e00_0000 == 0x3400_0000 || w & 0x7e00_0000 == 0x3600_0000 {
                // cbz / cbnz / tbz / tbnz: both ways.
                match jump(p) {
                    Some(t) if t != p && t != NONE && dead(code, t, ret_leaves, jump, budget) => {
                        p += 4;
                        continue;
                    }
                    _ => return false,
                }
            }
            p += 4;
            if w & 0x0a00_0000 == 0x0800_0000 {
                // Loads and stores.
                continue;
            }
            if w & 0x1c00_0000 == 0x1000_0000 {
                // Data processing, immediate: adds / subs and ands set the
                // flags, nothing reads them.
                if (w & 0x1f80_0000 == 0x1100_0000 && w & 0x2000_0000 != 0) || (w & 0x1f80_0000 == 0x1200_0000 && w >> 29 & 3 == 3) {
                    return true;
                }
                continue;
            }
            if w & 0x1f00_0000 == 0x0a00_0000 {
                // Logical, shifted register: ands / bics set the flags.
                if w >> 29 & 3 == 3 {
                    return true;
                }
                continue;
            }
            if w & 0x1f00_0000 == 0x0b00_0000 {
                // Add / subtract, shifted or extended register.
                if w & 0x2000_0000 != 0 {
                    return true;
                }
                continue;
            }
            // One and two sources (`udiv`, `lsl`, `rbit`...), three sources
            // (`madd`...). Not the ones that read the flags: `adc` / `sbc`,
            // `ccmp`, `csel` and the like.
            if w & 0x1fe0_0000 == 0x1ac0_0000 || w & 0x1f00_0000 == 0x1b00_0000 {
                continue;
            }
            // Vector and other SIMD instructions, not scalar floating point
            // (`fcmp`, `fccmp`, `fcsel`) nor branches, system instructions.
            if w & 0x0e00_0000 == 0x0e00_0000 && w & 0x5f20_0000 != 0x1e20_0000 {
                continue;
            }
            if w & 0xffff_f01f == 0xd503_201f {
                // nop and the other hints.
                continue;
            }
            return false;
        }
    }
    dead(code, at, ret_leaves, &jump, &mut 64)
}

/// The "unconditional branch (register)" group: `br`, `blr`, `ret`, their
/// pointer-authenticated forms (`braa`, `blraaz`, `retab`...), `eret`. Any
/// of them may enter local code, or set up a `ret` that goes back into it.
fn is_branch_reg(w: u32) -> bool {
    w & 0xfe00_0000 == 0xd600_0000
}

/// Some `bl` in the code that `jump` does not know to be a call (NONE), or
/// a branch to a register that whizzler did not emit as a call
/// (`raw_branch_reg`, from `MInst::Raw`): a call of local code, whose `ret`
/// goes back into this code.
fn calls_local_code(code: &[u8], raw_branch_reg: bool, jump: impl Fn(u32) -> Option<u32>) -> bool {
    raw_branch_reg
        || code
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .any(|(i, b)| u32::from_le_bytes(*b) & 0xfc00_0000 == 0x9400_0000 && jump(4 * i as u32) != Some(NONE))
}

/// Two conditional branches around a compare of registers (or of a
/// register and a constant below 32), where both go to one block or the
/// first one skips the second: the compare is conditional, and the first
/// branch goes.
///
/// ```text
///     b.eq L                         ccmp x1, x2, #0, ne   (lo if eq)
///     cmp x1, x2              =>     b.lo L
///     b.lo L
///
///     b.eq 1f                        ccmp x1, #5, #2, ne   (hs if eq)
///     cmp x1, #5              =>     b.lo L
///     b.lo L                     1:
/// 1:
/// ```
/// The block the first branch goes to is now entered with the NZCV of
/// the `ccmp` on that way: its code must set the flags before it reads
/// them ([`flags_dead_at`]). Nothing else leads to the compare or to the
/// second branch.
///
/// With `guards`, also a loop guard whose second branch goes back and
/// whose first one leaves the loop where a `b` after the second one goes:
/// as if the first one skipped the second (the code there must set the
/// flags before it reads them, [`flags_dead_at`]: it is now entered with
/// the NZCV of the `ccmp` on that way):
///
/// ```text
///     b.eq X                         ccmp x1, x2, #0, ne   (lo if eq)
///     cmp x1, x2              =>     b.lo 1b
///     b.lo 1b                        b X
///     b X
/// ```
/// The loop runs one instruction fewer per turn. Returns the number of
/// bytes removed.
fn fuse_ccmp(ec: &mut EmitCtx, merges: &mut Vec<(u32, u32, u32, u32)>, state: &mut Vec<u8>, guards: bool) -> u32 {
    let word = |code: &[u8], at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
    merges.clear();
    let mut ready = false;
    // Whether a `ret` leaves the function ([`calls_local_code`]).
    let mut ret_leaves: Option<bool> = None;
    let mut fix_at: Vec<u32> = Vec::new();
    // The offsets of the relocations (a `b` with one is a tail call).
    let mut relocs: Vec<u32> = Vec::new();
    for i in 0..ec.fixups.len() {
        let j = ec.fixups[i];
        if !matches!(j.kind, FixKind::B19 | FixKind::B19At) || j.at < 8 {
            continue;
        }
        let cat = j.at - 8;
        let (wc, wj) = (word(&ec.code, cat), word(&ec.code, j.at));
        let (c1, c2) = (wc & 15, wj & 15);
        if wc & 0xff00_0010 != 0x5400_0000 || wj & 0xff00_0010 != 0x5400_0000 || c1 >= 14 || c2 >= 14 {
            continue;
        }
        let Some(cc) = ccmp_of(word(&ec.code, cat + 4)) else { continue };
        if !ready {
            // 3: carries a fixup or a relocation, 4: something leads here.
            ready = true;
            state.clear();
            state.resize(ec.code.len() / 4, 0);
            fix_at.resize(ec.code.len() / 4, NONE);
            for (q, f) in ec.fixups.iter().enumerate() {
                if matches!(f.kind, FixKind::B19 | FixKind::B19At | FixKind::B14 | FixKind::B14At | FixKind::B26 | FixKind::B26At) {
                    fix_at[f.at as usize / 4] = q as u32;
                }
            }
            for f in ec.fixups.iter() {
                if matches!(f.kind, FixKind::Gone) {
                    continue;
                }
                state[f.at as usize / 4] |= 3;
                let t = match f.kind {
                    FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label,
                    _ => ec.label_off[ec.forward[f.label as usize] as usize],
                };
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
            for r in ec.relocs.iter() {
                state[r.offset as usize / 4] |= 3;
                if r.kind == RelocKind::Arm64Call26 {
                    relocs.push(r.offset);
                }
            }
            relocs.sort_unstable();
            for &(_, pad, _) in ec.call_sites.iter() {
                let t = ec.label_off[ec.forward[pad as usize] as usize];
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
        }
        let ci = fix_at[cat as usize / 4];
        if ci == NONE || !matches!(ec.fixups[ci as usize].kind, FixKind::B19 | FixKind::B19At) {
            continue;
        }
        let c = ec.fixups[ci as usize];
        let (Some(tc), Some(tj)) = (c.target(ec), j.target(ec)) else { continue };
        if tc == NONE || tj == NONE {
            continue;
        }
        // The `b` after the second branch, to where the first one goes.
        let exit_jump = || {
            let b = *fix_at.get(j.at as usize / 4 + 1)?;
            let f = *ec.fixups.get(b as usize)?;
            (matches!(f.kind, FixKind::B26 | FixKind::B26At) && word(&ec.code, f.at) & 0xfc00_0000 == 0x1400_0000).then(|| f.target(ec))?
        };
        // Where a `b` goes, for `flags_dead_at` (NONE: a tail call, or a
        // `bl` that is a call).
        let jump = |p: u32| match *fix_at.get(p as usize / 4)? {
            NONE => relocs.binary_search(&p).is_ok().then_some(NONE),
            q => ec.fixups.get(q as usize)?.target(ec),
        };
        let nzcv = if tc == tj {
            NZCV_TRUE[c2 as usize]
        } else if tc == j.at + 4 || (guards && tj <= cat && exit_jump() == Some(tc)) {
            NZCV_TRUE[(c2 ^ 1) as usize]
        } else {
            continue;
        };
        // When the first condition holds, the code at `tc` is entered with
        // the made-up NZCV: it must set the flags before it reads them.
        if state[c.at as usize / 4 + 1] != 0 || state[j.at as usize / 4] & 4 != 0 {
            continue;
        }
        let leaves = *ret_leaves.get_or_insert_with(|| !calls_local_code(&ec.code, ec.raw_branch_reg, jump));
        if !flags_dead_at(&ec.code, tc, leaves, jump) {
            continue;
        }
        let new = cc | (c1 ^ 1) << 12 | nzcv;
        ec.code[c.at as usize + 4..c.at as usize + 8].copy_from_slice(&new.to_le_bytes());
        ec.fixups[ci as usize].kind = FixKind::Gone;
        merges.push((c.at, c.at + 4, c.at, c.at));
    }
    if merges.is_empty() {
        return 0;
    }
    // (By position: the fixups are no longer in the order of the code.)
    merges.sort_unstable();
    for s in state.iter_mut() {
        *s = 0;
    }
    for m in merges.iter() {
        state[m.0 as usize / 4] = 1;
    }
    remove_code(ec, merges, state)
}

/// A loop guard in a block of its own, a compare of registers and a
/// branch out of the loop, that only the loop's latch branches to and
/// that falls into the loop body: its compare is conditional at the latch,
/// which branches back itself.
///
/// ```text
///         b 2f
///     1:  cmp x1, x0             2:  ldr w9, [x0, #32]!
///         b.eq X                     cmp w9, #5
///     2:  ldr w9, [x0, #32]!  =>     ccmp x1, x0, #4, eq   (eq if ne)
///         cmp w9, #5                 b.ne 2b
///         b.eq 1b                    b X
///         b X
/// ```
/// When the latch's condition holds the guard's compare decides, as
/// before; when it does not, the flags make the guard's condition true and
/// the loop is left where the latch's `b` went (the guard's branch goes
/// there too). The guard's registers are the ones at the latch: the
/// latch's branch is its only way in (nothing else branches to the guard
/// or to its branch, nothing falls into it), and no code runs between.
/// The exit is where the `b` after the latch goes (the only way to that
/// `b`, which stays after the new branch) or the code after the latch.
/// The exit is entered with the flags the `ccmp` sets where it was
/// with the latch's: its code must not read them ([`flags_dead_at`]). The
/// loop is entered by a `b` over the guard, the only branch to its body:
/// it now goes to the next instruction and goes too. The loop runs one
/// instruction fewer per turn (`cmp` and two branches become a `ccmp`
/// and one), as many as before when it is left on the first test (the
/// `b` in for the `ccmp`), and the code is two instructions shorter. One
/// pass over the code. Returns the number of bytes removed.
fn fuse_ccmp_guards(ec: &mut EmitCtx, state: &mut Vec<u8>) -> u32 {
    const DROP: u8 = 1;
    const LATCH: u8 = 2;
    const KEEP: u8 = 3;
    let len = ec.code.len();
    let n = len / 4;
    if len % 4 != 0 {
        return 0;
    }
    let word = |code: &[u8], at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
    let is_bcond = |w: u32| w & 0xff00_0010 == 0x5400_0000 && w & 15 < 14;
    let is_b = |w: u32| w & 0xfc00_0000 == 0x1400_0000;
    // A conditional branch back: some latch?
    let any = ec.fixups.iter().any(|f| {
        matches!(f.kind, FixKind::B19 | FixKind::B19At)
            && f.at as usize + 8 <= len
            && is_bcond(word(&ec.code, f.at))
            && f.target(ec).is_some_and(|t| t < f.at)
    });
    if !any {
        return 0;
    }
    // The fixup of the branch at each word, and how many ways lead to
    // each word (2: two or more, or a landing pad).
    let mut fix_at: Vec<u32> = vec![NONE; n];
    let mut ways: Vec<u8> = vec![0; n + 1];
    for (q, f) in ec.fixups.iter().enumerate() {
        let Some(t) = f.target(ec) else { continue };
        if matches!(f.kind, FixKind::B19 | FixKind::B19At | FixKind::B14 | FixKind::B14At | FixKind::B26 | FixKind::B26At) {
            fix_at[f.at as usize / 4] = q as u32;
        }
        if t != NONE && (t as usize) < len {
            let w = &mut ways[t as usize / 4];
            *w = (*w + 1).min(2);
        }
    }
    for &(_, pad, _) in ec.call_sites.iter() {
        let t = ec.label_off[ec.forward[pad as usize] as usize];
        if t != NONE && (t as usize) < len {
            ways[t as usize / 4] = 2;
        }
    }
    // The offsets of the relocations (a `b` with one is a tail call).
    let mut relocs: Vec<u32> = ec.relocs.iter().filter(|r| r.kind == RelocKind::Arm64Call26).map(|r| r.offset).collect();
    relocs.sort_unstable();
    let follow = |p: u32| match *fix_at.get(p as usize / 4)? {
        NONE => relocs.binary_search(&p).is_ok().then_some(NONE),
        q => ec.fixups.get(q as usize)?.target(ec),
    };
    // Whether a `ret` leaves the function ([`calls_local_code`]).
    let ret_leaves = !calls_local_code(&ec.code, ec.raw_branch_reg, follow);
    state.clear();
    state.resize(n, 0);
    // (latch word, the fixup of its branch, where the loop body starts,
    // the new branch, the `ccmp`), and the fixups that go.
    let mut sites: Vec<(u32, u32, u32, u32, u32)> = Vec::new();
    let mut gone: Vec<u32> = Vec::new();
    for i in 0..ec.fixups.len() {
        let l = ec.fixups[i];
        if !matches!(l.kind, FixKind::B19 | FixKind::B19At) || l.at as usize + 8 > len {
            continue;
        }
        let (a, wl) = (l.at, word(&ec.code, l.at));
        let (ai, bi) = (a as usize / 4, a as usize / 4 + 1);
        if !is_bcond(wl) || state[ai] != 0 {
            continue;
        }
        // The loop's exit: where the `b` after the latch goes, or the
        // code after it.
        let xf = fix_at[bi];
        let jump = xf != NONE && is_b(word(&ec.code, a + 4)) && matches!(ec.fixups[xf as usize].kind, FixKind::B26 | FixKind::B26At);
        let exit = if jump {
            if ways[bi] != 0 || state[bi] != 0 {
                continue;
            }
            match ec.fixups[xf as usize].target(ec) {
                Some(t) => t,
                None => continue,
            }
        } else {
            a + 4
        };
        let Some(guard) = l.target(ec) else { continue };
        if exit == NONE || guard == NONE {
            continue;
        }
        // The guard: `cmp; b.cond exit`, before the loop body, which
        // reaches the latch.
        let body = guard as usize + 8;
        if guard % 4 != 0 || body > a as usize || exit as usize == body || exit == guard {
            continue;
        }
        let (gi, gbi) = (guard as usize / 4, guard as usize / 4 + 1);
        if ways[gi] != 1 || ways[gbi] != 0 || state[gi] != 0 || state[gbi] != 0 || !starts_run(&ec.code, guard) {
            continue;
        }
        let Some(cc) = ccmp_of(word(&ec.code, guard)) else { continue };
        let wg = word(&ec.code, guard + 4);
        let gf = fix_at[gbi];
        if !is_bcond(wg) || gf == NONE || ec.fixups[gf as usize].target(ec) != Some(exit) || !flags_dead_at(&ec.code, exit, ret_leaves, follow) {
            continue;
        }
        // The way into the loop: a `b` over the guard to the loop body,
        // the only branch there (not the `b` of a long conditional branch).
        // It goes, so that a loop left on its first test runs as many
        // instructions as before (the `ccmp` and the new branch for the
        // latch's branch and that `b`), and one fewer on each turn.
        if gi < 2 || state[gi - 1] != 0 || fix_at[gi - 1] == NONE || ways[body / 4] != 1 {
            continue;
        }
        let jf = fix_at[gi - 1];
        let j = ec.fixups[jf as usize];
        if !is_b(word(&ec.code, guard - 4)) || is_long_branch_skip(word(&ec.code, guard - 8)) || !matches!(j.kind, FixKind::B26 | FixKind::B26At) || j.target(ec) != Some(body as u32) {
            continue;
        }
        let (c1, c2) = (wl & 15, wg & 15);
        sites.push((a, i as u32, body as u32, 0x5400_0000 | (c2 ^ 1), cc | c1 << 12 | NZCV_TRUE[c2 as usize]));
        state[ai] = LATCH;
        if jump {
            state[bi] = KEEP;
        }
        state[gi] = DROP;
        state[gbi] = DROP;
        state[gi - 1] = DROP;
        gone.extend([gf, jf]);
    }
    if sites.is_empty() {
        return 0;
    }
    sites.sort_unstable();
    // The new code, and where each word went (a dropped one: where the
    // next one went).
    let mut newpos: Vec<u32> = vec![0; n + 1];
    let mut out: Vec<u8> = Vec::with_capacity(len + 4 * sites.len());
    let mut next = 0;
    for i in 0..n {
        newpos[i] = out.len() as u32;
        match state[i] {
            DROP => {}
            LATCH => {
                let (_, _, _, br, cc) = sites[next];
                next += 1;
                out.extend_from_slice(&cc.to_le_bytes());
                out.extend_from_slice(&br.to_le_bytes());
            }
            _ => out.extend_from_slice(&ec.code[4 * i..4 * i + 4]),
        }
    }
    newpos[n] = out.len() as u32;
    // (A position past the end, as a block placed after the code that is
    // gone, moves with the end.)
    let map = |p: u32| match newpos.get(p as usize / 4) {
        Some(&q) => q + p % 4,
        None => p - len as u32 + newpos[n],
    };
    for l in ec.label_off.iter_mut() {
        if *l != NONE {
            *l = map(*l);
        }
    }
    for &g in gone.iter() {
        ec.fixups[g as usize].kind = FixKind::Gone;
    }
    for f in ec.fixups.iter_mut() {
        match &mut f.kind {
            FixKind::Gone => continue,
            FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label = map(f.label),
            FixKind::Jt32 { base } | FixKind::Jt8 { base, .. } | FixKind::Jt16 { base, .. } => *base = map(*base),
            _ => {}
        }
        f.at = map(f.at);
    }
    // The latch's branch is now the new one, to the loop body.
    for &(a, i, body, _, _) in sites.iter() {
        let f = &mut ec.fixups[i as usize];
        f.at = map(a) + 4;
        f.label = map(body);
        f.kind = FixKind::B19At;
    }
    for r in ec.relocs.iter_mut() {
        r.offset = map(r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        f.0 = map(f.0);
    }
    ec.value_pool.shift_positions(map);
    for c in ec.call_sites.iter_mut() {
        if c.0 != NONE {
            c.0 = map(c.0);
        }
    }
    // (The row of a dropped word is the row of the word after it.)
    for l in ec.lines.iter_mut() {
        l.0 = map(l.0);
    }
    for pos in &mut ec.win_epilogues {
        *pos = map(*pos);
    }
    for d in ec.dead_ends.iter_mut() {
        *d = map(*d);
    }
    for b in ec.block_cold.iter_mut() {
        b.0 = map(b.0);
    }
    let removed = (len - out.len()) as u32;
    ec.code = out;
    removed
}

/// Pre-index accesses on the emitted code, for the pairs that only stand
/// next to each other now (the increment is the tail of a block, shared by
/// `merge_jump_tails`, that falls into the access):
///
/// ```text
///     add x9, x9, #32
///     ldr w11, [x9]          =>    ldr w11, [x9, #32]!
/// ```
/// when no branch, table or landing pad leads to the access itself.
/// Returns the number of bytes removed.
fn fuse_pre_index(ec: &mut EmitCtx, merges: &mut Vec<(u32, u32, u32, u32)>, state: &mut Vec<u8>) -> u32 {
    let word = |code: &[u8], at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    merges.clear();
    let mut ready = false;
    let mut at = 0;
    while at + 8 <= ec.code.len() {
        let a = word(&ec.code, at);
        at += 4;
        // add / sub xN, xN, #k (64-bit, unshifted, no flags)
        if a & 0xbfc0_0000 != 0x9100_0000 {
            continue;
        }
        let (rn, k) = (a & 31, (a >> 10 & 0xfff) as i32);
        let k = if a & 0x4000_0000 == 0 { k } else { -k };
        if a >> 5 & 31 != rn || rn == 31 || k == 0 {
            continue;
        }
        let Some(w) = pre_index_word(word(&ec.code, at), rn, k) else { continue };
        if !ready {
            // 3: carries a fixup or a relocation (its immediate is not
            // final), 4: something leads here, 7: both.
            ready = true;
            state.clear();
            state.resize(ec.code.len() / 4, 0);
            for f in ec.fixups.iter() {
                if matches!(f.kind, FixKind::Gone) {
                    continue;
                }
                state[f.at as usize / 4] |= 3;
                let t = match f.kind {
                    FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label,
                    _ => ec.label_off[ec.forward[f.label as usize] as usize],
                };
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
            for r in ec.relocs.iter() {
                state[r.offset as usize / 4] |= 3;
            }
            for &(_, pad, _) in ec.call_sites.iter() {
                let t = ec.label_off[ec.forward[pad as usize] as usize];
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
        }
        if state[at / 4 - 1] & 3 != 0 || state[at / 4] != 0 {
            continue;
        }
        ec.code[at..at + 4].copy_from_slice(&w.to_le_bytes());
        let p = at as u32 - 4;
        merges.push((p, p + 4, p, p));
        at += 4;
    }
    if merges.is_empty() {
        return 0;
    }
    for s in state.iter_mut() {
        *s = 0;
    }
    for m in merges.iter() {
        state[m.0 as usize / 4] = 1;
    }
    remove_code(ec, merges, state)
}

/// The access `w` at `[x<rn>]`, of one register or two, which also adds `k`
/// to its base first. An integer register it moves is not the base.
fn pre_index_word(w: u32, rn: u32, k: i32) -> Option<u32> {
    if w >> 5 & 31 != rn { return None; }
    let fpr = w & 1 << 26 != 0;
    let free = |r: u32| fpr || r & 31 != rn;
    // ldr / str rt, [xN] (unsigned offset 0), not a prefetch
    if w & 0x3b00_0000 == 0x3900_0000 && w >> 10 & 0xfff == 0 {
        return ((-256..256).contains(&k) && free(w) && (fpr || w & 0xffc0_0000 != 0xf980_0000))
            .then(|| enc_ldst_simm9(w & !0x003f_fc00, 0, 0, k) | 0xc00);
    }
    // ldp / stp rt, rt2, [xN] (signed offset 0)
    if w & 0x3bbf_8000 != 0x2900_0000 || !free(w) || !free(w >> 10) { return None; }
    let load = w & 1 << 22 != 0;
    let size = match (w >> 30, fpr) {
        (0, _) => 4,
        (1, true) => 8,
        (1, false) if load => 4, // ldpsw
        (2, false) => 8,
        (2, true) => 16,
        _ => return None,
    };
    pair_fits(i64::from(k), size).then(|| w | 1 << 23 | ((k / size as i32) as u32 & 0x7f) << 15)
}

/// Tail merging can make every entry of a jump table lead to the same
/// instruction. Keep any preceding bounds guard, but replace the table's
/// address/load/add/indirect-branch sequence with one direct branch.
fn fold_uniform_jump_tables(ec: &mut EmitCtx) -> u32 {
    let mut cuts = Vec::new();
    let mut branches = Vec::new();
    let mut k = 0;
    while k < ec.fixups.len() {
        let Some((base, width)) = ec.fixups[k].kind.table_entry() else { k += 1; continue };
        let first = k;
        let label = ec.fixups[k].label;
        let target = ec.label_off[ec.forward[label as usize] as usize];
        let mut same = target != NONE;
        while k < ec.fixups.len() && ec.fixups[k].kind.table_entry() == Some((base, width)) {
            same &= ec.label_off[ec.forward[ec.fixups[k].label as usize] as usize] == target;
            k += 1;
        }
        if !same || base < 16 { continue; }
        let end = align_up(ec.fixups[k - 1].at + width, 4);
        let start = base - 12;
        // The table and the three instructions following ADR have no
        // independently reachable labels. Be conservative if that changes.
        if ec.label_off.iter().any(|&p| start <= p && p < end) { continue; }
        let adr = base - 16;
        let w = u32::from_le_bytes(ec.code[adr as usize..adr as usize + 4].try_into().unwrap());
        if w != enc_adr(16, 16) { continue; }
        ec.code[adr as usize..adr as usize + 4].copy_from_slice(&enc_b(0).to_le_bytes());
        for fx in &mut ec.fixups[first..k] { fx.kind = FixKind::Gone; }
        branches.push(Fixup { at: adr, label, kind: FixKind::B26, src: NONE });
        cuts.push((start, end, start, start));
    }
    if cuts.is_empty() { return 0; }
    cuts.sort_unstable();
    let mut state = vec![0; ec.code.len() / 4];
    for &(start, end, _, _) in &cuts { state[start as usize / 4..end as usize / 4].fill(1); }
    ec.fixups.extend(branches);
    remove_code(ec, &cuts, &state);
    3 * cuts.len() as u32
}

/// Three to five in-range jump-table indices fit a compact bit-test decision
/// tree that never exceeds the dispatch and table bytes, removing an indirect
/// branch and inline table load. In hot non-leaf functions, only fold compact
/// trees (`<= 3` instructions) so hot multi-way indirect branches keep their
/// single-branch predictor behavior.
fn fold_small_jump_tables(ec: &mut EmitCtx, leaf: bool, num_insts: &mut u32) {
    use smallvec::SmallVec;

    let mut cuts = Vec::new();
    let mut branches = Vec::new();
    let mut entries = None;
    let mut k = 0;
    while k < ec.fixups.len() {
        let Some((base, width)) = ec.fixups[k].kind.table_entry() else { k += 1; continue };
        let first = k;
        while k < ec.fixups.len() && ec.fixups[k].kind.table_entry() == Some((base, width)) { k += 1; }
        let n = k - first;
        if !(3..=5).contains(&n) { continue; }
        let Some((idx, _)) = jump_table_index(&ec.code, base, width) else { continue };
        let table = &ec.fixups[first..k];
        let adr = base - 16;
        let end = align_up(base + n as u32 * width, 4);
        if table.iter().enumerate().any(|(i, fx)| fx.at != base + i as u32 * width) { continue; }
        let entries = entries.get_or_insert_with(|| {
            let mut incoming = ec.label_off.clone();
            incoming.extend(ec.fixups.iter().filter_map(|&f| f.target(ec)));
            incoming.sort_unstable();
            incoming
        });
        if entries.get(entries.partition_point(|&p| p <= adr)).is_some_and(|&p| p < end) { continue; }

        let targets: SmallVec<[u32; 5]> = table.iter().map(|&f| f.target(ec).unwrap()).collect();
        let mut code = SmallVec::<[(u32, u32, FixKind); 6]>::new();
        let test = |bit, set, t| (enc_tbz(set, idx, bit, 0), t, FixKind::B14At);
        if n == 3 {
            let (t0, t1, t2) = (targets[0], targets[1], targets[2]);
            if t0 == t1 {
                if t2 == end {
                    code.push(test(1, false, t0));
                } else {
                    code.push(test(1, true, t2));
                    if t0 != end {
                        code.push((enc_b(0), t0, FixKind::B26At));
                    }
                }
            } else {
                code.push(test(1, true, t2));
                if t1 == end {
                    code.push(test(0, false, t0));
                } else {
                    code.push(test(0, true, t1));
                    if t0 != end {
                        code.push((enc_b(0), t0, FixKind::B26At));
                    }
                }
            }
        } else {
            if n == 5 { code.push(test(2, true, targets[4])); }
            let swap = targets[..2].contains(&end);
            let (first_pair, last_pair) = if swap { (2, 0) } else { (0, 2) };
            let (f0, f1) = (targets[first_pair], targets[first_pair + 1]);
            let split = code.len();
            code.push(test(1, !swap, end));
            if f0 == f1 {
                code.push((enc_b(0), f0, FixKind::B26At));
            } else {
                code.push(test(0, true, f1));
                code.push((enc_b(0), f0, FixKind::B26At));
            }
            let last_pair_start = code.len();
            let (even, odd) = (targets[last_pair], targets[last_pair + 1]);
            if even == odd {
                if even != end {
                    code.push((enc_b(0), even, FixKind::B26At));
                }
            } else if odd == end {
                code.push(test(0, false, even));
            } else {
                code.push(test(0, true, odd));
                if even != end { code.push((enc_b(0), even, FixKind::B26At)); }
            }
            // If the last pair emits nothing, target the original table end
            // so the branch follows the next block through code compaction.
            if last_pair_start < code.len() {
                code[split].1 = adr + 4 * last_pair_start as u32;
            }
        }
        let is_cold = {
            let b = ec.block_cold.partition_point(|x| x.0 <= adr);
            b > 0 && ec.block_cold[b - 1].1 & BLK_COLD != 0
        };
        if !leaf && !is_cold && code.len() > 3 { continue; }
        let start = adr + 4 * code.len() as u32;
        if start > end { continue; }
        let fits = code.iter().enumerate().all(|(i, &(w, target, _))| {
            target != NONE && patch_branch(w, i64::from(target) - i64::from(adr + 4 * i as u32)).is_some()
        });
        if !fits { continue; }
        for fx in &mut ec.fixups[first..k] { fx.kind = FixKind::Gone; }
        for (i, &(w, label, kind)) in code.iter().enumerate() {
            let at = adr + 4 * i as u32;
            ec.code[at as usize..at as usize + 4].copy_from_slice(&w.to_le_bytes());
            branches.push(Fixup { at, label, kind, src: NONE });
        }
        *num_insts = (*num_insts as i64 + code.len() as i64 - 4) as u32;
        if start < end { cuts.push((start, end, start, start)); }
    }
    ec.fixups.extend(branches);
    if cuts.is_empty() { return; }
    cuts.sort_unstable();
    let mut state = vec![0; ec.code.len() / 4];
    for &(start, end, _, _) in &cuts { state[start as usize / 4..end as usize / 4].fill(1); }
    remove_code(ec, &cuts, &state);
}

/// Remove zero-distance unconditional branches (`b +4`) exposed after
/// post-emission jump-table folding passes delete intervening code.
fn remove_fallthrough_jumps(ec: &mut EmitCtx) -> u32 {
    let mut cuts = Vec::new();
    for i in 0..ec.fixups.len() {
        let fx = ec.fixups[i];
        if !matches!(fx.kind, FixKind::B26 | FixKind::B26At) || word_at(&ec.code, fx.at) != Some(enc_b(0)) {
            continue;
        }
        if fx.target(ec) != Some(fx.at + 4) {
            continue;
        }
        if fx.at >= 4 && is_long_branch_skip(word_at(&ec.code, fx.at - 4).unwrap()) {
            continue;
        }
        ec.fixups[i].kind = FixKind::Gone;
        cuts.push((fx.at, fx.at + 4, fx.at, fx.at));
    }
    if cuts.is_empty() {
        return 0;
    }
    cuts.sort_unstable();
    let mut state = vec![0; ec.code.len() / 4];
    for &(at, _, _, _) in &cuts {
        state[at as usize / 4] = 1;
    }
    remove_code(ec, &cuts, &state) / 4
}

/// A direct jump to a bare RET can itself return in a frameless function.
/// Keep any RET that other paths can still reach.
fn fold_leaf_returns(ec: &mut EmitCtx) -> u32 {
    let mut targets = Vec::new();
    for i in 0..ec.fixups.len() {
        let fx = ec.fixups[i];
        if !matches!(fx.kind, FixKind::B26 | FixKind::B26At) || word_at(&ec.code, fx.at) != Some(enc_b(0)) {
            continue;
        }
        let target = fx.target(ec).unwrap();
        if word_at(&ec.code, target) != Some(RET) { continue; }
        ec.code[fx.at as usize..fx.at as usize + 4].copy_from_slice(&RET.to_le_bytes());
        ec.fixups[i].kind = FixKind::Gone;
        targets.push(target);
    }
    if targets.is_empty() { return 0; }
    targets.sort_unstable();
    targets.dedup();
    let mut incoming: Vec<_> = ec.fixups.iter().filter_map(|&f| f.target(ec)).collect();
    incoming.extend(ec.call_sites.iter().map(|&(_, pad, _)| ec.label_off[ec.forward[pad as usize] as usize]));
    incoming.extend(ec.relocs.iter().map(|r| r.offset));
    incoming.sort_unstable();
    let cuts: Vec<_> = targets.into_iter().filter(|&at| {
        starts_run(&ec.code, at)
            // A long conditional branch still skips its now-replaced B.
            && (at < 8 || !is_long_branch_skip(word_at(&ec.code, at - 8).unwrap()))
            && incoming.binary_search(&at).is_err()
    }).map(|at| (at, at + 4, at, at)).collect();
    if cuts.is_empty() { return 0; }
    let mut state = vec![0; ec.code.len() / 4];
    for &(at, _, _, _) in &cuts { state[at as usize / 4] = 1; }
    remove_code(ec, &cuts, &state);
    cuts.len() as u32
}

/// Removes the code of `merges` (by position: start and end of the removed
/// words, end of the tail whose labels move, end of its copy), the words
/// `state` marks 1, and moves every recorded position. Returns the number
/// of bytes removed.
fn remove_code(ec: &mut EmitCtx, merges: &[(u32, u32, u32, u32)], state: &[u8]) -> u32 {
    let mut removed = 0;
    if !merges.is_empty() {
        // Bytes removed before each merge.
        let mut before: Vec<u32> = Vec::with_capacity(merges.len() + 1);
        for m in merges.iter() {
            before.push(removed);
            removed += m.1 - m.0;
        }
        before.push(removed);
        // New offset of a position that stays.
        let shift = |p: u32| p - before[merges.partition_point(|m| m.1 <= p)];
        // New offset of a branch target: inside a removed tail, the same
        // place in the copy.
        let target = |p: u32| match merges.get(merges.partition_point(|m| m.1 <= p)) {
            Some(m) if m.0 <= p && p < m.2 => shift(m.3 - (m.2 - p)),
            _ => shift(p),
        };
        for l in ec.label_off.iter_mut() {
            if *l != NONE {
                *l = target(*l);
            }
        }
        for f in ec.fixups.iter_mut() {
            match &mut f.kind {
                FixKind::Gone => continue,
                FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label = target(f.label),
                FixKind::Jt32 { base } | FixKind::Jt8 { base, .. } | FixKind::Jt16 { base, .. } => *base = shift(*base),
                _ => {}
            }
            f.at = shift(f.at);
        }
        for r in ec.relocs.iter_mut() {
            r.offset = shift(r.offset);
        }
        for f in ec.pool_fix.iter_mut() {
            f.0 = shift(f.0);
        }
        ec.value_pool.shift_positions(shift);
        for c in ec.call_sites.iter_mut() {
            if c.0 != NONE {
                c.0 = shift(c.0);
            }
        }
        // A line-table row of removed code goes with it: `shift` would leave
        // it past the code that now ends there (a removed tail at the end
        // of the function: past the end of the function).
        ec.lines.retain(|l| merges.get(merges.partition_point(|m| m.1 <= l.0)).is_none_or(|m| l.0 < m.0));
        for l in ec.lines.iter_mut() {
            l.0 = shift(l.0);
        }
        for pos in &mut ec.win_epilogues {
            *pos = shift(*pos);
        }
        // A dead end whose call went away is none: the code after it now
        // follows whatever stood before the removed words.
        ec.dead_ends.retain(|&d| merges.get(merges.partition_point(|m| m.1 < d)).is_none_or(|m| m.0 >= d));
        for d in ec.dead_ends.iter_mut() {
            *d = shift(*d);
        }
        for b in ec.block_cold.iter_mut() {
            let k = merges.partition_point(|m| m.1 <= b.0);
            b.0 = match merges.get(k) {
                Some(m) if m.0 <= b.0 => m.0 - before[k],
                _ => b.0 - before[k],
            };
        }
        let mut to = 0;
        for (i, &word_state) in state.iter().enumerate() {
            if word_state != 1 {
                if to != i {
                    ec.code.copy_within(4 * i..4 * i + 4, 4 * to);
                }
                to += 1;
            }
        }
        ec.code.truncate(4 * to);
    }
    removed
}

/// Side-effect-free instructions whose only effect is their single register def,
/// returning the defined `VReg` if virtual.
#[inline]
fn pure_def_vreg(mi: &MInst) -> Option<whizzler_codegen::VReg> {
    let s = |op: AluOp| !matches!(op, AluOp::Adds | AluOp::Subs | AluOp::Ands);
    let rd = match *mi {
        MInst::AluRRR { op, rd, .. }
        | MInst::AluRRRShift { op, rd, .. }
        | MInst::AluRRRExt { op, rd, .. }
        | MInst::AluRRImm12 { op, rd, .. }
        | MInst::AluRRImmLogic { op, rd, .. }
            if s(op) =>
        {
            rd
        }
        MInst::AluRRRR { rd, .. }
        | MInst::BitRR { rd, .. }
        | MInst::Bfm { rd, .. }
        | MInst::BfmInsert { rd, .. }
        | MInst::Extr { rd, .. }
        | MInst::LoadConst { rd, .. }
        | MInst::Mov { rd, .. }
        | MInst::CSel { rd, .. }
        | MInst::FpuRR { rd, .. }
        | MInst::FpuRRR { rd, .. }
        | MInst::FMov { rd, .. }
        | MInst::VMov { rd, .. }
        | MInst::VecFromHalves { rd, .. }
        | MInst::VecGetHi { rd, .. }
        | MInst::FpuLoadConst { rd, .. }
        | MInst::MovToFpu { rd, .. }
        | MInst::MovFromFpu { rd, .. }
        | MInst::IntToFpu { rd, .. }
        | MInst::FpuToInt { rd, .. }
        | MInst::FCopysign { rd, .. }
        | MInst::VecCnt { rd, .. }
        | MInst::VecAddv { rd, .. }
        | MInst::VecRRR { rd, .. }
        | MInst::VecRR { rd, .. }
        | MInst::VecReduce { rd, .. }
        | MInst::VecShiftImm { rd, .. }
        | MInst::VecExt { rd, .. }
        | MInst::VecDupGpr { rd, .. }
        | MInst::VecDupElem { rd, .. }
        | MInst::VecFmulElem { rd, .. }
        | MInst::VecUmov { rd, .. }
        | MInst::VecInsGpr { rd, .. }
        | MInst::VecInsElem { rd, .. }
        | MInst::VecBsl { rd, .. }
        | MInst::VecTbl2 { rd, .. }
        | MInst::VecMla { rd, .. }
        | MInst::VecCrypto { rd, .. }
        | MInst::VecLoadConst { rd, .. }
        | MInst::VecLane0 { rd, .. }
        | MInst::StackAddr { rd, .. }
        | MInst::SymbolAddr { rd, .. } => rd,
        _ => return None,
    };
    rd.as_vreg()
}

/// Removes pure instructions whose virtual-register result is never used
/// (e.g. a constant materialized at its definition whose uses in later
/// blocks were all folded into immediates).
fn machine_dce(lc: &mut LowerCtx, uses: &mut Vec<u32>, dead: &mut Vec<bool>) {
    let nv = lc.vreg_class.len();
    if nv == 0 || lc.insts.is_empty() {
        return;
    }
    uses.clear();
    uses.resize(nv, 0);
    let infos = std::mem::take(&mut lc.call_infos);
    for mi in lc.insts.iter() {
        mi.visit_operands_ref(&infos, |r, k| {
            if k == whizzler_codegen::OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                uses[v.index()] += 1;
            }
        });
    }
    for v in &lc.args_pool {
        uses[v.index()] += 1;
    }
    dead.clear();
    dead.resize(lc.insts.len(), false);
    let mut any = false;
    for _round in 0..3 {
        let mut any_zeroed = false;
        for i in (0..lc.insts.len()).rev() {
            if dead[i] {
                continue;
            }
            let mi = &lc.insts[i];
            let Some(v) = pure_def_vreg(mi) else {
                continue;
            };
            if uses[v.index()] != 0 {
                continue;
            }
            dead[i] = true;
            any = true;
            mi.visit_operands_ref(&infos, |r, k| {
                if k == whizzler_codegen::OperandKind::Use
                    && let Some(u) = r.as_vreg()
                {
                    let c = &mut uses[u.index()];
                    *c -= 1;
                    if *c == 0 {
                        any_zeroed = true;
                    }
                }
            });
        }
        if !any_zeroed {
            break;
        }
    }
    lc.call_infos = infos;
    if !any {
        return;
    }
    // Compact, fixing block ranges.
    let mut w = 0u32;
    for mb in lc.mblocks.iter_mut() {
        let start = w;
        for i in mb.start..mb.end {
            if !dead[i as usize] {
                lc.insts[w as usize] = lc.insts[i as usize];
                w += 1;
            }
        }
        mb.start = start;
        mb.end = w;
    }
    lc.insts.truncate(w as usize);
    whizzler_codegen::lines::compact_locs(&mut lc.inst_locs, dead, w as usize);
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
    // Constants are rematerialized instead of spilled.
    let nv = lc.vreg_class.len();
    ra.remat.resize(nv, false);
    ec.remat_def.clear();
    ec.remat_def.resize(nv, NONE);
    ec.arg_only.clear();
    ec.arg_only.resize(nv, false);
    for (i, mi) in lc.insts.iter().enumerate() {
        if let MInst::LoadConst { rd, .. } | MInst::FpuLoadConst { rd, .. } | MInst::VecLoadConst { rd, .. } | MInst::StackAddr { rd, .. } = *mi
            && let Some(v) = rd.as_vreg()
        {
            ra.remat[v.index()] = true;
            ec.remat_def[v.index()] = i as u32;
            ec.arg_only[v.index()] = matches!(mi, MInst::LoadConst { .. });
        }
    }
    let arg_only = &mut ec.arg_only;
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
            let mi = &lc.insts[i as usize];
            mi.visit_operands_ref(&infos, |r, k| {
                if k == whizzler_codegen::OperandKind::Use
                    && let Some(v) = r.as_vreg()
                {
                    arg_only[v.index()] = false;
                }
                ra.operands.push(Operand::new(r, k))
            });
            let flags = if mi.is_move() {
                INST_IS_MOVE_FLAG
            } else if mi.wants_reuse() {
                INST_REUSE_HINT_FLAG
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
            let d = ec.remat_def[a.index()];
            if !(mb.start..mb.end).contains(&d) {
                arg_only[a.index()] = false;
            }
            ra.add_arg(a);
        }
    }
    lc.call_infos = infos;
    Ok(())
}

/// Bytes above sp within reach of an `ldp`/`stp` of 8-byte registers.
const PAIR_REACH: u32 = 512;

fn layout_frame(lc: &LowerCtx, ec: &mut EmitCtx, f: &Function) -> R<Frame> {
    let used = ec.ra_out.used;
    let mut pairs = Vec::new();
    for (a, b) in [(19, 20), (21, 22), (23, 24), (25, 26), (27, 28)] {
        if used.contains(gpr(a)) || used.contains(gpr(b)) {
            pairs.push((gpr(a), gpr(b)));
        }
    }
    for (a, b) in [(8, 9), (10, 11), (12, 13), (14, 15)] {
        if used.contains(fpr(a)) || used.contains(fpr(b)) {
            pairs.push((fpr(a), fpr(b)));
        }
    }
    let cs_size = 16 * pairs.len() as u32;
    let outgoing = align_up(lc.outgoing_size, 16);
    // 16-byte aligned (sp is): even spill units hold 16-byte vector slots.
    let spill_base = outgoing;
    // Placed in u64: frames past u32 are rejected rather than wrapped.
    const FRAME_MAX: u64 = u32::MAX as u64;
    let too_big = || internal_err(format!("stack frame of `{}` exceeds 4 GiB", f.name));
    let spill_end = outgoing as u64 + 8 * ec.ra_out.num_spill_slots as u64;
    if spill_end > FRAME_MAX {
        return too_big();
    }
    let mut off = spill_end as u32;
    let mut max_align = 16;
    ec.slot_off.clear();
    let slots_at = off;
    // A pair of Q registers needs an offset that is a multiple of 16.
    let mut vector_slots = whizzler_ir::BitSet::new(f.slots.len());
    if !f.slots.is_empty() {
        for mi in &lc.insts {
            if let MInst::LoadPair { op: LoadOp::Q128, mem: AMode::Slot { slot, off }, .. }
            | MInst::StorePair { op: StoreOp::Q128, mem: AMode::Slot { slot, off }, .. } = *mi
                && off % 16 == 0
            {
                vector_slots.insert(slot as usize);
            }
        }
    }
    // A slot gets the alignment of its widest store at an offset that is a
    // multiple of the store's size (up to 8): such a store is then one
    // scaled `str` (the zero stores `merge_zero_stores` widens over byte
    // buffers).
    let mut store_align = std::mem::take(&mut ec.scratch_u32);
    store_align.clear();
    store_align.resize(f.slots.len(), 1);
    if crate::narrow_peephole() {
        for mi in &lc.insts {
            if let MInst::Store { op: op @ (StoreOp::H16 | StoreOp::W32 | StoreOp::X64), mem: AMode::Slot { slot, off }, .. } = *mi {
                let size = 1u32 << op.log2();
                if off % size as i64 == 0 {
                    let a = &mut store_align[slot as usize];
                    *a = (*a).max(size);
                }
            }
        }
    }
    let align_of = |i: usize| f.slots[i].align.max(store_align[i]).max(if vector_slots.contains(i) { 16 } else { 1 });
    // The stack-protector canary goes above all the other slots (placed
    // last, below).
    let canary = lc.canary_slot.map(|c| c as usize);
    for (i, s) in f.slots.iter().enumerate() {
        if Some(i) == canary {
            ec.slot_off.push(0);
            continue;
        }
        let a = align_of(i);
        max_align = max_align.max(a);
        let at = (off as u64).next_multiple_of(a as u64);
        let end = at + s.size as u64;
        if end > FRAME_MAX {
            return too_big();
        }
        ec.slot_off.push(at as u32);
        off = end as u32;
    }
    // The prologue reserves FP/LR, the varargs home, the callee-saved
    // pairs, the locals and, when realigning, up to `realign - 1` more
    // bytes: all of it must fit u32.
    let varargs_home: u64 = if lc.varargs_home { 64 } else { 0 };
    let realign_pad: u64 = if max_align > 16 && !f.slots.is_empty() { max_align as u64 - 1 } else { 0 };
    let fits = |end: u64| end.next_multiple_of(16) + cs_size as u64 + 16 + varargs_home + realign_pad <= FRAME_MAX;
    // Too big in this order: the reordered placement below may still fit.
    if !fits(off as u64) && !(off > PAIR_REACH && f.slots.len() > 1) {
        return too_big();
    }
    if off > PAIR_REACH && f.slots.len() > 1 {
        // `ldp`/`stp` reach 504 bytes above sp (a pair further away is two
        // accesses): the slots with most pair accesses per byte go lowest.
        let weight = &mut ec.scratch_u32;
        weight.clear();
        weight.resize(f.slots.len(), 0);
        // Q pairs of two registers are the chunks of inline copies: from a
        // far slot they share one base register (see `materialize_far_vec_base`), so they
        // do not claim the window. A zeroed register stored twice (a zero
        // fill, or `stp xzr` runs turned into `stp q`) counts as the two
        // `stp xzr` it replaces, so that the slot keeps its place.
        for mi in &lc.insts {
            if let MInst::LoadPair { op, mem: AMode::Slot { slot, off }, .. } = *mi
                && op != LoadOp::Q128
                && (0..PAIR_REACH as i64).contains(&off)
            {
                weight[slot as usize] += 1;
            }
            if let MInst::StorePair { op, rt1, rt2, mem: AMode::Slot { slot, off } } = *mi
                && (op != StoreOp::Q128 || rt1 == rt2)
                && (0..PAIR_REACH as i64).contains(&off)
            {
                weight[slot as usize] += if op == StoreOp::Q128 { 2 } else { 1 };
            }
        }
        if let Some(c) = canary {
            weight[c] = 0;
        }
        if weight.iter().any(|&w| w != 0) {
            let mut hot: Vec<u32> = (0..f.slots.len() as u32).filter(|&i| weight[i as usize] != 0).collect();
            hot.sort_by_key(|&i| {
                let window = f.slots[i as usize].size.clamp(8, PAIR_REACH) as u64;
                std::cmp::Reverse(weight[i as usize] as u64 * 1024 / window)
            });
            // Placed in u64 first: the new order can need more padding than
            // the old one, past what `locals` (rounded to 16) holds in u32.
            // Then the old order stays.
            let mut new_off = vec![0u32; f.slots.len()];
            let mut cand = slots_at as u64;
            let align_u64 = |v: u64, a: u64| v.div_ceil(a) * a;
            let mut place = |i: u32, off: &mut u64| {
                *off = align_u64(*off, align_of(i as usize) as u64);
                new_off[i as usize] = *off as u32;
                *off += f.slots[i as usize].size as u64;
            };
            // The densest fill the window above sp; the next ones go to
            // the top of the frame, the densest nearest x29 (a pair also
            // reaches 512 bytes below it); the slots without pair
            // accesses lie in between, in their order.
            let mut k = 0;
            while k < hot.len() && cand < PAIR_REACH as u64 {
                place(hot[k], &mut cand);
                k += 1;
            }
            for i in 0..f.slots.len() as u32 {
                if weight[i as usize] == 0 && Some(i as usize) != canary {
                    place(i, &mut cand);
                }
            }
            for &i in hot[k..].iter().rev() {
                place(i, &mut cand);
            }
            if fits(cand) {
                ec.slot_off.copy_from_slice(&new_off);
                off = cand as u32;
            }
        }
    }
    if let Some(c) = canary {
        // Highest slot, right below the callee-saved registers and the
        // frame record: a buffer overflowing upward reaches it first.
        let at = (off as u64).next_multiple_of(8);
        let end = at + 8;
        if end > FRAME_MAX {
            return too_big();
        }
        ec.slot_off[c] = at as u32;
        off = end as u32;
    }
    if !fits(off as u64) {
        return too_big();
    }
    let locals = align_up(off, 16);
    let realign = if max_align > 16 && !f.slots.is_empty() { max_align } else { 0 };
    let needs_frame = lc.has_calls || locals > 0 || cs_size > 0 || lc.uses_incoming_stack;
    Ok(Frame { ms: lc.ms_frame, varargs_home: if lc.varargs_home { 64 } else { 0 }, needs_frame, pairs, cs_size, locals, realign, spill_base })
}

fn compact_unwind(fr: &Frame) -> u32 {
    if !fr.needs_frame {
        return 0x0200_0000;
    }
    let mut enc = 0x0400_0000;
    for &(a, _) in &fr.pairs {
        enc |= match a.0 {
            19 => 0x001,
            21 => 0x002,
            23 => 0x004,
            25 => 0x008,
            27 => 0x010,
            40 => 0x100,
            42 => 0x200,
            44 => 0x400,
            46 => 0x800,
            _ => 0,
        };
    }
    enc
}

/// Blocks consisting of a lone jump with no allocator moves are skipped;
/// branches to them go straight to their final target.
fn compute_forwarding(lc: &LowerCtx, ec: &mut EmitCtx) {
    let n = lc.num_mblock_ids as usize;
    ec.forward.clear();
    ec.forward.extend(0..n as u32);
    let edits = &ec.ra_out.edits;
    let direct = &mut ec.scratch_u32;
    direct.clear();
    direct.resize(n, NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if li == 0 || mb.end == mb.start {
            continue;
        }
        // Only moves of a register to itself (left by coalescing) before the jump.
        let self_moves = lc.insts[mb.start as usize..mb.end as usize - 1].iter().all(|mi| match *mi {
            MInst::Mov { rd, rm } => rd == rm,
            MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => rd == rn,
            _ => false,
        });
        if !self_moves {
            continue;
        }
        if let MInst::Jump { target } = lc.insts[mb.end as usize - 1] {
            let k = edits.partition_point(|e| e.gap < mb.start);
            if k < edits.len() && edits[k].gap < mb.end {
                continue;
            }
            direct[mb.id as usize] = target;
        }
    }
    for (id, forward) in ec.forward[..n].iter_mut().enumerate() {
        let mut t = id as u32;
        let mut steps = 0;
        while direct[t as usize] != NONE && steps < 64 {
            t = direct[t as usize];
            steps += 1;
        }
        if steps < 64 {
            *forward = t;
        }
    }
    // Blocks that only move (the allocator's edge moves on a split
    // critical edge) and jump: those with the same moves to the same
    // target are one block. `(target, first edit, number of edits, id)`.
    let mut cands: smallvec::SmallVec<[(u32, u32, u32, u32); 16]> = smallvec::SmallVec::new();
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if li == 0 || mb.end == mb.start || direct[mb.id as usize] != NONE {
            continue;
        }
        let MInst::Jump { target } = lc.insts[mb.end as usize - 1] else { continue };
        let self_moves = lc.insts[mb.start as usize..mb.end as usize - 1].iter().all(|mi| match *mi {
            MInst::Mov { rd, rm } => rd == rm,
            MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => rd == rn,
            // A constant passed as a block argument (compared below).
            MInst::LoadConst { .. } => true,
            _ => false,
        });
        if !self_moves {
            continue;
        }
        let k = edits.partition_point(|e| e.gap < mb.start);
        let n = edits[k..].partition_point(|e| e.gap < mb.end);
        cands.push((ec.forward[target as usize], k as u32, n as u32, mb.id));
    }
    if cands.len() < 2 {
        return;
    }
    // A block that falls through into its target (the next block emitted)
    // is the one kept: on that path the moves then cost no branch, where
    // forwarding it to a copy elsewhere would add two.
    let falls: smallvec::SmallVec<[bool; 16]> = {
        let seq = &lc.emit_seq;
        let mut pos = vec![NONE; n];
        for (p, &li) in seq.iter().enumerate() {
            pos[lc.mblocks[li as usize].id as usize] = p as u32;
        }
        cands
            .iter()
            .map(|c| {
                let p = pos[c.3 as usize] as usize;
                if p >= seq.len() {
                    return false;
                }
                seq[p + 1..]
                    .iter()
                    .map(|&li| lc.mblocks[li as usize].id)
                    .find(|&id| ec.forward[id as usize] == id)
                    .is_some_and(|id| id == c.0)
            })
            .collect()
    };
    let mut idx: smallvec::SmallVec<[u32; 16]> = (0..cands.len() as u32).collect();
    idx.sort_unstable_by_key(|&i| (cands[i as usize].0, cands[i as usize].2, !falls[i as usize], i));
    let cands: smallvec::SmallVec<[(u32, u32, u32, u32); 16]> = idx.iter().map(|&i| cands[i as usize]).collect();
    let same = |a: &(u32, u32, u32, u32), b: &(u32, u32, u32, u32)| {
        a.0 == b.0
            && a.2 == b.2
            && (0..a.2 as usize).all(|j| {
                let (x, y) = (&edits[a.1 as usize + j], &edits[b.1 as usize + j]);
                x.from == y.from && x.to == y.to && x.class == y.class
            })
            && {
                // Blocks that also set constants: the same instructions,
                // with the moves at the same places between them.
                let (ma, mb) = (&lc.mblocks[ec.id_to_index[a.3 as usize] as usize], &lc.mblocks[ec.id_to_index[b.3 as usize] as usize]);
                let (ia, ib) = (&lc.insts[ma.start as usize..ma.end as usize - 1], &lc.insts[mb.start as usize..mb.end as usize - 1]);
                let consts = |s: &[MInst]| s.iter().any(|mi| matches!(mi, MInst::LoadConst { .. }));
                (!consts(ia) && !consts(ib))
                    || (ia == ib && (0..a.2 as usize).all(|j| edits[a.1 as usize + j].gap - ma.start == edits[b.1 as usize + j].gap - mb.start))
            }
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
        if let Some(keep) = (j..i).find(|&k| direct[cands[k].3 as usize] == NONE && same(&cands[k], &cands[i])) {
            direct[cands[i].3 as usize] = cands[keep].3;
            merged = true;
        }
    }
    if merged {
        for forward in &mut ec.forward[..n] {
            let t = *forward as usize;
            if direct[t] != NONE && is_merged_move_block(direct, t) {
                *forward = direct[t];
            }
        }
    }
}

/// `direct[t]` was set by the merge of identical move blocks (its target is
/// a kept block, which forwards nowhere).
#[inline]
fn is_merged_move_block(direct: &[u32], t: usize) -> bool {
    direct[direct[t] as usize] == NONE
}

/// A block that is only a test (a conditional branch, or a compare and
/// one, with no moves in it) that `emit_body` copies into a jump to it
/// when one of its sides comes next: its sides and its length.
fn copyable_test(
    lc: &LowerCtx, forward: &[u32], edits: &[Edit], index_of: &[u32], t: u32, selects: &[edge_csel::Select],
) -> Option<(u32, u32, u32)> {
    let ti = *index_of.get(t as usize)?;
    if ti == NONE {
        return None;
    }
    let tb = &lc.mblocks[ti as usize];
    let n = tb.end - tb.start;
    if !(n == 1 || (n == 2 && is_compare(&lc.insts[tb.start as usize]))) {
        return None;
    }
    let MInst::CondBr { taken, not_taken, .. } = lc.insts[tb.end as usize - 1] else { return None };
    let (a, b) = (forward[taken as usize], forward[not_taken as usize]);
    let k = edits.partition_point(|e| e.gap < tb.start);
    // (Selects before the branch are not copied with it.)
    (a != b && !(k < edits.len() && edits[k].gap < tb.end) && !edge_csel::has_selects(selects, tb.end - 1)).then_some((a, b, n))
}

/// Place an edge block (its moves and a jump) right before its target,
/// where nothing falls into the target, and the branch before the edge
/// block can fall through to what follows it:
///
/// ```text
///         cbz x0, F                  cbnz x0, E
///     E:  mov x1, x2             F:  ...
///         b T                =>      ret
///     F:  ...                    E:  mov x1, x2
///         ret                    T:  ...
///     T:  ...
/// ```
/// The edge takes one branch as before, and the other path takes one less.
/// It only looks at blocks that are emitted (`forward` is resolved).
/// Loops stay contiguous, hot code stays apart from cold code, and targets
/// of jump tables stay within the reach of their entries.
fn place_edge_blocks(
    lc: &LowerCtx, forward: &[u32], edits: &[Edit], selects: &[edge_csel::Select], live: &mut Vec<usize>, repair: bool,
) {
    let main = lc.order.len();
    if live.len() < 4 || (lc.mblocks.len() == main && !repair) {
        return;
    }
    let n = lc.num_mblock_ids as usize;
    let mut index_of = vec![NONE; n];
    // The IR block of each machine block: auxiliary blocks belong to the
    // main block before them.
    let mut owner = vec![NONE; lc.mblocks.len()];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        index_of[mb.id as usize] = li as u32;
        if let Some(b) = lc.order.get(mb.id as usize) {
            at = b.index() as u32;
        }
        owner[li] = at;
    }
    let mut fixed = vec![false; n];
    for &t in &lc.jt_targets {
        fixed[forward[t as usize] as usize] = true;
    }
    for mi in &lc.insts {
        if let MInst::Invoke { pad, .. } = *mi {
            fixed[forward[pad as usize] as usize] = true;
        }
    }
    let loop_of = |li: usize| lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE);
    let inside = |li: usize, l: u32| {
        let mut k = loop_of(li);
        while k != NONE && k != l {
            k = lc.loop_parent[k as usize];
        }
        k == l
    };
    let cold = |li: usize| lc.cold_ids.get(lc.mblocks[li].id as usize).copied().unwrap_or(false);
    let last = |li: usize| {
        let mb = &lc.mblocks[li];
        (mb.end > mb.start).then(|| lc.insts[mb.end as usize - 1])
    };
    // The successors of `li` that could come next. The first: a jump's.
    let follows = |li: usize| match last(li) {
        Some(MInst::Jump { target: t } | MInst::Invoke { normal: t, .. }) => (forward[t as usize], NONE),
        Some(MInst::CondBr { taken, not_taken, .. }) => (forward[taken as usize], forward[not_taken as usize]),
        _ => (NONE, NONE),
    };
    // The emitted blocks as a list, by index in `mblocks`.
    let mut next = vec![NONE; lc.mblocks.len()];
    let mut prev = vec![NONE; lc.mblocks.len()];
    for w in live.windows(2) {
        next[w[0]] = w[1] as u32;
        prev[w[1]] = w[0] as u32;
    }
    let id_at = |li: u32| if li == NONE { NONE } else { lc.mblocks[li as usize].id };
    let mut moved = false;
    for &e in live[1..].iter() {
        let mb = &lc.mblocks[e];
        if (mb.id as usize) < main || fixed[mb.id as usize] {
            continue;
        }
        let Some(MInst::Jump { target }) = last(e) else { continue };
        let t_id = forward[target as usize];
        if t_id as usize >= main || t_id == mb.id {
            continue;
        }
        let t = index_of[t_id as usize] as usize;
        let (x, f) = (prev[e], next[e]);
        // Already next, or the entry.
        if f == t as u32 || prev[t] == NONE || x == NONE {
            continue;
        }
        // The block before branches here and to the next one, or not here.
        let (a, b) = follows(x as usize);
        if (a == mb.id || b == mb.id) && (b == NONE || f == NONE || (if a == mb.id { b } else { a }) != id_at(f)) {
            continue;
        }
        // Nothing falls into the target, also after a call that returns.
        let p = prev[t] as usize;
        let (a, b) = follows(p);
        if a == t_id || b == t_id || p == e {
            continue;
        }
        // Targets that share a copy emitted before them, when they can.
        let tb = &lc.mblocks[t];
        if tb.end - tb.start == 1 && !matches!(last(t), Some(MInst::Jump { .. } | MInst::CondBr { .. })) {
            continue;
        }
        // A test that is copied into the jump to it (see `emit_body`).
        if let Some(MInst::CondBr { .. }) = last(t)
            && tb.end - tb.start <= 2
            && let (a, b) = follows(t)
            && f != NONE
            && (a == id_at(f) || b == id_at(f))
        {
            continue;
        }
        // Cold code does not go between hot blocks, nor code from outside
        // a loop between two blocks of it.
        if cold(e) && !(cold(t) && cold(p)) {
            continue;
        }
        let mut l = loop_of(t);
        while l != NONE && (inside(e, l) || !inside(p, l)) {
            l = lc.loop_parent[l as usize];
        }
        if l != NONE {
            continue;
        }
        next[x as usize] = f;
        if f != NONE {
            prev[f as usize] = x;
        }
        (prev[e], next[e]) = (p as u32, t as u32);
        (next[p], prev[t]) = (e as u32, e as u32);
        moved = true;
    }
    if repair {
        moved |= repair_fallthroughs(lc, forward, edits, selects, live[0], &index_of, &fixed, &owner, &mut next, &mut prev);
        if call_sinking() {
            moved |= sink_call_blocks(lc, forward, live[0], &fixed, &owner, &mut next, &mut prev);
        }
    }
    if moved {
        let mut at = live[0] as u32;
        live.clear();
        while at != NONE {
            live.push(at as usize);
            at = next[at as usize];
        }
    }
}

/// `WHIZZLER_NO_FALLTHROUGH_REPAIR=1`: no `repair_fallthroughs`.
fn fallthrough_repair() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("WHIZZLER_NO_FALLTHROUGH_REPAIR").is_none())
}

/// `WHIZZLER_NO_CALL_SINKING=1`: no `sink_call_blocks`.
fn call_sinking() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("WHIZZLER_NO_CALL_SINKING").is_none())
}

/// In a loop, a block that makes a call on one side of a branch and then
/// rejoins the block after it goes to the end of the function:
///
/// ```text
///     X:  b.ne J                 X:  b.eq C
///     C:  mov x0, x21            J:  ...
///         bl grow_one                b.ne X
///     J:  ...             =>         ...
///         b.ne X                 C:  mov x0, x21
///                                    bl grow_one
///                                    b J
/// ```
/// Only when the call is on the side where two values are equal (or one is
/// zero), which is the rare one: `len == capacity` in `Vec::push`, but not
/// the `Some` of `if let Some(b) = x { drop(b) }`. The path that skips the
/// call (`Vec::push` with room left) then runs one taken branch per turn
/// of the loop instead of two; the path through the call, which already
/// takes two for `bl` and `ret`, gets one more and the function one `b`.
/// `X`, `C` and `J` are hot main blocks of one innermost loop, `C` is no
/// landing pad or table target.
fn sink_call_blocks(
    lc: &LowerCtx,
    forward: &[u32],
    entry: usize,
    fixed: &[bool],
    owner: &[u32],
    next: &mut [u32],
    prev: &mut [u32],
) -> bool {
    if lc.loop_of.is_empty() {
        return false;
    }
    let main = lc.order.len() as u32;
    let id = |li: u32| lc.mblocks[li as usize].id;
    let cold = |li: u32| lc.cold_ids.get(id(li) as usize).copied().unwrap_or(false);
    let last = |li: u32| {
        let mb = &lc.mblocks[li as usize];
        (mb.end > mb.start).then(|| lc.insts[mb.end as usize - 1])
    };
    let loop_of = |li: u32| lc.loop_of.get(owner[li as usize] as usize).copied().unwrap_or(NONE);
    let calls = |li: u32| {
        let mb = &lc.mblocks[li as usize];
        lc.insts[mb.start as usize..mb.end as usize].iter().any(|mi| matches!(mi, MInst::Call { .. } | MInst::CallInd { .. }))
    };
    let mut tail = entry as u32;
    while next[tail as usize] != NONE {
        tail = next[tail as usize];
    }
    let mut moved = false;
    let mut x = entry as u32;
    while x != NONE {
        let c = next[x as usize];
        if c == NONE {
            break;
        }
        let j = next[c as usize];
        let sink = j != NONE
            && id(x) < main
            && id(c) < main
            && id(j) < main
            && !fixed[id(c) as usize]
            && !cold(x)
            && !cold(c)
            && !cold(j)
            && loop_of(x) != NONE
            && loop_of(c) == loop_of(x)
            && loop_of(j) == loop_of(x)
            && match last(x) {
                Some(MInst::CondBr { kind, taken, not_taken }) => {
                    let (t, n) = (forward[taken as usize], forward[not_taken as usize]);
                    let equal = |k| matches!(k, CondBrKind::Cond(Cond::Eq) | CondBrKind::Zero(..));
                    (t == id(c) && n == id(j) && equal(kind)) || (t == id(j) && n == id(c) && equal(kind.invert()))
                }
                _ => false,
            }
            && match last(c) {
                Some(MInst::Jump { target }) | Some(MInst::Invoke { normal: target, noreturn: false, .. }) => forward[target as usize] == id(j),
                _ => false,
            }
            && calls(c);
        if !sink {
            x = c;
            continue;
        }
        next[x as usize] = j;
        prev[j as usize] = x;
        (prev[c as usize], next[c as usize]) = (tail, NONE);
        next[tail as usize] = c;
        tail = c;
        moved = true;
        x = j;
    }
    moved
}

/// Move a hot block right after a hot block that jumps to it, when the
/// branch forwarding left them apart (`b.cond A; b T` or `b T`):
///
/// ```text
///     X:  b.eq A                 X:  b.eq A
///         b T                    T:  ...
///     F:  ...             =>         ret
///     T:  ...                    F:  ...
///         ret
/// ```
/// Only when nothing falls into `T`, and the three blocks whose next block
/// changes (`X`, `T`, and the one before `T`) take fewer instructions in
/// all (a test copied into a jump, see `emit_body`, is no shorter than the
/// jump). `T` and `X` are hot ordinary blocks of the same innermost loop
/// (loops stay contiguous), `T` is not the entry, a landing pad, a table's
/// target or dispatch, and nothing goes between a table and its targets
/// (they stay within the reach of its entries).
#[allow(clippy::too_many_arguments)]
fn repair_fallthroughs(
    lc: &LowerCtx,
    forward: &[u32],
    edits: &[Edit],
    selects: &[edge_csel::Select],
    entry: usize,
    index_of: &[u32],
    fixed: &[bool],
    owner: &[u32],
    next: &mut [u32],
    prev: &mut [u32],
) -> bool {
    let main = lc.order.len();
    let cold = |li: usize| lc.cold_ids.get(lc.mblocks[li].id as usize).copied().unwrap_or(false);
    // (Edge blocks belong to the block before them in `mblocks`, which
    // may be in another loop than where they are emitted.)
    let loop_of = |li: usize| {
        if lc.loop_of.is_empty() {
            Some(NONE)
        } else if (lc.mblocks[li].id as usize) < main {
            Some(lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE))
        } else {
            None
        }
    };
    let last = |li: usize| {
        let mb = &lc.mblocks[li];
        (mb.end > mb.start).then(|| lc.insts[mb.end as usize - 1])
    };
    let id_at = |li: u32| if li == NONE { NONE } else { lc.mblocks[li as usize].id };
    let test = |id: u32| copyable_test(lc, forward, edits, index_of, id, selects);
    // The instructions that end `a` when `b` comes next (fewest, most):
    // a jump to `b` goes, one to a test copied there becomes the test.
    let cost = |a: u32, b: u32| {
        let b = id_at(b);
        match last(a as usize) {
            Some(MInst::Jump { target }) => {
                let t = forward[target as usize];
                match test(t) {
                    _ if t == b => (0, 0),
                    Some((x, y, n)) if x == b || y == b => (1, n as i32),
                    _ => (1, 1),
                }
            }
            Some(MInst::Invoke { normal, .. }) => ((forward[normal as usize] != b) as i32, (forward[normal as usize] != b) as i32),
            Some(MInst::CondBr { taken, not_taken, .. }) => {
                let k = 2 - (forward[taken as usize] == b || forward[not_taken as usize] == b) as i32;
                (k, k)
            }
            _ => (0, 0),
        }
    };
    // `a` ends with a branch to `b`, so `b` right after it saves one (or
    // jumps to a test copied into it that branches to `b`).
    let falls = |a: u32, b: u32| {
        if a == NONE || b == NONE {
            return false;
        }
        let id = id_at(b);
        match last(a as usize) {
            Some(MInst::Jump { target: t }) => {
                let t = forward[t as usize];
                t == id || test(t).is_some_and(|(x, y, _)| x == id || y == id)
            }
            Some(MInst::Invoke { normal: t, .. }) => forward[t as usize] == id,
            Some(MInst::CondBr { taken, not_taken, .. }) => forward[taken as usize] == id || forward[not_taken as usize] == id,
            _ => false,
        }
    };
    // Jump tables: each dispatch block, and the blocks from it (or its
    // first target) up to its last target, but that last one: what goes
    // after them would push a target further from the table.
    let nb = lc.mblocks.len();
    let mut dispatch = vec![false; nb];
    let mut in_table = vec![false; nb];
    if !lc.jt_targets.is_empty() {
        let mut order = Vec::with_capacity(nb);
        let mut pos = vec![NONE; nb];
        let mut at = entry as u32;
        while at != NONE {
            pos[at as usize] = order.len() as u32;
            order.push(at);
            at = next[at as usize];
        }
        for &li in &order {
            let mb = &lc.mblocks[li as usize];
            for i in mb.start..mb.end {
                let MInst::JumpTable { start, len, .. } = lc.insts[i as usize] else { continue };
                dispatch[li as usize] = true;
                let (mut lo, mut hi) = (pos[li as usize], pos[li as usize]);
                for k in start..start + len {
                    let t = index_of[forward[lc.jt_targets[k as usize] as usize] as usize];
                    if t != NONE && pos[t as usize] != NONE {
                        lo = lo.min(pos[t as usize]);
                        hi = hi.max(pos[t as usize]);
                    }
                }
                for &b in &order[lo as usize..hi as usize] {
                    in_table[b as usize] = true;
                }
            }
        }
    }
    // Linear: the walk visits each block once, and once more after it is
    // moved right after the block being visited; a block moves at most
    // once (`done`), so there are at most 2n visits of two candidates.
    let mut done = vec![false; nb];
    let mut moved = false;
    let mut x = entry as u32;
    while x != NONE {
        let xi = x as usize;
        let f = next[xi];
        let cands = match last(xi) {
            Some(MInst::Jump { target }) => [forward[target as usize], NONE],
            Some(MInst::Invoke { normal, noreturn: false, .. }) => [forward[normal as usize], NONE],
            Some(MInst::CondBr { taken, not_taken, .. }) => [forward[not_taken as usize], forward[taken as usize]],
            _ => [NONE, NONE],
        };
        if cands[0] == NONE || in_table[xi] || falls(x, f) {
            x = f;
            continue;
        }
        let x_cold = cold(xi);
        for t_id in cands {
            if t_id == NONE || t_id as usize >= main || fixed[t_id as usize] || t_id == lc.mblocks[xi].id {
                continue;
            }
            let ti = index_of[t_id as usize];
            if ti == NONE {
                continue;
            }
            let t = ti as usize;
            let (p, n) = (prev[t], next[t]);
            // The entry, or not emitted (forwarded), or something falls in,
            // or hot/cold mismatch.
            if p == NONE || done[t] || dispatch[t] || falls(p, ti) || cold(t) != x_cold {
                continue;
            }
            let tb = &lc.mblocks[t];
            // Returns and traps shared with a copy emitted before them,
            // and tests copied into the jumps to them (see `emit_body`).
            let len = tb.end - tb.start;
            if (len == 1 && !matches!(last(t), Some(MInst::Jump { .. } | MInst::CondBr { .. })))
                || (len <= 2 && matches!(last(t), Some(MInst::CondBr { .. })))
            {
                continue;
            }
            match (loop_of(xi), loop_of(t)) {
                (Some(a), Some(b)) if a == b => {}
                _ => continue,
            }
            // Instructions saved, at least: `x`, `p` and `t` change their
            // next block.
            let gain = |(lo, _): (i32, i32), (_, hi): (i32, i32)| lo - hi;
            if gain(cost(x, f), cost(x, ti)) + gain(cost(p, ti), cost(p, n)) + gain(cost(ti, n), cost(ti, f)) <= 0 {
                continue;
            }
            next[p as usize] = n;
            if n != NONE {
                prev[n as usize] = p;
            }
            (prev[t], next[t]) = (x, f);
            next[xi] = ti;
            if f != NONE {
                prev[f as usize] = ti;
            }
            done[t] = true;
            moved = true;
            break;
        }
        x = next[xi];
    }
    moved
}

#[allow(clippy::too_many_arguments)]
fn emit_body(
    em: &mut Emitter<'_>,
    lc: &LowerCtx,
    ra: &RaOutput,
    forward: &[u32],
    label_off: &mut [u32],
    live: &mut Vec<usize>,
    npreds: &mut Vec<u32>,
    index_of: &mut Vec<u32>,
    pads: &mut Vec<bool>,
    tg: &mut Vec<u32>,
    prev_targets: &mut Vec<u32>,
    in_const: &mut Vec<IntConstants>,
) -> R<()> {
    em.prologue();
    let edits = &ra.edits;
    let mut ek;
    let nb = lc.mblocks.len();
    // Emitted (non-forwarded) blocks in order.
    live.clear();
    let _ = nb;
    live.extend(lc.emit_seq.iter().map(|&li| li as usize).filter(|&li| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id));
    let selects = em.selects;
    place_edge_blocks(lc, forward, edits, selects, live, fallthrough_repair());
    // Branch predecessors of each block (after forwarding): a block entered
    // only from the block emitted before it starts with that block's flags.
    npreds.clear();
    npreds.resize(lc.num_mblock_ids as usize, 0);
    let targets_of = |mb: &crate::lower::MBlock, out: &mut Vec<u32>| {
        out.clear();
        for i in mb.start..mb.end {
            match lc.insts[i as usize] {
                MInst::Jump { target } => out.push(forward[target as usize]),
                // (Not the landing pad: nothing of this block's state
                // holds there.)
                MInst::Invoke { normal, .. } => out.push(forward[normal as usize]),
                MInst::CondBr { taken, not_taken, .. } => {
                    out.push(forward[taken as usize]);
                    out.push(forward[not_taken as usize]);
                }
                MInst::JumpTable { start, len, .. } => {
                    for k in start..start + len {
                        out.push(forward[lc.jt_targets[k as usize] as usize]);
                    }
                }
                _ => {}
            }
        }
    };
    // Block id -> index in `mblocks`.
    index_of.clear();
    index_of.resize(label_off.len(), NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(x) = index_of.get_mut(mb.id as usize) {
            *x = li as u32;
        }
    }
    // A test copied into a jump to it (see below) branches from the jump's
    // block to its sides too, without the flags or registers of the test.
    // (Its sides and its index in `mblocks`.)
    let long_branches = em.long_branches;
    let copied_test = |mb: &crate::lower::MBlock, next: u32| {
        let Some(&MInst::Jump { target }) = lc.insts[mb.start as usize..mb.end as usize].last() else { return None };
        let t = forward[target as usize];
        let (a, b, _) = copyable_test(lc, forward, edits, index_of, t, selects).filter(|_| t != next && !long_branches)?;
        (a == next || b == next).then(|| (a, b, index_of[t as usize]))
    };
    tg.clear();
    for (pos, &li) in live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        targets_of(mb, tg);
        let next = live.get(pos + 1).map_or(NONE, |&n| lc.mblocks[n].id);
        if let Some((a, b, _)) = copied_test(mb, next) {
            tg.extend([a, b]);
        }
        for &t in tg.iter() {
            npreds[t as usize] += 1;
        }
    }
    // Returns in hot blocks that restore the frame themselves. A lone `ret`
    // block is skipped (redirected to the first epilogue) only after an
    // epilogue has been emitted and when nothing falls through into it.
    em.hot_returns = 0;
    let mut seen_epilogue = false;
    for (pos, &li) in live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        if mb.end > mb.start && matches!(lc.insts[mb.end as usize - 1], MInst::Ret { .. }) {
            let k = edits.partition_point(|e| e.gap < mb.start);
            let alone = mb.end - mb.start == 1 && !(k < edits.len() && edits[k].gap <= mb.start);
            let falls_in = pos > 0 && {
                let prev = &lc.mblocks[live[pos - 1]];
                (prev.end > prev.start
                    && match lc.insts[prev.end as usize - 1] {
                        MInst::Jump { target } => forward[target as usize] == mb.id,
                        MInst::Invoke { normal, noreturn: false, .. } => forward[normal as usize] == mb.id,
                        MInst::CondBr { taken, not_taken, .. } => {
                            forward[taken as usize] == mb.id || forward[not_taken as usize] == mb.id
                        }
                        _ => false,
                    })
                    || copied_test(prev, mb.id).is_some()
            };
            if !alone || !seen_epilogue || em.long_branches || falls_in {
                seen_epilogue = true;
                if !lc.cold_ids.get(mb.id as usize).copied().unwrap_or(false) {
                    em.hot_returns += 1;
                }
            }
        }
    }
    // A landing pad can also have ordinary predecessors; an unwind edge
    // invalidates any register state inherited from the preceding block.
    pads.clear();
    pads.resize(lc.num_mblock_ids as usize, false);
    for mb in &lc.mblocks {
        if mb.end > mb.start
            && let MInst::Invoke { pad, .. } = lc.insts[mb.end as usize - 1]
        {
            pads[forward[pad as usize] as usize] = true;
        }
    }
    // Count multi-instruction integer constant sites so `int_const` only pays
    // for a literal-pool entry when it saves bytes.
    em.const_uses.clear();
    {
        let mut bump_const = |bits: u64, sz: Size| {
            let bits = if sz == Size::W { bits & 0xffff_ffff } else { bits };
            let cost = const_cost(bits, sz);
            if cost == 2 || cost == 3 {
                let is_w = sz == Size::W;
                if let Some(e) = em.const_uses.iter_mut().find(|e| e.0 == bits && e.1 == is_w) {
                    e.2 = e.2.saturating_add(1);
                } else if em.const_uses.len() < 64 {
                    em.const_uses.push((bits, is_w, 1));
                }
            }
        };
        for &li in live.iter() {
            let mb = &lc.mblocks[li];
            for i in mb.start..mb.end {
                if let MInst::LoadConst { sz, value, .. } = lc.insts[i as usize] {
                    bump_const(value, sz);
                }
            }
        }
        for e in edits {
            if let Loc::Remat(v) = e.from
                && let Some(&di) = em.remat_def.get(v as usize)
                && di != NONE
                && let MInst::LoadConst { sz, value, .. } = lc.insts[di as usize]
            {
                bump_const(value, sz);
            }
        }
    }
    // Forward DAG propagation of known 64-bit register constants across all
    // already-emitted predecessors (incorporating equality-edge facts).
    let entry_id = live.first().map_or(NONE, |&li| lc.mblocks[li].id);
    in_const.clear();
    in_const.resize(lc.num_mblock_ids as usize, IntConstants::default());
    let mut seen_preds = vec![0u32; lc.num_mblock_ids as usize];
    prev_targets.clear();
    // The source location of each instruction: none without debug info,
    // and then nothing is looked up per instruction.
    let inst_locs = em.inst_locs;
    let dbg = !inst_locs.is_empty();
    for (pos, &li) in live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let inherits = pos > 0 && npreds[mb.id as usize] == 1 && prev_targets.contains(&mb.id) && !pads[mb.id as usize];
        if !inherits {
            em.far_base = None;
            em.page_base = None;
        }
        em.blk_end = mb.end;
        ek = edits.partition_point(|e| e.gap < mb.start);
        // A block that only traps: one per function. Later ones are the
        // first one, when nothing falls through to them.
        if mb.end - mb.start == 1
            && matches!(lc.insts[mb.start as usize], MInst::Trap { code, .. } if code < whizzler_ir::TRAP_BRK_IMM)
            && !(ek < edits.len() && edits[ek].gap <= mb.start)
        {
            if em.trap_at == NONE {
                em.trap_at = em.code.len() as u32;
            } else if !em.long_branches && em.no_fallthrough() {
                label_off[mb.id as usize] = em.trap_at;
                em.bound[mb.id as usize] = em.trap_at;
                em.last_cmp = None;
                prev_targets.clear();
                continue;
            }
        }
        // A block that only returns, when nothing falls through to it, is
        // the epilogue emitted before: branches to it go there, instead
        // of to a branch to it (or to another copy of a short epilogue).
        if mb.end - mb.start == 1
            && matches!(lc.insts[mb.start as usize], MInst::Ret { .. })
            && !(ek < edits.len() && edits[ek].gap <= mb.start)
            && em.epilogue_at != NONE
            && !em.long_branches
            && em.no_fallthrough()
        {
            label_off[mb.id as usize] = em.epilogue_at;
            em.bound[mb.id as usize] = em.epilogue_at;
            em.last_cmp = None;
            prev_targets.clear();
            continue;
        }
        label_off[mb.id as usize] = em.code.len() as u32;
        em.cold = lc.cold_ids.get(mb.id as usize).copied().unwrap_or(false);
        let in_loop = lc.order.get(mb.id as usize)
            .and_then(|b| lc.loop_of.get(b.index()))
            .is_some_and(|&l| l != NONE)
            || (mb.id as usize >= lc.order.len()
                && mb.end > mb.start
                && matches!(lc.insts[mb.end as usize - 1], MInst::Jump { target }
                    if lc.order.get(forward[target as usize] as usize)
                        .and_then(|b| lc.loop_of.get(b.index()))
                        .is_some_and(|&l| l != NONE)));
        em.block_cold.push((em.code.len() as u32, u8::from(em.cold) | (u8::from(in_loop) << 1)));
        em.bound[mb.id as usize] = em.code.len() as u32;
        // A line-table row where the block starts, whatever the row
        // before it is (code moves after emission, block by block): the
        // block's location, or the first one of its instructions. (The
        // prologue keeps the function's line.)
        if dbg || !lc.block_locs.is_empty() {
            em.cur_row = 0;
            let loc = match lc.block_locs.get(mb.id as usize) {
                Some(&loc) if loc != 0 => loc,
                _ => inst_locs.get(mb.start as usize..mb.end as usize).and_then(|l| l.iter().copied().find(|&l| l != 0)).unwrap_or(0),
            };
            if !em.code.is_empty() {
                em.emit_line_row(loc);
            }
        }
        let next = live.get(pos + 1).map_or(NONE, |&n| lc.mblocks[n].id);
        let all_preds_seen = mb.id != entry_id
            && !pads[mb.id as usize]
            && npreds[mb.id as usize] > 0
            && seen_preds[mb.id as usize] == npreds[mb.id as usize];
        if !inherits {
            em.copies = [NO_COPY; 64];
            em.copies_active = 0;
            em.copy_sources = 0;
            em.last_cmp = None;
        }
        if all_preds_seen {
            em.constants = in_const[mb.id as usize];
        } else if !inherits {
            em.constants.known = 0;
        }
        targets_of(mb, prev_targets);
        let mut last_cond_br: Option<MInst> = None;
        let mut did_copied_test: Option<(u32, u32)> = None;
        let mut skip_at = NONE;
        // An increment held back for the access that absorbs it (see
        // `writeback_at`): its position, the access's, the word.
        let mut bumped: Option<(u32, u32, u32)> = None;
        // Constants materialized straight into the registers of the block
        // parameters they are passed to (see `const_arg_forward`): the
        // register the allocator gave them, their vreg.
        let mut fwd: smallvec::SmallVec<[(PReg, u32); 4]> = smallvec::SmallVec::new();
        for i in mb.start..mb.end {
            em.at = i;
            // A line-table row where the source location changes.
            if dbg {
                em.emit_line_row(inst_locs[i as usize]);
            }
            while ek < edits.len() && edits[ek].gap < i {
                ek += 1;
            }
            let gap_start = ek;
            let mut gap_end = ek;
            while gap_end < edits.len() && edits[gap_end].gap == i {
                gap_end += 1;
            }
            while ek < gap_end {
                em.last_cmp = None;
                let e = edits[ek];
                let vec = e.class == RegClass::Vector;
                if i + 1 == mb.end
                    && let Loc::Reg(a) = e.from
                    && let Some(&(_, v)) = fwd.iter().find(|x| x.0 == a)
                {
                    em.emit_rematerialize(v, e.to)?;
                    ek += 1;
                    continue;
                }
                // Two reloads from, or two stores to, neighbouring spill
                // slots: one ldp / stp.
                if ek + 1 < gap_end
                    && let Some(word) = em.pair_edits(&edits[gap_start..gap_end], ek - gap_start)
                {
                    em.emit_word(word);
                    ek += 2;
                    continue;
                }
                match (e.from, e.to) {
                    (Loc::Reg(a), Loc::Reg(b)) if is_fpr(a) == is_fpr(b) => {
                        em.copy(b, a);
                    }
                    (Loc::Remat(v), to) => em.emit_rematerialize(v, to)?,
                    (_, Loc::Reg(b)) => {
                        em.invalidate_tracked_reg(b);
                        em.emit_edit(e.from, e.to, vec)?;
                    }
                    _ => em.emit_edit(e.from, e.to, vec)?,
                }
                ek += 1;
            }
            // Selects before the branch (after the allocator's moves).
            if i + 1 == mb.end && edge_csel::has_selects(selects, i) {
                let k = selects.partition_point(|s| s.gap < i);
                for s in selects[k..].iter().take_while(|s| s.gap == i) {
                    if let edge_csel::SelSrc::Temp(t, v) = s.src {
                        em.emit_rematerialize(v, Loc::Reg(t))?;
                        em.last_cmp = None;
                    }
                    let mi = s.inst();
                    em.track_flags(&mi);
                    em.emit_inst(&mi, next, forward, &lc.jt_targets)?;
                    em.invalidate_copies_after_inst(&mi);
                }
            }
            let mi = lc.insts[i as usize];
            if i == skip_at {
                skip_at = NONE;
                continue;
            }
            if let Some((at, j, word)) = bumped {
                if i == j {
                    bumped = None;
                    em.track_flags(&mi);
                    em.track_flags(&lc.insts[at as usize]);
                    em.invalidate_copies_after_inst(&mi);
                    em.invalidate_copies_after_inst(&lc.insts[at as usize]);
                    em.emit_word(word);
                    continue;
                }
            } else if skip_at == NONE
                && let Some((j, word, bump_first)) = writeback_at(lc, edits, ek, i, mb.end, !em.no_bumped)
            {
                if bump_first {
                    bumped = Some((i, j, word));
                } else {
                    em.track_flags(&mi);
                    em.track_flags(&lc.insts[j as usize]);
                    em.invalidate_copies_after_inst(&mi);
                    em.invalidate_copies_after_inst(&lc.insts[j as usize]);
                    em.emit_word(word);
                    skip_at = j;
                }
                continue;
            }
            // A constant whose register is written again before any read
            // (a hoisted constant whose interval was split right away).
            if let MInst::LoadConst { rd, .. } = mi
                && overwritten_before_read(lc, &edits[ek..], i + 1, mb.end, rd.to_preg())
            {
                continue;
            }
            if let MInst::LoadConst { rd, value, .. } = mi
                && !em.no_const_forward
                && let Some(v) = const_arg_forward(lc, em.remat_def, em.arg_only, edits, i, mb, rd.to_preg(), value, em.infos)
            {
                fwd.push((rd.to_preg(), v));
                continue;
            }
            // Compute a value and its comparison in one flag-setting ALU
            // instruction. A comparison of the result with zero can share N/Z
            // only when the subsequent condition cannot observe carry/overflow.
            if skip_at == NONE && bumped.is_none()
                && let Some((j, fused, exact)) = alu_compare_at(lc, &edits[ek..], i, mb.end)
            {
                em.emit_inst(&fused, next, forward, &lc.jt_targets)?;
                em.invalidate_copies_after_inst(&mi);
                em.last_cmp = exact.then_some(lc.insts[j as usize]);
                skip_at = j;
                continue;
            }
            // A compare identical to the last one, with neither the flags
            // nor its registers changed since, is redundant (`a < b` then
            // `a == b` on the same operands, as in tuple comparisons).
            if is_compare(&mi) {
                if em.last_cmp == Some(mi) {
                    continue;
                }
                // Fold terminal immediate compares after allocation and edge copies.
                if i + 2 == mb.end
                    && skip_at == NONE
                    && bumped.is_none()
                    && edits.get(ek).is_none_or(|e| e.gap != i + 1)
                    && !edge_csel::has_selects(selects, i + 1)
                    && let MInst::CondBr { kind: CondBrKind::Cond(c), taken, not_taken } = lc.insts[i as usize + 1]
                    && let Some(take) = constant_compare(&em.constants, mi, c)
                {
                    let jump = MInst::Jump { target: if take { taken } else { not_taken } };
                    em.emit_inst(&jump, next, forward, &lc.jt_targets)?;
                    em.last_cmp = None;
                    skip_at = i + 1;
                    continue;
                }
                // With a register that holds zero, the block's last compare
                // and its branch (with no move between them) are one `cbz`.
                if i + 2 == mb.end
                    && skip_at == NONE
                    && bumped.is_none()
                    && edits.get(ek).is_none_or(|e| e.gap != i + 1)
                    && !edge_csel::has_selects(selects, i + 1)
                    && let Some(br) = em.zero_test(&mi, &lc.insts[i as usize + 1])
                {
                    em.emit_inst(&br, next, forward, &lc.jt_targets)?;
                    last_cond_br = Some(br);
                    em.last_cmp = None;
                    skip_at = i + 1;
                    continue;
                }
                em.emit_inst(&mi, next, forward, &lc.jt_targets)?;
                em.invalidate_copies_after_inst(&mi);
                em.last_cmp = Some(mi);
                continue;
            }
            // A jump to a block that is only a test (a loop entered at
            // the test below its body), one of whose sides is the next
            // block: the test is copied here and falls through, instead of
            // two taken branches to get there.
            if let MInst::Jump { .. } = mi
                && i + 1 == mb.end
                && let Some((a, b, ti)) = copied_test(mb, next)
            {
                did_copied_test = Some((a, b));
                let tb = &lc.mblocks[ti as usize];
                // (A compare with the zero the moves above just set, as
                // the index of a loop that starts at zero: one `cbz`.)
                let (cmp, br) = (lc.insts[tb.start as usize], lc.insts[tb.end as usize - 1]);
                if tb.end - tb.start == 2
                    && let MInst::CondBr { kind: CondBrKind::Cond(c), taken, not_taken } = br
                    && let Some(take) = constant_compare(&em.constants, cmp, c)
                {
                    // Only this incoming edge has the known value. Keep the
                    // original loop test for subsequent iterations.
                    let jump = MInst::Jump { target: if take { taken } else { not_taken } };
                    em.emit_inst(&jump, next, forward, &lc.jt_targets)?;
                } else if tb.end - tb.start == 2
                    && let Some(z) = em.zero_test(&cmp, &br)
                {
                    em.emit_inst(&z, next, forward, &lc.jt_targets)?;
                } else {
                    for j in tb.start..tb.end {
                        em.emit_inst(&lc.insts[j as usize], next, forward, &lc.jt_targets)?;
                    }
                }
                em.last_cmp = None;
                continue;
            }
            if repeated_extension(lc, edits, i, mb.start) {
                continue;
            }
            em.track_flags(&mi);
            match mi {
                MInst::Mov { rd, rm: rn } | MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => {
                    em.copy(rd.to_preg(), rn.to_preg());
                }
                MInst::LoadConst { sz, rd, value } => em.int_const(hw_encoding(rd.to_preg()), value, sz),
                MInst::CondBr { kind, taken, not_taken } => {
                    let folded = match kind {
                        CondBrKind::Zero(r, sz) => em.constants.get(r.to_preg()).map(|v| {
                            let z = if sz == Size::W { v as u32 == 0 } else { v == 0 };
                            if z { taken } else { not_taken }
                        }),
                        CondBrKind::NotZero(r, sz) => em.constants.get(r.to_preg()).map(|v| {
                            let nz = if sz == Size::W { v as u32 != 0 } else { v != 0 };
                            if nz { taken } else { not_taken }
                        }),
                        CondBrKind::TestBit(r, bit, set) => em.constants.get(r.to_preg()).map(|v| {
                            let b = (v >> bit) & 1 != 0;
                            if b == set { taken } else { not_taken }
                        }),
                        CondBrKind::Cond(_) => None,
                    };
                    if let Some(target) = folded {
                        em.emit_inst(&MInst::Jump { target }, next, forward, &lc.jt_targets)?;
                    } else {
                        last_cond_br = Some(mi);
                        em.emit_inst(&mi, next, forward, &lc.jt_targets)?;
                    }
                    em.invalidate_copies_after_inst(&mi);
                }
                _ => {
                    em.emit_inst(&mi, next, forward, &lc.jt_targets)?;
                    em.invalidate_copies_after_inst(&mi);
                }
            }
        }
        let mut prop = |tgt: u32, c: &IntConstants| {
            let t = tgt as usize;
            if seen_preds[t] == 0 {
                in_const[t] = *c;
            } else {
                in_const[t].intersect(c);
            }
            seen_preds[t] += 1;
        };
        if let Some((a, b)) = did_copied_test {
            let empty = IntConstants::default();
            for &t in prev_targets.iter() {
                prop(t, &empty);
            }
            prop(a, &empty);
            prop(b, &empty);
        } else {
            let fact = if let Some(MInst::CondBr { kind, taken, not_taken }) = last_cond_br {
                let (tk, ft) = (forward[taken as usize], forward[not_taken as usize]);
                if tk != ft {
                    match kind {
                        CondBrKind::NotZero(r, Size::X) => Some((ft, r.to_preg(), 0u64)),
                        CondBrKind::Zero(r, Size::X) => Some((tk, r.to_preg(), 0u64)),
                        CondBrKind::Cond(cc @ (Cond::Eq | Cond::Ne)) => match em.last_cmp {
                            Some(MInst::AluRRImm12 { op: op @ (AluOp::Subs | AluOp::Adds), sz: Size::X, rd, rn, imm, lsl12 })
                                if rd == zero_reg() =>
                            {
                                let raw = if lsl12 { u64::from(imm) << 12 } else { u64::from(imm) };
                                let val = if op == AluOp::Subs { raw } else { raw.wrapping_neg() };
                                let tgt = if cc == Cond::Eq { tk } else { ft };
                                Some((tgt, rn.to_preg(), val))
                            }
                            Some(MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd, rn, rm })
                                if rd == zero_reg() =>
                            {
                                let tgt = if cc == Cond::Eq { tk } else { ft };
                                match em.constants.get(rm.to_preg()) {
                                    Some(v) => Some((tgt, rn.to_preg(), v)),
                                    None => em.constants.get(rn.to_preg()).map(|v| (tgt, rm.to_preg(), v)),
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };
            for &t in prev_targets.iter() {
                if let Some((ftgt, r, v)) = fact && t == ftgt {
                    let mut c = em.constants;
                    c.set(r, Some(v));
                    prop(t, &c);
                } else {
                    prop(t, &em.constants);
                }
            }
        }
    }
    Ok(())
}

/// Integer results whose destination is independent of their inputs. Each of
/// these instructions reads its inputs before writing the result, even when
/// the new destination doubles as an input (e.g. the base of a load).
fn copyable_result(mi: &mut MInst) -> Option<&mut Reg> {
    match mi {
        MInst::AluRRR { rd, .. } | MInst::AluRRRShift { rd, .. } | MInst::AluRRRExt { rd, .. }
        | MInst::AluRRImm12 { rd, .. } | MInst::AluRRImmLogic { rd, .. } | MInst::AluRRRR { rd, .. }
        | MInst::BitRR { rd, .. } | MInst::Bfm { rd, .. } | MInst::Extr { rd, .. }
        | MInst::LoadConst { rd, .. } | MInst::Mov { rd, .. } | MInst::CSel { rd, .. }
        | MInst::Load { rd, .. } | MInst::StackAddr { rd, .. } | MInst::SymbolAddr { rd, .. }
        | MInst::MovFromFpu { rd, .. } | MInst::FpuToInt { rd, .. }
        | MInst::VecGetHi { rd, .. } | MInst::VecUmov { rd, .. } => Some(rd),
        MInst::LoadAcquire { rt, .. } => Some(rt),
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum AllocSite {
    Inst(usize),
    Edit(usize),
}

/// Find the definition of `src` that can write `dst` directly. Nothing
/// between it and the copy may read or write either register.
fn copy_producer(
    recent: impl Iterator<Item = AllocSite>, lc: &LowerCtx, edits: &[Edit], src: PReg, dst: PReg,
) -> Option<AllocSite> {
    let touches = |r| r == src || r == dst;
    for site in recent {
        match site {
            AllocSite::Inst(j) => {
                let mut mi = lc.insts[j];
                if copyable_result(&mut mi).is_some_and(|r| r.to_preg() == src) {
                    return Some(site);
                }
                if mi.is_call() || matches!(mi, MInst::Raw { .. } | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump { .. }
                    | MInst::CondBr { .. } | MInst::Invoke { .. } | MInst::JumpTable { .. } | MInst::Trap { .. }) {
                    break;
                }
                let mut hit = false;
                mi.visit_operands_ref(&lc.call_infos, |r, _| hit |= touches(r.to_preg()));
                if hit { break; }
            }
            AllocSite::Edit(j) => {
                let e = edits[j];
                if e.class == RegClass::Int && e.to == Loc::Reg(src) { return Some(site); }
                if [e.from, e.to].iter().any(|loc| matches!(loc, Loc::Reg(r) if touches(*r))) { break; }
            }
        }
    }
    None
}

/// Coalesce a physical definition and a copy across up to seven unrelated
/// instructions or allocator edits. Keep instruction indices intact for
/// rematerialization and branch fixups. A self-copy emits no code.
fn fold_result_copies(lc: &mut LowerCtx, edits: &mut Vec<Edit>) {
    let int = |r: PReg| is_allocatable_preg(r) && !is_fpr(r);
    const WINDOW: usize = 16;
    let mut recent_buf = [AllocSite::Inst(0); WINDOW];
    let mut k = 0usize;
    for mb in &lc.mblocks {
        let mut r_head = 0usize;
        let mut r_len = 0usize;
        if k > 0 && edits[k - 1].gap >= mb.start {
            k = edits.partition_point(|e| e.gap < mb.start);
        } else {
            while k < edits.len() && edits[k].gap < mb.start {
                k += 1;
            }
        }
        for i in mb.start..mb.end {
            let first = k;
            while k < edits.len() && edits[k].gap == i { k += 1; }
            for site in (first..k).map(AllocSite::Edit).chain(std::iter::once(AllocSite::Inst(i as usize))) {
                let copy = match site {
                    AllocSite::Inst(j) => match lc.insts[j] {
                        MInst::Mov { rd, rm } => Some((rd.to_preg(), rm.to_preg())),
                        MInst::FMov { rd, rn } | MInst::VMov { rd, rn } if rd == rn => continue,
                        _ => None,
                    },
                    AllocSite::Edit(j) => match edits[j] {
                        Edit { to: Loc::Reg(d), from: Loc::Reg(s), class: RegClass::Int, .. } => Some((d, s)),
                        _ => None,
                    },
                };
                if let Some((d, s)) = copy {
                    if d == s { continue; }
                    if int(d) && int(s) {
                        let rev_iter = (0..r_len).rev().map(|o| recent_buf[(r_head + o) % WINDOW]);
                        if let Some(producer) = copy_producer(rev_iter, lc, edits, s, d) {
                            let (start, rest) = match site {
                                AllocSite::Inst(_) => (i + 1, &edits[k..]),
                                AllocSite::Edit(j) => (i, &edits[j + 1..]),
                            };
                            if overwritten_before_read(lc, rest, start, mb.end.min(start.saturating_add(32)), s) {
                                match producer {
                                    AllocSite::Inst(j) => *copyable_result(&mut lc.insts[j]).unwrap() = Reg::preg(d),
                                    AllocSite::Edit(j) => edits[j].to = Loc::Reg(d),
                                }
                                match site {
                                    AllocSite::Inst(j) => lc.insts[j] = MInst::Mov { rd: Reg::preg(d), rm: Reg::preg(d) },
                                    AllocSite::Edit(j) => edits[j].from = Loc::Reg(d),
                                }
                                continue;
                            }
                        }
                    }
                }
                if r_len == WINDOW {
                    recent_buf[r_head] = site;
                    r_head = (r_head + 1) % WINDOW;
                } else {
                    recent_buf[(r_head + r_len) % WINDOW] = site;
                    r_len += 1;
                }
            }
        }
    }
    edits.retain(|e| e.from != e.to);
}

/// Look for a kill of `r` before its next use. `edits` starts immediately
/// after the definition or copy being checked, possibly part-way through a
/// gap. Successors may read any live-out. Calls and returns have ABI uses.
fn overwritten_before_read(lc: &LowerCtx, edits: &[Edit], start: u32, end: u32, r: PReg) -> bool {
    if !is_allocatable_preg(r) { return false; }
    let mut k = 0;
    for j in start..end {
        while k < edits.len() && edits[k].gap == j {
            let e = edits[k];
            if e.from == Loc::Reg(r) { return false; }
            if e.to == Loc::Reg(r) { return true; }
            k += 1;
        }
        let mi = &lc.insts[j as usize];
        if matches!(*mi, MInst::Mov { rd, rm } if rd == rm) { continue; }
        let (mut used, mut def) = (false, false);
        mi.visit_operands_ref(&lc.call_infos, |x, kind| {
            if x.to_preg() == r {
                if kind == OperandKind::Use { used = true; } else { def = true; }
            }
        });
        if used { return false; }
        if def || matches!(*mi, MInst::Ret { .. } | MInst::TailCall { .. }) { return true; }
        if let Some(clobbers) = mi.clobbers(&lc.call_infos) { return clobbers.contains(r); }
        if matches!(*mi, MInst::Jump { .. } | MInst::Invoke { .. } | MInst::CondBr { .. } | MInst::JumpTable { .. } | MInst::Raw { .. } | MInst::Trap { .. }) {
            return false;
        }
    }
    false
}

/// The constant defined into `r` by instruction `i` of block `mb` is only
/// read by the allocator's moves before the block's final jump (it is
/// passed to block parameters and nothing else): the vreg of the constant.
/// Those moves then materialize the constant in their destinations and
/// the definition is dropped: `mov x9, #0; mov x21, x9; b` is
/// `mov x21, #0; b`.
#[allow(clippy::too_many_arguments)]
fn const_arg_forward(
    lc: &LowerCtx,
    remat_def: &[u32],
    arg_only: &[bool],
    edits: &[whizzler_codegen::Edit],
    i: u32,
    mb: &crate::lower::MBlock,
    r: PReg,
    value: u64,
    infos: &[CallInfo],
) -> Option<u32> {
    const WINDOW: u32 = 16;
    let last = mb.end - 1;
    if i >= last || last - i > WINDOW || !matches!(lc.insts[last as usize], MInst::Jump { .. }) {
        return None;
    }
    let (mut v, mut n) = (NONE, 0);
    for &a in &lc.args_pool[mb.args.0 as usize..mb.args.1 as usize] {
        if remat_def[a.index()] == i {
            v = a.0;
            n += 1;
        }
    }
    // (Several destinations: only when one instruction loads the constant.)
    if n == 0 || !arg_only[v as usize] || (n > 1 && value > 0xffff) {
        return None;
    }
    // Nothing between the definition and the jump touches the register.
    for j in i + 1..last {
        let mut mi = lc.insts[j as usize];
        if mi.clobbers(infos).is_some() {
            return None;
        }
        let mut hit = false;
        mi.visit_operands(infos, &mut |x, _| hit |= x.to_preg() == r);
        if hit {
            return None;
        }
    }
    // Its only readers are the moves at the jump, one per argument, each
    // into a register.
    let mut k = edits.partition_point(|e| e.gap <= i);
    let mut reads = 0;
    while k < edits.len() && edits[k].gap <= last {
        let e = edits[k];
        if e.from == Loc::Reg(r) {
            if e.gap != last || e.class != RegClass::Int || !matches!(e.to, Loc::Reg(_) | Loc::Scratch) {
                return None;
            }
            reads += 1;
        } else if e.to == Loc::Reg(r) && reads < n {
            return None;
        }
        k += 1;
    }
    (reads == n).then_some(v)
}

/// Window searched after a load/store for the increment of its base.
const POST_INDEX_WINDOW: u32 = 4;

/// Fuse an access with an increment of its base before or after it, when
/// the access is at the old address (post-index) or at the new one
/// (pre-index). Only the increment moves. Intervening instructions must leave
/// its register untouched, and each gap must be free of allocator edits.
fn writeback_at(lc: &LowerCtx, edits: &[Edit], ek: usize, i: u32, end: u32, allow_bump_first: bool) -> Option<(u32, u32, bool)> {
    let first = lc.insts[i as usize];
    let (base, bump_first) = match first {
        MInst::Load { mem, .. } | MInst::Store { mem, .. } | MInst::LoadPair { mem, .. } | MInst::StorePair { mem, .. } => {
            let AMode::RegOff { rn, .. } = mem else { return None };
            (rn, false)
        }
        _ if allow_bump_first => (base_increment(first)?.0, true),
        _ => return None,
    };
    if !is_allocatable_preg(base.to_preg()) { return None; }
    // Most accesses are fields. One already at the new address fuses with
    // the next instruction only.
    let first_off = match first {
        MInst::Load { mem: AMode::RegOff { off, .. }, .. }
        | MInst::Store { mem: AMode::RegOff { off, .. }, .. }
        | MInst::LoadPair { mem: AMode::RegOff { off, .. }, .. }
        | MInst::StorePair { mem: AMode::RegOff { off, .. }, .. } => off,
        _ => 0,
    };
    let window = if first_off == 0 { POST_INDEX_WINDOW } else { 1 };
    for j in i + 1..end.min(i + 1 + window) {
        if edits.get(ek).is_some_and(|e| e.gap <= j) { break; }
        let mut other = lc.insts[j as usize];
        let (access, bump) = if bump_first { (other, first) } else { (first, other) };
        if let Some((rn, k)) = base_increment(bump)
            && rn == base
            && let Some(word) = writeback_word(access, base, bump_first, k)
        {
            return Some((j, word, bump_first));
        }
        if other.is_call() || matches!(other, MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump { .. }
            | MInst::Invoke { .. } | MInst::CondBr { .. } | MInst::JumpTable { .. } | MInst::Trap { .. } | MInst::Raw { .. } | MInst::CompilerBarrier)
        {
            break;
        }
        let mut touches = false;
        other.visit_operands(&lc.call_infos, &mut |r, _| touches |= *r == base);
        if touches { break; }
    }
    None
}

fn base_increment(mi: MInst) -> Option<(Reg, i32)> {
    let MInst::AluRRImm12 { op: op @ (AluOp::Add | AluOp::Sub), sz: Size::X, rd, rn, imm, lsl12: false } = mi else { return None };
    (rd == rn && imm != 0).then_some((rn, if op == AluOp::Add { i32::from(imm) } else { -i32::from(imm) }))
}

/// The access that also adds `bump` to its base. `bumped`: its offset is
/// from the new base.
fn writeback_word(access: MInst, base: Reg, bumped: bool, bump: i32) -> Option<u32> {
    let h = |r: Reg| hw_encoding(r.to_preg());
    let mode = |mem| {
        let AMode::RegOff { rn, off } = mem else { return None };
        // From the old base.
        let off = if bumped { off.checked_add(bump.into())? } else { off };
        if rn != base { None } else if off == 0 { Some(1) } else { (off == i64::from(bump)).then_some(3) }
    };
    let (MInst::Load { mem, .. } | MInst::Store { mem, .. } | MInst::LoadPair { mem, .. } | MInst::StorePair { mem, .. }) = access else {
        return None;
    };
    let mode = mode(mem)?;
    match access {
        MInst::Load { op, rd, .. } if rd != base && (-256..256).contains(&bump) =>
            Some(enc_ldst_simm9(ldst_base_load(op), h(rd), h(base), bump) | mode << 10),
        MInst::Store { op, rt, .. } if rt != base && (-256..256).contains(&bump) =>
            Some(enc_ldst_simm9(ldst_base_store(op), h(rt), h(base), bump) | mode << 10),
        MInst::LoadPair { op, rd1, rd2, .. } if rd1 != rd2 && rd1 != base && rd2 != base && pair_fits(i64::from(bump), 1 << op.log2()) =>
            Some(enc_pair(true, is_fpr(rd1.to_preg()), op.log2(), mode, h(rd1), h(rd2), h(base), bump)),
        MInst::StorePair { op, rt1, rt2, .. } if rt1 != base && rt2 != base && pair_fits(i64::from(bump), 1 << op.log2()) =>
            Some(enc_pair(false, is_fpr(rt1.to_preg()), op.log2(), mode, h(rt1), h(rt2), h(base), bump)),
        _ => None,
    }
}

fn alu_fields(mi: &mut MInst) -> Option<(&mut AluOp, &mut Reg, Size)> {
    match mi {
        MInst::AluRRR { op, rd, sz, .. } | MInst::AluRRRShift { op, rd, sz, .. } | MInst::AluRRRExt { op, rd, sz, .. }
        | MInst::AluRRImm12 { op, rd, sz, .. } | MInst::AluRRImmLogic { op, rd, sz, .. } => Some((op, rd, *sz)),
        _ => None,
    }
}

/// Move the setting of NZCV back to its producer. Instructions between
/// them may neither read nor write flags. Allocator edits preserve flags
/// but may change the value that the compare would read.
fn alu_compare_at(lc: &LowerCtx, edits: &[Edit], i: u32, end: u32) -> Option<(u32, MInst, bool)> {
    let mut alu = lc.insts[i as usize];
    let (op, rd, _) = alu_fields(&mut alu)?;
    let rd = *rd;
    if !matches!(*op, AluOp::Add | AluOp::Adds | AluOp::Sub | AluOp::Subs | AluOp::And | AluOp::Ands)
        || !is_allocatable_preg(rd.to_preg())
    {
        return None;
    }
    // The operation's inputs: a compare that recomputes the operation
    // itself (`sub x9, x1, x2; ...; cmp x1, x2`) reads them again, so they
    // must survive the gap as well.
    let mut inputs: smallvec::SmallVec<[PReg; 2]> = smallvec::SmallVec::new();
    alu.visit_operands(&lc.call_infos, &mut |r, k| {
        if k == OperandKind::Use {
            inputs.push(r.to_preg());
        }
    });
    let mut edits = edits.iter().peekable();
    let mut adjacent = true;
    let mut inputs_kept = true;
    for j in i + 1..end.min(i + 9) {
        while let Some(e) = edits.next_if(|e| e.gap == j) {
            if e.to == Loc::Reg(rd.to_preg()) { return None; }
            if matches!(e.to, Loc::Reg(r) if inputs.contains(&r)) { inputs_kept = false; }
            adjacent = false;
        }
        let next = lc.insts[j as usize];
        if is_compare(&next) {
            // CMP of the result only needs the result to survive the gap;
            // recomputing the operation needs its inputs unchanged too.
            // Every instruction between keeps the flags and reads none (see
            // below), so setting them earlier, at the operation, is the same.
            let of_result = matches!(next, MInst::AluRRImm12 { op: AluOp::Subs, rn, imm: 0, .. } if rn == rd);
            if !adjacent && !of_result && !inputs_kept {
                return None;
            }
            let (fused, exact) = alu_with_compare(alu, next, &lc.insts[j as usize + 1..end as usize])?;
            return Some((j, fused, exact));
        }
        if !keeps_flags(&next) || matches!(next, MInst::CSel { .. } | MInst::FpuCsel { .. } | MInst::CondBr { .. } | MInst::Jump { .. }) {
            break;
        }
        let mut changed = false;
        next.visit_operands_ref(&lc.call_infos, |r, k| {
            if k != OperandKind::Use {
                changed |= r == rd;
                inputs_kept &= !inputs.contains(&r.to_preg());
            }
        });
        if changed { break; }
        adjacent = false;
    }
    None
}

/// Returns the fused instruction and whether all four flags match `cmp`.
fn alu_with_compare(mut alu: MInst, cmp: MInst, after: &[MInst]) -> Option<(MInst, bool)> {
    let mut expected = alu;
    let (op, dst, sz) = alu_fields(&mut alu)?;
    let dst = *dst;
    if !is_allocatable_preg(dst.to_preg()) { return None; }
    *op = match *op {
        AluOp::Add | AluOp::Adds => AluOp::Adds,
        AluOp::Sub | AluOp::Subs => AluOp::Subs,
        AluOp::And | AluOp::Ands => AluOp::Ands,
        _ => return None,
    };
    let (cmp_op, cmp_dst, _) = alu_fields(&mut expected)?;
    *cmp_op = *op;
    *cmp_dst = zero_reg();
    if cmp == expected {
        let mut overwritten = false;
        expected.visit_operands_ref(&[], |r, kind| overwritten |= kind == OperandKind::Use && r == dst);
        return (!overwritten).then_some((alu, true));
    }
    if !matches!(cmp, MInst::AluRRImm12 { op: AluOp::Subs, sz: cmp_sz, rd, rn, imm: 0, .. } if cmp_sz == sz && rd == zero_reg() && rn == dst) {
        return None;
    }
    // CMP r,#0 supplies C=1 and V=0. Only N and Z are guaranteed to
    // agree. Check every reader up to a fresh flag definition or block
    // exit. The emitter forgets partial matches at the fusion site.
    let nz = |c| matches!(c, Cond::Eq | Cond::Ne | Cond::Mi | Cond::Pl);
    for mut mi in after.iter().copied().take(64) {
        match mi {
            MInst::CSel { cond, .. } | MInst::FpuCsel { cond, .. } if nz(cond) => continue,
            MInst::CSel { .. } | MInst::FpuCsel { .. } => return None,
            MInst::CCmp { cond, .. } | MInst::CCmpImm { cond, .. } | MInst::CondBr { kind: CondBrKind::Cond(cond), .. } =>
                return nz(cond).then_some((alu, false)),
            MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump { .. } | MInst::CondBr { .. }
            | MInst::Call { .. } | MInst::CallInd { .. } | MInst::FpuCmp { .. } => return Some((alu, false)),
            _ if keeps_flags(&mi) => continue,
            // Among ALU operations only ADDS/SUBS/ANDS fail keeps_flags.
            _ => return alu_fields(&mut mi).is_some().then_some((alu, false)),
        }
    }
    None
}

/// An extension or bit-field extraction (`uxtb`, `sxth`, `ubfx`...) into
/// a register other than its source that repeats one a few instructions
/// before it in the block, with neither register written since and no
/// allocator edit between: its destination still holds the result. A
/// compare lowered again for each of its users extends its operand again
/// (`uxtb w12, w11; cmp w12, w9, uxtb; csel ...; uxtb w12, w11; cmp w12,
/// w9, uxtb; csel ...`); without the second extension the second compare is
/// the first one too, and goes as well (`last_cmp`).
fn repeated_extension(lc: &LowerCtx, edits: &[Edit], i: u32, start: u32) -> bool {
    let mi = lc.insts[i as usize];
    let MInst::Bfm { rd, rn, .. } = mi else { return false };
    let (d, n) = (rd.to_preg(), rn.to_preg());
    if d == n || !is_allocatable_preg(d) || !is_allocatable_preg(n) {
        return false;
    }
    for p in (start.max(i.saturating_sub(8))..i).rev() {
        // No edit in the gaps after `p`, up to and including `i`'s.
        let k = edits.partition_point(|e| e.gap <= p);
        if edits.get(k).is_some_and(|e| e.gap <= i) {
            return false;
        }
        let prev = &lc.insts[p as usize];
        if *prev == mi {
            return true;
        }
        if matches!(*prev, MInst::Raw { .. }) || prev.clobbers(&lc.call_infos).is_some() {
            return false;
        }
        let mut hit = false;
        prev.visit_operands_ref(&lc.call_infos, |r, k| hit |= k != OperandKind::Use && (r.to_preg() == d || r.to_preg() == n));
        if hit {
            return false;
        }
    }
    false
}

// Called for compares with a discarded destination only. In the immediate
// SUBS encoding register 31 denotes SP, so never interpret it as zero.
fn constant_compare(constants: &IntConstants, mi: MInst, cond: Cond) -> Option<bool> {
    let (sz, lhs, rhs) = match mi {
        MInst::AluRRImm12 { op: AluOp::Subs, sz, rn, imm, lsl12, .. } if rn != zero_reg() => {
            (sz, constants.get(rn.to_preg())?, u64::from(imm) << if lsl12 { 12 } else { 0 })
        }
        MInst::AluRRImmLogic { op: AluOp::Ands, sz, rn, bits, .. }
            if matches!(cond, Cond::Eq | Cond::Ne) =>
        {
            (sz, constants.get(rn.to_preg())? & decode_logical_imm(bits, sz)?, 0)
        }
        _ => return None,
    };
    compare_values(sz, lhs, rhs, cond)
}

fn compare_values(sz: Size, lhs: u64, rhs: u64, cond: Cond) -> Option<bool> {
    let (a, b) = if sz == Size::W { (lhs as u32 as u64, rhs as u32 as u64) } else { (lhs, rhs) };
    let signed = |v: u64| if sz == Size::W { v as i32 as i64 } else { v as i64 };
    Some(match cond {
        Cond::Eq => a == b,
        Cond::Ne => a != b,
        Cond::Hs => a >= b,
        Cond::Lo => a < b,
        Cond::Hi => a > b,
        Cond::Ls => a <= b,
        Cond::Ge => signed(a) >= signed(b),
        Cond::Lt => signed(a) < signed(b),
        Cond::Gt => signed(a) > signed(b),
        Cond::Le => signed(a) <= signed(b),
        _ => return None,
    })
}

#[test]
fn compare_respects_operand_width_and_signedness() {
    assert_eq!(compare_values(Size::W, 1 << 32, 0, Cond::Eq), Some(true));
    assert_eq!(compare_values(Size::W, 1 << 31, 32, Cond::Lt), Some(true));
    assert_eq!(compare_values(Size::W, 1 << 31, 32, Cond::Lo), Some(false));
    assert_eq!(compare_values(Size::X, 1 << 31, 32, Cond::Lt), Some(false));
    assert_eq!(compare_values(Size::X, 0, 32, Cond::Ge), Some(false));
    assert_eq!(compare_values(Size::X, 0, 32, Cond::Vs), None);
}

/// A flag-setting compare with no other effect.
fn is_compare(mi: &MInst) -> bool {
    let s = |op: AluOp, rd: Reg| matches!(op, AluOp::Subs | AluOp::Adds | AluOp::Ands) && rd == zero_reg();
    match *mi {
        MInst::AluRRR { op, rd, .. }
        | MInst::AluRRRShift { op, rd, .. }
        | MInst::AluRRRExt { op, rd, .. }
        | MInst::AluRRImm12 { op, rd, .. }
        | MInst::AluRRImmLogic { op, rd, .. } => s(op, rd),
        MInst::FpuCmp { .. } => true,
        _ => false,
    }
}

/// Instructions that leave the flags alone.
fn keeps_flags(mi: &MInst) -> bool {
    let s = |op: AluOp| matches!(op, AluOp::Subs | AluOp::Adds | AluOp::Ands);
    match *mi {
        MInst::AluRRR { op, .. }
        | MInst::AluRRRShift { op, .. }
        | MInst::AluRRRExt { op, .. }
        | MInst::AluRRImm12 { op, .. }
        | MInst::AluRRImmLogic { op, .. } => !s(op),
        MInst::AluRRRR { .. }
        | MInst::BitRR { .. }
        | MInst::Bfm { .. }
        | MInst::BfmInsert { .. }
        | MInst::Extr { .. }
        | MInst::LoadConst { .. }
        | MInst::Mov { .. }
        | MInst::StackAddr { .. }
        | MInst::SymbolAddr { .. }
        | MInst::CSel { .. }
        | MInst::Load { .. }
        | MInst::Store { .. }
        | MInst::LoadPair { .. }
        | MInst::StorePair { .. }
        | MInst::FpuRR { .. }
        | MInst::FpuRRR { .. }
        | MInst::FpuCsel { .. }
        | MInst::FMov { .. }
        | MInst::VMov { .. }
        | MInst::FpuLoadConst { .. }
        | MInst::MovToFpu { .. }
        | MInst::MovFromFpu { .. }
        | MInst::IntToFpu { .. }
        | MInst::FpuToInt { .. }
        | MInst::Jump { .. }
        | MInst::CondBr { .. } => true,
        _ => false,
    }
}

impl Emitter<'_> {
    /// Forgets the last compare when `mi` may change the flags or one of
    /// the compare's registers.
    fn track_flags(&mut self, mi: &MInst) {
        let Some(c) = self.last_cmp else { return };
        if !keeps_flags(mi) {
            self.last_cmp = None;
            return;
        }
        let mut used = 0u64;
        c.visit_operands_ref(self.infos, |r, _| {
            let p = r.to_preg().0;
            if p < 64 {
                used |= 1u64 << p;
            }
        });
        let mut hit = false;
        mi.visit_operands_ref(self.infos, |r, k| {
            if k != whizzler_codegen::OperandKind::Use {
                let p = r.to_preg().0;
                if p < 64 && used & (1u64 << p) != 0 {
                    hit = true;
                }
            }
        });
        if hit {
            self.last_cmp = None;
        }
    }

    // ------------------------------------------------- copy propagation

    /// Emit a full register copy from its original source. For example, two
    /// live copies of x0 can both read x0 without depending on one another.
    fn copy(&mut self, d: PReg, s: PReg) {
        if d == s || s == XZR && self.constants.get(d) == Some(0) {
            self.removed_moves += 1;
            return;
        }
        // Emitter scratch registers have implicit writes. Cross-bank moves
        // transfer only 64 bits and do not establish full-register equality.
        if !is_allocatable_preg(d) || !(is_allocatable_preg(s) || s == XZR) || is_fpr(d) != is_fpr(s) {
            self.invalidate_tracked_reg(d);
            self.mov_preg(d, s);
            return;
        }
        let root = match self.copies[s.index()] {
            NO_COPY => s,
            index => PReg(index),
        };
        if d == root || self.copies[d.index()] == root.0 {
            self.removed_moves += 1;
            return;
        }
        let value = self.constants.get(s);
        self.invalidate_tracked_reg(d);
        self.copies[d.index()] = root.0;
        self.copies_active |= 1u64 << d.0;
        self.copy_sources |= 1u64 << root.0;
        self.constants.set(d, value);
        self.mov_preg(d, root);
    }

    /// `cmp a, b` and the branch `b.cc` after it as one `cbz`/`cbnz` (or
    /// `tbz`/`tbnz` of the sign bit) when `a` or `b` holds zero: the loop
    /// test copied ahead of a loop whose index starts at zero, `mov x9, #0;
    /// cmp x21, x9; b.ls` (leave when `len <= i`), is `mov x9, #0; cbz x21`.
    /// The branch replaces both; the flags are then not set, so the caller
    /// forgets its last compare.
    fn zero_test(&self, cmp: &MInst, br: &MInst) -> Option<MInst> {
        let MInst::AluRRR { op: AluOp::Subs, sz, rd, rn, rm } = *cmp else { return None };
        let MInst::CondBr { kind: CondBrKind::Cond(c), taken, not_taken } = *br else { return None };
        if rd != zero_reg() {
            return None;
        }
        let sign: u8 = if sz == Size::W { 31 } else { 63 };
        let kind = if self.constants.get(rm.to_preg()) == Some(0) {
            // `a cc 0`: unsigned `a <= 0` is `a == 0`; signed `a < 0` is
            // its sign bit.
            match c {
                Cond::Eq | Cond::Ls => CondBrKind::Zero(rn, sz),
                Cond::Ne | Cond::Hi => CondBrKind::NotZero(rn, sz),
                Cond::Lt => CondBrKind::TestBit(rn, sign, true),
                Cond::Ge => CondBrKind::TestBit(rn, sign, false),
                _ => return None,
            }
        } else if self.constants.get(rn.to_preg()) == Some(0) {
            // `0 cc b`: unsigned `0 >= b` is `b == 0`; signed `0 > b` is
            // the sign bit of `b`.
            match c {
                Cond::Eq | Cond::Hs => CondBrKind::Zero(rm, sz),
                Cond::Ne | Cond::Lo => CondBrKind::NotZero(rm, sz),
                Cond::Gt => CondBrKind::TestBit(rm, sign, true),
                Cond::Le => CondBrKind::TestBit(rm, sign, false),
                _ => return None,
            }
        } else {
            return None;
        };
        Some(MInst::CondBr { kind, taken, not_taken })
    }

    /// `r` was overwritten: forget every copy relation involving it.
    #[inline]
    fn invalidate_tracked_reg(&mut self, r: PReg) {
        if !is_allocatable_preg(r) {
            return;
        }
        let bit = 1u64 << r.0;
        if r.0 < 32 && self.constants.known & (1u32 << r.0) != 0 {
            self.constants.set(r, None);
        }
        if self.copies_active & bit != 0 {
            self.copies[r.index()] = NO_COPY;
            self.copies_active &= !bit;
        }
        if self.copy_sources & bit != 0 {
            let mut active = self.copies_active;
            while active != 0 {
                let idx = active.trailing_zeros() as usize;
                active &= active - 1;
                if self.copies[idx] == r.0 {
                    self.copies[idx] = NO_COPY;
                    self.copies_active &= !(1u64 << idx);
                }
            }
            self.copy_sources &= !bit;
        }
    }

    /// Updates copy tracking after a non-move instruction.
    #[inline]
    fn invalidate_copies_after_inst(&mut self, mi: &MInst) {
        if self.copies_active == 0 && self.constants.known == 0 {
            return;
        }
        let mut defs = 0u64;
        if let Some(clobbers) = mi.clobbers(self.infos) {
            // Preserve callee-saved GPRs (`x19..x28`) across calls; invalidate
            // clobbered GPRs and all FPRs (`v8..v15` only save low 64 bits).
            let tracked = self.copies_active | self.copy_sources | u64::from(self.constants.known);
            defs = (clobbers.0[0] | (u64::MAX << 32)) & tracked;
        }
        mi.visit_operands_ref(self.infos, |r, k| {
            if k != whizzler_codegen::OperandKind::Use {
                let p = r.to_preg();
                if is_allocatable_preg(p) {
                    defs |= 1u64 << p.0;
                }
            }
        });
        while defs != 0 {
            let p = defs.trailing_zeros() as u8;
            defs &= defs - 1;
            self.invalidate_tracked_reg(PReg(p));
        }
    }

    #[inline]
    fn emit_word(&mut self, w: u32) {
        if self.far_base.is_some_and(|(base, _)| !keeps_address_regs(w, 16, base)) {
            self.far_base = None;
        }
        if self.page_base.is_some_and(|(base, _)| !keeps_address_regs(w, 17, base)) {
            self.page_base = None;
        }
        self.code.extend_from_slice(&w.to_le_bytes());
        self.num_insts += 1;
    }
    /// A line-table row at the call being emitted.
    #[inline]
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

    #[inline]
    fn code_offset(&self) -> u32 {
        self.code.len() as u32
    }

    /// The instruction emitted last never continues to the next one: `b`,
    /// `br`, `ret`, `brk`, or a call that does not return. (Not the `b` of
    /// a long conditional branch, `b.cc +8; b far`: the conditional one
    /// continues after it.)
    fn no_fallthrough(&self) -> bool {
        let n = self.code.len();
        if n < 4 {
            return false;
        }
        if self.dead_end == n as u32 {
            return true;
        }
        let word = |p: usize| u32::from_le_bytes([self.code[p], self.code[p + 1], self.code[p + 2], self.code[p + 3]]);
        let w = word(n - 4);
        if w & 0xfc00_0000 == 0x1400_0000 {
            return !(n >= 8 && is_long_branch_skip(word(n - 8)));
        }
        w & 0xffff_fc1f == 0xd61f_0000 || w == RET || w & 0xffe0_001f == 0xd420_0000
    }

    fn branch(&mut self, word: u32, label: u32, kind: FixKind) {
        self.fixups.push(Fixup { at: self.code_offset(), label, kind, src: self.at });
        self.emit_word(word);
    }

    // ----------------------------------------------------------- frame

    fn prologue(&mut self) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        let cs = fr.cs_size;
        let n = fr.pairs.len();
        if n == 0 {
            self.emit_word(enc_ldp_stp(false, false, 3, 29, 30, 31, -((16 + fr.varargs_home) as i32)));
        } else {
            let order = |(a, b): (PReg, PReg)| if fr.ms { (a, b) } else { (b, a) };
            let (a, _) = fr.pairs[n - 1];
            let (lo, hi) = order(fr.pairs[n - 1]);
            self.emit_word(enc_ldp_stp(false, is_fpr(a), 3, hw_encoding(lo), hw_encoding(hi), 31, -((16 + cs + fr.varargs_home) as i32)));
            for (k, &pair) in fr.pairs[..n - 1].iter().enumerate() {
                let (a, _) = pair;
                let (lo, hi) = order(pair);
                self.emit_word(enc_ldp_stp(false, is_fpr(a), 2, hw_encoding(lo), hw_encoding(hi), 31, (cs - 16 * (k as u32 + 1)) as i32));
            }
            self.emit_word(enc_ldp_stp(false, false, 2, 29, 30, 31, cs as i32));
        }
        // add x29, sp, #cs
        self.emit_word(enc_alu_imm12(AluOp::Add, Size::X, 29, 31, cs as u16, false));
        // The save area is immediately below the caller's stack arguments.
        // x0-x7 are volatile, so these stores need no unwind operations.
        if fr.varargs_home != 0 {
            for reg in (0..8).step_by(2) {
                self.emit_word(enc_ldp_stp(false, false, 2, reg, reg + 1, 29, (16 + 8 * reg) as i32));
            }
        }
        // Stack-clash protection (the inline form of `___chkstk_darwin` /
        // `-fstack-clash-protection`): sp never moves more than a page below
        // the last address touched, so a large frame cannot jump over the
        // guard page into another mapping. The `stp` above writes at the new
        // sp; the probes leave at most `STACK_PROBE_MAX_UNPROBED` bytes
        // untouched below it, so the next callee's `stp` (at most 16 + 160 +
        // 64 bytes further down) stays within a page of a touched address.
        // Pages are 4 KiB here even on Darwin (16 KiB pages): the smaller
        // interval is sound for both.
        let mut l = fr.locals;
        if l > 0 {
            // `sub sp, sp, #imm12` only reaches 4095: exactly 4096 takes the
            // page path (it used to encode as `sub sp, sp, #0`).
            if l >= STACK_PROBE_PAGE {
                let pages = l / STACK_PROBE_PAGE;
                if pages <= 8 {
                    for _ in 0..pages {
                        self.emit_word(enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, 1, true));
                        self.emit_word(STR_XZR_SP);
                    }
                } else {
                    materialize_const(17, pages as u64, Size::X, |w| self.emit_word(w));
                    let top = self.code_offset();
                    self.emit_word(enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, 1, true));
                    self.emit_word(STR_XZR_SP);
                    self.emit_word(enc_alu_imm12(AluOp::Subs, Size::X, 17, 17, 1, false));
                    let off = top as i64 - self.code_offset() as i64;
                    self.emit_word(enc_bcond(Cond::Ne, off));
                }
                l %= STACK_PROBE_PAGE;
            }
            if l > 0 {
                self.emit_word(enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, l as u16, false));
            }
        }
        // Realigning drops sp by up to `realign - 16` more bytes.
        let slack = fr.realign.saturating_sub(16);
        if l > 0 && l + slack > STACK_PROBE_MAX_UNPROBED {
            self.emit_word(STR_XZR_SP);
            l = 0;
        }
        if fr.realign > 0 {
            // mov x16, sp ; and sp, x16, #-align
            self.emit_word(enc_alu_imm12(AluOp::Add, Size::X, 16, 31, 0, false));
            let bits = logical_imm(!(fr.realign as u64 - 1), 64).unwrap();
            self.emit_word(enc_logic_imm(AluOp::And, Size::X, 31, 16, bits));
            if fr.realign > STACK_PROBE_PAGE {
                // Touch every page from the old sp (x16) down to the new one
                // with a non-destructive load (if locals == 0 and sp was
                // already aligned, sp still points at the saved frame record):
                //   mov x17, sp
                //   top: sub x16, x16, #1, lsl #12 ; cmp x16, x17
                //        csel x16, x16, x17, hi ; ldr xzr, [x16] ; b.hi top
                self.emit_word(enc_alu_imm12(AluOp::Add, Size::X, 17, 31, 0, false));
                let top = self.code_offset();
                self.emit_word(enc_alu_imm12(AluOp::Sub, Size::X, 16, 16, 1, true));
                self.emit_word(CMP_X16_X17);
                self.emit_word(CSEL_X16_X16_X17_HI);
                self.emit_word(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 31, 16, 0));
                let off = top as i64 - self.code_offset() as i64;
                self.emit_word(enc_bcond(Cond::Hi, off));
            } else if l + slack > STACK_PROBE_MAX_UNPROBED {
                self.emit_word(LDR_XZR_SP);
            }
        }
    }

    fn epilogue(&mut self) {
        self.restore_frame();
        self.emit_word(RET);
    }

    /// The epilogue a return here branches to instead of restoring the
    /// frame itself, or NONE: one emitted before, when the copy saved is
    /// long, or the return is cold, or the function has many hot returns
    /// (a big `match` whose arms each return). A hot return only goes to a
    /// hot copy. The branch is a body instruction, so the unwind
    /// information (the Windows epilogue list) only knows the copies.
    fn shared_epilogue(&self) -> u32 {
        let fr = self.frame;
        let len = if fr.needs_frame { 2 + fr.pairs.len() as u32 + (fr.locals > 0 || fr.realign > 0) as u32 } else { 1 };
        if len >= SHARED_EPILOGUE_MIN {
            return self.epilogue_at;
        }
        let returns = shared_epilogue_returns();
        if returns == 0 {
            NONE
        } else if self.cold {
            if len >= COLD_SHARED_EPILOGUE_MIN { self.epilogue_at } else { NONE }
        } else if len >= HOT_SHARED_EPILOGUE_MIN && self.hot_returns >= returns {
            self.hot_epilogue_at
        } else {
            NONE
        }
    }

    /// Epilogue without the final `ret`: callee-saved registers, fp/lr and
    /// sp are back to their values at entry.
    fn restore_frame(&mut self) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        if fr.ms {
            self.win_epilogues.push(self.code_offset());
        }
        let cs = fr.cs_size;
        if fr.locals > 0 || fr.realign > 0 {
            // sub sp, x29, #cs
            self.emit_word(enc_alu_imm12(AluOp::Sub, Size::X, 31, 29, cs as u16, false));
        }
        let n = fr.pairs.len();
        if n == 0 {
            self.emit_word(enc_ldp_stp(true, false, 1, 29, 30, 31, (16 + fr.varargs_home) as i32));
        } else {
            self.emit_word(enc_ldp_stp(true, false, 2, 29, 30, 31, cs as i32));
            let order = |(a, b): (PReg, PReg)| if fr.ms { (a, b) } else { (b, a) };
            for (k, &pair) in fr.pairs[..n - 1].iter().enumerate() {
                let (a, _) = pair;
                let (lo, hi) = order(pair);
                self.emit_word(enc_ldp_stp(true, is_fpr(a), 2, hw_encoding(lo), hw_encoding(hi), 31, (cs - 16 * (k as u32 + 1)) as i32));
            }
            let (a, _) = fr.pairs[n - 1];
            let (lo, hi) = order(fr.pairs[n - 1]);
            self.emit_word(enc_ldp_stp(true, is_fpr(a), 1, hw_encoding(lo), hw_encoding(hi), 31, (16 + cs + fr.varargs_home) as i32));
        }
    }

    // ----------------------------------------------------------- moves

    fn spill_off(&self, s: u32) -> i64 {
        (self.frame.spill_base + 8 * s) as i64
    }

    /// Two consecutive allocator moves one `ldp` / `stp` does: two reloads
    /// into different registers of one bank, or two stores, from or to two
    /// neighbouring 8-byte spill slots. Returns (load, first and second
    /// register, offset of the first slot from sp).
    fn edit_pair(&self, a: &whizzler_codegen::Edit, b: &whizzler_codegen::Edit) -> Option<(bool, PReg, PReg, i64)> {
        if a.class == RegClass::Vector || b.class == RegClass::Vector {
            return None;
        }
        let (load, ra, s, rb, t) = match (a.from, a.to, b.from, b.to) {
            (Loc::Stack(s), Loc::Reg(ra), Loc::Stack(t), Loc::Reg(rb)) if ra != rb => (true, ra, s, rb, t),
            (Loc::Reg(ra), Loc::Stack(s), Loc::Reg(rb), Loc::Stack(t)) => (false, ra, s, rb, t),
            _ => return None,
        };
        if is_fpr(ra) != is_fpr(rb) || ra.0 >= 64 || rb.0 >= 64 {
            return None;
        }
        let (lo, r1, r2) = if s + 1 == t {
            (s, ra, rb)
        } else if t + 1 == s {
            (t, rb, ra)
        } else {
            return None;
        };
        Some((load, r1, r2, self.spill_off(lo)))
    }

    /// `sp + off` is out of the reach of a pair of `size`-byte registers,
    /// from sp and from x29.
    fn is_far(&self, off: i64, size: i64) -> bool {
        !(off >= 0 && pair_fits(off, size)) && !self.distance_to_fp(off).is_some_and(|d| d % size == 0 && (1..=64 * size).contains(&d))
    }

    /// The offset from x16 of a pair at `base + off` that direct addressing
    /// cannot reach. x16 is the scratch register of the emitter: it holds
    /// `base + b` from the `add` emitted here until an instruction that is not
    /// known to keep both registers ([`keeps_address_regs`], checked by `put`),
    /// or the end of the block. The `add` is emitted when `more(b)`, the
    /// pairs that follow within reach of that base, pay for it:
    ///
    /// ```text
    ///     str x9, [sp, #0x370]           add x16, sp, #0x370
    ///     str x22, [sp, #0x378]          stp x9, x22, [x16]
    ///     str x21, [sp, #0x380]    =>    stp x21, x8, [x16, #16]
    ///     str x8, [sp, #0x388]
    /// ```
    fn far_pair_offset(&mut self, base: u32, off: i64, size: i64, more: impl FnOnce(&Self, i64) -> u32) -> Option<i64> {
        if let Some((b_reg, b)) = self.far_base
            && b_reg == base
            && pair_fits(off - b, size)
        {
            return Some(off - b);
        }
        if base == 16 || !(0..1 << 24).contains(&off) {
            return None;
        }
        let (b, cost) = far_base_of(off, size);
        if more(self, b) < cost {
            return None;
        }
        self.add_imm(16, base, b);
        self.far_base = Some((base, b));
        Some(off - b)
    }

    /// A vector access (a pair when `pair`) of `size`-byte registers at
    /// `sp + off` reaches it directly from sp or x29.
    fn is_near_vec_access(&self, off: i64, size: i64, pair: bool) -> bool {
        if pair {
            !self.is_far(off, size)
        } else {
            fits_ldst(off, size) || self.distance_to_fp(off).is_some_and(|d| (1..=256).contains(&d))
        }
    }

    /// The base register (x16 or x17) and displacement of a vector access
    /// (a pair when `pair`) at `sp + off` out of reach of sp and x29.
    ///
    /// Inline copies and zero fills address their stack slots this way: x16
    /// and x17 hold `sp + b` for two bases (one for the source, one for the
    /// destination of a copy), so the vector data never competes with them.
    /// A base is set by one `add`, as the address register it replaces in
    /// a copy through registers, and kept while [`keeps_address_regs`] says
    /// so. A new base replaces one that no later far vector access within
    /// the lookahead window needs.
    fn materialize_far_vec_base(&mut self, off: i64, size: i64, pair: bool) -> Option<(u32, i64)> {
        let fits = |d: i64| if pair { pair_fits(d, size) } else { fits_ldst(d, size) };
        if let Some((31, b)) = self.far_base
            && fits(off - b)
        {
            return Some((16, off - b));
        }
        if let Some((31, b)) = self.page_base
            && fits(off - b)
        {
            return Some((17, off - b));
        }
        if off < 0 {
            return None;
        }
        // One `add`: of `off`, or of a multiple of 4096 next to it. Two
        // (`add` of the page, then of the rest) for a pair that two more
        // far accesses share.
        let page = off & !4095;
        let b = if imm12(off as u64).is_some() {
            off
        } else if let Some(m) = [page, page + 4096].into_iter().find(|&m| imm12(m as u64).is_some() && fits(off - m)) {
            m
        } else if pair && self.count_far_vec_accesses_ahead(off) >= 2 {
            off
        } else {
            return None;
        };
        // From 16 MiB, `add_imm` builds the offset in x16 first.
        let far = b >= 1 << 24;
        let needed = |em: &Self, base: Option<i64>| base.is_some_and(|b| em.count_far_vec_accesses_ahead(b) > 0);
        let x17 = needed(self, self.far_base.and_then(|(r, b)| (r == 31).then_some(b)))
            && !needed(self, self.page_base.and_then(|(r, b)| (r == 31).then_some(b)));
        let rd = if x17 { 17 } else { 16 };
        self.add_imm(rd, 31, b);
        if x17 {
            self.page_base = Some((31, b));
            if far {
                self.far_base = None;
            }
        } else {
            self.far_base = Some((31, b));
        }
        Some((rd, off - b))
    }

    /// The vector accesses out of reach of sp and x29 within reach of
    /// `sp + b` among the instructions after the current one, up to a call
    /// or a branch.
    fn count_far_vec_accesses_ahead(&self, b: i64) -> u32 {
        let mut n = 0;
        for j in self.at + 1..(self.at + 1 + 16).min(self.blk_end) {
            let (mem, size, pair) = match self.insts[j as usize] {
                MInst::LoadPair { op: LoadOp::Q128, mem, .. } | MInst::StorePair { op: StoreOp::Q128, mem, .. } => (mem, 16, true),
                MInst::Load { op: LoadOp::Q128, mem, .. } | MInst::Store { op: StoreOp::Q128, mem, .. } => (mem, 16, false),
                ref mi if crate::lower::mem_effect(mi) == 2 => break,
                _ => continue,
            };
            let AMode::Slot { slot, off } = mem else { continue };
            let o = self.slot_off[slot as usize] as i64 + off;
            let d = o - b;
            if !self.is_near_vec_access(o, size, pair) && if pair { pair_fits(d, size) } else { fits_ldst(d, size) } {
                n += 1;
            }
        }
        n
    }

    /// The far pairs (see [`Emitter::far_pair_offset`]) within reach of `base + b`
    /// among the instructions after the current one, up to a call, branch,
    /// or modification of `base` / `x16`.
    fn far_pairs_ahead(&self, base: u32, b: i64) -> u32 {
        let mut n = 0;
        for j in self.at + 1..(self.at + 1 + 16).min(self.blk_end) {
            let mut mi = self.insts[j as usize];
            match mi {
                MInst::LoadPair { op, mem, .. } => {
                    let size = 1i64 << op.log2();
                    let matched_off = match mem {
                        AMode::Slot { slot, off } if base == 31 => Some(self.slot_off[slot as usize] as i64 + off),
                        AMode::OutArg { off } if base == 31 => Some(off),
                        AMode::RegOff { rn, off } if base != 31 && hw_encoding(rn.to_preg()) == base => Some(off),
                        _ => None,
                    };
                    if let Some(off) = matched_off {
                        let far = if base == 31 { self.is_far(off, size) } else { !pair_fits(off, size) };
                        if far && pair_fits(off - b, size) {
                            n += 1;
                        }
                    }
                }
                MInst::StorePair { op, mem, .. } => {
                    let size = 1i64 << op.log2();
                    let matched_off = match mem {
                        AMode::Slot { slot, off } if base == 31 => Some(self.slot_off[slot as usize] as i64 + off),
                        AMode::OutArg { off } if base == 31 => Some(off),
                        AMode::RegOff { rn, off } if base != 31 && hw_encoding(rn.to_preg()) == base => Some(off),
                        _ => None,
                    };
                    if let Some(off) = matched_off {
                        let far = if base == 31 { self.is_far(off, size) } else { !pair_fits(off, size) };
                        if far && pair_fits(off - b, size) {
                            n += 1;
                        }
                    }
                }
                MInst::Store { .. } => {}
                MInst::SymbolAddr { .. } | MInst::StackAddr { .. } | MInst::MemInline { .. } | MInst::Raw { .. } => break,
                _ if crate::lower::mem_effect(&mi) == 2 => break,
                _ => {}
            }
            if base != 31 {
                let mut writes_base = false;
                mi.visit_operands(self.infos, &mut |r, k| {
                    if k != whizzler_codegen::OperandKind::Use && !is_fpr(r.to_preg()) && hw_encoding(r.to_preg()) == base {
                        writes_base = true;
                    }
                });
                if writes_base {
                    break;
                }
            }
        }
        n
    }

    /// The `ldp` / `stp` that does the allocator moves `gap[k]` and
    /// `gap[k + 1]` at once (see [`Emitter::edit_pair`]); `gap` holds the
    /// moves of one gap.
    fn pair_edits(&mut self, gap: &[whizzler_codegen::Edit], k: usize) -> Option<u32> {
        let (load, r1, r2, off) = self.edit_pair(&gap[k], &gap[k + 1])?;
        // From sp, or from x29 for a slot at the top of a large frame, or
        // from x16 (not while it is the scratch location of these moves).
        let (base, off) = if (0..=504).contains(&off) {
            (31, off)
        } else {
            match self.distance_to_fp(off) {
                Some(d) if (1..=512).contains(&d) => (29, -d),
                _ => {
                    let scratch = gap.iter().any(|e| matches!(e.from, Loc::Scratch) || matches!(e.to, Loc::Scratch));
                    let d = self.far_pair_offset(31, off, 8, |em, b| {
                        if scratch {
                            return 0;
                        }
                        let (mut n, mut j) = (0, k + 2);
                        while j + 1 < gap.len() {
                            if let Some((_, _, _, o)) = em.edit_pair(&gap[j], &gap[j + 1])
                                && em.is_far(o, 8)
                                && pair_fits(o - b, 8)
                            {
                                n += 1;
                                j += 2;
                            } else {
                                j += 1;
                            }
                        }
                        n
                    })?;
                    (16, d)
                }
            }
        };
        if load {
            self.invalidate_tracked_reg(r1);
            self.invalidate_tracked_reg(r2);
        }
        Some(enc_ldp_stp(load, is_fpr(r1), 2, hw_encoding(r1), hw_encoding(r2), base, off as i32))
    }

    /// Emits an allocator move; `vec` moves a 128-bit vector value.
    fn emit_edit(&mut self, from: Loc, to: Loc, vec: bool) -> R<()> {
        if vec {
            return self.emit_vec_edit(from, to);
        }
        match (from, to) {
            (Loc::Reg(a), Loc::Reg(b)) => self.mov_preg(b, a),
            (Loc::Reg(a), Loc::Stack(s)) => {
                let op = if is_fpr(a) { StoreOp::F64 } else { StoreOp::X64 };
                let off = self.spill_off(s);
                self.store(op, hw_encoding(a), 31, off)?;
            }
            (Loc::Stack(s), Loc::Reg(b)) => {
                let op = if is_fpr(b) { LoadOp::F64 } else { LoadOp::X64 };
                let off = self.spill_off(s);
                self.load(op, hw_encoding(b), 31, off)?;
            }
            (Loc::Stack(s), Loc::Stack(t)) => {
                let (o1, o2) = (self.spill_off(s), self.spill_off(t));
                self.load(LoadOp::X64, 17, 31, o1)?;
                self.store(StoreOp::X64, 17, 31, o2)?;
            }
            (Loc::Reg(a), Loc::Scratch) => self.mov_preg(X16, a),
            (Loc::Scratch, Loc::Reg(b)) => self.mov_preg(b, X16),
            (Loc::Stack(s), Loc::Scratch) => {
                let off = self.spill_off(s);
                self.load(LoadOp::X64, 16, 31, off)?
            }
            (Loc::Scratch, Loc::Stack(t)) => {
                let off = self.spill_off(t);
                self.store(StoreOp::X64, 16, 31, off)?
            }
            (Loc::Scratch, Loc::Scratch) => {}
            (Loc::Remat(v), to) => self.emit_rematerialize(v, to)?,
            (_, Loc::Remat(_)) => return internal_err("internal: move into a rematerialized location"),
        }
        Ok(())
    }

    /// 128-bit moves: q-register loads/stores (vector spill slots are 16-byte
    /// aligned) and full `mov v.16b` copies. The allocator breaks 128-bit
    /// cycles through a spill slot, so the 64-bit scratch never appears.
    fn emit_vec_edit(&mut self, from: Loc, to: Loc) -> R<()> {
        match (from, to) {
            (Loc::Reg(a), Loc::Reg(b)) if is_fpr(a) && is_fpr(b) => self.vmov(b, a),
            (Loc::Reg(a), Loc::Stack(s)) if is_fpr(a) => {
                let off = self.spill_off(s);
                self.store(StoreOp::Q128, hw_encoding(a), 31, off)?;
            }
            (Loc::Stack(s), Loc::Reg(b)) if is_fpr(b) => {
                let off = self.spill_off(s);
                self.load(LoadOp::Q128, hw_encoding(b), 31, off)?;
            }
            (Loc::Remat(v), to) => self.emit_rematerialize(v, to)?,
            (Loc::Stack(s), Loc::Stack(t)) => {
                // Two 8-byte halves through x17 (x16 may hold the 64-bit
                // scratch value of the same parallel move).
                for k in 0..2 {
                    let (o1, o2) = (self.spill_off(s) + 8 * k, self.spill_off(t) + 8 * k);
                    self.load(LoadOp::X64, 17, 31, o1)?;
                    self.store(StoreOp::X64, 17, 31, o2)?;
                }
            }
            _ => return internal_err(format!("internal: unsupported 128-bit move {from:?} -> {to:?}")),
        }
        Ok(())
    }

    fn vmov(&mut self, rd: PReg, rn: PReg) {
        if rd != rn {
            self.emit_word(enc_vmov16b(hw_encoding(rd), hw_encoding(rn)));
        }
    }

    /// Recomputes the constant defining vreg `v` into `to`.
    fn emit_rematerialize(&mut self, v: u32, to: Loc) -> R<()> {
        let di = self.remat_def[v as usize];
        if di == NONE {
            return internal_err("internal: rematerialization of a non-constant");
        }
        let definition = self.insts[di as usize];
        // int_const checks the old destination before recording the new value.
        if let Loc::Reg(p) = to && (is_fpr(p) || !matches!(definition, MInst::LoadConst { .. } | MInst::FpuLoadConst { .. })) {
            self.invalidate_tracked_reg(p);
        }
        let (bits, is_float, sz) = match definition {
            MInst::VecLoadConst { bits, .. } => {
                let b = bits[0] as u128 | (bits[1] as u128) << 64;
                match to {
                    Loc::Reg(p) if is_fpr(p) => self.vec_const(hw_encoding(p), b),
                    Loc::Stack(s) => {
                        for (k, bits) in bits.into_iter().enumerate() {
                            // Zero halves store xzr directly.
                            let rt = if bits == 0 { 31 } else { 17 };
                            if bits != 0 {
                                materialize_const(17, bits, Size::X, |w| self.emit_word(w));
                            }
                            let off = self.spill_off(s) + 8 * k as i64;
                            self.store(StoreOp::X64, rt, 31, off)?;
                        }
                    }
                    _ => return internal_err(format!("internal: vector constant rematerialized into {to:?}")),
                }
                return Ok(());
            }
            MInst::StackAddr { slot, off, .. } => {
                let o = self.slot_off[slot as usize] as i64 + off;
                match to {
                    Loc::Reg(p) if !is_fpr(p) => {
                        self.emit_sp_offset(hw_encoding(p), o);
                    }
                    Loc::Scratch => self.emit_sp_offset(16, o),
                    Loc::Stack(s) => {
                        self.emit_sp_offset(17, o);
                        let off = self.spill_off(s);
                        self.store(StoreOp::X64, 17, 31, off)?;
                    }
                    _ => return internal_err(format!("internal: slot address rematerialized into {to:?}")),
                }
                return Ok(());
            }
            MInst::LoadConst { sz, value, .. } => (value, false, sz),
            MInst::FpuLoadConst { sz, bits, .. } => {
                (if sz == FSize::S { bits & 0xffff_ffff } else { bits }, true, if sz == FSize::S { Size::W } else { Size::X })
            }
            _ => return internal_err("internal: bad remat definition"),
        };
        match to {
            Loc::Reg(p) if is_fpr(p) => self.fp_const(hw_encoding(p), bits, if sz == Size::W { FSize::S } else { FSize::D }),
            Loc::Reg(p) => self.int_const(hw_encoding(p), bits, sz),
            Loc::Scratch => self.int_const(16, bits, Size::X),
            Loc::Stack(s) => {
                // A zero spills as `str xzr` (as ordinary integer stores do).
                let rt = if bits == 0 { 31 } else { 17 };
                if bits != 0 {
                    self.int_const(17, bits, Size::X);
                }
                let off = self.spill_off(s);
                self.store(StoreOp::X64, rt, 31, off)?;
            }
            Loc::Remat(_) => return internal_err("internal: remat to remat"),
        }
        let _ = is_float;
        Ok(())
    }

    /// Materializes an integer constant into `rd`, using the literal pool only
    /// when pooling saves code+pool bytes over inline `movz`/`movk`.
    fn int_const(&mut self, rd: u32, bits: u64, sz: Size) {
        let dest = PReg(rd as u8);
        let bits = if sz == Size::W { bits & 0xffff_ffff } else { bits };
        if self.constants.get(dest) == Some(bits) { return; }
        let cost = const_cost(bits, sz);
        if cost > 1 && let Some(src) = self.constants.register_holding(bits) {
            self.copy(dest, src);
            return;
        }
        self.invalidate_tracked_reg(dest);
        self.constants.set(dest, Some(bits));
        let byte_size = if sz == Size::W { 4 } else { 8 };
        let use_pool = !self.no_pool && (cost >= 4 || (cost >= 2 && {
            let already_pooled = self.pool.iter().any(|l| l.size == byte_size && l.bits == bits as u128);
            if already_pooled {
                true
            } else {
                let is_w = sz == Size::W;
                let uses = self.const_uses.iter().find(|e| e.0 == bits && e.1 == is_w).map_or(1, |e| e.2);
                (cost == 3 && uses >= 2) || (cost == 2 && uses >= if is_w { 3 } else { 4 })
            }
        }));
        if use_pool {
            let idx = intern_literal(self.pool, bits as u128, byte_size);
            self.pool_fix.push((self.code_offset(), idx));
            self.emit_word(enc_ldr_int_literal(sz, rd, 0));
        } else {
            materialize_const(rd, bits, sz, |w| self.emit_word(w));
        }
    }

    /// Materializes a scalar float constant into `rd`: `movi`/`fmov #imm`,
    /// a single `mov` + `fmov`, else an `ldr s|d` literal (one instruction,
    /// which keeps rematerialization under register pressure cheap).
    fn fp_const(&mut self, rd: u32, bits: u64, sz: FSize) {
        if sz == FSize::H {
            self.fp_const(rd, bits & 0xffff, FSize::S);
            return;
        }
        let (bits, isz) = if sz == FSize::S { (bits & 0xffff_ffff, Size::W) } else { (bits, Size::X) };
        if bits == 0 {
            self.emit_word(enc_movi_zero(rd));
        } else if let Some(i8) = fp_imm8(bits, sz) {
            self.emit_word(enc_fmov_imm(sz, rd, i8));
        } else if self.no_pool || const_cost(bits, isz) <= 1 {
            materialize_const(16, bits, isz, |w| self.emit_word(w));
            self.emit_word(enc_mov_to_fpu(sz, rd, 16));
        } else {
            self.literal(rd, bits as u128, if sz == FSize::S { 2 } else { 3 });
        }
    }

    /// `ldr` (s/d/q per `log2`) of `bits` from the literal pool.
    fn literal(&mut self, rd: u32, bits: u128, log2: u32) {
        let size = 1 << log2;
        let idx = intern_literal(self.pool, bits, size);
        self.pool_fix.push((self.code_offset(), idx));
        self.emit_word(enc_ldr_fp_literal(log2, rd, 0));
    }

    /// Materializes a 128-bit constant into vector register `rd` (may use x16).
    fn vec_const(&mut self, rd: u32, bits: u128) {
        if let Some((op, cmode, imm)) = vec_modimm(bits) {
            self.emit_word(enc_vec_modimm(rd, op, cmode, imm));
            return;
        }
        // Sign-bit patterns: fneg of an immediate (e.g. 0x8000... = -0.0).
        let s64 = 1u128 << 63 | 1u128 << 127;
        let s32 = 0x8000_0000_8000_0000_8000_0000_8000_0000u128;
        for (size, sign) in [(3u8, s64), (2, s32)] {
            if let Some((op, cmode, imm)) = vec_modimm(bits ^ sign) {
                self.emit_word(enc_vec_modimm(rd, op, cmode, imm));
                self.emit_word(enc_vec_rr(VecOp2::Fneg, size, rd, rd));
                return;
            }
        }
        // Splat of a lane value that one mov(z/n) or orr materializes.
        for size in [1u8, 2, 3] {
            let lb = 8u32 << size;
            let m = u128::MAX >> (128 - lb);
            let e = bits & m;
            let splat = (0..128 / lb).fold(0u128, |a, i| a | e << (i * lb));
            if splat == bits {
                let sz = if size == 3 { Size::X } else { Size::W };
                if const_cost(e as u64, sz) <= 1 {
                    materialize_const(16, e as u64, sz, |w| self.emit_word(w));
                    self.emit_word(enc_dup_gpr(size, rd, 16));
                    return;
                }
            }
        }
        if !self.no_pool {
            self.literal(rd, bits, 4);
            return;
        }
        let (lo, hi) = (bits as u64, (bits >> 64) as u64);
        materialize_const(16, lo, Size::X, |w| self.emit_word(w));
        if lo == hi {
            self.emit_word(enc_dup_gpr(3, rd, 16));
        } else {
            self.emit_word(enc_mov_to_fpu(FSize::D, rd, 16));
            materialize_const(16, hi, Size::X, |w| self.emit_word(w));
            self.emit_word(enc_ins_d1(rd, 16));
        }
    }

    /// Copies between physical registers of any class (64 bits).
    fn mov_preg(&mut self, rd: PReg, rn: PReg) {
        if rd == rn {
            return;
        }
        match (is_fpr(rd), is_fpr(rn)) {
            (false, false) => self.emit_word(enc_alu_rrr(AluOp::Orr, Size::X, hw_encoding(rd), 31, hw_encoding(rn))),
            // mov.16b: a rename-time move, where fmov d, d is an FP uop
            // with latency (the upper lanes of a scalar are don't-care).
            (true, true) => self.emit_word(enc_vmov16b(hw_encoding(rd), hw_encoding(rn))),
            (true, false) => self.emit_word(enc_mov_to_fpu(FSize::D, hw_encoding(rd), hw_encoding(rn))),
            (false, true) => self.emit_word(enc_mov_from_fpu(FSize::D, hw_encoding(rd), hw_encoding(rn))),
        }
    }

    // ---------------------------------------------------- memory access

    /// `ldr`-family access at `[base + off]`; `base` may be 31 = SP. Uses x17
    /// for out-of-range offsets.
    fn access(&mut self, base_word: u32, log2: u32, rt: u32, base: u32, off: i64) -> R<()> {
        let size = 1i64 << log2;
        if off >= 0 && off % size == 0 && off / size < 4096 {
            self.emit_word(enc_ldst_uimm(base_word, rt, base, (off / size) as u32));
        } else if (-256..256).contains(&off) {
            self.emit_word(enc_ldst_simm9(base_word, rt, base, off as i32));
        } else {
            // (bit 26 set: rt is a SIMD&FP register, v16/v17 do not clash.)
            let gpr = base_word & (1 << 26) == 0;
            // Reuse a cached x17 (`page_base`) or x16 (`far_base`) if it
            // already holds `base + b` within direct load/store reach.
            for (rn, cached) in [(17, self.page_base), (16, self.far_base)] {
                if !matches!(base, 16 | 17 | 31)
                    && (!gpr || rt != rn)
                    && let Some((b_reg, b)) = cached
                    && b_reg == base
                    && let Some(low) = off.checked_sub(b)
                {
                    let scaled = low >= 0 && low % size == 0 && low / size < 4096;
                    if scaled || (-256..256).contains(&low) {
                        self.emit_word(if scaled { enc_ldst_uimm(base_word, rt, rn, (low / size) as u32) }
                            else { enc_ldst_simm9(base_word, rt, rn, low as i32) });
                        return Ok(());
                    }
                }
            }
            if (rt == 17 && gpr) || base == 17 {
                // x17 is the data or the base (a stack-to-stack move or a
                // rematerialized constant, in a frame over 32 KB): the
                // offset goes in x16, which may hold the scratch value of
                // the same parallel move, so it is saved below sp around
                // the access. (Lowering sp keeps the frame above it safe.)
                if rt == 16 && gpr {
                    return internal_err(format!("internal: x16 and x17 both taken in a large-offset access (off {off})"));
                }
                let off = if base == 31 { off + 16 } else { off };
                self.emit_word(enc_ldp_stp(false, false, 3, 16, 31, 31, -16));
                materialize_const(16, off as u64, Size::X, |w| self.emit_word(w));
                self.emit_word(enc_ldst_reg(base_word, rt, base, 16, 3, false));
                self.emit_word(enc_ldp_stp(true, false, 1, 16, 31, 31, 16));
                return Ok(());
            }
            // Large fields often fit a shifted add/sub plus the load's
            // displacement. Avoid constructing a multi-instruction constant.
            // Try both adjacent pages so unaligned accesses near a page end
            // can use a negative unscaled displacement.
            let page = off.div_euclid(4096);
            for high in [page, page + 1] {
                if high.unsigned_abs() > 4095 {
                    continue;
                }
                let low = off - high * 4096;
                let scaled = low >= 0 && low % size == 0 && low / size < 4096;
                if scaled || (-256..256).contains(&low) {
                    self.address_page(base, high);
                    self.emit_word(if scaled { enc_ldst_uimm(base_word, rt, 17, (low / size) as u32) }
                        else { enc_ldst_simm9(base_word, rt, 17, low as i32) });
                    return Ok(());
                }
            }
            materialize_const(17, off as u64, Size::X, |w| self.emit_word(w));
            self.emit_word(enc_ldst_reg(base_word, rt, base, 17, 3, false));
        }
        Ok(())
    }

    fn address_page(&mut self, base: u32, high: i64) {
        if self.page_base != Some((base, high * 4096)) {
            let op = if high < 0 { AluOp::Sub } else { AluOp::Add };
            self.emit_word(enc_alu_imm12(op, Size::X, 17, base, high.unsigned_abs() as u16, true));
            self.page_base = Some((base, high * 4096));
        }
    }

    fn load(&mut self, op: LoadOp, rt: u32, base: u32, off: i64) -> R<()> {
        self.access(ldst_base_load(op), op.log2(), rt, base, off)
    }
    fn store(&mut self, op: StoreOp, rt: u32, base: u32, off: i64) -> R<()> {
        self.access(ldst_base_store(op), op.log2(), rt, base, off)
    }

    fn mem(&mut self, base_word: u32, log2: u32, rt: u32, m: AMode) -> R<()> {
        match m {
            AMode::Symbol { data, off } => {
                let target = RelocTarget::Data(data);
                self.reloc(RelocKind::Arm64Page21, target, off);
                self.emit_word(enc_adrp(16));
                self.reloc(RelocKind::Arm64PageOff12, target, off);
                self.emit_word(enc_ldst_uimm(base_word, rt, 16, 0));
                Ok(())
            }
            AMode::RegOff { rn, off } => self.access(base_word, log2, rt, hw_encoding(rn.to_preg()), off),
            AMode::Slot { slot, off } => {
                let o = self.slot_off[slot as usize] as i64 + off;
                // A 16-byte vector access out of reach of sp (a copy tail):
                // from x29, or from a far base its copy shares.
                if log2 == 4 && base_word & (1 << 26) != 0 && !fits_ldst(o, 16) {
                    if let Some(d) = self.distance_to_fp(o)
                        && (1..=256).contains(&d)
                    {
                        self.emit_word(enc_ldst_simm9(base_word, rt, 29, -d as i32));
                        return Ok(());
                    }
                    if let Some((rn, d)) = self.materialize_far_vec_base(o, 16, false) {
                        self.emit_word(if d >= 0 && d % 16 == 0 && d / 16 < 4096 {
                            enc_ldst_uimm(base_word, rt, rn, (d / 16) as u32)
                        } else {
                            enc_ldst_simm9(base_word, rt, rn, d as i32)
                        });
                        return Ok(());
                    }
                }
                self.access(base_word, log2, rt, 31, o)
            }
            AMode::OutArg { off } => self.access(base_word, log2, rt, 31, off),
            AMode::InArg { off } => self.access(base_word, log2, rt, 29, 16 + i64::from(self.frame.varargs_home) + off),
            AMode::RegReg { rn, rm, scaled } => {
                self.emit_word(enc_ldst_reg(base_word, rt, hw_encoding(rn.to_preg()), hw_encoding(rm.to_preg()), 3, scaled && log2 > 0));
                Ok(())
            }
            AMode::RegExt { rn, rm, signed, scaled } => {
                let opt = if signed { 6 } else { 2 };
                self.emit_word(enc_ldst_reg(base_word, rt, hw_encoding(rn.to_preg()), hw_encoding(rm.to_preg()), opt, scaled && log2 > 0));
                Ok(())
            }
        }
    }

    /// ldp/stp of two 4-, 8- or 16-byte registers at `m` and `m + size`; two
    /// single accesses when the offset is not a scaled 7-bit immediate.
    #[allow(clippy::too_many_arguments)]
    fn mem_pair(&mut self, load: bool, base_word: u32, log2: u32, fp: bool, r1: u32, r2: u32, m: AMode) -> R<()> {
        let (base, off) = match m {
            AMode::RegOff { rn, off } => (hw_encoding(rn.to_preg()), off),
            AMode::Slot { slot, off } => (31, self.slot_off[slot as usize] as i64 + off),
            AMode::OutArg { off } => (31, off),
            AMode::InArg { off } => (29, 16 + i64::from(self.frame.varargs_home) + off),
            _ => return internal_err("internal: register-offset load/store pair"),
        };
        let size = 1i64 << log2;
        let pair = |rn, disp| enc_pair(load, fp, log2, 2, r1, r2, rn, disp);
        if off % size == 0 && (-64 * size..64 * size).contains(&off) {
            self.emit_word(pair(base, off as i32));
            return Ok(());
        }
        // Out of reach from sp, but within reach below x29.
        if base == 31
            && let Some(d) = self.distance_to_fp(off)
            && d % size == 0
            && (1..=64 * size).contains(&d)
        {
            let d = -d as i32;
            self.emit_word(pair(29, d));
            return Ok(());
        }
        // A pair of Q registers: from x16 or x17 (see `materialize_far_vec_base`).
        if base == 31
            && fp
            && size == 16
            && let Some((rn, d)) = self.materialize_far_vec_base(off, size, true)
        {
            self.emit_word(pair(rn, d as i32));
            return Ok(());
        }
        // Reuse a cached x16 (`far_base`) or x17 (`page_base`) if it already
        // reaches this pair, avoiding a duplicate base materialization.
        for (rn, cached) in [(16, self.far_base), (17, self.page_base)] {
            if !matches!(base, 16 | 17 | 31)
                && (fp || (r1 != rn && r2 != rn))
                && let Some((b_reg, b)) = cached
                && b_reg == base
                && let Some(d) = off.checked_sub(b)
                && pair_fits(d, size)
            {
                self.emit_word(pair(rn, d as i32));
                return Ok(());
            }
        }
        // Out of reach of direct addressing: from x16, when several pairs share it.
        if (base == 31 || (base != 16 && (fp || (r1 != 16 && r2 != 16))))
            && let Some(d) = self.far_pair_offset(base, off, size, |em, b| em.far_pairs_ahead(base, b))
        {
            let d = d as i32;
            self.emit_word(pair(16, d));
            return Ok(());
        }
        if base != 17 && (fp || (r1 != 17 && r2 != 17)) && (off < -256 || off / size >= 4096) {
            let page = off.div_euclid(4096);
            for high in [page, page + 1] {
                if high.unsigned_abs() <= 4095 {
                    let low = off - high * 4096;
                    if pair_fits(low, size) {
                        self.address_page(base, high);
                        self.emit_word(pair(17, low as i32));
                        return Ok(());
                    }
                }
            }
        }
        // A load overwriting the base register goes last.
        if load && r1 == base && !fp {
            self.access(base_word, log2, r2, base, off + size)?;
            self.access(base_word, log2, r1, base, off)
        } else {
            self.access(base_word, log2, r1, base, off)?;
            self.access(base_word, log2, r2, base, off + size)
        }
    }

    /// The distance from `sp + off` up to x29, when the frame fixes it (a
    /// realigned frame does not).
    fn distance_to_fp(&self, off: i64) -> Option<i64> {
        let fr = self.frame;
        (fr.needs_frame && fr.realign == 0).then(|| fr.locals as i64 + fr.cs_size as i64 - off)
    }

    /// rd = sp + off: from x29 when that takes one instruction and sp two.
    fn emit_sp_offset(&mut self, rd: u32, off: i64) {
        if imm12(off as u64).is_none()
            && let Some(d) = self.distance_to_fp(off)
            && d > 0
            && let Some((i, sh)) = imm12(d as u64)
        {
            self.emit_word(enc_alu_imm12(AluOp::Sub, Size::X, rd, 29, i, sh));
        } else {
            self.add_imm(rd, 31, off);
        }
    }

    /// rd = rn + imm (any 64-bit immediate); rn may be SP (31). Uses x16
    /// for large values.
    fn add_imm(&mut self, rd: u32, rn: u32, imm: i64) {
        let (op, mag) = if imm >= 0 { (AluOp::Add, imm as u64) } else { (AluOp::Sub, imm.unsigned_abs()) };
        if let Some((i, sh)) = imm12(mag) {
            self.emit_word(enc_alu_imm12(op, Size::X, rd, rn, i, sh));
        } else if mag < (1 << 24) {
            self.emit_word(enc_alu_imm12(op, Size::X, rd, rn, (mag >> 12) as u16, true));
            self.emit_word(enc_alu_imm12(op, Size::X, rd, rd, (mag & 0xfff) as u16, false));
        } else {
            materialize_const(16, mag, Size::X, |w| self.emit_word(w));
            // add/sub (extended register, uxtx) allows SP as rn/rd.
            self.emit_word(enc_alu_rrr_ext(op, Size::X, rd, rn, 16, ExtOp::Uxtx, 0));
        }
    }

    // ------------------------------------------------------ instructions

    fn emit_inst(&mut self, mi: &MInst, next: u32, forward: &[u32], jt: &[u32]) -> R<()> {
        let h = |r: Reg| hw_encoding(r.to_preg());
        match *mi {
            MInst::AluRRR { op, sz, rd, rn, rm } => self.emit_word(enc_alu_rrr(op, sz, h(rd), h(rn), h(rm))),
            MInst::AluRRRShift { op, sz, rd, rn, rm, shift, amt } => {
                self.emit_word(enc_alu_rrr_shift(op, sz, h(rd), h(rn), h(rm), shift, amt))
            }
            MInst::AluRRRExt { op, sz, rd, rn, rm, ext, amt } => {
                if rn.to_preg() == XZR {
                    return internal_err("extended-register ALU op with zero register as rn");
                }
                self.emit_word(enc_alu_rrr_ext(op, sz, h(rd), h(rn), h(rm), ext, amt))
            }
            MInst::AluRRImm12 { op, sz, rd, rn, imm, lsl12 } => self.emit_word(enc_alu_imm12(op, sz, h(rd), h(rn), imm, lsl12)),
            MInst::AluRRImmLogic { op, sz, rd, rn, bits } => self.emit_word(enc_logic_imm(op, sz, h(rd), h(rn), bits)),
            MInst::AluRRRR { op, sz, rd, rn, rm, ra } => self.emit_word(enc_alu3(op, sz, h(rd), h(rn), h(rm), h(ra))),
            MInst::BitRR { op, sz, rd, rn } => self.emit_word(enc_bit(op, sz, h(rd), h(rn))),
            MInst::Bfm { signed, sz, rd, rn, immr, imms } => self.emit_word(enc_bfm(signed, sz, h(rd), h(rn), immr, imms)),
            MInst::BfmInsert { sz, rd, base, src, immr, imms } => {
                let (d, b, s) = (h(rd), h(base), h(src));
                if d == b {
                    self.emit_word(enc_bfm_insert(sz, d, s, immr, imms));
                } else if d != s {
                    self.mov_preg(rd.to_preg(), base.to_preg());
                    self.emit_word(enc_bfm_insert(sz, d, s, immr, imms));
                } else {
                    self.emit_word(enc_alu_rrr(AluOp::Orr, Size::X, 16, 31, s));
                    self.mov_preg(rd.to_preg(), base.to_preg());
                    self.emit_word(enc_bfm_insert(sz, d, 16, immr, imms));
                }
            }
            MInst::Extr { sz, rd, rn, rm, lsb } => self.emit_word(enc_extr(sz, h(rd), h(rn), h(rm), lsb)),
            MInst::LoadConst { sz, rd, value } => self.int_const(h(rd), value, sz),
            MInst::Mov { rd, rm } => self.mov_preg(rd.to_preg(), rm.to_preg()),
            MInst::FMov { rd, rn } => self.mov_preg(rd.to_preg(), rn.to_preg()),
            MInst::VMov { rd, rn } => self.vmov(rd.to_preg(), rn.to_preg()),
            MInst::VecFromHalves { rd, lo, hi } => {
                self.emit_word(enc_mov_to_fpu(FSize::D, h(rd), h(lo)));
                self.emit_word(enc_ins_d1(h(rd), h(hi)));
            }
            MInst::VecGetHi { rd, rn } => self.emit_word(enc_umov_d1(h(rd), h(rn))),
            MInst::CSel { op, sz, cond, rd, rn, rm } => self.emit_word(enc_csel(op, sz, cond, h(rd), h(rn), h(rm))),
            MInst::CCmp { sz, rn, rm, nzcv, cond } => self.emit_word(enc_ccmp(sz, h(rn), h(rm), nzcv, cond)),
            MInst::CCmpImm { sz, rn, imm, nzcv, cond } => self.emit_word(enc_ccmp_imm(sz, h(rn), imm, nzcv, cond)),
            MInst::Load { op, rd, mem } => self.mem(ldst_base_load(op), op.log2(), h(rd), mem)?,
            MInst::Store { op, rt, mem } => self.mem(ldst_base_store(op), op.log2(), h(rt), mem)?,
            MInst::LoadPair { op, rd1, rd2, mem } => {
                self.mem_pair(true, ldst_base_load(op), op.log2(), !matches!(op, LoadOp::X64 | LoadOp::U32), h(rd1), h(rd2), mem)?
            }
            MInst::StorePair { op, rt1, rt2, mem } => {
                self.mem_pair(false, ldst_base_store(op), op.log2(), !matches!(op, StoreOp::X64 | StoreOp::W32), h(rt1), h(rt2), mem)?
            }
            MInst::FpuRR { op, sz, rd, rn } => self.emit_word(enc_fpu_rr(op, sz, h(rd), h(rn))),
            MInst::FpuRRR { op, sz, rd, rn, rm } => self.emit_word(enc_fpu_rrr(op, sz, h(rd), h(rn), h(rm))),
            MInst::FpuCmp { sz, rn, rm } => self.emit_word(enc_fcmp(sz, h(rn), h(rm))),
            MInst::FpuCsel { sz, cond, rd, rn, rm } => self.emit_word(enc_fcsel(sz, cond, h(rd), h(rn), h(rm))),
            MInst::FpuLoadConst { sz, rd, bits } => self.fp_const(h(rd), bits, sz),
            MInst::MovToFpu { sz, rd, rn } => self.emit_word(enc_mov_to_fpu(sz, h(rd), h(rn))),
            MInst::MovFromFpu { sz, rd, rn } => self.emit_word(enc_mov_from_fpu(sz, h(rd), h(rn))),
            MInst::IntToFpu { signed, isz, fsz, rd, rn } => self.emit_word(enc_int_to_fpu(signed, isz, fsz, h(rd), h(rn))),
            MInst::FpuToInt { signed, isz, fsz, rd, rn } => self.emit_word(enc_fpu_to_int(signed, isz, fsz, h(rd), h(rn))),
            MInst::FCopysign { sz, rd, rn, rm } => {
                let d = h(rd);
                self.emit_word(enc_movi_zero(d));
                self.emit_word(enc_fpu_rr(FpuOp1::Neg, sz, d, d));
                self.emit_word(enc_bsl8b(d, h(rm), h(rn)));
            }
            MInst::VecCnt { rd, rn } => self.emit_word(enc_cnt8b(h(rd), h(rn))),
            MInst::VecRRR { op, size, rd, rn, rm } => self.emit_word(enc_vec_rrr(op, size, h(rd), h(rn), h(rm))),
            MInst::VecRR { op, size, rd, rn } => self.emit_word(enc_vec_rr(op, size, h(rd), h(rn))),
            MInst::VecReduce { op, size, rd, rn } => self.emit_word(enc_vec_reduce(op, size, h(rd), h(rn))),
            MInst::VecShiftImm { op, size, rd, rn, amt } => self.emit_word(enc_vec_shift_imm(op, size, h(rd), h(rn), amt)),
            MInst::VecExt { rd, rn, rm, imm } => self.emit_word(enc_vec_ext(h(rd), h(rn), h(rm), imm)),
            MInst::VecDupGpr { size, rd, rn } => self.emit_word(enc_dup_gpr(size, h(rd), h(rn))),
            MInst::VecDupElem { size, rd, rn, lane, scalar } => self.emit_word(enc_dup_elem(size, h(rd), h(rn), lane, scalar)),
            MInst::VecFmulElem { rd, rn, rm, lane, scalar } => self.emit_word(enc_fmul_elem_2d(h(rd), h(rn), h(rm), lane, scalar)),
            MInst::VecUmov { size, rd, rn, lane } => self.emit_word(enc_umov(size, h(rd), h(rn), lane)),
            MInst::VecInsGpr { size, rd, rn, rm, lane } => {
                self.vmov(rd.to_preg(), rn.to_preg());
                self.emit_word(enc_ins_gpr(size, h(rd), h(rm), lane));
            }
            MInst::VecInsElem { size, rd, rn, rm, dst, src } => {
                if rd == rn {
                    self.emit_word(enc_ins_elem(size, h(rd), h(rm), dst, src));
                } else if rd != rm {
                    self.vmov(rd.to_preg(), rn.to_preg());
                    self.emit_word(enc_ins_elem(size, h(rd), h(rm), dst, src));
                } else {
                    // rd holds the lane source: go through x16.
                    self.emit_word(enc_umov(size, 16, h(rm), src));
                    self.vmov(rd.to_preg(), rn.to_preg());
                    self.emit_word(enc_ins_gpr(size, h(rd), 16, dst));
                }
            }
            MInst::VecBsl { rd, mask, a, b, .. } => {
                let (d, m, a, b) = (h(rd), h(mask), h(a), h(b));
                if d == m {
                    self.emit_word(enc_bsl_family(1, d, a, b));
                } else if d == b {
                    self.emit_word(enc_bsl_family(2, d, a, m)); // bit: insert a where mask
                } else if d == a {
                    self.emit_word(enc_bsl_family(3, d, b, m)); // bif: insert b where !mask
                } else {
                    self.emit_word(enc_vmov16b(d, m));
                    self.emit_word(enc_bsl_family(1, d, a, b));
                }
            }
            MInst::VecMla { sub, size, rd, acc, rn, rm } => {
                let (d, a, n, m) = (h(rd), h(acc), h(rn), h(rm));
                if d == a {
                    self.emit_word(enc_mla(sub, size, d, n, m));
                } else if d == n || d == m {
                    // rd holds a multiplicand: multiply first, then add.
                    self.emit_word(enc_vec_rrr(VecOp3::Mul, size, d, n, m));
                    if sub {
                        self.emit_word(enc_vec_rrr(VecOp3::Sub, size, d, a, d));
                    } else {
                        self.emit_word(enc_vec_rrr(VecOp3::Add, size, d, d, a));
                    }
                } else {
                    self.emit_word(enc_vmov16b(d, a));
                    self.emit_word(enc_mla(sub, size, d, n, m));
                }
            }
            MInst::Raw { enc, regs, shifts, n, tied, .. } => {
                if tied != 0 {
                    let (d, s) = (h(regs[0]), h(regs[n as usize]));
                    if d != s {
                        self.emit_word(if tied == 2 { enc_vmov16b(d, s) } else { enc_alu_rrr(AluOp::Orr, Size::X, d, 31, s) });
                    }
                }
                let mut word = enc;
                for i in 0..n as usize {
                    word |= h(regs[i]) << shifts[i];
                }
                if is_branch_reg(word) {
                    *self.raw_branch_reg = true;
                }
                self.emit_word(word);
            }
            MInst::VecCrypto { op, rd, acc, rn, rm } => {
                let (d, a) = (h(rd), h(acc));
                if op.destructive() && d != a {
                    self.emit_word(enc_vmov16b(d, a));
                }
                self.emit_word(enc_crypto(op, d, h(rn), h(rm), a));
            }
            MInst::VecTbl2 { rd, a, b, ia, ib } => {
                self.emit_word(enc_vec_rrr(VecOp3::Tbl, 0, h(rd), h(a), h(ia)));
                self.emit_word(enc_tbx(h(rd), h(b), h(ib)));
            }
            MInst::VecLoadConst { rd, bits } => self.vec_const(h(rd), bits[0] as u128 | (bits[1] as u128) << 64),
            MInst::VecLd1r { size, rd, rn } => self.emit_word(enc_ld1r(size, h(rd), h(rn))),
            MInst::VecLane0 { rd, rn } => {
                if rd != rn {
                    self.emit_word(enc_vmov16b(h(rd), h(rn)));
                }
            }
            MInst::VecAddv { rd, rn } => self.emit_word(enc_addv8b(h(rd), h(rn))),
            MInst::AtomicRmw { op, size, ord, rs, rt, rn, lse: true } => self.emit_word(enc_lse(op, size, ord, h(rs), h(rt), h(rn))),
            MInst::AtomicRmw { op, size, ord, rs, rt, rn, lse: false } => {
                // rt (early def: not rs, not rn) = old; x17 = new; w16 = status.
                let (s, t, n) = (h(rs), h(rt), h(rn));
                let sz = if size == 3 { Size::X } else { Size::W };
                let top = self.code_offset();
                self.emit_word(enc_ldxr(size, ord.acquire, t, n));
                let new = match op {
                    AtomicOp::Swp => s,
                    AtomicOp::Add | AtomicOp::Clr | AtomicOp::Eor | AtomicOp::Set => {
                        let alu = match op {
                            AtomicOp::Add => AluOp::Add,
                            AtomicOp::Clr => AluOp::Bic,
                            AtomicOp::Eor => AluOp::Eor,
                            _ => AluOp::Orr,
                        };
                        self.emit_word(enc_alu_rrr(alu, Size::X, 17, t, s));
                        17
                    }
                    AtomicOp::Smax | AtomicOp::Smin | AtomicOp::Umax | AtomicOp::Umin => {
                        // The load zero-extended the old value; the upper
                        // bits of rs are unspecified below 32 bits.
                        let signed = matches!(op, AtomicOp::Smax | AtomicOp::Smin);
                        if size >= 2 {
                            self.emit_word(enc_alu_rrr(AluOp::Subs, sz, 31, t, s));
                        } else if signed {
                            let ext = if size == 0 { ExtOp::Sxtb } else { ExtOp::Sxth };
                            self.emit_word(enc_bfm(true, Size::W, 17, t, 0, if size == 0 { 7 } else { 15 }));
                            self.emit_word(enc_alu_rrr_ext(AluOp::Subs, Size::W, 31, 17, s, ext, 0));
                        } else {
                            let ext = if size == 0 { ExtOp::Uxtb } else { ExtOp::Uxth };
                            self.emit_word(enc_alu_rrr_ext(AluOp::Subs, Size::W, 31, t, s, ext, 0));
                        }
                        let keep_old = match op {
                            AtomicOp::Smax => Cond::Gt,
                            AtomicOp::Smin => Cond::Lt,
                            AtomicOp::Umax => Cond::Hi,
                            _ => Cond::Lo,
                        };
                        self.emit_word(enc_csel(CselOp::Csel, sz, keep_old, 17, t, s));
                        17
                    }
                };
                self.emit_word(enc_stxr(size, ord.release, 16, new, n));
                let off = top as i64 - self.code_offset() as i64;
                self.emit_word(enc_cbz(true, Size::W, 16, off));
            }
            MInst::AtomicCas { size, ord, rd, rexp, rnew, rn, lse: false } => {
                // rd (early def) = old; stored only when it equals rexp.
                let (d, e, n) = (h(rd), h(rexp), h(rn));
                let top = self.code_offset();
                self.emit_word(enc_ldxr(size, ord.acquire, d, n));
                match size {
                    0 => self.emit_word(enc_alu_rrr_ext(AluOp::Subs, Size::W, 31, d, e, ExtOp::Uxtb, 0)),
                    1 => self.emit_word(enc_alu_rrr_ext(AluOp::Subs, Size::W, 31, d, e, ExtOp::Uxth, 0)),
                    2 => self.emit_word(enc_alu_rrr(AluOp::Subs, Size::W, 31, d, e)),
                    _ => self.emit_word(enc_alu_rrr(AluOp::Subs, Size::X, 31, d, e)),
                }
                self.emit_word(enc_bcond(Cond::Ne, 12));
                self.emit_word(enc_stxr(size, ord.release, 16, h(rnew), n));
                let off = top as i64 - self.code_offset() as i64;
                self.emit_word(enc_cbz(true, Size::W, 16, off));
            }
            MInst::AtomicNand { size, ord, rd, rn, rv, lse: false } => {
                let top = self.code_offset();
                self.emit_word(enc_ldxr(size, ord.acquire, h(rd), h(rn)));
                self.emit_word(enc_alu_rrr(AluOp::And, Size::X, 17, h(rd), h(rv)));
                self.emit_word(enc_alu_rrr(AluOp::Orn, Size::X, 17, 31, 17));
                self.emit_word(enc_stxr(size, ord.release, 16, 17, h(rn)));
                let off = top as i64 - self.code_offset() as i64;
                self.emit_word(enc_cbz(true, Size::W, 16, off));
            }
            MInst::AtomicCas { size, ord, rd, rexp, rnew, rn, .. } => {
                // CAS ties its expected input to its result. The allocated
                // result may overlap a dying address or desired input, so
                // keep the scratch path for those layouts only.
                let result = if h(rd) != 31 && h(rd) != h(rnew) && h(rd) != h(rn) { h(rd) } else { 16 };
                if result != h(rexp) {
                    self.emit_word(enc_alu_rrr(AluOp::Orr, Size::X, result, 31, h(rexp)));
                }
                self.emit_word(enc_cas(size, ord, result, h(rnew), h(rn)));
                if h(rd) != result {
                    self.emit_word(enc_alu_rrr(AluOp::Orr, Size::X, h(rd), 31, result));
                }
            }
            MInst::AtomicNand { size, ord, rd, rn, rv, .. } => {
                let lop = match size {
                    0 => LoadOp::U8,
                    1 => LoadOp::U16,
                    2 => LoadOp::U32,
                    _ => LoadOp::X64,
                };
                let sz = if size == 3 { Size::X } else { Size::W };
                self.emit_word(enc_ldst_uimm(ldst_base_load(lop), 16, h(rn), 0));
                let top = self.code_offset();
                self.emit_word(enc_alu_rrr(AluOp::And, Size::X, 17, 16, h(rv)));
                self.emit_word(enc_alu_rrr(AluOp::Orn, Size::X, 17, 31, 17));
                self.emit_word(enc_alu_rrr(AluOp::Orr, Size::X, h(rd), 31, 16));
                self.emit_word(enc_cas(size, ord, 16, 17, h(rn)));
                self.emit_word(enc_alu_rrr(AluOp::Subs, sz, 31, 16, h(rd)));
                let off = top as i64 - self.code_offset() as i64;
                self.emit_word(enc_bcond(Cond::Ne, off));
            }
            MInst::LoadAcquire { size, rt, rn } => self.emit_word(enc_ldar(size, h(rt), h(rn))),
            MInst::StoreRelease { size, rt, rn } => self.emit_word(enc_stlr(size, h(rt), h(rn))),
            MInst::Fence { ld } => self.emit_word(if ld { DMB_ISHLD } else { DMB_ISH }),
            MInst::CompilerBarrier => {}
            MInst::SymbolAddr { rd, target, offset, got } => {
                let d = h(rd);
                if !got && (-(1 << 23)..(1 << 23)).contains(&offset) {
                    self.reloc(RelocKind::Arm64Page21, target, offset);
                    self.emit_word(enc_adrp(d));
                    self.reloc(RelocKind::Arm64PageOff12, target, offset);
                    self.emit_word(enc_alu_imm12(AluOp::Add, Size::X, d, d, 0, false));
                } else {
                    if got {
                        self.reloc(RelocKind::Arm64GotPage21, target, 0);
                        self.emit_word(enc_adrp(d));
                        self.reloc(RelocKind::Arm64GotPageOff12, target, 0);
                        self.emit_word(enc_ldst_uimm(ldst_base_load(LoadOp::X64), d, d, 0));
                    } else {
                        self.reloc(RelocKind::Arm64Page21, target, 0);
                        self.emit_word(enc_adrp(d));
                        self.reloc(RelocKind::Arm64PageOff12, target, 0);
                        self.emit_word(enc_alu_imm12(AluOp::Add, Size::X, d, d, 0, false));
                    }
                    if offset != 0 {
                        self.add_imm(d, d, offset);
                    }
                }
            }
            MInst::TlsAddr { target, model: TlsModel::WinTeb, .. } => {
                // x16 = the thread's TLS array (TEB + 0x58), indexed by the
                // module's `_tls_index`; the variable sits at its section
                // offset in that block.
                let index = RelocTarget::LibCall(whizzler_codegen::LibCall::WinTlsIndex);
                self.emit_word(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 16, 18, 0x58 / 8));
                self.reloc(RelocKind::Arm64Page21, index, 0);
                self.emit_word(enc_adrp(17));
                self.reloc(RelocKind::Arm64PageOff12, index, 0);
                self.emit_word(enc_ldst_uimm(ldst_base_load(LoadOp::U32), 17, 17, 0));
                self.emit_word(enc_ldst_reg(ldst_base_load(LoadOp::X64), 16, 16, 17, 3, true));
                self.reloc(RelocKind::Arm64SecRelHigh12A, target, 0);
                self.emit_word(enc_alu_imm12(AluOp::Add, Size::X, 0, 16, 0, true));
                self.reloc(RelocKind::Arm64SecRelLow12A, target, 0);
                self.emit_word(enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 0, false));
            }
            MInst::TlsAddr { target, model: TlsModel::Desc, .. } => {
                // ELF TLS descriptor call. The linker relaxes these four
                // instructions to initial-exec or local-exec when it links
                // an executable, so their shape (x0, then `blr`) is fixed.
                // The resolver returns the variable's offset from the
                // thread pointer in x0.
                self.reloc(RelocKind::Arm64TlsDescPage21, target, 0);
                self.emit_word(enc_adrp(0));
                self.reloc(RelocKind::Arm64TlsDescLd64Lo12, target, 0);
                self.emit_word(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 1, 0, 0));
                self.reloc(RelocKind::Arm64TlsDescAddLo12, target, 0);
                self.emit_word(enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 0, false));
                self.reloc(RelocKind::Arm64TlsDescCall, target, 0);
                self.emit_word(enc_blr(1));
                self.emit_word(MRS_TPIDR_EL0 | 1);
                self.emit_word(enc_alu_rrr(AluOp::Add, Size::X, 0, 1, 0));
            }
            MInst::TlsAddr { target, .. } => {
                self.reloc(RelocKind::Arm64TlvPage21, target, 0);
                self.emit_word(enc_adrp(0));
                self.reloc(RelocKind::Arm64TlvPageOff12, target, 0);
                self.emit_word(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 0, 0, 0));
                self.emit_word(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 16, 0, 0));
                self.emit_word(enc_blr(16));
            }
            MInst::StackAddr { rd, slot, off } => {
                let o = self.slot_off[slot as usize] as i64 + off;
                self.emit_sp_offset(h(rd), o);
            }
            MInst::Call { target, info } => {
                self.last_call = self.code_offset();
                self.line_row(info);
                self.reloc(RelocKind::Arm64Call26, target, 0);
                self.emit_word(enc_bl(0));
            }
            MInst::CallInd { rn, info } => {
                self.last_call = self.code_offset();
                self.line_row(info);
                self.emit_word(enc_blr(h(rn)))
            }
            MInst::Invoke { normal, pad, catch, noreturn } => {
                self.call_sites.push((self.last_call, pad, catch));
                let t = forward[normal as usize];
                if noreturn && self.last_call != NONE && self.last_call + 4 == self.code_offset() {
                    // The normal edge is never taken.
                    self.dead_end = self.code_offset();
                    self.dead_ends.push(self.code_offset());
                } else if t != next {
                    self.branch(enc_b(0), t, FixKind::B26);
                }
            }
            MInst::Ret { .. } => {
                let at = self.shared_epilogue();
                if at != NONE {
                    self.branch(enc_b(0), at, FixKind::B26At);
                } else {
                    if self.epilogue_at == NONE {
                        self.epilogue_at = self.code_offset();
                    }
                    if self.hot_epilogue_at == NONE && !self.cold {
                        self.hot_epilogue_at = self.code_offset();
                    }
                    self.epilogue();
                }
            }
            MInst::TailCall { target, .. } => {
                self.restore_frame();
                self.reloc(RelocKind::Arm64Call26, target, 0);
                self.emit_word(enc_b(0));
            }
            MInst::Jump { target } => {
                let t = forward[target as usize];
                if t != next {
                    self.branch(enc_b(0), t, FixKind::B26);
                }
            }
            MInst::CondBr { kind, taken, not_taken } => {
                let (t, nt) = (forward[taken as usize], forward[not_taken as usize]);
                if t == nt {
                    if t != next {
                        self.branch(enc_b(0), t, FixKind::B26);
                    }
                } else if nt == next {
                    self.cond_branch(kind, t);
                } else if t == next {
                    self.cond_branch(kind.invert(), nt);
                } else {
                    // Prefer the nearest backward target (innermost loop).
                    let at = |l: u32| self.bound.get(l as usize).copied().unwrap_or(NONE);
                    let (pt, pn) = (at(t), at(nt));
                    if pn != NONE && (pt == NONE || pn > pt) {
                        // This loop latch can take one branch per iteration.
                        self.cond_branch(kind.invert(), nt);
                        self.branch(enc_b(0), t, FixKind::B26);
                    } else {
                        self.cond_branch(kind, t);
                        self.branch(enc_b(0), nt, FixKind::B26);
                    }
                }
            }
            MInst::JumpTable { idx, sz, start, len } => {
                // The table follows the `br`. Its entries are offsets from
                // the table to the targets: in instructions, as unsigned
                // bytes (targets within 1 KB after the table, the usual
                // case) or signed halfwords, else in bytes as words.
                let level = self.jt_wide.iter().find(|e| e.0 == start).map_or(0, |e| e.1);
                let extend = if sz == Size::W { 2 } else { 3 }; // UXTW or LSL
                self.emit_word(enc_adr(16, 16));
                match level {
                    0 => {
                        self.emit_word(enc_ldst_reg(ldst_base_load(LoadOp::U8), 17, 16, h(idx), extend, false));
                        self.emit_word(enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2));
                    }
                    1 => {
                        self.emit_word(enc_ldst_reg(ldst_base_load(LoadOp::S16X), 17, 16, h(idx), extend, true));
                        self.emit_word(enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2));
                    }
                    _ => {
                        self.emit_word(enc_ldst_reg(ldst_base_load(LoadOp::S32), 17, 16, h(idx), extend, true));
                        self.emit_word(enc_alu_rrr(AluOp::Add, Size::X, 16, 16, 17));
                    }
                }
                self.emit_word(enc_br(16));
                let base = self.code_offset();
                for k in start..start + len {
                    let t = forward[jt[k as usize] as usize];
                    let (kind, size) = match level {
                        0 => (FixKind::Jt8 { base, table: start }, 1),
                        1 => (FixKind::Jt16 { base, table: start }, 2),
                        _ => (FixKind::Jt32 { base }, 4),
                    };
                    self.fixups.push(Fixup { at: self.code_offset(), label: t, kind, src: NONE });
                    self.code.extend_from_slice(&[0u8; 4][..size]);
                }
                while self.code.len() % 4 != 0 {
                    self.code.push(0);
                }
                // Nothing falls through a table.
                self.dead_end = self.code_offset();
            }
            MInst::Trap { code, after_noreturn } => {
                // Nothing after a call that does not return (as LLVM does
                // for Rust): one instruction per panic site.
                if after_noreturn && self.last_call != NONE && self.last_call + 4 == self.code_offset() {
                    self.dead_end = self.code_offset();
                    self.dead_ends.push(self.code_offset());
                } else {
                    self.emit_word(enc_brk(if code >= whizzler_ir::TRAP_BRK_IMM { code } else { 1 }))
                }
            }
            MInst::MemInline { kind, dst, src, len } => self.mem_inline(kind, dst, src, len)?,
        }
        Ok(())
    }

    fn cond_branch(&mut self, kind: CondBrKind, target: u32) {
        let far_test = matches!(kind, CondBrKind::TestBit(..)) && self.far_tests.binary_search(&self.at).is_ok();
        if self.long_branches || far_test {
            // Inverted short branch over an unconditional one.
            let inv = kind.invert();
            let w = self.cond_word(inv, 8);
            self.emit_word(w);
            self.branch(enc_b(0), target, FixKind::B26);
            return;
        }
        let fk = match kind {
            CondBrKind::TestBit(..) => FixKind::B14,
            _ => FixKind::B19,
        };
        let w = self.cond_word(kind, 0);
        self.branch(w, target, fk);
    }

    fn cond_word(&self, kind: CondBrKind, off: i64) -> u32 {
        match kind {
            CondBrKind::Cond(c) => enc_bcond(c, off),
            CondBrKind::Zero(r, sz) => enc_cbz(false, sz, hw_encoding(r.to_preg()), off),
            CondBrKind::NotZero(r, sz) => enc_cbz(true, sz, hw_encoding(r.to_preg()), off),
            CondBrKind::TestBit(r, bit, set) => enc_tbz(set, hw_encoding(r.to_preg()), bit, off),
        }
    }

    fn reloc(&mut self, kind: RelocKind, target: RelocTarget, addend: i64) {
        self.relocs.push(Reloc { offset: self.code_offset(), kind, target, addend });
    }

    fn mem_inline(&mut self, kind: MemKind, dst: Place, src: Place, len: u32) -> R<()> {
        let base = |p: Place| match p {
            Place::Reg(r) => (hw_encoding(r.to_preg()), 0),
            Place::Slot { slot, off } => (31, i64::from(self.slot_off[slot as usize]) + i64::from(off)),
        };
        let dst_place = dst;
        let ((dst, dst_off), (src, src_off)) = (base(dst), base(src));
        let len = len as i64;
        // Chunks (offset, log2 size) covering [0, len), possibly overlapping.
        let mut chunks: smallvec::SmallVec<[(i64, u32); 12]> = smallvec::SmallVec::new();
        let mut off = 0;
        while len - off >= 16 {
            chunks.push((off, 4));
            off += 16;
        }
        let rem = len - off;
        if rem > 0 {
            if len >= 16 {
                // Overlapping tail; ldp/stp need 8-byte aligned offsets.
                if (len - 16) % 8 == 0 {
                    chunks.push((len - 16, 4));
                } else if rem <= 8 {
                    chunks.push((len - 8, 3));
                } else {
                    chunks.push((len - 16, 3));
                    chunks.push((len - 8, 3));
                }
            } else {
                let lg = 63 - (rem as u64).leading_zeros(); // floor(log2(rem))
                chunks.push((0, lg));
                if rem != 1 << lg {
                    chunks.push((len - (1 << lg), lg));
                }
            }
        }
        let lop = |lg: u32| match lg {
            0 => LoadOp::U8,
            1 => LoadOp::U16,
            2 => LoadOp::U32,
            _ => LoadOp::X64,
        };
        let sop = |lg: u32| match lg {
            0 => StoreOp::B8,
            1 => StoreOp::H16,
            2 => StoreOp::W32,
            _ => StoreOp::X64,
        };
        match kind {
            MemKind::Set => {
                for &(o, lg) in &chunks {
                    if lg == 4 {
                        let mem = match dst_place {
                            Place::Reg(rn) => AMode::RegOff { rn, off: o },
                            Place::Slot { slot, off } => AMode::Slot { slot, off: i64::from(off) + o },
                        };
                        self.mem_pair(false, ldst_base_store(StoreOp::X64), 3, false, src, src, mem)?;
                    } else {
                        self.store(sop(lg), src, dst, dst_off + o)?;
                    }
                }
            }
            MemKind::Copy => {
                for &(o, lg) in &chunks {
                    let (s, d) = (src_off + o, dst_off + o);
                    if lg < 4 {
                        self.load(lop(lg), 16, src, s)?;
                        self.store(sop(lg), 16, dst, d)?;
                    } else if pair_fits(s, 8) && pair_fits(d, 8) {
                        self.emit_word(enc_ldp_stp(true, false, 2, 16, 17, src, s as i32));
                        self.emit_word(enc_ldp_stp(false, false, 2, 16, 17, dst, d as i32));
                    } else {
                        // A slot out of reach (its frame holds many spills):
                        // x17 may have to hold its address.
                        for o in [0, 8] {
                            self.load(LoadOp::X64, 16, src, s + o)?;
                            self.store(StoreOp::X64, 16, dst, d + o)?;
                        }
                    }
                }
            }
            MemKind::Move => {
                if len > 16 {
                    return internal_err("inline memmove longer than 16 bytes");
                }
                if chunks.len() == 1 && chunks[0].1 == 4 {
                    self.emit_word(enc_ldp_stp(true, false, 2, 16, 17, src, 0));
                    self.emit_word(enc_ldp_stp(false, false, 2, 16, 17, dst, 0));
                } else {
                    let regs = [16u32, 17];
                    for (k, &(o, lg)) in chunks.iter().enumerate() {
                        self.load(lop(lg), regs[k], src, o)?;
                    }
                    for (k, &(o, lg)) in chunks.iter().enumerate() {
                        self.store(sop(lg), regs[k], dst, o)?;
                    }
                }
            }
        }
        Ok(())
    }
}
