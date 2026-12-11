//! Bounded pre-RA list scheduling of hot integer code.
//!
//! Runs on virtual registers, after `machine_dce` and before register
//! allocation. Each block of a loop that is not cold is cut into regions at
//! every
//! instruction outside a small whitelist (calls, atomics, fences, compiler
//! barriers, inline assembly, traps, terminators, float and vector
//! arithmetic, anything that names a physical register other than the zero
//! register): those never move, and nothing moves across them. A region
//! holds at most [`MAX_REGION`] instructions, so the O(k²) dependence graph
//! and list scheduler cost little.
//!
//! Inside a region an instruction waits for every earlier instruction that
//! it depends on:
//!
//! * registers: read after write, write after read, write after write;
//! * NZCV: flag writers (`adds`/`subs`/`ands`, `ccmp`) and readers (`csel`,
//!   `ccmp`) keep their order; an ALU instruction whose result a compare
//!   of the region reads counts as a flag writer, so no flag reader or
//!   writer lands between the two, and the compare goes right after it
//!   when it can (`alu_compare_at` folds the two);
//! * memory: a load (a GOT address load included) never crosses a store, a
//!   store never crosses a load or another store (volatile accesses are
//!   already fenced by `CompilerBarrier`, a region boundary);
//! * `add/sub rn, rn, #imm` stays after the accesses based on `rn` before
//!   it (post-index writeback).
//!
//! A ready long-latency instruction (load, multiply, divide, CRC) goes
//! first, the one with the longest latency path to the end of the region
//! before the others; the other instructions keep their original order
//! (a full critical-path list schedule, which also sinks stores and
//! interleaves ALU chains, measured 2.4% more cycles than none on an Apple
//! core, against 4.7% fewer for this one). Within two bounds: an
//! instruction moves up at most [`MAX_HOIST`] places, and the number of
//! live values of each register bank may not exceed the peak of the
//! original order by more than [`PRESSURE_SLACK`] (a result nothing reads
//! counts only at the instruction that writes it). Where no candidate fits,
//! the earliest instruction in the original order goes next; when that
//! fallback still goes over the cap, the original order stays. The new
//! order is kept only when a
//! dual-issue in-order model of the region finishes at least
//! [`MIN_GAIN`] cycles sooner: every change of order also changes the
//! allocator's choices, which costs more than a cycle or two of latency on
//! a wide out-of-order core.
//!
//! No side table of `LowerCtx` is indexed by instruction position: calls
//! (and with them `call_infos` / `call_locs`) never move, and block ranges
//! keep their bounds. `WHIZZLER_NO_INT_SCHED=1` turns the pass off.

use whizzler_codegen::{Reg, RegClass};

use crate::inst::*;
use crate::lower::MBlock;
use crate::regs::XZR;

/// Longest region scheduled (instructions).
pub(crate) const MAX_REGION: usize = 48;
/// Most places an instruction moves up.
pub(crate) const MAX_HOIST: usize = 16;
/// Live values allowed above the original order's peak, per bank.
pub(crate) const PRESSURE_SLACK: i32 = 0;
/// Cycles the new order must save in the model (see `model_cycles`).
pub(crate) const MIN_GAIN: u32 = 2;
/// Latency from which an instruction moves up by priority.
const LONG_LATENCY: u16 = 3;
/// Instructions the model issues per cycle.
const ISSUE_WIDTH: u32 = 2;

/// `WHIZZLER_NO_INT_SCHED=1` turns the scheduler off.
pub(crate) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_NO_INT_SCHED").map_or(true, |v| v != "1"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mem {
    None,
    Load,
    Store,
}

#[derive(Clone, Copy)]
struct Node {
    defs: [Reg; 2],
    uses: [Reg; 4],
    ndef: u8,
    nuse: u8,
    mem: Mem,
    flags_def: bool,
    flags_use: bool,
    lat: u16,
}

impl Default for Node {
    fn default() -> Self {
        let zr = Reg::preg(XZR);
        Self { defs: [zr; 2], uses: [zr; 4], ndef: 0, nuse: 0, mem: Mem::None, flags_def: false, flags_use: false, lat: 1 }
    }
}

impl Node {
    #[inline]
    fn defs(&self) -> &[Reg] {
        &self.defs[..self.ndef as usize]
    }
    #[inline]
    fn uses(&self) -> &[Reg] {
        &self.uses[..self.nuse as usize]
    }
    #[inline]
    fn push_def(&mut self, r: Reg) {
        self.defs[self.ndef as usize] = r;
        self.ndef += 1;
    }
    #[inline]
    fn push_use(&mut self, r: Reg) {
        self.uses[self.nuse as usize] = r;
        self.nuse += 1;
    }
}

impl Scratch {
    /// Priority of a ready node: the latency height of a long-latency
    /// instruction (load, multiply, divide, CRC); 0 for the others, which
    /// keep their original order.
    fn node_priority(&self, i: usize) -> u32 {
        if self.nodes[i].lat >= LONG_LATENCY { self.height[i] } else { 0 }
    }
}

/// Reusable buffers of the pass.
#[derive(Default)]
pub struct Scratch {
    nodes: Vec<Node>,
    preds: Vec<u64>,
    raw: Vec<u64>,
    height: Vec<u32>,
    order: Vec<u32>,
    order_tmp: Vec<u32>,
    /// Per node: the compare that folds into it (`u8::MAX`: none).
    glue: Vec<u8>,
    tmp: Vec<MInst>,
    locs_tmp: Vec<u64>,
    /// Per vreg: operand reads still to schedule in the region.
    remaining: Vec<u32>,
    /// Per vreg: reads in the region.
    region_uses: Vec<u32>,
    touched: Vec<u32>,
}

fn alu_latency(op: AluOp) -> u16 {
    match op {
        AluOp::Udiv | AluOp::Sdiv => 8,
        AluOp::Smulh | AluOp::Umulh => 4,
        AluOp::Crc32b | AluOp::Crc32h | AluOp::Crc32w | AluOp::Crc32x => 3,
        AluOp::Crc32cb | AluOp::Crc32ch | AluOp::Crc32cw | AluOp::Crc32cx => 3,
        _ => 1,
    }
}

fn sets_flags(op: AluOp) -> bool {
    matches!(op, AluOp::Adds | AluOp::Subs | AluOp::Ands)
}

fn amode_regs(m: &AMode, n: &mut Node) {
    match *m {
        AMode::RegOff { rn, .. } => n.push_use(rn),
        AMode::RegReg { rn, rm, .. } | AMode::RegExt { rn, rm, .. } => {
            n.push_use(rn);
            n.push_use(rm);
        }
        AMode::Symbol { .. } | AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } => {}
    }
}

/// Registers, flags and memory effect of a schedulable instruction; `None`
/// for a region boundary.
fn node_of(mi: &MInst) -> Option<Node> {
    let mut n = Node::default();
    match *mi {
        MInst::AluRRR { op, rd, rn, rm, .. } => {
            n.push_def(rd);
            n.push_use(rn);
            n.push_use(rm);
            n.flags_def = sets_flags(op);
            n.lat = alu_latency(op);
        }
        MInst::AluRRRShift { op, rd, rn, rm, .. } | MInst::AluRRRExt { op, rd, rn, rm, .. } => {
            n.push_def(rd);
            n.push_use(rn);
            n.push_use(rm);
            n.flags_def = sets_flags(op);
            n.lat = alu_latency(op).max(2);
        }
        MInst::AluRRImm12 { op, rd, rn, .. } | MInst::AluRRImmLogic { op, rd, rn, .. } => {
            n.push_def(rd);
            n.push_use(rn);
            n.flags_def = sets_flags(op);
            n.lat = alu_latency(op);
        }
        MInst::AluRRRR { rd, rn, rm, ra, .. } => {
            n.push_def(rd);
            n.push_use(rn);
            n.push_use(rm);
            n.push_use(ra);
            n.lat = 3;
        }
        MInst::BitRR { rd, rn, .. } | MInst::Bfm { rd, rn, .. } => {
            n.push_def(rd);
            n.push_use(rn);
        }
        MInst::BfmInsert { rd, base, src, .. } => {
            n.push_def(rd);
            n.push_use(base);
            n.push_use(src);
        }
        MInst::Extr { rd, rn, rm, .. } => {
            n.push_def(rd);
            n.push_use(rn);
            n.push_use(rm);
        }
        MInst::LoadConst { rd, .. } | MInst::StackAddr { rd, .. } => n.push_def(rd),
        MInst::SymbolAddr { rd, got, .. } => {
            n.push_def(rd);
            n.lat = 2;
            // A GOT address is a load from the GOT entry.
            if got {
                n.mem = Mem::Load;
            }
        }
        MInst::Mov { rd, rm } => {
            n.push_def(rd);
            n.push_use(rm);
        }
        MInst::CSel { rd, rn, rm, .. } => {
            n.push_def(rd);
            n.push_use(rn);
            n.push_use(rm);
            n.flags_use = true;
        }
        MInst::CCmp { rn, rm, .. } => {
            n.push_use(rn);
            n.push_use(rm);
            n.flags_use = true;
            n.flags_def = true;
        }
        MInst::CCmpImm { rn, .. } => {
            n.push_use(rn);
            n.flags_use = true;
            n.flags_def = true;
        }
        MInst::Load { rd, ref mem, .. } => {
            n.push_def(rd);
            amode_regs(mem, &mut n);
            n.mem = Mem::Load;
            n.lat = 4;
        }
        MInst::LoadPair { rd1, rd2, ref mem, .. } => {
            n.push_def(rd1);
            n.push_def(rd2);
            amode_regs(mem, &mut n);
            n.mem = Mem::Load;
            n.lat = 4;
        }
        MInst::Store { rt, ref mem, .. } => {
            n.push_use(rt);
            amode_regs(mem, &mut n);
            n.mem = Mem::Store;
        }
        MInst::StorePair { rt1, rt2, ref mem, .. } => {
            n.push_use(rt1);
            n.push_use(rt2);
            amode_regs(mem, &mut n);
            n.mem = Mem::Store;
        }
        _ => return None,
    }
    let zr = Reg::preg(XZR);
    let mut w = 0u8;
    for i in 0..n.ndef as usize {
        let r = n.defs[i];
        if r == zr {
            continue;
        }
        if !r.is_virtual() {
            return None;
        }
        n.defs[w as usize] = r;
        w += 1;
    }
    n.ndef = w;
    let mut w = 0u8;
    for i in 0..n.nuse as usize {
        let r = n.uses[i];
        if r == zr {
            continue;
        }
        if !r.is_virtual() {
            return None;
        }
        n.uses[w as usize] = r;
        w += 1;
    }
    n.nuse = w;
    Some(n)
}

/// `rd = rn ± imm` of the shape the emitter folds into a post-index access.
fn base_bump(mi: &MInst) -> Option<Reg> {
    match *mi {
        MInst::AluRRImm12 { op: AluOp::Add | AluOp::Sub, sz: Size::X, rn, lsl12: false, .. } => Some(rn),
        _ => None,
    }
}

/// ALU result a compare folds into (`alu_compare_at`).
fn compare_source(mi: &MInst) -> Option<Reg> {
    let zr = Reg::preg(XZR);
    match *mi {
        MInst::AluRRR { op, rd, rn, .. }
        | MInst::AluRRRShift { op, rd, rn, .. }
        | MInst::AluRRRExt { op, rd, rn, .. }
        | MInst::AluRRImm12 { op, rd, rn, .. }
        | MInst::AluRRImmLogic { op, rd, rn, .. }
            if sets_flags(op) && rd == zr =>
        {
            Some(rn)
        }
        _ => None,
    }
}

fn foldable_alu(mi: &MInst) -> bool {
    match *mi {
        MInst::AluRRR { op, .. }
        | MInst::AluRRRShift { op, .. }
        | MInst::AluRRRExt { op, .. }
        | MInst::AluRRImm12 { op, .. }
        | MInst::AluRRImmLogic { op, .. } => {
            matches!(op, AluOp::Add | AluOp::Adds | AluOp::Sub | AluOp::Subs | AluOp::And | AluOp::Ands)
        }
        _ => false,
    }
}

fn reg_pressure_bank(class: RegClass) -> usize {
    usize::from(class != RegClass::Int)
}

/// Schedules every region of the blocks `hot` selects (by index in
/// `mblocks`); returns the number of regions whose order changed. `uses`
/// counts the reads of each vreg in the whole function (block arguments
/// included). `locs` is the source location of each instruction (empty
/// without debug info): it moves with its instruction.
pub(crate) fn schedule(
    insts: &mut [MInst],
    locs: &mut [u64],
    mblocks: &[MBlock],
    hot: &[bool],
    uses: &[u32],
    vreg_class: &[RegClass],
    s: &mut Scratch,
) -> usize {
    let mut changed = 0;
    s.remaining.resize(vreg_class.len().max(s.remaining.len()), 0);
    s.region_uses.resize(s.remaining.len(), 0);
    for (mb, _) in mblocks.iter().zip(hot).filter(|(_, h)| **h) {
        let (mut start, end) = (mb.start as usize, mb.end as usize);
        while start < end {
            // Skip boundaries, then take the longest region.
            s.nodes.clear();
            let mut i = start;
            while i < end && s.nodes.len() < MAX_REGION {
                match node_of(&insts[i]) {
                    Some(n) => s.nodes.push(n),
                    None => break,
                }
                i += 1;
            }
            if s.nodes.is_empty() {
                start += 1;
                continue;
            }
            if schedule_region(&mut insts[start..i], uses, vreg_class, s) {
                changed += 1;
                if let Some(region) = locs.get_mut(start..i) {
                    s.locs_tmp.clear();
                    s.locs_tmp.extend(s.order.iter().map(|&k| region[k as usize]));
                    region.copy_from_slice(&s.locs_tmp);
                }
            }
            start = i;
        }
    }
    changed
}

/// Schedules one region whose nodes are in `s.nodes`; returns true when the
/// order changed.
fn schedule_region(region: &mut [MInst], uses: &[u32], vreg_class: &[RegClass], s: &mut Scratch) -> bool {
    let k = region.len();
    debug_assert_eq!(k, s.nodes.len());
    debug_assert!(k <= 64);
    // Nothing to overlap without a hoistable long-latency instruction.
    if k < 3 || !s.nodes[1..].iter().any(|n| n.lat >= LONG_LATENCY) {
        return false;
    }
    // Instructions a compare of the region folds into join the flag chain
    // as writers: nothing that reads or writes flags gets between them.
    s.glue.clear();
    s.glue.resize(k, u8::MAX);
    for c in 0..k {
        if let Some(src) = compare_source(&region[c])
            && let Some(j) = (0..c).rev().find(|&j| s.nodes[j].defs().contains(&src))
            && foldable_alu(&region[j])
        {
            s.nodes[j].flags_def = true;
            s.glue[j] = c as u8;
        }
    }
    s.preds.clear();
    s.preds.resize(k, 0);
    s.raw.clear();
    s.raw.resize(k, 0);
    let mut flag_defs = 0u64;
    let mut flag_uses = 0u64;
    let mut mem_loads = 0u64;
    let mut mem_stores = 0u64;
    for i in 0..k {
        let bump = base_bump(&region[i]);
        let b = s.nodes[i];
        let b_defs = b.defs();
        let b_uses = b.uses();
        let mut p = 0u64;
        if b.flags_def {
            p |= flag_defs | flag_uses;
        } else if b.flags_use {
            p |= flag_defs;
        }
        match b.mem {
            Mem::Store => p |= mem_loads | mem_stores,
            Mem::Load => p |= mem_stores,
            Mem::None => {}
        }
        let mut r = 0u64;
        for (j, &a) in s.nodes[..i].iter().enumerate() {
            let a_defs = a.defs();
            let raw = !a_defs.is_empty() && !b_uses.is_empty() && b_uses.iter().any(|reg| a_defs.contains(reg));
            if raw {
                r |= 1 << j;
                p |= 1 << j;
                continue;
            }
            if (p >> j) & 1 != 0 {
                continue;
            }
            let a_uses = a.uses();
            let war = !b_defs.is_empty() && !a_uses.is_empty() && b_defs.iter().any(|reg| a_uses.contains(reg));
            let waw = !b_defs.is_empty() && !a_defs.is_empty() && b_defs.iter().any(|reg| a_defs.contains(reg));
            let writeback = bump.is_some_and(|rn| a.mem != Mem::None && a_uses.contains(&rn));
            if war || waw || writeback {
                p |= 1 << j;
            }
        }
        s.preds[i] = p;
        s.raw[i] = r;
        if b.flags_def {
            flag_defs |= 1 << i;
        }
        if b.flags_use {
            flag_uses |= 1 << i;
        }
        match b.mem {
            Mem::Store => mem_stores |= 1 << i,
            Mem::Load => mem_loads |= 1 << i,
            Mem::None => {}
        }
    }
    // Latency height to the end of the region.
    s.height.clear();
    s.height.resize(k, 0);
    for i in (0..k).rev() {
        let mut h = u32::from(s.nodes[i].lat);
        for j in i + 1..k {
            if s.preds[j] >> i & 1 != 0 {
                let w = if s.raw[j] >> i & 1 != 0 { u32::from(s.nodes[i].lat) } else { 0 };
                h = h.max(w + s.height[j]);
            }
        }
        s.height[i] = h;
    }
    // Register pressure: reads of each vreg in the region, and the peak of
    // the original order.
    s.touched.clear();
    for n in &s.nodes {
        for r in n.uses().iter().chain(n.defs().iter()) {
            let v = r.as_vreg().unwrap().index();
            if s.region_uses[v] == 0 && s.remaining[v] == 0 {
                s.touched.push(v as u32);
            }
        }
        for r in n.uses() {
            s.region_uses[r.as_vreg().unwrap().index()] += 1;
        }
    }
    for &v in &s.touched {
        s.remaining[v as usize] = s.region_uses[v as usize];
    }
    // A value dies in the region when the region holds all its reads.
    let dies = |v: usize, region_uses: &[u32]| uses.get(v).is_some_and(|&u| u == region_uses[v]);
    // Change of the live count across `n`, and the live count right after
    // `n` relative to before it: a result nothing reads (the second result
    // of an `ldp`) holds a register only there.
    let delta = |n: &Node, remaining: &[u32], region_uses: &[u32]| -> ([i32; 2], [i32; 2]) {
        let mut d = [0i32; 2];
        let mut dead = [0i32; 2];
        let defs = n.defs();
        let nuses = n.uses();
        for (x, r) in defs.iter().enumerate() {
            if !defs[..x].contains(r) {
                let v = r.as_vreg().unwrap().index();
                if uses.get(v) == Some(&0) {
                    dead[reg_pressure_bank(vreg_class[v])] += 1;
                } else {
                    d[reg_pressure_bank(vreg_class[v])] += 1;
                }
            }
        }
        for (x, r) in nuses.iter().enumerate() {
            let v = r.as_vreg().unwrap().index();
            let seen = nuses[..x].iter().filter(|q| *q == r).count() as u32;
            if remaining[v] == seen + 1 && dies(v, region_uses) && !defs.contains(r) {
                d[reg_pressure_bank(vreg_class[v])] -= 1;
            }
        }
        (d, [d[0] + dead[0], d[1] + dead[1]])
    };
    let mut cur = [0i32; 2];
    let mut limit = [0i32; 2];
    for i in 0..k {
        let (d, high) = delta(&s.nodes[i], &s.remaining, &s.region_uses);
        for b in 0..2 {
            limit[b] = limit[b].max(cur[b] + high[b]);
            cur[b] += d[b];
        }
        for r in s.nodes[i].uses() {
            s.remaining[r.as_vreg().unwrap().index()] -= 1;
        }
    }
    for &v in &s.touched {
        s.remaining[v as usize] = s.region_uses[v as usize];
    }
    for l in &mut limit {
        *l += PRESSURE_SLACK;
    }
    // List scheduling.
    s.order.clear();
    let mut done = 0u64;
    let all_mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
    cur = [0; 2];
    // Peak of the new order: the fallback and the folded compares may go
    // over the cap, and then the original order stays.
    let mut peak = [0i32; 2];
    while s.order.len() < k {
        let p = s.order.len();
        let mut best: Option<(usize, u32)> = None;
        let mut first: Option<usize> = None;
        let mut rem = all_mask & !done;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            if s.preds[i] & !done != 0 {
                continue;
            }
            if first.is_none() {
                first = Some(i);
            }
            if i > p + MAX_HOIST {
                break;
            }
            let pr = s.node_priority(i);
            if best.is_some_and(|(_, bp)| pr <= bp) {
                continue;
            }
            let (_, high) = delta(&s.nodes[i], &s.remaining, &s.region_uses);
            if cur[0] + high[0] <= limit[0] && cur[1] + high[1] <= limit[1] {
                best = Some((i, pr));
            }
        }
        // A compare follows the instruction it folds into when it is ready.
        let i = match s.order.last().map(|&l| s.glue[l as usize]) {
            Some(c) if c != u8::MAX && s.preds[c as usize] & !done == 0 => c as usize,
            _ => best.map(|(b, _)| b).or(first).expect("a ready instruction"),
        };
        let (d, high) = delta(&s.nodes[i], &s.remaining, &s.region_uses);
        for b in 0..2 {
            peak[b] = peak[b].max(cur[b] + high[b]);
            cur[b] += d[b];
        }
        for r in s.nodes[i].uses() {
            s.remaining[r.as_vreg().unwrap().index()] -= 1;
        }
        done |= 1 << i;
        s.order.push(i as u32);
    }
    for &v in &s.touched {
        s.remaining[v as usize] = 0;
        s.region_uses[v as usize] = 0;
    }
    if s.order.iter().enumerate().all(|(p, &i)| p == i as usize) || (0..2).any(|b| peak[b] > limit[b]) {
        return false;
    }
    let new = model_cycles(&s.order, &s.nodes, &s.raw, &mut s.height);
    s.order_tmp.clear();
    s.order_tmp.extend(0..k as u32);
    let old = model_cycles(&s.order_tmp, &s.nodes, &s.raw, &mut s.height);
    if new + MIN_GAIN > old {
        return false;
    }
    s.tmp.clear();
    s.tmp.extend(s.order.iter().map(|&i| region[i as usize]));
    region.copy_from_slice(&s.tmp);
    true
}

/// Cycles until the last result of `order` is ready when instructions
/// issue in order, `ISSUE_WIDTH` per cycle, each once its register inputs
/// are ready (`done` is scratch).
fn model_cycles(order: &[u32], nodes: &[Node], raw: &[u64], done: &mut Vec<u32>) -> u32 {
    done.clear();
    done.resize(nodes.len(), 0);
    let (mut cycle, mut issued, mut end) = (0u32, 0u32, 0u32);
    for &i in order {
        let i = i as usize;
        let mut ready = cycle;
        let mut m = raw[i];
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            m &= m - 1;
            ready = ready.max(done[j]);
        }
        if ready == cycle && issued == ISSUE_WIDTH {
            ready += 1;
        }
        if ready != cycle {
            cycle = ready;
            issued = 0;
        }
        issued += 1;
        done[i] = cycle + u32::from(nodes[i].lat);
        end = end.max(done[i]);
    }
    end
}
