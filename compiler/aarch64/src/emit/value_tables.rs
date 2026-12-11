//! Collapse jump tables whose arms only produce an integer, or load from
//! one base at evenly spaced offsets, and rejoin or return. The allocated
//! code shows which register each arm writes.

use super::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

/// Value arrays can be larger than any scalar or vector literal. Each
/// dispatch has an ADR to its array, patched after the final layout.
#[derive(Default)]
pub(super) struct Pool {
    bytes: Vec<u8>,
    refs: Vec<(u32, u32)>,
    offsets: FxHashMap<(Vec<u64>, usize), u32>,
    align: u32,
}

impl Pool {
    pub(super) fn clear(&mut self) {
        self.bytes.clear();
        self.refs.clear();
        self.offsets.clear();
        self.align = 4;
    }

    pub(super) fn shift_positions(&mut self, shift: impl Fn(u32) -> u32) {
        for (at, _) in &mut self.refs { *at = shift(*at); }
    }

    fn push(&mut self, at: u32, values: Vec<u64>, width: usize) {
        let offset = self.offsets.entry((values, width)).or_insert_with_key(|(values, width)| {
            let width = *width;
            let align = width.max(4);
            self.align = self.align.max(align as u32);
            let offset = self.bytes.len().next_multiple_of(align);
            self.bytes.resize(offset, 0);
            for &value in values { self.bytes.extend_from_slice(&value.to_le_bytes()[..width]); }
            offset as u32
        });
        self.refs.push((at, *offset));
    }

    pub(super) fn append(&self, code: &mut Vec<u8>) -> Option<u32> {
        if self.refs.is_empty() { return Some(4); }
        let base = code.len().next_multiple_of(self.align as usize);
        for &(at, offset) in &self.refs {
            let addr = patch_literal(enc_adr(16, 0), base as i64 + i64::from(offset) - i64::from(at))?;
            code[at as usize..at as usize + 4].copy_from_slice(&addr.to_le_bytes());
        }
        code.resize(base, 0);
        code.extend_from_slice(&self.bytes);
        code.resize(code.len().next_multiple_of(4), 0);
        Some(self.align)
    }
}

struct Sites {
    entries: Vec<u32>,
    metadata: Vec<u32>,
    branches: FxHashMap<u32, usize>,
    literals: FxHashMap<u32, usize>,
}

impl Sites {
    fn new(ec: &EmitCtx) -> Self {
        let mut entries = Vec::with_capacity(ec.fixups.len());
        let mut metadata = Vec::new();
        let mut branches = FxHashMap::default();
        for (k, &fx) in ec.fixups.iter().enumerate() {
            if let Some(t) = fx.target(ec) {
                entries.push(t);
                if matches!(fx.kind, FixKind::B26 | FixKind::B26At) {
                    branches.insert(fx.at, k);
                }
            }
        }
        for &(pc, pad, _) in &ec.call_sites {
            entries.push(ec.label_off[ec.forward[pad as usize] as usize]);
            metadata.push(pc);
        }
        metadata.extend(ec.relocs.iter().map(|r| r.offset));
        metadata.extend_from_slice(&ec.win_epilogues);
        let literals = ec.pool_fix.iter().enumerate().map(|(i, &(at, _))| (at, i)).collect();
        metadata.extend(ec.pool_fix.iter().map(|&(at, _)| at));
        entries.sort_unstable();
        metadata.sort_unstable();
        Self { entries, metadata, branches, literals }
    }
}

fn between(positions: &[u32], start: u32, end: u32) -> &[u32] {
    &positions[positions.partition_point(|&p| p < start)..positions.partition_point(|&p| p < end)]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Exit {
    Join(u32),
    Return,
}

struct Arm {
    end: u32,
    /// The constant, or the byte offset of `load`.
    value: u64,
    dest: u32,
    /// A load with its offset cleared (the base and destination remain),
    /// or 0 for a constant.
    load: u32,
    exit: Exit,
    branch: Option<usize>,
    literal: Option<usize>,
}

struct Case {
    at: u32,
    entries: usize,
    arm: Option<Arm>,
}

impl Case {
    fn result(&self) -> Option<(u32, u32, Exit)> {
        self.arm.as_ref().map(|a| (a.dest, a.load, a.exit))
    }
}

/// log2 of the bytes accessed by a load with an immediate offset.
fn load_log2(w: u32) -> u32 {
    if w & 0x0480_0000 == 0x0480_0000 { 4 } else { w >> 30 }
}

/// A load with a scaled or unscaled immediate: the word in its scaled form
/// with the offset cleared, and the byte offset.
fn load_word(w: u32) -> Option<(u32, i64)> {
    // Stores have opc 0, or opc 2 for a Q register. An X-sized integer opc
    // 2 is a prefetch.
    let (size, opc, fp) = (w >> 30, w >> 22 & 3, w & 1 << 26 != 0);
    let is_load = if fp { opc == 1 || (opc == 3 && size == 0) } else { opc == 1 || (opc >= 2 && size + opc < 5) };
    if !is_load { return None; }
    let (word, off) = if w & 0x3b00_0000 == 0x3900_0000 {
        (w & !0x003f_fc00, i64::from(w >> 10 & 0xfff) << load_log2(w))
    } else if w & 0x3b20_0c00 == 0x3800_0000 {
        (w & !0x001f_f000 | 1 << 24, i64::from((w << 11) as i32 >> 23))
    } else {
        return None;
    };
    // The dispatch clobbers x16 and x17.
    (!matches!(w >> 5 & 31, 16 | 17)).then_some((word, off))
}

/// A constant as materialized by the emitter: MOVZ/MOVN, ORR immediate,
/// MOVK, or an integer LDR literal. The full X value matters, including
/// the upper zeroes of a W write.
fn constant_word(w: u32, dest: u32, value: Option<u64>) -> Option<u64> {
    if w & 31 != dest { return None; }
    let sz = if w >> 31 == 0 { Size::W } else { Size::X };
    let mask = u64::MAX >> (64 - sz.bits());
    if w & 0x1f80_0000 == 0x1280_0000 {
        let shift = (w >> 21 & 3) * 16;
        if shift >= sz.bits() { return None; }
        let imm = u64::from(w >> 5 & 0xffff) << shift;
        let v = match (w >> 29 & 3, value) {
            (0, None) => !imm,
            (2, None) => imm,
            (3, Some(v)) => (v & !(0xffffu64 << shift)) | imm,
            _ => return None,
        };
        return Some(v & mask);
    }
    if w & 0x7f80_0000 == 0x3200_0000 && w >> 5 & 31 == if value.is_some() { dest } else { 31 } {
        let bits = decode_logical_imm((w >> 10 & 0x1fff) as u16, sz)?;
        return Some((value.unwrap_or(0) | bits) & mask);
    }
    (value.is_none() && w == enc_alu_rrr(AluOp::Orr, sz, dest, 31, 31)).then_some(0)
}

fn read_arm(ec: &EmitCtx, sites: &Sites, at: u32, frameless: bool) -> Option<Arm> {
    let w = word_at(&ec.code, at)?;
    // A relocated offset is not final.
    if let Some((load, off)) = load_word(w)
        && sites.metadata.binary_search(&at).is_err()
    {
        // A vector register's number is free for any use of its own.
        if load & 1 << 26 == 0 && !is_allocatable_preg(PReg((w & 31) as u8)) { return None; }
        let (end, exit, branch) = read_exit(ec, sites, at + 4, frameless)?;
        return Some(Arm { end, value: off as u64, dest: w & 31, load, exit, branch, literal: None });
    }
    let dest = w & 31;
    if !is_allocatable_preg(PReg(dest as u8)) { return None; }
    let literal = sites.literals.get(&at).copied().filter(|_| w & 0xbf00_0000 == 0x1800_0000);
    let mut value = if let Some(k) = literal {
        let mask = if w >> 30 == 0 { u32::MAX as u64 } else { u64::MAX };
        ec.pool[ec.pool_fix[k].1 as usize].bits as u64 & mask
    } else {
        constant_word(w, dest, None)?
    };
    let mut end = at + 4;
    // The emitter needs at most four instructions to build any constant.
    while end - at < 16 {
        let Some(next) = word_at(&ec.code, end).and_then(|w| constant_word(w, dest, Some(value))) else { break };
        value = next;
        end += 4;
    }
    let (end, exit, branch) = read_exit(ec, sites, end, frameless)?;
    Some(Arm { end, value, dest, load: 0, exit, branch, literal })
}

/// Where an arm goes from `end`: the end of its own code, its exit and the
/// branch it takes there.
fn read_exit(ec: &EmitCtx, sites: &Sites, mut end: u32, frameless: bool) -> Option<(u32, Exit, Option<usize>)> {
    let word = word_at(&ec.code, end);
    let branch = sites.branches.get(&end).copied().filter(|_| word == Some(enc_b(0)));
    let exit = if let Some(k) = branch {
        let target = ec.fixups[k].target(ec)?;
        end += 4;
        if frameless && word_at(&ec.code, target) == Some(RET) { Exit::Return } else { Exit::Join(target) }
    } else if frameless && word == Some(RET) {
        end += 4;
        Exit::Return
    } else {
        Exit::Join(end)
    };
    Some((end, exit, branch))
}

struct Lookup {
    dest: u32,
    load: u32,
    index: u32,
    extend: u32,
    end: u32,
    exit: Exit,
    /// One distinct target may skip the value-producing arms entirely.
    /// Its entries contain a marker distinguishable from every result.
    side_exit: Option<(u32, u64)>,
    /// Owned runs of cases outside the original dispatch and its suffix.
    detached: SmallVec<[(u32, u32); 4]>,
    values: Vec<u64>,
    branches: SmallVec<[usize; 16]>,
    literals: SmallVec<[usize; 4]>,
    instructions: usize,
}

fn lookup(ec: &EmitCtx, sites: &Sites, base: u32, width: u32, table: &[Fixup], frameless: bool) -> Option<Lookup> {
    let (index, extend) = jump_table_index(&ec.code, base, width)?;
    let adr = base - 16;
    let first = align_up(base + table.len() as u32 * width, 4);
    if table.iter().enumerate().any(|(i, fx)| fx.at != base + i as u32 * width) {
        return None;
    }
    let targets: Vec<_> = table.iter().map(|&fx| fx.target(ec).unwrap()).collect();
    let mut sorted = targets.clone();
    sorted.sort_unstable();
    let mut cases = Vec::new();
    let mut i = 0;
    while i < sorted.len() {
        let at = sorted[i];
        let n = sorted[i..].partition_point(|&p| p == at);
        if at == NONE { return None; }
        cases.push(Case { at, entries: n, arm: read_arm(ec, sites, at, frameless) });
        i += n;
    }
    // Only one target may be exceptional. If the first two decoded
    // cases disagree, a third must identify the common register and exit.
    let mut keys = cases.iter().filter_map(Case::result);
    let a = keys.next()?;
    let common = match keys.next() {
        Some(b) if b != a => keys.next().filter(|&c| c == a || c == b)?,
        _ => a,
    };
    let (dest, load, exit) = common;
    let mut end = first;
    let mut detached: SmallVec<[(u32, u32); 4]> = SmallVec::new();
    let mut branches = SmallVec::new();
    let mut literals = SmallVec::new();
    let mut side = None;
    for case in &cases {
        let at = case.at;
        let Some(arm) = case.arm.as_ref().filter(|a| (a.dest, a.load, a.exit) == common) else {
            if side.replace(at).is_some() { return None; }
            continue;
        };
        // Other predecessors still need the original case. A detached
        // run can also have a fallthrough predecessor absent from fixups.
        if between(&sites.entries, at, at + 1).len() != case.entries { continue; }
        if at == end {
            end = arm.end;
        } else {
            let next = detached.last().is_some_and(|&(_, e)| e == at);
            if !next && !starts_run(&ec.code, at) { continue; }
            if at < first && arm.end > adr { return None; }
            if !between(&sites.entries, at + 1, arm.end).is_empty() { continue; }
            let metadata = between(&sites.metadata, at, arm.end);
            if metadata != arm.literal.map(|_| at).as_slice() { continue; }
            if next {
                detached.last_mut().unwrap().1 = arm.end;
            } else {
                detached.push((at, arm.end));
            }
        }
        branches.extend(arm.branch);
        literals.extend(arm.literal);
    }
    let mut entries = between(&sorted, adr + 1, end).to_vec();
    entries.extend(branches.iter().filter_map(|&k: &usize| {
        let t = ec.fixups[k].target(ec)?;
        (adr < t && t < end).then_some(t)
    }));
    entries.sort_unstable();
    if between(&sites.entries, adr + 1, end) != entries {
        return None;
    }
    let mut owned_literals: SmallVec<[u32; 4]> = literals.iter().map(|&k: &usize| ec.pool_fix[k].0)
        .filter(|&at| (adr..end).contains(&at)).collect();
    owned_literals.sort_unstable();
    if between(&sites.metadata, adr, end) != owned_literals.as_slice() {
        return None;
    }
    let removed = |t| (adr..end).contains(&t) || detached.iter().any(|&(a, b)| (a..b).contains(&t));
    if matches!(exit, Exit::Join(t) if t == NONE || removed(t)) || side.is_some_and(removed) { return None; }
    let side_exit = if let Some(t) = side {
        let normal = cases.iter().filter(|c| c.at != t).filter_map(|c| c.arm.as_ref().map(|a| a.value));
        // Prefer zero, otherwise test a bit clear in every normal result.
        let marker = if normal.clone().any(|v| v == 0) {
            let used = normal.fold(0, |mask, v| mask | v);
            1u64.checked_shl(used.trailing_ones())?
        } else { 0 };
        Some((t, marker))
    } else { None };
    let values = targets.iter().map(|&t| {
        if let Some((at, marker)) = side_exit && t == at { return marker; }
        cases[cases.binary_search_by_key(&t, |c| c.at).unwrap()].arm.as_ref().unwrap().value
    }).collect();
    let detached_bytes: u32 = detached.iter().map(|&(s, e)| e - s).sum();
    let instructions = ((end - adr) - (first - base) + detached_bytes) as usize / 4;
    Some(Lookup { dest, load, index, extend, end, exit, side_exit, detached, values, branches, literals, instructions })
}

fn load_op(values: &[u64]) -> LoadOp {
    let widths: [(LoadOp, fn(u64) -> u64); 8] = [
        (LoadOp::U8, |n| n as u8 as u64),
        (LoadOp::S8W, |n| n as i8 as i32 as u32 as u64),
        (LoadOp::S8X, |n| n as i8 as u64),
        (LoadOp::U16, |n| n as u16 as u64),
        (LoadOp::S16W, |n| n as i16 as i32 as u32 as u64),
        (LoadOp::S16X, |n| n as i16 as u64),
        (LoadOp::U32, |n| n as u32 as u64),
        (LoadOp::S32, |n| n as i32 as u64),
    ];
    widths.into_iter().find_map(|(op, extend)| values.iter().all(|&n| n == extend(n)).then_some(op))
        .unwrap_or(LoadOp::X64)
}

/// Two values can be selected from a bitmap without reading memory or
/// changing NZCV. One extracted bit suffices for booleans and powers of
/// two. Other pairs select between a value and its XOR with the delta.
fn bitmap(plan: &Lookup) -> Option<SmallVec<[u32; 8]>> {
    if plan.side_exit.is_some() || plan.values.len() > 64 { return None; }
    let first = plan.values[0];
    let Some(second) = plan.values.iter().copied().find(|&n| n != first) else {
        let mut words = SmallVec::new();
        materialize_const(plan.dest, first, Size::X, |w| words.push(w));
        return Some(words);
    };
    let (a, b) = if second == 0 { (second, first) } else { (first, second) };
    let mut bits = 0u64;
    for (i, &v) in plan.values.iter().enumerate() {
        if v == b {
            bits |= 1 << i;
        } else if v != a {
            return None;
        }
    }
    let bit_sz = if plan.values.len() <= 32 { Size::W } else { Size::X };
    let sz = if a | b <= u32::MAX as u64 { Size::W } else { Size::X };
    let mut words = SmallVec::new();
    materialize_const(16, bits, bit_sz, |w| words.push(w));
    words.push(enc_alu_rrr(AluOp::Lsrv, bit_sz, 16, 16, plan.index));
    if a == 0 && b.is_power_of_two() {
        let shift = (sz.bits() - b.trailing_zeros()) % sz.bits();
        words.push(enc_bfm(false, sz, plan.dest, 16, shift as u8, 0));
    } else {
        let delta = a ^ b;
        let dest = if a == 0 { plan.dest } else { 16 };
        let needs_mask = delta != u64::MAX >> (64 - sz.bits());
        words.push(enc_bfm(true, sz, if needs_mask { 16 } else { dest }, 16, 0, 0));
        let mut logical = |op, dest, value| {
            if let Some(bits) = logical_imm(value, sz.bits()) {
                words.push(enc_logic_imm(op, sz, dest, 16, bits));
            } else {
                materialize_const(17, value, sz, |w| words.push(w));
                words.push(enc_alu_rrr(op, sz, dest, 16, 17));
            }
        };
        if needs_mask { logical(AluOp::And, dest, delta); }
        if a != 0 { logical(AluOp::Eor, plan.dest, a); }
    }
    Some(words)
}

/// The first value and the step of evenly spaced, distinct values.
fn affine(plan: &Lookup) -> Option<(u64, u64)> {
    let (&first, &second) = (plan.values.first()?, plan.values.get(1)?);
    let step = second.wrapping_sub(first);
    (plan.side_exit.is_none() && step != 0
        && plan.values.windows(2).all(|v| v[1].wrapping_sub(v[0]) == step))
        .then_some((first, step))
}

/// One load through the index replaces arms that read the same base at
/// evenly spaced offsets. It stays where the dispatch was, behind its
/// bounds check, and reads exactly what the selected arm read.
fn indexed_load(plan: &Lookup) -> Option<SmallVec<[u32; 8]>> {
    let (first, step) = affine(plan)?;
    let (off, step) = (first as i64, step as i64);
    let (log2, rn) = (load_log2(plan.load), plan.load >> 5 & 31);
    let load = plan.load & !0x3ff;
    if off == 0 && (step == 1 || step == 1 << log2) {
        return Some(smallvec::smallvec![enc_ldst_reg(load, plan.dest, rn, plan.index, plan.extend, step != 1)]);
    }
    let shift = step.unsigned_abs().trailing_zeros();
    if !step.unsigned_abs().is_power_of_two() || shift > 4 { return None; }
    let (op, ext) = (if step < 0 { AluOp::Sub } else { AluOp::Add }, if plan.extend == 2 { ExtOp::Uxtw } else { ExtOp::Uxtx });
    let mut words = smallvec::smallvec![enc_alu_rrr_ext(op, Size::X, 16, rn, plan.index, ext, shift as u8)];
    let size = 1i64 << log2;
    words.push(if off >= 0 && off % size == 0 && off / size < 4096 {
        enc_ldst_uimm(load, plan.dest, 16, (off / size) as u32)
    } else {
        // Every other offset came from an unscaled load.
        enc_ldst_simm9(load, plan.dest, 16, off as i32)
    });
    Some(words)
}

/// Evenly spaced constants are arithmetic on the index. Only its low word
/// is known to be clean.
fn affine_constant(plan: &Lookup) -> Option<SmallVec<[u32; 8]>> {
    let (first, step) = affine(plan)?;
    let (dest, index) = (plan.dest, plan.index);
    let narrow = plan.values.iter().all(|&v| v <= u64::from(u32::MAX));
    if first == 0 && step.is_power_of_two() && step.trailing_zeros() < 32 {
        let shift = step.trailing_zeros();
        return Some(smallvec::smallvec![if shift == 0 {
            enc_alu_rrr(AluOp::Orr, Size::W, dest, 31, index)
        } else {
            enc_bfm(false, Size::X, dest, index, 64 - shift as u8, 31)
        }]);
    }
    if step == 1 && (narrow || plan.extend == 3) {
        let sz = if narrow { Size::W } else { Size::X };
        let neg = first.wrapping_neg() & (u64::MAX >> (64 - sz.bits()));
        for (op, imm) in [(AluOp::Add, first), (AluOp::Sub, neg)] {
            if let Some((imm, lsl12)) = imm12(imm) {
                return Some(smallvec::smallvec![enc_alu_imm12(op, sz, dest, index, imm, lsl12)]);
            }
        }
    }
    let mut words = SmallVec::new();
    let (neg, size) = ((step as i64) < 0, (step as i64).unsigned_abs());
    if size.is_power_of_two() && size <= 16 {
        let (op, ext) = (if neg { AluOp::Sub } else { AluOp::Add }, if plan.extend == 2 { ExtOp::Uxtw } else { ExtOp::Uxtx });
        materialize_const(16, first, if first <= u64::from(u32::MAX) { Size::W } else { Size::X }, |w| words.push(w));
        words.push(enc_alu_rrr_ext(op, Size::X, dest, 16, index, ext, size.trailing_zeros() as u8));
        return Some(words);
    }
    let op = if step <= u64::from(u32::MAX) {
        Alu3Op::Umaddl
    } else if i32::try_from(step as i64).is_ok() {
        Alu3Op::Smaddl
    } else {
        return None;
    };
    materialize_const(16, step & u64::from(u32::MAX), Size::W, |w| words.push(w));
    if first != 0 {
        materialize_const(17, first, if first <= u64::from(u32::MAX) { Size::W } else { Size::X }, |w| words.push(w));
    }
    words.push(enc_alu3(op, Size::X, dest, index, 16, if first == 0 { 31 } else { 17 }));
    (words.len() <= 3).then_some(words)
}

pub(super) fn fold(ec: &mut EmitCtx, frameless: bool, use_pool: bool) -> u32 {
    if !ec.fixups.iter().any(|fx| fx.kind.table_entry().is_some()) { return 0; }
    let sites = Sites::new(ec);
    let mut cuts = Vec::new();
    let mut removed = 0;
    let mut jumps = Vec::new();
    let mut dead_literals = Vec::new();
    let mut k = 0;
    while k < ec.fixups.len() {
        let Some((base, width)) = ec.fixups[k].kind.table_entry() else { k += 1; continue };
        let first = k;
        while k < ec.fixups.len() && ec.fixups[k].kind.table_entry() == Some((base, width)) { k += 1; }
        let Some(plan) = lookup(ec, &sites, base, width, &ec.fixups[first..k], frameless) else { continue };
        let adr = base - 16;
        let term = match plan.exit {
            Exit::Return => Some(RET),
            Exit::Join(t) if t != plan.end => Some(enc_b(0)),
            Exit::Join(_) => None,
        };
        let term_words = usize::from(term.is_some());
        let op = if plan.load == 0 { load_op(&plan.values) } else { LoadOp::X64 };
        let elem = 1 << op.log2();
        let lookup_words = if plan.side_exit.is_some() { 4 } else { 2 };
        let lookup_bytes = (plan.values.len() * elem).next_multiple_of(4) + (elem.max(4) - 4) + 4 * (lookup_words + term_words);
        let words = if plan.load != 0 { indexed_load(&plan) } else { bitmap(&plan).or_else(|| affine_constant(&plan)) };
        let inline = words.filter(|w| {
            let n = w.len() + term_words;
            n <= plan.instructions && 4 * n <= (plan.end - adr) as usize
                && (plan.load != 0 || 4 * n <= lookup_bytes)
                // Every original path dispatched in four instructions
                // and materialized at least one constant.
                && (plan.detached.is_empty() || n <= 5)
        });
        let mut words = if let Some(w) = inline {
            w
        } else if plan.load == 0 && use_pool && 4 * (lookup_words + term_words) <= (plan.end - adr) as usize
            && lookup_words + term_words <= plan.instructions
            && lookup_bytes <= 4 * plan.instructions + (ec.fixups[first..k].len() * width as usize).next_multiple_of(4)
        {
            let rt = if plan.side_exit.is_some() { 17 } else { plan.dest };
            let mut words = smallvec::smallvec![
                enc_adr(16, 0),
                enc_ldst_reg(ldst_base_load(op), rt, 16, plan.index, plan.extend, elem > 1),
            ];
            if let Some((label, marker)) = plan.side_exit {
                // The original dispatch clobbered x16/x17, but the side exit
                // can still read the old destination (including the index).
                let at = adr + 8;
                let (branch, kind) = if marker == 0 {
                    (enc_cbz(false, Size::X, rt, 0), FixKind::B19At)
                } else {
                    (enc_tbz(true, rt, marker.trailing_zeros() as u8, 0), FixKind::B14At)
                };
                if patch_branch(branch, i64::from(label) - i64::from(at)).is_none() { continue; }
                jumps.push(Fixup { at, label, kind, src: NONE });
                words.push(branch);
                words.push(enc_alu_rrr(AluOp::Orr, Size::X, plan.dest, 31, rt));
            }
            ec.value_pool.push(adr, plan.values, elem);
            words
        } else {
            continue;
        };
        let term_at = adr + words.len() as u32 * 4;
        words.extend(term);
        if let Exit::Join(label) = plan.exit && term.is_some() {
            jumps.push(Fixup { at: term_at, label, kind: FixKind::B26At, src: NONE });
        }
        for (i, w) in words.iter().enumerate() {
            let at = adr as usize + 4 * i;
            ec.code[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for fx in &mut ec.fixups[first..k] { fx.kind = FixKind::Gone; }
        for j in plan.branches { ec.fixups[j].kind = FixKind::Gone; }
        dead_literals.extend(plan.literals);
        removed += (plan.instructions - words.len()) as u32;
        let start = adr + 4 * words.len() as u32;
        cuts.push((start, plan.end, start, start));
        cuts.extend(plan.detached.iter().map(|&(s, e)| (s, e, s, s)));
    }
    if cuts.is_empty() { return 0; }
    ec.fixups.extend(jumps);
    if !dead_literals.is_empty() { remove_literals(ec, dead_literals); }
    cuts.sort_unstable();
    debug_assert!(cuts.windows(2).all(|p| p[0].1 <= p[1].0));
    let mut state = vec![0; ec.code.len() / 4];
    for &(start, end, _, _) in &cuts { state[start as usize / 4..end as usize / 4].fill(1); }
    for p in &mut ec.label_off {
        if let Some(&(start, end, _, _)) = cuts.get(cuts.partition_point(|c| c.1 <= *p))
            && *p >= start
        {
            *p = end;
        }
    }
    remove_code(ec, &cuts, &state);
    removed
}

fn remove_literals(ec: &mut EmitCtx, mut dead: Vec<usize>) {
    dead.sort_unstable();
    let mut i = 0;
    ec.pool_fix.retain(|_| {
        let keep = dead.binary_search(&i).is_err();
        i += 1;
        keep
    });
    let mut indices = vec![NONE; ec.pool.len()];
    for &(_, idx) in &ec.pool_fix { indices[idx as usize] = 0; }
    let mut i = 0;
    let mut next = 0;
    ec.pool.retain(|_| {
        let keep = indices[i] != NONE;
        if keep {
            indices[i] = next;
            next += 1;
        }
        i += 1;
        keep
    });
    for (_, idx) in &mut ec.pool_fix { *idx = indices[*idx as usize]; }
}
