//! Vector loads of 16 bytes assembled from adjacent scalar loads.
//!
//! ```text
//! a = load.i64 p               v = load.v128 p
//! b = load.i64 p+8        =>   (the word copy dies when the slot has no
//! store a, ss                   other reader)
//! store b, ss+8
//! v = load.v128 ss
//! ```
//! An unaligned vector load (`vld1q_u8`, `_mm_loadu_si128`: a
//! `read_unaligned`) can reach the backend as a two-word copy into the
//! vector's slot followed by the load of the slot. Left alone, each load
//! costs two stores and a 16-byte reload the store buffer cannot forward
//! (memchr's memmem prefilter does two per step).
//!
//! Two 64-bit or four 32-bit loads may pass through a temporary or through
//! lane inserts. Both targets are little-endian: the lowest address supplies
//! lane zero.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::util::*;

/// How far back the word loads are looked for.
const WINDOW: usize = 32;

pub fn run(f: &mut Function) -> bool {
    if !f.values.iter().any(|v| v.ty == Type::V128) {
        return false;
    }
    let mut changed = join_loaded_lanes(f);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut k = 2;
        while k < f.blocks[b.index()].insts.len() {
            if let Some((p, off, flags, at)) = find(f, b, k) {
                let l = f.blocks[b.index()].insts[k];
                let (ni, nv) = make_single_result_inst(f, InstData::Load { ty: Type::V128, flags, addr: p, offset: off }, Type::V128);
                let old = f.first_result(l);
                f.replace_uses(old, nv);
                let insts = &mut f.blocks[b.index()].insts;
                insts.remove(k);
                insts.insert(at, ni);
                changed = true;
            }
            k += 1;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// Combine words assembled into a vector even when the loads are in a
/// dominating block. Put the wide load at the first word and check for
/// interfering instructions between the scalar reads.
fn join_loaded_lanes(f: &mut Function) -> bool {
    let mut matches = Vec::new();
    let mut uses = None;
    for (_, i) in f.layout_insts() {
        let InstData::InsertLane { shape, .. } = *f.inst(i) else { continue };
        let count = match shape {
            VecShape::I32x4 => 4,
            VecShape::I64x2 => 2,
            _ => continue,
        };
        if let Some((lanes, bases)) = inserted_lanes(f, i, shape, count)
            && let Some((loads, addr, offset, flags)) = wide_load(f, &lanes[..count], shape.lane_type())
            && (count == 2 || bases.iter().all(|v| uses.get_or_insert_with(|| use_counts(f))[v.index()] == 1))
        {
            matches.push((i, loads, addr, offset, flags));
        }
    }
    if matches.is_empty() { return false }
    let mut positions = vec![(Block::INVALID, 0); f.insts.len()];
    for &block in &f.layout {
        for (index, &i) in f.block_insts(block).iter().enumerate() {
            positions[i.index()] = (block, index);
        }
    }
    let mut loads = Vec::new();
    let mut removed = BitSet::new(f.insts.len());
    for (assemble, parts, addr, offset, flags) in matches {
        let (block, index) = positions[parts[0].index()];
        if !block.is_valid() || parts[1..].iter().any(|i| positions[i.index()].0 != block) {
            continue;
        }
        let (first, last) = parts[1..].iter().fold((index, index), |(lo, hi), i| {
            let pos = positions[i.index()].1;
            (lo.min(pos), hi.max(pos))
        });
        if last - first > WINDOW {
            continue;
        }
        let between = &f.block_insts(block)[first + 1..last];
        if !between.iter().all(|&i| {
            let d = f.inst(i);
            parts.contains(&i) || d.is_pure() || matches!(d, InstData::Load { flags, .. }
                if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE))
        }) {
            continue;
        }
        let (load, result) = make_single_result_inst(f, InstData::Load { ty: Type::V128, flags, addr, offset }, Type::V128);
        loads.push((block, first, load));
        removed.insert(assemble.index());
        f.replace_uses(f.first_result(assemble), result);
    }
    if loads.is_empty() { return false }
    // Insert backwards so that the original positions stay valid.
    loads.sort_unstable_by_key(|&(block, index, _)| (block, std::cmp::Reverse(index)));
    for (block, index, load) in loads {
        f.blocks[block.index()].insts.insert(index, load);
    }
    for &block in &f.layout {
        f.blocks[block.index()].insts.retain(|i| !removed.contains(i.index()));
    }
    resolve_aliases(f);
    true
}

/// A splat supplies the one lane the inserts leave alone. Collect the
/// intermediate vectors so the caller can check that their construction dies.
fn inserted_lanes(f: &Function, mut i: Inst, shape: VecShape, count: usize) -> Option<([Value; 4], SmallVec<[Value; 3]>)> {
    let mut lanes = [Value::INVALID; 4];
    let mut bases = SmallVec::new();
    for _ in 1..count {
        let InstData::InsertLane { shape: sh, lane, args: [base, value] } = *f.inst(i) else { return None };
        let k = lane as usize;
        if sh != shape || k >= count || lanes[k].is_valid() {
            return None;
        }
        lanes[k] = value;
        let base = f.resolve(base);
        i = f.value_inst(base)?;
        bases.push(base);
    }
    let InstData::Splat { shape: sh, arg } = *f.inst(i) else { return None };
    if sh != shape {
        return None;
    }
    *lanes[..count].iter_mut().find(|v| !v.is_valid())? = arg;
    Some((lanes, bases))
}

fn lane_load(f: &Function, v: Value, ty: Type) -> Option<(Inst, MemFlags, Value, i32)> {
    let i = f.value_inst(f.resolve(v))?;
    match *f.inst(i) {
        InstData::Load { ty: t, flags, addr, offset } if t == ty && !flags.contains(MemFlags::VOLATILE) => {
            Some((i, flags, f.resolve(addr), offset))
        }
        _ => None,
    }
}

/// Find one contiguous 16-byte read supplying the lanes in address order.
fn wide_load(f: &Function, lanes: &[Value], ty: Type) -> Option<(SmallVec<[Inst; 4]>, Value, i32, MemFlags)> {
    let (first, mut flags, addr, offset) = lane_load(f, lanes[0], ty)?;
    let mut loads = SmallVec::new();
    loads.push(first);
    for (k, &v) in lanes.iter().enumerate().skip(1) {
        let (i, fl, a, off) = lane_load(f, v, ty)?;
        if a != addr || i64::from(off) != i64::from(offset) + k as i64 * i64::from(ty.bytes()) {
            return None;
        }
        loads.push(i);
        flags = flags.common(fl);
    }
    Some((loads, addr, offset, flags.widened()))
}

/// The vector load at position `k` of `b` reads lanes just stored:
/// returns the address they were loaded from (base, offset), the flags of
/// the vector load to make and the position to put it at.
fn find(f: &Function, b: Block, k: usize) -> Option<(Value, i32, MemFlags, usize)> {
    let insts = &f.blocks[b.index()].insts;
    let InstData::Load { ty: Type::V128, flags, addr, offset } = *f.inst(insts[k]) else { return None };
    if flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let InstData::Store { value, .. } = *f.inst(insts[k - 1]) else { return None };
    let ty = f.value_type(value);
    let count = match ty {
        Type::I32 => 4,
        Type::I64 => 2,
        _ => return None,
    };
    let at = k.checked_sub(count)?;
    let addr = f.resolve(addr);
    let bytes = i64::from(ty.bytes());
    let mut lanes = [Value::INVALID; 4];
    for &s in &insts[at..k] {
        let InstData::Store { flags: sf, value, addr: sa, offset: so } = *f.inst(s) else { return None };
        let rel = i64::from(so) - i64::from(offset);
        if sf.contains(MemFlags::VOLATILE) || f.resolve(sa) != addr || !(0..16).contains(&rel) || rel % bytes != 0 {
            return None;
        }
        let lane = &mut lanes[(rel / bytes) as usize];
        if lane.is_valid() {
            return None;
        }
        *lane = value;
    }
    let (parts, source, source_off, flags) = wide_load(f, &lanes[..count], ty)?;
    // The lanes were loaded in this block. Delay the wide load only as far
    // as the first store, with no intervening write or observable access.
    let start = at.saturating_sub(WINDOW);
    let mut seen = 0;
    for &i in insts[start..at].iter().rev() {
        let d = f.inst(i);
        if parts.contains(&i) {
            seen += 1;
            if seen == count {
                return Some((source, source_off, flags, at));
            }
        } else if !(d.is_pure() || matches!(d, InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))) {
            break;
        }
    }
    None
}

/// Two adjacent 1-, 2-, or 4-byte loads put together as `lo | hi << shift`
/// are one wider load (little-endian on all targets):
///
/// ```text
/// a = load.i32 p               w = load.i64 p
/// b = load.i32 p+4        =>
/// w = uext a | uext b << 32
/// ```
/// Both halves are loaded in the block of the `or`, with no interfering
/// instructions before the wide load at the `or`.
pub fn join_words(f: &mut Function) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut k = 2;
        while k < f.blocks[b.index()].insts.len() {
            let l = f.blocks[b.index()].insts[k];
            if matches!(*f.inst(l), InstData::Binary { op: BinaryOp::Bor, .. })
                && let Some((ty, p, off, flags)) = find_halves(f, b, k)
            {
                let (ni, nv) = make_single_result_inst(f, InstData::Load { ty, flags, addr: p, offset: off }, ty);
                let old = f.first_result(l);
                f.replace_uses(old, nv);
                f.blocks[b.index()].insts[k] = ni;
                changed = true;
            }
            k += 1;
        }
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// The `or` at position `k` of `b` joins two adjacent 1-, 2-, or 4-byte loads:
/// returns the wide type, the low address/offset, the combined flags.
fn find_halves(f: &Function, b: Block, k: usize) -> Option<(Type, Value, i32, MemFlags)> {
    let insts = &f.blocks[b.index()].insts;
    let InstData::Binary { op: BinaryOp::Bor, args: [x, y] } = *f.inst(insts[k]) else { return None };
    let wide_ty = f.value_type(x);
    let (half_ty, shift, stride) = match wide_ty {
        Type::I16 => (Type::I8, 8u128, 1i64),
        Type::I32 => (Type::I16, 16u128, 2i64),
        Type::I64 => (Type::I32, 32u128, 4i64),
        _ => return None,
    };
    let def = |v: Value| -> Option<InstData> {
        let ValueDef::Result(i, 0) = f.value_def(f.resolve(v)) else { return None };
        Some(*f.inst(i))
    };
    // A zero-extended (or, for the shifted high half, sign-extended) load:
    // its instruction, flags and address.
    let half = |v: Value, allow_sext: bool| -> Option<(Inst, MemFlags, Value, i32)> {
        let InstData::Unary { op, arg, .. } = def(v)? else { return None };
        if op != UnaryOp::Uext && !(allow_sext && op == UnaryOp::Sext) {
            return None;
        }
        let ValueDef::Result(i, 0) = f.value_def(f.resolve(arg)) else { return None };
        match *f.inst(i) {
            InstData::Load { ty, flags, addr, offset }
                if ty == half_ty && !flags.contains(MemFlags::VOLATILE) =>
            {
                Some((i, flags, f.resolve(addr), offset))
            }
            _ => None,
        }
    };
    for (lo, hi) in [(x, y), (y, x)] {
        let Some(InstData::Binary { op: BinaryOp::Ishl, args: [h, s] }) = def(hi) else { continue };
        if iconst_of(f, s).map(|(_, bits)| bits) != Some(shift) {
            continue;
        }
        let (Some((il, fl, pl, ol)), Some((ih, fh, ph, oh))) = (half(lo, false), half(h, true)) else {
            continue;
        };
        if il == ih || !adjacent_addr(f, pl, ol, ph, oh, stride) {
            continue;
        }
        let start = k.saturating_sub(WINDOW);
        let pos_l = insts[start..k].iter().position(|&i| i == il)?;
        let pos_h = insts[start..k].iter().position(|&i| i == ih)?;
        let first = start + pos_l.min(pos_h);
        if !insts[first + 1..k].iter().all(|&i| {
            if i == il || i == ih { return true; }
            let d = f.inst(i);
            d.is_pure() || matches!(d, InstData::Load { flags, .. }
                if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE))
        }) {
            return None;
        }
        return Some((wide_ty, pl, ol, fl.common(fh).widened()));
    }
    None
}

/// True if `(ph, oh)` is `stride` bytes past `(pl, ol)`. Matches a common base
/// on any target, and adjusted `i64` addresses (e.g. `base + (idx - 1)` vs
/// `base + idx`, or `base + idx` vs `base + (idx + 1)`) on 64-bit targets.
fn adjacent_addr(f: &Function, pl: Value, ol: i32, ph: Value, oh: i32, stride: i64) -> bool {
    if pl == ph {
        return i64::from(oh) == i64::from(ol) + stride;
    }
    if f.ptr_32 || f.value_type(pl) != Type::I64 || f.value_type(ph) != Type::I64 {
        return false;
    }
    let (pl0, cl) = split_const_i64(f, pl);
    let (ph0, ch) = split_const_i64(f, ph);
    let dl = i64::from(ol).wrapping_add(cl);
    let dh = i64::from(oh).wrapping_add(ch);
    if pl0 == ph0 {
        return dl.wrapping_add(stride) == dh;
    }
    let iadd_terms = |v: Value| -> Option<(Value, Value, i64)> {
        let ValueDef::Result(i, 0) = f.value_def(v) else { return None };
        let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(i) else { return None };
        let (a, ca) = split_const_i64(f, a);
        let (b, cb) = split_const_i64(f, b);
        Some((a, b, ca.wrapping_add(cb)))
    };
    // Cancel up to two shared terms. Reassociation can turn
    // base + ((index + bias) - 1) into base + (index + (bias - 1)).
    let (mut left, mut right) = (pl0, ph0);
    let mut delta = dh.wrapping_sub(dl);
    for _ in 0..2 {
        let (Some((la, lb, lc)), Some((ha, hb, hc))) = (iadd_terms(left), iadd_terms(right)) else {
            break;
        };
        delta = delta.wrapping_add(hc).wrapping_sub(lc);
        (left, right) = if la == ha {
            (lb, hb)
        } else if la == hb {
            (lb, ha)
        } else if lb == ha {
            (la, hb)
        } else if lb == hb {
            (la, ha)
        } else {
            break;
        };
        if left == right { return delta == stride; }
    }
    false
}

/// Peel `nonnull` and additive `i64` constants from `v` so `v == base + off`.
fn split_const_i64(f: &Function, mut v: Value) -> (Value, i64) {
    let mut off = 0i64;
    for _ in 0..4 {
        v = f.resolve(v);
        let ValueDef::Result(i, 0) = f.value_def(v) else { break };
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = arg,
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
                if let Some((_, c)) = iconst_of(f, b) {
                    off = off.wrapping_add(c as i64);
                    v = a;
                } else if let Some((_, c)) = iconst_of(f, a) {
                    off = off.wrapping_add(c as i64);
                    v = b;
                } else {
                    break;
                }
            }
            InstData::Binary { op: BinaryOp::Isub, args: [a, b] } => {
                if let Some((_, c)) = iconst_of(f, b) {
                    off = off.wrapping_sub(c as i64);
                    v = a;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (f.resolve(v), off)
}

#[cfg(test)]
mod tests {
    use super::*;
    use whizzler_ir::builder::{FunctionBuilder, SsaState};

    #[test]
    fn join_indexed_halves() {
        for (half, wide) in [(Type::I8, Type::I16), (Type::I16, Type::I32), (Type::I32, Type::I64)] {
            for (gap, volatile, store, expected) in [
                (0, false, false, true),
                (1, false, false, false),
                (0, true, false, false),
                (0, false, true, false),
            ] {
                let mut f = Function::new("join", Signature::new(&[Type::I64, Type::I64], &[wide]));
                let mut ssa = SsaState::default();
                let mut b = FunctionBuilder::new(&mut f, &mut ssa);
                let entry = b.create_block();
                let base = b.append_block_param(entry, Type::I64);
                let index = b.append_block_param(entry, Type::I64);
                b.switch_to_block(entry);
                let prev = b.iadd_imm(index, -(half.bytes() as i64) - gap);
                let bias = b.band_imm(base, 15);
                let lower = b.iadd(prev, bias);
                let upper = b.iadd(bias, index);
                let low = b.iadd(base, lower);
                let high = b.iadd(base, upper);
                let flags = if volatile { MemFlags::VOLATILE } else { MemFlags::trusted() };
                let a = b.load(half, flags, low, 0);
                if store {
                    b.store(MemFlags::trusted(), a, low, 0);
                }
                let h = b.load(half, MemFlags::trusted(), high, 0);
                let a = b.unary(UnaryOp::Uext, wide, a);
                let h = b.unary(UnaryOp::Uext, wide, h);
                let shift = b.iconst(wide, half.bits() as i64);
                let upper = b.ishl(h, shift);
                let word = b.bor(upper, a);
                b.ret(&[word]);
                b.finalize();
                assert_eq!(join_words(&mut f), expected);
                whizzler_ir::verify::verify_function(&f, None).unwrap();
                if expected {
                    let Some(&InstData::Load { ty, addr, flags, .. }) = f.value_inst_data(f.resolve(word)) else {
                        panic!("expected a widened load");
                    };
                    assert_eq!((ty, addr), (wide, low));
                    assert!(!flags.contains(MemFlags::ALIGNED));
                }
            }
        }
    }
}
