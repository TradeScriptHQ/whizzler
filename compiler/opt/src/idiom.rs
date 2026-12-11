//! Loop idioms (`loop_idiom`): a loop that fills memory with one byte
//! becomes a `memset`. The byte can be a runtime value defined outside the loop.
//!
//! ```text
//! H(p):  c = icmp ult p, n ; brif c, B, E(..)        G(p0): c = icmp ult p0, n ; brif c, M, E(..)
//! B:     store.i8 k, base + p                   =>   M:     memset base + p0, k, n - p0 ; jump E(..)
//!        jump H(p + 1)
//! ```
//! (`vec![true; n]`'s fill loop.) Wider stores of a constant whose bytes are
//! all equal count too (`base + (p << s)` with a `1 << s`-byte store, any
//! store offset: `resize(n, 0)` and `repeat(0).take(n)` over `u32`/`u64`);
//! the `memset` then covers `(n - p0) << s` bytes. `p` must be the only header param and
//! unused outside the loop, `n` and `base` loop-invariant, the exit edge's
//! arguments independent of the loop. A large fill runs at `memset` speed
//! (LLVM recognizes the same idiom); `ne` exit tests are accepted too.
//!
//! The bottom-tested fill that counts down (`Vec::extend(repeat(k).take(n))`
//! and `resize` after inlining) is the same idiom:
//!
//! ```text
//! H(c, i): store k, base + (i << s)            G(c0, i0): t = c0 + 1
//!          i' = i + 1                      =>             memset base + (i0 << s), k, t << s
//!          brif c, B, E(.. i' ..)                         jump E(.. i0 + t ..)
//! B:       jump H(c - 1, i')
//! ```
//! It runs `c0 + 1` times; `i'` may be used after the loop (the new length).

use whizzler_ir::*;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let mut changed = false;
    for (h, b) in crate::vectorize::two_block_loops(f) {
        changed |= try_memset(f, h, b) || try_memset_countdown(f, h, b);
    }
    if changed {
        remove_unreachable_blocks(f);
        // `try_memset_countdown` aliases the value used after the loop.
        resolve_aliases(f);
    }
    changed
}

enum FillByte {
    Invariant(Value),
    Constant(u8),
}

impl FillByte {
    fn from_store(f: &Function, value: Value, invariant: bool) -> Option<Self> {
        let value = f.resolve(value);
        let ty = f.value_type(value);
        if ty == Type::I8 && invariant {
            return Some(Self::Invariant(value));
        }
        let (_, bits) = iconst_of(f, value)?;
        let byte = bits as u8;
        (1..ty.bytes()).all(|i| (bits >> (8 * i)) as u8 == byte).then_some(Self::Constant(byte))
    }

    fn materialize(self, f: &mut Function, insts: &mut Vec<Inst>) -> Value {
        match self {
            Self::Invariant(v) => v,
            Self::Constant(byte) => {
                let (i, v) = make_const(f, Type::I8, u128::from(byte)).unwrap();
                insts.push(i);
                v
            }
        }
    }
}

fn try_memset(f: &mut Function, h: Block, b: Block) -> bool {
    let hp = f.block_params(h);
    if hp.len() != 1 || f.entry_block() == Some(b) {
        return false;
    }
    let p = hp[0];
    let pty = f.pointer_type();
    if f.value_type(p) != pty {
        return false;
    }
    let in_loop = |f: &Function, v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(pb, _) => pb == h || pb == b,
        ValueDef::Result(i, _) => f.block_insts(h).contains(&i) || f.block_insts(b).contains(&i),
        ValueDef::Alias(_) => true,
    };
    // Header: [consts] icmp; brif.
    let hi = f.block_insts(h);
    let (&ht, hbody) = hi.split_last().unwrap();
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return false };
    let (stay_true, exit) = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => (true, else_dest),
        (false, true) => (false, then_dest),
        _ => return false,
    };
    if !hbody.iter().all(|&i| matches!(f.inst(i), InstData::Icmp { .. } | InstData::Iconst { .. })) {
        return false;
    }
    let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else { return false };
    let (x, y) = (f.resolve(x), f.resolve(y));
    // Stay while p < n.
    let n = match (cc, stay_true) {
        (IntCC::Ult, true) | (IntCC::Uge, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if x == p => y,
        (IntCC::Ugt, true) | (IntCC::Ule, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if y == p => x,
        _ => return false,
    };
    let ne_form = matches!(cc, IntCC::Ne | IntCC::Eq);
    if in_loop(f, n) || f.list(exit.args).iter().any(|&a| in_loop(f, a)) {
        return false;
    }
    // Body (constants aside, in any order): [idx = p << s;] addr = base + (p | idx);
    // store k, addr + off; p' = p + 1; jump H(p').
    let bi: Vec<Inst> = f.block_insts(b).iter().copied().filter(|&i| !matches!(f.inst(i), InstData::Iconst { .. })).collect();
    let Some((&bt, brest)) = bi.split_last() else { return false };
    let InstData::Jump { dest } = *f.inst(bt) else { return false };
    if dest.block != h || f.list(dest.args).len() != 1 {
        return false;
    }
    let next = f.resolve(f.list(dest.args)[0]);
    let mut store = None;
    let mut defs: Vec<Inst> = Vec::new();
    for &i in brest {
        match f.inst(i) {
            InstData::Store { .. } if store.is_none() => store = Some(i),
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Ishl, .. } => defs.push(i),
            _ => return false,
        }
    }
    let Some(store) = store else { return false };
    let InstData::Store { flags, value, addr: sa, offset } = *f.inst(store) else { return false };
    let addr = f.resolve(sa);
    let def_in = |f: &Function, v: Value| defs.iter().copied().find(|&i| f.first_result(i) == v);
    // p' = p + 1.
    let Some(ni) = def_in(f, next) else { return false };
    let InstData::Binary { op: BinaryOp::Iadd, args: [i0, i1] } = *f.inst(ni) else { return false };
    let (i0, i1) = (f.resolve(i0), f.resolve(i1));
    let one = if i0 == p { i1 } else if i1 == p { i0 } else { return false };
    if iconst_of(f, one).map(|x| x.1) != Some(1) {
        return false;
    }
    // addr = base + p or base + (p << s).
    let Some(adi) = def_in(f, addr) else { return false };
    if adi == ni {
        return false;
    }
    let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(adi) else { return false };
    let (a0, a1) = (f.resolve(a0), f.resolve(a1));
    let scaled = |f: &Function, v: Value| -> Option<(u32, Option<Inst>)> {
        if v == p {
            return Some((0, None));
        }
        let si = def_in(f, v)?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } = *f.inst(si) else { return None };
        let c = iconst_of(f, f.resolve(c))?.1;
        (f.resolve(x) == p && (1..=3).contains(&c)).then_some((c as u32, Some(si)))
    };
    let (base, (shift, shi)) = if let Some(s) = scaled(f, a1) {
        (a0, s)
    } else if let Some(s) = scaled(f, a0) {
        (a1, s)
    } else {
        return false;
    };
    if defs.len() != 2 + shi.is_some() as usize || in_loop(f, base) {
        return false;
    }
    // Every store writes the same byte, and the stores are adjacent. With
    // 32-bit addresses they must not trap either: `(n - p0) << s` bytes
    // (modulo 2^32) are the ones the loop writes unless it covers the whole
    // address space, address 0 included, which is in no object.
    let vty = f.value_type(value);
    if flags.contains(MemFlags::VOLATILE)
        || (f.ptr_32 && !flags.contains(MemFlags::NOTRAP))
        || !matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        || vty.bytes() != 1 << shift
    {
        return false;
    }
    let Some(byte) = FillByte::from_store(f, value, !in_loop(f, value)) else { return false };
    // Nothing the loop defines is used outside it. Check the entry values
    // too, so a fill of 0..n can use n directly.
    let mut from_zero = f.entry_block() != Some(h);
    for &blk in &f.layout {
        if blk == h || blk == b {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| bad |= in_loop(f, f.resolve(v)));
            if bad {
                return false;
            }
        }
        if from_zero && let Some(t) = f.terminator(blk) {
            f.for_each_dest(t, |bc| {
                if bc.block == h {
                    from_zero &= matches!(f.list(bc.args), &[v] if iconst_of(f, v).is_some_and(|(_, k)| k == 0));
                }
            });
        }
    }
    // Reuse the header and its initial index. The old body becomes unreachable.
    let p0 = p;
    let exit_args: Vec<Value> = f.list(exit.args).to_vec();
    crate::util::unmark_blocks(f, &[h, b]);
    f.blocks[h.index()].insts.clear();
    let m = if from_zero {
        // A zero-length memop touches no memory, even for a dangling base.
        h
    } else {
        let m = f.create_block();
        let (ci, cv) = make_single_result_inst(f, InstData::Icmp { cc: if ne_form { IntCC::Ne } else { IntCC::Ult }, args: [p0, n] }, Type::I8);
        f.append_inst(h, ci);
        let mc = f.block_call(m, &[]);
        let ec = f.block_call(exit.block, &exit_args);
        let br = f.make_inst(InstData::Brif { cond: cv, then_dest: mc, else_dest: ec }, &[]);
        f.append_inst(h, br);
        let at = f.layout.iter().position(|&x| x == h).unwrap();
        f.layout.insert(at + 1, m);
        m
    };
    // M: memset base + (p0 << s) + off, byte, (n - p0) << s.
    let mut mi: Vec<Inst> = Vec::new();
    let k = byte.materialize(f, &mut mi);
    let mut ins = |f: &mut Function, d: InstData, ty: Type| {
        let (i, v) = make_single_result_inst(f, d, ty);
        mi.push(i);
        v
    };
    let mut lv = if from_zero { n } else { ins(f, InstData::Binary { op: BinaryOp::Isub, args: [n, p0] }, pty) };
    let mut idx = p0;
    if shift != 0 {
        let sc = ins(f, const_data(pty, u128::from(shift)).unwrap(), pty);
        lv = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [lv, sc] }, pty);
        if !from_zero {
            idx = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [p0, sc] }, pty);
        }
    }
    let mut av = if from_zero { base } else { ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, idx] }, pty) };
    if offset != 0 {
        let oc = ins(f, const_data(pty, offset as i64 as u64 as u128).unwrap(), pty);
        av = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [av, oc] }, pty);
    }
    let ms = f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [av, k, lv] }, &[]);
    let ec2 = f.block_call(exit.block, &exit_args);
    let j = f.make_inst(InstData::Jump { dest: ec2 }, &[]);
    mi.push(ms);
    mi.push(j);
    for i in mi {
        f.append_inst(m, i);
    }
    true
}

/// The countdown form (see the module docs): `H(c, i)` stores and tests
/// `c`, `B` decrements it.
fn try_memset_countdown(f: &mut Function, h: Block, b: Block) -> bool {
    let hp = f.block_params(h).to_vec();
    let pty = f.pointer_type();
    if hp.len() != 2 || hp.iter().any(|&p| f.value_type(p) != pty) || matches!(f.entry_block(), Some(e) if e == h || e == b) {
        return false;
    }
    let in_loop = |f: &Function, v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(pb, _) => pb == h || pb == b,
        ValueDef::Result(i, _) => f.block_insts(h).contains(&i) || f.block_insts(b).contains(&i),
        ValueDef::Alias(_) => true,
    };
    let no_consts = |f: &Function, blk: Block| -> Vec<Inst> {
        f.block_insts(blk).iter().copied().filter(|&i| !matches!(f.inst(i), InstData::Iconst { .. })).collect()
    };
    // B: c' = c - 1; jump H(c', i') (either parameter order).
    let [dec, bt] = no_consts(f, b)[..] else { return false };
    let InstData::Jump { dest } = *f.inst(bt) else { return false };
    let InstData::Binary { op, args: [d0, d1] } = *f.inst(dec) else { return false };
    let back: Vec<Value> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
    if dest.block != h || back.len() != 2 {
        return false;
    }
    let cn = f.first_result(dec);
    let ci = if back[0] == cn {
        0
    } else if back[1] == cn {
        1
    } else {
        return false;
    };
    let (c, p, next) = (hp[ci], hp[1 - ci], back[1 - ci]);
    let (d0, d1) = (f.resolve(d0), f.resolve(d1));
    let is_const = |f: &Function, v: Value, k: u64| iconst_of(f, v).map(|x| x.1) == Some(u128::from(k & pty.mask()));
    let steps_down = match op {
        BinaryOp::Iadd => (d0 == c && is_const(f, d1, u64::MAX)) || (d1 == c && is_const(f, d0, u64::MAX)),
        BinaryOp::Isub => d0 == c && is_const(f, d1, 1),
        _ => false,
    };
    if !steps_down {
        return false;
    }
    // H: [idx = i << s;] addr = base + (i | idx); store k, addr + off;
    // i' = i + 1; brif c, B, E (or on `c != 0`).
    let hi = no_consts(f, h);
    let Some((&ht, hbody)) = hi.split_last() else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return false };
    let cond = f.resolve(cond);
    let (stay_true, exit) = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => (true, else_dest),
        (false, true) => (false, then_dest),
        _ => return false,
    };
    let mut test = None;
    if cond != c {
        let Some(ti) = f.value_inst(cond) else { return false };
        let InstData::Icmp { cc, args: [x, y] } = *f.inst(ti) else { return false };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let zero = if x == c { y } else if y == c { x } else { return false };
        if !is_const(f, zero, 0) || cc != if stay_true { IntCC::Ne } else { IntCC::Eq } {
            return false;
        }
        test = Some(ti);
    } else if !stay_true {
        return false;
    }
    let mut store = None;
    let mut defs: Vec<Inst> = Vec::new();
    for &i in hbody {
        match f.inst(i) {
            InstData::Store { .. } if store.is_none() => store = Some(i),
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Ishl, .. } => defs.push(i),
            InstData::Icmp { .. } if Some(i) == test => {}
            _ => return false,
        }
    }
    let Some(store) = store else { return false };
    let InstData::Store { flags, value, addr: sa, offset } = *f.inst(store) else { return false };
    let addr = f.resolve(sa);
    let def_in = |f: &Function, v: Value| defs.iter().copied().find(|&i| f.first_result(i) == v);
    let Some(ni) = def_in(f, next) else { return false };
    let InstData::Binary { op: BinaryOp::Iadd, args: [i0, i1] } = *f.inst(ni) else { return false };
    let (i0, i1) = (f.resolve(i0), f.resolve(i1));
    let one = if i0 == p { i1 } else if i1 == p { i0 } else { return false };
    if !is_const(f, one, 1) {
        return false;
    }
    let Some(adi) = def_in(f, addr) else { return false };
    if adi == ni {
        return false;
    }
    let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(adi) else { return false };
    let (a0, a1) = (f.resolve(a0), f.resolve(a1));
    let scaled = |f: &Function, v: Value| -> Option<(u32, Option<Inst>)> {
        if v == p {
            return Some((0, None));
        }
        let si = def_in(f, v)?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } = *f.inst(si) else { return None };
        let c = iconst_of(f, f.resolve(c))?.1;
        (f.resolve(x) == p && (1..=3).contains(&c)).then_some((c as u32, Some(si)))
    };
    let (base, (shift, shi)) = if let Some(s) = scaled(f, a1) {
        (a0, s)
    } else if let Some(s) = scaled(f, a0) {
        (a1, s)
    } else {
        return false;
    };
    if defs.len() != 2 + shi.is_some() as usize || in_loop(f, base) {
        return false;
    }
    // One byte repeated, adjacent stores that cannot trap (so the count
    // `c0 + 1` does not wrap).
    let vty = f.value_type(value);
    if flags.contains(MemFlags::VOLATILE)
        || !flags.contains(MemFlags::NOTRAP)
        || !matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        || vty.bytes() != 1 << shift
    {
        return false;
    }
    let Some(byte) = FillByte::from_store(f, value, !in_loop(f, value)) else { return false };
    // Only `i'` is used outside the loop.
    let exit_args: Vec<Value> = f.list(exit.args).iter().map(|&v| f.resolve(v)).collect();
    if exit_args.iter().any(|&a| a != next && in_loop(f, a)) {
        return false;
    }
    for &blk in &f.layout {
        if blk == h || blk == b {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| bad |= f.resolve(v) != next && in_loop(f, v));
            if bad {
                return false;
            }
        }
    }
    // G(c0, i0), taking the entry edges.
    let g = f.create_block();
    let mut c0 = f.append_block_param(g, pty);
    let mut p0 = f.append_block_param(g, pty);
    if ci == 1 {
        std::mem::swap(&mut c0, &mut p0);
    }
    let mut gi: Vec<Inst> = Vec::new();
    let k = byte.materialize(f, &mut gi);
    let mut ins = |f: &mut Function, d: InstData, ty: Type| {
        let (i, v) = make_single_result_inst(f, d, ty);
        gi.push(i);
        v
    };
    let one = ins(f, const_data(pty, 1).unwrap(), pty);
    let trips = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [c0, one] }, pty);
    let end = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [p0, trips] }, pty);
    let (mut lv, mut idx) = (trips, p0);
    if shift != 0 {
        let sc = ins(f, const_data(pty, u128::from(shift)).unwrap(), pty);
        lv = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [trips, sc] }, pty);
        idx = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [p0, sc] }, pty);
    }
    let mut av = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, idx] }, pty);
    if offset != 0 {
        let oc = ins(f, const_data(pty, offset as i64 as u64 as u128).unwrap(), pty);
        av = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [av, oc] }, pty);
    }
    gi.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [av, k, lv] }, &[]));
    let out: Vec<Value> = exit_args.iter().map(|&a| if a == next { end } else { a }).collect();
    let ec = f.block_call(exit.block, &out);
    gi.push(f.make_inst(InstData::Jump { dest: ec }, &[]));
    for i in gi {
        f.append_inst(g, i);
    }
    let at = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(at, g);
    for blk in f.layout.clone() {
        if blk == b || blk == g {
            continue;
        }
        let Some(t) = f.terminator(blk) else { continue };
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                edge_mut(f, t, e).block = g;
            }
        }
    }
    // H is unreachable now; what follows the loop reads `i'` from G.
    f.replace_uses(next, end);
    true
}



/// The destination only is `trap 1`: the front end says it is never
/// reached (`ModuleDecls::unreachable_traps`).
fn never_reached(f: &Function, bc: &BlockCall) -> bool {
    let insts = f.block_insts(bc.block);
    f.list(bc.args).is_empty() && insts.len() == 1 && matches!(*f.inst(insts[0]), InstData::Trap { code } if code.0 == 1)
}

/// The default of switch `t` is a block that only is `trap 1`, which the
/// front end says is never reached (an exhaustive `match`): the destination
/// with the most cases becomes the default, and is not tested for.
fn unreachable_default(f: &mut Function, t: Inst, table: SwitchRef) -> bool {
    let data = &f.switches[table.index()];
    if !never_reached(f, &data.default) || data.cases.is_empty() {
        return false;
    }
    let same = |f: &Function, a: &BlockCall, b: &BlockCall| a.block == b.block && f.list(a.args) == f.list(b.args);
    // Preserve the unreachable default of a dense, multi-way dispatch.
    // The backend can omit its bounds check. Replacing it with a real
    // destination would lose that proof and require a test on every entry.
    let mut ordered = data.cases.clone();
    ordered.sort_by_key(|c| c.0);
    let range = ordered.last().unwrap().0.wrapping_sub(ordered[0].0).wrapping_add(1);
    let clusters = 1 + ordered.windows(2).filter(|w| !same(f, &w[0].1, &w[1].1)).count();
    if clusters >= 4 && range != 0 && range <= 3 * ordered.len() as u64 && range <= 1 << 16 {
        return false;
    }
    // The destination of the most cases (the last one among equals).
    let mut best = (0usize, data.cases[0].1);
    for &(_, bc) in data.cases.iter() {
        let n = data.cases.iter().filter(|c| same(f, &c.1, &bc)).count();
        if n >= best.0 {
            best = (n, bc);
        }
    }
    let dest = best.1;
    let cases: Vec<(u64, BlockCall)> = data.cases.iter().copied().filter(|c| !same(f, &c.1, &dest)).collect();
    if cases.is_empty() {
        f.insts[t.index()] = InstData::Jump { dest };
        return true;
    }
    let data = &mut f.switches[table.index()];
    data.cases = cases;
    data.default = dest;
    true
}

/// Replaces the terminator `t` of `b` by
/// ```text
/// b: d = x - base ; brif (d ule top), t, miss
/// t: word = d < 64 ? low : high ; brif ((word >> (d % 64)) & 1), hit, miss
/// ```
/// A set fitting in one word needs no selection.
#[allow(clippy::too_many_arguments)]
fn bit_test(f: &mut Function, b: Block, t: Inst, x: Value, base: u64, top: u64, set: u128, hit: BlockCall, miss: BlockCall, word32: bool) {
    let ty = f.value_type(x);
    let mut new: Vec<Inst> = Vec::new();
    let d = if base == 0 {
        x
    } else {
        let (ci, cv) = make_const(f, ty, base as u128).unwrap();
        let (si, sv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Isub, args: [x, cv] }, ty);
        new.extend([ci, si]);
        sv
    };
    let (ki, kv) = make_const(f, ty, top as u128).unwrap();
    let (qi, qv) = make_single_result_inst(f, InstData::Icmp { cc: IntCC::Ule, args: [d, kv] }, Type::I8);
    new.extend([ki, qi]);
    let tb = f.create_block();
    f.blocks[tb.index()].cold = f.blocks[b.index()].cold;
    let hitv: Vec<Value> = f.list(hit.args).to_vec();
    let missv: Vec<Value> = f.list(miss.args).to_vec();
    let tc = f.block_call(tb, &[]);
    let mc = f.block_call(miss.block, &missv);
    let br = f.make_inst(InstData::Brif { cond: qv, then_dest: tc, else_dest: mc }, &[]);
    let p = f.block_insts(b).iter().position(|&i| i == t).unwrap();
    f.blocks[b.index()].insts.splice(p..p + 1, new.into_iter().chain(std::iter::once(br)));
    // A set of 32 bits fits an `i32` word; wasm32 then needs no `i64`.
    let wty = if word32 && top < 32 && ty != Type::I64 { Type::I32 } else { Type::I64 };
    let d64 = if ty == wty {
        d
    } else {
        let (i, v) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Uext, ty: wty, arg: d }, wty);
        f.append_inst(tb, i);
        v
    };
    let (si, low) = make_const(f, wty, (set as u64 & wty.mask()) as u128).unwrap();
    f.append_inst(tb, si);
    let word = if top < 64 {
        low
    } else {
        let (si, high) = make_const(f, Type::I64, set >> 64).unwrap();
        let (ki, limit) = make_const(f, ty, 64).unwrap();
        let (ci, first) = make_single_result_inst(f, InstData::Icmp { cc: IntCC::Ult, args: [d, limit] }, Type::I8);
        let (wi, word) = make_single_result_inst(f, InstData::Select { cond: first, args: [low, high] }, Type::I64);
        for i in [si, ki, ci, wi] {
            f.append_inst(tb, i);
        }
        word
    };
    // Integer shifts in whizzler reduce the count modulo the word width.
    let (hi, hv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Ushr, args: [word, d64] }, wty);
    let (oi, ov) = make_const(f, wty, 1).unwrap();
    let (bi, bv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Band, args: [hv, ov] }, wty);
    for i in [hi, oi, bi] {
        f.append_inst(tb, i);
    }
    let hc = f.block_call(hit.block, &hitv);
    let mc2 = f.block_call(miss.block, &missv);
    let br2 = f.make_inst(InstData::Brif { cond: bv, then_dest: hc, else_dest: mc2 }, &[]);
    f.append_inst(tb, br2);
    let at = f.layout.iter().position(|&blk| blk == b).unwrap();
    f.layout.insert(at + 1, tb);
}

/// The values `v` can have, when they are few: a constant, a three-way
/// comparison (`instcombine::match_three_way_cmp`), or a block parameter that only
/// receives such values (`depth` levels of parameters). False if unknown.
fn few_values(f: &Function, v: Value, cfg: &mut Option<whizzler_ir::analysis::Cfg>, depth: u32, out: &mut Vec<u128>) -> bool {
    let v = f.resolve(v);
    let add = |out: &mut Vec<u128>, x: u128| {
        if !out.contains(&x) {
            out.push(x);
        }
    };
    if let Some((_, c)) = iconst_of(f, v) {
        add(out, c);
        return true;
    }
    if let Some((_, _, _, vals)) = crate::instcombine::match_three_way_cmp(f, v, 0) {
        vals.iter().for_each(|&x| add(out, x));
        return true;
    }
    let ValueDef::Param(b, k) = f.value_def(v) else { return false };
    if depth == 0 || Some(b) == f.entry_block() {
        return false;
    }
    let preds: Vec<Block> = cfg.get_or_insert_with(|| whizzler_ir::analysis::Cfg::compute(f)).preds(b).to_vec();
    if preds.is_empty() {
        return false;
    }
    for p in preds {
        let Some(t) = f.terminator(p) else { return false };
        let mut args: Vec<Value> = Vec::new();
        f.for_each_dest(t, |bc| {
            if bc.block == b {
                args.push(f.list(bc.args)[k as usize]);
            }
        });
        if args.is_empty() || !args.into_iter().all(|a| few_values(f, a, cfg, depth - 1, out)) {
            return false;
        }
    }
    out.len() <= 8
}

/// Tests of an `Ordering` against a constant that the passes after the
/// last `instcombine` left (a test duplicated into the blocks that compute
/// the comparison, `a.partial_cmp(&b) == Some(Less)` after inlining):
/// - of a three-way comparison itself: the compare of its operands
///   (`a.cmp(&b) == Less` is `a < b`);
/// - of a block parameter that only receives three-way comparisons and
///   constants: its outcome, when it is the same for all of them (never
///   `None`'s tag);
/// - selects whose condition became constant.
fn fold_ordering_tests(f: &mut Function) -> bool {
    let mut changed = false;
    let mut cfg = None;
    let mut vals: Vec<u128> = Vec::new();
    let mut selects: Vec<(Block, Inst)> = Vec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let (cc, t, c) = match *f.inst(i) {
                InstData::Icmp { cc, args: [x, y] } => {
                    if let Some((_, c)) = iconst_of(f, f.resolve(y)) {
                        (cc, x, c)
                    } else if let Some((_, c)) = iconst_of(f, f.resolve(x)) {
                        (cc.swap(), y, c)
                    } else {
                        continue;
                    }
                }
                InstData::Select { .. } => {
                    selects.push((b, i));
                    continue;
                }
                _ => continue,
            };
            let ty = f.value_type(t);
            let known = match crate::instcombine::ord_test(f, t, |v| crate::fold::icmp(cc, ty, v, c)) {
                Some(Err(cmp)) => {
                    f.insts[i.index()] = cmp;
                    changed = true;
                    continue;
                }
                Some(Ok(r)) => Some(r),
                None if matches!(f.value_def(f.resolve(t)), ValueDef::Param(..)) => {
                    vals.clear();
                    let test = |v: u128| crate::fold::icmp(cc, ty, v, c);
                    (few_values(f, t, &mut cfg, 2, &mut vals) && !vals.is_empty() && vals.iter().all(|&v| test(v) == test(vals[0]))).then(|| test(vals[0]))
                }
                None => None,
            };
            if let Some(r) = known {
                f.insts[i.index()] = InstData::Iconst { ty: Type::I8, imm: r as i64 };
                changed = true;
            }
        }
    }
    if !changed {
        return false;
    }
    let mut replaced = false;
    for (b, i) in selects {
        let InstData::Select { cond, args: [x, y] } = *f.inst(i) else { continue };
        if let Some((_, c)) = iconst_of(f, f.resolve(cond)) {
            let r = f.first_result(i);
            f.replace_uses(r, if c != 0 { x } else { y });
            f.blocks[b.index()].insts.retain(|&j| j != i);
            replaced = true;
        }
    }
    if replaced {
        resolve_aliases(f);
    }
    true
}

/// A `switch` whose cases form at most 3 clusters (runs of consecutive
/// values with the same destination) becomes a chain of `brif`s: `x == k`
/// or `(x - lo) ule (hi - lo)` per cluster, then the default. A jump table
/// for an enum tag with two or three outcomes (syn's `Entry` and token
/// matches) costs a bounds check, an address computation and an indirect
/// branch.
pub fn switch_to_branches(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    let mut dropped = false;
    changed |= fold_ordering_tests(f);
    for b in f.layout.clone() {
        let Some(t) = f.terminator(b) else { continue };
        if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
            && let Some((_, c)) = iconst_of(f, f.resolve(cond))
        {
            f.insts[t.index()] = InstData::Jump { dest: if c != 0 { then_dest } else { else_dest } };
            dropped = true;
            continue;
        }
        if cx.decls.unreachable_traps
            && let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t)
        {
            // One side is never reached: the condition is known.
            let (no_then, no_else) = (never_reached(f, &then_dest), never_reached(f, &else_dest));
            if no_then != no_else {
                f.insts[t.index()] = InstData::Jump { dest: if no_then { else_dest } else { then_dest } };
                dropped = true;
            }
            continue;
        }
        let InstData::Switch { mut arg, table } = *f.inst(t) else { continue };
        if cx.decls.unreachable_traps && unreachable_default(f, t, table) {
            dropped = true;
            if !matches!(*f.inst(t), InstData::Switch { .. }) {
                continue;
            }
            // Revisit niche decoding after the exhaustive match has
            // acquired a real default. Instcombine saw the trap instead.
            if let Some(term) = crate::instcombine::guarded_switch(f, arg, table) {
                f.insts[t.index()] = term;
                let InstData::Switch { arg: new_arg, .. } = term else { continue };
                arg = new_arg;
            }
        }
        let data = f.switches[table.index()].clone();
        // (A switch of fewer cases is a compare tree in the backend, as
        // good as branches, unless it tests a three-way comparison: its
        // branches then compare the operands.)
        if data.cases.len() < 4 && crate::instcombine::match_three_way_cmp(f, arg, 0).is_none() {
            continue;
        }
        let ty = f.value_type(arg);
        if !ty.is_int() || ty.bits() > 64 {
            continue;
        }
        let mut cases = data.cases.clone();
        cases.sort_by_key(|c| c.0);
        let same = |f: &Function, a: &BlockCall, b: &BlockCall| a.block == b.block && f.list(a.args) == f.list(b.args);
        let mut clusters: Vec<(u64, u64, BlockCall)> = Vec::new();
        for &(v, bc) in &cases {
            match clusters.last_mut() {
                Some((_, hi, d)) if *hi + 1 == v && same(f, d, &bc) => *hi = v,
                _ => clusters.push((v, v, bc)),
            }
        }
        if clusters.len() >= 2 && clusters.iter().all(|c| same(f, &c.2, &clusters[0].2)) {
            // One destination for scattered small values (JSON whitespace:
            // 9, 10, 13, 32): a range check and a bit test. Values above
            // the largest member leave after one compare.
            let (min, max) = (cases[0].0, cases[cases.len() - 1].0);
            // Scattered ASCII punctuation (e.g. regex metacharacters) spans
            // both halves of ASCII. A second word replaces a comparison tree
            // when there are many distinct runs.
            let two_words = max - min >= 64 && max - min < 128 && clusters.len() >= 6;
            let base = if max < 64 || (two_words && max < 128) { 0 } else { min };
            if max <= ty.mask() && (max - base < 64 || two_words) {
                let set = cases.iter().fold(0u128, |s, c| s | 1 << (c.0 - base));
                bit_test(f, b, t, arg, base, max - base, set, clusters[0].2, data.default, cx.decls.ptr_32);
                changed = true;
                continue;
            }
        }
        if clusters.len() > 3 {
            continue;
        }
        // wasm32 (the only target with 32-bit pointers) lowers a dense
        // switch to one `br_table`: smaller and faster than the chain.
        let (min, max) = (cases[0].0, cases[cases.len() - 1].0);
        if cx.decls.ptr_32 && clusters.len() >= 2 && max - min < 8 * cases.len() as u64 + 8 {
            continue;
        }
        // Build the chain: block b tests cluster 0, new blocks the others.
        let mut cur = b;
        let ins_pos = |f: &Function, blk: Block| f.block_insts(blk).len() - usize::from(blk == b);
        for (k, &(lo, hi, dest)) in clusters.iter().enumerate() {
            let mut new: Vec<Inst> = Vec::new();
            // A test of a three-way comparison (`match a.cmp(&b)`) is a
            // compare of its operands; no `instcombine` runs after this.
            let ord = crate::instcombine::ord_test(f, arg, |v| (lo as u128..=hi as u128).contains(&v));
            let cond = if let Some(Err(cmp)) = ord {
                let (qi, qv) = make_single_result_inst(f, cmp, Type::I8);
                new.push(qi);
                qv
            } else if lo == hi {
                let (ci, cv) = make_const(f, ty, lo as u128).unwrap();
                new.push(ci);
                let (qi, qv) = make_single_result_inst(f, InstData::Icmp { cc: IntCC::Eq, args: [arg, cv] }, Type::I8);
                new.push(qi);
                qv
            } else {
                let sv = if lo == 0 {
                    arg
                } else {
                    let (ci, cv) = make_const(f, ty, lo as u128).unwrap();
                    new.push(ci);
                    let (si, sv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Isub, args: [arg, cv] }, ty);
                    new.push(si);
                    sv
                };
                let (ki, kv) = make_const(f, ty, (hi - lo) as u128).unwrap();
                new.push(ki);
                let (qi, qv) = make_single_result_inst(f, InstData::Icmp { cc: IntCC::Ule, args: [sv, kv] }, Type::I8);
                new.push(qi);
                qv
            };
            let hit_args: Vec<Value> = f.list(dest.args).to_vec();
            let hit = f.block_call(dest.block, &hit_args);
            let (miss, next) = if k + 1 < clusters.len() {
                let nb = f.create_block();
                f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
                (f.block_call(nb, &[]), Some(nb))
            } else {
                let dargs: Vec<Value> = f.list(data.default.args).to_vec();
                (f.block_call(data.default.block, &dargs), None)
            };
            let br = f.make_inst(InstData::Brif { cond, then_dest: hit, else_dest: miss }, &[]);
            if cur == b {
                let p = ins_pos(f, b);
                let insts = &mut f.blocks[b.index()].insts;
                insts.splice(p..p + 1, new.into_iter().chain(std::iter::once(br)));
            } else {
                for i in new {
                    f.append_inst(cur, i);
                }
                f.append_inst(cur, br);
            }
            if let Some(nb) = next {
                let at = f.layout.iter().position(|&x| x == cur).unwrap();
                f.layout.insert(at + 1, nb);
                cur = nb;
            }
        }
        changed = true;
    }
    if dropped {
        // The traps nothing branches to any more.
        crate::util::remove_unreachable_blocks(f);
    }
    changed || dropped
}
