//! If-conversion: turns small diamonds and triangles into `select`s.
//!
//! ```text
//! h: brif c, t, e        h: ...t insts...; ...e insts...
//! t: x = ...; jump j(x)   =>   v = select c, x, y; jump j(v)
//! e: y = ...; jump j(y)
//! ```
//! Applies when the side blocks have a single predecessor, are not cold,
//! contain at most a few pure instructions, and the join receives at most a
//! few differing values. Triangles (`brif c, t, j` with `t: ...; jump j`)
//! are handled the same way. A private return arm can also be paired with
//! a shared bare return whose operands are available on the branch edge.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Converting an inner diamond can make the one around it convertible
    // (`if x == y { if z ^ x { c } else { b } } else { a }`).
    let mut a = false;
    if f.layout.len() >= 2 {
        for _ in 0..3 {
            if !ifconv(f) {
                break;
            }
            a = true;
        }
        if a {
            // Merge the blocks left behind so both loads of a swap meet.
            crate::run_pass("cfg_simplify", f, cx);
        }
    }
    let b = swap_loads(f);
    if b {
        resolve_aliases(f);
    }
    a | b
}

type Address = (Value, i64);

/// `addr` as `c ? p : q` with `p`, `q` as (base, constant offset): a select
/// of pointers, or a base plus a select of constants (what instcombine makes
/// of `c ? base + k1 : base + k2`).
fn select_addr(f: &Function, addr: Value) -> Option<(Value, Address, Address)> {
    match *f.value_inst_data(addr)? {
        InstData::Select { cond, args: [p, q] } => Some((f.resolve(cond), (f.resolve(p), 0), (f.resolve(q), 0))),
        InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            for (base, sel) in [(x, y), (y, x)] {
                if let Some(&InstData::Select { cond, args: [a, b] }) = f.value_inst_data(sel)
                    && let (Some((_, ka)), Some((_, kb))) = (iconst_of(f, a), iconst_of(f, b))
                {
                    return Some((f.resolve(cond), (base, ka as u64 as i64), (base, kb as u64 as i64)));
                }
            }
            None
        }
        _ => None,
    }
}

/// A conditional swap through pointers, `x = *(c ? q : p); y = *(c ? p : q)`
/// (sorting networks: `swap_if_less`), loads both `p` and `q` either way:
/// load them first and select the values, so the loads do not wait for the
/// compare.
fn swap_loads(f: &mut Function) -> bool {
    let mut has_select = false;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if matches!(f.inst(i), InstData::Select { .. }) {
                has_select = true;
                break;
            }
        }
        if has_select {
            break;
        }
    }
    if !has_select {
        return false;
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if f.blocks[b.index()].insts.len() < 4 {
            continue;
        }
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i1 = f.blocks[b.index()].insts[k];
            let InstData::Load { ty, flags, addr, offset } = *f.inst(i1) else {
                k += 1;
                continue;
            };
            let Some((cond, p, q)) = select_addr(f, addr) else {
                k += 1;
                continue;
            };
            // This rewrite selects loaded scalar values. V128 requires a
            // vector mask and VSelect, not the scalar Select formed below.
            if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
                k += 1;
                continue;
            }
            let (Ok(op), Ok(oq)) = (i32::try_from(offset as i64 + p.1), i32::try_from(offset as i64 + q.1)) else {
                k += 1;
                continue;
            };
            // The partner load, with nothing writing memory or synchronizing
            // (an acquire load or fence) in between: the rewrite reads both
            // pointers at the first load.
            let mut partner = None;
            for (j, &i2) in f.blocks[b.index()].insts.iter().enumerate().skip(k + 1) {
                let d = *f.inst(i2);
                if let InstData::Load { ty: t2, flags: fl2, addr: a2, offset: o2 } = d
                    && t2 == ty
                    && o2 == offset
                    && !fl2.contains(MemFlags::VOLATILE)
                    && let Some((c2, p2, q2)) = select_addr(f, a2)
                    && c2 == cond
                    && p2 == q
                    && q2 == p
                {
                    partner = Some((j, i2, fl2));
                    break;
                }
                if d.stops_load_motion() {
                    break;
                }
            }
            let Some((_, i2, fl2)) = partner else {
                k += 1;
                continue;
            };
            // Each pointer is read by one of the two loads whatever `c` is:
            // keep only the guarantees both loads had.
            let flags = flags.common(fl2);
            let (li_p, vp) = make_single_result_inst(f, InstData::Load { ty, flags, addr: p.0, offset: op }, ty);
            let (li_q, vq) = make_single_result_inst(f, InstData::Load { ty, flags, addr: q.0, offset: oq }, ty);
            let (s1, v1) = make_single_result_inst(f, InstData::Select { cond, args: [vq, vp] }, ty);
            let (s2, v2) = make_single_result_inst(f, InstData::Select { cond, args: [vp, vq] }, ty);
            // x = *(c ? p : q) = c ? *p : *q ; y = *(c ? q : p)
            f.insts[s1.index()] = InstData::Select { cond, args: [vp, vq] };
            f.insts[s2.index()] = InstData::Select { cond, args: [vq, vp] };
            let r1 = f.first_result(i1);
            let r2 = f.first_result(i2);
            let insts = &mut f.blocks[b.index()].insts;
            insts.retain(|&x| x != i1 && x != i2);
            for (n, ins) in [li_p, li_q, s1, s2].into_iter().enumerate() {
                insts.insert(k + n, ins);
            }
            f.replace_uses(r1, v1);
            f.replace_uses(r2, v2);
            changed = true;
            k += 4;
        }
    }
    changed
}

const MAX_SIDE_INSTS: usize = 3;
const MAX_SELECTS: usize = 3;

/// If `b` is a candidate side block, returns its jump target.
fn side_block(f: &Function, b: Block, npreds: &[u32], h: Block, an: &mut Option<Analyses>) -> Option<BlockCall> {
    if npreds[b.index()] != 1 || f.blocks[b.index()].cold || b == h {
        return None;
    }
    let insts = f.block_insts(b);
    let (&last, body) = insts.split_last()?;
    // Constants cost nothing to compute on the path that does not need them.
    if body.iter().filter(|&&i| !matches!(f.inst(i), InstData::Iconst { .. } | InstData::Fconst { .. }) && !f.inst(i).is_lifetime_marker()).count() > MAX_SIDE_INSTS {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(last) else { return None };
    if dest.block == b || dest.block == h {
        return None;
    }
    if !body.iter().all(|&i| f.inst(i).is_pure() || f.inst(i).is_lifetime_marker() || dereferenceable_load(f, i) || covered_load(f, i, dest.block) || loaded_before_cached(f, i, h, an)) {
        return None;
    }
    Some(dest)
}

/// Reference argument guarantees hold throughout this function, including
/// paths on which the original conditional load was not executed.
fn dereferenceable_load(f: &Function, i: Inst) -> bool {
    use crate::alias::{Base, decompose};
    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return false };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
        return false;
    }
    let (Base::Val(base), off) = decompose(f, addr, offset as i64) else { return false };
    let Some(entry) = f.entry_block() else { return false };
    let params = f.block_params(entry);
    off >= 0 && f.deref_args.iter().chain(&f.ro_args).any(|&(arg, size)| {
        params.get(arg as usize).is_some_and(|&p| f.resolve(p) == base)
            && off <= i64::from(size) - ty.bytes() as i64
    })
}

/// A load that may run early: the join block loads a range covering it
/// before any side effect, so if it could fault the program faults anyway
/// (e.g. `(a.0, a.1) < (b.0, b.1)` on slice elements that are then copied
/// as a whole).
fn covered_load(f: &Function, i: Inst, join: Block) -> bool {
    use crate::alias::{Base, decompose};
    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return false };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
        return false;
    }
    let (b1, o1) = decompose(f, addr, offset as i64);
    if matches!(b1, Base::Unknown) {
        return false;
    }
    let s1 = ty.bytes() as i64;
    // In-bounds loads from this function's stack slots cannot fault.
    if let Base::Slot(s) = b1 {
        return o1 >= 0 && o1 + s1 <= f.slots[s.index()].size as i64;
    }
    // Follow unconditional jumps from the join (inlined comparators end in
    // a block that jumps on to the code using the result).
    let mut blk = join;
    for _ in 0..4 {
        let insts = f.block_insts(blk);
        let Some((&last, body)) = insts.split_last() else { return false };
        for &j in body {
            match *f.inst(j) {
                InstData::Load { ty: t2, flags: fl2, addr: a2, offset: off2 } if !fl2.contains(MemFlags::VOLATILE) => {
                    let (b2, o2) = decompose(f, a2, off2 as i64);
                    if b2 == b1 && o2 <= o1 && o1 + s1 <= o2 + t2.bytes() as i64 {
                        return true;
                    }
                }
                // A copy reads its source before writing anything (e.g. the
                // element moved into the scratch buffer of a partition).
                InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [_, src, n] } => {
                    let (b2, o2) = decompose(f, src, 0);
                    return crate::util::iconst_of(f, n).is_some_and(|(_, len)| b2 == b1 && o2 <= o1 && o1 + s1 <= o2 + len as i64);
                }
                ref d if d.is_pure() => {}
                _ => return false,
            }
        }
        match *f.inst(last) {
            InstData::Jump { dest } if dest.block != blk => blk = dest.block,
            // Both edges to one block (a select not formed yet).
            InstData::Brif { then_dest, else_dest, .. } if then_dest.block == else_dest.block && then_dest.block != blk => {
                blk = then_dest.block
            }
            _ => return false,
        }
    }
    false
}

/// The CFG and dominator tree of the function, computed on first use and
/// dropped by the caller whenever it changes the function.
type Analyses = std::rc::Rc<crate::util::Analyses>;

/// A load that may run at the end of `h` because the same bytes were
/// already read on every path to `h`, by a load in a dominator of `h`, and
/// no call (which could free them) lies on any path from that load to `h`
/// (e.g. the pivot of a partition, read once before the loop and compared
/// field by field in it).
/// The analyses are shared between queries.
fn loaded_before_cached(f: &Function, i: Inst, h: Block, an: &mut Option<Analyses>) -> bool {
    if !matches!(*f.inst(i), InstData::Load { flags, ty, .. } if !flags.contains(MemFlags::VOLATILE) && !ty.is_vector()) {
        return false;
    }
    let ana = an.get_or_insert_with(|| crate::util::analyses_dom(f));
    loaded_before_in(f, &ana.cfg, ana.dom_tree(), i, h)
}

/// [`loaded_before_cached`] with the CFG and dominator tree of `f` at hand.
pub(crate) fn loaded_before_in(f: &Function, cfg: &whizzler_ir::analysis::Cfg, dt: &whizzler_ir::analysis::DomTree, i: Inst, h: Block) -> bool {
    use crate::alias::{Base, decompose};
    let InstData::Load { ty, flags, addr, offset } = *f.inst(i) else { return false };
    if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
        return false;
    }
    let (b1, o1) = decompose(f, addr, offset as i64);
    if matches!(b1, Base::Unknown) {
        return false;
    }
    let s1 = ty.bytes() as i64;
    // A call, or a synchronizing atomic: either may let another thread
    // free or change what the earlier load read.
    let is_call = |j: &Inst| f.inst(*j).is_call() || f.inst(*j).is_sync_barrier();
    let mut d = Some(h);
    for _ in 0..64 {
        let Some(db) = d else { return false };
        let ins = f.block_insts(db);
        let cover = ins.iter().rposition(|&j| match *f.inst(j) {
            InstData::Load { ty: t2, flags: fl2, addr: a2, offset: off2 } if !fl2.contains(MemFlags::VOLATILE) => {
                let (b2, o2) = decompose(f, a2, off2 as i64);
                b2 == b1 && o2 <= o1 && o1 + s1 <= o2 + t2.bytes() as i64
            }
            _ => false,
        });
        if let Some(k) = cover {
            // No call or barrier after it in its block, nor on any path from it to h.
            if ins[k + 1..].iter().any(is_call) {
                return false;
            }
            if db == h {
                return true;
            }
            let mut seen = vec![false; f.blocks.len()];
            let mut work = vec![h];
            seen[h.index()] = true;
            while let Some(b) = work.pop() {
                if f.block_insts(b).iter().any(is_call) {
                    return false;
                }
                for &p in cfg.preds(b) {
                    if p != db && !seen[p.index()] {
                        seen[p.index()] = true;
                        work.push(p);
                    }
                }
            }
            return true;
        }
        d = dt.idom(db);
    }
    false
}

/// `select` is not defined on `v128` values: such diamonds stay branches.
fn needs_vector_select(f: &Function, a: &[Value], b: &[Value]) -> bool {
    a.iter().zip(b).any(|(&x, &y)| f.resolve(x) != f.resolve(y) && f.value_type(x).is_vector())
}

pub fn ifconv(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
        }
    }
    let mut changed = false;
    let mut an: Option<Analyses> = None;
    for bi in 0..f.layout.len() {
        let h = f.layout[bi];
        let Some(t) = f.terminator(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        let (tb, eb) = (then_dest.block, else_dest.block);
        if tb == eb {
            // brif c, j(a..), j(b..)  =>  jump j(select c, a, b ..)
            let ta: SmallVec<[Value; 4]> = f.list(then_dest.args).iter().map(|&v| f.resolve(v)).collect();
            let ea: SmallVec<[Value; 4]> = f.list(else_dest.args).iter().map(|&v| f.resolve(v)).collect();
            if ta.iter().zip(&ea).filter(|(a, b)| a != b).count() > MAX_SELECTS || needs_vector_select(f, &ta, &ea) {
                continue;
            }
            let cond = f.resolve(cond);
            let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
            let mut new_insts: Vec<Inst> = Vec::new();
            for (&a, &b) in ta.iter().zip(&ea) {
                if a == b {
                    vals.push(a);
                } else {
                    let (si, sv) = make_single_result_inst(f, InstData::Select { cond, args: [a, b] }, f.value_type(a));
                    new_insts.push(si);
                    vals.push(sv);
                }
            }
            let dest = f.block_call(tb, &vals);
            let insts = &mut f.blocks[h.index()].insts;
            let term = insts.pop().unwrap();
            insts.extend(new_insts);
            insts.push(term);
            f.insts[term.index()] = InstData::Jump { dest };
            npreds[tb.index()] -= 1;
            changed = true;
            an = None;
            continue;
        }
        if tb == entry || eb == entry {
            continue;
        }
        if let Some((tr, er)) = return_arms(f, h, tb, eb, &npreds) {
            // Both sides return: merge them into one select + return.
            let targs = subst(f, tb, then_dest.args, tr);
            let eargs = subst(f, eb, else_dest.args, er);
            if targs.iter().zip(&eargs).filter(|(a, b)| a != b).count() > MAX_SELECTS || needs_vector_select(f, &targs, &eargs) {
                continue;
            }
            for (side, bc) in [(tb, then_dest), (eb, else_dest)] {
                // A shared return keeps its parameters for the remaining edges.
                // Its return operands on this edge were translated by subst.
                if npreds[side.index()] > 1 {
                    continue;
                }
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(side));
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                for (&p, &a) in params.iter().zip(&args) {
                    f.replace_uses(p, a);
                }
            }
            let mut moved: Vec<Inst> = Vec::new();
            for side in [tb, eb] {
                npreds[side.index()] -= 1;
                if npreds[side.index()] != 0 {
                    continue;
                }
                let insts = std::mem::take(&mut f.blocks[side.index()].insts);
                let (&last, body) = insts.split_last().unwrap();
                moved.extend_from_slice(body);
                f.blocks[side.index()].insts = vec![last];
            }
            let cond = f.resolve(cond);
            let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
            for (&a, &b) in targs.iter().zip(&eargs) {
                let (a, b) = (f.resolve(a), f.resolve(b));
                if a == b {
                    vals.push(a);
                } else {
                    let (si, sv) = make_single_result_inst(f, InstData::Select { cond, args: [a, b] }, f.value_type(a));
                    moved.push(si);
                    vals.push(sv);
                }
            }
            let args = f.make_list(&vals);
            crate::util::unmark_speculated(f, &mut moved);
            crate::util::drop_speculation_unsafe_flags(f, &moved);
            let insts = &mut f.blocks[h.index()].insts;
            insts.pop();
            insts.extend(moved);
            let r = f.make_inst(InstData::Return { args }, &[]);
            f.append_inst(h, r);
            changed = true;
            an = None;
            continue;
        }
        let ts = side_block(f, tb, &npreds, h, &mut an);
        let es = side_block(f, eb, &npreds, h, &mut an);
        // (then side, else side, join call args from each side)
        let (join, targs, eargs, t_side, e_side) =
            match (ts, es) {
                (Some(tj), Some(ej)) if tj.block == ej.block => (
                    tj.block,
                    subst(f, tb, then_dest.args, tj.args),
                    subst(f, eb, else_dest.args, ej.args),
                    Some(tb),
                    Some(eb),
                ),
                (Some(tj), _) if tj.block == eb => (
                    eb,
                    subst(f, tb, then_dest.args, tj.args),
                    f.list(else_dest.args).iter().map(|&v| f.resolve(v)).collect(),
                    Some(tb),
                    None,
                ),
                (_, Some(ej)) if ej.block == tb => (
                    tb,
                    f.list(then_dest.args).iter().map(|&v| f.resolve(v)).collect(),
                    subst(f, eb, else_dest.args, ej.args),
                    None,
                    Some(eb),
                ),
                _ => continue,
            };
        if join == h || join == entry {
            continue;
        }
        let nsel = targs.iter().zip(&eargs).filter(|(a, b)| a != b).count();
        if nsel > MAX_SELECTS || needs_vector_select(f, &targs, &eargs) {
            continue;
        }
        // Side blocks' params become the branch args.
        for (side, bc) in [(t_side, then_dest), (e_side, else_dest)] {
            if let Some(s) = side {
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(s));
                let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                for (&p, &a) in params.iter().zip(&args) {
                    f.replace_uses(p, a);
                }
            }
        }
        let mut moved: Vec<Inst> = Vec::new();
        for s in [t_side, e_side].into_iter().flatten() {
            let insts = std::mem::take(&mut f.blocks[s.index()].insts);
            let (&last, body) = insts.split_last().unwrap();
            moved.extend_from_slice(body);
            // Keep the (now unreachable) side block well-formed.
            f.blocks[s.index()].insts = vec![last];
            npreds[s.index()] = 0;
        }
        let cond = f.resolve(cond);
        let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
        for (&a, &b) in targs.iter().zip(&eargs) {
            let (a, b) = (f.resolve(a), f.resolve(b));
            if a == b {
                vals.push(a);
            } else {
                let ty = f.value_type(a);
                let (si, sv) = make_single_result_inst(f, InstData::Select { cond, args: [a, b] }, ty);
                moved.push(si);
                vals.push(sv);
            }
        }
        let dest = f.block_call(join, &vals);
        crate::util::unmark_speculated(f, &mut moved);
        crate::util::drop_speculation_unsafe_flags(f, &moved);
        let insts = &mut f.blocks[h.index()].insts;
        insts.pop();
        insts.extend(moved);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(h, j);
        // The join keeps the same number of incoming edges from h's side.
        npreds[join.index()] = npreds[join.index()].saturating_sub(1);
        changed = true;
        an = None;
    }
    if changed {
        remove_unreachable_blocks(f);
        crate::util::resolve_aliases(f);
    }
    changed
}

/// At least one return must be private: it moves into the head. A shared
/// return stays in place and supplies only its operands on this edge.
fn return_arms(f: &Function, h: Block, t: Block, e: Block, npreds: &[u32]) -> Option<(ValueList, ValueList)> {
    let arm = |b: Block| {
        let n = npreds[b.index()];
        if n == 0 || b == h || f.blocks[b.index()].cold {
            return None;
        }
        let (&last, body) = f.block_insts(b).split_last()?;
        let InstData::Return { args } = *f.inst(last) else { return None };
        (n == 1 || body.iter().all(|&i| f.inst(i).is_lifetime_marker())).then_some((args, body))
    };
    let (ta, tb) = arm(t)?;
    let (ea, eb) = arm(e)?;
    let real = |body: &[Inst]| -> SmallVec<[Inst; 8]> { body.iter().copied().filter(|&i| !f.inst(i).is_lifetime_marker()).collect() };
    let (tb, eb) = (real(tb), real(eb));
    let private = (npreds[t.index()] == 1, npreds[e.index()] == 1);
    if private == (false, false) {
        return None;
    }
    let mut insts = tb.iter().chain(eb.iter());
    if private == (true, true) && tb.len().max(eb.len()) <= MAX_SIDE_INSTS {
        return insts.all(|&i| f.inst(i).is_pure() || dereferenceable_load(f, i)).then_some((ta, ea));
    }
    // Across a shared exit, or when small immediates pushed an arm over
    // its usual limit, bound the cost of executing both sides together.
    if tb.len() + eb.len() > MAX_SIDE_INSTS + 2 {
        return None;
    }
    let mut immediates = 0;
    for &i in insts {
        match *f.inst(i) {
            InstData::Iconst { ty, imm } if ty.bits() <= 64 && (-4095..=4095).contains(&imm) => immediates += 1,
            InstData::Icmp { args: [x, _], .. }
            | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor, args: [x, _] }
                if f.value_type(x).bits() <= 64 => {}
            _ => return None,
        }
    }
    (immediates <= 2 && tb.len() + eb.len() - immediates <= MAX_SIDE_INSTS).then_some((ta, ea))
}

/// Join args of side block `s` with its params replaced by the branch args.
fn subst(f: &Function, s: Block, branch_args: ValueList, join_args: ValueList) -> SmallVec<[Value; 4]> {
    let params = f.block_params(s);
    let bargs = f.list(branch_args);
    f.list(join_args)
        .iter()
        .map(|&v| {
            let v = f.resolve(v);
            match params.iter().position(|&p| p == v) {
                Some(i) => f.resolve(bargs[i]),
                None => v,
            }
        })
        .collect()
}

const MAX_BRIF_MERGE_INSTS: usize = 4;

fn same_block_call(f: &Function, a: BlockCall, b: BlockCall) -> bool {
    a.block == b.block && {
        let (xa, xb) = (f.list(a.args), f.list(b.args));
        xa.len() == xb.len() && xa.iter().zip(xb).all(|(&x, &y)| f.resolve(x) == f.resolve(y))
    }
}

fn cheap_brif_merge_inst(f: &Function, i: Inst) -> Option<bool> {
    match *f.inst(i) {
        InstData::Iconst { ty, .. } if ty.is_int() && ty.bits() <= 64 => Some(false),
        InstData::Unary { op: UnaryOp::Uext, ty, .. } if ty.is_int() && ty.bits() <= 64 => Some(true),
        InstData::Binary { op: BinaryOp::Isub | BinaryOp::Band, args: [x, _] }
            if f.value_type(x).is_int() && f.value_type(x).bits() <= 64 =>
        {
            Some(true)
        }
        InstData::Icmp { args: [x, _], .. } if f.value_type(x).is_int() && f.value_type(x).bits() <= 64 => Some(true),
        _ => None,
    }
}

/// Merge a raw integer `brif` and a single-predecessor parameterless middle
/// block that exits to the same destination and arguments, forming
/// `(raw == 0) | icmp` for conditional-compare (`ccmp`) lowering.
pub fn merge_brif(f: &mut Function, _cx: &PassCtx) -> bool {

    let Some(entry) = f.entry_block() else { return false };
    if f.layout.len() < 3 {
        return false;
    }
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
        }
    }
    let mut uses: Option<Vec<u32>> = None;
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let h = f.layout[bi];
        if h != entry && npreds[h.index()] == 0 {
            continue;
        }
        let Some(t) = f.terminator(h) else { continue };
        let InstData::Brif { cond: raw, then_dest, else_dest: exit_dest } = *f.inst(t) else { continue };
        let mid = then_dest.block;
        let exit = exit_dest.block;
        if mid == entry || mid == h || mid == exit || exit == h {
            continue;
        }
        if npreds[mid.index()] != 1 || f.blocks[mid.index()].cold {
            continue;
        }
        if !f.block_params(mid).is_empty() || !f.list(then_dest.args).is_empty() {
            continue;
        }
        let raw = f.resolve(raw);
        if !matches!(f.value_inst_data(raw), Some(InstData::Load { ty, .. }) if ty.is_int() && ty.bits() <= 64) {
            continue;
        }
        let Some((&mid_term, mid_body)) = f.block_insts(mid).split_last() else { continue };
        let InstData::Brif { cond: mid_cond, then_dest: mid_then, else_dest: cont_dest } = *f.inst(mid_term) else {
            continue;
        };
        if cont_dest.block == mid || cont_dest.block == exit || !same_block_call(f, mid_then, exit_dest) {
            continue;
        }
        let mid_cond = f.resolve(mid_cond);
        let Some(mid_cmp_inst) = f.value_inst(mid_cond) else { continue };
        if !matches!(*f.inst(mid_cmp_inst), InstData::Icmp { args: [x, _], .. } if f.value_type(x).is_int() && f.value_type(x).bits() <= 64) {
            continue;
        }
        let mut cost = 0;
        if !mid_body.contains(&mid_cmp_inst) || !mid_body.iter().all(|&i| {
            let Some(count) = cheap_brif_merge_inst(f, i) else { return false };
            cost += usize::from(count);
            cost <= MAX_BRIF_MERGE_INSTS
        }) {
            continue;
        }
        // Only merge when the middle `icmp` is single-use so AArch64 can fuse it into `ccmp`.
        let u = uses.get_or_insert_with(|| use_counts(f));
        if u.get(mid_cond.index()).copied() != Some(1) {
            continue;
        }
        let raw_ty = f.value_type(raw);
        let mid_insts = std::mem::take(&mut f.blocks[mid.index()].insts);
        let (&last, body) = mid_insts.split_last().unwrap();
        let mut moved: Vec<Inst> = body.to_vec();
        // Keep the (now unreachable) middle block well-formed until cleanup.
        f.blocks[mid.index()].insts = vec![last];
        drop_speculation_unsafe_flags(f, &moved);
        let (zi, zv) = make_single_result_inst(f, InstData::Iconst { ty: raw_ty, imm: 0 }, raw_ty);
        let (eqi, eqv) = make_single_result_inst(f, InstData::Icmp { cc: IntCC::Eq, args: [raw, zv] }, Type::I8);
        let (bori, comb) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Bor, args: [eqv, mid_cond] }, Type::I8);
        moved.push(zi);
        moved.push(eqi);
        moved.push(bori);
        let insts = &mut f.blocks[h.index()].insts;
        let term = insts.pop().unwrap();
        insts.extend(moved);
        insts.push(term);
        f.insts[term.index()] = InstData::Brif { cond: comb, then_dest: exit_dest, else_dest: cont_dest };
        npreds[mid.index()] = 0;
        npreds[exit.index()] = npreds[exit.index()].saturating_sub(1);
        changed = true;
    }
    if changed {
        f.emit_order.clear();
        remove_unreachable_blocks(f);
        pipe_fast_mark_cfg_dirty();
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use whizzler_ir::builder::{FunctionBuilder, SsaState};

    #[test]
    fn merge_load_guard_requires_same_exit_arguments_and_safe_body() {
        for (different, store, expected) in [(false, false, true), (true, false, false), (false, true, false)] {
            let mut f = Function::new("guard", Signature::new(&[Type::I64, Type::I64], &[Type::I64]));
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);
            let entry = b.create_block();
            let mid = b.create_block();
            let cont = b.create_block();
            let exit = b.create_block();
            let addr = b.append_block_param(entry, Type::I64);
            let limit = b.append_block_param(entry, Type::I64);
            let result = b.append_block_param(exit, Type::I64);
            b.switch_to_block(entry);
            let raw = b.load(Type::I16, MemFlags::trusted(), addr, 0);
            b.brif(raw, mid, &[], exit, &[limit]);
            b.switch_to_block(mid);
            if store {
                b.store(MemFlags::trusted(), raw, addr, 0);
            }
            let wide = b.unary(UnaryOp::Uext, Type::I64, raw);
            let cmp = b.icmp(IntCC::Ult, limit, wide);
            b.brif(cmp, exit, &[if different { addr } else { limit }], cont, &[]);
            b.switch_to_block(cont);
            b.ret(&[wide]);
            b.switch_to_block(exit);
            b.ret(&[result]);
            b.finalize();
            let decls = ModuleDecls::default();
            let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
            assert_eq!(merge_brif(&mut f, &cx), expected);
            whizzler_ir::verify::verify_function(&f, None).unwrap();
        }
    }
}
