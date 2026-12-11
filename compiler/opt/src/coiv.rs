//! Block params that stay a constant apart are one param.
//!
//! ```text
//! head(gap, right):                      head(right):
//!   x = load right                         gap = iadd right, -8
//!   store gap, ..                    =>    x = load right
//!   jump head(right, right + 8)            store gap, ..
//!                                          jump head(right + 8)
//! ```
//! The cyclic Lomuto partition of `sort_unstable` carries the gap one
//! element behind the scan pointer. As two params nothing relates them: the
//! store through `gap` may write the element just read through `right`,
//! which is then read again. When on every incoming edge the two arguments
//! are the same value plus constants whose difference is the same `c` (or
//! both params advanced by the same constant), `q == p + c` holds in the
//! block: `q` is computed from `p`, and the addresses are disjoint by
//! their offsets. One register and one move per iteration go away too.
//! A 32-bit counter can also be the low word of a 64-bit counter: if the
//! initial low words agree, matching steps modulo 2^32 preserve them on wrap.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::util::{self, incoming_edges, remove_block_params};
use crate::PassCtx;

/// `v` as `base + offset` through adds and subtractions of constants.
fn base_and_offset(f: &Function, mut v: Value) -> (Value, i64) {
    let mut off = 0i64;
    for _ in 0..8 {
        v = f.resolve(v);
        // `nonnull` is its operand (with a fact about it).
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = arg;
            continue;
        }
        let Some(&InstData::Binary { op, args: [a, b] }) = f.value_inst_data(v) else { break };
        let ty = f.value_type(v);
        match op {
            BinaryOp::Iadd => {
                if let Some((_, k)) = util::iconst_of(f, b) {
                    off = off.wrapping_add(util::sign_extend(ty, k) as i64);
                    v = a;
                } else if let Some((_, k)) = util::iconst_of(f, a) {
                    off = off.wrapping_add(util::sign_extend(ty, k) as i64);
                    v = b;
                } else {
                    break;
                }
            }
            BinaryOp::Isub => {
                let Some((_, k)) = util::iconst_of(f, b) else { break };
                off = off.wrapping_sub(util::sign_extend(ty, k) as i64);
                v = a;
            }
            _ => break,
        }
    }
    (f.resolve(v), off)
}

/// Either cast preserves the low word. Equality of the high bits is immaterial.
fn same_low_word(f: &Function, wide: Value, narrow: Value) -> bool {
    matches!(f.value_inst_data(narrow), Some(&InstData::Unary { op: UnaryOp::Trunc, arg, .. }) if f.resolve(arg) == wide)
        || matches!(f.value_inst_data(wide), Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. }) if f.resolve(arg) == narrow)
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let mut changed = false;
    let mut bi = 0;
    let mut inc = incoming_edges(f);
    while bi < f.layout.len() {
        let b = f.layout[bi];
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(b));
        let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&inc[b.index()]);
        let n = params.len();
        if !(2..=32).contains(&n) || edges.is_empty() || edges.len() > 16 {
            bi += 1;
            continue;
        }
        // `args[e * n + k]`: the argument of param `k` on edge `e`.
        let mut args: SmallVec<[(Value, i64); 16]> = SmallVec::new();
        for &(t, e) in &edges {
            let bc = util::edge(f, t, e as usize);
            debug_assert_eq!(f.list(bc.args).len(), n);
            for k in 0..n {
                let a = f.list(bc.args)[k];
                args.push(base_and_offset(f, a));
            }
        }
        let mut found: Option<(usize, usize, i64)> = None;
        'pairs: for j in 0..n {
            let ty = f.value_type(params[j]);
            if !ty.is_int() || ty.bits() > 64 {
                continue;
            }
            'pair: for i in 0..n {
                let wide = ty == Type::I32 && f.value_type(params[i]) == Type::I64;
                if i == j || (!wide && f.value_type(params[i]) != ty) {
                    continue;
                }
                let mut c: Option<i64> = None;
                let mut advances = false;
                let mut needs_recurrence = wide;
                let signed_offset = |x: i64| util::sign_extend(ty, x as u128) as i64;
                for e in 0..edges.len() {
                    let (bp, op) = args[e * n + i];
                    let (bq, oq) = args[e * n + j];
                    let mut d = oq.wrapping_sub(op);
                    if bq == params[j] {
                        if bp != params[i] || signed_offset(d) != 0 {
                            continue 'pair;
                        }
                        advances = true;
                        continue;
                    }
                    if bp != bq && !(wide && same_low_word(f, bp, bq)) {
                        let (Some(p), Some(q)) = (f.iconst_value(bp), f.iconst_value(bq)) else { continue 'pair };
                        d = d.wrapping_add(q.wrapping_sub(p));
                        // Recover counters initialized with separate constants.
                        // Leave unrelated constant phis at ordinary joins alone.
                        needs_recurrence = true;
                    }
                    let d = signed_offset(d);
                    if c.is_some_and(|c| c != d) {
                        continue 'pair;
                    }
                    c = Some(d);
                }
                // A plain low-word view costs no arithmetic in the loop.
                if let Some(c) = c && (!needs_recurrence || advances) && (!wide || c == 0) {
                    found = Some((i, j, c));
                    break 'pairs;
                }
            }
        }
        let Some((i, j, c)) = found else {
            bi += 1;
            continue;
        };
        let ty = f.value_type(params[j]);
        let new = if ty != f.value_type(params[i]) {
            let (ti, tv) = util::make_single_result_inst(f, InstData::Unary { op: UnaryOp::Trunc, ty, arg: params[i] }, ty);
            f.blocks[b.index()].insts.insert(0, ti);
            tv
        } else if c == 0 {
            params[i]
        } else {
            let (ki, kv) = util::make_const(f, ty, util::mask(ty, c as i128 as u128)).unwrap();
            let (ai, av) = util::make_single_result_inst(f, InstData::Binary { op: BinaryOp::Iadd, args: [params[i], kv] }, ty);
            f.blocks[b.index()].insts.splice(0..0, [ki, ai]);
            av
        };
        let keep: SmallVec<[bool; 8]> = (0..n).map(|k| k != j).collect();
        remove_block_params(f, b, &keep, &edges);
        f.replace_uses(params[j], new);
        util::resolve_aliases(f);
        inc = incoming_edges(f);
        changed = true;
        // The same block again: another pair may remain.
    }
    changed
}

/// What the branch into `b` says, if `b` has one predecessor that ends in a
/// two-way `brif`: its condition, and whether `b` is on its true side.
fn edge_fact(f: &Function, cfg: &whizzler_ir::analysis::Cfg, b: Block) -> Option<(Value, bool)> {
    let &[p] = cfg.preds(b) else { return None };
    let t = f.terminator(p)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return None };
    if then_dest.block == else_dest.block {
        return None;
    }
    Some((f.resolve(cond), then_dest.block == b))
}

/// The conditions known in `b` from the branches into the blocks that
/// dominate it (up to, not past, `stop`).
fn facts(f: &Function, a: &util::Analyses, mut b: Block, stop: Option<Block>, mut each: impl FnMut(Value, bool) -> bool) -> bool {
    for _ in 0..64 {
        if let Some((c, side)) = edge_fact(f, &a.cfg, b)
            && each(c, side)
        {
            return true;
        }
        if Some(b) == stop {
            return false;
        }
        let Some(d) = a.dom_tree().idom(b) else { return false };
        if d == b {
            return false;
        }
        b = d;
    }
    false
}

/// `len != 0` holds in `b`.
fn nonzero_in(f: &Function, a: &util::Analyses, cx: &PassCtx, len: Value, b: Block) -> bool {
    util::known_nonzero(f, cx.decls, len)
        || facts(f, a, b, None, |c, side| {
            if c == len {
                return side;
            }
            match f.value_inst_data(c) {
                Some(&InstData::Icmp { cc, args: [x, y] }) => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    let zero = |v: Value| util::iconst_of(f, v).is_some_and(|(_, k)| k == 0);
                    match (cc, side) {
                        (IntCC::Ne, true) | (IntCC::Eq, false) => (x == len && zero(y)) || (y == len && zero(x)),
                        // `len > x` or `x < len`.
                        (IntCC::Ugt, true) | (IntCC::Ule, false) => x == len,
                        (IntCC::Ult, true) | (IntCC::Uge, false) => y == len,
                        _ => false,
                    }
                }
                _ => false,
            }
        })
}

/// `iv` is below some bound in `b` (unsigned): `iv + 1` does not wrap.
fn below_in(f: &Function, a: &util::Analyses, iv: Value, b: Block, header: Block) -> bool {
    facts(f, a, b, Some(header), |c, side| match f.value_inst_data(c) {
        Some(&InstData::Icmp { cc, args: [x, y] }) => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            match (cc, side) {
                (IntCC::Ult, true) | (IntCC::Uge, false) => x == iv,
                (IntCC::Ugt, true) | (IntCC::Ule, false) => y == iv,
                _ => false,
            }
        }
        _ => false,
    })
}

/// `i % len` of a counter that steps by one is a second counter.
///
/// ```text
/// head(i):                         head(i, r):
///   ..                               ..
///   k = urem i, len           =>     (k is r)
///   next = iadd i, 1                 next = iadd i, 1
///   jump head(next)                  r1 = iadd r, 1
///                                    r2 = select (r1 == len), 0, r1
///                                    jump head(next, r2)
/// ```
/// `i % shapes.len()` picking the element of a round robin was a `udiv`
/// and an `msub` on every iteration. The counter starts at `i0 % len` (no
/// division for `i0 == 0`) and stays below `len`. It is the remainder where
/// `len` is not zero, which a branch into the remainder's block or the
/// value itself says (the panic of a remainder by zero stays where it is),
/// and as long as `i + 1` does not wrap: every back edge is taken under
/// `i < n` for some `n`. `len` is computed before the loop.
pub fn run_urem(f: &mut Function, cx: &PassCtx) -> bool {
    if !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Urem, .. })) {
        return false;
    }
    let a = util::analyses_dom(f);
    let blocks = util::inst_blocks(f);
    // (header, param index, len) with the remainders to replace.
    let mut found: Vec<(Block, usize, Value, SmallVec<[Value; 2]>)> = Vec::new();
    for (b, i) in f.layout_insts() {
        let InstData::Binary { op: BinaryOp::Urem, args: [x, len] } = *f.inst(i) else { continue };
        let (iv, len) = (f.resolve(x), f.resolve(len));
        let ty = f.value_type(iv);
        if !ty.is_int() || ty.bits() > 64 || f.value_type(len) != ty || util::iconst_of(f, len).is_some() {
            continue;
        }
        let ValueDef::Param(h, k) = f.values[iv.index()].def else { continue };
        if h == f.entry_block().unwrap() || !a.dom_tree().is_reachable(b) {
            continue;
        }
        // `len` is defined before the loop.
        let len_home = match f.values[len.index()].def {
            ValueDef::Param(p, _) => p,
            ValueDef::Result(d, _) => blocks[d.index()],
            ValueDef::Alias(_) => continue,
        };
        if len_home == Block::INVALID || a.dom_tree().dominates(h, len_home) || !nonzero_in(f, &a, cx, len, b) {
            continue;
        }
        let r = f.inst_results(i).next().unwrap();
        match found.iter_mut().find(|e| e.0 == h && e.1 == k as usize && e.2 == len) {
            Some(e) => e.3.push(r),
            None => found.push((h, k as usize, len, SmallVec::from_slice(&[r]))),
        }
    }
    if found.is_empty() {
        return false;
    }
    let inc = incoming_edges(f);
    let mut changed = false;
    'cand: for (h, k, len, rems) in found {
        let iv = f.block_params(h)[k];
        let ty = f.value_type(iv);
        let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&inc[h.index()]);
        // Per back edge: `None` hands `iv` on, `Some(next)` hands `iv + 1`.
        let mut back: SmallVec<[(Inst, u32, Option<Value>); 4]> = SmallVec::new();
        let mut entry: SmallVec<[(Inst, u32, Value); 4]> = SmallVec::new();
        for &(t, e) in &edges {
            let src = blocks[t.index()];
            let arg = f.resolve(f.list(util::edge(f, t, e as usize).args)[k]);
            if !a.dom_tree().dominates(h, src) {
                entry.push((t, e, arg));
                continue;
            }
            if arg == iv {
                back.push((t, e, None));
                continue;
            }
            let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) = f.value_inst_data(arg) else { continue 'cand };
            let (p, q) = (f.resolve(p), f.resolve(q));
            let one = |v: Value| util::iconst_of(f, v).is_some_and(|(_, c)| c == 1);
            if !((p == iv && one(q)) || (q == iv && one(p))) || !below_in(f, &a, iv, src, h) {
                continue 'cand;
            }
            back.push((t, e, Some(arg)));
        }
        if entry.is_empty() || back.is_empty() {
            continue;
        }
        // The counter: a param of the header, `iv % len` on the way in.
        let r = f.append_block_param(h, ty);
        for &(t, e, i0) in &entry {
            let src = blocks[t.index()];
            let r0 = if util::iconst_of(f, i0).is_some_and(|(_, c)| c == 0) {
                i0
            } else {
                let mut new: SmallVec<[Inst; 6]> = SmallVec::new();
                // Where `len` may be zero the loop never reaches the
                // remainder: divide by one instead of trapping here.
                let d = if nonzero_in(f, &a, cx, len, src) {
                    len
                } else {
                    let (zi, zv) = util::make_const(f, ty, 0).unwrap();
                    let (oi, ov) = util::make_const(f, ty, 1).unwrap();
                    let (ci, cv) = util::make_single_result_inst(f, InstData::Icmp { cc: IntCC::Eq, args: [len, zv] }, Type::I8);
                    let (si, sv) = util::make_single_result_inst(f, InstData::Select { cond: cv, args: [ov, len] }, ty);
                    new.extend([zi, oi, ci, si]);
                    sv
                };
                let (ri, rv) = util::make_single_result_inst(f, InstData::Binary { op: BinaryOp::Urem, args: [i0, d] }, ty);
                new.push(ri);
                let end = f.end_insert_pos(src);
                let tail = &f.blocks[src.index()].insts[end..];
                let after_call = |v: Value| {
                    matches!(f.values[f.resolve(v).index()].def, ValueDef::Result(x, _) if tail.contains(&x))
                };
                let at = if f.invoking_call(src).is_some() && (after_call(i0) || after_call(len)) {
                    f.blocks[src.index()].insts.len() - 1
                } else {
                    end
                };
                f.blocks[src.index()].insts.splice(at..at, new);
                rv
            };
            util::append_edge_args(f, t, e as usize, &[r0]);
        }
        let mut stepped: SmallVec<[(Value, Value); 2]> = SmallVec::new();
        for &(t, e, next) in &back {
            let v = match next {
                None => r,
                Some(next) => match stepped.iter().find(|s| s.0 == next) {
                    Some(s) => s.1,
                    None => {
                        let ValueDef::Result(d, _) = f.values[next.index()].def else { unreachable!() };
                        let home = blocks[d.index()];
                        let (oi, ov) = util::make_const(f, ty, 1).unwrap();
                        let (zi, zv) = util::make_const(f, ty, 0).unwrap();
                        let (ai, av) = util::make_single_result_inst(f, InstData::Binary { op: BinaryOp::Iadd, args: [r, ov] }, ty);
                        let (ci, cv) = util::make_single_result_inst(f, InstData::Icmp { cc: IntCC::Eq, args: [av, len] }, Type::I8);
                        let (si, sv) = util::make_single_result_inst(f, InstData::Select { cond: cv, args: [zv, av] }, ty);
                        let at = f.blocks[home.index()].insts.iter().position(|&x| x == d).unwrap() + 1;
                        f.blocks[home.index()].insts.splice(at..at, [oi, zi, ai, ci, si]);
                        stepped.push((next, sv));
                        sv
                    }
                },
            };
            util::append_edge_args(f, t, e as usize, &[v]);
        }
        for &x in &rems {
            f.replace_uses(x, r);
        }
        changed = true;
    }
    if changed {
        util::resolve_aliases(f);
    }
    changed
}
