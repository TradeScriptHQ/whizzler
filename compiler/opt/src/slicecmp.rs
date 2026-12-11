//! Compare the first byte inline for lexicographic slice comparisons.
//! Tree searches over strings often decide the ordering on this byte.

use crate::{PassCtx, util::make_single_result_inst};
use whizzler_ir::*;

fn min_length(f: &Function, len: Value) -> bool {
    match f.value_inst_data(len) {
        Some(InstData::Binary { op: BinaryOp::Umin, .. }) => true,
        Some(&InstData::Select { cond, args }) => match f.value_inst_data(cond) {
            Some(InstData::Icmp {
                cc: IntCC::Ult | IntCC::Ule,
                args: cmp,
            }) => args == *cmp,
            Some(InstData::Icmp {
                cc: IntCC::Ugt | IntCC::Uge,
                args: [a, b],
            }) => args == [*b, *a],
            _ => false,
        },
        _ => false,
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let mut sites = Vec::new();
    for (b, i) in f.layout_insts() {
        let InstData::Call { callee, args } = *f.inst(i) else { continue };
        let d = &cx.decls.funcs[callee.index()];
        if d.linkage != Linkage::Import || d.name != "memcmp" || f.blocks[b.index()].cold {
            continue;
        }
        let &[a, rhs, len] = f.list(args) else { continue };
        if f.num_results(i) == 1
            && f.value_type(f.first_result(i)) == Type::I32
            && [a, rhs, len].iter().all(|&v| f.value_type(v) == f.pointer_type())
            && min_length(f, len)
            && !matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Invoke { .. }))
        {
            sites.push((b, i, [a, rhs, len]));
        }
    }
    if sites.is_empty() {
        return false;
    }
    let uses = crate::util::use_counts(f);
    // Split from the end so earlier sites stay in the original block.
    // The inline short compare costs ~35 instructions per site: O3 only,
    // and not on wasm32, where it grows a module by kilobytes (every sort
    // of strings) and runs more instructions than the `memcmp` call.
    let short = cx.level == crate::OptLevel::O3 && f.pointer_type() == Type::I64;
    for &(b, i, args) in sites.iter().rev() {
        expand(f, b, i, args, &uses, short);
    }
    crate::util::resolve_aliases(f);
    true
}

fn emit(f: &mut Function, b: Block, data: InstData, ty: Type) -> Value {
    let (i, v) = make_single_result_inst(f, data, ty);
    f.append_inst(b, i);
    v
}

fn finish(f: &mut Function, b: Block, data: InstData) {
    let i = f.make_inst(data, &[]);
    f.append_inst(b, i);
}

#[derive(Clone, Copy)]
struct TieBreak {
    extend: Inst,
    select: Inst,
    equal: Value,
}

/// Rust slice ordering uses the length difference when the prefix matches.
/// On the unequal edge the byte difference already decides the result.
fn tie_break(f: &Function, after: &[Inst], cmp: Value, uses: &[u32]) -> Option<TieBreak> {
    let &[extend, select, ..] = after else { return None };
    if !matches!(*f.inst(extend), InstData::Unary { op: UnaryOp::Sext, ty: Type::I64, arg } if arg == cmp) {
        return None;
    }
    let wide = f.first_result(extend);
    let InstData::Select { cond, args: [nonzero, equal] } = *f.inst(select) else { return None };
    (cond == wide && nonzero == wide && uses[cmp.index()] == 1 && uses[wide.index()] == 2)
        .then_some(TieBreak { extend, select, equal })
}

/// A match on the sign of the comparison can branch directly on the
/// unsigned bytes. The join still handles empty slices and equal bytes.
fn ordering_targets(f: &Function, after: &[Inst], cmp: Value, uses: &[u32]) -> Option<[BlockCall; 2]> {
    let &[left, right, order, term] = after else { return None };
    if ![left, right].iter().all(|&i| matches!(f.inst(i), InstData::Icmp { .. })) {
        return None;
    }
    let [l, r] = [left, right].map(|i| f.first_result(i));
    let InstData::Binary { op: BinaryOp::Isub, args } = *f.inst(order) else { return None };
    let InstData::Switch { arg, table } = *f.inst(term) else { return None };
    // A direct edge skips all four instructions. None of their results,
    // or the comparison itself, may be used in a successor.
    if (args != [l, r] && args != [r, l])
        || arg != f.first_result(order)
        || uses[cmp.index()] != 2
        || [l, r, arg].iter().any(|v| uses[v.index()] != 1)
    {
        return None;
    }
    let (x, y, true, vals) = crate::instcombine::match_three_way_cmp(f, arg, 0)? else { return None };
    let outcomes = if x == cmp && f.iconst_value(y) == Some(0) {
        [vals[0], vals[2]]
    } else if y == cmp && f.iconst_value(x) == Some(0) {
        [vals[2], vals[0]]
    } else {
        return None;
    };
    let table = &f.switches[table.index()];
    Some(outcomes.map(|v| table.cases.iter().find(|(k, _)| *k as u128 == v).map_or(table.default, |c| c.1)))
}

fn expand(f: &mut Function, b: Block, call: Inst, [a, rhs, len]: [Value; 3], uses: &[u32], short: bool) {
    let pos = f.block_insts(b).iter().position(|&i| i == call).unwrap();
    let tie = tie_break(f, &f.block_insts(b)[pos + 1..], f.first_result(call), uses);
    let last = tie.map_or(call, |t| t.select);
    let old = f.first_result(last);
    let after = pos + if tie.is_some() { 3 } else { 1 };
    let targets = ordering_targets(f, &f.block_insts(b)[after..], old, uses);
    let ty = f.value_type(old);
    let tail = f.blocks[b.index()].insts.split_off(after);
    f.blocks[b.index()].insts.truncate(pos);
    let [first, fallback, cont] = [(); 3].map(|_| f.create_block());
    let at = f.layout.iter().position(|&blk| blk == b).unwrap() + 1;
    f.layout.splice(at..at, [first, fallback, cont]);
    f.emit_order.clear();
    f.blocks[cont.index()].insts = tail;
    let result = f.append_block_param(cont, ty);
    let empty = tie.map_or_else(|| emit(f, b, InstData::Iconst { ty: Type::I32, imm: 0 }, Type::I32), |t| t.equal);
    let then_dest = f.block_call(first, &[]);
    let else_dest = f.block_call(cont, &[empty]);
    finish(f, b, InstData::Brif { cond: len, then_dest, else_dest });

    let [x, y] = [a, rhs].map(|addr| {
        let byte = emit(
            f,
            first,
            InstData::Load {
                ty: Type::I8,
                addr,
                offset: 0,
                flags: MemFlags::default(),
            },
            Type::I8,
        );
        emit(
            f,
            first,
            InstData::Unary {
                op: UnaryOp::Uext,
                ty,
                arg: byte,
            },
            ty,
        )
    });
    let (cond, then_dest) = if let Some(targets) = targets {
        let unequal = f.create_block();
        f.layout.insert(at + 1, unequal);
        let less = emit(f, unequal, InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
        let [then_dest, else_dest] = targets.map(|edge| {
            let args: smallvec::SmallVec<[Value; 4]> = f.list(edge.args).iter().copied().collect();
            f.block_call(edge.block, &args)
        });
        finish(f, unequal, InstData::Brif { cond: less, then_dest, else_dest });
        let ne = emit(f, first, InstData::Icmp { cc: IntCC::Ne, args: [x, y] }, Type::I8);
        (ne, f.block_call(unequal, &[]))
    } else {
        let diff = emit(f, first, InstData::Binary { op: BinaryOp::Isub, args: [x, y] }, ty);
        (diff, f.block_call(cont, &[diff]))
    };
    let else_dest = f.block_call(fallback, &[]);
    finish(
        f,
        first,
        InstData::Brif {
            cond,
            then_dest,
            else_dest,
        },
    );

    let (tail_block, raw) = if short {
        let (join, raw) = short_compare(f, fallback, call, [a, rhs, len]);
        (join, Some(raw))
    } else {
        (fallback, None)
    };
    let dest_arg = match (tie, raw) {
        (None, Some(raw)) => raw,
        _ => {
            if let Some(t) = tie {
                match raw {
                    Some(raw) => {
                        let InstData::Unary { arg, .. } = f.inst_mut(t.extend) else { unreachable!() };
                        *arg = raw;
                    }
                    None => f.append_inst(tail_block, call),
                }
                f.append_inst(tail_block, t.extend);
            }
            let (slow_inst, slow_result) = make_single_result_inst(f, *f.inst(last), ty);
            f.append_inst(tail_block, slow_inst);
            copy_loc(f, last, slow_inst);
            slow_result
        }
    };
    let dest = f.block_call(cont, &[dest_arg]);
    finish(f, tail_block, InstData::Jump { dest });
    f.replace_uses(old, result);
}

fn copy_loc(f: &mut Function, from: Inst, to: Inst) {
    if let Some(&loc) = f.locs.get(from.index()) && loc != 0 {
        f.locs.resize(f.insts.len(), 0);
        f.locs[to.index()] = loc;
    }
}

/// Longest prefix [`short_compare`] orders without calling `memcmp`.
const SHORT_MAX: i64 = 16;

/// Orders the `len` (4 to `SHORT_MAX`) byte prefixes that share their first
/// byte without a call: as in `instcombine`'s constant-length `memcmp`, each
/// prefix is read as two big-endian words of 4 or 8 bytes, the second one
/// ending at `len` (overlapping the first: the shared bytes are equal when
/// it decides). Longer prefixes still call `memcmp`. Returns the block that
/// joins both paths and its parameter, which stands for `memcmp`'s result
/// (only its sign is meaningful).
fn short_compare(f: &mut Function, entry: Block, call: Inst, [a, rhs, len]: [Value; 3]) -> (Block, Value) {
    let pty = f.pointer_type();
    let rty = f.value_type(f.first_result(call));
    let [slow, small, le8, w8, w4, order, join] = [(); 7].map(|_| f.create_block());
    let at = f.layout.iter().position(|&blk| blk == entry).unwrap() + 1;
    f.layout.splice(at..at, [small, le8, w8, w4, order, slow, join]);
    let raw = f.append_block_param(join, rty);
    let iconst = |f: &mut Function, b: Block, imm: i64| emit(f, b, InstData::Iconst { ty: pty, imm }, pty);
    let above = |f: &mut Function, b: Block, imm: i64| {
        let k = iconst(f, b, imm);
        emit(f, b, InstData::Icmp { cc: IntCC::Ugt, args: [len, k] }, Type::I8)
    };
    let branch = |f: &mut Function, b: Block, cond: Value, then: Block, other: Block| {
        let then_dest = f.block_call(then, &[]);
        let else_dest = f.block_call(other, &[]);
        finish(f, b, InstData::Brif { cond, then_dest, else_dest });
    };
    let c = above(f, entry, SHORT_MAX);
    branch(f, entry, c, slow, small);
    let c = above(f, small, 8);
    branch(f, small, c, w8, le8);
    // Fewer than 4 bytes: rare enough for keys to leave to `memcmp`.
    let c = above(f, le8, 3);
    branch(f, le8, c, w4, slow);

    let [x, y] = [(); 2].map(|_| f.append_block_param(order, Type::I64));
    for (b, size) in [(w8, 8u32), (w4, 4)] {
        let ty = Type::int(size * 8).unwrap();
        let k = iconst(f, b, size as i64);
        let off = emit(f, b, InstData::Binary { op: BinaryOp::Isub, args: [len, k] }, pty);
        let word = |f: &mut Function, base: Value, at_end: bool| {
            let addr = if at_end { emit(f, b, InstData::Binary { op: BinaryOp::Iadd, args: [base, off] }, pty) } else { base };
            let l = emit(f, b, InstData::Load { ty, addr, offset: 0, flags: MemFlags::default() }, ty);
            emit(f, b, InstData::Unary { op: UnaryOp::Bswap, ty, arg: l }, ty)
        };
        let [x0, y0, x1, y1] = [(a, false), (rhs, false), (a, true), (rhs, true)].map(|(base, end)| word(f, base, end));
        let ne = emit(f, b, InstData::Icmp { cc: IntCC::Ne, args: [x0, y0] }, Type::I8);
        let [mut xs, mut ys] = [[x0, x1], [y0, y1]].map(|[p, q]| emit(f, b, InstData::Select { cond: ne, args: [p, q] }, ty));
        if size < 8 {
            [xs, ys] = [xs, ys].map(|arg| emit(f, b, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }, Type::I64));
        }
        let dest = f.block_call(order, &[xs, ys]);
        finish(f, b, InstData::Jump { dest });
    }
    let gt = emit(f, order, InstData::Icmp { cc: IntCC::Ugt, args: [x, y] }, Type::I8);
    let lt = emit(f, order, InstData::Icmp { cc: IntCC::Ult, args: [x, y] }, Type::I8);
    let [gt, lt] = [gt, lt].map(|arg| emit(f, order, InstData::Unary { op: UnaryOp::Uext, ty: rty, arg }, rty));
    let sign = emit(f, order, InstData::Binary { op: BinaryOp::Isub, args: [gt, lt] }, rty);
    let dest = f.block_call(join, &[sign]);
    finish(f, order, InstData::Jump { dest });

    let (slow_call, slow_raw) = make_single_result_inst(f, *f.inst(call), rty);
    f.append_inst(slow, slow_call);
    copy_loc(f, call, slow_call);
    let dest = f.block_call(join, &[slow_raw]);
    finish(f, slow, InstData::Jump { dest });
    (join, raw)
}
