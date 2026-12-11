//! A slice iterator scanning a field can carry the address of that field.
//! With a stride of 64 and a field at offset 56, for example, the first
//! load of the body becomes `ldr w, [p], #64`. Bias both sides of the
//! end comparison equally; integer equality is preserved even on wrap.
use super::increment;
use crate::util::{const_data, edge, edge_mut, incoming_edges, inst_blocks, make_single_result_inst, use_counts};
use whizzler_ir::*;
use rustc_hash::FxHashMap;

struct Cursor {
    header: Block,
    param: Value,
    param_index: usize,
    next: Value,
    cmp: Inst,
    end: Value,
    bias: i32,
}

/// Check the cheap local shape before computing use lists or incoming edges.
fn cursor(f: &Function, header: Block) -> Option<Cursor> {
    let [cmp, branch] = *f.block_insts(header) else {
        return None;
    };
    let InstData::Icmp { cc, args } = *f.inst(cmp) else {
        return None;
    };
    let InstData::Brif {
        cond,
        then_dest,
        else_dest,
    } = *f.inst(branch)
    else {
        return None;
    };
    if cond != f.first_result(cmp) {
        return None;
    }
    let body = match cc {
        IntCC::Eq => else_dest.block,
        IntCC::Ne => then_dest.block,
        _ => return None,
    };
    let mut it = f
        .block_insts(body)
        .iter()
        .copied()
        .filter(|&i| !matches!(f.inst(i), InstData::Iconst { .. }));
    let inc = it.next()?;
    if !matches!(
        f.inst(inc),
        InstData::Binary {
            op: BinaryOp::Iadd,
            ..
        }
    ) {
        return None;
    }
    let next = f.first_result(inc);
    let (param, stride) = increment(f, next)?;
    let ValueDef::Param(h, idx) = f.value_def(param) else {
        return None;
    };
    if h != header || f.value_type(param) != f.pointer_type() || !(2..=255).contains(&stride) {
        return None;
    }
    let InstData::Load { addr, offset, .. } = *f.inst(it.next()?) else {
        return None;
    };
    let bias = (stride as i32).checked_add(offset)?;
    if addr != next || offset >= 0 || bias <= 0 {
        return None;
    }
    let end = if args[0] == param {
        args[1]
    } else if args[1] == param {
        args[0]
    } else {
        return None;
    };
    Some(Cursor {
        header,
        param: f.resolve(param),
        param_index: idx as usize,
        next,
        cmp,
        end,
        bias,
    })
}

pub(crate) fn run(f: &mut Function, _cx: &crate::PassCtx) -> bool {
    let candidates: Vec<_> = f.layout.iter().filter_map(|&h| cursor(f, h)).collect();
    if candidates.is_empty() {
        return false;
    }
    let incoming = incoming_edges(f);
    let blocks = inst_blocks(f);
    let counts = use_counts(f);
    // Index only prospective increments. Multiple candidates still need one
    // walk of the function. Reject unresolved aliases conservatively.
    let mut users: FxHashMap<_, Vec<_>> = candidates.iter().map(|c| (c.next, Vec::new())).collect();
    for (b, i) in f.layout_insts() {
        f.for_each_arg(i, |v| {
            if let Some(uses) = users.get_mut(&v) {
                uses.push((b, i));
            }
        });
    }
    for c in candidates {
        // The cursor itself is only incremented and tested. On every
        // backedge the header must receive precisely this increment.
        if counts[c.param.index()] != 2 {
            continue;
        }
        let mut edges = incoming[c.header.index()]
            .iter()
            .copied()
            .filter(|&(t, e)| f.list(edge(f, t, e as usize).args)[c.param_index] != c.next);
        let (Some((enter, e)), None) = (edges.next(), edges.next()) else {
            continue;
        };
        if incoming[c.header.index()].len() < 2 || !matches!(f.inst(enter), InstData::Jump { .. }) {
            continue;
        }
        let pre = blocks[enter.index()];
        if !f
            .value_inst(c.end)
            .is_some_and(|i| blocks[i.index()] == pre)
        {
            continue;
        }
        // Preserve every observation of next: fold the compensation into
        // existing address offsets and additions. Reject pointer escapes.
        let mut edits = Vec::new();
        let mut ok = true;
        let uses = &users[&c.next];
        if uses.len() != counts[c.next.index()] as usize {
            continue;
        }
        let mut prev = None;
        for &(b, i) in uses {
            if prev == Some(i) {
                continue;
            }
            prev = Some(i);
            match *f.inst(i) {
                InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. }
                    if addr == c.next
                        && offset.checked_sub(c.bias).is_some()
                        && !matches!(f.inst(i), InstData::Store { value, .. } if *value == c.next) =>
                {
                    edits.push((b, i))
                }
                InstData::Binary {
                    op: BinaryOp::Iadd,
                    args: [a, k],
                } if a == c.next && f.iconst_value(k).is_some() => edits.push((b, i)),
                InstData::Jump { .. }
                | InstData::Brif { .. }
                | InstData::Switch { .. }
                | InstData::Invoke { .. } => {
                    if matches!(f.inst(i), InstData::Brif { cond, .. } if *cond == c.next)
                        || matches!(f.inst(i), InstData::Switch { arg, .. } if *arg == c.next)
                    {
                        ok = false;
                    }
                    f.for_each_dest(i, |dest| {
                        for (n, &v) in f.list(dest.args).iter().enumerate() {
                            if v == c.next && (dest.block != c.header || n != c.param_index) {
                                ok = false;
                            }
                        }
                    });
                }
                _ => ok = false,
            }
            if !ok {
                break;
            }
        }
        if !ok {
            continue;
        }
        let orig = edge(f, enter, e as usize);
        let mut args = f.list(orig.args).to_vec();
        // With 32-bit addresses the sums wrap modulo 2^32 on both sides of
        // the comparison alike, as do the access offsets.
        let pty = f.pointer_type();
        let (ki, k) = make_single_result_inst(f, const_data(pty, i64::from(c.bias) as u64 as u128).unwrap(), pty);
        let plus = |x| InstData::Binary {
            op: BinaryOp::Iadd,
            args: [x, k],
        };
        let (si, start) = make_single_result_inst(f, plus(args[c.param_index]), pty);
        let (ei, end) = make_single_result_inst(f, plus(c.end), pty);
        let pos = f.end_insert_pos(pre);
        f.blocks[pre.index()].insts.splice(pos..pos, [ki, si, ei]);
        args[c.param_index] = start;
        let list = f.make_list(&args);
        edge_mut(f, enter, e as usize).args = list;
        f.map_args(c.cmp, |v| if v == c.end { end } else { v });
        for (b, i) in edits {
            match *f.inst(i) {
                InstData::Binary { args: [_, old], .. } => {
                    let imm = f.iconst_value(old).unwrap().wrapping_sub(i64::from(c.bias));
                    let (ki, k) = make_single_result_inst(f, const_data(pty, imm as u64 as u128).unwrap(), pty);
                    let pos = f.block_insts(b).iter().position(|&j| j == i).unwrap();
                    f.blocks[b.index()].insts.insert(pos, ki);
                    f.map_args(i, |v| if v == old { k } else { v });
                }
                _ => match &mut f.insts[i.index()] {
                    InstData::Load { offset, .. } | InstData::Store { offset, .. } => {
                        *offset -= c.bias
                    }
                    _ => unreachable!(),
                },
            }
        }
        return true;
    }
    false
}
