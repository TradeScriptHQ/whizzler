//! Jump threading on block parameters.
//!
//! ```text
//! p1: jump b(1, x)            p1: jump some(x)
//! p2: jump b(0, 0)     =>     p2: jump none
//! b(tag, v): switch tag [0: none, 1: some]     (b removed if all edges thread)
//! some: use(v)                some(v'): use(v')
//! ```
//! This is the shape of an inlined `Iterator::next()` returning an `Option`
//! that the caller immediately matches on.
//!
//! A block `b` qualifies when its non-terminator instructions are pure and
//! used only inside `b`, its branch condition is known on an incoming
//! edge after substituting that edge's arguments, it is not
//! a loop header, and every use of its params outside `b` lies in the
//! dominator subtree of a successor whose only predecessor is `b`, or of a
//! threaded successor whose other predecessors lie under such a successor
//! that takes no threaded edge (they pass `b`'s params as well). Such a
//! successor receives new params carrying `b`'s params, so dominance is
//! preserved. One block is threaded per round (analyses are recomputed);
//! rounds are bounded.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::fold;
use crate::util::*;

#[derive(Default)]
struct ThreadScratch {
    use_block: Vec<u32>,
    incoming: IncomingEdges,
    uses: Vec<u32>,
    lpos: Vec<u32>,
}

thread_local! {
    static THREAD_SCRATCH: std::cell::RefCell<ThreadScratch> = std::cell::RefCell::new(ThreadScratch::default());
}

fn recycle_scratch(scratch: ThreadScratch) {
    if scratch.use_block.capacity() <= 1 << 16
        && scratch.incoming.capacity() <= 1 << 16
        && scratch.uses.capacity() <= 1 << 16
        && scratch.lpos.capacity() <= 1 << 16
    {
        let _ = THREAD_SCRATCH.try_with(|s| *s.borrow_mut() = scratch);
    }
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    // Every rewrite needs a distinct source and destination block.
    if f.layout.len() < 2 {
        return false;
    }
    let entry = f.entry_block();
    let has_params = f.layout.iter().any(|&b| Some(b) != entry && !f.blocks[b.index()].params.is_empty());
    let a = if has_params { branch_tail_dup(f) } else { false };
    let b = eq_thread(f);
    let c = merge_range_checks(f) | bit_tests(f);
    let (d, e) = if has_params || a || b || c {
        let has_p = f.layout.iter().any(|&blk| Some(blk) != f.entry_block() && !f.blocks[blk.index()].params.is_empty());
        if has_p {
            let d = fold_param_compares(f) | sink_ord_compares(f) | sink_param_truncs(f);
            let e = jump_thread(f);
            (d, e)
        } else {
            (false, false)
        }
    } else {
        (false, false)
    };
    // Threading a `None` edge past a niche test leaves tests of one value in
    // a row (`x != '\''` then `x == '='`).
    if e {
        if crate::cfg_simplify::remove_trivial_params(f) {
            f.resolve_all_aliases();
        }
        merge_range_checks(f);
    }
    if a | b | c | d | e {
        fold_constants(f);
    }
    let g = ord_switch_dup(f);
    a | b | c | d | e | g
}

/// A block that holds nothing but a `switch` on its only param is taken
/// apart for the predecessors that pass it a three-way comparison (an
/// `Ordering`, see `instcombine::match_three_way_cmp`): they compare and branch.
///
/// ```text
/// a:    o1 = (x > y) - (x < y)              a:    brif (x != y), a2, b
///       brif (x != y), j(o1), b             a2:   brif (x < y), less, greater
/// b:    o2 = (z > w) - (z < w)        =>    b:    brif (z == w), equal, b2
///       jump j(o2)                          b2:   brif (z < w), less, greater
/// j(o): switch o [-1: less, 0: equal, 1: greater]
/// ```
/// `(a, b).cmp(&(c, d))` followed by a `match` on the result, the search
/// of a B-tree node with a two-field key: the `Ordering` was made from the
/// flags on each way in (`cset`, `csinv`), then extended and tested twice.
/// A predecessor that got there because the two values differ skips the
/// test for equality. A block that branches on the param being Equal and
/// leads to such a switch (`a.cmp(b).then_with(|| c.cmp(d))`: the next
/// field's compare, or the `match`) counts as one switch with it. The param has no other use, and the targets
/// receive what the switch passed them: values that dominate its block,
/// hence the predecessors too.
pub fn ord_switch_dup(f: &mut Function) -> bool {
    let entry = f.entry_block();
    if !f.layout.iter().any(|&j| Some(j) != entry && f.block_params(j).len() == 1 && f.block_insts(j).len() == 1) {
        return false;
    }
    let mut sc = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut has_incoming = false;
    let mut home: Option<Vec<Block>> = None;
    // Of the function as it was on entry: a param's own uses do not change.
    let mut has_uses = false;
    let mut changed = false;
    for j in f.layout.clone() {
        if Some(j) == entry || f.block_params(j).len() != 1 || f.block_insts(j).len() != 1 {
            continue;
        }
        let p = f.block_params(j)[0];
        // The cases of the switch, its default, and the uses of the param
        // that it accounts for.
        let (cases, default, own_uses): (SmallVec<[(u64, BlockCall); 4]>, BlockCall, u32) = match *f.inst(f.block_insts(j)[0]) {
            InstData::Switch { arg, table } if f.resolve(arg) == p => {
                let t = &f.switches[table.index()];
                (t.cases.iter().copied().collect(), t.default, 1)
            }
            // `brif p, k, equal` with `k: switch p [..]`, entered only from
            // here (`a.cmp(b).then_with(..)` matched on: Equal goes on to
            // the next field, the rest to the `match`): one switch, whose
            // case 0 is the branch's other side.
            InstData::Brif { cond, then_dest, else_dest } if f.resolve(cond) == p && then_dest.args.is_empty() => {
                let k = then_dest.block;
                if k == j || Some(k) == entry || !f.block_params(k).is_empty() || f.block_insts(k).len() != 1 {
                    continue;
                }
                let InstData::Switch { arg, table } = *f.inst(f.block_insts(k)[0]) else { continue };
                if f.resolve(arg) != p {
                    continue;
                }
                if !has_incoming {
                    incoming_edges_into(f, &mut sc.incoming);
                    has_incoming = true;
                }
                if sc.incoming[k.index()].len() != 1 {
                    continue;
                }
                let t = &f.switches[table.index()];
                let mut cases: SmallVec<[(u64, BlockCall); 4]> = t.cases.iter().copied().filter(|c| c.0 != 0).collect();
                cases.push((0, else_dest));
                (cases, t.default, 2)
            }
            _ => continue,
        };
        // The param is only switched on (a target that read it, or was
        // passed it, would be left without it by a predecessor that goes
        // straight there), and a few predecessors share the switch (each
        // gets up to two compares of its own).
        if cases.len() > 3 {
            continue;
        }
        if !has_uses {
            use_counts_into(f, &mut sc.uses);
            has_uses = true;
        }
        if sc.uses[p.index()] != own_uses {
            continue;
        }
        if !has_incoming {
            incoming_edges_into(f, &mut sc.incoming);
            has_incoming = true;
        }
        let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&sc.incoming[j.index()]);
        if edges.is_empty() || edges.len() > 4 {
            continue;
        }
        for &(pt, e) in &edges {
            let here = edge(f, pt, e as usize);
            if here.block != j {
                continue;
            }
            let a = f.resolve(f.list(here.args)[0]);
            let Some((x, y, signed, vals)) = crate::instcombine::match_three_way_cmp(f, a, 0) else { continue };
            if f.value_type(a) != f.value_type(p) {
                continue;
            }
            let target = |bits: u128| cases.iter().find(|c| c.0 as u128 == bits).map_or(default, |c| c.1);
            let (less, equal, greater) = (target(vals[0]), target(vals[1]), target(vals[2]));
            // Did this edge already ask whether the two are equal?
            let known_ne = match *f.inst(pt) {
                InstData::Brif { cond, .. } => match f.value_inst_data(cond) {
                    Some(&InstData::Icmp { cc, args: [c, d] }) => {
                        let (c, d) = (f.resolve(c), f.resolve(d));
                        ((c, d) == (x, y) || (c, d) == (y, x)) && ((cc == IntCC::Ne && e == 0) || (cc == IntCC::Eq && e == 1))
                    }
                    _ => false,
                },
                _ => false,
            };
            let call = |f: &mut Function, bc: BlockCall| {
                let vals: SmallVec<[Value; 4]> = f.list(bc.args).iter().copied().collect();
                f.block_call(bc.block, &vals)
            };
            let cold = f.blocks[j.index()].cold;
            let mut new: SmallVec<[Block; 2]> = SmallVec::new();
            // Where the two differ: one target for both ways (`a == b`
            // was all the `match` asked), or a second compare.
            let differ = if less.block == greater.block && f.list(less.args) == f.list(greater.args) {
                call(f, less)
            } else {
                let b2 = f.create_block();
                f.blocks[b2.index()].cold = cold;
                let (ci, cv) = make_single_result_inst(f, InstData::Icmp { cc: if signed { IntCC::Slt } else { IntCC::Ult }, args: [x, y] }, Type::I8);
                f.append_inst(b2, ci);
                let (l, g) = (call(f, less), call(f, greater));
                let br = f.make_inst(InstData::Brif { cond: cv, then_dest: l, else_dest: g }, &[]);
                f.append_inst(b2, br);
                new.push(b2);
                f.block_call(b2, &[])
            };
            let first = if known_ne {
                differ
            } else {
                let b1 = f.create_block();
                f.blocks[b1.index()].cold = cold;
                let (ci, cv) = make_single_result_inst(f, InstData::Icmp { cc: IntCC::Eq, args: [x, y] }, Type::I8);
                f.append_inst(b1, ci);
                let q = call(f, equal);
                let br = f.make_inst(InstData::Brif { cond: cv, then_dest: q, else_dest: differ }, &[]);
                f.append_inst(b1, br);
                new.insert(0, b1);
                f.block_call(b1, &[])
            };
            *edge_mut(f, pt, e as usize) = first;
            let pb = home.get_or_insert_with(|| crate::util::inst_blocks(f)).get(pt.index()).copied().unwrap_or(j);
            let at = f.layout.iter().position(|&b| b == pb).map_or(f.layout.len(), |k| k + 1);
            f.layout.splice(at..at, new);
            changed = true;
        }
        if changed {
            // The edges of the targets changed.
            has_incoming = false;
        }
    }
    recycle_scratch(sc);
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// Folds the operations whose operands are all constants. A block that
/// threading duplicates for one way in, or leaves with one, has the
/// constants of that edge for params (the counter of each copy of an
/// unrolled loop body), and no
/// `instcombine` runs after the last `jump_thread`: `i == 9` with `i = 3`
/// would otherwise be computed at run time, from constants kept in
/// registers.
fn fold_constants(f: &mut Function) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            let get = |f: &Function, v: Value| const_of(f, f.resolve(v));
            let folded = match *f.inst(i) {
                InstData::Unary { op, ty, arg } => get(f, arg).and_then(|(at, x)| Some((ty, fold::unary(op, at, ty, x)?))),
                InstData::Binary { op, args: [x, y] } => match (get(f, x), get(f, y)) {
                    (Some((ty, a)), Some((_, c))) => {
                        let rty = f.value_type(f.first_result(i));
                        if rty == ty { fold::binary(op, ty, a, c).map(|r| (ty, r)) } else { None }
                    }
                    _ => None,
                },
                InstData::Icmp { cc, args: [x, y] } => match (get(f, x), get(f, y)) {
                    (Some((ty, a)), Some((_, c))) if ty.is_int() => Some((Type::I8, fold::icmp(cc, ty, a, c) as u128)),
                    _ => None,
                },
                _ => None,
            };
            if let Some((ty, bits)) = folded
                && f.value_type(f.first_result(i)) == ty
                && let Some(d) = const_data(ty, bits)
            {
                f.insts[i.index()] = d;
                changed = true;
            }
        }
    }
    changed
}

/// Threading on dominating branches.
///
/// ```text
/// a: brif c, t, e             (t and e entered only from a)
/// ..                          p is below t: c is true there
/// p: jump j            =>     p: jump x
/// j: brif c, x, y             j: brif c, x, y      (for the other preds)
/// ```
/// `j` holds nothing but a `brif` on a condition computed above it. A
/// predecessor that lies below one side of an earlier `brif` on the same
/// condition knows the outcome and goes to that successor directly, and on
/// through further such blocks. Chains of inlined calls that each start by
/// testing the same thing (syn's `peek`s of one cursor) skip the tests of
/// the next call this way.
pub fn fact_thread(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let nb = f.blocks.len();
    let mut test: Vec<Option<(Value, BlockCall, BlockCall)>> = vec![None; nb];
    let mut any = false;
    for &b in &f.layout {
        if b == entry || !f.block_params(b).is_empty() || f.block_insts(b).len() != 1 {
            continue;
        }
        if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.block_insts(b)[0])
            && then_dest.block != else_dest.block
        {
            test[b.index()] = Some((f.resolve(cond), then_dest, else_dest));
            any = true;
        }
    }
    if !any {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dom_tree());
    // The condition known on entry to a block: it has one incoming edge, a
    // side of a `brif`.
    let mut fact: Vec<Option<(Value, bool)>> = vec![None; nb];
    for &p in &f.layout {
        let Some(t) = f.terminator(p) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        for (d, truth) in [(then_dest, true), (else_dest, false)] {
            if cfg.preds(d.block) == [p] {
                fact[d.block.index()] = Some((f.resolve(cond), truth));
            }
        }
    }
    let known = |p: Block, c: Value| -> Option<bool> {
        let mut d = p;
        for _ in 0..64 {
            if let Some((c2, t)) = fact[d.index()]
                && c2 == c
            {
                return Some(t);
            }
            d = dt.idom(d)?;
        }
        None
    };
    let mut edits: Vec<(Inst, usize, BlockCall)> = Vec::new();
    for &j in &f.layout {
        if test[j.index()].is_none() || !dt.is_reachable(j) {
            continue;
        }
        let mut done: SmallVec<[Block; 4]> = SmallVec::new();
        for &p in cfg.preds(j) {
            if p == j || done.contains(&p) || !dt.is_reachable(p) {
                continue;
            }
            done.push(p);
            let mut target: Option<BlockCall> = None;
            let mut cur = j;
            for _ in 0..64 {
                let Some((c, t, e)) = test[cur.index()] else { break };
                let Some(k) = known(p, c) else { break };
                let d = if k { t } else { e };
                target = Some(d);
                if !d.args.is_empty() || d.block == cur || d.block == j {
                    break;
                }
                cur = d.block;
            }
            let Some(d) = target else { continue };
            let Some(pt) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, pt) {
                if edge(f, pt, e).block == j {
                    edits.push((pt, e, d));
                }
            }
        }
    }
    if edits.is_empty() {
        return false;
    }
    for (pt, e, d) in edits {
        let vals: SmallVec<[Value; 4]> = f.list(d.args).iter().copied().collect();
        let bc = f.block_call(d.block, &vals);
        *edge_mut(f, pt, e) = bc;
    }
    remove_unreachable_blocks(f);
    true
}

/// `trunc p` where `p` is a block param used only there and some incoming
/// argument is a constant or assembled from pieces (`lo | hi << 32`, an
/// `Option<(Punct, Cursor)>` whose `None` writes only the niche half): the
/// param takes the narrow type and the trunc moves to the incoming edges,
/// where instcombine folds it to the low piece. The param then carries a
/// constant on the `None` edge, which jump threading needs.
pub fn sink_param_truncs(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut changed = false;
    let mut sc: Option<ThreadScratch> = None;
    let mut has_incoming = false;
    let mut has_uses = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if Some(b) == entry || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        for pos in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[pos];
            let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = *f.inst(i) else { continue };
            let p = f.resolve(arg);
            let ValueDef::Param(pb, pi) = f.values[p.index()].def else { continue };
            if pb != b || !ty.is_int() {
                continue;
            }
            let s = sc.get_or_insert_with(|| THREAD_SCRATCH.try_with(|x| std::mem::take(&mut *x.borrow_mut())).unwrap_or_default());
            if !has_uses {
                use_counts_into(f, &mut s.uses);
                has_uses = true;
            }
            if s.uses[p.index()] != 1 {
                continue;
            }
            // These rewrites change edge arguments but preserve terminators and targets.
            if !has_incoming {
                incoming_edges_with_args_into(f, &mut s.incoming);
                has_incoming = true;
            }
            let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&s.incoming[b.index()]);
            let folds = |f: &Function, a: Value| {
                iconst_of(f, a).is_some()
                    || matches!(
                        f.value_inst_data(a),
                        Some(
                            InstData::Binary { op: BinaryOp::Bor | BinaryOp::Band, .. }
                                | InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, .. }
                        )
                    )
            };
            let arg_of = |f: &Function, t: Inst, e: u32| f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
            if edges.is_empty() || !edges.iter().all(|&(t, e)| folds(f, arg_of(f, t, e))) {
                continue;
            }
            let np = f.append_block_param(b, ty);
            let home = inst_blocks(f);
            for &(t, e) in &edges {
                let a = arg_of(f, t, e);
                let pblk = home[t.index()];
                let (ti, tv) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Trunc, ty, arg: a }, ty);
                // An unwind edge needs its argument before the invoking
                // call; a normal edge may compute it after the call.
                let pos = if e == 1 && matches!(f.inst(t), InstData::Invoke { .. }) {
                    f.end_insert_pos(pblk)
                } else {
                    f.blocks[pblk.index()].insts.len() - 1
                };
                f.blocks[pblk.index()].insts.insert(pos, ti);
                append_edge_args(f, t, e as usize, &[tv]);
            }
            replace_param_use(f, b, pi, i, np, &edges);
            changed = true;
            has_uses = false;
            break;
        }
    }
    if let Some(s) = sc {
        recycle_scratch(s);
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// `icmp cc p, k` where `p` is a block param used only there and every
/// incoming argument is a three-way comparison (an `Ordering`, see
/// `instcombine::match_three_way_cmp`) or a constant: the compare moves to the incoming
/// edges (an i8 param instead), where instcombine folds it to a compare of
/// the operands. Lexicographic `cmp` chains (tuples, derived `Ord`) merge
/// their `Ordering`s before testing them.
pub fn sink_ord_compares(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut changed = false;
    let mut sc: Option<ThreadScratch> = None;
    let mut has_incoming = false;
    // Of the function as it was on entry: the first compare of a param
    // with a constant asks, and nothing is rewritten before one passed.
    let mut has_uses = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if Some(b) == entry || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        for pos in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[pos];
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(i) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let (p, cc, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                (None, Some((_, k))) => (x, cc, k),
                (Some((_, k)), None) => (y, cc.swap(), k),
                _ => continue,
            };
            let ValueDef::Param(pb, pi) = f.values[p.index()].def else { continue };
            if pb != b {
                continue;
            }
            let s = sc.get_or_insert_with(|| THREAD_SCRATCH.try_with(|x| std::mem::take(&mut *x.borrow_mut())).unwrap_or_default());
            if !has_uses {
                use_counts_into(f, &mut s.uses);
                has_uses = true;
            }
            if s.uses[p.index()] != 1 {
                continue;
            }
            // These rewrites change edge arguments but preserve terminators and targets.
            if !has_incoming {
                incoming_edges_with_args_into(f, &mut s.incoming);
                has_incoming = true;
            }
            let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&s.incoming[b.index()]);
            if edges.is_empty() {
                continue;
            }
            let ok = edges.iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                iconst_of(f, a).is_some() || crate::instcombine::match_three_way_cmp(f, a, 0).is_some()
            });
            if !ok {
                continue;
            }
            let np = f.append_block_param(b, Type::I8);
            let kty = f.value_type(p);
            for &(t, e) in &edges {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                // On an unwind edge the compare must precede the call,
                // not just the predecessor's terminator.
                let pblk = f.layout.iter().copied().find(|&bb| f.terminator(bb) == Some(t)).unwrap();
                let (ki, kv) = make_const(f, kty, k).unwrap();
                let (ci, cv) = make_single_result_inst(f, InstData::Icmp { cc, args: [a, kv] }, Type::I8);
                let pos = if e == 1 && matches!(f.inst(t), InstData::Invoke { .. }) {
                    f.end_insert_pos(pblk)
                } else {
                    f.blocks[pblk.index()].insts.len() - 1
                };
                f.blocks[pblk.index()].insts.insert(pos, ki);
                f.blocks[pblk.index()].insts.insert(pos + 1, ci);
                append_edge_args(f, t, e as usize, &[cv]);
            }
            replace_param_use(f, b, pi, i, np, &edges);
            changed = true;
            break;
        }
    }
    if let Some(s) = sc {
        recycle_scratch(s);
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// The result of the sunk instruction now arrives as the new parameter.
fn replace_param_use(f: &mut Function, b: Block, pi: u16, i: Inst, np: Value, edges: &[(Inst, u32)]) {
    f.replace_uses(f.first_result(i), np);
    f.blocks[b.index()].insts.retain(|&x| x != i);
    let mut keep = vec![true; f.block_params(b).len()];
    keep[pi as usize] = false;
    remove_block_params(f, b, &keep, edges);
}

/// `icmp cc p, k` on a block param `p` whose every incoming argument decides
/// the compare the same way (by its constant value or its range) becomes
/// that constant: `p` is a decoded `char` or the `None` niche, and every edge
/// passes a decoded value.
pub fn fold_param_compares(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut sc: Option<ThreadScratch> = None;
    let mut has_incoming = false;
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if Some(b) == entry || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let ins = f.blocks[b.index()].insts[idx];
            idx += 1;
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(ins) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let (p, cc, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                (None, Some((_, k))) => (x, cc, k),
                (Some((_, k)), None) => (y, cc.swap(), k),
                _ => continue,
            };
            let ValueDef::Param(pb, pi) = f.values[p.index()].def else { continue };
            if pb != b {
                continue;
            }
            let ty = f.value_type(p);
            let s = sc.get_or_insert_with(|| THREAD_SCRATCH.try_with(|x| std::mem::take(&mut *x.borrow_mut())).unwrap_or_default());
            if !has_incoming {
                incoming_edges_with_args_into(f, &mut s.incoming);
                has_incoming = true;
            }
            let inc = &s.incoming;
            let mut res: Option<bool> = None;
            let mut ok = !inc[b.index()].is_empty();
            for &(t, e) in &inc[b.index()] {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                let r = match iconst_of(f, a) {
                    Some((_, c)) => Some(fold::icmp(cc, ty, c, k)),
                    None => icmp_by_range(f, b, &[], a, cc, k, ty),
                };
                match (r, res) {
                    (Some(r), None) => res = Some(r),
                    (Some(r), Some(q)) if r == q => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            let (true, Some(r)) = (ok, res) else { continue };
            let Some((ci, cv)) = make_const(f, Type::I8, r as u128) else { continue };
            let old = f.first_result(ins);
            f.blocks[b.index()].insts[idx - 1] = ci;
            f.replace_uses(old, cv);
            changed = true;
        }
    }
    if let Some(s) = sc {
        recycle_scratch(s);
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// The values of `x` for which `icmp cc x, k` is `want`, as an interval
/// `[lo, hi]` in the signed or unsigned order (`signed`), if it is one.
fn cond_code_range(cc: IntCC, k: u128, ty: Type, want: bool) -> Option<(bool, u128, u128)> {
    let cc = if want { cc } else { cc.inverse() };
    let umax = mask(ty, u128::MAX);
    let (smin, smax) = (fold::signed_min_bits(ty), fold::signed_max_bits(ty));
    Some(match cc {
        IntCC::Uge => (false, k, umax),
        IntCC::Ugt if k < umax => (false, k + 1, umax),
        IntCC::Ule => (false, 0, k),
        IntCC::Ult if k > 0 => (false, 0, k - 1),
        IntCC::Sge => (true, k, smax),
        IntCC::Sgt if k != smax => (true, mask(ty, k.wrapping_add(1)), smax),
        IntCC::Sle => (true, smin, k),
        IntCC::Slt if k != smin => (true, smin, mask(ty, k.wrapping_sub(1))),
        IntCC::Eq => (false, k, k),
        // All but an end of the range (a niche: `Option<char>`'s `None`).
        IntCC::Ne if k == umax => (false, 0, umax - 1),
        IntCC::Ne if k == 0 => (false, 1, umax),
        _ => return None,
    })
}

/// `x >= a` then `x <= b` (any order, either polarity, signed or not) with
/// a shared failure target becomes one test `(x - lo) ule (hi - lo)`:
/// ```text
/// a: brif (x uge 48), b, fail        a: d = isub x, 48
/// b: brif (x ule 55), ok, fail   =>     brif (d ule 7), ok, fail
/// ```
pub fn merge_range_checks(f: &mut Function) -> bool {
    // A merged test can merge with the one above it: a few rounds.
    let mut changed = false;
    for _ in 0..4 {
        if !merge_range_checks_once(f) {
            break;
        }
        changed = true;
    }
    changed
}

fn merge_range_checks_once(f: &mut Function) -> bool {
    let test = |f: &Function, c: Value| -> Option<(Value, IntCC, u128)> {
        let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(c)? else { return None };
        match (iconst_of(f, a), iconst_of(f, b)) {
            (None, Some((_, k))) => Some((f.resolve(a), cc, k)),
            (Some((_, k)), None) => Some((f.resolve(b), cc.swap(), k)),
            _ => None,
        }
    };
    let mut changed = false;
    // Both analyses describe the original graph. Initialize each at its first
    // qualifying pair, before the first edit, and reuse it for the round.
    let mut ana = None;
    let mut dead: Vec<Block> = Vec::new();
    // Replaced conditions, with the block that tested them.
    let mut stale: Vec<(Block, Value)> = Vec::new();
    // Values used outside the block that defines them.
    let mut outside = None;
    for bi in 0..f.layout.len() {
        let a = f.layout[bi];
        if dead.contains(&a) {
            continue;
        }
        let Some(ta) = f.terminator(a) else { continue };
        let InstData::Brif { cond: ca, then_dest: at, else_dest: ae } = *f.inst(ta) else { continue };
        let Some((x, cca, ka)) = test(f, ca) else { continue };
        let ty = f.value_type(x);
        if !ty.is_int() || ty.bits() > 64 {
            continue;
        }
        for (to_b, fail_a, b_on_true) in [(at, ae, true), (ae, at, false)] {
            let b = to_b.block;
            if b == a || !to_b.args.is_empty() || dead.contains(&b) || !f.block_params(b).is_empty() {
                continue;
            }
            let ins = f.block_insts(b);
            let Some(&tb) = ins.last() else { continue };
            let InstData::Brif { cond: cb, then_dest: bt, else_dest: be } = *f.inst(tb) else { continue };
            let Some((xb, ccb, kb)) = test(f, cb) else { continue };
            if xb != x {
                continue;
            }
            let cfg = &ana.get_or_insert_with(|| crate::util::analyses(f)).cfg;
            if cfg.preds(b) != [a] {
                continue;
            }
            if !ins.iter().all(|&i| i == tb || matches!(f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. })) {
                continue;
            }
            let local: SmallVec<[Value; 4]> = ins.iter().flat_map(|&i| f.inst_results(i)).collect();
            for (ok, fail_b, ok_on_true) in [(bt, be, true), (be, bt, false)] {
                let same_fail = fail_b.block == fail_a.block && f.list(fail_b.args) == f.list(fail_a.args);
                if !same_fail || f.list(ok.args).iter().any(|v| local.contains(&f.resolve(*v))) {
                    continue;
                }
                // Any value of b other than the branch must be unused elsewhere.
                let Some((sb, lb, hb)) = cond_code_range(ccb, kb, ty, ok_on_true) else { continue };
                let (sa, la, ha) = match cond_code_range(cca, ka, ty, b_on_true) {
                    Some(r) => r,
                    // b accepts one value and a lets it through (`x != '\''`
                    // then `x == '='`): a adds nothing.
                    None if lb == hb && fold::icmp(cca, ty, lb, ka) == b_on_true => (sb, lb, hb),
                    None => continue,
                };
                if sa != sb {
                    continue;
                }
                let key = |v: u128| if sa { v ^ fold::signed_min_bits(ty) } else { v };
                let (lo, hi) = if key(la) >= key(lb) { (la, None) } else { (lb, None::<()>) };
                let hi_v = if key(ha) <= key(hb) { ha } else { hb };
                let _ = hi;
                if key(lo) > key(hi_v) {
                    continue;
                }
                let used = outside.get_or_insert_with(|| used_outside(f).set);
                if local.iter().any(|v| used.contains(v.index())) {
                    continue;
                }
                let span = mask(ty, hi_v.wrapping_sub(lo));
                // Rewrite a's branch: d = x - lo; brif (d ule span), ok, fail
                // (x == lo for a single value).
                let (ki, kv) = make_const(f, ty, lo).unwrap();
                let pos = f.blocks[a.index()].insts.len() - 1;
                let qv = if span == 0 {
                    let (qi, qv) = make_single_result_inst(f, InstData::Icmp { cc: IntCC::Eq, args: [x, kv] }, Type::I8);
                    for (k, i) in [ki, qi].into_iter().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, i);
                    }
                    qv
                } else {
                    let (di, dv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Isub, args: [x, kv] }, ty);
                    let (si, sv) = make_const(f, ty, span).unwrap();
                    let (qi, qv) = make_single_result_inst(f, InstData::Icmp { cc: IntCC::Ule, args: [dv, sv] }, Type::I8);
                    for (k, i) in [ki, di, si, qi].into_iter().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, i);
                    }
                    qv
                };
                let okv: SmallVec<[Value; 4]> = f.list(ok.args).iter().copied().collect();
                let failv: SmallVec<[Value; 4]> = f.list(fail_a.args).iter().copied().collect();
                let okc = f.block_call(ok.block, &okv);
                let failc = f.block_call(fail_a.block, &failv);
                f.insts[ta.index()] = InstData::Brif { cond: qv, then_dest: okc, else_dest: failc };
                stale.push((a, f.resolve(ca)));
                dead.push(b);
                changed = true;
                break;
            }
            if changed && dead.last() == Some(&b) {
                break;
            }
        }
    }
    if changed {
        remove_unreachable_blocks(f);
        // The old compares are usually dead now.
        let uses = use_counts(f);
        for (a, c) in stale {
            if uses[c.index()] == 0
                && let Some(i) = f.value_inst(c)
            {
                f.blocks[a.index()].insts.retain(|&x| x != i);
            }
        }
    }
    changed
}

/// The values `[lo, hi]` (unsigned, `hi < 64`) of `x` for which `cond` is
/// true: `x == k`, `x ule k`, `x ult k`, `(x - lo) ule span`.
fn small_set(f: &Function, cond: Value) -> Option<(Value, u128, u128)> {
    let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(cond)? else { return None };
    let (_, k) = iconst_of(f, b)?;
    let a = f.resolve(a);
    let ty = f.value_type(a);
    if !ty.is_int() || ty.bits() > 64 {
        return None;
    }
    let (x, lo, hi) = match cc {
        IntCC::Eq => (a, k, k),
        IntCC::Ule | IntCC::Ult => {
            let hi = if cc == IntCC::Ule { k } else { k.checked_sub(1)? };
            match f.value_inst_data(a) {
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, d] }) if iconst_of(f, d).is_some() => {
                    let lo = mask(ty, iconst_of(f, d)?.1.wrapping_neg());
                    (f.resolve(x), lo, lo.checked_add(hi)?)
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, d] }) if iconst_of(f, d).is_some() => {
                    let lo = iconst_of(f, d)?.1;
                    (f.resolve(x), lo, lo.checked_add(hi)?)
                }
                _ => (a, 0, hi),
            }
        }
        _ => return None,
    };
    (hi < 64 && lo <= hi && iconst_of(f, x).is_none()).then_some((x, lo, hi))
}

/// A chain of tests of one value against small constants, all sending
/// their hits to the same place, becomes a range check and a bit test:
/// ```text
/// a: brif (x == 32), ws, b               a: brif (x ule 32), t, rest
/// b: brif ((x - 9) ule 4), ws, rest  =>  t: brif ((0x100003e00 >> x) & 1), ws, rest
/// ```
/// (`char::is_whitespace`'s ASCII part). Values above the largest member
/// leave after one compare.
pub fn bit_tests(f: &mut Function) -> bool {
    let mut ana = None;
    // Of the function as it was on entry: the first chain link asks, and
    // nothing is rewritten before a chain has a link.
    let mut uo: Option<UsedOutside> = None;
    let mut dead = BitSet::new(f.blocks.len());
    let mut changed = false;
    for a in f.layout.clone() {
        if dead.contains(a.index()) {
            continue;
        }
        let Some(ta) = f.terminator(a) else { continue };
        let InstData::Brif { cond, then_dest: hit, else_dest: mut miss } = *f.inst(ta) else { continue };
        let Some((x, lo, hi)) = small_set(f, cond) else { continue };
        let mut set: u64 = (u64::MAX >> (63 - (hi - lo) as u32)) << lo;
        let mut chain: SmallVec<[Block; 4]> = SmallVec::new();
        let mut cur = a;
        loop {
            let b = miss.block;
            if b == a || chain.contains(&b) || !miss.args.is_empty() || !f.block_params(b).is_empty() {
                break;
            }
            let ins = f.block_insts(b);
            let Some(&tb) = ins.last() else { break };
            let InstData::Brif { cond: cb, then_dest: bh, else_dest: bm } = *f.inst(tb) else { break };
            let Some((xb, lb, hb)) = small_set(f, cb) else { break };
            if xb != x || bh.block != hit.block || f.list(bh.args) != f.list(hit.args) {
                break;
            }
            if ana.get_or_insert_with(|| crate::util::analyses(f)).cfg.preds(b) != [cur] {
                break;
            }
            let used_outside = &uo.get_or_insert_with(|| used_outside(f)).set;
            let pure = ins.iter().all(|&i| {
                i == tb
                    || (f.inst(i).is_pure()
                        && matches!(f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. } | InstData::Binary { .. })
                        && f.inst_results(i).all(|v| !used_outside.contains(v.index())))
            });
            if !pure {
                break;
            }
            set |= (u64::MAX >> (63 - (hb - lb) as u32)) << lb;
            chain.push(b);
            cur = b;
            miss = bm;
        }
        if chain.is_empty() || set.count_ones() < 3 {
            continue;
        }
        // The final miss edge must not use values of the dropped blocks.
        let missv: SmallVec<[Value; 4]> = f.list(miss.args).iter().map(|&v| f.resolve(v)).collect();
        let home = &uo.as_ref().expect("a chain link asked").home;
        if missv.iter().any(|&v| f.value_inst(v).is_some_and(|d| chain.contains(&home[d.index()]))) {
            continue;
        }
        let ty = f.value_type(x);
        let top = 63 - set.leading_zeros() as u128;
        let hitv: SmallVec<[Value; 4]> = f.list(hit.args).iter().copied().collect();
        // a: brif (x ule top), t, miss
        let (ki, kv) = make_const(f, ty, top).unwrap();
        let (qi, qv) = make_single_result_inst(f, InstData::Icmp { cc: IntCC::Ule, args: [x, kv] }, Type::I8);
        let pos = f.blocks[a.index()].insts.len() - 1;
        f.blocks[a.index()].insts.insert(pos, ki);
        f.blocks[a.index()].insts.insert(pos + 1, qi);
        let t = f.create_block();
        let tc = f.block_call(t, &[]);
        let mc = f.block_call(miss.block, &missv);
        f.insts[ta.index()] = InstData::Brif { cond: qv, then_dest: tc, else_dest: mc };
        // t: brif ((set >> x) & 1), hit, miss
        let x64 = if ty == Type::I64 {
            x
        } else {
            let (i, v) = make_single_result_inst(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: x }, Type::I64);
            f.append_inst(t, i);
            v
        };
        let (si, sv) = make_const(f, Type::I64, set as u128).unwrap();
        let (hi_, hv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Ushr, args: [sv, x64] }, Type::I64);
        let (oi, ov) = make_const(f, Type::I64, 1).unwrap();
        let (bi, bv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Band, args: [hv, ov] }, Type::I64);
        for i in [si, hi_, oi, bi] {
            f.append_inst(t, i);
        }
        let hc = f.block_call(hit.block, &hitv);
        let mc2 = f.block_call(miss.block, &missv);
        let br = f.make_inst(InstData::Brif { cond: bv, then_dest: hc, else_dest: mc2 }, &[]);
        f.append_inst(t, br);
        let at = f.layout.iter().position(|&b| b == a).unwrap();
        f.layout.insert(at + 1, t);
        for &c in &chain {
            dead.insert(c.index());
        }
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// [`inst_blocks`], and the values used outside the block that defines
/// them. Walks every operand: computed when a candidate first asks.
struct UsedOutside {
    home: Vec<Block>,
    set: BitSet,
}

fn used_outside(f: &Function) -> UsedOutside {
    let mut set = BitSet::new(f.values.len());
    let home = inst_blocks(f);
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if f.value_inst(v).is_some_and(|d| home[d.index()] != b) {
                    set.insert(v.index());
                }
            });
        }
    }
    UsedOutside { home, set }
}

const UNUSED_BLOCK: u32 = u32::MAX;

/// Moves constants (`iconst`, `symbol_addr`) used in exactly one other
/// block to the start of that block.
fn sink_constants(f: &mut Function, use_block: &mut Vec<u32>) {
    // Per value: the one block using it, `MANY` for several, `UNUSED_BLOCK`.
    const MANY: u32 = u32::MAX - 1;
    let resolved = crate::util::pipe_operands_resolved(f);
    use_block.clear();
    use_block.resize(f.values.len(), UNUSED_BLOCK);
    let mut consts: SmallVec<[(Block, Inst); 16]> = SmallVec::new();
    macro_rules! mark_val {
        ($v:expr, $b:expr) => {{
            let v = if resolved { $v } else { f.resolve($v) };
            let u = &mut use_block[v.index()];
            if *u == UNUSED_BLOCK {
                *u = $b.0;
            } else if *u != $b.0 {
                *u = MANY;
            }
        }};
    }
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Iconst { .. } | InstData::SymbolAddr { .. } => {
                    consts.push((b, i));
                }
                InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::VariadicStart
                | InstData::Fence { .. } => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => mark_val!(arg, b),
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    mark_val!(a, b);
                    mark_val!(b2, b);
                }
                InstData::Select { cond, args: [a, b2] } => {
                    mark_val!(cond, b);
                    mark_val!(a, b);
                    mark_val!(b2, b);
                }
                InstData::Call { args, .. } | InstData::Return { args } => {
                    for &v in f.list(args) {
                        mark_val!(v, b);
                    }
                }
                InstData::Jump { dest } => {
                    for &v in f.list(dest.args) {
                        mark_val!(v, b);
                    }
                }
                InstData::Brif { cond, then_dest, else_dest } => {
                    mark_val!(cond, b);
                    for &v in f.list(then_dest.args) {
                        mark_val!(v, b);
                    }
                    for &v in f.list(else_dest.args) {
                        mark_val!(v, b);
                    }
                }
                _ => {
                    f.for_each_arg(i, |v| {
                        mark_val!(v, b);
                    });
                }
            }
        }
    }
    let mut moves: SmallVec<[(Block, Inst, Block); 8]> = SmallVec::new();
    for (b, i) in consts {
        let r = f.first_result(i);
        let u = use_block[r.index()];
        if u != UNUSED_BLOCK && u != MANY && u != b.0 {
            moves.push((b, i, Block(u)));
        }
    }
    for (b, i, u) in moves {
        f.blocks[b.index()].insts.retain(|&x| x != i);
        f.blocks[u.index()].insts.insert(0, i);
    }
}

/// Threading on known equalities.
///
/// ```text
/// t1: (len == 2 known)  ... jump b      t1: ... jump t        (2 == 2)
/// t3: (len == 5 known)  ... jump b  =>  t3: ... jump e        (5 != 2)
/// b:  c = icmp eq len, 2 ; brif c, t, e
/// ```
/// `match s.as_str() { "as" | "fn" | "abstract" | .. }` tests the length
/// before each arm; after an arm's content compare fails, the length is
/// known, so the next length test is decided on that edge. A block `b`
/// qualifies when it holds only `icmp eq/ne x, K` (and constants) feeding
/// its `brif`, has no params, and its targets' arguments are not defined in
/// `b`; a predecessor knows `x == C` when a dominator of it is the
/// single-predecessor target of the `== C` edge of a `brif` or `switch`.
pub fn eq_thread(f: &mut Function) -> bool {
    // Moving operand-free constants leaves the use blocks of every value unchanged.
    let mut use_block = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().use_block)).unwrap_or_default();
    sink_constants(f, &mut use_block);
    // `icmp eq/ne` of a value with a constant, either operand order.
    let eq_test = |f: &Function, c: Value| -> Option<(Value, IntCC, u128)> {
        let &InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b] } = f.value_inst_data(c)? else { return None };
        match (iconst_of(f, a), iconst_of(f, b)) {
            (None, Some((_, k))) => Some((f.resolve(a), cc, k)),
            (Some((_, k)), None) => Some((f.resolve(b), cc, k)),
            _ => None,
        }
    };
    let nb = f.blocks.len();
    // Qualifying blocks: no params; only `c = icmp eq/ne x, K` (and
    // constants) feeding `brif c`, nothing defined here used elsewhere.
    // Check before building DomTree: most functions have no qualifying block.
    let mut q: Vec<Option<(Value, IntCC, u128, BlockCall, BlockCall)>> = Vec::new();
    for &b in &f.layout {
        if !f.block_params(b).is_empty() {
            continue;
        }
        let ins = f.block_insts(b);
        let Some(&t) = ins.last() else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        // The compare may live here or (shared by CSE) in a dominator.
        let Some(ci) = f.value_inst(cond) else { continue };
        let Some((x, cc, k)) = eq_test(f, cond) else { continue };
        if !ins.iter().all(|&i| i == t || i == ci || matches!(f.inst(i), InstData::Iconst { .. })) {
            continue;
        }
        // Definitions in this block must be local to the test. In particular,
        // bypassing the block cannot forward its own results as edge arguments.
        let defined_here = |v| f.value_inst(v).is_some_and(|i| ins.contains(&i));
        if defined_here(x) || f.list(then_dest.args).iter().chain(f.list(else_dest.args)).any(|&v| defined_here(v)) {
            continue;
        }
        if ins.iter().any(|&i| f.inst_results(i).any(|v| {
            let u = use_block[v.index()];
            u != UNUSED_BLOCK && u != b.0
        })) {
            continue;
        }
        if q.is_empty() {
            q.resize(nb, None);
        }
        q[b.index()] = Some((x, cc, k, then_dest, else_dest));
    }
    if use_block.capacity() <= 1 << 16 {
        let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().use_block = use_block);
    }
    if q.is_empty() {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dom_tree());
    // Known equality established on entry to each block.
    let mut fact: Vec<Option<(Value, u128)>> = vec![None; nb];
    let mut any_fact = false;
    for &b in &f.layout {
        let [p] = cfg.preds(b) else { continue };
        let Some(t) = f.terminator(*p) else { continue };
        match *f.inst(t) {
            InstData::Brif { cond, then_dest, else_dest } if then_dest.block != else_dest.block => {
                if let Some((x, cc, k)) = eq_test(f, cond) {
                    let eq_dest = if cc == IntCC::Eq { then_dest.block } else { else_dest.block };
                    if eq_dest == b {
                        fact[b.index()] = Some((x, k));
                        any_fact = true;
                    }
                }
            }
            InstData::Switch { arg, table } => {
                let sw = &f.switches[table.index()];
                if sw.default.block != b {
                    let mut hits = sw.cases.iter().filter(|(_, bc)| bc.block == b);
                    if let Some(&(k, _)) = hits.next() && hits.next().is_none() {
                        fact[b.index()] = Some((f.resolve(arg), mask(f.value_type(arg), k as u128)));
                        any_fact = true;
                    }
                }
            }
            _ => {}
        }
    }
    if !any_fact {
        return false;
    }
    let known = |p: Block, x: Value| -> Option<u128> {
        let mut d = Some(p);
        let mut n = 0;
        while let Some(b) = d {
            if let Some((v, k)) = fact[b.index()]
                && v == x
            {
                return Some(k);
            }
            n += 1;
            if n > 256 {
                return None;
            }
            d = dt.idom(b);
        }
        None
    };
    let mut edits: Vec<(Inst, usize, BlockCall)> = Vec::new();
    for &b in &f.layout {
        let Some((x, _, _, _, _)) = q[b.index()] else { continue };
        for &p in cfg.preds(b) {
            if p == b {
                continue;
            }
            let Some(c) = known(p, x) else { continue };
            // Follow the chain of tests of `x` decided by `x == c`.
            let mut d = b;
            let mut dest;
            let mut steps = 0;
            loop {
                let (_, cc, k, t, e) = q[d.index()].unwrap();
                dest = if (c == k) == (cc == IntCC::Eq) { t } else { e };
                steps += 1;
                match q[dest.block.index()] {
                    Some((x2, ..)) if x2 == x && dest.args.is_empty() && dest.block != b && steps < 256 => d = dest.block,
                    _ => break,
                }
            }
            let Some(pt) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, pt) {
                if edge(f, pt, e).block == b && edge(f, pt, e).args.is_empty() {
                    edits.push((pt, e, dest));
                }
            }
        }
    }
    if edits.is_empty() {
        return false;
    }
    for (pt, e, dest) in edits {
        let vals: SmallVec<[Value; 4]> = f.list(dest.args).iter().copied().collect();
        let bc = f.block_call(dest.block, &vals);
        *edge_mut(f, pt, e) = bc;
    }
    true
}

/// A block that holds nothing but `brif p` on one of its own params is
/// merged into predecessors that jump to it: they branch on their incoming
/// value directly (`cset` + jump + `tst` + `b.ne` becomes compare + branch).
/// Values the targets receive are B's params (mapped to the incoming args)
/// or values that dominate B, hence also each predecessor.
pub fn branch_tail_dup(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut changed = false;
    let mut cands: SmallVec<[Block; 8]> = SmallVec::new();
    for &b in &f.layout {
        if Some(b) == entry {
            continue;
        }
        let insts = f.block_insts(b);
        if let [t] = insts
            && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(*t)
            && f.block_params(b).contains(&cond)
            && then_dest.block != b
            && else_dest.block != b
        {
            cands.push(b);
        }
    }
    if cands.is_empty() {
        return false;
    }
    // B's params must not be used outside B's own branch.
    let mut owner: rustc_hash::FxHashMap<Value, Block> = rustc_hash::FxHashMap::default();
    for &b in &cands {
        for &p in f.block_params(b) {
            owner.insert(p, b);
        }
    }
    let mut bad = BitSet::new(f.blocks.len());
    for &blk in &f.layout {
        for &i in f.block_insts(blk) {
            f.for_each_arg(i, |v| {
                if let Some(&o) = owner.get(&f.resolve(v))
                    && o != blk
                {
                    bad.insert(o.index());
                }
            });
        }
    }
    let mut is_cand = BitSet::new(f.blocks.len());
    for &b in &cands {
        if !bad.contains(b.index()) {
            is_cand.insert(b.index());
        }
    }
    let layout = f.layout.clone();
    for p in layout {
        let Some(term) = f.terminator(p) else { continue };
        let InstData::Jump { dest } = *f.inst(term) else { continue };
        let b = dest.block;
        if b == p || !is_cand.contains(b.index()) {
            continue;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(b).unwrap()) else { continue };
        let params: SmallVec<[Value; 4]> = f.block_params(b).iter().copied().collect();
        let incoming: SmallVec<[Value; 4]> = f.list(dest.args).iter().copied().collect();
        let map = |v: Value| params.iter().position(|&q| q == v).map_or(v, |k| incoming[k]);
        let c = map(cond);
        let ta: SmallVec<[Value; 4]> = f.list(then_dest.args).iter().map(|&v| map(v)).collect();
        let ea: SmallVec<[Value; 4]> = f.list(else_dest.args).iter().map(|&v| map(v)).collect();
        let t = f.block_call(then_dest.block, &ta);
        let e = f.block_call(else_dest.block, &ea);
        *f.inst_mut(term) = InstData::Brif { cond: c, then_dest: t, else_dest: e };
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

const MAX_ROUNDS: usize = 32;
const MAX_BODY: usize = 4;

pub fn jump_thread(f: &mut Function) -> bool {
    // Candidates need params and a conditional terminator.
    let entry = f.entry_block();
    let any = f.layout.iter().any(|&b| {
        Some(b) != entry
            && !f.blocks[b.index()].params.is_empty()
            && f.block_size(b) <= MAX_BODY + 1
            && f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. }))
    });
    if !any {
        return false;
    }
    let mut changed = false;
    let mut skip = BitSet::new(f.blocks.len());
    let mut analyses: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut incoming = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().incoming)).unwrap_or_default();
    let mut incoming_valid = false;
    for _ in 0..MAX_ROUNDS {
        match thread_one(f, &mut skip, &mut analyses, &mut incoming, &mut incoming_valid) {
            Some(true) => changed = true,
            Some(false) => continue,
            None => break,
        }
    }
    if incoming.capacity() <= 1 << 16 {
        let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// Evaluates `v` at the end of `b` given the incoming `args` for its params.
fn eval(f: &Function, b: Block, body: &[Inst], v: Value, args: &[Value], depth: u32) -> Option<(Type, u128)> {
    let v = f.resolve(v);
    if depth > 8 {
        return None;
    }
    match f.values[v.index()].def {
        ValueDef::Param(pb, i) if pb == b => const_of(f, f.resolve(*args.get(i as usize)?)),
        ValueDef::Result(inst, 0) if body.contains(&inst) => {
            let ty = f.value_type(v);
            match *f.inst(inst) {
                InstData::Iconst { .. } | InstData::Fconst { .. } => const_of(f, v),
                InstData::Unary { op, ty, arg } => {
                    let (at, x) = eval(f, b, body, arg, args, depth + 1)?;
                    Some((ty, fold::unary(op, at, ty, x)?))
                }
                InstData::Binary { op, args: [x, y] } => {
                    let (_, a) = eval(f, b, body, x, args, depth + 1)?;
                    let (_, c) = eval(f, b, body, y, args, depth + 1)?;
                    Some((ty, fold::binary(op, ty, a, c)?))
                }
                InstData::Icmp { cc, args: [x, y] } => {
                    match (eval(f, b, body, x, args, depth + 1), eval(f, b, body, y, args, depth + 1)) {
                        (Some((t, a)), Some((_, c))) => Some((Type::I8, fold::icmp(cc, t, a, c) as u128)),
                        (None, Some((t, c))) => Some((Type::I8, icmp_by_bits(f, b, body, args, x, cc, (t, c))? as u128)),
                        (Some((t, c)), None) => Some((Type::I8, icmp_by_bits(f, b, body, args, y, cc.swap(), (t, c))? as u128)),
                        _ => None,
                    }
                }
                InstData::Select { cond, args: [x, y] } => {
                    let (_, c) = eval(f, b, body, cond, args, depth + 1)?;
                    eval(f, b, body, if c != 0 { x } else { y }, args, depth + 1)
                }
                _ => None,
            }
        }
        ValueDef::Result(..) => const_of(f, v),
        _ => None,
    }
}

/// Bits of `v` with a known value, as `(known mask, value)`: constants and
/// `band`/`bor`/shifts/extensions of them. With `sub = (b, body, args)`,
/// `v` is evaluated at the end of `b` entered with `args` for its params
/// (which are substituted in `body` instructions only: an incoming
/// argument may be computed from the params of an earlier iteration).
fn known_bits(f: &Function, v: Value, sub: Option<(Block, &[Inst], &[Value])>, depth: u32) -> (u128, u128) {
    let v = f.resolve(v);
    let ty = f.value_type(v);
    if !ty.is_int() || depth > 6 {
        return (0, 0);
    }
    let all = mask(ty, u128::MAX);
    let (inst, sub) = match f.values[v.index()].def {
        ValueDef::Param(pb, i) => {
            return match sub {
                Some((b, _, args)) if pb == b => args.get(i as usize).map_or((0, 0), |&a| known_bits(f, a, None, depth + 1)),
                _ => (0, 0),
            };
        }
        ValueDef::Result(inst, 0) => (inst, sub.filter(|(_, body, _)| body.contains(&inst))),
        _ => return (0, 0),
    };
    let shift_of = |y: Value| iconst_of(f, y).map(|(_, k)| k).filter(|&k| k < ty.bits() as u128).map(|k| k as u32);
    match *f.inst(inst) {
        InstData::Iconst { .. } => const_of(f, v).map_or((0, 0), |(_, c)| (all, c & all)),
        InstData::Unary { op: UnaryOp::Trunc, arg, .. } => {
            let (k, x) = known_bits(f, arg, sub, depth + 1);
            (k & all, x & all)
        }
        InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
            let (k, x) = known_bits(f, arg, sub, depth + 1);
            let am = mask(f.value_type(f.resolve(arg)), u128::MAX);
            ((k & am) | (all & !am), x & am)
        }
        InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor), args: [x, y] } => {
            let (ka, va) = known_bits(f, x, sub, depth + 1);
            let (kb, vb) = known_bits(f, y, sub, depth + 1);
            let (ones_a, zeros_a, ones_b, zeros_b) = (ka & va, ka & !va, kb & vb, kb & !vb);
            let (ones, zeros) =
                if op == BinaryOp::Bor { (ones_a | ones_b, zeros_a & zeros_b) } else { (ones_a & ones_b, zeros_a | zeros_b) };
            ((ones | zeros) & all, ones & all)
        }
        InstData::Binary { op: BinaryOp::Ishl, args: [x, y] } => match shift_of(y) {
            Some(c) => {
                let (k, x) = known_bits(f, x, sub, depth + 1);
                (((k << c) | ((1u128 << c) - 1)) & all, (x << c) & all)
            }
            None => (0, 0),
        },
        InstData::Binary { op: BinaryOp::Ushr, args: [x, y] } => match shift_of(y) {
            Some(c) => {
                let (k, x) = known_bits(f, x, sub, depth + 1);
                (((k & all) >> c) | (all & !(all >> c)), (x & all) >> c)
            }
            None => (0, 0),
        },
        InstData::Icmp { .. } | InstData::Fcmp { .. } => (all & !1, 0),
        _ => (0, 0),
    }
}

/// `icmp cc x, k` decided by the known bits of `x` at the end of `b`
/// entered with `args` (`None` tags written into the low half of a word
/// that keeps its other bits), else by its unsigned range.
fn icmp_by_bits(f: &Function, b: Block, body: &[Inst], args: &[Value], x: Value, cc: IntCC, (ty, k): (Type, u128)) -> Option<bool> {
    if ty.is_int() {
        let (known, val) = known_bits(f, x, Some((b, body, args)), 0);
        let all = mask(ty, u128::MAX);
        if known == all {
            return Some(fold::icmp(cc, ty, val, k));
        }
        if (val ^ k) & known != 0 && matches!(cc, IntCC::Eq | IntCC::Ne) {
            return Some(cc == IntCC::Ne);
        }
    }
    icmp_by_range(f, b, args, x, cc, k, ty)
}

/// `icmp cc x, k` when the unsigned range of `x` (a param of `b`, taken from
/// its incoming argument, or any other value) decides it.
fn icmp_by_range(f: &Function, b: Block, args: &[Value], x: Value, cc: IntCC, k: u128, ty: Type) -> Option<bool> {
    let x = f.resolve(x);
    let src = match f.values[x.index()].def {
        ValueDef::Param(pb, i) if pb == b => f.resolve(*args.get(i as usize)?),
        ValueDef::Param(..) => return None,
        _ => x,
    };
    if !ty.is_int() || f.value_type(src) != ty {
        return None;
    }
    let m = crate::instcombine::umax_upto(f, src, 0, 8);
    match cc {
        IntCC::Eq if k > m => Some(false),
        IntCC::Ne if k > m => Some(true),
        IntCC::Ult if m < k => Some(true),
        IntCC::Ule if m <= k => Some(true),
        IntCC::Ugt if m <= k => Some(false),
        IntCC::Uge if m < k => Some(false),
        _ => None,
    }
}

/// Moves the `iconst`s of `b` that other blocks use to the end of the
/// entry block, before its invoking call so cleanup code can use them too.
/// Threading a block gives its successor a copy of the
/// constants used below it (the `1` of every later `iadd`); the successor,
/// a `switch` on a param that is a constant on every edge (serde's field
/// index, then the match on it), could then not be threaded itself.
fn lift_constants(f: &mut Function, b: Block, entry: Block) -> bool {
    let consts: SmallVec<[Inst; 4]> =
        f.block_insts(b).iter().copied().filter(|&i| matches!(f.inst(i), InstData::Iconst { .. })).collect();
    if consts.is_empty() {
        return false;
    }
    let mut used: SmallVec<[Inst; 4]> = SmallVec::new();
    for &ub in &f.layout {
        if ub == b {
            continue;
        }
        for &i in f.block_insts(ub) {
            f.for_each_arg(i, |v| {
                if let ValueDef::Result(d, _) = f.values[f.resolve(v).index()].def
                    && consts.contains(&d)
                    && !used.contains(&d)
                {
                    used.push(d);
                }
            });
        }
    }
    if used.is_empty() {
        return false;
    }
    f.blocks[b.index()].insts.retain(|i| !used.contains(i));
    // Before the invoking call of an entry that ends in an `invoke`: what
    // follows that call only runs on the normal edge, and the constants
    // may be used on the unwind path.
    let at = f.end_insert_pos(entry);
    for (k, i) in used.into_iter().enumerate() {
        f.blocks[entry.index()].insts.insert(at + k, i);
    }
    true
}

/// Returns `Some(true)` if a block was threaded, `Some(false)` if a
/// candidate was rejected (marked in `skip`), `None` if nothing is left.

#[derive(Clone, Copy)]
enum EdgeTest {
    Pair(IntCC, Value, Value),
    Constant(IntCC, Value, u128),
}

impl EdgeTest {
    fn compare(f: &Function, cc: IntCC, a: Value, b: Value) -> Self {
        if let Some((_, k)) = iconst_of(f, b) {
            Self::Constant(cc, a, k)
        } else if let Some((_, k)) = iconst_of(f, a) {
            Self::Constant(cc.swap(), b, k)
        } else {
            Self::Pair(cc, a, b)
        }
    }

    fn under(self, f: &Function, guard: Value, truth: bool) -> Option<bool> {
        use EdgeTest::{Constant, Pair};
        use crate::cse::{compare_under_constant, compare_under_relation};
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(guard) else {
            if let Constant(q, v, bound) = self
                && v == guard
            {
                let cc = if truth { IntCC::Ne } else { IntCC::Eq };
                return compare_under_constant(f.value_type(v), (cc, 0), (q, bound));
            }
            return None;
        };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let cc = if truth { cc } else { cc.inverse() };
        match self {
            Pair(q, a, b) if (a, b) == (x, y) => compare_under_relation(cc, q),
            Pair(q, a, b) if (a, b) == (y, x) => compare_under_relation(cc.swap(), q),
            Constant(q, v, bound) if v == x || v == y => {
                let (op, other) = if v == x { (cc, y) } else { (cc.swap(), x) };
                let known = if let Some((_, k)) = iconst_of(f, other) {
                    (op, k)
                } else if op == IntCC::Ugt {
                    // The strict upper endpoint is nonzero in unsigned order.
                    (IntCC::Ne, 0)
                } else {
                    return None;
                };
                compare_under_constant(f.value_type(v), known, (q, bound))
            }
            _ => None,
        }
    }
}

/// Substitute block parameters just once. A comparison passed in as an
/// argument was already evaluated before entry, so its operands stay as is.
fn incoming_test(f: &Function, b: Block, body: &[Inst], cond: Value, args: &[Value]) -> Option<(Value, EdgeTest)> {
    let subst = |v| match f.value_def(v) {
        ValueDef::Param(pb, i) if pb == b => f.resolve(args[i as usize]),
        _ => f.resolve(v),
    };
    let arg = subst(cond);
    let test = if let Some(i) = f.value_inst(arg)
        && let InstData::Icmp { cc, args: [a, c] } = *f.inst(i)
    {
        let (a, c) = (f.resolve(a), f.resolve(c));
        let (a, c) = if body.contains(&i) {
            let (x, y) = (subst(a), subst(c));
            // This path is for checks that depend on incoming arguments.
            if (x, y) == (a, c) {
                return None;
            }
            (x, y)
        } else if arg != cond {
            (a, c)
        } else {
            return None;
        };
        EdgeTest::compare(f, cc, a, c)
    } else if arg != cond {
        EdgeTest::Constant(IntCC::Ne, arg, 0)
    } else {
        return None;
    };
    Some((arg, test))
}

/// Try the actual incoming edge first, then nearby dominating edges.
/// The latter need a unique incoming edge to establish the branch outcome.
fn thread_from_guard(
    f: &Function,
    incoming: &IncomingEdges,
    dt: &whizzler_ir::analysis::DomTree,
    mut from: Block,
    (pt, e): (Inst, u32),
    (cond, query): (Value, EdgeTest),
) -> Option<usize> {
    let on_edge = |term, e| {
        let InstData::Brif { cond: guard, .. } = *f.inst(term) else { return None };
        let truth = e == 0;
        let guard = f.resolve(guard);
        if guard == cond {
            return Some(usize::from(!truth));
        }
        query.under(f, guard, truth).map(|t| usize::from(!t))
    };
    if let Some(t) = on_edge(pt, e) {
        return Some(t);
    }
    for _ in 0..4 {
        let parent = dt.idom(from)?;
        if let &[(t, e)] = &incoming[from.index()]
            && let Some(t) = on_edge(t, e)
        {
            return Some(t);
        }
        from = parent;
    }
    None
}

/// The branch edge taken for these incoming parameters. A nonzero bit
/// decides a brif even if the payload bits vary. A switch takes its
/// default if every case conflicts with at least one known tag bit.
fn thread_target(f: &Function, b: Block, term: Inst, body: &[Inst], cond: Value, args: &[Value]) -> Option<usize> {
    let all = mask(f.value_type(cond), u128::MAX);
    let (known, val) = match eval(f, b, body, cond, args, 0) {
        Some((_, c)) => (all, c),
        None => known_bits(f, cond, Some((b, body, args)), 0),
    };
    match *f.inst(term) {
        InstData::Brif { .. } if val & known != 0 => Some(0),
        InstData::Brif { .. } if known == all => Some(1),
        InstData::Switch { table, .. } => {
            let cases = &f.switches[table.index()].cases;
            if known == all {
                return Some(cases.iter().position(|&(k, _)| k as u128 == val).unwrap_or(cases.len()));
            }
            // Bound the extra work per incoming edge of large dispatches.
            (known != 0 && cases.len() <= 8 && cases.iter().all(|&(k, _)| ((k as u128 ^ val) & known) != 0))
                .then_some(cases.len())
        }
        _ => None,
    }
}

fn thread_one(
    f: &mut Function,
    skip: &mut BitSet,
    analyses: &mut Option<std::rc::Rc<crate::util::Analyses>>,
    incoming: &mut IncomingEdges,
    incoming_valid: &mut bool,
) -> Option<bool> {
    let entry = f.entry_block()?;
    if analyses.is_none() {
        let mut cands: SmallVec<[Block; 8]> = SmallVec::new();
        for &b in &f.layout {
            if b == entry || skip.contains(b.index()) || f.blocks[b.index()].params.is_empty() {
                continue;
            }
            let insts = f.block_insts(b);
            if f.size_of(insts) > MAX_BODY + 1 {
                continue;
            }
            let Some((&term, body)) = insts.split_last() else { continue };
            if matches!(*f.inst(term), InstData::Brif { .. } | InstData::Switch { .. })
                && body.iter().all(|&i| f.inst(i).is_pure())
            {
                cands.push(b);
            }
        }
        if cands.is_empty() {
            return None;
        }
        if !*incoming_valid {
            incoming_edges_into(f, incoming);
            *incoming_valid = true;
        }
        // Pre-screen candidates using only `incoming` before paying for DomTree:
        // blocks whose incoming edges never evaluate the branch or expose a
        // guard test can be skipped immediately.
        let mut any_viable = false;
        for &b in &cands {
            let insts = f.block_insts(b);
            let (&term, body) = insts.split_last().unwrap();
            let (is_brif, cond) = match *f.inst(term) {
                InstData::Brif { cond, .. } => (true, cond),
                InstData::Switch { arg, .. } => (false, arg),
                _ => continue,
            };
            let mut viable = false;
            for &(pt, e) in &incoming[b.index()] {
                if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                    continue;
                }
                let args = f.list(edge(f, pt, e as usize).args);
                if thread_target(f, b, term, body, cond, args).is_some()
                    || (is_brif && incoming_test(f, b, body, cond, args).is_some())
                {
                    viable = true;
                    break;
                }
            }
            if viable {
                any_viable = true;
            } else {
                skip.insert(b.index());
            }
        }
        if !any_viable {
            return None;
        }
    }
    if !*incoming_valid {
        incoming_edges_into(f, incoming);
        *incoming_valid = true;
    }
    let ana = analyses.take().unwrap_or_else(|| crate::util::analyses_dom(f));
    let (cfg, dt) = (&ana.cfg, ana.dom_tree());
    // Find a candidate.
    type TaggedLoads = SmallVec<[(Inst, u32, usize); 4]>;
    let mut cand: Option<(Block, TaggedLoads)> = None;
    for &b in &dt.rpo {
        if b == entry || skip.contains(b.index()) || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        let insts = f.block_insts(b);
        if f.size_of(insts) > MAX_BODY + 1 {
            continue;
        }
        let (&term, body) = insts.split_last()?;
        if !body.iter().all(|&i| f.inst(i).is_pure()) {
            continue;
        }
        let cond = match *f.inst(term) {
            InstData::Brif { cond, .. } => cond,
            InstData::Switch { arg, .. } => arg,
            _ => continue,
        };
        // Not a loop header, no self-successor. (A predecessor that an
        // earlier round left unreachable is no back edge: `dominates` says
        // yes for every unreachable block.)
        if cfg.preds(b).iter().any(|&p| dt.is_reachable(p) && dt.dominates(b, p)) || cfg.succs(b).contains(&b) {
            continue;
        }
        let mut threads: SmallVec<[(Inst, u32, usize); 4]> = SmallVec::new();
        // Both lists are in source layout order. IncomingEdges also keeps
        // duplicates when two arms from one predecessor enter this block.
        let mut preds = cfg.preds(b).iter().copied();
        let mut from = preds.next();
        for &(pt, e) in &incoming[b.index()] {
            if from.and_then(|source| f.terminator(source)) != Some(pt) {
                from = preds.by_ref().find(|&source| f.terminator(source) == Some(pt));
            }
            if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                continue;
            }
            let args = f.list(edge(f, pt, e as usize).args);
            let target = thread_target(f, b, term, body, cond, args).or_else(|| {
                if !matches!(f.inst(term), InstData::Brif { .. }) {
                    return None;
                }
                let query = incoming_test(f, b, body, cond, args)?;
                thread_from_guard(f, incoming, dt, from?, (pt, e), query)
            });
            let Some(target) = target else { continue };
            // Args of the target edge must be computable on the threaded edge.
            let tbc = edge(f, term, target);
            let ok = f.list(tbc.args).iter().all(|&a| {
                let a = f.resolve(a);
                match f.values[a.index()].def {
                    ValueDef::Result(i, _) if body.contains(&i) => {
                        eval(f, b, body, a, args, 0).is_some_and(|(t, c)| const_data(t, c).is_some())
                    }
                    _ => true,
                }
            });
            if ok {
                threads.push((pt, e, target));
            }
        }
        if threads.is_empty() {
            skip.insert(b.index());
            continue;
        }
        cand = Some((b, threads));
        break;
    }
    let (b, mut threads) = cand?;
    let insts: SmallVec<[Inst; 8]> = SmallVec::from_slice(f.block_insts(b));
    let (&term, body) = insts.split_last().unwrap();
    let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));

    // For each successor edge index: the B-only successor block owning uses.
    let nsucc = num_edges(f, term);
    let succ_blocks: SmallVec<[Block; 4]> = (0..nsucc).map(|k| edge(f, term, k).block).collect();
    // A target that other successors of `b` also reach (see `shared_ok`)
    // and whose region uses `b`'s values goes first: the edges into those
    // other successors wait for the next round.
    if threads.len() > 1 {
        let mut wait: SmallVec<[Block; 4]> = SmallVec::new();
        for &(_, _, k) in &threads {
            let s = succ_blocks[k];
            if cfg.preds(s) == [b] || !dt.is_reachable(s) || !dt.dominates(b, s) {
                continue;
            }
            let mut ys: SmallVec<[Block; 4]> = SmallVec::new();
            let covered = cfg.preds(s).iter().all(|&q| {
                q == b
                    || (dt.is_reachable(q)
                        && succ_blocks.iter().find(|&&y| y != s && cfg.preds(y) == [b] && dt.dominates(y, q)).is_some_and(|&y| {
                            ys.push(y);
                            true
                        }))
            });
            if covered && region_uses(f, dt, s, b, body) {
                wait.extend(ys);
            }
        }
        if !wait.is_empty() {
            threads.retain(|t| !wait.contains(&succ_blocks[t.2]));
        }
    }
    let mut threaded_targets = BitSet::new(f.blocks.len());
    for &(_, _, k) in &threads {
        threaded_targets.insert(succ_blocks[k].index());
    }
    let b_only = |s: Block| cfg.preds(s) == [b];
    // A threaded target entered from elsewhere too qualifies when each
    // other predecessor lies under a `b`-only successor that takes no
    // threaded edge: those stay dominated by `b` and pass its params
    // (the `None` arm of a peeked `Option` that the arms of a test of
    // the `Some` value also reach).
    let shared_ok = |s: Block| {
        threaded_targets.contains(s.index())
            && cfg.preds(s).iter().all(|&q| {
                q == b
                    || (dt.is_reachable(q)
                        && succ_blocks.iter().any(|&y| {
                            y != s && b_only(y) && !threaded_targets.contains(y.index()) && dt.dominates(y, q)
                        }))
            })
    };
    // Collect all blocks that could possibly use `b`'s values: strictly
    // dominated blocks (via `dt.children[b]`), plus any unreachable blocks
    // still in `f.layout` from an earlier round. Each strictly dominated
    // block already knows its direct child of `b` in O(1).
    let mut outside: SmallVec<[(Inst, Block); 4]> = SmallVec::new();
    let mut owners: SmallVec<[(Block, Block); 8]> = SmallVec::new();
    let mut owned_set: BitSet = BitSet::new(0);
    let can_clone = body.iter().all(|&i| f.num_results(i) == 1);
    let mut bad = false;
    let has_unreachable = dt.rpo.len() != f.layout.len();
    let has_children = !dt.children[b.index()].is_empty();
    if has_children || has_unreachable {
        let mut candidates: SmallVec<[(Block, Option<Block>); 8]> = SmallVec::new();
        if has_children {
            let mut stack: SmallVec<[(Block, Option<Block>); 8]> = SmallVec::new();
            for &x in &dt.children[b.index()] {
                let ow = (succ_blocks.contains(&x) && (b_only(x) || shared_ok(x))).then_some(x);
                stack.push((x, ow));
            }
            while let Some((u, ow)) = stack.pop() {
                candidates.push((u, ow));
                for &c in &dt.children[u.index()] {
                    stack.push((c, ow));
                }
            }
        }
        if has_unreachable {
            for &ub in &f.layout {
                if ub != b && !dt.is_reachable(ub) {
                    candidates.push((ub, None));
                }
            }
        }
        if candidates.len() > 1 {
            let mut lpos = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().lpos)).unwrap_or_default();
            lpos.clear();
            lpos.resize(f.blocks.len(), u32::MAX);
            for (idx, &lb) in f.layout.iter().enumerate() {
                lpos[lb.index()] = idx as u32;
            }
            candidates.sort_unstable_by_key(|&(ub, _)| lpos[ub.index()]);
            if lpos.capacity() <= 1 << 16 {
                let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().lpos = lpos);
            }
        }
        'uses: for &(ub, ow) in &candidates {
            let mut ub_owned = false;
            for &i in f.block_insts(ub) {
                let (mut hit, mut param) = (false, false);
                f.for_each_arg(i, |v| match f.values[f.resolve(v).index()].def {
                    ValueDef::Result(d, _) if body.contains(&d) => hit = true,
                    ValueDef::Param(pb, _) if pb == b => param = true,
                    _ => {}
                });
                if hit || param {
                    let Some(x) = ow else {
                        bad = true;
                        break 'uses;
                    };
                    if !ub_owned {
                        ub_owned = true;
                        if owned_set.is_empty() {
                            owned_set = BitSet::new(f.blocks.len());
                        }
                        if owned_set.insert(ub.index()) {
                            owners.push((ub, x));
                        }
                    }
                    if hit && threaded_targets.contains(x.index()) {
                        if !can_clone {
                            bad = true;
                            break 'uses;
                        }
                        if owned_set.insert(x.index()) {
                            owners.push((x, x));
                        }
                        outside.push((i, x));
                    }
                }
            }
        }
    }
    if bad {
        // Constants are no obstacle: they go to the entry block, and `b`
        // is looked at again (the CFG is as it was).
        let lifted = lift_constants(f, b, entry);
        if !lifted {
            skip.insert(b.index());
        }
        *analyses = Some(ana);
        return Some(lifted);
    }
    let untouched = outside.is_empty();
    if !outside.is_empty() {
        let mut clones: SmallVec<[(Block, Value, Value); 4]> = SmallVec::new();
        for &(i, x) in &outside {
            let mut vals: SmallVec<[Value; 2]> = SmallVec::new();
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if matches!(f.values[v.index()].def, ValueDef::Result(d, _) if body.contains(&d)) && !vals.contains(&v) {
                    vals.push(v);
                }
            });
            for &v in &vals {
                clone_body_value(f, body, x, v, &mut clones);
            }
            if f.inst(i).is_terminator() || f.inst(i).is_call() {
                clone_lists(f, i);
            }
            resolve_args(f, i);
            f.map_args(i, |v| clones.iter().find(|&&(cx, o, _)| cx == x && o == v).map_or(v, |&(_, _, n)| n));
        }
    }
    // needs[s_block] = params of b used in s's region
    let mut needs: Vec<(Block, SmallVec<[usize; 4]>)> = Vec::new();
    if owners.len() > 1 {
        let mut lpos = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().lpos)).unwrap_or_default();
        lpos.clear();
        lpos.resize(f.blocks.len(), u32::MAX);
        for (idx, &lb) in f.layout.iter().enumerate() {
            lpos[lb.index()] = idx as u32;
        }
        owners.sort_unstable_by_key(|&(ub, _)| lpos[ub.index()]);
        if lpos.capacity() <= 1 << 16 {
            let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().lpos = lpos);
        }
    }
    for &(ub, x) in &owners {
        if !threaded_targets.contains(x.index()) {
            continue;
        }
        for &i in f.block_insts(ub) {
            f.for_each_arg(i, |v| {
                match f.value_def(v) {
                    ValueDef::Result(d, _) if body.contains(&d) => bad = true,
                    ValueDef::Param(pb, pi) if pb == b => {
                        let pi = pi as usize;
                        match needs.iter_mut().find(|(s, _)| *s == x) {
                            Some((_, l)) => {
                                if !l.contains(&pi) {
                                    l.push(pi)
                                }
                            }
                            None => needs.push((x, SmallVec::from_slice(&[pi]))),
                        }
                    }
                    _ => {}
                }
            });
        }
    }
    if bad {
        if untouched {
            *analyses = Some(ana);
        } else {
            *incoming_valid = false;
            skip.clear();
        }
        skip.insert(b.index());
        return Some(false);
    }
    // Successors receiving threaded edges get params for the b values they use.
    let mut new_params = Vec::new();
    for &(_, _, k) in &threads {
        let s = succ_blocks[k];
        if new_params.iter().any(|(x, _)| *x == s) {
            continue;
        }
        let used: SmallVec<[usize; 4]> = needs.iter().find(|(x, _)| *x == s).map(|(_, l)| l.clone()).unwrap_or_default();
        let mut np: SmallVec<[(usize, Value); 4]> = SmallVec::new();
        for &pi in &used {
            let p = f.append_block_param(s, f.value_type(params[pi]));
            np.push((pi, p));
        }
        new_params.push((s, np));
    }
    // b's own edges to those successors pass its params, and so do the
    // other predecessors of a shared target (dominated by `b`).
    for k in 0..nsucc {
        let s = succ_blocks[k];
        if let Some((_, np)) = new_params.iter().find(|(x, _)| *x == s) {
            let vals: SmallVec<[Value; 4]> = np.iter().map(|&(pi, _)| params[pi]).collect();
            append_edge_args(f, term, k, &vals);
        }
    }
    for (s, np) in &new_params {
        if np.is_empty() {
            continue;
        }
        let vals: SmallVec<[Value; 4]> = np.iter().map(|&(pi, _)| params[pi]).collect();
        let mut qs: SmallVec<[Block; 4]> = cfg.preds(*s).iter().copied().filter(|&q| q != b).collect();
        qs.sort_unstable();
        qs.dedup();
        for q in qs {
            let Some(qt) = f.terminator(q) else { continue };
            for k in 0..num_edges(f, qt) {
                if edge(f, qt, k).block == *s {
                    append_edge_args(f, qt, k, &vals);
                }
            }
        }
    }
    // Rewrite uses inside the successors' regions (only blocks in `owners`
    // actually reference `b`'s params inside `*s`'s dominator subtree).
    for (s, np) in &new_params {
        if np.is_empty() {
            continue;
        }
        for &(ub, x) in &owners {
            if x != *s || ub == b {
                continue;
            }
            for k in 0..f.blocks[ub.index()].insts.len() {
                let i = f.blocks[ub.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |v| hit |= np.iter().any(|&(pi, _)| f.resolve(v) == params[pi]));
                if hit {
                    // Fresh lists for branch args so other users are unaffected.
                    if f.inst(i).is_terminator() || f.inst(i).is_call() || matches!(f.inst(i), InstData::Return { .. }) {
                        clone_lists(f, i);
                    }
                    f.map_args(i, |v| match np.iter().find(|&&(pi, _)| v == params[pi]) {
                        Some(&(_, p)) => p,
                        None => v,
                    });
                }
            }
        }
    }
    // Retarget the threaded edges.
    for &(pt, e, k) in &threads {
        let args: SmallVec<[Value; 4]> = f.list(edge(f, pt, e as usize).args).iter().map(|&v| f.resolve(v)).collect();
        let tbc = edge(f, term, k);
        let mut vals: SmallVec<[Value; 8]> = SmallVec::new();
        let mut consts: SmallVec<[Inst; 2]> = SmallVec::new();
        let n_orig = f.list(tbc.args).len()
            - new_params.iter().find(|(x, _)| *x == tbc.block).map_or(0, |(_, np)| np.len());
        for idx in 0..n_orig {
            let a = f.resolve(f.list(tbc.args)[idx]);
            let v = match f.values[a.index()].def {
                ValueDef::Param(pb, i) if pb == b => args[i as usize],
                ValueDef::Result(i, _) if body.contains(&i) => {
                    let (ty, c) = eval(f, b, body, a, &args, 0).unwrap();
                    let (ci, cv) = make_const(f, ty, c)?;
                    consts.push(ci);
                    cv
                }
                _ => a,
            };
            vals.push(v);
        }
        if let Some((_, np)) = new_params.iter().find(|(x, _)| *x == tbc.block) {
            for &(pi, _) in np {
                vals.push(args[pi]);
            }
        }
        let l = f.make_list(&vals);
        *edge_mut(f, pt, e as usize) = BlockCall { block: tbc.block, args: l };
        if !consts.is_empty() {
            let pb = f.layout.iter().copied().find(|&x| f.terminator(x) == Some(pt)).unwrap();
            // Constants have no operands and can precede an invoking call.
            let pos = f.end_insert_pos(pb);
            f.blocks[pb.index()].insts.splice(pos..pos, consts);
        }
    }
    *incoming_valid = false;
    skip.clear();
    Some(true)
}

/// Does an instruction in the dominator subtree of `s` use a param of `b`
/// or a value defined by `body`?
fn region_uses(f: &Function, dt: &whizzler_ir::analysis::DomTree, s: Block, b: Block, body: &[Inst]) -> bool {
    let mut stack: SmallVec<[Block; 8]> = SmallVec::from_slice(&[s]);
    while let Some(u) = stack.pop() {
        for &i in f.block_insts(u) {
            let mut hit = false;
            f.for_each_arg(i, |v| match f.values[f.resolve(v).index()].def {
                ValueDef::Result(d, _) if body.contains(&d) => hit = true,
                ValueDef::Param(pb, _) if pb == b => hit = true,
                _ => {}
            });
            if hit {
                return true;
            }
        }
        stack.extend(dt.children[u.index()].iter().copied());
    }
    false
}

/// Gives instruction `i` private copies of its value lists.
/// Recomputes the body value `v` of a threaded block at the top of its
/// successor `x` (operands defined in the body first); returns the copy.
fn clone_body_value(f: &mut Function, body: &[Inst], x: Block, v: Value, clones: &mut SmallVec<[(Block, Value, Value); 4]>) -> Value {
    if let Some(&(_, _, n)) = clones.iter().find(|&&(cx, o, _)| cx == x && o == v) {
        return n;
    }
    let ValueDef::Result(d, _) = f.values[v.index()].def else { return v };
    let mut ops: SmallVec<[Value; 2]> = SmallVec::new();
    f.for_each_arg(d, |a| ops.push(f.resolve(a)));
    let mut map: SmallVec<[(Value, Value); 2]> = SmallVec::new();
    for a in ops {
        if matches!(f.values[a.index()].def, ValueDef::Result(ad, _) if body.contains(&ad)) {
            let n = clone_body_value(f, body, x, a, clones);
            map.push((a, n));
        }
    }
    let data = *f.inst(d);
    let ty = f.value_type(v);
    let (ni, nv) = make_single_result_inst(f, data, ty);
    f.copy_loc(d, ni);
    resolve_args(f, ni);
    f.map_args(ni, |a| map.iter().find(|&&(o, _)| o == a).map_or(a, |&(_, n)| n));
    // After the copies it depends on (inserted at the top before it).
    let at = clones.iter().filter(|&&(cx, _, _)| cx == x).count();
    f.blocks[x.index()].insts.insert(at, ni);
    clones.push((x, v, nv));
    nv
}

pub(crate) fn clone_lists(f: &mut Function, i: Inst) {
    match *f.inst(i) {
        InstData::Call { callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::Call { callee, args };
        }
        InstData::CallIndirect { sig, callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::CallIndirect { sig, callee, args };
        }
        InstData::Return { args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::Return { args };
        }
        _ => {
            for e in 0..num_edges(f, i) {
                let bc = edge(f, i, e);
                let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
                edge_mut(f, i, e).args = f.make_list(&v);
            }
        }
    }
}
