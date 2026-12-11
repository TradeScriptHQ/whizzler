//! Unrolling of loops with a runtime trip count.
//!
//! ```text
//!                                    D(p, s): r = end - p
//!                                             brif r uge 4*k, U, H(p, s)
//! H(p, s): brif p != end, B, E   =>   U:      (H + B) x 4, chained, no tests
//! B:       ...; jump H(p + k, s')             jump D(p + 4k, s'''')
//!                                    H(p, s): brif p != end, B, E   (rest)
//!                                    B:       ...; jump H(p + k, s')
//! ```
//! For two-block loops (a header `H` that only exits, and one body block
//! `B` jumping back) whose exit test is `p != end` / `p == end` on a header
//! param `p` advanced by a constant `k` on the back edge, with `end` defined
//! outside the loop (slice iterators, `for i in 0..n`). If `end - p >= 4k`
//! (unsigned), none of the next four iterations can exit: each `p + j*k`
//! with `j < 4` differs from `end`. The unrolled copies then skip three
//! tests and branches out of four, and constant folding merges the pointer
//! increments into load/store offsets. The original loop runs the rest.
//!
//! A step with the sign bit set counts down (`k = -m`, reversed slice
//! iterators): the distance left is then `p - end`, tested against `4m`.
//! Steps whose fourfold does not fit the type are left alone, since the
//! guard constant would wrap. So are the scalar loops that finish a
//! vectorized one ([`crate::vectorize::is_vector_tail`]): they run fewer
//! iterations than one vector step.

use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::unroll::remap_inst;
use crate::util::*;

const FACTOR: usize = 4;
const MAX_BODY: usize = 24;

/// Direction and guard distance of a step: (counts down, `FACTOR * |step|`),
/// or `None` if that distance does not fit `ty` or its IR immediate.
fn guard_distance(ty: Type, step: u128) -> Option<(bool, u128)> {
    let step = mask(ty, step);
    let down = sign_extend(ty, step) < 0;
    let mag = if down { mask(ty, step.wrapping_neg()) } else { step };
    let dist = mag.checked_mul(FACTOR as u128)?;
    (mag != 0 && mask(ty, dist) == dist && const_data(ty, dist).is_some()).then_some((down, dist))
}

/// True if `f` has a 1- or 2-block loop small enough for runtime unrolling
/// that contains a `select` (so canonicalizing reductions via `instcombine`
/// before `find` could actually help).
fn has_small_loop_with_select(f: &Function) -> bool {
    let ana = crate::util::analyses_loops(f);
    ana.loop_info().loops.iter().any(|l| {
        (l.blocks.len() == 1 || l.blocks.len() == 2)
            && l.blocks.iter().map(|&b| f.block_size(b)).sum::<usize>() <= MAX_BODY + 8
            && l.blocks.iter().any(|&b| {
                f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::Select { .. }))
            })
    })
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    if cx.decls.func_by_name(&f.name).is_some_and(|id| {
        let d = cx.decls.func(id);
        d.cold || d.drop_glue
    }) {
        return false;
    }
    let mut changed = false;
    let mut done: Vec<Block> = Vec::new();
    let mut ran_canon = false;
    for _ in 0..8 {
        let Some(plan) = find(f, &done) else {
            // Canonical reductions (`c ? a + x : a` -> `a + (c ? x : 0)`) only
            // matter when a small candidate loop actually has a `select`.
            if !ran_canon && has_small_loop_with_select(f) {
                ran_canon = true;
                let c = crate::run_pass("instcombine", f, cx);
                let d = crate::run_pass("dce", f, cx);
                if c || d {
                    continue;
                }
            }
            break;
        };
        if !ran_canon && has_small_loop_with_select(f) {
            ran_canon = true;
            crate::run_pass("instcombine", f, cx);
            crate::run_pass("dce", f, cx);
            let Some(plan) = find(f, &done) else { break };
            done.push(plan.h);
            apply(f, &plan);
            changed = true;
            continue;
        }
        done.push(plan.h);
        apply(f, &plan);
        changed = true;
    }
    if changed {
        crate::run_pass("instcombine", f, cx);
        crate::run_pass("dce", f, cx);
    }
    changed
}

struct Plan {
    h: Block,
    /// The body block, or `h` itself for a bottom-tested single-block loop
    /// (`H: ...; brif p' != end, H(..), E`).
    b: Block,
    /// Index of the induction param in H.
    iv: usize,
    step: u128,
    end: Value,
}

fn find(f: &Function, done: &[Block]) -> Option<Plan> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dom_tree(), ana.loop_info());
    'l: for l in li.loops.iter().rev() {
        if !(l.blocks.len() == 2 || l.blocks.len() == 1) || done.contains(&l.header) {
            continue;
        }
        let h = l.header;
        if l.blocks.len() == 1 {
            if let Some(p) = find_self_loop(f, h) {
                return Some(p);
            }
            continue;
        }
        let b = *l.blocks.iter().find(|&&x| x != h)?;
        if f.blocks[h.index()].cold || f.blocks[b.index()].cold {
            continue;
        }
        // H: ...; brif c, B, E (either order). B: ...; jump H(args).
        let ht = f.terminator(h)?;
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { continue };
        let stay_then = then_dest.block == b;
        if !(stay_then ^ (else_dest.block == b)) || !(if stay_then { else_dest.block != h } else { then_dest.block != h }) {
            continue;
        }
        if !(if stay_then { then_dest.args.is_empty() } else { else_dest.args.is_empty() }) {
            continue;
        }
        let bt = f.terminator(b)?;
        let InstData::Jump { dest } = *f.inst(bt) else { continue };
        if dest.block != h || cfg.preds(b).len() != 1 {
            continue;
        }
        let size = f.block_size(h) + f.block_size(b);
        if size > MAX_BODY {
            continue;
        }
        // No calls (code growth for little gain), nothing volatile, no fdiv
        // or sqrt (throughput-bound loops: unrolling them measured slower).
        for &x in [h, b].iter() {
            for &i in f.block_insts(x) {
                let d = f.inst(i);
                if d.is_call() || matches!(d, InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE)) || matches!(d, InstData::Binary { op: BinaryOp::Fdiv, .. } | InstData::Unary { op: UnaryOp::Sqrt, .. }) {
                    continue 'l;
                }
            }
        }
        // Exit test: stay while `p != end` (or exit when `p == end`).
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) else { continue };
        let stay_ne = matches!((cc, stay_then), (IntCC::Ne, true) | (IntCC::Eq, false));
        if !stay_ne {
            continue;
        }
        let params = f.block_params(h);
        let strip = |v: Value| {
            let mut v = f.resolve(v);
            while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
                v = f.resolve(arg);
            }
            v
        };
        let (xs, ys) = (strip(x), strip(y));
        let (iv, end) = if let Some(k) = params.iter().position(|&p| p == xs) {
            (k, f.resolve(y))
        } else if let Some(k) = params.iter().position(|&p| p == ys) {
            (k, f.resolve(x))
        } else {
            continue;
        };
        // `end` from outside the loop.
        if let Some(ei) = f.value_inst(end)
            && [h, b].iter().any(|&blk| f.block_insts(blk).contains(&ei))
        {
            continue;
        }
        if [h, b].iter().any(|&blk| f.block_params(blk).contains(&end)) {
            continue;
        }
        // Back edge: iv + step.
        let a = strip(f.list(dest.args)[iv]);
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) = f.value_inst_data(a) else { continue };
        let pv = params[iv];
        let step = if strip(p) == pv {
            iconst_of(f, q)
        } else if strip(q) == pv {
            iconst_of(f, p)
        } else {
            None
        };
        let Some((ty, step)) = step else { continue };
        if step == 0 || ty != f.value_type(pv) || !f.value_type(pv).is_int() || guard_distance(ty, step).is_none() {
            continue;
        }
        // Header values must not be used after the loop except through the
        // exit edge's arguments (the copies never exit).
        let _ = &dt;
        if crate::vectorize::is_vector_tail(f, cfg, h, iv) {
            continue;
        }
        return Some(Plan { h, b, iv, step, end });
    }
    None
}

/// `H(..): ...; brif c, H(back..), E(..)` with `c` = `p' != end` (or the
/// `==` form exiting), `p'` = `p + k` the back-edge value of param `p`.
fn find_self_loop(f: &Function, h: Block) -> Option<Plan> {
    if f.blocks[h.index()].cold || f.block_size(h) > MAX_BODY {
        return None;
    }
    for &i in f.block_insts(h) {
        let d = f.inst(i);
        if d.is_call() || matches!(d, InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE)) || matches!(d, InstData::Binary { op: BinaryOp::Fdiv, .. } | InstData::Unary { op: UnaryOp::Sqrt, .. }) {
            return None;
        }
    }
    let ht = f.terminator(h)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return None };
    let (back, stay_then) = if then_dest.block == h && else_dest.block != h {
        (then_dest, true)
    } else if else_dest.block == h && then_dest.block != h {
        (else_dest, false)
    } else {
        return None;
    };
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(cond)? else { return None };
    if !matches!((cc, stay_then), (IntCC::Ne, true) | (IntCC::Eq, false)) {
        return None;
    }
    let strip = |v: Value| {
        let mut v = f.resolve(v);
        while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = f.resolve(arg);
        }
        v
    };
    let params = f.block_params(h);
    let args: SmallVec<[Value; 8]> = f.list(back.args).iter().map(|&v| strip(v)).collect();
    // The tested value is the back-edge value of some param: p' = p + k.
    let (xs, ys) = (strip(x), strip(y));
    let (iv, end) = if let Some(k) = args.iter().position(|&a| a == xs) {
        (k, f.resolve(y))
    } else {
        let k = args.iter().position(|&a| a == ys)?;
        (k, f.resolve(x))
    };
    if f.value_inst(end).is_some_and(|ei| f.block_insts(h).contains(&ei)) || params.contains(&end) {
        return None;
    }
    let pv = params[iv];
    let &InstData::Binary { op: BinaryOp::Iadd, args: [a, c] } = f.value_inst_data(args[iv])? else { return None };
    let step = if strip(a) == pv { iconst_of(f, c) } else if strip(c) == pv { iconst_of(f, a) } else { None };
    let (ty, step) = step?;
    if step == 0 || ty != f.value_type(pv) || guard_distance(ty, step).is_none() {
        return None;
    }
    // H's values reach the outside only through the exit edge's arguments.
    let mut in_loop = BitSet::new(f.blocks.len());
    in_loop.insert(h.index());
    if crate::unroll::loop_values_used_outside(f, &[h], &in_loop) {
        return None;
    }
    Some(Plan { h, b: h, iv, step, end })
}

/// Params that are integer add reductions (`acc' = acc + x`, `acc` used
/// only by that add, `acc'` only on the back edge and, for a bottom-tested
/// loop, as an exit argument): they get one partial sum per copy.
fn reductions(f: &Function, p: &Plan, body: &[Inst], back: &[Value], exit_args: &[Value]) -> Vec<(usize, Value)> {
    let hparams = f.block_params(p.h);
    let mut uses: FxHashMap<Value, usize> = FxHashMap::default();
    let count = |v: Value, uses: &mut FxHashMap<Value, usize>| *uses.entry(f.resolve(v)).or_default() += 1;
    for &i in body {
        f.for_each_arg(i, |v| count(v, &mut uses));
    }
    for &blk in [p.h, p.b].iter() {
        if let Some(t) = f.terminator(blk)
            && let InstData::Brif { cond, .. } = *f.inst(t)
        {
            count(cond, &mut uses);
        }
    }
    let mut out = Vec::new();
    for (r, &pr) in hparams.iter().enumerate() {
        if r == p.iv || !f.value_type(pr).is_int() || f.value_type(pr) == Type::I128 {
            continue;
        }
        let nv = f.resolve(back[r]);
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(nv) else { continue };
        let (a, b) = (f.resolve(a), f.resolve(b));
        if !(a == pr) ^ (b == pr) {
            continue;
        }
        // acc used once (the add); acc' not used in the loop body.
        if uses.get(&pr).copied().unwrap_or(0) != 1 || uses.get(&nv).copied().unwrap_or(0) != 0 {
            continue;
        }
        // Another IV carrying either value needs the full sum for that
        // iteration. A single lane's partial would be observable there.
        if back.iter().enumerate().any(|(k, &v)| k != r && [pr, nv].contains(&f.resolve(v))) {
            continue;
        }
        if exit_args.iter().any(|&v| f.resolve(v) == pr) {
            continue;
        }
        out.push((r, nv));
    }
    out
}

/// At each group test an aligned ascending IV is still a multiple of
/// `span`. Thus `(end - iv) mod 2^w < span` exactly when end and iv
/// have the same bits above the group boundary. Compute those bits of
/// end once on entry, including when the counter will wrap.
fn aligned_limit(f: &mut Function, p: &Plan, ty: Type, span: u128) -> Option<Value> {
    if !span.is_power_of_two() || ty.bits() > 64 {
        return None;
    }
    let ana = analyses(f);
    let mut entries = ana.cfg.preds(p.h).iter().copied().filter(|&pred| pred != p.b);
    let pre = entries.next()?;
    if entries.next().is_some() {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(f.terminator(pre)?) else { return None };
    let (_, start) = iconst_of(f, f.list(dest.args)[p.iv])?;
    if start & (span - 1) != 0 {
        return None;
    }
    let (ki, kv) = make_const(f, ty, mask(ty, !(span - 1)))?;
    let (ai, av) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Band, args: [p.end, kv] }, ty);
    let at = f.end_insert_pos(pre);
    f.blocks[pre.index()].insts.splice(at..at, [ki, ai]);
    Some(av)
}

fn apply(f: &mut Function, p: &Plan) {
    let (h, b) = (p.h, p.b);
    let ty = f.value_type(f.block_params(h)[p.iv]);
    let (down, dist) = guard_distance(ty, p.step).expect("checked by find");
    let limit = if down { None } else { aligned_limit(f, p, ty, dist) };
    let hparams: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
    let single = h == b;
    let body: Vec<Inst> = if single {
        f.block_insts(h).iter().copied().filter(|&i| !f.inst(i).is_terminator()).collect()
    } else {
        f.block_insts(h).iter().chain(f.block_insts(b)).copied().filter(|&i| !f.inst(i).is_terminator()).collect()
    };
    let bt = f.terminator(b).unwrap();
    let (back, exit_args): (SmallVec<[Value; 8]>, SmallVec<[Value; 8]>) = match *f.inst(bt) {
        InstData::Jump { dest } => (f.list(dest.args).iter().copied().collect(), SmallVec::new()),
        InstData::Brif { then_dest, else_dest, .. } => {
            let (bc, ec) = if then_dest.block == h { (then_dest, else_dest) } else { (else_dest, then_dest) };
            (f.list(bc.args).iter().copied().collect(), f.list(ec.args).iter().copied().collect())
        }
        _ => unreachable!(),
    };
    let red = reductions(f, p, &body, &back, &exit_args);
    let nr = red.len();
    // D: the new loop entry; params = H's params + (FACTOR-1) partials per reduction.
    let d = f.create_block();
    let dparams: SmallVec<[Value; 8]> = hparams.iter().map(|&v| f.append_block_param(d, f.value_type(v))).collect();
    let mut extra: Vec<SmallVec<[Value; 4]>> = Vec::new(); // per reduction: partials 1..FACTOR
    for &(r, _) in &red {
        let t = f.value_type(hparams[r]);
        extra.push((1..FACTOR).map(|_| f.append_block_param(d, t)).collect());
    }
    let u = f.create_block();
    let div = dparams[p.iv];
    // Distance left to `end`, in the direction the induction value moves.
    let cmp = if let Some(end) = limit {
        InstData::Icmp { cc: IntCC::Ne, args: [div, end] }
    } else {
        let left = if down { [div, p.end] } else { [p.end, div] };
        let (ri, rv) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Isub, args: left }, ty);
        let (ki, kv) = make_const(f, ty, dist).unwrap();
        f.append_inst(d, ri);
        f.append_inst(d, ki);
        InstData::Icmp { cc: IntCC::Uge, args: [rv, kv] }
    };
    let (ci, cv) = make_single_result_inst(f, cmp, Type::I8);
    f.append_inst(d, ci);
    // Combines partial sums `parts[k]` of reduction k into one value each,
    // appended to block `blk`.
    let combine = |f: &mut Function, blk: Block, parts: &[SmallVec<[Value; 4]>]| -> Vec<Value> {
        let mut out = Vec::new();
        for ps in parts {
            let mut acc = ps[0];
            for &q in &ps[1..] {
                let (ai, av) = make_single_result_inst(f, InstData::Binary { op: BinaryOp::Iadd, args: [acc, q] }, f.value_type(acc));
                f.append_inst(blk, ai);
                acc = av;
            }
            out.push(acc);
        }
        out
    };
    // D -> H (the rest): combine the partials first.
    let mut d2_block: Option<Block> = None;
    let to_h = if nr == 0 {
        f.block_call(h, &dparams)
    } else {
        let d2 = f.create_block();
        let parts: Vec<SmallVec<[Value; 4]>> = red
            .iter()
            .zip(&extra)
            .map(|(&(r, _), ex)| std::iter::once(dparams[r]).chain(ex.iter().copied()).collect())
            .collect();
        let sums = combine(f, d2, &parts);
        let mut args: SmallVec<[Value; 8]> = dparams.clone();
        for (k, &(r, _)) in red.iter().enumerate() {
            args[r] = sums[k];
        }
        let jc = f.block_call(h, &args);
        let j = f.make_inst(InstData::Jump { dest: jc }, &[]);
        f.append_inst(d2, j);
        let pos = f.layout.iter().position(|&x| x == h).unwrap();
        f.layout.insert(pos, d2);
        d2_block = Some(d2);
        f.block_call(d2, &[])
    };
    let to_u = f.block_call(u, &[]);
    let br = f.make_inst(InstData::Brif { cond: cv, then_dest: to_u, else_dest: to_h }, &[]);
    f.append_inst(d, br);
    // U: FACTOR copies; reduction k of copy j uses partial j.
    let mut cur: SmallVec<[Value; 8]> = dparams.clone();
    let mut partial: Vec<SmallVec<[Value; 4]>> =
        red.iter().zip(&extra).map(|(&(r, _), ex)| std::iter::once(dparams[r]).chain(ex.iter().copied()).collect()).collect();
    let mut last_map: FxHashMap<Value, Value> = FxHashMap::default();
    for j in 0..FACTOR {
        let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
        for (&hp, &c) in hparams.iter().zip(&cur) {
            vmap.insert(hp, c);
        }
        for (k, &(r, _)) in red.iter().enumerate() {
            vmap.insert(hparams[r], partial[k][j]);
        }
        for &i in &body {
            let dd = *f.inst(i);
            let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
            let ni = f.make_inst(dd, &tys);
            f.copy_loc(i, ni);
            let olds: SmallVec<[Value; 2]> = f.inst_results(i).collect();
            for (k, o) in olds.iter().enumerate() {
                let nr_ = f.result(ni, k);
                vmap.insert(*o, nr_);
            }
            remap_inst(f, ni, &vmap);
            f.append_inst(u, ni);
        }
        cur = back.iter().map(|&v| crate::unroll::remap_value(f, &vmap, v)).collect();
        for (k, &(_, nv)) in red.iter().enumerate() {
            partial[k][j] = crate::unroll::remap_value(f, &vmap, nv);
        }
        last_map = vmap;
    }
    // Back-edge args to D: H's params (reductions: partial 0) + partials.
    let mut dargs: SmallVec<[Value; 8]> = cur.clone();
    for (k, &(r, _)) in red.iter().enumerate() {
        dargs[r] = partial[k][0];
    }
    for ps in &partial {
        dargs.extend(ps[1..].iter().copied());
    }
    if single {
        // The last copy keeps the exit test; its back edge goes to D, its
        // exit goes through a block that combines the partials.
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(bt) else { unreachable!() };
        let c2 = crate::unroll::remap_value(f, &last_map, cond);
        let back_call = f.block_call(d, &dargs);
        let (exit_bc, back_then) = if then_dest.block == h { (else_dest, true) } else { (then_dest, false) };
        let mut eargs: SmallVec<[Value; 8]> = f.list(exit_bc.args).iter().map(|&v| crate::unroll::remap_value(f, &last_map, v)).collect();
        let exit_call = if nr == 0 {
            f.block_call(exit_bc.block, &eargs)
        } else {
            let x = f.create_block();
            let sums = combine(f, x, &partial);
            for a in eargs.iter_mut() {
                for (k, &(_, nv)) in red.iter().enumerate() {
                    if *a == crate::unroll::remap_value(f, &last_map, nv) || *a == partial[k][FACTOR - 1] {
                        *a = sums[k];
                    }
                }
            }
            let jc = f.block_call(exit_bc.block, &eargs);
            let j = f.make_inst(InstData::Jump { dest: jc }, &[]);
            f.append_inst(x, j);
            f.layout.push(x);
            f.block_call(x, &[])
        };
        let (td, ed) = if back_then { (back_call, exit_call) } else { (exit_call, back_call) };
        let nt = f.make_inst(InstData::Brif { cond: c2, then_dest: td, else_dest: ed }, &[]);
        f.append_inst(u, nt);
    } else {
        let to_d = f.block_call(d, &dargs);
        let j = f.make_inst(InstData::Jump { dest: to_d }, &[]);
        f.append_inst(u, j);
    }
    // Entry edges of H (from outside the loop) now enter D (partials 0).
    let zeros: Vec<Value> = if nr == 0 {
        Vec::new()
    } else {
        let entry = f.entry_block().unwrap();
        red.iter()
            .map(|&(r, _)| {
                let t = f.value_type(hparams[r]);
                let (zi, zv) = make_const(f, t, 0).unwrap();
                f.blocks[entry.index()].insts.insert(0, zi);
                zv
            })
            .collect()
    };
    for &blk in &f.layout.clone() {
        if blk == b || blk == h || blk == u || blk == d || Some(blk) == d2_block {
            continue;
        }
        let Some(t) = f.terminator(blk) else { continue };
        for e in 0..num_edges(f, t) {
            let bc = edge(f, t, e);
            if bc.block == h {
                let mut args: SmallVec<[Value; 8]> = f.list(bc.args).iter().copied().collect();
                for &z in &zeros {
                    for _ in 1..FACTOR {
                        args.push(z);
                    }
                }
                let nb = f.block_call(d, &args);
                *edge_mut(f, t, e) = nb;
            }
        }
    }
    // Layout: D and U right before H.
    let pos = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(pos, u);
    f.layout.insert(pos, d);
}
