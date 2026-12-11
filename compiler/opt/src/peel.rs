//! Repeated peeling of loops that walk constant data.
//!
//! ```text
//! for (i, ch) in "&&".chars().enumerate() { .. }   (syn's peek_punct, inlined
//!                                                  with a constant token)
//! ```
//! The iterator is a pointer into read-only data and its step depends on the
//! bytes it reads (UTF-8 width), so the unroller cannot count iterations.
//! Peeling one iteration in front of the loop, with the constant entry
//! values, lets constant folding read the bytes: the peeled copy decodes
//! `'&'` and enters the loop with another constant pointer. Peeling repeats
//! while that holds; when the loop's entry edge folds away the loop is gone
//! (fully unrolled by partial evaluation). If it is still there after a few
//! peels, the function is restored.
//!
//! The byte loads may go through block params of the loop: the iterator's
//! `next()` returns an `Option<&u8>`, a param that is the pointer or 0.
//! Folding one copy takes several cleanup rounds then (each round resolves
//! one level of params), so the cleanup repeats until the loop's new entry
//! is constant again. After the last peel the copies are folded to the end
//! and `deadloop` runs: work of the last iteration that only fed the next
//! one (syn's cursor walk computing `rest`) is dead.

use whizzler_ir::analysis::{Cfg, LoopInfo};
use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{Base, decompose};
use crate::tagsplit::clone_blocks;
use crate::util::*;

const MAX_PEELS: usize = 8;
const MAX_LOOP: usize = 200;
const MAX_ROUNDS: usize = 6;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut tried: Vec<Block> = Vec::new();
    let mut changed = false;
    for _ in 0..8 {
        match peel_some_loop(f, cx, &mut tried) {
            Some(true) => changed = true,
            Some(false) => {}
            None => break,
        }
    }
    if changed {
        // The last copy may be half folded. Once it is, the cursor walk that
        // computed the unused `rest` of the last iteration is a dead loop.
        for _ in 0..MAX_ROUNDS {
            let mut ch = crate::run_pass("cfg_simplify", f, cx);
            ch |= crate::run_pass("instcombine", f, cx);
            ch |= crate::run_pass("dce", f, cx);
            if !ch {
                break;
            }
        }
        if crate::run_pass("deadloop", f, cx) {
            crate::run_pass("cfg_simplify", f, cx);
        }
    }
    changed
}

fn rodata(f: &Function, cx: &PassCtx, v: Value) -> bool {
    let (base, _) = decompose(f, v, 0);
    let Base::Sym(Symbol::Data(d)) = base else { return false };
    cx.decls.datas.get(d.index()).is_some_and(|dd| dd.kind == DataKind::ReadOnly && !matches!(dd.linkage, Linkage::Import | Linkage::Weak))
}

fn strip(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    loop {
        match f.value_inst_data(v) {
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = f.resolve(arg),
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) if iconst_of(f, b).is_some() => v = f.resolve(a),
            _ => return v,
        }
    }
}

/// The loop with header `h`, its blocks, the single entry edge, and the index
/// of a header param that walks read-only data (constant on entry, used as a
/// load address in the loop).
fn analyze(f: &Function, cx: &PassCtx, h: Block) -> Option<(Vec<Block>, Inst, usize, usize)> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, _dt, li) = (&ana.cfg, ana.dom_tree(), ana.loop_info());
    analyze_in(f, cx, h, cfg, li)
}

/// [`analyze`] with the CFG and loops of `f` at hand.
fn analyze_in(f: &Function, cx: &PassCtx, h: Block, cfg: &Cfg, li: &LoopInfo) -> Option<(Vec<Block>, Inst, usize, usize)> {
    let l = li.loops.iter().find(|l| l.header == h)?;
    let size: usize = l.blocks.iter().map(|&b| f.block_size(b)).sum();
    if size > MAX_LOOP {
        return None;
    }
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    let mut entry: Option<(Inst, usize)> = None;
    for &p in cfg.preds(h) {
        if in_loop.contains(p.index()) {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                if entry.is_some() {
                    return None;
                }
                entry = Some((t, e));
            }
        }
    }
    let (t, e) = entry?;
    let args: SmallVec<[Value; 8]> = f.list(edge(f, t, e).args).iter().copied().collect();
    let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
    // The walking param first: few loops have one, and the uses outside
    // the loop are a walk over the whole function.
    let pi = args.iter().zip(&params).position(|(&a, &p)| rodata(f, cx, a) && loads_through(f, &l.blocks, &in_loop, h, p))?;
    if !outside_uses(f, &l.blocks, &in_loop).iter().all(|&v| is_const(f, v)) {
        return None;
    }
    let mut blocks = l.blocks.clone();
    // Header first.
    blocks.retain(|&b| b != h);
    blocks.insert(0, h);
    Some((blocks, t, e, pi))
}

/// Whether the loop loads from an address derived from the header param
/// `p`: `p` plus constants, possibly through block params inside the loop
/// (the `Option<&u8>` of the iterator's `next()`: a phi of the pointer and 0).
fn loads_through(f: &Function, blocks: &[Block], in_loop: &BitSet, h: Block, p: Value) -> bool {
    let mut derived: SmallVec<[Value; 8]> = SmallVec::new();
    derived.push(p);
    loop {
        let n = derived.len();
        for &b in blocks {
            let Some(t) = f.terminator(b) else { continue };
            for k in 0..num_edges(f, t) {
                let e = edge(f, t, k);
                if e.block == h || !in_loop.contains(e.block.index()) {
                    continue;
                }
                for (&a, &q) in f.list(e.args).iter().zip(f.block_params(e.block)) {
                    if derived.contains(&strip(f, a)) && !derived.contains(&q) {
                        derived.push(q);
                    }
                }
            }
        }
        if derived.len() == n {
            break;
        }
    }
    blocks.iter().any(|&b| {
        f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Load { addr, .. } if derived.contains(&strip(f, addr))))
    })
}

fn is_const(f: &Function, v: Value) -> bool {
    matches!(f.value_inst_data(v), Some(InstData::Iconst { .. } | InstData::SymbolAddr { .. }))
}

/// Values defined in the loop and used outside it.
fn outside_uses(f: &Function, blocks: &[Block], in_loop: &BitSet) -> Vec<Value> {
    let mut def = BitSet::new(f.values.len());
    for &b in blocks {
        for &p in f.block_params(b) {
            def.insert(p.index());
        }
        for &i in f.block_insts(b) {
            for r in f.inst_results(i) {
                def.insert(r.index());
            }
        }
    }
    let mut out = Vec::new();
    for &b in &f.layout {
        if in_loop.contains(b.index()) {
            continue;
        }
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if def.contains(v.index()) && !out.contains(&v) {
                    out.push(v);
                }
            });
        }
    }
    out
}

fn peel_some_loop(f: &mut Function, cx: &PassCtx, tried: &mut Vec<Block>) -> Option<bool> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, _dt, li) = (&ana.cfg, ana.dom_tree(), ana.loop_info());
    let h = li.loops.iter().rev().map(|l| l.header).find(|&h| !tried.contains(&h) && analyze_in(f, cx, h, cfg, li).is_some())?;
    tried.push(h);
    let backup = f.clone();
    // Constants of the loop used after it move to the entry block, so they
    // dominate those uses whichever copy runs.
    {
        let (blocks, ..) = analyze_in(f, cx, h, cfg, li)?;
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &blocks {
            in_loop.insert(b.index());
        }
        let outs = outside_uses(f, &blocks, &in_loop);
        let entry = f.entry_block()?;
        for v in outs {
            let Some(i) = f.value_inst(v) else { continue };
            for &b in &blocks {
                f.blocks[b.index()].insts.retain(|&x| x != i);
            }
            f.blocks[entry.index()].insts.insert(0, i);
        }
    }
    for _ in 0..MAX_PEELS {
        let Some((blocks, t, e, _)) = analyze(f, cx, h) else { break };
        let bmap = clone_blocks(f, &blocks);
        let hc = bmap[&h];
        // The copy's back edges continue into the original loop.
        for &b in &blocks {
            let c = bmap[&b];
            let Some(ct) = f.terminator(c) else { continue };
            for k in 0..num_edges(f, ct) {
                if edge(f, ct, k).block == hc {
                    edge_mut(f, ct, k).block = h;
                }
            }
        }
        // Enter the copy instead of the loop.
        edge_mut(f, t, e).block = hc;
        // Fold the copy. One round resolves one level of block params (a
        // folded branch makes its target's params constants for the next
        // round), so repeat until the loop is gone, its new entry is
        // constant again, or nothing changes.
        for _ in 0..MAX_ROUNDS {
            let mut ch = crate::run_pass("cfg_simplify", f, cx);
            ch |= crate::run_pass("instcombine", f, cx);
            crate::run_pass("dce", f, cx);
            ch |= crate::run_pass("cfg_simplify", f, cx);
            let ana = crate::util::analyses_dom(f);
            let (cfg, dt) = (&ana.cfg, ana.dom_tree());
            if !dt.is_reachable(h) {
                return Some(true);
            }
            if !ch || analyze_in(f, cx, h, cfg, &LoopInfo::compute(f, cfg, dt)).is_some() {
                break;
            }
        }
    }
    *f = backup;
    Some(false)
}
