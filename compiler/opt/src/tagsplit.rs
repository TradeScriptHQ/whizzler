//! Path splitting on enum tags.
//!
//! ```text
//! a: jump m(p, 0)            a: jump m(p, 0)
//! c: jump m(h, 2)            c: jump m'(h, 2)     (m' = copy of the region)
//! d: jump m(0, 255)          d: jump m''(0, 255)
//! m(x, tag): ...tag == 255?...tag == 2?...  (tested again and again below)
//! ```
//! When a merge block's parameter is a constant on some incoming edges and
//! the code it dominates tests that parameter several times (an inlined
//! enum: `Option<Ident>` whose `Ident` is itself an enum, matched, used,
//! then dropped by matching again), the dominated region is cloned for each
//! constant. In each copy the tag is a constant, so constant folding keeps
//! only that variant's path; the original keeps the non-constant edges.
//! Values from different variants then stop meeting in phis, which lets
//! later passes see, e.g., that a pointer reaching a `dealloc` is always the
//! one a clone allocated.
//!
//! The same split is made when the constant edges carry a fresh allocation
//! into a region that frees (see `fresh` below).

use whizzler_ir::analysis::DomTree;
use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::unroll::remap_inst;
use crate::util::*;

const MAX_REGION: usize = 400;
const MAX_COPIES: usize = 2;

/// The edge passes a `__rust_alloc` result, possibly wrapped in `nonnull`.
fn edge_carries_alloc(f: &Function, decls: &ModuleDecls, args: ValueList) -> bool {
    f.list(args).iter().any(|&a| {
        let mut a = f.resolve(a);
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(a) {
            a = f.resolve(arg);
        }
        matches!(f.value_inst_data(a), Some(&InstData::Call { callee, .. }) if crate::heapfwd::callee_is(decls, callee, "__rust_alloc"))
    })
}

fn frees(f: &Function, decls: &ModuleDecls, blocks: &[Block]) -> bool {
    blocks.iter().any(|&b| {
        f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Call { callee, .. } if crate::heapfwd::callee_is(decls, callee, "__rust_dealloc")))
    })
}

fn has_calling_loop(f: &Function, root: Block, hot: &[Block]) -> bool {
    let mut calls = hot.iter().copied().filter(|&b| f.block_insts(b).iter().any(|&i| f.inst(i).is_call()));
    let Some(first) = calls.next() else { return false };
    let ana = analyses_loops(f);
    let li = ana.loop_info();
    std::iter::once(first).chain(calls).any(|b| {
        li.block_loop[b.index()].is_some_and(|i| ana.dom_tree().dominates(root, li.loops[i as usize].header))
    })
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !f.layout.iter().skip(1).any(|&b| !f.block_params(b).is_empty()) {
        return false;
    }
    let limit = f.num_live_insts() * 3 / 2 + 200;
    let mut changed = false;
    for _ in 0..4 {
        if (changed && f.num_live_insts() > limit) || !split_one(f, cx.decls) {
            break;
        }
        changed = true;
        crate::run_passes(&["cfg_simplify", "instcombine", "dce", "cfg_simplify"], f, cx);
    }
    changed
}

/// Collect the subtree in clone order and its non-panic blocks in the same
/// order. Only non-panic instructions other than invoke count toward the limit.
fn collect_region(f: &Function, dt: &DomTree, root: Block, cleanup: &[bool], blocks: &mut Vec<Block>, hot: &mut Vec<Block>) -> bool {
    blocks.clear();
    hot.clear();
    blocks.push(root);
    let mut size = 0;
    let mut k = 0;
    while k < blocks.len() {
        let b = blocks[k];
        if cleanup.is_empty() || !cleanup[b.index()] {
            size += f.block_insts(b).len() - usize::from(matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Invoke { .. })));
            if size > MAX_REGION {
                return false;
            }
            hot.push(b);
        }
        blocks.extend_from_slice(&dt.children[b.index()]);
        k += 1;
    }
    true
}

/// A cold terminal block can serve all copies when its only inputs from a
/// copy arrive as block arguments. In dominator-tree order any other such
/// input must have been defined in an earlier block of the region. The
/// exit's own definitions, including a landing pad, stay with the exit.
fn share_cold_exits(f: &Function, region: &mut Vec<Block>, cleanup: &[bool]) {
    let cold_exit = |b: Block| match f.terminator(b).map(|t| f.inst(t)) {
        Some(InstData::Trap { .. }) => true,
        Some(InstData::Return { .. }) => f.blocks[b.index()].cold || cleanup.get(b.index()) == Some(&true),
        _ => false,
    };
    if !region[1..].iter().copied().any(cold_exit) {
        return;
    }
    let root = region[0];
    let mut copied = BitSet::new(f.values.len());
    region.retain(|&b| {
        if b != root && cold_exit(b) {
            let needs_copy = f.block_insts(b).iter().any(|&i| {
                let mut uses_copy = false;
                f.for_each_arg(i, |v| uses_copy |= copied.contains(f.resolve(v).index()));
                uses_copy
            });
            if !needs_copy {
                return false;
            }
        }
        for &v in f.block_params(b) {
            copied.insert(v.index());
        }
        for &i in f.block_insts(b) {
            for v in f.inst_results(i) {
                copied.insert(v.index());
            }
        }
        true
    });
}

/// Test operands and cast edges, in the same block/instruction order as the
/// hot region. Reuse them when several parameters have constant inputs.
#[derive(Default)]
struct TagUses {
    casts: Vec<(Value, Value)>,
    tests: Vec<Value>,
}

impl TagUses {
    fn collect(&mut self, f: &Function, hot: &[Block]) {
        self.casts.clear();
        self.tests.clear();
        for &b in hot {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::Trunc | UnaryOp::Uext | UnaryOp::Sext, arg, .. } => {
                        self.casts.push((f.resolve(arg), f.first_result(i)));
                    }
                    InstData::Icmp { args: [x, y], .. } => {
                        // A tag parameter or the result of a cast is never an iconst.
                        if f.iconst_value(y).is_some() {
                            self.tests.push(f.resolve(x));
                        } else if f.iconst_value(x).is_some() {
                            self.tests.push(f.resolve(y));
                        }
                    }
                    InstData::Switch { arg, .. } | InstData::Brif { cond: arg, .. } => self.tests.push(f.resolve(arg)),
                    _ => {}
                }
            }
        }
    }

    fn tested_twice(&self, tag: Value) -> bool {
        if self.tests.len() < 2 {
            return false;
        }
        let mut views = SmallVec::<[Value; 4]>::from_slice(&[tag]);
        for _ in 0..2 {
            let before = views.len();
            for &(arg, result) in &self.casts {
                if views.contains(&arg) && !views.contains(&result) {
                    views.push(result);
                }
            }
            if views.len() == before {
                break;
            }
        }
        self.tests.iter().filter(|v| views.contains(v)).nth(1).is_some()
    }
}

fn split_one(f: &mut Function, decls: &ModuleDecls) -> bool {
    let entry = match f.entry_block() {
        Some(e) => e,
        None => return false,
    };
    // Fast pre-check: some non-entry edge must pass a constant argument to a
    // block parameter before computing CFG + DomTree.
    let mut any_const_arg = false;
    'pre: for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        f.for_each_dest(t, |bc| {
            if !any_const_arg && bc.block != entry && !bc.args.is_empty() && f.list(bc.args).iter().any(|&a| iconst_of(f, a).is_some()) {
                any_const_arg = true;
            }
        });
        if any_const_arg {
            break 'pre;
        }
    }
    if !any_const_arg {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dom_tree());
    let mut cleanup = None;
    let mut region = Vec::new();
    let mut hot = Vec::new();
    let mut uses = TagUses::default();
    let mut incoming = SmallVec::<[_; 4]>::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if b == entry || !dt.is_reachable(b) || cfg.preds(b).len() < 2 || f.block_params(b).is_empty() {
            continue;
        }
        // Not a loop header.
        if cfg.preds(b).iter().any(|&p| dt.dominates(b, p)) {
            continue;
        }
        // Keep predecessor and edge order: the last all-constant group stays
        // in the original region. Parallel edges can pass different arguments.
        incoming.clear();
        for &p in cfg.preds(b) {
            let Some(term) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, term) {
                let bc = edge(f, term, e);
                if bc.block == b {
                    incoming.push((term, e, bc.args));
                }
            }
        }
        let mut have_region = false;
        let mut has_free = None;
        let mut calling_loop = None;
        'param: for (ti, &t) in f.block_params(b).iter().enumerate() {
            let mut groups = SmallVec::<[u128; MAX_COPIES + 1]>::new();
            let mut nonconst = false;
            for &(_, _, args) in &incoming {
                if let Some((_, c)) = iconst_of(f, f.list(args)[ti]) {
                    if !groups.contains(&c) {
                        groups.push(c);
                    }
                } else {
                    nonconst = true;
                }
                if groups.len() > MAX_COPIES + usize::from(!nonconst) {
                    continue 'param;
                }
            }
            // Without non-constant edges, the original keeps the last group.
            if !nonconst {
                groups.pop();
            }
            if groups.is_empty() {
                continue;
            }
            if !have_region {
                let pads = cleanup.get_or_insert_with(|| if decls.unwind { whizzler_ir::unwind::cleanup_blocks(f) } else { Vec::new() });
                if !collect_region(f, dt, b, pads, &mut region, &mut hot) {
                    break;
                }
                uses.collect(f, &hot);
                have_region = true;
            }
            // Tested again and again; or: these edges bring a fresh
            // allocation (the `Error` a constructor just built, with its
            // constant length) to a region that frees, where it meets
            // pointers of unknown origin. In its own copy `heap2stack`
            // sees the allocation and its deallocation alone.
            let mut fresh = || {
                nonconst
                    && *has_free.get_or_insert_with(|| frees(f, decls, &hot))
                    && incoming.iter().all(|&(_, _, args)| iconst_of(f, f.list(args)[ti]).is_none() || edge_carries_alloc(f, decls, args))
            };
            if !uses.tested_twice(t) && !fresh() {
                continue;
            }
            // On x86-64, avoid copying a calling loop just to fold tag tests
            // around it. A separate allocation lifetime can still pay for a copy.
            if decls.x86_64 && *calling_loop.get_or_insert_with(|| has_calling_loop(f, b, &hot)) && !fresh() {
                continue;
            }

            share_cold_exits(f, &mut region, cleanup.as_deref().unwrap_or_default());
            for c in groups {
                let nb = clone_region(f, &region);
                for &(term, e, args) in &incoming {
                    if iconst_of(f, f.list(args)[ti]).is_some_and(|(_, v)| v == c) {
                        edge_mut(f, term, e).block = nb;
                    }
                }
            }
            return true;
        }
    }
    false
}

/// Clones the selected region and returns the copy of its root. Edges
/// leaving the region (including those to shared exits) keep their targets.
fn clone_region(f: &mut Function, r: &[Block]) -> Block {
    clone_blocks(f, r)[&r[0]]
}

/// Clones `r` (edges between its blocks go to the copies, other edges keep
/// their targets); returns the block map.
pub(crate) fn clone_blocks(f: &mut Function, r: &[Block]) -> FxHashMap<Block, Block> {
    let mut bmap: FxHashMap<Block, Block> = FxHashMap::default();
    let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
    bmap.reserve(r.len());
    vmap.reserve(r.iter().map(|&b| f.block_params(b).len() + f.block_insts(b).len()).sum());
    for &b in r {
        let nb = f.create_block();
        f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
        for j in 0..f.block_params(b).len() {
            let p = f.block_params(b)[j];
            let np = f.append_block_param(nb, f.value_type(p));
            vmap.insert(p, np);
        }
        bmap.insert(b, nb);
    }
    let first_copy = f.insts.len();
    for &b in r {
        let nb = bmap[&b];
        let len = f.block_insts(b).len();
        f.blocks[nb.index()].insts.reserve(len);
        for k in 0..len {
            let i = f.block_insts(b)[k];
            let d = *f.inst(i);
            let ni = match f.num_results(i) {
                0 => f.make_inst(d, &[]),
                1 => {
                    let old = f.first_result(i);
                    let ni = f.make_inst(d, &[f.value_type(old)]);
                    vmap.insert(old, f.first_result(ni));
                    ni
                }
                _ => {
                    let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
                    let ni = f.make_inst(d, &tys);
                    vmap.extend(f.inst_results(i).zip(f.inst_results(ni)));
                    ni
                }
            };
            f.copy_loc(i, ni);
            f.append_inst(nb, ni);
        }
    }
    for ni in (first_copy..f.insts.len()).map(Inst::new) {
        remap_inst(f, ni, &vmap);
        if f.inst(ni).is_terminator() {
            f.for_each_dest_mut(ni, |bc| {
                if let Some(&dest) = bmap.get(&bc.block) {
                    bc.block = dest;
                }
            });
        }
    }
    f.layout.extend(r.iter().map(|b| bmap[b]));
    bmap
}
