//! Block layout.
//!
//! Keep a loop-aware reverse post-order for lowering and register allocation.
//! The separate emission order chains clearly hotter edges inside each loop,
//! rotates small loop tests behind their latches, and groups loop bodies.
//! Then repair missed fallthroughs by rotating nearby ranges. A repair must
//! reduce the static branch count without increasing estimated taken branches
//! or disturbing the hot/cold split and loop structure.

use std::ops::Range;

use whizzler_ir::analysis::{Cfg, DomTree, LoopInfo};
use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    layout(f, Some(cx.decls))
}

pub fn layout(f: &mut Function, decls: Option<&ModuleDecls>) -> bool {
    place_blocks(f, decls, true, latch_weight())
}

fn place_blocks(f: &mut Function, decls: Option<&ModuleDecls>, place_for_emission: bool, latch_weight: bool) -> bool {
    let Some(entry) = f.entry_block() else {
        return false;
    };
    // The lowering and emission orders use the same CFG and loop analysis.
    // Compute both before changing the layout, which invalidates the cache.
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dom_tree(), ana.loop_info());
    let subtrees = loop_subtrees(li);
    let stays = |b: Block, s: Block| match li.block_loop[b.index()] {
        None => true,
        Some(l) => li.block_loop[s.index()].is_some_and(|s| subtrees[l as usize].contains(&subtrees[s as usize].start)),
    };
    let mut base = postorder(entry, f.blocks.len(), cfg, &stays);
    let cold = compute_cold_with_cfg(f, decls, cfg, &base);
    base.reverse();
    // Entry remains first, even when the whole function is cold.
    let mut order = Vec::with_capacity(base.len());
    order.push(entry);
    order.extend(base[1..].iter().copied().filter(|b| !cold.contains(b.index())));
    order.extend(base[1..].iter().copied().filter(|b| cold.contains(b.index())));

    let mut changed = order != f.layout;
    if place_for_emission {
        let emit = if order.len() <= 2 { Vec::new() } else { emission_order(f, &order, cfg, dt, li, &cold, &stays, latch_weight) };
        changed |= emit != f.emit_order;
        f.emit_order = emit;
    }
    for b in cold.iter().filter(|&b| b != entry.index()) {
        changed |= !f.blocks[b].cold;
        f.blocks[b].cold = true;
    }
    f.layout = order;
    changed
}

pub fn compute_cold(f: &Function, decls: Option<&ModuleDecls>, post: &[Block]) -> BitSet {
    compute_cold_with_cfg(f, decls, &crate::util::analyses(f).cfg, post)
}

fn compute_cold_with_cfg(f: &Function, decls: Option<&ModuleDecls>, cfg: &Cfg, post: &[Block]) -> BitSet {
    let mut cold = BitSet::new(f.blocks.len());
    for &b in post {
        let insts = f.block_insts(b);
        if f.blocks[b.index()].cold
            || matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Trap { .. }))
            || insts.iter().any(|&i| match f.inst(i) {
                InstData::LandingPad => true,
                InstData::Call { callee, .. } => {
                    decls.is_some_and(|d| d.funcs.get(callee.index()).is_some_and(|d| d.cold || d.noreturn))
                }
                _ => false,
            })
        {
            cold.insert(b.index());
        }
    }
    // A block with successors becomes cold when its last hot successor
    // disappears. Visit each cold edge once, even around back edges.
    if !cold.is_empty() {
        let mut remaining = vec![0; f.blocks.len()];
        for &b in post {
            remaining[b.index()] = cfg.succs(b).len();
        }
        let mut work: Vec<_> = cold.iter().map(Block::new).collect();
        while let Some(b) = work.pop() {
            for &p in cfg.preds(b) {
                let count = &mut remaining[p.index()];
                if *count == 0 || cold.contains(p.index()) {
                    continue;
                }
                *count -= 1;
                if *count == 0 {
                    cold.insert(p.index());
                    work.push(p);
                }
            }
        }
    }
    cold
}

/// Number the loop forest in preorder for constant-time loop containment.
fn loop_subtrees(li: &LoopInfo) -> Vec<Range<usize>> {
    if li.loops.is_empty() {
        return Vec::new();
    }
    let root = li.loops.len();
    let mut children = vec![SmallVec::<[usize; 2]>::new(); root + 1];
    for (l, lp) in li.loops.iter().enumerate() {
        children[lp.parent.map_or(root, |p| p as usize)].push(l);
    }
    let mut subtrees = vec![0..0; root + 1];
    let mut stack = vec![root];
    let mut position = 0;
    while let Some(&l) = stack.last() {
        if let Some(child) = children[l].pop() {
            subtrees[child].start = position;
            position += 1;
            stack.push(child);
        } else {
            subtrees[l].end = position;
            stack.pop();
        }
    }
    subtrees
}

/// Visit the then-edge last, or the edge staying inside the loop if only one does.
fn postorder(entry: Block, n: usize, cfg: &Cfg, stays: &impl Fn(Block, Block) -> bool) -> Vec<Block> {
    let mut post = Vec::new();
    let mut seen = BitSet::new(n);
    let mut stack = vec![(entry, cfg.succs(entry).len())];
    seen.insert(entry.index());
    while let Some((b, remaining)) = stack.last_mut() {
        if *remaining == 0 {
            post.push(*b);
            stack.pop();
            continue;
        }
        *remaining -= 1;
        let succs = cfg.succs(*b);
        let k =
            if succs.len() == 2 && !stays(*b, succs[0]) && stays(*b, succs[1]) { 1 - *remaining } else { *remaining };
        let s = succs[k];
        if seen.insert(s.index()) {
            stack.push((s, cfg.succs(s).len()));
        }
    }
    post
}

type Fallthroughs = [(Block, f64); 2];

/// The blocks the last branch of a lowered switch goes to: either can be
/// next. None after a jump table.
fn switch_fallthrough(f: &Function, sw: &SwitchData) -> (Block, Block) {
    let same = |a: BlockCall, b: BlockCall| a.block == b.block && f.list(a.args) == f.list(b.args);
    let mut cases: SmallVec<[(u64, BlockCall); 16]> = sw.cases.iter().copied().collect();
    // (Stable: the first of two equal keys wins.)
    cases.sort_by_key(|c| c.0);
    cases.dedup_by_key(|c| c.0);
    cases.retain(|c| !same(c.1, sw.default));
    let (Some(&(lo, first)), Some(&(hi, last))) = (cases.first(), cases.last()) else {
        return (sw.default.block, Block::INVALID);
    };
    let n = cases.len() as u64;
    let span = hi - lo;
    // Runs of adjacent keys with one target are one range test.
    let ranges = 1 + cases.windows(2).filter(|w| w[0].0 + 1 != w[1].0 || !same(w[0].1, w[1].1)).count();
    if n >= 3 && ranges > 1 && span < 64 {
        // One bit test selects between two targets. Holes reach the
        // default, so a second target must leave none.
        let second = cases.iter().map(|c| c.1).find(|&d| !same(d, first));
        match second {
            None => return (first.block, sw.default.block),
            Some(second) if ranges > 2 && span + 1 == n && cases.iter().all(|c| same(c.1, first) || same(c.1, second)) => {
                return (first.block, second.block);
            }
            Some(_) => {}
        }
    }
    if ranges >= 4 && span < 3 * n && span < 1 << 16 {
        (Block::INVALID, Block::INVALID)
    } else {
        // A tree of compares in ascending key order.
        (last.block, sw.default.block)
    }
}

#[allow(clippy::too_many_arguments)]
fn emission_order(
    f: &Function,
    base: &[Block],
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    cold: &BitSet,
    stays: &impl Fn(Block, Block) -> bool,
    latch_weight: bool,
) -> Vec<Block> {
    let n = f.blocks.len();
    let entry = base[0];
    let mut rank = vec![0; n];
    for (k, &b) in dt.rpo.iter().enumerate() {
        rank[b.index()] = k;
    }
    let mut headers = BitSet::new(n);
    for lp in &li.loops {
        headers.insert(lp.header.index());
    }
    let mut freq = vec![0.0f64; n];
    freq[entry.index()] = 1.0;
    let mut fallthroughs = vec![[(Block::INVALID, 0.0); 2]; n];
    let mut best_in = if li.loops.is_empty() { Vec::new() } else { vec![(0.0f64, 0.0f64); n] };
    let mut loop_edges = Vec::new();
    for &b in &dt.rpo {
        // Spread each block's frequency over its successors once. Ignore
        // back edges and model an average of 16 trips per loop entry.
        let succs = cfg.succs(b);
        let inside = succs.iter().any(|&s| stays(b, s));
        let is_cold = cold.contains(b.index());
        let term = f.terminator(b).map(|t| *f.inst(t));
        let probability = |s: Block| {
            if (!is_cold && cold.contains(s.index()))
                || matches!(term, Some(InstData::Invoke { unwind, .. }) if unwind.block == s)
            {
                1e-4
            } else if inside && !stays(b, s) {
                1.0 / 15.0
            } else {
                1.0
            }
        };
        let total: f64 = succs.iter().map(|&s| probability(s)).sum();
        let incoming = freq[b.index()] * if headers.contains(b.index()) { 16.0 } else { 1.0 };
        let (first, second) = match term {
            Some(InstData::Jump { dest } | InstData::Invoke { normal: dest, .. }) => (dest.block, Block::INVALID),
            Some(InstData::Brif { then_dest, else_dest, .. }) => (then_dest.block, else_dest.block),
            Some(InstData::Switch { table, .. }) => switch_fallthrough(f, &f.switches[table.index()]),
            _ => (Block::INVALID, Block::INVALID),
        };
        for (k, &s) in succs.iter().enumerate() {
            let weight = incoming * (probability(s) / total);
            if rank[s.index()] > rank[b.index()] {
                freq[s.index()] += weight;
            }

            // A conditional back edge that carries values gets an edge
            // block of moves. With the latch right before the header, the
            // moves fall into it; elsewhere they cost a branch to them and
            // one back: a repair keeping that fallthrough saves twice.
            let ft = if latch_weight && headers.contains(s.index()) && carries(f, term, s) && dt.dominates(s, b) {
                2.0 * weight
            } else {
                weight
            };
            if s == first {
                fallthroughs[b.index()][0] = (s, ft);
            } else if s == second {
                fallthroughs[b.index()][1] = (s, ft);
            }

            let Some(l) = li.block_loop[s.index()] else {
                continue;
            };
            // Nothing falls through a jump table: its edges neither form a
            // chain nor outrank an edge that could.
            if s == entry || s == b || (s != first && s != second) {
                continue;
            }
            let (first, second) = &mut best_in[s.index()];
            if weight > *first {
                *second = *first;
                *first = weight;
            } else if weight > *second {
                *second = weight;
            }
            if li.block_loop[b.index()] == Some(l) && is_cold == cold.contains(s.index()) {
                loop_edges.push((weight, rank[b.index()], k, b, s));
            }
        }
    }

    let (mut order, rotated) = if li.loops.is_empty() {
        (base.to_vec(), BitSet::new(n))
    } else {
        // Keep the established loop heuristic. Only edges eligible for
        // chaining enter the sort, while all incoming edges compete.
        loop_edges.retain(|&(w, _, _, _, s)| {
            let (first, second) = best_in[s.index()];
            w >= 2.0 * if w >= first { second } else { first }
        });
        loop_edges.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut chains = Chains::new(n);
        for &(_, _, _, a, b) in &loop_edges {
            chains.join(a, b);
        }
        chains.emit(f, base, li, cold)
    };
    repair_fallthroughs(base, &mut order, li, cold, &rotated, &fallthroughs);
    order
}

/// `WHIZZLER_NO_LATCH_WEIGHT=1`: a conditional back edge that carries values
/// weighs no more than any other edge when repairs compare fallthroughs
/// (unset, empty or `0` keeps the weight).
fn latch_weight() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("WHIZZLER_NO_LATCH_WEIGHT").is_none_or(|v| matches!(v.to_str().map(str::trim), Some("" | "0")))
    })
}

/// The conditional branch `term` passes values to `s`: on that edge the
/// backend needs an edge block for the moves.
fn carries(f: &Function, term: Option<InstData>, s: Block) -> bool {
    match term {
        Some(InstData::Brif { then_dest, else_dest, .. }) if then_dest.block != else_dest.block => {
            let dest = if then_dest.block == s { then_dest } else { else_dest };
            dest.block == s && !f.list(dest.args).is_empty()
        }
        _ => false,
    }
}

struct Chains {
    next: Vec<Block>,
    prev: Vec<Block>,
    // During merges, only the head's tail and the tail's head are needed.
    head: Vec<Block>,
    tail: Vec<Block>,
}

impl Chains {
    fn new(n: usize) -> Self {
        Self {
            next: vec![Block::INVALID; n],
            prev: vec![Block::INVALID; n],
            head: (0..n).map(Block::new).collect(),
            tail: (0..n).map(Block::new).collect(),
        }
    }

    fn join(&mut self, a: Block, b: Block) {
        if self.next[a.index()].is_valid() || self.prev[b.index()].is_valid() {
            return;
        }
        let head = self.head[a.index()];
        if head == b {
            return;
        }
        let tail = self.tail[b.index()];
        self.next[a.index()] = b;
        self.prev[b.index()] = a;
        self.head[tail.index()] = head;
        self.tail[head.index()] = tail;
    }

    fn emit(mut self, f: &Function, base: &[Block], li: &LoopInfo, cold: &BitSet) -> (Vec<Block>, BitSet) {
        for &head in base.iter().filter(|b| !self.prev[b.index()].is_valid()) {
            let mut b = head;
            while b.is_valid() {
                self.head[b.index()] = head;
                b = self.next[b.index()];
            }
        }

        // A chain can contain the header of its own innermost loop. When
        // it ends at a latch jumping back to a small header test, emit the
        // test last so the latch falls into it.
        let mut rotate = vec![Block::INVALID; f.blocks.len()];
        let mut rotated = BitSet::new(f.blocks.len());
        for lp in &li.loops {
            let h = lp.header;
            if !self.next[h.index()].is_valid() || f.block_insts(h).len() > 8 || cold.contains(h.index()) {
                continue;
            }
            let Some(InstData::Brif { .. }) = f.terminator(h).map(|t| f.inst(t)) else {
                continue;
            };
            let head = self.head[h.index()];
            let tail = self.tail[head.index()];
            if matches!(f.terminator(tail).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
                rotate[head.index()] = h;
                rotated.insert(h.index());
            }
        }

        let mut placed = BitSet::new(f.blocks.len());
        let mut order = Vec::with_capacity(base.len());
        for &b in base {
            let head = self.head[b.index()];
            if !placed.insert(head.index()) {
                continue;
            }
            let header = rotate[head.index()];
            let mut b = head;
            while b.is_valid() {
                if b != header {
                    order.push(b);
                }
                b = self.next[b.index()];
            }
            if header.is_valid() {
                order.push(header);
            }
        }
        (group_loops(order, li, cold), rotated)
    }
}

/// Queue each loop at the position of its first hot block. Queuing child
/// loops as a unit also moves any interleaved exit stubs out of their spans.
fn group_loops(order: Vec<Block>, li: &LoopInfo, cold: &BitSet) -> Vec<Block> {
    enum Item {
        Block(Block),
        Loop(usize),
    }
    let root = li.loops.len();
    let mut groups = (0..=root).map(|_| Vec::new()).collect::<Vec<_>>();
    let mut queued = BitSet::new(root);
    // The entry has no predecessors and belongs to the root group.
    let (hot, cold) = order.split_at(1 + order[1..].partition_point(|b| !cold.contains(b.index())));
    for &b in hot {
        let mut l = li.block_loop[b.index()].map_or(root, |l| l as usize);
        groups[l].push(Item::Block(b));
        while l != root && queued.insert(l) {
            let parent = li.loops[l].parent.map_or(root, |p| p as usize);
            groups[parent].push(Item::Loop(l));
            l = parent;
        }
    }
    let mut result = Vec::with_capacity(order.len());
    let mut stack = vec![std::mem::take(&mut groups[root]).into_iter()];
    while let Some(group) = stack.last_mut() {
        match group.next() {
            Some(Item::Block(b)) => result.push(b),
            Some(Item::Loop(l)) => stack.push(std::mem::take(&mut groups[l]).into_iter()),
            None => {
                stack.pop();
            }
        }
    }
    result.extend_from_slice(cold);
    result
}

/// Repair a branch by rotating adjacent ranges. The ranges retain their
/// internal order, so only three boundaries can gain or lose a fallthrough.
fn repair_fallthroughs(
    base: &[Block],
    order: &mut [Block],
    li: &LoopInfo,
    cold: &BitSet,
    rotated: &BitSet,
    edges: &[Fallthroughs],
) {
    // Bound both the work per candidate and the disruption to code locality.
    const WINDOW: usize = 128;
    let mut pos = vec![0; edges.len()];
    for (k, &b) in order.iter().enumerate() {
        pos[b.index()] = k;
    }
    let weight = |a: Block, b: Block| edges[a.index()].iter().find_map(|&(s, w)| (s == b).then_some(w));
    let boundary = |order: &[Block], a: usize, b: usize| order.get(b).and_then(|&b| weight(order[a], b));
    let region = |b: Block| (li.block_loop[b.index()], cold.contains(b.index()));
    for &a in base {
        let i = pos[a.index()];
        let targets = edges[a.index()];
        if !targets[0].0.is_valid() || boundary(order, i, i + 1).is_some() {
            continue;
        }
        let mut best = None;
        let mut best_score = (0.0, 0, 0.0);
        for (b, w) in targets {
            if !b.is_valid() || b == a || cold.contains(a.index()) != cold.contains(b.index()) {
                continue;
            }
            let j = pos[b.index()];
            if j == 0 || i.abs_diff(j) >= WINDOW {
                continue;
            }
            // Either put the target's fallthrough chain after the source, or
            // put the source and its fallthrough predecessors before the target.
            // Try pulling the later chain forward first to preserve RPO on ties.
            for moved in if i < j { [b, a] } else { [a, b] } {
                let (pivot, gap) = if moved == b { (j, i + 1) } else { (i, j) };
                let group = region(moved);
                if pivot == 0 || (rotated.contains(a.index()) && (moved == a || group == region(a))) {
                    continue;
                }
                // Insert next to a block in the same loop and hot/cold region.
                // Any nested loops between the two positions stay contiguous.
                if region(order[gap - 1]) != group && order.get(gap).is_none_or(|&x| region(x) != group) {
                    continue;
                }
                let (mut start, mut end) = (pivot, pivot + 1);
                if moved == b {
                    let limit = if j < i { i } else { order.len().min(i + WINDOW) };
                    while end < limit && region(order[end]) == group && boundary(order, end - 1, end).is_some() {
                        end += 1;
                    }
                } else {
                    let limit = if i > j { j + 1 } else { j.saturating_sub(WINDOW).max(1) };
                    while start > limit
                        && region(order[start - 1]) == group
                        && boundary(order, start - 1, start).is_some()
                    {
                        start -= 1;
                    }
                }
                let (first, mid, end) = if gap < start { (gap, start, end) } else { (start, end, gap) };
                // Keep the latch and rotated test together, and keep the
                // moved blocks on their original side of their loop's test.
                if rotated.contains(order[first].index())
                    || rotated.contains(order[mid].index())
                    || order.get(end).is_some_and(|&x| rotated.contains(x.index()))
                    || (group.0.is_some()
                        && order[first..end].iter().any(|&x| rotated.contains(x.index()) && region(x) == group))
                {
                    continue;
                }
                let before =
                    [boundary(order, first - 1, first), boundary(order, mid - 1, mid), boundary(order, end - 1, end)];
                let after =
                    [boundary(order, first - 1, mid), boundary(order, end - 1, first), boundary(order, mid - 1, end)];
                let saved = after.iter().flatten().count() as i32 - before.iter().flatten().count() as i32;
                let gain = after.iter().flatten().sum::<f64>() - before.iter().flatten().sum::<f64>();
                let score = (gain, saved, w);
                if saved > 0 && gain >= 0.0 && score > best_score {
                    best = Some((first, mid, end));
                    best_score = score;
                }
            }
        }
        if let Some((first, mid, end)) = best {
            order[first..end].rotate_left(mid - first);
            for (k, &b) in order[first..end].iter().enumerate() {
                pos[b.index()] = first + k;
            }
        }
    }
}
