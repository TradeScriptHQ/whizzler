//! Control-flow analyses shared by the optimizer and the code generators:
//! predecessor lists, reverse post-order, dominator tree, natural loops.

use smallvec::SmallVec;

use crate::entity::*;
use crate::function::Function;
use crate::inst::{InstData, SwitchData};

/// Predecessor/successor lists for the blocks in the layout.
///
/// Stored as flat arrays (one allocation per direction instead of one small
/// vector per block): computing a `Cfg` is the most frequent analysis of
/// the optimizer.
#[derive(Clone, Debug, Default)]
pub struct Cfg {
    /// `(start, len)` into `succ_data` per block.
    succ_range: Vec<(u32, u32)>,
    succ_data: Vec<Block>,
    /// `pred_data[pred_start[b]..pred_start[b + 1]]` are the predecessors of `b`.
    pred_start: Vec<u32>,
    pred_data: Vec<Block>,
}

impl Cfg {
    pub fn compute(f: &Function) -> Cfg {
        Self::compute_in(f, Cfg::default())
    }

    /// [`Cfg::compute`] in the vectors of `old` (a graph that is no longer
    /// needed): an analysis cache recomputes one after every change.
    pub fn compute_in(f: &Function, old: Cfg) -> Cfg {
        let n = f.blocks.len();
        let Cfg { mut succ_range, mut succ_data, mut pred_start, mut pred_data } = old;
        succ_range.clear();
        succ_range.resize(n, (0u32, 0u32));
        succ_data.clear();
        succ_data.reserve(f.layout.len() * 2);
        // Counts at `s + 2`, so that after the prefix sum `pred_start[s + 1]`
        // is the fill cursor of `s` and ends up as the start of `s + 1`.
        pred_start.clear();
        pred_start.resize(n + 2, 0u32);
        for &b in &f.layout {
            if succ_range[b.index()].1 != 0 {
                continue;
            }
            let start = succ_data.len();
            match Destinations::of(f, b) {
                Destinations::None => {}
                Destinations::One(s) => succ_data.push(s),
                Destinations::Two(a, b) => succ_data.extend([a, b]),
                Destinations::Switch(t) if t.cases.len() < LARGE_SWITCH => {
                    for s in switch_targets(t) {
                        if !succ_data[start..].contains(&s) {
                            succ_data.push(s);
                        }
                    }
                }
                Destinations::Switch(t) => {
                    BlockMarks::with(n, |marks| succ_data.extend(switch_targets(t).filter(|&s| marks.insert(s))));
                }
            }
            for &s in &succ_data[start..] {
                pred_start[s.index() + 2] += 1;
            }
            succ_range[b.index()] = (start as u32, (succ_data.len() - start) as u32);
        }
        for i in 1..n + 2 {
            pred_start[i] += pred_start[i - 1];
        }
        pred_data.clear();
        pred_data.resize(succ_data.len(), Block::INVALID);
        // Same order as the successor lists were built in: layout order.
        let mut done = 0usize;
        for &b in &f.layout {
            let (start, len) = succ_range[b.index()];
            // A block listed twice in the layout was recorded once.
            if (start as usize) < done {
                continue;
            }
            done = start as usize + len as usize;
            for &s in &succ_data[start as usize..done] {
                let at = &mut pred_start[s.index() + 1];
                pred_data[*at as usize] = b;
                *at += 1;
            }
        }
        Cfg { succ_range, succ_data, pred_start, pred_data }
    }
    /// Is this exactly what [`Cfg::compute`] returns for `f` now (the same
    /// successor and predecessor lists for every block)? One walk over the
    /// terminators, without allocating: what an analysis cache asks before
    /// it hands out a `Cfg` computed earlier.
    pub fn is_current(&self, f: &Function) -> bool {
        if self.succ_range.len() != f.blocks.len() {
            return false;
        }
        // The successor lists were appended in layout order: the ranges of
        // the layout blocks must tile `succ_data` in that order again.
        let mut pos = 0usize;
        for &b in &f.layout {
            let (start, len) = self.succ_range[b.index()];
            if start as usize != pos {
                return false;
            }
            let end = pos + len as usize;
            let expected = &self.succ_data[pos..end];
            let same = match Destinations::of(f, b) {
                Destinations::None => expected.is_empty(),
                Destinations::One(s) => expected == [s],
                Destinations::Two(a, b) => expected == [a, b],
                Destinations::Switch(t) if t.cases.len() >= LARGE_SWITCH => BlockMarks::with(f.blocks.len(), |marks| {
                    switch_targets(t).filter(|&s| marks.insert(s)).eq(expected.iter().copied())
                }),
                Destinations::Switch(t) => {
                    let mut matched = 0;
                    for s in switch_targets(t) {
                        if expected.get(matched) == Some(&s) {
                            matched += 1;
                        } else if !expected[..matched].contains(&s) {
                            return false;
                        }
                    }
                    matched == expected.len()
                }
            };
            if !same {
                return false;
            }
            pos = end;
        }
        pos == self.succ_data.len()
    }
    #[inline]
    pub fn preds(&self, b: Block) -> &[Block] {
        &self.pred_data[self.pred_start[b.index()] as usize..self.pred_start[b.index() + 1] as usize]
    }
    #[inline]
    pub fn succs(&self, b: Block) -> &[Block] {
        let (start, len) = self.succ_range[b.index()];
        &self.succ_data[start as usize..(start + len) as usize]
    }
}

/// Common terminators have at most two distinct destinations. Only a
/// switch needs to search earlier destinations to eliminate duplicates.
enum Destinations<'a> {
    None,
    One(Block),
    Two(Block, Block),
    Switch(&'a SwitchData),
}

impl<'a> Destinations<'a> {
    #[inline]
    fn of(f: &'a Function, b: Block) -> Self {
        let Some(&last) = f.block_insts(b).last() else { return Self::None };
        match &f.insts[last.index()] {
            InstData::Jump { dest } => Self::One(dest.block),
            InstData::Brif { then_dest: a, else_dest: b, .. }
            | InstData::Invoke { normal: a, unwind: b, .. } => {
                if a.block == b.block { Self::One(a.block) } else { Self::Two(a.block, b.block) }
            }
            InstData::Switch { table, .. } => Self::Switch(&f.switches[table.index()]),
            _ => Self::None,
        }
    }
}

fn switch_targets(t: &SwitchData) -> impl Iterator<Item = Block> + '_ {
    t.cases.iter().map(|(_, bc)| bc.block).chain(std::iter::once(t.default.block))
}

/// A switch with this many cases is searched for duplicate destinations
/// with [`BlockMarks`] instead of by scanning the earlier ones.
const LARGE_SWITCH: usize = 24;

/// A set of blocks that empties in constant time: a block is in it when
/// its stamp is the current generation.
#[derive(Default)]
struct BlockMarks {
    stamps: Vec<u32>,
    generation: u32,
}

impl BlockMarks {
    /// Calls `g` with an empty set for blocks below `n`, in storage that
    /// the thread keeps.
    fn with<T>(n: usize, g: impl FnOnce(&mut BlockMarks) -> T) -> T {
        thread_local!(static MARKS: std::cell::RefCell<BlockMarks> = std::cell::RefCell::default());
        MARKS.with_borrow_mut(|marks| {
            marks.reset(n);
            g(marks)
        })
    }

    fn reset(&mut self, n: usize) {
        if self.stamps.len() < n {
            self.stamps.resize(n, 0);
        }
        self.generation = self.generation.checked_add(1).unwrap_or_else(|| {
            self.stamps.fill(0);
            1
        });
    }

    /// Was `b` not in the set?
    #[inline]
    fn insert(&mut self, b: Block) -> bool {
        std::mem::replace(&mut self.stamps[b.index()], self.generation) != self.generation
    }
}

/// Per-block lists stored flat; indexing by block index gives the list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockLists {
    start: Vec<u32>,
    data: Vec<Block>,
}

impl std::ops::Index<usize> for BlockLists {
    type Output = [Block];
    #[inline]
    fn index(&self, i: usize) -> &[Block] {
        &self.data[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

/// Reverse post-order of the blocks reachable from the entry.
pub fn reverse_postorder(f: &Function, cfg: &Cfg) -> Vec<Block> {
    reverse_postorder_in(f, cfg, Vec::new())
}

/// [`reverse_postorder`] in the vector `post` (its contents are dropped).
pub fn reverse_postorder_in(f: &Function, cfg: &Cfg, mut post: Vec<Block>) -> Vec<Block> {
    post.clear();
    let Some(entry) = f.entry_block() else { return post };
    let mut visited = BitSet::new(f.blocks.len());
    post.reserve(f.layout.len());
    // Iterative DFS: (block, next successor index)
    let mut stack: SmallVec<[(Block, usize); 16]> = SmallVec::new();
    stack.push((entry, 0));
    visited.insert(entry.index());
    while let Some(&mut (b, ref mut i)) = stack.last_mut() {
        let succs = cfg.succs(b);
        if *i < succs.len() {
            let s = succs[*i];
            *i += 1;
            if visited.insert(s.index()) {
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// Dominator tree (Cooper, Harvey & Kennedy, "A Simple, Fast Dominance Algorithm").
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DomTree {
    /// Immediate dominator; `INVALID` for the entry and unreachable blocks.
    pub idom: Vec<Block>,
    /// RPO index per block; `u32::MAX` if unreachable.
    pub rpo_index: Vec<u32>,
    pub rpo: Vec<Block>,
    /// Dominator-tree children (`children[b.index()]`, in RPO).
    pub children: BlockLists,
    /// Pre/post DFS numbers on the dominator tree for O(1) `dominates`.
    pre: Vec<u32>,
    post: Vec<u32>,
}

impl DomTree {
    pub fn compute(f: &Function, cfg: &Cfg) -> DomTree {
        Self::compute_in(f, cfg, DomTree::default())
    }

    /// [`DomTree::compute`] in the vectors of `old` (a tree that is no
    /// longer needed).
    pub fn compute_in(f: &Function, cfg: &Cfg, old: DomTree) -> DomTree {
        let n = f.blocks.len();
        let DomTree { mut idom, mut rpo_index, rpo, children: BlockLists { mut start, mut data }, mut pre, mut post } = old;
        let rpo = reverse_postorder_in(f, cfg, rpo);
        rpo_index.clear();
        rpo_index.resize(n, u32::MAX);
        for (i, &b) in rpo.iter().enumerate() {
            rpo_index[b.index()] = i as u32;
        }
        idom.clear();
        idom.resize(n, Block::INVALID);
        post.clear();
        post.resize(n, 0u32);
        if rpo.is_empty() {
            pre.clear();
            pre.resize(n, 0);
            start.clear();
            start.resize(n + 1, 0u32);
            data.clear();
            return DomTree { idom, rpo_index, rpo, children: BlockLists { start, data }, pre, post };
        }
        let entry = rpo[0];
        // The fixpoint runs on RPO numbers (`doms[i]` is the RPO number of
        // the immediate dominator of `rpo[i]`): the walks up the tree then
        // compare the numbers they follow, without a table lookup per step.
        const UNDEF: u32 = u32::MAX;
        // Reuse the DFS-number buffer until the immediate dominators are known.
        pre.clear();
        pre.resize(n, UNDEF);
        let doms = &mut pre[..rpo.len()];
        doms[0] = 0;
        let intersect = |doms: &[u32], mut a: u32, mut b: u32| {
            while a != b {
                while a > b {
                    a = doms[a as usize];
                }
                while b > a {
                    b = doms[b as usize];
                }
            }
            a
        };
        loop {
            let mut changed = false;
            // Whether some predecessor was not final when its successor was
            // visited. Without one (no back edge), every block saw the final
            // dominators of all its predecessors: one pass is the fixpoint.
            let mut retreating = false;
            for (i, &b) in rpo.iter().enumerate().skip(1) {
                let mut new_idom = UNDEF;
                for &p in cfg.preds(b) {
                    let pn = rpo_index[p.index()];
                    if pn == UNDEF {
                        continue;
                    }
                    retreating |= pn as usize >= i;
                    if doms[pn as usize] == UNDEF {
                        continue;
                    }
                    new_idom = if new_idom != UNDEF { intersect(doms, pn, new_idom) } else { pn };
                }
                if new_idom != doms[i] {
                    doms[i] = new_idom;
                    changed = true;
                }
            }
            if !changed || !retreating {
                break;
            }
        }
        // A dominator precedes its children in RPO. Count both the children
        // of each parent and the DFS events in its subtrees, bottom up.
        start.clear();
        start.resize(n + 2, 0u32);
        for (i, &b) in rpo.iter().enumerate().skip(1).rev() {
            let parent = rpo[doms[i] as usize];
            idom[b.index()] = parent;
            start[parent.index() + 2] += 1;
            post[parent.index()] += post[b.index()] + 2;
        }
        pre.fill(0);
        for i in 1..n + 2 {
            start[i] += start[i - 1];
        }
        data.clear();
        data.resize(rpo.len() - 1, Block::INVALID);
        // Insert siblings in RPO and assign the same pre/post numbers as a
        // DFS in that order. Once a block has its entry number, post[block]
        // is the next free event for its children, finally its exit number.
        post[entry.index()] = 1;
        for &b in &rpo[1..] {
            let parent = idom[b.index()].index();
            let at = &mut start[parent + 1];
            data[*at as usize] = b;
            *at += 1;

            let enter = post[parent];
            post[parent] += post[b.index()] + 2;
            pre[b.index()] = enter;
            post[b.index()] = enter + 1;
        }
        start.pop();
        let children = BlockLists { start, data };
        DomTree { idom, rpo_index, rpo, children, pre, post }
    }

    #[inline]
    pub fn is_reachable(&self, b: Block) -> bool {
        self.rpo_index[b.index()] != u32::MAX
    }

    #[inline]
    pub fn idom(&self, b: Block) -> Option<Block> {
        let d = self.idom[b.index()];
        d.is_valid().then_some(d)
    }

    /// True if `a` dominates `b` (reflexive). Unreachable blocks are
    /// dominated by everything.
    #[inline]
    pub fn dominates(&self, a: Block, b: Block) -> bool {
        if !self.is_reachable(b) {
            return true;
        }
        if !self.is_reachable(a) {
            return false;
        }
        self.pre[a.index()] <= self.pre[b.index()] && self.post[b.index()] <= self.post[a.index()]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Loop {
    pub header: Block,
    /// Blocks in the loop body (including the header and nested loops).
    pub blocks: Vec<Block>,
    pub parent: Option<u32>,
    pub depth: u32,
}

/// Natural loops discovered from back edges.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoopInfo {
    pub loops: Vec<Loop>,
    /// Innermost loop containing each block.
    pub block_loop: Vec<Option<u32>>,
}

impl LoopInfo {
    pub fn compute(f: &Function, cfg: &Cfg, dt: &DomTree) -> LoopInfo {
        let n = f.blocks.len();
        let mut loops: Vec<Loop> = Vec::new();
        let mut visited = None;
        let mut work: Vec<Block> = Vec::new();
        // Headers in RPO order -> outer loops discovered before inner ones.
        for &h in &dt.rpo {
            work.extend(cfg.preds(h).iter().copied().filter(|&p| dt.is_reachable(p) && dt.dominates(h, p)));
            if work.is_empty() {
                continue;
            }
            let in_loop = visited.get_or_insert_with(|| BitSet::new(n));
            in_loop.insert(h.index());
            let mut blocks = Vec::with_capacity(8);
            blocks.push(h);
            while let Some(b) = work.pop() {
                if in_loop.insert(b.index()) {
                    blocks.push(b);
                    for &p in cfg.preds(b) {
                        if dt.is_reachable(p) {
                            work.push(p);
                        }
                    }
                }
            }
            for &b in &blocks {
                in_loop.remove(b.index());
            }
            loops.push(Loop { header: h, blocks, parent: None, depth: 1 });
        }
        // A containing loop dominates the inner header, so it precedes it
        // in RPO. At each header, the smallest enclosing loop is known.
        let mut block_loop: Vec<Option<u32>> = vec![None; n];
        for li in 0..loops.len() {
            let parent = block_loop[loops[li].header.index()];
            loops[li].parent = parent;
            if let Some(p) = parent {
                loops[li].depth = loops[p as usize].depth + 1;
            }
            for &b in &loops[li].blocks {
                let cur = block_loop[b.index()];
                if cur.is_none_or(|c| loops[c as usize].blocks.len() > loops[li].blocks.len()) {
                    block_loop[b.index()] = Some(li as u32);
                }
            }
        }
        LoopInfo { loops, block_loop }
    }

    pub fn loop_depth(&self, b: Block) -> u32 {
        self.block_loop[b.index()].map_or(0, |l| self.loops[l as usize].depth)
    }
}
