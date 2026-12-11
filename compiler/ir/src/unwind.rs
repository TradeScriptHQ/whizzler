//! Unwind edges ([`InstData::Invoke`]) in the form code generation needs.

use crate::entity::*;
use crate::function::*;
use crate::inst::*;

impl Function {
    /// Does any block end in an `invoke`?
    pub fn has_invoke(&self) -> bool {
        self.layout.iter().any(|&b| {
            self.blocks[b.index()].insts.last().is_some_and(|&t| matches!(self.insts[t.index()], InstData::Invoke { .. }))
        })
    }

    /// The invoking call of `block`: the last call before its `invoke`.
    /// (Right before it, except inside a pass that put instructions at
    /// the end of the block: those run on the normal edge only, and
    /// [`split_invoke_tails`] moves them there.)
    pub fn invoking_call(&self, block: Block) -> Option<Inst> {
        let insts = &self.blocks[block.index()].insts;
        let n = insts.len();
        if n < 2 || !matches!(self.insts[insts[n - 1].index()], InstData::Invoke { .. }) {
            return None;
        }
        insts[..n - 1].iter().rev().copied().find(|i| self.insts[i.index()].is_call())
    }

    /// Where to insert an instruction at the end of `block` so that it runs
    /// whichever edge is taken: before the terminator, or before the
    /// invoking call of a block that ends in an `invoke` (what follows that
    /// call does not run when it unwinds). Not for instructions that use
    /// the call's results.
    pub fn end_insert_pos(&self, block: Block) -> usize {
        let insts = &self.blocks[block.index()].insts;
        match self.invoking_call(block) {
            Some(c) => insts.iter().position(|&i| i == c).unwrap(),
            None => insts.len().saturating_sub(1),
        }
    }
}

/// The cleanup code of `f`: per block, whether it is only reached through
/// an unwind edge (landing pads and what they alone lead to). Empty for a
/// function without `invoke`.
pub fn cleanup_blocks(f: &Function) -> Vec<bool> {
    if !f.has_invoke() {
        return Vec::new();
    }
    let mut pad = vec![true; f.blocks.len()];
    let mut stack: Vec<Block> = f.entry_block().into_iter().collect();
    while let Some(x) = stack.pop() {
        if !std::mem::replace(&mut pad[x.index()], false) {
            continue;
        }
        let Some(t) = f.terminator(x) else { continue };
        match *f.inst(t) {
            InstData::Invoke { normal, .. } => stack.push(normal.block),
            _ => f.for_each_dest(t, |bc| stack.push(bc.block)),
        }
    }
    pad
}

/// Is an instruction left between an invoking call and its `invoke`?
pub fn has_invoke_tail(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        let insts = &f.blocks[b.index()].insts;
        let n = insts.len();
        n >= 2
            && matches!(f.insts[insts[n - 1].index()], InstData::Invoke { .. })
            && !f.insts[insts[n - 2].index()].is_call()
            && insts[..n - 1].iter().any(|i| f.insts[i.index()].is_call())
    })
}

/// Moves the instructions between an invoking call and its `invoke` to a
/// new block on the normal edge (they only run when the call returns), so
/// that no value defined after the call looks available on the unwind
/// path. Returns whether `f` changed.
pub fn split_invoke_tails(f: &mut Function) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { normal, .. } = *f.inst(t) else { continue };
        let insts = &f.blocks[b.index()].insts;
        let Some(p) = insts[..insts.len() - 1].iter().rposition(|&i| f.insts[i.index()].is_call()) else { continue };
        if p + 2 == insts.len() {
            continue;
        }
        changed = true;
        let tail: Vec<Inst> = insts[p + 1..insts.len() - 1].to_vec();
        let nb = f.create_block();
        f.layout.insert(bi + 1, nb);
        f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
        f.blocks[b.index()].insts.retain(|i| !tail.contains(i));
        f.blocks[nb.index()].insts = tail;
        let j = f.make_inst(InstData::Jump { dest: normal }, &[]);
        f.append_inst(nb, j);
        if let InstData::Invoke { normal, .. } = f.inst_mut(t) {
            *normal = BlockCall { block: nb, args: ValueList::EMPTY };
        }
        if !f.emit_order.is_empty() {
            let at = f.emit_order.iter().position(|&x| x == b).map_or(f.emit_order.len(), |k| k + 1);
            f.emit_order.insert(at, nb);
        }
    }
    changed
}

/// True when [`split_unwind_edges`] would change `f`.
pub fn needs_unwind_split(f: &Function) -> bool {
    if !f.has_invoke() {
        return false;
    }
    let in_edges = in_edges(f);
    has_invoke_tail(f)
        || f.layout.iter().any(|&b| match f.terminator(b).map(|t| *f.inst(t)) {
            Some(InstData::Invoke { unwind, .. }) => {
                f.invoking_call(b).is_none() || !unwind.args.is_empty() || in_edges[unwind.block.index()] != 1
            }
            _ => false,
        })
}

fn in_edges(f: &Function) -> Vec<u32> {
    let mut n = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| n[bc.block.index()] += 1);
        }
    }
    n
}

/// Rewrites the unwind edges into the form the backends lower:
/// * an `invoke` is preceded by its invoking call (one without a call left
///   becomes a jump; instructions after the call move to a new block on the
///   normal edge);
/// * every unwind destination has that `invoke` as its only predecessor
///   and takes no block arguments: other edges get a block of their own
///   holding the `landingpad` and the argument passing.
///
/// Returns whether `f` changed.
pub fn split_unwind_edges(f: &mut Function) -> bool {
    if !f.has_invoke() {
        return false;
    }
    // 1. Shape of the invoke blocks.
    let mut changed = split_invoke_tails(f);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { normal, .. } = *f.inst(t) else { continue };
        if f.invoking_call(b).is_none() {
            *f.inst_mut(t) = InstData::Jump { dest: normal };
            changed = true;
        }
    }
    // 2. Unwind destinations.
    let in_edges = in_edges(f);
    // Per block: the parameter that replaced its `landingpad`.
    let mut exc_param: Vec<Option<Value>> = vec![None; f.blocks.len()];
    let mut converted: Vec<Block> = Vec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { unwind, .. } = *f.inst(t) else { continue };
        let u = unwind.block;
        if unwind.args.is_empty() && in_edges[u.index()] == 1 {
            continue;
        }
        changed = true;
        if !converted.contains(&u) {
            converted.push(u);
            let lp = f.blocks[u.index()].insts.iter().copied().find(|&i| matches!(f.insts[i.index()], InstData::LandingPad));
            if let Some(lp) = lp {
                let p = f.append_block_param(u, f.pointer_type());
                let r = f.first_result(lp);
                f.replace_uses(r, p);
                f.blocks[u.index()].insts.retain(|&i| i != lp);
                exc_param[u.index()] = Some(p);
            }
        }
        let s = f.append_block();
        f.blocks[s.index()].cold = true;
        if !f.emit_order.is_empty() {
            f.emit_order.push(s);
        }
        let lp = f.make_inst(InstData::LandingPad, &[f.pointer_type()]);
        f.append_inst(s, lp);
        let mut args: Vec<Value> = f.list(unwind.args).to_vec();
        if exc_param[u.index()].is_some() {
            args.push(f.first_result(lp));
        }
        let dest = f.block_call(u, &args);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(s, j);
        if let InstData::Invoke { unwind, .. } = f.inst_mut(t) {
            *unwind = BlockCall { block: s, args: ValueList::EMPTY };
        }
    }
    exc_param.resize(f.blocks.len(), None);
    // Other edges into a destination that now takes the exception pointer
    // as a parameter pass a null pointer (they are not unwind edges).
    if converted.iter().any(|u| exc_param[u.index()].is_some()) {
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            let Some(t) = f.terminator(b) else { continue };
            let mut short: Vec<(Block, ValueList)> = Vec::new();
            f.for_each_dest(t, |bc| {
                if exc_param[bc.block.index()].is_some() && bc.args.len() < f.block_params(bc.block).len() {
                    short.push((bc.block, bc.args));
                }
            });
            if short.is_empty() {
                continue;
            }
            let ptr_ty = f.pointer_type();
            let z = f.make_inst(InstData::Iconst { ty: ptr_ty, imm: 0 }, &[ptr_ty]);
            let n = f.blocks[b.index()].insts.len();
            let at = if f.invoking_call(b).is_some() { n - 2 } else { n - 1 };
            f.blocks[b.index()].insts.insert(at, z);
            let zv = f.first_result(z);
            let mut new_lists: Vec<ValueList> = Vec::new();
            for (_, old) in &short {
                let mut a = f.list(*old).to_vec();
                a.push(zv);
                new_lists.push(f.make_list(&a));
            }
            let mut k = 0;
            f.for_each_dest_mut(t, |bc| {
                if k < short.len() && bc.block == short[k].0 && bc.args == short[k].1 {
                    bc.args = new_lists[k];
                    k += 1;
                }
            });
        }
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}
