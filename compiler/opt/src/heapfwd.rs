//! Heap copies that are only read: read the original instead.
//!
//! ```text
//! p = call __rust_alloc(n, a)        (removed)
//! memcpy p, src, n                   (removed)
//! r = call memcmp(p, t, n)     =>    r = call memcmp(src, t, n)
//! call __rust_dealloc(p, n, a)       (removed)
//! ```
//! This is a `Box<str>`/`String` clone that is compared and dropped (syn's
//! `peek_keyword` clones the `Ident` under the cursor to compare it with a
//! keyword). Rust allows removing a matched allocation and deallocation, so
//! the copy can be dropped when:
//! * the pointer (through `nonnull`, block parameters whose other inputs are
//!   constants such as the dangling pointer of an empty copy, and constant
//!   offsets) is only filled by that one `memcpy`, read by loads and
//!   `memcmp`/`bcmp`, tested against null, and passed to `__rust_dealloc`;
//! * on every path from the copy to a read, nothing writes memory that may
//!   be `src` and nothing is called (so `src` is neither changed nor freed);
//! * `src` is available where the allocation was.
//!
//! LLVM keeps the copy: it does not know that `src` stays unchanged across
//! the uses, and treats `__rust_alloc` as opaque at that point.

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, loc};
use crate::util::*;

/// `callee` is the libc function or Rust allocator shim `name`: either the
/// plain symbol (libc imports, tests) or the allocator symbol mangled in
/// rustc's `__rustc` crate (`_R...7___rustc12___rust_alloc`). A user
/// function that happens to be named `memcmp` is mangled in its own crate
/// and does not match.
pub(crate) fn callee_is(decls: &ModuleDecls, callee: FuncId, name: &str) -> bool {
    let n = &decls.func(callee).name;
    if !n.ends_with(name) {
        return false;
    }
    if n.len() == name.len() {
        return true;
    }
    if !name.starts_with("__rust") || !n.starts_with("_R") || !n.contains("7___rustc") {
        return false;
    }
    let prefix = &n.as_bytes()[..n.len() - name.len()];
    if !prefix.ends_with(b"_") {
        return false;
    }
    // Check decimal length suffix before '_' without heap allocation.
    let mut digits = &prefix[..prefix.len() - 1];
    let mut len = name.len();
    while len > 0 {
        let Some((&last, rest)) = digits.split_last() else { return false };
        if last != b'0' + (len % 10) as u8 {
            return false;
        }
        digits = rest;
        len /= 10;
    }
    true
}

/// Per-function index, rebuilt after each rewrite.
struct Index {
    /// Linked lists of placed users, one head per resolved value.
    first_use: Vec<usize>,
    uses: Vec<(Block, Inst, usize)>,
    /// Edges entering each block: (terminator, edge index).
    incoming: Vec<SmallVec<[(Inst, usize); 2]>>,
}

impl Index {
    fn users(&self, v: Value) -> impl Iterator<Item = (Block, Inst)> + '_ {
        let mut next = self.first_use[v.index()];
        std::iter::from_fn(move || {
            let &(b, i, tail) = self.uses.get(next)?;
            next = tail;
            Some((b, i))
        })
    }
}

fn index(f: &Function) -> Index {
    let mut first_use = vec![usize::MAX; f.values.len()];
    let mut uses = Vec::new();
    let mut incoming: Vec<SmallVec<[(Inst, usize); 2]>> = vec![SmallVec::new(); f.blocks.len()];
    // Prepend in reverse layout order, so users are visited in layout order.
    for &b in f.layout.iter().rev() {
        for &i in f.block_insts(b).iter().rev() {
            f.for_each_arg(i, |v| {
                let head = &mut first_use[f.resolve(v).index()];
                if !matches!(uses.get(*head), Some(&(_, prev, _)) if prev == i) {
                    let next = *head;
                    *head = uses.len();
                    uses.push((b, i, next));
                }
            });
        }
        if let Some(t) = f.terminator(b) {
            for e in 0..num_edges(f, t) {
                incoming[edge(f, t, e).block.index()].push((t, e));
            }
        }
    }
    Index { first_use, uses, incoming }
}

/// A copy destination must be able to join the pointer set in `try_one`.
/// Keep nonnull chains and non-entry parameters for the full analysis.
fn possible_copies(f: &Function, decls: &ModuleDecls) -> SmallVec<[(Value, Value); 4]> {
    let mut copies = SmallVec::new();
    for (_, i) in f.layout_insts() {
        let InstData::MemOp { kind: MemOpKind::Copy, args: [dst, _, n] } = *f.inst(i) else { continue };
        let dst = f.resolve(dst);
        let possible = match f.values[dst.index()].def {
            ValueDef::Param(b, _) => Some(b) != f.entry_block(),
            ValueDef::Result(i, _) => match *f.inst(i) {
                InstData::Call { callee, .. } => callee_is(decls, callee, "__rust_alloc"),
                InstData::Unary { op: UnaryOp::NonNull, .. } => true,
                _ => false,
            },
            ValueDef::Alias(_) => unreachable!(),
        };
        if possible {
            copies.push((dst, f.resolve(n)));
        }
    }
    copies
}

/// A store of or through the destination (or a nonnull view of it) rules
/// out that copy. Check this before indexing the uses of the whole function.
fn candidate_lengths(f: &Function, copies: &[(Value, Value)]) -> rustc_hash::FxHashSet<Value> {
    let mut stored = vec![false; f.values.len()];
    for (_, i) in f.layout_insts() {
        if let InstData::Store { value, addr, .. } = *f.inst(i) {
            for v in [value, addr] {
                let v = f.resolve(v);
                stored[v.index()] = true;
                if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
                    stored[f.resolve(arg).index()] = true;
                }
            }
        }
    }
    copies.iter().filter_map(|&(dst, n)| (!stored[dst.index()]).then_some(n)).collect()
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let mut copies = possible_copies(f, cx.decls);
    if copies.is_empty() {
        return false;
    }
    let allocs: SmallVec<[(Block, Inst); 4]> = f.layout_insts().filter(|&(_, i)| {
        matches!(*f.inst(i), InstData::Call { callee, .. } if callee_is(cx.decls, callee, "__rust_alloc"))
    }).collect();
    let mut allocs = allocs.into_iter();
    let mut changed = false;
    while allocs.len() > 0 {
        let lens = candidate_lengths(f, &copies);
        if lens.is_empty() {
            break;
        }
        let mut ix = None;
        let rewritten = allocs.any(|(ab, ai)| {
            let InstData::Call { args, .. } = *f.inst(ai) else { return false };
            f.list(args).first().is_some_and(|&n| lens.contains(&f.resolve(n)))
                && try_one(f, cx, ix.get_or_insert_with(|| index(f)), ab, ai)
        });
        if !rewritten {
            break;
        }
        changed = true;
        if allocs.len() > 0 {
            copies = possible_copies(f, cx.decls);
        }
    }
    changed
}

fn try_one(f: &mut Function, cx: &PassCtx, ix: &Index, ab: Block, ai: Inst) -> bool {
    let decls = cx.decls;
    let InstData::Call { args, .. } = *f.inst(ai) else { return false };
    let [size, _] = *f.list(args) else { return false };
    if !f.block_insts(ab).contains(&ai) {
        return false;
    }
    let p = f.first_result(ai);
    let size = f.resolve(size);
    // The copy-pointer set: p, nonnull views of it, and block params whose
    // incoming values are all in the set or constants.
    let mut set: Vec<Value> = vec![p];
    let mut work: Vec<Value> = vec![p];
    let mut cand: Vec<(Block, usize, Value)> = Vec::new();
    loop {
        while let Some(v) = work.pop() {
            for (_, i) in ix.users(v) {
                match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::NonNull, .. } => {
                        let r = f.first_result(i);
                        if !set.contains(&r) {
                            set.push(r);
                            work.push(r);
                        }
                    }
                    ref d if d.is_terminator() => {
                        for e in 0..num_edges(f, i) {
                            let bc = edge(f, i, e);
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                if f.resolve(a) == v {
                                    let pv = f.block_params(bc.block)[k];
                                    if !set.contains(&pv) && !cand.contains(&(bc.block, k, pv)) {
                                        cand.push((bc.block, k, pv));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut grew = false;
        cand.retain(|&(b, k, pv)| {
            let ok = ix.incoming[b.index()].iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e).args)[k]);
                set.contains(&a) || iconst_of(f, a).is_some()
            });
            if ok {
                set.push(pv);
                work.push(pv);
                grew = true;
            }
            !ok
        });
        if !grew {
            break;
        }
    }
    let in_set = |f: &Function, v: Value| set.contains(&f.resolve(v));
    // Classify every use.
    let mut copy: Option<(Block, Inst, Value)> = None;
    let mut reads: Vec<(Block, Inst)> = Vec::new();
    let mut deallocs: Vec<(Block, Inst)> = Vec::new();
    let mut seen_users: Vec<(Block, Inst)> = Vec::new();
    for v in &set {
        for u in ix.users(*v) {
            if !seen_users.contains(&u) {
                seen_users.push(u);
            }
        }
    }
    for (b, i) in seen_users {
        {
            if i == ai {
                continue;
            }
            let d = *f.inst(i);
            match d {
                InstData::Unary { op: UnaryOp::NonNull, .. } => {}
                InstData::MemOp { kind: MemOpKind::Copy, args: [dst, src, n] } if in_set(f, dst) && !in_set(f, src) && f.resolve(n) == size => {
                    if copy.is_some() {
                        return false;
                    }
                    copy = Some((b, i, f.resolve(src)));
                }
                InstData::Load { addr, .. } if in_set(f, addr) => reads.push((b, i)),
                InstData::Call { callee, args } if callee_is(decls, callee, "memcmp") || callee_is(decls, callee, "bcmp") => {
                    let a = f.list(args);
                    if a.len() == 3 && in_set(f, a[2]) {
                        return false;
                    }
                    reads.push((b, i));
                }
                InstData::Call { callee, args } if callee_is(decls, callee, "__rust_dealloc") => {
                    let a = f.list(args);
                    if !in_set(f, a[0]) || a[1..].iter().any(|&v| in_set(f, v)) {
                        return false;
                    }
                    deallocs.push((b, i));
                }
                InstData::Brif { cond, .. } if in_set(f, cond) => {
                    // A null test; the edges may also pass the pointer on
                    // (into params of the set, checked above).
                    let t = edge(f, i, 0);
                    let e = edge(f, i, 1);
                    let bad = f.list(t.args).iter().chain(f.list(e.args)).any(|&v| in_set(f, v) && !param_target_in_set(f, i, v, &set));
                    if bad {
                        return false;
                    }
                }
                InstData::Jump { .. } | InstData::Invoke { .. } => {
                    // Passing the pointer on: the param must be in the set.
                    for e in 0..num_edges(f, i) {
                        let dest = edge(f, i, e);
                        for (k, &v) in f.list(dest.args).iter().enumerate() {
                            if in_set(f, v) && !set.contains(&f.block_params(dest.block)[k]) {
                                return false;
                            }
                        }
                    }
                }
                _ => return false,
            }
        }
    }
    let Some((cb, ci, src)) = copy else { return false };
    // `src` must be available at the allocation AND every rewritten use.
    // Joining the allocation with a constant empty pointer can extend the
    // pointer set beyond the region dominated by the source definition.
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dom_tree());
    let (sb, si) = match f.value_def(src) {
        ValueDef::Param(b, _) => (b, None),
        ValueDef::Result(i, _) => {
            let Some(b) = f.layout.iter().copied().find(|&b| f.block_insts(b).contains(&i)) else { return false };
            (b, Some(i))
        }
        ValueDef::Alias(_) => unreachable!(),
    };
    let available = |b: Block, i: Inst| {
        if sb != b {
            dt.dominates(sb, b)
        } else if let Some(si) = si {
            let ins = f.block_insts(b);
            ins.iter().position(|&x| x == si).unwrap() < ins.iter().position(|&x| x == i).unwrap()
        } else {
            true
        }
    };
    if !available(ab, ai) || set.iter().any(|&v| ix.users(v).any(|(b, i)| !available(b, i))) {
        return false;
    }
    // Every read must be after the copy, and no path from the copy to a read
    // may write `src` or call anything.
    let alias = AliasInfo::compute_with_ctx(f, cx);
    let sl = loc(f, src, 0, u64::MAX);
    let nb = f.blocks.len();
    // Blocks reachable from the copy (after it) and blocks reaching a read.
    let mut fwd = vec![false; nb];
    let mut work: Vec<Block> = Vec::new();
    for s in cfg.succs(cb) {
        if !fwd[s.index()] {
            fwd[s.index()] = true;
            work.push(*s);
        }
    }
    while let Some(b) = work.pop() {
        for s in cfg.succs(b) {
            if !fwd[s.index()] {
                fwd[s.index()] = true;
                work.push(*s);
            }
        }
    }
    let mut bwd = vec![false; nb];
    for &(rb, _) in &reads {
        if !bwd[rb.index()] {
            bwd[rb.index()] = true;
            work.push(rb);
        }
    }
    while let Some(b) = work.pop() {
        for p in cfg.preds(b) {
            if !bwd[p.index()] {
                bwd[p.index()] = true;
                work.push(*p);
            }
        }
    }
    for &(rb, ri) in &reads {
        if rb == cb {
            let ins = f.block_insts(cb);
            if ins.iter().position(|&x| x == ri).unwrap() < ins.iter().position(|&x| x == ci).unwrap() {
                return false;
            }
        } else if !fwd[rb.index()] && rb != cb {
            return false;
        }
    }
    let is_read = |i: Inst| reads.iter().any(|&(_, r)| r == i);
    let bad = |f: &Function, i: Inst| -> bool {
        let d = f.inst(i);
        match *d {
            InstData::Store { addr, offset, value, .. } => alias.may_alias(&loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), &sl),
            InstData::MemOp { args: [dst, _, _], .. } => alias.may_alias(&loc(f, dst, 0, u64::MAX), &sl),
            // A `no_write` callee neither changes nor frees `src`.
            InstData::Call { .. } | InstData::CallIndirect { .. } => !is_read(i) && crate::fnattr::inst_clobbers(cx, d),
            // (an acquire load or fence makes other threads' writes visible)
            ref d => d.may_clobber_memory(),
        }
    };
    for &b in &f.layout {
        let on_path = (fwd[b.index()] || b == cb) && bwd[b.index()];
        if !on_path {
            continue;
        }
        let ins = f.block_insts(b);
        // In the copy's block only what follows the copy counts; in a block
        // that was not re-entered, what follows the last read does not.
        let start = if b == cb && !fwd[b.index()] { ins.iter().position(|&x| x == ci).unwrap() + 1 } else { 0 };
        let end = if (fwd[b.index()] || b == cb) && cfg.succs(b).iter().any(|s| bwd[s.index()]) {
            ins.len()
        } else {
            ins.iter().rposition(|&x| is_read(x)).map_or(ins.len(), |k| k + 1)
        };
        for &i in &ins[start.min(end)..end] {
            if i != ci && bad(f, i) {
                return false;
            }
        }
    }
    // A param that also takes a constant (a null `None`, a dangling empty
    // pointer) stays a param: on those edges it is not the allocation, and a
    // test of it must still see the constant. What is passed into it from the
    // allocation becomes `src`, which is what it held there.
    let keep: Vec<Value> = set
        .iter()
        .copied()
        .filter(|&v| match f.value_def(v) {
            ValueDef::Param(b, k) => ix.incoming[b.index()].iter().any(|&(t, e)| iconst_of(f, f.resolve(f.list(edge(f, t, e).args)[k as usize])).is_some()),
            _ => false,
        })
        .collect();
    let replaced = |v: Value| set.contains(&v) && !keep.contains(&v);
    // Rewrite: the copy is the source.
    let shim = {
        let ins = f.block_insts(ab);
        let k = ins.iter().position(|&x| x == ai).unwrap();
        (k > 0)
            .then(|| ins[k - 1])
            .filter(|&x| matches!(*f.inst(x), InstData::Call { callee, args } if f.list(args).is_empty() && callee_is(decls, callee, "__rust_no_alloc_shim_is_unstable_v2")))
    };
    f.blocks[ab.index()].insts.retain(|&x| x != ai && Some(x) != shim);
    f.blocks[cb.index()].insts.retain(|&x| x != ci);
    for (db, di) in deallocs {
        f.blocks[db.index()].insts.retain(|&x| x != di);
    }
    // Operands may still name aliases of the set: resolve them first.
    crate::util::resolve_aliases(f);
    let src = f.resolve(src);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let mut hit = false;
            f.for_each_arg(i, |v| hit |= replaced(f.resolve(v)));
            if hit {
                f.map_args(i, |v| if replaced(v) { src } else { v });
            }
        }
    }
    true
}

/// Whether `v`, passed on an edge of terminator `t`, lands in a param that is
/// in the set.
fn param_target_in_set(f: &Function, t: Inst, v: Value, set: &[Value]) -> bool {
    for e in 0..num_edges(f, t) {
        let bc = edge(f, t, e);
        for (k, &a) in f.list(bc.args).iter().enumerate() {
            if f.resolve(a) == f.resolve(v) && !set.contains(&f.block_params(bc.block)[k]) {
                return false;
            }
        }
    }
    true
}
