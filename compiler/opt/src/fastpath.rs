//! Keep the way through a function that calls nothing free of a frame.
//!
//! A function that makes a call somewhere saves the link register and the
//! callee-saved registers its values live in on every entry, also on the
//! entries that return before any call: an iterator's `next` that hands out
//! the next element and only refills on an empty buffer, a destructor that
//! tests a tag first, a lookup whose miss allocates. This pass, run once
//! per module after every inlining decision, splits such a function in two:
//!
//! * the function itself keeps the blocks that reach a `return` through
//!   blocks that need no frame (no call, no stack slot). Where they leave
//!   for the rest, the block they enter becomes `return call @f.slow(..)`,
//!   a tail call: this half is a leaf and its values stay in the registers
//!   a call would clobber;
//! * `f.slow` is a copy of the function entered at those blocks (a selector
//!   says which, when there are several). The values that are live there
//!   are its parameters. A value the copy defines again (the kept blocks of
//!   a loop the rest comes back to are in both halves) goes through a stack
//!   slot that `sroa` turns back into block params.
//!
//! The copy holds everything the entered blocks reach, so nothing ever
//! comes back to the first half: what is duplicated is what both halves
//! reach. Every kept block reaches a `return` without a frame, and every
//! block the kept ones leave for needs one or is cold: no way that could
//! have done without the frame pays for the split. A function is split
//! when that costs little code ([`MAX_COST`]): one or two ways into the
//! rest and nothing shared ([`MAX_SHARED`]). Larger splits pay too (an
//! iterator whose refill comes back to the test of the fast way: all of the
//! loop is in both halves), but measured on a real application they bought
//! a quarter more run time for twenty times the code. Most splits that
//! share a few instructions are a loop's entry test: the kept part is the
//! loop that runs zero times, and the copy holds the test again (bench/
//! realworld: 42 such splits, +860 bytes; none of `bench/programs` runs
//! faster with them).

use whizzler_ir::*;
use rustc_hash::FxHashMap;

use crate::util::*;
use crate::{OptLevel, PassCtx};

/// What a split may add to the code: the instructions both halves hold,
/// and three for each block of the rest the kept part enters (the tail
/// call there, and its way into the copy).
const MAX_COST: usize = 8;
/// Instructions of the kept part that the rest comes back to, and that both
/// halves therefore hold.
const MAX_SHARED: usize = 0;
/// What a split may cost: [`MAX_COST`] and [`MAX_SHARED`].
#[derive(Clone, Copy)]
pub(crate) struct Budget {
    pub cost: usize,
    pub shared: usize,
}

/// Arguments passed in registers, per register file.
const MAX_REGS: usize = 8;

/// `WHIZZLER_FASTPATH_COST=<n>` (tuning): [`MAX_COST`].
fn max_cost() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_FASTPATH_COST").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_COST))
}

/// `WHIZZLER_FASTPATH_SHARED=<n>` (tuning): [`MAX_SHARED`].
fn max_shared() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_FASTPATH_SHARED").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_SHARED))
}

/// `WHIZZLER_FASTPATH_STATS=1` says what the pass did with each function.
fn stats() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_FASTPATH_STATS").is_ok_and(|v| v != "0"))
}

/// `WHIZZLER_NO_FASTPATH=1` turns the pass off.
fn disabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("WHIZZLER_NO_FASTPATH").is_ok_and(|v| v != "0"))
}

/// May the code generator need a frame for `i`: a call, or what it lowers
/// to one (memory operations, thread-local addresses, 128-bit arithmetic).
/// A stack slot needs one where its address is used, see [`plan`].
fn needs_frame(f: &Function, i: Inst) -> bool {
    match *f.inst(i) {
        InstData::Call { .. }
        | InstData::CallIndirect { .. }
        | InstData::Invoke { .. }
        | InstData::MemOp { .. }
        | InstData::TlsAddr { .. }
        | InstData::LandingPad => true,
        InstData::Binary { args: [a, _], .. } | InstData::Overflow { args: [a, _], .. } => f.value_type(a) == Type::I128,
        InstData::Unary { ty, arg, .. } => ty == Type::I128 || f.value_type(arg) == Type::I128,
        _ => false,
    }
}

struct Plan {
    /// The blocks of the rest the kept ones enter, in layout order.
    targets: Vec<Block>,
    /// Everything the targets reach.
    rest: BitSet,
    /// The parameters of the copy. The function's own come first, as its
    /// signature has them: they are in the registers they travel in. The
    /// others are shared by the targets, each of which hands over what is
    /// live where it is entered.
    params: Vec<AbiParam>,
    /// Per target: the values live there, each with its parameter.
    live: Vec<Vec<(Value, usize)>>,
    /// Per target: the parameter of each of its block params.
    xfer: Vec<Vec<usize>>,
    /// Constants and addresses the kept part computes for the rest: the
    /// copy computes them again where it uses them.
    remat: Vec<Value>,
    /// Block of each value's definition.
    home: Vec<Block>,
    /// Instructions both halves hold, instructions kept, cold targets.
    shape: (usize, usize, usize),
}

/// A value any block can compute again: a constant or an address.
fn remat(f: &Function, v: Value) -> bool {
    matches!(
        f.value_inst_data(v),
        Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } | InstData::SymbolAddr { .. } | InstData::StackAddr { .. })
    )
}

/// Blocks of `set` from which a `return` is reached through blocks of `set`.
fn reaches_return(f: &Function, set: &BitSet) -> BitSet {
    let n = f.blocks.len();
    let mut seen = BitSet::new(n);
    let mut stack: Vec<u32> = Vec::new();
    for b in set.iter() {
        if matches!(f.terminator(Block::new(b)).map(|t| f.inst(t)), Some(InstData::Return { .. })) {
            seen.insert(b);
            stack.push(b as u32);
        }
    }
    if stack.is_empty() {
        return seen;
    }
    // Predecessors inside `set`, as one array indexed through `start`.
    let mut start = vec![0u32; n + 1];
    for b in set.iter() {
        for s in f.successors(Block::new(b)) {
            if set.contains(s.index()) {
                start[s.index() + 1] += 1;
            }
        }
    }
    for k in 0..n {
        start[k + 1] += start[k];
    }
    let mut fill = start.clone();
    let mut preds = vec![0u32; start[n] as usize];
    for b in set.iter() {
        for s in f.successors(Block::new(b)) {
            if set.contains(s.index()) {
                preds[fill[s.index()] as usize] = b as u32;
                fill[s.index()] += 1;
            }
        }
    }
    while let Some(b) = stack.pop() {
        for &p in &preds[start[b as usize] as usize..start[b as usize + 1] as usize] {
            if seen.insert(p as usize) {
                stack.push(p);
            }
        }
    }
    seen
}

/// What [`plan`] says of a function it leaves alone because a kept block
/// would use the address of a stack slot ([`split_address_edges`] may help).
const ADDRESSES: &str = "stack addresses";

fn plan(f: &Function, budget: Budget, win64: bool) -> Result<Plan, &'static str> {
    let entry = f.entry_block().ok_or("no body")?;
    if f.block_insts(entry).iter().any(|&i| needs_frame(f, i)) {
        return Err("the entry needs a frame");
    }
    let mut addresses = false;
    plan_in(f, entry, budget, win64, &mut addresses).map_err(|why| if addresses { ADDRESSES } else { why })
}

fn plan_in(f: &Function, entry: Block, budget: Budget, win64: bool, addresses: &mut bool) -> Result<Plan, &'static str> {
    let n = f.blocks.len();
    // The blocks the entry reaches through blocks that need no frame and
    // are not cold. Only those, and the ones they leave for, are looked at:
    // most functions call something right away.
    let mut bad = BitSet::new(n);
    let mut clean = BitSet::new(n);
    let mut keep;
    let mut rounds = 0;
    loop {
        let mut cand = BitSet::new(n);
        let mut stack = vec![entry];
        let mut seen = BitSet::new(n);
        seen.insert(entry.index());
        while let Some(b) = stack.pop() {
            if f.blocks[b.index()].cold || bad.contains(b.index()) {
                continue;
            }
            if !clean.contains(b.index()) {
                if f.block_insts(b).iter().any(|&i| needs_frame(f, i)) {
                    bad.insert(b.index());
                    continue;
                }
                clean.insert(b.index());
            }
            cand.insert(b.index());
            for s in f.successors(b) {
                if seen.insert(s.index()) {
                    stack.push(s);
                }
            }
        }
        if !cand.contains(entry.index()) {
            return Err("the entry needs a frame");
        }
        keep = reaches_return(f, &cand);
        if !keep.contains(entry.index()) {
            return Err("no way out without a frame");
        }
        // A kept block computes the address of a stack slot only for the
        // rest: one that uses it needs the frame.
        let mut more = false;
        for b in keep.iter().filter(|_| !f.slots.is_empty()) {
            let mut uses = false;
            for &i in &f.blocks[b].insts {
                f.for_each_arg(i, |v| uses |= matches!(f.value_inst_data(v), Some(InstData::StackAddr { .. })));
            }
            if uses {
                bad.insert(b);
                more = true;
            }
        }
        if !more {
            break;
        }
        *addresses = true;
        rounds += 1;
        if rounds == 4 {
            return Err(ADDRESSES);
        }
    }
    let mut rest = BitSet::new(n);
    let mut ways = 0;
    for b in keep.iter() {
        for s in f.successors(Block::new(b)) {
            if !keep.contains(s.index()) && rest.insert(s.index()) {
                ways += 1;
            }
        }
    }
    if ways == 0 || 3 * ways > budget.cost {
        return Err(if ways == 0 { "nothing needs a frame" } else { "costs too much" });
    }
    let targets: Vec<Block> = f.layout.iter().copied().filter(|b| rest.contains(b.index())).collect();
    let mut stack = targets.clone();
    while let Some(b) = stack.pop() {
        for s in f.successors(b) {
            if rest.insert(s.index()) {
                stack.push(s);
            }
        }
    }
    let shared = keep.iter().filter(|&b| rest.contains(b)).map(|b| f.blocks[b].insts.len()).sum::<usize>();
    if shared + 3 * targets.len() > budget.cost || shared > budget.shared {
        return Err("costs too much");
    }
    // The rest must be what needs the frame; a function whose calls are all
    // behind the kept part's `return`s has nothing to gain.
    if !rest.iter().any(|b| bad.contains(b) || f.blocks[b].insts.iter().any(|&i| needs_frame(f, i))) {
        return Err("nothing needs a frame");
    }
    let shape = (shared, keep.iter().map(|b| f.blocks[b].insts.len()).sum::<usize>(), targets.iter().filter(|t| f.blocks[t.index()].cold).count());
    // Where the kept blocks define each of their values.
    let mut home = vec![Block::INVALID; f.values.len()];
    for b in keep.iter() {
        let b = Block::new(b);
        for &p in f.block_params(b) {
            home[p.index()] = b;
        }
        for &i in f.block_insts(b) {
            for v in f.inst_results(i) {
                home[v.index()] = b;
            }
        }
    }
    // What the rest uses of them, and where: a set of candidates per block
    // (the uses, but for a value the block itself defines).
    let mut again: Vec<Value> = Vec::new();
    let mut cands: Vec<Value> = Vec::new();
    let mut cand_ix: FxHashMap<Value, u32> = FxHashMap::default();
    let rest_blocks: Vec<Block> = f.layout.iter().copied().filter(|b| rest.contains(b.index())).collect();
    let mut gens = vec![0u64; n];
    let mut many = false;
    for &b in &rest_blocks {
        let mut g = 0u64;
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                let h = home[v.index()];
                if h == Block::INVALID {
                    return;
                }
                let k = match cand_ix.get(&v) {
                    Some(&k) => k,
                    None => {
                        let k = if remat(f, v) {
                            again.push(v);
                            u32::MAX
                        } else {
                            cands.push(v);
                            cands.len() as u32 - 1
                        };
                        cand_ix.insert(v, k);
                        k
                    }
                };
                if k >= 64 {
                    many |= k != u32::MAX;
                } else if h != b {
                    g |= 1 << k;
                }
            });
        }
        gens[b.index()] = g;
    }
    if many {
        return Err("too many values");
    }
    // Their liveness over the rest: a target is handed what is live where
    // it is entered. (A value both halves define is dead from its
    // definition in the copy up.)
    let mut kills = vec![0u64; n];
    for (k, &v) in cands.iter().enumerate() {
        kills[home[v.index()].index()] |= 1 << k;
    }
    let mut live_in = vec![0u64; n];
    let mut changed = !cands.is_empty();
    while changed {
        changed = false;
        for &b in rest_blocks.iter().rev() {
            let mut out = 0u64;
            for s in f.successors(b) {
                out |= live_in[s.index()];
            }
            let new = gens[b.index()] | (out & !kills[b.index()]);
            changed |= new != live_in[b.index()];
            live_in[b.index()] = new;
        }
    }
    // Parameters. The function's own keep their places; a target puts each
    // other value it hands over in a parameter of its type that it does not
    // use yet.
    let own = f.block_params(entry);
    if own.len() != f.sig.params.len() {
        return Err("parameters");
    }
    let mut params: Vec<AbiParam> = f.sig.params.clone();
    let mut bound = vec![false; params.len()];
    let mut live: Vec<Vec<(Value, usize)>> = Vec::new();
    let mut xfer: Vec<Vec<usize>> = Vec::new();
    for &t in &targets {
        let mut used = vec![false; params.len()];
        let mut l: Vec<(Value, usize)> = Vec::new();
        let mine: Vec<Value> = (0..cands.len()).filter(|&k| live_in[t.index()] >> k & 1 != 0).map(|k| cands[k]).collect();
        for &v in &mine {
            if let Some(j) = own.iter().position(|&p| p == v) {
                used[j] = true;
                l.push((v, j));
            }
        }
        let place = |ty: Type, used: &mut Vec<bool>, params: &mut Vec<AbiParam>| {
            if ty == Type::I128 {
                return None;
            }
            // First a parameter that is no one's own, then one of the
            // function's that is dead here.
            let free = |j: usize, used: &[bool], params: &[AbiParam]| !used[j] && params[j] == AbiParam::new(ty);
            let j = (own.len()..params.len()).chain(0..own.len()).find(|&j| free(j, used, params)).unwrap_or_else(|| {
                params.push(AbiParam::new(ty));
                used.push(false);
                params.len() - 1
            });
            used[j] = true;
            Some(j)
        };
        for &v in &mine {
            if !own.contains(&v) {
                let j = place(f.value_type(v), &mut used, &mut params).ok_or("a 128-bit value")?;
                l.push((v, j));
            }
        }
        let mut x = Vec::new();
        for &p in f.block_params(t) {
            x.push(place(f.value_type(p), &mut used, &mut params).ok_or("a 128-bit value")?);
        }
        bound.resize(params.len(), false);
        for &(_, j) in &l {
            bound[j] = true;
        }
        for &j in &x {
            bound[j] = true;
        }
        live.push(l);
        xfer.push(x);
    }
    // Everything travels in registers, or the call is no tail call. An own
    // parameter no target hands over goes first when there are too many.
    let fits = |params: &[AbiParam]| {
        if win64 {
            // The optional selector shares one of the four positional slots.
            // Win64 passes vector arguments through temporaries in the caller.
            return params.len() + usize::from(targets.len() > 1) <= 4
                && params.iter().all(|p| !matches!(p.ty, Type::I128 | Type::V128));
        }
        let fps = params.iter().filter(|p| p.ty.uses_fp_regs()).count();
        let ints = params.len() - fps + usize::from(targets.len() > 1);
        ints <= MAX_REGS && fps <= MAX_REGS && params.iter().all(|p| p.ty != Type::I128)
    };
    if !fits(&params) {
        let mut renum = vec![usize::MAX; params.len()];
        let mut kept: Vec<AbiParam> = Vec::new();
        for (j, p) in params.iter().enumerate() {
            if bound[j] {
                renum[j] = kept.len();
                // What a parameter's purpose says of its neighbours (or of
                // the caller's memory) no longer holds in a signature some
                // of them left: but for a struct-return pointer, plain.
                let purpose = if p.purpose == ArgPurpose::StructReturn { p.purpose } else { ArgPurpose::Normal };
                kept.push(AbiParam { purpose, ..*p });
            }
        }
        if !fits(&kept) {
            return Err("too many values");
        }
        params = kept;
        for j in live.iter_mut().flat_map(|l| l.iter_mut().map(|e| &mut e.1)).chain(xfer.iter_mut().flatten()) {
            *j = renum[*j];
        }
    }
    Ok(Plan { targets, rest, params, live, xfer, remat: again, home, shape })
}

fn zero(f: &mut Function, ty: Type, out: &mut Vec<Inst>) -> Value {
    let (i, v) = if ty == Type::V128 { make_vconst(f, 0) } else { make_const(f, ty, 0).expect("a scalar constant") };
    out.push(i);
    v
}

/// The copy of `f` entered at the plan's targets.
fn slow_half(f: &Function, p: &Plan, name: &str) -> (Function, bool) {
    let mut g = f.clone();
    g.resolve_all_aliases();
    g.name = name.to_string();
    g.emit_order.clear();
    // These describe the entry params of the original.
    g.ro_args.clear();
    g.noalias_args.clear();
    g.deref_args.clear();
    let e = g.create_block();
    let ep: Vec<Value> = p.params.iter().map(|a| g.append_block_param(e, a.ty)).collect();
    let sel = (p.targets.len() > 1).then(|| g.append_block_param(e, Type::I32));
    // A value the copy does not define again, in the same parameter
    // wherever it is handed over, is that parameter. The others live in a
    // stack slot of the copy: a target writes what it is entered with, a
    // definition the copy has too writes again, the uses read. `sroa`
    // makes block params of that.
    let mut direct: FxHashMap<Value, Value> = FxHashMap::default();
    let mut slots: FxHashMap<Value, StackSlot> = FxHashMap::default();
    for &(v, j) in p.live.iter().flatten() {
        let one = !p.rest.contains(p.home[v.index()].index()) && p.live.iter().flatten().all(|&(w, k)| w != v || k == j);
        if one {
            direct.insert(v, ep[j]);
        } else {
            let ty = f.value_type(v);
            slots.entry(v).or_insert_with(|| g.create_stack_slot(ty.bytes(), ty.bytes()));
        }
    }
    let flags = MemFlags::trusted().with(MemFlags::STACK);
    let rest_blocks: Vec<Block> = g.layout.iter().copied().filter(|b| p.rest.contains(b.index())).collect();
    // A constant or an address with several users is computed once, on
    // the way in (the original had it in one place too).
    let mut users: FxHashMap<Value, u32> = FxHashMap::default();
    for &b in &rest_blocks {
        for &i in &g.blocks[b.index()].insts {
            g.for_each_arg(i, |a| {
                if p.remat.contains(&a) {
                    *users.entry(a).or_default() += 1;
                }
            });
        }
    }
    let mut once: FxHashMap<Value, Value> = FxHashMap::default();
    for &a in &p.remat {
        if users.get(&a).is_some_and(|&n| n > 1) {
            let d = *g.value_inst_data(a).unwrap();
            let (ni, nv) = make_single_result_inst(&mut g, d, f.value_type(a));
            g.blocks[e.index()].insts.push(ni);
            once.insert(a, nv);
        }
    }
    for &b in &rest_blocks {
        let old = std::mem::take(&mut g.blocks[b.index()].insts);
        let mut new = Vec::with_capacity(old.len());
        for i in old {
            let mut subst: smallvec::SmallVec<[(Value, Value); 2]> = smallvec::SmallVec::new();
            let mut prep: smallvec::SmallVec<[Inst; 4]> = smallvec::SmallVec::new();
            for a in g.inst_args(i) {
                if subst.iter().any(|l| l.0 == a) {
                    continue;
                }
                if let Some(&nv) = once.get(&a) {
                    subst.push((a, nv));
                } else if p.remat.contains(&a) {
                    let d = *g.value_inst_data(a).unwrap();
                    let (ni, nv) = make_single_result_inst(&mut g, d, f.value_type(a));
                    prep.push(ni);
                    subst.push((a, nv));
                } else if let Some(&nv) = direct.get(&a) {
                    subst.push((a, nv));
                } else if let Some(&slot) = slots.get(&a) {
                    let ptr_ty = g.pointer_type();
                    let (ai, av) = make_single_result_inst(&mut g, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
                    let (li, lv) = make_single_result_inst(&mut g, InstData::Load { ty: f.value_type(a), flags, addr: av, offset: 0 }, f.value_type(a));
                    prep.extend([ai, li]);
                    subst.push((a, lv));
                }
            }
            if !prep.is_empty() {
                let at = if matches!(g.inst(i), InstData::Invoke { .. }) {
                    new.iter().rposition(|&prev| g.inst(prev).is_call()).unwrap_or(new.len())
                } else {
                    new.len()
                };
                new.splice(at..at, prep);
            }
            if !subst.is_empty() {
                g.map_args(i, |a| subst.iter().find(|l| l.0 == a).map_or(a, |l| l.1));
            }
            new.push(i);
        }
        g.blocks[b.index()].insts = new;
    }
    let store = |g: &mut Function, v: Value, slot: StackSlot| {
        let ptr_ty = g.pointer_type();
        let (ai, av) = make_single_result_inst(g, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
        let si = g.make_inst(InstData::Store { flags, value: v, addr: av, offset: 0 }, &[]);
        [ai, si]
    };
    for (&v, &slot) in &slots {
        let b = p.home[v.index()];
        if !p.rest.contains(b.index()) {
            continue;
        }
        let at = match g.values[v.index()].def {
            ValueDef::Result(d, _) => g.blocks[b.index()].insts.iter().position(|&x| x == d).expect("the definition is in its block") + 1,
            _ => 0,
        };
        let s = store(&mut g, v, slot);
        g.blocks[b.index()].insts.splice(at..at, s);
    }
    // The way in: per target, what it is entered with.
    let mut ways: Vec<BlockCall> = Vec::new();
    for (ti, &t) in p.targets.iter().enumerate() {
        let l = if sel.is_some() { g.append_block() } else { e };
        for &(v, j) in &p.live[ti] {
            if let Some(&slot) = slots.get(&v) {
                let s = store(&mut g, ep[j], slot);
                g.blocks[l.index()].insts.extend(s);
            }
        }
        let args: Vec<Value> = p.xfer[ti].iter().map(|&j| ep[j]).collect();
        let dest = g.block_call(t, &args);
        if sel.is_some() {
            let j = g.make_inst(InstData::Jump { dest }, &[]);
            g.blocks[l.index()].insts.push(j);
            g.blocks[l.index()].cold = g.blocks[t.index()].cold;
            let none = g.make_list(&[]);
            ways.push(BlockCall { block: l, args: none });
        } else {
            ways.push(dest);
        }
    }
    let term = match (sel, ways.len()) {
        (None, _) => InstData::Jump { dest: ways[0] },
        (Some(sel), 2) => InstData::Brif { cond: sel, then_dest: ways[1], else_dest: ways[0] },
        (Some(sel), k) => {
            let cases: Vec<(u64, BlockCall)> = (0..k - 1).map(|ti| (ti as u64, ways[ti])).collect();
            let table = g.create_switch(SwitchData { cases, default: ways[k - 1] });
            InstData::Switch { arg: sel, table }
        }
    };
    let ti = g.make_inst(term, &[]);
    g.blocks[e.index()].insts.push(ti);
    g.layout.insert(0, e);
    g.sig = Signature { params: p.params.clone(), returns: f.sig.returns.clone(), call_conv: f.sig.call_conv, variadic_from: None };
    if sel.is_some() {
        g.sig.params.push(AbiParam::new(Type::I32));
    }
    remove_unreachable_blocks(&mut g);
    (g, !slots.is_empty())
}

/// Turns the plan's targets into tail calls of `slow`.
fn fast_half(f: &mut Function, p: &Plan, slow: FuncId) {
    let rets: Vec<Type> = f.sig.returns.iter().map(|r| r.ty).collect();
    let own: Vec<Value> = f.block_params(f.entry_block().unwrap()).to_vec();
    for (ti, &t) in p.targets.iter().enumerate() {
        let mut insts = Vec::new();
        let mut args: Vec<Value> = Vec::new();
        for (j, a) in p.params.iter().enumerate() {
            let v = if let Some(&(v, _)) = p.live[ti].iter().find(|e| e.1 == j) {
                v
            } else if let Some(k) = p.xfer[ti].iter().position(|&x| x == j) {
                f.block_params(t)[k]
            } else if j < own.len() && f.sig.params.get(j) == Some(a) {
                // Dead here, and where it travels already.
                own[j]
            } else {
                zero(f, a.ty, &mut insts)
            };
            args.push(v);
        }
        if p.targets.len() > 1 {
            let (i, v) = make_const(f, Type::I32, ti as u128).unwrap();
            insts.push(i);
            args.push(v);
        }
        let args = f.make_list(&args);
        let call = f.make_inst(InstData::Call { callee: slow, args }, &rets);
        let results: Vec<Value> = f.inst_results(call).collect();
        let results = f.make_list(&results);
        let ret = f.make_inst(InstData::Return { args: results }, &[]);
        insts.extend([call, ret]);
        f.blocks[t.index()].insts = insts;
    }
    remove_unreachable_blocks(f);
    if !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. })) {
        f.slots.clear();
    }
    f.emit_order.clear();
}

/// Does some edge hand the address of a stack slot to its target?
fn passes_address(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        let mut passes = false;
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| passes |= f.list(bc.args).iter().any(|&v| matches!(f.value_inst_data(v), Some(InstData::StackAddr { .. }))));
        }
        passes
    })
}

/// Gives every edge that hands the address of a stack slot to its target a
/// block of its own: the block then stands for the edge in the rest (the
/// copy computes the address there), and the block the edge leaves can stay.
fn split_address_edges(f: &mut Function) -> bool {
    let mut changed = false;
    for k in 0..f.layout.len() {
        let b = f.layout[k];
        let Some(t) = f.terminator(b) else { continue };
        if matches!(f.inst(t), InstData::Invoke { .. } | InstData::Return { .. }) {
            continue;
        }
        let mut edges: smallvec::SmallVec<[BlockCall; 2]> = smallvec::SmallVec::new();
        f.for_each_dest(t, |bc| edges.push(*bc));
        let mut new: smallvec::SmallVec<[Option<Block>; 2]> = smallvec::SmallVec::new();
        for bc in &edges {
            let passes = f.list(bc.args).iter().any(|&v| matches!(f.value_inst_data(v), Some(InstData::StackAddr { .. })));
            new.push(passes.then(|| {
                let x = f.append_block();
                f.blocks[x.index()].cold = f.blocks[bc.block.index()].cold;
                let j = f.make_inst(InstData::Jump { dest: *bc }, &[]);
                f.blocks[x.index()].insts.push(j);
                x
            }));
        }
        if new.iter().any(Option::is_some) {
            let empty = f.make_list(&[]);
            let mut k = 0;
            f.for_each_dest_mut(t, |bc| {
                if let Some(x) = new[k] {
                    *bc = BlockCall { block: x, args: empty };
                }
                k += 1;
            });
            changed = true;
        }
    }
    changed
}

pub fn run(m: &mut Module, level: OptLevel, win64: bool) -> bool {
    !disabled() && run_with(m, level, Budget { cost: max_cost(), shared: max_shared() }, win64)
}

/// [`run`] with what a split may cost.
pub(crate) fn run_with(m: &mut Module, level: OptLevel, budget: Budget, win64: bool) -> bool {
    let candidates: Vec<usize> = (0..m.bodies.len())
        .filter(|&k| {
            let d = m.decls.func(FuncId::new(k));
            !d.noreturn
                && !d.cold
                && !d.name.starts_with("__whizzler_")
                && m.bodies[k].as_ref().is_some_and(|f| f.layout.len() >= 3 && f.sig.variadic_from.is_none())
        })
        .collect();
    if candidates.is_empty() {
        return false;
    }
    let show_stats = stats();
    let analyze_one = |k: usize| {
        let f = m.bodies[k].as_ref().unwrap();
        let mut p = plan(f, budget, win64);
        let mut replacement = None;
        // An edge that hands a stack address to the rest keeps its block
        // from being kept: try with such edges in blocks of their own.
        if p.as_ref().is_err_and(|&why| why == ADDRESSES) && passes_address(f) {
            let mut split = f.clone();
            split_address_edges(&mut split);
            if let Ok(q) = plan(&split, budget, win64) {
                replacement = Some(split);
                p = Ok(q);
            }
        }
        p.map(|p| (replacement, p))
    };
    let n = candidates.len();
    let threads = whizzler_ir::threads::limit().min(n / 16 + 1);
    let plans: Vec<_> = if threads <= 1 {
        candidates.iter().map(|&k| analyze_one(k)).collect()
    } else {
        let out: Vec<_> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        whizzler_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let result = analyze_one(candidates[i]);
                *out[i].lock().unwrap() = Some(result);
            }
        });
        out.into_iter().map(|slot| slot.into_inner().unwrap().unwrap()).collect()
    };

    // Materialize split pairs in deterministic FuncId order.
    let mut work: Vec<(usize, FuncId, Function, Function, bool)> = Vec::new();
    // Debug info: where each function's entry is (built for the first split).
    let mut debug_at: Option<FxHashMap<FuncId, usize>> = None;
    for (k, planned) in candidates.into_iter().zip(plans) {
        let (replacement, p) = match planned {
            Ok(plan) => plan,
            Err(why) => {
                if show_stats {
                    eprintln!("fastpath: {} left alone: {why}", m.bodies[k].as_ref().unwrap().name);
                }
                continue;
            }
        };
        let id = FuncId::new(k);
        let name = format!("{}.slow", m.decls.func(id).name);
        if m.decls.func_by_name(&name).is_some() {
            if show_stats {
                eprintln!("fastpath: {} left alone: its name", m.bodies[k].as_ref().unwrap().name);
            }
            continue;
        }
        let nounwind = m.decls.func(id).nounwind;
        let mut f = replacement.unwrap_or_else(|| m.bodies[k].take().unwrap());
        m.bodies[k] = None;
        if show_stats {
            eprintln!("fastpath: {} split, targets {} cold {} shared {} kept {} of {} params {}", f.name, p.targets.len(), p.shape.2, p.shape.0, p.shape.1, f.num_live_insts(), p.params.len());
        }
        let (g, slots) = slow_half(&f, &p, &name);
        let slow = m.declare_func(&name, g.sig.clone(), Linkage::Local);
        m.decls.funcs[slow.index()].inline = InlineHint::Never;
        m.decls.funcs[slow.index()].nounwind = nounwind;
        // Debug info: the slow half is code of the function it was split
        // from (its instructions keep their locations): a line table for
        // it too, under its own symbol.
        if let Some(dbg) = m.decls.debug.as_deref_mut() {
            let at = debug_at.get_or_insert_with(|| dbg.funcs.iter().enumerate().map(|(i, d)| (d.func, i)).collect());
            if let Some(&i) = at.get(&id) {
                let entry = DebugFunc { func: slow, linkage_name: name.clone(), ..dbg.funcs[i].clone() };
                dbg.funcs.push(entry);
            }
        }
        fast_half(&mut f, &p, slow);
        work.push((k, slow, f, g, slots));
    }
    if work.is_empty() {
        return false;
    }
    let decls = &m.decls;
    let cx = PassCtx { decls, level, attrs: None };
    let clean_pair = |(_, _, f, g, slots): &mut (usize, FuncId, Function, Function, bool)| {
        let passes: [&[&str]; 2] = [if *slots { &["sroa", "dce", "cfg_simplify", "layout", "compact"] } else { &["layout", "compact"] }, &["dce", "cfg_simplify", "layout", "compact"]];
        for (func, list) in [g, f].into_iter().zip(passes) {
            for name in list {
                (crate::pass_by_name(name).unwrap().run)(func, &cx);
            }
        }
    };
    let nw = work.len();
    let wthreads = whizzler_ir::threads::limit().min(nw / 2 + 1);
    if wthreads <= 1 {
        for item in &mut work {
            clean_pair(item);
        }
    } else {
        let slots: Vec<std::sync::Mutex<Option<(usize, FuncId, Function, Function, bool)>>> =
            work.into_iter().map(|w| std::sync::Mutex::new(Some(w))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        whizzler_ir::threads::run(wthreads, || {
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                let mut item = slot.lock().unwrap().take().unwrap();
                clean_pair(&mut item);
                *slot.lock().unwrap() = Some(item);
            }
        });
        work = slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect();
    }
    for (k, slow, f, g, _) in work {
        m.bodies[k] = Some(f);
        m.define_func(slow, g);
    }
    true
}
