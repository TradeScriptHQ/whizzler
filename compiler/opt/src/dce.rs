//! Aggressive dead code elimination.
//!
//! Marks live everything reachable (through operands, and from block params
//! to the matching incoming branch arguments) from the roots: instructions
//! with side effects and the non-argument operands of terminators. Removes
//! every unmarked instruction and every unmarked block param (with its
//! branch arguments), which also deletes dead block-param cycles such as
//! unused loop-carried values. Linear time.
//!
//! A call of libc's `memcmp`, `bcmp` or `strlen` whose result nothing uses
//! is no root: they only read. (`slice.binary_search_by(|x| if key <
//! x.start { Greater } else if key > x.end { Less } else { Equal })` only
//! asks whether the answer is `Greater` inside its loop: for keys that
//! compare as bytes, the second `memcmp` is left with no reader.)

use whizzler_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let changed = dce_with(f, Some(cx.decls));
    crate::util::drop_dead_lifetime_markers(f) | changed
}

pub fn dce(f: &mut Function) -> bool {
    dce_with(f, None)
}

/// A call that only reads memory and returns: removable when its result is
/// unused. Not the call an `invoke` belongs to (none of these unwinds, but
/// the terminator must keep its call).
fn reader_call(f: &Function, decls: Option<&ModuleDecls>, b: Block, i: Inst) -> bool {
    let (Some(decls), InstData::Call { callee, .. }) = (decls, f.inst(i)) else { return false };
    let d = decls.func(*callee);
    d.linkage == Linkage::Import
        && matches!(d.name.as_str(), "memcmp" | "bcmp" | "strlen")
        && !decls.may_unwind(*callee)
        && !matches!(f.block_insts(b), [.., c, t] if *c == i && matches!(f.inst(*t), InstData::Invoke { .. }))
}

#[derive(Default)]
struct DceScratch {
    arg_heads: Vec<usize>,
    arg_lists: Vec<(ValueList, usize)>,
    live_val: Vec<u64>,
    live_inst: Vec<u64>,
    work: Vec<Value>,
    unmarked_blocks: Vec<Block>,
    param_blocks: Vec<Block>,
    overflow_blocks: Vec<Block>,
}

thread_local! {
    static DCE_SCRATCH: std::cell::RefCell<DceScratch> = std::cell::RefCell::new(DceScratch::default());
}

fn recycle_scratch(sc: DceScratch) {
    if sc.arg_heads.capacity() <= 1 << 16
        && sc.arg_lists.capacity() <= 1 << 16
        && sc.live_val.capacity() <= 1 << 16
        && sc.live_inst.capacity() <= 1 << 16
        && sc.work.capacity() <= 1 << 16
        && sc.unmarked_blocks.capacity() <= 1 << 16
        && sc.param_blocks.capacity() <= 1 << 16
        && sc.overflow_blocks.capacity() <= 1 << 16
    {
        let _ = DCE_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

#[inline]
fn reset_bits(v: &mut Vec<u64>, n: usize) {
    v.clear();
    v.resize(n.div_ceil(64), 0);
}

#[inline]
fn insert_bit(v: &mut [u64], i: usize) -> bool {
    let (w, b) = (i / 64, 1u64 << (i % 64));
    let was = v[w] & b != 0;
    v[w] |= b;
    !was
}

#[inline]
fn has_bit(v: &[u64], i: usize) -> bool {
    v[i / 64] & (1u64 << (i % 64)) != 0
}

#[inline]
fn set_bit(v: &mut [u64], i: usize) {
    v[i / 64] |= 1u64 << (i % 64);
}

fn dce_with(f: &mut Function, decls: Option<&ModuleDecls>) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    if f.layout.len() == 1 && matches!(f.block_insts(entry), [t] if f.inst(*t).is_terminator()) {
        return false;
    }
    let mut sc = DCE_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let changed = if crate::util::pipe_operands_resolved(f) || !f.has_aliases() {
        dce_inner::<true>(f, decls, entry, &mut sc)
    } else {
        dce_inner::<false>(f, decls, entry, &mut sc)
    };
    recycle_scratch(sc);
    changed
}

/// Unified reverse-layout sweep + residual worklist DCE.
///
/// Walking `f.layout` and each block's instructions in reverse resolves almost
/// all def->use chains sequentially in a single pass with zero worklist pushes
/// or `f.values` definition lookups. Only backedges, out-of-order dominators,
/// and block-param cycles touch the residual worklist.
fn dce_inner<const RESOLVED: bool>(
    f: &mut Function,
    decls: Option<&ModuleDecls>,
    entry: Block,
    sc: &mut DceScratch,
) -> bool {
    sc.arg_heads.clear();
    sc.arg_lists.clear();
    reset_bits(&mut sc.live_val, f.values.len());
    reset_bits(&mut sc.live_inst, f.insts.len());
    sc.work.clear();
    sc.unmarked_blocks.clear();
    sc.param_blocks.clear();
    sc.overflow_blocks.clear();

    macro_rules! resolve {
        ($v:expr) => {{
            if RESOLVED { $v } else { f.resolve($v) }
        }};
    }

    macro_rules! mark_val {
        ($v:expr) => {{
            let v = resolve!($v);
            set_bit(&mut sc.live_val, v.index());
        }};
    }

    macro_rules! mark_work {
        ($v:expr) => {{
            let v = resolve!($v);
            if insert_bit(&mut sc.live_val, v.index()) {
                sc.work.push(v);
            }
        }};
    }

    macro_rules! mark_inst_args_with {
        ($i:expr, $mark:ident) => {{
            match *f.inst($i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::VariadicStart => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => $mark!(arg),
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    $mark!(a);
                    $mark!(b2);
                }
                InstData::Select { cond, args: [a, b2] } => {
                    $mark!(cond);
                    $mark!(a);
                    $mark!(b2);
                }
                InstData::Call { args, .. } => {
                    for &a in f.list(args) {
                        $mark!(a);
                    }
                }
                _ => f.for_each_arg($i, |a| $mark!(a)),
            }
        }};
    }

    macro_rules! record_and_mark_dest {
        ($dest:expr) => {{
            let dest = $dest;
            if !dest.args.is_empty() {
                if sc.arg_heads.is_empty() {
                    sc.arg_heads.resize(f.blocks.len(), 0);
                }
                let head = &mut sc.arg_heads[dest.block.index()];
                sc.arg_lists.push((dest.args, *head));
                *head = sc.arg_lists.len();
                let params = &f.blocks[dest.block.index()].params;
                let args = f.list(dest.args);
                for (&p, &a) in params.iter().zip(args.iter()) {
                    if has_bit(&sc.live_val, p.index()) {
                        mark_val!(a);
                    }
                }
            }
        }};
    }

    let mut num_insts = 0usize;
    let mut live_inst_count = 0usize;

    // Pass 1: reverse sweep over `f.layout` and each block's instructions.
    for bi in (0..f.layout.len()).rev() {
        let b = f.layout[bi];
        let block = &f.blocks[b.index()];
        let n_insts = block.insts.len();
        num_insts += n_insts;
        if b != entry && !block.params.is_empty() {
            sc.param_blocks.push(b);
        }
        if n_insts == 0 {
            continue;
        }
        let mut block_unmarked = false;
        let mut block_overflow = false;
        let last = block.insts[n_insts - 1];
        let mut is_invoke = false;
        match *f.inst(last) {
            InstData::Jump { dest } => {
                set_bit(&mut sc.live_inst, last.index());
                live_inst_count += 1;
                record_and_mark_dest!(dest);
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                set_bit(&mut sc.live_inst, last.index());
                live_inst_count += 1;
                record_and_mark_dest!(then_dest);
                record_and_mark_dest!(else_dest);
                mark_val!(cond);
            }
            InstData::Invoke { normal, unwind, .. } => {
                is_invoke = true;
                set_bit(&mut sc.live_inst, last.index());
                live_inst_count += 1;
                record_and_mark_dest!(normal);
                record_and_mark_dest!(unwind);
            }
            InstData::Switch { arg, table } => {
                set_bit(&mut sc.live_inst, last.index());
                live_inst_count += 1;
                let sw = &f.switches[table.index()];
                for &(_, bc) in &sw.cases {
                    record_and_mark_dest!(bc);
                }
                record_and_mark_dest!(sw.default);
                mark_val!(arg);
            }
            InstData::Return { args } => {
                set_bit(&mut sc.live_inst, last.index());
                live_inst_count += 1;
                for &v in f.list(args) {
                    mark_val!(v);
                }
            }
            InstData::Trap { .. } => {
                set_bit(&mut sc.live_inst, last.index());
                live_inst_count += 1;
            }
            ref d => {
                let res = f.results[last.index()];
                let res_live = if res.len == 1 {
                    has_bit(&sc.live_val, res.first as usize)
                } else if res.len == 0 {
                    false
                } else {
                    (res.first..res.first + res.len as u32).any(|v| has_bit(&sc.live_val, v as usize))
                };
                if matches!(d, InstData::Overflow { .. }) {
                    block_overflow = true;
                }
                if res_live || !(d.is_removable_if_unused() || reader_call(f, decls, b, last)) {
                    set_bit(&mut sc.live_inst, last.index());
                    live_inst_count += 1;
                    mark_inst_args_with!(last, mark_val);
                } else {
                    block_unmarked = true;
                }
            }
        }

        let body_len = n_insts - 1;
        let insts_slice = &f.blocks[b.index()].insts[..body_len];
        for k in (0..body_len).rev() {
            let i = insts_slice[k];
            let res = f.results[i.index()];
            let res_live = if res.len == 1 {
                has_bit(&sc.live_val, res.first as usize)
            } else if res.len == 0 {
                false
            } else {
                (res.first..res.first + res.len as u32).any(|v| has_bit(&sc.live_val, v as usize))
            };
            if res_live {
                set_bit(&mut sc.live_inst, i.index());
                live_inst_count += 1;
                if matches!(*f.inst(i), InstData::Overflow { .. }) {
                    block_overflow = true;
                }
                mark_inst_args_with!(i, mark_val);
            } else {
                let removable = match *f.inst(i) {
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::Binary { .. }
                    | InstData::Unary { .. }
                    | InstData::Icmp { .. }
                    | InstData::Fcmp { .. }
                    | InstData::Select { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. } => true,
                    InstData::Overflow { .. } => {
                        block_overflow = true;
                        true
                    }
                    InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
                    ref d if d.is_removable_if_unused() => true,
                    _ => !(is_invoke && k + 1 == body_len) && reader_call(f, decls, b, i),
                };
                if removable {
                    block_unmarked = true;
                } else {
                    set_bit(&mut sc.live_inst, i.index());
                    live_inst_count += 1;
                    mark_inst_args_with!(i, mark_val);
                }
            }
        }

        if block_unmarked {
            sc.unmarked_blocks.push(b);
        }
        if block_overflow {
            sc.overflow_blocks.push(b);
        }
    }

    // Fast exit: every instruction and block param is already live, and no
    // overflow flag could be dead.
    let all_params_live = sc.param_blocks.iter().all(|&b| {
        f.blocks[b.index()].params.iter().all(|p| has_bit(&sc.live_val, p.index()))
    });
    if live_inst_count == num_insts && sc.overflow_blocks.is_empty() && all_params_live {
        return false;
    }

    // Seed residual worklist from live non-entry block params (catches backedges
    // and out-of-order predecessors into `b`).
    if !sc.param_blocks.is_empty() && !sc.arg_heads.is_empty() {
        for pi in 0..sc.param_blocks.len() {
            let b = sc.param_blocks[pi];
            let head = sc.arg_heads[b.index()];
            if head == 0 {
                continue;
            }
            for (idx, &p) in f.blocks[b.index()].params.iter().enumerate() {
                if has_bit(&sc.live_val, p.index()) {
                    let mut cursor = head;
                    while cursor != 0 {
                        let (args, next) = sc.arg_lists[cursor - 1];
                        if let Some(&a) = f.list(args).get(idx) {
                            mark_work!(a);
                        }
                        cursor = next;
                    }
                }
            }
        }
    }

    // Revive any unmarked instruction whose result became live from an earlier
    // block in `f.layout` (out-of-order dominator) or from the param seed above.
    if !sc.unmarked_blocks.is_empty() {
        for ui in 0..sc.unmarked_blocks.len() {
            let b = sc.unmarked_blocks[ui];
            let insts = &f.blocks[b.index()].insts;
            for &i in insts.iter().rev() {
                if has_bit(&sc.live_inst, i.index()) {
                    continue;
                }
                let res = f.results[i.index()];
                let res_live = if res.len == 1 {
                    has_bit(&sc.live_val, res.first as usize)
                } else if res.len == 0 {
                    false
                } else {
                    (res.first..res.first + res.len as u32).any(|v| has_bit(&sc.live_val, v as usize))
                };
                if res_live {
                    set_bit(&mut sc.live_inst, i.index());
                    live_inst_count += 1;
                    mark_inst_args_with!(i, mark_work);
                }
            }
        }
    }

    // Drain residual worklist (only values newly marked after Pass 1).
    while let Some(v) = sc.work.pop() {
        match f.values[v.index()].def {
            ValueDef::Result(i, _) => {
                if insert_bit(&mut sc.live_inst, i.index()) {
                    live_inst_count += 1;
                    mark_inst_args_with!(i, mark_work);
                }
            }
            ValueDef::Param(b, idx) => {
                if b != entry {
                    let mut cursor = sc.arg_heads.get(b.index()).copied().unwrap_or(0);
                    while cursor != 0 {
                        let (args, next) = sc.arg_lists[cursor - 1];
                        if let Some(&a) = f.list(args).get(idx as usize) {
                            mark_work!(a);
                        }
                        cursor = next;
                    }
                }
            }
            ValueDef::Alias(t) => mark_work!(t),
        }
    }

    let remove_insts = live_inst_count != num_insts;
    let has_dead_params = sc.param_blocks.iter().any(|&b| {
        f.blocks[b.index()].params.iter().any(|p| !has_bit(&sc.live_val, p.index()))
    });
    if !remove_insts && sc.overflow_blocks.is_empty() && !has_dead_params {
        return false;
    }

    let mut changed = false;
    if remove_insts {
        for &b in &sc.unmarked_blocks {
            let insts = &mut f.blocks[b.index()].insts;
            let n = insts.len();
            insts.retain(|i| has_bit(&sc.live_inst, i.index()));
            changed |= insts.len() != n;
        }
    }
    let mut replaced = false;
    if !sc.overflow_blocks.is_empty() {
        for &b in &sc.overflow_blocks {
            for k in 0..f.blocks[b.index()].insts.len() {
                let i = f.blocks[b.index()].insts[k];
                if let InstData::Overflow { op, args } = *f.inst(i)
                    && !has_bit(&sc.live_val, f.result(i, 1).index())
                {
                    let bop = match op {
                        OverflowOp::Uadd | OverflowOp::Sadd => BinaryOp::Iadd,
                        OverflowOp::Usub | OverflowOp::Ssub => BinaryOp::Isub,
                        OverflowOp::Umul | OverflowOp::Smul => BinaryOp::Imul,
                    };
                    let r0 = f.result(i, 0);
                    let (ni, nv) = make_single_result_inst(f, InstData::Binary { op: bop, args }, f.value_type(r0));
                    f.replace_uses(r0, nv);
                    f.blocks[b.index()].insts[k] = ni;
                    replaced = true;
                }
            }
        }
    }
    if has_dead_params {
        let mut incoming = None;
        for &b in &sc.param_blocks {
            let params = &f.blocks[b.index()].params;
            if params.iter().any(|p| !has_bit(&sc.live_val, p.index())) {
                let keep: SmallVec<[bool; 8]> = params.iter().map(|p| has_bit(&sc.live_val, p.index())).collect();
                let edges = incoming.get_or_insert_with(|| incoming_edges(f));
                remove_block_params(f, b, &keep, &edges[b.index()]);
                changed = true;
            }
        }
    }
    if replaced {
        resolve_aliases(f);
    }
    changed | replaced
}
