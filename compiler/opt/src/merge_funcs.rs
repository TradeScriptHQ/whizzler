//! Merge equivalent local monomorphizations after the per-function pipeline,
//! on compact, numbered SSA. Direct-only duplicates can share an entry point.
//! A body specialized on one callee can also be shared through wrappers that
//! bind that callee to an extra pointer argument. Bodies that differ in a few
//! constants or symbol addresses share one that takes them as arguments
//! (`WHIZZLER_NO_PARAM_MERGE=1` turns this off).
use std::hash::{Hash, Hasher};
use std::sync::{OnceLock, atomic::{AtomicUsize, Ordering}};

use whizzler_ir::*;
use rustc_hash::{FxHashMap, FxHasher};
use smallvec::SmallVec;

/// Deduplicate identical local anonymous read-only data allocations
/// (`__whizzler_alloc.*`) across crates in a whole-program module before
/// `cold_outline`, `merge_funcs`, and `cold_args` run. Two crates that
/// instantiate the same panic message, `Location`, or constant table get
/// distinct `DataId`s during merging; unifying them here lets all late
/// outlining and function-merging passes recognize identical operands.
pub(crate) fn dedup_anon_data(m: &mut Module) {
    let nd = m.decls.datas.len();
    if nd < 2 {
        return;
    }
    let is_anon = |d: &DataDecl| {
        d.linkage == Linkage::Local
            && d.kind == DataKind::ReadOnly
            && !d.bytes.is_empty()
            && d.name.starts_with("__whizzler_alloc.")
    };
    let mut canon: Vec<u32> = (0..nd as u32).collect();
    let mut any = false;
    // Iterate to a fixed point (usually 2 rounds: leaf strings, then Location/slices referencing them).
    for _ in 0..4 {
        let mut seen: FxHashMap<(&[u8], u32, SmallVec<[(u32, Symbol, i64); 4]>), u32> =
            FxHashMap::with_capacity_and_hasher(nd, Default::default());
        let mut round_changed = false;
        for i in 0..nd {
            if canon[i] as usize != i {
                continue;
            }
            let d = &m.decls.datas[i];
            if !is_anon(d) {
                continue;
            }
            let relocs: SmallVec<[(u32, Symbol, i64); 4]> = d
                .relocs
                .iter()
                .map(|r| {
                    let sym = match r.target {
                        Symbol::Data(t) => Symbol::Data(DataId::new(canon[t.index()] as usize)),
                        other => other,
                    };
                    (r.offset, sym, r.addend)
                })
                .collect();
            match seen.entry((&d.bytes[..], d.align, relocs)) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    canon[i] = *e.get();
                    round_changed = true;
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(i as u32);
                }
            }
        }
        if !round_changed {
            break;
        }
        any = true;
        for i in 0..nd {
            canon[i] = canon[canon[i] as usize];
        }
    }
    if !any {
        return;
    }
    for d in &mut m.decls.datas {
        for r in &mut d.relocs {
            if let Symbol::Data(t) = &mut r.target {
                *t = DataId::new(canon[t.index()] as usize);
            }
        }
    }
    for f in m.bodies.iter_mut().flatten() {
        for inst in &mut f.insts {
            if let InstData::SymbolAddr { sym: Symbol::Data(t), .. } = inst {
                *t = DataId::new(canon[t.index()] as usize);
            }
        }
    }
}

// Keep floating-point operands in their original order because swapping
// them can change the NaN payload the backend propagates.
fn canonical_inst(mut d: InstData) -> InstData {
    match &mut d {
        InstData::Binary { op, args } if op.is_commutative() && !op.is_float() && args[1] < args[0] => {
            args.swap(0, 1);
        }
        InstData::Icmp { cc, args } if args[1] < args[0] => {
            *cc = cc.swap();
            args.swap(0, 1);
        }
        _ => {}
    }
    d
}

fn same_tables(f: &Function, g: &Function) -> bool {
    f.sig == g.sig
        && f.aarch64_fp16 == g.aarch64_fp16
        && f.stack_protector == g.stack_protector
        && f.insts.len() == g.insts.len()
        && f.values == g.values
        && f.results == g.results
        && f.pool == g.pool
        && f.layout == g.layout
        && f.blocks == g.blocks
        && f.sigs == g.sigs
        && f.slots == g.slots
        && f.switches == g.switches
}

fn exact_fingerprint(f: &Function, decl: &FuncDecl) -> u64 {
    let mut h = FxHasher::default();
    f.sig.hash(&mut h);
    f.aarch64_fp16.hash(&mut h);
    f.stack_protector.hash(&mut h);
    (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue).hash(&mut h);
    f.pool.hash(&mut h);
    for &d in &f.insts {
        canonical_inst(d).hash(&mut h);
    }
    h.finish()
}

/// An unused trailing ABI argument can keep two monomorphizations from
/// sharing a body. Removing it also saves setup at every direct call.
fn trim_unused_trailing_params(m: &mut Module, candidates: &[FuncId]) {
    let mut retained = FxHashMap::default();
    for &id in candidates {
        let f = m.bodies[id.index()].as_mut().unwrap();
        if f.sig.variadic_from.is_some() || f.sig.params.is_empty() || f.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal) {
            continue;
        }
        let Some(entry) = f.entry_block() else { continue };
        let mut keep = 0;
        for (_, i) in f.layout_insts() {
            f.for_each_arg(i, |v| {
                if let ValueDef::Param(b, k) = f.value_def(f.resolve(v))
                    && b == entry
                {
                    keep = keep.max(usize::from(k) + 1);
                }
            });
            if keep == f.sig.params.len() {
                break;
            }
        }
        if keep == f.sig.params.len() {
            continue;
        }
        f.sig.params.truncate(keep);
        f.blocks[entry.index()].params.truncate(keep);
        f.ro_args.retain(|&(k, _)| (k as usize) < keep);
        f.noalias_args.retain(|&k| (k as usize) < keep);
        f.deref_args.retain(|&(k, _)| (k as usize) < keep);
        m.decls.funcs[id.index()].sig.params.truncate(keep);
        retained.insert(id, keep as u32);
    }
    if retained.is_empty() {
        return;
    }
    for (k, body) in m.bodies.iter_mut().enumerate() {
        let Some(f) = body else { continue };
        let mut changed = retained.contains_key(&FuncId::new(k));
        for d in &mut f.insts {
            if let InstData::Call { callee, args } = d
                && let Some(&len) = retained.get(callee)
            {
                *args = ValueList { len, ..*args };
                changed = true;
            }
        }
        if changed {
            crate::dce::dce(f);
            crate::compact::compact(f);
        }
    }
}

fn merge_direct_duplicates(m: &mut Module) {
    // These entry points may be named by something other than a direct
    // call, even when they have local linkage.
    let mut address_taken = BitSet::new(m.decls.funcs.len());
    if let Some(id) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        address_taken.insert(id.index());
    }
    for data in &m.decls.datas {
        for reloc in &data.relocs {
            if let Symbol::Func(id) = reloc.target {
                address_taken.insert(id.index());
            }
        }
    }
    let live_funcs: Vec<&Function> = m.defined_funcs().map(|(_, f)| f).collect();
    let addr_threads = whizzler_ir::threads::limit().min(live_funcs.len() / 64 + 1);
    if addr_threads <= 1 {
        for f in &live_funcs {
            for (_, i) in f.layout_insts() {
                if let InstData::SymbolAddr { sym: Symbol::Func(id), .. } = *f.inst(i) {
                    address_taken.insert(id.index());
                }
            }
        }
    } else {
        let chunk = live_funcs.len().div_ceil(addr_threads);
        let partials: Vec<std::sync::Mutex<Vec<usize>>> = (0..addr_threads).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next_chunk = AtomicUsize::new(0);
        let funcs_ref = &live_funcs;
        whizzler_ir::threads::run(addr_threads, || {
            loop {
                let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                if cid >= addr_threads {
                    break;
                }
                let start = (cid * chunk).min(funcs_ref.len());
                let end = (start + chunk).min(funcs_ref.len());
                let mut hit = Vec::new();
                for &f in &funcs_ref[start..end] {
                    for &b in &f.layout {
                        for &i in &f.blocks[b.index()].insts {
                            if let InstData::SymbolAddr { sym: Symbol::Func(id), .. } = f.insts[i.index()] {
                                hit.push(id.index());
                            }
                        }
                    }
                }
                *partials[cid].lock().unwrap() = hit;
            }
        });
        for p in partials {
            for x in p.into_inner().unwrap() {
                address_taken.insert(x);
            }
        }
    }
    let whole = m.decls.whole_program;
    let candidates: Vec<_> = m.defined_funcs().filter_map(|(id, f)| {
        let decl = m.decls.func(id);
        (decl.linkage == Linkage::Local
            && !address_taken.contains(id.index())
            // Outside whole-program mode, keep individually named no-inline
            // entries. In whole-program mode, identical `#[inline(never)]`
            // bodies from separate crates (e.g. `RawVec::finish_grow`) can
            // safely share one entry point.
            && (whole || decl.inline != InlineHint::Never)
            && !decl.name.starts_with("__whizzler_")
            && f.locs.is_empty()
            && decl.sig == f.sig).then_some(id)
    }).collect();
    trim_unused_trailing_params(m, &candidates);
    let mut buckets = FxHashMap::<u64, SmallVec<[FuncId; 1]>>::default();
    let mut canonical: Vec<_> = (0..m.decls.funcs.len()).map(FuncId::new).collect();
    // Redirecting calls can expose another layer of equal wrappers.
    for _ in 0..3 {
        buckets.clear();
        let live_cands: Vec<FuncId> = candidates.iter().copied().filter(|&id| m.body(id).is_some()).collect();
        let nc = live_cands.len();
        let threads = whizzler_ir::threads::limit().min(nc / 64 + 1);
        let hashes: Vec<u64> = if threads <= 1 {
            live_cands.iter().map(|&id| exact_fingerprint(m.body(id).unwrap(), m.decls.func(id))).collect()
        } else {
            let out: Vec<std::sync::atomic::AtomicU64> = (0..nc).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let m_ref = &*m;
            whizzler_ir::threads::run(threads, || {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= nc {
                        break;
                    }
                    let id = live_cands[k];
                    let h = exact_fingerprint(m_ref.body(id).unwrap(), m_ref.decls.func(id));
                    out[k].store(h, std::sync::atomic::Ordering::Relaxed);
                }
            });
            out.into_iter().map(|a| a.into_inner()).collect()
        };
        let mut changed = false;
        for (&id, h) in live_cands.iter().zip(hashes) {
            let f = m.body(id).unwrap();
            let decl = m.decls.func(id);
            let bucket = buckets.entry(h).or_default();
            if let Some(&rep) = bucket.iter().find(|&&rep| {
                let d = m.decls.func(rep);
                let g = m.body(rep).unwrap();
                (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue) == (d.nounwind, d.noreturn, d.cold, d.drop_glue)
                    && same_tables(f, g)
                    && (whole || f.emit_order == g.emit_order)
                    && f.insts.iter().map(|&d| canonical_inst(d)).eq(g.insts.iter().map(|&d| canonical_inst(d)))
            }) {
                canonical[id.index()] = rep;
                m.bodies[id.index()] = None;
                changed = true;
            } else {
                bucket.push(id);
            }
        }
        if !changed {
            break;
        }
        for f in m.bodies.iter_mut().flatten() {
            for d in &mut f.insts {
                if let InstData::Call { callee, .. } = d {
                    // Every remaining reference named a live body before
                    // this round. Representatives are chosen in ID order.
                    *callee = canonical[callee.index()];
                }
            }
        }
    }
}


/// Like [`run`], also allowing parameterized and shared-callee merging on
/// warm local functions (and in single-crate builds) under `-Os`/`-Oz`
/// (`size_level > 0`).
pub fn run_sized(m: &mut Module, size_level: u8) {
    if m.decls.debug.is_some() {
        return;
    }
    if std::env::var_os("WHIZZLER_NO_ICF").is_none() {
        merge_direct_duplicates(m);
    }
    if !m.decls.whole_program && size_level == 0 {
        return;
    }
    let allow_warm_param = size_level >= 1;
    let allow_warm_shared = size_level >= 2;
    let mut cached_uses = None;
    if std::env::var_os("WHIZZLER_NO_PARAM_MERGE").is_none() {
        // Run constant-parameterized merging first so callers of a merged
        // group stay direct calls rather than becoming indirect through a
        // callee-parameterized helper.
        for _ in 0..3 {
            let (changed, uses) = merge_parameterized_with_uses(m, allow_warm_param);
            if !changed {
                cached_uses = Some(uses);
                break;
            }
        }
    }
    merge_shared_callees_with_uses(m, cached_uses, allow_warm_shared);
}



/// Share cold / drop-glue / non-warm local bodies that have the same
/// non-constant skeleton and differ in up to two direct callees (and
/// optionally a few integer constants or symbol addresses). Each member
/// becomes a small tail-call thunk binding its callees and constants into
/// trailing arguments of one `whizzler.shared.*` helper.
fn merge_shared_callees_with_uses(m: &mut Module, cached_uses: Option<Uses>, allow_warm: bool) {
    let uses = cached_uses.unwrap_or_else(|| Uses::new(m));
    let candidates: Vec<(FuncId, &Function, &FuncDecl)> = m
        .defined_funcs()
        .filter_map(|(id, f)| {
            let decl = m.decls.func(id);
            let warm_ok = allow_warm && f.insts.len() >= 40;
            if !(decl.drop_glue || decl.cold || uses.warm[id.index()] == 0 || warm_ok)
                || Some(id) == m.decls.personality
                || decl.name == "rust_eh_personality"
                || (decl.name.starts_with("__whizzler_") && !decl.name.starts_with("__whizzler_cold_"))
                || decl.name.starts_with("whizzler.")
                || uses.calls_self.contains(id.index())
                || f.insts.len() < 16
                || !f.locs.is_empty()
                || decl.sig != f.sig
                || f.sig.variadic_from.is_some()
                || f.sig.call_conv != CallConv::default()
                || f.sig.params.len() >= 7
                || f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }))
                || decl.linkage != Linkage::Local
            {
                return None;
            }
            let entry = f.entry_block()?;
            if f.layout.iter().any(|&b| f.successors(b).contains(&entry)) {
                return None;
            }
            Some((id, f, decl))
        })
        .collect();
    if candidates.len() < 2 {
        return;
    }
    let decls = &m.decls;
    let build = |&(id, f, decl): &(FuncId, &Function, &FuncDecl)| (id, Skeleton::build(f, decl, decls, true));
    let threads = whizzler_ir::threads::limit().min(candidates.len() / 32).max(1);
    let skels: Vec<(FuncId, Skeleton)> = if threads > 1 {
        let slots: Vec<_> = (0..candidates.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        whizzler_ir::threads::run(threads, || {
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(candidate) = candidates.get(index) else { break };
                slots[index].get_or_init(|| build(candidate));
            }
        });
        slots.into_iter().map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        candidates.iter().map(build).collect()
    };
    let mut buckets = Vec::<Vec<usize>>::new();
    let mut keys = FxHashMap::<u64, usize>::default();
    for (si, (_, sk)) in skels.iter().enumerate() {
        if sk.calls.is_empty() {
            continue;
        }
        let h = sk.hash;
        let k = *keys.entry(h).or_insert_with(|| {
            buckets.push(Vec::new());
            buckets.len() - 1
        });
        buckets[k].push(si);
    }
    const MAX_SHARED_CALLEES: usize = 2;
    type SharedPlan = (Vec<usize>, Vec<SmallVec<[usize; 2]>>, Vec<SmallVec<[usize; 2]>>);
    let match_bucket = |bucket: &[usize], m: &Module| -> Vec<SharedPlan> {
        let mut out = Vec::new();
        let mut done = vec![false; bucket.len()];
        for (k, &rep_si) in bucket.iter().enumerate() {
            if done[k] {
                continue;
            }
            let (rep, ref rep_sk) = skels[rep_si];
            let f = m.body(rep).unwrap();
            let r = m.decls.func(rep);
            let size = f.num_live_insts() as isize;
            let ncalls = rep_sk.calls.len();
            let nconsts = rep_sk.consts.len();
            let mut group_si = vec![rep_si];
            let mut best: (isize, usize, Vec<SmallVec<[usize; 2]>>, Vec<SmallVec<[usize; 2]>>) = (0, 0, Vec::new(), Vec::new());
            for j in k + 1..bucket.len() {
                if done[j] {
                    continue;
                }
                let cand_si = bucket[j];
                let (cid, ref cand_sk) = skels[cand_si];
                let (g, d) = (m.body(cid).unwrap(), m.decls.func(cid));
                if (d.nounwind, d.noreturn, d.cold, d.drop_glue) != (r.nounwind, r.noreturn, r.cold, r.drop_glue)
                    || !rep_sk.same_structure(cand_sk, f, g)
                {
                    continue;
                }
                let mut call_tuples: Vec<SmallVec<[FuncId; 8]>> = Vec::new();
                let mut call_slots: Vec<SmallVec<[usize; 2]>> = Vec::new();
                let mut too_many = false;
                for ci in 0..ncalls {
                    let c0 = rep_sk.calls[ci].1;
                    let mut differs = cand_sk.calls[ci].1 != c0;
                    if !differs {
                        for &msi in &group_si[1..] {
                            if skels[msi].1.calls[ci].1 != c0 {
                                differs = true;
                                break;
                            }
                        }
                    }
                    if !differs {
                        continue;
                    }
                    let mut tup: SmallVec<[FuncId; 8]> = SmallVec::with_capacity(group_si.len() + 1);
                    for &msi in &group_si {
                        tup.push(skels[msi].1.calls[ci].1);
                    }
                    tup.push(cand_sk.calls[ci].1);
                    if let Some(pidx) = call_tuples.iter().position(|t| *t == tup) {
                        call_slots[pidx].push(ci);
                    } else {
                        if call_tuples.len() == MAX_SHARED_CALLEES || f.sig.params.len() + call_tuples.len() + 1 > MAX_REG_ARGS {
                            too_many = true;
                            break;
                        }
                        call_tuples.push(tup);
                        call_slots.push(smallvec::smallvec![ci]);
                    }
                }
                if too_many || call_slots.is_empty() {
                    continue;
                }
                let mut const_tuples: Vec<SmallVec<[(InstData, Type); 8]>> = Vec::new();
                let mut const_slots: Vec<SmallVec<[usize; 2]>> = Vec::new();
                for ci in 0..nconsts {
                    let c0 = (rep_sk.consts[ci].2, rep_sk.consts[ci].3);
                    let mut differs = (cand_sk.consts[ci].2, cand_sk.consts[ci].3) != c0;
                    if !differs {
                        for &msi in &group_si[1..] {
                            let cm = &skels[msi].1.consts[ci];
                            if (cm.2, cm.3) != c0 {
                                differs = true;
                                break;
                            }
                        }
                    }
                    if !differs {
                        continue;
                    }
                    let mut tup: SmallVec<[(InstData, Type); 8]> = SmallVec::with_capacity(group_si.len() + 1);
                    for &msi in &group_si {
                        let cm = &skels[msi].1.consts[ci];
                        tup.push((cm.2, cm.3));
                    }
                    tup.push((cand_sk.consts[ci].2, cand_sk.consts[ci].3));
                    if let Some(pidx) = const_tuples.iter().position(|t| *t == tup) {
                        const_slots[pidx].push(ci);
                    } else {
                        let extra = call_slots.len() + const_tuples.len() + 1;
                        if extra > MAX_EXTRA || f.sig.params.len() + extra > MAX_REG_ARGS {
                            too_many = true;
                            break;
                        }
                        const_tuples.push(tup);
                        const_slots.push(smallvec::smallvec![ci]);
                    }
                }
                if too_many {
                    continue;
                }
                group_si.push(cand_si);
                let thunk_cost = (2 * call_slots.len() + const_slots.len() + 2) as isize;
                let saved = (group_si.len() as isize - 1) * size - group_si.len() as isize * thunk_cost - 2;
                if saved > best.0 {
                    best = (saved, group_si.len(), call_slots, const_slots);
                }
            }
            let (saved, len, call_slots, const_slots) = best;
            if saved < MIN_PARAM_SAVED || call_slots.is_empty() {
                continue;
            }
            group_si.truncate(len);
            for &si in &group_si[1..] {
                done[bucket.iter().position(|&x| x == si).unwrap()] = true;
            }
            out.push((group_si, call_slots, const_slots));
        }
        out
    };
    let multi: Vec<_> = buckets.iter().filter(|b| b.len() > 1).collect();
    let b_threads = whizzler_ir::threads::limit().min(multi.len()).max(1);
    let plans: Vec<SharedPlan> = if b_threads > 1 {
        let mut order: Vec<usize> = (0..multi.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(multi[i].len()));
        let slots: Vec<_> = (0..multi.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let module: &Module = m;
        let order_ref = &order;
        whizzler_ir::threads::run(b_threads, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&index) = order_ref.get(k) else { break };
                slots[index].get_or_init(|| match_bucket(multi[index], module));
            }
        });
        slots.into_iter().flat_map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        multi.into_iter().flat_map(|bucket| match_bucket(bucket, m)).collect()
    };
    for (group_si, call_slots, const_slots) in plans {
        let rep = skels[group_si[0]].0;
        let rep_sk = &skels[group_si[0]].1;
        let mut body = m.body(rep).unwrap().clone();
        body.ro_args.clear();
        body.noalias_args.clear();
        body.deref_args.clear();
        body.name = format!("whizzler.shared.{}", rep.0);
        while m.decls.func_by_name(&body.name).is_some() || m.decls.data_by_name(&body.name).is_some() {
            body.name.push('_');
        }
        let entry = body.entry_block().unwrap();
        // Reserve callee parameters first to match the thunk argument order.
        let mut indirect = Vec::new();
        for slots in &call_slots {
            let ptr_ty = body.pointer_type();
            let p = body.append_block_param(entry, ptr_ty);
            body.sig.params.push(AbiParam::new(ptr_ty));
            let target_sig = m.decls.func(rep_sk.calls[slots[0]].1).sig.clone();
            let sig = SigRef::new(body.sigs.len());
            body.sigs.push(target_sig);
            for &ci in slots {
                let inst = rep_sk.insts[rep_sk.calls[ci].0 as usize];
                indirect.push((inst, p, sig));
            }
        }
        // Rewrite differing constant operands via trailing typed params.
        if !const_slots.is_empty() {
            let mut rewrites: FxHashMap<(Inst, u32), Value> = FxHashMap::default();
            for slots in &const_slots {
                let ty = rep_sk.consts[slots[0]].3;
                let p = body.append_block_param(entry, ty);
                body.sig.params.push(AbiParam::new(ty));
                for &ci in slots {
                    let (skel_op_idx, arg_k, _, _) = rep_sk.consts[ci];
                    let inst = rep_sk.insts[skel_op_idx as usize];
                    rewrites.insert((inst, arg_k), p);
                }
            }
            for &inst in &rep_sk.insts {
                let mut arg_k = 0u32;
                body.map_args(inst, |v| {
                    let k = arg_k;
                    arg_k += 1;
                    rewrites.get(&(inst, k)).copied().unwrap_or(v)
                });
            }
        }
        // Constant positions were recorded on direct calls. Indirect calls
        // visit the callee pointer before their argument list.
        for (inst, callee, sig) in indirect {
            let InstData::Call { args, .. } = *body.inst(inst) else { unreachable!() };
            *body.inst_mut(inst) = InstData::CallIndirect { callee, sig, args };
        }
        if !const_slots.is_empty() {
            crate::dce::dce(&mut body);
            crate::compact::compact(&mut body);
        }
        let helper = m.declare_func(&body.name, body.sig.clone(), Linkage::Local);
        let r = m.decls.func(rep).clone();
        let all_cold = group_si.iter().all(|&si| m.decls.func(skels[si].0).cold);
        let hd = &mut m.decls.funcs[helper.index()];
        hd.cold = all_cold;
        hd.nounwind = r.nounwind;
        hd.noreturn = r.noreturn;
        hd.drop_glue = r.drop_glue;
        let fp16 = (body.aarch64_fp16, body.stack_protector);
        let returns: Vec<_> = body.sig.returns.iter().map(|p| p.ty).collect();
        m.define_func(helper, body);
        for &si in &group_si {
            let (id, ref sk) = skels[si];
            let d = m.decls.func(id);
            let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
            (thunk.aarch64_fp16, thunk.stack_protector) = fp16;
            let b = thunk.append_block();
            let mut vals: Vec<_> = d.sig.params.iter().map(|p| thunk.append_block_param(b, p.ty)).collect();
            let ptr_ty = thunk.pointer_type();
            for slots in &call_slots {
                let target = sk.calls[slots[0]].1;
                let p = thunk.make_inst(InstData::SymbolAddr { sym: Symbol::Func(target), offset: 0 }, &[ptr_ty]);
                thunk.append_inst(b, p);
                vals.push(thunk.first_result(p));
            }
            for slots in &const_slots {
                let (_, _, data, ty) = sk.consts[slots[0]];
                let c = thunk.make_inst(data, &[ty]);
                thunk.append_inst(b, c);
                vals.push(thunk.first_result(c));
            }
            let list = thunk.make_list(&vals);
            let call = thunk.make_inst(InstData::Call { callee: helper, args: list }, &returns);
            thunk.append_inst(b, call);
            let res: Vec<_> = thunk.inst_results(call).collect();
            let list = thunk.make_list(&res);
            let ret = thunk.make_inst(InstData::Return { args: list }, &[]);
            thunk.append_inst(b, ret);
            m.define_func(id, thunk);
        }
    }
}

/// Operands a parameterized body may take from its callers, at most.
const MAX_EXTRA: usize = 6;
/// Smallest body worth sharing (instructions, dead ones included).
const MIN_PARAM_INSTS: usize = 8;
/// Live instructions a merge must save, net of argument setup and thunks.
const MIN_PARAM_SAVED: isize = 6;
/// Arguments AArch64 and x86-64 pass in registers, about.
const MAX_REG_ARGS: usize = 8;

/// A position where members of a group may differ: an integer constant or
/// a symbol address. (Differing callees would become indirect calls, which
/// cost too much even in `#[cold]` functions such as `reserve`'s.)
fn variant_slot(d: InstData) -> bool {
    match d {
        InstData::Iconst { ty, .. } => ty.is_int() && ty.bits() <= 64,
        InstData::SymbolAddr { .. } => true,
        _ => false,
    }
}

/// Blank `d`'s value operands and remap block targets to layout indices so
/// two functions with identical non-constant skeletons compare equal even when
/// CSE merged equal constants in one of them.
fn canonicalize_skeleton_inst(f: &Function, i: Inst, block_idx: &[u32], blank_calls: Option<&ModuleDecls>) -> InstData {
    let mut d = *f.inst(i);
    let z = Value::new(0);
    let blank_list = |l: ValueList| ValueList { start: 0, len: l.len };
    let map_bc = |bc: &mut BlockCall| {
        bc.block = Block::new(block_idx[bc.block.index()] as usize);
        bc.args = blank_list(bc.args);
    };
    match &mut d {
        InstData::Call { callee, args } => {
            if let Some(decls) = blank_calls {
                let cd = decls.func(*callee);
                if cd.sig.variadic_from.is_none() && !cd.name.starts_with("__whizzler_") {
                    *callee = FuncId::INVALID;
                }
            }
            *args = blank_list(*args);
        }
        InstData::CallIndirect { callee, sig, args } => {
            *callee = z;
            *sig = SigRef::new(0);
            *args = blank_list(*args);
        }
        InstData::Jump { dest } => map_bc(dest),
        InstData::Brif { cond, then_dest, else_dest } => {
            *cond = z;
            map_bc(then_dest);
            map_bc(else_dest);
        }
        InstData::Invoke { normal, unwind, .. } => {
            map_bc(normal);
            map_bc(unwind);
        }
        InstData::Return { args } => *args = blank_list(*args),
        InstData::Switch { arg, table } => {
            *arg = z;
            *table = SwitchRef::new(0);
        }
        InstData::Trap { .. } | InstData::LandingPad | InstData::VariadicStart | InstData::Fence { .. } => {}
        _ => crate::inline::remap_fixed(&mut d, |_| z),
    }
    d
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum SkelArg {
    Val(u32),
    Const(Type),
}

struct Skeleton {
    hash: u64,
    block_shapes: Vec<(SmallVec<[Type; 4]>, u32)>,
    ops: Vec<(InstData, SmallVec<[Type; 2]>, u32)>,
    args: Vec<SkelArg>,
    /// Extra structural data for `CallIndirect` sigs, blanked `Call` sigs, and `Switch` tables.
    sigs: Vec<Signature>,
    call_meta: Vec<(Signature, bool, bool)>,
    switches: Vec<((u32, u32), Vec<(u64, u32, u32)>)>,
    /// Original instruction for each skeleton op.
    insts: Vec<Inst>,
    /// Per `SkelArg::Const` in order: `(skel_op_idx, arg_idx_within_op, data, ty)`.
    consts: Vec<(u32, u32, InstData, Type)>,
    /// Per blanked `Call` in order: `(skel_op_idx, callee)`.
    calls: Vec<(u32, FuncId)>,
}

impl Skeleton {
    fn build(f: &Function, decl: &FuncDecl, decls: &ModuleDecls, blank_calls: bool) -> Self {
        let nb = f.blocks.len();
        let mut block_idx = vec![u32::MAX; nb];
        for (idx, &b) in f.layout.iter().enumerate() {
            block_idx[b.index()] = idx as u32;
        }
        // Lowering uses a literal length to expand small memory operations inline,
        // and x86-64 inline `asm!` `sym` operands require literal `symbol_addr`s.
        let mut fixed = BitSet::new(f.insts.len());
        for (_, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::MemOp { args: [_, _, len], .. } => {
                    if let ValueDef::Result(def, _) = f.value_def(f.resolve(len))
                        && matches!(f.inst(def), InstData::Iconst { .. })
                    {
                        fixed.insert(def.index());
                    }
                }
                InstData::Call { callee, args } if crate::util::is_inline_asm_call(decls, callee) => {
                    for &a in f.list(args) {
                        if let ValueDef::Result(def, _) = f.value_def(f.resolve(a))
                            && matches!(f.inst(def), InstData::SymbolAddr { .. })
                        {
                            fixed.insert(def.index());
                        }
                    }
                }
                _ => {}
            }
        }
        let blank_calls = blank_calls.then_some(decls);
        let is_const_inst = |i: Inst| !fixed.contains(i.index()) && variant_slot(*f.inst(i));
        let mut val_id = vec![u32::MAX; f.values.len()];
        let mut next_id = 0u32;
        let mut block_shapes = Vec::with_capacity(f.layout.len());
        let mut insts = Vec::with_capacity(f.insts.len());
        for &b in &f.layout {
            let p_tys: SmallVec<[Type; 4]> = f.block_params(b).iter().map(|&p| {
                val_id[p.index()] = next_id;
                next_id += 1;
                f.value_type(p)
            }).collect();
            let mut count = 0u32;
            for &i in f.block_insts(b) {
                if is_const_inst(i) {
                    continue;
                }
                insts.push(i);
                count += 1;
                for r in f.inst_results(i) {
                    val_id[r.index()] = next_id;
                    next_id += 1;
                }
            }
            block_shapes.push((p_tys, count));
        }
        let mut ops = Vec::with_capacity(insts.len());
        let mut args = Vec::with_capacity(insts.len() * 2);
        let mut sigs = Vec::new();
        let mut call_meta = Vec::new();
        let mut switches = Vec::new();
        let mut consts = Vec::new();
        let mut calls = Vec::new();
        for (si, &i) in insts.iter().enumerate() {
            let op = canonicalize_skeleton_inst(f, i, &block_idx, blank_calls);
            let rtys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
            match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    if let Some(decls) = blank_calls {
                        let cd = decls.func(callee);
                        if cd.sig.variadic_from.is_none() && !cd.name.starts_with("__whizzler_") {
                            call_meta.push((cd.sig.clone(), cd.nounwind, cd.noreturn));
                            calls.push((si as u32, callee));
                        }
                    }
                }
                InstData::CallIndirect { sig, .. } => sigs.push(f.sigs[sig.index()].clone()),
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    let def = (block_idx[sw.default.block.index()], sw.default.args.len);
                    let cases = sw.cases.iter().map(|&(lbl, bc)| (lbl, block_idx[bc.block.index()], bc.args.len)).collect();
                    switches.push((def, cases));
                }
                _ => {}
            }
            let start = args.len();
            let mut arg_k = 0u32;
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if let ValueDef::Result(def, 0) = f.value_def(v)
                    && is_const_inst(def)
                {
                    let ty = f.value_type(v);
                    args.push(SkelArg::Const(ty));
                    consts.push((si as u32, arg_k, *f.inst(def), ty));
                } else {
                    args.push(SkelArg::Val(val_id[v.index()]));
                }
                arg_k += 1;
            });
            ops.push((op, rtys, (args.len() - start) as u32));
        }
        let mut h = FxHasher::default();
        f.sig.hash(&mut h);
        f.aarch64_fp16.hash(&mut h);
        f.stack_protector.hash(&mut h);
        (decl.nounwind, decl.noreturn, decl.cold, decl.drop_glue).hash(&mut h);
        f.slots.hash(&mut h);
        block_shapes.hash(&mut h);
        ops.hash(&mut h);
        args.hash(&mut h);
        sigs.hash(&mut h);
        call_meta.hash(&mut h);
        switches.hash(&mut h);
        Self { hash: h.finish(), block_shapes, ops, args, sigs, call_meta, switches, insts, consts, calls }
    }

    fn same_structure(&self, other: &Self, f: &Function, g: &Function) -> bool {
        f.sig == g.sig
            && f.aarch64_fp16 == g.aarch64_fp16
            && f.stack_protector == g.stack_protector
            && f.slots == g.slots
            && self.block_shapes == other.block_shapes
            && self.ops == other.ops
            && self.args == other.args
            && self.sigs == other.sigs
            && self.call_meta == other.call_meta
            && self.switches == other.switches
    }
}

struct Uses {
    /// Named by a data relocation, the personality, or a `symbol_addr`.
    referenced: BitSet,
    /// Direct calls in the layout.
    sites: Vec<u32>,
    /// Direct calls and `symbol_addr`s in blocks that are not cold, of
    /// functions that are not cold.
    warm: Vec<u32>,
    calls_self: BitSet,
    tail_targets: BitSet,
}

impl Uses {
    fn new(m: &Module) -> Self {
        let n = m.decls.funcs.len();
        let mut u = Uses { referenced: BitSet::new(n), sites: vec![0; n], warm: vec![0; n], calls_self: BitSet::new(n), tail_targets: BitSet::new(n) };
        if let Some(id) = m.decls.personality {
            u.referenced.insert(id.index());
        }
        for data in &m.decls.datas {
            for reloc in &data.relocs {
                if let Symbol::Func(id) = reloc.target {
                    u.referenced.insert(id.index());
                }
            }
        }
        let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
        let nf = funcs.len();
        let threads = whizzler_ir::threads::limit().min(nf / 64 + 1);
        let cold_func: Vec<bool> = (0..n)
            .map(|i| {
                let d = &m.decls.funcs[i];
                d.cold || d.noreturn || m.bodies[i].as_ref().is_some_and(|b| crate::inline::returns_through_cold(b, &m.decls))
            })
            .collect();
        if threads <= 1 {
            for &(id, f) in &funcs {
                let cold_caller = cold_func[id.index()];
                for &b in &f.layout {
                    let insts = f.block_insts(b);
                    // Backends recognize a call immediately followed by a return.
                    // Conservatively keep void returns, which can discard a call result.
                    if let [.., call, ret] = insts
                        && let InstData::Call { callee, .. } = *f.inst(*call)
                        && let InstData::Return { args } = *f.inst(*ret)
                        && (f.list(args).is_empty() || f.inst_results(*call).eq(f.list(args).iter().copied()))
                        && callee.index() < n
                    {
                        u.tail_targets.insert(callee.index());
                    }
                    let warm_block = !cold_caller && !f.blocks[b.index()].cold;
                    for &i in insts {
                        let t = match *f.inst(i) {
                            InstData::SymbolAddr { sym: Symbol::Func(t), .. } => {
                                u.referenced.insert(t.index());
                                t
                            }
                            InstData::Call { callee, .. } => {
                                u.sites[callee.index()] += 1;
                                if callee == id {
                                    u.calls_self.insert(id.index());
                                }
                                callee
                            }
                            _ => continue,
                        };
                        if warm_block && !cold_func[t.index()] {
                            u.warm[t.index()] += 1;
                        }
                    }
                }
            }
        } else {
            let chunk = nf.div_ceil(threads);
            let partials: Vec<std::sync::Mutex<Option<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>)>>> =
                (0..threads).map(|_| std::sync::Mutex::new(None)).collect();
            let next_chunk = AtomicUsize::new(0);
            let cold_ref = &cold_func;
            let funcs_ref = &funcs;
            whizzler_ir::threads::run(threads, || {
                loop {
                    let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if cid >= threads {
                        break;
                    }
                    let start = (cid * chunk).min(nf);
                    let end = (start + chunk).min(nf);
                    let mut referenced = Vec::new();
                    let mut calls = Vec::new();
                    let mut warm = Vec::new();
                    let mut calls_self = Vec::new();
                    let mut tail_targets = Vec::new();
                    for &(id, f) in &funcs_ref[start..end] {
                        let cold_caller = cold_ref[id.index()];
                        for &b in &f.layout {
                            let insts = f.block_insts(b);
                            if let [.., call, ret] = insts
                                && let InstData::Call { callee, .. } = *f.inst(*call)
                                && let InstData::Return { args } = *f.inst(*ret)
                                && (f.list(args).is_empty() || f.inst_results(*call).eq(f.list(args).iter().copied()))
                                && callee.index() < n
                            {
                                tail_targets.push(callee.index());
                            }
                            let warm_block = !cold_caller && !f.blocks[b.index()].cold;
                            for &i in insts {
                                let t = match *f.inst(i) {
                                    InstData::SymbolAddr { sym: Symbol::Func(t), .. } => {
                                        referenced.push(t.index());
                                        t
                                    }
                                    InstData::Call { callee, .. } => {
                                        calls.push(callee.index());
                                        if callee == id {
                                            calls_self.push(id.index());
                                        }
                                        callee
                                    }
                                    _ => continue,
                                };
                                if warm_block && !cold_ref[t.index()] {
                                    warm.push(t.index());
                                }
                            }
                        }
                    }
                    *partials[cid].lock().unwrap() = Some((referenced, calls, warm, calls_self, tail_targets));
                }
            });
            for p in partials {
                if let Some((referenced, calls, warm, calls_self, tail_targets)) = p.into_inner().unwrap() {
                    for x in referenced { u.referenced.insert(x); }
                    for x in calls { u.sites[x] += 1; }
                    for x in warm { u.warm[x] += 1; }
                    for x in calls_self { u.calls_self.insert(x); }
                    for x in tail_targets { u.tail_targets.insert(x); }
                }
            }
        }
        u
    }

    /// Live instructions saved by sharing one body of `size` between
    /// `group`, which passes `extra` operands: each direct call sets them
    /// up, and each member whose address escapes keeps a thunk.
    fn savings(&self, group: &[FuncId], size: usize, extra: usize) -> isize {
        let calls: isize = group.iter().map(|id| self.sites[id.index()] as isize).sum();
        let thunks = group.iter().filter(|id| self.referenced.contains(id.index())).count() as isize;
        let extra = extra as isize;
        (group.len() as isize - 1) * size as isize - (calls - 1) * extra - thunks * (extra + 2)
    }
}

/// Monomorphizations that differ only in a few integer constants or symbol
/// addresses (`Debug` impls naming different types and fields, trait
/// methods of generic wrappers, error constructors) share one body that
/// takes those operands as extra trailing arguments.
///
/// Direct callers pass the operands themselves; a member whose address
/// escapes (a vtable entry) keeps its name as a thunk that adds them. Both
/// cost each call a few instructions, so only functions that nothing warm
/// calls or names take part: whose direct calls and address uses all sit
/// in cold blocks or cold functions. Returns whether anything changed.
fn merge_parameterized_with_uses(m: &mut Module, allow_warm: bool) -> (bool, Uses) {
    let uses = Uses::new(m);
    let candidates: Vec<_> = m
        .defined_funcs()
        .filter_map(|(id, f)| {
            let decl = m.decls.func(id);
            if decl.linkage != Linkage::Local
                || (decl.name.starts_with("__whizzler_") && !decl.name.starts_with("__whizzler_cold_"))
                || decl.name.starts_with("whizzler.")
                || (!allow_warm && uses.warm[id.index()] != 0)
                || uses.calls_self.contains(id.index())
                || Some(id) == m.decls.personality
                || decl.name == "rust_eh_personality"
                || f.insts.len() < MIN_PARAM_INSTS
                || !f.locs.is_empty()
                || decl.sig != f.sig
                || f.sig.variadic_from.is_some()
                || f.sig.call_conv != CallConv::default()
                || f.sig.params.len() >= MAX_REG_ARGS
                || f.entry_block().is_none()

            {
                return None;
            }
            Some((id, f, decl))
        })
        .collect();
    if candidates.len() < 2 {
        return (false, uses);
    }
    let decls = &m.decls;
    let build = |&(id, f, decl): &(FuncId, &Function, &FuncDecl)| (id, Skeleton::build(f, decl, decls, false));
    let threads = whizzler_ir::threads::limit().min(candidates.len() / 32).max(1);
    let skels: Vec<_> = if threads > 1 {
        let slots: Vec<_> = (0..candidates.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        whizzler_ir::threads::run(threads, || {
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(candidate) = candidates.get(index) else { break };
                slots[index].get_or_init(|| build(candidate));
            }
        });
        slots.into_iter().map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        candidates.iter().map(build).collect()
    };
    let mut buckets = Vec::<Vec<usize>>::new();
    let mut keys = FxHashMap::<u64, usize>::default();
    for (si, (_, sk)) in skels.iter().enumerate() {
        if sk.consts.is_empty() {
            continue;
        }
        let h = sk.hash;
        let k = *keys.entry(h).or_insert_with(|| {
            buckets.push(Vec::new());
            buckets.len() - 1
        });
        buckets[k].push(si);
    }
    // Each planned merge: `(members, param_slots_by_const_idx)` where each
    // entry in `param_groups` is the list of const-slot indices that share one
    // extra parameter (identical constant tuple across all members of the group).
    type ParamPlan = (Vec<usize>, Vec<SmallVec<[usize; 2]>>);
    let match_bucket = |bucket: &[usize], m: &Module| {
        let mut groups = Vec::<ParamPlan>::new();
        let mut done = vec![false; bucket.len()];
        for (k, &rep_si) in bucket.iter().enumerate() {
            if done[k] {
                continue;
            }
            let (rep, ref rep_sk) = skels[rep_si];
            let f = m.body(rep).unwrap();
            let r = m.decls.func(rep);
            let mut size = None;
            let nconsts = rep_sk.consts.len();
            let mut group_si = vec![rep_si];
            let mut group_ids = vec![rep];
            let mut best: (isize, usize, Vec<SmallVec<[usize; 2]>>) = (0, 0, Vec::new());
            for j in k + 1..bucket.len() {
                if done[j] {
                    continue;
                }
                let cand_si = bucket[j];
                let (cid, ref cand_sk) = skels[cand_si];
                let (g, d) = (m.body(cid).unwrap(), m.decls.func(cid));
                if (d.nounwind, d.noreturn, d.cold, d.drop_glue) != (r.nounwind, r.noreturn, r.cold, r.drop_glue)
                    || !rep_sk.same_structure(cand_sk, f, g)
                {
                    continue;
                }
                // Check which const slots differ across `group_si + [cand_si]`
                // and deduplicate identical value-tuples into shared parameters.
                let has_tail = uses.tail_targets.contains(cid.index())
                    || group_ids.iter().any(|x| uses.tail_targets.contains(x.index()));
                let max_params = if has_tail {
                    if f.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal || p.ty.bits() > 64) { 0 } else { 4 }
                } else {
                    MAX_REG_ARGS
                };
                let mut param_tuples: Vec<SmallVec<[(InstData, Type); 8]>> = Vec::new();
                let mut param_slots: Vec<SmallVec<[usize; 2]>> = Vec::new();
                let mut too_many = false;
                for ci in 0..nconsts {
                    let c0 = (rep_sk.consts[ci].2, rep_sk.consts[ci].3);
                    let mut differs = (cand_sk.consts[ci].2, cand_sk.consts[ci].3) != c0;
                    if !differs {
                        for &msi in &group_si[1..] {
                            let cm = &skels[msi].1.consts[ci];
                            if (cm.2, cm.3) != c0 {
                                differs = true;
                                break;
                            }
                        }
                    }
                    if !differs {
                        continue;
                    }
                    let mut tup: SmallVec<[(InstData, Type); 8]> = SmallVec::with_capacity(group_si.len() + 1);
                    for &msi in &group_si {
                        let cm = &skels[msi].1.consts[ci];
                        tup.push((cm.2, cm.3));
                    }
                    tup.push((cand_sk.consts[ci].2, cand_sk.consts[ci].3));
                    if let Some(pidx) = param_tuples.iter().position(|t| *t == tup) {
                        param_slots[pidx].push(ci);
                    } else {
                        if param_tuples.len() == MAX_EXTRA || f.sig.params.len() + param_tuples.len() + 1 > max_params {
                            too_many = true;
                            break;
                        }
                        param_tuples.push(tup);
                        param_slots.push(smallvec::smallvec![ci]);
                    }
                }
                if too_many {
                    continue;
                }
                group_si.push(cand_si);
                group_ids.push(cid);
                let saved = uses.savings(&group_ids, *size.get_or_insert_with(|| f.num_live_insts()), param_slots.len());
                if saved > best.0 {
                    best = (saved, group_si.len(), param_slots);
                }
            }
            let (saved, len, param_slots) = best;
            if saved < MIN_PARAM_SAVED || param_slots.is_empty() {
                continue;
            }
            group_si.truncate(len);
            for &si in &group_si[1..] {
                done[bucket.iter().position(|&x| x == si).unwrap()] = true;
            }
            groups.push((group_si, param_slots));
        }
        groups
    };
    let multi: Vec<_> = buckets.iter().filter(|bucket| bucket.len() > 1).collect();
    let threads = whizzler_ir::threads::limit().min(multi.len()).max(1);
    let groups: Vec<_> = if threads > 1 {
        let mut order: Vec<usize> = (0..multi.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(multi[i].len()));
        let slots: Vec<_> = (0..multi.len()).map(|_| OnceLock::new()).collect();
        let next = AtomicUsize::new(0);
        let module: &Module = m;
        let order_ref = &order;
        whizzler_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&index) = order_ref.get(k) else { break };
                slots[index].get_or_init(|| match_bucket(multi[index], module));
            }
        });
        slots.into_iter().flat_map(|slot| slot.into_inner().unwrap()).collect()
    } else {
        multi.into_iter().flat_map(|bucket| match_bucket(bucket, m)).collect()
    };
    // A group that calls or passes the address of a claimed member waits for
    // the next round, so the planned rewrites remain independent.
    let mut claimed = BitSet::new(m.decls.funcs.len());
    for si in groups.iter().flat_map(|(g, _)| g) {
        claimed.insert(skels[*si].0.index());
    }
    let mut changed = false;
    let mut call_rewrites = FxHashMap::default();
    let mut deferred_thunks = Vec::new();
    for (group_si, param_slots) in groups {
        let group: Vec<FuncId> = group_si.iter().map(|&si| skels[si].0).collect();
        let conflict = group_si.iter().any(|&si| {
            let (a, ref sk) = skels[si];
            let f = m.body(a).unwrap();
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if claimed.contains(callee.index())))
                || param_slots.iter().any(|slots| {
                    matches!(sk.consts[slots[0]].2, InstData::SymbolAddr { sym: Symbol::Func(t), .. } if claimed.contains(t.index()))
                })
        });
        if !conflict {
            prepare_parameterized(m, &group, &group_si, &skels, &param_slots, &uses.referenced, &mut call_rewrites, &mut deferred_thunks);
            changed = true;
        }
    }
    if !call_rewrites.is_empty() {
        for f in m.bodies.iter_mut().flatten() {
            for bi in 0..f.layout.len() {
                let b = f.layout[bi];
                if !f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Call { callee, .. } if call_rewrites.contains_key(&callee))) {
                    continue;
                }
                let old = std::mem::take(&mut f.blocks[b.index()].insts);
                let mut new = Vec::with_capacity(old.len() + MAX_EXTRA);
                for i in old {
                    if let InstData::Call { callee, args: list } = *f.inst(i)
                        && let Some((helper, extra_args)) = call_rewrites.get(&callee)
                    {
                        let mut vals: SmallVec<[Value; 8]> = f.list(list).into();
                        for &(d, ty) in extra_args {
                            let ni = f.make_inst(d, &[ty]);
                            new.push(ni);
                            vals.push(f.first_result(ni));
                        }
                        let list = f.make_list(&vals);
                        *f.inst_mut(i) = InstData::Call { callee: *helper, args: list };
                    }
                    new.push(i);
                }
                f.blocks[b.index()].insts = new;
            }
        }
    }
    for (id, helper, extra_args, returns, fp16) in deferred_thunks {
        let d = m.decls.func(id);
        let mut thunk = Function::new_with_ptr(d.name.clone(), d.sig.clone(), m.decls.ptr_32);
        (thunk.aarch64_fp16, thunk.stack_protector) = fp16;
        let b = thunk.append_block();
        let mut vals: Vec<_> = d.sig.params.iter().map(|p| thunk.append_block_param(b, p.ty)).collect();
        for &(a, ty) in &extra_args {
            let i = thunk.make_inst(a, &[ty]);
            thunk.append_inst(b, i);
            vals.push(thunk.first_result(i));
        }
        let list = thunk.make_list(&vals);
        let call = thunk.make_inst(InstData::Call { callee: helper, args: list }, &returns);
        thunk.append_inst(b, call);
        let vals: Vec<_> = thunk.inst_results(call).collect();
        let list = thunk.make_list(&vals);
        let ret = thunk.make_inst(InstData::Return { args: list }, &[]);
        thunk.append_inst(b, ret);
        m.define_func(id, thunk);
    }
    (changed, uses)
}

fn prepare_parameterized(
    m: &mut Module,
    group: &[FuncId],
    group_si: &[usize],
    skels: &[(FuncId, Skeleton)],
    param_slots: &[SmallVec<[usize; 2]>],
    referenced: &BitSet,
    call_rewrites: &mut FxHashMap<FuncId, (FuncId, SmallVec<[(InstData, Type); MAX_EXTRA]>)>,
    deferred_thunks: &mut Vec<(FuncId, FuncId, SmallVec<[(InstData, Type); MAX_EXTRA]>, Vec<Type>, (Option<bool>, whizzler_ir::StackProtector))>,
) {
    let rep = group[0];
    let rep_sk = &skels[group_si[0]].1;
    // What each member passes, in `param_slots` order.
    let args: Vec<SmallVec<[(InstData, Type); MAX_EXTRA]>> = group_si
        .iter()
        .map(|&si| {
            let sk = &skels[si].1;
            param_slots.iter().map(|slots| (sk.consts[slots[0]].2, sk.consts[slots[0]].3)).collect()
        })
        .collect();
    let mut body = m.body(rep).unwrap().clone();
    // Facts about one member's arguments need not hold for the others'.
    body.ro_args.clear();
    body.noalias_args.clear();
    body.deref_args.clear();
    body.name = format!("whizzler.param.{}", rep.0);
    while m.decls.func_by_name(&body.name).is_some() || m.decls.data_by_name(&body.name).is_some() {
        body.name.push('_');
    }
    let entry = body.entry_block().unwrap();
    // Map `(inst, arg_idx_within_inst) -> new block param`.
    let mut rewrites: FxHashMap<(Inst, u32), Value> = FxHashMap::default();
    for slots in param_slots {
        let ty = rep_sk.consts[slots[0]].3;
        let p = body.append_block_param(entry, ty);
        body.sig.params.push(AbiParam::new(ty));
        for &ci in slots {
            let (skel_op_idx, arg_k, _, _) = rep_sk.consts[ci];
            let inst = rep_sk.insts[skel_op_idx as usize];
            rewrites.insert((inst, arg_k), p);
        }
    }
    for &inst in &rep_sk.insts {
        let mut arg_k = 0u32;
        body.map_args(inst, |v| {
            let k = arg_k;
            arg_k += 1;
            rewrites.get(&(inst, k)).copied().unwrap_or(v)
        });
    }
    crate::dce::dce(&mut body);
    crate::compact::compact(&mut body);
    let r = m.decls.func(rep).clone();
    let helper = m.declare_func(&body.name, body.sig.clone(), Linkage::Local);
    let d = &mut m.decls.funcs[helper.index()];
    (d.nounwind, d.noreturn, d.cold, d.drop_glue, d.inline) = (r.nounwind, r.noreturn, r.cold, r.drop_glue, r.inline);
    let returns: Vec<_> = body.sig.returns.iter().map(|p| p.ty).collect();
    let fp16 = (body.aarch64_fp16, body.stack_protector);
    m.define_func(helper, body);
    for (&id, extra_args) in group.iter().zip(args) {
        if referenced.contains(id.index()) {
            deferred_thunks.push((id, helper, extra_args.clone(), returns.clone(), fp16));
        } else {
            m.bodies[id.index()] = None;
        }
        call_rewrites.insert(id, (helper, extra_args));
    }
}
