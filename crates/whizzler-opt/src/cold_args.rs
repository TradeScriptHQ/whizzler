//! Share the setup of repeated cold calls. A cold or no-return diagnostic
//! often receives the same constant arguments at many sites (a message, its
//! length, an element layout, an error code), even when a trailing source
//! location varies per site. One forwarding tail-call thunk materializes the
//! shared constants and forwards the remaining dynamic arguments.
use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

type FixedArgs = SmallVec<[(u8, InstData); 4]>;

fn const_cost(d: InstData) -> usize {
    match d {
        InstData::SymbolAddr { .. } => 2,
        InstData::Iconst { imm, .. } if imm > 0xffff => 2,
        _ => 1,
    }
}

fn thunk(m: &mut Module, callee: FuncId, fixed: &[(u8, InstData)]) -> FuncId {
    let target = m.decls.func(callee);
    let orig_sig = target.sig.clone();
    let mut fixed_mask = 0u16;
    for &(pos, _) in fixed {
        fixed_mask |= 1u16 << pos;
    }
    let mut sig = orig_sig.clone();
    sig.params = orig_sig
        .params
        .iter()
        .enumerate()
        .filter(|&(idx, _)| fixed_mask & (1u16 << idx) == 0)
        .map(|(_, p)| *p)
        .collect();
    let mut name = format!("whizzler.cold.args.{}", m.decls.funcs.len());
    while m.decls.func_by_name(&name).is_some() || m.decls.data_by_name(&name).is_some() {
        name.push('_');
    }
    let mut f = Function::new_with_ptr(&name, sig.clone(), m.decls.ptr_32);
    let entry = f.append_block();
    let dyn_params: SmallVec<[Value; 8]> = sig.params.iter().map(|p| f.append_block_param(entry, p.ty)).collect();
    let mut dyn_iter = dyn_params.into_iter();
    let mut args: SmallVec<[Value; 8]> = SmallVec::with_capacity(orig_sig.params.len());
    for (idx, p) in orig_sig.params.iter().enumerate() {
        if let Some(&(_, d)) = fixed.iter().find(|&&(pos, _)| pos as usize == idx) {
            let i = f.make_inst(d, &[p.ty]);
            f.append_inst(entry, i);
            args.push(f.first_result(i));
        } else {
            args.push(dyn_iter.next().unwrap());
        }
    }
    let args = f.make_list(&args);
    let returns: Vec<_> = sig.returns.iter().map(|p| p.ty).collect();
    let call = f.make_inst(InstData::Call { callee, args }, &returns);
    f.append_inst(entry, call);
    let results: Vec<_> = f.inst_results(call).collect();
    let args = f.make_list(&results);
    let ret = f.make_inst(InstData::Return { args }, &[]);
    f.append_inst(entry, ret);
    let (noreturn, nounwind) = (target.noreturn, target.nounwind);
    let id = m.declare_func(&name, sig, Linkage::Local);
    let decl = &mut m.decls.funcs[id.index()];
    decl.cold = true;
    decl.noreturn = noreturn;
    decl.nounwind = nounwind;
    m.define_func(id, f);
    id
}

fn net_savings(nparams: usize, fixed: &[(u8, InstData)], nsites: usize) -> isize {
    if nsites < 2 || fixed.is_empty() {
        return 0;
    }
    let fixed_cost: isize = fixed.iter().map(|&(_, d)| const_cost(d) as isize).sum();
    let first_fixed = fixed.iter().map(|&(p, _)| p as usize).min().unwrap_or(nparams);
    let mut mask = 0u16;
    for &(p, _) in fixed {
        mask |= 1u16 << p;
    }
    // Dynamic arguments after the first fixed slot shift registers in the thunk.
    let shifted = (first_fixed..nparams).filter(|&i| mask & (1u16 << i) == 0).count() as isize;
    (nsites as isize - 1) * fixed_cost - shifted - 2
}

pub fn run(m: &mut Module) {
    if !m.decls.whole_program || m.decls.debug.is_some() {
        return;
    }
    let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
    if funcs.is_empty() {
        return;
    }
    let decls = &m.decls;
    let scan_one = |id: FuncId, f: &Function| -> Vec<(FuncId, FixedArgs, FuncId, Inst)> {
        let mut found = Vec::new();
        let cold_caller = decls.func(id).cold;
        for &b in &f.layout {
            let cold_block = cold_caller || f.blocks[b.index()].cold;
            for &i in f.block_insts(b) {
                let InstData::Call { callee, args } = *f.inst(i) else { continue };
                let d = decls.func(callee);
                if !(d.cold || d.noreturn || cold_block)
                    || d.sig.variadic_from.is_some()
                    || d.sig.call_conv != CallConv::default()
                    || d.sig.params.len() > 8
                    || d.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal || p.ty.bits() > 64)
                    || d.name.starts_with("__whizzler_")
                    || d.name.starts_with("whizzler.cold.args.")
                {
                    continue;
                }
                let list = f.list(args);
                if list.len() != d.sig.params.len() {
                    continue;
                }
                let mut consts = FixedArgs::new();
                for (pos, &v) in list.iter().enumerate() {
                    if let Some(&data @ (InstData::Iconst { .. } | InstData::SymbolAddr { .. })) = f.value_inst_data(f.resolve(v)) {
                        consts.push((pos as u8, data));
                    }
                }
                if !consts.is_empty() {
                    found.push((callee, consts, id, i));
                }
            }
        }
        found
    };
    let n = funcs.len();
    let threads = whizzler_ir::threads::limit().min(n / 32 + 1);
    let per_func: Vec<Vec<(FuncId, FixedArgs, FuncId, Inst)>> = if threads <= 1 {
        funcs.iter().map(|&(id, f)| scan_one(id, f)).collect()
    } else {
        let slots: Vec<std::sync::Mutex<Vec<(FuncId, FixedArgs, FuncId, Inst)>>> =
            (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        whizzler_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let (id, f) = funcs[k];
                let res = scan_one(id, f);
                if !res.is_empty() {
                    *slots[k].lock().unwrap() = res;
                }
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
    };
    // Group sites by callee first so unique per-site constants (such as
    // `#[track_caller]` locations) do not split groups of otherwise matching constants.
    let mut by_callee: FxHashMap<FuncId, Vec<(FixedArgs, FuncId, Inst)>> = FxHashMap::default();
    let mut callee_order: Vec<FuncId> = Vec::new();
    for hits in per_func {
        for (callee, consts, id, i) in hits {
            let e = by_callee.entry(callee).or_insert_with(|| {
                callee_order.push(callee);
                Vec::new()
            });
            e.push((consts, id, i));
        }
    }
    let mut planned: Vec<(FuncId, FixedArgs, Vec<(FuncId, Inst)>)> = Vec::new();
    for callee in callee_order {
        let sites = by_callee.remove(&callee).unwrap();
        if sites.len() < 2 {
            continue;
        }
        let nparams = m.decls.func(callee).sig.params.len();
        let mut remaining: Vec<Option<(FixedArgs, FuncId, Inst)>> = sites.into_iter().map(Some).collect();
        // Up to two passes: first group by all shared constants at each site,
        // then retry leftover singletons dropping the rarest constant position.
        for round in 0..2 {
            let mut freq: FxHashMap<(u8, InstData), usize> = FxHashMap::default();
            for entry in remaining.iter().flatten() {
                for &kv in &entry.0 {
                    *freq.entry(kv).or_default() += 1;
                }
            }
            let mut groups_idx: FxHashMap<FixedArgs, usize> = FxHashMap::default();
            let mut groups: Vec<(FixedArgs, Vec<usize>)> = Vec::new();
            for (idx, entry) in remaining.iter().enumerate() {
                let Some((consts, _, _)) = entry else { continue };
                let mut shared: FixedArgs = consts.iter().copied().filter(|kv| freq.get(kv).copied().unwrap_or(0) >= 2).collect();
                if shared.is_empty() {
                    continue;
                }
                if round == 1 && shared.len() > 1 {
                    // Drop the lowest-frequency constant to merge sites that
                    // only disagree on one constant (e.g. element size).
                    let min_i = (0..shared.len()).min_by_key(|&k| freq[&shared[k]]).unwrap();
                    shared.remove(min_i);
                }
                let g = *groups_idx.entry(shared.clone()).or_insert_with(|| {
                    groups.push((shared, Vec::new()));
                    groups.len() - 1
                });
                groups[g].1.push(idx);
            }
            let mut any = false;
            for (fixed, idxs) in groups {
                if net_savings(nparams, &fixed, idxs.len()) < 2 {
                    continue;
                }
                let mut chosen = Vec::with_capacity(idxs.len());
                for idx in idxs {
                    let (_, fid, inst) = remaining[idx].take().unwrap();
                    chosen.push((fid, inst));
                }
                planned.push((callee, fixed, chosen));
                any = true;
            }
            if !any && round == 0 {
                // Still allow round 1 to merge partial overlaps.
                continue;
            }
        }
    }
    let mut changed = vec![false; m.bodies.len()];
    for (callee, fixed, sites) in planned {
        let helper = thunk(m, callee, &fixed);
        let mut mask = 0u16;
        for &(pos, _) in &fixed {
            mask |= 1u16 << pos;
        }
        for (id, i) in sites {
            let f = m.bodies[id.index()].as_mut().unwrap();
            let InstData::Call { args: old_list, .. } = *f.inst(i) else { unreachable!() };
            let kept: SmallVec<[Value; 8]> = f
                .list(old_list)
                .iter()
                .enumerate()
                .filter(|&(pos, _)| mask & (1u16 << pos) == 0)
                .map(|(_, &v)| v)
                .collect();
            let new_list = f.make_list(&kept);
            *f.inst_mut(i) = InstData::Call { callee: helper, args: new_list };
            changed[id.index()] = true;
        }
    }
    let dirty: Vec<&mut Function> = m
        .bodies
        .iter_mut()
        .zip(changed)
        .filter_map(|(b, yes)| yes.then(|| b.as_mut().unwrap()))
        .collect();
    let nd = dirty.len();
    let cthreads = whizzler_ir::threads::limit().min(nd / 8 + 1);
    if cthreads <= 1 {
        for f in dirty {
            crate::dce::dce(f);
            crate::compact::compact(f);
        }
    } else {
        let slots: Vec<std::sync::Mutex<Option<&mut Function>>> =
            dirty.into_iter().map(|f| std::sync::Mutex::new(Some(f))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        whizzler_ir::threads::run(cthreads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(slot) = slots.get(k) else { break };
                let f = slot.lock().unwrap().take().unwrap();
                crate::dce::dce(f);
                crate::compact::compact(f);
            }
        });
    }
}
