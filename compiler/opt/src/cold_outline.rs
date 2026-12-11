//! Share repeated setup and a terminal cold call after all inlining decisions.
//!
//! The helper receives addresses for slots that must stay in the caller and
//! forwards the final call's results. The caller keeps the original call instruction and its
//! terminator, including both edges when the call can unwind.

use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

#[derive(PartialEq, Eq, Hash)]
struct Key {
    fp16: Option<bool>,
    stack_protector: StackProtector,
    slots: Vec<StackSlotData>,
    insts: Vec<InstData>,
    values: Vec<ValueData>,
    pool: Vec<Value>,
}

impl Key {
    fn new(f: &Function, ignore_literals: bool) -> Self {
        let insts = if ignore_literals {
            f.insts.iter().map(|&d| match d {
                InstData::Iconst { ty, .. } => InstData::Iconst { ty, imm: 0 },
                InstData::SymbolAddr { .. } => InstData::SymbolAddr { sym: Symbol::Data(DataId::INVALID), offset: 0 },
                _ => d,
            }).collect()
        } else {
            f.insts.clone()
        };
        Self { fp16: f.aarch64_fp16, stack_protector: f.stack_protector, slots: f.slots.clone(), insts, values: f.values.clone(), pool: f.pool.clone() }
    }
}

struct Site {
    func: FuncId,
    block: Block,
    start: usize,
    args: SmallVec<[Value; 6]>,
    literals: SmallVec<[Inst; MAX_ARGS]>,
    private_slots: SmallVec<[StackSlot; 2]>,
}

struct Group {
    callee: FuncId,
    body: Function,
    cost: usize,
    sites: Vec<Site>,
}

const MIN_INSTS: usize = 4;
const MAX_INSTS: usize = 48;
const MAX_ARGS: usize = 6;
const _: () = assert!(MAX_INSTS <= u64::BITS as usize);

fn cold_callee(fid: FuncId, f: &Function, b: Block, decls: &ModuleDecls, error_funcs: &BitSet, cleanup: &mut Option<Vec<bool>>) -> Option<FuncId> {
    let insts = f.block_insts(b);
    let is_cold = f.blocks[b.index()].cold
        || decls.func(fid).cold
        || matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Trap { .. }));
    if !is_cold || Some(b) == f.entry_block() || insts.len() < MIN_INSTS {
        return None;
    }
    let InstData::Call { callee, .. } = *f.inst(insts[insts.len() - 2]) else { return None };
    let d = decls.func(callee);
    if d.name == "_Unwind_Resume"
        || d.name.starts_with("__whizzler_cold_")
        || d.name.starts_with("whizzler.cold.return.")
        || crate::util::is_inline_asm_call(decls, callee)
    {
        return None;
    }
    let cold = d.cold
        || d.noreturn
        || error_funcs.contains(callee.index())
        || (decls.unwind && d.nounwind
            && cleanup.get_or_insert_with(|| whizzler_ir::unwind::cleanup_blocks(f)).get(b.index()) == Some(&true));
    cold.then_some(callee)
}

fn inst_cost(d: InstData) -> usize {
    match d {
        InstData::Call { .. } => 3,
        InstData::SymbolAddr { .. } | InstData::TlsAddr { .. } => 2,
        _ => 1,
    }
}

fn is_caller_stack_addr(d: &InstData, private_slots: &[StackSlot]) -> bool {
    matches!(d, InstData::StackAddr { slot, .. } if !private_slots.contains(slot))
}

fn candidate(fid: FuncId, f: &Function, b: Block, callee: FuncId, decls: &ModuleDecls, outside: &[bool], slot_uses: &[u32], summaries: &crate::fnattr::Summaries) -> Option<Group> {
    let insts = f.block_insts(b);
    let (_, body) = insts.split_last()?;
    let (&call, prefix) = body.split_last()?;
    // Earlier unwinding calls keep their unwind behavior and landing pads stay
    // in their original frame. Values needed by a cleanup also stay here.
    let first = insts.len().saturating_sub(MAX_INSTS);
    let start = prefix[first..].iter().rposition(|&i| {
        let bad_call = match *f.inst(i) {
            InstData::Call { callee: c, .. } => {
                let d = decls.func(c);
                (decls.unwind && !d.nounwind)
                    || d.sig.variadic_from.is_some()
                    || crate::util::is_inline_asm_call(decls, c)
            }
            InstData::CallIndirect { .. } => true,
            _ => false,
        };
        bad_call
            || matches!(f.inst(i), InstData::LandingPad | InstData::VariadicStart)
            || (!matches!(f.inst(i), InstData::StackAddr { .. }) && f.inst_results(i).any(|v| outside[v.index()]))
    }).map_or(first, |i| first + i + 1);
    if insts.len() - start < MIN_INSTS {
        return None;
    }
    // Find stack slots referenced solely within `body[start..]` whose
    // addresses do not escape outside this block: move them into the helper.
    let mut private_slots: SmallVec<[StackSlot; 2]> = SmallVec::new();
    if !f.slots.is_empty() {
        let mut local_counts: SmallVec<[(StackSlot, u32); 4]> = SmallVec::new();
        for &i in &body[start..] {
            if let InstData::StackAddr { slot, .. } = *f.inst(i) {
                if let Some(e) = local_counts.iter_mut().find(|e| e.0 == slot) {
                    e.1 += 1;
                } else {
                    local_counts.push((slot, 1));
                }
            }
        }
        for (slot, count) in local_counts {
            if count == slot_uses[slot.index()] && crate::util::stack_addr_stays_local(
                f, b, &body[start..], slot, outside, decls,
                |callee, k| summaries.get(callee).is_some_and(|s| s.arg_nocapture(k)),
            ) {
                private_slots.push(slot);
            }
        }
        if !private_slots.is_empty() && block_can_repeat(f, b) {
            // A new helper invocation would lose bytes written on an earlier visit.
            private_slots.clear();
        }
    }
    let mut helper = Function::new_with_ptr("", Signature::default(), f.ptr_32);
    helper.aarch64_fp16 = f.aarch64_fp16;
    helper.stack_protector = f.stack_protector;
    helper.stack_protector = f.stack_protector;
    let mut slot_map: SmallVec<[(StackSlot, StackSlot); 2]> = SmallVec::new();
    for &slot in &private_slots {
        let sd = f.slots[slot.index()];
        let ns = helper.create_stack_slot(sd.size, sd.align);
        slot_map.push((slot, ns));
    }
    let entry = helper.append_block();
    helper.blocks[entry.index()].cold = true;
    let mut map: FxHashMap<Value, Value> = FxHashMap::default();
    let mut args = SmallVec::<[Value; 6]>::new();
    let mut cost = 0;
    for &i in &body[start..] {
        if is_caller_stack_addr(f.inst(i), &private_slots) {
            continue;
        }
        for a in f.inst_args(i) {
            let a = f.resolve(a);
            if let std::collections::hash_map::Entry::Vacant(e) = map.entry(a) {
                if args.len() == MAX_ARGS {
                    return None;
                }
                let p = helper.append_block_param(entry, f.value_type(a));
                e.insert(p);
                args.push(a);
            }
        }
        let data = match *f.inst(i) {
            InstData::Call { callee, args } => InstData::Call { callee, args: helper.make_list(f.list(args)) },
            InstData::StackAddr { slot, offset } => {
                let ns = slot_map.iter().find(|&&(s, _)| s == slot).unwrap().1;
                InstData::StackAddr { slot: ns, offset }
            }
            d => d,
        };
        cost += inst_cost(data);
        let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
        let ni = helper.make_inst(data, &tys);
        helper.map_args(ni, |v| map[&f.resolve(v)]);
        helper.append_inst(entry, ni);
        for (v, nv) in f.inst_results(i).zip(helper.inst_results(ni)) {
            map.insert(v, nv);
        }
    }
    helper.sig.params = args.iter().map(|&a| AbiParam::new(f.value_type(a))).collect();
    let sig = &decls.func(callee).sig;
    helper.sig.returns = sig.returns.clone();
    helper.sig.call_conv = sig.call_conv;
    let results: SmallVec<[_; 2]> = f.inst_results(call).map(|v| map[&v]).collect();
    let returns = helper.make_list(&results);
    let ret = helper.make_inst(InstData::Return { args: returns }, &[]);
    helper.append_inst(entry, ret);
    Some(Group { callee, body: helper, cost, sites: vec![Site { func: fid, block: b, start, args, literals: SmallVec::new(), private_slots }] })
}

fn block_can_repeat(f: &Function, b: Block) -> bool {
    let mut seen = BitSet::new(f.blocks.len());
    let mut work = f.successors(b).to_vec();
    while let Some(next) = work.pop() {
        if next == b {
            return true;
        }
        if !seen.contains(next.index()) {
            seen.insert(next.index());
            work.extend(f.successors(next));
        }
    }
    false
}

impl Group {
    fn savings(&self, nsites: usize, mut literals: u64) -> usize {
        if nsites < 2 {
            return 0;
        }
        let call_cost = 1 + self.body.sig.params.len() + literals.count_ones() as usize + self.body.sig.returns.len();
        let mut cost = self.cost;
        while literals != 0 {
            cost -= inst_cost(self.body.insts[literals.trailing_zeros() as usize]);
            literals &= literals - 1;
        }
        (cost.saturating_sub(call_cost) * nsites).saturating_sub(cost + 8)
    }

    // Differing literals stay in their caller and become helper parameters.
    // Instruction positions are in the cloned suffix, which omits caller-owned
    // stack addresses. Shared literals still have one copy in the helper.
    fn bind_literals(&mut self, m: &Module, mask: u64) {
        let bound = |k| mask & (1u64 << k) != 0;
        for s in &mut self.sites {
            let caller = m.body(s.func).unwrap();
            let insts = caller.block_insts(s.block);
            for (k, &i) in insts[s.start..insts.len() - 1].iter()
                .filter(|&&i| !is_caller_stack_addr(caller.inst(i), &s.private_slots))
                .enumerate()
            {
                if bound(k) {
                    s.literals.push(i);
                    s.args.push(caller.first_result(i));
                }
            }
        }
        let f = &mut self.body;
        let entry = f.entry_block().unwrap();
        for k in 0..f.insts.len() {
            if bound(k) {
                let v = f.first_result(Inst::new(k));
                let ty = f.value_type(v);
                f.sig.params.push(AbiParam::new(ty));
                let arg = f.append_block_param(entry, ty);
                f.replace_uses(v, arg);
            }
        }
        f.blocks[entry.index()].insts.retain(|i| !bound(i.index()));
        crate::compact::compact(f);
    }
}

fn share_literals(m: &Module, bucket: Vec<Group>, out: &mut Vec<Group>) {
    // A shape can contain independent clusters of literals. Try later
    // leaders if the first cluster would need too many parameters.
    let mut pending: Vec<_> = bucket.into_iter().map(Some).collect();
    for i in 0..pending.len() {
        let Some(mut leader) = pending[i].take() else { continue };
        let room = MAX_ARGS - leader.body.sig.params.len();
        let mut mask = 0u64;
        let mut selected = SmallVec::<[usize; 8]>::new();
        let mut nsites = leader.sites.len();
        let mut skipped = 0;
        let mut best = (0, 0, 0);
        for (j, group) in pending.iter().enumerate().skip(i + 1).filter_map(|(j, g)| Some((j, g.as_ref()?))) {
            let differing = leader.body.insts.iter().zip(&group.body.insts).enumerate()
                .fold(0u64, |bits, (k, (a, b))| bits | (u64::from(a != b) << k));
            if (mask | differing).count_ones() as usize > room {
                skipped += 1;
                if skipped == 32 {
                    break;
                }
                continue;
            }
            mask |= differing;
            selected.push(j);
            nsites += group.sites.len();
            let savings = leader.savings(nsites, mask);
            if savings > best.0 {
                best = (savings, mask, selected.len());
            }
        }
        let (_, mask, count) = best;
        if count != 0 {
            for j in selected.into_iter().take(count) {
                leader.sites.extend(pending[j].take().unwrap().sites);
            }
            leader.bind_literals(m, mask);
            out.push(leader);
        }
    }
}

pub fn run(m: &mut Module) -> bool {
    let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
    let decls = &m.decls;
    let mut error_funcs = BitSet::new(decls.funcs.len());
    for &(fid, f) in &funcs {
        let d = decls.func(fid);
        if !d.cold && !d.noreturn && crate::inline::returns_through_cold(f, decls) {
            error_funcs.insert(fid.index());
        }
    }
    let summaries = crate::fnattr::Summaries::new(decls);
    let scan_one = |fid: FuncId, f: &Function| -> Vec<Group> {
        let mut cleanup = None;
        let blocks: SmallVec<[_; 4]> = f.layout.iter().filter_map(|&b| Some((b, cold_callee(fid, f, b, decls, &error_funcs, &mut cleanup)?))).collect();
        if blocks.is_empty() {
            return Vec::new();
        }
        let mut slot_uses = vec![0u32; f.slots.len()];
        let mut home = vec![Block::INVALID; f.values.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::StackAddr { slot, .. } = *f.inst(i) {
                    slot_uses[slot.index()] += 1;
                }
                for v in f.inst_results(i) {
                    home[v.index()] = b;
                }
            }
        }
        let mut outside = vec![false; f.values.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                let kept = f.inst(i).is_terminator();
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    outside[v.index()] |= kept || home[v.index()] != b;
                });
            }
        }
        let mut out = Vec::new();
        for (b, callee) in blocks {
            if let Some(group) = candidate(fid, f, b, callee, decls, &outside, &slot_uses, &summaries) {
                out.push(group);
            }
        }
        out
    };
    let n = funcs.len();
    let threads = whizzler_ir::threads::limit().min(n / 32 + 1);
    let per_func: Vec<Vec<Group>> = if threads <= 1 {
        funcs.iter().map(|&(fid, f)| scan_one(fid, f)).collect()
    } else {
        let slots: Vec<std::sync::Mutex<Vec<Group>>> =
            (0..n).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        whizzler_ir::threads::run(threads, || {
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let (fid, f) = funcs[k];
                let res = scan_one(fid, f);
                if !res.is_empty() {
                    *slots[k].lock().unwrap() = res;
                }
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap()).collect()
    };
    let mut groups = Vec::<Group>::new();
    let mut seen = FxHashMap::<Key, usize>::default();
    for found in per_func {
        for group in found {
            let key = Key::new(&group.body, false);
            match seen.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => groups[*e.get()].sites.extend(group.sites),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(groups.len());
                    groups.push(group);
                }
            }
        }
    }
    seen.clear();
    let mut shapes = Vec::<Vec<Group>>::new();
    let mut selected = Vec::new();
    for g in groups {
        if g.savings(g.sites.len(), 0) != 0 {
            selected.push(g);
        } else if g.body.sig.params.len() < MAX_ARGS {
            let key = Key::new(&g.body, true);
            let index = *seen.entry(key).or_insert_with(|| {
                shapes.push(Vec::new());
                shapes.len() - 1
            });
            shapes[index].push(g);
        }
    }
    for bucket in shapes.into_iter().filter(|bucket| bucket.len() > 1) {
        share_literals(m, bucket, &mut selected);
    }
    let mut changed = false;
    for mut g in selected {
        // The AArch64 backend reserves __whizzler_ names for calls that it
        // cannot tail-call. Keep ordinary call/return sites tail-callable.
        let has_return = g.sites.iter().any(|s| {
            let f = m.bodies[s.func.index()].as_ref().unwrap();
            matches!(f.inst(f.terminator(s.block).unwrap()), InstData::Return { .. })
        });
        let prefix = if has_return { "whizzler.cold.return." } else { "__whizzler_cold_" };
        let mut n = m.decls.funcs.len();
        let name = loop {
            let name = format!("{prefix}{n}");
            if m.decls.func_by_name(&name).is_none() && m.decls.data_by_name(&name).is_none() {
                break name;
            }
            n += 1;
        };
        let target = m.decls.func(g.callee);
        let (nounwind, noreturn) = (target.nounwind, target.noreturn);
        let id = m.declare_func(&name, g.body.sig.clone(), Linkage::Local);
        let decl = &mut m.decls.funcs[id.index()];
        decl.cold = true;
        decl.inline = InlineHint::Never;
        decl.nounwind = nounwind;
        decl.noreturn = noreturn;
        g.body.name = name;
        m.define_func(id, g.body);
        for site in g.sites {
            let f = m.bodies[site.func.index()].as_mut().unwrap();
            let &[.., call, term] = f.block_insts(site.block) else { unreachable!() };
            let args = f.make_list(&site.args);
            *f.inst_mut(call) = InstData::Call { callee: id, args };
            let (prefix, suffix) = f.block_insts(site.block).split_at(site.start);
            let mut kept = prefix.to_vec();
            kept.extend(suffix.iter().copied().filter(|&i| site.literals.contains(&i) || is_caller_stack_addr(f.inst(i), &site.private_slots)));
            kept.extend([call, term]);
            f.blocks[site.block.index()].insts = kept;
        }
        changed = true;
    }
    changed
}
