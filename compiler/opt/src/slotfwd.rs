//! Loads of stack-slot bytes that a single store writes.
//!
//! ```text
//! store 1, ss+56            (the only write of byte 56)
//! loop:
//!   n = load.i8 ss+56   =>  n = 1
//!   call memcmp(p, ss+48, len)
//! ```
//! `str::split(';')` keeps its `CharSearcher` on the stack because the
//! needle's address goes to `memcmp`; the needle length, written once when
//! the searcher is built, is reloaded on every match. When every use of a
//! slot's address only reads (loads, `memcmp`/`bcmp`, a memcpy source) or
//! writes at a constant offset, a load whose bytes come from exactly one
//! store of a constant, and that the store dominates, is that constant.
//! (With the length known, `memcmp` is expanded and the slot is promoted.)

use whizzler_ir::*;

use crate::PassCtx;
use crate::util::*;

struct Access {
    /// Result of the load or value written by the store.
    value: Value,
    block: Block,
    pos: u32,
    size: u16,
    offset: i64,
}

#[derive(Default)]
struct Slot {
    bad: bool,
    stores: smallvec::SmallVec<[Access; 2]>,
    loads: smallvec::SmallVec<[Access; 2]>,
}

fn is_mem_read_call(decls: &ModuleDecls, callee: FuncId) -> bool {
    let d = decls.func(callee);
    d.linkage == Linkage::Import && matches!(d.name.as_str(), "memcmp" | "bcmp")
}

#[derive(Default)]
struct SlotFwdScratch {
    der_index: Vec<u32>,
    der_data: Vec<(u32, Option<i64>)>,
    slots: Vec<Slot>,
    cc_der: Vec<u32>,
}

thread_local! {
    static SLOTFWD_SCRATCH: std::cell::RefCell<SlotFwdScratch> = const {
        std::cell::RefCell::new(SlotFwdScratch {
            der_index: Vec::new(),
            der_data: Vec::new(),
            slots: Vec::new(),
            cc_der: Vec::new(),
        })
    };
}

fn recycle_scratch(sc: SlotFwdScratch) {
    if sc.der_index.capacity() > 1 << 16 || sc.der_data.capacity() > 1 << 16 || sc.cc_der.capacity() > 1 << 16 || sc.slots.capacity() > 512 {
        return;
    }
    // Include buffers left over from previous functions with more slots.
    let access_capacity: usize = sc.slots.iter().map(|slot| slot.stores.capacity() + slot.loads.capacity()).sum();
    if access_capacity <= 1 << 12 {
        let _ = SLOTFWD_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

fn slot_accesses(f: &Function, decls: &ModuleDecls, rpo: &[Block], sc: &mut SlotFwdScratch) -> (bool, bool) {
    if crate::util::pipe_operands_resolved(f) {
        slot_accesses_inner::<true>(f, decls, rpo, sc)
    } else {
        slot_accesses_inner::<false>(f, decls, rpo, sc)
    }
}

fn slot_accesses_inner<const RESOLVED: bool>(f: &Function, decls: &ModuleDecls, rpo: &[Block], sc: &mut SlotFwdScratch) -> (bool, bool) {
    #[inline(always)]
    fn resolve_value<const R: bool>(f: &Function, v: Value) -> Value {
        if R { v } else { f.resolve(v) }
    }
    sc.der_index.clear();
    sc.der_index.resize(f.values.len(), u32::MAX);
    sc.der_data.clear();
    let nslots = f.slots.len();
    for sl in sc.slots.iter_mut().take(nslots) {
        sl.bad = false;
        sl.stores.clear();
        sl.loads.clear();
    }
    if sc.slots.len() < nslots {
        sc.slots.resize_with(nslots, Slot::default);
    }
    let slots = &mut sc.slots[..nslots];
    // Derived addresses: value -> (slot, offset if constant).
    let mut der = Derived { index: std::mem::take(&mut sc.der_index), data: std::mem::take(&mut sc.der_data) };
    let mut has_der = false;
    let mut has_const_copy = false;
    for &b in rpo {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            let access = |value, offset, size| Access { value, block: b, pos: k as u32, offset, size: size as u16 };
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::Trap { .. }
                | InstData::Icmp { .. }
                | InstData::Fcmp { .. } => {}
                InstData::StackAddr { slot, offset } => {
                    der.insert(f.first_result(i), (slot.0, Some(offset as i64)));
                    has_der = true;
                }
                _ if !has_der => {}
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let (x, y) = (resolve_value::<RESOLVED>(f, x), resolve_value::<RESOLVED>(f, y));
                    let ((slot, base), other) = match (der.get(x), der.get(y)) {
                        (Some(base), None) => (base, y),
                        (None, Some(base)) => (base, x),
                        (Some((s, _)), Some((t, _))) => {
                            slots[s as usize].bad = true;
                            slots[t as usize].bad = true;
                            continue;
                        }
                        (None, None) => continue,
                    };
                    let offset = base.and_then(|o| iconst_of(f, other).and_then(|(ty, c)| o.checked_add(crate::util::sign_extend(ty, c) as i64)));
                    der.insert(f.first_result(i), (slot, offset));
                }
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    if let Some(dv) = der.get(resolve_value::<RESOLVED>(f, arg)) {
                        der.insert(f.first_result(i), dv);
                    }
                }
                InstData::Unary { arg, .. } => {
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, arg)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Binary { args: [x, y], .. } => {
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, x)) {
                        slots[s as usize].bad = true;
                    }
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, y)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Select { cond, args: [x, y] } => {
                    for v in [cond, x, y] {
                        if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                InstData::Load { addr, ty, flags, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    if let Some((s, Some(base))) = der.get(resolve_value::<RESOLVED>(f, addr)) {
                        let sl = &mut slots[s as usize];
                        if !sl.bad {
                            sl.loads.push(access(f.first_result(i), base + offset as i64, ty.bytes()));
                        }
                    }
                }
                InstData::Store { value, addr, flags, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    // Storing a slot address escapes it, including when it is stored into itself.
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, value)) {
                        slots[s as usize].bad = true;
                    }
                    if let Some((s, base)) = der.get(resolve_value::<RESOLVED>(f, addr)) {
                        let sl = &mut slots[s as usize];
                        if !sl.bad {
                            match base {
                                Some(base) => sl.stores.push(access(value, base + offset as i64, f.value_type(value).bytes())),
                                None => sl.bad = true,
                            }
                        }
                    }
                }
                InstData::Call { callee, .. } if is_mem_read_call(decls, callee) => {}
                InstData::MemOp { kind: kind @ (MemOpKind::Copy | MemOpKind::Move), args: [dst, src, _] } => {
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, dst)) {
                        slots[s as usize].bad = true;
                        if kind == MemOpKind::Copy
                            && matches!(f.value_inst_data(resolve_value::<RESOLVED>(f, src)), Some(InstData::SymbolAddr { sym: Symbol::Data(_), .. }))
                        {
                            has_const_copy = true;
                        }
                    }
                }
                InstData::AtomicLoad { addr: arg, .. } | InstData::Splat { arg, .. } => {
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, arg)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Overflow { args: [a, b2], .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, a)) {
                        slots[s as usize].bad = true;
                    }
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, b2)) {
                        slots[s as usize].bad = true;
                    }
                }
                InstData::Return { args } => {
                    for &v in f.list(args) {
                        if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                InstData::Jump { dest } => {
                    for &v in f.list(dest.args) {
                        if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                InstData::Brif { cond, then_dest, else_dest } => {
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, cond)) {
                        slots[s as usize].bad = true;
                    }
                    for &v in f.list(then_dest.args) {
                        if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                    for &v in f.list(else_dest.args) {
                        if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, v)) {
                            slots[s as usize].bad = true;
                        }
                    }
                }
                _ => f.for_each_arg(i, |v| {
                    if let Some((s, _)) = der.get(resolve_value::<RESOLVED>(f, v)) {
                        slots[s as usize].bad = true;
                    }
                }),
            }
        }
    }
    sc.der_index = der.index;
    sc.der_data = der.data;
    (has_der, has_const_copy)
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    run_with_info(f, cx).0
}

/// Runs constant slot forwarding and also reports whether the function has any
/// reachable `StackAddr`, any `MemOp::Copy` into a slot from read-only data,
/// and whether all layout blocks were reachable in RPO.
pub(crate) fn run_with_info(f: &mut Function, cx: &PassCtx) -> (bool, bool, bool, bool) {
    if f.slots.is_empty() {
        return (false, false, false, true);
    }
    let mut sc = SLOTFWD_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let (has_der, has_const_copy, all_reachable) = {
        let ana = crate::util::analyses_rpo(f);
        let rpo = ana.rpo();
        let (hd, hcc) = slot_accesses(f, cx.decls, rpo, &mut sc);
        (hd, hcc, rpo.len() == f.layout.len())
    };
    if !has_der {
        if sc.slots.capacity() > 512 {
            sc.slots = Vec::new();
        }
        recycle_scratch(sc);
        return (false, false, false, all_reachable);
    }
    let mut dom: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut changed = false;
    let mut alias_bloom = 0u64;
    for sl in &sc.slots[..f.slots.len()] {
        if sl.bad || sl.loads.is_empty() {
            continue;
        }
        for load in &sl.loads {
            let lsize = i64::from(load.size);
            let mut writers = sl.stores.iter().filter(|s| s.offset < load.offset + lsize && load.offset < s.offset + i64::from(s.size));
            let ty = f.value_type(load.value);
            let replacement = match writers.next() {
                Some(store) => {
                    if store.offset > load.offset || load.offset + lsize > store.offset + i64::from(store.size) || writers.next().is_some() {
                        continue;
                    }
                    let Some((_, bits)) = const_of(f, store.value) else { continue };
                    let dominates = if store.block == load.block {
                        store.pos < load.pos
                    } else {
                        dom.get_or_insert_with(|| crate::util::analyses_dom(f)).dom_tree().dominates(store.block, load.block)
                    };
                    if !dominates {
                        continue;
                    }
                    let shift = (load.offset - store.offset) * 8;
                    let v = (bits >> shift) & (u128::MAX >> (128 - lsize * 8));
                    const_data(ty, v)
                }
                // Unwritten bytes, including padding, can be replaced with zero.
                None if ty == Type::V128 => Some(vconst_data(0)),
                None => const_data(ty, 0),
            };
            let Some(data) = replacement else { continue };
            let (ci, cv) = make_single_result_inst(f, data, ty);
            f.blocks[load.block.index()].insts[load.pos as usize] = ci;
            f.replace_uses(load.value, cv);
            alias_bloom |= 1u64 << (load.value.0 & 63);
            changed = true;
        }
    }
    if sc.slots.capacity() > 512 {
        sc.slots = Vec::new();
    }
    recycle_scratch(sc);
    if changed {
        resolve_aliases_bloom(f, alias_bloom);
    }
    (changed, has_der, has_const_copy, all_reachable)
}

/// Derived addresses, `value -> (slot, offset if constant)`, as a dense
/// index for operand lookups with offsets stored only for derived values.
struct Derived {
    index: Vec<u32>,
    data: Vec<(u32, Option<i64>)>,
}

impl Derived {
    #[inline]
    fn get(&self, v: Value) -> Option<(u32, Option<i64>)> {
        let k = self.index[v.index()];
        (k != u32::MAX).then(|| self.data[k as usize])
    }

    fn insert(&mut self, v: Value, d: (u32, Option<i64>)) {
        self.index[v.index()] = self.data.len() as u32;
        self.data.push(d);
    }
}

/// What is known of a slot in [`const_copies`].
#[derive(Copy, Clone)]
enum Filled {
    /// Never written so far.
    No,
    /// Written only by copies of the read-only bytes at `data + offset`.
    By(DataId, i32),
    Bad,
}

/// A slot that only holds a copy of constant data is that data:
///
/// ```text
/// memcpy ss, @table, 256        (the only write of ss)
/// b = load.i8 ss+i         =>   b = load.i8 @table+i
/// ```
/// Indexing a `const` array (`const WORD: [bool; 256]`, then `WORD[b]`) is
/// compiled as a move of the constant into a temporary and a load from
/// it: 256 bytes copied for one of them, wherever `is_word_byte` is
/// inlined. When the only uses of the slot's address are loads, copies
/// *from* it, and copies of the whole slot from the same defined read-only
/// data, its `stack_addr`s become the address of the data and the copies
/// go (threading leaves one per path). (A
/// read that the copy does not dominate reads uninitialized bytes: any
/// value will do, and the data is as readable as the slot was.)
pub fn const_copies(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.is_empty() || !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Copy, .. })) {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let rpo = ana.rpo();
    let mut sc = SLOTFWD_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    sc.cc_der.clear();
    sc.cc_der.resize(f.values.len(), u32::MAX);
    let der = &mut sc.cc_der;
    let mut state = vec![Filled::No; f.slots.len()];
    let mut addrs: Vec<(Inst, u32)> = Vec::new();
    let mut loads: Vec<(Inst, u32)> = Vec::new();
    let mut copies: Vec<(Inst, Block, u32)> = Vec::new();
    for &b in rpo {
        for &i in f.block_insts(b) {
            let d = *f.inst(i);
            match d {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::Trap { .. } => continue,
                InstData::StackAddr { slot, .. } => {
                    der[f.first_result(i).index()] = slot.0;
                    addrs.push((i, slot.0));
                    continue;
                }
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    let (s, t) = (der[f.resolve(x).index()], der[f.resolve(y).index()]);
                    match (s != u32::MAX, t != u32::MAX) {
                        (true, false) => der[f.first_result(i).index()] = s,
                        (false, true) => der[f.first_result(i).index()] = t,
                        (true, true) => {
                            state[s as usize] = Filled::Bad;
                            state[t as usize] = Filled::Bad;
                        }
                        _ => {}
                    }
                    continue;
                }
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                    let s = der[f.resolve(arg).index()];
                    if s != u32::MAX {
                        der[f.first_result(i).index()] = s;
                    }
                    continue;
                }
                _ => {}
            }
            f.for_each_arg(i, |arg| {
                let v = f.resolve(arg);
                let s = der[v.index()];
                if s == u32::MAX {
                    return;
                }
                let ok = match d {
                    InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {
                        loads.push((i, s));
                        true
                    }
                    InstData::MemOp { kind: MemOpKind::Copy, args } => {
                        let [dst, src, len] = args.map(|a| f.resolve(a));
                        if dst == v {
                            // A qualifying copy has three distinct operands: a stack
                            // address, a data symbol and an integer constant.
                            let whole = matches!(f.value_inst_data(v), Some(InstData::StackAddr { offset: 0, .. }))
                                && iconst_of(f, len).is_some_and(|(_, k)| k == f.slots[s as usize].size as u128);
                            let from = match f.value_inst_data(src) {
                                Some(&InstData::SymbolAddr { sym: Symbol::Data(g), offset }) if offset >= 0 => cx.decls.datas.get(g.index()).and_then(|dd| {
                                    let fits = offset as u64 + f.slots[s as usize].size as u64 <= dd.bytes.len() as u64;
                                    (dd.kind == DataKind::ReadOnly && !matches!(dd.linkage, Linkage::Import | Linkage::Weak) && fits).then_some((g, offset))
                                }),
                                _ => None,
                            };
                            match (whole, from, state[s as usize]) {
                                (true, Some(from), Filled::No) => {
                                    state[s as usize] = Filled::By(from.0, from.1);
                                    copies.push((i, b, s));
                                    true
                                }
                                (true, Some(from), Filled::By(g, offset)) if from == (g, offset) => {
                                    copies.push((i, b, s));
                                    true
                                }
                                _ => false,
                            }
                        } else {
                            src == v && len != v
                        }
                    }
                    _ => false,
                };
                if !ok {
                    state[s as usize] = Filled::Bad;
                }
            });
        }
    }
    recycle_scratch(sc);
    for &(i, s) in &addrs {
        if let (Filled::By(_, at), &InstData::StackAddr { offset, .. }) = (state[s as usize], f.inst(i))
            && at.checked_add(offset).is_none()
        {
            state[s as usize] = Filled::Bad;
        }
    }
    let mut changed = false;
    for (i, s) in addrs {
        let Filled::By(g, at) = state[s as usize] else { continue };
        let InstData::StackAddr { offset, .. } = *f.inst(i) else { continue };
        f.insts[i.index()] = InstData::SymbolAddr { sym: Symbol::Data(g), offset: at + offset };
        changed = true;
    }
    if !changed {
        return false;
    }
    for (i, s) in loads {
        let Filled::By(g, _) = state[s as usize] else { continue };
        if let InstData::Load { flags, .. } = &mut f.insts[i.index()] {
            flags.0 &= !MemFlags::STACK.0;
            if cx.decls.datas[g.index()].align < f.slots[s as usize].align {
                flags.0 &= !MemFlags::ALIGNED.0;
            }
        }
    }
    for (i, b, s) in copies {
        if matches!(state[s as usize], Filled::By(..)) {
            f.blocks[b.index()].insts.retain(|&x| x != i);
        }
    }
    true
}
