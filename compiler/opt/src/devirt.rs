//! Devirtualization through joins.
//!
//! `instcombine` folds a load from read-only data at a literal address, and
//! calls a literal `symbol_addr` directly. Here the same happens when the
//! table or the callee reaches its use through block parameters and
//! `select`s:
//!
//! ```text
//! a:  vt1 = symbol_addr @vtable        a:  jump j(p1)
//!     jump j(p1, vt1)                  b:  jump j(p2)
//! b:  vt2 = symbol_addr @vtable   =>   j(p):
//!     jump j(p2, vt2)                      r = call @method(p)
//! j(p, vt):
//!     m = load.i64 readonly vt+24
//!     r = call_indirect sig0, m(p)
//! ```
//!
//! A block parameter that is the same address on every edge is replaced by
//! that address, whatever uses it.
//!
//! A value is followed back to the set of symbol addresses it can hold:
//! through block parameters (every incoming edge), `select` (both arms),
//! `nonnull`, constant offsets, and pointer loads from read-only data. A
//! load whose address is one of several tables folds when every table has
//! the same contents at that offset (two vtables of one type, or the null
//! drop slot of types without drop glue), and a `call_indirect` whose
//! callee is one function with the call's signature becomes a `call`.
//!
//! Only defined, read-only, non-weak data is read, at offsets inside the
//! object, and a pointer only where a relocation starts: anything else
//! leaves the load alone. The call keeps its place, its arguments and its
//! results, so an invoking call keeps its unwind edge.

use whizzler_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::util::{self, IncomingEdges};

/// What a load at a constant offset of read-only data reads.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Slot {
    /// A relocation: the address of a symbol plus a constant.
    Addr(Symbol, i32),
    /// Plain bytes, little-endian.
    Bits(u128),
}

/// The contents a load of `ty` at `off` in `d` always sees, when `d` is
/// read-only data defined here (another object may replace a weak one)
/// and the load stays inside it. A relocation is only read whole.
pub(crate) fn read_slot(decls: &ModuleDecls, ptr_32: bool, d: DataId, off: i64, ty: Type) -> Option<Slot> {
    let dd = decls.datas.get(d.index())?;
    // Only non-preemptible definitions: `Weak` can be overridden at link time,
    // and `Export` can be interposed across ELF shared objects.
    if dd.kind != DataKind::ReadOnly || !matches!(dd.linkage, Linkage::Local | Linkage::Hidden) {
        return None;
    }
    let size = ty.bytes() as i64;
    let end = off.checked_add(size)?;
    if off < 0 || end > dd.bytes.len() as i64 {
        return None;
    }
    let ptr_ty = if ptr_32 { Type::I32 } else { Type::I64 };
    let ptr_size = ptr_ty.bytes() as i64;
    let mut matched: Option<Slot> = None;
    for r in &dd.relocs {
        let ro = r.offset as i64;
        if ro < end && off < ro + ptr_size {
            if matched.is_some() || ro != off || ty != ptr_ty {
                return None;
            }
            // A wasm function "address" is a table index: no arithmetic on it.
            if ptr_32 && matches!(r.target, Symbol::Func(_)) && r.addend != 0 {
                return None;
            }
            matched = Some(Slot::Addr(r.target, i32::try_from(r.addend).ok()?));
        }
    }
    if let Some(slot) = matched {
        return Some(slot);
    }
    let mut buf = [0u8; 16];
    buf[..size as usize].copy_from_slice(&dd.bytes[off as usize..end as usize]);
    Some(Slot::Bits(u128::from_le_bytes(buf)))
}

/// A symbol's address plus a constant.
type Target = (Symbol, i64);
type Targets = SmallVec<[Target; 2]>;

/// Most addresses one value is followed back to.
const MAX_TARGETS: usize = 4;
/// Most values looked at for one function.
const MAX_VISITS: u32 = 512;

struct Walk<'a> {
    decls: &'a ModuleDecls,
    entry: Option<Block>,
    /// Incoming edges, built for the first block parameter followed.
    edges: Option<IncomingEdges>,
    /// Finished values: `None` when not a known set of addresses.
    memo: FxHashMap<Value, Option<Targets>>,
    /// The block parameters being followed.
    open: SmallVec<[Value; 8]>,
    visits: u32,
}

fn add(set: &mut Targets, t: Target) -> bool {
    if !set.contains(&t) {
        if set.len() == MAX_TARGETS {
            return false;
        }
        set.push(t);
    }
    true
}

/// No block parameter still being followed is among the sources.
const CLOSED: usize = usize::MAX;

impl Walk<'_> {
    /// The addresses `v` can hold, when it only ever holds symbol
    /// addresses. The number is [`CLOSED`], or the position in `open` of
    /// the outermost block parameter still being followed that is among
    /// the sources of `v` (a loop carries the value around): the set is
    /// then what comes into that cycle from here, complete only once the
    /// walk is back at that parameter. Such a set is not offset or loaded
    /// from (each turn of the cycle would move it), and not remembered.
    fn targets(&mut self, f: &Function, v: Value) -> Option<(Targets, usize)> {
        let v = f.resolve(v);
        if let Some(known) = self.memo.get(&v) {
            return known.clone().map(|s| (s, CLOSED));
        }
        if let Some(at) = self.open.iter().position(|&p| p == v) {
            return Some((Targets::new(), at));
        }
        self.visits += 1;
        if self.visits > MAX_VISITS {
            return None;
        }
        let found = self.follow(f, v);
        match &found {
            Some((set, CLOSED)) => {
                self.memo.insert(v, Some(set.clone()));
            }
            Some(_) => {}
            None => {
                self.memo.insert(v, None);
            }
        }
        found
    }

    fn follow(&mut self, f: &Function, v: Value) -> Option<(Targets, usize)> {
        let norm = |off: i64| if f.ptr_32 { i64::from(off as i32) } else { off };
        match f.value_def(v) {
            ValueDef::Param(b, k) => {
                if Some(b) == self.entry {
                    return None;
                }
                if self.edges.is_none() {
                    let mut edges = IncomingEdges::default();
                    util::incoming_edges_into(f, &mut edges);
                    self.edges = Some(edges);
                }
                let n = self.edges.as_ref().unwrap()[b.index()].len();
                let depth = self.open.len();
                self.open.push(v);
                let mut set = Targets::new();
                let mut low = CLOSED;
                let mut ok = n != 0;
                for e in 0..n {
                    let (term, idx) = self.edges.as_ref().unwrap()[b.index()][e];
                    let arg = f.list(util::edge(f, term, idx as usize).args).get(k as usize).copied();
                    let Some((s, l)) = arg.and_then(|arg| self.targets(f, arg)) else {
                        ok = false;
                        break;
                    };
                    low = low.min(l);
                    if !s.into_iter().all(|t| add(&mut set, t)) {
                        ok = false;
                        break;
                    }
                }
                self.open.pop();
                // The cycles through `v` itself are closed now.
                ok.then_some((set, if low >= depth { CLOSED } else { low }))
            }
            ValueDef::Result(i, 0) => match *f.inst(i) {
                InstData::SymbolAddr { sym, offset } => Some((SmallVec::from_slice(&[(sym, i64::from(offset))]), CLOSED)),
                InstData::Unary { op: UnaryOp::NonNull, arg, .. } => self.targets(f, arg),
                InstData::Select { args: [a, b], .. } => {
                    let (mut set, la) = self.targets(f, a)?;
                    let (sb, lb) = self.targets(f, b)?;
                    sb.into_iter().all(|t| add(&mut set, t)).then_some((set, la.min(lb)))
                }
                InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args: [x, y] } => {
                    let (base, k) = match (util::iconst_of(f, y), util::iconst_of(f, x)) {
                        (Some((_, k)), _) => (x, k as u64 as i64),
                        (None, Some((_, k))) if op == BinaryOp::Iadd => (y, k as u64 as i64),
                        _ => return None,
                    };
                    let k = if op == BinaryOp::Isub { k.wrapping_neg() } else { k };
                    let (set, low) = self.targets(f, base)?;
                    if low != CLOSED && k != 0 {
                        return None;
                    }
                    Some((set.into_iter().map(|(s, o)| (s, norm(o.wrapping_add(k)))).collect(), low))
                }
                InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) && ty == f.pointer_type() => {
                    let (tables, low) = self.targets(f, addr)?;
                    if low != CLOSED || tables.is_empty() {
                        return None;
                    }
                    let mut set = Targets::new();
                    for (sym, o) in tables {
                        let Symbol::Data(d) = sym else { return None };
                        let Slot::Addr(t, addend) = read_slot(self.decls, f.ptr_32, d, norm(o.wrapping_add(i64::from(offset))), ty)? else {
                            return None;
                        };
                        if !add(&mut set, (t, i64::from(addend))) {
                            return None;
                        }
                    }
                    Some((set, CLOSED))
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// The complete set of addresses of `v`, when there is one.
    fn resolve(&mut self, f: &Function, v: Value) -> Option<Targets> {
        debug_assert!(self.open.is_empty());
        match self.targets(f, v)? {
            (set, CLOSED) if !set.is_empty() => Some(set),
            _ => None,
        }
    }
}

/// Is `v` a value [`Walk::targets`] can tell more about than its
/// definition does: one that joins others?
fn joins(f: &Function, entry: Option<Block>, v: Value) -> bool {
    match f.value_def(f.resolve(v)) {
        ValueDef::Param(b, _) => Some(b) != entry,
        ValueDef::Result(i, _) => matches!(f.inst(i), InstData::Select { .. }),
        _ => false,
    }
}

/// The one function `callee` can be, when the call's signature is its own.
fn single_callee(w: &mut Walk, f: &Function, sig: SigRef, callee: Value) -> Option<FuncId> {
    let set = w.resolve(f, callee)?;
    let &[(Symbol::Func(g), 0)] = &set[..] else { return None };
    (g.index() < w.decls.funcs.len() && w.decls.func(g).sig == f.sigs[sig.index()]).then_some(g)
}

/// What a load of `ty` at `addr + offset` reads, when the address joins
/// read-only tables that all agree there.
fn joined_slot(w: &mut Walk, f: &Function, ty: Type, addr: Value, offset: i32) -> Option<Slot> {
    let (base, off) = crate::alias::decompose(f, addr, i64::from(offset));
    let crate::alias::Base::Val(root) = base else { return None };
    if !joins(f, w.entry, root) {
        return None;
    }
    let tables = w.resolve(f, root)?;
    let mut slot = None;
    for (sym, o) in tables {
        let Symbol::Data(d) = sym else { return None };
        let at = o.wrapping_add(off);
        let s = read_slot(w.decls, f.ptr_32, d, if f.ptr_32 { i64::from(at as i32) } else { at }, ty)?;
        if slot.is_some_and(|prev| prev != s) {
            return None;
        }
        slot = Some(s);
    }
    slot
}

/// Folds the loads and calls whose table or callee is known through a
/// join. Returns whether `f` changed.
pub(crate) fn run(f: &mut Function, decls: &ModuleDecls) -> bool {
    let entry = f.entry_block();
    let mut w = Walk { decls, entry, edges: None, memo: FxHashMap::default(), open: SmallVec::new(), visits: 0 };
    let mut changed = false;
    let mut aliased = false;
    // A block parameter that is one address on every edge is that address
    // (so that the callees it is passed to, and the stores of it, see it).
    let ptr_ty = f.pointer_type();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if Some(b) == entry || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
        let mut keep: SmallVec<[bool; 8]> = SmallVec::from_elem(true, params.len());
        for (k, &p) in params.iter().enumerate() {
            if f.value_type(p) != ptr_ty {
                continue;
            }
            let Some(set) = w.resolve(f, p) else { continue };
            let &[(sym, off)] = &set[..] else { continue };
            let Ok(offset) = i32::try_from(off) else { continue };
            let (new, value) = util::make_single_result_inst(f, InstData::SymbolAddr { sym, offset }, ptr_ty);
            // (A landing pad stays the first instruction of its block.)
            let insts = &f.blocks[b.index()].insts;
            let at = insts.iter().position(|&i| !matches!(f.insts[i.index()], InstData::LandingPad)).unwrap_or(insts.len());
            f.blocks[b.index()].insts.insert(at, new);
            f.replace_uses(p, value);
            keep[k] = false;
        }
        if keep.contains(&false) {
            // (`resolve` built the edges.)
            let edges = w.edges.as_ref().unwrap();
            util::remove_block_params(f, b, &keep, &edges[b.index()]);
            aliased = true;
            changed = true;
        }
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let inst = f.blocks[b.index()].insts[k];
            match *f.inst(inst) {
                InstData::CallIndirect { sig, callee, args } => {
                    if let Some(g) = single_callee(&mut w, f, sig, callee) {
                        f.insts[inst.index()] = InstData::Call { callee: g, args };
                        changed = true;
                    }
                }
                InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                    let data = match joined_slot(&mut w, f, ty, addr, offset) {
                        Some(Slot::Addr(sym, offset)) => Some(InstData::SymbolAddr { sym, offset }),
                        Some(Slot::Bits(bits)) => util::const_data(ty, bits),
                        None => None,
                    };
                    if let Some(data) = data {
                        // The constant takes the load's place.
                        let (new, value) = util::make_single_result_inst(f, data, ty);
                        let old = f.first_result(inst);
                        f.replace_uses(old, value);
                        f.blocks[b.index()].insts[k] = new;
                        aliased = true;
                        changed = true;
                    }
                }
                _ => {}
            }
        }
    }
    if aliased {
        util::resolve_aliases(f);
    }
    changed
}
