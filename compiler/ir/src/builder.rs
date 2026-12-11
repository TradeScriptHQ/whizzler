//! Instruction builder with on-the-fly SSA construction.
//!
//! Frontends declare mutable [`Variable`]s, `def_var`/`use_var` them freely,
//! and the builder inserts block parameters as needed (Braun et al., "Simple
//! and Efficient Construction of Static Single Assignment Form", CC 2013).
//! A block must be *sealed* once all its predecessors are known.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::entity::*;
use crate::function::*;
use crate::inst::*;
use crate::types::*;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Variable(pub u32);

/// An edge's position in the terminator, including repeated switch targets.
#[derive(Copy, Clone)]
struct Edge {
    branch: Inst,
    index: u32,
}

impl Edge {
    fn args_mut(self, func: &mut Function) -> &mut ValueList {
        let dest = match &mut func.insts[self.branch.index()] {
            InstData::Jump { dest } => dest,
            InstData::Brif { then_dest, else_dest, .. }
            | InstData::Invoke { normal: then_dest, unwind: else_dest, .. } => {
                if self.index == 0 { then_dest } else { else_dest }
            }
            InstData::Switch { table, .. } => {
                let t = &mut func.switches[table.index()];
                if self.index as usize == t.cases.len() { &mut t.default } else { &mut t.cases[self.index as usize].1 }
            }
            _ => unreachable!("edge on a non-branch"),
        };
        &mut dest.args
    }
}

fn for_each_edge(func: &Function, branch: Inst, mut visit: impl FnMut(Block, Edge)) {
    let mut index = 0;
    func.for_each_dest(branch, |dest| {
        visit(dest.block, Edge { branch, index });
        index += 1;
    });
}

#[derive(Default)]
struct BlockSsa {
    sealed: bool,
    preds: SmallVec<[(Block, Edge); 2]>,
    /// Variables for which a parameter was added before the block was sealed.
    incomplete: Vec<Variable>,
}

const VAR_UNDEF: Block = Block(u32::MAX);
const VAR_MULTI: Block = Block(u32::MAX - 1);

/// Reusable SSA-construction state (keep it around between functions to
/// avoid reallocations).
#[derive(Default)]
pub struct SsaState {
    var_types: Vec<Type>,
    /// Fast path for variables defined in a single block: `(block, value)`.
    /// `VAR_UNDEF` = no definition yet; `VAR_MULTI` = spilled to `defs`.
    var_single: Vec<(Block, Value)>,
    defs: FxHashMap<(Variable, Block), Value>,
    blocks: Vec<BlockSsa>,
    num_blocks: usize,
}

impl SsaState {
    pub fn clear(&mut self) {
        self.var_types.clear();
        self.var_single.clear();
        if !self.defs.is_empty() {
            self.defs.clear();
        }
        for b in &mut self.blocks[..self.num_blocks] {
            b.sealed = false;
            b.preds.clear();
            b.incomplete.clear();
        }
        self.num_blocks = 0;
    }

    fn block(&mut self, b: Block) -> &mut BlockSsa {
        let idx = b.index();
        if idx >= self.blocks.len() {
            self.blocks.resize_with(idx + 1, BlockSsa::default);
        }
        if idx + 1 > self.num_blocks {
            self.num_blocks = idx + 1;
        }
        &mut self.blocks[idx]
    }

    #[inline]
    fn record_def(&mut self, var: Variable, b: Block, val: Value) {
        let slot = &mut self.var_single[var.0 as usize];
        if slot.0 == VAR_UNDEF || slot.0 == b {
            *slot = (b, val);
        } else if slot.0 != VAR_MULTI {
            let (old_b, old_v) = *slot;
            *slot = (VAR_MULTI, Value(0));
            self.defs.insert((var, old_b), old_v);
            self.defs.insert((var, b), val);
        } else {
            self.defs.insert((var, b), val);
        }
    }

    #[inline]
    fn lookup_def(&self, var: Variable, b: Block) -> Option<Value> {
        let (sb, sv) = self.var_single[var.0 as usize];
        if sb == b {
            Some(sv)
        } else if sb == VAR_MULTI {
            self.defs.get(&(var, b)).copied()
        } else {
            None
        }
    }
}

pub struct FunctionBuilder<'a> {
    pub func: &'a mut Function,
    ssa: &'a mut SsaState,
    cur: Option<Block>,
}

impl<'a> FunctionBuilder<'a> {
    pub fn new(func: &'a mut Function, ssa: &'a mut SsaState) -> Self {
        ssa.clear();
        FunctionBuilder { func, ssa, cur: None }
    }

    // -------------------------------------------------------------- blocks

    /// Creates a new block appended to the layout.
    pub fn create_block(&mut self) -> Block {
        let b = self.func.append_block();
        self.ssa.block(b);
        b
    }

    pub fn switch_to_block(&mut self, b: Block) {
        self.cur = Some(b);
    }

    pub fn current_block(&self) -> Option<Block> {
        self.cur
    }

    pub fn append_block_param(&mut self, b: Block, ty: Type) -> Value {
        self.func.append_block_param(b, ty)
    }

    pub fn set_cold(&mut self, b: Block) {
        self.func.blocks[b.index()].cold = true;
    }

    /// Declares that all predecessors of `b` are now known.
    pub fn seal_block(&mut self, b: Block) {
        if self.ssa.block(b).sealed {
            return;
        }
        let incomplete = std::mem::take(&mut self.ssa.block(b).incomplete);
        for var in incomplete {
            self.add_param_operands(var, b);
        }
        self.ssa.block(b).sealed = true;
    }

    pub fn seal_all_blocks(&mut self) {
        for i in 0..self.func.layout.len() {
            self.seal_block(self.func.layout[i]);
        }
    }

    // ----------------------------------------------------------- variables

    pub fn declare_var(&mut self, ty: Type) -> Variable {
        let v = Variable(self.ssa.var_types.len() as u32);
        self.ssa.var_types.push(ty);
        self.ssa.var_single.push((VAR_UNDEF, Value(0)));
        v
    }

    pub fn var_type(&self, var: Variable) -> Type {
        self.ssa.var_types[var.0 as usize]
    }

    pub fn def_var(&mut self, var: Variable, val: Value) {
        let b = self.cur.expect("def_var outside of a block");
        debug_assert_eq!(self.func.value_type(val), self.var_type(var), "def_var type mismatch");
        self.ssa.record_def(var, b, val);
    }

    pub fn use_var(&mut self, var: Variable) -> Value {
        let b = self.cur.expect("use_var outside of a block");
        self.read_var(var, b)
    }

    fn read_var(&mut self, var: Variable, b: Block) -> Value {
        if let Some(v) = self.ssa.lookup_def(var, b) {
            return v;
        }
        let ty = self.var_type(var);
        let sb = self.ssa.block(b);
        let val = if !sb.sealed {
            let p = self.func.append_block_param(b, ty);
            sb.incomplete.push(var);
            p
        } else if let Some(&(pred, edge)) = sb.preds.first()
            && edge.branch == sb.preds.last().unwrap().1.branch
        {
            // All incoming edges belong to one terminator.
            self.read_var(var, pred)
        } else if sb.preds.is_empty() {
            // Undefined (or entry block): materialize a zero.
            let inst = self.zero_inst(ty);
            let entry_like = b;
            let insts = &mut self.func.blocks[entry_like.index()].insts;
            insts.insert(0, inst);
            self.func.first_result(inst)
        } else {
            let p = self.func.append_block_param(b, ty);
            self.ssa.record_def(var, b, p);
            self.add_param_operands(var, b);
            return p;
        };
        self.ssa.record_def(var, b, val);
        val
    }

    fn zero_inst(&mut self, ty: Type) -> Inst {
        if ty == Type::V128 {
            self.func.make_inst(InstData::Vconst { bits: [0, 0] }, &[ty])
        } else if ty.is_float() {
            self.func.make_inst(InstData::Fconst { ty, bits: 0 }, &[ty])
        } else {
            self.func.make_inst(InstData::Iconst { ty, imm: 0 }, &[ty])
        }
    }

    fn add_param_operands(&mut self, var: Variable, b: Block) {
        for i in 0..self.ssa.blocks[b.index()].preds.len() {
            let (pred, edge) = self.ssa.blocks[b.index()].preds[i];
            let v = self.read_var(var, pred);
            let mut args = *edge.args_mut(self.func);
            self.func.list_push(&mut args, v);
            *edge.args_mut(self.func) = args;
        }
    }

    // ------------------------------------------------------------ emission

    /// Appends an instruction to the current block and returns it.
    pub fn emit_inst(&mut self, data: InstData, result_tys: &[Type]) -> Inst {
        let b = self.cur.expect("no current block");
        debug_assert!(self.func.terminator(b).is_none(), "appending to a terminated block {b}");
        let inst = self.func.make_inst(data, result_tys);
        self.func.append_inst(b, inst);
        if data.is_terminator() {
            for_each_edge(self.func, inst, |s, edge| {
                let sb = self.ssa.block(s);
                debug_assert!(!sb.sealed, "adding predecessor to sealed block {s}");
                sb.preds.push((b, edge));
            });
        }
        inst
    }

    fn emit_value(&mut self, data: InstData, ty: Type) -> Value {
        let i = self.emit_inst(data, &[ty]);
        self.func.first_result(i)
    }

    #[inline]
    pub fn value_type(&self, v: Value) -> Type {
        self.func.value_type(v)
    }

    pub fn iconst(&mut self, ty: Type, imm: i64) -> Value {
        let imm = if ty.bits() < 64 { (imm as u64 & ty.mask()) as i64 } else { imm };
        self.emit_value(InstData::Iconst { ty, imm }, ty)
    }
    pub fn f32const(&mut self, x: f32) -> Value {
        self.emit_value(InstData::Fconst { ty: Type::F32, bits: x.to_bits() as u64 }, Type::F32)
    }
    pub fn f64const(&mut self, x: f64) -> Value {
        self.emit_value(InstData::Fconst { ty: Type::F64, bits: x.to_bits() }, Type::F64)
    }
    pub fn fconst_bits(&mut self, ty: Type, bits: u64) -> Value {
        self.emit_value(InstData::Fconst { ty, bits }, ty)
    }
    pub fn unary(&mut self, op: UnaryOp, ty: Type, arg: Value) -> Value {
        self.emit_value(InstData::Unary { op, ty, arg }, ty)
    }
    pub fn binary(&mut self, op: BinaryOp, a: Value, b: Value) -> Value {
        let ty = self.value_type(a);
        debug_assert_eq!(ty, self.value_type(b), "{} operand types differ", op.name());
        self.emit_value(InstData::Binary { op, args: [a, b] }, ty)
    }
    pub fn iadd(&mut self, a: Value, b: Value) -> Value {
        self.binary(BinaryOp::Iadd, a, b)
    }
    pub fn isub(&mut self, a: Value, b: Value) -> Value {
        self.binary(BinaryOp::Isub, a, b)
    }
    pub fn imul(&mut self, a: Value, b: Value) -> Value {
        self.binary(BinaryOp::Imul, a, b)
    }
    pub fn band(&mut self, a: Value, b: Value) -> Value {
        self.binary(BinaryOp::Band, a, b)
    }
    pub fn bor(&mut self, a: Value, b: Value) -> Value {
        self.binary(BinaryOp::Bor, a, b)
    }
    pub fn bxor(&mut self, a: Value, b: Value) -> Value {
        self.binary(BinaryOp::Bxor, a, b)
    }
    pub fn ishl(&mut self, a: Value, b: Value) -> Value {
        self.binary(BinaryOp::Ishl, a, b)
    }
    pub fn ushr(&mut self, a: Value, b: Value) -> Value {
        self.binary(BinaryOp::Ushr, a, b)
    }
    pub fn sshr(&mut self, a: Value, b: Value) -> Value {
        self.binary(BinaryOp::Sshr, a, b)
    }
    pub fn iadd_imm(&mut self, a: Value, imm: i64) -> Value {
        if imm == 0 {
            return a;
        }
        let ty = self.value_type(a);
        let c = self.iconst(ty, imm);
        self.iadd(a, c)
    }
    pub fn imul_imm(&mut self, a: Value, imm: i64) -> Value {
        if imm == 1 {
            return a;
        }
        let ty = self.value_type(a);
        let c = self.iconst(ty, imm);
        self.imul(a, c)
    }
    pub fn band_imm(&mut self, a: Value, imm: i64) -> Value {
        let ty = self.value_type(a);
        let c = self.iconst(ty, imm);
        self.band(a, c)
    }
    pub fn overflow(&mut self, op: OverflowOp, a: Value, b: Value) -> (Value, Value) {
        let ty = self.value_type(a);
        let i = self.emit_inst(InstData::Overflow { op, args: [a, b] }, &[ty, Type::I8]);
        (self.func.result(i, 0), self.func.result(i, 1))
    }
    pub fn icmp(&mut self, cc: IntCC, a: Value, b: Value) -> Value {
        debug_assert_eq!(self.value_type(a), self.value_type(b), "icmp operand types differ");
        self.emit_value(InstData::Icmp { cc, args: [a, b] }, Type::I8)
    }
    pub fn icmp_imm(&mut self, cc: IntCC, a: Value, imm: i64) -> Value {
        let ty = self.value_type(a);
        let c = self.iconst(ty, imm);
        self.icmp(cc, a, c)
    }
    pub fn fcmp(&mut self, cc: FloatCC, a: Value, b: Value) -> Value {
        self.emit_value(InstData::Fcmp { cc, args: [a, b] }, Type::I8)
    }
    pub fn select(&mut self, cond: Value, a: Value, b: Value) -> Value {
        let ty = self.value_type(a);
        self.emit_value(InstData::Select { cond, args: [a, b] }, ty)
    }
    // ---- 128-bit vectors (see `VecShape` for the ops allowed per shape) ----
    pub fn vconst(&mut self, bits: u128) -> Value {
        self.emit_value(InstData::Vconst { bits: [bits as u64, (bits >> 64) as u64] }, Type::V128)
    }
    pub fn splat(&mut self, shape: VecShape, arg: Value) -> Value {
        self.emit_value(InstData::Splat { shape, arg }, Type::V128)
    }
    pub fn extract_lane(&mut self, shape: VecShape, v: Value, lane: u8) -> Value {
        self.emit_value(InstData::ExtractLane { shape, lane, arg: v }, shape.lane_type())
    }
    pub fn insert_lane(&mut self, shape: VecShape, v: Value, lane: u8, x: Value) -> Value {
        self.emit_value(InstData::InsertLane { shape, lane, args: [v, x] }, Type::V128)
    }
    pub fn vunary(&mut self, op: UnaryOp, shape: VecShape, arg: Value) -> Value {
        self.emit_value(InstData::VUnary { op, shape, arg }, Type::V128)
    }
    pub fn vbinary(&mut self, op: BinaryOp, shape: VecShape, a: Value, b: Value) -> Value {
        self.emit_value(InstData::VBinary { op, shape, args: [a, b] }, Type::V128)
    }
    pub fn vicmp(&mut self, cc: IntCC, shape: VecShape, a: Value, b: Value) -> Value {
        self.emit_value(InstData::VIcmp { cc, shape, args: [a, b] }, Type::V128)
    }
    pub fn vfcmp(&mut self, cc: FloatCC, shape: VecShape, a: Value, b: Value) -> Value {
        self.emit_value(InstData::VFcmp { cc, shape, args: [a, b] }, Type::V128)
    }
    pub fn vselect(&mut self, mask: Value, a: Value, b: Value) -> Value {
        self.emit_value(InstData::VSelect { args: [mask, a, b] }, Type::V128)
    }
    pub fn shuffle(&mut self, a: Value, b: Value, idx: [u8; 16]) -> Value {
        self.emit_value(InstData::Shuffle { args: [a, b], idx }, Type::V128)
    }
    /// Sign bit of every lane, lane 0 in bit 0, as an `i32`.
    pub fn vbitmask(&mut self, shape: VecShape, v: Value) -> Value {
        self.emit_value(InstData::VBitmask { shape, arg: v }, Type::I32)
    }
    pub fn vreduce(&mut self, op: BinaryOp, shape: VecShape, v: Value) -> Value {
        self.emit_value(InstData::VReduce { op, shape, arg: v }, shape.lane_type())
    }
    /// Converts an integer to `ty` by sign/zero extension or truncation.
    pub fn int_cast(&mut self, v: Value, ty: Type, signed: bool) -> Value {
        let from = self.value_type(v);
        match from.bits().cmp(&ty.bits()) {
            std::cmp::Ordering::Equal => v,
            std::cmp::Ordering::Less => self.unary(if signed { UnaryOp::Sext } else { UnaryOp::Uext }, ty, v),
            std::cmp::Ordering::Greater => self.unary(UnaryOp::Trunc, ty, v),
        }
    }
    pub fn load(&mut self, ty: Type, flags: MemFlags, addr: Value, offset: i32) -> Value {
        self.emit_value(InstData::Load { ty, flags, addr, offset }, ty)
    }
    pub fn store(&mut self, flags: MemFlags, value: Value, addr: Value, offset: i32) {
        self.emit_inst(InstData::Store { flags, value, addr, offset }, &[]);
    }
    pub fn variadic_start(&mut self) -> Value {
        let ptr = self.func.pointer_type();
        self.emit_value(InstData::VariadicStart, ptr)
    }
    pub fn stack_addr(&mut self, slot: StackSlot, offset: i32) -> Value {
        let ptr = self.func.pointer_type();
        self.emit_value(InstData::StackAddr { slot, offset }, ptr)
    }
    pub fn lifetime_start(&mut self, slot: StackSlot) {
        self.emit_inst(InstData::LifetimeStart { slot }, &[]);
    }
    pub fn lifetime_end(&mut self, slot: StackSlot) {
        self.emit_inst(InstData::LifetimeEnd { slot }, &[]);
    }
    pub fn symbol_addr(&mut self, sym: Symbol, offset: i32) -> Value {
        let ptr = self.func.pointer_type();
        self.emit_value(InstData::SymbolAddr { sym, offset }, ptr)
    }
    pub fn tls_addr(&mut self, data: DataId) -> Value {
        let ptr = self.func.pointer_type();
        self.emit_value(InstData::TlsAddr { data }, ptr)
    }
    /// Direct call; `ret_tys` must match the callee's declared returns.
    pub fn call(&mut self, callee: FuncId, args: &[Value], ret_tys: &[Type]) -> Inst {
        let args = self.func.make_list(args);
        self.emit_inst(InstData::Call { callee, args }, ret_tys)
    }
    pub fn call_indirect(&mut self, sig: SigRef, callee: Value, args: &[Value]) -> Inst {
        let ret_tys: SmallVec<[Type; 2]> = self.func.sigs[sig.index()].returns.iter().map(|p| p.ty).collect();
        let args = self.func.make_list(args);
        self.emit_inst(InstData::CallIndirect { sig, callee, args }, &ret_tys)
    }
    pub fn memop(&mut self, kind: MemOpKind, dst: Value, src: Value, len: Value) {
        self.emit_inst(InstData::MemOp { kind, args: [dst, src, len] }, &[]);
    }
    pub fn atomic_load(&mut self, ty: Type, order: AtomicOrdering, addr: Value) -> Value {
        self.emit_value(InstData::AtomicLoad { ty, order, addr }, ty)
    }
    pub fn atomic_store(&mut self, order: AtomicOrdering, value: Value, addr: Value) {
        self.emit_inst(InstData::AtomicStore { order, value, addr }, &[]);
    }
    pub fn atomic_rmw(&mut self, op: AtomicRmwOp, order: AtomicOrdering, addr: Value, value: Value) -> Value {
        let ty = self.value_type(value);
        self.emit_value(InstData::AtomicRmw { op, ty, order, addr, value }, ty)
    }
    pub fn atomic_cas(&mut self, order: AtomicOrdering, addr: Value, expected: Value, replacement: Value) -> Value {
        let ty = self.value_type(expected);
        self.emit_value(InstData::AtomicCas { ty, order, addr, expected, replacement }, ty)
    }
    pub fn fence(&mut self, order: AtomicOrdering) {
        self.emit_inst(InstData::Fence { order }, &[]);
    }

    // ---------------------------------------------------------- terminators

    pub fn jump(&mut self, block: Block, args: &[Value]) {
        let dest = self.func.block_call(block, args);
        self.emit_inst(InstData::Jump { dest }, &[]);
    }
    pub fn brif(&mut self, cond: Value, t: Block, targs: &[Value], e: Block, eargs: &[Value]) {
        let then_dest = self.func.block_call(t, targs);
        let else_dest = self.func.block_call(e, eargs);
        self.emit_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
    }
    /// Multi-way branch on `arg`. Targets take no block arguments here;
    /// SSA variables flowing into them get params added automatically.
    pub fn switch(&mut self, arg: Value, cases: &[(u64, Block)], default: Block) {
        let cases = cases.iter().map(|&(v, b)| (v, BlockCall { block: b, args: ValueList::EMPTY })).collect();
        let table =
            self.func.create_switch(SwitchData { cases, default: BlockCall { block: default, args: ValueList::EMPTY } });
        self.emit_inst(InstData::Switch { arg, table }, &[]);
    }
    /// Ends the block after its invoking call (see [`InstData::Invoke`]).
    pub fn invoke(&mut self, normal: Block, unwind: Block, catch: bool) {
        let normal = self.func.block_call(normal, &[]);
        let unwind = self.func.block_call(unwind, &[]);
        self.emit_inst(InstData::Invoke { normal, unwind, catch }, &[]);
    }
    /// The exception pointer at the start of an unwind destination.
    pub fn landingpad(&mut self) -> Value {
        let ptr = self.func.pointer_type();
        self.emit_value(InstData::LandingPad, ptr)
    }
    pub fn ret(&mut self, args: &[Value]) {
        let args = self.func.make_list(args);
        self.emit_inst(InstData::Return { args }, &[]);
    }
    pub fn trap(&mut self, code: u16) {
        self.emit_inst(InstData::Trap { code: TrapCode(code) }, &[]);
    }

    /// Finishes construction: seals remaining blocks and removes trivial
    /// block params created by SSA construction.
    pub fn finalize(mut self) {
        self.seal_all_blocks();
        // Unreachable blocks with no terminator get a trap so the function is well-formed.
        for i in 0..self.func.layout.len() {
            let b = self.func.layout[i];
            if self.func.terminator(b).is_none() {
                self.cur = Some(b);
                self.trap(0);
            }
        }
        remove_trivial_params(self.func);
        self.func.resolve_all_aliases();
    }
}

/// Removes block parameters whose incoming values are all the same value (or
/// the parameter itself), replacing them with that value. Iterates to a
/// fixpoint. Leaves the entry block untouched.
pub fn remove_trivial_params(func: &mut Function) {
    let entry = match func.entry_block() {
        Some(e) => e,
        None => return,
    };
    if !func.layout.iter().skip(1).any(|b| !func.block_params(*b).is_empty()) {
        return;
    }
    // Only the argument lists change during the fixpoint. Each edge keeps
    // its position in the terminator, even when it shares its destination.
    let mut incoming: Vec<SmallVec<[Edge; 2]>> = vec![SmallVec::new(); func.blocks.len()];
    for &b in &func.layout {
        if let Some(t) = func.terminator(b) {
            for_each_edge(func, t, |dest, edge| {
                if dest != entry && !func.block_params(dest).is_empty() {
                    incoming[dest.index()].push(edge);
                }
            });
        }
    }
    let mut keep: SmallVec<[bool; 8]> = SmallVec::new();
    loop {
        let mut changed = false;
        for bi in 0..func.layout.len() {
            let b = func.layout[bi];
            if b == entry || func.blocks[b.index()].params.is_empty() {
                continue;
            }
            keep.clear();
            keep.resize(func.block_params(b).len(), true);
            for (pi, retain) in keep.iter_mut().enumerate() {
                let p = func.block_params(b)[pi];
                let mut same: Option<Value> = None;
                let mut trivial = true;
                for &edge in &incoming[b.index()] {
                    let args = *edge.args_mut(func);
                    let a = func.resolve(func.list(args)[pi]);
                    if a == p || Some(a) == same {
                        continue;
                    }
                    if same.is_some() {
                        trivial = false;
                        break;
                    }
                    same = Some(a);
                }
                if trivial && let Some(s) = same {
                    func.replace_uses(p, s);
                    *retain = false;
                }
            }
            if keep.iter().all(|&k| k) {
                continue;
            }
            changed = true;
            func.retain_block_params(b, &keep);
            for &edge in &incoming[b.index()] {
                let old = *edge.args_mut(func);
                let vals: SmallVec<[Value; 8]> = func
                    .list(old)
                    .iter()
                    .zip(&keep)
                    .filter(|&(_, &k)| k)
                    .map(|(&v, _)| v)
                    .collect();
                *edge.args_mut(func) = func.make_list(&vals);
            }
        }
        if !changed {
            break;
        }
    }
}
