//! Instruction selection: whizzler IR -> [`MInst`] with virtual registers.
//!
//! Same scheme as the AArch64 backend: each IR block is lowered *backwards*
//! (terminator first) so that when an instruction is reached, every
//! same-block user has already decided whether it folded the instruction
//! into itself (compare+branch, address modes, immediates, ...). Each IR
//! instruction's machine code is produced forward into a small chunk; chunks
//! are reversed at the end of the block.
//!
//! Narrow-integer invariant: an `i8`/`i16`/`i32` value lives in a 64-bit
//! register whose bits above the type width are **undefined**. Arithmetic
//! on narrow types uses 32-bit instructions; compares and tests use the
//! native 8/16-bit forms, so they need no extension. Instructions whose
//! result depends on the upper bits (division, right shifts, extensions,
//! int->float, ...) extend explicitly.
//!
//! Flags: a flag-setting instruction and its reader (`setcc`, `cmov`,
//! `jcc`) are always emitted next to each other in one chunk, with nothing
//! but flag-neutral instructions between them.

use whizzler_codegen::{CodegenError, PReg, PRegSet, Reg, RegClass, RelocTarget, VReg};
use whizzler_ir::*;
use smallvec::SmallVec;

use crate::abi::{ArgLoc, classify};
use crate::inst::*;
use crate::regs::*;

mod asm;
mod ops;
mod switch;
mod vec;

/// A machine block produced by lowering.
#[derive(Clone, Debug, Default)]
pub struct MBlock {
    /// Label id (branch targets refer to ids, not positions).
    pub id: u32,
    pub cold: bool,
    pub start: u32,
    pub end: u32,
    pub params: (u32, u32),
    pub args: (u32, u32),
}

/// Reusable lowering state and output.
#[derive(Default)]
pub struct LowerCtx {
    pub win64: bool,
    pub msvc: bool,
    /// ELF thread-local options (`None` on other formats).
    pub tls: Option<whizzler_codegen::TlsOptions>,
    // per value
    vreg_of: Vec<u32>,
    uses: Vec<u32>,
    /// Uses other than as the address, without offset, of a load / store
    /// of the defining block (saturating).
    other_uses: Vec<u8>,
    alias: Vec<u32>,
    // per inst
    fused: Vec<bool>,
    inst_block: Vec<u32>,
    inst_color: Vec<u32>,
    // per block
    in_edges: Vec<u32>,
    last_pred: Vec<Block>,
    mblock_of: Vec<u32>,
    hoist_to: Vec<u32>,
    hoisted: Vec<Vec<Inst>>,
    reachable: Vec<bool>,
    order: Vec<Block>,
    /// Vreg holding the incoming struct-return pointer (returned in rax).
    sret: Option<Reg>,
    // output
    pub insts: Vec<MInst>,
    pub mblocks: Vec<MBlock>,
    /// Indices into `mblocks` in emission order (entry first).
    pub emit_seq: Vec<u32>,
    /// The IR block (its index) of each machine block that has one: the
    /// block with id `k` below `order_block.len()`. Auxiliary blocks have
    /// higher ids and follow the block they belong to in `mblocks`.
    pub(crate) order_block: Vec<u32>,
    /// Innermost loop of each IR block (by block index; `u32::MAX`: none)
    /// and the parent of each loop. Empty when the function has no
    /// preferred emission order (the loops are then not computed).
    pub(crate) loop_of: Vec<u32>,
    pub(crate) loop_parent: Vec<u32>,
    pub params_pool: Vec<VReg>,
    pub args_pool: Vec<VReg>,
    pub jt_targets: Vec<u32>,
    pub call_infos: Vec<CallInfo>,
    /// Code and code-relative relocations of each `MInst::Asm`.
    pub asm: Vec<(Vec<u8>, Vec<whizzler_codegen::Reloc>)>,
    /// Registers inline assembly reads or writes: callee-saved ones among them are saved.
    pub asm_regs: PRegSet,
    /// Source location of each call (parallel to `call_infos`; empty
    /// without debug info), and of the instruction being lowered.
    pub call_locs: Vec<u64>,
    pub cur_loc: u64,
    /// Source location of each machine instruction (parallel to `insts`;
    /// empty without debug info, see [`whizzler_codegen::lines`]).
    pub inst_locs: Vec<u64>,
    pub vreg_class: Vec<RegClass>,
    pub num_mblock_ids: u32,
    pub outgoing_size: u32,
    pub outgoing_align: u32,
    pub has_calls: bool,
    pub has_stack_addr: bool,
    /// A volatile store was lowered to `StoreImm`: the emitter must leave
    /// the width and order of this function's immediate stores alone.
    pub volatile_imm_store: bool,
    /// Call to lower as a tail call (its block's `return` was skipped).
    pub tail_call: Option<Inst>,
    /// Invoking call of the block being lowered: its result moves are
    /// already in the block of the normal edge.
    pub invoke_call: Option<Inst>,
    /// Scratch stack slots of the lowering `(size, align)`, numbered after
    /// the function's own slots.
    pub extra_slots: Vec<(u32, u32)>,
    /// The stack-protector canary slot (`whizzler_codegen::stack_protect`):
    /// the frame layout puts it above every other slot.
    pub canary_slot: Option<u32>,
    // scratch
    cur: Vec<MInst>,
    rev: Vec<MInst>,
    /// Parallel to `rev` (with debug info).
    rev_locs: Vec<u64>,
    /// Source location of each instruction of the block being lowered
    /// (with debug info).
    blk_locs: Vec<u64>,
    aux: Vec<AuxBlock>,
    aux_insts: Vec<MInst>,
    stack: Vec<Block>,
    /// Switches lowered to value tables, and the tables' elements.
    value_switches: Vec<switch::ValueSwitch>,
    pub table_values: Vec<u64>,
}

struct AuxBlock {
    id: u32,
    start: u32,
    end: u32,
    args: (u32, u32),
    /// Source location of the instruction it was lowered for.
    loc: u64,
}

const NONE: u32 = u32::MAX;

pub struct Lower<'a> {
    pub f: &'a Function,
    pub decls: &'a ModuleDecls,
    pub c: &'a mut LowerCtx,
    pub darwin: bool,
    /// IR block being lowered (index).
    pub cur_block: u32,
    /// Position in that block of the instruction being lowered.
    pub cur_pos: usize,
}

type R<T> = Result<T, CodegenError>;

fn unsupported<T>(s: impl Into<String>) -> R<T> {
    Err(CodegenError::Unsupported(s.into()))
}

/// Operation size for values of type `ty` (32-bit for narrow types).
#[inline]
fn alu_size(ty: Type) -> Sz {
    Sz::min_op_size(ty.bits())
}
/// Native size of `ty` (compares, tests, rotates, memory).
#[inline]
fn native_size(ty: Type) -> Sz {
    Sz::from_bits(ty.bits())
}
fn float_size(ty: Type) -> FSz {
    if ty == Type::F32 { FSz::S } else { FSz::D }
}

fn int_cond_code(cc: IntCC) -> Cc {
    match cc {
        IntCC::Eq => Cc::E,
        IntCC::Ne => Cc::Ne,
        IntCC::Slt => Cc::L,
        IntCC::Sle => Cc::Le,
        IntCC::Sgt => Cc::G,
        IntCC::Sge => Cc::Ge,
        IntCC::Ult => Cc::B,
        IntCC::Ule => Cc::Be,
        IntCC::Ugt => Cc::A,
        IntCC::Uge => Cc::Ae,
    }
}

/// Register class of a value of type `ty`.
fn class_of(ty: Type) -> RegClass {
    match ty {
        Type::F32 | Type::F64 => RegClass::Float,
        Type::V128 => RegClass::Vector,
        _ => RegClass::Int,
    }
}

/// Register-to-register copy of a value of type `ty`.
pub(crate) fn copy_inst(ty: Type, rd: Reg, rn: Reg) -> MInst {
    match class_of(ty) {
        RegClass::Int => MInst::Mov { rd, rm: rn },
        RegClass::Float => MInst::FMov { rd, rn },
        RegClass::Vector => MInst::VMov { rd, rn },
    }
}

fn sext_bits(v: u64, bits: u32) -> i64 {
    if bits >= 64 { v as i64 } else { ((v << (64 - bits)) as i64) >> (64 - bits) }
}

pub(crate) fn load_op(ty: Type) -> LoadOp {
    match ty {
        Type::I8 => LoadOp::U8,
        Type::I16 => LoadOp::U16,
        Type::I32 => LoadOp::U32,
        Type::I64 => LoadOp::Q64,
        Type::F32 => LoadOp::F32,
        Type::F64 => LoadOp::F64,
        Type::V128 => LoadOp::V128,
        Type::I128 => unreachable!(),
        Type::F16 => unreachable!("scalar f16 is not implemented on x86_64"),
    }
}

pub(crate) fn store_op(ty: Type) -> StoreOp {
    match ty {
        Type::I8 => StoreOp::B8,
        Type::I16 => StoreOp::W16,
        Type::I32 => StoreOp::L32,
        Type::I64 => StoreOp::Q64,
        Type::F32 => StoreOp::F32,
        Type::F64 => StoreOp::F64,
        Type::V128 => StoreOp::V128,
        Type::I128 => unreachable!(),
        Type::F16 => unreachable!("scalar f16 is not implemented on x86_64"),
    }
}

/// A returned value, or the register an inlined return already has it in.
#[derive(Copy, Clone)]
enum RetArg {
    Value(Value),
    Reg(Reg, Type),
}

impl<'a> Lower<'a> {
    // ------------------------------------------------------------ setup

    pub fn run(&mut self) -> R<()> {
        let f = self.f;
        let c = &mut *self.c;
        let nv = f.values.len();
        let ni = f.insts.len();
        let nb = f.blocks.len();
        c.vreg_of.clear();
        c.vreg_of.resize(nv, NONE);
        c.uses.clear();
        c.uses.resize(nv, 0);
        c.other_uses.clear();
        c.other_uses.resize(nv, 0);
        c.alias.clear();
        c.alias.resize(nv, NONE);
        c.fused.clear();
        c.fused.resize(ni, false);
        c.inst_block.clear();
        c.inst_block.resize(ni, NONE);
        c.inst_color.clear();
        c.inst_color.resize(ni, 0);
        c.in_edges.clear();
        c.in_edges.resize(nb, 0);
        c.last_pred.clear();
        c.last_pred.resize(nb, Block::INVALID);
        c.mblock_of.clear();
        c.mblock_of.resize(nb, NONE);
        c.reachable.clear();
        c.reachable.resize(nb, false);
        c.hoist_to.clear();
        c.hoist_to.resize(ni, NONE);
        for h in &mut c.hoisted {
            h.clear();
        }
        if c.hoisted.len() < nb {
            c.hoisted.resize_with(nb, Vec::new);
        }
        c.order.clear();
        c.emit_seq.clear();
        c.loop_of.clear();
        c.loop_parent.clear();
        c.order_block.clear();
        c.insts.clear();
        c.mblocks.clear();
        c.params_pool.clear();
        c.args_pool.clear();
        c.jt_targets.clear();
        c.value_switches.clear();
        c.table_values.clear();
        c.call_infos.clear();
        c.asm.clear();
        c.asm_regs = PRegSet::EMPTY;
        c.call_locs.clear();
        c.cur_loc = 0;
        c.inst_locs.clear();
        c.vreg_class.clear();
        c.extra_slots.clear();
        c.outgoing_size = 0;
        c.outgoing_align = 16;
        c.volatile_imm_store = false;
        c.has_calls = false;
        c.tail_call = None;
        c.invoke_call = None;
        c.sret = None;
        c.has_stack_addr = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. }))
            || f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }));
        c.aux.clear();
        c.aux_insts.clear();

        let Some(entry) = f.entry_block() else { return Err(CodegenError::Invalid("function without blocks".into())) };
        // Reachability (DFS).
        c.stack.clear();
        c.stack.push(entry);
        c.reachable[entry.index()] = true;
        while let Some(b) = self.c.stack.pop() {
            let Some(t) = f.terminator(b) else { return Err(CodegenError::Invalid(format!("{b} has no terminator"))) };
            let plan = self.plan_value_switch(t);
            let c = &mut *self.c;
            let mut visit = |block: Block| {
                if !c.reachable[block.index()] {
                    c.reachable[block.index()] = true;
                    c.stack.push(block);
                }
            };
            if let Some(plan) = plan {
                plan.successors().for_each(&mut visit);
                c.value_switches.push(plan);
            } else {
                f.for_each_dest(t, |bc| visit(bc.block));
            }
        }
        let c = &mut *self.c;
        // Block order: layout order, cold blocks last.
        for &b in &f.layout {
            if c.reachable[b.index()] && (!f.blocks[b.index()].cold || b == entry) {
                c.order.push(b);
            }
        }
        for &b in &f.layout {
            if c.reachable[b.index()] && f.blocks[b.index()].cold && b != entry {
                c.order.push(b);
            }
        }
        rotate_loops(f, &mut c.order, &mut c.stack);
        for (i, &b) in c.order.iter().enumerate() {
            c.mblock_of[b.index()] = i as u32;
        }
        c.num_mblock_ids = c.order.len() as u32;

        // Uses, colors, aliases, edges.
        for &b in &c.order {
            let mut color = 0u32;
            for &inst in f.block_insts(b) {
                c.inst_block[inst.index()] = b.0;
                let d = f.inst(inst);
                // The AVX2 pseudo-calls lower to register operations. Loads
                // can fold into them, including across another packed op.
                let avx2 = matches!(*d, InstData::Call { callee, .. } if c.win64
                    && self.decls.funcs.get(callee.index()).is_some_and(|decl|
                        decl.linkage == Linkage::Import && decl.name.starts_with("__whizzler_x86_avx2_")));
                if !avx2 && (d.writes_memory() || matches!(d, InstData::Trap { .. })) {
                    color += 1;
                }
                c.inst_color[inst.index()] = color;
                let plan = matches!(d, InstData::Switch { .. })
                    .then(|| c.value_switches.iter().position(|p| p.inst == inst)).flatten();
                let count = |v| {
                    let v = f.resolve(v).index();
                    c.uses[v] += 1;
                    c.other_uses[v] = c.other_uses[v].saturating_add(1);
                };
                if let Some(k) = plan {
                    c.value_switches[k].args(f).for_each(count);
                } else {
                    f.for_each_arg(inst, count);
                }
                if let InstData::Load { addr, offset: 0, .. } | InstData::Store { addr, offset: 0, .. } = *d {
                    let a = f.resolve(addr);
                    if f.value_inst(a).is_some_and(|di| c.inst_block[di.index()] == b.0) {
                        c.other_uses[a.index()] -= 1;
                    }
                }
                if let InstData::Unary { op: UnaryOp::Trunc | UnaryOp::NonNull, arg, .. } = *d {
                    let r = f.first_result(inst);
                    c.alias[r.index()] = f.resolve(arg).0;
                }
                let edge = |block: Block| {
                    c.in_edges[block.index()] += 1;
                    c.last_pred[block.index()] = b;
                };
                if let Some(k) = plan {
                    c.value_switches[k].successors().for_each(edge);
                } else {
                    let mut edge = edge;
                    f.for_each_dest(inst, |bc| edge(bc.block));
                }
            }
        }
        for v in &f.values {
            if v.ty == Type::I128 {
                return unsupported("i128 values must be legalized before instruction selection");
            }
        }
        if f.sig.params.iter().any(|p| p.purpose == ArgPurpose::StructReturn) {
            let r = self.new_int();
            self.c.sret = Some(r);
        }

        self.plan_constant_hoisting();

        for k in 0..self.c.order.len() {
            let b = self.c.order[k];
            self.lower_block(b, b == entry)?;
        }
        self.plan_emission(entry);
        Ok(())
    }

    /// Emission order: the function's preferred block order when it has one
    /// (blocks it misses keep their place at the end); each block's
    /// auxiliary blocks stay right after it, except loop-exit edge blocks,
    /// which go to the end.
    fn plan_emission(&mut self, entry: Block) {
        let f = self.f;
        let c = &mut *self.c;
        c.emit_seq.clear();
        c.order_block.extend(c.order.iter().map(|b| b.index() as u32));
        if f.emit_order.is_empty() {
            c.emit_seq.extend(0..c.mblocks.len() as u32);
            return;
        }
        let norder = c.order.len() as u32;
        let mut seen = vec![false; f.blocks.len()];
        let mut ord: Vec<Block> = Vec::with_capacity(c.order.len());
        for &b in f.emit_order.iter().chain(c.order.iter()) {
            if b.index() < seen.len() && !seen[b.index()] && c.mblock_of[b.index()] != NONE {
                seen[b.index()] = true;
                ord.push(b);
            }
        }
        if let Some(k) = ord.iter().position(|&b| b == entry)
            && k != 0
        {
            ord.remove(k);
            ord.insert(0, entry);
        }
        let mut first = vec![NONE; norder as usize];
        for (li, mb) in c.mblocks.iter().enumerate() {
            if mb.id < norder {
                first[mb.id as usize] = li as u32;
            }
        }
        let mut epos = vec![u32::MAX; norder as usize];
        for (k, &b) in ord.iter().enumerate() {
            epos[c.mblock_of[b.index()] as usize] = k as u32;
        }
        let mut deferred: Vec<u32> = Vec::new();
        let cfg = whizzler_ir::analysis::Cfg::compute(f);
        let dt = whizzler_ir::analysis::DomTree::compute(f, &cfg);
        let li = whizzler_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
        c.loop_of.extend(li.block_loop.iter().map(|l| l.unwrap_or(NONE)));
        c.loop_parent.extend(li.loops.iter().map(|l| l.parent.unwrap_or(NONE)));
        let exits = |b: Block, t: Block| match li.block_loop[b.index()] {
            None => false,
            Some(l) => !li.loops[l as usize].blocks.contains(&t),
        };
        for (k, &b) in ord.iter().enumerate() {
            let li = first[c.mblock_of[b.index()] as usize];
            if li == NONE {
                continue;
            }
            c.emit_seq.push(li);
            let mut j = li as usize + 1;
            while j < c.mblocks.len() && c.mblocks[j].id >= norder {
                let mb = &c.mblocks[j];
                let far_forward = mb.end > mb.start
                    && matches!(c.insts[mb.end as usize - 1], MInst::Jump { target } if target < norder && epos[target as usize] != u32::MAX && epos[target as usize] != k as u32 + 1 && exits(b, c.order[target as usize]));
                if far_forward && !f.blocks[b.index()].cold {
                    deferred.push(j as u32);
                } else {
                    c.emit_seq.push(j as u32);
                }
                j += 1;
            }
        }
        c.emit_seq.extend(deferred);
        debug_assert_eq!(c.emit_seq.len(), c.mblocks.len());
    }

    /// Loop-invariant constant hoisting (whizzler-opt leaves constants in
    /// place): every constant defined inside a loop is materialized at the
    /// end of the preheader of the outermost enclosing loop without calls.
    /// Under register pressure the allocator rematerializes them.
    fn plan_constant_hoisting(&mut self) {
        let f = self.f;
        let has_loop = self.c.order.iter().any(|&b| {
            let p = self.c.mblock_of[b.index()];
            f.successors(b).iter().any(|s| self.c.mblock_of[s.index()] <= p)
        });
        if !has_loop {
            return;
        }
        let cfg = whizzler_ir::analysis::Cfg::compute(f);
        let dt = whizzler_ir::analysis::DomTree::compute(f, &cfg);
        let li = whizzler_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
        if li.loops.is_empty() {
            return;
        }
        let has_call: Vec<bool> = li
            .loops
            .iter()
            .map(|lp| {
                lp.blocks.iter().any(|&b| {
                    f.block_insts(b).iter().any(|&i| match f.inst(i) {
                        InstData::Call { .. } | InstData::CallIndirect { .. } => true,
                        InstData::MemOp { args, .. } => f.value_inst_data(args[2]).is_none_or(|d| !matches!(d, InstData::Iconst { .. })),
                        _ => false,
                    })
                })
            })
            .collect();
        for &b in &self.c.order {
            let Some(mut l) = li.block_loop[b.index()] else { continue };
            if has_call[l as usize] {
                continue;
            }
            while let Some(p) = li.loops[l as usize].parent {
                if has_call[p as usize] {
                    break;
                }
                l = p;
            }
            let Some(pre) = dt.idom(li.loops[l as usize].header) else { continue };
            if !self.c.reachable[pre.index()] {
                continue;
            }
            for &inst in f.block_insts(b) {
                // Only constants that cost a register anyway: floats and
                // vectors (integer constants fold into immediates).
                if matches!(f.inst(inst), InstData::Fconst { .. } | InstData::Vconst { .. }) {
                    self.c.hoist_to[inst.index()] = pre.0;
                    self.c.hoisted[pre.index()].push(inst);
                }
            }
        }
    }

    #[inline]
    fn is_hoisted(&self, v: Value) -> bool {
        self.f.value_inst(v).is_some_and(|d| self.c.hoist_to[d.index()] != NONE)
    }

    // ------------------------------------------------------------ helpers

    #[inline]
    fn emit(&mut self, i: MInst) {
        self.c.cur.push(i);
    }

    fn new_vreg(&mut self, class: RegClass) -> Reg {
        let v = VReg(self.c.vreg_class.len() as u32);
        self.c.vreg_class.push(class);
        Reg::vreg(v)
    }
    #[inline]
    fn new_int(&mut self) -> Reg {
        self.new_vreg(RegClass::Int)
    }
    #[inline]
    fn new_float(&mut self) -> Reg {
        self.new_vreg(RegClass::Float)
    }
    #[inline]
    fn new_vec(&mut self) -> Reg {
        self.new_vreg(RegClass::Vector)
    }

    /// A scratch stack slot of the lowering; returns its slot number.
    fn scratch_slot(&mut self, size: u32, align: u32) -> u32 {
        self.c.extra_slots.push((size, align));
        (self.f.slots.len() + self.c.extra_slots.len() - 1) as u32
    }

    #[inline]
    fn value_type(&self, v: Value) -> Type {
        self.f.value_type(v)
    }

    /// The canonical virtual register of `v` (follows trunc aliases).
    fn value_vreg(&mut self, v: Value) -> Reg {
        let mut v = self.f.resolve(v);
        while self.c.alias[v.index()] != NONE {
            v = Value(self.c.alias[v.index()]);
        }
        let e = self.c.vreg_of[v.index()];
        if e != NONE {
            return Reg::vreg(VReg(e));
        }
        let r = self.new_vreg(class_of(self.value_type(v)));
        self.c.vreg_of[v.index()] = r.as_vreg().unwrap().0;
        r
    }

    /// Integer constant value of `v` (bit pattern masked to its type).
    fn iconst(&self, v: Value) -> Option<u64> {
        let v = self.f.resolve(v);
        let ty = self.value_type(v);
        match self.f.value_inst_data(v)? {
            InstData::Iconst { imm, .. } => Some(*imm as u64 & ty.mask()),
            InstData::Unary { op: UnaryOp::Trunc | UnaryOp::NonNull, arg, .. } => self.iconst(*arg).map(|c| c & ty.mask()),
            _ => None,
        }
    }

    /// `v` as a 32-bit immediate of an instruction working on `v`'s type:
    /// sign-extended for 64-bit operations, the (zero-extended) bit pattern
    /// for narrower ones.
    fn imm32_const(&self, v: Value) -> Option<i32> {
        let c = self.iconst(v)?;
        let bits = self.value_type(v).bits();
        if bits == 64 {
            let s = c as i64;
            (s == s as i32 as i64).then_some(s as i32)
        } else {
            Some(c as u32 as i32)
        }
    }

    /// Every scalar constant is one instruction: rematerialized at each use
    /// in its defining block; uses in other blocks share the definition.
    fn is_cheap_const(&self, v: Value) -> bool {
        let v = self.f.resolve(v);
        match self.f.value_inst_data(v) {
            Some(InstData::Iconst { .. }) | Some(InstData::Unary { op: UnaryOp::Trunc, .. }) => self.iconst(v).is_some(),
            Some(InstData::Fconst { .. }) => true,
            _ => false,
        }
    }

    /// `v` in a register at the current point.
    fn value_reg(&mut self, v: Value) -> Reg {
        let v = self.f.resolve(v);
        if self.is_cheap_const(v)
            && !self.is_hoisted(v)
            && self.f.value_inst(v).is_some_and(|d| self.c.inst_block[d.index()] == self.cur_block)
        {
            self.consume(v);
            let ty = self.value_type(v);
            if ty.is_float() {
                let Some(InstData::Fconst { bits, .. }) = self.f.value_inst_data(v).copied() else { unreachable!() };
                let r = self.new_float();
                self.emit(MInst::FConst { sz: float_size(ty), rd: r, bits });
                return r;
            }
            let c = self.iconst(v).unwrap();
            return self.load_const(alu_size(ty), c);
        }
        if let Some(&InstData::StackAddr { slot, offset }) = self.f.value_inst_data(v) {
            self.consume(v);
            let r = self.new_int();
            self.stack_addr(r, slot, offset);
            return r;
        }
        self.value_vreg(v)
    }

    /// Win64 keeps rsp fixed for SEH. Round the address inside an oversized
    /// slot when the requested alignment exceeds the ABI stack alignment.
    fn stack_addr(&mut self, rd: Reg, slot: whizzler_ir::StackSlot, off: i32) {
        let align = self.f.slots[slot.index()].align;
        if !self.c.win64 || align <= 16 {
            self.emit(MInst::StackAddr { rd, slot: slot.0, off });
            return;
        }
        let base = self.new_int();
        self.emit(MInst::StackAddr { rd: base, slot: slot.0, off: (align - 16) as i32 });
        let aligned = if off == 0 { rd } else { self.new_int() };
        self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::Q, flags: false, rd: aligned, rn: base, imm: (align as i32).wrapping_neg() });
        if off != 0 {
            self.emit(MInst::Lea { sz: Sz::Q, rd, mem: AMode::Base { base: aligned, disp: off } });
        }
    }

    #[inline]
    fn consume(&mut self, v: Value) {
        let v = self.f.resolve(v);
        let u = &mut self.c.uses[v.index()];
        *u = u.saturating_sub(1);
    }

    /// If `v` is defined by an instruction that may be folded into `user`
    /// (same block, single use, pure or a load with no intervening side
    /// effect), returns that instruction.
    fn fusable(&self, v: Value, user: Inst) -> Option<Inst> {
        let v = self.f.resolve(v);
        let d = self.f.value_inst(v)?;
        if self.c.inst_block[d.index()] != self.c.inst_block[user.index()] || self.c.uses[v.index()] != 1 {
            return None;
        }
        if self.c.fused[d.index()] || self.c.hoist_to[d.index()] != NONE {
            return None;
        }
        let data = self.f.inst(d);
        match data {
            InstData::Load { flags, .. } => {
                (!flags.contains(MemFlags::VOLATILE) && self.c.inst_color[d.index()] == self.c.inst_color[user.index()]).then_some(d)
            }
            InstData::Overflow { .. } => None,
            _ => data.is_pure().then_some(d),
        }
    }

    fn fuse(&mut self, d: Inst) {
        self.c.fused[d.index()] = true;
        for r in self.f.inst_results(d) {
            self.c.uses[r.index()] = 0;
        }
    }

    /// True if the 64-bit register of `v` is known to hold the zero-extended value.
    fn known_zext(&self, v: Value) -> bool {
        let v = self.f.resolve(v);
        let ty = self.value_type(v);
        match self.f.value_def(v) {
            ValueDef::Result(i, n) => match self.f.inst(i) {
                InstData::Load { ty, .. } => ty.is_int(),
                InstData::Icmp { .. } | InstData::Fcmp { .. } | InstData::VBitmask { .. } => true,
                InstData::Unary { op: UnaryOp::Ctz | UnaryOp::Clz | UnaryOp::Popcnt, .. } => true,
                // Each instruction selecting these i32 operations writes a
                // 32-bit destination and clears its upper half.
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Bor | BinaryOp::Bxor, .. } => ty == Type::I32,
                InstData::Unary { op: UnaryOp::Uext, .. } => true,
                InstData::Iconst { .. } => true,
                InstData::Overflow { .. } => n == 1,
                InstData::AtomicLoad { .. } => true,
                InstData::Binary { op: BinaryOp::Band, args } => {
                    ty.bits() <= 32 && (self.iconst(args[0]).is_some() || self.iconst(args[1]).is_some())
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// `v` (an int) zero- or sign-extended to 32 bits (`wide`: 64 bits).
    fn extend_int(&mut self, v: Value, signed: bool, wide: bool) -> Reg {
        let ty = self.value_type(v);
        let bits = ty.bits();
        let target = if wide { 64 } else { 32 };
        if bits >= target || (!signed && self.known_zext(v)) {
            return self.value_reg(v);
        }
        if let Some(c) = self.iconst(v) {
            let val = if signed { sext_bits(c, bits) as u64 } else { c };
            self.consume(v);
            return self.load_const(if wide { Sz::Q } else { Sz::L }, val);
        }
        let rn = self.value_reg(v);
        let rd = self.new_int();
        self.emit(MInst::Ext { signed, from: native_size(ty), to: if wide && signed { Sz::Q } else { Sz::L }, rd, rn });
        rd
    }
    #[inline]
    fn extend_to_32(&mut self, v: Value, signed: bool) -> Reg {
        self.extend_int(v, signed, false)
    }
    #[inline]
    fn extend_to_64(&mut self, v: Value, signed: bool) -> Reg {
        self.extend_int(v, signed, true)
    }

    fn load_const(&mut self, sz: Sz, value: u64) -> Reg {
        let r = self.new_int();
        let sz = if sz == Sz::Q { Sz::Q } else { Sz::L };
        self.emit(MInst::MovImm { sz, rd: r, value });
        r
    }

    // ------------------------------------------------------------ blocks

    fn mblock(&self, b: Block) -> u32 {
        self.c.mblock_of[b.index()]
    }

    fn new_mblock_id(&mut self) -> u32 {
        let id = self.c.num_mblock_ids;
        self.c.num_mblock_ids += 1;
        id
    }

    /// Target block id for an edge out of a block with several successors:
    /// the real block when no edge block is needed, otherwise a new edge
    /// block holding the argument passing.
    fn edge_target(&mut self, bc: BlockCall) -> u32 {
        self.edge_target_with_force(bc, false)
    }

    fn edge_target_with_force(&mut self, bc: BlockCall, force: bool) -> u32 {
        if !force && bc.args.is_empty() && self.c.in_edges[bc.block.index()] == 1 {
            return self.mblock(bc.block);
        }
        let target = self.mblock(bc.block);
        let id = self.new_mblock_id();
        let saved = std::mem::take(&mut self.c.cur);
        let a0 = self.c.args_pool.len() as u32;
        for k in 0..bc.args.len() {
            let a = self.f.list(bc.args)[k];
            let r = self.value_reg(a);
            self.c.args_pool.push(r.as_vreg().unwrap());
        }
        let a1 = self.c.args_pool.len() as u32;
        self.emit(MInst::Jump { target });
        self.finish_aux_block(id, (a0, a1));
        self.c.cur = saved;
        id
    }

    fn bump_edge_arg_uses(&mut self, bc: BlockCall) {
        for k in 0..bc.args.len() {
            let a = self.f.resolve(self.f.list(bc.args)[k]);
            self.c.uses[a.index()] += 1;
        }
    }

    /// Finishes an auxiliary block whose code is in `cur`.
    fn finish_aux_block(&mut self, id: u32, args: (u32, u32)) {
        let start = self.c.aux_insts.len() as u32;
        let cur = std::mem::take(&mut self.c.cur);
        self.c.aux_insts.extend_from_slice(&cur);
        self.c.cur = cur;
        self.c.cur.clear();
        let end = self.c.aux_insts.len() as u32;
        self.c.aux.push(AuxBlock { id, start, end, args, loc: self.c.cur_loc });
    }

    fn lower_block(&mut self, b: Block, is_entry: bool) -> R<()> {
        let f = self.f;
        self.cur_block = b.0;
        self.c.rev.clear();
        self.c.rev_locs.clear();
        self.c.aux.clear();
        self.c.aux_insts.clear();
        // With debug info every machine instruction has the location of
        // the instruction it was lowered for.
        let dbg = !f.locs.is_empty();
        let mut block_args = (self.c.args_pool.len() as u32, self.c.args_pool.len() as u32);
        let insts = f.block_insts(b);
        if dbg {
            // An instruction without a location (one the optimizer made)
            // has the location of the instruction before it in the block;
            // before the first one that has a location, that one's.
            let locs = &mut self.c.blk_locs;
            locs.clear();
            let mut last = 0;
            locs.extend(insts.iter().map(|i| {
                match f.locs.get(i.index()) {
                    Some(&l) if l != 0 => last = l,
                    _ => {}
                }
                last
            }));
            if let Some(k) = locs.iter().position(|&l| l != 0) {
                let first = locs[k];
                locs[..k].fill(first);
            }
        }
        for (k, &inst) in insts.iter().enumerate().rev() {
            let is_term = k + 1 == insts.len();
            if !is_term {
                if self.c.fused[inst.index()] || self.c.hoist_to[inst.index()] != NONE {
                    continue;
                }
                let d = f.inst(inst);
                let dead = d.is_removable_if_unused() && f.inst_results(inst).all(|r| self.c.uses[r.index()] == 0);
                if dead {
                    let mut ops: SmallVec<[Value; 4]> = SmallVec::new();
                    f.for_each_arg(inst, |v| ops.push(v));
                    for v in ops {
                        self.consume(v);
                    }
                    continue;
                }
            }
            self.c.cur.clear();
            self.cur_pos = k;
            if dbg {
                self.c.cur_loc = self.c.blk_locs[k];
            }
            if is_term {
                block_args = self.lower_terminator(inst)?;
            } else {
                self.lower_inst(inst)?;
            }
            let cur = std::mem::take(&mut self.c.cur);
            self.c.rev.extend(cur.iter().rev());
            self.c.cur = cur;
            if dbg {
                self.c.rev_locs.resize(self.c.rev.len(), self.c.cur_loc);
            }
            if is_term && !self.c.hoisted[b.index()].is_empty() {
                // Constants hoisted into this block go just before its
                // terminator (dead ones are removed by machine DCE).
                self.c.cur.clear();
                let hs = std::mem::take(&mut self.c.hoisted[b.index()]);
                for &h in &hs {
                    let r = f.first_result(h);
                    if self.c.uses[r.index()] > 0 {
                        self.lower_inst(h)?;
                    }
                }
                self.c.hoisted[b.index()] = hs;
                let cur = std::mem::take(&mut self.c.cur);
                self.c.rev.extend(cur.iter().rev());
                self.c.cur = cur;
                if dbg {
                    self.c.rev_locs.resize(self.c.rev.len(), self.c.cur_loc);
                }
            }
        }
        if is_entry {
            self.c.cur.clear();
            self.lower_params()?;
            let cur = std::mem::take(&mut self.c.cur);
            self.c.rev.extend(cur.iter().rev());
            self.c.cur = cur;
            if dbg {
                // (The function's own line.)
                self.c.rev_locs.resize(self.c.rev.len(), 0);
            }
        }
        let start = self.c.insts.len() as u32;
        let rev = std::mem::take(&mut self.c.rev);
        self.c.insts.extend(rev.iter().rev());
        self.c.rev = rev;
        if dbg {
            self.c.inst_locs.extend(self.c.rev_locs.iter().rev());
        }
        let end = self.c.insts.len() as u32;
        let p0 = self.c.params_pool.len() as u32;
        if !is_entry {
            for k in 0..f.block_params(b).len() {
                let p = f.block_params(b)[k];
                let r = self.value_vreg(p);
                self.c.params_pool.push(r.as_vreg().unwrap());
            }
        }
        let p1 = self.c.params_pool.len() as u32;
        let id = self.mblock(b);
        let cold = f.blocks[b.index()].cold;
        self.c.mblocks.push(MBlock { id, start, end, cold, params: (p0, p1), args: block_args });
        for k in 0..self.c.aux.len() {
            let a = &self.c.aux[k];
            let (id, s, e, args, loc) = (a.id, a.start, a.end, a.args, a.loc);
            let start = self.c.insts.len() as u32;
            for i in s..e {
                let mi = self.c.aux_insts[i as usize];
                self.c.insts.push(mi);
            }
            let end = self.c.insts.len() as u32;
            if dbg {
                self.c.inst_locs.resize(end as usize, loc);
            }
            let np = self.c.params_pool.len() as u32;
            self.c.mblocks.push(MBlock { id, start, end, cold, params: (np, np), args });
        }
        Ok(())
    }

    /// Moves incoming arguments into their virtual registers. An `i128`
    /// signature parameter covers two consecutive (lo, hi) block params.
    fn lower_params(&mut self) -> R<()> {
        let f = self.f;
        let abi = classify(&f.sig, &[], self.c.win64)?;
        let win64 = crate::abi::uses_win64(&f.sig, self.c.win64);
        if win64 && let Some(count) = f.sig.variadic_from {
            for (i, &reg) in crate::abi::WIN_ARGS.iter().enumerate().skip(usize::from(count)) {
                self.emit(MInst::Store { op: StoreOp::Q64, rs: preg_to_reg(reg), mem: AMode::InArg { off: 8 * i as i32 } });
            }
        }
        let entry = f.entry_block().unwrap();
        let params = f.block_params(entry);
        let mut pi = 0;
        for (k, loc) in abi.args.iter().copied().enumerate() {
            let (slots, n): ([(ArgLoc, Value); 2], usize) = match loc {
                ArgLoc::RegPair(a, b) => ([(ArgLoc::Reg(a), params[pi]), (ArgLoc::Reg(b), params[pi + 1])], 2),
                ArgLoc::RegStack(a, off) => ([(ArgLoc::Reg(a), params[pi]), (ArgLoc::Stack(off), params[pi + 1])], 2),
                ArgLoc::StackPair(off) => ([(ArgLoc::Stack(off), params[pi]), (ArgLoc::Stack(off + 8), params[pi + 1])], 2),
                l => ([(l, params[pi]), (l, params[pi])], 1),
            };
            pi += n;
            let is_sret = f.sig.params[k].purpose == ArgPurpose::StructReturn;
            for &(l, p) in &slots[..n] {
                let sret = if is_sret { self.c.sret } else { None };
                let used = self.c.uses[p.index()] > 0;
                if !used && sret.is_none() {
                    continue;
                }
                let ty = self.value_type(p);
                let rd = if used { self.value_vreg(p) } else { sret.unwrap() };
                if win64 && ty == Type::V128 {
                    let ptr = match l {
                        ArgLoc::Reg(p) => preg_to_reg(p),
                        ArgLoc::Stack(off) => {
                            let ptr = self.new_int();
                            self.emit(MInst::Load { op: LoadOp::Q64, rd: ptr, mem: AMode::InArg { off: off as i32 } });
                            ptr
                        }
                        _ => unreachable!(),
                    };
                    self.emit(MInst::Load { op: load_op(ty), rd, mem: AMode::Base { base: ptr, disp: 0 } });
                    continue;
                }
                match l {
                    ArgLoc::Reg(preg) => self.emit(copy_inst(ty, rd, Reg::preg(preg))),
                    ArgLoc::StackValue { off, .. } => {
                        self.emit(MInst::Lea { sz: Sz::Q, rd, mem: AMode::InArg { off: off as i32 } });
                    }
                    ArgLoc::Stack(off) => {
                        self.emit(MInst::Load { op: load_op(ty), rd, mem: AMode::InArg { off: off as i32 } });
                    }
                    _ => unreachable!(),
                }
                if let Some(s) = sret
                    && s != rd
                {
                    self.emit(MInst::Mov { rd: s, rm: rd });
                }
            }
        }
        if pi != params.len() {
            return Err(CodegenError::Invalid("entry block params do not match the signature".into()));
        }
        Ok(())
    }

    // ------------------------------------------------------- terminators

    /// Lowers a terminator; returns the block-argument range of the block.
    fn lower_terminator(&mut self, inst: Inst) -> R<(u32, u32)> {
        let f = self.f;
        let none = (self.c.args_pool.len() as u32, self.c.args_pool.len() as u32);
        match *f.inst(inst) {
            InstData::Jump { dest } => {
                let target = self.mblock(dest.block);
                // Sink single-use pure computations feeding only the jump
                // (e.g. `i + 1`) to just before it.
                for k in 0..dest.args.len() {
                    let a = f.list(dest.args)[k];
                    if let Some(d) = self.fusable(a, inst)
                        && f.num_results(d) == 1
                        && self.c.inst_color[d.index()] == self.c.inst_color[inst.index()]
                        && !matches!(f.inst(d), InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. })
                    {
                        self.c.fused[d.index()] = true;
                        self.lower_inst(d)?;
                    }
                }
                let a0 = self.c.args_pool.len() as u32;
                for k in 0..dest.args.len() {
                    let a = f.list(dest.args)[k];
                    let r = self.value_reg(a);
                    self.c.args_pool.push(r.as_vreg().unwrap());
                }
                let a1 = self.c.args_pool.len() as u32;
                self.emit(MInst::Jump { target });
                Ok((a0, a1))
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                let t = self.edge_target(then_dest);
                let e = self.edge_target(else_dest);
                let cc = self.lower_cond(cond, inst);
                self.emit(MInst::CondBr { cc, taken: t, not_taken: e });
                Ok(none)
            }
            InstData::Switch { arg, table } => {
                if let Some(k) = self.c.value_switches.iter().position(|p| p.inst == inst) {
                    return self.lower_value_switch(k);
                }
                self.lower_switch(arg, table);
                Ok(none)
            }
            InstData::Return { args } => {
                if let Some(call) = self.tail_call_candidate(inst, args) {
                    self.c.tail_call = Some(call);
                    return Ok(none);
                }
                let args: SmallVec<[_; 4]> = f.list(args).iter().map(|&v| RetArg::Value(v)).collect();
                self.emit_return(&args)?;
                Ok(none)
            }
            InstData::Trap { code } => {
                // `call @panic; trap`: the trap only marks the end of the
                // block.
                let insts = f.block_insts(Block::new(self.cur_block as usize));
                let after_noreturn = self.decls.no_trap_after_noreturn
                    && code.0 < whizzler_ir::TRAP_BRK_IMM
                    && insts.len() >= 2
                    && self.never_returns(insts[insts.len() - 2], code.0 == 1);
                self.emit(MInst::Trap { code: code.0, after_noreturn });
                Ok(none)
            }
            InstData::Invoke { normal, unwind, catch } => {
                let b = Block::new(self.cur_block as usize);
                let call = f.invoking_call(b).filter(|&c| match *f.inst(c) {
                    InstData::Call { callee, .. } => {
                        whizzler_codegen::legalize::func_id_libcall(callee).is_none() && {
                            let name = &self.decls.func(callee).name;
                            !name.starts_with("__whizzler_is_constant") && !name.starts_with(crate::X86_INTRINSIC_PREFIX)
                        }
                    }
                    _ => true,
                });
                if !unwind.args.is_empty() || self.c.in_edges[unwind.block.index()] != 1 || call.is_none() {
                    return Err(CodegenError::Invalid("unwind edge is not split (whizzler_ir::unwind::split_unwind_edges)".into()));
                }
                let call = call.unwrap();
                let pad = self.mblock(unwind.block);
                // The normal edge gets a block of its own: the call ends
                // this one, so the allocator's view of the unwind edge is
                // the state right after the call.
                let target = self.mblock(normal.block);
                let id = self.new_mblock_id();
                let saved = std::mem::take(&mut self.c.cur);
                let sig = match *f.inst(call) {
                    InstData::Call { callee, .. } => &self.decls.func(callee).sig,
                    InstData::CallIndirect { sig, .. } => &f.sigs[sig.index()],
                    _ => unreachable!(),
                };
                let rets = self.ret_regs(&classify(sig, &[], self.c.win64)?)?;
                self.emit_call_results(call, &rets);
                let a0 = self.c.args_pool.len() as u32;
                for k in 0..normal.args.len() {
                    let a = f.list(normal.args)[k];
                    let r = self.value_reg(a);
                    self.c.args_pool.push(r.as_vreg().unwrap());
                }
                let a1 = self.c.args_pool.len() as u32;
                self.emit(MInst::Jump { target });
                self.finish_aux_block(id, (a0, a1));
                self.c.cur = saved;
                self.c.invoke_call = Some(call);
                // The normal edge of a call that only unwinds leads to
                // the trap that says so.
                let to_unreachable = normal.args.is_empty() && matches!(*f.block_insts(normal.block), [t] if matches!(*f.inst(t), InstData::Trap { code } if code.0 == 1));
                let noreturn = self.decls.no_trap_after_noreturn && self.never_returns(call, to_unreachable);
                self.emit(MInst::Invoke { normal: id, pad, catch, noreturn });
                Ok(none)
            }
            _ => Err(CodegenError::Invalid("block does not end in a terminator".into())),
        }
    }

    /// Moves the results into their ABI registers and returns.
    fn emit_return(&mut self, vals: &[RetArg]) -> R<()> {
        let f = self.f;
        let abi = classify(&f.sig, &[], self.c.win64)?;
        let mut uses = PRegSet::EMPTY;
        let mut moves: SmallVec<[(Reg, Reg, Type); 4]> = SmallVec::new();
        let mut vi = 0;
        for (k, loc) in abi.rets.iter().copied().enumerate() {
            let regs: SmallVec<[PReg; 2]> = match loc {
                ArgLoc::Reg(p) => smallvec::smallvec![p],
                ArgLoc::RegPair(a, b) => smallvec::smallvec![a, b],
                _ => return unsupported("stack return value"),
            };
            for p in regs {
                let arg = vals[vi];
                vi += 1;
                let ty = match arg {
                    RetArg::Value(v) => self.value_type(v),
                    RetArg::Reg(_, ty) => ty,
                };
                let ext = f.sig.returns[k].ext;
                let narrow = ty.is_int() && ty.bits() < 32 && ext != ArgExt::None;
                let signed = ext == ArgExt::Sext;
                let r = match arg {
                    RetArg::Value(v) if narrow => self.extend_to_32(v, signed),
                    RetArg::Value(v) => self.value_reg(v),
                    RetArg::Reg(rn, _) if narrow => {
                        let rd = self.new_int();
                        self.emit(MInst::Ext { signed, from: native_size(ty), to: Sz::L, rd, rn });
                        rd
                    }
                    RetArg::Reg(r, _) => r,
                };
                moves.push((Reg::preg(p), r, ty));
                uses.insert(p);
            }
        }
        if let Some(s) = self.c.sret
            && !uses.contains(RAX)
        {
            moves.push((preg_to_reg(RAX), s, Type::I64));
            uses.insert(RAX);
        }
        for (p, r, ty) in moves {
            self.emit(copy_inst(ty, p, r));
        }
        let info = self.push_call_info(CallInfo { uses, ..Default::default() });
        self.emit(MInst::Ret { info });
        Ok(())
    }

    /// The direct call right before `ret` if it can become a tail call. A
    /// function with a struct-return pointer hands `rax` that pointer back:
    /// so does a callee it passes the pointer on to as the callee's own.
    fn tail_call_candidate(&self, ret: Inst, ret_args: ValueList) -> Option<Inst> {
        let f = self.f;
        if self.c.has_stack_addr || crate::no_tail_calls() {
            return None;
        }
        let insts = f.block_insts(Block::new(self.cur_block as usize));
        let k = insts.iter().position(|&i| i == ret)?;
        let call = *insts.get(k.checked_sub(1)?)?;
        if !self.c.hoisted[self.cur_block as usize].is_empty() {
            return None;
        }
        let InstData::Call { callee, args } = *f.inst(call) else { return None };
        let lib_sig;
        let sig = match whizzler_codegen::legalize::func_id_libcall(callee) {
            Some(lc) => {
                lib_sig = whizzler_codegen::legalize::libcall_signature(lc);
                // The Win64 wide runtime adapter needs temporaries in this frame.
                if self.c.win64 && lib_sig.params.iter().chain(&lib_sig.returns).any(|p| p.ty == Type::I128) {
                    return None;
                }
                &lib_sig
            }
            None => {
                let name = &self.decls.func(callee).name;
                if name.starts_with("__whizzler_is_constant") || name.starts_with(crate::X86_INTRINSIC_PREFIX) {
                    return None;
                }
                &self.decls.func(callee).sig
            }
        };
        // A Win64 void wrapper may discard a scalar return in a volatile
        // register. Both functions must still agree on hidden sret operands.
        let win64 = crate::abi::uses_win64(sig, self.c.win64);
        if win64 != crate::abi::uses_win64(&f.sig, self.c.win64) {
            return None;
        }
        let discarded = win64 && f.sig.returns.is_empty() && self.c.sret.is_none()
            && sig.params.iter().all(|p| p.purpose != ArgPurpose::StructReturn)
            && sig.returns.len() == 1 && sig.returns[0].ty.is_int() && sig.returns[0].ty.bits() <= 64;
        if sig.variadic_from.is_some() || (!discarded && sig.returns != f.sig.returns) {
            return None;
        }
        let results: SmallVec<[Value; 2]> = f.inst_results(call).collect();
        if !discarded && f.list(ret_args) != &results[..] {
            return None;
        }
        let nflat: usize = sig.params.iter().map(|p| if p.ty == Type::I128 { 2 } else { 1 }).sum();
        if nflat != f.list(args).len() {
            return None;
        }
        if self.c.sret.is_some() {
            let at = |sig: &Signature| {
                let k = sig.params.iter().position(|p| p.purpose == ArgPurpose::StructReturn)?;
                Some(sig.params[..k].iter().map(|p| if p.ty == Type::I128 { 2 } else { 1 }).sum::<usize>())
            };
            let (own, theirs) = (at(&f.sig)?, at(sig)?);
            if f.resolve(f.list(args)[theirs]) != f.block_params(f.entry_block()?)[own] {
                return None;
            }
        }
        let abi = classify(sig, &[], self.c.win64).ok()?;
        let in_regs = |l: &ArgLoc| matches!(l, ArgLoc::Reg(_) | ArgLoc::RegPair(..));
        // A Win64 tail call inherits the caller's 32-byte home area. A vector
        // argument would point into a temporary in the departing frame.
        let home_size = if win64 { 32 } else { 0 };
        if win64 && sig.params.iter().any(|p| p.ty == Type::V128) {
            return None;
        }
        (abi.stack_size == home_size && abi.args.iter().all(in_regs) && abi.rets.iter().all(in_regs)).then_some(call)
    }

    fn push_call_info(&mut self, ci: CallInfo) -> u32 {
        self.c.call_infos.push(ci);
        if !self.f.locs.is_empty() {
            self.c.call_locs.resize(self.c.call_infos.len(), 0);
            *self.c.call_locs.last_mut().unwrap() = self.c.cur_loc;
        }
        (self.c.call_infos.len() - 1) as u32
    }

    /// Lowers the branch condition `cond` (an integer, nonzero = true).
    fn lower_cond(&mut self, cond: Value, user: Inst) -> Cc {
        if let Some(c) = self.fuse_overflow_flag(cond, user) {
            return c;
        }
        self.cond_flags(cond, user)
    }

    /// `brif (overflow flag)`: compute the overflow op at the branch and
    /// branch on the flags directly, when the op's value result is not used
    /// between the op and the branch.
    fn fuse_overflow_flag(&mut self, cond: Value, user: Inst) -> Option<Cc> {
        let f = self.f;
        let cond = f.resolve(cond);
        let ValueDef::Result(d, 1) = f.value_def(cond) else { return None };
        let InstData::Overflow { op, args } = *f.inst(d) else { return None };
        if self.c.inst_block[d.index()] != self.c.inst_block[user.index()] || self.c.uses[cond.index()] != 1 || self.c.fused[d.index()] {
            return None;
        }
        let val = f.result(d, 0);
        let insts = f.block_insts(Block(self.c.inst_block[d.index()]));
        let pos = insts.iter().position(|&i| i == d)?;
        let mut used_between = false;
        for &i in &insts[pos + 1..] {
            if i == user {
                break;
            }
            f.for_each_arg(i, |v| used_between |= f.resolve(v) == val);
            if used_between {
                return None;
            }
        }
        self.c.fused[d.index()] = true;
        self.c.uses[cond.index()] = 0;
        Some(self.emit_overflow(d, op, args[0], args[1]))
    }

    /// Set flags for a nonzero bitwise AND. A wide single-bit mask fits in
    /// BT's imm8 even when the mask itself would need a MOVABS.
    fn masked_nonzero(&mut self, args: [Value; 2], mask: Inst, at: Inst) -> Cc {
        let (x, m) = if self.iconst(args[0]).is_some() { (args[1], args[0]) } else { (args[0], args[1]) };
        let ty = self.value_type(x);
        if let Some(bits) = self.iconst(m) {
            let test = if bits <= 255 {
                Some((Sz::B, bits as i32))
            } else if bits <= u64::from(u32::MAX) && ty.bits() >= 32 {
                Some((Sz::L, bits as i32))
            } else {
                self.imm32_const(m).map(|imm| (native_size(ty), imm))
            };
            if let Some((sz, imm)) = test
                && self.c.inst_color[mask.index()] == self.c.inst_color[at.index()]
                && let Some(mem) = self.mem_operand(x, mask, ty)
            {
                self.consume(m);
                self.emit(MInst::TestMemImm { sz, mem, imm });
                return Cc::Ne;
            }
            if bits.is_power_of_two() && bits > 255 {
                self.consume(m);
                let rn = self.value_reg(x);
                let bit = bits.trailing_zeros() as u8;
                if matches!(bit, 15 | 31 | 63) {
                    self.emit(MInst::Test { sz: Sz::from_bits(u32::from(bit) + 1), rn, rm: rn });
                    return Cc::S;
                }
                self.emit(MInst::BtImm { rn, bit });
                return Cc::B;
            }
            if let Some((sz, imm)) = test {
                self.consume(m);
                let rn = self.value_reg(x);
                self.emit(MInst::TestImm { sz, rn, imm });
                return Cc::Ne;
            }
        }
        // Both are read where the flags are set, perhaps after the mask.
        if self.c.inst_color[mask.index()] == self.c.inst_color[at.index()] {
            for (reg, loaded) in [(x, m), (m, x)] {
                if self.fusable(loaded, mask).is_some_and(|d| matches!(self.f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty)) {
                    let rn = self.value_reg(reg);
                    let mem = self.mem_operand(loaded, mask, ty).unwrap();
                    self.emit(MInst::TestMem { sz: native_size(ty), rn, mem });
                    return Cc::Ne;
                }
            }
        }
        let rn = self.value_reg(x);
        let rm = self.value_reg(m);
        self.emit(MInst::Test { sz: native_size(ty), rn, rm });
        Cc::Ne
    }

    /// Test the flags of a locked update when the old value is consumed
    /// only by its adjacent comparison (Arc clone and last-reference drop).
    fn atomic_cmp_flags(&mut self, cc: IntCC, old: Value, rhs: Value, cmp: Inst) -> Option<Cc> {
        let f = self.f;
        let old = f.resolve(old);
        let d = f.value_inst(old)?;
        let InstData::AtomicRmw { op, addr, value, ty, .. } = *f.inst(d) else { return None };
        if self.c.uses[old.index()] != 1 || self.c.fused[d.index()] {
            return None;
        }
        let imm = self.imm32_const(value)?;
        let k = self.iconst(rhs)?;
        let sign = 1u64 << (ty.bits() - 1);
        let (op, flags) = match op {
            // old - k is zero exactly when old == k.
            AtomicRmwOp::Sub if k == self.iconst(value)? && matches!(cc, IntCC::Eq | IntCC::Ne) => (AluOp::Sub, int_cond_code(cc)),
            // INC's signed LE means old + 1 <= 0. SF xor OF makes this
            // true exactly for negative old values, including wraparound.
            AtomicRmwOp::Add if imm == 1 => (AluOp::Add, match (cc, k) {
                (IntCC::Ugt, n) if n == sign - 1 => Cc::Le,
                (IntCC::Ule, n) if n == sign - 1 => Cc::G,
                (IntCC::Slt, 0) => Cc::Le,
                (IntCC::Sge, 0) => Cc::G,
                _ => return None,
            }),
            _ => return None,
        };
        // Sinking an RMW across even a plain load can change its value.
        let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
        if preceding.iter().rev().find(|&&i| i != cmp && !matches!(f.inst(i), InstData::Iconst { .. })) != Some(&d) {
            return None;
        }
        self.fuse(d);
        self.consume(rhs);
        self.consume(value);
        let mem = self.amode(addr, 0, d);
        self.emit(MInst::AluMemImm { sz: native_size(ty), op, mem, imm, locked: true });
        Some(flags)
    }

    /// An unsigned comparison with the bound next to the sign bit only
    /// reads that bit: `x >u MAX` and `x >=u MIN` (the signed extremes) are
    /// `x <s 0`, `x <=u MAX` and `x <u MIN` are `x >=s 0`. Returns the
    /// condition to read after `test x, x`.
    fn sign_bit_test(&self, cc: IntCC, bound: Value) -> Option<Cc> {
        let bits = self.value_type(bound).bits();
        if !matches!(bits, 8 | 16 | 32 | 64) {
            return None;
        }
        let k = self.iconst(bound)?;
        let min = 1u64 << (bits - 1);
        let k = if bits == 64 { k } else { k & ((1u64 << bits) - 1) };
        match cc {
            IntCC::Ugt if k == min - 1 => Some(Cc::S),
            IntCC::Uge if k == min => Some(Cc::S),
            IntCC::Ule if k == min - 1 => Some(Cc::Ns),
            IntCC::Ult if k == min => Some(Cc::Ns),
            _ => None,
        }
    }

    /// Emits a flag-setting comparison for `a cc b`; returns the condition.
    fn emit_icmp(&mut self, cc: IntCC, a: Value, b: Value, user: Option<Inst>, at: Inst) -> Cc {
        let same_color = |me: &Self, d: Inst| me.c.inst_color[d.index()] == me.c.inst_color[at.index()];
        let ty = self.value_type(a);
        let sz = native_size(ty);
        let (mut a, mut b, mut cc) = (a, b, cc);
        if self.iconst(a).is_some() && self.iconst(b).is_none() {
            std::mem::swap(&mut a, &mut b);
            cc = cc.swap();
        }
        if let Some(cmp) = user && let Some(flags) = self.atomic_cmp_flags(cc, a, b, cmp) {
            return flags;
        }
        // (x & y) ==/!= 0: test
        if matches!(cc, IntCC::Eq | IntCC::Ne)
            && self.iconst(b) == Some(0)
            && let Some(u) = user
            && let Some(d) = self.fusable(a, u)
            && let InstData::Binary { op: BinaryOp::Band, args } = *self.f.inst(d)
        {
            self.fuse(d);
            self.consume(b);
            let set = self.masked_nonzero(args, d, at);
            return if cc == IntCC::Eq { set.invert() } else { set };
        }
        if let Some(imm) = self.imm32_const(b) {
            self.consume(b);
            // cmp [mem], imm
            if let Some(u) = user
                && let Some(d) = self.fusable(a, u)
                && let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d)
                && lty == ty
                && same_color(self, d)
            {
                self.fuse(d);
                let mem = self.amode(addr, offset as i64, d);
                self.emit(MInst::CmpMemImm { sz, mem, imm });
                return int_cond_code(cc);
            }
            let rn = self.value_reg(a);
            if imm == 0 {
                self.emit(MInst::Test { sz, rn, rm: rn });
                return match cc {
                    IntCC::Slt => Cc::S,
                    IntCC::Sge => Cc::Ns,
                    _ => int_cond_code(cc),
                };
            }
            if let Some(sign) = self.sign_bit_test(cc, b) {
                self.emit(MInst::Test { sz, rn, rm: rn });
                return sign;
            }
            self.emit(MInst::CmpImm { sz, rn, imm });
            return int_cond_code(cc);
        }
        // A 64-bit bound next to the sign bit has no immediate form:
        // `movabs r, i64::MAX; cmp x, r; ja` is `test x, x; js`.
        if let Some(sign) = self.sign_bit_test(cc, b) {
            self.consume(b);
            let rn = self.value_reg(a);
            self.emit(MInst::Test { sz, rn, rm: rn });
            return sign;
        }
        // Either input can use the memory operand. Reverse the condition
        // when the left input is loaded so flags retain their IR meaning.
        if let Some(u) = user {
            for (reg, loaded, condition) in [(a, b, cc), (b, a, cc.swap())] {
                if let Some(d) = self.fusable(loaded, u)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d)
                    && lty == ty
                    && same_color(self, d)
                {
                    let rn = self.value_reg(reg);
                    self.fuse(d);
                    let mem = self.amode(addr, offset as i64, d);
                    self.emit(MInst::CmpMem { sz, rn, mem });
                    return int_cond_code(condition);
                }
            }
        }
        let rn = self.value_reg(a);
        let rm = self.value_reg(b);
        self.emit(MInst::Cmp { sz, rn, rm });
        int_cond_code(cc)
    }

    /// `ucomis` for `a cc b`; returns the condition.
    fn emit_fcmp(&mut self, cc: FloatCC, a: Value, b: Value) -> Cc {
        let sz = float_size(self.value_type(a));
        let ra = self.value_reg(a);
        let rb = self.value_reg(b);
        let (rn, rm, c) = match cc {
            FloatCC::Eq => (ra, rb, Cc::FEq),
            FloatCC::Ne => (ra, rb, Cc::FNe),
            FloatCC::Gt => (ra, rb, Cc::A),
            FloatCC::Ge => (ra, rb, Cc::Ae),
            FloatCC::Lt => (rb, ra, Cc::A),
            FloatCC::Le => (rb, ra, Cc::Ae),
            FloatCC::Ord => (ra, rb, Cc::Np),
            FloatCC::Uno => (ra, rb, Cc::P),
        };
        self.emit(MInst::FCmp { sz, rn, rm });
        c
    }

    /// Sets flags for a select/branch condition value; returns the condition
    /// that is true when `cond` is nonzero.
    fn cond_flags(&mut self, cond: Value, user: Inst) -> Cc {
        if let Some(d) = self.fusable(cond, user) {
            match *self.f.inst(d) {
                InstData::Icmp { cc, args } => {
                    self.fuse(d);
                    return self.emit_icmp(cc, args[0], args[1], Some(d), user);
                }
                InstData::Fcmp { cc, args } => {
                    self.fuse(d);
                    return self.emit_fcmp(cc, args[0], args[1]);
                }
                InstData::Binary { op: BinaryOp::Band, args } => {
                    self.fuse(d);
                    return self.masked_nonzero(args, d, user);
                }
                _ => {}
            }
        }
        // A compare in this block with other uses: compare again here rather
        // than test its 0/1 value.
        let cv = self.f.resolve(cond);
        if let Some(d) = self.f.value_inst(cv)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
        {
            match *self.f.inst(d) {
                InstData::Icmp { cc, args } if self.value_type(args[0]).bits() <= 64 => {
                    for a in args {
                        let a = self.f.resolve(a);
                        self.c.uses[a.index()] += 1;
                    }
                    self.consume(cond);
                    return self.emit_icmp(cc, args[0], args[1], None, user);
                }
                InstData::Fcmp { cc, args } => {
                    for a in args {
                        let a = self.f.resolve(a);
                        self.c.uses[a.index()] += 1;
                    }
                    self.consume(cond);
                    return self.emit_fcmp(cc, args[0], args[1]);
                }
                _ => {}
            }
        }
        let sz = native_size(self.value_type(cond));
        let r = self.value_reg(cond);
        self.emit(MInst::Test { sz, rn: r, rm: r });
        Cc::Ne
    }

    /// Does the call `inst` never return to the code after it? A
    /// `noreturn` callee; or any call that `trap 1` follows
    /// (`before_unreachable`) in a module where that trap marks a point the
    /// program never reaches ([`ModuleDecls::unreachable_traps`]). With
    /// unwinding, that is the only way to tell: a function that panics may
    /// unwind into its caller's landing pads and is not `noreturn`.
    fn never_returns(&self, inst: Inst, before_unreachable: bool) -> bool {
        match *self.f.inst(inst) {
            InstData::Call { callee, .. } => {
                whizzler_codegen::legalize::func_id_libcall(callee).map_or_else(|| self.decls.func(callee).noreturn, |lc| lc.noreturn())
                    || (before_unreachable && self.decls.unreachable_traps)
            }
            InstData::CallIndirect { .. } => before_unreachable && self.decls.unreachable_traps,
            _ => false,
        }
    }
}

/// Loop rotation by block placement: for a loop `H: brif c, body, exit;
/// ...; L: jump H` laid out header-first, move `H` right after its last
/// latch `L`. The latch then falls through into the header test.
fn rotate_loops(f: &Function, order: &mut Vec<Block>, scratch: &mut Vec<Block>) {
    let n = f.blocks.len();
    if order.len() < 3 {
        return;
    }
    let mut pos = vec![u32::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        pos[b.index()] = i as u32;
    }
    let mut move_after = vec![u32::MAX; n];
    let mut any = false;
    for (li, &l) in order.iter().enumerate() {
        let Some(t) = f.terminator(l) else { continue };
        let InstData::Jump { dest } = *f.inst(t) else { continue };
        let h = dest.block;
        let hp = pos[h.index()];
        if hp == 0 || hp >= li as u32 || f.blocks[h.index()].cold {
            continue;
        }
        let Some(ht) = f.terminator(h) else { continue };
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { continue };
        let next = order[hp as usize + 1];
        if then_dest.block != next && else_dest.block != next {
            continue;
        }
        if f.block_insts(h).len() > 8 {
            continue;
        }
        let m = &mut move_after[h.index()];
        if *m == u32::MAX || *m < li as u32 {
            *m = li as u32;
            any = true;
        }
    }
    if !any {
        return;
    }
    scratch.clear();
    let mut at: Vec<(u32, Block)> = Vec::new();
    for &b in order.iter() {
        let m = move_after[b.index()];
        if m != u32::MAX {
            at.push((m, b));
        }
    }
    at.sort_by_key(|x| std::cmp::Reverse(x.0));
    for (i, &b) in order.iter().enumerate() {
        if move_after[b.index()] == u32::MAX {
            scratch.push(b);
        }
        while let Some(&(m, h)) = at.last() {
            if m as usize != i {
                break;
            }
            scratch.push(h);
            at.pop();
        }
    }
    std::mem::swap(order, scratch);
}
