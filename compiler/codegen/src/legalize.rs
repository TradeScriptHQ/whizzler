//! Target-independent IR legalization: splitting `i128` into 64-bit halves.
//!
//! [`legalize_i128`] rebuilds a function so that no value has type `i128`:
//! every `i128` value becomes a `(lo, hi)` pair of `i64` values. The result
//! is an *internal* form consumed by instruction selection, with two
//! conventions the verifier does not know about:
//!
//! * Signatures (the function's own, callees', `call_indirect` sigs) keep
//!   their `i128` params/returns. Each `i128` corresponds to two consecutive
//!   `i64` values (lo first) in entry-block params, call arguments, call
//!   results and `return` operands. The ISA's ABI code expands them
//!   (register pairs / 16-byte stack slots).
//! * Runtime-library calls (`__udivti3`, `__floattidf`, ...) are `call`s to
//!   a reserved [`FuncId`] (see [`libcall_func_id`]); the ISA resolves them
//!   with [`func_id_libcall`] and [`libcall_signature`].
//! * `bitcast` between `v128` and `i128`:
//!   - `v128 -> i128` becomes `Unary { op: Bitcast, ty: i64, arg: v }` with
//!     **two** `i64` results `(lo, hi)` (see [`is_v128_split`]);
//!   - `i128 -> v128` becomes `Binary { op: Bor, args: [lo, hi] }` with a
//!     `v128` result: the vector whose low 64 bits are `lo` and high 64 bits
//!     `hi` (see [`is_v128_concat`]).
//!
//! Supported: constants, add/sub/mul, bitwise ops, shifts and rotates by any
//! amount, compares, select, load/store, sext/uext/trunc, clz/ctz/popcnt/
//! bswap/bitrev, neg/not, div/rem (libcalls), int<->float conversions,
//! add/sub overflow ops, mulhi (signed/unsigned), branches/
//! switches on i128, block params, calls and returns, multiply with
//! overflow, bitcasts to/from v128. Unsupported (clear error): atomics,
//! variadic i128 arguments.

use smallvec::SmallVec;

use whizzler_ir::analysis::{Cfg, reverse_postorder};
use whizzler_ir::*;

use crate::isa::{CodegenError, LibCall};

/// Reusable scratch for the legalizer.
#[derive(Default)]
pub struct LegalizeScratch {
    map: Vec<(Value, Value)>,
}

const LIBCALLS: &[LibCall] = &[
    LibCall::Memcpy,
    LibCall::Memmove,
    LibCall::Memset,
    LibCall::Udivti3,
    LibCall::Divti3,
    LibCall::Umodti3,
    LibCall::Modti3,
    LibCall::FixDfTi,
    LibCall::FixUnsDfTi,
    LibCall::FixSfTi,
    LibCall::FixUnsSfTi,
    LibCall::FloatTiDf,
    LibCall::FloatUnTiDf,
    LibCall::FloatTiSf,
    LibCall::FloatUnTiSf,
    // Stack protector (see `stack_protect`): the guard-load pseudo-call
    // and the failure handlers.
    LibCall::StackChkGuard,
    LibCall::StackChkFail,
    LibCall::SecurityCheckCookie,
];

/// The reserved function id standing for a runtime-library call.
pub fn libcall_func_id(lc: LibCall) -> FuncId {
    let k = LIBCALLS.iter().position(|&l| l == lc).unwrap();
    FuncId(u32::MAX - 1 - k as u32)
}

/// Inverse of [`libcall_func_id`].
pub fn func_id_libcall(id: FuncId) -> Option<LibCall> {
    let k = (u32::MAX - 1).checked_sub(id.0)? as usize;
    LIBCALLS.get(k).copied()
}

/// C signature of a runtime-library function.
pub fn libcall_signature(lc: LibCall) -> Signature {
    use Type::*;
    match lc {
        LibCall::Memcpy | LibCall::Memmove => Signature::new(&[I64, I64, I64], &[I64]),
        LibCall::Memset => Signature::new(&[I64, I32, I64], &[I64]),
        LibCall::Udivti3 | LibCall::Divti3 | LibCall::Umodti3 | LibCall::Modti3 => Signature::new(&[I128, I128], &[I128]),
        LibCall::FixDfTi | LibCall::FixUnsDfTi => Signature::new(&[F64], &[I128]),
        LibCall::FixSfTi | LibCall::FixUnsSfTi => Signature::new(&[F32], &[I128]),
        LibCall::FloatTiDf | LibCall::FloatUnTiDf => Signature::new(&[I128], &[F64]),
        LibCall::FloatTiSf | LibCall::FloatUnTiSf => Signature::new(&[I128], &[F32]),
        // A variable or probe helper, never called through the legalizer.
        LibCall::WinTlsIndex | LibCall::WinChkstk | LibCall::WinChkstkMsvc => Signature::default(),
        // Called by the TLS code sequence only.
        LibCall::TlsGetAddr => Signature::new(&[I64], &[I64]),
        // The guard-load pseudo-call (`stack_protect::GUARD_CALL`).
        LibCall::StackChkGuard => Signature::new(&[], &[I64]),
        LibCall::StackChkFail => Signature::new(&[], &[]),
        LibCall::SecurityCheckCookie => Signature::new(&[I64], &[]),
        LibCall::SecurityCookie => Signature::default(),
    }
}

/// Is `inst` (of a legalized function) the split of a `v128` into its
/// `(lo, hi)` `i64` halves?
pub fn is_v128_split(f: &Function, inst: Inst) -> bool {
    matches!(*f.inst(inst), InstData::Unary { op: UnaryOp::Bitcast, arg, .. } if f.value_type(f.resolve(arg)) == Type::V128)
        && f.num_results(inst) == 2
}

/// Is `inst` (of a legalized function) the concatenation of two `i64`
/// halves `(lo, hi)` into a `v128`?
pub fn is_v128_concat(f: &Function, inst: Inst) -> bool {
    matches!(*f.inst(inst), InstData::Binary { op: BinaryOp::Bor, .. })
        && f.num_results(inst) == 1
        && f.value_type(f.first_result(inst)) == Type::V128
}

/// Returns `Some(new function)` if `f` uses `i128` and had to be rewritten,
/// `None` if it is already legal.
pub fn legalize_i128(f: &Function, decls: &ModuleDecls, s: &mut LegalizeScratch) -> Result<Option<Function>, CodegenError> {
    let uses_i128 = f.values.iter().any(|v| v.ty == Type::I128);
    if !uses_i128 {
        return Ok(None);
    }
    let mut l = Legalizer { old: f, decls, new: Function::with_meta_from(f), map: std::mem::take(&mut s.map), cur_loc: 0 };
    let r = l.run();
    s.map = std::mem::take(&mut l.map);
    r.map(|()| Some(l.new)).map_err(|e| CodegenError::Unsupported(format!("{}: {e}", f.name)))
}

struct Legalizer<'a> {
    old: &'a Function,
    decls: &'a ModuleDecls,
    new: Function,
    /// old value -> (new value, INVALID) or (lo, hi) for i128.
    map: Vec<(Value, Value)>,
    /// Source location of the instruction currently being legalized.
    cur_loc: u64,
}

type R<T> = Result<T, String>;

impl Legalizer<'_> {
    fn run(&mut self) -> R<()> {
        let old = self.old;
        self.map.clear();
        self.map.resize(old.values.len(), (Value::INVALID, Value::INVALID));
        self.new.slots = old.slots.clone();
        self.new.sigs = old.sigs.clone();
        // Same block numbering and layout.
        for _ in 0..old.blocks.len() {
            self.new.create_block();
        }
        self.new.layout = old.layout.clone();
        // The preferred emission order too: without it the backend emits
        // the blocks in `layout` order with every edge block inline (blocks
        // added below are not in it; they are emitted last, where `layout`
        // has them).
        self.new.emit_order = old.emit_order.clone();
        for (bi, bd) in old.blocks.iter().enumerate() {
            let b = Block::new(bi);
            self.new.blocks[bi].cold = bd.cold;
            for &p in &bd.params {
                let ty = old.value_type(p);
                if ty == Type::I128 {
                    let lo = self.new.append_block_param(b, Type::I64);
                    let hi = self.new.append_block_param(b, Type::I64);
                    self.map[p.index()] = (lo, hi);
                } else {
                    let n = self.new.append_block_param(b, ty);
                    self.map[p.index()] = (n, Value::INVALID);
                }
            }
        }
        let cfg = Cfg::compute(old);
        let rpo = reverse_postorder(old, &cfg);
        for &b in &rpo {
            for &inst in old.block_insts(b) {
                self.cur_loc = old.loc(inst);
                self.inst(b, inst)?;
            }
        }
        self.cur_loc = 0;
        Ok(())
    }

    // -------------------------------------------------------- helpers

    fn mapped_value(&self, v: Value) -> Value {
        let m = self.map[self.old.resolve(v).index()];
        debug_assert!(m.0.is_valid(), "unmapped value {v}");
        m.0
    }
    fn pair(&self, v: Value) -> (Value, Value) {
        self.map[self.old.resolve(v).index()]
    }
    fn is_i128(&self, v: Value) -> bool {
        self.old.value_type(self.old.resolve(v)) == Type::I128
    }
    /// Values passed for `v` in a flattened argument list.
    fn push_flattened_value(&self, v: Value, out: &mut SmallVec<[Value; 8]>) {
        let (a, b) = self.pair(v);
        out.push(a);
        if b.is_valid() {
            out.push(b);
        }
    }

    fn add(&mut self, b: Block, data: InstData, tys: &[Type]) -> Inst {
        let i = self.new.make_inst(data, tys);
        self.new.set_loc(i, self.cur_loc);
        self.new.append_inst(b, i);
        i
    }
    fn emit_value(&mut self, b: Block, data: InstData, ty: Type) -> Value {
        let i = self.add(b, data, &[ty]);
        self.new.first_result(i)
    }
    fn iconst(&mut self, b: Block, ty: Type, imm: i64) -> Value {
        self.emit_value(b, InstData::Iconst { ty, imm }, ty)
    }
    /// The constant an `i64` value was built from, if any. The helpers
    /// below fold on it: the halves of a zero-extended or constant `i128`
    /// are constants, so a widening multiply or a shift by a constant
    /// would otherwise expand to the general sequence.
    fn const_i64(&self, v: Value) -> Option<i64> {
        if self.new.value_type(v) != Type::I64 {
            return None;
        }
        self.new.iconst_value(v)
    }
    fn emit_binary(&mut self, b: Block, op: BinaryOp, x: Value, y: Value) -> Value {
        use BinaryOp::*;
        let ty = self.new.value_type(x);
        if ty == Type::I8 && matches!(op, Bor | Band) {
            // Overflow flags are i8. A word known not to carry contributes
            // a constant zero to the combined overflow predicate.
            let (p, q) = (self.new.iconst_value(x), self.new.iconst_value(y));
            if x == y { return x; }
            if p == Some(0) { return if op == Bor { y } else { x }; }
            if q == Some(0) { return if op == Bor { x } else { y }; }
        }
        if ty == Type::I64 {
            if x == y {
                match op {
                    Band | Bor => return x,
                    Isub | Bxor => return self.iconst(b, ty, 0),
                    _ => {}
                }
            }
            let (cx, cy) = (self.const_i64(x), self.const_i64(y));
            if let (Some(p), Some(q)) = (cx, cy) {
                let (pu, qu) = (p as u64, q as u64);
                let r = match op {
                    Iadd => Some(pu.wrapping_add(qu)),
                    Isub => Some(pu.wrapping_sub(qu)),
                    Imul => Some(pu.wrapping_mul(qu)),
                    Umulhi => Some(((pu as u128 * qu as u128) >> 64) as u64),
                    Band => Some(pu & qu),
                    Bor => Some(pu | qu),
                    Bxor => Some(pu ^ qu),
                    Ishl if qu < 64 => Some(pu << qu),
                    Ushr if qu < 64 => Some(pu >> qu),
                    Sshr if qu < 64 => Some((p >> qu) as u64),
                    _ => None,
                };
                if let Some(r) = r {
                    return self.iconst(b, Type::I64, r as i64);
                }
            }
            match (op, cx, cy) {
                (Iadd | Bor | Bxor, Some(0), _) => return y,
                (Iadd | Isub | Bor | Bxor | Ishl | Ushr | Sshr, _, Some(0)) => return x,
                (Imul | Umulhi | Band, Some(0), _) | (Ishl | Ushr, Some(0), _) => return x,
                (Imul | Umulhi | Band, _, Some(0)) => return y,
                (Band, Some(-1), _) | (Imul, Some(1), _) => return y,
                (Band, _, Some(-1)) | (Imul, _, Some(1)) => return x,
                (Bor, Some(-1), _) => return x,
                (Bor, _, Some(-1)) => return y,
                (Umulhi, Some(1), _) | (Umulhi, _, Some(1)) => return self.iconst(b, ty, 0),
                _ => {}
            }
            // (v << c1) << c2 and (v >> c1) >> c2 (logical).
            if let (Ishl | Ushr, Some(c2)) = (op, cy)
                && (0..64).contains(&c2)
                && let Some(&InstData::Binary { op: op1, args: [v, c1v] }) = self.new.value_inst_data(x)
                && op1 == op
                && let Some(c1) = self.const_i64(c1v)
                && (0..64).contains(&c1)
            {
                if c1 + c2 >= 64 {
                    return self.iconst(b, Type::I64, 0);
                }
                let c = self.iconst(b, Type::I64, c1 + c2);
                return self.emit_value(b, InstData::Binary { op, args: [v, c] }, ty);
            }
        }
        self.emit_value(b, InstData::Binary { op, args: [x, y] }, ty)
    }
    fn emit_unary(&mut self, b: Block, op: UnaryOp, ty: Type, x: Value) -> Value {
        use UnaryOp::*;
        let from = self.new.value_type(x);
        if ty == Type::I64 && let Some(c) = self.new.iconst_value(x) {
            let k = match op {
                Uext => (c as u64 & from.mask()) as i64,
                Sext => (c << (64 - from.bits())) >> (64 - from.bits()),
                Bnot => !c,
                Clz => c.leading_zeros() as i64,
                Ctz => c.trailing_zeros() as i64,
                Popcnt => c.count_ones() as i64,
                Bswap => c.swap_bytes(),
                Bitrev => c.reverse_bits(),
                _ => return self.emit_value(b, InstData::Unary { op, ty, arg: x }, ty),
            };
            return self.iconst(b, ty, k);
        }
        if op == Trunc
            && let Some(&InstData::Unary { op: Sext | Uext, arg, .. }) = self.new.value_inst_data(x)
            && self.new.value_type(arg) == ty
        {
            return arg;
        }
        self.emit_value(b, InstData::Unary { op, ty, arg: x }, ty)
    }
    fn icmp(&mut self, b: Block, cc: IntCC, x: Value, y: Value) -> Value {
        if x == y {
            let equal = matches!(cc, IntCC::Eq | IntCC::Sge | IntCC::Sle | IntCC::Uge | IntCC::Ule);
            return self.iconst(b, Type::I8, equal as i64);
        }
        let (cx, cy) = (self.const_i64(x), self.const_i64(y));
        if let (Some(p), Some(q)) = (cx, cy) {
            let (pu, qu) = (p as u64, q as u64);
            let r = match cc {
                IntCC::Eq => p == q,
                IntCC::Ne => p != q,
                IntCC::Slt => p < q,
                IntCC::Sle => p <= q,
                IntCC::Sgt => p > q,
                IntCC::Sge => p >= q,
                IntCC::Ult => pu < qu,
                IntCC::Ule => pu <= qu,
                IntCC::Ugt => pu > qu,
                IntCC::Uge => pu >= qu,
            };
            return self.iconst(b, Type::I8, r as i64);
        }
        // Unsigned word endpoints decide some comparisons even when the
        // other word is unknown.
        let never_greater = cx == Some(0) || cy == Some(-1);
        let never_less = cx == Some(-1) || cy == Some(0);
        match cc {
            IntCC::Ult if never_less => return self.iconst(b, Type::I8, 0),
            IntCC::Uge if never_less => return self.iconst(b, Type::I8, 1),
            IntCC::Ugt if never_greater => return self.iconst(b, Type::I8, 0),
            IntCC::Ule if never_greater => return self.iconst(b, Type::I8, 1),
            _ => {}
        }
        self.emit_value(b, InstData::Icmp { cc, args: [x, y] }, Type::I8)
    }
    fn select(&mut self, b: Block, c: Value, x: Value, y: Value) -> Value {
        if x == y || self.const_i64(x).is_some_and(|k| Some(k) == self.const_i64(y)) {
            return x;
        }
        if self.new.value_type(c) == Type::I8
            && let Some(k) = self.new.iconst_value(c)
        {
            return if k as u8 != 0 { x } else { y };
        }
        let ty = self.new.value_type(x);
        self.emit_value(b, InstData::Select { cond: c, args: [x, y] }, ty)
    }
    fn emit_overflow(&mut self, b: Block, op: OverflowOp, x: Value, y: Value) -> (Value, Value) {
        if matches!(op, OverflowOp::Uadd | OverflowOp::Usub) && self.new.value_type(x) == Type::I64 {
            let (cx, cy) = (self.const_i64(x), self.const_i64(y));
            let add = op == OverflowOp::Uadd;
            let folded = match (cx, cy) {
                (Some(p), Some(q)) => {
                    let (r, o) = if add { (p as u64).overflowing_add(q as u64) } else { (p as u64).overflowing_sub(q as u64) };
                    Some((self.iconst(b, Type::I64, r as i64), o))
                }
                (_, Some(0)) => Some((x, false)),
                (Some(0), _) if add => Some((y, false)),
                _ => None,
            };
            if let Some((r, o)) = folded {
                return (r, self.iconst(b, Type::I8, o as i64));
            }
        }
        let i = self.add(b, InstData::Overflow { op, args: [x, y] }, &[Type::I64, Type::I8]);
        (self.new.result(i, 0), self.new.result(i, 1))
    }
    fn set(&mut self, old: Value, v: Value) {
        self.map[old.index()] = (v, Value::INVALID);
    }
    fn map_pair(&mut self, old: Value, lo: Value, hi: Value) {
        self.map[old.index()] = (lo, hi);
    }

    fn block_call(&mut self, bc: &BlockCall) -> BlockCall {
        let mut args: SmallVec<[Value; 8]> = SmallVec::new();
        for &a in self.old.list(bc.args) {
            self.push_flattened_value(a, &mut args);
        }
        self.new.block_call(bc.block, &args)
    }

    /// Calls a runtime-library function.
    fn libcall(&mut self, b: Block, lc: LibCall, args: &[Value]) -> SmallVec<[Value; 2]> {
        let sig = libcall_signature(lc);
        let mut rtys: SmallVec<[Type; 2]> = SmallVec::new();
        for r in &sig.returns {
            if r.ty == Type::I128 {
                rtys.push(Type::I64);
                rtys.push(Type::I64);
            } else {
                rtys.push(r.ty);
            }
        }
        let list = self.new.make_list(args);
        let i = self.add(b, InstData::Call { callee: libcall_func_id(lc), args: list }, &rtys);
        self.new.inst_results(i).collect()
    }

    // ---------------------------------------------------- shifts (pairs)

    /// Shift or rotate two words. `out` supplies the carry bits to `into`.
    /// Each word shift already takes its count modulo 64. Bit 6 decides
    /// whether the result crosses the word boundary.
    fn shift_i128(&mut self, b: Block, op: BinaryOp, lo: Value, hi: Value, n: Value) -> (Value, Value) {
        use BinaryOp::*;
        let left = matches!(op, Ishl | Rotl);
        let rotate = matches!(op, Rotl | Rotr);
        let (shift, cross) = if left { (Ishl, Ushr) } else { (Ushr, Ishl) };
        let outer_shift = if op == Sshr { Sshr } else { shift };
        let (mut out, mut into) = if left { (lo, hi) } else { (hi, lo) };
        let pair = |out, into| if left { (out, into) } else { (into, out) };
        let fill = |me: &mut Self| {
            if op == Sshr {
                let c = me.iconst(b, Type::I64, 63);
                me.emit_binary(b, Sshr, hi, c)
            } else {
                me.iconst(b, Type::I64, 0)
            }
        };

        let k = self.const_i64(n).map(|k| k & 127);
        let (amount, complement) = if let Some(k) = k {
            if k >= 64 {
                if !rotate {
                    let count = self.iconst(b, Type::I64, k - 64);
                    let word = self.emit_binary(b, outer_shift, out, count);
                    return pair(fill(self), word);
                }
                std::mem::swap(&mut out, &mut into);
            }
            let m = k & 63;
            if m == 0 {
                return pair(out, into);
            }
            (self.iconst(b, Type::I64, m), self.iconst(b, Type::I64, 64 - m))
        } else {
            (n, self.emit_unary(b, UnaryOp::Bnot, Type::I64, n))
        };
        let carry = |me: &mut Self, mut word| {
            if k.is_none() {
                // Split 64 - m into 1 + (63 - m) so m == 0 contributes zero.
                let one = me.iconst(b, Type::I64, 1);
                word = me.emit_binary(b, cross, word, one);
            }
            me.emit_binary(b, cross, word, complement)
        };
        let shifted_out = self.emit_binary(b, outer_shift, out, amount);
        let carry_into = carry(self, out);
        let shifted_into = self.emit_binary(b, shift, into, amount);
        let small_into = self.emit_binary(b, Bor, shifted_into, carry_into);
        let small_out = if rotate {
            let carry_out = carry(self, into);
            self.emit_binary(b, Bor, shifted_out, carry_out)
        } else {
            shifted_out
        };
        if k.is_some() {
            return pair(small_out, small_into);
        }
        let bit = self.iconst(b, Type::I64, 64);
        let mask = self.emit_binary(b, Band, n, bit);
        let zero = self.iconst(b, Type::I64, 0);
        let big = self.icmp(b, IntCC::Ne, mask, zero);
        let big_out = if rotate { small_into } else { fill(self) };
        pair(self.select(b, big, big_out, small_out), self.select(b, big, small_out, small_into))
    }

    fn sub_i128(&mut self, b: Block, alo: Value, ahi: Value, blo: Value, bhi: Value) -> (Value, Value) {
        let (lo, c) = self.emit_overflow(b, OverflowOp::Usub, alo, blo);
        let cx = self.emit_unary(b, UnaryOp::Uext, Type::I64, c);
        let t = self.emit_binary(b, BinaryOp::Isub, ahi, bhi);
        let hi = self.emit_binary(b, BinaryOp::Isub, t, cx);
        (lo, hi)
    }

    /// Words 1, 2 and 3 of the 256-bit product, least significant first.
    /// Checked multiplication also needs word 1 of the very same carry chain.
    fn wide_product(&mut self, b: Block, (a0, a1): (Value, Value), (b0, b1): (Value, Value), signed: bool) -> (Value, Value, Value) {
        use BinaryOp::*;
        let hi00 = self.emit_binary(b, Umulhi, a0, b0);
        let lo01 = self.emit_binary(b, Imul, a0, b1);
        let hi01 = self.emit_binary(b, Umulhi, a0, b1);
        let lo10 = self.emit_binary(b, Imul, a1, b0);
        let hi10 = self.emit_binary(b, Umulhi, a1, b0);
        let lo11 = self.emit_binary(b, Imul, a1, b1);
        let hi11 = self.emit_binary(b, Umulhi, a1, b1);
        // carry out of the middle column: hi00 + lo01 + lo10
        let (t, ca) = self.emit_overflow(b, OverflowOp::Uadd, hi00, lo01);
        let (middle, cb) = self.emit_overflow(b, OverflowOp::Uadd, t, lo10);
        let cax = self.emit_unary(b, UnaryOp::Uext, Type::I64, ca);
        let cbx = self.emit_unary(b, UnaryOp::Uext, Type::I64, cb);
        let cmid = self.emit_binary(b, Iadd, cax, cbx);
        // low word of the result: lo11 + hi01 + hi10 + cmid
        let (r0, cc) = self.emit_overflow(b, OverflowOp::Uadd, lo11, hi01);
        let (r1, cd) = self.emit_overflow(b, OverflowOp::Uadd, r0, hi10);
        let (r2, ce) = self.emit_overflow(b, OverflowOp::Uadd, r1, cmid);
        let ccx = self.emit_unary(b, UnaryOp::Uext, Type::I64, cc);
        let cdx = self.emit_unary(b, UnaryOp::Uext, Type::I64, cd);
        let cex = self.emit_unary(b, UnaryOp::Uext, Type::I64, ce);
        let h = self.emit_binary(b, Iadd, hi11, ccx);
        let h = self.emit_binary(b, Iadd, h, cdx);
        let h = self.emit_binary(b, Iadd, h, cex);
        if !signed {
            return (middle, r2, h);
        }
        // mulhs(a,b) = mulhu(a,b) - (a < 0 ? b : 0) - (b < 0 ? a : 0).
        let c63 = self.iconst(b, Type::I64, 63);
        let sa = self.emit_binary(b, Sshr, a1, c63);
        let sb = self.emit_binary(b, Sshr, b1, c63);
        let (xlo, xhi) = (self.emit_binary(b, Band, sa, b0), self.emit_binary(b, Band, sa, b1));
        let (ylo, yhi) = (self.emit_binary(b, Band, sb, a0), self.emit_binary(b, Band, sb, a1));
        let (l, h) = self.sub_i128(b, r2, h, xlo, xhi);
        let (l, h) = self.sub_i128(b, l, h, ylo, yhi);
        (middle, l, h)
    }

    /// i128 comparison `a cc b`, returns i8.
    fn cmp_i128(&mut self, b: Block, cc: IntCC, (alo, ahi): (Value, Value), (blo, bhi): (Value, Value)) -> Value {
        let lcc = match cc {
            IntCC::Slt => IntCC::Ult,
            IntCC::Sle => IntCC::Ule,
            IntCC::Sgt => IntCC::Ugt,
            IntCC::Sge => IntCC::Uge,
            cc => cc,
        };
        let same = |x, y| x == y || self.const_i64(x).is_some_and(|k| self.const_i64(y) == Some(k));
        if same(ahi, bhi) {
            return self.icmp(b, lcc, alo, blo);
        }
        if same(alo, blo) || (self.const_i64(ahi).is_some() && self.const_i64(bhi).is_some()) {
            return self.icmp(b, cc, ahi, bhi);
        }
        match cc {
            IntCC::Eq | IntCC::Ne => {
                let x = self.emit_binary(b, BinaryOp::Bxor, alo, blo);
                let y = self.emit_binary(b, BinaryOp::Bxor, ahi, bhi);
                let o = self.emit_binary(b, BinaryOp::Bor, x, y);
                let z = self.iconst(b, Type::I64, 0);
                self.icmp(b, cc, o, z)
            }
            _ => {
                if !cc.is_signed() {
                    for (lo, hi, kl, kh, pred) in [(alo, ahi, blo, bhi, cc), (blo, bhi, alo, ahi, cc.swap())] {
                        if self.const_i64(kh) != Some(0) { continue; }
                        let Some(k) = self.const_i64(kl) else { continue };
                        let limit = match pred {
                            IntCC::Ult | IntCC::Uge => Some(k as u64),
                            _ => (k as u64).checked_add(1),
                        };
                        if let Some(limit) = limit && limit.is_power_of_two() {
                            // x < 2^k iff (hi | (lo >> k)) == 0; x <= 0
                            // and x > 0 are the k == 0 case.
                            let n = self.iconst(b, Type::I64, i64::from(limit.trailing_zeros()));
                            let bits = self.emit_binary(b, BinaryOp::Ushr, lo, n);
                            let bits = self.emit_binary(b, BinaryOp::Bor, hi, bits);
                            let z = self.iconst(b, Type::I64, 0);
                            let test = if matches!(pred, IntCC::Ult | IntCC::Ule) { IntCC::Eq } else { IntCC::Ne };
                            return self.icmp(b, test, bits, z);
                        }
                    }
                }
                let hcc = match cc {
                    IntCC::Slt | IntCC::Sle => IntCC::Slt,
                    IntCC::Sgt | IntCC::Sge => IntCC::Sgt,
                    IntCC::Ult | IntCC::Ule => IntCC::Ult,
                    _ => IntCC::Ugt,
                };
                let lc = self.icmp(b, lcc, alo, blo);
                if let Some(k) = self.new.iconst_value(lc) {
                    let cc = if k == 0 { hcc } else { hcc.swap().inverse() };
                    return self.icmp(b, cc, ahi, bhi);
                }
                if !cc.is_signed() && (self.const_i64(ahi) == Some(0) || self.const_i64(bhi) == Some(0)) {
                    let high_wins = (hcc == IntCC::Ult) == (self.const_i64(ahi) == Some(0));
                    let hc = self.icmp(b, if high_wins { IntCC::Ne } else { IntCC::Eq }, ahi, bhi);
                    return self.emit_binary(b, if high_wins { BinaryOp::Bor } else { BinaryOp::Band }, hc, lc);
                }
                let heq = self.icmp(b, IntCC::Eq, ahi, bhi);
                let hc = self.icmp(b, hcc, ahi, bhi);
                self.select(b, heq, lc, hc)
            }
        }
    }

    // ---------------------------------------------------- instructions

    fn inst(&mut self, b: Block, inst: Inst) -> R<()> {
        let old = self.old;
        let d = *old.inst(inst);
        let res: SmallVec<[Value; 2]> = old.inst_results(inst).collect();
        let any128 = res.iter().any(|&r| old.value_type(r) == Type::I128) || {
            let mut a = false;
            old.for_each_arg(inst, |v| a |= self.is_i128(v));
            a
        };
        let calls = matches!(d, InstData::Call { .. } | InstData::CallIndirect { .. });
        let term = d.is_terminator();
        if !any128 && !calls && !term {
            // Plain copy with remapped operands.
            let mut nd = d;
            self.remap_simple(&mut nd)?;
            let tys: SmallVec<[Type; 2]> = res.iter().map(|&r| old.value_type(r)).collect();
            let i = self.add(b, nd, &tys);
            for (k, &r) in res.iter().enumerate() {
                let nv = self.new.result(i, k);
                self.set(r, nv);
            }
            return Ok(());
        }
        match d {
            InstData::Iconst { imm, .. } => {
                let lo = self.iconst(b, Type::I64, imm);
                let hi = self.iconst(b, Type::I64, imm >> 63);
                self.map_pair(res[0], lo, hi);
            }
            InstData::Unary { op, ty, arg } => self.unary(b, op, ty, arg, res[0])?,
            InstData::Binary { op, args } => self.binary(b, op, args, res[0])?,
            InstData::Overflow { op, args } => {
                let ((alo, ahi), (blo, bhi)) = (self.pair(args[0]), self.pair(args[1]));
                let (lo, hi, flag) = match op {
                    OverflowOp::Uadd => {
                        let (lo, c1) = self.emit_overflow(b, OverflowOp::Uadd, alo, blo);
                        let (t, c2) = self.emit_overflow(b, OverflowOp::Uadd, ahi, bhi);
                        let c1x = self.emit_unary(b, UnaryOp::Uext, Type::I64, c1);
                        let (hi, c3) = self.emit_overflow(b, OverflowOp::Uadd, t, c1x);
                        let f = self.emit_binary(b, BinaryOp::Bor, c2, c3);
                        (lo, hi, f)
                    }
                    OverflowOp::Usub => {
                        let (lo, c1) = self.emit_overflow(b, OverflowOp::Usub, alo, blo);
                        let (t, c2) = self.emit_overflow(b, OverflowOp::Usub, ahi, bhi);
                        let c1x = self.emit_unary(b, UnaryOp::Uext, Type::I64, c1);
                        let (hi, c3) = self.emit_overflow(b, OverflowOp::Usub, t, c1x);
                        let f = self.emit_binary(b, BinaryOp::Bor, c2, c3);
                        (lo, hi, f)
                    }
                    OverflowOp::Sadd | OverflowOp::Ssub => {
                        let add = op == OverflowOp::Sadd;
                        let (lo, c1) = self.emit_overflow(b, if add { OverflowOp::Uadd } else { OverflowOp::Usub }, alo, blo);
                        let c1x = self.emit_unary(b, UnaryOp::Uext, Type::I64, c1);
                        let hop = if add { BinaryOp::Iadd } else { BinaryOp::Isub };
                        let t = self.emit_binary(b, hop, ahi, bhi);
                        let hi = self.emit_binary(b, hop, t, c1x);
                        // add: overflow iff sign(a)==sign(b) && sign(r)!=sign(a)
                        // sub: overflow iff sign(a)!=sign(b) && sign(r)!=sign(a)
                        let x1 = self.emit_binary(b, BinaryOp::Bxor, ahi, hi);
                        let x2 = if add { self.emit_binary(b, BinaryOp::Bxor, bhi, hi) } else { self.emit_binary(b, BinaryOp::Bxor, ahi, bhi) };
                        let a = self.emit_binary(b, BinaryOp::Band, x1, x2);
                        let z = self.iconst(b, Type::I64, 0);
                        let f = self.icmp(b, IntCC::Slt, a, z);
                        (lo, hi, f)
                    }
                    OverflowOp::Umul | OverflowOp::Smul => {
                        // low 128 bits of the product
                        let lo = self.emit_binary(b, BinaryOp::Imul, alo, blo);
                        let (hi, plo, phi) = self.wide_product(b, (alo, ahi), (blo, bhi), op == OverflowOp::Smul);
                        // overflow iff the high half is not the extension of the low half
                        let ext = if op == OverflowOp::Umul {
                            self.iconst(b, Type::I64, 0)
                        } else {
                            let c63 = self.iconst(b, Type::I64, 63);
                            self.emit_binary(b, BinaryOp::Sshr, hi, c63)
                        };
                        let x0 = self.emit_binary(b, BinaryOp::Bxor, plo, ext);
                        let x1 = self.emit_binary(b, BinaryOp::Bxor, phi, ext);
                        let o = self.emit_binary(b, BinaryOp::Bor, x0, x1);
                        let z = self.iconst(b, Type::I64, 0);
                        let f = self.icmp(b, IntCC::Ne, o, z);
                        (lo, hi, f)
                    }
                };
                self.map_pair(res[0], lo, hi);
                self.set(res[1], flag);
            }
            InstData::Icmp { cc, args } => {
                let (a, c) = (self.pair(args[0]), self.pair(args[1]));
                let r = self.cmp_i128(b, cc, a, c);
                self.set(res[0], r);
            }
            InstData::Select { cond, args } => {
                let c = if self.is_i128(cond) {
                    let (lo, hi) = self.pair(cond);
                    let o = self.emit_binary(b, BinaryOp::Bor, lo, hi);
                    let z = self.iconst(b, Type::I64, 0);
                    self.icmp(b, IntCC::Ne, o, z)
                } else {
                    self.mapped_value(cond)
                };
                if self.is_i128(args[0]) {
                    let ((alo, ahi), (blo, bhi)) = (self.pair(args[0]), self.pair(args[1]));
                    let lo = self.select(b, c, alo, blo);
                    let hi = self.select(b, c, ahi, bhi);
                    self.map_pair(res[0], lo, hi);
                } else {
                    let (x, y) = (self.mapped_value(args[0]), self.mapped_value(args[1]));
                    let r = self.select(b, c, x, y);
                    self.set(res[0], r);
                }
            }
            InstData::Load { ty: Type::I128, flags, addr, offset } => {
                let a = self.mapped_value(addr);
                let lo = self.emit_value(b, InstData::Load { ty: Type::I64, flags, addr: a, offset }, Type::I64);
                let hi = self.emit_value(b, InstData::Load { ty: Type::I64, flags, addr: a, offset: offset + 8 }, Type::I64);
                self.map_pair(res[0], lo, hi);
            }
            InstData::Store { flags, value, addr, offset } if self.is_i128(value) => {
                let a = self.mapped_value(addr);
                let (lo, hi) = self.pair(value);
                self.add(b, InstData::Store { flags, value: lo, addr: a, offset }, &[]);
                self.add(b, InstData::Store { flags, value: hi, addr: a, offset: offset + 8 }, &[]);
            }
            InstData::Call { callee, args } => {
                let sig = &self.decls.func(callee).sig;
                if sig.variadic_from.is_some() && old.list(args).iter().any(|&a| self.is_i128(a)) {
                    return Err("variadic i128 arguments are not supported".into());
                }
                let mut fa: SmallVec<[Value; 8]> = SmallVec::new();
                for &a in old.list(args) {
                    self.push_flattened_value(a, &mut fa);
                }
                let list = self.new.make_list(&fa);
                let rtys = self.flatten_types(&res);
                let i = self.add(b, InstData::Call { callee, args: list }, &rtys);
                self.map_results(i, &res);
            }
            InstData::CallIndirect { sig, callee, args } => {
                let mut fa: SmallVec<[Value; 8]> = SmallVec::new();
                for &a in old.list(args) {
                    self.push_flattened_value(a, &mut fa);
                }
                let list = self.new.make_list(&fa);
                let c = self.mapped_value(callee);
                let rtys = self.flatten_types(&res);
                let i = self.add(b, InstData::CallIndirect { sig, callee: c, args: list }, &rtys);
                self.map_results(i, &res);
            }
            InstData::Jump { dest } => {
                let dest = self.block_call(&dest);
                self.add(b, InstData::Jump { dest }, &[]);
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                let c = if self.is_i128(cond) {
                    let (lo, hi) = self.pair(cond);
                    self.emit_binary(b, BinaryOp::Bor, lo, hi)
                } else {
                    self.mapped_value(cond)
                };
                let t = self.block_call(&then_dest);
                let e = self.block_call(&else_dest);
                self.add(b, InstData::Brif { cond: c, then_dest: t, else_dest: e }, &[]);
            }
            InstData::Switch { arg, table } => {
                let data = &old.switches[table.index()];
                let mut cases = Vec::with_capacity(data.cases.len());
                for (v, bc) in &data.cases {
                    cases.push((*v, self.block_call(bc)));
                }
                let default = self.block_call(&data.default);
                if self.is_i128(arg) {
                    // hi != 0 -> default; else switch on lo.
                    let (lo, hi) = self.pair(arg);
                    if let Some(k) = self.const_i64(hi) {
                        if k == 0 {
                            let table = self.new.create_switch(SwitchData { cases, default });
                            self.add(b, InstData::Switch { arg: lo, table }, &[]);
                        } else {
                            self.add(b, InstData::Jump { dest: default }, &[]);
                        }
                        return Ok(());
                    }
                    let sw = self.new.create_block();
                    self.new.layout.push(sw);
                    let def2 = default;
                    let tbl = self.new.create_switch(SwitchData { cases, default: def2 });
                    let i = self.new.make_inst(InstData::Switch { arg: lo, table: tbl }, &[]);
                    self.new.append_inst(sw, i);
                    let z = self.iconst(b, Type::I64, 0);
                    let c = self.icmp(b, IntCC::Ne, hi, z);
                    let to_sw = self.new.block_call(sw, &[]);
                    let d2 = self.block_call(&data.default);
                    self.add(b, InstData::Brif { cond: c, then_dest: d2, else_dest: to_sw }, &[]);
                } else {
                    let a = self.mapped_value(arg);
                    let tbl = self.new.create_switch(SwitchData { cases, default });
                    self.add(b, InstData::Switch { arg: a, table: tbl }, &[]);
                }
            }
            InstData::Return { args } => {
                let mut fa: SmallVec<[Value; 8]> = SmallVec::new();
                for &a in old.list(args) {
                    self.push_flattened_value(a, &mut fa);
                }
                let list = self.new.make_list(&fa);
                self.add(b, InstData::Return { args: list }, &[]);
            }
            InstData::Trap { code } => {
                self.add(b, InstData::Trap { code }, &[]);
            }
            InstData::Invoke { normal, unwind, catch } => {
                let normal = self.block_call(&normal);
                let unwind = self.block_call(&unwind);
                self.add(b, InstData::Invoke { normal, unwind, catch }, &[]);
            }
            _ => return Err(format!("i128 operand of `{}` is not supported", d.opcode_name())),
        }
        Ok(())
    }

    fn flatten_types(&self, res: &[Value]) -> SmallVec<[Type; 4]> {
        let mut t = SmallVec::new();
        for &r in res {
            let ty = self.old.value_type(r);
            if ty == Type::I128 {
                t.push(Type::I64);
                t.push(Type::I64);
            } else {
                t.push(ty);
            }
        }
        t
    }

    fn map_results(&mut self, i: Inst, res: &[Value]) {
        let mut k = 0;
        for &r in res {
            if self.old.value_type(r) == Type::I128 {
                let (lo, hi) = (self.new.result(i, k), self.new.result(i, k + 1));
                self.map_pair(r, lo, hi);
                k += 2;
            } else {
                let v = self.new.result(i, k);
                self.set(r, v);
                k += 1;
            }
        }
    }

    /// Remaps the operands of a non-i128, non-list instruction.
    fn remap_simple(&self, d: &mut InstData) -> R<()> {
        let m = |v: &mut Value| *v = self.mapped_value(*v);
        match d {
            InstData::Iconst { .. }
            | InstData::Fconst { .. }
            | InstData::VariadicStart
            | InstData::StackAddr { .. }
            | InstData::SymbolAddr { .. }
            | InstData::TlsAddr { .. }
            | InstData::Fence { .. }
            | InstData::LifetimeStart { .. }
            | InstData::LifetimeEnd { .. } => {}
            InstData::Unary { arg, .. } => m(arg),
            InstData::Binary { args, .. }
            | InstData::Overflow { args, .. }
            | InstData::Icmp { args, .. }
            | InstData::Fcmp { args, .. } => {
                m(&mut args[0]);
                m(&mut args[1])
            }
            InstData::Select { cond, args } => {
                m(cond);
                m(&mut args[0]);
                m(&mut args[1])
            }
            InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => m(addr),
            InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
                m(value);
                m(addr)
            }
            InstData::AtomicRmw { addr, value, .. } => {
                m(addr);
                m(value)
            }
            InstData::AtomicCas { addr, expected, replacement, .. } => {
                m(addr);
                m(expected);
                m(replacement)
            }
            InstData::MemOp { args, .. } => args.iter_mut().for_each(m),
            // Vector instructions never take i128 operands (`bitcast`
            // v128 <-> i128 is a `Unary` handled above).
            InstData::Vconst { .. } | InstData::LandingPad => {}
            InstData::Splat { arg, .. }
            | InstData::ExtractLane { arg, .. }
            | InstData::VUnary { arg, .. }
            | InstData::VReduce { arg, .. }
            | InstData::VBitmask { arg, .. } => m(arg),
            InstData::InsertLane { args, .. }
            | InstData::VBinary { args, .. }
            | InstData::VIcmp { args, .. }
            | InstData::VFcmp { args, .. }
            | InstData::Shuffle { args, .. } => args.iter_mut().for_each(m),
            InstData::VSelect { args } => args.iter_mut().for_each(m),
            _ => return Err(format!("internal: unexpected {}", d.opcode_name())),
        }
        Ok(())
    }

    fn unary(&mut self, b: Block, op: UnaryOp, ty: Type, arg: Value, res: Value) -> R<()> {
        let aty = self.old.value_type(self.old.resolve(arg));
        use UnaryOp::*;
        if aty != Type::I128 {
            // Result is i128.
            match op {
                Sext | Uext => {
                    let a = self.mapped_value(arg);
                    let lo = if aty == Type::I64 { a } else { self.emit_unary(b, op, Type::I64, a) };
                    let hi = if op == Sext {
                        let c = self.iconst(b, Type::I64, 63);
                        self.emit_binary(b, BinaryOp::Sshr, lo, c)
                    } else {
                        self.iconst(b, Type::I64, 0)
                    };
                    self.map_pair(res, lo, hi);
                }
                FToSSat | FToUSat if aty == Type::F16 => {
                    // Every finite half fits in i64. Only the infinities
                    // need different saturation endpoints at 128 bits.
                    let a = self.mapped_value(arg);
                    let word = self.emit_unary(b, op, Type::I64, a);
                    let bits = self.emit_unary(b, Bitcast, Type::I16, a);
                    let inf = self.iconst(b, Type::I16, 0x7c00);
                    let pos_inf = self.icmp(b, IntCC::Eq, bits, inf);
                    let z = self.iconst(b, Type::I64, 0);
                    let ones = self.iconst(b, Type::I64, -1);
                    let (lo, hi) = if op == FToUSat {
                        (word, self.select(b, pos_inf, ones, z))
                    } else {
                        let ninf = self.iconst(b, Type::I16, 0xfc00);
                        let neg_inf = self.icmp(b, IntCC::Eq, bits, ninf);
                        let c63 = self.iconst(b, Type::I64, 63);
                        let sign = self.emit_binary(b, BinaryOp::Sshr, word, c63);
                        let hi_max = self.iconst(b, Type::I64, i64::MAX);
                        let hi_min = self.iconst(b, Type::I64, i64::MIN);
                        let lo = self.select(b, pos_inf, ones, word);
                        let hi = self.select(b, pos_inf, hi_max, sign);
                        (self.select(b, neg_inf, z, lo), self.select(b, neg_inf, hi_min, hi))
                    };
                    self.map_pair(res, lo, hi);
                }
                FToSSat | FToUSat => {
                    let a = self.mapped_value(arg);
                    let lc = match (op, aty) {
                        (FToSSat, Type::F64) => LibCall::FixDfTi,
                        (FToUSat, Type::F64) => LibCall::FixUnsDfTi,
                        (FToSSat, _) => LibCall::FixSfTi,
                        _ => LibCall::FixUnsSfTi,
                    };
                    let r = self.libcall(b, lc, &[a]);
                    // The C runtime's conversions are not saturating (NaN,
                    // out of range): clamp explicitly (Rust `as`).
                    let fc = |me: &mut Self, f64bits: u64, f32bits: u32| {
                        let bits = if aty == Type::F64 { f64bits } else { f32bits as u64 };
                        me.emit_value(b, InstData::Fconst { ty: aty, bits }, aty)
                    };
                    let fcmp = |me: &mut Self, cc: FloatCC, x: Value, y: Value| {
                        me.emit_value(b, InstData::Fcmp { cc, args: [x, y] }, Type::I8)
                    };
                    let z = self.iconst(b, Type::I64, 0);
                    let ones = self.iconst(b, Type::I64, -1);
                    let (lo, hi) = if op == FToSSat {
                        let hi_lim = fc(self, 0x47E0_0000_0000_0000, 0x7F00_0000);
                        let lo_lim = fc(self, 0xC7E0_0000_0000_0000, 0xFF00_0000);
                        let big = fcmp(self, FloatCC::Ge, a, hi_lim);
                        let small = fcmp(self, FloatCC::Lt, a, lo_lim);
                        let nan = fcmp(self, FloatCC::Uno, a, a);
                        let imax = self.iconst(b, Type::I64, i64::MAX);
                        let imin = self.iconst(b, Type::I64, i64::MIN);
                        let lo1 = self.select(b, big, ones, r[0]);
                        let hi1 = self.select(b, big, imax, r[1]);
                        let lo2 = self.select(b, small, z, lo1);
                        let hi2 = self.select(b, small, imin, hi1);
                        (self.select(b, nan, z, lo2), self.select(b, nan, z, hi2))
                    } else {
                        let zero_f = fc(self, 0, 0);
                        let lim = fc(self, 0x47F0_0000_0000_0000, 0x7F80_0000);
                        let pos = fcmp(self, FloatCC::Gt, a, zero_f);
                        let big = fcmp(self, FloatCC::Ge, a, lim);
                        let lo1 = self.select(b, pos, r[0], z);
                        let hi1 = self.select(b, pos, r[1], z);
                        (self.select(b, big, ones, lo1), self.select(b, big, ones, hi1))
                    };
                    self.map_pair(res, lo, hi);
                }
                Bitcast if aty == Type::V128 => {
                    let a = self.mapped_value(arg);
                    if let Some(&InstData::Vconst { bits: [lo, hi] }) = self.new.value_inst_data(a) {
                        let lo = self.iconst(b, Type::I64, lo as i64);
                        let hi = self.iconst(b, Type::I64, hi as i64);
                        self.map_pair(res, lo, hi);
                        return Ok(());
                    }
                    if let Some(i) = self.new.value_inst(a) && is_v128_concat(&self.new, i)
                        && let InstData::Binary { args: [lo, hi], .. } = *self.new.inst(i)
                    {
                        self.map_pair(res, lo, hi);
                        return Ok(());
                    }
                    let i = self.add(b, InstData::Unary { op: Bitcast, ty: Type::I64, arg: a }, &[Type::I64, Type::I64]);
                    let (lo, hi) = (self.new.result(i, 0), self.new.result(i, 1));
                    self.map_pair(res, lo, hi);
                }
                _ => return Err(format!("{} to i128", op.name())),
            }
            return Ok(());
        }
        let (lo, hi) = self.pair(arg);
        match op {
            Bitcast if ty == Type::V128 => {
                let v = if let (Some(l), Some(h)) = (self.const_i64(lo), self.const_i64(hi)) {
                    self.emit_value(b, InstData::Vconst { bits: [l as u64, h as u64] }, ty)
                } else if let ValueDef::Result(i, 0) = self.new.value_def(lo)
                    && self.new.value_def(hi) == ValueDef::Result(i, 1)
                    && is_v128_split(&self.new, i)
                    && let InstData::Unary { arg, .. } = *self.new.inst(i)
                {
                    arg
                } else {
                    self.emit_value(b, InstData::Binary { op: BinaryOp::Bor, args: [lo, hi] }, ty)
                };
                self.set(res, v);
            }
            Trunc => {
                let v = if ty == Type::I64 { lo } else { self.emit_unary(b, Trunc, ty, lo) };
                self.set(res, v);
            }
            Bnot => {
                let l = self.emit_unary(b, Bnot, Type::I64, lo);
                let h = self.emit_unary(b, Bnot, Type::I64, hi);
                self.map_pair(res, l, h);
            }
            Ineg => {
                let z = self.iconst(b, Type::I64, 0);
                let (l, h) = self.sub_i128(b, z, z, lo, hi);
                self.map_pair(res, l, h);
            }
            Clz | Ctz => {
                let z = self.iconst(b, Type::I64, 0);
                let c64 = self.iconst(b, Type::I64, 64);
                let (first, second) = if op == Clz { (hi, lo) } else { (lo, hi) };
                let nz = self.icmp(b, IntCC::Ne, first, z);
                let a = self.emit_unary(b, op, Type::I64, first);
                let s = self.emit_unary(b, op, Type::I64, second);
                let s64 = self.emit_binary(b, BinaryOp::Iadd, s, c64);
                let r = self.select(b, nz, a, s64);
                self.map_pair(res, r, z);
            }
            Popcnt => {
                let a = self.emit_unary(b, Popcnt, Type::I64, lo);
                let c = self.emit_unary(b, Popcnt, Type::I64, hi);
                let r = self.emit_binary(b, BinaryOp::Iadd, a, c);
                let z = self.iconst(b, Type::I64, 0);
                self.map_pair(res, r, z);
            }
            Bswap | Bitrev => {
                let l = self.emit_unary(b, op, Type::I64, hi);
                let h = self.emit_unary(b, op, Type::I64, lo);
                self.map_pair(res, l, h);
            }
            SToF | UToF => {
                let lc = match (op, ty) {
                    (SToF, Type::F64) => LibCall::FloatTiDf,
                    (UToF, Type::F64) => LibCall::FloatUnTiDf,
                    (SToF, _) => LibCall::FloatTiSf,
                    _ => LibCall::FloatUnTiSf,
                };
                let r = self.libcall(b, lc, &[lo, hi]);
                // All integers in the finite binary16 range are exact in f32.
                let v = if ty == Type::F16 { self.emit_unary(b, FDemote, ty, r[0]) } else { r[0] };
                self.set(res, v);
            }
            _ => return Err(format!("{} on i128", op.name())),
        }
        Ok(())
    }

    fn binary(&mut self, b: Block, op: BinaryOp, args: [Value; 2], res: Value) -> R<()> {
        let ((alo, ahi), (blo, bhi)) = (self.pair(args[0]), self.pair(args[1]));
        use BinaryOp::*;
        let (lo, hi) = match op {
            Iadd => {
                let (lo, c) = self.emit_overflow(b, OverflowOp::Uadd, alo, blo);
                let cx = self.emit_unary(b, UnaryOp::Uext, Type::I64, c);
                let t = self.emit_binary(b, Iadd, ahi, bhi);
                let hi = self.emit_binary(b, Iadd, t, cx);
                (lo, hi)
            }
            Isub => self.sub_i128(b, alo, ahi, blo, bhi),
            Imul => {
                for (x, y, low, high) in [(alo, ahi, blo, bhi), (blo, bhi, alo, ahi)] {
                    if let (Some(l), Some(h)) = (self.const_i64(low), self.const_i64(high)) {
                        let factor = (u128::from(h as u64) << 64) | u128::from(l as u64);
                        if factor.is_power_of_two() {
                            let n = self.iconst(b, Type::I64, i64::from(factor.trailing_zeros()));
                            let (lo, hi) = self.shift_i128(b, Ishl, x, y, n);
                            self.map_pair(res, lo, hi);
                            return Ok(());
                        }
                    }
                }
                let lo = self.emit_binary(b, Imul, alo, blo);
                let h0 = self.emit_binary(b, Umulhi, alo, blo);
                let h1 = self.emit_binary(b, Imul, alo, bhi);
                let h2 = self.emit_binary(b, Imul, ahi, blo);
                let t = self.emit_binary(b, Iadd, h0, h1);
                let hi = self.emit_binary(b, Iadd, t, h2);
                (lo, hi)
            }
            Band | Bor | Bxor => (self.emit_binary(b, op, alo, blo), self.emit_binary(b, op, ahi, bhi)),
            Ishl | Ushr | Sshr | Rotl | Rotr => self.shift_i128(b, op, alo, ahi, blo),
            Smin | Smax | Umin | Umax => {
                let cc = match op {
                    Smin => IntCC::Slt,
                    Smax => IntCC::Sgt,
                    Umin => IntCC::Ult,
                    _ => IntCC::Ugt,
                };
                let c = self.cmp_i128(b, cc, (alo, ahi), (blo, bhi));
                (self.select(b, c, alo, blo), self.select(b, c, ahi, bhi))
            }
            Umulhi | Smulhi => {
                let (_, l, h) = self.wide_product(b, (alo, ahi), (blo, bhi), op == Smulhi);
                (l, h)
            }
            Udiv | Sdiv | Urem | Srem => {
                let lc = match op {
                    Udiv => LibCall::Udivti3,
                    Sdiv => LibCall::Divti3,
                    Urem => LibCall::Umodti3,
                    _ => LibCall::Modti3,
                };
                let r = self.libcall(b, lc, &[alo, ahi, blo, bhi]);
                (r[0], r[1])
            }
            _ => return Err(format!("{} on i128", op.name())),
        };
        self.map_pair(res, lo, hi);
        Ok(())
    }
}
