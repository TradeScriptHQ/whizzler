//! Arithmetic, comparisons and numeric casts.

use whizzler_ir::{BinaryOp, FloatCC, IntCC, OverflowOp, Type, UnaryOp, Value};
use rustc_middle::mir::BinOp;
use rustc_middle::ty::{self, Ty};

use crate::base::{FunctionCx, type_sign};
use crate::place::{CValue, codegen_ice};

fn bin_op_to_int_cond(op: BinOp, signed: bool) -> IntCC {
    match (op, signed) {
        (BinOp::Eq, _) => IntCC::Eq,
        (BinOp::Ne, _) => IntCC::Ne,
        (BinOp::Lt, true) => IntCC::Slt,
        (BinOp::Lt, false) => IntCC::Ult,
        (BinOp::Le, true) => IntCC::Sle,
        (BinOp::Le, false) => IntCC::Ule,
        (BinOp::Gt, true) => IntCC::Sgt,
        (BinOp::Gt, false) => IntCC::Ugt,
        (BinOp::Ge, true) => IntCC::Sge,
        (BinOp::Ge, false) => IntCC::Uge,
        _ => unreachable!(),
    }
}

pub(crate) fn codegen_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let lty = lhs.layout().ty;
    match bin_op {
        BinOp::Eq | BinOp::Lt | BinOp::Le | BinOp::Ne | BinOp::Ge | BinOp::Gt
            if matches!(lty.kind(), ty::Bool | ty::Uint(_) | ty::Int(_) | ty::Char) =>
        {
            let signed = type_sign(lty);
            let a = lhs.load_scalar(fx);
            let b = rhs.load_scalar(fx);
            let v = fx.bcx.icmp(bin_op_to_int_cond(bin_op, signed), a, b);
            return CValue::by_val(v, fx.layout_of(fx.tcx.types.bool));
        }
        BinOp::Cmp if matches!(lty.kind(), ty::Bool | ty::Uint(_) | ty::Int(_) | ty::Char) => {
            let signed = type_sign(lty);
            let a = lhs.load_scalar(fx);
            let b = rhs.load_scalar(fx);
            let gt = fx.bcx.icmp(bin_op_to_int_cond(BinOp::Gt, signed), a, b);
            let lt = fx.bcx.icmp(bin_op_to_int_cond(BinOp::Lt, signed), a, b);
            let v = fx.bcx.isub(gt, lt);
            return CValue::by_val(v, fx.layout_of(fx.tcx.ty_ordering_enum(fx.mir.span)));
        }
        _ => {}
    }
    match lty.kind() {
        ty::Bool => {
            let a = lhs.load_scalar(fx);
            let b = rhs.load_scalar(fx);
            let v = match bin_op {
                BinOp::BitXor => fx.bcx.bxor(a, b),
                BinOp::BitAnd => fx.bcx.band(a, b),
                BinOp::BitOr => fx.bcx.bor(a, b),
                _ => codegen_ice(format_args!("{bin_op:?} on bool")),
            };
            CValue::by_val(v, fx.layout_of(fx.tcx.types.bool))
        }
        ty::Uint(_) | ty::Int(_) => codegen_int_binop(fx, bin_op, lhs, rhs),
        ty::Float(_) => codegen_float_binop(fx, bin_op, lhs, rhs),
        ty::RawPtr(..) | ty::FnPtr(..) => codegen_ptr_binop(fx, bin_op, lhs, rhs),
        _ => codegen_ice(format_args!("{bin_op:?} on {lty:?}")),
    }
}

pub(crate) fn codegen_int_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let signed = type_sign(lhs.layout().ty);
    let a = lhs.load_scalar(fx);
    let b = rhs.load_scalar(fx);
    let ty = fx.bcx.value_type(a);
    let op = match bin_op {
        BinOp::Add | BinOp::AddUnchecked => BinaryOp::Iadd,
        BinOp::Sub | BinOp::SubUnchecked => BinaryOp::Isub,
        BinOp::Mul | BinOp::MulUnchecked => BinaryOp::Imul,
        BinOp::Div => {
            if signed {
                BinaryOp::Sdiv
            } else {
                BinaryOp::Udiv
            }
        }
        BinOp::Rem => {
            if signed {
                BinaryOp::Srem
            } else {
                BinaryOp::Urem
            }
        }
        BinOp::BitXor => BinaryOp::Bxor,
        BinOp::BitAnd => BinaryOp::Band,
        BinOp::BitOr => BinaryOp::Bor,
        BinOp::Shl | BinOp::ShlUnchecked => BinaryOp::Ishl,
        BinOp::Shr | BinOp::ShrUnchecked => {
            if signed {
                BinaryOp::Sshr
            } else {
                BinaryOp::Ushr
            }
        }
        _ => codegen_ice(format_args!("int binop {bin_op:?}")),
    };
    let b = if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr) { fx.bcx.int_cast(b, ty, false) } else { b };
    // On wasm32 the IR operation stays: `whizzler-wasm` calls the helper with
    // the C ABI's `sret` pointer that compiler_builtins defines it with,
    // where a call to `__udivti3(i128, i128) -> i128` would not match that
    // definition (invalid IR in compiler_builtins itself, or once LTO
    // merges it).
    let wasm = fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32;
    if !crate::is_win64(&fx.tcx.sess.target)
        && !wasm
        && ty == Type::I128
        && matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem)
    {
        let name = match op {
            BinaryOp::Sdiv => "__divti3",
            BinaryOp::Udiv => "__udivti3",
            BinaryOp::Srem => "__modti3",
            _ => "__umodti3",
        };
        let v = fx.lib_call(name, &[Type::I128, Type::I128], &[Type::I128], &[a, b])[0];
        return CValue::by_val(v, lhs.layout());
    }
    let mut v = fx.bcx.binary(op, a, b);
    if bin_op == BinOp::MulUnchecked && ty != Type::I128 && fx.emit_nonnull {
        // The product does not wrap: it is zero only if a factor is.
        // `cap * size_of::<T>()` of a `Vec` whose `cap` was just tested
        // is not tested again before the buffer is freed.
        let za = fx.bcx.icmp_imm(IntCC::Eq, a, 0);
        let zb = fx.bcx.icmp_imm(IntCC::Eq, b, 0);
        let z = fx.bcx.bor(za, zb);
        let zero = fx.bcx.iconst(ty, 0);
        let nz = fx.bcx.unary(UnaryOp::NonNull, ty, v);
        v = fx.bcx.select(z, zero, nz);
    }
    CValue::by_val(v, lhs.layout())
}

pub(crate) fn codegen_checked_int_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let signed = type_sign(lhs.layout().ty);
    let a = lhs.load_scalar(fx);
    let b = rhs.load_scalar(fx);
    let op = match (bin_op, signed) {
        (BinOp::Add, false) => OverflowOp::Uadd,
        (BinOp::Add, true) => OverflowOp::Sadd,
        (BinOp::Sub, false) => OverflowOp::Usub,
        (BinOp::Sub, true) => OverflowOp::Ssub,
        (BinOp::Mul, false) => OverflowOp::Umul,
        (BinOp::Mul, true) => OverflowOp::Smul,
        _ => codegen_ice(format_args!("checked {bin_op:?}")),
    };
    let (v, of) = fx.bcx.overflow(op, a, b);
    let out = fx.layout_of(Ty::new_tup(fx.tcx, &[lhs.layout().ty, fx.tcx.types.bool]));
    CValue::by_val_pair(v, of, out)
}

pub(crate) fn codegen_saturating_int_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let signed = type_sign(lhs.layout().ty);
    let checked = codegen_checked_int_binop(fx, bin_op, lhs, rhs);
    let (val, of) = checked.load_scalar_pair(fx);
    let ty = fx.bcx.value_type(val);
    let r = rhs.load_scalar(fx);
    let (min, max) = int_min_max(fx, ty, signed);
    let v = match (bin_op, signed) {
        (BinOp::Add, false) => fx.bcx.select(of, max, val),
        (BinOp::Sub, false) => fx.bcx.select(of, min, val),
        // An exact result out of range has the sign of the first operand.
        (_, true) if matches!(ty, Type::I32 | Type::I64) && fx.bcx.func.iconst_value(r).is_none() => {
            let k = fx.bcx.iconst(ty, i64::from(ty.bits()) - 1);
            let l = lhs.load_scalar(fx);
            let sign = fx.bcx.sshr(l, k);
            let sat = fx.bcx.bxor(sign, max);
            fx.bcx.select(of, sat, val)
        }
        (_, true) => {
            let z = fx.bcx.iconst(ty, 0);
            let ge = fx.bcx.icmp(IntCC::Sge, r, z);
            let (up, down) = if bin_op == BinOp::Add { (max, min) } else { (min, max) };
            let sat = fx.bcx.select(ge, up, down);
            fx.bcx.select(of, sat, val)
        }
        _ => unreachable!(),
    };
    CValue::by_val(v, lhs.layout())
}

fn int_min_max(fx: &mut FunctionCx<'_, '_, '_>, ty: Type, signed: bool) -> (Value, Value) {
    let bits = ty.bits();
    let (min, max): (u128, u128) = if signed {
        let min = 1u128 << (bits - 1);
        (min, min - 1)
    } else {
        (0, if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 })
    };
    (fx.iconst_bits(ty, min), fx.iconst_bits(ty, max))
}

/// MinGW libgcc passes binary128 operands by address and uses sret for a
/// binary128 result. Keep the full payload in a 16-byte register internally.
fn quad_binop<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, op: BinOp, lhs: CValue<'tcx>, rhs: CValue<'tcx>) -> CValue<'tcx> {
    let a = lhs.force_stack(fx).0.get_addr(fx);
    let b = rhs.force_stack(fx).0.get_addr(fx);
    let cmp = match op {
        BinOp::Eq => Some(("__eqtf2", IntCC::Eq)),
        BinOp::Ne => Some(("__netf2", IntCC::Ne)),
        BinOp::Lt => Some(("__lttf2", IntCC::Slt)),
        BinOp::Le => Some(("__letf2", IntCC::Sle)),
        BinOp::Gt => Some(("__gttf2", IntCC::Sgt)),
        BinOp::Ge => Some(("__getf2", IntCC::Sge)),
        _ => None,
    };
    if let Some((name, cc)) = cmp {
        let r = fx.lib_call(name, &[Type::PTR; 2], &[Type::I32], &[a, b])[0];
        return CValue::by_val(fx.bcx.icmp_imm(cc, r, 0), fx.layout_of(fx.tcx.types.bool));
    }
    let name = match op {
        BinOp::Add => "__addtf3",
        BinOp::Sub => "__subtf3",
        BinOp::Mul => "__multf3",
        BinOp::Div => "__divtf3",
        BinOp::Rem => "fmodf128",
        _ => codegen_ice(format_args!("unsupported f128 operation {op:?}")),
    };
    let result = fx.create_stack_slot(16, 16);
    let out = result.get_addr(fx);
    fx.lib_call(name, &[Type::PTR; 3], &[], &[out, a, b]);
    CValue::by_ref(result, lhs.layout())
}

pub(crate) fn codegen_float_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    if matches!(lhs.layout().ty.kind(), ty::Float(ty::FloatTy::F128)) && crate::is_win64(&fx.tcx.sess.target) {
        return quad_binop(fx, bin_op, lhs, rhs);
    }
    let a = lhs.load_scalar(fx);
    let b = rhs.load_scalar(fx);
    let ty = fx.bcx.value_type(a);
    let v = match bin_op {
        BinOp::Add => fx.bcx.binary(BinaryOp::Fadd, a, b),
        BinOp::Sub => fx.bcx.binary(BinaryOp::Fsub, a, b),
        BinOp::Mul => fx.bcx.binary(BinaryOp::Fmul, a, b),
        BinOp::Div => fx.bcx.binary(BinaryOp::Fdiv, a, b),
        BinOp::Rem => {
            if ty == Type::F16 {
                let a = fx.bcx.unary(UnaryOp::FPromote, Type::F32, a);
                let b = fx.bcx.unary(UnaryOp::FPromote, Type::F32, b);
                let v = fx.lib_call("fmodf", &[Type::F32, Type::F32], &[Type::F32], &[a, b])[0];
                let v = fx.bcx.unary(UnaryOp::FDemote, Type::F16, v);
                return CValue::by_val(v, lhs.layout());
            }
            let name = if ty == Type::F32 { "fmodf" } else { "fmod" };
            fx.lib_call(name, &[ty, ty], &[ty], &[a, b])[0]
        }
        BinOp::Eq | BinOp::Lt | BinOp::Le | BinOp::Ne | BinOp::Ge | BinOp::Gt => {
            let cc = match bin_op {
                BinOp::Eq => FloatCC::Eq,
                BinOp::Lt => FloatCC::Lt,
                BinOp::Le => FloatCC::Le,
                BinOp::Ne => FloatCC::Ne,
                BinOp::Ge => FloatCC::Ge,
                _ => FloatCC::Gt,
            };
            let v = fx.bcx.fcmp(cc, a, b);
            return CValue::by_val(v, fx.layout_of(fx.tcx.types.bool));
        }
        _ => codegen_ice(format_args!("float binop {bin_op:?}")),
    };
    CValue::by_val(v, lhs.layout())
}

fn codegen_ptr_binop<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    bin_op: BinOp,
    lhs: CValue<'tcx>,
    rhs: CValue<'tcx>,
) -> CValue<'tcx> {
    let is_thin = !matches!(lhs.layout().backend_repr, rustc_abi::BackendRepr::ScalarPair { .. })
        || lhs.layout().ty.builtin_deref(true).map(|t| !fx.type_has_metadata(t)).unwrap_or(true);
    let bool_layout = fx.layout_of(fx.tcx.types.bool);
    if is_thin {
        match bin_op {
            BinOp::Eq | BinOp::Lt | BinOp::Le | BinOp::Ne | BinOp::Ge | BinOp::Gt => {
                let a = lhs.load_scalar(fx);
                let b = rhs.load_scalar(fx);
                let v = fx.bcx.icmp(bin_op_to_int_cond(bin_op, false), a, b);
                CValue::by_val(v, bool_layout)
            }
            BinOp::Offset => {
                let pointee = lhs.layout().ty.builtin_deref(true).unwrap();
                let size = fx.layout_of(pointee).size.bytes() as i64;
                let off = rhs.load_scalar(fx);
                let diff = fx.bcx.imul_imm(off, size);
                let base = lhs.load_scalar(fx);
                CValue::by_val(fx.bcx.iadd(base, diff), lhs.layout())
            }
            _ => codegen_ice(format_args!("{bin_op:?} on thin pointer")),
        }
    } else {
        let (lp, le) = lhs.load_scalar_pair(fx);
        let (rp, re) = rhs.load_scalar_pair(fx);
        let v = match bin_op {
            BinOp::Eq => {
                let a = fx.bcx.icmp(IntCC::Eq, lp, rp);
                let b = fx.bcx.icmp(IntCC::Eq, le, re);
                fx.bcx.band(a, b)
            }
            BinOp::Ne => {
                let a = fx.bcx.icmp(IntCC::Ne, lp, rp);
                let b = fx.bcx.icmp(IntCC::Ne, le, re);
                fx.bcx.bor(a, b)
            }
            BinOp::Lt | BinOp::Le | BinOp::Ge | BinOp::Gt => {
                let eq = fx.bcx.icmp(IntCC::Eq, lp, rp);
                let cc = bin_op_to_int_cond(bin_op, false);
                let pc = fx.bcx.icmp(cc, lp, rp);
                let ec = fx.bcx.icmp(cc, le, re);
                fx.bcx.select(eq, ec, pc)
            }
            _ => codegen_ice(format_args!("{bin_op:?} on wide pointer")),
        };
        CValue::by_val(v, bool_layout)
    }
}

/// The C helpers take binary128 and i128 parameters in 16-byte indirect
/// storage. A binary128 result uses sret, while an i128 result uses xmm0.
fn quad_cast(fx: &mut FunctionCx<'_, '_, '_>, value: Value, signed: bool, to: Type, to_signed: bool) -> Value {
    let from = fx.bcx.value_type(value);
    let by_ref = |fx: &mut FunctionCx<'_, '_, '_>, v| {
        let addr = fx.create_stack_slot(16, 16).get_addr(fx);
        fx.bcx.store(whizzler_ir::MemFlags::NOTRAP, v, addr, 0);
        addr
    };
    if to == Type::V128 {
        let (param, name) = match (from, signed) {
            (Type::V128, _) => return value,
            (Type::F32, _) => (value, "__extendsftf2"),
            (Type::F64, _) => (value, "__extenddftf2"),
            (Type::I128, true) => (by_ref(fx, value), "__floattitf"),
            (Type::I128, false) => (by_ref(fx, value), "__floatuntitf"),
            (Type::I64, true) => (value, "__floatditf"),
            (Type::I64, false) => (value, "__floatunditf"),
            (_, true) => (fx.bcx.int_cast(value, Type::I32, true), "__floatsitf"),
            (_, false) => (fx.bcx.int_cast(value, Type::I32, false), "__floatunsitf"),
        };
        let result = fx.create_stack_slot(16, 16).get_addr(fx);
        fx.lib_call(name, &[Type::PTR, fx.bcx.value_type(param)], &[], &[result, param]);
        return fx.bcx.load(Type::V128, whizzler_ir::MemFlags::NOTRAP, result, 0);
    }
    if to.is_float() {
        let arg = by_ref(fx, value);
        let name = if to == Type::F32 { "__trunctfsf2" } else { "__trunctfdf2" };
        return fx.lib_call(name, &[Type::PTR], &[to], &[arg])[0];
    }

    // Outside the integer range the runtime helper is unspecified. Feed it
    // zero there and select Rust's saturating result, including zero for NaN.
    let bits = fx.bitcast_to(value, Type::I128);
    let mask = fx.iconst_bits(Type::I128, u128::MAX >> 1);
    let abs = fx.bcx.band(bits, mask);
    let exponent = to.bits() - u32::from(to_signed);
    let cutoff = fx.iconst_bits(Type::I128, u128::from(16383 + exponent) << 112);
    let overflow = fx.bcx.icmp(IntCC::Uge, abs, cutoff);
    let negative = fx.bcx.icmp_imm(IntCC::Slt, bits, 0);
    let invalid = if to_signed { overflow } else { fx.bcx.bor(overflow, negative) };
    let zero = fx.bcx.iconst(Type::I128, 0);
    let safe = fx.bcx.select(invalid, zero, bits);
    let arg = by_ref(fx, safe);
    let (name, carrier) = match (to, to_signed) {
        (Type::I128, true) => ("__fixtfti", Type::V128),
        (Type::I128, false) => ("__fixunstfti", Type::V128),
        (Type::I64, true) => ("__fixtfdi", Type::I64),
        (Type::I64, false) => ("__fixunstfdi", Type::I64),
        (_, true) => ("__fixtfsi", Type::I32),
        (_, false) => ("__fixunstfsi", Type::I32),
    };
    let raw = fx.lib_call(name, &[Type::PTR], &[carrier], &[arg])[0];
    let raw = if to == Type::I128 { fx.bitcast_to(raw, to) } else { fx.bcx.int_cast(raw, to, false) };
    let maximum = u128::MAX >> (128 - exponent);
    let max = fx.iconst_bits(to, maximum);
    let min = fx.iconst_bits(to, if to_signed { 1u128 << exponent } else { 0 });
    let limit = fx.bcx.select(negative, min, max);
    let finite = fx.bcx.select(invalid, limit, raw);
    let inf = fx.iconst_bits(Type::I128, 0x7fffu128 << 112);
    let nan = fx.bcx.icmp(IntCC::Ugt, abs, inf);
    let zero = fx.iconst_bits(to, 0);
    fx.bcx.select(nan, zero, finite)
}

/// Rust `as` between scalar int/float types.
pub(crate) fn int_or_float_cast(
    fx: &mut FunctionCx<'_, '_, '_>,
    from: Value,
    from_signed: bool,
    to: Type,
    to_signed: bool,
) -> Value {
    let from_ty = fx.bcx.value_type(from);
    if from_ty == Type::F16 && (to == Type::I128 || to == Type::V128) {
        let from = fx.bcx.unary(UnaryOp::FPromote, Type::F32, from);
        return int_or_float_cast(fx, from, from_signed, to, to_signed);
    }
    if to == Type::F16 && (from_ty == Type::I128 || from_ty == Type::V128) {
        let wide = int_or_float_cast(fx, from, from_signed, Type::F64, false);
        return fx.bcx.unary(UnaryOp::FDemote, Type::F16, wide);
    }
    if from_ty == Type::V128 || to == Type::V128 {
        return quad_cast(fx, from, from_signed, to, to_signed);
    }
    match (from_ty.is_int(), to.is_int()) {
        (true, true) => fx.bcx.int_cast(from, to, from_signed),
        (false, false) => match from_ty.bits().cmp(&to.bits()) {
            std::cmp::Ordering::Less => fx.bcx.unary(UnaryOp::FPromote, to, from),
            std::cmp::Ordering::Greater => fx.bcx.unary(UnaryOp::FDemote, to, from),
            std::cmp::Ordering::Equal => from,
        },
        (true, false) => {
            if from_ty == Type::I128 && !crate::is_win64(&fx.tcx.sess.target) {
                let name = match (from_signed, to) {
                    (true, Type::F32) => "__floattisf",
                    (true, _) => "__floattidf",
                    (false, Type::F32) => "__floatuntisf",
                    (false, _) => "__floatuntidf",
                };
                return fx.lib_call(name, &[Type::I128], &[to], &[from])[0];
            }
            let op = if from_signed { UnaryOp::SToF } else { UnaryOp::UToF };
            fx.bcx.unary(op, to, from)
        }
        (false, true) => {
            if to == Type::I128 {
                return float_to_i128_saturating(fx, from, to_signed);
            }
            if to.bits() < 32 {
                // Saturate through i32, then clamp to the narrow range.
                let op = if to_signed { UnaryOp::FToSSat } else { UnaryOp::FToUSat };
                let wide = fx.bcx.unary(op, Type::I32, from);
                let (lo, hi): (i64, i64) = if to_signed {
                    (-(1i64 << (to.bits() - 1)), (1i64 << (to.bits() - 1)) - 1)
                } else {
                    (0, (1i64 << to.bits()) - 1)
                };
                let clamped = if to_signed {
                    let lo = fx.bcx.iconst(Type::I32, lo);
                    let hi = fx.bcx.iconst(Type::I32, hi);
                    let t = fx.bcx.binary(BinaryOp::Smax, wide, lo);
                    fx.bcx.binary(BinaryOp::Smin, t, hi)
                } else {
                    let hi = fx.bcx.iconst(Type::I32, hi);
                    fx.bcx.binary(BinaryOp::Umin, wide, hi)
                };
                fx.bcx.unary(UnaryOp::Trunc, to, clamped)
            } else {
                let op = if to_signed { UnaryOp::FToSSat } else { UnaryOp::FToUSat };
                fx.bcx.unary(op, to, from)
            }
        }
    }
}

/// Saturating float -> i128/u128 conversion via compiler-builtins.
fn float_to_i128_saturating(fx: &mut FunctionCx<'_, '_, '_>, from: Value, signed: bool) -> Value {
    let fty = fx.bcx.value_type(from);
    let wasm = fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32;
    let raw = if crate::is_win64(&fx.tcx.sess.target) || wasm {
        fx.bcx.unary(if signed { UnaryOp::FToSSat } else { UnaryOp::FToUSat }, Type::I128, from)
    } else {
        let name = match (signed, fty) {
            (true, Type::F32) => "__fixsfti",
            (true, _) => "__fixdfti",
            (false, Type::F32) => "__fixunssfti",
            (false, _) => "__fixunsdfti",
        };
        fx.lib_call(name, &[fty], &[Type::I128], &[from])[0]
    };
    // Clamp out-of-range and NaN explicitly (builtins are not saturating).
    let (min_f, max_f, min_i, max_i): (f64, f64, u128, u128) = if signed {
        (-(2f64.powi(127)), 2f64.powi(127), 1u128 << 127, (1u128 << 127) - 1)
    } else {
        (0.0, 2f64.powi(128), 0, u128::MAX)
    };
    let lo = if fty == Type::F32 { fx.bcx.f32const(min_f as f32) } else { fx.bcx.f64const(min_f) };
    let hi = if fty == Type::F32 { fx.bcx.f32const(max_f as f32) } else { fx.bcx.f64const(max_f) };
    let below = fx.bcx.fcmp(FloatCC::Lt, from, lo);
    let above = fx.bcx.fcmp(FloatCC::Ge, from, hi);
    let nan = fx.bcx.fcmp(FloatCC::Uno, from, from);
    let min_v = fx.iconst_bits(Type::I128, min_i);
    let max_v = fx.iconst_bits(Type::I128, max_i);
    let zero = fx.bcx.iconst(Type::I128, 0);
    let v = fx.bcx.select(below, min_v, raw);
    let v = fx.bcx.select(above, max_v, v);
    fx.bcx.select(nan, zero, v)
}

