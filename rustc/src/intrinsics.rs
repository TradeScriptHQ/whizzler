//! Compiler intrinsics. Anything not handled here falls back to the
//! intrinsic's Rust fallback body (returned as `Err(instance)`).

use whizzler_ir::{
    AtomicOrdering, AtomicRmwOp, BinaryOp, Block, IntCC, MemFlags, MemOpKind, Type, UnaryOp, Value, VecShape,
};
use rustc_abi::{BackendRepr, Size};
use rustc_middle::mir::{self, BinOp, Operand};
use rustc_middle::ty::layout::ValidityRequirement;
use rustc_middle::ty::print::{with_no_trimmed_paths, with_no_visible_paths};
use rustc_middle::ty::{self, Instance};
use rustc_middle::ty::layout::HasTypingEnv;
use rustc_span::{Spanned, sym};

use std::num::NonZero;

use crate::base::{FunctionCx, codegen_operand, type_sign};
use crate::place::{CPlace, CValue, Pointer};

macro_rules! args {
    ($fx:expr, $args:expr => ($($arg:ident),*)) => {
        #[allow(unused_parens)]
        let ($($arg),*) = if let [$($arg),*] = $args {
            ($(codegen_operand($fx, &($arg).node)),*)
        } else {
            panic!("wrong intrinsic argument count")
        };
    };
}

/// `x / d` for an exact multiple `x` of `d`. Shift out the power of two in
/// `d`, then divide by its odd part by multiplying by the inverse modulo
/// the width of `x`. This also gives negative signed quotients.
fn exact_div(fx: &mut FunctionCx<'_, '_, '_>, x: Value, d: NonZero<u64>, unsigned: bool) -> Value {
    let (shift, odd, inverse) = exact_divisor(d);
    let mut q = x;
    if shift != 0 {
        let ty = fx.bcx.value_type(x);
        let k = fx.bcx.iconst(ty, i64::from(shift));
        q = fx.bcx.binary(if unsigned { BinaryOp::Ushr } else { BinaryOp::Sshr }, q, k);
    }
    if odd != 1 {
        q = fx.bcx.imul_imm(q, inverse as i64);
    }
    q
}

/// The exponent of two in `d`, its odd part, and the inverse of that modulo
/// 2^64 (so, truncated, modulo any smaller power of two).
fn exact_divisor(d: NonZero<u64>) -> (u32, u64, u64) {
    let shift = d.trailing_zeros();
    let odd = d.get() >> shift;
    let mut inverse = 1u64;
    // Each Newton step doubles the number of correct low bits.
    for _ in 0..6 {
        inverse = inverse.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(inverse)));
    }
    (shift, odd, inverse)
}

/// Distance in elements of two pointers `diff` bytes apart.
fn element_distance(fx: &mut FunctionCx<'_, '_, '_>, diff: Value, stride: u64, unsigned: bool) -> Value {
    match NonZero::new(stride) {
        Some(stride) => exact_div(fx, diff, stride, unsigned),
        None => {
            let zero = fx.bcx.iconst(fx.pointer_type(), 0);
            fx.bcx.binary(if unsigned { BinaryOp::Udiv } else { BinaryOp::Sdiv }, diff, zero)
        }
    }
}

pub(crate) fn codegen_intrinsic_call<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    instance: Instance<'tcx>,
    args: &[Spanned<Operand<'tcx>>],
    ret: CPlace<'tcx>,
    target: Option<Block>,
    source_info: mir::SourceInfo,
) -> Result<(), Instance<'tcx>> {
    let intrinsic = fx.tcx.item_name(instance.def_id());
    let generic_args = instance.args;
    let usize_layout = fx.layout_of(fx.tcx.types.usize);
    let name = intrinsic.as_str();

    if name.starts_with("simd_") {
        crate::simd::codegen_simd_intrinsic_call(fx, intrinsic, generic_args, args, ret, source_info.span);
        finish_intrinsic_block(fx, target);
        return Ok(());
    }

    // Float math lowered to IR ops or libm calls.
    if let Some(v) = codegen_float_intrinsic(fx, name, args) {
        let v = CValue::by_val(v, ret.layout());
        ret.write_cvalue(fx, v);
        finish_intrinsic_block(fx, target);
        return Ok(());
    }

    match intrinsic {
        #[cfg(whizzler_rustc_1_102)]
        sym::abort_immediate => {
            let b = fx.bcx.current_block().unwrap();
            fx.bcx.set_cold(b);
            fx.bcx.trap(2);
            return Ok(());
        }
        #[cfg(not(whizzler_rustc_1_102))]
        sym::abort | sym::immediate_abort => {
            let b = fx.bcx.current_block().unwrap();
            fx.bcx.set_cold(b);
            fx.bcx.trap(2);
            return Ok(());
        }
        sym::breakpoint => {
            fx.bcx.trap(3);
            return Ok(());
        }
        sym::cold_path => {
            let b = fx.bcx.current_block().unwrap();
            fx.bcx.set_cold(b);
        }
        sym::copy => {
            args!(fx, args => (src, dst, count));
            let elem = fx.layout_of(generic_args.type_at(0)).size.bytes();
            let (s, d, c) = (src.load_scalar(fx), dst.load_scalar(fx), count.load_scalar(fx));
            let bytes = fx.bcx.imul_imm(c, elem as i64);
            fx.bcx.memop(MemOpKind::Move, d, s, bytes);
        }
        sym::volatile_copy_memory | sym::volatile_copy_nonoverlapping_memory => {
            args!(fx, args => (dst, src, count));
            let elem = fx.layout_of(generic_args.type_at(0));
            let (d, s, c) = (dst.load_scalar(fx), src.load_scalar(fx), count.load_scalar(fx));
            let overlap = intrinsic == sym::volatile_copy_memory;
            volatile::copy(&mut fx.bcx, overlap, d, s, c, elem.size.bytes(), elem.align.bytes());
        }
        sym::volatile_set_memory => {
            args!(fx, args => (dst, val, count));
            let elem = fx.layout_of(generic_args.type_at(0));
            let (d, v, c) = (dst.load_scalar(fx), val.load_scalar(fx), count.load_scalar(fx));
            volatile::set(&mut fx.bcx, d, v, c, elem.size.bytes(), elem.align.bytes());
        }
        sym::write_bytes => {
            args!(fx, args => (dst, val, count));
            let pointee = dst.layout().ty.builtin_deref(true).unwrap();
            let elem = fx.layout_of(pointee).size.bytes();
            let v = val.load_scalar(fx);
            let c = count.load_scalar(fx);
            let bytes = fx.bcx.imul_imm(c, elem as i64);
            let d = dst.load_scalar(fx);
            fx.bcx.memop(MemOpKind::Set, d, v, bytes);
        }
        sym::size_of_val | sym::align_of_val => {
            args!(fx, args => (ptr));
            let layout = fx.layout_of(generic_args.type_at(0));
            let meta =
                if let BackendRepr::ScalarPair { .. } = ptr.layout().backend_repr { Some(ptr.load_scalar_pair(fx).1) } else { None };
            let (size, align) = crate::base::size_and_align_of(fx, layout, meta);
            let v = if intrinsic == sym::size_of_val { size } else { align };
            ret.write_cvalue(fx, CValue::by_val(v, usize_layout));
        }
        sym::vtable_size | sym::vtable_align => {
            args!(fx, args => (vtable));
            let vt = vtable.load_scalar(fx);
            let idx = if intrinsic == sym::vtable_size { ty::COMMON_VTABLE_ENTRIES_SIZE } else { ty::COMMON_VTABLE_ENTRIES_ALIGN };
            let v = crate::base::vtable_entry(fx, vt, idx);
            ret.write_cvalue(fx, CValue::by_val(v, usize_layout));
        }
        sym::exact_div => {
            args!(fx, args => (x, y));
            let signed = type_sign(x.layout().ty);
            let (a, b) = (x.load_scalar(fx), y.load_scalar(fx));
            let ty = fx.bcx.value_type(a);
            // A positive constant divisor (constants are zero-extended).
            let divisor = fx.bcx.func.iconst_value(b).filter(|_| ty.bits() <= 64).and_then(|d| {
                let negative = signed && (d as u64) >> (ty.bits() - 1) & 1 != 0;
                NonZero::new(d as u64).filter(|_| !negative)
            });
            let r = match divisor {
                Some(d) => CValue::by_val(exact_div(fx, a, d, !signed), x.layout()),
                None => crate::num::codegen_int_binop(fx, BinOp::Div, x, y),
            };
            ret.write_cvalue(fx, r);
        }
        sym::integer_max | sym::integer_min if ret.layout().size <= Size::from_bits(64) => {
            args!(fx, args => (lhs, rhs));
            let signed = type_sign(lhs.layout().ty);
            let (a, b) = (lhs.load_scalar(fx), rhs.load_scalar(fx));
            let op = match (intrinsic == sym::integer_max, signed) {
                (true, false) => BinaryOp::Umax,
                (true, true) => BinaryOp::Smax,
                (false, false) => BinaryOp::Umin,
                (false, true) => BinaryOp::Smin,
            };
            let v = fx.bcx.binary(op, a, b);
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        }
        // Aggregates take the branch of the fallback body.
        sym::select_unpredictable
            if matches!(ret.layout().backend_repr, BackendRepr::Scalar(_) | BackendRepr::ScalarPair { .. }) =>
        {
            args!(fx, args => (cond, yes, no));
            let cond = cond.load_scalar(fx);
            let layout = ret.layout();
            let v = if let BackendRepr::Scalar(_) = layout.backend_repr {
                let (a, b) = (yes.load_scalar(fx), no.load_scalar(fx));
                CValue::by_val(fx.bcx.select(cond, a, b), layout)
            } else {
                let ((a0, a1), (b0, b1)) = (yes.load_scalar_pair(fx), no.load_scalar_pair(fx));
                CValue::by_val_pair(fx.bcx.select(cond, a0, b0), fx.bcx.select(cond, a1, b1), layout)
            };
            ret.write_cvalue(fx, v);
        }
        sym::saturating_add | sym::saturating_sub => {
            args!(fx, args => (lhs, rhs));
            let op = if intrinsic == sym::saturating_add { BinOp::Add } else { BinOp::Sub };
            let r = crate::num::codegen_saturating_int_binop(fx, op, lhs, rhs);
            ret.write_cvalue(fx, r);
        }
        sym::rotate_left | sym::rotate_right => {
            args!(fx, args => (x, y));
            let layout = x.layout();
            let xv = x.load_scalar(fx);
            let ty = fx.bcx.value_type(xv);
            let yv = y.load_scalar(fx);
            let yv = fx.bcx.int_cast(yv, ty, false);
            let op = if intrinsic == sym::rotate_left { BinaryOp::Rotl } else { BinaryOp::Rotr };
            let v = fx.bcx.binary(op, xv, yv);
            ret.write_cvalue(fx, CValue::by_val(v, layout));
        }
        sym::arith_offset => {
            args!(fx, args => (base, offset));
            let pointee = base.layout().ty.builtin_deref(true).unwrap();
            let size = fx.layout_of(pointee).size.bytes() as i64;
            let off = offset.load_scalar(fx);
            let d = fx.bcx.imul_imm(off, size);
            let b = base.load_scalar(fx);
            let v = fx.bcx.iadd(b, d);
            ret.write_cvalue(fx, CValue::by_val(v, base.layout()));
        }
        sym::ptr_mask => {
            args!(fx, args => (ptr, mask));
            let layout = ptr.layout();
            let (p, m) = (ptr.load_scalar(fx), mask.load_scalar(fx));
            let v = fx.bcx.band(p, m);
            ret.write_cvalue(fx, CValue::by_val(v, layout));
        }
        sym::ctlz | sym::ctlz_nonzero | sym::cttz | sym::cttz_nonzero | sym::ctpop => {
            args!(fx, args => (arg));
            let v = arg.load_scalar(fx);
            let ty = fx.bcx.value_type(v);
            let op = match intrinsic {
                sym::ctlz | sym::ctlz_nonzero => UnaryOp::Clz,
                sym::cttz | sym::cttz_nonzero => UnaryOp::Ctz,
                _ => UnaryOp::Popcnt,
            };
            let r = fx.bcx.unary(op, ty, v);
            let r = fx.bcx.int_cast(r, Type::I32, false);
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        sym::bitreverse | sym::bswap => {
            args!(fx, args => (arg));
            let v = arg.load_scalar(fx);
            let ty = fx.bcx.value_type(v);
            let r = if intrinsic == sym::bswap && ty == Type::I8 {
                v
            } else {
                fx.bcx.unary(if intrinsic == sym::bswap { UnaryOp::Bswap } else { UnaryOp::Bitrev }, ty, v)
            };
            ret.write_cvalue(fx, CValue::by_val(r, arg.layout()));
        }
        sym::assert_inhabited | sym::assert_zero_valid | sym::assert_mem_uninitialized_valid => {
            let ty = generic_args.type_at(0);
            if let Some(req) = ValidityRequirement::from_intrinsic(intrinsic) {
                let ok = fx
                    .tcx
                    .check_validity_requirement((req, fx.typing_env().as_query_input(ty)))
                    .expect("layout during codegen");
                if !ok {
                    let layout = fx.layout_of(ty);
                    let msg = with_no_visible_paths!({
                        with_no_trimmed_paths!({
                            if layout.is_uninhabited() {
                                format!("attempted to instantiate uninhabited type `{ty}`")
                            } else if intrinsic == sym::assert_zero_valid {
                                format!("attempted to zero-initialize type `{ty}`, which is invalid")
                            } else {
                                format!("attempted to leave type `{ty}` uninitialized, which is invalid")
                            }
                        })
                    });
                    crate::base::codegen_panic_nounwind(fx, &msg, source_info.span);
                    return Ok(());
                }
            }
        }
        sym::volatile_load | sym::unaligned_volatile_load => {
            args!(fx, args => (ptr));
            let inner = fx.layout_of(ptr.layout().ty.builtin_deref(true).unwrap());
            let p = ptr.load_scalar(fx);
            match inner.backend_repr {
                BackendRepr::Scalar(s) => {
                    let ty = fx.scalar_type(s);
                    let v = fx.bcx.load(ty, MemFlags::VOLATILE, p, 0);
                    ret.write_cvalue(fx, CValue::by_val(v, inner));
                }
                BackendRepr::ScalarPair { a, b, b_offset } => {
                    let (ta, tb) = (fx.scalar_type(a), fx.scalar_type(b));
                    let va = fx.bcx.load(ta, MemFlags::VOLATILE, p, 0);
                    let vb = fx.bcx.load(tb, MemFlags::VOLATILE, p, b_offset.bytes() as i32);
                    ret.write_cvalue(fx, CValue::by_val_pair(va, vb, inner));
                }
                _ if inner.size.bytes() > 0 => {
                    let dst = if ret.try_to_ptr().is_some() { ret } else { CPlace::new_stack_slot(fx, inner) };
                    let dst_addr = dst.to_ptr().get_addr(fx);
                    let count = fx.bcx.iconst(fx.pointer_type(), 1);
                    let align = if intrinsic == sym::unaligned_volatile_load { 1 } else { inner.align.bytes() };
                    volatile::copy_with(
                        &mut fx.bcx,
                        false,
                        dst_addr,
                        p,
                        count,
                        inner.size.bytes(),
                        align,
                        MemFlags::VOLATILE,
                        MemFlags::default(),
                    );
                    if ret.try_to_ptr().is_none() {
                        let v = dst.to_cvalue(fx);
                        ret.write_cvalue(fx, v);
                    }
                }
                _ => {}
            }
        }
        sym::volatile_store | sym::unaligned_volatile_store => {
            args!(fx, args => (ptr, val));
            let p = ptr.load_scalar(fx);
            match val.layout().backend_repr {
                BackendRepr::Scalar(_) => {
                    let v = val.load_scalar(fx);
                    fx.bcx.store(MemFlags::VOLATILE, v, p, 0);
                }
                BackendRepr::ScalarPair { b_offset, .. } => {
                    let (a, b) = val.load_scalar_pair(fx);
                    fx.bcx.store(MemFlags::VOLATILE, a, p, 0);
                    fx.bcx.store(MemFlags::VOLATILE, b, p, b_offset.bytes() as i32);
                }
                _ if val.layout().size.bytes() > 0 => {
                    let (src, _) = val.force_stack(fx);
                    let src_addr = src.get_addr(fx);
                    let count = fx.bcx.iconst(fx.pointer_type(), 1);
                    let align = if intrinsic == sym::unaligned_volatile_store { 1 } else { val.layout().align.bytes() };
                    volatile::copy_with(
                        &mut fx.bcx,
                        false,
                        p,
                        src_addr,
                        count,
                        val.layout().size.bytes(),
                        align,
                        MemFlags::default(),
                        MemFlags::VOLATILE,
                    );
                }
                _ => {}
            }
        }
        sym::nontemporal_store => {
            args!(fx, args => (ptr, val));
            let p = ptr.load_scalar(fx);
            match val.layout().backend_repr {
                BackendRepr::Scalar(_) => {
                    let v = val.load_scalar(fx);
                    fx.bcx.store(MemFlags::VOLATILE, v, p, 0);
                }
                _ => {
                    let dest = CPlace::for_ptr(Pointer::new(p), val.layout());
                    dest.write_cvalue(fx, val);
                }
            }
        }
        sym::ptr_offset_from | sym::ptr_offset_from_unsigned => {
            args!(fx, args => (ptr, base));
            let (p, b) = (ptr.load_scalar(fx), base.load_scalar(fx));
            let stride = fx.layout_of(generic_args.type_at(0)).size.bytes();
            let diff = fx.bcx.isub(p, b);
            let unsigned = intrinsic == sym::ptr_offset_from_unsigned;
            let layout = if unsigned { usize_layout } else { fx.layout_of(fx.tcx.types.isize) };
            let v = element_distance(fx, diff, stride, unsigned);
            ret.write_cvalue(fx, CValue::by_val(v, layout));
        }
        sym::caller_location => {
            let loc = fx.get_caller_location(source_info);
            ret.write_cvalue(fx, loc);
        }
        sym::atomic_fence => {
            fx.bcx.fence(atomic_order(generic_args, 0));
        }
        sym::atomic_singlethreadfence => {
            fx.bcx.fence(AtomicOrdering::SeqCst);
        }
        sym::atomic_load => {
            args!(fx, args => (ptr));
            let p = ptr.load_scalar(fx);
            let layout = fx.layout_of(generic_args.type_at(0));
            let ty = atomic_ir_type(fx, layout, source_info);
            let v = if ty == Type::I128 && outlined_atomics(fx) {
                outlined_update(fx, p, |_, old| old)
            } else if ty == Type::I128 {
                let out = wide_slot(fx);
                wide_atomic_call(fx, "__atomic_load", &[p, out]);
                fx.bcx.load(Type::I128, MemFlags::NOTRAP, out, 0)
            } else {
                fx.bcx.atomic_load(ty, atomic_order(generic_args, 1), p)
            };
            ret.write_cvalue(fx, CValue::by_val(v, layout));
        }
        sym::atomic_store => {
            args!(fx, args => (ptr, val));
            let p = ptr.load_scalar(fx);
            let ty = atomic_ir_type(fx, val.layout(), source_info);
            let v = val.load_scalar(fx);
            if ty == Type::I128 && outlined_atomics(fx) {
                outlined_update(fx, p, |_, _| v);
            } else if ty == Type::I128 {
                let src = wide_slot(fx);
                fx.bcx.store(MemFlags::NOTRAP, v, src, 0);
                wide_atomic_call(fx, "__atomic_store", &[p, src]);
            } else {
                fx.bcx.atomic_store(atomic_order(generic_args, 1), v, p);
            }
        }
        sym::atomic_xchg
        | sym::atomic_xadd
        | sym::atomic_xsub
        | sym::atomic_and
        | sym::atomic_nand
        | sym::atomic_or
        | sym::atomic_xor
        | sym::atomic_max
        | sym::atomic_min
        | sym::atomic_umax
        | sym::atomic_umin => {
            args!(fx, args => (ptr, val));
            let p = ptr.load_scalar(fx);
            let layout = val.layout();
            let ty = atomic_ir_type(fx, layout, source_info);
            let v = val.load_scalar(fx);
            if ty == Type::I128 {
                let old = wide_atomic_rmw(fx, intrinsic, p, v);
                ret.write_cvalue(fx, CValue::by_val(old, layout));
                finish_intrinsic_block(fx, target);
                return Ok(());
            }
            let op = match intrinsic {
                sym::atomic_xchg => AtomicRmwOp::Xchg,
                sym::atomic_xadd => AtomicRmwOp::Add,
                sym::atomic_xsub => AtomicRmwOp::Sub,
                sym::atomic_and => AtomicRmwOp::And,
                sym::atomic_nand => AtomicRmwOp::Nand,
                sym::atomic_or => AtomicRmwOp::Or,
                sym::atomic_xor => AtomicRmwOp::Xor,
                sym::atomic_max => AtomicRmwOp::Smax,
                sym::atomic_min => AtomicRmwOp::Smin,
                sym::atomic_umax => AtomicRmwOp::Umax,
                _ => AtomicRmwOp::Umin,
            };
            let old = fx.bcx.atomic_rmw(op, atomic_order(generic_args, generic_args.len() - 1), p, v);
            ret.write_cvalue(fx, CValue::by_val(old, layout));
        }
        sym::atomic_cxchg | sym::atomic_cxchgweak => {
            args!(fx, args => (ptr, test_old, new));
            let p = ptr.load_scalar(fx);
            let ty = atomic_ir_type(fx, new.layout(), source_info);
            let t = test_old.load_scalar(fx);
            let n = new.load_scalar(fx);
            let old = if ty == Type::I128 && outlined_atomics(fx) {
                outlined_update(fx, p, |fx, old| {
                    let matches = fx.bcx.icmp(IntCC::Eq, old, t);
                    fx.bcx.select(matches, n, old)
                })
            } else if ty == Type::I128 {
                let (exp, new) = (wide_slot(fx), wide_slot(fx));
                fx.bcx.store(MemFlags::NOTRAP, t, exp, 0);
                fx.bcx.store(MemFlags::NOTRAP, n, new, 0);
                wide_atomic_cas(fx, p, exp, new);
                fx.bcx.load(Type::I128, MemFlags::NOTRAP, exp, 0)
            } else {
                fx.bcx.atomic_cas(cas_order(atomic_order(generic_args, 1), atomic_order(generic_args, 2)), p, t, n)
            };
            let eq = fx.bcx.icmp(IntCC::Eq, old, t);
            ret.write_cvalue(fx, CValue::by_val_pair(old, eq, ret.layout()));
        }
        sym::fadd_fast
        | sym::fsub_fast
        | sym::fmul_fast
        | sym::fdiv_fast
        | sym::frem_fast
        | sym::fadd_algebraic
        | sym::fsub_algebraic
        | sym::fmul_algebraic
        | sym::fdiv_algebraic
        | sym::frem_algebraic => {
            args!(fx, args => (x, y));
            let op = match intrinsic {
                sym::fadd_fast | sym::fadd_algebraic => BinOp::Add,
                sym::fsub_fast | sym::fsub_algebraic => BinOp::Sub,
                sym::fmul_fast | sym::fmul_algebraic => BinOp::Mul,
                sym::fdiv_fast | sym::fdiv_algebraic => BinOp::Div,
                _ => BinOp::Rem,
            };
            let r = crate::num::codegen_float_binop(fx, op, x, y);
            ret.write_cvalue(fx, r);
        }
        sym::float_to_int_unchecked => {
            args!(fx, args => (f));
            let v = f.load_scalar(fx);
            let to = match ret.layout().backend_repr {
                BackendRepr::Scalar(s) => fx.scalar_type(s),
                _ => unreachable!(),
            };
            let r = crate::num::int_or_float_cast(fx, v, false, to, type_sign(ret.layout().ty));
            ret.write_cvalue(fx, CValue::by_val(r, ret.layout()));
        }
        sym::raw_eq => {
            args!(fx, args => (lhs, rhs));
            let (l, r) = (lhs.load_scalar(fx), rhs.load_scalar(fx));
            let size = fx.layout_of(generic_args.type_at(0)).size;
            let v = if size == Size::ZERO {
                fx.bcx.iconst(Type::I8, 1)
            } else if let Some(t) = Type::int(size.bits() as u32).filter(|t| *t != Type::I128) {
                let a = fx.bcx.load(t, MemFlags::NOTRAP, l, 0);
                let b = fx.bcx.load(t, MemFlags::NOTRAP, r, 0);
                fx.bcx.icmp(IntCC::Eq, a, b)
            } else if (33..=64).contains(&size.bytes()) && fx.emit_nonnull {
                // Past what the optimizer expands of a `memcmp`.
                let neon = fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64;
                vector_eq(&mut fx.bcx, neon, l, r, size.bytes())
            } else {
                let ptr = fx.pointer_type();
                let n = fx.bcx.iconst(ptr, size.bytes() as i64);
                let c = fx.lib_call("memcmp", &[ptr, ptr, ptr], &[Type::I32], &[l, r, n])[0];
                fx.bcx.icmp_imm(IntCC::Eq, c, 0)
            };
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        }
        sym::compare_bytes => {
            args!(fx, args => (lhs, rhs, n));
            let (l, r, n) = (lhs.load_scalar(fx), rhs.load_scalar(fx), n.load_scalar(fx));
            let ptr = fx.pointer_type();
            let c = fx.lib_call("memcmp", &[ptr, ptr, ptr], &[Type::I32], &[l, r, n])[0];
            ret.write_cvalue(fx, CValue::by_val(c, ret.layout()));
        }
        sym::is_val_statically_known => {
            // Folded to true by instcombine when the operand becomes a
            // constant; the backend lowers what is left to false.
            args!(fx, args => (a));
            let v = if a.layout().backend_repr.is_scalar() && a.layout().size.bits() <= 64 && a.layout().size.bits() > 0 {
                let x = a.load_scalar(fx);
                let t = fx.bcx.func.value_type(x);
                let name = format!("__whizzler_is_constant_{t}");
                fx.lib_call(&name, &[t], &[Type::I8], &[x])[0]
            } else {
                fx.bcx.iconst(Type::I8, 0)
            };
            ret.write_cvalue(fx, CValue::by_val(v, ret.layout()));
        }
        sym::black_box => {
            args!(fx, args => (a));
            // Optimization barrier: round-trip through a volatile stack slot.
            let layout = a.layout();
            if layout.is_zst() {
                // Still a barrier (LLVM's is an empty `asm!`): a volatile
                // store. `black_box(())` after a call keeps that call out
                // of tail position, which std relies on for the frame of
                // `__rust_end_short_backtrace` (no frame, no backtrace).
                let slot = fx.create_stack_slot(1, 1).get_addr(fx);
                let zero = fx.bcx.iconst(Type::I8, 0);
                fx.bcx.store(MemFlags::VOLATILE, zero, slot, 0);
                ret.write_cvalue(fx, a);
            } else {
                let tmp = CPlace::new_stack_slot(fx, layout);
                tmp.write_cvalue(fx, a);
                let v = escape_and_reload(fx, tmp, layout);
                ret.write_cvalue(fx, v);
            }
        }
        sym::catch_unwind => {
            args!(fx, args => (f, data, catch_fn));
            let f = f.load_scalar(fx);
            let data = data.load_scalar(fx);
            let catch_fn = catch_fn.load_scalar(fx);
            let ptr = fx.pointer_type();
            let sig = whizzler_ir::Signature::new(&[ptr], &[]);
            let sig = fx.bcx.func.import_signature(sig);
            fx.bcx.call_indirect(sig, f, &[data]);
            let result = |fx: &mut FunctionCx<'_, '_, 'tcx>, v: i64| {
                let z = fx.bcx.iconst(Type::I32, v);
                let z = match ret.layout().backend_repr {
                    BackendRepr::Scalar(s) => {
                        let t = fx.scalar_type(s);
                        fx.bcx.int_cast(z, t, false)
                    }
                    _ => z,
                };
                ret.write_cvalue(fx, CValue::by_val(z, ret.layout()));
            };
            if fx.mcx.unwind {
                // `f(data)` unwinding lands in a catching pad, which hands
                // the exception to `catch_fn(data, exception)`: result 1.
                crate::base::declare_personality(fx);
                let ok = fx.bcx.create_block();
                let caught = fx.bcx.create_block();
                fx.bcx.set_cold(caught);
                fx.bcx.invoke(ok, caught, true);
                fx.bcx.seal_block(ok);
                fx.bcx.seal_block(caught);
                fx.bcx.switch_to_block(caught);
                let e = fx.bcx.landingpad();
                let ptr = fx.pointer_type();
                let sig2 = whizzler_ir::Signature::new(&[ptr, ptr], &[]);
                let sig2 = fx.bcx.func.import_signature(sig2);
                fx.bcx.call_indirect(sig2, catch_fn, &[data, e]);
                result(fx, 1);
                match target {
                    Some(t) => fx.bcx.jump(t, &[]),
                    None => fx.bcx.trap(1),
                }
                fx.bcx.switch_to_block(ok);
            }
            // Without unwinding: just call `f(data)` and report "no panic".
            result(fx, 0);
        }
        sym::va_arg if crate::abi::has_pointer_varargs(fx.tcx) => {
            args!(fx, args => (list));
            let list = list.load_scalar(fx);
            let arg = ret.layout();
            let ptr = fx.pointer_type();
            let mut next = fx.bcx.load(ptr, MemFlags::default(), list, 0);
            let align = arg.align.bytes() as i64;
            let win64 = crate::is_win64(&fx.tcx.sess.target);
            let min_slot = ptr.bytes() as u64;
            if !win64 && align > min_slot as i64 {
                let rounded = fx.bcx.iadd_imm(next, align - 1);
                next = fx.bcx.band_imm(rounded, -align);
            }
            let stride = if win64 { 8 } else { arg.size.bytes().next_multiple_of(min_slot) as i64 };
            let after = fx.bcx.iadd_imm(next, stride);
            if win64 && !matches!(arg.size.bytes(), 1 | 2 | 4 | 8) {
                next = fx.bcx.load(ptr, MemFlags::default(), next, 0);
            }
            fx.bcx.store(MemFlags::default(), after, list, 0);
            ret.write_cvalue(fx, CValue::by_ref(Pointer::new(next), arg));
        }
        // rustc supplies the native semantics for va_copy and va_end in
        // their ordinary Rust bodies (independent copy and no-op).
        sym::va_arg => {
            fx.tcx.dcx().span_fatal(source_info.span, "C-variadic functions are not supported by rustc_codegen_whizzler");
        }
        _ => {
            let def = fx.tcx.intrinsic(instance.def_id()).unwrap();
            if def.must_be_overridden {
                fx.tcx.dcx().span_fatal(
                    source_info.span,
                    format!("intrinsic `{}` is not supported by rustc_codegen_whizzler yet", def.name),
                );
            }
            return Err(Instance::new_raw(instance.def_id(), instance.args));
        }
    }
    finish_intrinsic_block(fx, target);
    Ok(())
}

fn finish_intrinsic_block(fx: &mut FunctionCx<'_, '_, '_>, target: Option<Block>) {
    match target {
        Some(t) => fx.bcx.jump(t, &[]),
        None => fx.bcx.trap(1),
    }
}

/// Whether the `n` (at least 16) bytes at `l` and `r` are equal: compares
/// 16 at a time, the last block overlapping the one before.
fn vector_eq(bcx: &mut whizzler_ir::builder::FunctionBuilder<'_>, neon: bool, l: Value, r: Value, n: u64) -> Value {
    let mut equal = None;
    for at in (0..n.div_ceil(16)).map(|k| (16 * k).min(n - 16) as i32) {
        let a = bcx.load(Type::V128, MemFlags::NOTRAP, l, at);
        let b = bcx.load(Type::V128, MemFlags::NOTRAP, r, at);
        let eq = bcx.vicmp(IntCC::Eq, VecShape::I8x16, a, b);
        equal = Some(match equal {
            None => eq,
            Some(e) => bcx.vbinary(BinaryOp::Band, VecShape::I8x16, e, eq),
        });
    }
    let (all, ones) = if neon {
        (bcx.vreduce(BinaryOp::Umin, VecShape::I32x4, equal.unwrap()), 0xffff_ffff)
    } else {
        let mask = bcx.vbitmask(VecShape::I8x16, equal.unwrap());
        (bcx.int_cast(mask, Type::I32, false), 0xffff)
    };
    bcx.icmp_imm(IntCC::Eq, all, ones)
}

/// Reads `tmp` back through a volatile load so its contents are opaque.
fn escape_and_reload<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    tmp: CPlace<'tcx>,
    layout: rustc_middle::ty::layout::TyAndLayout<'tcx>,
) -> CValue<'tcx> {
    let ptr = tmp.to_ptr();
    match layout.backend_repr {
        BackendRepr::Scalar(s) => {
            let ty = fx.scalar_type(s);
            let a = ptr.get_addr(fx);
            let v = fx.bcx.load(ty, MemFlags::VOLATILE, a, 0);
            CValue::by_val(v, layout)
        }
        BackendRepr::ScalarPair { a, b, b_offset } => {
            let (ta, tb) = (fx.scalar_type(a), fx.scalar_type(b));
            let p = ptr.get_addr(fx);
            let va = fx.bcx.load(ta, MemFlags::VOLATILE, p, 0);
            let vb = fx.bcx.load(tb, MemFlags::VOLATILE, p, b_offset.bytes() as i32);
            CValue::by_val_pair(va, vb, layout)
        }
        _ => {
            // Through a pointer that is itself opaque: it may name `tmp` or
            // any other memory.
            let a = ptr.get_addr(fx);
            let slot = fx.create_stack_slot(8, 8).get_addr(fx);
            fx.bcx.store(MemFlags::VOLATILE, a, slot, 0);
            let p = fx.bcx.load(fx.pointer_type(), MemFlags::VOLATILE, slot, 0);
            CValue::by_ref(Pointer::new(p), layout)
        }
    }
}

fn atomic_ir_type<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    layout: rustc_middle::ty::layout::TyAndLayout<'tcx>,
    source_info: mir::SourceInfo,
) -> Type {
    match layout.backend_repr {
        BackendRepr::Scalar(s) => {
            let t = fx.scalar_type(s);
            if t.is_float() {
                fx.tcx.dcx().span_fatal(source_info.span, "float atomics are not supported by rustc_codegen_whizzler");
            }
            t
        }
        _ => fx.tcx.dcx().span_fatal(source_info.span, "unsupported atomic type"),
    }
}

// 128-bit atomics go through the generic `__atomic_*` entry points of the
// platform's compiler runtime (libcompiler_rt in libSystem, libatomic or
// compiler-rt elsewhere): `core` instantiates them for `AtomicU128`'s
// `Debug`, so `-Zbuild-std` needs them, and almost no program runs them.

/// A stack slot for one 128-bit value; returns its address.
fn wide_slot(fx: &mut FunctionCx<'_, '_, '_>) -> Value {
    fx.create_stack_slot(16, 16).get_addr(fx)
}

/// `name(16, ptrs.., seq_cst)`.
fn wide_atomic_call(fx: &mut FunctionCx<'_, '_, '_>, name: &str, ptrs: &[Value]) {
    generic_atomics_linked(fx);
    // `size_t size, void *..., int order`
    let ptr = fx.pointer_type();
    let mut tys = vec![ptr];
    let mut vals = vec![fx.bcx.iconst(ptr, 16)];
    for &p in ptrs {
        tys.push(ptr);
        vals.push(p);
    }
    tys.push(Type::I32);
    vals.push(fx.bcx.iconst(Type::I32, 5));
    fx.lib_call(name, &tys, &[], &vals);
}

/// `*p == *expected ? (*p = *new, true) : (*expected = *p, false)`.
fn wide_atomic_cas(fx: &mut FunctionCx<'_, '_, '_>, p: Value, expected: Value, new: Value) -> Value {
    generic_atomics_linked(fx);
    // `bool __atomic_compare_exchange(size_t, void *, void *, void *, int, int)`: only the low byte of a C `bool` in
    // a register is defined.
    let ptr = fx.pointer_type();
    let size = fx.bcx.iconst(ptr, 16);
    let order = fx.bcx.iconst(Type::I32, 5);
    let tys = [ptr, ptr, ptr, ptr, Type::I32, Type::I32];
    let ok = fx.lib_call("__atomic_compare_exchange", &tys, &[Type::I32], &[size, p, expected, new, order, order])[0];
    fx.bcx.band_imm(ok, 0xff)
}

/// The generic `__atomic_*` calls come from compiler-rt on macOS and from libatomic on Linux, which rustc does not
/// link: there LLVM compiles the crate instead (it emits the 128-bit instructions in place).
fn generic_atomics_linked(fx: &FunctionCx<'_, '_, '_>) {
    if matches!(fx.tcx.sess.target.os, rustc_target::spec::Os::Linux | rustc_target::spec::Os::Android) {
        fx.tcx.dcx().fatal("128-bit atomics through libatomic are not supported by rustc_codegen_whizzler on this target yet");
    }
}

/// These Rust AArch64 sysroots provide the outlined CAS. Neither Android's
/// NDK nor Microsoft's CRT supplies the generic libatomic calls.
fn outlined_atomics(fx: &FunctionCx<'_, '_, '_>) -> bool {
    use rustc_target::spec::{Arch, Os};
    let target = &fx.tcx.sess.target;
    crate::is_win64(target)
        || (target.arch == Arch::AArch64 && (matches!(target.os, Os::Linux | Os::Android) || (target.os == Os::Windows && target.is_like_msvc)))
}

/// Compute the value from an observation confirmed by a successful CAS.
/// On pre-LSE machines the builtin can return an LDXP pair on mismatch
/// without a successful STXP. Retry even loads and failed Rust CAS with
/// an unchanged pair, so neither can return halves from different stores.
fn outlined_update<'m, 'f, 'tcx>(
    fx: &mut FunctionCx<'m, 'f, 'tcx>,
    p: Value,
    update: impl FnOnce(&mut FunctionCx<'m, 'f, 'tcx>, Value) -> Value,
) -> Value {
    let retry = fx.bcx.create_block();
    let done = fx.bcx.create_block();
    let old = fx.bcx.append_block_param(retry, Type::I128);
    let zero = fx.bcx.iconst(Type::I128, 0);
    fx.bcx.jump(retry, &[zero]);
    fx.bcx.switch_to_block(retry);
    let new = update(fx, old);
    let observed = if crate::is_win64(&fx.tcx.sess.target) {
        let expected = wide_slot(fx);
        let desired = wide_slot(fx);
        fx.bcx.store(MemFlags::NOTRAP, old, expected, 0);
        fx.bcx.store(MemFlags::NOTRAP, new, desired, 0);
        crate::asm::win64_compare_exchange_128(fx, p, expected, desired);
        fx.bcx.load(Type::I128, MemFlags::NOTRAP, expected, 0)
    } else {
        fx.lib_call("__aarch64_cas16_acq_rel", &[Type::I128, Type::I128, Type::PTR], &[Type::I128], &[old, new, p])[0]
    };
    let ok = fx.bcx.icmp(IntCC::Eq, observed, old);
    fx.bcx.brif(ok, done, &[], retry, &[observed]);
    fx.bcx.seal_block(retry);
    fx.bcx.seal_block(done);
    fx.bcx.switch_to_block(done);
    old
}

/// Read-modify-write of a 128-bit value: exchange, or a compare-exchange loop.
fn wide_atomic_rmw(fx: &mut FunctionCx<'_, '_, '_>, intrinsic: rustc_span::Symbol, p: Value, v: Value) -> Value {
    if outlined_atomics(fx) {
        return outlined_update(fx, p, |fx, old| wide_rmw_value(fx, intrinsic, old, v));
    }
    let (old_slot, new_slot) = (wide_slot(fx), wide_slot(fx));
    if intrinsic == sym::atomic_xchg {
        fx.bcx.store(MemFlags::NOTRAP, v, new_slot, 0);
        wide_atomic_call(fx, "__atomic_exchange", &[p, new_slot, old_slot]);
        return fx.bcx.load(Type::I128, MemFlags::NOTRAP, old_slot, 0);
    }
    wide_atomic_call(fx, "__atomic_load", &[p, old_slot]);
    let (retry, done) = (fx.bcx.create_block(), fx.bcx.create_block());
    fx.bcx.jump(retry, &[]);
    fx.bcx.switch_to_block(retry);
    let old = fx.bcx.load(Type::I128, MemFlags::NOTRAP, old_slot, 0);
    let new = wide_rmw_value(fx, intrinsic, old, v);
    fx.bcx.store(MemFlags::NOTRAP, new, new_slot, 0);
    let ok = wide_atomic_cas(fx, p, old_slot, new_slot);
    let ok = fx.bcx.icmp_imm(IntCC::Ne, ok, 0);
    fx.bcx.brif(ok, done, &[], retry, &[]);
    fx.bcx.seal_block(retry);
    fx.bcx.seal_block(done);
    fx.bcx.switch_to_block(done);
    fx.bcx.load(Type::I128, MemFlags::NOTRAP, old_slot, 0)
}

fn wide_rmw_value(fx: &mut FunctionCx<'_, '_, '_>, intrinsic: rustc_span::Symbol, old: Value, v: Value) -> Value {
    let pick = |fx: &mut FunctionCx<'_, '_, '_>, cc: IntCC| {
        let c = fx.bcx.icmp(cc, old, v);
        fx.bcx.select(c, old, v)
    };
    match intrinsic {
        sym::atomic_xchg => v,
        sym::atomic_xadd => fx.bcx.binary(BinaryOp::Iadd, old, v),
        sym::atomic_xsub => fx.bcx.binary(BinaryOp::Isub, old, v),
        sym::atomic_and => fx.bcx.binary(BinaryOp::Band, old, v),
        sym::atomic_or => fx.bcx.binary(BinaryOp::Bor, old, v),
        sym::atomic_xor => fx.bcx.binary(BinaryOp::Bxor, old, v),
        sym::atomic_nand => {
            let a = fx.bcx.binary(BinaryOp::Band, old, v);
            let ones = fx.iconst_bits(Type::I128, u128::MAX);
            fx.bcx.binary(BinaryOp::Bxor, a, ones)
        }
        sym::atomic_max => pick(fx, IntCC::Sgt),
        sym::atomic_min => pick(fx, IntCC::Slt),
        sym::atomic_umax => pick(fx, IntCC::Ugt),
        _ => pick(fx, IntCC::Ult),
    }
}

/// Float intrinsics; returns `None` if `name` isn't one of them.
fn codegen_float_intrinsic<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    name: &str,
    args: &[Spanned<Operand<'tcx>>],
) -> Option<Value> {
    const GENERIC: &[&str] = &[
        "fabs", "exp", "exp2", "log", "log2", "log10", "sin", "cos", "sqrt", "powi", "powf", "fma", "fmuladd", "floor",
        "ceil", "trunc", "round_ties_even", "round",
    ];
    let (base, ty) = if GENERIC.contains(&name) {
        let l = codegen_operand(fx, &args[0].node).layout();
        let t = match l.backend_repr {
            BackendRepr::Scalar(s) => fx.scalar_type(s),
            _ => return None,
        };
        if !t.is_float() {
            return None;
        }
        (name, t)
    } else if let Some(b) = name.strip_suffix("f16") {
        (b, Type::F16)
    } else if let Some(b) = name.strip_suffix("f32") {
        (b, Type::F32)
    } else {
        let b = name.strip_suffix("f64")?;
        (b, Type::F64)
    };
    let base = base.trim_end_matches('_');
    let f32 = ty == Type::F32;
    let unary = |fx: &mut FunctionCx<'_, '_, 'tcx>, op: UnaryOp| -> Value {
        let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
        fx.bcx.unary(op, ty, a)
    };
    let libcall = |fx: &mut FunctionCx<'_, '_, 'tcx>, n32: &str, n64: &str, nargs: usize| -> Value {
        let mut vals: Vec<Value> = args[..nargs].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
        if ty == Type::F16 {
            for v in &mut vals { *v = fx.bcx.unary(UnaryOp::FPromote, Type::F32, *v); }
            let v = fx.lib_call(n32, &vec![Type::F32; nargs], &[Type::F32], &vals)[0];
            return fx.bcx.unary(UnaryOp::FDemote, Type::F16, v);
        }
        let tys = vec![ty; nargs];
        fx.lib_call(if f32 { n32 } else { n64 }, &tys, &[ty], &vals)[0]
    };
    Some(match base {
        "sqrt" => unary(fx, UnaryOp::Sqrt),
        "floor" => unary(fx, UnaryOp::Floor),
        "ceil" => unary(fx, UnaryOp::Ceil),
        "trunc" => unary(fx, UnaryOp::FTrunc),
        "round" => unary(fx, UnaryOp::Round),
        "round_ties_even" | "rint" | "nearbyint" => unary(fx, UnaryOp::Nearest),
        "fabs" => unary(fx, UnaryOp::Fabs),
        "copysign" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            fx.bcx.binary(BinaryOp::Fcopysign, a, b)
        }
        "minimum_number_nsz" | "minnum" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            fx.bcx.binary(BinaryOp::Fmin, a, b)
        }
        "minimum" | "maximum" => {
            // IEEE 754-2019: NaN-propagating.
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            let op = if base == "minimum" { BinaryOp::Fmin } else { BinaryOp::Fmax };
            let m = fx.bcx.binary(op, a, b);
            let uno = fx.bcx.fcmp(whizzler_ir::FloatCC::Uno, a, b);
            let nan = fx.bcx.binary(BinaryOp::Fadd, a, b);
            fx.bcx.select(uno, nan, m)
        }
        "maximum_number_nsz" | "maxnum" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            fx.bcx.binary(BinaryOp::Fmax, a, b)
        }
        "powi" => {
            let a = codegen_operand(fx, &args[0].node).load_scalar(fx);
            let b = codegen_operand(fx, &args[1].node).load_scalar(fx);
            if ty == Type::F16 {
                let a = fx.bcx.unary(UnaryOp::FPromote, Type::F32, a);
                let v = fx.lib_call("__powisf2", &[Type::F32, Type::I32], &[Type::F32], &[a, b])[0];
                return Some(fx.bcx.unary(UnaryOp::FDemote, Type::F16, v));
            }
            let n = if f32 { "__powisf2" } else { "__powidf2" };
            fx.lib_call(n, &[ty, Type::I32], &[ty], &[a, b])[0]
        }
        "pow" | "powf" => libcall(fx, "powf", "pow", 2),
        "fma" | "fmuladd" if ty == Type::F16 => {
            let vals: Vec<Value> = args[..3].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
            fx.lib_call("__whizzler_a64_fma16", &[ty; 3], &[ty], &vals)[0]
        }
        "fma" | "fmuladd" if fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64 => {
            let vals: Vec<Value> = args[..3].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
            // fmadd Rd, Rn, Rm, Ra
            let name = format!("__whizzler_a64_raw_{:08x}_Dnma_{ty}{ty}{ty}{ty}", if f32 { 0x1F00_0000 } else { 0x1F40_0000 });
            fx.lib_call(&name, &[ty; 3], &[ty], &vals)[0]
        }
        // Fusing is optional: a `fma` call costs more than both operations.
        "fmuladd" => {
            let vals: Vec<Value> = args[..3].iter().map(|a| codegen_operand(fx, &a.node).load_scalar(fx)).collect();
            let m = fx.bcx.binary(BinaryOp::Fmul, vals[0], vals[1]);
            fx.bcx.binary(BinaryOp::Fadd, m, vals[2])
        }
        "fma" => libcall(fx, "fmaf", "fma", 3),
        "exp" => libcall(fx, "expf", "exp", 1),
        "exp2" => libcall(fx, "exp2f", "exp2", 1),
        "log" => libcall(fx, "logf", "log", 1),
        "log2" => libcall(fx, "log2f", "log2", 1),
        "log10" => libcall(fx, "log10f", "log10", 1),
        "sin" => libcall(fx, "sinf", "sin", 1),
        "cos" => libcall(fx, "cosf", "cos", 1),
        _ => return None,
    })
}

#[cfg(whizzler_rustc_1_102)]
pub(crate) type GenericArgs<'tcx> = ty::GenericArgs<'tcx>;
#[cfg(not(whizzler_rustc_1_102))]
pub(crate) type GenericArgs<'tcx> = ty::GenericArgsRef<'tcx>;

/// The ordering an atomic intrinsic is instantiated with: its const generic
/// argument `idx`, a `core::intrinsics::AtomicOrdering`.
fn atomic_order<'tcx>(args: GenericArgs<'tcx>, idx: usize) -> AtomicOrdering {
    #[cfg(not(whizzler_rustc_1_102))]
    use rustc_middle::ty::consts::ConstExt;
    let discr = args.const_at(idx).to_value().to_branch()[0].to_leaf();
    match discr.to_atomic_ordering() {
        ty::AtomicOrdering::Relaxed => AtomicOrdering::Relaxed,
        ty::AtomicOrdering::Release => AtomicOrdering::Release,
        ty::AtomicOrdering::Acquire => AtomicOrdering::Acquire,
        ty::AtomicOrdering::AcqRel => AtomicOrdering::AcqRel,
        ty::AtomicOrdering::SeqCst => AtomicOrdering::SeqCst,
    }
}

/// One ordering for a compare-exchange that covers both of its own: the one
/// on success and the one on failure, which may be stronger
/// (`compare_exchange(.., Release, Acquire)` must still acquire when it
/// fails).
fn cas_order(success: AtomicOrdering, failure: AtomicOrdering) -> AtomicOrdering {
    use AtomicOrdering::*;
    match (success, failure) {
        (SeqCst, _) | (_, SeqCst) => SeqCst,
        (Relaxed, Acquire) => Acquire,
        (Release, Acquire) => AcqRel,
        (s, _) => s,
    }
}

/// Volatile bulk memory operations. `MemOp` has no volatile flag, so the
/// optimizer may delete, merge or forward one. These emit volatile loads and
/// stores instead, which every pass must keep: inline for a small constant
/// extent, a loop otherwise. Exactly `count * elem` bytes are accessed, each
/// once, and none when that is zero.
mod volatile {
    use whizzler_ir::builder::FunctionBuilder;
    use whizzler_ir::{IntCC, MemFlags, Type, Value};

    const WORD: u64 = 8;
    /// The largest constant extent accessed without a loop.
    const INLINE_BYTES: u64 = 64;

    fn int_type_for_bytes(bytes: u64) -> Type {
        Type::int(bytes as u32 * 8).unwrap()
    }

    /// The extent in bytes, if constant.
    fn const_extent(bcx: &FunctionBuilder<'_>, count: Value, elem: u64) -> Option<u64> {
        if elem == 0 {
            return Some(0);
        }
        let n = (bcx.func.iconst_value(count)? as u64).checked_mul(elem)?;
        (n <= INLINE_BYTES).then_some(n)
    }

    /// `(offset, type)` of the accesses covering `n` bytes: words, then the
    /// tail by halves.
    fn pieces(n: u64) -> impl Iterator<Item = (i32, Type)> {
        let mut off = 0;
        std::iter::from_fn(move || {
            let left = n - off;
            let size = match left {
                0 => return None,
                WORD.. => WORD,
                _ => 1 << left.ilog2(),
            };
            let at = off as i32;
            off += size;
            Some((at, int_type_for_bytes(size)))
        })
    }

    /// The access sizes of the loops: words, then (unless the extent is a
    /// multiple of a word) units of the element's alignment, of which the
    /// extent is always a multiple.
    fn steps(count: Option<i64>, elem: u64, align: u64) -> impl Iterator<Item = u64> {
        let words = elem.wrapping_mul(count.unwrap_or(1) as u64).is_multiple_of(WORD);
        [WORD, align.min(WORD)].into_iter().take(if words { 1 } else { 2 })
    }

    /// Runs `access(offset)` for ascending offsets, `step` bytes apart, from
    /// `start` while a whole step fits below `end`. Returns the offset after
    /// the last one.
    fn ascending(
        bcx: &mut FunctionBuilder<'_>,
        start: Value,
        end: Value,
        step: u64,
        access: impl FnOnce(&mut FunctionBuilder<'_>, Value),
    ) -> Value {
        let (head, body, done) = (bcx.create_block(), bcx.create_block(), bcx.create_block());
        let off = bcx.append_block_param(head, bcx.func.pointer_type());
        bcx.jump(head, &[start]);
        bcx.switch_to_block(head);
        let left = bcx.isub(end, off);
        let more = bcx.icmp_imm(IntCC::Uge, left, step as i64);
        bcx.brif(more, body, &[], done, &[]);
        bcx.seal_block(body);
        bcx.seal_block(done);
        bcx.switch_to_block(body);
        access(bcx, off);
        let next = bcx.iadd_imm(off, step as i64);
        bcx.jump(head, &[next]);
        bcx.seal_block(head);
        bcx.switch_to_block(done);
        off
    }

    /// Runs `access(offset)` for descending offsets: from `end` down while a
    /// whole step is left. Returns the bytes left.
    fn descending(
        bcx: &mut FunctionBuilder<'_>,
        end: Value,
        step: u64,
        access: impl FnOnce(&mut FunctionBuilder<'_>, Value),
    ) -> Value {
        let (head, body, done) = (bcx.create_block(), bcx.create_block(), bcx.create_block());
        let left = bcx.append_block_param(head, bcx.func.pointer_type());
        bcx.jump(head, &[end]);
        bcx.switch_to_block(head);
        let more = bcx.icmp_imm(IntCC::Uge, left, step as i64);
        bcx.brif(more, body, &[], done, &[]);
        bcx.seal_block(body);
        bcx.seal_block(done);
        bcx.switch_to_block(body);
        let off = bcx.iadd_imm(left, -(step as i64));
        access(bcx, off);
        bcx.jump(head, &[off]);
        bcx.seal_block(head);
        bcx.switch_to_block(done);
        left
    }

    /// Copies `count` elements of `elem` bytes; with `overlap`, like `memmove`.
    pub(super) fn copy(bcx: &mut FunctionBuilder<'_>, overlap: bool, dst: Value, src: Value, count: Value, elem: u64, align: u64) {
        copy_with(bcx, overlap, dst, src, count, elem, align, MemFlags::VOLATILE, MemFlags::VOLATILE);
    }

    pub(super) fn copy_with(
        bcx: &mut FunctionBuilder<'_>,
        overlap: bool,
        dst: Value,
        src: Value,
        count: Value,
        elem: u64,
        align: u64,
        load_flags: MemFlags,
        store_flags: MemFlags,
    ) {
        if let Some(n) = const_extent(bcx, count, elem) {
            // Everything is read before anything is written.
            let vals: Vec<_> = pieces(n).map(|(off, ty)| (off, bcx.load(ty, load_flags, src, off))).collect();
            for (off, v) in vals {
                bcx.store(store_flags, v, dst, off);
            }
            return;
        }
        let bytes = bcx.imul_imm(count, elem as i64);
        let known = bcx.func.iconst_value(count);
        let access = |step: u64| {
            move |bcx: &mut FunctionBuilder<'_>, off: Value| {
                let (s, d) = (bcx.iadd(src, off), bcx.iadd(dst, off));
                let v = bcx.load(int_type_for_bytes(step), load_flags, s, 0);
                bcx.store(store_flags, v, d, 0);
            }
        };
        let forward = |bcx: &mut FunctionBuilder<'_>| {
            let ptr = bcx.func.pointer_type();
            let mut off = bcx.iconst(ptr, 0);
            for step in steps(known, elem, align) {
                off = ascending(bcx, off, bytes, step, access(step));
            }
        };
        if !overlap {
            return forward(bcx);
        }
        // Ascending, every byte is read before it is overwritten unless
        // `dst` lies inside the source. Then descending does: words from
        // the end, the rest of the start last.
        let (up, down, done) = (bcx.create_block(), bcx.create_block(), bcx.create_block());
        let dist = bcx.isub(dst, src);
        let safe = bcx.icmp(IntCC::Uge, dist, bytes);
        bcx.brif(safe, up, &[], down, &[]);
        bcx.seal_block(up);
        bcx.seal_block(down);
        bcx.switch_to_block(up);
        forward(bcx);
        bcx.jump(done, &[]);
        bcx.switch_to_block(down);
        let mut left = bytes;
        for step in steps(known, elem, align) {
            left = descending(bcx, left, step, access(step));
        }
        bcx.jump(done, &[]);
        bcx.seal_block(done);
        bcx.switch_to_block(done);
    }

    /// Sets the bytes of `count` elements of `elem` bytes to `byte` (an i8).
    pub(super) fn set(bcx: &mut FunctionBuilder<'_>, dst: Value, byte: Value, count: Value, elem: u64, align: u64) {
        // The byte repeated in a word.
        let word = bcx.int_cast(byte, Type::I64, false);
        let word = bcx.imul_imm(word, 0x0101_0101_0101_0101);
        let fill = |bcx: &mut FunctionBuilder<'_>, ty: Type| if ty == Type::I8 { byte } else { bcx.int_cast(word, ty, false) };
        if let Some(n) = const_extent(bcx, count, elem) {
            for (off, ty) in pieces(n) {
                let v = fill(bcx, ty);
                bcx.store(MemFlags::VOLATILE, v, dst, off);
            }
            return;
        }
        let bytes = bcx.imul_imm(count, elem as i64);
        let known = bcx.func.iconst_value(count);
        let ptr = bcx.func.pointer_type();
        let mut off = bcx.iconst(ptr, 0);
        for step in steps(known, elem, align) {
            let v = fill(bcx, int_type_for_bytes(step));
            off = ascending(bcx, off, bytes, step, |bcx, off| {
                let d = bcx.iadd(dst, off);
                bcx.store(MemFlags::VOLATILE, v, d, 0);
            });
        }
    }

}
