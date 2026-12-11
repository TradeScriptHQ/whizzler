//! Constant folding of every pure operation, exactly per the IR semantics
//! (wrapping arithmetic, shift amounts modulo the width, saturating
//! float->int conversions, i8 0/1 flags). Values are bit patterns in `u128`
//! (integers zero-extended, floats as raw bits). Operations with undefined
//! behaviour (division by zero, `MIN / -1`) are not folded.

use whizzler_ir::*;

use crate::util::{mask, sign_extend};

fn smin_of(ty: Type) -> i128 {
    if ty.bits() == 128 { i128::MIN } else { -(1i128 << (ty.bits() - 1)) }
}
fn smax_of(ty: Type) -> i128 {
    if ty.bits() == 128 { i128::MAX } else { (1i128 << (ty.bits() - 1)) - 1 }
}

fn f32_from_bits(b: u128) -> f32 {
    f32::from_bits(b as u32)
}
fn f64_from_bits(b: u128) -> f64 {
    f64::from_bits(b as u64)
}

fn mulhi_u128(a: u128, b: u128) -> u128 {
    let (al, ah) = (a & u64::MAX as u128, a >> 64);
    let (bl, bh) = (b & u64::MAX as u128, b >> 64);
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let hh = ah * bh;
    let carry = ((ll >> 64) + (lh & u64::MAX as u128) + (hl & u64::MAX as u128)) >> 64;
    hh + (lh >> 64) + (hl >> 64) + carry
}

pub fn unary(op: UnaryOp, from: Type, to: Type, x: u128) -> Option<u128> {
    if from == Type::F16 || to == Type::F16 { return None; }
    use UnaryOp::*;
    let w = from.bits();
    let x = if from.is_int() { mask(from, x) } else { x };
    // The NaN of an invalid operation is the target's (see `binary`).
    if op == Sqrt {
        let (nan_in, nan_out) = if from == Type::F32 {
            (f32_from_bits(x).is_nan(), f32_from_bits(x).sqrt().is_nan())
        } else {
            (f64_from_bits(x).is_nan(), f64_from_bits(x).sqrt().is_nan())
        };
        if nan_out && !nan_in {
            return None;
        }
    }
    let fl = |r32: fn(f32) -> f32, r64: fn(f64) -> f64| -> u128 {
        if from == Type::F32 { r32(f32_from_bits(x)).to_bits() as u128 } else { r64(f64_from_bits(x)).to_bits() as u128 }
    };
    Some(match op {
        Ineg => mask(to, x.wrapping_neg()),
        Bnot => mask(to, !x),
        Clz => (x.leading_zeros() - (128 - w)) as u128,
        Ctz => {
            if x == 0 {
                w as u128
            } else {
                x.trailing_zeros() as u128
            }
        }
        Popcnt => x.count_ones() as u128,
        Bswap => x.swap_bytes() >> (128 - w),
        Bitrev => x.reverse_bits() >> (128 - w),
        Sext => mask(to, sign_extend(from, x) as u128),
        Uext => x,
        Trunc => mask(to, x),
        NonNull => x,
        Fneg => fl(|a| -a, |a| -a),
        Fabs => fl(f32::abs, f64::abs),
        Sqrt => fl(f32::sqrt, f64::sqrt),
        Floor => fl(f32::floor, f64::floor),
        Ceil => fl(f32::ceil, f64::ceil),
        FTrunc => fl(f32::trunc, f64::trunc),
        Nearest => fl(f32::round_ties_even, f64::round_ties_even),
        Round => fl(f32::round, f64::round),
        SToF => {
            let s = sign_extend(from, x);
            if to == Type::F32 { (s as f32).to_bits() as u128 } else { (s as f64).to_bits() as u128 }
        }
        UToF => {
            if to == Type::F32 {
                (x as f32).to_bits() as u128
            } else {
                (x as f64).to_bits() as u128
            }
        }
        FToSSat | FToUSat => {
            let v = if from == Type::F32 { f32_from_bits(x) as f64 } else { f64_from_bits(x) };
            let signed = op == FToSSat;
            match (to, signed) {
                (Type::I8, true) => v as i8 as u8 as u128,
                (Type::I16, true) => v as i16 as u16 as u128,
                (Type::I32, true) => v as i32 as u32 as u128,
                (Type::I64, true) => v as i64 as u64 as u128,
                (Type::I128, true) => v as i128 as u128,
                (Type::I8, false) => v as u8 as u128,
                (Type::I16, false) => v as u16 as u128,
                (Type::I32, false) => v as u32 as u128,
                (Type::I64, false) => v as u64 as u128,
                (_, false) => v as u128,
                _ => return None,
            }
        }
        FPromote => (f32_from_bits(x) as f64).to_bits() as u128,
        FDemote => (f64_from_bits(x) as f32).to_bits() as u128,
        Bitcast => {
            if to.is_float() {
                x
            } else {
                mask(to, x)
            }
        }
    })
}

/// Folds a binary op; `None` for undefined behaviour.
pub fn binary(op: BinaryOp, ty: Type, a: u128, b: u128) -> Option<u128> {
    if ty == Type::F16 { return None; }
    use BinaryOp::*;
    let w = ty.bits();
    if matches!(op, Fmin | Fmax) {
        return Some(float_minmax_bits(ty, a, b, op == Fmax));
    }
    if op.is_float() {
        // A NaN an arithmetic operation makes is the target's, not the
        // host's: an invalid operation (`0/0`, `inf - inf`) gives the
        // default NaN with the sign clear on AArch64 and set on x86, and of
        // two different NaN operands they do not return the same one. Left
        // to run time (the sign is observable: `fcopysign`, `bitcast`).
        if matches!(op, Fadd | Fsub | Fmul | Fdiv) {
            let (nx, ny, nr) = if ty == Type::F32 {
                let (x, y) = (f32_from_bits(a), f32_from_bits(b));
                let r = match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    _ => x / y,
                };
                (x.is_nan(), y.is_nan(), r.is_nan())
            } else {
                let (x, y) = (f64_from_bits(a), f64_from_bits(b));
                let r = match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    _ => x / y,
                };
                (x.is_nan(), y.is_nan(), r.is_nan())
            };
            if nr && ((!nx && !ny) || (nx && ny && a != b)) {
                return None;
            }
        }
        let r = if ty == Type::F32 {
            let (x, y) = (f32_from_bits(a), f32_from_bits(b));
            (match op {
                Fadd => x + y,
                Fsub => x - y,
                Fmul => x * y,
                Fdiv => x / y,
                _ => x.copysign(y),
            })
            .to_bits() as u128
        } else {
            let (x, y) = (f64_from_bits(a), f64_from_bits(b));
            (match op {
                Fadd => x + y,
                Fsub => x - y,
                Fmul => x * y,
                Fdiv => x / y,
                _ => x.copysign(y),
            })
            .to_bits() as u128
        };
        return Some(r);
    }
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sign_extend(ty, a), sign_extend(ty, b));
    let amt = (b % w as u128) as u32;
    Some(match op {
        Iadd => mask(ty, a.wrapping_add(b)),
        Isub => mask(ty, a.wrapping_sub(b)),
        Imul => mask(ty, a.wrapping_mul(b)),
        Umulhi => {
            if w == 128 {
                mulhi_u128(a, b)
            } else {
                mask(ty, a.wrapping_mul(b) >> w)
            }
        }
        Smulhi => {
            if w == 128 {
                let mut h = mulhi_u128(a, b);
                if sa < 0 {
                    h = h.wrapping_sub(b);
                }
                if sb < 0 {
                    h = h.wrapping_sub(a);
                }
                h
            } else {
                mask(ty, (sa.wrapping_mul(sb) >> w) as u128)
            }
        }
        Udiv => a.checked_div(b)?,
        Urem => a.checked_rem(b)?,
        Sdiv | Srem => {
            if b == 0 || (sa == smin_of(ty) && sb == -1) {
                return None;
            }
            mask(ty, if op == Sdiv { sa / sb } else { sa % sb } as u128)
        }
        Band => a & b,
        Bor => a | b,
        Bxor => a ^ b,
        Ishl => mask(ty, a << amt),
        Ushr => a >> amt,
        Sshr => mask(ty, (sa >> amt) as u128),
        Rotl => {
            if amt == 0 {
                a
            } else {
                mask(ty, (a << amt) | (a >> (w - amt)))
            }
        }
        Rotr => {
            if amt == 0 {
                a
            } else {
                mask(ty, (a >> amt) | (a << (w - amt)))
            }
        }
        Smin => {
            if sa < sb {
                a
            } else {
                b
            }
        }
        Smax => {
            if sa > sb {
                a
            } else {
                b
            }
        }
        Umin => a.min(b),
        Umax => a.max(b),
        Sqdmulh | Sqrdmulh => {
            let round = if op == Sqrdmulh { 1i128 << (w - 1) } else { 0 };
            let r = (2 * sa * sb + round) >> w;
            mask(ty, r.min(smax_of(ty)) as u128)
        }
        _ => unreachable!(),
    })
}

/// `(value, overflowed)`.
pub fn overflow(op: OverflowOp, ty: Type, a: u128, b: u128) -> (u128, bool) {
    use OverflowOp::*;
    let w = ty.bits();
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sign_extend(ty, a), sign_extend(ty, b));
    let sfit = |v: i128| v < smin_of(ty) || v > smax_of(ty);
    if w == 128 {
        return match op {
            Uadd => a.overflowing_add(b),
            Usub => a.overflowing_sub(b),
            Umul => a.overflowing_mul(b),
            Sadd => {
                let (r, o) = sa.overflowing_add(sb);
                (r as u128, o)
            }
            Ssub => {
                let (r, o) = sa.overflowing_sub(sb);
                (r as u128, o)
            }
            Smul => {
                let (r, o) = sa.overflowing_mul(sb);
                (r as u128, o)
            }
        };
    }
    match op {
        Uadd => {
            let r = a + b;
            (mask(ty, r), r != mask(ty, r))
        }
        Usub => (mask(ty, a.wrapping_sub(b)), b > a),
        Umul => {
            let r = a * b; // a, b < 2^64
            (mask(ty, r), r != mask(ty, r))
        }
        Sadd => {
            let r = sa + sb;
            (mask(ty, r as u128), sfit(r))
        }
        Ssub => {
            let r = sa - sb;
            (mask(ty, r as u128), sfit(r))
        }
        Smul => {
            let r = sa * sb;
            (mask(ty, r as u128), sfit(r))
        }
    }
}

pub fn icmp(cc: IntCC, ty: Type, a: u128, b: u128) -> bool {
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sign_extend(ty, a), sign_extend(ty, b));
    match cc {
        IntCC::Eq => a == b,
        IntCC::Ne => a != b,
        IntCC::Ult => a < b,
        IntCC::Ule => a <= b,
        IntCC::Ugt => a > b,
        IntCC::Uge => a >= b,
        IntCC::Slt => sa < sb,
        IntCC::Sle => sa <= sb,
        IntCC::Sgt => sa > sb,
        IntCC::Sge => sa >= sb,
    }
}

/// Inclusive bounds for a lower and an upper integer comparison. The
/// caller checks whether the bounds are ordered, using the returned signedness.
pub(crate) fn inclusive_bounds(
    ty: Type,
    (lower, lo): (IntCC, u128),
    (upper, hi): (IntCC, u128),
) -> Option<(u128, u128, bool)> {
    use IntCC::*;
    if lower.is_signed() != upper.is_signed() && lower != Ne && upper != Ne {
        return None;
    }
    let signed = lower.is_signed() || upper.is_signed();
    let (min, max) = if signed {
        (signed_min_bits(ty), signed_max_bits(ty))
    } else {
        (0, mask(ty, u128::MAX))
    };
    // A strict comparison at an extreme can already have become `ne`.
    let lo = match lower {
        Uge | Sge => lo,
        Ugt | Sgt if lo != max => mask(ty, lo.wrapping_add(1)),
        Ne if lo == min => mask(ty, lo.wrapping_add(1)),
        _ => return None,
    };
    let hi = match upper {
        Ule | Sle => hi,
        Ult | Slt if hi != min => mask(ty, hi.wrapping_sub(1)),
        Ne if hi == max => mask(ty, hi.wrapping_sub(1)),
        _ => return None,
    };
    Some((lo, hi, signed))
}

pub fn fcmp(cc: FloatCC, ty: Type, a: u128, b: u128) -> bool {
    // Decode binary16 numerically; its raw bits are not a binary64 value.
    let half = |v: u128| {
        let b = v as u16;
        let e = (b >> 10) & 31;
        let m = (b & 1023) as f64;
        let x = if e == 31 {
            if m == 0.0 { f64::INFINITY } else { f64::NAN }
        } else if e == 0 {
            m * 2f64.powi(-24)
        } else {
            (1024.0 + m) * 2f64.powi(e as i32 - 25)
        };
        if b & 0x8000 != 0 { -x } else { x }
    };
    let (x, y) = if ty == Type::F16 {
        (half(a), half(b))
    } else if ty == Type::F32 {
        (f32_from_bits(a) as f64, f32_from_bits(b) as f64)
    } else {
        (f64_from_bits(a), f64_from_bits(b))
    };
    match cc {
        FloatCC::Eq => x == y,
        FloatCC::Ne => x != y,
        FloatCC::Lt => x < y,
        FloatCC::Le => x <= y,
        FloatCC::Gt => x > y,
        FloatCC::Ge => x >= y,
        FloatCC::Ord => !(x.is_nan() || y.is_nan()),
        FloatCC::Uno => x.is_nan() || y.is_nan(),
    }
}

/// Minimum and maximum signed values of `ty` as bit patterns.
pub fn signed_min_bits(ty: Type) -> u128 {
    mask(ty, smin_of(ty) as u128)
}
pub fn signed_max_bits(ty: Type) -> u128 {
    mask(ty, smax_of(ty) as u128)
}

// ------------------------------------------------------------------ vectors
//
// Lane-wise folding of the 128-bit vector instructions, following the
// interpreter's reference semantics (`whizzler_interp::eval`): a `v128` value is
// a `u128` with lane 0 in the least significant bits.

/// Lane `i` of `v` viewed as `shape` (zero-extended bits).
#[inline]
pub fn lane(shape: VecShape, v: u128, i: u32) -> u128 {
    mask(shape.lane_type(), v >> (i * shape.lane_bits()))
}

/// `v` with lane `i` replaced by `x`.
#[inline]
pub fn set_lane(shape: VecShape, v: u128, i: u32, x: u128) -> u128 {
    let w = shape.lane_bits();
    let m = mask(shape.lane_type(), u128::MAX) << (i * w);
    (v & !m) | ((x << (i * w)) & m)
}

pub fn vsplat(shape: VecShape, x: u128) -> u128 {
    (0..shape.lanes()).fold(0, |v, i| set_lane(shape, v, i, x))
}

fn lanewise(shape: VecShape, mut f: impl FnMut(u32) -> Option<u128>) -> Option<u128> {
    let mut v = 0;
    for i in 0..shape.lanes() {
        v = set_lane(shape, v, i, f(i)?);
    }
    Some(v)
}

/// Lane-wise unary op; for conversions `shape` is the result shape and the
/// operand has same-width lanes of the other kind.
pub fn vunary(op: UnaryOp, shape: VecShape, x: u128) -> Option<u128> {
    let from = match op {
        UnaryOp::SToF | UnaryOp::UToF => shape.as_int(),
        UnaryOp::FToSSat | UnaryOp::FToUSat => shape.as_float()?,
        _ => shape,
    };
    lanewise(shape, |i| unary(op, from.lane_type(), shape.lane_type(), lane(from, x, i)))
}

pub fn vbinary(op: BinaryOp, shape: VecShape, a: u128, b: u128) -> Option<u128> {
    if op.can_trap() {
        return None;
    }
    if op == BinaryOp::Swizzle {
        return lanewise(shape, |i| {
            let k = lane(shape, b, i);
            Some(if k < 16 { lane(shape, a, k as u32) } else { 0 })
        });
    }
    lanewise(shape, |i| binary(op, shape.lane_type(), lane(shape, a, i), lane(shape, b, i)))
}

pub fn vicmp(cc: IntCC, shape: VecShape, a: u128, b: u128) -> u128 {
    let t = shape.lane_type();
    let ones = mask(t, u128::MAX);
    lanewise(shape, |i| Some(if icmp(cc, t, lane(shape, a, i), lane(shape, b, i)) { ones } else { 0 })).unwrap()
}

pub fn vfcmp(cc: FloatCC, shape: VecShape, a: u128, b: u128) -> u128 {
    let t = shape.lane_type();
    let ones = mask(t, u128::MAX);
    lanewise(shape, |i| Some(if fcmp(cc, t, lane(shape, a, i), lane(shape, b, i)) { ones } else { 0 })).unwrap()
}

#[inline]
pub fn vselect(m: u128, a: u128, b: u128) -> u128 {
    (m & a) | (!m & b)
}

pub fn shuffle(a: u128, b: u128, idx: &[u8; 16]) -> u128 {
    let mut r = 0u128;
    for (i, &k) in idx.iter().enumerate() {
        let byte = if k < 16 { (a >> (k * 8)) & 0xff } else { (b >> ((k - 16) * 8)) & 0xff };
        r |= byte << (i * 8);
    }
    r
}

/// Sequential left fold over the lanes: `op(op(l0, l1), l2) ...`.
pub fn vreduce(op: BinaryOp, shape: VecShape, v: u128) -> Option<u128> {
    let t = shape.lane_type();
    let mut acc = lane(shape, v, 0);
    for i in 1..shape.lanes() {
        acc = binary(op, t, acc, lane(shape, v, i))?;
    }
    Some(acc)
}

/// If every lane of `v` (as `shape`) holds the same bits, those bits.
pub fn splat_value(shape: VecShape, v: u128) -> Option<u128> {
    let x = lane(shape, v, 0);
    (vsplat(shape, x) == v).then_some(x)
}
