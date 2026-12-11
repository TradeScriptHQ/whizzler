//! Recognize one byte of a reflected IEEE or Castagnoli CRC in scalar IR.
use crate::{BinaryOp, Function, InstData, UnaryOp, Value};

/// Recover the accumulator before eight steps of `(s >> 1) ^ (poly & -(s & 1))`.
/// The caller specifies which integer constants it can fold.
pub fn reflected_byte(
    f: &Function,
    mut xor: [Value; 2],
    constant: impl Fn(Value) -> Option<u64>,
) -> Option<(Value, u32)> {
    let binary = |v, op| match *f.value_inst_data(v)? {
        InstData::Binary { op: actual, args } if actual == op => Some(args),
        _ => None,
    };
    let mask = |v| {
        let [a, b] = binary(v, BinaryOp::Band)?;
        constant(b)
            .map(|k| (a, k))
            .or_else(|| constant(a).map(|k| (b, k)))
    };
    let mut polynomial = None;
    let mut required_shift = None;
    for step in 0..8 {
        let (shift, feedback) = if binary(xor[0], BinaryOp::Ushr).is_some() {
            (xor[0], xor[1])
        } else {
            (xor[1], xor[0])
        };
        if required_shift.is_some_and(|v| v != shift) {
            return None;
        }
        let [state, amount] = binary(shift, BinaryOp::Ushr)?;
        let (neg, poly) = mask(feedback)?;
        if constant(amount) != Some(1)
            || !matches!(poly, 0xedb8_8320 | 0x82f6_3b78)
            || polynomial.is_some_and(|p| p != poly)
        {
            return None;
        }
        polynomial = Some(poly);
        let InstData::Unary {
            op: UnaryOp::Ineg,
            arg,
            ..
        } = *f.value_inst_data(neg)?
        else {
            return None;
        };
        let (bit_source, 1) = mask(arg)? else {
            return None;
        };
        // Both polynomials are even. The preceding shift and its XOR
        // have identical low bits, so either may supply this bit test.
        required_shift = (bit_source != state).then_some(bit_source);
        if step == 7 {
            return required_shift.is_none().then_some((state, poly as u32));
        }
        xor = binary(state, BinaryOp::Bxor)?;
    }
    None
}

/// Split the XOR of a 32-bit accumulator and a zero-extended byte.
pub fn byte_input(f: &Function, state: Value) -> Option<(Value, Value)> {
    let InstData::Binary {
        op: BinaryOp::Bxor,
        args: [a, b],
    } = *f.value_inst_data(state)?
    else {
        return None;
    };
    for (acc, value) in [(a, b), (b, a)] {
        if let Some(&InstData::Unary {
            op: UnaryOp::Uext,
            arg,
            ty: crate::Type::I32,
        }) = f.value_inst_data(value)
            && f.value_type(arg) == crate::Type::I8
        {
            return Some((acc, arg));
        }
    }
    None
}
