//! Magic numbers for division by constants (Granlund & Montgomery 1994;
//! Hacker's Delight ch. 10).

/// Unsigned division of a `n`-bit value known to be `< 2^input_bits` by `d`
/// (not a power of two, `1 < d < 2^n`, `n <= 64`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UMagic {
    /// `q = umulhi(x >> pre, m) >> post`
    Simple { pre: u32, m: u128, post: u32 },
    /// `t = umulhi(x, m); q = (((x - t) >> 1) + t) >> post`
    Add { m: u128, post: u32 },
}

fn ceil_log2(d: u128) -> u32 {
    128 - (d - 1).leading_zeros()
}

/// Finds `(m, s)` with `m < 2^n` such that `floor(x * m / 2^(n+s)) == x / d`
/// for all `x < 2^input_bits`.
fn find_simple(d: u128, n: u32, input_bits: u32) -> Option<(u128, u32)> {
    // For 2^s >= d the multiplier no longer fits n bits. This also keeps
    // n+s <= 127, including divisors in the top half of the u64 range.
    for s in 0..ceil_log2(d) {
        let p = 1u128 << (n + s);
        let m = p.div_ceil(d);
        let e = m * d - p;
        // x*e < p keeps the quotient exact even when x % d == d-1.
        let bound = 1u128 << (n + s - input_bits);
        if e > bound {
            continue;
        }
        // A bounded dividend can leave precision to spare. Round up to a
        // single nonzero halfword when the same error proof still holds.
        // AArch64 then materializes the reciprocal with one MOVZ.
        if input_bits < n && m > u16::MAX as u128 {
            let unit = 1u128 << (m.ilog2() / 16 * 16);
            let short = (m + unit - 1) & !(unit - 1);
            if short < (1u128 << n) && short * d - p <= bound {
                return Some((short, s));
            }
        }
        return Some((m, s));
    }
    None
}

pub fn unsigned(d: u64, n: u32, input_bits: u32) -> UMagic {
    let d = d as u128;
    debug_assert!(d > 1 && !d.is_power_of_two() && n <= 64 && d < (1u128 << n) && input_bits <= n);
    if let Some((m, s)) = find_simple(d, n, input_bits) {
        return UMagic::Simple { pre: 0, m, post: s };
    }
    let tz = d.trailing_zeros();
    if tz > 0
        && let Some((m, s)) = find_simple(d >> tz, n, input_bits.saturating_sub(tz))
    {
        return UMagic::Simple { pre: tz, m, post: s };
    }
    let l = ceil_log2(d);
    // ceil(2^(n+l)/d) - 2^n, without forming 2^128 for a large u64 d.
    let m = (((1u128 << l) - d) << n).div_ceil(d);
    UMagic::Add { m, post: l - 1 }
}

/// Signed magic for `n`-bit division by `d` (`|d| >= 2`, not a power of two).
/// Returns `(m, s)` with `m` an `n`-bit pattern (sign matters).
/// `q = smulhi(x, m); if d > 0 && m < 0 { q += x }; if d < 0 && m > 0 { q -= x };
///  q >>= s (arith); q += q >>> (n-1)`.
pub fn signed(d: i64, n: u32) -> (u128, u32) {
    let maskn: u128 = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
    let two_n1: u128 = 1u128 << (n - 1);
    let ad: u128 = (d as i128).unsigned_abs();
    let t: u128 = two_n1 + if d < 0 { 1 } else { 0 };
    let anc = t - 1 - t % ad;
    let mut p = n - 1;
    let mut q1 = two_n1 / anc;
    let mut r1 = two_n1 - q1 * anc;
    let mut q2 = two_n1 / ad;
    let mut r2 = two_n1 - q2 * ad;
    loop {
        p += 1;
        q1 = (2 * q1) & maskn;
        r1 = (2 * r1) & maskn;
        if r1 >= anc {
            q1 = (q1 + 1) & maskn;
            r1 = (r1 - anc) & maskn;
        }
        q2 = (2 * q2) & maskn;
        r2 = (2 * r2) & maskn;
        if r2 >= ad {
            q2 = (q2 + 1) & maskn;
            r2 = (r2 - ad) & maskn;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = (q2 + 1) & maskn;
    if d < 0 {
        m = m.wrapping_neg() & maskn;
    }
    (m, p - n)
}
