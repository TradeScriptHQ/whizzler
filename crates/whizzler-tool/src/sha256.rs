//! SHA-256, used for every key and content address in the build store.
//!
//! No dependency: a portable implementation plus the ARMv8 SHA-2
//! instructions or x86 SHA-NI when the CPU has them. Large one-shot hashes can use the
//! operating system's CPU-dispatched SHA-256 implementation.

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn compress_soft(state: &mut [u32; 8], blocks: &[u8]) {
    for block in blocks.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2")]
unsafe fn compress_hw(state: &mut [u32; 8], blocks: &[u8]) {
    use std::arch::aarch64::*;
    unsafe {
        let mut abcd = vld1q_u32(state.as_ptr());
        let mut efgh = vld1q_u32(state.as_ptr().add(4));
        for block in blocks.as_chunks::<64>().0 {
            let (abcd0, efgh0) = (abcd, efgh);
            let mut m = [
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr()))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(16)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(32)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(48)))),
            ];
            let mut round = |msg, k: &[u32; 4]| {
                let wk = vaddq_u32(msg, vld1q_u32(k.as_ptr()));
                let prev = abcd;
                abcd = vsha256hq_u32(abcd, efgh, wk);
                efgh = vsha256h2q_u32(efgh, prev, wk);
            };
            // Each pair of SHA instructions consumes four words. The last 16 are already scheduled.
            let (constants, _) = K.as_chunks::<4>();
            for k in &constants[..12] {
                round(m[0], k);
                let next = vsha256su1q_u32(vsha256su0q_u32(m[0], m[1]), m[2], m[3]);
                m = [m[1], m[2], m[3], next];
            }
            for (msg, k) in m.into_iter().zip(&constants[12..]) {
                round(msg, k);
            }
            abcd = vaddq_u32(abcd, abcd0);
            efgh = vaddq_u32(efgh, efgh0);
        }
        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}

/// SHA-NI (x86-64): two rounds per `sha256rnds2`, the message schedule in `sha256msg1`/`sha256msg2`. The state is
/// kept as ABEF and CDGH, as the instructions want it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn compress_x86(state: &mut [u32; 8], blocks: &[u8]) {
    use std::arch::x86_64::*;
    // SAFETY (whole body): the caller detected the features; loads and stores are unaligned on in-bounds slices.
    unsafe {
        let mask = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0bu64 as i64, 0x0405_0607_0001_0203u64 as i64);
        let p = state.as_ptr() as *const __m128i;
        let dcba = _mm_loadu_si128(p);
        let efgh = _mm_shuffle_epi32(_mm_loadu_si128(p.add(1)), 0x1B);
        let cdab = _mm_shuffle_epi32(dcba, 0xB1);
        let mut abef = _mm_alignr_epi8(cdab, efgh, 8);
        let mut cdgh = _mm_blend_epi16(efgh, cdab, 0xF0);
        macro_rules! rounds4 {
            ($w:expr, $i:expr) => {{
                let t1 = _mm_add_epi32($w, _mm_loadu_si128(K.as_ptr().add($i * 4) as *const __m128i));
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, t1);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(t1, 0x0E));
            }};
        }
        macro_rules! schedule {
            ($v0:expr, $v1:expr, $v2:expr, $v3:expr) => {
                _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32($v0, $v1), _mm_alignr_epi8($v3, $v2, 4)), $v3)
            };
        }
        for block in blocks.as_chunks::<64>().0 {
            let (abef0, cdgh0) = (abef, cdgh);
            let d = block.as_ptr() as *const __m128i;
            let mut w0 = _mm_shuffle_epi8(_mm_loadu_si128(d), mask);
            let mut w1 = _mm_shuffle_epi8(_mm_loadu_si128(d.add(1)), mask);
            let mut w2 = _mm_shuffle_epi8(_mm_loadu_si128(d.add(2)), mask);
            let mut w3 = _mm_shuffle_epi8(_mm_loadu_si128(d.add(3)), mask);
            rounds4!(w0, 0);
            rounds4!(w1, 1);
            rounds4!(w2, 2);
            rounds4!(w3, 3);
            let mut w4 = schedule!(w0, w1, w2, w3);
            rounds4!(w4, 4);
            w0 = schedule!(w1, w2, w3, w4);
            rounds4!(w0, 5);
            w1 = schedule!(w2, w3, w4, w0);
            rounds4!(w1, 6);
            w2 = schedule!(w3, w4, w0, w1);
            rounds4!(w2, 7);
            w3 = schedule!(w4, w0, w1, w2);
            rounds4!(w3, 8);
            w4 = schedule!(w0, w1, w2, w3);
            rounds4!(w4, 9);
            w0 = schedule!(w1, w2, w3, w4);
            rounds4!(w0, 10);
            w1 = schedule!(w2, w3, w4, w0);
            rounds4!(w1, 11);
            w2 = schedule!(w3, w4, w0, w1);
            rounds4!(w2, 12);
            w3 = schedule!(w4, w0, w1, w2);
            rounds4!(w3, 13);
            w4 = schedule!(w0, w1, w2, w3);
            rounds4!(w4, 14);
            w0 = schedule!(w1, w2, w3, w4);
            rounds4!(w0, 15);
            abef = _mm_add_epi32(abef, abef0);
            cdgh = _mm_add_epi32(cdgh, cdgh0);
        }
        let feba = _mm_shuffle_epi32(abef, 0x1B);
        let dchg = _mm_shuffle_epi32(cdgh, 0xB1);
        let q = state.as_mut_ptr() as *mut __m128i;
        _mm_storeu_si128(q, _mm_blend_epi16(feba, dchg, 0xF0));
        _mm_storeu_si128(q.add(1), _mm_alignr_epi8(dchg, feba, 8));
    }
}

fn compress(state: &mut [u32; 8], blocks: &[u8], soft: bool) {
    #[cfg(target_arch = "aarch64")]
    if !soft && std::arch::is_aarch64_feature_detected!("sha2") {
        // SAFETY: the feature was just detected.
        unsafe { compress_hw(state, blocks) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if !soft && std::arch::is_x86_feature_detected!("sha") && std::arch::is_x86_feature_detected!("sse4.1") {
        // SAFETY: the features were just detected.
        unsafe { compress_x86(state, blocks) };
        return;
    }
    let _ = soft;
    compress_soft(state, blocks);
}

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
    soft: bool,
    /// The fields hashed so far, when debugging a key (`WHIZZLER_KEY_TRACE`).
    pub trace: Option<String>,
}

impl Sha256 {
    pub fn new() -> Sha256 {
        Sha256 {
            state: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0; 64],
            buf_len: 0,
            total: 0,
            soft: false,
            trace: None,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total += data.len() as u64;
        if self.buf_len > 0 {
            let n = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + n].copy_from_slice(&data[..n]);
            self.buf_len += n;
            data = &data[n..];
            if self.buf_len < 64 {
                return;
            }
            compress(&mut self.state, &self.buf, self.soft);
            self.buf_len = 0;
        }
        let whole = data.len() / 64 * 64;
        if whole != 0 {
            compress(&mut self.state, &data[..whole], self.soft);
        }
        let rest = &data[whole..];
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len();
    }

    /// A length-prefixed field: `field("ab") + field("c")` never collides
    /// with `field("a") + field("bc")`.
    pub fn field(&mut self, data: impl AsRef<[u8]>) {
        let data = data.as_ref();
        if let Some(t) = &mut self.trace {
            t.push_str(&String::from_utf8_lossy(data));
            t.push('\n');
        }
        let len = (data.len() as u64).to_le_bytes();
        let start = self.buf_len;
        // Most fields fit in the pending block. Copy the header and value
        // together without running the streaming update path twice.
        if data.len() < 56usize.saturating_sub(start) {
            let end = start + len.len() + data.len();
            self.buf[start..start + len.len()].copy_from_slice(&len);
            self.buf[start + len.len()..end].copy_from_slice(data);
            self.buf_len = end;
            self.total += (len.len() + data.len()) as u64;
            return;
        }
        self.update(&len);
        self.update(data);
    }

    pub fn finish(mut self) -> [u8; 32] {
        let bits = self.total.wrapping_mul(8);
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let pad_len = if self.buf_len < 56 { 56 - self.buf_len } else { 120 - self.buf_len };
        pad[pad_len..pad_len + 8].copy_from_slice(&bits.to_be_bytes());
        self.update(&pad[..pad_len + 8]);
        debug_assert_eq!(self.buf_len, 0);
        let mut out = [0u8; 32];
        for (i, s) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&s.to_be_bytes());
        }
        out
    }

    pub fn hex(self) -> String {
        hex(&self.finish())
    }
}

const HEX: &[u8; 16] = b"0123456789abcdef";

pub fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 15) as usize] as char);
    }
    s
}


/// CommonCrypto is part of libSystem on macOS.
#[cfg(target_os = "macos")]
fn system_digest(data: &[u8]) -> Option<[u8; 32]> {
    unsafe extern "C" {
        fn CC_SHA256(data: *const u8, len: u32, digest: *mut u8) -> *mut u8;
    }
    let len = u32::try_from(data.len()).ok()?;
    let mut digest = [0; 32];
    // The digest buffer holds exactly the 32 bytes CC_SHA256 writes.
    let result = unsafe { CC_SHA256(data.as_ptr(), len, digest.as_mut_ptr()) };
    (!result.is_null()).then_some(digest)
}

fn digest(data: &[u8]) -> [u8; 32] {
    #[cfg(any(windows, target_os = "macos"))]
    if data.len() >= 16 * 1024 && let Some(digest) = system_digest(data) {
        return digest;
    }
    let mut h = Sha256::new();
    h.update(data);
    h.finish()
}

pub fn hex_of(data: &[u8]) -> String {
    hex(&digest(data))
}

pub fn matches(data: &[u8], expected: &str) -> bool {
    let Ok(expected) = <&[u8; 64]>::try_from(expected.as_bytes()) else { return false };
    digest(data).iter().zip(expected.as_chunks::<2>().0).all(|(b, digits)| {
        *digits == [HEX[(b >> 4) as usize], HEX[(b & 15) as usize]]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vectors() {
        assert_eq!(hex_of(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex_of(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex_of(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn hardware_matches_portable_at_every_length() {
        let data: Vec<u8> = (0..32_769u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        for len in [0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 1000, 16_383, 16_384, 32_769] {
            let mut soft = Sha256::new();
            soft.soft = true;
            soft.update(&data[..len]);
            let mut split = Sha256::new();
            split.update(&data[..len / 3]);
            split.update(&data[len / 3..len]);
            let whole = hex_of(&data[..len]);
            assert_eq!(soft.hex(), whole, "len {len}");
            assert_eq!(split.hex(), whole, "split, len {len}");
        }
    }

    #[test]
    fn fields_are_length_prefixed() {
        let mut a = Sha256::new();
        a.field("ab");
        a.field("c");
        let mut b = Sha256::new();
        b.field("a");
        b.field("bc");
        assert_ne!(a.hex(), b.hex());
    }

    #[test]
    fn fields_match_the_wire_bytes_across_block_boundaries() {
        let data = [0xab; 129];
        for start in 0..64 {
            for len in [0, 1, 7, 8, 47, 48, 55, 56, 57, 63, 64, 65, 129] {
                let mut h = Sha256::new();
                h.update(&data[..start]);
                h.field(&data[..len]);
                h.field("tail");
                let mut wire = data[..start].to_vec();
                wire.extend_from_slice(&(len as u64).to_le_bytes());
                wire.extend_from_slice(&data[..len]);
                wire.extend_from_slice(&4u64.to_le_bytes());
                wire.extend_from_slice(b"tail");
                let expected = hex_of(&wire);
                assert_eq!(h.hex(), expected, "start={start}, len={len}");
                assert!(matches(&wire, &expected));
                assert!(!matches(&wire[..wire.len() - 1], &expected));
                assert!(!matches(&wire, &expected[..63]));
            }
        }
    }
}
