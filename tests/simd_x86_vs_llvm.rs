// Prints the result of each x86 intrinsic on fixed pseudo-random inputs; the output must not depend on the backend.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    fn rng(seed: &mut u64) -> u8 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u8
    }
    fn bytes<const N: usize>(seed: &mut u64) -> [u8; N] {
        let mut b = [0u8; N];
        for x in &mut b { *x = rng(seed); }
        // edge values, so saturation is exercised
        for (i, v) in [0u8, 255, 127, 128, 1, 254].into_iter().enumerate() { if i * 5 < N { b[i * 5] = v; } }
        b
    }
    unsafe fn v128(b: &[u8; 16]) -> __m128i { _mm_loadu_si128(b.as_ptr() as *const _) }
    unsafe fn v256(b: &[u8; 32]) -> __m256i { _mm256_loadu_si256(b.as_ptr() as *const _) }
    unsafe fn p128(name: &str, v: __m128i) { let mut o = [0u8; 16]; _mm_storeu_si128(o.as_mut_ptr() as *mut _, v); println!("{name} {o:02x?}"); }
    unsafe fn p256(name: &str, v: __m256i) { let mut o = [0u8; 32]; _mm256_storeu_si256(o.as_mut_ptr() as *mut _, v); println!("{name} {o:02x?}"); }

    #[target_feature(enable = "sse2,ssse3,sse4.1")]
    unsafe fn sse(seed: &mut u64) {
        for _ in 0..8 {
            let (a, b) = (v128(&bytes(seed)), v128(&bytes(seed)));
            p128("avg_epu8", _mm_avg_epu8(a, b));
            p128("avg_epu16", _mm_avg_epu16(a, b));
            p128("packs_epi16", _mm_packs_epi16(a, b));
            p128("packs_epi32", _mm_packs_epi32(a, b));
            p128("packus_epi16", _mm_packus_epi16(a, b));
            p128("packus_epi32", _mm_packus_epi32(a, b));
            p128("maddubs", _mm_maddubs_epi16(a, b));
            p128("mulhrs", _mm_mulhrs_epi16(a, b));
        }
    }
    #[target_feature(enable = "avx2")]
    unsafe fn avx(seed: &mut u64) {
        for _ in 0..8 {
            let (ab, bb): ([u8; 32], [u8; 32]) = (bytes(seed), bytes(seed));
            let (a, b) = (v256(&ab), v256(&bb));
            p256("avg_epu8", _mm256_avg_epu8(a, b));
            p256("avg_epu16", _mm256_avg_epu16(a, b));
            p256("packs_epi16", _mm256_packs_epi16(a, b));
            p256("packs_epi32", _mm256_packs_epi32(a, b));
            p256("packus_epi16", _mm256_packus_epi16(a, b));
            p256("packus_epi32", _mm256_packus_epi32(a, b));
            p256("maddubs", _mm256_maddubs_epi16(a, b));
            p256("mulhrs", _mm256_mulhrs_epi16(a, b));
            p256("lddqu", _mm256_lddqu_si256(ab.as_ptr() as *const _));
            _mm256_zeroupper();
        }
    }
    #[target_feature(enable = "aes,sse2")]
    unsafe fn aes(seed: &mut u64) {
        for _ in 0..8 {
            let (a, b) = (v128(&bytes(seed)), v128(&bytes(seed)));
            p128("aesenc", _mm_aesenc_si128(a, b));
            p128("aesenclast", _mm_aesenclast_si128(a, b));
            p128("aesdec", _mm_aesdec_si128(a, b));
            p128("aesdeclast", _mm_aesdeclast_si128(a, b));
            p128("aesimc", _mm_aesimc_si128(a));
            p128("keygen01", _mm_aeskeygenassist_si128::<0x01>(a));
            p128("keygen36", _mm_aeskeygenassist_si128::<0x36>(b));
        }
    }
    #[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
    unsafe fn sha(seed: &mut u64) {
        for _ in 0..8 {
            let (a, b) = (v128(&bytes(seed)), v128(&bytes(seed)));
            p128("sha1msg1", _mm_sha1msg1_epu32(a, b));
            p128("sha1msg2", _mm_sha1msg2_epu32(a, b));
            p128("sha1nexte", _mm_sha1nexte_epu32(a, b));
            p128("sha1rnds4_0", _mm_sha1rnds4_epu32::<0>(a, b));
            p128("sha1rnds4_1", _mm_sha1rnds4_epu32::<1>(a, b));
            p128("sha1rnds4_2", _mm_sha1rnds4_epu32::<2>(a, b));
            p128("sha1rnds4_3", _mm_sha1rnds4_epu32::<3>(a, b));
            p128("sha256msg1", _mm_sha256msg1_epu32(a, b));
            p128("sha256msg2", _mm_sha256msg2_epu32(a, b));
        }
    }
    unsafe fn pd128(name: &str, v: __m128d) { p128(name, _mm_castpd_si128(v)) }
    unsafe fn ps128(name: &str, v: __m128) { p128(name, _mm_castps_si128(v)) }
    unsafe fn pd256(name: &str, v: __m256d) { p256(name, _mm256_castpd_si256(v)) }
    unsafe fn ps256(name: &str, v: __m256) { p256(name, _mm256_castps_si256(v)) }
    fn floats<const N: usize>(seed: &mut u64) -> [f32; N] {
        let mut f = [0f32; N];
        for (i, x) in f.iter_mut().enumerate() {
            let b: [u8; 4] = bytes(seed);
            *x = match i % 7 { 5 => f32::NAN, 6 => -0.0, _ => (i32::from_le_bytes(b) >> 12) as f32 / 37.0 };
        }
        f
    }
    fn doubles<const N: usize>(seed: &mut u64) -> [f64; N] {
        let f: [f32; N] = floats(seed);
        f.map(|x| x as f64 * 1.000001)
    }

    // The instructions below have no selection or emulation of their own: each is one native routine.
    #[target_feature(enable = "sse2,ssse3,sse4.1,sse4.2")]
    unsafe fn sse4(seed: &mut u64) {
        for _ in 0..6 {
            let (ab, bb): ([u8; 16], [u8; 16]) = (bytes(seed), bytes(seed));
            let (a, b) = (v128(&ab), v128(&bb));
            p128("sign_epi8", _mm_sign_epi8(a, b));
            p128("sign_epi16", _mm_sign_epi16(a, b));
            p128("sign_epi32", _mm_sign_epi32(a, b));
            p128("minpos", _mm_minpos_epu16(a));
            p128("mpsadbw5", _mm_mpsadbw_epu8::<5>(a, b));
            println!("testnzc {}", _mm_testnzc_si128(a, b));
            let (fa, fb): ([f32; 4], [f32; 4]) = (floats(seed), floats(seed));
            let (x, y) = (_mm_loadu_ps(fa.as_ptr()), _mm_loadu_ps(fb.as_ptr()));
            ps128("round_ps", _mm_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x));
            ps128("floor_ss", _mm_floor_ss(x, y));
            ps128("dp_ps", _mm_dp_ps::<0x71>(x, y));
            ps128("insert_ps", _mm_insert_ps::<0x9c>(x, y));
            let (da, db): ([f64; 2], [f64; 2]) = (doubles(seed), doubles(seed));
            let (u, w) = (_mm_loadu_pd(da.as_ptr()), _mm_loadu_pd(db.as_ptr()));
            pd128("round_pd", _mm_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(u));
            pd128("ceil_sd", _mm_ceil_sd(u, w));
            pd128("dp_pd", _mm_dp_pd::<0x31>(u, w));
            let c = u32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
            println!("crc {:x} {:x} {:x} {:x}", _mm_crc32_u8(c, bb[0]), _mm_crc32_u16(c, bb[1] as u16 * 257),
                _mm_crc32_u32(c, c.rotate_left(7)), _mm_crc32_u64(c as u64, u64::from_le_bytes(bb[..8].try_into().unwrap())));
            const M: i32 = _SIDD_UBYTE_OPS | _SIDD_CMP_EQUAL_ANY;
            println!("istr {} {} {} {} {} {}", _mm_cmpistri::<M>(a, b), _mm_cmpistrz::<M>(a, b), _mm_cmpistrc::<M>(a, b),
                _mm_cmpistrs::<M>(a, b), _mm_cmpistro::<M>(a, b), _mm_cmpistra::<M>(a, b));
            p128("istrm", _mm_cmpistrm::<M>(a, b));
            let (la, lb) = ((ab[3] % 17) as i32, (bb[3] % 17) as i32);
            println!("estr {} {} {} {} {} {}", _mm_cmpestri::<M>(a, la, b, lb), _mm_cmpestrz::<M>(a, la, b, lb),
                _mm_cmpestrc::<M>(a, la, b, lb), _mm_cmpestrs::<M>(a, la, b, lb), _mm_cmpestro::<M>(a, la, b, lb), _mm_cmpestra::<M>(a, la, b, lb));
            p128("estrm", _mm_cmpestrm::<M>(a, la, b, lb));
        }
    }
    #[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
    unsafe fn sha256(seed: &mut u64) {
        for _ in 0..6 {
            let (a, b, k) = (v128(&bytes(seed)), v128(&bytes(seed)), v128(&bytes(seed)));
            p128("sha256rnds2", _mm_sha256rnds2_epu32(a, b, k));
        }
    }
    #[target_feature(enable = "bmi1,bmi2")]
    unsafe fn bmi(seed: &mut u64) {
        for _ in 0..12 {
            let w: [u8; 16] = bytes(seed);
            let (x, y) = (u64::from_le_bytes(w[..8].try_into().unwrap()), u64::from_le_bytes(w[8..].try_into().unwrap()));
            println!("bmi {:x} {:x} {:x} {:x} {:x} {:x} {:x} {:x}", _pdep_u64(x, y), _pext_u64(x, y), _bzhi_u64(x, (y % 70) as u32),
                _bextr_u64(x, (y % 64) as u32, (y >> 8) as u32 % 70), _pdep_u32(x as u32, y as u32), _pext_u32(x as u32, y as u32),
                _bzhi_u32(x as u32, (y % 40) as u32), _bextr_u32(x as u32, (y % 32) as u32, (y >> 8) as u32 % 40));
        }
    }
    #[target_feature(enable = "avx,avx2")]
    unsafe fn avx_native(seed: &mut u64) {
        for _ in 0..6 {
            let (ab, bb): ([u8; 32], [u8; 32]) = (bytes(seed), bytes(seed));
            let (a, b) = (v256(&ab), v256(&bb));
            let count = _mm_set_epi64x(0, (ab[1] % 20) as i64);
            p256("sad", _mm256_sad_epu8(a, b));
            p256("madd", _mm256_madd_epi16(a, b));
            p256("mpsadbw", _mm256_mpsadbw_epu8::<0x2b>(a, b));
            p256("sign8", _mm256_sign_epi8(a, b));
            p256("sign16", _mm256_sign_epi16(a, b));
            p256("sign32", _mm256_sign_epi32(a, b));
            p256("sll16", _mm256_sll_epi16(a, count));
            p256("sll32", _mm256_sll_epi32(a, count));
            p256("sll64", _mm256_sll_epi64(a, count));
            p256("sra16", _mm256_sra_epi16(a, count));
            p256("sra32", _mm256_sra_epi32(a, count));
            p256("srl16", _mm256_srl_epi16(a, count));
            p256("srl32", _mm256_srl_epi32(a, count));
            p256("srl64", _mm256_srl_epi64(a, count));
            let c32 = _mm256_and_si256(b, _mm256_set1_epi32(63));
            let c64 = _mm256_and_si256(b, _mm256_set1_epi64x(127));
            p256("sllv32", _mm256_sllv_epi32(a, c32));
            p256("sllv64", _mm256_sllv_epi64(a, c64));
            p256("srav32", _mm256_srav_epi32(a, c32));
            p256("srlv32", _mm256_srlv_epi32(a, c32));
            p256("srlv64", _mm256_srlv_epi64(a, c64));
            p128("sllv32x", _mm_sllv_epi32(_mm256_castsi256_si128(a), _mm256_castsi256_si128(c32)));
            p128("srlv64x", _mm_srlv_epi64(_mm256_castsi256_si128(a), _mm256_castsi256_si128(c64)));
            p128("srav32x", _mm_srav_epi32(_mm256_castsi256_si128(a), _mm256_castsi256_si128(c32)));
            p256("permvar", _mm256_permutevar8x32_epi32(a, b));
            println!("testnzc256 {}", _mm256_testnzc_si256(a, b));
            let (fa, fb): ([f32; 8], [f32; 8]) = (floats(seed), floats(seed));
            let (x, y) = (_mm256_loadu_ps(fa.as_ptr()), _mm256_loadu_ps(fb.as_ptr()));
            ps256("permvar_ps", _mm256_permutevar8x32_ps(x, b));
            ps256("permilvar_ps", _mm256_permutevar_ps(x, b));
            ps128("permilvar_psx", _mm_permutevar_ps(_mm256_castps256_ps128(x), _mm256_castsi256_si128(b)));
            ps256("min_ps", _mm256_min_ps(x, y));
            ps256("max_ps", _mm256_max_ps(x, y));
            ps256("cmp_ps", _mm256_cmp_ps::<_CMP_LT_OQ>(x, y));
            ps256("round_ps", _mm256_round_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(x));
            ps256("dp_ps", _mm256_dp_ps::<0xf1>(x, y));
            p256("cvtps", _mm256_cvtps_epi32(x));
            p256("cvttps", _mm256_cvttps_epi32(x));
            println!("testps {} {} {} {}", _mm256_testz_ps(x, y), _mm256_testc_ps(x, y), _mm256_testnzc_ps(x, y),
                _mm_testnzc_ps(_mm256_castps256_ps128(x), _mm256_castps256_ps128(y)));
            let (da, db): ([f64; 4], [f64; 4]) = (doubles(seed), doubles(seed));
            let (u, w) = (_mm256_loadu_pd(da.as_ptr()), _mm256_loadu_pd(db.as_ptr()));
            pd256("permilvar_pd", _mm256_permutevar_pd(u, b));
            pd128("permilvar_pdx", _mm_permutevar_pd(_mm256_castpd256_pd128(u), _mm256_castsi256_si128(b)));
            pd256("min_pd", _mm256_min_pd(u, w));
            pd256("max_pd", _mm256_max_pd(u, w));
            pd256("cmp_pd", _mm256_cmp_pd::<_CMP_NGE_UQ>(u, w));
            pd256("round_pd", _mm256_round_pd::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(u));
            p128("cvtpd", _mm256_cvtpd_epi32(u));
            p128("cvttpd", _mm256_cvttpd_epi32(u));
            println!("testpd {} {} {} {}", _mm256_testz_pd(u, w), _mm256_testc_pd(u, w), _mm256_testnzc_pd(u, w),
                _mm_testnzc_pd(_mm256_castpd256_pd128(u), _mm256_castpd256_pd128(w)));
            let _ = _rdtsc();
        }
    }
    unsafe fn v512(b: &[u8; 64]) -> __m512i { _mm512_loadu_si512(b.as_ptr() as *const _) }
    unsafe fn p512(name: &str, v: __m512i) { let mut o = [0u8; 64]; _mm512_storeu_si512(o.as_mut_ptr() as *mut _, v); println!("{name} {o:02x?}"); }
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512cd,avx512ifma,avx512vnni,gfni")]
    unsafe fn avx512(seed: &mut u64) {
        for _ in 0..4 {
            let (ab, bb, cb): ([u8; 64], [u8; 64], [u8; 64]) = (bytes(seed), bytes(seed), bytes(seed));
            let (a, b, c) = (v512(&ab), v512(&bb), v512(&cb));
            let (a2, b2, c2) = (_mm512_castsi512_si256(a), _mm512_castsi512_si256(b), _mm512_castsi512_si256(c));
            let (a1, b1, c1) = (_mm512_castsi512_si128(a), _mm512_castsi512_si128(b), _mm512_castsi512_si128(c));
            p512("avg8", _mm512_avg_epu8(a, b));
            p512("avg16", _mm512_avg_epu16(a, b));
            p512("permb", _mm512_permutexvar_epi8(b, a));
            p256("permb256", _mm256_permutexvar_epi8(b2, a2));
            p512("permw", _mm512_permutexvar_epi16(b, a));
            p512("permd", _mm512_permutexvar_epi32(b, a));
            p512("permq", _mm512_permutexvar_epi64(b, a));
            p512("perm2b", _mm512_permutex2var_epi8(a, b, c));
            p256("perm2b256", _mm256_permutex2var_epi8(a2, b2, c2));
            p128("perm2w128", _mm_permutex2var_epi16(a1, b1, c1));
            p512("perm2d", _mm512_permutex2var_epi32(a, b, c));
            p512("perm2q", _mm512_permutex2var_epi64(a, b, c));
            p512("tern", _mm512_ternarylogic_epi64::<0x96>(a, b, c));
            p128("tern128", _mm_ternarylogic_epi32::<0xca>(a1, b1, c1));
            p512("madd52lo", _mm512_madd52lo_epu64(a, b, c));
            p256("madd52hi", _mm256_madd52hi_epu64(a2, b2, c2));
            p512("dpbusd", _mm512_dpbusd_epi32(a, b, c));
            p256("dpbusds", _mm256_dpbusds_epi32(a2, b2, c2));
            p512("dpwssd", _mm512_dpwssd_epi32(a, b, c));
            p512("conflict32", _mm512_conflict_epi32(_mm512_and_si512(a, _mm512_set1_epi32(3))));
            p512("conflict64", _mm512_conflict_epi64(_mm512_and_si512(a, _mm512_set1_epi64(3))));
            p512("multishift", _mm512_multishift_epi64_epi8(a, b));
            p512("gf2p8mul", _mm512_gf2p8mul_epi8(a, b));
            p512("maddubs", _mm512_maddubs_epi16(a, b));
            p512("mulhrs", _mm512_mulhrs_epi16(a, b));
            p512("packus", _mm512_packus_epi16(a, b));
            p512("packs32", _mm512_packs_epi32(a, b));
            p512("shuffle8", _mm512_shuffle_epi8(a, b));
            p512("sad", _mm512_sad_epu8(a, b));
            let c64 = _mm512_and_si512(b, _mm512_set1_epi64(127));
            let c16 = _mm512_and_si512(b, _mm512_set1_epi16(31));
            p512("srav64", _mm512_srav_epi64(a, c64));
            p256("srav64x", _mm256_srav_epi64(a2, _mm512_castsi512_si256(c64)));
            p512("sllv16", _mm512_sllv_epi16(a, c16));
            p512("srlv16", _mm512_srlv_epi16(a, c16));
            p512("srav16", _mm512_srav_epi16(a, c16));
            p512("sra64", _mm512_sra_epi64(a, _mm_set_epi64x(0, (ab[2] % 70) as i64)));
            p512("sll16", _mm512_sll_epi16(a, _mm_set_epi64x(0, (ab[2] % 20) as i64)));
        }
    }
    // Masked loads and stores: a lane whose mask is clear is neither read nor written.
    #[target_feature(enable = "avx,avx2")]
    unsafe fn masked(seed: &mut u64) {
        for round in 0..6 {
            let (data, mb, init): ([u8; 32], [u8; 32], [u8; 32]) = (bytes(seed), bytes(seed), bytes(seed));
            let mask = v256(&mb);
            // Only the lanes inside `len` are selected, and the buffer ends there: the others must not be touched.
            let len = 1 + round as usize;
            let floats: Vec<f32> = (0..len).map(|i| f32::from_bits(u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()) >> 9)).collect();
            let edge = _mm256_setr_epi32(-1, if len > 1 { -1 } else { 0 }, if len > 2 { -1 } else { 0 }, if len > 3 { -1 } else { 0 },
                if len > 4 { -1 } else { 0 }, if len > 5 { -1 } else { 0 }, 0, 0);
            ps256("maskload_ps_edge", _mm256_maskload_ps(floats.as_ptr(), edge));
            ps256("maskload_ps", _mm256_maskload_ps(data.as_ptr() as *const f32, mask));
            pd256("maskload_pd", _mm256_maskload_pd(data.as_ptr() as *const f64, mask));
            p256("maskload_epi32", _mm256_maskload_epi32(data.as_ptr() as *const i32, mask));
            p256("maskload_epi64", _mm256_maskload_epi64(data.as_ptr() as *const i64, mask));
            p128("maskload_epi32x", _mm_maskload_epi32(data.as_ptr() as *const i32, _mm256_castsi256_si128(mask)));
            let mut out = init;
            _mm256_maskstore_ps(out.as_mut_ptr() as *mut f32, mask, _mm256_loadu_ps(data.as_ptr() as *const f32));
            println!("maskstore_ps {out:02x?}");
            let mut out = init;
            _mm256_maskstore_epi64(out.as_mut_ptr() as *mut i64, mask, v256(&data));
            println!("maskstore_epi64 {out:02x?}");
            let mut short = vec![0f32; len];
            _mm256_maskstore_ps(short.as_mut_ptr(), edge, _mm256_set1_ps(round as f32 + 0.5));
            println!("maskstore_ps_edge {short:?}");
            let table: Vec<i32> = (0..64).map(|i| i * 0x01010101 + round).collect();
            let idx = _mm256_and_si256(v256(&data), _mm256_set1_epi32(63));
            p256("gather32", _mm256_i32gather_epi32::<4>(table.as_ptr(), idx));
            p256("mask_gather32", _mm256_mask_i32gather_epi32::<4>(v256(&init), table.as_ptr(), idx, mask));
        }
    }
    // Rotates and concatenated shifts are funnel shifts in `core::arch` (VBMI2, and the rotates of AVX-512F).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2")]
    unsafe fn funnel(seed: &mut u64) {
        for _ in 0..4 {
            let (ab, bb, cb): ([u8; 64], [u8; 64], [u8; 64]) = (bytes(seed), bytes(seed), bytes(seed));
            let (a, b, c) = (v512(&ab), v512(&bb), v512(&cb));
            p512("shldv16", _mm512_shldv_epi16(a, b, _mm512_and_si512(c, _mm512_set1_epi16(15))));
            p512("shldv32", _mm512_shldv_epi32(a, b, _mm512_and_si512(c, _mm512_set1_epi32(31))));
            p512("shldv64", _mm512_shldv_epi64(a, b, _mm512_and_si512(c, _mm512_set1_epi64(63))));
            p512("shrdv16", _mm512_shrdv_epi16(a, b, _mm512_and_si512(c, _mm512_set1_epi16(15))));
            p512("shrdv32", _mm512_shrdv_epi32(a, b, _mm512_and_si512(c, _mm512_set1_epi32(31))));
            p512("shrdv64", _mm512_shrdv_epi64(a, b, _mm512_and_si512(c, _mm512_set1_epi64(63))));
            p512("shldi32", _mm512_shldi_epi32::<7>(a, b));
            p512("shrdi64", _mm512_shrdi_epi64::<0>(a, b));
            p512("rolv32", _mm512_rolv_epi32(a, c));
            p512("rorv64", _mm512_rorv_epi64(a, c));
            p512("rol32", _mm512_rol_epi32::<9>(a));
            p512("ror64", _mm512_ror_epi64::<33>(a));
        }
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
    unsafe fn avx512_float(seed: &mut u64) {
        for _ in 0..4 {
            let (fa, fb): ([f32; 16], [f32; 16]) = (floats(seed), floats(seed));
            let (x, y) = (_mm512_loadu_ps(fa.as_ptr()), _mm512_loadu_ps(fb.as_ptr()));
            let (da, db): ([f64; 8], [f64; 8]) = (doubles(seed), doubles(seed));
            let (u, w) = (_mm512_loadu_pd(da.as_ptr()), _mm512_loadu_pd(db.as_ptr()));
            let ib: [u8; 64] = bytes(seed);
            let n = v512(&ib);
            println!("cmp_mask {:x} {:x} {:x} {:x} {:x}", _mm512_cmp_pd_mask::<_CMP_LT_OQ>(u, w), _mm512_cmp_ps_mask::<_CMP_NLE_US>(x, y),
                _mm512_mask_cmp_pd_mask::<_CMP_NEQ_UQ>(0b1010_0110, u, w), _mm_cmp_ps_mask::<_CMP_GE_OQ>(_mm512_castps512_ps128(x), _mm512_castps512_ps128(y)),
                _mm256_cmp_pd_mask::<_CMP_UNORD_Q>(_mm512_castpd512_pd256(u), _mm512_castpd512_pd256(w)));
            let small = _mm512_mul_ps(_mm512_abs_ps(x), _mm512_set1_ps(0.001));
            p512("cvttps_epu32", _mm512_cvttps_epu32(small));
            p512("mask_cvttps_epu32", _mm512_mask_cvttps_epu32(n, 0x5a3c, small));
            p512("cvtepi64_pd", _mm512_castpd_si512(_mm512_cvtepi64_pd(n)));
            p512("cvt_roundepi64_pd", _mm512_castpd_si512(_mm512_cvt_roundepi64_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(n)));
            p512("cvtepu32_ps", _mm512_castps_si512(_mm512_cvtepu32_ps(n)));
            p512("add_round_ps", _mm512_castps_si512(_mm512_add_round_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(x, y)));
            p512("div_round_pd", _mm512_castpd_si512(_mm512_div_round_pd::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(u, w)));
            p512("sqrt_round_pd", _mm512_castpd_si512(_mm512_sqrt_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm512_abs_pd(u))));
        }
    }
    fn carries(seed: &mut u64) {
        let mut w = || { let mut v = 0u64; for _ in 0..8 { v = v << 8 | rng(seed) as u64; } v };
        let vals = [0u64, 1, u64::MAX, u64::MAX - 1, 1 << 63, w(), w(), w()];
        for &a in &vals { for &b in &vals { for c in [0u8, 1, 7] {
            let (mut r, mut s, mut r32, mut s32) = (0u64, 0u64, 0u32, 0u32);
            let (c1, c2) = unsafe { (_addcarry_u64(c, a, b, &mut r), _subborrow_u64(c, a, b, &mut s)) };
            let (c3, c4) = unsafe { (_addcarry_u32(c, a as u32, b as u32, &mut r32), _subborrow_u32(c, a as u32, b as u32, &mut s32)) };
            println!("carry {a:x} {b:x} {c} -> {c1} {r:x} {c2} {s:x} {c3} {r32:x} {c4} {s32:x}");
        } } }
    }
    pub fn run() {
        // A backend may hide CPU features from run-time detection (whizzler does, for the prebuilt standard library).
        // With TEST_ALL_X86_FEATURES set, every block runs anyway: the machine that runs the test has them all.
        let force = std::env::var_os("TEST_ALL_X86_FEATURES").is_some();
        let mut seed = 0x9E3779B97F4A7C15u64;
        unsafe { sse(&mut seed) };
        if force || is_x86_feature_detected!("avx2") { unsafe { avx(&mut seed) } } else { println!("no avx2") }
        if force || is_x86_feature_detected!("aes") { unsafe { aes(&mut seed) } } else { println!("no aes") }
        if force || is_x86_feature_detected!("sha") { unsafe { sha(&mut seed) } } else { println!("no sha") }
        if force || is_x86_feature_detected!("sse4.2") { unsafe { sse4(&mut seed) } } else { println!("no sse4.2") }
        if force || is_x86_feature_detected!("sha") { unsafe { sha256(&mut seed) } } else { println!("no sha") }
        if force || is_x86_feature_detected!("bmi2") { unsafe { bmi(&mut seed) } } else { println!("no bmi2") }
        if force || is_x86_feature_detected!("avx2") { unsafe { avx_native(&mut seed) } } else { println!("no avx2") }
        let all = ["avx512f", "avx512bw", "avx512vl", "avx512vbmi", "avx512cd", "avx512ifma", "avx512vnni", "gfni"];
        if force || is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("avx512cd") && is_x86_feature_detected!("avx512ifma")
            && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("gfni")
        {
            unsafe { avx512(&mut seed) }
        } else {
            println!("no {all:?}")
        }
        if force || is_x86_feature_detected!("avx2") { unsafe { masked(&mut seed) } } else { println!("no avx2") }
        if force || is_x86_feature_detected!("avx512vbmi2") && is_x86_feature_detected!("avx512bw") { unsafe { funnel(&mut seed) } } else { println!("no avx512vbmi2") }
        if force || is_x86_feature_detected!("avx512dq") && is_x86_feature_detected!("avx512bw") { unsafe { avx512_float(&mut seed) } } else { println!("no avx512dq") }
        carries(&mut seed);
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
