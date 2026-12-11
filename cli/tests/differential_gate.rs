//! Differential LLVM-vs-whizzler regression and fuzzing gate.
//!
//! Compiles self-contained Rust programs with stock `rustc` (LLVM) and with
//! `rustc -Zcodegen-backend=<librustc_codegen_whizzler>` (with IR verification
//! enabled between every optimizer pass) and asserts identical exit codes and
//! stdout. Run directly, and by CI (`cargo test --workspace`) on every pull
//! request and push to `main`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

fn plugin_path() -> PathBuf {
    if let Ok(p) = env::var("WHIZZLER_BACKEND_PLUGIN") {
        return PathBuf::from(p);
    }
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_whizzler"));
    let dir = bin.parent().expect("whizzler binary has parent directory");
    let file = format!("librustc_codegen_whizzler.{}", env::consts::DLL_EXTENSION);
    let mut candidates = vec![dir.join(&file)];
    if let Some(target_dir) = dir.parent() {
        // When invoked via `cargo test --workspace` (debug profile), reuse an
        // already-built release backend plugin if present (faster and avoids
        // requiring a separate debug build of the dylib).
        candidates.push(target_dir.join("release").join(&file));
        candidates.push(target_dir.join("debug").join(&file));
    }
    if let Some(found) = candidates.iter().find(|p| p.exists()) {
        return found.clone();
    }
    panic!(
        "backend plugin not found at {} (build `rustc_codegen_whizzler` first)",
        candidates[0].display()
    );
}

fn rustc_bin() -> String {
    env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string())
}

fn run_bin(path: &Path) -> (i32, String, String) {
    let out = Command::new(path).output().unwrap_or_else(|e| panic!("failed to run {}: {e}", path.display()));
    let code = out.status.code().unwrap_or(-1);
    (
        code,
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn compile_and_compare(name: &str, src: &str, opt_levels: &[&str], workdir: &Path, plugin: &Path) {
    let rs = workdir.join(format!("{name}.rs"));
    fs::write(&rs, src).unwrap();

    // Reference build with LLVM at -O2.
    let llvm_bin = workdir.join(format!("{name}_llvm"));
    let llvm_build = Command::new(rustc_bin())
        .args(["--edition", "2024", "-C", "opt-level=2"])
        .arg(&rs)
        .arg("-o")
        .arg(&llvm_bin)
        .output()
        .expect("spawn rustc (LLVM)");
    assert!(
        llvm_build.status.success(),
        "{name}: LLVM failed to compile:\n{}\n--- source ---\n{src}",
        String::from_utf8_lossy(&llvm_build.stderr)
    );
    let (llvm_rc, llvm_out, llvm_err) = run_bin(&llvm_bin);

    for &opt in opt_levels {
        let whizzler_bin = workdir.join(format!("{name}_whizzler_O{opt}"));
        let whizzler_build = Command::new(rustc_bin())
            .env("WHIZZLER_VERIFY_EACH_PASS", "1")
            .args(["--edition", "2024", "-C", &format!("opt-level={opt}")])
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(&rs)
            .arg("-o")
            .arg(&whizzler_bin)
            .output()
            .expect("spawn rustc (whizzler)");
        assert!(
            whizzler_build.status.success(),
            "{name} (-O{opt}): whizzler failed to compile:\n{}\n--- source ---\n{src}",
            String::from_utf8_lossy(&whizzler_build.stderr)
        );
        let (whizzler_rc, whizzler_out, whizzler_err) = run_bin(&whizzler_bin);
        assert_eq!(
            (whizzler_rc, &whizzler_out),
            (llvm_rc, &llvm_out),
            "{name} (-O{opt}): divergence from LLVM!\n  LLVM  rc={llvm_rc} stdout={llvm_out:?} stderr={llvm_err:?}\n  whizzler rc={whizzler_rc} stdout={whizzler_out:?} stderr={whizzler_err:?}\n--- source ---\n{src}"
        );
    }
}

fn fresh_tempdir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("whizzler-diff-gate-{tag}-{}-{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn regression_suite_matches_llvm() {
    let plugin = plugin_path();
    let dir = fresh_tempdir("regressions");

    let cases: &[(&str, &str, &[&str])] = &[
        (
            "cse_cross_width_overflow",
            r#"
#[inline(never)]
pub fn bug_checked_add(x: u8, y: u64) -> Option<u8> {
    if (x as u64) < y { x.checked_add(1) } else { Some(42) }
}
#[inline(never)]
pub fn bug_wrapping_cmp(x: u8, y: u64) -> bool {
    if (x as u64) < y { x.wrapping_add(1) > x } else { false }
}
#[inline(never)]
pub fn bug_sat_add(x: u16, y: usize) -> u16 {
    if (x as usize) < y { x.saturating_add(1) } else { 0 }
}
fn main() {
    let a = bug_checked_add(std::hint::black_box(255u8), std::hint::black_box(1000u64));
    let b = bug_wrapping_cmp(std::hint::black_box(255u8), std::hint::black_box(1000u64));
    let c = bug_sat_add(std::hint::black_box(u16::MAX), std::hint::black_box(100_000usize));
    println!("{a:?} {b} {c}");
}
"#,
            &["0", "1", "2", "3"],
        ),
        (
            "stackcolor_external_merge",
            r#"
#[inline(never)]
fn touch(p: &mut u64) -> &mut u64 { *p = 999; p }
#[inline(never)]
fn read_nc(p: &u64) -> u64 { *p }
#[inline(never)]
fn bug_stackcolor(cond: bool, ext: &mut u64, idx: usize) -> (u64, u64) {
    let mut a: [u64; 1] = [111];
    let q: &mut u64 = if cond { &mut a[0] } else { touch(ext) };
    let b: [u64; 1] = [222];
    let vb = read_nc(&b[idx]);
    *q = 333;
    (a[idx], vb)
}
fn main() {
    let mut ext = 0u64;
    let (va, vb) = bug_stackcolor(std::hint::black_box(false), &mut ext, std::hint::black_box(0));
    let mut ext2 = 0u64;
    let (va2, vb2) = bug_stackcolor(std::hint::black_box(true), &mut ext2, std::hint::black_box(0));
    println!("{va} {vb} {ext} | {va2} {vb2} {ext2}");
}
"#,
            &["0", "2", "3"],
        ),
        (
            "licm_guarded_vtable",
            r#"
trait T { fn v(&self) -> u64; }
struct S(u64);
impl T for S { fn v(&self) -> u64 { self.0 } }
#[inline(never)]
fn loop_panic(opt: Option<&dyn T>) -> u64 {
    let mut acc = 0u64;
    loop {
        if let Some(t) = opt {
            acc = acc.wrapping_add(t.v());
        }
        panic!("stop {acc}");
    }
}
fn main() {
    let r = std::panic::catch_unwind(|| loop_panic(std::hint::black_box(None)));
    println!("caught={}", r.is_err());
}
"#,
            &["2", "3"],
        ),
        (
            "heapfwd_large_alloc_null_merge",
            r#"
#[inline(never)]
fn test_heapfwd(cond: bool, src: &[u64; 128]) -> u64 {
    let b: Option<Box<[u64; 128]>> = if cond { Some(Box::new(*src)) } else { None };
    match b {
        Some(v) => v[0],
        None => 99,
    }
}
fn main() {
    let src = [42u64; 128];
    let r1 = test_heapfwd(std::hint::black_box(false), std::hint::black_box(&src));
    let r2 = test_heapfwd(std::hint::black_box(true), std::hint::black_box(&src));
    println!("{r1} {r2}");
}
"#,
            &["2", "3"],
        ),
        (
            "alias_wrap_induction_ptr",
            r#"
#[inline(never)]
fn bug_alias(mut p: *mut u8, base: *mut u8, n: usize) -> u64 {
    let mut sum = 0u64;
    let step: usize = (usize::MAX / 2) + 1;
    for _ in 0..n {
        unsafe {
            *p = 50;
            sum += *base as u64;
        }
        p = p.wrapping_byte_add(step);
    }
    sum
}
fn main() {
    let mut arr = [1u8; 4];
    let s = bug_alias(std::hint::black_box(arr.as_mut_ptr()), std::hint::black_box(arr.as_mut_ptr()), 4);
    println!("sum={s}");
}
"#,
            &["2", "3"],
        ),
        (
            "fnattr_icmp_capture",
            r#"
#[inline(never)]
fn sneak(p: &mut u64) -> usize {
    let addr = p as *mut u64 as usize;
    let mut rebuilt = 0usize;
    for bit in 0..usize::BITS {
        if (addr >> bit) & 1 != 0 {
            rebuilt |= 1usize << bit;
        }
    }
    rebuilt
}
#[inline(never)]
fn caller() -> u64 {
    let mut x = 10u64;
    let raw = sneak(&mut x);
    unsafe { *(raw as *mut u64) = 99; }
    x
}
fn main() {
    println!("x={}", caller());
}
"#,
            &["2", "3"],
        ),
        (
            "i128_arithmetic_and_shifts",
            r#"
#[inline(never)]
fn calc128(a: u128, b: u128, s: u32) -> (u128, i128, bool) {
    let x = a.wrapping_mul(b).wrapping_add(a.rotate_left(s & 127));
    let y = (a as i128).wrapping_sub(b as i128) >> (s & 127);
    let (_, ov) = a.overflowing_add(b);
    (x, y, ov)
}
fn main() {
    let r = calc128(
        std::hint::black_box(0x1122_3344_5566_7788_99aa_bbcc_ddee_ff01),
        std::hint::black_box(0xfedc_ba98_7654_3210_0123_4567_89ab_cdef),
        std::hint::black_box(65),
    );
    println!("{:x} {:x} {}", r.0, r.1, r.2);
}
"#,
            &["0", "2", "3"],
        ),
    ];

    for &(name, src, opts) in cases {
        compile_and_compare(name, src, opts, &dir, &plugin);
    }

    // Platform-specific #[used] + #[link_section] checks (Mach-O on macOS, ELF on Linux).
    #[cfg(target_os = "macos")]
    {
        compile_and_compare(
            "macho_used_and_fn_link_section",
            r#"
#[used]
#[unsafe(link_section = "__DATA,__whizzler_t")]
static E1: u64 = 0x1122_3344_5566_7788;
#[used]
#[unsafe(link_section = "__DATA,__whizzler_t")]
static E2: u64 = 0x99aa_bbcc_ddee_ff00;

#[unsafe(no_mangle)]
#[unsafe(link_section = "__TEXT,__whizzler_fn")]
#[inline(never)]
pub extern "C" fn custom_fn(x: u32) -> u32 { x.wrapping_add(1) }

unsafe extern "C" {
    #[link_name = "\x01section$start$__DATA$__whizzler_t"]
    static DS: u64;
    #[link_name = "\x01section$end$__DATA$__whizzler_t"]
    static DE: u64;
    #[link_name = "\x01section$start$__TEXT$__whizzler_fn"]
    static FS: u8;
    #[link_name = "\x01section$end$__TEXT$__whizzler_fn"]
    static FE: u8;
}

fn main() {
    let v = std::hint::black_box(custom_fn)(41);
    let mut vals: Vec<u64> = unsafe {
        let s = &raw const DS;
        let e = &raw const DE;
        core::slice::from_raw_parts(s, e.offset_from(s) as usize).to_vec()
    };
    vals.sort();
    let flen = (&raw const FE) as usize - (&raw const FS) as usize;
    println!("v={v} data={vals:x?} fn_gt0={}", flen > 0);
}
"#,
            &["0", "2"],
            &dir,
            &plugin,
        );
    }

    #[cfg(target_os = "linux")]
    {
        compile_and_compare(
            "elf_used_and_fn_link_section",
            r#"
#[used]
#[unsafe(link_section = "whizzler_reg")]
static E1: u64 = 0x1122_3344_5566_7788;
#[used]
#[unsafe(link_section = "whizzler_reg")]
static E2: u64 = 0x99aa_bbcc_ddee_ff00;

#[unsafe(no_mangle)]
#[unsafe(link_section = "whizzler_fn")]
#[inline(never)]
pub extern "C" fn custom_fn(x: u32) -> u32 { x.wrapping_add(1) }

unsafe extern "C" {
    static __start_whizzler_reg: u64;
    static __stop_whizzler_reg: u64;
    static __start_whizzler_fn: u8;
    static __stop_whizzler_fn: u8;
}

fn main() {
    let v = std::hint::black_box(custom_fn)(41);
    let mut vals: Vec<u64> = unsafe {
        let s = &raw const __start_whizzler_reg;
        let e = &raw const __stop_whizzler_reg;
        core::slice::from_raw_parts(s, e.offset_from(s) as usize).to_vec()
    };
    vals.sort();
    let flen = (&raw const __stop_whizzler_fn) as usize - (&raw const __start_whizzler_fn) as usize;
    println!("v={v} data={vals:x?} fn_gt0={}", flen > 0);
}
"#,
            &["0", "2"],
            &dir,
            &plugin,
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn gen_fuzz_program(seed: u64) -> String {
    let mut r = Rng(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut s = String::from(
        "#[inline(never)] fn ext_mut(p: &mut u64, k: u64) -> &mut u64 { *p = p.wrapping_add(k); p }\n\
         #[inline(never)] fn read_nc(p: &u64) -> u64 { *p }\n",
    );

    // 1. Cross-width comparisons & overflow ops (stresses cse / fold / instcombine).
    let w_ty = ["u8", "u16", "u32"][r.pick(3)];
    let lim = match w_ty {
        "u8" => 255u64,
        "u16" => 65535u64,
        _ => u32::MAX as u64,
    };
    let cmp_y = lim.saturating_add((r.next() % 500) + 1);
    let init_x = lim.saturating_sub(r.next() % 3);
    s.push_str(&format!(
        "#[inline(never)] fn f_width(x: {w_ty}, y: u64) -> (Option<{w_ty}>, {w_ty}, bool) {{\n\
         \x20   if (x as u64) < y {{\n\
         \x20       (x.checked_add(1), x.saturating_add(2), x.wrapping_add(1) > x)\n\
         \x20   }} else {{\n\
         \x20       (Some(x), x, false)\n\
         \x20   }}\n\
         }}\n"
    ));

    // 2. Stack-slot merge with external &mut (stresses stack_color / sroa / dse).
    let k1 = r.next() % 1000;
    let k2 = r.next() % 1000;
    let cond = r.pick(2) == 0;
    s.push_str(&format!(
        "#[inline(never)] fn f_stack(cond: bool, ext: &mut u64, idx: usize) -> (u64, u64) {{\n\
         \x20   let mut a: [u64; 2] = [{k1}, {k2}];\n\
         \x20   let q: &mut u64 = if cond {{ &mut a[0] }} else {{ ext_mut(ext, 7) }};\n\
         \x20   let b: [u64; 2] = [0x1234, 0x5678];\n\
         \x20   let vb = read_nc(&b[idx & 1]);\n\
         \x20   *q = q.wrapping_mul(3).wrapping_add(11);\n\
         \x20   (a[idx & 1].wrapping_add(a[1]), vb)\n\
         }}\n"
    ));

    // 3. Random loop + arithmetic + i128 + heap box (stresses licm, heapfwd, legalize, regalloc).
    let ops = ["wrapping_add", "wrapping_sub", "wrapping_mul"];
    let op1 = ops[r.pick(ops.len())];
    let op2 = ops[r.pick(ops.len())];
    let n_iters = (r.next() % 12) + 2;
    let c1 = (r.next() % 97) + 1;
    let shift = (r.next() % 127) as u32;
    s.push_str(&format!(
        "#[inline(never)] fn f_loop(n: usize, seed: u64, take_box: bool) -> (u64, u128) {{\n\
         \x20   let mut arr = [seed; 16];\n\
         \x20   let mut acc = seed;\n\
         \x20   let mut big: u128 = (seed as u128) << 64 | {c1}u128;\n\
         \x20   for i in 0..n {{\n\
         \x20       let j = i & 15;\n\
         \x20       let v = arr[j].{op1}(i as u64 ^ {c1});\n\
         \x20       arr[(j + 3) & 15] = v.{op2}(acc.rotate_left((i & 31) as u32));\n\
         \x20       acc = acc ^ arr[j];\n\
         \x20       big = big.wrapping_add((acc as u128).rotate_left({shift}));\n\
         \x20   }}\n\
         \x20   let bx: Option<Box<[u64; 128]>> = if take_box {{ Some(Box::new([acc; 128])) }} else {{ None }};\n\
         \x20   let tail = match bx {{ Some(b) => b[127], None => acc.wrapping_add(13) }};\n\
         \x20   (tail, big)\n\
         }}\n"
    ));

    let seed_arg = r.next();
    let take_box = r.pick(2) == 0;
    s.push_str(&format!(
        "fn main() {{\n\
         \x20   let w = f_width(std::hint::black_box({init_x} as {w_ty}), std::hint::black_box({cmp_y}u64));\n\
         \x20   let mut ext = std::hint::black_box({k1}u64);\n\
         \x20   let st = f_stack(std::hint::black_box({cond}), &mut ext, std::hint::black_box(0));\n\
         \x20   let lp = f_loop(std::hint::black_box({n_iters}), std::hint::black_box({seed_arg}u64), std::hint::black_box({take_box}));\n\
         \x20   println!(\"{{w:?}} {{st:?}} {{ext}} {{lp:?}}\");\n\
         }}\n"
    ));
    s
}

#[test]
fn differential_fuzz_safe_rust() {
    let plugin = plugin_path();
    let dir = fresh_tempdir("fuzz");
    let count: usize = env::var("WHIZZLER_DIFF_FUZZ_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let base_seed: u64 = env::var("WHIZZLER_DIFF_FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0x51a7_2026);
    let next_idx = AtomicUsize::new(0);
    let workers = thread::available_parallelism().map(|n| n.get().min(8)).unwrap_or(4);

    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                while let i = next_idx.fetch_add(1, Ordering::Relaxed)
                    && i < count
                {
                    let seed = base_seed.wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                    let src = gen_fuzz_program(seed);
                    compile_and_compare(&format!("fuzz_{i}"), &src, &["2", "3"], &dir, &plugin);
                }
            });
        }
    });

    let _ = fs::remove_dir_all(&dir);
}
