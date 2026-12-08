//! Runtime jump-table and Unix-socket patch loader for `whizzler watch`.
//!
//! Supports two loading paths:
//! 1. **Direct `MAP_JIT` loading (macOS Apple Silicon, <1 ms):** Reads a `.patch.jit`
//!    machine-code bundle directly into `MAP_JIT` executable memory, patches ARM64
//!    relocations (with veneers + GOT slots), flushes icache, and swaps atomic function
//!    pointers—completely bypassing `clang` and macOS `dlopen`/`syspolicyd` (~420 ms).
//! 2. **`.dylib`/`.so` fallback (`dlopen`):** Handles arbitrary relocations and non-ARM64 hosts.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, Once, OnceLock};

static REGISTRY: OnceLock<Mutex<HashMap<&'static str, &'static AtomicPtr<c_void>>>> = OnceLock::new();
static STARTED: Once = Once::new();

fn registry() -> &'static Mutex<HashMap<&'static str, &'static AtomicPtr<c_void>>> {
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

#[doc(hidden)]
pub fn register(symbol: &'static str, slot: &'static AtomicPtr<c_void>) {
    if let Ok(mut map) = registry().lock() {
        map.insert(symbol, slot);
    }
}

#[cfg(unix)]
pub fn apply_patch(dylib_path: &str, symbols: &[&str]) -> Result<usize, String> {
    let c_path = CString::new(dylib_path).map_err(|_| "invalid dylib path".to_string())?;
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
    if handle.is_null() {
        let err = unsafe {
            let p = libc::dlerror();
            if p.is_null() {
                "dlopen failed".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        return Err(err);
    }

    let map = registry().lock().map_err(|_| "registry lock poisoned".to_string())?;
    let mut patched = 0usize;
    let check_all = symbols.is_empty();
    for (&sym, &slot) in map.iter() {
        if !check_all && !symbols.iter().any(|&s| s == sym || s.strip_prefix('_') == Some(sym)) {
            continue;
        }
        let Ok(c_sym) = CString::new(sym) else { continue };
        let ptr = unsafe { libc::dlsym(handle, c_sym.as_ptr()) };
        if !ptr.is_null() {
            slot.store(ptr, Ordering::Release);
            patched += 1;
        }
    }
    Ok(patched)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *mut c_void, len: libc::size_t);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn align_up(v: usize, align: usize) -> usize {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn apply_jit_patch(jit_path: &str) -> Result<usize, String> {
    let bytes = std::fs::read(jit_path).map_err(|e| format!("read {jit_path}: {e}"))?;
    if bytes.len() < 16 || &bytes[..4] != b"WJ1\0" {
        return Err("invalid WJ1 header".to_string());
    }
    let mut pos = 4usize;
    let read_u8 = |pos: &mut usize| -> Result<u8, String> {
        let v = *bytes.get(*pos).ok_or("eof")?;
        *pos += 1;
        Ok(v)
    };
    let read_u32 = |pos: &mut usize| -> Result<u32, String> {
        let s = bytes.get(*pos..*pos + 4).ok_or("eof")?;
        *pos += 4;
        Ok(u32::from_le_bytes(s.try_into().unwrap()))
    };
    let read_i64 = |pos: &mut usize| -> Result<i64, String> {
        let s = bytes.get(*pos..*pos + 8).ok_or("eof")?;
        *pos += 8;
        Ok(i64::from_le_bytes(s.try_into().unwrap()))
    };
    let read_slice = |pos: &mut usize, len: usize| -> Result<&[u8], String> {
        let s = bytes.get(*pos..*pos + len).ok_or("eof")?;
        *pos += len;
        Ok(s)
    };

    let num_funcs = read_u32(&mut pos)? as usize;
    let num_datas = read_u32(&mut pos)? as usize;
    let num_exts = read_u32(&mut pos)? as usize;

    let mut ext_addrs: Vec<usize> = Vec::with_capacity(num_exts);
    for _ in 0..num_exts {
        let n = read_u32(&mut pos)? as usize;
        let name = std::str::from_utf8(read_slice(&mut pos, n)?).map_err(|_| "bad utf8")?;
        let c_name = CString::new(name).map_err(|_| "nul in sym")?;
        let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c_name.as_ptr()) };
        if ptr.is_null() {
            return Err(format!("unresolved external symbol `{name}`"));
        }
        ext_addrs.push(ptr as usize);
    }

    struct DataItem<'a> {
        align: usize,
        bytes: &'a [u8],
        relocs: Vec<(u32, u8, u32, i64)>,
    }
    let mut datas = Vec::with_capacity(num_datas);
    for _ in 0..num_datas {
        let align = (read_u32(&mut pos)? as usize).max(1);
        let len = read_u32(&mut pos)? as usize;
        let data_bytes = read_slice(&mut pos, len)?;
        let nrel = read_u32(&mut pos)? as usize;
        let mut relocs = Vec::with_capacity(nrel);
        for _ in 0..nrel {
            let off = read_u32(&mut pos)?;
            let tk = read_u8(&mut pos)?;
            let ti = read_u32(&mut pos)?;
            let add = read_i64(&mut pos)?;
            relocs.push((off, tk, ti, add));
        }
        datas.push(DataItem { align, bytes: data_bytes, relocs });
    }

    struct FuncItem<'a> {
        name: &'a str,
        is_export: bool,
        code: &'a [u8],
        relocs: Vec<(u32, u8, u8, u32, i64)>,
    }
    let mut funcs = Vec::with_capacity(num_funcs);
    let mut total_call_relocs = 0usize;
    let mut total_got_relocs = 0usize;
    for _ in 0..num_funcs {
        let nlen = read_u32(&mut pos)? as usize;
        let name = std::str::from_utf8(read_slice(&mut pos, nlen)?).map_err(|_| "bad utf8")?;
        let is_export = read_u8(&mut pos)? != 0;
        let clen = read_u32(&mut pos)? as usize;
        let code = read_slice(&mut pos, clen)?;
        let nrel = read_u32(&mut pos)? as usize;
        let mut relocs = Vec::with_capacity(nrel);
        for _ in 0..nrel {
            let off = read_u32(&mut pos)?;
            let kind = read_u8(&mut pos)?;
            let tk = read_u8(&mut pos)?;
            let ti = read_u32(&mut pos)?;
            let add = read_i64(&mut pos)?;
            if kind == 1 { total_call_relocs += 1; }
            if kind == 4 || kind == 5 { total_got_relocs += 1; }
            relocs.push((off, kind, tk, ti, add));
        }
        funcs.push(FuncItem { name, is_export, code, relocs });
    }

    let mut off = 0usize;
    let mut func_offs = Vec::with_capacity(num_funcs);
    for f in &funcs {
        off = align_up(off, 16);
        func_offs.push(off);
        off += f.code.len();
    }
    off = align_up(off, 16);
    let veneer_base_off = off;
    off += total_call_relocs * 16;
    off = align_up(off, 8);
    let got_base_off = off;
    off += total_got_relocs * 8;
    let mut data_offs = Vec::with_capacity(num_datas);
    for d in &datas {
        off = align_up(off, d.align);
        data_offs.push(off);
        off += d.bytes.len();
    }
    let map_len = align_up(off.max(16), 16384);

    let base_ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
            -1,
            0,
        )
    };
    if base_ptr == libc::MAP_FAILED {
        return Err("mmap(MAP_JIT) failed".to_string());
    }
    let base = base_ptr as usize;
    let resolve = |tk: u8, ti: u32, add: i64| -> Result<usize, String> {
        let raw = match tk {
            0 => base + *func_offs.get(ti as usize).ok_or("bad func idx")?,
            1 => base + *data_offs.get(ti as usize).ok_or("bad data idx")?,
            2 => *ext_addrs.get(ti as usize).ok_or("bad ext idx")?,
            _ => return Err("bad target kind".to_string()),
        };
        Ok(raw.wrapping_add_signed(add as isize))
    };

    let mut veneer_next = veneer_base_off;
    let mut got_next = got_base_off;
    let mut got_slots: HashMap<(u8, u32, i64), usize> = HashMap::new();

    unsafe { pthread_jit_write_protect_np(0); }

    let patch_res: Result<(), String> = (|| {
        for (i, f) in funcs.iter().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(f.code.as_ptr(), (base + func_offs[i]) as *mut u8, f.code.len());
            }
        }
        for (i, d) in datas.iter().enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(d.bytes.as_ptr(), (base + data_offs[i]) as *mut u8, d.bytes.len());
            }
        }
        for (i, d) in datas.iter().enumerate() {
            for &(roff, tk, ti, add) in &d.relocs {
                let target = resolve(tk, ti, add)?;
                let dst = (base + data_offs[i] + roff as usize) as *mut u64;
                unsafe { dst.write_unaligned(target as u64); }
            }
        }
        for (i, f) in funcs.iter().enumerate() {
            let fbase = base + func_offs[i];
            for &(roff, kind, tk, ti, add) in &f.relocs {
                let pc = fbase + roff as usize;
                let target = resolve(tk, ti, add)?;
                match kind {
                    1 => {
                        let mut dest = target;
                        let delta = (dest as isize).wrapping_sub(pc as isize);
                        if !(-0x0800_0000..0x0800_0000).contains(&delta) {
                            let vaddr = base + veneer_next;
                            veneer_next += 16;
                            unsafe {
                                (vaddr as *mut u32).write(0x5800_0050);
                                ((vaddr + 4) as *mut u32).write(0xD61F_0200);
                                ((vaddr + 8) as *mut u64).write(target as u64);
                            }
                            dest = vaddr;
                        }
                        let imm26 = (((dest as isize - pc as isize) >> 2) as u32) & 0x03FF_FFFF;
                        let p = pc as *mut u32;
                        let insn = unsafe { p.read() };
                        unsafe { p.write((insn & 0xFC00_0000) | imm26); }
                    }
                    2 | 4 => {
                        let sym_addr = if kind == 4 {
                            *got_slots.entry((tk, ti, add)).or_insert_with(|| {
                                let gaddr = base + got_next;
                                got_next += 8;
                                unsafe { (gaddr as *mut u64).write(target as u64); }
                                gaddr
                            })
                        } else {
                            target
                        };
                        let page_delta = ((sym_addr >> 12) as isize) - ((pc >> 12) as isize);
                        let immlo = ((page_delta as u32) & 0x3) << 29;
                        let immhi = (((page_delta as u32) >> 2) & 0x7FFFF) << 5;
                        let p = pc as *mut u32;
                        let insn = unsafe { p.read() };
                        unsafe { p.write((insn & 0x9F00_001F) | immlo | immhi); }
                    }
                    3 | 5 => {
                        let sym_addr = if kind == 5 {
                            *got_slots.entry((tk, ti, add)).or_insert_with(|| {
                                let gaddr = base + got_next;
                                got_next += 8;
                                unsafe { (gaddr as *mut u64).write(target as u64); }
                                gaddr
                            })
                        } else {
                            target
                        };
                        let p = pc as *mut u32;
                        let insn = unsafe { p.read() };
                        let page_off = (sym_addr & 0xFFF) as u32;
                        let shift = if (insn & 0x1F80_0000) == 0x1100_0000 {
                            0
                        } else {
                            let size = (insn >> 30) & 3;
                            let v = (insn >> 26) & 1;
                            let opc = (insn >> 22) & 3;
                            if v == 1 && size == 0 && opc >= 2 { 4 } else { size }
                        };
                        let imm12 = (page_off >> shift) & 0xFFF;
                        unsafe { p.write((insn & !(0xFFF << 10)) | (imm12 << 10)); }
                    }
                    6 => {
                        unsafe { (pc as *mut u64).write_unaligned(target as u64); }
                    }
                    _ => return Err(format!("unsupported reloc kind {kind}")),
                }
            }
        }
        Ok(())
    })();

    unsafe {
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(base_ptr, map_len);
    }
    if let Err(e) = patch_res {
        unsafe { libc::munmap(base_ptr, map_len); }
        return Err(e);
    }

    let map = registry().lock().map_err(|_| "registry lock poisoned".to_string())?;
    let mut patched = 0usize;
    for (i, f) in funcs.iter().enumerate() {
        if !f.is_export {
            continue;
        }
        if let Some(&slot) = map.get(f.name) {
            let ptr = (base + func_offs[i]) as *mut c_void;
            slot.store(ptr, Ordering::Release);
            patched += 1;
        }
    }
    Ok(patched)
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub fn apply_jit_patch(_jit_path: &str) -> Result<usize, String> {
    Err("MAP_JIT loader is currently macOS arm64 only".to_string())
}

#[cfg(unix)]
pub fn start() {
    let Ok(sock_path) = std::env::var("WHIZZLER_HOTPATCH_SOCK") else {
        return;
    };
    if sock_path.is_empty() {
        return;
    }
    STARTED.call_once(move || {
        let _ = std::fs::remove_file(&sock_path);
        let Ok(listener) = std::os::unix::net::UnixListener::bind(&sock_path) else {
            eprintln!("whizzler-hotpatch: failed to bind {sock_path}");
            return;
        };
        let _ = std::thread::Builder::new()
            .name("whizzler-hotpatch".into())
            .spawn(move || {
                for stream in listener.incoming().flatten() {
                    let mut reader = BufReader::new(stream);
                    let mut line = String::new();
                    if reader.read_line(&mut line).is_ok() {
                        let line = line.trim();
                        let reply = if let Some(jit_path) = line.strip_prefix("JIT\t") {
                            match apply_jit_patch(jit_path) {
                                Ok(n) => format!("OK {n}\n"),
                                Err(e) => format!("ERR {e}\n"),
                            }
                        } else {
                            let (path, syms_str) = line.split_once('\t').unwrap_or((line, ""));
                            let syms: Vec<&str> = syms_str.split(',').filter(|s| !s.is_empty()).collect();
                            match apply_patch(path, &syms) {
                                Ok(n) => format!("OK {n}\n"),
                                Err(e) => format!("ERR {e}\n"),
                            }
                        };
                        let mut writer = reader.into_inner();
                        let _ = writer.write_all(reply.as_bytes());
                        let _ = writer.flush();
                    }
                }
            });
    });
}

#[cfg(not(unix))]
pub fn start() {}

#[macro_export]
macro_rules! hotpatch_fn {
    (
        $vis:vis fn $name:ident ( $( $arg:ident : $aty:ty ),* $(,)? ) $( -> $ret:ty )? $body:block
    ) => {
        $vis fn $name( $( $arg : $aty ),* ) $( -> $ret )? {
            #[unsafe(export_name = concat!("__whizzler_hp_", stringify!($name)))]
            #[inline(never)]
            pub extern "C" fn __whizzler_impl( $( $arg : $aty ),* ) $( -> $ret )? $body

            static SLOT: ::std::sync::atomic::AtomicPtr<::std::ffi::c_void> =
                ::std::sync::atomic::AtomicPtr::new(__whizzler_impl as *mut ::std::ffi::c_void);
            static INIT: ::std::sync::Once = ::std::sync::Once::new();
            INIT.call_once(|| {
                $crate::register(concat!("__whizzler_hp_", stringify!($name)), &SLOT);
            });
            let ptr = SLOT.load(::std::sync::atomic::Ordering::Acquire);
            let f: extern "C" fn( $( $aty ),* ) $( -> $ret )? = unsafe { ::std::mem::transmute(ptr) };
            f( $( $arg ),* )
        }
    };
}
