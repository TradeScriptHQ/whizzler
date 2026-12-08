//! Runtime jump-table and Unix-socket patch loader for `whizzler watch`.
//!
//! Wrap hot-reloadable functions with [`hotpatch_fn!`] and call [`start`] once
//! at program startup. When `WHIZZLER_HOTPATCH_SOCK` is not set (normal builds
//! and production), [`start`] is a no-op and each call is a single atomic load.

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

/// Register a function pointer slot under its exported C symbol name.
#[doc(hidden)]
pub fn register(symbol: &'static str, slot: &'static AtomicPtr<c_void>) {
    if let Ok(mut map) = registry().lock() {
        map.insert(symbol, slot);
    }
}

/// Apply a compiled patch `.dylib` / `.so` to all matching registered slots.
///
/// If `symbols` is empty, every registered symbol is looked up in the patch library.
/// Returns the number of function pointers swapped.
#[cfg(unix)]
pub fn apply_patch(dylib_path: &str, symbols: &[&str]) -> Result<usize, String> {
    let c_path = CString::new(dylib_path).map_err(|_| "invalid dylib path".to_string())?;
    // SAFETY: c_path is a valid NUL-terminated path; RTLD_LOCAL isolates patch symbols.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
    if handle.is_null() {
        // SAFETY: dlerror returns a static/thread-local C string or null.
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
        // SAFETY: handle is a valid dlopen handle and c_sym is NUL-terminated.
        let ptr = unsafe { libc::dlsym(handle, c_sym.as_ptr()) };
        if !ptr.is_null() {
            slot.store(ptr, Ordering::Release);
            patched += 1;
        }
    }
    Ok(patched)
}

/// Start the background hot-patch listener if `WHIZZLER_HOTPATCH_SOCK` is set.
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
                        let (path, syms_str) = line.split_once('\t').unwrap_or((line, ""));
                        let syms: Vec<&str> = syms_str.split(',').filter(|s| !s.is_empty()).collect();
                        let reply = match apply_patch(path, &syms) {
                            Ok(n) => format!("OK {n}\n"),
                            Err(e) => format!("ERR {e}\n"),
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

/// Declare a live hot-patchable function backed by an atomic jump-table slot.
///
/// Example:
/// ```ignore
/// whizzler_hotpatch::hotpatch_fn! {
///     pub fn compute(x: i32) -> i32 {
///         x * 2 + 1
///     }
/// }
/// ```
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
            // SAFETY: SLOT always holds a function pointer with the exact ABI of `__whizzler_impl`.
            let f: extern "C" fn( $( $aty ),* ) $( -> $ret )? = unsafe { ::std::mem::transmute(ptr) };
            f( $( $arg ),* )
        }
    };
}
