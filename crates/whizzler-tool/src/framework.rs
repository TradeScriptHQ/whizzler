//! System frameworks, opened where they are used.
//!
//! A `#[link(kind = "framework")]` makes dyld load the framework, and all
//! it depends on, before `main`: about 1.8 ms of CPU for IOKit,
//! CoreFoundation and CoreServices together. Cargo starts `whizzler` once per
//! compilation unit as the rustc wrapper, which never calls them; only the
//! front-end asks about the battery, and only `whizzler watch` listens to
//! FSEvents. Those open the framework with `dlopen` instead.

use std::ffi::{CStr, c_void};

/// A framework that stays loaded until the process ends.
pub struct Framework(*mut c_void);

impl Framework {
    /// `path` is the framework's binary, as dyld names it (the file need
    /// not exist: the system's frameworks are in the shared cache).
    pub fn open(path: &CStr) -> Option<Framework> {
        // SAFETY: a NUL-terminated path; the handle is only given to `dlsym`.
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        (!handle.is_null()).then_some(Framework(handle))
    }

    /// The address of `name` in the framework or in what it re-exports.
    ///
    /// # Safety
    /// `T` is a pointer (a function pointer of the symbol's C signature,
    /// or a pointer to the symbol's data).
    pub unsafe fn symbol<T: Copy>(&self, name: &CStr) -> Option<T> {
        const { assert!(size_of::<T>() == size_of::<*mut c_void>()) };
        // SAFETY: a handle of `dlopen` and a NUL-terminated name.
        let address = unsafe { libc::dlsym(self.0, name.as_ptr()) };
        // SAFETY: `T` is pointer-sized (checked above) and, by the caller's
        // contract, a pointer type: any non-null address is a valid value.
        (!address.is_null()).then(|| unsafe { std::mem::transmute_copy::<*mut c_void, T>(&address) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_framework_gives_its_symbols_and_only_those() {
        let cf = Framework::open(c"/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation").unwrap();
        // SAFETY: `CFRelease` is a function; it is not called.
        let release: Option<unsafe extern "C" fn(*const c_void)> = unsafe { cf.symbol(c"CFRelease") };
        assert!(release.is_some());
        // SAFETY: as above, were the symbol to exist.
        let missing: Option<unsafe extern "C" fn()> = unsafe { cf.symbol(c"whizzler_no_such_symbol") };
        assert!(missing.is_none());
        assert!(Framework::open(c"/System/Library/Frameworks/WhizzlerNoSuch.framework/WhizzlerNoSuch").is_none());
    }
}
