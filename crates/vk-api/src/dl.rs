//! Where this shared library is: the driver's own files (the desktop's GPU process, the guest's presenter libraries) are
//! beside it.

use std::ffi::{c_char, c_void, CStr};
use std::path::PathBuf;

/// The path this shared library was loaded from.
pub(crate) fn library_path() -> Option<PathBuf> {
    #[repr(C)]
    struct DlInfo {
        fname: *const c_char,
        fbase: *mut c_void,
        sname: *const c_char,
        saddr: *mut c_void,
    }
    #[link(name = "dl")]
    extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> i32;
    }
    let mut info = DlInfo { fname: std::ptr::null(), fbase: std::ptr::null_mut(), sname: std::ptr::null(), saddr: std::ptr::null_mut() };
    // SAFETY: the address of a function of this library; `info` is written by the call.
    if unsafe { dladdr(library_path as *const c_void, &mut info) } == 0 || info.fname.is_null() {
        return None;
    }
    // SAFETY: dladdr returns a NUL-terminated path that lives as long as the library.
    let path = PathBuf::from(unsafe { CStr::from_ptr(info.fname) }.to_string_lossy().into_owned());
    Some(std::fs::canonicalize(&path).unwrap_or(path))
}
