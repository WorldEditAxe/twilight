//! C string helpers of the hand-written commands.

use std::ffi::CStr;

use gl_core::types::*;

/// The string at `p` (NUL-terminated; invalid UTF-8 is replaced).
///
/// # Safety
/// `p` points to a NUL-terminated string.
pub(crate) unsafe fn read_cstr(p: *const GLchar) -> String {
    // SAFETY: forwarded contract.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Writes `s` as a NUL-terminated string of at most `buf_size` bytes (the terminator included) to `out` and the
/// number of characters written (the terminator excluded) to `length`. Null pointers are skipped.
///
/// # Safety
/// `out` is null or points to `buf_size` writable bytes; `length` is null or points to one `GLsizei`.
pub(crate) unsafe fn write_cstr(s: &str, buf_size: GLsizei, length: *mut GLsizei, out: *mut GLchar) {
    let mut n = 0usize;
    if !out.is_null() && buf_size > 0 {
        n = s.len().min(buf_size as usize - 1);
        // SAFETY: the caller guarantees `buf_size` writable bytes, and `n + 1 <= buf_size`.
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), out.cast::<u8>(), n);
            out.add(n).write(0);
        }
    }
    if !length.is_null() {
        // SAFETY: the caller guarantees `length` points to one `GLsizei`.
        unsafe { length.write(n as GLsizei) };
    }
}
