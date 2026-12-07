//! Helpers for the C ABI: slices from (pointer, count), C strings, the two-call enumeration idiom and pNext chains.

use std::ffi::{c_char, c_void, CStr};

use vk_types::*;

/// A slice from a C array (null pointer or zero count: empty).
///
/// # Safety
/// `ptr` must point to `count` valid, initialized elements when it is non-null and `count` is not zero.
pub unsafe fn slice<'a, T>(ptr: *const T, count: u32) -> &'a [T] {
    if ptr.is_null() || count == 0 {
        &[]
    } else {
        // SAFETY: the caller promises `count` valid elements at `ptr`.
        unsafe { std::slice::from_raw_parts(ptr, count as usize) }
    }
}

/// A C string as `&str` (null or not UTF-8: empty).
///
/// # Safety
/// `p` must be null or a NUL-terminated string that lives for `'a`.
pub unsafe fn cstr<'a>(p: *const c_char) -> &'a str {
    if p.is_null() {
        ""
    } else {
        // SAFETY: the caller promises a NUL-terminated string.
        unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
    }
}

/// `s` as a fixed-size NUL-terminated C array (truncated to fit).
pub fn fixed_cstr<const N: usize>(s: &str) -> [c_char; N] {
    let mut out = [0 as c_char; N];
    for (o, b) in out.iter_mut().zip(s.bytes().take(N - 1)) {
        *o = b as c_char;
    }
    out
}

/// The Vulkan enumeration idiom: with `out` null only the count is returned; otherwise up to `*count` items are
/// copied, `*count` is set to the number written and `VK_INCOMPLETE` reports a short array.
///
/// # Safety
/// `count` must be valid; `out`, when non-null, must have room for `*count` elements.
pub unsafe fn enumerate<T: Copy>(items: &[T], count: *mut u32, out: *mut T) -> VkResult {
    // SAFETY: per the contract above.
    unsafe {
        if out.is_null() {
            *count = items.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*count as usize).min(items.len());
        for (i, item) in items.iter().take(n).enumerate() {
            *out.add(i) = *item;
        }
        *count = n as u32;
        if n < items.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

/// The structures of a pNext chain.
pub struct Chain<'a> {
    next: *const VkBaseInStructure,
    _life: std::marker::PhantomData<&'a ()>,
}

impl<'a> Iterator for Chain<'a> {
    type Item = &'a VkBaseInStructure;
    fn next(&mut self) -> Option<Self::Item> {
        if self.next.is_null() {
            return None;
        }
        // SAFETY: a valid pNext chain is a list of structures starting with sType and pNext.
        let s = unsafe { &*self.next };
        self.next = s.pNext;
        Some(s)
    }
}

/// Iterates a pNext chain.
///
/// # Safety
/// `p_next` must be null or the head of a valid chain.
pub unsafe fn chain<'a>(p_next: *const c_void) -> Chain<'a> {
    Chain { next: p_next as *const VkBaseInStructure, _life: std::marker::PhantomData }
}

/// The structure of type `T` in a pNext chain.
///
/// # Safety
/// `p_next` must be null or the head of a valid chain.
pub unsafe fn find<'a, T: VkStructure>(p_next: *const c_void) -> Option<&'a T> {
    // SAFETY: the chain is valid and a structure whose sType is `T`'s is a `T`.
    unsafe { chain(p_next) }.find(|s| s.sType == T::STRUCTURE_TYPE).map(|s| unsafe { &*(s as *const VkBaseInStructure as *const T) })
}

/// The push constant bank (`VkPushConstantBankInfoNV`) a chain names: 0 without one.
///
/// # Safety
/// `p_next` must be null or the head of a valid chain.
pub unsafe fn push_bank(p_next: *const c_void) -> u32 {
    // SAFETY: the chain is valid.
    unsafe { find::<VkPushConstantBankInfoNV>(p_next) }.map_or(0, |b| b.bank)
}

/// The structure of type `T` in an output pNext chain.
///
/// # Safety
/// `p_next` must be null or the head of a valid chain.
pub unsafe fn find_mut<'a, T: VkStructure>(p_next: *mut c_void) -> Option<&'a mut T> {
    let mut p = p_next as *mut VkBaseOutStructure;
    while !p.is_null() {
        // SAFETY: a valid chain.
        unsafe {
            if (*p).sType == T::STRUCTURE_TYPE {
                return Some(&mut *(p as *mut T));
            }
            p = (*p).pNext;
        }
    }
    None
}

/// Rounds `v` up to a multiple of `align` (a power of two).
pub const fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

/// `Result` of the engine's fallible steps: the error is the `VkResult` to return.
pub type VkRes<T> = Result<T, VkResult>;

/// Collapses a step's result to the `VkResult` a command returns.
pub fn result(r: VkRes<()>) -> VkResult {
    match r {
        Ok(()) => VK_SUCCESS,
        Err(e) => e,
    }
}

/// An address that is `Send`/`Sync` because the thing it points to is owned and synchronized by the engine.
#[derive(Clone, Copy)]
pub struct SendPtr<T>(pub *mut T);
// SAFETY: see the type's documentation; users guard the pointee themselves.
unsafe impl<T> Send for SendPtr<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for SendPtr<T> {}

/// Locks a mutex, ignoring poisoning (a panic in one command must not wedge the others).
pub fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A diagnostic for whoever debugs a driver problem: printed when `VK_TWILIGHT_DEBUG` is set.
pub fn diag(msg: &str) {
    if std::env::var_os("VK_TWILIGHT_DEBUG").is_some() {
        eprintln!("vk-core: {msg}");
    }
}
