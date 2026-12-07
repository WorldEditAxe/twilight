//! The GL commands whose arguments a guest lays out differently from wasm32: arrays of pointers and of `GLintptr` (guest words),
//! out-pointers to a pointer, and pointer arguments that are buffer offsets while a buffer is bound (`gen/offsets.rs`). nanite
//! calls `nb_<name>` for these (`sigs.txt`), handing over the guest's raw words.

use crate::host::{self, g2h, h2g};
use gl_api::gen::entry as gl;
use gl_core::types::*;
use std::ffi::c_void;

#[path = "gen/offsets.rs"]
mod offsets;

/// The pointer argument `v` of a command that takes an offset while a buffer is bound at `binding`.
pub fn offset(v: u32, binding: u32) -> *const c_void {
    let mut bound: GLint = 0;
    // SAFETY: a query into a local.
    unsafe { gl::glGetIntegerv(binding, &mut bound) };
    if bound != 0 { v as usize as *const c_void } else { g2h::<c_void>(u64::from(v)) }
}

/// The `n` guest pointers of the array at guest address `g`, as pointers of this module (null stays null).
///
/// # Safety
/// `g` is 0 or a guest array of `n` words.
unsafe fn pointers(g: u32, n: i32) -> Vec<*const c_void> {
    if g == 0 || n <= 0 {
        return Vec::new();
    }
    // SAFETY: per the contract.
    (0..n as usize).map(|i| g2h::<c_void>(unsafe { host::guest_word(u64::from(g), i) }) as *const c_void).collect()
}

/// The `n` guest words of an array of `GLintptr` / `GLsizeiptr`.
///
/// # Safety
/// As [`pointers`].
unsafe fn words(g: u32, n: i32) -> Vec<isize> {
    if g == 0 || n <= 0 {
        return Vec::new();
    }
    // SAFETY: per the contract.
    (0..n as usize).map(|i| unsafe { host::guest_word(u64::from(g), i) } as i64 as isize).collect()
}

fn ptr_or_null<T>(v: &[T]) -> *const T {
    if v.is_empty() { std::ptr::null() } else { v.as_ptr() }
}

/// # Safety
/// The GL command's contract, with guest arrays.
#[no_mangle]
pub unsafe extern "C" fn nb_glShaderSource(shader: GLuint, count: GLsizei, strings: u32, lengths: *const GLint) {
    // SAFETY: per the contract.
    let p = unsafe { pointers(strings, count) };
    // SAFETY: as above.
    unsafe { gl::glShaderSource(shader, count, ptr_or_null(&p) as *const *const GLchar, lengths) }
}

/// # Safety
/// As [`nb_glShaderSource`].
#[no_mangle]
pub unsafe extern "C" fn nb_glShaderSourceARB(shader: GLuint, count: GLsizei, strings: u32, lengths: *const GLint) {
    // SAFETY: per the contract.
    unsafe { nb_glShaderSource(shader, count, strings, lengths) }
}

/// # Safety
/// As [`nb_glShaderSource`].
#[no_mangle]
pub unsafe extern "C" fn nb_glCreateShaderProgramv(kind: GLenum, count: GLsizei, strings: u32) -> GLuint {
    // SAFETY: per the contract.
    let p = unsafe { pointers(strings, count) };
    // SAFETY: as above.
    unsafe { gl::glCreateShaderProgramv(kind, count, ptr_or_null(&p) as *const *const GLchar) }
}

/// # Safety
/// As [`nb_glShaderSource`].
#[no_mangle]
pub unsafe extern "C" fn nb_glCreateShaderProgramvEXT(kind: GLenum, count: GLsizei, strings: u32) -> GLuint {
    // SAFETY: per the contract.
    unsafe { nb_glCreateShaderProgramv(kind, count, strings) }
}

/// # Safety
/// As [`nb_glShaderSource`].
#[no_mangle]
pub unsafe extern "C" fn nb_glTransformFeedbackVaryings(program: GLuint, count: GLsizei, varyings: u32, mode: GLenum) {
    // SAFETY: per the contract.
    let p = unsafe { pointers(varyings, count) };
    // SAFETY: as above.
    unsafe { gl::glTransformFeedbackVaryings(program, count, ptr_or_null(&p) as *const *const GLchar, mode) }
}

/// # Safety
/// As [`nb_glShaderSource`].
#[no_mangle]
pub unsafe extern "C" fn nb_glTransformFeedbackVaryingsEXT(program: GLuint, count: GLsizei, varyings: u32, mode: GLenum) {
    // SAFETY: per the contract.
    unsafe { nb_glTransformFeedbackVaryings(program, count, varyings, mode) }
}

/// # Safety
/// As [`nb_glShaderSource`]; `indices` is the guest's `GLuint *` (a guest address).
#[no_mangle]
pub unsafe extern "C" fn nb_glGetUniformIndices(program: GLuint, count: GLsizei, names: u32, indices: u32) {
    // SAFETY: per the contract.
    let p = unsafe { pointers(names, count) };
    // SAFETY: as above.
    unsafe { gl::glGetUniformIndices(program, count, ptr_or_null(&p) as *const *const GLchar, g2h::<GLuint>(u64::from(indices))) }
}

/// # Safety
/// As [`nb_glShaderSource`].
#[no_mangle]
pub unsafe extern "C" fn nb_glCompileShaderIncludeARB(shader: GLuint, count: GLsizei, paths: u32, lengths: u32) {
    // SAFETY: per the contract.
    let p = unsafe { pointers(paths, count) };
    // SAFETY: as above.
    unsafe { gl::glCompileShaderIncludeARB(shader, count, ptr_or_null(&p) as *const *const GLchar, g2h::<GLint>(u64::from(lengths))) }
}

/// The index arrays of a multi-draw: offsets while an element buffer is bound, else guest pointers.
///
/// # Safety
/// `g` is a guest array of `n` words.
unsafe fn index_arrays(g: u32, n: GLsizei) -> Vec<*const c_void> {
    if g == 0 || n <= 0 {
        return Vec::new();
    }
    let mut bound: GLint = 0;
    // SAFETY: a query into a local.
    unsafe { gl::glGetIntegerv(0x8895, &mut bound) };
    (0..n as usize)
        .map(|i| {
            // SAFETY: per the contract.
            let w = unsafe { host::guest_word(u64::from(g), i) };
            if bound != 0 { w as usize as *const c_void } else { g2h::<c_void>(w) as *const c_void }
        })
        .collect()
}

/// # Safety
/// The GL command's contract, with a guest array of `drawcount` words at `indices` and the counts at the guest address `count`.
#[no_mangle]
pub unsafe extern "C" fn nb_glMultiDrawElements(mode: GLenum, count: u32, type_: GLenum, indices: u32, drawcount: GLsizei) {
    // SAFETY: per the contract.
    let p = unsafe { index_arrays(indices, drawcount) };
    // SAFETY: as above.
    unsafe { gl::glMultiDrawElements(mode, g2h::<GLsizei>(u64::from(count)), type_, ptr_or_null(&p), drawcount) }
}

/// # Safety
/// As [`nb_glMultiDrawElements`].
#[no_mangle]
pub unsafe extern "C" fn nb_glMultiDrawElementsEXT(mode: GLenum, count: u32, type_: GLenum, indices: u32, drawcount: GLsizei) {
    // SAFETY: per the contract.
    unsafe { nb_glMultiDrawElements(mode, count, type_, indices, drawcount) }
}

/// # Safety
/// As [`nb_glMultiDrawElements`], the base vertices at the guest address `basevertex`.
#[no_mangle]
pub unsafe extern "C" fn nb_glMultiDrawElementsBaseVertex(mode: GLenum, count: u32, type_: GLenum, indices: u32, drawcount: GLsizei, basevertex: u32) {
    // SAFETY: per the contract.
    let p = unsafe { index_arrays(indices, drawcount) };
    // SAFETY: as above.
    unsafe {
        gl::glMultiDrawElementsBaseVertex(mode, g2h::<GLsizei>(u64::from(count)), type_, ptr_or_null(&p), drawcount, g2h::<GLint>(u64::from(basevertex)))
    }
}

/// # Safety
/// As [`nb_glMultiDrawElementsBaseVertex`].
#[no_mangle]
pub unsafe extern "C" fn nb_glMultiDrawElementsBaseVertexEXT(mode: GLenum, count: u32, type_: GLenum, indices: u32, drawcount: GLsizei, basevertex: u32) {
    // SAFETY: per the contract.
    unsafe { nb_glMultiDrawElementsBaseVertex(mode, count, type_, indices, drawcount, basevertex) }
}

/// A pointer Twilight answered as the guest's: an address of this memory above the guest's base is a guest pointer; a value
/// below it is an offset into a buffer (a vertex array's), handed back as it was given.
fn answer(p: *mut c_void) -> u64 {
    let v = p as usize as u32;
    // (single-memory mode: an address of a range nanite knows is a guest pointer, anything else an offset)
    if host::translated() { let g = if p.is_null() { 0 } else { h2g(p) }; return if g != 0 { u64::from(g) } else { u64::from(v) }; }
    if v >= host::base() && host::base() != 0 { u64::from(h2g(p)) } else { u64::from(v) }
}

/// Runs `f` with an out-pointer and writes what it got to the guest word at `out`.
///
/// # Safety
/// `out` is 0 or a writable guest word.
unsafe fn out_pointer(out: u32, f: impl FnOnce(*mut *mut c_void)) {
    let mut p: *mut c_void = std::ptr::null_mut();
    f(&mut p);
    if out != 0 {
        // SAFETY: per the contract.
        unsafe { host::write_word(g2h(u64::from(out)), answer(p)) };
    }
}

macro_rules! pointer_queries {
    ($($nb:ident $gl:ident ($($a:ident: $t:ty),*);)*) => {$(
        /// # Safety
        /// The GL command's contract; `out` a writable guest word.
        #[no_mangle]
        pub unsafe extern "C" fn $nb($($a: $t,)* out: u32) {
            // SAFETY: per the contract.
            unsafe { out_pointer(out, |p| gl::$gl($($a,)* p)) }
        }
    )*};
}

pointer_queries! {
    nb_glGetPointerv glGetPointerv (pname: GLenum);
    nb_glGetPointervKHR glGetPointerv (pname: GLenum);
    nb_glGetPointervEXT glGetPointerv (pname: GLenum);
    nb_glGetBufferPointerv glGetBufferPointerv (target: GLenum, pname: GLenum);
    nb_glGetBufferPointervARB glGetBufferPointerv (target: GLenum, pname: GLenum);
    nb_glGetBufferPointervOES glGetBufferPointerv (target: GLenum, pname: GLenum);
    nb_glGetNamedBufferPointerv glGetNamedBufferPointerv (buffer: GLuint, pname: GLenum);
    nb_glGetNamedBufferPointervEXT glGetNamedBufferPointerv (buffer: GLuint, pname: GLenum);
    nb_glGetVertexAttribPointerv glGetVertexAttribPointerv (index: GLuint, pname: GLenum);
    nb_glGetVertexAttribPointervARB glGetVertexAttribPointerv (index: GLuint, pname: GLenum);
    nb_glGetVertexAttribPointervNV glGetVertexAttribPointerv (index: GLuint, pname: GLenum);
    nb_glGetPointeri_vEXT glGetPointeri_vEXT (pname: GLenum, index: GLuint);
    nb_glGetPointerIndexedvEXT glGetPointerIndexedvEXT (pname: GLenum, index: GLuint);
    nb_glGetVertexArrayPointervEXT glGetVertexArrayPointervEXT (vaobj: GLuint, pname: GLenum);
    nb_glGetVertexArrayPointeri_vEXT glGetVertexArrayPointeri_vEXT (vaobj: GLuint, index: GLuint, pname: GLenum);
}

/// # Safety
/// The GL command's contract, guest arrays of `count` words at `offsets` and `sizes`, of `count` GLuints at `buffers`.
#[no_mangle]
pub unsafe extern "C" fn nb_glBindBuffersRange(target: GLenum, first: GLuint, count: GLsizei, buffers: u32, offsets: u32, sizes: u32) {
    // SAFETY: per the contract.
    let (o, s) = unsafe { (words(offsets, count), words(sizes, count)) };
    // SAFETY: as above.
    unsafe { gl::glBindBuffersRange(target, first, count, g2h::<GLuint>(u64::from(buffers)), ptr_or_null(&o), ptr_or_null(&s)) }
}

/// # Safety
/// As [`nb_glBindBuffersRange`], the strides at the guest address `strides`.
#[no_mangle]
pub unsafe extern "C" fn nb_glBindVertexBuffers(first: GLuint, count: GLsizei, buffers: u32, offsets: u32, strides: u32) {
    // SAFETY: per the contract.
    let o = unsafe { words(offsets, count) };
    // SAFETY: as above.
    unsafe { gl::glBindVertexBuffers(first, count, g2h::<GLuint>(u64::from(buffers)), ptr_or_null(&o), g2h::<GLsizei>(u64::from(strides))) }
}

/// # Safety
/// As [`nb_glBindVertexBuffers`].
#[no_mangle]
pub unsafe extern "C" fn nb_glVertexArrayVertexBuffers(vaobj: GLuint, first: GLuint, count: GLsizei, buffers: u32, offsets: u32, strides: u32) {
    // SAFETY: per the contract.
    let o = unsafe { words(offsets, count) };
    // SAFETY: as above.
    unsafe { gl::glVertexArrayVertexBuffers(vaobj, first, count, g2h::<GLuint>(u64::from(buffers)), ptr_or_null(&o), g2h::<GLsizei>(u64::from(strides))) }
}

/// The guest's callback cannot be called from here (it is guest code): the debug output stays in the message log
/// (`glGetDebugMessageLog`), as with no callback set.
macro_rules! no_callback {
    ($($nb:ident;)*) => {$(
        #[no_mangle]
        pub extern "C" fn $nb(_callback: u32, _user: u32) {}
    )*};
}

no_callback! { nb_glDebugMessageCallback; nb_glDebugMessageCallbackARB; nb_glDebugMessageCallbackKHR; nb_glDebugMessageCallbackAMD; }
