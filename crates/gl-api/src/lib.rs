//! The OpenGL C ABI of twilight.
//!
//! * [`gen::entry`] (generated from gl.xml by `gen.mjs`): one `#[no_mangle] extern "system" fn glXxx` per command
//!   of the registry (all APIs). Each looks up the current context of the calling thread and calls the
//!   hand-written implementation in [`imp`] through [`runtime::dispatch`]; commands without an implementation
//!   record `GL_INVALID_OPERATION` and are counted ([`runtime::unimplemented_calls`]).
//! * Those unimplemented commands are dropped: [`gen::commands::proc_address`] returns NULL for them (as a driver does
//!   for an unsupported function), and `tools/DROPPED.md` lists each one with its reason.
//! * [`runtime`]: the context registry (handles, current context per thread) and dispatch.
//! * [`gen::commands`]: command names (the dispatch index), the blocking list and `proc_address`.

pub mod gen;
pub mod imp;
pub mod runtime;
pub mod threaded;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bench_tests;

pub use gen::commands::{BLOCKING, COMMAND_NAMES, N_COMMANDS};

use std::ffi::c_void;

use gl_core::types::*;

/// `GLDEBUGPROC` (KHR_debug, GL 4.3).
pub type GLDEBUGPROC = Option<
    unsafe extern "system" fn(GLenum, GLenum, GLuint, GLenum, GLsizei, *const GLchar, *const c_void),
>;
/// `GLDEBUGPROCARB`.
pub type GLDEBUGPROCARB = GLDEBUGPROC;
/// `GLDEBUGPROCKHR`.
pub type GLDEBUGPROCKHR = GLDEBUGPROC;
/// `GLDEBUGPROCAMD` (AMD_debug_output).
pub type GLDEBUGPROCAMD =
    Option<unsafe extern "system" fn(GLuint, GLenum, GLenum, GLsizei, *const GLchar, *mut c_void)>;
/// `GLVULKANPROCNV` (NV_draw_vulkan_image).
pub type GLVULKANPROCNV = Option<unsafe extern "system" fn()>;
