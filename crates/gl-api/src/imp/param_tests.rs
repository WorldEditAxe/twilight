//! Tests of the parameter commands' pointer handling and of the alias dispatch, through the generated C ABI.

use std::ffi::c_void;
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::ContextAttribs;

use crate::gen::commands::{BLOCKING, COMMAND_NAMES};
use crate::gen::entry::*;
use crate::runtime;

fn current() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs::default(), 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

fn release(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

/// A non-null pointer that must never be dereferenced.
fn poison<T>() -> *const T {
    std::ptr::NonNull::<T>::dangling().as_ptr().wrapping_add(1000)
}

#[test]
fn invalid_pnames_are_rejected_before_the_pointer_is_read() {
    let h = current();
    let mut s = 0u32;
    let mut t = 0u32;
    // SAFETY: the poisoned pointers are never read (that is what is tested); the others are valid.
    unsafe {
        glGenSamplers(1, &mut s);
        glCreateTextures(GL_TEXTURE_2D, 1, &mut t);
        assert_eq!(glGetError(), GL_NO_ERROR);
        // TEXTURE_SWIZZLE_RGBA is not a sampler parameter (it would read four values).
        glSamplerParameteriv(s, GL_TEXTURE_SWIZZLE_RGBA, poison::<i32>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glSamplerParameterfv(s, 0x1234, poison::<f32>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glSamplerParameterIiv(s, 0x1234, poison::<i32>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glSamplerParameterIuiv(s, 0x1234, poison::<u32>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glTexParameteriv(GL_TEXTURE_2D, 0x1234, poison::<i32>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glTextureParameteriv(t, 0x1234, poison::<i32>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glTextureParameterfv(t, 0x1234, poison::<f32>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glTextureParameterIiv(t, 0x1234, poison::<i32>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        // The valid vector parameters still read their values.
        let swz = [GL_RED as i32, GL_GREEN as i32, GL_BLUE as i32, GL_ALPHA as i32];
        glTextureParameteriv(t, GL_TEXTURE_SWIZZLE_RGBA, swz.as_ptr());
        let border = [0.5f32, 0.25, 0.125, 1.0];
        glSamplerParameterfv(s, GL_TEXTURE_BORDER_COLOR, border.as_ptr());
        assert_eq!(glGetError(), GL_NO_ERROR);
        let mut out = [0f32; 4];
        glGetSamplerParameterfv(s, GL_TEXTURE_BORDER_COLOR, out.as_mut_ptr());
        assert_eq!(out, border);
    }
    release(h);
}

#[test]
fn aliases_with_equivalent_types_are_dispatched() {
    let h = current();
    let mut b = 0u32;
    // SAFETY: valid pointers for the sizes the commands read and write.
    unsafe {
        glGenBuffers(1, &mut b);
        glBindBuffer(GL_ARRAY_BUFFER, b);
        // GLsizeiptrARB / GLintptrARB are the same types as GLsizeiptr / GLintptr.
        glBufferDataARB(GL_ARRAY_BUFFER, 8, [1u8, 2, 3, 4, 5, 6, 7, 8].as_ptr().cast::<c_void>(), GL_STATIC_DRAW);
        glBufferSubDataARB(GL_ARRAY_BUFFER, 2, 2, [9u8, 9].as_ptr().cast::<c_void>());
        let mut out = [0u8; 8];
        glGetBufferSubDataARB(GL_ARRAY_BUFFER, 0, 8, out.as_mut_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        assert_eq!(out, [1, 2, 9, 9, 5, 6, 7, 8]);
        // GLenum vs GLint internalformat: cast by the generated call.
        let mut t = 0u32;
        glGenTextures(1, &mut t);
        glBindTexture(GL_TEXTURE_3D, t);
        glTexImage3DEXT(GL_TEXTURE_3D, 0, GL_RGBA8, 1, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, [0u8; 4].as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glClearDepthfOES(0.5);
        let mut d = 0f32;
        glGetFloatv(GL_DEPTH_CLEAR_VALUE, &mut d);
        assert_eq!(d, 0.5);
    }
    release(h);
}

#[test]
fn aliases_of_blocking_commands_block() {
    for n in ["glTexSubImage2D", "glTexSubImage2DEXT", "glGetBufferSubDataARB", "glReadnPixelsARB", "glGetColorTableEXT"] {
        assert!(COMMAND_NAMES.binary_search(&n).is_ok(), "{n}");
        assert!(BLOCKING.contains(&n), "{n} must dispatch as blocking");
    }
}
