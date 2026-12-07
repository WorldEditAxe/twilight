//! Tests of the texture and sampler entry points through the generated C ABI.

use std::ffi::c_void;
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::ContextAttribs;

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

#[test]
fn textures_round_trip_through_the_c_abi() {
    let h = current();
    let mut t = 0u32;
    let pixels: Vec<u8> = (0..16).collect();
    let (mut w, mut min) = (0i32, 0i32);
    let mut out = [0u8; 16];
    // SAFETY: pointers are valid for the sizes the commands read and write.
    unsafe {
        glGenTextures(1, &mut t);
        assert_eq!(glIsTexture(t), 0);
        glBindTexture(GL_TEXTURE_2D, t);
        assert_eq!(glIsTexture(t), 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8 as i32, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.as_ptr().cast::<c_void>());
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &mut w);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as i32);
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &mut min);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out.as_mut_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
    }
    assert_eq!((w, min), (2, GL_LINEAR as i32));
    // The null adapter reads back zeros.
    assert_eq!(out, [0u8; 16]);
    // SAFETY: plain value arguments and a null pixel pointer.
    unsafe {
        glBindTexture(GL_TEXTURE_3D, t);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 1, 1, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glDeleteTextures(1, &t);
        assert_eq!(glIsTexture(t), 0);
    }
    release(h);
}

#[test]
fn sampler_and_border_color_entry_points() {
    let h = current();
    let mut s = 0u32;
    let mut c = [0f32; 4];
    let mut iu = [0u32; 4];
    // SAFETY: pointers are valid for the values of each parameter.
    unsafe {
        glGenSamplers(1, &mut s);
        glBindSampler(2, s);
        glSamplerParameterfv(s, GL_TEXTURE_BORDER_COLOR, [0.5f32, 0.25, 0.0, 1.0].as_ptr());
        glGetSamplerParameterfv(s, GL_TEXTURE_BORDER_COLOR, c.as_mut_ptr());
        glSamplerParameterIuiv(s, GL_TEXTURE_BORDER_COLOR, [4_000_000_000u32, 1, 2, 3].as_ptr());
        glGetSamplerParameterIuiv(s, GL_TEXTURE_BORDER_COLOR, iu.as_mut_ptr());
        assert_eq!(glGetError(), GL_NO_ERROR);
        assert_eq!(glIsSampler(s), 1);
        glSamplerParameteri(s, GL_TEXTURE_BASE_LEVEL, 1);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
    }
    assert_eq!(c, [0.5, 0.25, 0.0, 1.0]);
    assert_eq!(iu, [4_000_000_000, 1, 2, 3]);
    release(h);
}

#[test]
fn pixel_buffers_turn_pointers_into_offsets() {
    let h = current();
    let (mut t, mut b) = (0u32, 0u32);
    let data = [7u8; 64];
    // SAFETY: pointers are valid; with a pixel unpack buffer bound the pixels argument is an offset.
    unsafe {
        glGenTextures(1, &mut t);
        glBindTexture(GL_TEXTURE_2D, t);
        glGenBuffers(1, &mut b);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, 64, data.as_ptr().cast::<c_void>(), GL_STATIC_DRAW);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8 as i32, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, 16usize as *const c_void);
        assert_eq!(glGetError(), GL_NO_ERROR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8 as i32, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, 60usize as *const c_void);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
    }
    release(h);
}
