//! Tests of the EXT_direct_state_access texture, renderbuffer and framebuffer entry points through the generated C ABI.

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
fn texture_commands_name_the_texture_and_leave_bindings_alone() {
    let h = current();
    let mut names = [0u32; 2];
    let texels: Vec<u8> = (0..64).collect();
    let (mut filter, mut bound, mut w) = (0i32, 0i32, 0i32);
    // SAFETY: pointers are valid for the sizes the commands read and write.
    unsafe {
        glGenTextures(2, names.as_mut_ptr());
        glBindTexture(GL_TEXTURE_2D, names[0]);
        glTextureImage2DEXT(names[1], GL_TEXTURE_2D, 0, GL_RGBA8 as i32, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels.as_ptr().cast::<c_void>());
        glTextureParameteriEXT(names[1], GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as i32);
        assert_eq!(glGetError(), GL_NO_ERROR);
        assert_eq!(glIsTexture(names[1]), 1);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &mut bound);
        assert_eq!(bound as u32, names[0]);
        glGetTextureParameterivEXT(names[1], GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &mut filter);
        assert_eq!(filter as u32, GL_NEAREST);
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &mut filter);
        assert_eq!(filter as u32, GL_NEAREST_MIPMAP_LINEAR);
        glGetTextureLevelParameterivEXT(names[1], GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &mut w);
        assert_eq!(w, 4);
        // A target other than the texture's is an error; an unused name names a new texture.
        glTextureParameteriEXT(names[1], GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as i32);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glTextureParameteriEXT(9999, GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as i32);
        assert_eq!(glGetError(), GL_NO_ERROR);
        assert_eq!(glIsTexture(9999), 1);
        // Invalid targets and a proxy target with a texture.
        glTextureParameteriEXT(names[1], 0x1234, GL_TEXTURE_MIN_FILTER, GL_LINEAR as i32);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glTextureImage2DEXT(names[1], GL_PROXY_TEXTURE_2D, 0, GL_RGBA8 as i32, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        // Storage through the EXT command.
        glTextureStorage2DEXT(names[0], GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetTextureLevelParameterivEXT(names[0], GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &mut w);
        assert_eq!(w, 8);
    }
    release(h);
}

#[test]
fn multi_texture_commands_select_the_unit_without_changing_the_active_one() {
    let h = current();
    let (mut active, mut bound, mut wrap) = (0i32, 0i32, 0i32);
    let mut tex = 0u32;
    // SAFETY: pointers are valid for the sizes the commands read and write.
    unsafe {
        glGenTextures(1, &mut tex);
        glBindMultiTextureEXT(GL_TEXTURE0 + 3, GL_TEXTURE_2D, tex);
        glMultiTexParameteriEXT(GL_TEXTURE0 + 3, GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as i32);
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetIntegerv(GL_ACTIVE_TEXTURE, &mut active);
        assert_eq!(active as u32, GL_TEXTURE0);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &mut bound);
        assert_eq!(bound, 0);
        glGetMultiTexParameterivEXT(GL_TEXTURE0 + 3, GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, &mut wrap);
        assert_eq!(wrap as u32, GL_CLAMP_TO_EDGE);
        glMultiTexParameteriEXT(GL_TEXTURE0 + 9999, GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE as i32);
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glActiveTexture(GL_TEXTURE0 + 3);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &mut bound);
        assert_eq!(bound as u32, tex);
    }
    release(h);
}

#[test]
fn renderbuffer_and_framebuffer_commands_create_unused_names() {
    let h = current();
    let (mut tex, mut rbo, mut fbo) = (0u32, 0u32, 0u32);
    let (mut draw, mut name, mut width) = (0i32, 0i32, 0i32);
    // SAFETY: pointers are valid for the sizes the commands read and write.
    unsafe {
        glGenTextures(1, &mut tex);
        glGenRenderbuffers(1, &mut rbo);
        glGenFramebuffers(1, &mut fbo);
        glTextureStorage2DEXT(tex, GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
        glNamedRenderbufferStorageEXT(rbo, GL_DEPTH_COMPONENT24, 8, 8);
        glNamedFramebufferTexture2DEXT(fbo, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glNamedFramebufferRenderbufferEXT(fbo, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbo);
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &mut draw);
        assert_eq!(draw, 0);
        assert_eq!(glCheckNamedFramebufferStatusEXT(fbo, GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
        glGetNamedFramebufferAttachmentParameterivEXT(fbo, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &mut name);
        assert_eq!(name as u32, tex);
        glGetNamedRenderbufferParameterivEXT(rbo, GL_RENDERBUFFER_WIDTH, &mut width);
        assert_eq!(width, 8);
        // The state is queried with the framebuffer bound.
        glFramebufferDrawBufferEXT(fbo, GL_NONE);
        glGetFramebufferParameterivEXT(fbo, GL_DRAW_BUFFER, &mut draw);
        assert_eq!(draw as u32, GL_NONE);
        glGetIntegerv(GL_DRAW_BUFFER, &mut draw);
        assert_eq!(draw as u32, GL_BACK);
        // Unused names make new objects (a renderbuffer, a framebuffer); the parameter commands want generated ones.
        glNamedRenderbufferStorageEXT(77, GL_RGBA8, 4, 4);
        assert_eq!(glGetError(), GL_NO_ERROR);
        assert_eq!(glIsRenderbuffer(77), 1);
        glNamedFramebufferRenderbufferEXT(88, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, 77);
        assert_eq!(glGetError(), GL_NO_ERROR);
        assert_eq!(glIsFramebuffer(88), 1);
        glNamedFramebufferParameteriEXT(99, GL_FRAMEBUFFER_DEFAULT_WIDTH, 4);
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glNamedRenderbufferStorageEXT(0, GL_RGBA8, 4, 4);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
    }
    release(h);
}
