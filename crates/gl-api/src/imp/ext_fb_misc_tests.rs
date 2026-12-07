//! EXT_framebuffer_blit_layers, AMD_framebuffer_sample_positions and the other framebuffer / draw extensions of
//! `ext_fb_misc` through the C ABI.

use std::sync::Arc;

use gl_core::enums::*;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

fn new_ctx(profile: Profile) -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs { profile, ..ContextAttribs::default() }, 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

fn done(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

fn err() -> u32 {
    // SAFETY: plain call.
    unsafe { glGetError() }
}

/// A framebuffer with a 2D array texture of `layers` layers at the color attachment, left bound to `GL_FRAMEBUFFER`.
fn array_fbo(layers: i32) -> u32 {
    // SAFETY: plain calls on fresh names.
    unsafe {
        let (mut tex, mut fb) = ([0u32], [0u32]);
        glGenTextures(1, tex.as_mut_ptr());
        glBindTexture(GL_TEXTURE_2D_ARRAY, tex[0]);
        glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 4, 4, layers);
        glGenFramebuffers(1, fb.as_mut_ptr());
        glBindFramebuffer(GL_FRAMEBUFFER, fb[0]);
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex[0], 0, 0);
        fb[0]
    }
}

#[test]
fn blit_layer_copies_one_layer_and_checks_the_layers() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        let src = array_fbo(3);
        let mut dst = [0u32];
        glGenFramebuffers(1, dst.as_mut_ptr());
        let mut dtex = [0u32];
        glGenTextures(1, dtex.as_mut_ptr());
        glBindTexture(GL_TEXTURE_2D_ARRAY, dtex[0]);
        glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 4, 4, 2);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst[0]);
        glFramebufferTextureLayer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, dtex[0], 0, 0);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
        glBlitFramebufferLayerEXT(0, 0, 4, 4, 2, 0, 0, 4, 4, 1, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        assert_eq!(err(), GL_NO_ERROR);
        // Layers outside the attachments, and negative layers, are INVALID_VALUE.
        glBlitFramebufferLayerEXT(0, 0, 4, 4, 3, 0, 0, 4, 4, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        assert_eq!(err(), GL_INVALID_VALUE);
        glBlitFramebufferLayerEXT(0, 0, 4, 4, 0, 0, 0, 4, 4, 2, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        assert_eq!(err(), GL_INVALID_VALUE);
        glBlitFramebufferLayerEXT(0, 0, 4, 4, -1, 0, 0, 4, 4, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        assert_eq!(err(), GL_INVALID_VALUE);
        // All layers: the read has 3 layers, the draw 2.
        glBlitFramebufferLayersEXT(0, 0, 4, 4, 0, 0, 4, 4, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        assert_eq!(err(), GL_INVALID_OPERATION);
    }
    done(h);
}

fn fl(pname: u32) -> f32 {
    let mut v = [-1f32];
    // SAFETY: room for one value.
    unsafe { glGetFloatv(pname, v.as_mut_ptr()) };
    v[0]
}

#[test]
fn amd_sample_positions_set_and_query_one_pixel_pattern() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        assert_eq!(fl(GL_SUBSAMPLE_DISTANCE_AMD), 0.0625);
        let mut px = [0i32];
        glGetIntegerv(GL_PIXELS_PER_SAMPLE_PATTERN_X_AMD, px.as_mut_ptr());
        assert_eq!(px[0], 1);
        assert_eq!(err(), GL_NO_ERROR);
        // The default framebuffer has no sample positions to set.
        glSetMultisamplefvAMD(GL_SAMPLE_POSITION, 0, [0.25f32, 0.75].as_ptr());
        assert_eq!(err(), GL_INVALID_OPERATION);

        let fb = array_fbo(1);
        glBindRenderbuffer(GL_RENDERBUFFER, 0);
        // A 2D array texture of one layer is not multisampled: SAMPLES is 0, so every sample index is out of range.
        glSetMultisamplefvAMD(GL_SAMPLE_POSITION, 0, [0.25f32, 0.75].as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glGetError();

        let (mut rb, mut ms) = ([0u32], [0u32]);
        glGenRenderbuffers(1, rb.as_mut_ptr());
        glBindRenderbuffer(GL_RENDERBUFFER, rb[0]);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, 4, 4);
        glGenFramebuffers(1, ms.as_mut_ptr());
        glBindFramebuffer(GL_FRAMEBUFFER, ms[0]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb[0]);
        glSetMultisamplefvAMD(GL_SAMPLE_POSITION, 2, [0.26f32, 0.74].as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut p = [0f32; 2];
        glGetMultisamplefv(GL_SAMPLE_POSITION, 2, p.as_mut_ptr());
        assert_eq!(p, [0.25, 0.75], "quantized to the subsample distance");
        glSetMultisamplefvAMD(GL_SAMPLE_POSITION, 4, [0.5f32, 0.5].as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glSetMultisamplefvAMD(GL_SAMPLE_POSITION, 0, std::ptr::null());
        assert_eq!(err(), GL_NO_ERROR);

        // The framebuffer forms: numsamples, then pixelindex 0 or GL_ALL_PIXELS_AMD.
        let src = [0.125f32, 0.375, 0.625, 0.875];
        glFramebufferSamplePositionsfvAMD(GL_FRAMEBUFFER, 2, GL_ALL_PIXELS_AMD, src.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut out = [0f32; 4];
        glGetFramebufferParameterfvAMD(GL_FRAMEBUFFER, GL_SAMPLE_POSITION, 2, 0, 16, out.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(out, [0.125, 0.375, 0.625, 0.875]);
        glFramebufferSamplePositionsfvAMD(GL_FRAMEBUFFER, 2, 1, src.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glFramebufferSamplePositionsfvAMD(GL_FRAMEBUFFER, 5, 0, src.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glGetFramebufferParameterfvAMD(GL_FRAMEBUFFER, GL_SAMPLE_POSITION, 2, 1, 16, out.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glGetNamedFramebufferParameterfvAMD(ms[0], GL_SAMPLE_POSITION, 2, 0, 16, out.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glFramebufferSamplePositionsfvAMD(GL_FRAMEBUFFER, 2, 0, src.as_ptr());
        assert_eq!(err(), GL_INVALID_OPERATION);
        let _ = fb;
    }
    done(h);
}

#[test]
fn draw_texture_checks_its_names_and_the_texture() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        glDrawTextureNV(12345, 0, 0.0, 0.0, 4.0, 4.0, 0.5, 0.0, 0.0, 1.0, 1.0);
        assert_eq!(err(), GL_INVALID_VALUE);
        let mut tex = [0u32];
        glGenTextures(1, tex.as_mut_ptr());
        glBindTexture(GL_TEXTURE_2D, tex[0]);
        // No storage: the texture is not complete.
        glDrawTextureNV(tex[0], 0, 0.0, 0.0, 4.0, 4.0, 0.5, 0.0, 0.0, 1.0, 1.0);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
        glDrawTextureNV(tex[0], 999, 0.0, 0.0, 4.0, 4.0, 0.5, 0.0, 0.0, 1.0, 1.0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glDrawTextureNV(tex[0], 0, 0.0, 0.0, 4.0, 4.0, 0.5, 0.0, 0.0, 1.0, 1.0);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn vertex_attrib_integer_64bit_three_and_four_components() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        glVertexAttribL3i64NV(1, -2, 3, 4);
        assert_eq!(err(), GL_NO_ERROR);
        let mut out = [0i64; 2];
        glGetVertexAttribLi64vNV(1, GL_CURRENT_VERTEX_ATTRIB, out.as_mut_ptr());
        assert_eq!(out, [-2, 3]);
        let v: [u64; 4] = [1, 2, 3, u64::MAX];
        glVertexAttribL4ui64vNV(2, v.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        glVertexAttribL4ui64NV(GL_MAX_VERTEX_ATTRIBS, 1, 2, 3, 4);
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn array_object_ati_takes_conventional_arrays_from_object_buffers() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        let buf = glNewObjectBufferATI(64, std::ptr::null(), GL_STATIC_ATI);
        assert_eq!(err(), GL_NO_ERROR);
        glArrayObjectATI(GL_VERTEX_ARRAY, 3, GL_FLOAT, 0, buf, 16);
        assert_eq!(err(), GL_NO_ERROR);
        let mut off = [0i32];
        glGetArrayObjectivATI(GL_VERTEX_ARRAY, GL_ARRAY_OBJECT_OFFSET_ATI, off.as_mut_ptr());
        assert_eq!(off[0], 16);
        // The element array is not an ArrayObjectATI array (the spec's arrays are those of EnableClientState).
        glArrayObjectATI(GL_ELEMENT_ARRAY_ATI, 1, GL_UNSIGNED_INT, 0, buf, 0);
        assert_eq!(err(), GL_INVALID_ENUM);
        glArrayObjectATI(GL_VERTEX_ARRAY, 3, GL_FLOAT, 0, buf, 128);
        assert_eq!(err(), GL_INVALID_VALUE);
        glArrayObjectATI(GL_VERTEX_ARRAY, 3, GL_FLOAT, 0, 0x7fff_ff00, 0);
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn blend_parameteri_sets_the_overlap_mode() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        let mut v = [0i32];
        glGetIntegerv(GL_BLEND_OVERLAP_NV, v.as_mut_ptr());
        assert_eq!(v[0], GL_UNCORRELATED_NV as i32);
        glBlendParameteriNV(GL_BLEND_OVERLAP_NV, GL_CONJOINT_NV as i32);
        assert_eq!(err(), GL_NO_ERROR);
        glGetIntegerv(GL_BLEND_OVERLAP_NV, v.as_mut_ptr());
        assert_eq!(v[0], GL_CONJOINT_NV as i32);
        glBlendParameteriNV(GL_BLEND_OVERLAP_NV, 0x1234);
        assert_eq!(err(), GL_INVALID_ENUM);
        glGetIntegerv(GL_BLEND_PREMULTIPLIED_SRC_NV, v.as_mut_ptr());
        assert_eq!(v[0], 1);
        glBlendParameteriNV(GL_BLEND_PREMULTIPLIED_SRC_NV, 0);
        assert_eq!(err(), GL_NO_ERROR);
        glGetIntegerv(GL_BLEND_PREMULTIPLIED_SRC_NV, v.as_mut_ptr());
        assert_eq!(v[0], 0);
        glBlendParameteriNV(GL_BLEND_PREMULTIPLIED_SRC_NV, 1);
        assert_eq!(err(), GL_NO_ERROR);
        glBlendParameteriNV(GL_BLEND_PREMULTIPLIED_SRC_NV, 7);
        assert_eq!(err(), GL_INVALID_ENUM);
        glBlendParameteriNV(0x1234, 1);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn qcom_extended_get_lists_objects_and_reports_texture_levels() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        let mut tex = [0u32];
        glGenTextures(1, tex.as_mut_ptr());
        glBindTexture(GL_TEXTURE_2D, tex[0]);
        glTexStorage2D(GL_TEXTURE_2D, 2, GL_RGBA8, 8, 4);
        let mut out = [0u32; 8];
        let mut n = [-1i32];
        glExtGetTexturesQCOM(out.as_mut_ptr(), 8, n.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(n[0], 1);
        assert_eq!(out[0], tex[0]);
        let mut w = [0i32];
        glExtGetTexLevelParameterivQCOM(tex[0], GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH_QCOM, w.as_mut_ptr());
        assert_eq!(w[0], 8);
        glExtGetTexLevelParameterivQCOM(tex[0], GL_TEXTURE_2D, 1, GL_TEXTURE_WIDTH_QCOM, w.as_mut_ptr());
        assert_eq!(w[0], 4);
        glExtGetTexLevelParameterivQCOM(tex[0], GL_TEXTURE_2D, 0, GL_TEXTURE_NUM_LEVELS_QCOM, w.as_mut_ptr());
        assert_eq!(w[0], 2);
        glExtGetTexLevelParameterivQCOM(tex[0], GL_TEXTURE_2D, 0, 0x1234, w.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
        glExtGetTexLevelParameterivQCOM(999_999, GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH_QCOM, w.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);

        let mut buf = [0u32];
        glGenBuffers(1, buf.as_mut_ptr());
        glBindBuffer(GL_ARRAY_BUFFER, buf[0]);
        glExtGetBuffersQCOM(out.as_mut_ptr(), 8, n.as_mut_ptr());
        assert_eq!(n[0], 1);
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        glExtGetBufferPointervQCOM(GL_ARRAY_BUFFER, &mut p);
        assert!(p.is_null());
        glExtGetBufferPointervQCOM(GL_UNIFORM_BUFFER, &mut p);
        assert_eq!(err(), GL_INVALID_ENUM);

        let prog = glCreateProgram();
        assert_eq!(glExtIsProgramBinaryQCOM(prog), 0);
        glExtGetProgramsQCOM(out.as_mut_ptr(), 8, n.as_mut_ptr());
        assert_eq!(n[0], 1);
        glExtGetShadersQCOM(out.as_mut_ptr(), 8, n.as_mut_ptr());
        assert_eq!(n[0], 0);
        let mut len = [-1i32];
        glExtGetProgramBinarySourceQCOM(prog, GL_VERTEX_SHADER, std::ptr::null_mut(), len.as_mut_ptr());
        assert_eq!(len[0], 0);
        glExtIsProgramBinaryQCOM(0x7777);
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}
