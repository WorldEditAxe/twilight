//! The legacy vertex, fixed-point and object extension commands through the C ABI.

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

fn floats(pname: u32, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    // SAFETY: room for `n` values.
    unsafe { glGetFloatv(pname, v.as_mut_ptr()) };
    v
}

const ONE: i32 = 65536;

#[test]
fn sun_and_byte_coordinate_commands_set_the_current_attributes() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        glColor4fNormal3fVertex3fSUN(0.25, 0.5, 0.75, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(floats(GL_CURRENT_COLOR, 4), [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(floats(GL_CURRENT_NORMAL, 3), [0.0, 1.0, 0.0]);
        let tc = [0.5f32, 0.25];
        let c = [10u8, 20, 30, 255];
        let v = [4.0f32, 5.0, 6.0];
        glTexCoord2fColor4ubVertex3fvSUN(tc.as_ptr(), c.as_ptr(), v.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(floats(GL_CURRENT_TEXTURE_COORDS, 4), [0.5, 0.25, 0.0, 1.0]);
        let col = floats(GL_CURRENT_COLOR, 4);
        assert!((col[0] - 10.0 / 255.0).abs() < 1e-6 && col[3] == 1.0);
        // Byte coordinates are not normalized.
        glTexCoord2bOES(5, -6);
        assert_eq!(floats(GL_CURRENT_TEXTURE_COORDS, 4), [5.0, -6.0, 0.0, 1.0]);
        let b = [1i8, 2, 3];
        glMultiTexCoord3bvOES(GL_TEXTURE1, b.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        glActiveTexture(GL_TEXTURE1);
        assert_eq!(floats(GL_CURRENT_TEXTURE_COORDS, 4), [1.0, 2.0, 3.0, 1.0]);
        glActiveTexture(GL_TEXTURE0);
        // They are allowed between glBegin and glEnd and compile into lists.
        glNewList(1, GL_COMPILE);
        glBegin(GL_TRIANGLES);
        glColor3fVertex3fSUN(1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        glTexCoord2fVertex3fSUN(0.0, 0.0, 1.0, 0.0, 0.0);
        glVertex3bOES(0, 1, 0);
        glEnd();
        glEndList();
        assert_eq!(err(), GL_NO_ERROR);
        glCallList(1);
        assert_eq!(err(), GL_NO_ERROR);
        // The four-component window position keeps its w.
        glWindowPos4fMESA(1.0, 2.0, 0.5, 2.0);
        assert_eq!(err(), GL_NO_ERROR);
        let rp = floats(GL_CURRENT_RASTER_POSITION, 4);
        assert_eq!((rp[0], rp[1], rp[3]), (1.0, 2.0, 2.0));
    }
    done(h);
}

#[test]
fn fixed_point_commands_convert_and_keep_enumerants() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        glTranslatexOES(ONE * 3 / 2, 0, -2 * ONE);
        assert_eq!(err(), GL_NO_ERROR);
        let m = floats(GL_MODELVIEW_MATRIX, 16);
        assert_eq!((m[12], m[13], m[14]), (1.5, 0.0, -2.0));
        // A fixed-point value of a float parameter, an enumerant as is.
        glFogxOES(GL_FOG_START, ONE / 2);
        glFogxOES(GL_FOG_MODE, GL_LINEAR as i32);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(floats(GL_FOG_START, 1), [0.5]);
        let mut mode = [0i32];
        glGetIntegerv(GL_FOG_MODE, mode.as_mut_ptr());
        assert_eq!(mode[0], GL_LINEAR as i32);
        let mut fixed = [0i32];
        glGetFixedvOES(GL_FOG_START, fixed.as_mut_ptr());
        assert_eq!(fixed[0], ONE / 2);
        // Vectors: the light position and the texture environment color (4 values), the mode (an enumerant).
        let pos = [ONE, 2 * ONE, 3 * ONE, ONE];
        glPushMatrix();
        glLoadIdentity();
        glLightxvOES(GL_LIGHT0, GL_POSITION, pos.as_ptr());
        glPopMatrix();
        assert_eq!(err(), GL_NO_ERROR);
        let mut out = [0i32; 4];
        glGetLightxvOES(GL_LIGHT0, GL_POSITION, out.as_mut_ptr());
        assert_eq!(out, [ONE, 2 * ONE, 3 * ONE, ONE]);
        glTexEnvxOES(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE as i32);
        assert_eq!(err(), GL_NO_ERROR);
        let mut em = [0i32];
        glGetTexEnvxvOES(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, em.as_mut_ptr());
        assert_eq!(em[0], GL_REPLACE as i32);
        let col = [ONE / 4, ONE / 2, 3 * ONE / 4, ONE];
        glTexEnvxvOES(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR, col.as_ptr());
        let mut back = [0i32; 4];
        glGetTexEnvxvOES(GL_TEXTURE_ENV, GL_TEXTURE_ENV_COLOR, back.as_mut_ptr());
        assert_eq!(back, col);
        // The ES 1.x spellings are the same commands.
        glClearColorx(ONE / 4, 0, 0, ONE);
        assert_eq!(floats(GL_COLOR_CLEAR_VALUE, 4), [0.25, 0.0, 0.0, 1.0]);
        // OES_query_matrix: mantissa in [0.5, 1) and exponent of the current matrix.
        let (mut man, mut exp) = ([0i32; 16], [0i32; 16]);
        let valid = glQueryMatrixxOES(man.as_mut_ptr(), exp.as_mut_ptr());
        assert_eq!(valid, 0xFFFF);
        // m[12] = 1.5 = 0.75 * 2^1.
        assert_eq!((man[12], exp[12]), (ONE * 3 / 4, 1));
        assert_eq!(man[0], ONE / 2);
        assert_eq!(exp[0], 1);
        assert_eq!(err(), GL_NO_ERROR);
        // The same pname errors as the float command.
        glFogxOES(0x1234, 0);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn nv_and_apple_fences() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let mut f = [0u32; 2];
        glGenFencesNV(2, f.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert!(f[0] != 0 && f[0] != f[1]);
        // Generated but not set: not a fence, and it cannot be tested.
        assert_eq!(glIsFenceNV(f[0]), 0);
        glTestFenceNV(f[0]);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glSetFenceNV(f[0], 0x1234);
        assert_eq!(err(), GL_INVALID_ENUM);
        glSetFenceNV(f[0], 0x84F2);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(glIsFenceNV(f[0]), 1);
        glFinishFenceNV(f[0]);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(glTestFenceNV(f[0]), 1);
        let mut v = [0i32];
        glGetFenceivNV(f[0], 0x84F3, v.as_mut_ptr());
        assert_eq!(v[0], 1);
        glGetFenceivNV(f[0], 0x84F4, v.as_mut_ptr());
        assert_eq!(v[0], 0x84F2);
        glGetFenceivNV(f[0], 0x1234, v.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
        glDeleteFencesNV(2, f.as_ptr());
        assert_eq!(glIsFenceNV(f[0]), 0);
        // APPLE_fence shares the objects; the objects of glFinishObjectAPPLE.
        glGenFencesAPPLE(1, f.as_mut_ptr());
        glSetFenceAPPLE(f[0]);
        assert_eq!(glTestObjectAPPLE(0x8A0B, f[0]), 1);
        glFinishObjectAPPLE(0x8A0A, 0);
        assert_eq!(err(), GL_NO_ERROR);
        glFinishObjectAPPLE(0x1234, 0);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn nv_occlusion_queries_are_sample_queries() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let mut q = [0u32];
        glGenOcclusionQueriesNV(1, q.as_mut_ptr());
        assert_eq!(glIsOcclusionQueryNV(q[0]), 0);
        glBeginOcclusionQueryNV(q[0]);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(glIsOcclusionQueryNV(q[0]), 1);
        glBeginOcclusionQueryNV(q[0]);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glEndOcclusionQueryNV();
        let mut avail = [0i32];
        glGetOcclusionQueryivNV(q[0], 0x8867, avail.as_mut_ptr());
        assert_eq!(avail[0], 1);
        let mut count = [7u32];
        glGetOcclusionQueryuivNV(q[0], 0x8866, count.as_mut_ptr());
        assert_eq!(count[0], 0);
        glGetOcclusionQueryivNV(q[0], 0x1234, avail.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
        glDeleteOcclusionQueriesNV(1, q.as_ptr());
        assert_eq!(glIsOcclusionQueryNV(q[0]), 0);
    }
    done(h);
}

#[test]
fn multimode_draws_and_coverage_samples() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let modes = [GL_TRIANGLES, GL_POINTS];
        let first = [0i32, 3];
        let count = [0i32, 0];
        glMultiModeDrawArraysIBM(modes.as_ptr(), first.as_ptr(), count.as_ptr(), 2, 0);
        assert_eq!(err(), GL_NO_ERROR);
        glMultiModeDrawArraysIBM(modes.as_ptr(), first.as_ptr(), count.as_ptr(), -1, 0);
        assert_eq!(err(), GL_INVALID_VALUE);
        // Coverage samples below the color samples are an error; otherwise the storage has the color samples.
        let mut t = [0u32];
        glGenTextures(1, t.as_mut_ptr());
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, t[0]);
        glTexImage2DMultisampleCoverageNV(GL_TEXTURE_2D_MULTISAMPLE, 2, 4, GL_RGBA8 as i32, 8, 8, 1);
        assert_eq!(err(), GL_INVALID_VALUE);
        glTexImage2DMultisampleCoverageNV(GL_TEXTURE_2D_MULTISAMPLE, 8, 4, GL_RGBA8 as i32, 8, 8, 1);
        assert_eq!(err(), GL_NO_ERROR);
        let mut s = [0i32];
        glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_SAMPLES, s.as_mut_ptr());
        assert_eq!(s[0], 4);
    }
    done(h);
}

#[test]
fn multisampled_render_to_texture_attaches_and_reports_samples() {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let attribs = ContextAttribs { profile: Profile::Es, major: 3, minor: 2, api_gles: true, ..ContextAttribs::default() };
    let h = runtime::create_context(adapter, &attribs, 0).expect("context");
    assert!(runtime::make_current(h));
    unsafe {
        let (mut fb, mut tex, mut rb) = ([0u32], [0u32], [0u32]);
        glGenFramebuffers(1, fb.as_mut_ptr());
        glGenTextures(1, tex.as_mut_ptr());
        glBindFramebuffer(GL_FRAMEBUFFER, fb[0]);
        glBindTexture(GL_TEXTURE_2D, tex[0]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA as i32, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
        let mut max = [0i32];
        glGetIntegerv(GL_MAX_SAMPLES_EXT, max.as_mut_ptr());
        // More than the maximum is an error; the attachment point and texture are validated like glFramebufferTexture2D.
        glFramebufferTexture2DMultisampleEXT(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0, max[0] + 1);
        assert_eq!(err(), GL_INVALID_VALUE);
        glFramebufferTexture2DMultisampleEXT(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0, max[0]);
        assert_eq!(err(), GL_NO_ERROR);
        let samples = |attachment: u32| {
            let mut v = [-1i32];
            glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, attachment, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT, v.as_mut_ptr());
            v[0]
        };
        assert_eq!(samples(GL_COLOR_ATTACHMENT0), max[0]);
        assert_eq!(err(), GL_NO_ERROR);
        // With the multisampled depth-stencil renderbuffer of the same count the framebuffer is complete; readable.
        glGenRenderbuffers(1, rb.as_mut_ptr());
        glBindRenderbuffer(GL_RENDERBUFFER, rb[0]);
        glRenderbufferStorageMultisampleEXT(GL_RENDERBUFFER, max[0], GL_DEPTH24_STENCIL8, 1, 1);
        assert_eq!(err(), GL_NO_ERROR);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb[0]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rb[0]);
        assert_eq!(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
        glClearColor(1.0, 0.0, 1.0, 0.0);
        glClear(GL_COLOR_BUFFER_BIT);
        let mut px = [0u8; 4];
        glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px.as_mut_ptr().cast());
        assert_eq!(err(), GL_NO_ERROR);
        // A different renderbuffer sample count makes the framebuffer incomplete.
        glRenderbufferStorageMultisampleEXT(GL_RENDERBUFFER, 4, GL_DEPTH24_STENCIL8, 1, 1);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE);
        // samples 0 attaches the texture plainly.
        glFramebufferTexture2DMultisampleEXT(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0, 0);
        assert_eq!(samples(GL_COLOR_ATTACHMENT0), 0);
    }
    done(h);
}

fn has_extension(name: &str) -> bool {
    let mut n = [0i32];
    // SAFETY: one value.
    unsafe { glGetIntegerv(GL_NUM_EXTENSIONS, n.as_mut_ptr()) };
    (0..n[0] as u32).any(|i| {
        // SAFETY: a NUL-terminated string the context owns.
        let p = unsafe { glGetStringi(GL_EXTENSIONS, i) };
        !p.is_null() && unsafe { std::ffi::CStr::from_ptr(p.cast()) }.to_str() == Ok(name)
    })
}

#[test]
fn legacy_extensions_are_advertised_by_the_profiles_that_have_them() {
    let h = new_ctx(Profile::Compatibility);
    for e in [
        "GL_OES_byte_coordinates", "GL_OES_query_matrix", "GL_OES_fixed_point", "GL_SUN_vertex", "GL_MESA_window_pos", "GL_APPLE_fence",
        "GL_NV_fence", "GL_NV_occlusion_query", "GL_IBM_multimode_draw_arrays", "GL_NV_texture_multisample", "GL_NV_framebuffer_multisample_coverage",
    ] {
        assert!(has_extension(e), "{e} in the compatibility profile");
    }
    done(h);
    let h = new_ctx(Profile::Core);
    assert!(has_extension("GL_NV_framebuffer_multisample_coverage"));
    for e in ["GL_NV_fence", "GL_NV_occlusion_query", "GL_OES_fixed_point", "GL_SUN_vertex"] {
        assert!(!has_extension(e), "{e} is not in the core profile");
    }
    done(h);
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let attribs = ContextAttribs { profile: Profile::Es, major: 3, minor: 2, api_gles: true, ..ContextAttribs::default() };
    let h = runtime::create_context(adapter, &attribs, 0).expect("context");
    assert!(runtime::make_current(h));
    for e in ["GL_NV_fence", "GL_APPLE_framebuffer_multisample", "GL_EXT_multisampled_render_to_texture"] {
        assert!(has_extension(e), "{e} in OpenGL ES");
    }
    done(h);
}

#[test]
fn fixed_point_evaluators_materials_and_feedback() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let pts: [i32; 12] = [0, 0, 0, ONE, 0, 0, 2 * ONE, 0, 0, 3 * ONE, 0, 0];
        glMap1xOES(GL_MAP1_VERTEX_3, 0, ONE, 3, 4, pts.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut order = [0i32];
        glGetMapxvOES(GL_MAP1_VERTEX_3, GL_ORDER, order.as_mut_ptr());
        assert_eq!(order[0], 4);
        let mut dom = [0i32; 2];
        glGetMapxvOES(GL_MAP1_VERTEX_3, GL_DOMAIN, dom.as_mut_ptr());
        assert_eq!(dom, [0, ONE]);
        let mut coeff = [0i32; 12];
        glGetMapxvOES(GL_MAP1_VERTEX_3, GL_COEFF, coeff.as_mut_ptr());
        assert_eq!(coeff, pts);
        glGetMapxvOES(GL_TEXTURE_2D, GL_ORDER, order.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
        // The two-dimensional map: 2 x 2 points of one value.
        let p2 = [0i32, ONE, 2 * ONE, 3 * ONE];
        glMap2xOES(GL_MAP2_INDEX, 0, ONE, 2, 2, 0, ONE, 1, 2, p2.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut c2 = [0i32; 4];
        glGetMapxvOES(GL_MAP2_INDEX, GL_COEFF, c2.as_mut_ptr());
        assert_eq!(c2, p2);
        // Materials through the pointer form.
        glMaterialxOES(GL_FRONT, GL_SHININESS, 10 * ONE);
        let mut shine = [0i32];
        glGetMaterialxOES(GL_FRONT, GL_SHININESS, shine.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(shine[0], 10 * ONE);
        // Feedback in fixed point: a pass-through token and its value.
        let mut buf = [0i32; 8];
        // The driver writes the feedback values into `buf` later: hand it a mutable pointer, so the compiler does not
        // assume the array is unchanged.
        glFeedbackBufferxOES(8, GL_3D, buf.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(glRenderMode(GL_FEEDBACK), 0);
        glPassThrough(2.0);
        assert_eq!(glRenderMode(GL_RENDER), 2);
        assert_eq!(buf[0], (GL_PASS_THROUGH_TOKEN as i32) * ONE);
        assert_eq!(buf[1], 2 * ONE);
    }
    done(h);
}

#[test]
fn nv_coverage_samples_of_textures_and_renderbuffers() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let mut t = [0u32];
        glGenTextures(1, t.as_mut_ptr());
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, t[0]);
        glTexImage2DMultisampleCoverageNV(GL_TEXTURE_2D_MULTISAMPLE, 8, 4, GL_RGBA8 as i32, 8, 8, 1);
        assert_eq!(err(), GL_NO_ERROR);
        let level = |pname: u32| {
            let mut v = [-1i32];
            glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, pname, v.as_mut_ptr());
            v[0]
        };
        assert_eq!(level(GL_TEXTURE_COVERAGE_SAMPLES_NV), 8);
        assert_eq!(level(GL_TEXTURE_COLOR_SAMPLES_NV), 4);
        assert_eq!(level(GL_TEXTURE_SAMPLES), 4);
        // A plain multisample specification has the same coverage and color samples.
        glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 8, 8, 1);
        assert_eq!(level(GL_TEXTURE_COVERAGE_SAMPLES_NV), 4);
        assert_eq!(level(GL_TEXTURE_COLOR_SAMPLES_NV), 4);

        let mut modes = [0i32];
        glGetIntegerv(GL_MAX_MULTISAMPLE_COVERAGE_MODES_NV, modes.as_mut_ptr());
        assert!(modes[0] > 0);
        let mut pairs = vec![0i32; modes[0] as usize * 2];
        glGetIntegerv(GL_MULTISAMPLE_COVERAGE_MODES_NV, pairs.as_mut_ptr());
        assert!(pairs.chunks(2).all(|p| p[0] >= p[1] && p[1] > 0));
        assert!(pairs.chunks(2).any(|p| p == [8, 4]));

        let (mut color, mut depth) = ([0u32], [0u32]);
        glGenRenderbuffers(1, color.as_mut_ptr());
        glGenRenderbuffers(1, depth.as_mut_ptr());
        glBindRenderbuffer(GL_RENDERBUFFER, color[0]);
        glRenderbufferStorageMultisampleCoverageNV(GL_RENDERBUFFER, 8, 4, GL_RGBA8, 16, 16);
        assert_eq!(err(), GL_NO_ERROR);
        let rb = |pname: u32| {
            let mut v = [-1i32];
            glGetRenderbufferParameteriv(GL_RENDERBUFFER, pname, v.as_mut_ptr());
            v[0]
        };
        assert_eq!(rb(GL_RENDERBUFFER_COVERAGE_SAMPLES_NV), 8);
        assert_eq!(rb(GL_RENDERBUFFER_COLOR_SAMPLES_NV), 4);
        glRenderbufferStorageMultisampleCoverageNV(GL_RENDERBUFFER, 4, 8, GL_RGBA8, 16, 16);
        assert_ne!(err(), GL_NO_ERROR);
        glRenderbufferStorageMultisampleCoverageNV(GL_RENDERBUFFER, 8, 4, GL_RGBA8, 16, 16);
        glBindRenderbuffer(GL_RENDERBUFFER, depth[0]);
        glRenderbufferStorageMultisampleCoverageNV(GL_RENDERBUFFER, 8, 4, GL_DEPTH_COMPONENT24, 16, 16);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(rb(GL_RENDERBUFFER_COVERAGE_SAMPLES_NV), 8);
        assert_eq!(rb(GL_RENDERBUFFER_COLOR_SAMPLES_NV), 4);
        let mut fb = [0u32];
        glGenFramebuffers(1, fb.as_mut_ptr());
        glBindFramebuffer(GL_FRAMEBUFFER, fb[0]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color[0]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth[0]);
        assert_eq!(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
        // A depth renderbuffer with another color sample count is incomplete.
        glRenderbufferStorageMultisampleCoverageNV(GL_RENDERBUFFER, 8, 8, GL_DEPTH_COMPONENT24, 16, 16);
        assert_eq!(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE);
    }
    done(h);
}

#[test]
fn nv_occlusion_query_state_and_errors() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        let mut bits = [0i32];
        glGetIntegerv(GL_PIXEL_COUNTER_BITS_NV, bits.as_mut_ptr());
        assert!(bits[0] >= 24);
        let mut q = [0u32];
        glGenOcclusionQueriesNV(1, q.as_mut_ptr());
        glBeginOcclusionQueryNV(q[0]);
        assert_eq!(err(), GL_NO_ERROR);
        let mut cur = [-1i32];
        glGetIntegerv(GL_CURRENT_OCCLUSION_QUERY_ID_NV, cur.as_mut_ptr());
        assert_eq!(cur[0] as u32, q[0]);
        let mut other = [0u32];
        glGenOcclusionQueriesNV(1, other.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_OPERATION);
        glDeleteOcclusionQueriesNV(1, q.as_ptr());
        assert_eq!(err(), GL_INVALID_OPERATION);
        glBeginOcclusionQueryNV(q[0]);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glEndOcclusionQueryNV();
        assert_eq!(err(), GL_NO_ERROR);
        glGetIntegerv(GL_CURRENT_OCCLUSION_QUERY_ID_NV, cur.as_mut_ptr());
        assert_eq!(cur[0], 0);
        glEndOcclusionQueryNV();
        assert_eq!(err(), GL_INVALID_OPERATION);
        glDeleteOcclusionQueriesNV(-1, q.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn apple_framebuffer_multisample_on_an_es2_context() {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let attribs = ContextAttribs { profile: Profile::Es, major: 2, minor: 0, api_gles: true, ..ContextAttribs::default() };
    let h = runtime::create_context(adapter, &attribs, 0).expect("context");
    assert!(runtime::make_current(h));
    unsafe {
        let (mut fbs, mut rbs) = ([0u32; 2], [0u32; 2]);
        glGenFramebuffers(2, fbs.as_mut_ptr());
        glGenRenderbuffers(2, rbs.as_mut_ptr());
        glBindRenderbuffer(GL_RENDERBUFFER, rbs[0]);
        glRenderbufferStorageMultisampleAPPLE(GL_RENDERBUFFER, 4, GL_RGBA8, 8, 8);
        assert_eq!(err(), GL_NO_ERROR);
        let mut s = [0i32];
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES_APPLE, s.as_mut_ptr());
        assert_eq!(s[0], 4);
        glBindRenderbuffer(GL_RENDERBUFFER, rbs[1]);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 8, 8);
        glBindFramebuffer(GL_READ_FRAMEBUFFER_APPLE, fbs[0]);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER_APPLE, fbs[1]);
        assert_eq!(err(), GL_NO_ERROR);
        glFramebufferRenderbuffer(GL_READ_FRAMEBUFFER_APPLE, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbs[0]);
        glFramebufferRenderbuffer(GL_DRAW_FRAMEBUFFER_APPLE, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbs[1]);
        assert_eq!(err(), GL_NO_ERROR);
        glResolveMultisampleFramebufferAPPLE();
        assert_eq!(err(), GL_NO_ERROR);
        let mut max = [0i32];
        glGetIntegerv(GL_MAX_SAMPLES_APPLE, max.as_mut_ptr());
        assert!(max[0] >= 4);
    }
    done(h);
}
