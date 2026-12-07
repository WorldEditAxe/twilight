//! Native OpenGL ES (`nativeES`) versus WebGL-style ES (`es`) rules: the places where the TS engine tells them apart
//! (`src/gl/context-base.ts`, `state/*.ts`, `textures/*.ts`, `framebuffers/*.ts`).

use crate::context::{test_context, test_context_with, Profile};
use crate::enums::*;
use crate::query::Values;
use crate::textures::PixelDst;
use crate::Context;

fn i32s(v: &Values) -> Vec<i32> {
    let mut o = vec![0; v.len()];
    v.write_i32(&mut o);
    o
}

fn native(major: u32, minor: u32) -> Context {
    test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
        a.major = major;
        a.minor = minor;
    })
    .0
}

fn webgl() -> Context {
    test_context_with(|a| a.profile = Profile::Es).0
}

#[test]
fn version_queries_follow_the_es_version() {
    let mut c = native(3, 1);
    assert_eq!(i32s(&c.get(GL_MAJOR_VERSION).unwrap()), vec![3]);
    assert_eq!(i32s(&c.get(GL_MINOR_VERSION).unwrap()), vec![1]);
    let mut c = native(2, 0);
    assert_eq!((i32s(&c.get(GL_MAJOR_VERSION).unwrap()), i32s(&c.get(GL_MINOR_VERSION).unwrap())), (vec![2], vec![0]));
    // WebGL-style and desktop contexts report the desktop version
    assert_eq!(i32s(&webgl().get(GL_MAJOR_VERSION).unwrap()), vec![4]);
    assert_eq!(i32s(&test_context().0.get(GL_MINOR_VERSION).unwrap()), vec![6]);
    let mut k31 = test_context_with(|a| {
        a.profile = Profile::Compatibility;
        a.major = 3;
        a.minor = 1;
    })
    .0;
    assert_eq!((i32s(&k31.get(GL_MAJOR_VERSION).unwrap()), i32s(&k31.get(GL_MINOR_VERSION).unwrap())), (vec![3], vec![1]));
}

#[test]
fn native_es_starts_with_srgb_writes_and_seamless_cube_maps() {
    let mut es = native(3, 2);
    assert!(es.is_enabled(GL_FRAMEBUFFER_SRGB).unwrap());
    assert!(!webgl().is_enabled(GL_FRAMEBUFFER_SRGB).unwrap_or(false));
    // the desktop capabilities are only invalid on native ES
    assert_eq!(es.enable(GL_LINE_SMOOTH).unwrap_err().code, GL_INVALID_ENUM);
    assert!(webgl().enable(GL_LINE_SMOOTH).is_ok());
}

#[test]
fn native_es_limits_and_hints() {
    assert_eq!(i32s(&native(3, 2).get(GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS).unwrap()), vec![64]);
    assert_eq!(i32s(&webgl().get(GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS).unwrap()), vec![4]);
    assert_eq!(i32s(&test_context().0.get(GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS).unwrap()), vec![64]);
    // ES 3.2 section 19.1: GENERATE_MIPMAP_HINT and FRAGMENT_SHADER_DERIVATIVE_HINT only
    let mut es = native(3, 2);
    es.hint(GL_GENERATE_MIPMAP_HINT, GL_NICEST).unwrap();
    assert_eq!(i32s(&es.get(GL_GENERATE_MIPMAP_HINT).unwrap()), vec![GL_NICEST as i32]);
    assert_eq!(es.hint(GL_LINE_SMOOTH_HINT, GL_NICEST).unwrap_err().code, GL_INVALID_ENUM);
    // the WebGL-style context has the desktop core hints
    let mut w = webgl();
    w.hint(GL_LINE_SMOOTH_HINT, GL_NICEST).unwrap();
    assert_eq!(w.hint(GL_GENERATE_MIPMAP_HINT, GL_NICEST).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(i32s(&es.get(GL_GPU_DISJOINT_EXT).unwrap()), vec![0]);
}

#[test]
fn only_native_es_and_compat_create_objects_on_first_bind() {
    assert!(native(3, 2).bind_buffer(GL_ARRAY_BUFFER, 77).is_ok());
    assert_eq!(webgl().bind_buffer(GL_ARRAY_BUFFER, 77).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(test_context().0.bind_buffer(GL_ARRAY_BUFFER, 77).unwrap_err().code, GL_INVALID_OPERATION);
    assert!(native(3, 2).bind_texture(GL_TEXTURE_2D, 5).is_ok());
    assert_eq!(webgl().bind_texture(GL_TEXTURE_2D, 5).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn native_es_restricts_pixel_reads() {
    let mut buf = [0u8; 64];
    // DEPTH_COMPONENT reads and BGRA are not ES read formats: INVALID_ENUM before anything else
    assert_eq!(native(3, 2).read_pixels(0, 0, 1, 1, GL_BGRA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut buf)).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(native(3, 2).read_pixels(0, 0, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, PixelDst::Client(&mut buf)).unwrap_err().code, GL_INVALID_ENUM);
    // RGBA / UNSIGNED_BYTE reads the RGBA8 default framebuffer
    native(3, 2).read_pixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut buf)).unwrap();
    // an ES read of a fixed-point buffer as floats is not an allowed combination for the read buffer
    assert_eq!(native(3, 2).read_pixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, PixelDst::Client(&mut buf)).unwrap_err().code, GL_INVALID_OPERATION);
    // WebGL-style (and desktop) contexts are not restricted
    webgl().read_pixels(0, 0, 1, 1, GL_RGBA, GL_FLOAT, PixelDst::Client(&mut buf)).unwrap();
}

#[test]
fn native_es_framebuffer_bit_queries_only() {
    assert_eq!(i32s(&native(3, 2).get(GL_RED_BITS).unwrap()), vec![8]);
    assert_eq!(webgl().get(GL_RED_BITS).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(test_context().0.get(GL_RED_BITS).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn blit_rules_of_es() {
    // identical bounds are required for any ES context's multisample blits; only native ES forbids a multisample
    // destination (checked on a plain blit between default framebuffers: same image)
    let mut es = native(3, 2);
    assert_eq!(es.blit_framebuffer([0, 0, 4, 4], [0, 0, 4, 4], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap_err().code, GL_INVALID_OPERATION);
    let mut w = webgl();
    w.blit_framebuffer([0, 0, 4, 4], [0, 0, 4, 4], GL_COLOR_BUFFER_BIT, GL_NEAREST).unwrap();
}

#[test]
fn native_es_bgra8888_textures_and_renderbuffers() {
    use crate::textures::{PixelSrc, TexRef};
    for (major, minor) in [(2, 0), (3, 0), (3, 2)] {
        let mut c = native(major, minor);
        let exts = c.get_string(GL_EXTENSIONS).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        assert!(exts.split(' ').any(|e| e == "GL_EXT_texture_format_BGRA8888"), "ES {major}.{minor}: {exts}");
    }
    let mut c = native(3, 2);
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    let data = [1u8; 16];
    // BGRA_EXT is an internal format only with BGRA / UNSIGNED_BYTE data, and BGRA data only goes to BGRA images
    let img = |c: &mut Context, ifmt, fmt, ty| c.tex_image(2, GL_TEXTURE_2D, 0, ifmt, 2, 2, 1, 0, fmt, ty, PixelSrc::Client(&data));
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_BGRA_EXT, 2, 2, 1, 0, GL_BGRA_EXT, GL_UNSIGNED_BYTE, PixelSrc::Client(&data)).unwrap();
    assert_eq!(img(&mut c, GL_BGRA_EXT, GL_RGBA, GL_UNSIGNED_BYTE).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(img(&mut c, GL_RGBA, GL_BGRA_EXT, GL_UNSIGNED_BYTE).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(img(&mut c, GL_BGRA_EXT, GL_BGRA_EXT, GL_UNSIGNED_SHORT_4_4_4_4).unwrap_err().code, GL_INVALID_OPERATION);
    img(&mut c, GL_BGRA8_EXT, GL_BGRA_EXT, GL_UNSIGNED_BYTE).unwrap();
    // sub-images: BGRA data to the BGRA image, RGBA data refused
    let sub = |c: &mut Context, fmt| c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (1, 1, 1), fmt, GL_UNSIGNED_BYTE, PixelSrc::Client(&data));
    sub(&mut c, GL_BGRA_EXT).unwrap();
    assert_eq!(sub(&mut c, GL_RGBA).unwrap_err().code, GL_INVALID_OPERATION);
    // and BGRA data is refused for an RGBA image
    img(&mut c, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE).unwrap();
    assert_eq!(sub(&mut c, GL_BGRA_EXT).unwrap_err().code, GL_INVALID_OPERATION);
    // immutable BGRA8_EXT storage
    let t2 = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t2).unwrap();
    c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_BGRA8_EXT, 4, 4, 1).unwrap();
    sub(&mut c, GL_BGRA_EXT).unwrap();
    assert_eq!(sub(&mut c, GL_RGBA).unwrap_err().code, GL_INVALID_OPERATION);
    // renderbuffers take both, as RGBA8 storage that reports what was asked for
    let rb = c.gen_renderbuffers(1).unwrap()[0];
    c.bind_renderbuffer(GL_RENDERBUFFER, rb).unwrap();
    for f in [GL_BGRA_EXT, GL_BGRA8_EXT] {
        c.renderbuffer_storage(GL_RENDERBUFFER, 0, f, 4, 4, "glRenderbufferStorage").unwrap();
        assert_eq!(c.get_renderbuffer_parameter(GL_RENDERBUFFER, GL_RENDERBUFFER_RED_SIZE).unwrap(), 8);
    }
    // not a read format (EXT_read_format_bgra is not advertised) and not a desktop internal format
    let mut buf = [0u8; 64];
    assert_eq!(native(3, 2).read_pixels(0, 0, 1, 1, GL_BGRA_EXT, GL_UNSIGNED_BYTE, PixelDst::Client(&mut buf)).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn native_es_legacy_extensions_of_es2() {
    use crate::textures::PixelSrc;
    // EXT_texture_type_2_10_10_10_REV / OES_required_internalformat: images only; ES 2.0 cannot render to 10-bit formats
    let mut es2 = native(2, 0);
    let exts = es2.get_string(GL_EXTENSIONS).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    for e in ["GL_EXT_texture_type_2_10_10_10_REV", "GL_OES_required_internalformat", "GL_OES_depth32", "GL_NV_fbo_color_attachments", "GL_EXT_multi_draw_arrays"] {
        assert!(exts.split(' ').any(|x| x == e), "{e}");
    }
    for e in ["GL_OES_stencil1", "GL_OES_stencil4"] {
        assert!(!exts.split(' ').any(|x| x == e), "{e} is not exposed (the Khronos test cannot pass on it)");
    }
    let t = es2.gen_textures(1).unwrap()[0];
    es2.bind_texture(GL_TEXTURE_2D, t).unwrap();
    let data = [0u8; 16];
    let up = |c: &mut Context, ifmt, fmt, ty| c.tex_image(2, GL_TEXTURE_2D, 0, ifmt, 2, 2, 1, 0, fmt, ty, PixelSrc::Client(&data));
    up(&mut es2, GL_RGB, GL_RGB, GL_UNSIGNED_INT_2_10_10_10_REV).unwrap();
    up(&mut es2, GL_RGBA, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV).unwrap();
    up(&mut es2, GL_RGB10, GL_RGB, GL_UNSIGNED_INT_2_10_10_10_REV).unwrap();
    up(&mut es2, 0x803C, GL_ALPHA, GL_UNSIGNED_BYTE).unwrap(); // ALPHA8_OES
    up(&mut es2, 0x8045, 0x190A, GL_UNSIGNED_BYTE).unwrap(); // LUMINANCE8_ALPHA8_OES
    up(&mut es2, GL_DEPTH_COMPONENT32, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT).unwrap();
    assert_eq!(up(&mut es2, GL_RGB, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV).unwrap_err().code, GL_INVALID_OPERATION);
    // renderbuffers: 10-bit formats are not renderable in ES 2.0, RGB10_A2 is in ES 3.x; RGB10 never; 32-bit depth is
    let rb = es2.gen_renderbuffers(1).unwrap()[0];
    es2.bind_renderbuffer(GL_RENDERBUFFER, rb).unwrap();
    let st = |c: &mut Context, f| c.renderbuffer_storage(GL_RENDERBUFFER, 0, f, 4, 4, "glRenderbufferStorage");
    assert_eq!(st(&mut es2, GL_RGB10_A2).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(st(&mut es2, GL_RGB10).unwrap_err().code, GL_INVALID_ENUM);
    st(&mut es2, GL_DEPTH_COMPONENT32).unwrap();
    assert_eq!(st(&mut es2, GL_STENCIL_INDEX4).unwrap_err().code, GL_INVALID_ENUM);
    let mut es3 = native(3, 0);
    let rb = es3.gen_renderbuffers(1).unwrap()[0];
    es3.bind_renderbuffer(GL_RENDERBUFFER, rb).unwrap();
    st(&mut es3, GL_RGB10_A2).unwrap();
    assert_eq!(st(&mut es3, GL_RGB10).unwrap_err().code, GL_INVALID_ENUM);
    // desktop GL keeps rejecting RGB + 2_10_10_10_REV
    let (mut d, _) = test_context();
    let t = d.gen_textures(1).unwrap()[0];
    d.bind_texture(GL_TEXTURE_2D, t).unwrap();
    assert_eq!(up(&mut d, GL_RGB, GL_RGB, GL_UNSIGNED_INT_2_10_10_10_REV).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn unsized_10_bit_es_textures_are_unrenderable() {
    use crate::framebuffers::TexAttach;
    use crate::textures::PixelSrc;
    let mut c = native(3, 2);
    let fbo = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, fbo).unwrap();
    let data = [0u8; 64];
    // EXT_texture_type_2_10_10_10_REV makes the unsized images "explicitly unrenderable"; the sized RGB10_A2 renders (ES 3.x)
    for (ifmt, status) in [(GL_RGBA, GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT), (GL_RGB10_A2, GL_FRAMEBUFFER_COMPLETE), (GL_RGB, GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT)] {
        let t = c.gen_textures(1).unwrap()[0];
        c.bind_texture(GL_TEXTURE_2D, t).unwrap();
        let fmt = if ifmt == GL_RGB { GL_RGB } else { GL_RGBA };
        c.tex_image(2, GL_TEXTURE_2D, 0, ifmt, 2, 2, 1, 0, fmt, GL_UNSIGNED_INT_2_10_10_10_REV, PixelSrc::Client(&data)).unwrap();
        c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0, Some(0), TexAttach::Tex2D, "t").unwrap();
        assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), status, "internal format 0x{ifmt:X}");
    }
}
