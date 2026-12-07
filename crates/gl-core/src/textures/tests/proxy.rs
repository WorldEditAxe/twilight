//! Tests: proxy textures.

use super::*;

fn proxy_param(c: &mut Context, proxy: GLenum, level: i32, pname: GLenum) -> i64 {
    level_param(c, proxy, level, pname)
}

#[test]
fn tex_image_proxies_report_the_result() {
    let (mut c, _) = test_context();
    c.tex_image(2, GL_PROXY_TEXTURE_2D, 0, GL_RGBA8, 64, 32, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_WIDTH), 64);
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT), 32);
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT), GL_RGBA8 as i64);
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_RED_SIZE), 8);
    // Too large: no error, every size reads zero.
    c.tex_image(2, GL_PROXY_TEXTURE_2D, 0, GL_RGBA8, 1 << 20, 32, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_WIDTH), 0);
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT), 0);
    // Never specified levels read zero too.
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_3D, 0, GL_TEXTURE_WIDTH), 0);
}

#[test]
fn tex_image_proxy_errors_leave_the_proxy_unchanged() {
    let (mut c, _) = test_context();
    let ok = |c: &mut Context| c.tex_image(2, GL_PROXY_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None);
    ok(&mut c).unwrap();
    // The 2D command takes 2D proxies only; a bad level, border, format / type and depth mismatch are errors.
    assert_eq!(err_code(c.tex_image(2, GL_PROXY_TEXTURE_3D, 0, GL_RGBA8, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.tex_image(2, GL_PROXY_TEXTURE_2D, 5555, GL_RGBA8, 8, 8, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.tex_image(2, GL_PROXY_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 1, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.tex_image(2, GL_PROXY_TEXTURE_2D, 0, GL_RGBA8, -1, 8, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None)), GL_INVALID_VALUE);
    assert_eq!(err_code(c.tex_image(2, GL_PROXY_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 1, 0, 0x1234, GL_UNSIGNED_BYTE, PixelSrc::None)), GL_INVALID_ENUM);
    assert_eq!(
        err_code(c.tex_image(2, GL_PROXY_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 1, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, PixelSrc::None)),
        GL_INVALID_OPERATION
    );
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D, 0, GL_TEXTURE_WIDTH), 8);
}

#[test]
fn proxy_limits_per_target() {
    let (mut c, _) = test_context();
    let size = |c: &mut Context, proxy, w, h, d| {
        c.tex_image(3, proxy, 0, GL_RGBA8, w, h, d, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
        proxy_param(c, proxy, 0, GL_TEXTURE_WIDTH)
    };
    assert_eq!(size(&mut c, GL_PROXY_TEXTURE_3D, 64, 32, 16), 64);
    assert_eq!(size(&mut c, GL_PROXY_TEXTURE_3D, 4096, 4, 4), 0);
    assert_eq!(size(&mut c, GL_PROXY_TEXTURE_2D_ARRAY, 4, 4, 100_000), 0);
    assert_eq!(size(&mut c, GL_PROXY_TEXTURE_CUBE_MAP_ARRAY, 4, 4, 5), 0);
    assert_eq!(size(&mut c, GL_PROXY_TEXTURE_CUBE_MAP_ARRAY, 4, 4, 6), 4);
    // Rectangle textures have no levels past 0.
    c.tex_image(2, GL_PROXY_TEXTURE_RECTANGLE, 1, GL_RGBA8, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_RECTANGLE, 1, GL_TEXTURE_WIDTH), 0);
}

#[test]
fn tex_storage_proxies() {
    let (mut c, _) = test_context();
    c.tex_storage(2, TexRef::Bound(GL_PROXY_TEXTURE_2D), 3, GL_RGBA8, 16, 16, 1).unwrap();
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D, 2, GL_TEXTURE_WIDTH), 4);
    // A level count the size cannot have, an unsized format, a wrong target.
    assert_eq!(err_code(c.tex_storage(2, TexRef::Bound(GL_PROXY_TEXTURE_2D), 6, GL_RGBA8, 16, 16, 1)), GL_INVALID_OPERATION);
    assert_eq!(err_code(c.tex_storage(2, TexRef::Bound(GL_PROXY_TEXTURE_2D), 1, GL_RGBA, 16, 16, 1)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.tex_storage(2, TexRef::Bound(GL_PROXY_TEXTURE_3D), 1, GL_RGBA8, 16, 16, 1)), GL_INVALID_ENUM);
    // Too large: every level of the proxy reads zero.
    c.tex_storage(3, TexRef::Bound(GL_PROXY_TEXTURE_3D), 1, GL_RGBA8, 1 << 20, 4, 4).unwrap();
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_3D, 0, GL_TEXTURE_WIDTH), 0);
}

#[test]
fn multisample_proxies_and_es() {
    let (mut c, _) = test_context();
    c.tex_image_multisample(2, GL_PROXY_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 8, 8, 1, true).unwrap();
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_SAMPLES), 4);
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_FIXED_SAMPLE_LOCATIONS), 1);
    c.tex_image_multisample(2, GL_PROXY_TEXTURE_2D_MULTISAMPLE, 64, GL_RGBA8, 8, 8, 1, true).unwrap();
    assert_eq!(proxy_param(&mut c, GL_PROXY_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_WIDTH), 0);
    // OpenGL ES has no proxy targets.
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    assert_eq!(err_code(es.tex_image(2, GL_PROXY_TEXTURE_2D, 0, GL_RGBA, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None)), GL_INVALID_ENUM);
}
