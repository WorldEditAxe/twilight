//! Tests: depth / stencil transfers, mipmaps, image copies, internal format queries, GPU-side unpacking.

use super::*;

fn render_passes(cmds: &[Command]) -> usize {
    cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count()
}

#[test]
fn depth_stencil_uploads_and_reads_use_the_passes() {
    let (mut c, spy) = spy_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_DEPTH24_STENCIL8, 2, 2, 1).unwrap();
    // GL_DEPTH_STENCIL / UNSIGNED_INT_24_8: depth is blitted from an r32float staging texture, stencil copied.
    let data: Vec<u8> = [0xFFFF_FF00u32, 0x8000_0001, 0, 0x0000_00FF].iter().flat_map(|v| v.to_le_bytes()).collect();
    c.tex_sub_image(2, TexRef::Named(t), 0, (0, 0, 0), (2, 2, 1), GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, PixelSrc::Client(&data)).unwrap();
    c.submit();
    let cmds: Vec<Command> = spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert!(render_passes(&cmds) >= 1);
    assert!(cmds.iter().any(|c| matches!(c, Command::CopyBufferToTexture { dst, .. } if dst.aspect == gpu::TextureAspect::StencilOnly)));
    // A readback of depth + stencil stages both aspects.
    c.get_texture_image(t, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, PixelDst::Client(&mut [0u8; 16])).unwrap();
    let rbs = spy.readbacks.lock().unwrap().clone();
    assert_eq!(rbs.len(), 2);
    // GL_DEPTH_COMPONENT of a depth32f-stencil8 texture works too.
    let t2 = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t2), 1, GL_DEPTH32F_STENCIL8, 2, 2, 1).unwrap();
    let mut out = [0u8; 16];
    c.get_texture_image(t2, 0, GL_DEPTH_COMPONENT, GL_FLOAT, PixelDst::Client(&mut out)).unwrap();
    c.get_texture_image(t2, 0, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, PixelDst::Client(&mut [0u8; 8])).unwrap();
}

#[test]
fn partial_depth_reads_are_staged_through_a_shader() {
    let (mut c, spy) = spy_context();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_DEPTH_COMPONENT16, 4, 4, 1).unwrap();
    // The staged region is rendered as float depth and converted back to 16-bit values.
    let mut gpu_rows = vec![0u8; 256 * 2];
    gpu_rows[..4].copy_from_slice(&1.0f32.to_le_bytes());
    *spy.readback_bytes.lock().unwrap() = Some(gpu_rows);
    let mut out = [0u8; 4];
    c.get_texture_sub_image(t, 0, (1, 1, 0), (1, 1, 1), GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, PixelDst::Client(&mut out)).unwrap();
    assert_eq!(u16::from_le_bytes([out[0], out[1]]), 65535);
}

#[test]
fn generate_mipmap_renders_levels_and_defines_them() {
    let (mut c, a) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    rgba_image(&mut c, 8, 4, 0, 7).unwrap();
    c.generate_mipmap(TexRef::Bound(GL_TEXTURE_2D)).unwrap();
    let cmds = commands(&mut c, &a);
    // Levels 1..3 of an 8x4 base.
    assert_eq!(render_passes(&cmds), 3);
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 3, GL_TEXTURE_WIDTH), 1);
    assert_eq!(level_param(&mut c, GL_TEXTURE_2D, 2, GL_TEXTURE_HEIGHT), 1);
    // An undefined base level leaves the levels as they are, without an error (GL 4.6 section 8.14.4).
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_2D);
    assert!(c.generate_mipmap(TexRef::Bound(GL_TEXTURE_2D)).is_ok());
    // Errors.
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 3, GL_RGBA8UI, 4, 4, 1).unwrap();
    assert_eq!(err_code(c.generate_mipmap(TexRef::Named(t))), GL_INVALID_OPERATION);
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 3, GL_DEPTH24_STENCIL8, 4, 4, 1).unwrap();
    assert_eq!(err_code(c.generate_mipmap(TexRef::Named(t))), GL_INVALID_OPERATION);
    let t = c.create_textures(GL_TEXTURE_RECTANGLE, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 4, 4, 1).unwrap();
    assert_eq!(err_code(c.generate_mipmap(TexRef::Named(t))), GL_INVALID_OPERATION);
}

#[test]
fn generate_mipmap_of_cube_maps_3d_and_depth() {
    let (mut c, a) = test_context();
    let t = c.create_textures(GL_TEXTURE_CUBE_MAP, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 3, GL_RGBA8, 4, 4, 1).unwrap();
    c.generate_mipmap(TexRef::Named(t)).unwrap();
    // 2 levels x 6 faces.
    assert_eq!(render_passes(&commands(&mut c, &a)), 12);
    let t = c.create_textures(GL_TEXTURE_3D, 1).unwrap()[0];
    c.tex_storage(3, TexRef::Named(t), 2, GL_RGBA8, 4, 4, 4).unwrap();
    c.generate_mipmap(TexRef::Named(t)).unwrap();
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 2, GL_DEPTH_COMPONENT24, 4, 4, 1).unwrap();
    c.generate_mipmap(TexRef::Named(t)).unwrap();
    // A mutable cube map must be cube complete.
    let (mut c, _) = test_context();
    bound(&mut c, GL_TEXTURE_CUBE_MAP);
    let face = vec![0u8; 16];
    c.tex_image(2, GL_TEXTURE_CUBE_MAP_POSITIVE_X, 0, GL_RGBA8, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Client(&face)).unwrap();
    assert_eq!(err_code(c.generate_mipmap(TexRef::Bound(GL_TEXTURE_CUBE_MAP))), GL_INVALID_OPERATION);
}

fn storage_2d(c: &mut Context, fmt: GLenum, w: i32, h: i32, levels: i32) -> u32 {
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), levels, fmt, w, h, 1).unwrap();
    t
}

#[test]
fn copy_image_sub_data_between_textures() {
    let (mut c, a) = test_context();
    let (s, t) = (storage_2d(&mut c, GL_RGBA8, 8, 8, 2), storage_2d(&mut c, GL_RGBA8, 8, 8, 2));
    c.copy_image_sub_data((s, GL_TEXTURE_2D, 1, (1, 2, 0)), (t, GL_TEXTURE_2D, 0, (3, 4, 0)), (2, 2, 1)).unwrap();
    let cmds = commands(&mut c, &a);
    let Some(Command::CopyTextureToTexture { src, dst, size }) = texture_copies(&cmds).last().cloned() else { panic!("no copy") };
    assert_eq!((src.mip_level, src.origin.x, src.origin.y, dst.mip_level, dst.origin.x, dst.origin.y), (1, 1, 2, 0, 3, 4));
    assert_eq!((size.width, size.height), (2, 2));
    // Inside one image the copy goes through a temporary.
    let before = texture_copies(&commands(&mut c, &a)).len();
    c.copy_image_sub_data((s, GL_TEXTURE_2D, 0, (0, 0, 0)), (s, GL_TEXTURE_2D, 0, (2, 0, 0)), (4, 4, 1)).unwrap();
    assert_eq!(texture_copies(&commands(&mut c, &a)).len(), before + 2);
    // Zero sized copies validate and do nothing.
    c.copy_image_sub_data((s, GL_TEXTURE_2D, 0, (0, 0, 0)), (t, GL_TEXTURE_2D, 0, (0, 0, 0)), (0, 4, 1)).unwrap();
}

#[test]
fn copy_image_sub_data_reinterprets_formats_of_a_view_class() {
    let (mut c, a) = test_context();
    let (s, t) = (storage_2d(&mut c, GL_RGBA8, 4, 4, 1), storage_2d(&mut c, GL_R32UI, 4, 4, 1));
    c.copy_image_sub_data((s, GL_TEXTURE_2D, 0, (0, 0, 0)), (t, GL_TEXTURE_2D, 0, (0, 0, 0)), (4, 4, 1)).unwrap();
    let cmds = commands(&mut c, &a);
    assert!(cmds.iter().any(|c| matches!(c, Command::CopyTextureToBuffer { .. })));
    assert!(cmds.iter().any(|c| matches!(c, Command::CopyBufferToTexture { .. })));
    // Another view class.
    let u = storage_2d(&mut c, GL_RGBA32F, 4, 4, 1);
    assert_eq!(err_code(c.copy_image_sub_data((s, GL_TEXTURE_2D, 0, (0, 0, 0)), (u, GL_TEXTURE_2D, 0, (0, 0, 0)), (4, 4, 1))), GL_INVALID_OPERATION);
}

#[test]
fn copy_image_sub_data_depth_regions_are_drawn() {
    let (mut c, a) = test_context();
    let (s, t) = (storage_2d(&mut c, GL_DEPTH24_STENCIL8, 8, 8, 1), storage_2d(&mut c, GL_DEPTH24_STENCIL8, 8, 8, 1));
    c.copy_image_sub_data((s, GL_TEXTURE_2D, 0, (0, 0, 0)), (t, GL_TEXTURE_2D, 0, (2, 2, 0)), (4, 4, 1)).unwrap();
    let cmds = commands(&mut c, &a);
    assert!(render_passes(&cmds) >= 1);
    assert!(texture_copies(&cmds).is_empty());
}

#[test]
fn copy_image_sub_data_with_renderbuffers() {
    let (mut c, a) = test_context();
    let t = storage_2d(&mut c, GL_RGBA8, 8, 8, 1);
    let rb = c.gen_renderbuffers(1).unwrap()[0];
    c.bind_renderbuffer(GL_RENDERBUFFER, rb).unwrap();
    c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_RGBA8, 8, 8, "glRenderbufferStorage").unwrap();
    // Renderbuffer -> texture and texture -> renderbuffer are plain texel copies.
    c.copy_image_sub_data((rb, GL_RENDERBUFFER, 0, (0, 0, 0)), (t, GL_TEXTURE_2D, 0, (1, 1, 0)), (4, 4, 1)).unwrap();
    c.copy_image_sub_data((t, GL_TEXTURE_2D, 0, (0, 0, 0)), (rb, GL_RENDERBUFFER, 0, (2, 2, 0)), (4, 4, 1)).unwrap();
    let cmds = commands(&mut c, &a);
    assert_eq!(texture_copies(&cmds).len(), 2);
    // Another view class.
    let rb2 = c.gen_renderbuffers(1).unwrap()[0];
    c.bind_renderbuffer(GL_RENDERBUFFER, rb2).unwrap();
    c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_RGBA32F, 8, 8, "glRenderbufferStorage").unwrap();
    assert_eq!(err_code(c.copy_image_sub_data((rb2, GL_RENDERBUFFER, 0, (0, 0, 0)), (t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_OPERATION);
}

#[test]
fn copy_image_sub_data_errors() {
    let (mut c, _) = test_context();
    let (s, t) = (storage_2d(&mut c, GL_RGBA8, 8, 8, 1), storage_2d(&mut c, GL_RGBA8, 8, 8, 1));
    let side = |n, t, l, o| (n, t, l, o);
    let copy = |c: &mut Context, a, b, size| c.copy_image_sub_data(a, b, size);
    assert_eq!(err_code(copy(&mut c, side(s, 0x1234, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_ENUM);
    assert_eq!(err_code(copy(&mut c, side(s, GL_TEXTURE_3D, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_ENUM);
    assert_eq!(err_code(copy(&mut c, side(99, GL_TEXTURE_2D, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_VALUE);
    assert_eq!(err_code(copy(&mut c, side(s, GL_TEXTURE_2D, 3, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_VALUE);
    assert_eq!(err_code(copy(&mut c, side(s, GL_TEXTURE_2D, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (-1, 1, 1))), GL_INVALID_VALUE);
    assert_eq!(err_code(copy(&mut c, side(s, GL_TEXTURE_2D, 0, (4, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (5, 1, 1))), GL_INVALID_VALUE);
    assert_eq!(err_code(copy(&mut c, side(s, GL_TEXTURE_2D, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 4, 0)), (1, 5, 1))), GL_INVALID_VALUE);
    let fresh = c.gen_textures(1).unwrap()[0];
    assert_eq!(err_code(copy(&mut c, side(fresh, GL_TEXTURE_2D, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_OPERATION);
    // Renderbuffers: not an object, no storage, level other than 0.
    assert_eq!(err_code(copy(&mut c, side(99, GL_RENDERBUFFER, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_VALUE);
    let rb = c.gen_renderbuffers(1).unwrap()[0];
    assert_eq!(err_code(copy(&mut c, side(rb, GL_RENDERBUFFER, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_OPERATION);
    c.bind_renderbuffer(GL_RENDERBUFFER, rb).unwrap();
    assert_eq!(err_code(copy(&mut c, side(rb, GL_RENDERBUFFER, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_OPERATION);
    c.renderbuffer_storage(GL_RENDERBUFFER, 0, GL_RGBA8, 4, 4, "glRenderbufferStorage").unwrap();
    assert_eq!(err_code(copy(&mut c, side(rb, GL_RENDERBUFFER, 1, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_VALUE);
    assert_eq!(err_code(copy(&mut c, side(rb, GL_RENDERBUFFER, 0, (2, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (4, 1, 1))), GL_INVALID_VALUE);
    assert_eq!(err_code(copy(&mut c, side(rb, GL_RENDERBUFFER, 0, (0, 0, 1)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (1, 1, 1))), GL_INVALID_VALUE);
    // Multisample against single sample.
    let ms = c.create_textures(GL_TEXTURE_2D_MULTISAMPLE, 1).unwrap()[0];
    c.tex_storage_multisample(2, TexRef::Named(ms), 4, GL_RGBA8, 8, 8, 1, true).unwrap();
    assert_eq!(err_code(copy(&mut c, side(ms, GL_TEXTURE_2D_MULTISAMPLE, 0, (0, 0, 0)), side(t, GL_TEXTURE_2D, 0, (0, 0, 0)), (8, 8, 1))), GL_INVALID_OPERATION);
}

#[test]
fn internalformat_queries() {
    let (mut c, _) = test_context();
    let q = |c: &mut Context, target, fmt, p| ints(&c.get_internalformat(target, fmt, p).unwrap());
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_INTERNALFORMAT_SUPPORTED), vec![1]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, 0x1234, GL_INTERNALFORMAT_SUPPORTED), vec![0]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_INTERNALFORMAT_RED_SIZE), vec![8]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_COLOR_RENDERABLE), vec![1]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_DEPTH24_STENCIL8, GL_DEPTH_RENDERABLE), vec![1]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_MAX_WIDTH), vec![8192]);
    assert_eq!(q(&mut c, GL_TEXTURE_3D, GL_RGBA8, GL_MAX_DEPTH), vec![2048]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_TEXTURE_IMAGE_FORMAT), vec![GL_RGBA as i64]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_TEXTURE_IMAGE_TYPE), vec![GL_UNSIGNED_BYTE as i64]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_SHADER_IMAGE_LOAD), vec![GL_FULL_SUPPORT as i64]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_R32UI, GL_SHADER_IMAGE_ATOMIC), vec![GL_FULL_SUPPORT as i64]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_VIEW_COMPATIBILITY_CLASS), vec![GL_VIEW_CLASS_32_BITS as i64]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_SRGB8_ALPHA8, GL_COLOR_ENCODING), vec![GL_SRGB as i64]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_CLEAR_TEXTURE), vec![GL_FULL_SUPPORT as i64]);
    // Sample counts of renderable formats, descending.
    assert_eq!(q(&mut c, GL_RENDERBUFFER, GL_RGBA8, GL_NUM_SAMPLE_COUNTS), vec![5]);
    assert_eq!(q(&mut c, GL_RENDERBUFFER, GL_RGBA8, GL_SAMPLES), vec![32, 16, 8, 4, 2]);
    assert_eq!(q(&mut c, GL_TEXTURE_2D, GL_RGBA8, GL_NUM_SAMPLE_COUNTS), vec![0]);
    assert_eq!(err_code(c.get_internalformat(GL_ARRAY_BUFFER, GL_RGBA8, GL_SAMPLES)), GL_INVALID_ENUM);
    assert_eq!(err_code(c.get_internalformat(GL_TEXTURE_2D, GL_RGBA8, 0x1234)), GL_INVALID_ENUM);
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    assert_eq!(err_code(es.get_internalformat(GL_TEXTURE_2D, GL_RGBA8, GL_SAMPLES)), GL_INVALID_ENUM);
    assert!(es.get_internalformat(GL_RENDERBUFFER, GL_RGBA8, GL_SAMPLES).is_ok());
}

#[test]
fn gpu_written_unpack_buffer_quantizes_rgb5_a1_alpha() {
    let (mut c, spy) = spy_context();
    c.attribs.profile = Profile::Es;
    c.attribs.api_gles = true;
    bound(&mut c, GL_TEXTURE_2D);
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGB5_A1, 2, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_UNPACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_UNPACK_BUFFER), 8, None, GL_STATIC_DRAW).unwrap();
    c.buffer_written_by_gpu(b);
    *spy.readback_bytes.lock().unwrap() = Some(vec![12, 34, 56, 127, 78, 90, 123, 128]);
    c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (2, 1, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Offset(0)).unwrap();
    c.submit();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
    assert!(spy.inner.submitted().iter().flat_map(|l| &l.writes).any(|w| w.data.windows(8).any(|x| x == [12, 34, 56, 0, 78, 90, 123, 255])));
}

#[test]
fn gpu_written_unpack_buffers_upload_without_waiting() {
    let (mut c, spy) = spy_context();
    bound(&mut c, GL_TEXTURE_2D);
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_UNPACK_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_UNPACK_BUFFER), 64, None, GL_STATIC_DRAW).unwrap();
    c.buffer_written_by_gpu(b);
    assert!(c.unpack_gpu_only().is_some());
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (2, 2, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Offset(16)).unwrap();
    c.submit();
    assert!(spy.readbacks.lock().unwrap().is_empty(), "no readback of the unpack buffer");
    let cmds: Vec<Command> = spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect();
    assert_eq!(cmds.iter().filter(|c| matches!(c, Command::CopyBufferToBuffer { size: 8, src_offset: 16 | 24, .. })).count(), 2);
    // A layout that needs conversion still reads the buffer (blocking).
    c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (2, 2, 1), GL_RED, GL_UNSIGNED_BYTE, PixelSrc::Offset(0)).unwrap();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
    // Range errors are still reported.
    assert_eq!(err_code(c.tex_sub_image(2, TexRef::Bound(GL_TEXTURE_2D), 0, (0, 0, 0), (2, 2, 1), GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::Offset(60))), GL_INVALID_OPERATION);
}
