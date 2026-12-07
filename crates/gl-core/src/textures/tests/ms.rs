//! Emulated multisample textures: storage, clears, copies.

use super::*;

const MS: GLenum = GL_TEXTURE_2D_MULTISAMPLE;
const MSA: GLenum = GL_TEXTURE_2D_MULTISAMPLE_ARRAY;

fn storage(c: &mut Context, target: GLenum, n: i32, fmt: GLenum, w: i32, h: i32, d: i32) -> GlResult<()> {
    c.tex_storage_multisample(if target == MS { 2 } else { 3 }, TexRef::Bound(target), n, fmt, w, h, d, true)
}

fn last_desc(a: &Adapter) -> gpu::TextureDesc {
    textures_of(a).last().unwrap().1.clone()
}

#[test]
fn counts_other_than_native_4x_use_one_layer_per_sample() {
    let (mut c, a) = test_context();
    let t = bound(&mut c, MS);
    storage(&mut c, MS, 8, GL_RGBA8, 8, 4, 1).unwrap();
    let d = last_desc(&a);
    assert_eq!((d.size.width, d.size.height, d.size.depth_or_array_layers, d.sample_count), (8, 4, 8, 1));
    assert!(d.usage & texture_usage::RENDER_ATTACHMENT != 0 && d.usage & texture_usage::STORAGE_BINDING != 0);
    assert_eq!(level_param(&mut c, MS, 0, GL_TEXTURE_SAMPLES), 8);
    let emu = c.share.lock().textures.get(t).unwrap().ms_emu().unwrap();
    assert_eq!((emu.samples, emu.wrap), (8, 0));
    // 1 and 2 samples round up to 2; formats WebGPU cannot multisample are emulated at 4 as well.
    let (mut c, a) = test_context();
    bound(&mut c, MS);
    storage(&mut c, MS, 1, GL_RGBA8, 4, 4, 1).unwrap();
    assert_eq!(last_desc(&a).size.depth_or_array_layers, 2);
    let (mut c, a) = test_context();
    bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_RGBA32F, 4, 4, 1).unwrap();
    let d = last_desc(&a);
    assert_eq!((d.size.depth_or_array_layers, d.sample_count), (4, 1));
    assert_eq!(level_param(&mut c, MS, 0, GL_TEXTURE_SAMPLES), 4);
    // glTexImage2DMultisample reallocates; single-sample storage replaces emulated storage.
    let (mut c, a) = test_context();
    let t = bound(&mut c, MS);
    c.tex_image_multisample(2, MS, 16, GL_RGBA8, 4, 4, 1, true).unwrap();
    assert_eq!(last_desc(&a).size.depth_or_array_layers, 16);
    c.tex_image_multisample(2, MS, 4, GL_RGBA8, 4, 4, 1, true).unwrap();
    assert_eq!((last_desc(&a).sample_count, last_desc(&a).size.depth_or_array_layers), (4, 1));
    assert!(c.share.lock().textures.get(t).unwrap().ms_emu().is_none());
}

#[test]
fn multisample_arrays_are_emulated_and_wrap_when_they_exceed_the_layer_limit() {
    let (mut c, a) = test_context();
    let t = bound(&mut c, MSA);
    storage(&mut c, MSA, 4, GL_RGBA8, 8, 8, 5).unwrap();
    let d = last_desc(&a);
    assert_eq!((d.size.width, d.size.depth_or_array_layers), (8, 20));
    assert_eq!(level_param(&mut c, MSA, 0, GL_TEXTURE_SAMPLES), 4);
    assert_eq!(level_param(&mut c, MSA, 0, GL_TEXTURE_DEPTH), 5);
    // 64 layers x 8 samples = 512 sample slots, 256 array layers: two blocks side by side.
    let (mut c, a) = test_context();
    let t2 = bound(&mut c, MSA);
    storage(&mut c, MSA, 8, GL_RGBA8, 8, 8, 64).unwrap();
    let d = last_desc(&a);
    assert_eq!((d.size.width, d.size.depth_or_array_layers), (16, 256));
    let emu = c.share.lock().textures.get(t2).unwrap().ms_emu().unwrap();
    assert_eq!(emu.wrap, 2);
    assert_eq!(emu.slot(300, 8), (44, 8));
    let _ = t;
    // Too wide for blocks side by side: out of memory.
    let (mut c, _) = test_context();
    bound(&mut c, MSA);
    assert_eq!(err_code(storage(&mut c, MSA, 8, GL_RGBA8, 5000, 1, 64)), GL_OUT_OF_MEMORY);
}

#[test]
fn clearing_a_multisample_texture_writes_every_sample_layer() {
    let (mut c, a) = test_context();
    let t = bound(&mut c, MS);
    storage(&mut c, MS, 8, GL_RGBA8, 4, 4, 1).unwrap();
    c.clear_tex_image(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, Some(&[1, 2, 3, 4])).unwrap();
    let cmds = commands(&mut c, &a);
    let ups = upload_copies(&cmds);
    assert_eq!(ups.len(), 8, "{cmds:?}");
    let layers: Vec<u32> = ups.iter().map(|m| match m {
        Command::CopyBufferToTexture { dst, .. } => dst.origin.z,
        _ => unreachable!(),
    }).collect();
    assert_eq!(layers, (0..8).collect::<Vec<_>>());
    // A region of an array: every sample of the layers in it.
    let (mut c, a) = test_context();
    let t = bound(&mut c, MSA);
    storage(&mut c, MSA, 4, GL_RGBA8, 4, 4, 3).unwrap();
    c.clear_tex_sub_image(t, 0, (1, 1, 1), (2, 2, 2), GL_RGBA, GL_UNSIGNED_BYTE, None).unwrap();
    let cmds = commands(&mut c, &a);
    assert_eq!(upload_copies(&cmds).len(), 8);
}

#[test]
fn copying_between_multisample_images_copies_every_sample() {
    // Emulated to emulated: all sample layers of the region in one copy.
    let (mut c, a) = test_context();
    let s = bound(&mut c, MS);
    storage(&mut c, MS, 8, GL_RGBA8, 8, 8, 1).unwrap();
    let d = bound(&mut c, MS);
    storage(&mut c, MS, 8, GL_RGBA8, 8, 8, 1).unwrap();
    c.copy_image_sub_data((s, MS, 0, (1, 2, 0)), (d, MS, 0, (3, 4, 0)), (4, 4, 1)).unwrap();
    let cmds = commands(&mut c, &a);
    let copies = texture_copies(&cmds);
    assert_eq!(copies.len(), 1);
    let Command::CopyTextureToTexture { src, dst, size } = &copies[0] else { unreachable!() };
    assert_eq!((src.origin.x, src.origin.y, dst.origin.x, dst.origin.y), (1, 2, 3, 4));
    assert_eq!((size.width, size.height, size.depth_or_array_layers), (4, 4, 8));
    // Native 4-sample images: whole copies stay native, partial ones convert both sides first.
    let (mut c, a) = test_context();
    let s = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_RGBA8, 8, 8, 1).unwrap();
    let d = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_RGBA8, 8, 8, 1).unwrap();
    c.copy_image_sub_data((s, MS, 0, (0, 0, 0)), (d, MS, 0, (0, 0, 0)), (8, 8, 1)).unwrap();
    assert!(c.share.lock().textures.get(s).unwrap().ms_emu().is_none());
    c.copy_image_sub_data((s, MS, 0, (0, 0, 0)), (d, MS, 0, (2, 2, 0)), (4, 4, 1)).unwrap();
    assert!(c.share.lock().textures.get(s).unwrap().ms_emu().is_some() && c.share.lock().textures.get(d).unwrap().ms_emu().is_some());
    let cmds = commands(&mut c, &a);
    assert!(texture_copies(&cmds).iter().any(|m| matches!(m, Command::CopyTextureToTexture { size, .. } if size.depth_or_array_layers == 4)));
    // Multisample arrays: layers x samples slots, the destination layer offset in sample slots.
    let (mut c, a) = test_context();
    let s = bound(&mut c, MSA);
    storage(&mut c, MSA, 2, GL_RGBA8, 4, 4, 4).unwrap();
    let d = bound(&mut c, MSA);
    storage(&mut c, MSA, 2, GL_RGBA8, 4, 4, 4).unwrap();
    c.copy_image_sub_data((s, MSA, 0, (0, 0, 1)), (d, MSA, 0, (0, 0, 2)), (4, 4, 2)).unwrap();
    let cmds = commands(&mut c, &a);
    let Command::CopyTextureToTexture { src, dst, size } = &texture_copies(&cmds)[0] else { unreachable!() };
    assert_eq!((src.origin.z, dst.origin.z, size.depth_or_array_layers), (2, 4, 4));
    // Different sample counts are an error.
    let (mut c, _) = test_context();
    let s = bound(&mut c, MS);
    storage(&mut c, MS, 8, GL_RGBA8, 4, 4, 1).unwrap();
    let d = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_RGBA8, 4, 4, 1).unwrap();
    assert_eq!(err_code(c.copy_image_sub_data((s, MS, 0, (0, 0, 0)), (d, MS, 0, (0, 0, 0)), (4, 4, 1))), GL_INVALID_OPERATION);
}
