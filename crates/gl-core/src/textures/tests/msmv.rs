//! Multisample depth / stencil clears, views of multisample textures, wrapped storage clears.

use super::*;

const MS: GLenum = GL_TEXTURE_2D_MULTISAMPLE;
const MSA: GLenum = GL_TEXTURE_2D_MULTISAMPLE_ARRAY;

fn storage(c: &mut Context, target: GLenum, n: i32, fmt: GLenum, w: i32, h: i32, d: i32) -> GlResult<()> {
    c.tex_storage_multisample(if target == MS { 2 } else { 3 }, TexRef::Bound(target), n, fmt, w, h, d, true)
}

fn passes(cmds: &[Command]) -> usize {
    cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count()
}

#[test]
fn clearing_multisample_depth_writes_every_sample_slot() {
    // The depth upload pass runs once per sample layer of the converted texture (after the four conversion passes).
    let (mut c, a) = test_context();
    let t = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_DEPTH_COMPONENT32F, 4, 4, 1).unwrap();
    commands(&mut c, &a);
    c.clear_tex_image(t, 0, GL_DEPTH_COMPONENT, GL_FLOAT, Some(&0.25f32.to_le_bytes())).unwrap();
    assert!(c.share.lock().textures.get(t).unwrap().ms_emu().is_some());
    let cmds = commands(&mut c, &a);
    let views = a.created_views();
    let layers: Vec<u32> = cmds
        .iter()
        .filter_map(|m| match m {
            Command::BeginRenderPass(p) => p.depth_stencil.and_then(|d| views.iter().find(|v| v.0 == d.view)).map(|v| v.2.base_array_layer),
            _ => None,
        })
        .collect();
    assert_eq!(layers.len(), 8, "{cmds:?}");
    assert_eq!(layers[4..], [0, 1, 2, 3]);
    // Depth24Plus-Stencil8 cannot be copied into: the depth and stencil upload passes run once per sample slot.
    let (mut c, a) = test_context();
    let t = bound(&mut c, MS);
    storage(&mut c, MS, 8, GL_DEPTH24_STENCIL8, 4, 4, 1).unwrap();
    commands(&mut c, &a);
    c.clear_tex_image(t, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, Some(&0x8000_0001u32.to_le_bytes())).unwrap();
    let cmds = commands(&mut c, &a);
    assert!(passes(&cmds) >= 16, "8 samples x depth and stencil: {}", passes(&cmds));
    // A stencil-only region of one layer of an array.
    let (mut c, a) = test_context();
    let t = bound(&mut c, MSA);
    storage(&mut c, MSA, 4, GL_STENCIL_INDEX8, 4, 4, 3).unwrap();
    commands(&mut c, &a);
    c.clear_tex_sub_image(t, 0, (1, 1, 2), (2, 2, 1), GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, Some(&[7])).unwrap();
    let cmds = commands(&mut c, &a);
    assert!(passes(&cmds) >= 4, "{}", passes(&cmds));
    // Errors keep their codes: the format must match the texture.
    assert_eq!(err_code(c.clear_tex_image(t, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)), GL_INVALID_OPERATION);
}

#[test]
fn clearing_wrapped_storage_addresses_the_slots_of_the_second_block() {
    // 64 layers x 8 samples = 512 slots in blocks of 256 layers: GL layer 40, sample s is slot 320 + s, array layer
    // 64 + s of the second block (x offset 8).
    let (mut c, a) = test_context();
    let t = bound(&mut c, MSA);
    storage(&mut c, MSA, 8, GL_RGBA8, 8, 8, 64).unwrap();
    commands(&mut c, &a);
    c.clear_tex_sub_image(t, 0, (0, 0, 40), (8, 8, 1), GL_RGBA, GL_UNSIGNED_BYTE, Some(&[9, 9, 9, 9])).unwrap();
    let cmds = commands(&mut c, &a);
    let ups: Vec<(u32, u32)> = upload_copies(&cmds).iter().map(|m| if let Command::CopyBufferToTexture { dst, .. } = m { (dst.origin.x, dst.origin.z) } else { unreachable!() }).collect();
    assert_eq!(ups, (0..8).map(|s| (8, 64 + s)).collect::<Vec<_>>());
    // A wrapped array is no attachment (GL_FRAMEBUFFER_UNSUPPORTED), so no blit or read source (as the TS engine).
    let f = c.gen_framebuffers(1).unwrap()[0];
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    c.framebuffer_texture_target(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, t, 0, Some(40), crate::framebuffers::TexAttach::Layer, "t").unwrap();
    assert_eq!(c.check_framebuffer_status(GL_FRAMEBUFFER).unwrap(), GL_FRAMEBUFFER_UNSUPPORTED);
}

fn view_of(c: &mut Context, target: GLenum, orig: u32, fmt: GLenum, layers: (u32, u32)) -> u32 {
    let v = c.gen_textures(1).unwrap()[0];
    c.texture_view(v, target, orig, fmt, 0, 1, layers.0, layers.1).unwrap();
    v
}

#[test]
fn views_of_multisample_textures() {
    // Same format of a native 4-sample texture: shares the native storage.
    let (mut c, _) = test_context();
    let t = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_RGBA8, 4, 4, 1).unwrap();
    let v = view_of(&mut c, MS, t, GL_RGBA8, (0, 1));
    assert!(c.share.lock().textures.get(v).unwrap().ms_emu().is_none());
    let (vg, tg0) = {
        let s = c.share.lock();
        (s.textures.get(v).unwrap().gpu(), s.textures.get(t).unwrap().gpu())
    };
    assert_eq!(vg, tg0);
    // As a multisample array it needs the emulated layers: the root converts, the views follow it.
    let a2 = view_of(&mut c, MSA, t, GL_RGBA8, (0, 1));
    let (tg, emu) = {
        let s = c.share.lock();
        let r = s.textures.get(t).unwrap();
        (r.gpu(), r.ms_emu())
    };
    assert_eq!(emu.map(|e| e.samples), Some(4));
    for n in [v, a2] {
        let s = c.share.lock();
        let x = s.textures.get(n).unwrap();
        assert_eq!((x.gpu(), x.ms_emu()), (tg, emu));
    }
    // The shared GPU texture lives until the last user is deleted.
    let id = tg.unwrap();
    assert_eq!(c.share.lock().texture_refs.users(id), 3);
    c.delete_textures(&[t, v]);
    assert_eq!(c.share.lock().texture_refs.users(id), 1);
    c.delete_textures(&[a2]);
}

#[test]
fn format_reinterpreting_views_of_multisample_storage_use_alias_copies_of_the_emulated_layout() {
    // Native 4-sample RGBA8: converted, then an RGBA8UI alias copy with the same array layout.
    let (mut c, a) = test_context();
    let t = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_RGBA8, 4, 4, 1).unwrap();
    let v = view_of(&mut c, MS, t, GL_RGBA8UI, (0, 1));
    let (root, view) = {
        let s = c.share.lock();
        (s.textures.get(t).unwrap().gpu().unwrap(), s.textures.get(v).unwrap().gpu().unwrap())
    };
    assert_ne!(root, view);
    let d = a.created_textures().into_iter().find(|x| x.0 == view).unwrap().1;
    assert_eq!((d.size.width, d.size.height, d.size.depth_or_array_layers, d.sample_count), (4, 4, 4, 1));
    assert_eq!(d.format, TextureFormat::Rgba8Uint);
    assert!(c.share.lock().textures.get(v).unwrap().ms_emu().is_some());
    // An array of 8 samples x 3 layers: a view of layers 1..3 as another format keeps the sample slots.
    let (mut c, a) = test_context();
    let t = bound(&mut c, MSA);
    storage(&mut c, MSA, 8, GL_RGBA8, 4, 4, 3).unwrap();
    let v = view_of(&mut c, MSA, t, GL_R32UI, (1, 2));
    let view = c.share.lock().textures.get(v).unwrap().gpu().unwrap();
    let d = a.created_textures().into_iter().find(|x| x.0 == view).unwrap().1;
    assert_eq!((d.size.depth_or_array_layers, d.format), (24, TextureFormat::R32Uint));
    // The view's GL layers are sample slots of the shared layout.
    {
        let s = c.share.lock();
        let x = s.textures.get(v).unwrap();
        assert_eq!((x.gpu_layer(0) * 8, x.gpu_layer(1) * 8), (8, 16));
    }
    // Depth / stencil formats and other texel sizes stay refused.
    let (mut c, _) = test_context();
    let t = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_RGBA8, 4, 4, 1).unwrap();
    let v = c.gen_textures(1).unwrap()[0];
    assert_eq!(err_code(c.texture_view(v, MS, t, GL_RGBA16UI, 0, 1, 0, 1)), GL_INVALID_OPERATION);
}

#[test]
fn clearing_a_view_of_native_multisample_storage_clears_the_converted_root() {
    let (mut c, a) = test_context();
    let t = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_RGBA8, 4, 4, 1).unwrap();
    let v = view_of(&mut c, MS, t, GL_RGBA8, (0, 1));
    commands(&mut c, &a);
    c.clear_tex_image(v, 0, GL_RGBA, GL_UNSIGNED_BYTE, Some(&[1, 2, 3, 4])).unwrap();
    assert!(c.share.lock().textures.get(t).unwrap().ms_emu().is_some());
    let cmds = commands(&mut c, &a);
    assert_eq!(upload_copies(&cmds).len(), 4, "{cmds:?}");
}

#[test]
fn multisample_depth_region_copies_draw_per_sample_instead_of_copying_whole() {
    for (n, fmt) in [(4, GL_DEPTH_COMPONENT32F), (8, GL_DEPTH24_STENCIL8)] {
        let (mut c, a) = test_context();
        let s = bound(&mut c, MS);
        storage(&mut c, MS, n, fmt, 8, 8, 1).unwrap();
        let d = bound(&mut c, MS);
        storage(&mut c, MS, n, fmt, 8, 8, 1).unwrap();
        commands(&mut c, &a);
        c.copy_image_sub_data((s, MS, 0, (1, 2, 0)), (d, MS, 0, (3, 4, 0)), (4, 4, 1)).unwrap();
        let cmds = commands(&mut c, &a);
        // No whole-subresource copy of depth: only draws, at least one pass per sample.
        assert!(texture_copies(&cmds).is_empty(), "{cmds:?}");
        assert!(passes(&cmds) >= n as usize, "{n}: {}", passes(&cmds));
        assert!(c.share.lock().textures.get(d).unwrap().ms_emu().is_some());
    }
    // Whole-image copies of native depth stay native.
    let (mut c, a) = test_context();
    let s = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_DEPTH_COMPONENT32F, 8, 8, 1).unwrap();
    let d = bound(&mut c, MS);
    storage(&mut c, MS, 4, GL_DEPTH_COMPONENT32F, 8, 8, 1).unwrap();
    commands(&mut c, &a);
    c.copy_image_sub_data((s, MS, 0, (0, 0, 0)), (d, MS, 0, (0, 0, 0)), (8, 8, 1)).unwrap();
    let cmds = commands(&mut c, &a);
    assert_eq!(texture_copies(&cmds).len(), 1);
    assert!(c.share.lock().textures.get(s).unwrap().ms_emu().is_none());
}
