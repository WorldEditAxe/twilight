use gpu::{
    Command, Extent3d, LoadOp, ReadSource, TextureAspect, TextureFormat, TextureId, TextureViewId,
};

use super::*;
use crate::context::test_context;

fn commands(c: &mut Context, a: &gpu::testing::NullAdapter) -> Vec<Command> {
    c.flush();
    a.submitted().into_iter().flat_map(|l| l.commands).collect()
}

fn draws(cmds: &[Command]) -> usize {
    cmds.iter().filter(|c| matches!(c, Command::Draw { .. })).count()
}

fn passes(cmds: &[Command]) -> usize {
    cmds.iter().filter(|c| matches!(c, Command::BeginRenderPass(_))).count()
}

fn src(kind: SampleKind) -> BlitSource {
    BlitSource::new(TextureViewId(100), kind, 8, 8)
}

fn color_dst(format: TextureFormat) -> BlitTarget {
    BlitTarget::color(TextureViewId(101), format, 16, 16)
}

const R8: [f32; 4] = [0.0, 0.0, 8.0, 8.0];
const R16: [f32; 4] = [0.0, 0.0, 16.0, 16.0];

#[test]
fn blit_records_one_pass_and_caches_pipelines() {
    let (mut c, a) = test_context();
    c.blit(&src(SampleKind::Float), &color_dst(TextureFormat::Rgba8Unorm), R8, R16, true, None);
    assert_eq!(c.passes.pipeline_count(), 1);
    // Linear or nearest of a filterable source is a sampler choice, not a pipeline.
    c.blit(&src(SampleKind::Float), &color_dst(TextureFormat::Rgba8Unorm), R8, R16, false, Some([1, 1, 4, 4]));
    assert_eq!(c.passes.pipeline_count(), 1);
    c.blit(&src(SampleKind::Float), &color_dst(TextureFormat::Bgra8Unorm), R8, R16, true, None);
    c.blit(&src(SampleKind::Uint), &color_dst(TextureFormat::Rgba8Uint), R8, R16, false, None);
    assert_eq!(c.passes.pipeline_count(), 3);
    // The by-hand filter of an unfilterable source is part of its shader.
    c.blit(&src(SampleKind::Unfilterable), &color_dst(TextureFormat::Rgba32Float), R8, R16, true, None);
    c.blit(&src(SampleKind::Unfilterable), &color_dst(TextureFormat::Rgba32Float), R8, R16, false, None);
    assert_eq!(c.passes.pipeline_count(), 5);
    let cmds = commands(&mut c, &a);
    // The passes target different views or formats, but the first two continue the same pass.
    assert!(draws(&cmds) == 6);
    assert_eq!(a.shaders().len(), 4);
}

#[test]
fn blit_commands_and_scissor() {
    let (mut c, a) = test_context();
    c.blit(&src(SampleKind::Float), &color_dst(TextureFormat::Rgba8Unorm), R8, [0.0, 0.0, 12.0, 12.0], true, Some([2, 3, 100, 4]));
    let cmds = commands(&mut c, &a);
    let Command::BeginRenderPass(desc) = &cmds[0] else { panic!("{cmds:?}") };
    let att = desc.color[0].unwrap();
    assert_eq!((att.view, att.load, att.store), (TextureViewId(101), LoadOp::Load, true));
    assert!(cmds.contains(&Command::SetViewport { x: 0.0, y: 0.0, width: 12.0, height: 12.0, min_depth: 0.0, max_depth: 1.0 }));
    assert!(cmds.contains(&Command::SetScissorRect { x: 2, y: 3, width: 10, height: 4 }));
    assert_eq!(draws(&cmds), 1);
    assert!(matches!(cmds.last(), Some(Command::EndRenderPass)));
}

#[test]
fn empty_blits_record_nothing() {
    let (mut c, a) = test_context();
    // Outside the target, empty scissor, zero size.
    c.blit(&src(SampleKind::Float), &color_dst(TextureFormat::Rgba8Unorm), R8, [16.0, 0.0, 20.0, 4.0], false, None);
    c.blit(&src(SampleKind::Float), &color_dst(TextureFormat::Rgba8Unorm), R8, R16, false, Some([0, 0, 0, 5]));
    c.blit(&src(SampleKind::Float), &color_dst(TextureFormat::Rgba8Unorm), R8, [3.0, 3.0, 3.0, 9.0], false, None);
    c.blit_stencil(&src(SampleKind::Uint), &BlitTarget::depth(TextureViewId(5), TextureFormat::Depth24PlusStencil8, 16, 16), R8, R16, Some([20, 20, 4, 4]));
    assert!(commands(&mut c, &a).is_empty());
    assert_eq!(c.passes.pipeline_count(), 0);
}

#[test]
fn depth_blit_writes_depth_and_keeps_stencil() {
    let (mut c, a) = test_context();
    let dst = BlitTarget::depth(TextureViewId(7), TextureFormat::Depth24PlusStencil8, 8, 8);
    c.blit(&src(SampleKind::Depth), &dst, R8, R8, false, None);
    let cmds = commands(&mut c, &a);
    let Command::BeginRenderPass(desc) = &cmds[0] else { panic!() };
    assert!(desc.color.is_empty());
    let ds = desc.depth_stencil.unwrap();
    assert_eq!(ds.depth, Some((LoadOp::Load, true)));
    assert_eq!(ds.stencil, Some((LoadOp::Load, true)));
    // A depth source into a color target writes the depth into red.
    let (mut c, _) = test_context();
    c.blit(&src(SampleKind::Depth), &color_dst(TextureFormat::R32Float), R8, R16, false, None);
    assert_eq!(c.passes.pipeline_count(), 1);
}

#[test]
fn stencil_blit_clears_then_copies_each_bit() {
    let (mut c, a) = test_context();
    let dst = BlitTarget::depth(TextureViewId(7), TextureFormat::Depth24PlusStencil8, 8, 8);
    c.blit_stencil(&src(SampleKind::Uint), &dst, R8, R8, None);
    c.blit_stencil(&src(SampleKind::Uint), &dst, R8, R8, None);
    // 9 pipelines (clear + 8 bits), created once.
    assert_eq!(c.passes.pipeline_count(), 9);
    let cmds = commands(&mut c, &a);
    assert_eq!(draws(&cmds), 18);
    let refs: Vec<u32> = cmds.iter().filter_map(|c| if let Command::SetStencilReference(r) = c { Some(*r) } else { None }).collect();
    assert_eq!(&refs[..9], &[0, 255, 255, 255, 255, 255, 255, 255, 255]);
}

#[test]
fn mipmaps_blit_every_level_of_every_layer() {
    let (mut c, a) = test_context();
    c.generate_mipmaps(TextureId(9), TextureFormat::Rgba8Unorm, (16, 8), 0, 5, 2, SampleKind::Float, 1);
    // 4 levels x 2 layers.
    assert_eq!(c.passes.pipeline_count(), 1);
    let cmds = commands(&mut c, &a);
    assert_eq!(draws(&cmds), 8);
    // Level 4 of a 16x8 texture is 1x1: the last viewport.
    assert!(cmds.contains(&Command::SetViewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 }));
    let (mut c, a) = test_context();
    c.generate_depth_mipmaps(TextureId(9), TextureFormat::Depth32Float, (4, 4), 0, 3, 1, 0);
    assert_eq!(draws(&commands(&mut c, &a)), 2);
}

#[test]
fn mipmaps_of_3d_textures_render_every_slice() {
    let (mut c, a) = test_context();
    c.generate_3d_mipmaps(TextureId(9), TextureFormat::Rgba8Unorm, Extent3d { width: 8, height: 8, depth_or_array_layers: 8 }, 0, 3);
    // Level 1: 4 slices, level 2: 2 slices.
    let cmds = commands(&mut c, &a);
    assert_eq!(draws(&cmds), 6);
    assert_eq!(passes(&cmds), 6);
    let slices: Vec<Option<u32>> = cmds
        .iter()
        .filter_map(|c| if let Command::BeginRenderPass(d) = c { Some(d.color[0].unwrap().depth_slice) } else { None })
        .collect();
    assert_eq!(slices, [Some(0), Some(1), Some(2), Some(3), Some(0), Some(1)]);
}

#[test]
fn rgb9e5_goes_through_a_packing_compute_pass() {
    let (mut c, a) = test_context();
    c.generate_mipmaps(TextureId(9), TextureFormat::Rgb9e5Ufloat, (4, 4), 0, 3, 1, SampleKind::Float, 0);
    let cmds = commands(&mut c, &a);
    // Per level: a blit into an RGBA16F temporary, a pack dispatch and a copy into the texture.
    assert_eq!(draws(&cmds), 2);
    assert_eq!(cmds.iter().filter(|c| matches!(c, Command::Dispatch { .. })).count(), 2);
    let copies: Vec<_> = cmds.iter().filter(|c| matches!(c, Command::CopyBufferToTexture { .. })).collect();
    assert_eq!(copies.len(), 2);
    let Command::CopyBufferToTexture { src, dst, size } = copies[0] else { unreachable!() };
    assert_eq!((src.bytes_per_row, src.rows_per_image, dst.mip_level, *size), (256, 2, 1, Extent3d::d2(2, 2)));

    let (mut c, a) = test_context();
    c.unpack_rgb9e5(TextureId(3), false, 1, 2, TextureId(4), 5, 9);
    let cmds = commands(&mut c, &a);
    assert!(cmds.contains(&Command::Dispatch { x: 1, y: 2, z: 1 }));
    c.unpack_rgb9e5(TextureId(3), true, 0, 0, TextureId(4), 5, 9);
    // 2D and 3D unpack have pipelines of their own.
    assert_eq!(c.passes.pipeline_count(), 2);
}

#[test]
fn depth_upload_stages_an_r32float_texture() {
    let (mut c, a) = test_context();
    let texels = vec![0.5f32; 3 * 2 * 2];
    c.write_depth(TextureId(9), TextureFormat::Depth24Plus, 1, 4, (1, 2), (3, 2, 2), (8, 8), &texels);
    let cmds = commands(&mut c, &a);
    let Command::CopyBufferToTexture { src, size, .. } = &cmds[0] else { panic!("{cmds:?}") };
    // Rows are padded to 256 bytes; two layers of two rows.
    assert_eq!((src.bytes_per_row, src.rows_per_image, *size), (256, 2, Extent3d { width: 3, height: 2, depth_or_array_layers: 2 }));
    assert_eq!(draws(&cmds), 2);
    assert!(cmds.contains(&Command::SetViewport { x: 1.0, y: 2.0, width: 3.0, height: 2.0, min_depth: 0.0, max_depth: 1.0 }));
    let layers: Vec<u32> = a.submitted()[0]
        .commands
        .iter()
        .filter_map(|c| if let Command::BeginRenderPass(d) = c { d.depth_stencil.map(|d| d.view.0) } else { None })
        .collect();
    assert_eq!(layers.len(), 2);
    assert_ne!(layers[0], layers[1]);
}

#[test]
fn stencil_upload_copies_whole_levels_and_blits_partial_ones() {
    let (mut c, a) = test_context();
    c.write_stencil(TextureId(9), TextureFormat::Depth24PlusStencil8, 0, 3, (0, 0), (4, 4, 1), (4, 4), &[7; 16]);
    let cmds = commands(&mut c, &a);
    assert_eq!(cmds.len(), 1);
    let Command::CopyBufferToTexture { dst, .. } = &cmds[0] else { panic!() };
    assert_eq!((dst.aspect, dst.origin.z, dst.mip_level), (TextureAspect::StencilOnly, 3, 0));

    let (mut c, a) = test_context();
    c.write_stencil(TextureId(9), TextureFormat::Depth24PlusStencil8, 0, 0, (1, 0), (2, 2, 1), (4, 4), &[7; 4]);
    let cmds = commands(&mut c, &a);
    assert!(matches!(cmds[0], Command::CopyBufferToTexture { .. }));
    assert_eq!(draws(&cmds), 9);
    assert_eq!(c.passes.pipeline_count(), 9);
}

#[test]
fn depth_reads_copy_directly_when_webgpu_allows() {
    let (mut c, _a) = test_context();
    let whole = (0, 0, 8, 8);
    let r = c.read_depth(TextureId(9), TextureFormat::Depth32Float, 2, 1, whole, (8, 8));
    assert_eq!(r.temp, None);
    assert_eq!(r.texels, StagedTexels::F32);
    let ReadSource::Texture { aspect, bytes_per_texel, origin, mip_level, .. } = r.source else { panic!() };
    assert_eq!((aspect, bytes_per_texel, origin.z, mip_level), (TextureAspect::All, 4, 1, 2));
    let r = c.read_depth(TextureId(9), TextureFormat::Depth16Unorm, 0, 0, whole, (8, 8));
    assert_eq!((r.temp, r.texels), (None, StagedTexels::U16));
    let r = c.read_depth(TextureId(9), TextureFormat::Depth32FloatStencil8, 0, 0, whole, (8, 8));
    let ReadSource::Texture { aspect, .. } = r.source else { panic!() };
    assert_eq!((r.temp, aspect), (None, TextureAspect::DepthOnly));
    assert_eq!(c.passes.pipeline_count(), 0);
}

#[test]
fn depth_reads_of_depth24_or_partial_regions_use_a_shader() {
    let (mut c, a) = test_context();
    let r = c.read_depth(TextureId(9), TextureFormat::Depth24PlusStencil8, 0, 0, (0, 0, 8, 8), (8, 8));
    let tmp = r.temp.expect("staging texture");
    let ReadSource::Texture { texture, bytes_per_texel, size, aspect, .. } = r.source else { panic!() };
    assert_eq!((texture, bytes_per_texel, size, aspect), (tmp, 4, Extent3d::d2(8, 8), TextureAspect::All));
    let r2 = c.read_depth(TextureId(9), TextureFormat::Depth32Float, 0, 0, (2, 1, 3, 3), (8, 8));
    assert!(r2.temp.is_some());
    let cmds = commands(&mut c, &a);
    assert_eq!(draws(&cmds), 2);
    c.release_staged_read(&r);
    c.release_staged_read(&r2);
    let r3 = c.read_stencil(TextureId(9), TextureFormat::Depth24PlusStencil8, 0, 0, (0, 0, 8, 8), (8, 8));
    let ReadSource::Texture { aspect, bytes_per_texel, .. } = r3.source else { panic!() };
    assert_eq!((r3.temp, aspect, bytes_per_texel, r3.texels), (None, TextureAspect::StencilOnly, 1, StagedTexels::U8));
    let r4 = c.read_stencil(TextureId(9), TextureFormat::Depth24PlusStencil8, 0, 0, (1, 1, 2, 2), (8, 8));
    assert!(r4.temp.is_some());
    let (_, data) = c.read_now(&r4.source, "test").unwrap();
    assert_eq!(data.len(), 256 * 2);
}

#[test]
fn clear_in_pass_draws_a_quad_with_the_masks_of_the_slots() {
    let (mut c, a) = test_context();
    let targets = ClearTargets {
        colors: vec![Some((TextureFormat::Rgba8Unorm, 0b0101)), None, Some((TextureFormat::Rg32Uint, 0xF))],
        depth_format: Some(TextureFormat::Depth24PlusStencil8),
        stencil_write_mask: 0x0F,
        samples: 1,
    };
    let values = ClearValues { color: [1.0, 0.0, 0.0, 1.0], icolor: [1, 2, 3, 4], depth: Some(0.5), stencil: Some(0x1FF) };
    c.stream.begin_render_pass(gpu::RenderPassDesc { color: Vec::new(), depth_stencil: None, occlusion_query_set: None });
    c.clear_in_pass(&targets, &values);
    c.clear_in_pass(&targets, &ClearValues { depth: None, ..values });
    // Different clear flags: another pipeline, same shader.
    assert_eq!(c.passes.pipeline_count(), 2);
    c.clear_in_pass(&targets, &values);
    assert_eq!(c.passes.pipeline_count(), 2);
    let cmds = commands(&mut c, &a);
    assert_eq!(draws(&cmds), 3);
    assert!(cmds.contains(&Command::SetStencilReference(0xFF)));
    assert_eq!(a.shaders().len(), 1);
    let shader = &a.shaders()[0];
    assert!(shader.contains("@location(0) c0: vec4<f32>") && shader.contains("@location(2) c2: vec4<u32>"));
}

#[test]
fn release_frees_everything_and_the_context_still_works() {
    let (mut c, a) = test_context();
    c.blit(&src(SampleKind::Float), &color_dst(TextureFormat::Rgba8Unorm), R8, R16, true, None);
    c.passes.release(a.as_ref());
    assert_eq!(c.passes.pipeline_count(), 0);
    c.blit(&src(SampleKind::Float), &color_dst(TextureFormat::Rgba8Unorm), R8, R16, true, None);
    assert_eq!(c.passes.pipeline_count(), 1);
}

#[test]
fn sample_kinds_follow_formats() {
    assert_eq!(SampleKind::of_format(TextureFormat::Rgba8Unorm), SampleKind::Float);
    assert_eq!(SampleKind::of_format(TextureFormat::Rgba32Float), SampleKind::Unfilterable);
    assert_eq!(SampleKind::of_format(TextureFormat::R16Sint), SampleKind::Sint);
    assert_eq!(SampleKind::of_format(TextureFormat::Stencil8), SampleKind::Uint);
    assert_eq!(SampleKind::of_format(TextureFormat::Depth16Unorm), SampleKind::Depth);
}

/// Writes every shader to `target/passes-wgsl/` for `tools/validate-wgsl.mjs` (run on a machine with Dawn).
#[test]
fn all_wgsl_is_written_for_validation() {
    let shaders = all_wgsl();
    assert!(shaders.len() > 100);
    let names: std::collections::HashSet<_> = shaders.iter().map(|s| s.0.clone()).collect();
    assert_eq!(names.len(), shaders.len(), "shader names are unique");
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/passes-wgsl");
    std::fs::create_dir_all(&dir).unwrap();
    for (name, code) in &shaders {
        assert!(code.contains("@vertex") || code.contains("@compute"), "{name}");
        std::fs::write(dir.join(format!("{name}.wgsl")), code).unwrap();
    }
}
