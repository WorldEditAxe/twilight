//! `vkCmdBlitImage` with scaling or flips: a render pass per destination layer or slice that draws a full-screen
//! triangle reading the source.
//!
//! The source and destination are 1D (a 2D texture of height 1), 2D or 3D images of any color format: filterable
//! float formats are sampled (linear or nearest filter), everything else is fetched texel by texel (integer formats
//! only blit with the nearest filter). The cubic filter of 2D float images weights the 16 texels around a point by hand. A destination that keeps fewer bits per channel than its texture (the packed
//! formats are stored as RGBA8 or half floats) is quantized to them, and the channels a packed source lacks read as
//! zero (alpha one).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;

use gpu::shader_stage;
use gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingResource, BindingType,
    BufferBindingType, ColorAttachment, ColorTargetState, Command, CommandStream, FilterMode, FormatKind, LoadOp, ModuleRef,
    PipelineLayoutId, ProgrammableStage, RenderPassDesc, RenderPipelineDesc, RenderPipelineRef, SampleType, SamplerBindingType,
    SamplerDesc, SamplerId, ShaderModuleDesc, ShaderModuleId, TextureAspect, TextureFormat, TextureViewDesc, ViewDimension,
};
use vk_types::*;

use crate::device::Device;
use crate::formats::{Conv, FormatInfo, Num};
use crate::resource::Image;
use crate::util::{diag, lock};

/// What a blit pipeline depends on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    /// The source is a 3D texture (else 2D).
    src3: bool,
    kind: FormatKind,
    /// The source is sampled with a linear filter (else each texel is fetched).
    linear: bool,
    /// The source (a 2D float image) is filtered cubically, by hand.
    cubic: bool,
    dst: TextureFormat,
    /// Bits per channel the destination format keeps when fewer than the texture has (0: keep what the texture has).
    bits: [u8; 4],
    /// The destination channels are signed (quantized to `2^(bits-1) - 1` steps in [-1, 1]).
    signed: bool,
    /// Channels (bit k: R, G, B, A) the source format lacks, which read 0 (alpha 1) whatever the texture holds.
    missing: u8,
    /// The source is a signed normalized format in a float texture, which holds the minimum of its fields below -1.
    snorm_src: bool,
    /// The source's texture holds the channels in another order (`formats::texel_swizzle`): where each of its R, G, B and A is in the
    /// texture's, or zero or one.
    src_swizzle: Option<[u32; 4]>,
    /// The destination keeps alpha alone, in a red texture: it takes the alpha of the color in red.
    dst_alpha: bool,
}

struct Pipeline {
    pipeline: RenderPipelineRef,
    bgl: BindGroupLayoutRef,
}

#[derive(Default)]
pub struct BlitCache {
    modules: HashMap<Key, ModuleRef>,
    pipelines: HashMap<Key, Arc<Pipeline>>,
    samplers: [Option<SamplerId>; 2],
}

fn wgsl(k: &Key) -> String {
    let (scalar, vec4) = match k.kind {
        FormatKind::Sint => ("i32", "vec4<i32>"),
        FormatKind::Uint => ("u32", "vec4<u32>"),
        _ => ("f32", "vec4<f32>"),
    };
    // The texel a fetch reads is worked out from the pixel's place in the destination rectangle with whole numbers (`blit_texel`): the
    // interpolated coordinate of a pixel center that falls on the edge between two texels is a little off either side of it.
    let (tex, coord, size, load_coord) = if k.src3 {
        (
            "texture_3d",
            "vec3<f32>(v.uv, p.w.x)",
            "vec3<i32>(textureDimensions(src))",
            "clamp(vec3<i32>(blit_texel(v.position), i32(floor(p.w.x * f32(size.z)))), vec3<i32>(0), size - vec3<i32>(1))",
        )
    } else {
        ("texture_2d", "v.uv", "vec2<i32>(textureDimensions(src))", "clamp(blit_texel(v.position), vec2<i32>(0), size - vec2<i32>(1))")
    };
    let mut s = String::new();
    let _ = writeln!(s, "@group(0) @binding(0) var src: {tex}<{scalar}>;");
    let _ = writeln!(s, "@group(0) @binding(1) var smp: sampler;");
    let _ = writeln!(
        s,
        "struct P {{ rect: vec4<f32>, w: vec4<f32>, src: vec4<i32>, dst: vec4<i32> }}\n@group(0) @binding(2) var<uniform> p: P;"
    );
    s.push_str(
        "struct VOut { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn blit_vs(@builtin(vertex_index) i: u32) -> VOut {
    var corners = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    let c = corners[i];
    var o: VOut;
    o.position = vec4<f32>(c, 0.0, 1.0);
    o.uv = mix(p.rect.xy, p.rect.zw, vec2<f32>((c.x + 1.0) * 0.5, (1.0 - c.y) * 0.5));
    return o;
}
",
    );
    // The texel of the source (its x and y) a pixel of the destination rectangle reads with the nearest filter: the source range
    // `src` (x start and end, y start and end) at the center of the pixel in the `dst` rectangle (origin, size), rounded down.
    s.push_str(
        "fn blit_texel(position: vec4<f32>) -> vec2<i32> {
    let at = vec2<i32>(floor(position.xy)) - p.dst.xy;
    let n = p.dst.zw * 2i;
    return (p.src.xz * n + (p.src.yw - p.src.xz) * (at * 2i + vec2<i32>(1i))) / n;
}
",
    );
    if k.cubic {
        s.push_str(
            "fn rounded(x: f32) -> f32 {
    return x * p.w.y;
}
fn cubic_weights(a: f32) -> vec4<f32> {
    let a2 = rounded(a * a);
    let a3 = rounded(a2 * a);
    return vec4<f32>(
        rounded(-0.5 * a) + a2 + rounded(-0.5 * a3),
        1.0 + rounded(-2.5 * a2) + rounded(1.5 * a3),
        rounded(0.5 * a) + rounded(2.0 * a2) + rounded(-1.5 * a3),
        rounded(-0.5 * a2) + rounded(0.5 * a3));
}
",
        );
    }
    let _ = writeln!(s, "@fragment fn blit_fs(v: VOut) -> @location(0) {vec4} {{");
    if k.linear {
        let _ = writeln!(s, "    var c = textureSampleLevel(src, smp, {coord}, 0.0);");
    } else if k.cubic {
        // Catmull-Rom weights of the four texels around a point along each axis, the texels beyond the edge being the edge's. The
        // point, the weights and their sum are worked out the way the CTS reference works them out (the point from the scale of the
        // blit in single precision, each product rounded before it is added: `rounded`), as a sample on the edge between two
        // levels of a snorm channel of 2 bits is decided by the last bit of the sum.
        let _ = writeln!(
            s,
            "    let size = {size};
    var u = v.uv * vec2<f32>(size);
    let at = floor(v.position.xy) - vec2<f32>(p.dst.xy);
    u = select(u, vec2<f32>(p.src.xz) + ((at + vec2<f32>(0.5)) * p.w.zw) * p.w.y, p.w.zw > vec2<f32>(0.0));
    let i0 = vec2<i32>(floor(u - vec2<f32>(1.5)));
    let fr = u - vec2<f32>(0.5);
    let a = fr - floor(fr);
    let wx = cubic_weights(a.x);
    let wy = cubic_weights(a.y);
    var c = vec4<f32>(0.0);
    for (var j = 0i; j < 4i; j++) {{
        for (var k = 0i; k < 4i; k++) {{
            let t = textureLoad(src, clamp(i0 + vec2<i32>(k, j), vec2<i32>(0), size - vec2<i32>(1)), 0);
            c = c + (t * rounded(wx[k] * wy[j])) * p.w.y;
        }}
    }}"
        );
    } else {
        let _ = writeln!(s, "    let size = {size};\n    var c = textureLoad(src, {load_coord}, 0);");
    }
    if k.snorm_src {
        s.push_str("    c = max(c, vec4<f32>(-1.0));\n");
    }
    if let Some(from) = k.src_swizzle {
        let channel = |t: u32| ["c.x", "c.y", "c.z", "c.w", "0.0", "1.0"][t as usize];
        let _ = writeln!(s, "    c = vec4<f32>({}, {}, {}, {});", channel(from[0]), channel(from[1]), channel(from[2]), channel(from[3]));
    }
    for (i, name) in ["x", "y", "z", "w"].into_iter().enumerate().filter(|(i, _)| k.missing >> i & 1 != 0) {
        let v = if i == 3 { 1 } else { 0 };
        let _ = match k.kind {
            FormatKind::Sint => writeln!(s, "    c.{name} = {v}i;"),
            FormatKind::Uint => writeln!(s, "    c.{name} = {v}u;"),
            _ => writeln!(s, "    c.{name} = {v}.0;"),
        };
    }
    if k.kind == FormatKind::Float && k.bits.iter().any(|&b| b != 0) {
        // Signed fields have one bit less for the magnitude.
        let q: Vec<String> =
            k.bits.iter().map(|&b| if b == 0 { "0.0".to_string() } else { format!("{:.1}", (1u32 << (b - k.signed as u8)) - 1) }).collect();
        let lo = if k.signed { "-1.0" } else { "0.0" };
        let _ = writeln!(
            s,
            "    let q = vec4<f32>({});\n    c = select(c, round(clamp(c, vec4<f32>({lo}), vec4<f32>(1.0)) * q) / q, q > vec4<f32>(0.0));",
            q.join(", ")
        );
    }
    if k.kind != FormatKind::Float && k.bits.iter().any(|&b| b != 0) {
        // Integers beyond a field are clamped to it.
        let limit = |b: u8, hi: bool| match (b, k.signed, hi) {
            (0, false, true) => "4294967295u".to_string(),
            (0, false, false) => "0u".to_string(),
            (0, true, true) => "2147483647".to_string(),
            (0, true, false) => "-2147483647 - 1".to_string(),
            (b, false, true) => format!("{}u", (1u64 << b) - 1),
            (_, false, false) => "0u".to_string(),
            (b, true, true) => format!("{}", (1u64 << (b - 1)) - 1),
            (b, true, false) => format!("-{}", 1u64 << (b - 1)),
        };
        let bound = |hi: bool| k.bits.iter().map(|&b| limit(b, hi)).collect::<Vec<_>>().join(", ");
        let _ = writeln!(s, "    c = clamp(c, {vec4}({}), {vec4}({}));", bound(false), bound(true));
    }
    if k.dst_alpha {
        s.push_str("    c = vec4<f32>(c.w, 0.0, 0.0, c.w);\n");
    }
    s.push_str("    return c;\n}\n");
    s
}

fn pipeline_for(dev: &Device, k: Key) -> Arc<Pipeline> {
    let mut c = lock(&dev.blit);
    if let Some(p) = c.pipelines.get(&k) {
        return p.clone();
    }
    let module = c
        .modules
        .entry(k)
        .or_insert_with(|| dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk blit".into(), wgsl: wgsl(&k) }))
        .clone();
    let (sample_type, filtering) = match k.kind {
        FormatKind::Sint => (SampleType::Sint, false),
        FormatKind::Uint => (SampleType::Uint, false),
        _ if k.linear => (SampleType::Float, true),
        _ => (SampleType::UnfilterableFloat, false),
    };
    let dimension = if k.src3 { ViewDimension::D3 } else { ViewDimension::D2 };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                BindGroupLayoutEntry { binding: 0, visibility: shader_stage::FRAGMENT, ty: BindingType::Texture { sample_type, view_dimension: dimension, multisampled: false } },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: shader_stage::FRAGMENT,
                    ty: BindingType::Sampler(if filtering { SamplerBindingType::Filtering } else { SamplerBindingType::NonFiltering }),
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: shader_stage::VERTEX | shader_stage::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 64 },
                },
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = RenderPipelineDesc {
        label: "vk blit pipeline".into(),
        layout: PipelineLayoutId(0),
        vertex: ProgrammableStage { module: ShaderModuleId(0), entry_point: "blit_vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module: ShaderModuleId(0), entry_point: "blit_fs".into() }),
        targets: vec![Some(ColorTargetState { format: k.dst, blend: None, write_mask: 0xF })],
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
    };
    let pipeline = dev.cache.render_pipeline(&dev.adapter, &desc, &layout, &module, Some(&module));
    let p = Arc::new(Pipeline { pipeline, bgl });
    c.pipelines.insert(k, p.clone());
    p
}

fn sampler_for(dev: &Device, linear: bool) -> SamplerId {
    let mut c = lock(&dev.blit);
    let slot = &mut c.samplers[linear as usize];
    *slot.get_or_insert_with(|| {
        let f = if linear { FilterMode::Linear } else { FilterMode::Nearest };
        dev.adapter.create_sampler(&SamplerDesc { mag_filter: f, min_filter: f, ..SamplerDesc::default() })
    })
}

/// Bits per channel the destination keeps when fewer than its texture's (a packed format in RGBA8 or half floats), and
/// whether they are signed.
fn quantization(dst: &Image) -> ([u8; 4], bool) {
    match dst.info.conv {
        Conv::Packed(p) => match (p.num, dst.info.gpu) {
            (Num::Snorm, TextureFormat::Rgba16Float | TextureFormat::Rgba32Float) => (p.channels().map(|c| c.1 as u8), true),
            (Num::Unorm | Num::Srgb, _) => (p.channels().map(|c| if c.1 < 8 { c.1 as u8 } else { 0 }), false),
            // The fields narrower than the texture's channels take the values they can hold.
            (Num::Uint | Num::Sint, g) => {
                let held = match g {
                    TextureFormat::Rgba8Uint | TextureFormat::Rgba8Sint => 8,
                    TextureFormat::Rgba16Uint | TextureFormat::Rgba16Sint => 16,
                    _ => 32,
                };
                (p.channels().map(|c| if c.1 < held { c.1 as u8 } else { 0 }), p.num == Num::Sint)
            }
            _ => ([0; 4], false),
        },
        Conv::Direct => ([0; 4], false),
    }
}

/// The channels (bit k: R, G, B, A) a packed format lacks.
fn missing_channels(src: &Image) -> u8 {
    match src.info.conv {
        Conv::Packed(p) => p.channels().iter().enumerate().filter(|(_, c)| c.1 == 0).fold(0, |m, (i, _)| m | 1 << i),
        Conv::Direct => 0,
    }
}

/// The uniform block of a blit (`P` of the shader): the source rectangle in the source's own units (0 to 1), the depth of the slice
/// being drawn, a one the compiler cannot see (a product multiplied by it is rounded before it is added), the source texels per
/// destination pixel (zero when the rectangle is mirrored), the source range in texels (x start and end, y start and end), and the
/// destination rectangle's origin and size.
fn params(rect: [f32; 4], w: f32, scale: [f32; 2], src: [i32; 4], dst: [i32; 4]) -> [u8; 64] {
    let floats = [rect[0], rect[1], rect[2], rect[3], w, 1.0, scale[0], scale[1]];
    let mut bytes = [0u8; 64];
    for (i, word) in floats.iter().map(|v| v.to_le_bytes()).chain(src.iter().chain(&dst).map(|v| v.to_le_bytes())).enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&word);
    }
    bytes
}

/// Orders a destination range `d0..d1` (which may be flipped) and the source range `s0..s1` it maps onto.
fn ordered(s0: i32, s1: i32, d0: i32, d1: i32) -> (f32, f32, i32, i32) {
    if d0 > d1 {
        (s1 as f32, s0 as f32, d1, d0)
    } else {
        (s0 as f32, s1 as f32, d0, d1)
    }
}

/// The width in source texels of a pixel of the destination range `d0..d1` that the source range `s0..s1` maps onto, worked out in
/// single precision as the CTS reference does (it takes the point of a pixel as `s0 + (x + 0.5f) * scale`); zero for a mirrored range,
/// whose points the shader interpolates (an axis at a time).
fn texels_per_pixel(s0: f32, s1: f32, d0: i32, d1: i32) -> f32 {
    if s0 < s1 { (s1 - s0) / (d1 - d0) as f32 } else { 0.0 }
}

/// Whether a blit of the same size between images of these formats moves the texels of the texture as they are: the textures have
/// one format and one channel order (a blit from B8G8R8A8_SNORM to R8G8B8A8_SNORM swaps the bytes of two of the channels).
pub fn is_texture_copy(src: &FormatInfo, dst: &FormatInfo) -> bool {
    src.gpu == dst.gpu && src.conv == dst.conv && crate::formats::texel_swizzle(src.vk) == crate::formats::texel_swizzle(dst.vk)
}

/// Blits one region. `filter` is the Vulkan filter.
pub fn blit(dev: &Arc<Device>, stream: &mut CommandStream, src: &Arc<Image>, dst: &Arc<Image>, r: &VkImageBlit, filter: VkFilter) {
    if r.srcSubresource.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT {
        diag("vkCmdBlitImage supports color images only when it scales");
        return;
    }
    let (Some(_), Some(_)) = (src.tex(), dst.tex()) else { return };
    let kind = src.info.gpu.kind();
    if kind != dst.info.gpu.kind() && !(kind == FormatKind::Float && dst.info.gpu.kind() == FormatKind::Float) {
        diag("vkCmdBlitImage between numeric classes is not allowed");
        return;
    }
    let dst3 = dst.image_type == VK_IMAGE_TYPE_3D;
    let src3 = src.image_type == VK_IMAGE_TYPE_3D;
    // Integer formats are fetched; so are the float formats a sampler cannot filter, which only blit with a nearest filter.
    let linear = filter == VK_FILTER_LINEAR && kind == FormatKind::Float && !crate::formats::unfilterable_float(src.info.gpu, dev.physical.features);
    let cubic = filter == VK_FILTER_CUBIC_EXT && kind == FormatKind::Float && !src3;
    let (bits, signed) = quantization(dst);
    let snorm_src = src.info.snorm_in_float();
    let key = Key {
        src3,
        kind,
        linear,
        cubic,
        dst: dst.info.gpu,
        bits,
        signed,
        missing: missing_channels(src),
        snorm_src,
        src_swizzle: crate::formats::texel_swizzle(src.info.vk),
        dst_alpha: dst.info.is_alpha_only(),
    };
    let pipe = pipeline_for(dev, key);
    let sampler = sampler_for(dev, linear);

    let (sw, sh, sd) = src.mip_extent(r.srcSubresource.mipLevel);
    let (dw, dh, dd) = dst.mip_extent(r.dstSubresource.mipLevel);
    let (sx0, sx1, dx0, dx1) = ordered(r.srcOffsets[0].x, r.srcOffsets[1].x, r.dstOffsets[0].x, r.dstOffsets[1].x);
    let (sy0, sy1, dy0, dy1) = ordered(r.srcOffsets[0].y, r.srcOffsets[1].y, r.dstOffsets[0].y, r.dstOffsets[1].y);
    let (sz0, sz1, dz0, dz1) = ordered(r.srcOffsets[0].z, r.srcOffsets[1].z, r.dstOffsets[0].z, r.dstOffsets[1].z);
    let dst_depth_ok = !dst3 || (dz1 > dz0 && dz0 >= 0 && dz1 as u32 <= dd);
    if dx1 <= dx0 || dy1 <= dy0 || dx0 < 0 || dy0 < 0 || dx1 as u32 > dw || dy1 as u32 > dh || !dst_depth_ok {
        return;
    }
    let rect = [sx0 / sw as f32, sy0 / sh as f32, sx1 / sw as f32, sy1 / sh as f32];
    let scale = [texels_per_pixel(sx0, sx1, dx0, dx1), texels_per_pixel(sy0, sy1, dy0, dy1)];

    let src_view = |layer: u32| {
        src.gpu_view(TextureViewDesc {
            format: None,
            dimension: Some(if src3 { ViewDimension::D3 } else { ViewDimension::D2 }),
            aspect: TextureAspect::All,
            base_mip_level: r.srcSubresource.mipLevel,
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
        })
    };
    let dst_view = |layer: u32| {
        dst.gpu_view(TextureViewDesc {
            format: None,
            dimension: Some(if dst3 { ViewDimension::D3 } else { ViewDimension::D2 }),
            aspect: TextureAspect::All,
            base_mip_level: r.dstSubresource.mipLevel,
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
        })
    };

    // A 3D destination is drawn a slice at a time, each slice reading the source depth it maps to; the layers of an
    // array are drawn one by one, each from the same layer of the source. (`VK_KHR_maintenance8`: a 2D array and a 3D image
    // blit to each other, the layers of the array standing for the slices, so the array side has the layers to draw.)
    let layers_of = |s: &VkImageSubresourceLayers, image: &Image| {
        if s.layerCount == VK_REMAINING_ARRAY_LAYERS { image.array_layers - s.baseArrayLayer } else { s.layerCount }
    };
    let layers = if src3 { layers_of(&r.dstSubresource, dst) } else { layers_of(&r.srcSubresource, src) };
    let steps = if dst3 { (dz1 - dz0) as u32 } else { layers };
    let dst_z_flipped = r.dstOffsets[0].z > r.dstOffsets[1].z;
    for step in 0..steps {
        let t = (step as f32 + 0.5) / steps as f32;
        let w = (sz0 + (sz1 - sz0) * t) / sd.max(1) as f32;
        let (src_layer, dst_layer, w) = if dst3 {
            // (A 2D array source gives a layer to each slice, in the order the destination offsets say.)
            let layer = if src3 { 0 } else { r.srcSubresource.baseArrayLayer + if dst_z_flipped { steps - 1 - step } else { step } };
            (layer, 0, w)
        } else if src3 {
            (0, r.dstSubresource.baseArrayLayer + step, w)
        } else {
            (r.srcSubresource.baseArrayLayer + step, r.dstSubresource.baseArrayLayer + step, 0.0)
        };
        let (Some(sv), Some(dv)) = (src_view(src_layer), dst_view(dst_layer)) else { continue };
        let bytes = params(rect, w, scale, [sx0 as i32, sx1 as i32, sy0 as i32, sy1 as i32], [dx0, dy0, dx1 - dx0, dy1 - dy0]);
        let (ub, uo) = stream.stage(&bytes, 256);
        let group = dev.adapter.create_bind_group(&BindGroupDesc {
            layout: pipe.bgl.id(),
            entries: vec![
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(sv) },
                BindGroupEntry { binding: 1, resource: BindingResource::Sampler(sampler) },
                BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(64) } },
            ],
        });
        stream.release_after_submit(gpu::Resource::BindGroup(group));
        stream.begin_render_pass(RenderPassDesc {
            color: vec![Some(ColorAttachment {
                view: dv,
                resolve_target: None,
                depth_slice: dst3.then_some(dz0 as u32 + step),
                load: LoadOp::Load,
                store: true,
            })],
            depth_stencil: None,
            occlusion_query_set: None,
        });
        stream.pass_command(Command::SetRenderPipeline(pipe.pipeline.id()));
        stream.pass_command(Command::SetViewport {
            x: dx0 as f32,
            y: dy0 as f32,
            width: (dx1 - dx0) as f32,
            height: (dy1 - dy0) as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        });
        stream.pass_command(Command::SetScissorRect { x: dx0 as u32, y: dy0 as u32, width: (dx1 - dx0) as u32, height: (dy1 - dy0) as u32 });
        stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        stream.end_pass();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(linear: bool, src3: bool) -> Key {
        Key {
            src3,
            kind: FormatKind::Float,
            linear,
            cubic: false,
            dst: TextureFormat::Rgba8Unorm,
            bits: [0; 4],
            signed: false,
            missing: 0,
            snorm_src: false,
            src_swizzle: None,
            dst_alpha: false,
        }
    }

    #[test]
    fn the_block_holds_the_rectangle_the_depth_then_the_source_range_and_the_destination_rectangle() {
        let b = params([0.0, 0.25, 0.5, 1.0], 0.75, [0.5, 2.0], [1, 23, 3, -4], [5, 6, 45, 7]);
        let f = |i: usize| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        let n = |i: usize| i32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!([f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7)], [0.0, 0.25, 0.5, 1.0, 0.75, 1.0, 0.5, 2.0]);
        assert_eq!([n(8), n(9), n(10), n(11), n(12), n(13), n(14), n(15)], [1, 23, 3, -4, 5, 6, 45, 7]);
    }

    #[test]
    fn a_cubic_sample_is_worked_out_in_single_precision_with_each_product_rounded() {
        assert_eq!(texels_per_pixel(0.0, 64.0, 0, 45), 64.0f32 / 45.0f32);
        assert_eq!(texels_per_pixel(3.0, 19.0, 10, 18), 2.0);
        assert_eq!(texels_per_pixel(19.0, 3.0, 10, 18), 0.0);
        let w = wgsl(&Key { cubic: true, ..key(false, false) });
        assert!(w.contains("fn rounded(x: f32) -> f32 {\n    return x * p.w.y;"), "{w}");
        assert!(w.contains("rounded(-2.5 * a2)") && w.contains("c = c + (t * rounded(wx[k] * wy[j])) * p.w.y;"), "{w}");
        assert!(w.contains("u = select(u, vec2<f32>(p.src.xz) + ((at + vec2<f32>(0.5)) * p.w.zw) * p.w.y, p.w.zw > vec2<f32>(0.0));"), "{w}");
    }

    #[test]
    fn a_blit_of_one_size_is_a_texture_copy_between_one_format_and_channel_order() {
        let info = |f| crate::formats::format_info(f).unwrap();
        let (bgra, rgba, abgr) = (info(VK_FORMAT_B8G8R8A8_SNORM), info(VK_FORMAT_R8G8B8A8_SNORM), info(VK_FORMAT_A8B8G8R8_SNORM_PACK32));
        assert!(is_texture_copy(&bgra, &bgra) && is_texture_copy(&rgba, &abgr));
        // (The textures of B8G8R8A8_SNORM and R8G8B8A8_SNORM are one format; the first keeps its channels in the other order.)
        assert!(!is_texture_copy(&bgra, &rgba) && !is_texture_copy(&abgr, &bgra));
        assert!(!is_texture_copy(&info(VK_FORMAT_A8_UNORM), &info(VK_FORMAT_R8_UNORM)));
    }

    #[test]
    fn a_format_that_keeps_alpha_alone_is_read_and_written_through_its_red() {
        let plain = wgsl(&key(false, false));
        assert!(!plain.contains("c = vec4<f32>(0.0") && !plain.contains("c = vec4<f32>(c.w"), "{plain}");
        // The source's texture holds its alpha in red (or the channels of its color in another order); the destination's takes the
        // alpha of the color in red.
        let from = wgsl(&Key { src_swizzle: crate::formats::texel_swizzle(VK_FORMAT_A8_UNORM), ..key(false, false) });
        assert!(from.contains("c = vec4<f32>(0.0, 0.0, 0.0, c.x);") && !from.contains("c = vec4<f32>(c.w"), "{from}");
        let from = wgsl(&Key { src_swizzle: crate::formats::texel_swizzle(VK_FORMAT_B8G8R8A8_SNORM), ..key(false, false) });
        assert!(from.contains("c = vec4<f32>(c.z, c.y, c.x, c.w);"), "{from}");
        let to = wgsl(&Key { dst_alpha: true, ..key(false, false) });
        assert!(to.contains("c = vec4<f32>(c.w, 0.0, 0.0, c.w);\n    return c;"), "{to}");
    }

    #[test]
    fn a_fetch_reads_the_texel_its_pixel_center_falls_in_by_whole_numbers() {
        // (The pixel 22 of 45 that scales 22 texels by two has its center on the edge between texels 10 and 11, which is texel 11's.)
        for src3 in [false, true] {
            let w = wgsl(&key(false, src3));
            assert!(w.contains("blit_texel(v.position)"), "{w}");
            assert!(w.contains("(p.src.xz * n + (p.src.yw - p.src.xz) * (at * 2i + vec2<i32>(1i))) / n"), "{w}");
            assert!(!w.contains("floor(v.uv"), "{w}");
        }
        // A filtered sample is continuous across the edge: the interpolated coordinate is used.
        let w = wgsl(&key(true, false));
        assert!(w.contains("textureSampleLevel(src, smp, v.uv, 0.0)") && !w.contains("textureLoad"), "{w}");
    }
}
