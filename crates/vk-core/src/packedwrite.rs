//! Buffer to packed-format image transfers.
//!
//! The packed color formats (`R5G6B5`, `R4G4B4A4`, `A1R5G5B5`, `R4G4`, the 3-component formats ...) are stored as
//! RGBA8 (or RG8, RGBA16, RGBA32 ...) textures, which no WebGPU copy fills from the Vulkan byte layout. A draw can: a
//! triangle over the target, scissored to the region, whose fragment color is the texel read from the source buffer (a
//! storage buffer read at any byte address, so any offset and pitch works), one pass per layer or slice. The color has
//! the numeric class of the texture (floats, signed or unsigned integers). The reverse direction is
//! [`crate::transfer`].

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;

use gpu::shader_stage;
use gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingResource, BindingType,
    BufferBindingType, BufferId, ColorAttachment, ColorTargetState, Command, CommandStream, LoadOp, PipelineLayoutId, ProgrammableStage,
    RenderPassDesc, RenderPipelineDesc, RenderPipelineRef, Resource, ShaderModuleDesc, ShaderModuleId, TextureAspect, TextureFormat,
    TextureViewDesc, ViewDimension,
};
use vk_types::*;

use crate::device::Device;
use crate::formats::{Conv, Num, PackedLayout};
use crate::resource::Image;
use crate::util::lock;

#[derive(Default)]
pub struct PackedWriteCache {
    bgl: Option<BindGroupLayoutRef>,
    pipelines: HashMap<(TextureFormat, PackedLayout), RenderPipelineRef>,
}

/// The layout of `img` when it is a packed color format and `aspect` its color.
pub fn layout_of(img: &Image, aspect: VkImageAspectFlags) -> Option<PackedLayout> {
    match img.info.conv {
        Conv::Packed(p) if aspect == VK_IMAGE_ASPECT_COLOR_BIT => Some(p),
        _ => None,
    }
}

/// The format of the views a packed format's bytes are moved through: the linear sibling of an sRGB texture (the
/// texels hold the raw bytes, which the sRGB texture would decode or encode), else the texture's own.
pub fn raw_view_format(img: &Image) -> Option<TextureFormat> {
    match img.info.conv {
        Conv::Packed(p) if p.num == Num::Srgb => crate::resource::srgb_sibling(img.info.gpu),
        _ => None,
    }
}

/// WGSL type of the colors of a numeric class, and of one channel.
pub fn class_types(num: Num) -> (&'static str, &'static str) {
    match num {
        Num::Uint => ("vec4<u32>", "u32"),
        Num::Sint => ("vec4<i32>", "i32"),
        _ => ("vec4<f32>", "f32"),
    }
}

/// WGSL for the raw bits of one channel, read from the words `w0`, `w1`.. of the texel.
fn raw((shift, bits): (u32, u32)) -> String {
    let mask = if bits >= 32 { "0xFFFFFFFFu".to_string() } else { format!("{}u", (1u32 << bits) - 1) };
    format!("((w{} >> {}u) & {mask})", shift / 32, shift % 32)
}

/// WGSL for one channel of the texel: the field as the value the texture holds, and the constant of a channel the
/// format lacks (0, and 1 for alpha).
fn channel(num: Num, (shift, bits): (u32, u32), alpha: bool) -> String {
    let (_, scalar) = class_types(num);
    if bits == 0 {
        return match (scalar, alpha) {
            ("f32", false) => "0.0".into(),
            ("f32", true) => "1.0".into(),
            (t, false) => format!("{t}(0)"),
            (t, true) => format!("{t}(1)"),
        };
    }
    let field = raw((shift, bits));
    let sext = format!("(bitcast<i32>({field} << {}u) >> {}u)", 32 - bits, 32 - bits);
    match num {
        Num::Unorm | Num::Srgb => format!("f32({field}) / {}.0", (1u64 << bits) - 1),
        // (The minimum of the field, which converts to -1 as the code above it does, is kept a step below it: the texture holds
        // it so that a copy brings the bits back as they were. A sampler clamps it; see `sampler_state::CLAMP_SNORM`.)
        Num::Snorm => format!("f32({sext}) / {}.0", (1u64 << (bits - 1)) - 1),
        Num::Uint => field,
        Num::Sint => sext,
        Num::Uscaled => format!("f32({field})"),
        Num::Sscaled => format!("f32({sext})"),
        Num::Float if bits == 16 => format!("unpack2x16float({field}).x"),
        // (The exponent is a half float's, the mantissa its high bits: the field shifted up is the half float.)
        Num::Ufloat => format!("unpack2x16float({field} << {}u).x", 15 - bits),
        Num::Float => format!("bitcast<f32>({field})"),
    }
}

fn wgsl(p: PackedLayout) -> String {
    let (vec4, _) = class_types(p.num);
    let mut s = String::from(
        "@group(0) @binding(0) var<storage, read> src: array<u32>;
// a: origin x, y, row pitch in bytes   b: byte offset of the layer or slice
struct P { a: vec4<u32>, b: vec4<u32> }
@group(0) @binding(1) var<uniform> p: P;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var v = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(v[i], 0.0, 1.0);
}
fn byte(at: u32) -> u32 { return (src[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu; }
",
    );
    let _ = writeln!(s, "@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) {vec4} {{");
    s.push_str("    let x = u32(pos.x) - p.a.x;\n    let y = u32(pos.y) - p.a.y;\n");
    let _ = writeln!(s, "    let at = p.b.x + y * p.a.z + x * {}u;", p.bytes);
    // The texel as little-endian 32-bit words.
    for w in 0..p.bytes.div_ceil(32 / 8) {
        let n = (p.bytes - w * 4).min(4);
        let bytes: Vec<String> = (0..n)
            .map(|k| {
                let at = if w * 4 + k == 0 { "at".to_string() } else { format!("at + {}u", w * 4 + k) };
                if k == 0 { format!("byte({at})") } else { format!("(byte({at}) << {}u)", k * 8) }
            })
            .collect();
        let _ = writeln!(s, "    let w{w} = {};", bytes.join(" | "));
    }
    let ch: Vec<String> = p.channels().into_iter().enumerate().map(|(k, c)| channel(p.num, c, k == 3)).collect();
    let _ = writeln!(s, "    return {vec4}({});\n}}", ch.join(", "));
    s
}

fn pipeline_for(dev: &Device, format: TextureFormat, p: PackedLayout) -> (RenderPipelineRef, BindGroupLayoutRef) {
    let mut c = lock(&dev.packed_write);
    let bgl = c
        .bgl
        .get_or_insert_with(|| {
            let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::FRAGMENT, ty };
            let desc = BindGroupLayoutDesc {
                entries: vec![
                    entry(0, BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 4 }),
                    entry(1, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 32 }),
                ],
            };
            dev.cache.bind_group_layout(&dev.adapter, &desc)
        })
        .clone();
    if let Some(pipe) = c.pipelines.get(&(format, p)) {
        return (pipe.clone(), bgl);
    }
    let module = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk packed write".into(), wgsl: wgsl(p) });
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = RenderPipelineDesc {
        label: "vk packed write pipeline".into(),
        layout: PipelineLayoutId(0),
        vertex: ProgrammableStage { module: ShaderModuleId(0), entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module: ShaderModuleId(0), entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState { format, blend: None, write_mask: 0xF })],
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
    };
    let pipe = dev.cache.render_pipeline(&dev.adapter, &desc, &layout, &module, Some(&module));
    c.pipelines.insert((format, p), pipe.clone());
    (pipe, bgl)
}

/// Writes the region `r` of `img` (a packed color format) from `src` (a buffer with storage usage) laid out as `r`
/// says. Outside a pass; leaves none open.
pub fn write_packed(dev: &Arc<Device>, stream: &mut CommandStream, img: &Arc<Image>, p: PackedLayout, r: &VkBufferImageCopy, src: BufferId) {
    if crate::transfer::moves_halves(p) {
        return crate::transfer::move_half3(dev, stream, img, p, r, src, true);
    }
    let sub = r.imageSubresource;
    let d3 = img.image_type == VK_IMAGE_TYPE_3D;
    let slices = if d3 {
        r.imageExtent.depth
    } else if sub.layerCount == VK_REMAINING_ARRAY_LAYERS {
        img.array_layers - sub.baseArrayLayer
    } else {
        sub.layerCount
    };
    // The bytes of an sRGB texture go in through a view of the linear sibling.
    let raw = raw_view_format(img);
    let format = raw.unwrap_or(img.info.gpu);
    let (pipe, bgl) = pipeline_for(dev, format, p);
    let (w, h) = (r.imageExtent.width, r.imageExtent.height);
    let row_len = if r.bufferRowLength == 0 { w } else { r.bufferRowLength };
    let img_h = if r.bufferImageHeight == 0 { h } else { r.bufferImageHeight };
    let row_pitch = row_len as u64 * p.bytes as u64;
    let slice_pitch = row_pitch * img_h as u64;
    let (mw, mh, _) = img.mip_extent(sub.mipLevel);
    let (ox, oy) = (r.imageOffset.x.max(0) as u32, r.imageOffset.y.max(0) as u32);
    if ox >= mw || oy >= mh || w == 0 || h == 0 {
        return;
    }
    stream.end_pass();
    for slice in 0..slices {
        let Some(view) = img.gpu_view(TextureViewDesc {
            format: raw,
            dimension: Some(if d3 { ViewDimension::D3 } else { ViewDimension::D2 }),
            aspect: TextureAspect::All,
            base_mip_level: sub.mipLevel,
            mip_level_count: Some(1),
            base_array_layer: if d3 { 0 } else { sub.baseArrayLayer + slice },
            array_layer_count: Some(1),
        }) else {
            return;
        };
        let words: [u32; 8] = [ox, oy, row_pitch as u32, 0, (r.bufferOffset + slice as u64 * slice_pitch) as u32, 0, 0, 0];
        let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (ub, uo) = stream.stage(&bytes, 256);
        let group = dev.adapter.create_bind_group(&BindGroupDesc {
            layout: bgl.id(),
            entries: vec![
                BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: src, offset: 0, size: None } },
                BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(32) } },
            ],
        });
        stream.release_after_submit(Resource::BindGroup(group));
        stream.begin_render_pass(RenderPassDesc {
            color: vec![Some(ColorAttachment {
                view,
                resolve_target: None,
                depth_slice: d3.then_some(r.imageOffset.z.max(0) as u32 + slice),
                load: LoadOp::Load,
                store: true,
            })],
            depth_stencil: None,
            occlusion_query_set: None,
        });
        stream.pass_command(Command::SetRenderPipeline(pipe.id()));
        stream.pass_command(Command::SetViewport { x: 0.0, y: 0.0, width: mw as f32, height: mh as f32, min_depth: 0.0, max_depth: 1.0 });
        stream.pass_command(Command::SetScissorRect { x: ox, y: oy, width: w.min(mw - ox), height: h.min(mh - oy) });
        stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        stream.end_pass();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RGB565: PackedLayout = PackedLayout { bytes: 2, r: (11, 5), g: (5, 6), b: (0, 5), a: (0, 0), num: Num::Unorm };
    const R4G4: PackedLayout = PackedLayout { bytes: 1, r: (4, 4), g: (0, 4), b: (0, 0), a: (0, 0), num: Num::Unorm };
    const RGB16_SINT: PackedLayout = PackedLayout { bytes: 6, r: (0, 16), g: (16, 16), b: (32, 16), a: (0, 0), num: Num::Sint };
    const RGB32_FLOAT: PackedLayout = PackedLayout { bytes: 12, r: (0, 32), g: (32, 32), b: (64, 32), a: (0, 0), num: Num::Float };
    const A2B10_SNORM: PackedLayout = PackedLayout { bytes: 4, r: (0, 10), g: (10, 10), b: (20, 10), a: (30, 2), num: Num::Snorm };

    #[test]
    fn the_shader_normalizes_each_field() {
        let s = wgsl(RGB565);
        assert!(s.contains("f32(((w0 >> 11u) & 31u)) / 31.0"), "{s}");
        assert!(s.contains("f32(((w0 >> 5u) & 63u)) / 63.0"), "{s}");
        assert!(s.contains("let w0 = byte(at) | (byte(at + 1u) << 8u);"), "{s}");
        assert!(s.ends_with("1.0);\n}\n"), "a format without alpha reads one: {s}");
    }

    #[test]
    fn one_byte_formats_read_one_byte() {
        let s = wgsl(R4G4);
        assert!(s.contains("let w0 = byte(at);"));
        assert!(s.contains("x * 1u"));
    }

    #[test]
    fn wide_texels_read_several_words_of_the_class_of_the_texture() {
        let s = wgsl(RGB16_SINT);
        assert!(s.contains("-> @location(0) vec4<i32>"), "{s}");
        assert!(s.contains("let w1 = byte(at + 4u) | (byte(at + 5u) << 8u);"), "{s}");
        assert!(s.contains("(bitcast<i32>(((w1 >> 0u) & 65535u) << 16u) >> 16u)"), "{s}");
        assert!(s.ends_with("i32(1));\n}\n"), "{s}");
        let f = wgsl(RGB32_FLOAT);
        assert!(f.contains("bitcast<f32>(((w2 >> 0u) & 0xFFFFFFFFu))"), "{f}");
        assert!(f.contains("let w2 = byte(at + 8u) | (byte(at + 9u) << 8u) | (byte(at + 10u) << 16u) | (byte(at + 11u) << 24u);"), "{f}");
    }

    #[test]
    fn signed_fields_extend_their_sign() {
        let s = wgsl(A2B10_SNORM);
        assert!(s.contains("f32((bitcast<i32>(((w0 >> 20u) & 1023u) << 22u) >> 22u)) / 511.0"), "{s}");
        assert!(s.contains("f32((bitcast<i32>(((w0 >> 30u) & 3u) << 30u) >> 30u)) / 1.0"), "{s}");
        assert!(!s.contains("max(f32("), "{s}");
    }
}
