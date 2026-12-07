//! Buffer to depth image transfers that WebGPU's copies cannot express.
//!
//! WebGPU copies into the depth aspect of a texture only for `depth16unorm`: `depth24plus`, `depth32float` and the
//! depth aspects of the combined formats are not copy destinations. A draw can write them: a triangle over the
//! target, scissored to the region, whose fragment depth is the texel read from the source buffer (a storage buffer
//! read at any byte address, so any offset and pitch of the Vulkan layout works), one pass per layer.

use std::collections::HashMap;
use std::sync::Arc;

use gpu::shader_stage;
use gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingResource, BindingType,
    BufferBindingType, BufferId, Command, CommandStream, CompareFunction, DepthStencilAttachment, DepthStencilState, MultisampleState,
    PipelineLayoutId, ProgrammableStage, RenderPassDesc, RenderPipelineDesc, RenderPipelineRef, Resource, ShaderModuleDesc,
    ShaderModuleId, StencilFaceState, StencilOperation, TextureAspect, TextureFormat, TextureViewDesc, ViewDimension,
};
use vk_types::*;

use crate::device::Device;
use crate::resource::Image;
use crate::transfer::Plane;
use crate::util::lock;

struct Pipeline {
    pipeline: RenderPipelineRef,
}

#[derive(Default)]
pub struct DepthWriteCache {
    bgl: Option<BindGroupLayoutRef>,
    pipelines: HashMap<(TextureFormat, Plane), Arc<Pipeline>>,
}

/// The plane of `aspect` of `img` when only a draw can write it.
pub fn plane_of(img: &Image, aspect: VkImageAspectFlags) -> Option<Plane> {
    if aspect != VK_IMAGE_ASPECT_DEPTH_BIT {
        return None;
    }
    match img.info.gpu {
        TextureFormat::Depth24PlusStencil8 if img.info.vk == VK_FORMAT_D16_UNORM_S8_UINT => Some(Plane::Depth16),
        TextureFormat::Depth24Plus | TextureFormat::Depth24PlusStencil8 => Some(Plane::Depth24),
        TextureFormat::Depth32Float | TextureFormat::Depth32FloatStencil8 => Some(img.range().map_or(Plane::Depth32, Plane::Depth32Ranged)),
        _ => None,
    }
}

fn wgsl(plane: Plane) -> String {
    let texel = plane.bytes();
    let depth = match plane {
        Plane::Depth24 => format!("unorm_depth(w & 0xFFFFFFu, 16777215.0, {})", crate::formats::unorm_step_wgsl(16777215.0)),
        Plane::Depth16 => format!("unorm_depth(w & 0xFFFFu, 65535.0, {})", crate::formats::unorm_step_wgsl(65535.0)),
        Plane::Depth32Ranged(r) => r.store_wgsl("bitcast<f32>(w)"),
        _ => "bitcast<f32>(w)".to_string(),
    };
    format!(
        "@group(0) @binding(0) var<storage, read> src: array<u32>;
// a: origin x, y, row pitch in bytes   b: byte offset of the layer
struct P {{ a: vec4<u32>, b: vec4<u32> }}
@group(0) @binding(1) var<uniform> p: P;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    var v = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(v[i], 0.0, 1.0);
}}
fn byte(at: u32) -> u32 {{ return (src[at >> 2u] >> ((at & 3u) * 8u)) & 0xFFu; }}
// v * step (the step is 1 / max, see formats::unorm_step), moved to a neighbouring float when the depth buffer's own rounding of
// d * max would not give v back
fn unorm_depth(v: u32, m: f32, s: f32) -> f32 {{
    let d = f32(v) * s;
    if (u32(round(d * m)) == v) {{ return d; }}
    let b = bitcast<u32>(d);
    let up = bitcast<f32>(b + 1u);
    if (u32(round(up * m)) == v) {{ return up; }}
    let dn = bitcast<f32>(b - 1u);
    if (u32(round(dn * m)) == v) {{ return dn; }}
    return d;
}}
struct O {{ @builtin(frag_depth) d: f32 }}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> O {{
    let x = u32(pos.x) - p.a.x;
    let y = u32(pos.y) - p.a.y;
    let at = p.b.x + y * p.a.z + x * {texel}u;
    var w = byte(at) | (byte(at + 1u) << 8u) | (byte(at + 2u) << 16u) | (byte(at + 3u) << 24u);
    if ((at & 3u) == 0u) {{ w = src[at >> 2u]; }}
    var o: O;
    o.d = clamp({depth}, 0.0, 1.0);
    return o;
}}
"
    )
}

fn pipeline_for(dev: &Device, format: TextureFormat, plane: Plane) -> (Arc<Pipeline>, BindGroupLayoutRef) {
    let mut c = lock(&dev.depth_write);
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
    if let Some(p) = c.pipelines.get(&(format, plane)) {
        return (p.clone(), bgl);
    }
    let module = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk depth write".into(), wgsl: wgsl(plane) });
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let keep = StencilFaceState {
        compare: CompareFunction::Always,
        fail_op: StencilOperation::Keep,
        depth_fail_op: StencilOperation::Keep,
        pass_op: StencilOperation::Keep,
    };
    let desc = RenderPipelineDesc {
        label: "vk depth write pipeline".into(),
        layout: PipelineLayoutId(0),
        vertex: ProgrammableStage { module: ShaderModuleId(0), entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module: ShaderModuleId(0), entry_point: "fs".into() }),
        targets: Vec::new(),
        primitive: Default::default(),
        depth_stencil: Some(DepthStencilState {
            format,
            depth_write_enabled: true,
            depth_compare: CompareFunction::Always,
            stencil_front: keep,
            stencil_back: keep,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0,
            depth_bias: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
        }),
        multisample: MultisampleState::default(),
    };
    let pipeline = dev.cache.render_pipeline(&dev.adapter, &desc, &layout, &module, Some(&module));
    let p = Arc::new(Pipeline { pipeline });
    c.pipelines.insert((format, plane), p.clone());
    (p, bgl)
}

/// Writes the depth of the region `r` of `img` from `src` (a buffer with storage usage) laid out as `r` says.
/// Outside a pass; leaves none open.
pub fn write_depth(dev: &Arc<Device>, stream: &mut CommandStream, img: &Arc<Image>, plane: Plane, r: &VkBufferImageCopy, src: BufferId) {
    let sub = r.imageSubresource;
    let layers = if sub.layerCount == VK_REMAINING_ARRAY_LAYERS { img.array_layers - sub.baseArrayLayer } else { sub.layerCount };
    let format = img.info.gpu;
    let (pipe, bgl) = pipeline_for(dev, format, plane);
    let (w, h) = (r.imageExtent.width, r.imageExtent.height);
    let row_len = if r.bufferRowLength == 0 { w } else { r.bufferRowLength };
    let img_h = if r.bufferImageHeight == 0 { h } else { r.bufferImageHeight };
    let row_pitch = row_len as u64 * plane.bytes() as u64;
    let layer_pitch = row_pitch * img_h as u64;
    let (mw, mh, _) = img.mip_extent(sub.mipLevel);
    let (ox, oy) = (r.imageOffset.x.max(0) as u32, r.imageOffset.y.max(0) as u32);
    if ox >= mw || oy >= mh || w == 0 || h == 0 {
        return;
    }
    stream.end_pass();
    // (A multisampled image has a layer for each sample of each layer.)
    for layer in 0..layers * img.samples {
        let Some(view) = img.gpu_view(TextureViewDesc {
            format: None,
            dimension: Some(ViewDimension::D2),
            aspect: TextureAspect::All,
            base_mip_level: sub.mipLevel,
            mip_level_count: Some(1),
            base_array_layer: sub.baseArrayLayer * img.samples + layer,
            array_layer_count: Some(1),
        }) else {
            return;
        };
        let words: [u32; 8] = [ox, oy, row_pitch as u32, 0, (r.bufferOffset + layer as u64 * layer_pitch) as u32, 0, 0, 0];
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
            color: Vec::new(),
            depth_stencil: Some(DepthStencilAttachment::new(view, format, None, None)),
            occlusion_query_set: None,
        });
        stream.pass_command(Command::SetRenderPipeline(pipe.pipeline.id()));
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

    #[test]
    fn the_shader_converts_the_two_layouts() {
        assert!(wgsl(Plane::Depth24).contains("16777215.0"));
        assert!(wgsl(Plane::Depth32).contains("bitcast<f32>(w)"));
        assert!(wgsl(Plane::Depth32).contains("@builtin(frag_depth)"));
    }

    #[test]
    fn a_texel_is_as_many_bytes_as_the_plane_has() {
        assert!(wgsl(Plane::Depth16).contains("x * 2u"));
        assert!(wgsl(Plane::Depth24).contains("x * 4u"));
        assert!(wgsl(Plane::Depth32).contains("x * 4u"));
    }
}
