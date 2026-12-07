//! `vkCmdClearAttachments` with a rectangle that does not cover the attachments. WebGPU cannot clear a part of an
//! attachment inside a pass, so the clear is a draw: a triangle that covers the target, scissored to the
//! rectangle, whose fragments are the clear values (the depth is the triangle's depth, the stencil is the reference
//! of a "replace" stencil operation). Attachments that are not cleared have an empty write mask.

use std::collections::HashMap;
use std::sync::Arc;

use gpu::shader_stage;
use gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingResource, BindingType,
    BufferBindingType, ColorTargetState, Command, CommandStream, CompareFunction, DepthStencilState, FormatKind, MultisampleState,
    PipelineLayoutId, ProgrammableStage, RenderPipelineDesc, RenderPipelineRef, ShaderModuleDesc, ShaderModuleId, StencilFaceState,
    StencilOperation, TextureFormat,
};
use vk_types::*;

use crate::device::Device;
use crate::util::lock;

/// What a pipeline of partial clears depends on: the color targets of the subpass (a format, and whether the clear
/// writes it), the depth/stencil target (format, clears depth, clears stencil) and the sample count.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct ClearKey {
    pub colors: Vec<Option<(TextureFormat, bool)>>,
    pub depth_stencil: Option<(TextureFormat, bool, bool)>,
    pub samples: u32,
}

/// The clear values: per color target the four components as raw 32-bit words (float, signed or unsigned by the
/// target's format), the depth and the stencil value.
pub struct ClearValues {
    pub colors: Vec<[u32; 4]>,
    pub depth: f32,
    pub stencil: u32,
}

struct Pipeline {
    pipeline: RenderPipelineRef,
}

#[derive(Default)]
pub struct ClearCache {
    bgl: Option<BindGroupLayoutRef>,
    pipelines: HashMap<ClearKey, Arc<Pipeline>>,
}

/// The raw words of a clear color (as the texture of a target of `kind` holds it, see `exec::format_clear`).
pub fn color_words(v: [f64; 4], kind: FormatKind) -> [u32; 4] {
    v.map(|x| match kind {
        FormatKind::Sint => x as i32 as u32,
        FormatKind::Uint => x as u32,
        _ => (x as f32).to_bits(),
    })
}

fn wgsl(key: &ClearKey) -> String {
    let n = key.colors.len().max(1);
    let mut s = format!("struct U {{ c: array<vec4<u32>, {n}>, depth: f32 }}\n@group(0) @binding(0) var<uniform> u: U;\n");
    s.push_str("@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {\n");
    s.push_str("    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n");
    s.push_str("    return vec4<f32>(p[i], u.depth, 1.0);\n}\n");
    let mut fields = String::new();
    let mut body = String::new();
    for (i, c) in key.colors.iter().enumerate() {
        let Some((format, _)) = c else { continue };
        let (ty, cast) = match format.kind() {
            FormatKind::Sint => ("vec4<i32>", "bitcast<vec4<i32>>"),
            FormatKind::Uint => ("vec4<u32>", ""),
            _ => ("vec4<f32>", "bitcast<vec4<f32>>"),
        };
        fields.push_str(&format!("    @location({i}) c{i}: {ty},\n"));
        body.push_str(&format!("    o.c{i} = {cast}(u.c[{i}]);\n"));
    }
    if fields.is_empty() {
        s.push_str("@fragment fn fs() {}\n");
    } else {
        s.push_str(&format!("struct FOut {{\n{fields}}}\n@fragment fn fs() -> FOut {{\n    var o: FOut;\n{body}    return o;\n}}\n"));
    }
    s
}

fn pipeline_for(dev: &Device, key: &ClearKey) -> (Arc<Pipeline>, BindGroupLayoutRef) {
    let mut c = lock(&dev.clear);
    let bgl = c
        .bgl
        .get_or_insert_with(|| {
            let desc = BindGroupLayoutDesc {
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: shader_stage::VERTEX | shader_stage::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 0 },
                }],
            };
            dev.cache.bind_group_layout(&dev.adapter, &desc)
        })
        .clone();
    if let Some(p) = c.pipelines.get(key) {
        return (p.clone(), bgl);
    }
    let module = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk clear".into(), wgsl: wgsl(key) });
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let has_fragment_output = key.colors.iter().any(|c| c.is_some());
    let targets = key
        .colors
        .iter()
        .map(|c| c.map(|(format, clears)| ColorTargetState { format, blend: None, write_mask: if clears { 0xF } else { 0 } }))
        .collect();
    let depth_stencil = key.depth_stencil.map(|(format, depth, stencil)| {
        let face = StencilFaceState {
            compare: CompareFunction::Always,
            fail_op: StencilOperation::Keep,
            depth_fail_op: StencilOperation::Keep,
            pass_op: if stencil { StencilOperation::Replace } else { StencilOperation::Keep },
        };
        DepthStencilState {
            format,
            depth_write_enabled: depth,
            depth_compare: CompareFunction::Always,
            stencil_front: face,
            stencil_back: face,
            stencil_read_mask: 0xFF,
            stencil_write_mask: if stencil { 0xFF } else { 0 },
            depth_bias: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
        }
    });
    let desc = RenderPipelineDesc {
        label: "vk clear pipeline".into(),
        layout: PipelineLayoutId(0),
        vertex: ProgrammableStage { module: ShaderModuleId(0), entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module: ShaderModuleId(0), entry_point: "fs".into() }),
        targets,
        primitive: Default::default(),
        depth_stencil,
        multisample: MultisampleState::default(),
    };
    let _ = has_fragment_output;
    let pipeline = dev.cache.render_pipeline(&dev.adapter, &desc, &layout, &module, Some(&module));
    let p = Arc::new(Pipeline { pipeline });
    c.pipelines.insert(key.clone(), p.clone());
    (p, bgl)
}

/// Draws the clears of `values` into the open pass, once per rectangle (offset and extent in texels, clamped to the
/// `target` size).
pub fn clear_rects(dev: &Arc<Device>, stream: &mut CommandStream, key: &ClearKey, values: &ClearValues, rects: &[VkRect2D], target: (u32, u32)) {
    let (pipe, bgl) = pipeline_for(dev, key);
    let n = key.colors.len().max(1);
    let mut bytes = vec![0u8; n * 16 + 16];
    for (i, words) in values.colors.iter().enumerate().take(n) {
        for (j, w) in words.iter().enumerate() {
            bytes[i * 16 + j * 4..i * 16 + j * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    bytes[n * 16..n * 16 + 4].copy_from_slice(&values.depth.to_le_bytes());
    let (buffer, offset) = stream.stage(&bytes, 256);
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: bgl.id(),
        entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer, offset, size: Some(bytes.len() as u64) } }],
    });
    stream.release_after_submit(gpu::Resource::BindGroup(group));
    stream.pass_command(Command::SetRenderPipeline(pipe.pipeline.id()));
    stream.pass_command(Command::SetViewport { x: 0.0, y: 0.0, width: target.0 as f32, height: target.1 as f32, min_depth: 0.0, max_depth: 1.0 });
    stream.pass_command(Command::SetStencilReference(values.stencil));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    for r in rects {
        let x = r.offset.x.max(0) as u32;
        let y = r.offset.y.max(0) as u32;
        if x >= target.0 || y >= target.1 || r.extent.width == 0 || r.extent.height == 0 {
            continue;
        }
        let width = r.extent.width.min(target.0 - x);
        let height = r.extent.height.min(target.1 - y);
        stream.pass_command(Command::SetScissorRect { x, y, width, height });
        stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::format_clear;
    use crate::formats::format_info;

    fn words(format: VkFormat, color: VkClearColorValue) -> [u32; 4] {
        let info = format_info(format).unwrap();
        color_words(format_clear(&color, &info), info.gpu.kind())
    }

    #[test]
    fn a_partial_clear_of_a_scaled_format_takes_the_whole_numbers_the_caller_clears_with() {
        // (The CTS clears the scaled formats with integers, as a full clear takes them: a draw writes the floats those are.)
        let mut c = VkClearColorValue::default();
        c.uint32 = [25, 127, 76, 229];
        let w = words(VK_FORMAT_R8G8B8A8_USCALED, c);
        assert_eq!(w.map(f32::from_bits), [25.0, 127.0, 76.0, 229.0]);
        // A channel of the format holds no more than its bits: 8 bits of the signed ones are -128 to 127.
        c.uint32 = [200, 127, 76, 229];
        let w = words(VK_FORMAT_R8G8_SSCALED, c);
        assert_eq!(w.map(f32::from_bits)[..2], [127.0, 127.0]);
    }

    #[test]
    fn the_words_of_a_clear_color_follow_the_kind_of_the_target() {
        let mut c = VkClearColorValue::default();
        c.int32 = [-3, 4, i32::MIN, i32::MAX];
        assert_eq!(words(VK_FORMAT_R32G32B32A32_SINT, c), [(-3i32) as u32, 4, i32::MIN as u32, i32::MAX as u32]);
        c.uint32 = [7, 0, u32::MAX, 1];
        assert_eq!(words(VK_FORMAT_R32G32B32A32_UINT, c), [7, 0, u32::MAX, 1]);
        c.float32 = [0.5, -1.0, 2.0, 0.0];
        assert_eq!(words(VK_FORMAT_R32G32B32A32_SFLOAT, c).map(f32::from_bits), [0.5, -1.0, 2.0, 0.0]);
    }
}
