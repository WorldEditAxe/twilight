//! Multisample resolves that a render pass cannot do.
//!
//! A multisampled image is a texture of a layer for each sample of each of its layers (`Image::sample_layer`), and a
//! render pass resolves nothing out of it: a resolve is a draw of a full-screen triangle that reads the sample layers of a
//! layer of the source and averages them (a float format; an integer format takes sample 0, as Vulkan allows) into the
//! single-sampled target.

use std::collections::HashMap;
use std::sync::Arc;

use gpu::shader_stage;
use gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingResource, BindingType,
    BufferBindingType, ColorAttachment, ColorTargetState, Command, CommandStream, CompareFunction, DepthStencilAttachment, DepthStencilState,
    FormatKind, LoadOp, ModuleRef, MultisampleState, PipelineLayoutId, ProgrammableStage, RenderPassDesc, RenderPipelineDesc,
    RenderPipelineRef, Resource, SampleType, ShaderModuleDesc, ShaderModuleId, StencilFaceState, StencilOperation, TextureFormat,
    TextureViewId, ViewDimension,
};
use vk_types::*;

use crate::device::Device;
use crate::util::lock;

/// What a pipeline depends on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    kind: FormatKind,
    /// The target format.
    dst: TextureFormat,
    /// Samples of the source.
    samples: u32,
    /// The first sample is the resolved one (`VK_RESOLVE_MODE_SAMPLE_ZERO_BIT`) instead of the average.
    zero: bool,
}

struct Pipeline {
    pipeline: RenderPipelineRef,
    bgl: BindGroupLayoutRef,
}

#[derive(Default)]
pub struct ResolveCache {
    modules: HashMap<Key, ModuleRef>,
    pipelines: HashMap<Key, Arc<Pipeline>>,
    depth_modules: HashMap<DepthKey, ModuleRef>,
    depth_pipelines: HashMap<DepthKey, Arc<Pipeline>>,
}

fn wgsl(k: &Key) -> String {
    let (scalar, vec4) = match k.kind {
        FormatKind::Sint => ("i32", "vec4<i32>"),
        FormatKind::Uint => ("u32", "vec4<u32>"),
        _ => ("f32", "vec4<f32>"),
    };
    let body = if k.kind == FormatKind::Float && !k.zero {
        format!("    var sum = {vec4}(0.0);\n    for (var s = 0; s < {n}; s++) {{ sum += textureLoad(src, c, s, 0); }}\n    return sum / {n}.0;", n = k.samples)
    } else {
        "    return textureLoad(src, c, 0, 0);".to_string()
    };
    format!(
        "@group(0) @binding(0) var src: texture_2d_array<{scalar}>;
// o.xy: source position minus target position
struct P {{ o: vec4<i32> }}
@group(0) @binding(1) var<uniform> p: P;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    var v = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(v[i], 0.0, 1.0);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) {vec4} {{
    let c = vec2<i32>(pos.xy) + p.o.xy;
{body}
}}
"
    )
}

fn pipeline_for(dev: &Device, k: Key) -> Arc<Pipeline> {
    let mut c = lock(&dev.resolve);
    if let Some(p) = c.pipelines.get(&k) {
        return p.clone();
    }
    let module = c
        .modules
        .entry(k)
        .or_insert_with(|| dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk resolve".into(), wgsl: wgsl(&k) }))
        .clone();
    let sample_type = match k.kind {
        FormatKind::Sint => SampleType::Sint,
        FormatKind::Uint => SampleType::Uint,
        _ => SampleType::UnfilterableFloat,
    };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: shader_stage::FRAGMENT,
                    ty: BindingType::Texture { sample_type, view_dimension: ViewDimension::D2Array, multisampled: false },
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: shader_stage::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 16 },
                },
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = RenderPipelineDesc {
        label: "vk resolve pipeline".into(),
        layout: PipelineLayoutId(0),
        vertex: ProgrammableStage { module: ShaderModuleId(0), entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module: ShaderModuleId(0), entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState { format: k.dst, blend: None, write_mask: 0xF })],
        primitive: Default::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
    };
    let pipeline = dev.cache.render_pipeline(&dev.adapter, &desc, &layout, &module, Some(&module));
    let p = Arc::new(Pipeline { pipeline, bgl });
    c.pipelines.insert(k, p.clone());
    p
}

/// A region of a multisampled color texture and where it goes.
pub struct Region {
    /// The multisampled source: the array of the sample layers of one layer of the image (`ImageView::samples`).
    pub src: TextureViewId,
    pub dst: TextureViewId,
    /// The format of the target (and, for a resolve, of the source).
    pub format: TextureFormat,
    pub samples: u32,
    /// Position of the region in the source and in the target.
    pub src_at: (i32, i32),
    pub dst_at: (u32, u32),
    pub size: (u32, u32),
    /// The slice of a 3D target.
    pub depth_slice: Option<u32>,
    /// The first sample is the resolved one (`VK_RESOLVE_MODE_SAMPLE_ZERO_BIT`) instead of the average.
    pub zero: bool,
}

/// Draws `r`: a resolve into a single-sampled target. Opens and closes its own pass.
pub fn draw(dev: &Arc<Device>, stream: &mut CommandStream, r: &Region) {
    let key = Key { kind: r.format.kind(), dst: r.format, samples: r.samples, zero: r.zero };
    let pipe = pipeline_for(dev, key);
    let mut bytes = [0u8; 16];
    for (i, v) in [r.src_at.0 - r.dst_at.0 as i32, r.src_at.1 - r.dst_at.1 as i32, 0, 0].iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let (ub, uo) = stream.stage(&bytes, 256);
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: pipe.bgl.id(),
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(r.src) },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(16) } },
        ],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.begin_render_pass(RenderPassDesc {
        color: vec![Some(ColorAttachment { view: r.dst, resolve_target: None, depth_slice: r.depth_slice, load: LoadOp::Load, store: true })],
        depth_stencil: None,
        occlusion_query_set: None,
    });
    stream.pass_command(Command::SetRenderPipeline(pipe.pipeline.id()));
    let (x, y, w, h) = (r.dst_at.0, r.dst_at.1, r.size.0, r.size.1);
    stream.pass_command(Command::SetViewport { x: x as f32, y: y as f32, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 });
    stream.pass_command(Command::SetScissorRect { x, y, width: w, height: h });
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    stream.end_pass();
}

/// How the samples of a depth or stencil attachment make the sample of the single-sampled one (`VkResolveModeFlagBits`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Reduce {
    /// The first sample.
    Zero,
    Average,
    Min,
    Max,
    /// The first sample, as the depth a ranged image (see [`crate::depthrange`]) holds in the range `from` (a plain image's: `None`) stored
    /// in the range `to` (`None`: limited to 0 to 1, as a plain image holds it).
    Remap { from: Option<crate::depthrange::Range>, to: Option<crate::depthrange::Range> },
}

impl Reduce {
    /// The reduction of a resolve mode; `None` for `VK_RESOLVE_MODE_NONE` (and the modes of other extensions).
    pub fn of(mode: VkResolveModeFlagBits) -> Option<Reduce> {
        match mode {
            VK_RESOLVE_MODE_SAMPLE_ZERO_BIT => Some(Reduce::Zero),
            VK_RESOLVE_MODE_AVERAGE_BIT => Some(Reduce::Average),
            VK_RESOLVE_MODE_MIN_BIT => Some(Reduce::Min),
            VK_RESOLVE_MODE_MAX_BIT => Some(Reduce::Max),
            _ => None,
        }
    }
}

/// What a depth/stencil resolve pipeline depends on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct DepthKey {
    /// The format of the target (the source has the resolved aspect too, in a format of its own or the same).
    format: TextureFormat,
    samples: u32,
    reduce: Reduce,
    /// `None`: the depth aspect (written as the fragment's depth); `Some(bit)`: the stencil aspect, a bit of it (a fragment
    /// whose reduced value has the bit that `p.o.z` says writes it to the stencil by the reference value).
    stencil_bit: Option<u32>,
}

fn depth_wgsl(k: &DepthKey) -> String {
    let n = k.samples;
    let (decl, scalar, zero, load) = match k.stencil_bit {
        None => ("texture_depth_2d_array", "f32", "0.0", "textureLoad(src, c, SAMPLE, 0)"),
        Some(_) => ("texture_2d_array<u32>", "u32", "0u", "textureLoad(src, c, SAMPLE, 0).x"),
    };
    let at = |s: &str| load.replace("SAMPLE", s);
    let reduce = match k.reduce {
        Reduce::Zero => format!("    let v = {};", at("0")),
        Reduce::Remap { from, to } => {
            let depth = from.map_or(at("0"), |r| r.load_wgsl(&at("0")));
            match to {
                Some(r) => format!("    let v = {};", r.store_wgsl(&depth)),
                None => format!("    let v = clamp({depth}, 0.0, 1.0);"),
            }
        }
        Reduce::Average => {
            format!("    var v = {zero};\n    for (var s = 0; s < {n}; s++) {{ v += {}; }}\n    v = v / {n}.0;", at("s"))
        }
        Reduce::Min => format!("    var v = {};\n    for (var s = 1; s < {n}; s++) {{ v = min(v, {}); }}", at("0"), at("s")),
        Reduce::Max => format!("    var v = {};\n    for (var s = 1; s < {n}; s++) {{ v = max(v, {}); }}", at("0"), at("s")),
    };
    let _ = scalar;
    let tail = match k.stencil_bit {
        None => "    return Out(v);".to_string(),
        Some(bit) => format!("    if (((v >> {bit}u) & 1u) != u32(p.o.z)) {{ discard; }}"),
    };
    let (out_decl, ret) = match k.stencil_bit {
        None => ("struct Out { @builtin(frag_depth) d: f32 }\n", " -> Out"),
        Some(_) => ("", ""),
    };
    format!(
        "@group(0) @binding(0) var src: {decl};
// o.xy: source position minus target position, o.z: the value of the stencil bit that the draw writes
struct P {{ o: vec4<i32> }}
@group(0) @binding(1) var<uniform> p: P;
{out_decl}@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    var v = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(v[i], 0.0, 1.0);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>){ret} {{
    let c = vec2<i32>(pos.xy) + p.o.xy;
{reduce}
{tail}
}}
"
    )
}

fn depth_pipeline_for(dev: &Device, k: DepthKey) -> Arc<Pipeline> {
    let mut c = lock(&dev.resolve);
    if let Some(p) = c.depth_pipelines.get(&k) {
        return p.clone();
    }
    let module = c
        .depth_modules
        .entry(k)
        .or_insert_with(|| dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk depth resolve".into(), wgsl: depth_wgsl(&k) }))
        .clone();
    let sample_type = if k.stencil_bit.is_some() { SampleType::Uint } else { SampleType::Depth };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: shader_stage::FRAGMENT,
                    ty: BindingType::Texture { sample_type, view_dimension: ViewDimension::D2Array, multisampled: false },
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: shader_stage::FRAGMENT,
                    ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 16 },
                },
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let face = match k.stencil_bit {
        Some(_) => StencilFaceState { compare: CompareFunction::Always, fail_op: StencilOperation::Keep, depth_fail_op: StencilOperation::Keep, pass_op: StencilOperation::Replace },
        None => StencilFaceState::default(),
    };
    let desc = RenderPipelineDesc {
        label: "vk depth resolve pipeline".into(),
        layout: PipelineLayoutId(0),
        vertex: ProgrammableStage { module: ShaderModuleId(0), entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module: ShaderModuleId(0), entry_point: "fs".into() }),
        targets: Vec::new(),
        primitive: Default::default(),
        depth_stencil: Some(DepthStencilState {
            format: k.format,
            depth_write_enabled: k.stencil_bit.is_none(),
            depth_compare: CompareFunction::Always,
            stencil_front: face,
            stencil_back: face,
            stencil_read_mask: 0xFF,
            stencil_write_mask: k.stencil_bit.map_or(0, |b| 1 << b),
            depth_bias: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
        }),
        multisample: MultisampleState::default(),
    };
    let pipeline = dev.cache.render_pipeline(&dev.adapter, &desc, &layout, &module, Some(&module));
    let p = Arc::new(Pipeline { pipeline, bgl });
    c.depth_pipelines.insert(k, p.clone());
    p
}

/// A region of a multisampled depth/stencil texture and where it goes.
pub struct DepthRegion {
    /// The sample layers of a layer of the source seen as one aspect (a depth-only view for a depth resolve, a stencil-only one for a
    /// stencil resolve).
    pub src: TextureViewId,
    /// The target, as an attachment (both aspects, one mip level and layer).
    pub dst: TextureViewId,
    /// The format of the target (the source has the resolved aspect too, in a format of its own or the same).
    pub format: TextureFormat,
    pub samples: u32,
    pub src_at: (i32, i32),
    pub dst_at: (u32, u32),
    pub size: (u32, u32),
}

fn uniform_group(dev: &Arc<Device>, stream: &mut CommandStream, pipe: &Pipeline, src: TextureViewId, o: [i32; 4]) -> gpu::BindGroupId {
    let mut bytes = [0u8; 16];
    for (i, v) in o.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let (ub, uo) = stream.stage(&bytes, 256);
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: pipe.bgl.id(),
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(src) },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(16) } },
        ],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    group
}

/// Resolves the depth aspect of `r` into its target by the reduction `reduce` (the depth of every fragment is written).
/// Opens and closes its own pass.
pub fn draw_depth(dev: &Arc<Device>, stream: &mut CommandStream, r: &DepthRegion, reduce: Reduce) {
    let key = DepthKey { format: r.format, samples: r.samples, reduce, stencil_bit: None };
    let pipe = depth_pipeline_for(dev, key);
    let group = uniform_group(dev, stream, &pipe, r.src, [r.src_at.0 - r.dst_at.0 as i32, r.src_at.1 - r.dst_at.1 as i32, 0, 0]);
    stream.begin_render_pass(RenderPassDesc {
        color: Vec::new(),
        depth_stencil: Some(DepthStencilAttachment {
            view: r.dst,
            depth: Some((LoadOp::Load, true)),
            stencil: None,
            depth_read_only: false,
            stencil_read_only: r.format.has_stencil(),
        }),
        occlusion_query_set: None,
    });
    stream.pass_command(Command::SetRenderPipeline(pipe.pipeline.id()));
    let (x, y, w, h) = (r.dst_at.0, r.dst_at.1, r.size.0, r.size.1);
    stream.pass_command(Command::SetViewport { x: x as f32, y: y as f32, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 });
    stream.pass_command(Command::SetScissorRect { x, y, width: w, height: h });
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    stream.end_pass();
}

/// Resolves the stencil aspect of `r` into its target by the reduction `reduce`. A shader cannot write the stencil, so each of
/// its eight bits is written by two draws (the fragments whose value has the bit set write the reference 0xFF through that
/// bit's write mask, the others 0). Opens and closes its own pass.
pub fn draw_stencil(dev: &Arc<Device>, stream: &mut CommandStream, r: &DepthRegion, reduce: Reduce) {
    let offset = [r.src_at.0 - r.dst_at.0 as i32, r.src_at.1 - r.dst_at.1 as i32];
    let pipes: Vec<Arc<Pipeline>> =
        (0..8).map(|bit| depth_pipeline_for(dev, DepthKey { format: r.format, samples: r.samples, reduce, stencil_bit: Some(bit) })).collect();
    let groups = [0, 1].map(|want| uniform_group(dev, stream, &pipes[0], r.src, [offset[0], offset[1], want, 0]));
    stream.begin_render_pass(RenderPassDesc {
        color: Vec::new(),
        depth_stencil: Some(DepthStencilAttachment {
            view: r.dst,
            depth: None,
            stencil: Some((LoadOp::Load, true)),
            depth_read_only: r.format.has_depth(),
            stencil_read_only: false,
        }),
        occlusion_query_set: None,
    });
    let (x, y, w, h) = (r.dst_at.0, r.dst_at.1, r.size.0, r.size.1);
    stream.pass_command(Command::SetViewport { x: x as f32, y: y as f32, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 });
    stream.pass_command(Command::SetScissorRect { x, y, width: w, height: h });
    for pipe in &pipes {
        stream.pass_command(Command::SetRenderPipeline(pipe.pipeline.id()));
        for (want, group) in groups.iter().enumerate() {
            stream.pass_command(Command::SetStencilReference(if want == 1 { 0xFF } else { 0 }));
            stream.pass_command(Command::SetBindGroup { index: 0, group: *group, dynamic_offsets: Vec::new() });
            stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        }
    }
    stream.end_pass();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_depth_resolve_reduces_the_samples_and_writes_the_depth() {
        let key = |reduce, stencil_bit| DepthKey { format: TextureFormat::Depth32Float, samples: 4, reduce, stencil_bit };
        let avg = depth_wgsl(&key(Reduce::Average, None));
        assert!(avg.contains("texture_depth_2d_array") && avg.contains("v / 4.0") && avg.contains("@builtin(frag_depth)"));
        assert!(depth_wgsl(&key(Reduce::Min, None)).contains("min(v, textureLoad(src, c, s, 0))"));
        assert!(depth_wgsl(&key(Reduce::Zero, None)).contains("let v = textureLoad(src, c, 0, 0);"));
        let st = depth_wgsl(&key(Reduce::Max, Some(3)));
        assert!(st.contains("texture_2d_array<u32>") && st.contains("max(v, textureLoad(src, c, s, 0).x)") && st.contains("(v >> 3u) & 1u") && st.contains("discard"));
    }

    #[test]
    fn resolve_modes_map_to_reductions() {
        assert_eq!(Reduce::of(VK_RESOLVE_MODE_AVERAGE_BIT), Some(Reduce::Average));
        assert_eq!(Reduce::of(VK_RESOLVE_MODE_SAMPLE_ZERO_BIT), Some(Reduce::Zero));
        assert_eq!(Reduce::of(VK_RESOLVE_MODE_NONE), None);
    }

    #[test]
    fn resolve_averages_floats_and_takes_the_first_integer_sample() {
        let f = wgsl(&Key { kind: FormatKind::Float, dst: TextureFormat::R16Unorm, samples: 4, zero: false });
        assert!(f.contains("s < 4") && f.contains("sum / 4.0"));
        let z = wgsl(&Key { kind: FormatKind::Float, dst: TextureFormat::R16Unorm, samples: 4, zero: true });
        assert!(z.contains("textureLoad(src, c, 0, 0)") && !z.contains("sum"));
        let i = wgsl(&Key { kind: FormatKind::Uint, dst: TextureFormat::Rg8Uint, samples: 4, zero: false });
        assert!(i.contains("textureLoad(src, c, 0, 0)") && !i.contains("sum"));
    }
}
