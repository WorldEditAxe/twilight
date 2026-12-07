//! Draws whose image stores reach one of their color attachments (GL allows it; WebGPU forbids a texture bound as
//! storage and attachment in one pass): the color output goes to a temporary texture (initialized from the
//! attachment, so blending sees the destination) while the image stores reach the real texture; this pass then
//! copies the temporary into the attachment where fragments were written (coverage), honoring the color write mask.
//! Port of `src/gl/feedback-composite.ts` (`CoverageCopyCompositor`).
//!
//! This file also holds the recording shared by the three composite passes (logic op, advanced blending, coverage
//! copy: the TS classes each own a copy of it): a fullscreen triangle sampling 2 or 3 textures with `textureLoad`
//! into a color target that is loaded (`load`) and stored.

use std::collections::HashMap;

use gpu::{
    shader_stage, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutId, BindingResource, BindingType,
    ColorAttachment, ColorTargetState, Command, LoadOp, MultisampleState, PipelineLayoutDesc, PipelineLayoutId, PrimitiveState,
    ProgrammableStage, RenderPassDesc, RenderPipelineDesc, RenderPipelineId, Resource, SampleType, ShaderModuleDesc,
    ShaderModuleId, TextureFormat, TextureViewId, ViewDimension,
};

use crate::draw::ColorKind;
use crate::Context;

/// The cached composite pipelines of a context (TS: the `pipelines` maps of the compositor classes).
#[derive(Default, Debug)]
pub struct Composites {
    pipelines: HashMap<String, CompositePipeline>,
}

#[derive(Clone, Copy, Debug)]
struct CompositePipeline {
    module: ShaderModuleId,
    bgl: BindGroupLayoutId,
    layout: PipelineLayoutId,
    pipeline: RenderPipelineId,
}

impl Composites {
    /// Releases the GPU objects.
    pub fn release(&mut self, adapter: &dyn gpu::GraphicsAdapter) {
        for (_, p) in self.pipelines.drain() {
            adapter.release(Resource::RenderPipeline(p.pipeline));
            adapter.release(Resource::PipelineLayout(p.layout));
            adapter.release(Resource::BindGroupLayout(p.bgl));
            adapter.release(Resource::ShaderModule(p.module));
        }
    }
}

/// The WGSL of the coverage copy pass (the template of TS `CoverageCopyCompositor.pipeline`).
pub fn coverage_copy_wgsl(kind: ColorKind, samples: u32) -> String {
    gl_shader::tag_wgsl!(
        "composite pass of a draw whose image stores reach a color attachment: copies the draw's temporary color \
         output into the attachment where the draw wrote fragments (its coverage target).",
        coverage_copy_wgsl_text(kind, samples)
    )
}

fn coverage_copy_wgsl_text(kind: ColorKind, samples: u32) -> String {
    let ms = samples > 1;
    let st = match kind {
        ColorKind::Sint => "i32",
        ColorKind::Uint => "u32",
        _ => "f32",
    };
    let tex = |t: &str| if ms { format!("texture_multisampled_2d<{t}>") } else { format!("texture_2d<{t}>") };
    let sample_arg = if ms { ", @builtin(sample_index) si: u32" } else { "" };
    let k = if ms { "i32(si)" } else { "0i" };
    format!(
        "
@group(0) @binding(0) var ts: {t_st};
@group(0) @binding(1) var tc: {t_f32};
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(xy * 2.0f - 1.0f, 0.0f, 1.0f);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>{sample_arg}) -> @location(0) vec4<{st}> {{
  let ic = vec2<i32>(floor(pos.xy));
  let k = {k};
  if (textureLoad(tc, ic, k).r < 0.5f) {{ discard; }}
  return textureLoad(ts, ic, k);
}}",
        t_st = tex(st),
        t_f32 = tex("f32"),
    )
}

/// The sample type a composite input of scalar kind `kind` is bound with.
pub(crate) fn input_sample_type(kind: ColorKind) -> SampleType {
    match kind {
        ColorKind::Sint => SampleType::Sint,
        ColorKind::Uint => SampleType::Uint,
        _ => SampleType::UnfilterableFloat,
    }
}

/// The render target of a composite pass (TS `LogicCompositeTarget` and friends).
#[derive(Clone, Copy, Debug)]
pub struct CompositeTarget {
    pub view: TextureViewId,
    /// Resolve target of a multisampled default framebuffer buffer.
    pub resolve: Option<TextureViewId>,
    pub depth_slice: Option<u32>,
    pub format: TextureFormat,
}

impl Context {
    /// The pipeline of composite `key` (`wgsl` is built on first use) over textures of the given sample types
    /// (bindings 0..), writing `format` through `write_mask` at `samples` samples. The bind group layout is explicit
    /// (the TS uses `layout: 'auto'`): the bindings are `textureLoad`-only, so float inputs are unfilterable.
    pub(crate) fn composite_pipeline(
        &mut self,
        key: String,
        label: &str,
        wgsl: impl FnOnce() -> String,
        inputs: &[SampleType],
        format: TextureFormat,
        samples: u32,
        write_mask: u32,
    ) -> (RenderPipelineId, BindGroupLayoutId) {
        if let Some(p) = self.draw.redirect.composites.pipelines.get(&key) {
            return (p.pipeline, p.bgl);
        }
        let adapter = self.adapter.clone();
        let module = adapter.create_shader_module(&ShaderModuleDesc { label: format!("{label} {key}"), wgsl: wgsl() });
        let bgl = adapter.create_bind_group_layout(&BindGroupLayoutDesc {
            entries: inputs
                .iter()
                .enumerate()
                .map(|(i, &sample_type)| BindGroupLayoutEntry {
                    binding: i as u32,
                    visibility: shader_stage::FRAGMENT,
                    ty: BindingType::Texture { sample_type, view_dimension: ViewDimension::D2, multisampled: samples > 1 },
                })
                .collect(),
        });
        let layout = adapter.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![bgl] });
        let stage = |entry: &str| ProgrammableStage { module, entry_point: entry.into() };
        let pipeline = adapter.create_render_pipeline(&RenderPipelineDesc {
            label: format!("{label} {key}"),
            layout,
            vertex: stage("vs"),
            vertex_buffers: Vec::new(),
            fragment: Some(stage("fs")),
            targets: vec![Some(ColorTargetState { format, blend: None, write_mask })],
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState { count: samples.max(1), ..MultisampleState::default() },
        });
        self.draw.redirect.composites.pipelines.insert(key, CompositePipeline { module, bgl, layout, pipeline });
        (pipeline, bgl)
    }

    /// Records the composite pass: `pipeline` over `inputs` (bindings 0..) into `target`, loading its contents (TS
    /// `composite`, "records its own render pass").
    pub(crate) fn run_composite(&mut self, pipeline: (RenderPipelineId, BindGroupLayoutId), target: &CompositeTarget, inputs: &[TextureViewId]) {
        let group = self.adapter.create_bind_group(&gpu::BindGroupDesc {
            layout: pipeline.1,
            entries: inputs.iter().enumerate().map(|(i, &v)| BindGroupEntry { binding: i as u32, resource: BindingResource::TextureView(v) }).collect(),
        });
        self.stream.begin_render_pass(RenderPassDesc {
            color: vec![Some(ColorAttachment { view: target.view, resolve_target: target.resolve, depth_slice: target.depth_slice, load: LoadOp::Load, store: true })],
            depth_stencil: None,
            occlusion_query_set: None,
        });
        self.stream.pass_command(Command::SetRenderPipeline(pipeline.0));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        self.stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        // The next draw begins its own pass state.
        self.end_pass();
        self.stream.release_after_submit(Resource::BindGroup(group));
    }

    /// Copy `src` into `target` where `cov` is set; honors `write_mask` (TS `CoverageCopyCompositor.composite`).
    pub(crate) fn composite_coverage_copy(&mut self, target: &CompositeTarget, kind: ColorKind, samples: u32, write_mask: u32, src: TextureViewId, cov: TextureViewId) {
        let key = format!("{}:{}:{samples}:{write_mask}", target.format.as_str(), kind_name(kind));
        let p = self.composite_pipeline(key, "coverage copy", || coverage_copy_wgsl(kind, samples), &[input_sample_type(kind), SampleType::UnfilterableFloat], target.format, samples, write_mask);
        self.run_composite(p, target, &[src, cov]);
    }
}

/// `'float' | 'sint' | 'uint'` of the TS.
pub(crate) fn kind_name(kind: ColorKind) -> &'static str {
    match kind {
        ColorKind::Sint => "sint",
        ColorKind::Uint => "uint",
        _ => "float",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_copy_text() {
        let w = coverage_copy_wgsl(ColorKind::Uint, 1);
        assert!(w.contains("@group(0) @binding(0) var ts: texture_2d<u32>;"));
        assert!(w.contains("@group(0) @binding(1) var tc: texture_2d<f32>;"));
        assert!(w.contains("-> @location(0) vec4<u32> {"));
        assert!(w.ends_with("  return textureLoad(ts, ic, k);\n}"));
        let w = coverage_copy_wgsl(ColorKind::Float, 4);
        assert!(w.contains("var ts: texture_multisampled_2d<f32>;"));
        assert!(w.contains("@builtin(sample_index) si: u32"));
    }
}
