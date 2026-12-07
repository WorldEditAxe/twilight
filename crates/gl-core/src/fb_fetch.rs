//! Framebuffer fetch (EXT_shader_framebuffer_fetch(_non_coherent), ARM_shader_framebuffer_fetch_depth_stencil): the
//! fragment shader reads the current framebuffer value of its pixel (sample). Port of `src/gl/fb-fetch.ts`.
//!
//! WebGPU cannot sample an attachment of the pass that renders into it, so a draw reading the framebuffer first
//! takes a snapshot of the attachments it reads and the shader reads the snapshot (bindings 'fbfetch', see
//! `fragmentEntry`). Draws are coherent with each other (one snapshot per draw); within a draw, the coherent
//! variants order overlapping primitives with one snapshot per primitive (`draw/redirect_fetch.rs`).
//!
//! Snapshots: same-format copies of single-sampled color attachments; otherwise (multisampled attachments, depth and
//! stencil) a fullscreen pass copying every sample (sample-rate shading) into a texture of the source's sample
//! count: colors keep their format, depth goes to r32float, stencil to r8uint.
//!
//! The TS `FramebufferSnapshots` class is [`Context::fb_snapshot`] with its caches in [`Snapshots`].

use std::collections::HashMap;

use gpu::{
    shader_stage, texture_usage, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutId, BindingResource,
    BindingType, ColorAttachment, ColorTargetState, Command, Extent3d, LoadOp, MultisampleState, Origin3d, PipelineLayoutDesc,
    PipelineLayoutId, PrimitiveState, ProgrammableStage, RenderPassDesc, RenderPipelineDesc, RenderPipelineId, Resource,
    SampleType, ShaderModuleDesc, ShaderModuleId, TextureAspect, TextureCopy, TextureDesc, TextureDimension, TextureFormat,
    TextureId, TextureViewDesc, TextureViewId, ViewDimension,
};

use crate::Context;

/// What a snapshot holds (TS `SnapshotKind`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SnapshotKind {
    Float,
    Sint,
    Uint,
    Depth,
    Stencil,
}

/// The attachment a snapshot is taken of (TS `SnapshotSource` with the texture facts the TS reads off the
/// `GPUTexture`).
#[derive(Clone, Copy, Debug)]
pub struct SnapshotSource {
    pub texture: TextureId,
    pub format: TextureFormat,
    /// Level size of the attached image.
    pub width: u32,
    pub height: u32,
    /// Samples of the GPU texture.
    pub samples: u32,
    pub level: u32,
    pub layer: u32,
    /// 3D textures: the attached slice.
    pub depth_slice: Option<u32>,
    pub kind: SnapshotKind,
}

/// WGSL scalar type of a snapshot texture of `kind` (depth: f32, stencil: u32) (TS `snapshotScalar`).
pub fn snapshot_scalar(kind: SnapshotKind) -> &'static str {
    match kind {
        SnapshotKind::Sint => "i32",
        SnapshotKind::Uint | SnapshotKind::Stencil => "u32",
        _ => "f32",
    }
}

/// Format of the snapshot texture of a source (TS `FramebufferSnapshots.formatOf`).
pub fn snapshot_format(src: &SnapshotSource) -> TextureFormat {
    match src.kind {
        SnapshotKind::Depth => TextureFormat::R32Float,
        SnapshotKind::Stencil => TextureFormat::R8Uint,
        _ => src.format,
    }
}

/// The sample type a snapshot of `kind` is bound with (also in the draw's `fbfetch` bindings).
pub fn snapshot_sample_type(kind: SnapshotKind) -> SampleType {
    match kind {
        SnapshotKind::Depth => SampleType::Depth,
        SnapshotKind::Sint => SampleType::Sint,
        SnapshotKind::Uint | SnapshotKind::Stencil => SampleType::Uint,
        SnapshotKind::Float => SampleType::UnfilterableFloat,
    }
}

/// The WGSL of the snapshot pass of a source of `kind` and `samples` samples (TS template of `pipeline`).
pub fn snapshot_wgsl(kind: SnapshotKind, samples: u32) -> String {
    gl_shader::tag_wgsl!(
        "render pass that copies one attachment of the draw framebuffer (color, depth or stencil; every sample of \
         a multisampled one) into a snapshot texture, which fragment shaders using framebuffer fetch read instead \
         of the attachment they render into.",
        snapshot_wgsl_text(kind, samples)
    )
}

fn snapshot_wgsl_text(kind: SnapshotKind, samples: u32) -> String {
    let ms = samples > 1;
    let t = snapshot_scalar(kind);
    let tex_type = if kind == SnapshotKind::Depth {
        if ms { "texture_depth_multisampled_2d".to_string() } else { "texture_depth_2d".to_string() }
    } else if ms {
        format!("texture_multisampled_2d<{t}>")
    } else {
        format!("texture_2d<{t}>")
    };
    let load = format!("textureLoad(src, vec2<i32>(pos.xy), {})", if ms { "i32(si)" } else { "0" });
    let value = if kind == SnapshotKind::Depth { format!("vec4<f32>({load}, 0.0f, 0.0f, 1.0f)") } else { load };
    let sample_arg = if ms { ", @builtin(sample_index) si: u32" } else { "" };
    format!(
        "
@group(0) @binding(0) var src: {tex_type};
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
  let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4<f32>(xy * 2.0f - 1.0f, 0.0f, 1.0f);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>{sample_arg}) -> @location(0) vec4<{t}> {{
  return {value};
}}"
    )
}

#[derive(Clone, Copy, Debug)]
struct SnapPipeline {
    module: ShaderModuleId,
    bgl: BindGroupLayoutId,
    layout: PipelineLayoutId,
    pipeline: RenderPipelineId,
}

/// The temporaries and pipelines of the snapshots of a context.
#[derive(Default, Debug)]
pub struct Snapshots {
    temps: HashMap<String, TextureId>,
    pipelines: HashMap<String, SnapPipeline>,
}

impl Snapshots {
    /// Releases the GPU objects (the views are in the draw state's view cache).
    pub fn release(&mut self, adapter: &dyn gpu::GraphicsAdapter) -> Vec<TextureId> {
        for (_, p) in self.pipelines.drain() {
            adapter.release(Resource::RenderPipeline(p.pipeline));
            adapter.release(Resource::PipelineLayout(p.layout));
            adapter.release(Resource::BindGroupLayout(p.bgl));
            adapter.release(Resource::ShaderModule(p.module));
        }
        self.temps.drain().map(|(_, t)| t).collect()
    }
}

impl Context {
    fn snapshot_pipeline(&mut self, kind: SnapshotKind, format: TextureFormat, samples: u32) -> SnapPipeline {
        let key = format!("{}:{}:{samples}", snap_kind_name(kind), format.as_str());
        if let Some(p) = self.draw.redirect.snapshots.pipelines.get(&key) {
            return *p;
        }
        let adapter = self.adapter.clone();
        let module = adapter.create_shader_module(&ShaderModuleDesc { label: "framebuffer fetch snapshot".into(), wgsl: snapshot_wgsl(kind, samples) });
        let bgl = adapter.create_bind_group_layout(&BindGroupLayoutDesc {
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: shader_stage::FRAGMENT,
                ty: BindingType::Texture { sample_type: snapshot_sample_type(kind), view_dimension: ViewDimension::D2, multisampled: samples > 1 },
            }],
        });
        let layout = adapter.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![bgl] });
        let stage = |entry: &str| ProgrammableStage { module, entry_point: entry.into() };
        let pipeline = adapter.create_render_pipeline(&RenderPipelineDesc {
            label: "framebuffer fetch snapshot".into(),
            layout,
            vertex: stage("vs"),
            vertex_buffers: Vec::new(),
            fragment: Some(stage("fs")),
            targets: vec![Some(ColorTargetState { format, blend: None, write_mask: 0xF })],
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState { count: samples.max(1), ..MultisampleState::default() },
        });
        let p = SnapPipeline { module, bgl, layout, pipeline };
        self.draw.redirect.snapshots.pipelines.insert(key, p);
        p
    }

    /// A snapshot of `src` (the level / layer it is attached at; `layers` > 0: that many layers from it, a layered
    /// attachment), held in a temporary texture of the same size and sample count (`slot` keeps the snapshots of one
    /// draw apart). Ends the open pass (TS: the caller does, then records into the encoder). Returns the view (`2d`,
    /// or `2d-array` for layers) (TS `FramebufferSnapshots.take`).
    pub(crate) fn fb_snapshot(&mut self, src: &SnapshotSource, slot: &str, layers: u32) -> TextureViewId {
        let (w, h, samples) = (src.width.max(1), src.height.max(1), src.samples.max(1));
        let format = snapshot_format(src);
        let n = layers.max(1);
        let key = format!("{slot}:{}:{w}x{h}x{n}:{samples}", format.as_str());
        let tmp = match self.draw.redirect.snapshots.temps.get(&key) {
            Some(&t) => t,
            None => {
                let t = self.adapter.create_texture(&TextureDesc {
                    label: "framebuffer fetch snapshot",
                    size: Extent3d { width: w, height: h, depth_or_array_layers: n },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: TextureDimension::D2,
                    format,
                    usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST | texture_usage::RENDER_ATTACHMENT,
                    view_formats: Vec::new(),
                });
                self.draw.redirect.snapshots.temps.insert(key, t);
                t
            }
        };
        let out = self.raw_view(tmp, TextureViewDesc { dimension: Some(if layers > 0 { ViewDimension::D2Array } else { ViewDimension::D2 }), ..TextureViewDesc::default() });
        let color = matches!(src.kind, SnapshotKind::Float | SnapshotKind::Sint | SnapshotKind::Uint);
        if color && samples == 1 && (src.depth_slice.is_none() || layers == 0) {
            self.stream.command(Command::CopyTextureToTexture {
                src: TextureCopy { texture: src.texture, mip_level: src.level, origin: Origin3d { x: 0, y: 0, z: src.depth_slice.unwrap_or(src.layer) }, aspect: TextureAspect::All },
                dst: TextureCopy { texture: tmp, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                size: Extent3d { width: w, height: h, depth_or_array_layers: n },
            });
            return out;
        }
        let aspect = match src.kind {
            SnapshotKind::Depth => TextureAspect::DepthOnly,
            SnapshotKind::Stencil => TextureAspect::StencilOnly,
            _ => TextureAspect::All,
        };
        let p = self.snapshot_pipeline(src.kind, format, samples);
        let mut temps = Vec::new();
        for l in 0..n {
            let view = self.adapter.create_texture_view(
                src.texture,
                &TextureViewDesc {
                    dimension: Some(ViewDimension::D2),
                    base_mip_level: src.level,
                    mip_level_count: Some(1),
                    base_array_layer: src.layer + l,
                    array_layer_count: Some(1),
                    aspect,
                    ..TextureViewDesc::default()
                },
            );
            let dst = self.raw_view(tmp, TextureViewDesc { dimension: Some(ViewDimension::D2), base_array_layer: l, array_layer_count: Some(1), ..TextureViewDesc::default() });
            let group = self.adapter.create_bind_group(&gpu::BindGroupDesc {
                layout: p.bgl,
                entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::TextureView(view) }],
            });
            self.stream.begin_render_pass(RenderPassDesc {
                color: vec![Some(ColorAttachment { view: dst, resolve_target: None, depth_slice: None, load: LoadOp::Clear([0.0; 4]), store: true })],
                depth_stencil: None,
                occlusion_query_set: None,
            });
            self.stream.pass_command(Command::SetRenderPipeline(p.pipeline));
            self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
            self.stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
            self.end_pass();
            temps.push(Resource::TextureView(view));
            temps.push(Resource::BindGroup(group));
        }
        for r in temps {
            self.stream.release_after_submit(r);
        }
        out
    }
}

fn snap_kind_name(kind: SnapshotKind) -> &'static str {
    match kind {
        SnapshotKind::Float => "float",
        SnapshotKind::Sint => "sint",
        SnapshotKind::Uint => "uint",
        SnapshotKind::Depth => "depth",
        SnapshotKind::Stencil => "stencil",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_and_format() {
        assert_eq!(snapshot_scalar(SnapshotKind::Depth), "f32");
        assert_eq!(snapshot_scalar(SnapshotKind::Stencil), "u32");
        let s = SnapshotSource { texture: TextureId(1), format: TextureFormat::Depth32Float, width: 4, height: 4, samples: 1, level: 0, layer: 0, depth_slice: None, kind: SnapshotKind::Depth };
        assert_eq!(snapshot_format(&s), TextureFormat::R32Float);
        assert_eq!(snapshot_format(&SnapshotSource { kind: SnapshotKind::Stencil, ..s }), TextureFormat::R8Uint);
        assert_eq!(snapshot_format(&SnapshotSource { kind: SnapshotKind::Float, format: TextureFormat::Rgba8Unorm, ..s }), TextureFormat::Rgba8Unorm);
    }

    #[test]
    fn wgsl_text() {
        let w = snapshot_wgsl(SnapshotKind::Depth, 4);
        assert!(w.contains("var src: texture_depth_multisampled_2d;"));
        assert!(w.contains("return vec4<f32>(textureLoad(src, vec2<i32>(pos.xy), i32(si)), 0.0f, 0.0f, 1.0f);"));
        let w = snapshot_wgsl(SnapshotKind::Stencil, 1);
        assert!(w.contains("var src: texture_2d<u32>;"));
        assert!(w.contains("-> @location(0) vec4<u32> {\n  return textureLoad(src, vec2<i32>(pos.xy), 0);\n}"));
    }
}
