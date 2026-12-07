//! `GL_SCALED_RESOLVE_*_EXT` blits (EXT_framebuffer_multisample_blit_scaled): a multisample float source resolved
//! and scaled in one pass (`UtilityPipelines.scaledResolve`).

use gpu::{
    BindGroupEntry, BindingResource, ColorAttachment, ColorTargetState, LoadOp, MultisampleState, PrimitiveState,
    ProgrammableStage, RenderPassDesc, RenderPipelineDesc, RenderPipelineId, TextureFormat,
};

use super::blit::{BlitSource, BlitTarget, Geometry};
use super::{LayoutKey, ModuleKey, PipelineKey, SampleKind, Scalar, SrcMs};
use crate::Context;

/// The grid of samples of a pixel (columns, rows): 2: 2x1, 4: 2x2, 8: 2x4, 16: 4x4, 32: 8x4.
pub(crate) fn sample_grid(samples: u32) -> (u32, u32) {
    let xs = match samples {
        32 => 8,
        16 => 4,
        _ => 2,
    };
    (xs, (samples / xs).max(1))
}

impl Context {
    fn scaled_resolve_pipeline(&mut self, format: TextureFormat, mask: u8, samples: u32, layered: bool) -> RenderPipelineId {
        let pkey = PipelineKey::ScaledResolve { format, mask, samples, layered };
        if let Some(&p) = self.passes.render.get(&pkey) {
            return p;
        }
        let adapter = self.adapter.clone();
        let module = self.passes.module(adapter.as_ref(), &ModuleKey::ScaledResolve { samples, layered, out: Scalar::of_format(format) });
        let src = if layered { SrcMs::Layered } else { SrcMs::Native };
        let (_, layout) = self.passes.layout(adapter.as_ref(), LayoutKey::Blit(SampleKind::Unfilterable, src));
        let stage = |entry: &str| ProgrammableStage { module, entry_point: entry.into() };
        let p = adapter.create_render_pipeline(&RenderPipelineDesc {
            label: "Twilight scaled resolve".into(),
            layout,
            vertex: stage("vs"),
            vertex_buffers: Vec::new(),
            fragment: Some(stage("fs")),
            targets: vec![Some(ColorTargetState { format, blend: None, write_mask: u32::from(mask) })],
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
        });
        self.passes.render.insert(pkey, p);
        p
    }

    /// Resolves and scales `src_rect` of a multisample float source (`layered`: the sample layers of emulated
    /// storage, else a multisampled 2D view) with `samples` samples into `dst_rect` of a single-sample color
    /// target. The destination bilinearly filters the grid the samples of a pixel form (see [`sample_grid`]).
    /// The target's `color_mask` drops the hidden alpha of RGB formats. Rectangles and scissor as [`Context::blit`].
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_resolve(
        &mut self,
        src: &BlitSource,
        layered: bool,
        samples: u32,
        dst: &BlitTarget,
        src_rect: [f32; 4],
        dst_rect: [f32; 4],
        scissor: Option<[u32; 4]>,
    ) {
        let Some(g) = Geometry::new(src_rect, dst_rect, dst.width, dst.height) else { return };
        let Some(sc) = g.scissor(scissor) else { return };
        let (xs, ys) = sample_grid(samples);
        self.op_begin();
        let key_pipeline = self.scaled_resolve_pipeline(dst.format, dst.color_mask & 0xF, samples, layered);
        let adapter = self.adapter.clone();
        let src_kind = if layered { SrcMs::Layered } else { SrcMs::Native };
        let (bgl, _) = self.passes.layout(adapter.as_ref(), LayoutKey::Blit(SampleKind::Unfilterable, src_kind));
        // (The shader reads the sample grid from `extra.xy`: the slots of the fixed sample and the next one.)
        let data = g.uniform_ms(src.width, src.height, samples, xs, [ys as f32, 0.0, 0.0]);
        let ub = self.stage_uniform(&data);
        let group = self.temp_bind_group(
            bgl,
            vec![
                BindGroupEntry { binding: 0, resource: ub },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(src.view) },
            ],
        );
        self.stream.begin_render_pass(RenderPassDesc {
            color: vec![Some(ColorAttachment { view: dst.view, resolve_target: None, depth_slice: dst.depth_slice, load: LoadOp::Load, store: true })],
            depth_stencil: None,
            occlusion_query_set: None,
        });
        self.draw_fullscreen(key_pipeline, group, &g, sc);
        self.op_end();
    }
}
