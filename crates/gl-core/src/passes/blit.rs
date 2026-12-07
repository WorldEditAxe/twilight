//! Color / depth blits and the stencil blit (`UtilityPipelines.blit` and `blitStencil`).

use gpu::{
    BindGroupEntry, BindingResource, ColorAttachment, ColorTargetState, Command, CompareFunction, DepthStencilAttachment,
    DepthStencilState, LoadOp, MultisampleState, PrimitiveState, ProgrammableStage, RenderPassDesc, RenderPipelineDesc,
    RenderPipelineId, StencilFaceState, StencilOperation, TextureFormat, TextureViewId,
};

use super::{f32_bytes, BlitShaderKey, LayoutKey, ModuleKey, PipelineKey, SampleKind, SampleSel, Scalar, SrcMs, Swizzle};
use crate::Context;

/// The source of a blit.
#[derive(Clone, Copy, Debug)]
pub struct BlitSource {
    /// A single-level, single-layer 2D view (a stencil blit needs a stencil-only view, a depth blit a depth view).
    pub view: TextureViewId,
    pub kind: SampleKind,
    /// Size of the source image in texels.
    pub width: u32,
    pub height: u32,
    /// glBlitFramebuffer semantics: destination pixels whose center maps outside the source image are left
    /// untouched (instead of being clamped to the edge).
    pub clip_to_source: bool,
}

impl BlitSource {
    /// A source without clipping.
    pub fn new(view: TextureViewId, kind: SampleKind, width: u32, height: u32) -> Self {
        BlitSource { view, kind, width, height, clip_to_source: false }
    }
}

/// The target of a blit.
#[derive(Clone, Copy, Debug)]
pub struct BlitTarget {
    /// A single-level, single-layer 2D view (a 3D view with `depth_slice` for 3D color targets); depth / stencil
    /// targets use a view of all aspects.
    pub view: TextureViewId,
    pub format: TextureFormat,
    pub width: u32,
    pub height: u32,
    /// A depth target: the sampled value is written as `frag_depth`.
    pub depth: bool,
    /// The slice of a 3D color view.
    pub depth_slice: Option<u32>,
    /// Color write mask (bit 0 red ... bit 3 alpha); RGB formats stored with an alpha channel leave alpha out.
    pub color_mask: u8,
    /// Source component written to each target channel.
    pub swizzle: Swizzle,
}

impl BlitTarget {
    /// A color target written in every channel.
    pub fn color(view: TextureViewId, format: TextureFormat, width: u32, height: u32) -> Self {
        BlitTarget { view, format, width, height, depth: false, depth_slice: None, color_mask: 0xF, swizzle: Swizzle::IDENTITY }
    }

    /// A depth target (or the depth / stencil target of a stencil blit).
    pub fn depth(view: TextureViewId, format: TextureFormat, width: u32, height: u32) -> Self {
        BlitTarget { depth: true, ..BlitTarget::color(view, format, width, height) }
    }
}

/// The multisample side of a blit: how the source is read and what the target is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MsBlit {
    /// The source is a multisampled texture, the sample layers of emulated storage, or single-sample.
    pub src: SrcMs,
    /// Which sample is read (see [`SampleSel`]).
    pub sel: SampleSel,
    /// The sample read by [`SampleSel::Fixed`].
    pub sample: u32,
    /// Samples of the source (the divisor of a resolve).
    pub samples: u32,
    /// Sample count of the target texture (above 1: the pass renders to a multisampled target, writing every
    /// sample with the same value, or sample i from sample i for [`SampleSel::PerSample`]).
    pub dst_samples: u32,
}

impl Default for MsBlit {
    fn default() -> Self {
        MsBlit { src: SrcMs::Single, sel: SampleSel::Resolve, sample: 0, samples: 1, dst_samples: 1 }
    }
}

impl MsBlit {
    /// The source kind as the shader sees it: float color of a multisample source is loaded, never filtered.
    fn kind(&self, kind: SampleKind) -> SampleKind {
        if self.src != SrcMs::Single && kind == SampleKind::Float {
            SampleKind::Unfilterable
        } else {
            kind
        }
    }

    /// The sample selection with the cases that cannot occur folded away (they would only multiply pipelines).
    fn sel(&self) -> SampleSel {
        if self.src == SrcMs::Single || (self.sel == SampleSel::PerSample && self.dst_samples <= 1) {
            SampleSel::Resolve
        } else {
            self.sel
        }
    }
}

/// The part of the destination a blit covers and the matching source rectangle.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Geometry {
    /// Destination region (x0, y0, x1, y1), clipped to the target.
    pub region: [f32; 4],
    /// Source rectangle (x, y, w, h) covering exactly the region.
    pub rect: [f32; 4],
}

impl Geometry {
    /// Normalizes a flipped destination (moving the flip to the source), clips it to the target and adjusts the
    /// source proportionally. `None`: nothing to draw.
    pub(super) fn new(src_rect: [f32; 4], dst_rect: [f32; 4], dst_w: u32, dst_h: u32) -> Option<Geometry> {
        let (mut dx, mut dy, mut dw, mut dh) = (dst_rect[0], dst_rect[1], dst_rect[2] - dst_rect[0], dst_rect[3] - dst_rect[1]);
        let (mut sx, mut sy, mut sw, mut sh) = (src_rect[0], src_rect[1], src_rect[2] - src_rect[0], src_rect[3] - src_rect[1]);
        if dw < 0.0 {
            dx += dw;
            dw = -dw;
            sx += sw;
            sw = -sw;
        }
        if dh < 0.0 {
            dy += dh;
            dh = -dh;
            sy += sh;
            sh = -sh;
        }
        let (x0, y0) = (dx.max(0.0), dy.max(0.0));
        let (x1, y1) = ((dx + dw).min(dst_w as f32), (dy + dh).min(dst_h as f32));
        if x1 <= x0 || y1 <= y0 || dw == 0.0 || dh == 0.0 {
            return None;
        }
        let (fx, fy) = (sw / dw, sh / dh);
        Some(Geometry {
            region: [x0, y0, x1, y1],
            rect: [sx + (x0 - dx) * fx, sy + (y0 - dy) * fy, (x1 - x0) * fx, (y1 - y0) * fy],
        })
    }

    /// The uniform block of the blit shaders.
    pub(super) fn uniform(&self, src_w: u32, src_h: u32) -> Vec<u8> {
        self.uniform_ms(src_w, src_h, 1, 0, [0.0; 3])
    }

    /// The uniform block with the source sample count and the fixed sample (and extra values after it).
    pub(super) fn uniform_ms(&self, src_w: u32, src_h: u32, samples: u32, sample: u32, extra: [f32; 3]) -> Vec<u8> {
        let [x0, y0, x1, y1] = self.region;
        f32_bytes(&[
            self.rect[0], self.rect[1], self.rect[2], self.rect[3],
            src_w as f32, src_h as f32, 0.0, samples as f32,
            x0, y0, x1 - x0, y1 - y0,
            sample as f32, extra[0], extra[1], extra[2],
        ])
    }

    /// The scissor rectangle (x, y, w, h): the region, intersected with `scissor` (x, y, w, h) when given.
    /// `None`: the intersection is empty.
    pub(super) fn scissor(&self, scissor: Option<[u32; 4]>) -> Option<[u32; 4]> {
        let [mut x0, mut y0, mut x1, mut y1] = self.region;
        if let Some([sx, sy, sw, sh]) = scissor {
            x0 = x0.max(sx as f32);
            y0 = y0.max(sy as f32);
            x1 = x1.min(sx as f32 + sw as f32);
            y1 = y1.min(sy as f32 + sh as f32);
            if x1 <= x0 || y1 <= y0 {
                return None;
            }
        }
        Some([x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32])
    }

    pub(super) fn viewport(&self) -> Command {
        let [x0, y0, x1, y1] = self.region;
        Command::SetViewport { x: x0, y: y0, width: x1 - x0, height: y1 - y0, min_depth: 0.0, max_depth: 1.0 }
    }
}

impl Context {
    fn blit_pipeline(&mut self, key: BlitShaderKey, format: TextureFormat, mask: u8, dst_samples: u32) -> RenderPipelineId {
        let pkey = PipelineKey::Blit { shader: key, format, mask, dst_samples };
        if let Some(&p) = self.passes.render.get(&pkey) {
            return p;
        }
        let adapter = self.adapter.clone();
        let module = self.passes.module(adapter.as_ref(), &ModuleKey::Blit(key));
        let (_, layout) = self.passes.layout(adapter.as_ref(), LayoutKey::Blit(key.kind, key.src));
        let stage = |entry: &str| ProgrammableStage { module, entry_point: entry.into() };
        let p = adapter.create_render_pipeline(&RenderPipelineDesc {
            label: "Twilight blit".into(),
            layout,
            vertex: stage("vs"),
            vertex_buffers: Vec::new(),
            fragment: Some(stage("fs")),
            targets: if key.depth {
                Vec::new()
            } else {
                vec![Some(ColorTargetState { format, blend: None, write_mask: u32::from(mask) })]
            },
            primitive: PrimitiveState::default(),
            depth_stencil: key.depth.then(|| depth_state(format, true, 0, StencilFaceState::default())),
            multisample: MultisampleState { count: dst_samples.max(1), ..MultisampleState::default() },
        });
        self.passes.render.insert(pkey, p);
        p
    }

    /// Copies `src_rect` of the source into `dst_rect` of the target (`[x0, y0, x1, y1]`; flipped and scaled
    /// rectangles allowed) in a render pass of its own. `linear` filters bilinearly (nearest otherwise); a depth
    /// target writes the sampled value as `frag_depth` (all other target channels and the stencil aspect are
    /// kept). `scissor` is `[x, y, width, height]` in target texels.
    pub fn blit(
        &mut self,
        src: &BlitSource,
        dst: &BlitTarget,
        src_rect: [f32; 4],
        dst_rect: [f32; 4],
        linear: bool,
        scissor: Option<[u32; 4]>,
    ) {
        self.blit_ms(src, MsBlit::default(), dst, src_rect, dst_rect, linear, scissor);
    }

    /// [`Context::blit`] with a multisample source and / or target (`ms`). `src.view` is then a 2D multisampled
    /// view ([`SrcMs::Native`]) or a 2D-array view with one layer per sample ([`SrcMs::Layered`], emulated
    /// storage); a multisample target is rendered to in a pass with its sample count.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_ms(
        &mut self,
        src: &BlitSource,
        ms: MsBlit,
        dst: &BlitTarget,
        src_rect: [f32; 4],
        dst_rect: [f32; 4],
        linear: bool,
        scissor: Option<[u32; 4]>,
    ) {
        let Some(g) = Geometry::new(src_rect, dst_rect, dst.width, dst.height) else { return };
        let Some(sc) = g.scissor(scissor) else { return };
        let kind = ms.kind(src.kind);
        let multi = ms.src != SrcMs::Single;
        let key = BlitShaderKey {
            kind,
            out: if dst.depth { Scalar::F32 } else { Scalar::of_format(dst.format) },
            depth: dst.depth,
            // The sampler decides for filterable color; only the hand-written filters need the flag (a multisample
            // source is never filtered).
            linear: linear && !multi && matches!(kind, SampleKind::Unfilterable | SampleKind::Depth),
            clip: src.clip_to_source,
            swizzle: if dst.depth { Swizzle::IDENTITY } else { dst.swizzle },
            src: ms.src,
            sel: ms.sel(),
        };
        let mask = if dst.depth { 0xF } else { dst.color_mask & 0xF };
        self.op_begin();
        let pipeline = self.blit_pipeline(key, dst.format, mask, ms.dst_samples);
        let adapter = self.adapter.clone();
        let (bgl, _) = self.passes.layout(adapter.as_ref(), LayoutKey::Blit(kind, ms.src));
        let ub = {
            let data = g.uniform_ms(src.width, src.height, ms.samples.max(1), ms.sample, [0.0; 3]);
            self.stage_uniform(&data)
        };
        let mut entries = vec![
            BindGroupEntry { binding: 0, resource: ub },
            BindGroupEntry { binding: 1, resource: BindingResource::TextureView(src.view) },
        ];
        if kind == SampleKind::Float && ms.src == SrcMs::Single {
            let s = self.passes.sampler(adapter.as_ref(), linear);
            entries.push(BindGroupEntry { binding: 2, resource: BindingResource::Sampler(s) });
        }
        let group = self.temp_bind_group(bgl, entries);
        let desc = if dst.depth {
            RenderPassDesc {
                color: Vec::new(),
                depth_stencil: Some(DepthStencilAttachment::new(dst.view, dst.format, None, None)),
                occlusion_query_set: None,
            }
        } else {
            RenderPassDesc {
                color: vec![Some(ColorAttachment {
                    view: dst.view,
                    resolve_target: None,
                    depth_slice: dst.depth_slice,
                    load: LoadOp::Load,
                    store: true,
                })],
                depth_stencil: None,
                occlusion_query_set: None,
            }
        };
        self.stream.begin_render_pass(desc);
        self.draw_fullscreen(pipeline, group, &g, sc);
        self.op_end();
    }

    /// Sets pipeline, bind group, viewport and scissor and draws the fullscreen triangle in the open pass.
    pub(super) fn draw_fullscreen(&mut self, pipeline: RenderPipelineId, group: gpu::BindGroupId, g: &Geometry, sc: [u32; 4]) {
        self.stream.pass_command(Command::SetRenderPipeline(pipeline));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        self.stream.pass_command(g.viewport());
        self.stream.pass_command(Command::SetScissorRect { x: sc[0], y: sc[1], width: sc[2], height: sc[3] });
        self.stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    }

    fn stencil_blit_pipeline(&mut self, format: TextureFormat, bit: i8, clip: bool, ms: MsBlit) -> RenderPipelineId {
        let (src, sel) = (ms.src, ms.sel());
        let pkey = PipelineKey::StencilBlit { format, bit, clip, src, sel, dst_samples: ms.dst_samples };
        if let Some(&p) = self.passes.render.get(&pkey) {
            return p;
        }
        let adapter = self.adapter.clone();
        let module = self.passes.module(adapter.as_ref(), &ModuleKey::StencilBlit { bit, clip, src, sel });
        let (_, layout) = self.passes.layout(adapter.as_ref(), LayoutKey::Blit(SampleKind::Uint, src));
        let stage = |entry: &str| ProgrammableStage { module, entry_point: entry.into() };
        let face = StencilFaceState {
            compare: CompareFunction::Always,
            fail_op: StencilOperation::Keep,
            depth_fail_op: StencilOperation::Keep,
            pass_op: if bit < 0 { StencilOperation::Zero } else { StencilOperation::Replace },
        };
        let p = adapter.create_render_pipeline(&RenderPipelineDesc {
            label: "Twilight stencil blit".into(),
            layout,
            vertex: stage("vs"),
            vertex_buffers: Vec::new(),
            fragment: Some(stage("fs")),
            targets: Vec::new(),
            primitive: PrimitiveState::default(),
            depth_stencil: Some(depth_state(format, false, if bit < 0 { 0xFF } else { 1 << bit }, face)),
            multisample: MultisampleState { count: ms.dst_samples.max(1), ..MultisampleState::default() },
        });
        self.passes.render.insert(pkey, p);
        p
    }

    /// Stencil blit (nearest): shaders cannot export stencil values, so the region is cleared and then each of
    /// the 8 bits is set by a draw that discards fragments whose source stencil bit is 0 (the TS approach).
    /// `src.view` must be a stencil-only (or `Uint` r8) view, `dst.view` a view of all aspects of a depth /
    /// stencil texture; depth is kept. Rectangles and scissor as [`Context::blit`].
    pub fn blit_stencil(
        &mut self,
        src: &BlitSource,
        dst: &BlitTarget,
        src_rect: [f32; 4],
        dst_rect: [f32; 4],
        scissor: Option<[u32; 4]>,
    ) {
        self.blit_stencil_ms(src, MsBlit::default(), dst, src_rect, dst_rect, scissor);
    }

    /// [`Context::blit_stencil`] with a multisample source and / or target (see [`Context::blit_ms`]).
    pub fn blit_stencil_ms(
        &mut self,
        src: &BlitSource,
        ms: MsBlit,
        dst: &BlitTarget,
        src_rect: [f32; 4],
        dst_rect: [f32; 4],
        scissor: Option<[u32; 4]>,
    ) {
        let Some(g) = Geometry::new(src_rect, dst_rect, dst.width, dst.height) else { return };
        let Some(sc) = g.scissor(scissor) else { return };
        self.op_begin();
        let adapter = self.adapter.clone();
        let (bgl, _) = self.passes.layout(adapter.as_ref(), LayoutKey::Blit(SampleKind::Uint, ms.src));
        let ub = {
            let data = g.uniform_ms(src.width, src.height, ms.samples.max(1), ms.sample, [0.0; 3]);
            self.stage_uniform(&data)
        };
        let group = self.temp_bind_group(
            bgl,
            vec![
                BindGroupEntry { binding: 0, resource: ub },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(src.view) },
            ],
        );
        let pipelines: Vec<(i8, RenderPipelineId)> =
            (-1..8).map(|bit| (bit, self.stencil_blit_pipeline(dst.format, bit, src.clip_to_source, ms))).collect();
        self.stream.begin_render_pass(RenderPassDesc {
            color: Vec::new(),
            depth_stencil: Some(DepthStencilAttachment::new(dst.view, dst.format, None, None)),
            occlusion_query_set: None,
        });
        self.stream.pass_command(g.viewport());
        self.stream.pass_command(Command::SetScissorRect { x: sc[0], y: sc[1], width: sc[2], height: sc[3] });
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        for (bit, pipeline) in pipelines {
            self.stream.pass_command(Command::SetRenderPipeline(pipeline));
            self.stream.pass_command(Command::SetStencilReference(if bit < 0 { 0 } else { 0xFF }));
            self.stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        }
        self.op_end();
    }
}

/// A depth / stencil state that always passes.
pub(super) fn depth_state(format: TextureFormat, depth_write: bool, stencil_write_mask: u32, face: StencilFaceState) -> DepthStencilState {
    DepthStencilState {
        format,
        depth_write_enabled: depth_write,
        depth_compare: CompareFunction::Always,
        stencil_front: face,
        stencil_back: face,
        stencil_read_mask: 0xFF,
        stencil_write_mask,
        depth_bias: 0,
        depth_bias_slope_scale: 0.0,
        depth_bias_clamp: 0.0,
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::Geometry;

    #[test]
    fn identity_and_clip() {
        let g = Geometry::new([0.0, 0.0, 8.0, 8.0], [0.0, 0.0, 8.0, 8.0], 8, 8).unwrap();
        assert_eq!(g.region, [0.0, 0.0, 8.0, 8.0]);
        assert_eq!(g.rect, [0.0, 0.0, 8.0, 8.0]);
        // Destination clipped on the left: the source advances proportionally (2x magnification).
        let g = Geometry::new([0.0, 0.0, 4.0, 4.0], [-4.0, 0.0, 4.0, 8.0], 8, 8).unwrap();
        assert_eq!(g.region, [0.0, 0.0, 4.0, 8.0]);
        assert_eq!(g.rect, [2.0, 0.0, 2.0, 4.0]);
        assert!(Geometry::new([0.0, 0.0, 4.0, 4.0], [8.0, 0.0, 12.0, 4.0], 8, 8).is_none());
        assert!(Geometry::new([0.0, 0.0, 4.0, 4.0], [2.0, 2.0, 2.0, 4.0], 8, 8).is_none());
    }

    #[test]
    fn flipped_rectangles_move_the_flip_to_the_source() {
        // Flipped destination in x: the source is read backwards.
        let g = Geometry::new([0.0, 0.0, 4.0, 4.0], [4.0, 0.0, 0.0, 4.0], 8, 8).unwrap();
        assert_eq!(g.region, [0.0, 0.0, 4.0, 4.0]);
        assert_eq!(g.rect, [4.0, 0.0, -4.0, 4.0]);
        // Flipped source in y.
        let g = Geometry::new([0.0, 4.0, 4.0, 0.0], [0.0, 0.0, 4.0, 4.0], 8, 8).unwrap();
        assert_eq!(g.rect, [0.0, 4.0, 4.0, -4.0]);
    }

    #[test]
    fn scissor_intersects() {
        let g = Geometry::new([0.0, 0.0, 8.0, 8.0], [0.0, 0.0, 8.0, 8.0], 8, 8).unwrap();
        assert_eq!(g.scissor(None), Some([0, 0, 8, 8]));
        assert_eq!(g.scissor(Some([2, 3, 100, 2])), Some([2, 3, 6, 2]));
        assert_eq!(g.scissor(Some([8, 0, 4, 4])), None);
    }
}
