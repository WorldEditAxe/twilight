//! Clear quads drawn inside an open render pass (`clearInPass`): masked clears of several targets at once.

use gpu::{
    buffer_usage, BindGroupEntry, BindingResource, ColorTargetState, Command, CompareFunction, MultisampleState,
    PrimitiveState, ProgrammableStage, RenderPipelineDesc, RenderPipelineId, Resource, StencilFaceState, StencilOperation,
    TextureFormat,
};

use super::blit::depth_state;
use super::{f32_bytes, u32_bytes, LayoutKey, ModuleKey, PipelineKey, Scalar};
use crate::Context;

/// How many distinct clear values keep a parameter buffer and bind group (later ones get per-clear buffers).
const CACHED_CLEAR_VALUES: usize = 64;

/// The attachments of the render pass a clear quad is drawn in.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ClearTargets {
    /// Per color attachment slot: format and color write mask (bit 0 red ... bit 3 alpha); `None`: no attachment
    /// (or not cleared).
    pub colors: Vec<Option<(TextureFormat, u8)>>,
    /// The format of the depth / stencil attachment.
    pub depth_format: Option<TextureFormat>,
    /// Stencil write mask (the low 8 bits).
    pub stencil_write_mask: u32,
    /// Sample count of the attachments.
    pub samples: u32,
}

/// What a clear quad writes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ClearValues {
    /// Written to float slots.
    pub color: [f32; 4],
    /// Written to integer slots (signed values as their two's complement bits).
    pub icolor: [u32; 4],
    /// Cleared depth (`None`: depth is not cleared).
    pub depth: Option<f32>,
    /// Cleared stencil value (`None`: stencil is not cleared).
    pub stencil: Option<u32>,
}

/// What a clear pipeline depends on.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct ClearPipelineKey {
    targets: ClearTargets,
    clear_depth: bool,
    clear_stencil: bool,
}

impl Context {
    fn clear_pipeline(&mut self, key: &ClearPipelineKey) -> RenderPipelineId {
        let pkey = PipelineKey::Clear(key.clone());
        if let Some(&p) = self.passes.render.get(&pkey) {
            return p;
        }
        let adapter = self.adapter.clone();
        let slots: Vec<Option<Scalar>> = key.targets.colors.iter().map(|c| c.map(|(f, _)| Scalar::of_format(f))).collect();
        let module = self.passes.module(adapter.as_ref(), &ModuleKey::Clear(slots));
        let (_, layout) = self.passes.layout(adapter.as_ref(), LayoutKey::Clear);
        let stage = |entry: &str| ProgrammableStage { module, entry_point: entry.into() };
        let face = if key.clear_stencil {
            StencilFaceState {
                compare: CompareFunction::Always,
                fail_op: StencilOperation::Keep,
                depth_fail_op: StencilOperation::Keep,
                pass_op: StencilOperation::Replace,
            }
        } else {
            StencilFaceState::default()
        };
        let mask = if key.clear_stencil { key.targets.stencil_write_mask & 0xFF } else { 0 };
        let p = adapter.create_render_pipeline(&RenderPipelineDesc {
            label: "Twilight clear".into(),
            layout,
            vertex: stage("vs"),
            vertex_buffers: Vec::new(),
            fragment: Some(stage("fs")),
            targets: key
                .targets
                .colors
                .iter()
                .map(|c| c.map(|(format, m)| ColorTargetState { format, blend: None, write_mask: u32::from(m & 0xF) }))
                .collect(),
            primitive: PrimitiveState::default(),
            depth_stencil: key.targets.depth_format.map(|f| depth_state(f, key.clear_depth, mask, face)),
            multisample: MultisampleState { count: key.targets.samples.max(1), ..MultisampleState::default() },
        });
        self.passes.render.insert(pkey, p);
        p
    }

    /// Draws a fullscreen clear quad in the open render pass (the pass's current scissor applies; start the pass
    /// first with attachments that match `targets`). The quad writes `values.color` / `values.icolor` to every
    /// color slot of `targets` through its write mask, `values.depth` as the fragment depth and `values.stencil`
    /// through the stencil write mask. The viewport is left as the pass has it: callers cover the target with it
    /// (the quad covers the viewport).
    pub fn clear_in_pass(&mut self, targets: &ClearTargets, values: &ClearValues) {
        let key = ClearPipelineKey {
            targets: targets.clone(),
            clear_depth: values.depth.is_some() && targets.depth_format.is_some_and(|f| f.has_depth()),
            clear_stencil: values.stencil.is_some() && targets.depth_format.is_some_and(|f| f.has_stencil()),
        };
        let pipeline = self.clear_pipeline(&key);
        let adapter = self.adapter.clone();
        let (bgl, _) = self.passes.layout(adapter.as_ref(), LayoutKey::Clear);
        // The parameters go to a buffer of their own, not the upload arena: a full arena would submit and end the
        // pass this quad is drawn in. Repeated values reuse their cached group.
        let mut data = f32_bytes(&values.color);
        data.extend(u32_bytes(&values.icolor));
        data.extend(f32_bytes(&[values.depth.unwrap_or(0.0), 0.0, 0.0, 0.0]));
        let mut bits = [0u32; 12];
        for (b, c) in bits.iter_mut().zip(data.chunks_exact(4)) {
            *b = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        let group = if let Some(&g) = self.passes.clear_params.get(&bits) {
            g
        } else {
            let cached = self.passes.clear_params.len() < CACHED_CLEAR_VALUES;
            let buffer = if cached {
                adapter.create_buffer(&gpu::BufferDesc {
                    label: "Twilight clear parameters",
                    size: data.len() as u64,
                    usage: buffer_usage::UNIFORM | buffer_usage::COPY_DST,
                })
            } else {
                self.stream.temp_buffer("Twilight clear parameters", data.len() as u64, buffer_usage::UNIFORM | buffer_usage::COPY_DST)
            };
            adapter.write_buffer(buffer, 0, &data);
            let group = adapter.create_bind_group(&gpu::BindGroupDesc {
                layout: bgl,
                entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer, offset: 0, size: Some(48) } }],
            });
            if cached {
                self.passes.clear_params.insert(bits, group);
            } else {
                // The pass is open, so the list is not empty: the group survives until the submit.
                self.stream.release_after_submit(Resource::BindGroup(group));
            }
            group
        };
        self.stream.pass_command(Command::SetRenderPipeline(pipeline));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        if key.clear_stencil {
            self.stream.pass_command(Command::SetStencilReference(values.stencil.unwrap_or(0) & 0xFF));
        }
        self.stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    }
}
