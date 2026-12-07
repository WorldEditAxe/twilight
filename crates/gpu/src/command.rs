//! Recorded GPU work: a [`CommandList`] is what one `submit` executes.

use crate::{
    BindGroupId, BufferId, ComputePipelineId, Extent3d, IndexFormat, Origin3d, QuerySetId, RenderPipelineId,
    TextureAspect, TextureFormat, TextureId, TextureViewId,
};

/// What an attachment starts a render pass with.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum LoadOp<T> {
    /// Keep the contents.
    Load,
    /// Clear to the value.
    Clear(T),
}

/// A color attachment of a render pass.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ColorAttachment {
    pub view: TextureViewId,
    pub resolve_target: Option<TextureViewId>,
    /// The slice of a 3D view.
    pub depth_slice: Option<u32>,
    pub load: LoadOp<[f64; 4]>,
    /// Store the results (else discard).
    pub store: bool,
}

/// The depth / stencil attachment of a render pass. An aspect that is `None` is read-only.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DepthStencilAttachment {
    pub view: TextureViewId,
    /// Load op and store of the depth aspect (`None`: no depth aspect or read-only).
    pub depth: Option<(LoadOp<f32>, bool)>,
    /// Load op and store of the stencil aspect (`None`: no stencil aspect or read-only).
    pub stencil: Option<(LoadOp<u32>, bool)>,
    pub depth_read_only: bool,
    pub stencil_read_only: bool,
}

impl DepthStencilAttachment {
    /// The attachment of `view` (a view of a `format` texture) as the engine uses it: each aspect the format has is
    /// cleared with the given load op (`None`: loaded) and stored; aspects the format lacks are absent; never
    /// read-only. Keeping both aspects writable makes every pass on the same view merge-compatible (a pass that
    /// clears only stencil and one that draws with depth are the same targets).
    pub fn new(view: TextureViewId, format: TextureFormat, depth: Option<LoadOp<f32>>, stencil: Option<LoadOp<u32>>) -> Self {
        DepthStencilAttachment {
            view,
            depth: format.has_depth().then(|| (depth.unwrap_or(LoadOp::Load), true)),
            stencil: format.has_stencil().then(|| (stencil.unwrap_or(LoadOp::Load), true)),
            depth_read_only: false,
            stencil_read_only: false,
        }
    }
}

/// A `GPURenderPassDescriptor`.
#[derive(Clone, PartialEq, Debug)]
pub struct RenderPassDesc {
    pub color: Vec<Option<ColorAttachment>>,
    pub depth_stencil: Option<DepthStencilAttachment>,
    /// The query set `BeginOcclusionQuery` indexes into (`occlusionQuerySet`).
    pub occlusion_query_set: Option<QuerySetId>,
}

impl RenderPassDesc {
    /// Whether any attachment is cleared.
    pub fn clears(&self) -> bool {
        self.color.iter().flatten().any(|c| matches!(c.load, LoadOp::Clear(_)))
            || self.depth_stencil.is_some_and(|d| {
                matches!(d.depth, Some((LoadOp::Clear(_), _))) || matches!(d.stencil, Some((LoadOp::Clear(_), _)))
            })
    }

    /// Whether `other` renders to the same attachments and occlusion query set (only load ops may differ).
    pub fn same_targets(&self, other: &RenderPassDesc) -> bool {
        self.occlusion_query_set == other.occlusion_query_set
            && self.color.len() == other.color.len()
            && self.color.iter().zip(&other.color).all(|(a, b)| match (a, b) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.view == b.view && a.resolve_target == b.resolve_target && a.depth_slice == b.depth_slice
                }
                _ => false,
            })
            && match (&self.depth_stencil, &other.depth_stencil) {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.view == b.view
                        && a.depth_read_only == b.depth_read_only
                        && a.stencil_read_only == b.stencil_read_only
                }
                _ => false,
            }
    }

    /// Takes over the clears of `other` (same targets): its `Clear` load ops replace this pass's.
    pub fn merge_clears(&mut self, other: &RenderPassDesc) {
        for (a, b) in self.color.iter_mut().zip(&other.color) {
            if let (Some(a), Some(b)) = (a, b) {
                if let LoadOp::Clear(_) = b.load {
                    a.load = b.load;
                }
            }
        }
        if let (Some(a), Some(b)) = (&mut self.depth_stencil, &other.depth_stencil) {
            if let (Some(da), Some((op @ LoadOp::Clear(_), _))) = (&mut a.depth, b.depth) {
                da.0 = op;
            }
            if let (Some(sa), Some((op @ LoadOp::Clear(_), _))) = (&mut a.stencil, b.stencil) {
                sa.0 = op;
            }
        }
    }
}

/// A buffer region of a texel copy.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BufferCopy {
    pub buffer: BufferId,
    pub offset: u64,
    /// Multiple of 256.
    pub bytes_per_row: u32,
    pub rows_per_image: u32,
}

/// A texture region of a texel copy.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TextureCopy {
    pub texture: TextureId,
    pub mip_level: u32,
    pub origin: Origin3d,
    pub aspect: TextureAspect,
}

/// One recorded command. Pass commands are only valid between the matching `Begin*Pass` / `End*Pass`.
#[derive(Clone, PartialEq, Debug)]
pub enum Command {
    BeginRenderPass(RenderPassDesc),
    EndRenderPass,
    BeginComputePass,
    EndComputePass,
    SetRenderPipeline(RenderPipelineId),
    SetComputePipeline(ComputePipelineId),
    /// In a render or compute pass.
    SetBindGroup { index: u32, group: BindGroupId, dynamic_offsets: Vec<u32> },
    SetViewport { x: f32, y: f32, width: f32, height: f32, min_depth: f32, max_depth: f32 },
    SetScissorRect { x: u32, y: u32, width: u32, height: u32 },
    SetStencilReference(u32),
    SetBlendConstant([f64; 4]),
    SetVertexBuffer { slot: u32, buffer: BufferId, offset: u64, size: Option<u64> },
    SetIndexBuffer { buffer: BufferId, format: IndexFormat, offset: u64, size: Option<u64> },
    Draw { vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32 },
    DrawIndexed { index_count: u32, instance_count: u32, first_index: u32, base_vertex: i32, first_instance: u32 },
    Dispatch { x: u32, y: u32, z: u32 },
    /// `drawIndirect`: 4 `u32`s (vertex count, instance count, first vertex, first instance) at `offset` of a buffer
    /// with INDIRECT usage.
    DrawIndirect { buffer: BufferId, offset: u64 },
    /// `drawIndexedIndirect`: 5 words (index count, instance count, first index, base vertex, first instance).
    DrawIndexedIndirect { buffer: BufferId, offset: u64 },
    /// `dispatchWorkgroupsIndirect`: 3 `u32`s, in a compute pass.
    DispatchIndirect { buffer: BufferId, offset: u64 },
    /// In a render pass whose descriptor has an occlusion query set; each index can be begun once per pass.
    BeginOcclusionQuery(u32),
    EndOcclusionQuery,
    /// `resolveQuerySet`, outside passes: writes `count` 8-byte results from query `first` at `dst_offset` (a
    /// multiple of 256) of a buffer with QUERY_RESOLVE usage.
    ResolveQuerySet { set: QuerySetId, first: u32, count: u32, dst: BufferId, dst_offset: u64 },
    /// Writes the GPU clock (nanoseconds) into query `index` of a timestamp query set, outside passes (the `timestamp-query`
    /// feature). WebGPU has no timestamp command outside passes: a backend makes an empty compute pass that writes the
    /// timestamp at its beginning.
    WriteTimestamp { set: QuerySetId, index: u32 },
    CopyBufferToBuffer { src: BufferId, src_offset: u64, dst: BufferId, dst_offset: u64, size: u64 },
    CopyBufferToTexture { src: BufferCopy, dst: TextureCopy, size: Extent3d },
    CopyTextureToBuffer { src: TextureCopy, dst: BufferCopy, size: Extent3d },
    CopyTextureToTexture { src: TextureCopy, dst: TextureCopy, size: Extent3d },
    ClearBuffer { buffer: BufferId, offset: u64, size: Option<u64> },
}

/// A queue write that precedes the commands of a submission (`queue.writeBuffer`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BufferWrite {
    pub buffer: BufferId,
    pub offset: u64,
    pub data: Vec<u8>,
}

/// The work of one submission: queue writes first, then the commands, in one command buffer.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct CommandList {
    pub writes: Vec<BufferWrite>,
    pub commands: Vec<Command>,
}

impl CommandList {
    /// Whether there is nothing to submit.
    pub fn is_empty(&self) -> bool {
        self.writes.is_empty() && self.commands.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn color(view: u32, load: LoadOp<[f64; 4]>) -> RenderPassDesc {
        RenderPassDesc {
            color: vec![Some(ColorAttachment {
                view: TextureViewId(view),
                resolve_target: None,
                depth_slice: None,
                load,
                store: true,
            })],
            depth_stencil: None,
            occlusion_query_set: None,
        }
    }

    #[test]
    fn depth_stencil_attachment_follows_the_format() {
        let a = DepthStencilAttachment::new(TextureViewId(3), TextureFormat::Depth24PlusStencil8, None, Some(LoadOp::Clear(7)));
        assert_eq!(a.depth, Some((LoadOp::Load, true)));
        assert_eq!(a.stencil, Some((LoadOp::Clear(7), true)));
        assert!(!a.depth_read_only && !a.stencil_read_only);
        let d = DepthStencilAttachment::new(TextureViewId(3), TextureFormat::Depth32Float, Some(LoadOp::Clear(1.0)), Some(LoadOp::Clear(7)));
        assert_eq!(d.stencil, None);
        let s = DepthStencilAttachment::new(TextureViewId(3), TextureFormat::Stencil8, Some(LoadOp::Clear(1.0)), None);
        assert_eq!((s.depth, s.stencil), (None, Some((LoadOp::Load, true))));
    }

    #[test]
    fn merge_takes_new_clears() {
        let mut a = color(1, LoadOp::Load);
        let b = color(1, LoadOp::Clear([1.0, 0.0, 0.0, 1.0]));
        assert!(a.same_targets(&b));
        assert!(!a.same_targets(&color(2, LoadOp::Load)));
        assert!(!a.clears());
        a.merge_clears(&b);
        assert!(a.clears());
        assert_eq!(a, b);
    }

    #[test]
    fn different_query_sets_are_different_targets() {
        let mut a = color(1, LoadOp::Load);
        let mut b = color(1, LoadOp::Load);
        assert!(a.same_targets(&b));
        a.occlusion_query_set = Some(QuerySetId(1));
        assert!(!a.same_targets(&b));
        b.occlusion_query_set = Some(QuerySetId(2));
        assert!(!a.same_targets(&b));
        b.occlusion_query_set = Some(QuerySetId(1));
        assert!(a.same_targets(&b));
    }
}
