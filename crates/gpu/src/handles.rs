//! Handles of GPU objects: small nonzero integers allocated by the backend (0 is never a valid handle).

macro_rules! handles {
    ($($(#[$m:meta])* $name:ident($t:ty);)*) => {$(
        $(#[$m])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
        #[repr(transparent)]
        pub struct $name(pub $t);

        impl $name {
            /// The raw integer (what crosses the wasm import boundary).
            pub const fn raw(self) -> $t {
                self.0
            }
        }
    )*};
}

handles! {
    /// A `GPUBuffer`.
    BufferId(u32);
    /// A `GPUTexture`.
    TextureId(u32);
    /// A `GPUTextureView`.
    TextureViewId(u32);
    /// A `GPUSampler`.
    SamplerId(u32);
    /// A `GPUShaderModule`.
    ShaderModuleId(u32);
    /// A `GPUBindGroupLayout`.
    BindGroupLayoutId(u32);
    /// A `GPUPipelineLayout`.
    PipelineLayoutId(u32);
    /// A `GPURenderPipeline`.
    RenderPipelineId(u32);
    /// A `GPUComputePipeline`.
    ComputePipelineId(u32);
    /// A `GPUBindGroup`.
    BindGroupId(u32);
    /// A `GPUQuerySet`.
    QuerySetId(u32);
    /// A presentation surface (see [`crate::SurfaceDesc`]).
    SurfaceId(u32);
    /// A pending readback (staging buffer + map request).
    ReadbackId(u32);
    /// An asynchronous operation: a buffer mapping, queue work done, ...
    FutureId(u64);
    /// A queue submission, numbered from 1 in submission order.
    SubmissionId(u64);
}

/// Any object handle, for [`crate::GraphicsAdapter::release`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Resource {
    Buffer(BufferId),
    Texture(TextureId),
    TextureView(TextureViewId),
    Sampler(SamplerId),
    ShaderModule(ShaderModuleId),
    BindGroupLayout(BindGroupLayoutId),
    PipelineLayout(PipelineLayoutId),
    RenderPipeline(RenderPipelineId),
    ComputePipeline(ComputePipelineId),
    BindGroup(BindGroupId),
    QuerySet(QuerySetId),
}
