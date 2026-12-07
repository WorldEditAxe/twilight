//! Command pools and buffers. A command buffer records [`Cmd`]s (holding `Arc`s of the objects they use, or naming the pipelines and
//! shaders they bind, see [`Held`]); recording a command is a plain push, without a lock (see [`CommandBuffer::rec`]). The queue
//! translates a snapshot of the list to WebGPU commands at submit time (see [`crate::exec`]).

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use vk_types::*;

use crate::descriptor::{DescriptorSet, DescriptorSetLayout};
use crate::device::Device;
use crate::handle::np_handle;
use crate::pipeline::{Pipeline, PipelineLayout};
use crate::query::QueryPool;
use crate::renderpass::{Framebuffer, RenderPass};
use crate::resource::{Buffer, Image, ImageView};
use crate::sync::Event;
use crate::util::lock;

/// How `vkCmdResolveImage` reduces the samples (`VkResolveImageModeInfoKHR` of `VK_KHR_maintenance10`; without it a color image
/// is averaged and a depth or stencil one takes its first sample).
#[derive(Clone, Copy, Debug)]
pub struct ResolveMode {
    pub flags: VkResolveImageFlagsKHR,
    pub color: VkResolveModeFlagBits,
    pub depth: VkResolveModeFlagBits,
    pub stencil: VkResolveModeFlagBits,
}

impl Default for ResolveMode {
    fn default() -> ResolveMode {
        ResolveMode { flags: 0, color: VK_RESOLVE_MODE_AVERAGE_BIT, depth: VK_RESOLVE_MODE_SAMPLE_ZERO_BIT, stencil: VK_RESOLVE_MODE_SAMPLE_ZERO_BIT }
    }
}

/// A short list a command holds in itself up to `N` items (the descriptor sets and vertex buffers of one bind: a bind allocates
/// nothing, and the reset of its command buffer frees nothing), else on the heap. It reads as a slice.
#[derive(Clone)]
pub enum SmallList<T, const N: usize> {
    Inline(u8, [T; N]),
    Heap(Vec<T>),
}

impl<T: Default, const N: usize> SmallList<T, N> {
    pub fn new() -> Self {
        SmallList::Inline(0, std::array::from_fn(|_| T::default()))
    }
}

impl<T: Default, const N: usize> Default for SmallList<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Default, const N: usize> FromIterator<T> for SmallList<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut out = Self::new();
        for item in iter {
            match &mut out {
                SmallList::Inline(len, items) if (*len as usize) < N => {
                    items[*len as usize] = item;
                    *len += 1;
                }
                SmallList::Inline(len, items) => {
                    let mut v: Vec<T> = items.iter_mut().take(*len as usize).map(std::mem::take).collect();
                    v.push(item);
                    out = SmallList::Heap(v);
                }
                SmallList::Heap(v) => v.push(item),
            }
        }
        out
    }
}

impl<T: Default, const N: usize> From<Vec<T>> for SmallList<T, N> {
    fn from(v: Vec<T>) -> Self {
        if v.len() <= N {
            v.into_iter().collect()
        } else {
            SmallList::Heap(v)
        }
    }
}

impl<T, const N: usize> std::ops::Deref for SmallList<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match self {
            SmallList::Inline(len, items) => &items[..*len as usize],
            SmallList::Heap(v) => v,
        }
    }
}

/// An object a command names. One the application names by its handle is not owned: Vulkan keeps the object alive as long as a
/// command buffer that names it can be submitted (destroying it makes such a buffer invalid), so recording the bind takes no reference
/// (no atomic operation); the queue takes one ([`Held::arc`]) when it runs the command. One the driver made for the command (generated
/// commands) is owned. (One pointer: the owned ones are marked in its low bit, which an `Arc`'s data never has.)
pub struct Held<T> {
    ptr: NonNull<T>,
    _owns: PhantomData<Arc<T>>,
}

// SAFETY: a `Held` is a reference to a `T` (borrowed or owned through an `Arc`), so it moves between and is shared by threads as `Arc<T>` is.
unsafe impl<T: Send + Sync> Send for Held<T> {}
// SAFETY: as above.
unsafe impl<T: Send + Sync> Sync for Held<T> {}

const HELD_OWNED: usize = 1;

impl<T> Held<T> {
    /// The object behind a live handle, which must stay alive while the command can be run (Vulkan's rule for the objects a command
    /// buffer names).
    ///
    /// # Safety
    /// `obj` must be the data of an `Arc` (what a handle points to) that lives as long as the command can be run.
    #[inline]
    pub unsafe fn handle(obj: &T) -> Held<T> {
        Held { ptr: NonNull::from(obj), _owns: PhantomData }
    }

    fn raw(&self) -> *const T {
        (self.ptr.as_ptr() as usize & !HELD_OWNED) as *const T
    }

    fn owned(&self) -> bool {
        self.ptr.as_ptr() as usize & HELD_OWNED != 0
    }

    /// A reference to the object that outlives the command.
    pub fn arc(&self) -> Arc<T> {
        // SAFETY: the data of a live `Arc` (see `handle` and `From<Arc<T>>`).
        unsafe {
            Arc::increment_strong_count(self.raw());
            Arc::from_raw(self.raw())
        }
    }
}

impl<T> From<Arc<T>> for Held<T> {
    fn from(a: Arc<T>) -> Held<T> {
        let p = Arc::into_raw(a) as usize;
        debug_assert_eq!(p & HELD_OWNED, 0);
        // SAFETY: an `Arc`'s data is not null.
        Held { ptr: unsafe { NonNull::new_unchecked((p | HELD_OWNED) as *mut T) }, _owns: PhantomData }
    }
}

impl<T> std::ops::Deref for Held<T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: live as long as the command is (see `handle`), or owned.
        unsafe { &*self.raw() }
    }
}

impl<T> Clone for Held<T> {
    fn clone(&self) -> Held<T> {
        if self.owned() {
            self.arc().into()
        } else {
            Held { ptr: self.ptr, _owns: PhantomData }
        }
    }
}

impl<T> Drop for Held<T> {
    fn drop(&mut self) {
        if self.owned() {
            // SAFETY: the reference `From<Arc<T>>` took.
            drop(unsafe { Arc::from_raw(self.raw()) });
        }
    }
}

/// What a `vkCmdBindShadersEXT` binds, in the command itself: the shader of each slot it names (`None`: unbound), by the slots of
/// [`crate::shader_object::STAGES`].
#[derive(Clone)]
pub struct BoundShaders {
    /// The slots the bind names (a bit each).
    pub named: u32,
    pub shaders: [Option<Held<crate::shader_object::ShaderObject>>; crate::shader_object::SLOTS],
}

impl FromIterator<(VkShaderStageFlagBits, Option<Held<crate::shader_object::ShaderObject>>)> for BoundShaders {
    fn from_iter<I: IntoIterator<Item = (VkShaderStageFlagBits, Option<Held<crate::shader_object::ShaderObject>>)>>(iter: I) -> BoundShaders {
        let mut b = BoundShaders { named: 0, shaders: [const { None }; crate::shader_object::SLOTS] };
        // (A stage no slot is for, a ray tracing one, binds nothing.)
        for (stage, shader) in iter {
            if let Some(slot) = crate::shader_object::slot_of(stage) {
                b.named |= 1 << slot;
                b.shaders[slot] = shader;
            }
        }
        b
    }
}

impl BoundShaders {
    /// The slots the bind names, with their shaders.
    pub fn iter(&self) -> impl Iterator<Item = (usize, Option<&Held<crate::shader_object::ShaderObject>>)> {
        self.shaders.iter().enumerate().filter(|(slot, _)| self.named & (1 << slot) != 0).map(|(slot, s)| (slot, s.as_ref()))
    }
}

/// One recorded command.
pub enum Cmd {
    BeginRenderPass {
        rp: Arc<RenderPass>,
        fb: Arc<Framebuffer>,
        /// Views of an imageless framebuffer.
        views: Vec<Arc<ImageView>>,
        area: VkRect2D,
        /// The render area of each view (`VK_QCOM_multiview_per_view_render_areas`; empty: `area` is every view's).
        view_areas: Vec<VkRect2D>,
        clears: Vec<VkClearValue>,
    },
    NextSubpass,
    EndRenderPass,
    /// `VkRenderPassFragmentDensityMapOffsetEndInfoEXT` (recorded before the end of a subpass): the offset of the fragment density map
    /// for each layer of the subpass.
    FragmentDensityOffsets(Vec<VkOffset2D>),
    BindPipeline(Held<Pipeline>),
    /// `vkCmdBindShadersEXT`: per stage the shader (`None`: unbound).
    BindShaders(BoundShaders),
    BindDescriptorSets {
        bind_point: VkPipelineBindPoint,
        first: u32,
        /// (`None`: `VK_NULL_HANDLE`, which leaves the slot unbound.)
        sets: SmallList<Option<Arc<DescriptorSet>>, 4>,
        dynamic_offsets: SmallList<u32, 8>,
    },
    /// `vkCmdBindDescriptorBuffersEXT`: per binding the buffer the address lies in and the offset of the address in it (`None`:
    /// the address is in no buffer).
    BindDescriptorBuffers(Vec<Option<(Arc<Buffer>, u64)>>),
    /// `vkCmdSetDescriptorBufferOffsetsEXT`: the set `first + i` (of the layout `layouts[i]`) reads its descriptors from the buffer
    /// bound at `indices[i]`, at the offset `offsets[i]` in it.
    SetDescriptorBufferOffsets { bind_point: VkPipelineBindPoint, first: u32, layouts: Vec<Arc<DescriptorSetLayout>>, indices: Vec<u32>, offsets: Vec<u64> },
    /// `vkCmdBindDescriptorBufferEmbeddedSamplersEXT`: the set is the immutable samplers of `layout`.
    BindEmbeddedSamplers { bind_point: VkPipelineBindPoint, set: u32, layout: Arc<DescriptorSetLayout> },
    /// `bank`: the push constant bank (`VK_NV_push_constant_bank`; 0 without the extension's `VkPushConstantBankInfoNV`).
    PushConstants { offset: u32, data: PushBytes, bank: u32 },
    /// `vkCmdBindResourceHeapEXT` (`None`: the address is in no buffer).
    BindResourceHeap(Option<crate::heap::HeapBind>),
    /// `vkCmdBindSamplerHeapEXT`.
    BindSamplerHeap(Option<crate::heap::HeapBind>),
    /// `strides`: the strides of `vkCmdBindVertexBuffers2` (empty when not given). `sizes`: its sizes, the bytes of the
    /// buffer from the offset that exist for the draws (empty, or `VK_WHOLE_SIZE`: to the end of the buffer).
    /// A null buffer (`None`) unbinds the binding.
    BindVertexBuffers { first: u32, buffers: SmallList<Option<(Arc<Buffer>, u64)>, 4>, strides: SmallList<u32, 4>, sizes: SmallList<u64, 4> },
    /// A null buffer (`None`) unbinds the index buffer: indexed draws are dropped. `size`: the bound range
    /// (`vkCmdBindIndexBuffer2`; `VK_WHOLE_SIZE` for the rest of the buffer).
    BindIndexBuffer { buffer: Option<Arc<Buffer>>, offset: u64, size: u64, index_type: VkIndexType },
    /// Viewports `first..` (`with_count`: they are all the viewports there are from now on).
    SetViewport { first: u32, viewports: Vec<VkViewport>, with_count: bool },
    /// A secondary command buffer that inherits the viewports and scissors of the primary (`VK_NV_inherited_viewport_scissor`):
    /// from its start there are `count` of each, as the commands before it left them.
    InheritViewportScissor { count: u32 },
    SetScissor { first: u32, scissors: Vec<VkRect2D>, with_count: bool },
    SetBlendConstants([f32; 4]),
    SetStencilReference { faces: VkStencilFaceFlags, value: u32 },
    SetStencilCompareMask { faces: VkStencilFaceFlags, value: u32 },
    SetStencilWriteMask { faces: VkStencilFaceFlags, value: u32 },
    SetDepthBias { constant: f32, clamp: f32, slope: f32, representation: Option<crate::formats::BiasRepr> },
    /// `vkCmdSetRenderingAttachmentLocations`: the fragment output location of each color attachment of the rendering.
    SetAttachmentLocations(Vec<u32>),
    SetLineWidth(f32),
    SetLineStipple { factor: u32, pattern: u16 },
    SetCullMode(VkCullModeFlags),
    SetFrontFace(VkFrontFace),
    /// The front face a state flags token of `VK_NV_device_generated_commands` set (`Some(counter-clockwise)`), whatever the pipeline's
    /// states say, until `None`.
    SetFrontFaceIndirect(Option<bool>),
    SetPrimitiveTopology(VkPrimitiveTopology),
    SetDepthTestEnable(bool),
    SetDepthWriteEnable(bool),
    SetDepthCompareOp(VkCompareOp),
    SetStencilTestEnable(bool),
    SetStencilOp { faces: VkStencilFaceFlags, fail: VkStencilOp, pass: VkStencilOp, depth_fail: VkStencilOp, compare: VkCompareOp },
    SetRasterizerDiscardEnable(bool),
    SetPrimitiveRestartEnable(bool),
    SetPrimitiveRestartIndex(u32),
    SetDepthBiasEnable(bool),
    SetPatchControlPoints(u32),
    SetTessellationDomainOrigin(VkTessellationDomainOrigin),
    Dyn(DynCmd),
    /// The index of the next draw within its multi-draw (`gl_DrawID`).
    DrawId(u32),
    Draw { vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32 },
    DrawIndexed { index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32 },
    DrawIndirect { buffer: Arc<Buffer>, offset: u64, draw_count: u32, stride: u32 },
    DrawIndexedIndirect { buffer: Arc<Buffer>, offset: u64, draw_count: u32, stride: u32 },
    /// `vkCmdDraw[Indexed]IndirectCount`: as many draws as the 32-bit count at `count_offset` of `count_buffer` says,
    /// at most `max_draw_count`.
    DrawIndirectCount { buffer: Arc<Buffer>, offset: u64, count_buffer: Arc<Buffer>, count_offset: u64, max_draw_count: u32, stride: u32, indexed: bool },
    /// `vkCmdDrawMeshTasksEXT`: `groups` task workgroups (mesh workgroups when the pipeline has no task shader). The NV command
    /// is a row of them (`groups` is `[taskCount, 1, 1]`) that starts at the workgroup `first` (`firstTask`).
    DrawMeshTasks { groups: [u32; 3], first: u32 },
    /// `vkCmdDrawMeshTasksIndirectEXT`: `draw_count` launches of [`VkDrawMeshTasksIndirectCommandEXT`] records `stride` bytes apart
    /// (`nv`: of [`VkDrawMeshTasksIndirectCommandNV`]).
    DrawMeshTasksIndirect { buffer: Arc<Buffer>, offset: u64, draw_count: u32, stride: u32, nv: bool },
    /// `vkCmdDrawMeshTasksIndirectCountEXT`: as many launches as the 32-bit count at `count_offset` of `count_buffer` says, at most
    /// `max_draw_count`.
    DrawMeshTasksIndirectCount { buffer: Arc<Buffer>, offset: u64, count_buffer: Arc<Buffer>, count_offset: u64, max_draw_count: u32, stride: u32, nv: bool },
    /// `vkCmdDispatch[Base]`: `groups` workgroups from the workgroup `base`.
    Dispatch { base: [u32; 3], groups: [u32; 3] },
    DispatchIndirect { buffer: Arc<Buffer>, offset: u64 },
    CopyBuffer { src: Arc<Buffer>, dst: Arc<Buffer>, regions: Vec<VkBufferCopy> },
    /// `vkCmdCopyTensorARM`: per region the source offset, the destination offset and the extent, in elements of each dimension.
    CopyTensor { src: Arc<crate::tensor::Tensor>, dst: Arc<crate::tensor::Tensor>, regions: Vec<(Vec<u64>, Vec<u64>, Vec<u64>)> },
    /// `vkCmdDispatchDataGraphARM`: the graph of the session's pipeline runs on the tensors of the sets bound to the data graph bind point.
    DispatchDataGraph { session: Arc<crate::datagraph::Session> },
    /// `vkCmdSetCheckpointNV`: the device remembers `marker` when the command runs.
    Checkpoint { marker: usize },
    /// `VK_KHR_copy_memory_indirect`: `count` copies described by [`VkCopyMemoryIndirectCommandKHR`] records `stride` bytes
    /// apart from byte `offset` of `table`, read when the command runs.
    CopyMemoryIndirect { table: Arc<Buffer>, offset: u64, stride: u64, count: u32 },
    /// `VK_EXT_memory_decompression`: the GDeflate pages of `regions`, decompressed in order (the addresses are resolved when the
    /// command runs).
    DecompressMemory { regions: Vec<VkDecompressMemoryRegionEXT> },
    /// `vkCmdConvertCooperativeVectorMatrixNV`: the matrices converted in order (the addresses are resolved when the command runs).
    ConvertCooperativeVectorMatrix { conversions: Vec<crate::coopvec::Conversion> },
    /// `vkCmdDecompressMemoryIndirectCountEXT`: the [`VkDecompressMemoryRegionEXT`] records `stride` bytes apart from byte
    /// `offset` of `table`, as many as the 32-bit count at `count_offset` of `count_buffer` says, at most `max_count`.
    DecompressMemoryIndirect { table: Arc<Buffer>, offset: u64, stride: u64, count_buffer: Arc<Buffer>, count_offset: u64, max_count: u32 },
    /// ... and copies of memory to the subresources `subresources` of `dst` (the records' own when empty).
    CopyMemoryToImageIndirect { table: Arc<Buffer>, offset: u64, stride: u64, count: u32, dst: Arc<Image>, subresources: Vec<VkImageSubresourceLayers> },
    CopyImage { src: Arc<Image>, dst: Arc<Image>, regions: Vec<VkImageCopy> },
    CopyBufferToImage { src: Arc<Buffer>, dst: Arc<Image>, regions: Vec<VkBufferImageCopy> },
    CopyImageToBuffer { src: Arc<Image>, dst: Arc<Buffer>, regions: Vec<VkBufferImageCopy> },
    BlitImage { src: Arc<Image>, dst: Arc<Image>, regions: Vec<VkImageBlit>, filter: VkFilter },
    ResolveImage { src: Arc<Image>, dst: Arc<Image>, regions: Vec<VkImageResolve>, mode: ResolveMode },
    ClearColorImage { image: Arc<Image>, color: VkClearColorValue, ranges: Vec<VkImageSubresourceRange> },
    ClearDepthStencilImage { image: Arc<Image>, value: VkClearDepthStencilValue, ranges: Vec<VkImageSubresourceRange> },
    ClearAttachments { attachments: Vec<VkClearAttachment>, rects: Vec<VkClearRect> },
    FillBuffer { buffer: Arc<Buffer>, offset: u64, size: u64, data: u32 },
    UpdateBuffer { buffer: Arc<Buffer>, offset: u64, data: Vec<u8> },
    SetEvent { event: Arc<Event>, value: bool },
    /// A pipeline barrier or an event wait: the point where Vulkan makes the writes to memory that resources share visible
    /// to the resources that alias it (see [`crate::sparse_bind`]).
    Barrier,
    /// `flags`: the `VkQueryControlFlags` (`VK_QUERY_CONTROL_PRECISE_BIT` asks an occlusion query for the exact count).
    BeginQuery { pool: Arc<QueryPool>, query: u32, flags: VkQueryControlFlags },
    EndQuery { pool: Arc<QueryPool>, query: u32 },
    /// `vkCmdBegin/EndQueryIndexedEXT`: a query of the vertex stream `index`.
    BeginQueryIndexed { pool: Arc<QueryPool>, query: u32, index: u32, flags: VkQueryControlFlags },
    EndQueryIndexed { pool: Arc<QueryPool>, query: u32, index: u32 },
    /// `vkCmdBindTransformFeedbackBuffersEXT`: per binding the buffer, the byte offset and the size of the range.
    BindXfbBuffers { first: u32, buffers: Vec<Option<(Arc<Buffer>, u64, u64)>> },
    /// `vkCmdBegin/EndTransformFeedbackEXT`: the counter buffers (and where in them) of the bindings from `first_counter`.
    BeginXfb { first_counter: u32, counters: Vec<Option<(Arc<Buffer>, u64)>> },
    EndXfb { first_counter: u32, counters: Vec<Option<(Arc<Buffer>, u64)>> },
    /// `vkCmdDrawIndirectByteCountEXT`: the vertices are the bytes a transform feedback buffer holds divided by the stride.
    DrawByteCount { instance_count: u32, first_instance: u32, counter: Arc<Buffer>, counter_offset: u64, counter_value_offset: u32, vertex_stride: u32 },
    ResetQueryPool { pool: Arc<QueryPool>, first: u32, count: u32 },
    WriteTimestamp { pool: Arc<QueryPool>, query: u32 },
    CopyQueryPoolResults {
        pool: Arc<QueryPool>,
        first: u32,
        count: u32,
        dst: Arc<Buffer>,
        offset: u64,
        stride: u64,
        flags: VkQueryResultFlags,
    },
    ExecuteCommands(Vec<Arc<Recorded>>),
    /// `vkCmdBeginConditionalRenderingEXT`: the draws, dispatches and attachment clears up to the matching end run only
    /// when the 32-bit value at `offset` of `buffer` is not zero (`inverted`: is zero).
    BeginConditional { buffer: Arc<Buffer>, offset: u64, inverted: bool },
    EndConditional,
    /// `vkCmdExecuteGeneratedCommandsEXT`: the commands the sequences in the buffer hold, made when the command runs.
    ExecuteGenerated(Box<crate::dgc::Generated>),
    /// `vkCmdExecuteGeneratedCommandsNV`: as above, for the streams of `VK_NV_device_generated_commands`.
    ExecuteGeneratedNv(Box<crate::dgc_nv::Generated>),
}

/// Bytes [`PushBytes`] holds in the command itself: the `maxPushConstantsSize` every implementation has (an application that keeps
/// to it records its push constants without an allocation, and its command buffer's reset frees none).
pub const PUSH_INLINE: usize = 128;

/// The commands a recording has room for when it begins (see `CommandBuffer::make_room`).
const ROOM: usize = 128;

/// The bytes of a push constant command.
#[derive(Clone)]
pub enum PushBytes {
    Inline { len: u8, bytes: [u8; PUSH_INLINE] },
    Heap(Vec<u8>),
}

impl PushBytes {
    pub fn new(data: &[u8]) -> PushBytes {
        // (`VK_TWILIGHT_PUSH_HEAP=1`: every push allocates its bytes, as before; for comparisons.)
        static HEAP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if data.len() <= PUSH_INLINE && !*HEAP.get_or_init(|| std::env::var_os("VK_TWILIGHT_PUSH_HEAP").is_some_and(|v| v == "1")) {
            let mut bytes = [0u8; PUSH_INLINE];
            bytes[..data.len()].copy_from_slice(data);
            PushBytes::Inline { len: data.len() as u8, bytes }
        } else {
            PushBytes::Heap(data.to_vec())
        }
    }
}

impl std::ops::Deref for PushBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            PushBytes::Inline { len, bytes } => &bytes[..*len as usize],
            PushBytes::Heap(v) => v,
        }
    }
}

impl From<Vec<u8>> for PushBytes {
    fn from(v: Vec<u8>) -> PushBytes {
        if v.len() <= PUSH_INLINE { PushBytes::new(&v) } else { PushBytes::Heap(v) }
    }
}

impl FromIterator<u8> for PushBytes {
    fn from_iter<I: IntoIterator<Item = u8>>(iter: I) -> PushBytes {
        iter.into_iter().collect::<Vec<u8>>().into()
    }
}

/// The dynamic state commands beyond the original and the extended-dynamic-state ones (`VK_EXT_extended_dynamic_state3`,
/// `VK_EXT_vertex_input_dynamic_state`, `VK_EXT_color_write_enable`, `VK_EXT_depth_clip_enable`).
#[derive(Clone, Debug)]
pub enum DynCmd {
    LogicOp(VkLogicOp),
    LogicOpEnable(bool),
    DepthClampEnable(bool),
    DepthClipEnable(bool),
    PolygonMode(VkPolygonMode),
    RasterizationSamples(u32),
    SampleMask(u64),
    AlphaToCoverageEnable(bool),
    AlphaToOneEnable(bool),
    CoverageToColorEnable(bool),
    CoverageToColorLocation(u32),
    ColorBlendEnable { first: u32, values: Vec<bool> },
    ColorBlendEquation { first: u32, values: Vec<VkColorBlendEquationEXT> },
    ColorWriteMask { first: u32, values: Vec<VkColorComponentFlags> },
    ColorWriteEnable(Vec<bool>),
    ProvokingVertexMode(VkProvokingVertexModeEXT),
    RasterizationStream(u32),
    ConservativeRasterizationMode(VkConservativeRasterizationModeEXT),
    ExtraPrimitiveOverestimationSize(f32),
    SampleLocationsEnable(bool),
    SampleLocations(crate::gfxstate::SampleLocations),
    ColorBlendAdvanced { first: u32, values: Vec<VkColorBlendAdvancedEXT> },
    LineRasterizationMode(VkLineRasterizationMode),
    LineStippleEnable(bool),
    DepthClipNegativeOneToOne(bool),
    /// `vkCmdSetDepthClampRangeEXT`: the user-defined range, or none for the viewport's.
    DepthClampRange(Option<(f32, f32)>),
    DepthBounds(f32, f32),
    DepthBoundsTestEnable(bool),
    /// `vkCmdSetDiscardRectangleEXT`: the rectangles from index `first`.
    DiscardRectangle { first: u32, rects: Vec<VkRect2D> },
    DiscardRectangleEnable(bool),
    DiscardRectangleMode(VkDiscardRectangleModeEXT),
    /// `vkCmdSetViewportSwizzleNV`: the swizzles (packed by `gfxstate::swizzle_word`) from viewport `first`.
    ViewportSwizzle { first: u32, words: Vec<u32> },
    /// `vkCmdSetViewportWScalingNV`: the coefficients of the viewports from `first`.
    ViewportWScaling { first: u32, scalings: Vec<(f32, f32)> },
    ViewportWScalingEnable(bool),
    /// `vkCmdSetExclusiveScissorNV` / `vkCmdSetExclusiveScissorEnableNV`: the rectangles, the enables from viewport `first`.
    ExclusiveScissor { first: u32, rects: Vec<VkRect2D> },
    ExclusiveScissorEnable { first: u32, enables: Vec<bool> },
    /// `vkCmdSetFragmentShadingRateKHR`.
    FragmentShadingRate(crate::fsr::Rate),
    VertexInput(crate::gfxstate::VertexInput),
}

/// The finished recording of a command buffer.
pub struct Recorded {
    pub cmds: Vec<Cmd>,
    /// The layout of the last `vkCmdPushConstants`-compatible bind (kept for state inheritance only).
    pub secondary: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Initial,
    Recording,
    Executable,
}

pub struct CommandBuffer {
    pub dev: Arc<Device>,
    pub pool: Arc<CommandPool>,
    pub level: VkCommandBufferLevel,
    /// The recording: only the thread the application records on touches it (see [`CommandBuffer::rec`]), so a command is a plain
    /// push, without a lock.
    rec: UnsafeCell<Inner>,
    /// The finished recording, which queues and the primaries that execute the buffer read, from any thread.
    snapshot: Mutex<Option<Arc<Recorded>>>,
}

// SAFETY: `rec` is only reached through `CommandBuffer::rec`, whose callers are the commands Vulkan makes externally synchronized on the
// command buffer (recording, begin, end, reset, and the pool's reset and free); what other threads read is behind `snapshot`'s lock.
unsafe impl Sync for CommandBuffer {}

struct Inner {
    state: State,
    one_time: bool,
    cmds: Vec<Cmd>,
    /// Layout set by the last bind of a pipeline layout (for push constants).
    layout: Option<Arc<PipelineLayout>>,
    /// The last push descriptor set of each (bind point, set number): later pushes keep what they do not write.
    pushed: HashMap<(VkPipelineBindPoint, u32), Arc<DescriptorSet>>,
}

pub struct CommandPool {
    pub dev: Arc<Device>,
    pub flags: VkCommandPoolCreateFlags,
    pub family: u32,
    /// Handles of the buffers allocated from the pool (`Dispatchable<CommandBuffer>`).
    pub buffers: Mutex<Vec<usize>>,
}

np_handle!(CommandPool, VkCommandPool);

impl CommandPool {
    pub fn new(dev: &Arc<Device>, flags: VkCommandPoolCreateFlags, family: u32) -> Arc<CommandPool> {
        Arc::new(CommandPool { dev: dev.clone(), flags, family, buffers: Mutex::new(Vec::new()) })
    }
}

impl CommandBuffer {
    pub fn new(pool: &Arc<CommandPool>, level: VkCommandBufferLevel) -> CommandBuffer {
        CommandBuffer {
            dev: pool.dev.clone(),
            pool: pool.clone(),
            level,
            rec: UnsafeCell::new(Inner { state: State::Initial, one_time: false, cmds: Vec::new(), layout: None, pushed: HashMap::new() }),
            snapshot: Mutex::new(None),
        }
    }

    /// The recording. Vulkan has the application synchronize every command that records into, begins, ends or resets a command buffer
    /// (and the pool's reset and free, which reset its buffers) with every other such command on that buffer, so one of these runs at a
    /// time and the reference is unique while it lives (no method holds it across a call into another).
    #[allow(clippy::mut_from_ref)]
    fn rec(&self) -> &mut Inner {
        // SAFETY: per the above.
        unsafe { &mut *self.rec.get() }
    }

    pub fn state(&self) -> State {
        self.rec().state
    }

    pub fn begin(&self, flags: VkCommandBufferUsageFlags) -> VkResult {
        let i = self.rec();
        if i.state == State::Recording {
            return VK_ERROR_UNKNOWN;
        }
        // `vkBeginCommandBuffer` implicitly resets an executable buffer (the pool allows it).
        i.cmds.clear();
        self.reuse_snapshot(i);
        Self::make_room(i);
        i.layout = None;
        i.pushed.clear();
        i.one_time = flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT != 0;
        i.state = State::Recording;
        VK_SUCCESS
    }

    pub fn end(&self) -> VkResult {
        let i = self.rec();
        if i.state != State::Recording {
            return VK_ERROR_UNKNOWN;
        }
        let cmds = std::mem::take(&mut i.cmds);
        *lock(&self.snapshot) = Some(Arc::new(Recorded { cmds, secondary: self.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY }));
        i.state = State::Executable;
        VK_SUCCESS
    }

    /// Drops the recording the buffer had and keeps the room of its list of commands for the next one, when nothing else holds
    /// it (a queue that has not run it yet does).
    fn reuse_snapshot(&self, i: &mut Inner) {
        let old = lock(&self.snapshot).take();
        if let Some(Ok(mut r)) = old.map(Arc::try_unwrap) {
            r.cmds.clear();
            if r.cmds.capacity() > i.cmds.capacity() {
                i.cmds = std::mem::take(&mut r.cmds);
            }
        }
    }

    /// Gives the list of commands of a recording that begins room for [`ROOM`] commands, so that recording a command buffer of
    /// usual size does not move the list (a move costs a copy of every command recorded so far, in the middle of some command).
    fn make_room(i: &mut Inner) {
        if i.cmds.capacity() < ROOM {
            i.cmds.reserve_exact(ROOM);
        }
    }

    pub fn reset(&self) -> VkResult {
        let i = self.rec();
        i.cmds.clear();
        self.reuse_snapshot(i);
        i.layout = None;
        i.pushed.clear();
        i.state = State::Initial;
        VK_SUCCESS
    }

    /// The recording to execute (`None`: not executable).
    pub fn recorded(&self) -> Option<Arc<Recorded>> {
        lock(&self.snapshot).clone()
    }

    /// Appends a command (ignored unless recording).
    #[inline]
    pub fn record(&self, c: Cmd) {
        let i = self.rec();
        if i.state == State::Recording {
            i.cmds.push(c);
        }
    }

    /// `vkCmdPushConstants`: [`Cmd::PushConstants`] of `bytes`.
    pub fn record_push_constants(&self, offset: u32, bank: u32, bytes: &[u8]) {
        let i = self.rec();
        if i.state == State::Recording {
            i.cmds.push(Cmd::PushConstants { offset, data: PushBytes::new(bytes), bank });
        }
    }

    /// `vkCmdBindDescriptorSets`: sets the layout (see [`CommandBuffer::set_layout`]) and records [`Cmd::BindDescriptorSets`].
    pub fn record_bind_sets(
        &self,
        layout: Arc<PipelineLayout>,
        bind_point: VkPipelineBindPoint,
        first: u32,
        sets: impl Iterator<Item = Option<Arc<DescriptorSet>>>,
        dynamic: &[u32],
    ) {
        let i = self.rec();
        i.layout = Some(layout);
        if i.state == State::Recording {
            i.cmds.push(Cmd::BindDescriptorSets { bind_point, first, sets: sets.collect(), dynamic_offsets: dynamic.iter().copied().collect() });
        }
    }

    /// `vkCmdBindVertexBuffers`: [`Cmd::BindVertexBuffers`] without strides and sizes.
    pub fn record_vertex_buffers(&self, first: u32, buffers: impl Iterator<Item = Option<(Arc<Buffer>, u64)>>) {
        let i = self.rec();
        if i.state == State::Recording {
            i.cmds.push(Cmd::BindVertexBuffers { first, buffers: buffers.collect(), strides: SmallList::new(), sizes: SmallList::new() });
        }
    }

    /// `vkCmdPushDescriptorSet`: binds a new descriptor set holding what was last pushed to `set` with `apply`'s
    /// writes on top.
    pub fn push_descriptors(&self, bind_point: VkPipelineBindPoint, layout: &Arc<PipelineLayout>, set: u32, apply: impl FnOnce(&Arc<DescriptorSet>)) {
        let i = self.rec();
        if i.state != State::Recording {
            return;
        }
        let Some(set_layout) = layout.sets.get(set as usize) else { return };
        let new = DescriptorSet::new(&self.dev, set_layout);
        if let Some(prev) = i.pushed.get(&(bind_point, set)).filter(|p| p.layout.id == set_layout.id) {
            lock(&new.data).slots = lock(&prev.data).slots.clone();
        }
        apply(&new);
        i.pushed.insert((bind_point, set), new.clone());
        i.cmds.push(Cmd::BindDescriptorSets { bind_point, first: set, sets: vec![Some(new)].into(), dynamic_offsets: SmallList::new() });
    }

    pub fn set_layout(&self, l: Arc<PipelineLayout>) {
        self.rec().layout = Some(l);
    }

    pub fn layout(&self) -> Option<Arc<PipelineLayout>> {
        self.rec().layout.clone()
    }
}

#[cfg(test)]
mod small_list_tests {
    use super::SmallList;

    #[test]
    fn a_small_list_holds_up_to_n_items_in_itself_and_more_on_the_heap() {
        let short: SmallList<u32, 4> = [1, 2, 3].into_iter().collect();
        assert!(matches!(short, SmallList::Inline(3, _)));
        assert_eq!(&*short, &[1, 2, 3]);
        let long: SmallList<u32, 4> = (0..6).collect();
        assert!(matches!(long, SmallList::Heap(_)));
        assert_eq!(&*long, &[0, 1, 2, 3, 4, 5]);
        let from: SmallList<Option<u64>, 2> = vec![Some(1), None].into();
        assert_eq!(&*from, &[Some(1), None]);
        assert!(SmallList::<u64, 4>::new().is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::test_device;

    #[test]
    fn state_machine() {
        let dev = test_device();
        let pool = CommandPool::new(&dev, 0, 0);
        let cb = CommandBuffer::new(&pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
        assert_eq!(cb.state(), State::Initial);
        cb.record(Cmd::NextSubpass);
        assert!(cb.recorded().is_none(), "not recording yet: the command is dropped");
        assert_eq!(cb.begin(0), VK_SUCCESS);
        assert_eq!(cb.begin(0), VK_ERROR_UNKNOWN);
        cb.record(Cmd::NextSubpass);
        cb.record(Cmd::EndRenderPass);
        assert_eq!(cb.end(), VK_SUCCESS);
        assert_eq!(cb.end(), VK_ERROR_UNKNOWN);
        assert_eq!(cb.state(), State::Executable);
        assert_eq!(cb.recorded().unwrap().cmds.len(), 2);
        // beginning again re-records
        assert_eq!(cb.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT), VK_SUCCESS);
        assert!(cb.recorded().is_none());
        assert_eq!(cb.reset(), VK_SUCCESS);
        assert_eq!(cb.state(), State::Initial);
    }

    #[test]
    fn push_bytes_hold_what_was_pushed() {
        let small = PushBytes::new(&[1, 2, 3]);
        assert!(matches!(small, PushBytes::Inline { len: 3, .. }));
        assert_eq!(&small[..], &[1, 2, 3]);
        let full: PushBytes = (0..PUSH_INLINE as u32).map(|x| x as u8).collect();
        assert!(matches!(full, PushBytes::Inline { .. }));
        assert_eq!(full.len(), PUSH_INLINE);
        assert_eq!(full[PUSH_INLINE - 1], (PUSH_INLINE - 1) as u8);
        let big: PushBytes = vec![9u8; PUSH_INLINE + 4].into();
        assert!(matches!(big, PushBytes::Heap(_)));
        assert_eq!(big.len(), PUSH_INLINE + 4);
        assert!(PushBytes::new(&[]).is_empty());
    }
}
