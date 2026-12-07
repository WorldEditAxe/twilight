//! The [`GraphicsAdapter`] trait.

use std::sync::Arc;

use crate::{
    BindGroupDesc, BindGroupId, BindGroupLayoutDesc, BindGroupLayoutId, BufferDesc, BufferId, CommandList,
    ComputePipelineDesc, ComputePipelineId, Extent3d, Features, FutureId, Limits, Origin3d, PipelineLayoutDesc,
    PipelineLayoutId, QuerySetDesc, QuerySetId, ReadbackId, RenderPipelineDesc, RenderPipelineId, Resource, SamplerDesc, SamplerId,
    ShaderModuleDesc, ShaderModuleId, SubmissionId, SurfaceDesc, SurfaceId, TextureAspect, TextureDesc, TextureId,
    TextureViewDesc, TextureViewId,
};

/// An adapter shared by the contexts of a device.
pub type SharedAdapter = Arc<dyn GraphicsAdapter>;

/// Buffers and textures of at least this many bytes are "large allocations": their creation is checked for running out of
/// memory before it returns (an error scope in the adapter), and an adapter in another process makes
/// [`GraphicsAdapter::out_of_memory_count`] wait for them (see there).
pub const LARGE_ALLOCATION: u64 = 1 << 20;

/// The bytes a texture of `desc` takes, roughly (every level and sample; block formats as their texel size says).
pub fn texture_bytes(desc: &crate::TextureDesc) -> u64 {
    let texel = u64::from(desc.format.bytes_per_texel().max(1));
    let layers = if desc.dimension == crate::TextureDimension::D3 { 1 } else { u64::from(desc.size.depth_or_array_layers) };
    let mut total = 0u64;
    for level in 0..desc.mip_level_count.max(1) {
        let w = u64::from((desc.size.width >> level).max(1));
        let h = u64::from((desc.size.height >> level).max(1));
        let d = if desc.dimension == crate::TextureDimension::D3 { u64::from((desc.size.depth_or_array_layers >> level).max(1)) } else { 1 };
        total = total.saturating_add(w * h * d * layers * texel);
    }
    total.saturating_mul(u64::from(desc.sample_count.max(1)))
}

/// Row pitch alignment of buffer ↔ texture copies (`GPUTexelCopyBufferLayout.bytesPerRow`).
pub const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;

/// Rounds `n` up to a multiple of `align` (a power of two).
pub const fn align_up(n: u64, align: u64) -> u64 {
    (n + align - 1) & !(align - 1)
}

/// Outcome of [`GraphicsAdapter::wait`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WaitResult {
    /// The operation completed (successfully or not: see the operation's own result).
    Completed,
    /// The timeout elapsed first.
    TimedOut,
    /// The host cannot block (a browser main thread without JSPI): the operation is still pending. The GL
    /// command returns without its result and is retried by the host once the operation completes (see
    /// `docs/port/ARCHITECTURE.md`, "The I/O model").
    WouldBlock,
    /// The device was lost.
    Lost,
}

/// Why the device was lost.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LostReason {
    /// The device was destroyed on purpose (else: unknown / driver reset).
    pub destroyed: bool,
    pub message: String,
}

/// What a readback copies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReadSource {
    Buffer { buffer: BufferId, offset: u64, size: u64 },
    /// `bytes_per_texel` of the copied aspect; rows are padded to [`COPY_BYTES_PER_ROW_ALIGNMENT`].
    Texture {
        texture: TextureId,
        mip_level: u32,
        origin: Origin3d,
        size: Extent3d,
        aspect: TextureAspect,
        bytes_per_texel: u32,
    },
}

/// A readback in flight: the data is available once `future` completes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Readback {
    pub id: ReadbackId,
    pub future: FutureId,
    /// Bytes per row of the data (texture readbacks; the size for buffers).
    pub bytes_per_row: u32,
    /// Rows per image (texture readbacks; 1 for buffers).
    pub rows_per_image: u32,
    /// Total size of the data.
    pub size: u64,
}

impl ReadSource {
    /// Layout of the data of this source: (bytes per row, rows per image, total size).
    pub fn layout(&self) -> (u32, u32, u64) {
        match *self {
            ReadSource::Buffer { size, .. } => (size.min(u32::MAX as u64) as u32, 1, size),
            ReadSource::Texture { size, bytes_per_texel, .. } => {
                let row = align_up(size.width as u64 * bytes_per_texel as u64, COPY_BYTES_PER_ROW_ALIGNMENT as u64);
                let total = row * size.height as u64 * size.depth_or_array_layers as u64;
                (row as u32, size.height, total)
            }
        }
    }
}

/// Identification of the adapter (`GPUAdapterInfo`).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct AdapterInfo {
    pub vendor: String,
    pub architecture: String,
    pub device: String,
    pub description: String,
    /// "vulkan", "webgpu", ...
    pub backend: String,
    /// The smallest and largest subgroup sizes (`GPUAdapterInfo.subgroupMinSize` / `subgroupMaxSize`); 0 when the
    /// adapter does not report them.
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
    /// The browser whose WebGPU runs the work, as its engine and major version ("Chrome 143"); empty when the
    /// adapter is not a browser's (Dawn on the desktop) or the browser did not say.
    pub browser: String,
    /// The bytes of the adapter's largest device-local memory heap, where the implementation tells (Dawn's optional
    /// `adapter-properties-memory-heaps`); 0 when it does not.
    pub device_memory: u64,
}

impl AdapterInfo {
    /// The GPU's name for people: the adapter's description when it has one, else its vendor, architecture and
    /// device; `"WebGPU"` when it said nothing.
    pub fn gpu_name(&self) -> String {
        let d = self.description.trim();
        if !d.is_empty() {
            return d.to_owned();
        }
        let parts: Vec<&str> =
            [&self.vendor, &self.architecture, &self.device].iter().map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
        if parts.is_empty() { "WebGPU".to_owned() } else { parts.join(" ") }
    }

    /// `Twilight [<version>] <-> <gpu> [<browser>]` (`GL_RENDERER`, and the Vulkan `deviceName`): `version` is Twilight's, the GPU is
    /// what WebGPU's adapter calls itself ([`AdapterInfo::gpu_name`]); without a browser, `Twilight [<version>] <-> <gpu>`.
    pub fn renderer(&self, version: &str) -> String {
        let b = self.browser.trim();
        if b.is_empty() {
            format!("Twilight [{version}] <-> {}", self.gpu_name())
        } else {
            format!("Twilight [{version}] <-> {} [{b}]", self.gpu_name())
        }
    }
}

/// What presenting produced.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Presented {
    /// The image was copied into a readback the platform layer displays.
    Readback(Readback),
}

/// A WebGPU device, seen through integer handles and plain descriptors.
///
/// Creation methods always return a handle: WebGPU creation errors produce invalid objects whose use is a
/// validation error, reported through [`GraphicsAdapter::take_errors`]. Methods take `&self`: backends keep
/// their tables behind a lock (one device serves every context of the process).
pub trait GraphicsAdapter: Send + Sync {
    fn limits(&self) -> &Limits;
    fn features(&self) -> Features;
    fn info(&self) -> &AdapterInfo;
    /// `depth32float-stencil8` is a texture for each aspect ([`crate::with_split_stencil`]): a draw with the stencil test has its tests in passes of its own.
    fn stencil_is_split(&self) -> bool {
        false
    }
    /// The textures a texture larger than the device's is held in (`None`: one texture; [`crate::TexturePiece`]).
    fn texture_pieces(&self, _texture: TextureId) -> Option<Vec<crate::TexturePiece>> {
        None
    }
    /// The limits of the device itself, under limits an adapter layer raises.
    fn device_limits(&self) -> &Limits {
        self.limits()
    }

    fn create_buffer(&self, desc: &BufferDesc) -> BufferId;
    fn create_texture(&self, desc: &TextureDesc) -> TextureId;
    fn create_texture_view(&self, texture: TextureId, desc: &TextureViewDesc) -> TextureViewId;
    fn create_sampler(&self, desc: &SamplerDesc) -> SamplerId;
    fn create_shader_module(&self, desc: &ShaderModuleDesc) -> ShaderModuleId;
    fn create_bind_group_layout(&self, desc: &BindGroupLayoutDesc) -> BindGroupLayoutId;
    fn create_pipeline_layout(&self, desc: &PipelineLayoutDesc) -> PipelineLayoutId;
    fn create_render_pipeline(&self, desc: &RenderPipelineDesc) -> RenderPipelineId;
    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> ComputePipelineId;
    fn create_bind_group(&self, desc: &BindGroupDesc) -> BindGroupId;
    /// A query set (occlusion queries: see [`QuerySetDesc`]).
    fn create_query_set(&self, desc: &QuerySetDesc) -> QuerySetId;
    /// Releases an object (buffers and textures are destroyed; work already submitted still completes).
    fn release(&self, resource: Resource);

    /// `queue.writeBuffer` (ordered before later submissions, after earlier ones).
    fn write_buffer(&self, buffer: BufferId, offset: u64, data: &[u8]);
    /// Executes `cmds` (its writes, then its commands in one command buffer).
    fn submit(&self, cmds: CommandList) -> SubmissionId;
    /// [`GraphicsAdapter::submit`] of what `cmds` holds, with `upload` (a buffer and bytes: a stream's upload arena) written at
    /// offset 0 of the buffer before the list's own writes; `cmds` is left empty. The default moves the list out and copies the
    /// upload into it; an adapter that encodes the work from where it is overrides it, so that neither the upload is copied nor
    /// the list's vectors are given up (the caller records its next submission into them).
    fn submit_from(&self, upload: Option<(BufferId, &[u8])>, cmds: &mut CommandList) -> SubmissionId {
        let mut list = std::mem::take(cmds);
        if let Some((buffer, data)) = upload {
            list.writes.insert(0, crate::BufferWrite { buffer, offset: 0, data: data.to_vec() });
        }
        self.submit(list)
    }

    /// Memory for a stream's next upload arena (`len` bytes) that [`GraphicsAdapter::submit_from`] takes where it is: memory
    /// shared with the process that runs the work, so the upload is not copied on its way there. It is the caller's to write
    /// until the `submit_from` whose upload starts at it (then the adapter's: the caller asks for new memory for the next
    /// arena). `None` (the default): the caller uses memory of its own.
    fn arena_memory(&self, len: usize) -> Option<std::ptr::NonNull<u8>> {
        let _ = len;
        None
    }

    /// Gives back arena memory of [`GraphicsAdapter::arena_memory`] that will not be submitted (a stream that goes away).
    fn arena_memory_unused(&self, memory: std::ptr::NonNull<u8>) {
        let _ = memory;
    }

    /// Copies `src` into a staging buffer (in a submission of its own, after every earlier one) and maps it.
    fn readback(&self, src: &ReadSource) -> Readback;
    /// The data of a completed readback (`None`: not complete, failed or unknown); releases the readback.
    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>>;
    /// Abandons a readback (completed or not).
    fn release_readback(&self, id: ReadbackId);
    /// A future completing when all work submitted so far is done (`queue.onSubmittedWorkDone`).
    fn on_submitted_work_done(&self) -> FutureId;

    /// Whether the future has completed (never blocks; processes pending events).
    fn poll(&self, future: FutureId) -> bool;
    /// Blocks until the future completes or `timeout_ns` elapses (`u64::MAX`: no timeout).
    fn wait(&self, future: FutureId, timeout_ns: u64) -> WaitResult;
    /// Forgets a future (its result is no longer needed).
    fn release_future(&self, future: FutureId);
    /// When a completed future completed, in nanoseconds on the platform's clock ([`crate::now_us`]), where the backend
    /// notes it (the browser: the time its promise resolved); `None` when it is not complete or the backend does not know.
    fn completed_at_ns(&self, future: FutureId) -> Option<u64> {
        let _ = future;
        None
    }

    /// The reason the device was lost, if it was.
    fn device_lost(&self) -> Option<LostReason>;
    /// Uncaptured WebGPU errors since the last call (GL routes them to KHR_debug messages).
    fn take_errors(&self) -> Vec<String>;
    /// The errors that have already arrived, without waiting for work in flight to be looked at: WebGPU reports errors
    /// asynchronously, so a caller that only forwards them (a debug message) need not stop for them. An adapter whose device
    /// is in another process answers from what that process has published; the others answer as [`Self::take_errors`].
    fn take_errors_async(&self) -> Vec<String> {
        self.take_errors()
    }
    /// The number of GPU memory allocations that failed so far (out of memory), counting from the creation of the
    /// adapter; it only grows. A buffer or texture whose creation failed is an invalid object: every command buffer that
    /// uses it is dropped by WebGPU, so whatever the work was to write reads back stale. Callers note the count before
    /// allocating and report an allocation failure (`GL_OUT_OF_MEMORY`, `VK_ERROR_OUT_OF_DEVICE_MEMORY`) when it grew.
    ///
    /// The count covers every buffer or texture of [`LARGE_ALLOCATION`] bytes or more created before the call, and every
    /// out-of-memory error the device reported by then (an adapter whose device is in another process waits for that
    /// process to have handled a large creation). The default (an adapter that cannot tell) is 0.
    fn out_of_memory_count(&self) -> u64 {
        0
    }
    /// [`Self::out_of_memory_count`] without waiting for anything (the failures already known): cheap enough to call
    /// after every command.
    fn out_of_memory_count_async(&self) -> u64 {
        self.out_of_memory_count()
    }

    /// A presentation surface (readback fallback: see [`SurfaceDesc`]).
    fn create_surface(&self, desc: &SurfaceDesc) -> SurfaceId;
    /// Presents `texture` (same size and format as the surface) on the surface.
    fn present(&self, surface: SurfaceId, texture: TextureId) -> Presented;
    fn release_surface(&self, surface: SurfaceId);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_readback_layout() {
        let src = ReadSource::Texture {
            texture: TextureId(1),
            mip_level: 0,
            origin: Origin3d::default(),
            size: Extent3d::d2(65, 3),
            aspect: TextureAspect::All,
            bytes_per_texel: 4,
        };
        assert_eq!(src.layout(), (512, 3, 1536));
        assert_eq!(align_up(1, 4), 4);
        assert_eq!(align_up(256, 256), 256);
    }
}

#[cfg(test)]
mod info_tests {
    use super::AdapterInfo;

    #[test]
    fn renderer_names_the_gpu_and_the_browser() {
        let mut i = AdapterInfo::default();
        assert_eq!(i.renderer("1.0.0-beta"), "Twilight [1.0.0-beta] <-> WebGPU");
        i.vendor = "nvidia".into();
        i.architecture = "ada".into();
        i.device = "0x2684".into();
        assert_eq!(i.renderer("1.0.0-beta"), "Twilight [1.0.0-beta] <-> nvidia ada 0x2684");
        i.description = "NVIDIA GeForce RTX 4090".into();
        i.browser = "Chrome 143".into();
        assert_eq!(i.renderer("1.0.0-beta"), "Twilight [1.0.0-beta] <-> NVIDIA GeForce RTX 4090 [Chrome 143]");
        assert_eq!(i.renderer("1.2.3"), "Twilight [1.2.3] <-> NVIDIA GeForce RTX 4090 [Chrome 143]");
    }
}
