//! Handle tables: one handle map per object kind (handles are never reused), and the state that the
//! main lock protects.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::ptr::null_mut;
use std::sync::Arc;

use gpu::{Resource, SurfaceDesc};

use crate::ffi::*;
use crate::futures::{FutureRec, ReadbackRec};

/// Handle -> object map. Handles are allocated monotonically and NEVER reused (like `gpu-web`'s ids): the object
/// caches above the adapter (`gpu::cache`, per-context pipeline / bind group caches) key descriptors by handle, so a
/// reused handle would make a cached bind group or pipeline that references a released buffer / texture / view
/// look valid for the new object (GPU writes then go to the released object: e.g. an SSBO re-specified with
/// glBufferData read back stale values in KHR-GL46.constant_expressions).
pub struct Slab<T> {
    map: HashMap<u32, T, BuildHasherDefault<HandleHasher>>,
    next: u32,
}

impl<T> Default for Slab<T> {
    fn default() -> Self {
        Slab { map: HashMap::default(), next: 0 }
    }
}

impl<T> Slab<T> {
    /// Stores `v` and returns its handle (never 0, never one handed out before; wraps after 2^32 - 1 objects).
    pub fn insert(&mut self, v: T) -> u32 {
        loop {
            self.next = self.next.wrapping_add(1);
            if self.next != 0 && !self.map.contains_key(&self.next) {
                break;
            }
        }
        self.map.insert(self.next, v);
        self.next
    }

    pub fn get(&self, handle: u32) -> Option<&T> {
        self.map.get(&handle)
    }

    /// Frees `handle` and returns its content.
    pub fn remove(&mut self, handle: u32) -> Option<T> {
        self.map.remove(&handle)
    }

    /// Every live value (teardown).
    pub fn drain(&mut self) -> Vec<T> {
        self.map.drain().map(|(_, v)| v).collect()
    }
}

/// Hasher for the small integer handles (multiplicative; the handles are sequential).
#[derive(Default)]
pub struct HandleHasher(u64);

impl Hasher for HandleHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.0 = u64::from(n).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

impl<T> Slab<*mut T> {
    /// The pointer of `handle`, or null for an unknown / released / invalid handle.
    pub fn ptr(&self, handle: u32) -> *mut T {
        self.get(handle).copied().unwrap_or(null_mut())
    }
}

/// A pipeline: made, or still being compiled by Dawn's worker threads (see `pending`).
pub enum Pipe<T> {
    Ready(*mut T),
    #[cfg(not(feature = "browser"))]
    Pending(Arc<crate::pending::Pending>),
}

impl<T> Slab<Pipe<T>> {
    /// The pipeline of `handle` (waiting for its compile when it is not done), or null for an unknown / released /
    /// invalid / failed one.
    pub fn pipeline(&self, handle: u32) -> *mut T {
        match self.get(handle) {
            Some(Pipe::Ready(p)) => *p,
            #[cfg(not(feature = "browser"))]
            Some(Pipe::Pending(p)) => p.wait() as *mut T,
            None => null_mut(),
        }
    }
}

impl<T> Pipe<T> {
    /// The pointer to release now (null when there is none: the compile still running releases its pipeline itself).
    fn into_release(self) -> *mut T {
        match self {
            Pipe::Ready(p) => p,
            #[cfg(not(feature = "browser"))]
            Pipe::Pending(p) => p.abandon() as *mut T,
        }
    }
}

/// Every object kind. A stored null pointer is an *invalid object* (its creation failed on our side, e.g. a
/// view of an unknown texture); using it is skipped and reported.
#[derive(Default)]
pub struct Tables {
    pub buffers: Slab<WGPUBuffer>,
    pub textures: Slab<WGPUTexture>,
    pub views: Slab<WGPUTextureView>,
    pub samplers: Slab<WGPUSampler>,
    pub shaders: Slab<WGPUShaderModule>,
    pub bgls: Slab<WGPUBindGroupLayout>,
    pub pipeline_layouts: Slab<WGPUPipelineLayout>,
    pub render_pipelines: Slab<Pipe<WGPURenderPipelineImpl>>,
    pub compute_pipelines: Slab<Pipe<WGPUComputePipelineImpl>>,
    pub bind_groups: Slab<WGPUBindGroup>,
    pub query_sets: Slab<WGPUQuerySet>,
    pub surfaces: Slab<SurfaceDesc>,
}

impl Tables {
    /// Releases one object (buffers and textures are destroyed first).
    pub fn release(&mut self, r: Resource) {
        // SAFETY: each pointer was returned by the matching wgpu*Create* call, is released at most once (its slot
        // is emptied here), and is used under the main lock.
        unsafe {
            match r {
                Resource::Buffer(h) => {
                    if let Some(p) = self.buffers.remove(h.0).filter(|p| !p.is_null()) {
                        wgpuBufferDestroy(p);
                        wgpuBufferRelease(p);
                    }
                }
                Resource::Texture(h) => {
                    if let Some(p) = self.textures.remove(h.0).filter(|p| !p.is_null()) {
                        wgpuTextureDestroy(p);
                        wgpuTextureRelease(p);
                    }
                }
                Resource::TextureView(h) => {
                    if let Some(p) = self.views.remove(h.0).filter(|p| !p.is_null()) {
                        wgpuTextureViewRelease(p);
                    }
                }
                Resource::Sampler(h) => {
                    if let Some(p) = self.samplers.remove(h.0).filter(|p| !p.is_null()) {
                        wgpuSamplerRelease(p);
                    }
                }
                Resource::ShaderModule(h) => {
                    if let Some(p) = self.shaders.remove(h.0).filter(|p| !p.is_null()) {
                        wgpuShaderModuleRelease(p);
                    }
                }
                Resource::BindGroupLayout(h) => {
                    if let Some(p) = self.bgls.remove(h.0).filter(|p| !p.is_null()) {
                        wgpuBindGroupLayoutRelease(p);
                    }
                }
                Resource::PipelineLayout(h) => {
                    if let Some(p) = self.pipeline_layouts.remove(h.0).filter(|p| !p.is_null()) {
                        wgpuPipelineLayoutRelease(p);
                    }
                }
                Resource::RenderPipeline(h) => {
                    if let Some(p) = self.render_pipelines.remove(h.0).map(Pipe::into_release).filter(|p| !p.is_null()) {
                        wgpuRenderPipelineRelease(p);
                    }
                }
                Resource::ComputePipeline(h) => {
                    if let Some(p) = self.compute_pipelines.remove(h.0).map(Pipe::into_release).filter(|p| !p.is_null()) {
                        wgpuComputePipelineRelease(p);
                    }
                }
                Resource::BindGroup(h) => {
                    if let Some(p) = self.bind_groups.remove(h.0).filter(|p| !p.is_null()) {
                        wgpuBindGroupRelease(p);
                    }
                }
                Resource::QuerySet(h) => {
                    if let Some(p) = self.query_sets.remove(h.0).filter(|p| !p.is_null()) {
                        wgpuQuerySetDestroy(p);
                        wgpuQuerySetRelease(p);
                    }
                }
            }
        }
    }

    /// Releases every object (device teardown): dependents first, buffers and textures destroyed.
    pub fn release_all(&mut self) {
        // SAFETY: as in `release`: every live slot holds a pointer that is released exactly once.
        unsafe {
            for p in self.bind_groups.drain().into_iter().filter(|p| !p.is_null()) {
                wgpuBindGroupRelease(p);
            }
            for p in self.query_sets.drain().into_iter().filter(|p| !p.is_null()) {
                wgpuQuerySetDestroy(p);
                wgpuQuerySetRelease(p);
            }
            for p in self.render_pipelines.drain().into_iter().map(Pipe::into_release).filter(|p| !p.is_null()) {
                wgpuRenderPipelineRelease(p);
            }
            for p in self.compute_pipelines.drain().into_iter().map(Pipe::into_release).filter(|p| !p.is_null()) {
                wgpuComputePipelineRelease(p);
            }
            for p in self.pipeline_layouts.drain().into_iter().filter(|p| !p.is_null()) {
                wgpuPipelineLayoutRelease(p);
            }
            for p in self.bgls.drain().into_iter().filter(|p| !p.is_null()) {
                wgpuBindGroupLayoutRelease(p);
            }
            for p in self.shaders.drain().into_iter().filter(|p| !p.is_null()) {
                wgpuShaderModuleRelease(p);
            }
            for p in self.samplers.drain().into_iter().filter(|p| !p.is_null()) {
                wgpuSamplerRelease(p);
            }
            for p in self.views.drain().into_iter().filter(|p| !p.is_null()) {
                wgpuTextureViewRelease(p);
            }
            for p in self.textures.drain().into_iter().filter(|p| !p.is_null()) {
                wgpuTextureDestroy(p);
                wgpuTextureRelease(p);
            }
            for p in self.buffers.drain().into_iter().filter(|p| !p.is_null()) {
                wgpuBufferDestroy(p);
                wgpuBufferRelease(p);
            }
        }
        self.surfaces.drain();
    }
}

/// Everything the main lock protects: the Dawn objects and the tables. Dawn's native API is not thread-safe
/// without implicit device synchronization, so every call into it happens with this state locked.
pub struct Inner {
    pub instance: WGPUInstance,
    pub adapter: WGPUAdapter,
    pub device: WGPUDevice,
    pub queue: WGPUQueue,
    pub tables: Tables,
    pub futures: HashMap<u64, FutureRec>,
    pub readbacks: HashMap<u32, ReadbackRec>,
    /// Idle staging buffers `(size, buffer)` of finished readbacks.
    pub staging_pool: Vec<(u64, WGPUBuffer)>,
    pub staging_pool_bytes: u64,
    /// Released readbacks whose map request had not finished: the pool takes their buffers when it does.
    pub staging_zombies: Vec<(ReadbackRec, std::sync::Arc<crate::futures::OpState>)>,
    pub next_future: u64,
    pub next_readback: u32,
    pub submissions: u64,
    /// Buffers and textures released since the device last ticked (see `DawnAdapter::release`).
    pub released_since_tick: u32,
    pub split_interleaved_texture_copies: bool,
    /// When a buffer or texture creation last failed for good (out of memory, see `oom`).
    pub oom_failed_at: Option<std::time::Instant>,
    /// Large writes staged in buffers of our own (see `upload`).
    #[cfg(not(feature = "browser"))]
    pub(crate) uploads: crate::upload::Uploads,
    #[cfg(not(feature = "browser"))]
    pub(crate) gpu_profiler: Option<crate::profile::GpuProfiler>,
    pub shared: Arc<crate::instance::Shared>,
}

// SAFETY: the raw Dawn handles are only used while the owning `Mutex<Inner>` is held, one thread at a time.
unsafe impl Send for Inner {}
