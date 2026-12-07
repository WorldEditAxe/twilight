//! [`gpu::GraphicsAdapter`] over Dawn's C API (`webgpu.h`), for the desktop libGL.
//!
//! * `ffi` is the generated binding (see `gen-ffi.sh`); `convert` maps the `gpu` enums to it with explicit tables.
//! * `instance` bootstraps instance / adapter / device and installs the error and device-lost callbacks, which
//!   write into a [`instance::Shared`] with locks of their own.
//! * `tables` holds the handle tables and the state behind the one main lock: every Dawn call is made with it
//!   held (Dawn's native API is not thread-safe without implicit device synchronization). A wait releases it
//!   between short slices.
//! * `create` builds objects, `encode` replays a [`CommandList`], `futures` implements readbacks and waiting.
//!
//! Surfaces are the readback fallback only: [`GraphicsAdapter::present`] reads the texture back.

#[cfg(not(feature = "browser"))]
pub mod env;
#[cfg(not(feature = "browser"))]
pub mod ffi;
#[cfg(feature = "browser")]
#[path = "ffi_browser.rs"]
pub mod ffi;

mod convert;
mod create;
#[cfg(not(feature = "browser"))]
mod diskcache;
mod encode;
mod futures;
mod instance;
#[cfg(not(feature = "browser"))]
mod oom;
#[cfg(not(feature = "browser"))]
mod pending;
#[cfg(not(feature = "browser"))]
mod profile;
mod tables;
#[cfg(not(feature = "browser"))]
mod upload;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use gpu::*;

use crate::instance::Shared;
use crate::tables::{Inner, Tables};

/// How to bring Dawn up.
#[derive(Clone, Debug, Default)]
pub struct DawnOptions {
    /// `"vulkan"` or `"null"`. `None`: the environment variable `TWILIGHT_DAWN_BACKEND`, else Vulkan.
    pub backend: Option<String>,
    /// Dawn toggles to enable (names as in Dawn, e.g. `"disable_robustness"`).
    pub toggles_enable: Vec<String>,
    /// Dawn toggles to disable.
    pub toggles_disable: Vec<String>,
    /// Initializes embedding-specific thread state before bootstrap. Native EGL
    /// shims use this to forward the GPU driver's own EGL calls on the worker.
    pub bootstrap_thread_init: Option<fn()>,
}

/// The adapter: one Dawn device, shared by every context of the process.
pub struct DawnAdapter {
    inner: Mutex<Inner>,
    shared: Arc<Shared>,
    limits: Limits,
    features: Features,
    info: AdapterInfo,
}

impl DawnAdapter {
    /// Creates the instance, adapter and device. Errors are human-readable strings (no adapter, device refused).
    pub fn new(opts: &DawnOptions) -> Result<DawnAdapter, String> {
        let shared = Arc::new(Shared::default());
        let b = instance::boot(opts, &shared)?;
        let inner = Inner {
            instance: b.instance,
            adapter: b.adapter,
            device: b.device,
            queue: b.queue,
            tables: Tables::default(),
            futures: HashMap::new(),
            readbacks: HashMap::new(),
            staging_pool: Vec::new(),
            staging_pool_bytes: 0,
            staging_zombies: Vec::new(),
            next_future: 0,
            next_readback: 0,
            submissions: 0,
            released_since_tick: 0,
            split_interleaved_texture_copies: b.info.backend == "vulkan" && b.info.vendor.eq_ignore_ascii_case("nvidia"),
            oom_failed_at: None,
            #[cfg(not(feature = "browser"))]
            uploads: Default::default(),
            #[cfg(not(feature = "browser"))]
            gpu_profiler: profile::GpuProfiler::new(b.features.has(Feature::TimestampQuery)),
            shared: shared.clone(),
        };
        Ok(DawnAdapter { inner: Mutex::new(inner), shared, limits: b.limits, features: b.features, info: b.info })
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Drop for DawnAdapter {
    fn drop(&mut self) {
        let g = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        #[cfg(not(feature = "browser"))]
        if let Some(mut profiler) = g.gpu_profiler.take() {
            profiler.collect(g.instance, true);
        }
        let recs: Vec<_> = g.readbacks.keys().copied().collect();
        for id in recs {
            g.release_readback(ReadbackId(id));
        }
        g.clear_staging_pool();
        #[cfg(not(feature = "browser"))]
        // SAFETY: under the (exclusive) lock, before the device is destroyed.
        unsafe {
            g.uploads.clear()
        };
        g.tables.release_all();
        // SAFETY: the objects are released once, children before parents; the `Shared` the device callbacks use
        // is leaked on purpose, so a callback firing during teardown stays valid.
        unsafe {
            ffi::wgpuQueueRelease(g.queue);
            ffi::wgpuDeviceDestroy(g.device);
            ffi::wgpuDeviceRelease(g.device);
            ffi::wgpuAdapterRelease(g.adapter);
            ffi::wgpuInstanceRelease(g.instance);
        }
    }
}

impl GraphicsAdapter for DawnAdapter {
    fn limits(&self) -> &Limits {
        &self.limits
    }
    fn features(&self) -> Features {
        self.features
    }
    fn info(&self) -> &AdapterInfo {
        &self.info
    }

    fn create_buffer(&self, desc: &BufferDesc) -> BufferId {
        #[cfg(feature = "browser")]
        {
            self.lock().create_buffer(desc)
        }
        // (Checked for running out of memory, and tried again: see `oom`.)
        #[cfg(not(feature = "browser"))]
        {
            self.create_robust("buffer", desc.label, desc.size, |g| g.make_buffer(desc), ffi::wgpuBufferRelease, |g, p| g.keep_buffer(desc, p))
        }
    }
    fn create_texture(&self, desc: &TextureDesc) -> TextureId {
        #[cfg(feature = "browser")]
        {
            self.lock().create_texture(desc)
        }
        #[cfg(not(feature = "browser"))]
        {
            self.create_robust("texture", desc.label, gpu::texture_bytes(desc), |g| g.make_texture(desc), ffi::wgpuTextureRelease, |g, p| {
                TextureId(g.tables.textures.insert(p))
            })
        }
    }
    fn create_texture_view(&self, texture: TextureId, desc: &TextureViewDesc) -> TextureViewId {
        self.lock().create_texture_view(texture, desc)
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> SamplerId {
        self.lock().create_sampler(desc)
    }
    fn create_shader_module(&self, desc: &ShaderModuleDesc) -> ShaderModuleId {
        self.lock().create_shader_module(desc)
    }
    fn create_bind_group_layout(&self, desc: &BindGroupLayoutDesc) -> BindGroupLayoutId {
        self.lock().create_bind_group_layout(desc)
    }
    fn create_pipeline_layout(&self, desc: &PipelineLayoutDesc) -> PipelineLayoutId {
        self.lock().create_pipeline_layout(desc)
    }
    fn create_render_pipeline(&self, desc: &RenderPipelineDesc) -> RenderPipelineId {
        self.lock().create_render_pipeline(desc)
    }
    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> ComputePipelineId {
        self.lock().create_compute_pipeline(desc)
    }
    fn create_bind_group(&self, desc: &BindGroupDesc) -> BindGroupId {
        self.lock().create_bind_group(desc)
    }
    fn create_query_set(&self, desc: &QuerySetDesc) -> QuerySetId {
        self.lock().create_query_set(desc)
    }
    fn release(&self, resource: Resource) {
        let mut g = self.lock();
        let memory = matches!(resource, Resource::Buffer(_) | Resource::Texture(_));
        // A buffer is destroyed after the staged copies into it are submitted.
        if matches!(resource, Resource::Buffer(_)) {
            g.submit_uploads();
        }
        g.tables.release(resource);
        // Dawn frees the memory of a destroyed buffer or texture once a submission after the destruction has finished,
        // which happens on its own only while work is submitted: a program that creates and destroys many objects
        // without submitting would fill the GPU memory (every Vulkan device creates an upload arena, for one).
        if memory {
            g.released_since_tick += 1;
            if g.released_since_tick >= 16 {
                g.released_since_tick = 0;
                crate::create::note_event("release tick");
                #[cfg(not(feature = "browser"))]
                // SAFETY: the device is live and used under the main lock.
                unsafe {
                    crate::ffi::wgpuQueueSubmit(g.queue, 0, std::ptr::null());
                    crate::ffi::wgpuDeviceTick(g.device);
                }
            }
        }
    }

    fn write_buffer(&self, buffer: BufferId, offset: u64, data: &[u8]) {
        self.lock().write_buffer(buffer, offset, data);
    }
    fn submit(&self, cmds: CommandList) -> SubmissionId {
        self.lock().submit(&cmds)
    }
    /// The upload (a stream's arena) is written from where it is, and the list keeps its vectors.
    fn submit_from(&self, upload: Option<(BufferId, &[u8])>, cmds: &mut CommandList) -> SubmissionId {
        let mut g = self.lock();
        if let Some((buffer, data)) = upload {
            g.write_buffer(buffer, 0, data);
        }
        let id = g.submit(cmds);
        drop(g);
        cmds.writes.clear();
        cmds.commands.clear();
        id
    }

    fn readback(&self, src: &ReadSource) -> Readback {
        self.lock().readback(src)
    }
    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        self.lock().take_readback(id)
    }
    fn release_readback(&self, id: ReadbackId) {
        self.lock().release_readback(id);
    }
    fn on_submitted_work_done(&self) -> FutureId {
        self.lock().on_submitted_work_done()
    }

    fn poll(&self, future: FutureId) -> bool {
        self.poll_impl(future)
    }
    fn wait(&self, future: FutureId, timeout_ns: u64) -> WaitResult {
        self.wait_impl(future, timeout_ns)
    }
    fn release_future(&self, future: FutureId) {
        self.lock().release_future(future);
    }

    fn device_lost(&self) -> Option<LostReason> {
        self.shared.lost.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    fn take_errors(&self) -> Vec<String> {
        std::mem::take(&mut *self.shared.errors.lock().unwrap_or_else(|e| e.into_inner()))
    }
    /// Exact in this process: a creation knows its outcome before it returns (see `oom`).
    fn out_of_memory_count(&self) -> u64 {
        self.shared.oom_count()
    }

    fn create_surface(&self, desc: &SurfaceDesc) -> SurfaceId {
        SurfaceId(self.lock().tables.surfaces.insert(desc.clone()))
    }
    fn present(&self, surface: SurfaceId, texture: TextureId) -> Presented {
        let mut g = self.lock();
        let desc = g.tables.surfaces.get(surface.0).cloned();
        let (width, height, format) = match desc {
            Some(d) => (d.width, d.height, d.format),
            None => {
                g.bad_handle("present: unknown surface");
                (1, 1, TextureFormat::Rgba8Unorm)
            }
        };
        let src = ReadSource::Texture {
            texture,
            mip_level: 0,
            origin: Origin3d::default(),
            size: Extent3d::d2(width, height),
            aspect: TextureAspect::All,
            bytes_per_texel: format.bytes_per_texel(),
        };
        Presented::Readback(g.readback(&src))
    }
    fn release_surface(&self, surface: SurfaceId) {
        self.lock().tables.surfaces.remove(surface.0);
    }
}
