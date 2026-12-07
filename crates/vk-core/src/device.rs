//! `VkDevice` and `VkQueue`: the shared state every object of a device refers to.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use gpu::{
    BindGroupDesc, BindGroupId, BindGroupLayoutDesc, BindGroupLayoutRef, BindingType, BufferDesc, BufferId, CommandStream, Extent3d, Lru,
    ObjectCache, Resource, SampleType, SharedAdapter, TextureAspect, TextureDesc, TextureDimension, TextureFormat,
    TextureViewDesc, TextureViewId, ViewDimension, WaitResult,
};
use vk_types::*;

use crate::bda::AddressSpace;
use crate::descriptor::{BgKey, CachedBindGroup, GroupEntry};
use crate::instance::PhysicalDevice;
use crate::resource::Buffer;
use crate::sync::SubmitBatch;
use crate::util::lock;

/// Bind groups kept per device.
const BIND_GROUP_CACHE: usize = 16384;
/// State record blocks kept by [`Device::state_records`].
const STATE_RECORD_CACHE: usize = 8192;

/// The sampler / image state records of the state slots of draws and dispatches (see `Exec::state_slot`): records that
/// only depend on the descriptors of the bound sets, by (pipeline, bind point, (id, version) of each set they read).
pub struct StateRecordCache {
    /// Whether every record of a pipeline (by id) is such a record.
    pub pure: gpu::FxHashMap<u64, bool>,
    pub records: Lru<(u64, usize, Vec<(u64, u64)>), Vec<u8>>,
}

/// What the application enabled at `vkCreateDevice`.
#[derive(Clone, Default)]
pub struct Enabled {
    pub extensions: Vec<String>,
    pub timeline_semaphore: bool,
    pub host_query_reset: bool,
    pub imageless_framebuffer: bool,
    pub dynamic_rendering: bool,
    /// The names of the enabled members of the feature structures (see [`crate::features`]).
    pub features: gpu::FxHashSet<&'static str>,
    /// Where the device reports its memory objects (`VK_EXT_device_memory_report`).
    pub memory_report: Option<crate::debug_ext::MemoryReportSink>,
    /// The physical devices of the device group the device was made for (`VkDeviceGroupDeviceCreateInfo`; 0: not given, one).
    pub group_devices: u32,
}

impl Enabled {
    /// How many physical devices the logical device spans.
    pub fn group_size(&self) -> u32 {
        self.group_devices.max(1)
    }

    pub fn has_feature(&self, name: &str) -> bool {
        self.features.contains(name)
    }

    /// Whether the color components of the sRGB vertex formats are read as linear values: always, which is what
    /// `VK_KHR_maintenance10` requires and what a device without it should do too (the format says the values are sRGB encoded).
    pub fn linear_srgb_vertices(&self) -> bool {
        true
    }

    pub fn has_extension(&self, name: &str) -> bool {
        self.extensions.iter().any(|e| e == name)
    }
}

pub struct Device {
    pub physical: Arc<PhysicalDevice>,
    pub adapter: SharedAdapter,
    pub cache: Arc<ObjectCache>,
    pub stream: Mutex<CommandStream>,
    pub enabled: Enabled,
    pub bind_groups: Mutex<Lru<BgKey, CachedBindGroup>>,
    /// The texels of the images read by hand (see `crate::bindless`).
    pub bindless: Mutex<crate::bindless::Store>,
    /// The draw templates the batches leave for the next (see `exec::template`).
    pub draw_templates: Mutex<Option<crate::exec::TemplateStore>>,
    pub state_records: Mutex<StateRecordCache>,
    next_id: AtomicU64,
    host_buffers: Mutex<Vec<Weak<Buffer>>>,
    parked: Mutex<VecDeque<SubmitBatch>>,
    /// Held while the parked batches run: a call that returns has seen every batch queued before it run (or wait for a semaphore).
    running: Mutex<()>,
    /// Handles of the queues (`Dispatchable<Queue>`), freed with the device.
    pub queues: Mutex<Vec<usize>>,
    group_ids: Mutex<HashMap<(BindGroupLayoutDesc, String), u64>>,
    empty_group: OnceLock<(BindGroupLayoutRef, BindGroupId)>,
    /// What a null descriptor (nullDescriptor) is bound as: a zeroed buffer, and 1x1 textures by binding type.
    null_buffers: Mutex<HashMap<(u64, u32), BufferId>>,
    null_views: Mutex<HashMap<(BindingType, u32, [u32; 4]), TextureViewId>>,
    /// The sampler a descriptor that was never written is bound as: a nearest one, and a comparison one.
    null_samplers: [OnceLock<gpu::SamplerId>; 2],
    /// Pipelines and samplers of scaled blits.
    pub blit: Mutex<crate::blit::BlitCache>,
    /// Pipelines of the manual multisample resolves and copies.
    pub resolve: Mutex<crate::resolve::ResolveCache>,
    /// Pipelines of the copies between natively multisampled stand-ins and the sample layers (see [`crate::native_ms`]).
    pub native_ms: Mutex<crate::native_ms::Cache>,
    /// Pipelines of the clears of a part of the attachments.
    pub clear: Mutex<crate::clear::ClearCache>,
    /// Pipelines of the compute-shader transfers.
    pub transfer: Mutex<crate::transfer::TransferCache>,
    /// Pipelines of the draws that write depth from a buffer.
    pub depth_write: Mutex<crate::depthwrite::DepthWriteCache>,
    /// Pipelines of the draws that write the packed color formats from a buffer.
    pub packed_write: Mutex<crate::packedwrite::PackedWriteCache>,
    /// Pipelines of the integer copies of scaled images.
    pub scaled: Mutex<crate::scaled::ScaledCache>,
    /// The pipelines made for bound shader objects.
    pub shader_pipelines: Mutex<crate::shader_object::PipelineCache>,
    /// The names and tags the application gave objects (`VK_EXT_debug_marker`).
    pub names: crate::debug_ext::ObjectNames,
    /// The ranges the objects were told bound to (`VK_EXT_device_address_binding_report`), by (object type, handle).
    pub address_bindings: Mutex<std::collections::HashMap<(VkObjectType, u64), (u64, u64)>>,
    /// Whether the report of the device's loss was given out (`VK_KHR_device_fault`).
    pub faults: crate::misc_ext::FaultState,
    /// The marker of the last `vkCmdSetCheckpointNV` that ran (`VK_NV_device_diagnostic_checkpoints`).
    pub checkpoint: Mutex<Option<usize>>,
    /// Whether an application holds the profiling lock (`VK_KHR_performance_query`).
    pub profiling_lock: std::sync::atomic::AtomicBool,
    /// What the pipelines were made from, for the extensions that ask (`VK_KHR_pipeline_executable_properties` and others).
    pub pipeline_records: crate::pipeline_ext::Records,
    /// The device addresses of the memory allocated with the device address flag (`VK_KHR_buffer_device_address`).
    pub addresses: Arc<AddressSpace>,
    /// The WebGPU buffer shaders reach those addresses through.
    pub arena_gpu: crate::bda_gpu::ArenaGpu,
    /// The fault buffer of the shaders that can abort, and what an abort left in it (`VK_KHR_shader_abort`).
    pub abort_gpu: crate::abort_gpu::AbortGpu,
    /// The invocation counter and the sum pipelines of exact occlusion and fragment invocation queries (see [`crate::exact_count`]).
    pub exact_gpu: crate::exact_count::ExactGpu,
    /// The lock of the 64-bit atomic operations of the shaders (see [`crate::lock_gpu`]).
    pub lock_gpu: crate::lock_gpu::LockGpu,
    /// The buffers of the constant pools of the shaders (see [`crate::consts_gpu`]).
    pub consts_gpu: crate::consts_gpu::ConstsGpu,
    /// The records of the fragments multisampled draws shade, and the epochs of the draws (see [`crate::ms_gpu`]).
    pub ms_gpu: crate::ms_gpu::MsGpu,
    /// The groups of sparse buffers that hold the same contents (see [`crate::sparse_bind::AliasGroup`]).
    alias_groups: Mutex<Vec<Arc<crate::sparse_bind::AliasGroup>>>,
    /// The sparse buffers with ranges bound to the same memory.
    aliased_buffers: Mutex<Vec<Weak<Buffer>>>,
    /// Buffers of zeros (nothing writes them) that the parts of a sparse image that are not bound are written from.
    zero_sources: Mutex<Vec<Arc<Buffer>>>,
    /// The stencil-only images bound to memory since the commands last ran: their textures take zeros before any command names them
    /// (see [`Device::take_fresh_stencil`]).
    fresh_stencil: Mutex<Vec<Weak<crate::resource::Image>>>,
    /// GPU objects whose owners were dropped while the stream was locked, released after the batch that holds it (see [`Device::release_dropped`]).
    deferred_releases: Mutex<Vec<Resource>>,
    /// The image views and samplers the descriptors in descriptor buffers name by number (`VK_EXT_descriptor_buffer`).
    pub desc_objects: crate::descbuf::Objects,
    /// The image views and samplers that descriptors written to descriptor heaps (`VK_EXT_descriptor_heap`) name.
    pub heap_objects: crate::heap::Objects,
    /// The state each queue's last submission left for the next to inherit, by queue (`VK_NV_command_buffer_inheritance`).
    pub inherited: Mutex<HashMap<u64, crate::exec::Inherited>>,
    /// The compute pipelines named by addresses and the shader groups of the graphics pipelines (`VK_NV_device_generated_commands`).
    pub generated_nv: crate::dgc_nv::Registry,
    /// The size of the windows a storage binding of a pipeline with 64-bit indexing is spread over (see [`crate::windows`]).
    pub windows: crate::windows::Geometry,
    /// The pipelines that predicate conditional rendering on the GPU (`VK_EXT_conditional_rendering`, see `exec`).
    pub gate_pipelines: std::sync::OnceLock<gpu::GatePipelines>,
}

/// Devices created and not yet dropped (a debugging aid: a destroyed device that stays alive keeps its GPU objects).
static LIVE_DEVICES: AtomicUsize = AtomicUsize::new(0);

impl Drop for Device {
    fn drop(&mut self) {
        for r in std::mem::take(&mut *lock(&self.deferred_releases)) {
            self.adapter.release(r);
        }
        let live = LIVE_DEVICES.fetch_sub(1, Ordering::Relaxed) - 1;
        crate::util::diag(&format!("device dropped, {live} live"));
    }
}

impl Device {
    pub fn new(physical: Arc<PhysicalDevice>, enabled: Enabled) -> Arc<Device> {
        let windows = crate::windows::Geometry::from_env(physical.adapter.limits());
        Device::with_windows(physical, enabled, windows)
    }

    /// A device whose windows have the geometry `windows` (tests make them small, see [`crate::windows`]).
    pub fn with_windows(physical: Arc<PhysicalDevice>, enabled: Enabled, windows: crate::windows::Geometry) -> Arc<Device> {
        let adapter = physical.device_adapter();
        let live = LIVE_DEVICES.fetch_add(1, Ordering::Relaxed) + 1;
        crate::util::diag(&format!("device created, {live} live"));
        let device = Arc::new(Device {
            cache: Arc::new(ObjectCache::new()),
            stream: Mutex::new(CommandStream::new(adapter.clone())),
            adapter,
            physical,
            enabled,
            bind_groups: Mutex::new(Lru::new(BIND_GROUP_CACHE)),
            bindless: Mutex::new(Default::default()),
            draw_templates: Mutex::new(None),
            state_records: Mutex::new(StateRecordCache { pure: Default::default(), records: Lru::new(STATE_RECORD_CACHE) }),
            next_id: AtomicU64::new(1),
            host_buffers: Mutex::new(Vec::new()),
            parked: Mutex::new(VecDeque::new()),
            running: Mutex::new(()),
            queues: Mutex::new(Vec::new()),
            group_ids: Mutex::new(HashMap::new()),
            empty_group: OnceLock::new(),
            null_buffers: Mutex::new(HashMap::new()),
            null_views: Mutex::new(HashMap::new()),
            null_samplers: [OnceLock::new(), OnceLock::new()],
            blit: Mutex::new(Default::default()),
            resolve: Mutex::new(Default::default()),
            native_ms: Mutex::new(Default::default()),
            clear: Mutex::new(Default::default()),
            transfer: Mutex::new(Default::default()),
            depth_write: Mutex::new(Default::default()),
            packed_write: Mutex::new(Default::default()),
            scaled: Mutex::new(Default::default()),
            shader_pipelines: Mutex::new(Default::default()),
            names: Default::default(),
            address_bindings: Default::default(),
            faults: Default::default(),
            checkpoint: Mutex::new(None),
            profiling_lock: Default::default(),
            pipeline_records: Default::default(),
            addresses: Arc::new(AddressSpace::new()),
            arena_gpu: Default::default(),
            abort_gpu: Default::default(),
            exact_gpu: Default::default(),
            lock_gpu: Default::default(),
            consts_gpu: Default::default(),
            ms_gpu: Default::default(),
            alias_groups: Mutex::new(Vec::new()),
            aliased_buffers: Mutex::new(Vec::new()),
            zero_sources: Mutex::new(Vec::new()),
            fresh_stencil: Mutex::new(Vec::new()),
            deferred_releases: Mutex::new(Vec::new()),
            desc_objects: Default::default(),
            heap_objects: Default::default(),
            inherited: Default::default(),
            generated_nv: Default::default(),
            windows,
            gate_pipelines: Default::default(),
        });
        // (No address past what the shaders reach: the allocation asking for one reports that there is no memory for it.)
        device.addresses.set_limit(device.bda_arena_reach());
        device
    }

    /// A buffer of at least `bytes` zeros (kept for the next time).
    pub fn zero_source(self: &Arc<Self>, bytes: u64) -> Option<Arc<Buffer>> {
        let mut list = lock(&self.zero_sources);
        if let Some(b) = list.iter().find(|b| b.size >= bytes) {
            return Some(b.clone());
        }
        // (A buffer that is too small stays: commands that are recorded may still name it.)
        let buffer = Buffer::with_flags(self, bytes.next_power_of_two().max(crate::sparse::BLOCK_BYTES), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_CREATE_SPARSE_BINDING_BIT).ok()?;
        buffer.set_strict(false);
        list.push(buffer.clone());
        Some(buffer)
    }

    /// Drops the zero buffers. A buffer names its device, so the device is not freed while it holds them: `vkDestroyDevice` lets go.
    /// Releases `r` once the commands recorded so far are submitted: for what an object does when it is dropped, which the stream's commands may
    /// still name. The thread that drops the last reference may be the one that records them (an executor that lets go of the memory of a
    /// sparse resource after it recorded a copy to the memory's backing buffer): a free stream takes `r` at once, a locked one gets it at the
    /// end of the batch that holds it ([`Device::release_deferred`]).
    pub fn release_dropped(&self, r: Resource) {
        match self.stream.try_lock() {
            Ok(mut stream) => stream.release_after_submit(r),
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner().release_after_submit(r),
            Err(std::sync::TryLockError::WouldBlock) => lock(&self.deferred_releases).push(r),
        }
    }

    /// Hands `stream` what [`Device::release_dropped`] kept for the batch that has just been flushed.
    pub fn release_deferred(&self, stream: &mut CommandStream) {
        for r in std::mem::take(&mut *lock(&self.deferred_releases)) {
            stream.release_after_submit(r);
        }
    }

    /// Lists a stencil-only image whose texture was just made.
    pub fn note_fresh_stencil(&self, image: &Arc<crate::resource::Image>) {
        lock(&self.fresh_stencil).push(Arc::downgrade(image));
    }

    /// The stencil-only images bound since this was last called, that are still there.
    pub fn take_fresh_stencil(&self) -> Vec<Arc<crate::resource::Image>> {
        std::mem::take(&mut *lock(&self.fresh_stencil)).into_iter().filter_map(|w| w.upgrade()).collect()
    }

    pub fn release_zero_sources(&self) {
        lock(&self.zero_sources).clear();
    }

    /// Lists a sparse buffer with ranges bound to the same memory.
    pub fn register_aliased_buffer(&self, buffer: &Arc<Buffer>) {
        let mut list = lock(&self.aliased_buffers);
        list.retain(|w| w.strong_count() > 0);
        if !list.iter().any(|w| w.as_ptr() == Arc::as_ptr(buffer)) {
            list.push(Arc::downgrade(buffer));
        }
    }

    /// The sparse buffers with ranges bound to the same memory.
    pub fn aliased_buffers(&self) -> Vec<Arc<Buffer>> {
        let mut list = lock(&self.aliased_buffers);
        list.retain(|w| w.strong_count() > 0);
        list.iter().filter_map(Weak::upgrade).collect()
    }

    /// Lists a group of sparse buffers that hold the same contents.
    pub fn register_alias_group(&self, group: &Arc<crate::sparse_bind::AliasGroup>) {
        lock(&self.alias_groups).push(group.clone());
    }

    /// The groups of sparse buffers that hold the same contents (the ones with fewer than two buffers left are dropped).
    pub fn alias_groups(&self) -> Vec<Arc<crate::sparse_bind::AliasGroup>> {
        let mut groups = lock(&self.alias_groups);
        groups.retain(|g| g.live() > 1);
        groups.clone()
    }

    /// A number that is equal for equal bind group layouts filled from the same descriptors (bind group cache key): two
    /// pipelines of the same WebGPU layout may take their bindings from different descriptors of a set.
    pub fn intern_group(&self, desc: &BindGroupLayoutDesc, entries: &[GroupEntry]) -> u64 {
        let key = (desc.clone(), format!("{entries:?}"));
        let mut m = lock(&self.group_ids);
        if let Some(id) = m.get(&key) {
            return *id;
        }
        let id = self.next_id();
        m.insert(key, id);
        id
    }

    /// The alignment of the state records and draw blocks of the pipelines with a draw block in the arena: the device's alignment of
    /// the offsets of storage bindings (at least 16 bytes, the alignment of the records' `vec4` members; at most 256, the alignment
    /// WebGPU guarantees).
    pub(crate) fn state_alignment(&self) -> usize {
        (self.adapter.limits().min_storage_buffer_offset_alignment as usize).clamp(16, 256).next_power_of_two()
    }

    /// A bind group with no bindings, for the groups of a pipeline layout that no shader uses.
    pub fn empty_group(&self) -> BindGroupId {
        self.empty_group
            .get_or_init(|| {
                let bgl = self.cache.bind_group_layout(&self.adapter, &BindGroupLayoutDesc { entries: Vec::new() });
                let g = self.adapter.create_bind_group(&BindGroupDesc { layout: bgl.id(), entries: Vec::new() });
                (bgl, g)
            })
            .1
    }

    /// The buffer a null buffer descriptor is bound as: zero bytes (shaders read zeros through its record), at least
    /// `size` of them (the pipeline's block needs that much), 256 or a power of two. `unique`: 0 for the buffer
    /// that bindings share, else the number of a buffer of its own (WebGPU rejects writable bindings that alias).
    pub fn null_buffer(&self, size: u64, unique: u32) -> BufferId {
        let size = size.max(256).next_power_of_two();
        *lock(&self.null_buffers).entry((size, unique)).or_insert_with(|| {
            self.adapter.create_buffer(&BufferDesc {
                label: "vk null buffer",
                size,
                usage: gpu::buffer_usage::STORAGE | gpu::buffer_usage::UNIFORM | gpu::buffer_usage::COPY_SRC,
            })
        })
    }

    /// The sampler a sampler descriptor that was never written is bound as (`comparison`: for a binding of comparison samplers).
    pub fn null_sampler(&self, comparison: bool) -> gpu::SamplerId {
        *self.null_samplers[comparison as usize].get_or_init(|| {
            let compare = comparison.then_some(gpu::CompareFunction::Always);
            self.adapter.create_sampler(&gpu::SamplerDesc { compare, ..Default::default() })
        })
    }

    /// The view a null image descriptor is bound as, for the texture binding `ty` of the pipeline's layout: a 1x1
    /// (6 layer for cubes) texture of a format that fits the binding, all zeros. `unique`: as for `null_buffer`.
    pub fn null_view(&self, ty: BindingType, unique: u32) -> Option<TextureViewId> {
        self.null_view_shaped(ty, unique, [1, 1, 0, 1])
    }

    /// [`Device::null_view`] with the size of a view that the binding's declaration does not fit: its width, height, depth or
    /// layers (0: as many as the type of view has by default) and levels. What the shader reads is zeros, but what it asks
    /// the view about (its size, its levels) is the view's.
    pub fn null_view_shaped(&self, ty: BindingType, unique: u32, shape: [u32; 4]) -> Option<TextureViewId> {
        let mut views = lock(&self.null_views);
        if let Some(v) = views.get(&(ty, unique, shape)) {
            return Some(*v);
        }
        let (format, dimension, multisampled, usage) = match ty {
            BindingType::Texture { sample_type, view_dimension, multisampled } => {
                let format = match sample_type {
                    SampleType::Float | SampleType::UnfilterableFloat => TextureFormat::Rgba8Unorm,
                    SampleType::Depth => TextureFormat::Depth32Float,
                    SampleType::Sint => TextureFormat::Rgba8Sint,
                    SampleType::Uint => TextureFormat::Rgba8Uint,
                };
                let usage = gpu::texture_usage::TEXTURE_BINDING | if multisampled { gpu::texture_usage::RENDER_ATTACHMENT } else { 0 };
                (format, view_dimension, multisampled, usage)
            }
            BindingType::StorageTexture { format, view_dimension, .. } => (format, view_dimension, false, gpu::texture_usage::STORAGE_BINDING),
            _ => return None,
        };
        let [width, height, depth, levels] = shape;
        let layers = match (dimension, depth) {
            (ViewDimension::Cube | ViewDimension::CubeArray, d) => d.max(6).next_multiple_of(6),
            (_, d) => d.max(1),
        };
        let tex = self.adapter.create_texture(&TextureDesc {
            label: "vk null image",
            size: Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: layers },
            mip_level_count: levels.max(1),
            sample_count: if multisampled { 4 } else { 1 },
            dimension: match dimension {
                ViewDimension::D1 => TextureDimension::D1,
                ViewDimension::D3 => TextureDimension::D3,
                _ => TextureDimension::D2,
            },
            format,
            usage,
            view_formats: Vec::new(),
        });
        let view = self.adapter.create_texture_view(
            tex,
            &TextureViewDesc {
                format: None,
                dimension: Some(dimension),
                aspect: TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: Some(levels.max(1)),
                base_array_layer: 0,
                array_layer_count: Some(match dimension {
                    ViewDimension::D3 => 1,
                    _ => layers,
                }),
            },
        );
        views.insert((ty, unique, shape), view);
        Some(view)
    }

    /// A unique number for cache keys.
    pub fn next_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    pub fn register_host_buffer(&self, b: &Arc<Buffer>) {
        let mut v = lock(&self.host_buffers);
        v.retain(|w| w.strong_count() > 0);
        if !v.iter().any(|w| w.as_ptr() == Arc::as_ptr(b)) {
            v.push(Arc::downgrade(b));
        }
    }

    fn host_buffers(&self) -> Vec<Arc<Buffer>> {
        lock(&self.host_buffers).iter().filter_map(Weak::upgrade).collect()
    }

    /// Uploads what the application wrote through mapped memory since the last submit (see [`crate::memory`]).
    pub fn sync_host_writes(&self, stream: &mut CommandStream) {
        let buffers = self.host_buffers();
        for b in &buffers {
            b.upload_host_changes(stream);
        }
        Self::host_sync_done(&buffers, &[]);
    }

    /// [`Device::sync_host_writes`] for what a batch uses: `scan` tells the parts of the buffers its commands name (see
    /// [`crate::hostsync`]), and only those are compared; a buffer nothing names costs nothing.
    pub fn sync_host_writes_for(&self, stream: &mut CommandStream, scan: impl FnOnce(&mut crate::hostsync::HostUses)) {
        let buffers = self.host_buffers();
        let candidates: Vec<&Arc<Buffer>> = buffers.iter().filter(|b| b.host_needs_sync()).collect();
        // The memories some of whose buffers were not compared whole stay pending.
        let mut partial: Vec<*const crate::memory::DeviceMemory> = Vec::new();
        if !candidates.is_empty() {
            let mut uses = crate::hostsync::HostUses::new(&candidates);
            if crate::hostsync::compare_everything() {
                uses.everything();
            } else {
                scan(&mut uses);
            }
            for (i, b) in candidates.iter().enumerate() {
                // (Nothing is executed into the stream yet: a buffer of gigabytes goes up in submitted parts.)
                match uses.span(i) {
                    Some((0, to)) if to >= b.gpu_size() => b.upload_host_changes_in_parts(stream, true),
                    span => {
                        if let Some((from, to)) = span {
                            b.upload_host_range_in_parts(stream, from, to, true);
                        }
                        partial.extend(b.host_memories().iter().map(Arc::as_ptr));
                    }
                }
            }
        }
        Self::host_sync_done(&buffers, &partial);
    }

    /// After a sync pass: an unmapped memory needs no further looking until it is mapped again (but for the ones in `partial`).
    fn host_sync_done(buffers: &[Arc<Buffer>], partial: &[*const crate::memory::DeviceMemory]) {
        let mut seen: Vec<*const crate::memory::DeviceMemory> = Vec::new();
        for b in buffers {
            for m in b.host_memories() {
                let p = Arc::as_ptr(&m);
                if !seen.contains(&p) {
                    seen.push(p);
                    if !partial.contains(&p) {
                        m.sync_done();
                    }
                }
            }
        }
    }

    /// Reads back the buffers in host-visible memory that the GPU may have written, into their shadows.
    ///
    /// A submission marks the buffers it writes while it records and queues its commands when it is done; the stream stays
    /// locked in between, so a read-back from another thread never takes the mark away before the commands it stands for.
    pub fn sync_gpu_writes(&self) {
        let _recorded = lock(&self.stream);
        for b in self.host_buffers() {
            b.download_gpu_writes();
        }
    }

    /// Releases a GPU object once the commands recorded so far are submitted.
    pub fn release_later(&self, stream: &mut CommandStream, r: Resource) {
        stream.release_after_submit(r);
    }

    /// Queues a batch and runs every batch that is ready. Returns the first error.
    pub fn submit(self: &Arc<Self>, batches: Vec<SubmitBatch>) -> VkResult {
        lock(&self.parked).extend(batches);
        self.run_parked()
    }

    /// Runs the parked batches whose waits are satisfied, in order per queue; repeats while that unblocks more.
    pub fn run_parked(self: &Arc<Self>) -> VkResult {
        // (Another thread that is running the batches runs this thread's too: wait for it, so that this call returns after them.)
        let _running = lock(&self.running);
        // (Deferred waits, `gpu::defer`: a batch that ran is not run again, so a wait in one cannot restart the call.)
        let _once = gpu::no_restart();
        let mut result = VK_SUCCESS;
        loop {
            let mut progressed = false;
            let mut blocked: Vec<u64> = Vec::new();
            let pending: Vec<SubmitBatch> = lock(&self.parked).drain(..).collect();
            let mut keep: VecDeque<SubmitBatch> = VecDeque::new();
            for batch in pending {
                if blocked.contains(&batch.queue) || !batch.ready() {
                    blocked.push(batch.queue);
                    keep.push_back(batch);
                    continue;
                }
                let r = crate::queue::execute_batch(self, batch);
                if r != VK_SUCCESS && result == VK_SUCCESS {
                    result = r;
                }
                progressed = true;
            }
            // New batches may have been queued by other threads meanwhile: keep the order.
            let mut parked = lock(&self.parked);
            keep.extend(parked.drain(..));
            *parked = keep;
            drop(parked);
            if !progressed {
                break;
            }
        }
        result
    }

    /// Whether batches are waiting for a semaphore.
    pub fn parked_batches(&self) -> usize {
        lock(&self.parked).len()
    }

    /// `vkDeviceWaitIdle` / `vkQueueWaitIdle`: everything submitted completes, and the shadows are current.
    pub fn wait_idle(&self) -> VkResult {
        // (A lost WebGPU device completes its waits at once: the loss is what is reported, every time.)
        if self.lost_known() {
            return VK_ERROR_DEVICE_LOST;
        }
        let f = self.adapter.on_submitted_work_done();
        let r = self.adapter.wait(f, u64::MAX);
        self.adapter.release_future(f);
        match r {
            WaitResult::Completed => {
                self.sync_gpu_writes();
                // (A shader that aborted lost the device: the call after its submission finds it so. So does a loss of the
                // WebGPU device while the work ran.)
                if self.lost() {
                    VK_ERROR_DEVICE_LOST
                } else {
                    VK_SUCCESS
                }
            }
            WaitResult::Lost => VK_ERROR_DEVICE_LOST,
            WaitResult::TimedOut | WaitResult::WouldBlock => VK_TIMEOUT,
        }
    }

    pub fn lost(&self) -> bool {
        self.adapter.device_lost().is_some() || self.abort_lost()
    }
}

/// `VkQueue`.
pub struct Queue {
    pub device: Arc<Device>,
    pub family: u32,
    pub index: u32,
    /// Unique per queue (orders batches per queue).
    pub id: u64,
}
