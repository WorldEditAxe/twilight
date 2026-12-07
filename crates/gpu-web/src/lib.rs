//! [`WebAdapter`]: a `GraphicsAdapter` over the `twilight_gpu` wasm imports (see [`imports`]).
//!
//! Descriptors and command lists are encoded into `u32` word buffers (`gpu::wire`) in linear memory and
//! decoded by `js/gpu-imports.mjs`, which calls WebGPU. Object ids and future ids are allocated here, so no
//! import returns a handle. The only blocking primitive is `wait`: with JSPI the host suspends the wasm stack
//! while a promise settles, which is allowed only inside [`gpu::allow_blocking`] scopes.

pub mod imports;
mod logic;

use std::sync::{Mutex, MutexGuard};

use gpu::*;
use logic::{kind, plan_wait, take_outcome, wait_result, Ids, Readbacks, TakeOutcome, WaitPlan};

#[derive(Default)]
struct State {
    ids: Ids,
    readbacks: Readbacks,
    surfaces: Vec<(u32, SurfaceDesc)>,
    /// Reused encoding buffers.
    words: WireWriter,
    writes: Vec<u32>,
    /// What the call in a deferred-wait scope made, for its restart.
    replay: Replay,
}

/// The deferred-wait mode (`gpu::defer`, the browser without JSPI): a call that has to wait returns early and is run again
/// once the future it waited for completes (`gpu::defer_wait`). The readbacks and work-done futures one run made are kept,
/// and the next run, which asks for the same ones in the same order (nothing was submitted in between: one call at a time),
/// gets them back instead of starting new ones that it would have to wait for again. Data taken from a readback is kept too
/// (a run that took it may still be restarted by a later wait). Whatever the engine released is released when the call is
/// complete ([`WebAdapter::defer_finish`]).
#[derive(Default)]
struct Replay {
    /// Made by the previous run of the call and not asked for again yet.
    prev: Vec<Made>,
    /// Made (or got back) by this run.
    cur: Vec<Made>,
}

struct Made {
    key: MadeKey,
    readback: Option<Readback>,
    future: u32,
    /// The data of a readback that was taken.
    data: Option<Vec<u8>>,
    /// The engine released the future (or the readback): done with it once the call is.
    released: bool,
}

#[derive(PartialEq)]
enum MadeKey {
    WorkDone,
    /// The encoded source of a readback.
    Read(Vec<u32>),
}

impl Replay {
    /// The previous run's entry of `key` (the first one left), moved to this run's.
    fn again(&mut self, key: &MadeKey) -> Option<&Made> {
        let i = self.prev.iter().position(|m| m.key == *key)?;
        let mut m = self.prev.remove(i);
        m.released = false;
        self.cur.push(m);
        self.cur.last()
    }
}

/// The adapter of the browser backend. One per module instance.
pub struct WebAdapter {
    limits: Limits,
    features: Features,
    info: AdapterInfo,
    state: Mutex<State>,
}

impl Default for WebAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl WebAdapter {
    /// Reads the device's limits, features and adapter info through the imports.
    pub fn new() -> WebAdapter {
        let mut limits = Limits::default();
        for i in 0..Limits::NAMES.len() {
            let v = imports::limit(i as u32);
            if v.is_finite() && v >= 0.0 {
                limits.set_by_index(i, v as u64);
            }
        }
        let features: Features = Feature::ALL.iter().copied().filter(|f| imports::has_feature(*f as u32)).collect();
        let info = AdapterInfo {
            vendor: imports::adapter_info(0),
            architecture: imports::adapter_info(1),
            device: imports::adapter_info(2),
            description: imports::adapter_info(3),
            backend: imports::adapter_info(4),
            // GPUAdapterInfo.subgroupMinSize / subgroupMaxSize (0 where the browser does not tell them).
            subgroup_min_size: imports::adapter_info(6).parse().unwrap_or(0),
            subgroup_max_size: imports::adapter_info(7).parse().unwrap_or(0),
            browser: imports::adapter_info(5),
            // (WebGPU does not tell the memory of the GPU.)
            device_memory: 0,
        };
        WebAdapter { limits, features, info, state: Mutex::default() }
    }

    fn st(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Allocates an id of `kind`, encodes with `f` and calls `create`.
    fn create(&self, kind: u32, f: impl FnOnce(&mut WireWriter)) -> u32 {
        let mut st = self.st();
        let id = st.ids.object(kind);
        st.words.clear();
        f(&mut st.words);
        imports::create(kind, id, &st.words.words);
        id
    }

    fn release_kind(&self, kind: u32, id: u32) {
        imports::release(kind, id);
    }

    /// `upload` (written at offset 0 of its buffer), then the list's writes, then its commands.
    fn submit_list(&self, upload: Option<(BufferId, &[u8])>, cmds: &CommandList) -> SubmissionId {
        let mut st = self.st();
        let st = &mut *st;
        st.words.clear();
        // Commands that set what the open pass already has are left out (see `gpu::PassState`): each would still be a call into
        // WebGPU and a message to the GPU process.
        let mut pass = PassState::default();
        encode_commands_where(&mut st.words, &cmds.commands, |c| !pass.redundant(c));
        st.writes.clear();
        let writes = upload.map(|(buffer, data)| (buffer, 0u64, data)).into_iter();
        for (buffer, offset, data) in writes.chain(cmds.writes.iter().map(|w| (w.buffer, w.offset, w.data.as_slice()))) {
            // The pointer is a linear-memory offset (32 bits on wasm32).
            st.writes.extend([buffer.0, offset as u32, (offset >> 32) as u32, data.as_ptr() as usize as u32, data.len() as u32]);
        }
        imports::submit(&st.words.words, &st.writes);
        if gpu::defer_active() {
            gpu::defer_note_submit();
        }
        SubmissionId(st.ids.submission())
    }

    /// Starts a readback (see `GraphicsAdapter::readback`).
    fn start_readback(st: &mut State, src: &ReadSource) -> Readback {
        let id = st.ids.readback();
        let future = st.ids.future();
        let (bytes_per_row, rows_per_image, size) = src.layout();
        st.readbacks.insert(ReadbackId(id), FutureId(future as u64), size);
        st.words.clear();
        encode_read_source(&mut st.words, src);
        imports::readback(id, future, &st.words.words);
        Readback { id: ReadbackId(id), future: FutureId(future as u64), bytes_per_row, rows_per_image, size }
    }

    /// `readback` in a deferred-wait scope: the previous run's readback of the same source, else a new one.
    fn readback_deferred(st: &mut State, src: &ReadSource) -> Readback {
        st.words.clear();
        encode_read_source(&mut st.words, src);
        let key = MadeKey::Read(st.words.words.clone());
        if let Some(rb) = st.replay.again(&key).and_then(|m| m.readback) {
            return rb;
        }
        let rb = Self::start_readback(st, src);
        st.replay.cur.push(Made { key, readback: Some(rb), future: rb.future.0 as u32, data: None, released: false });
        rb
    }

    /// Ends a call made in a deferred-wait scope (platform-web's `twilight_vk_defer_end`). `restart`: the call is run again,
    /// and gets back what this run made; otherwise what the engine released (and what the previous run made that this one did
    /// not ask for again) is released now.
    pub fn defer_finish(&self, restart: bool) {
        let mut st = self.st();
        let st = &mut *st;
        let mut done = std::mem::take(&mut st.replay.prev);
        if restart {
            st.replay.prev = std::mem::take(&mut st.replay.cur);
        } else {
            done.append(&mut st.replay.cur);
        }
        for m in done.into_iter().filter(|m| m.released) {
            if let (Some(rb), None) = (m.readback, &m.data) {
                if st.readbacks.remove(rb.id).is_some() {
                    imports::readback_release(rb.id.0);
                }
            }
            imports::future_release(m.future);
        }
    }
}

impl GraphicsAdapter for WebAdapter {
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
        BufferId(self.create(kind::BUFFER, |w| encode_buffer_desc(w, desc)))
    }

    fn create_texture(&self, desc: &TextureDesc) -> TextureId {
        TextureId(self.create(kind::TEXTURE, |w| encode_texture_desc(w, desc)))
    }

    fn create_texture_view(&self, texture: TextureId, desc: &TextureViewDesc) -> TextureViewId {
        TextureViewId(self.create(kind::TEXTURE_VIEW, |w| encode_texture_view_desc(w, texture, desc)))
    }

    fn create_sampler(&self, desc: &SamplerDesc) -> SamplerId {
        SamplerId(self.create(kind::SAMPLER, |w| encode_sampler_desc(w, desc)))
    }

    fn create_shader_module(&self, desc: &ShaderModuleDesc) -> ShaderModuleId {
        ShaderModuleId(self.create(kind::SHADER_MODULE, |w| encode_shader_module_desc(w, desc)))
    }

    fn create_bind_group_layout(&self, desc: &BindGroupLayoutDesc) -> BindGroupLayoutId {
        BindGroupLayoutId(self.create(kind::BIND_GROUP_LAYOUT, |w| encode_bind_group_layout_desc(w, desc)))
    }

    fn create_pipeline_layout(&self, desc: &PipelineLayoutDesc) -> PipelineLayoutId {
        PipelineLayoutId(self.create(kind::PIPELINE_LAYOUT, |w| encode_pipeline_layout_desc(w, desc)))
    }

    fn create_render_pipeline(&self, desc: &RenderPipelineDesc) -> RenderPipelineId {
        RenderPipelineId(self.create(kind::RENDER_PIPELINE, |w| encode_render_pipeline_desc(w, desc)))
    }

    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> ComputePipelineId {
        ComputePipelineId(self.create(kind::COMPUTE_PIPELINE, |w| encode_compute_pipeline_desc(w, desc)))
    }

    fn create_bind_group(&self, desc: &BindGroupDesc) -> BindGroupId {
        BindGroupId(self.create(kind::BIND_GROUP, |w| encode_bind_group_desc(w, desc)))
    }

    fn create_query_set(&self, desc: &QuerySetDesc) -> QuerySetId {
        QuerySetId(self.create(kind::QUERY_SET, |w| encode_query_set_desc(w, desc)))
    }

    fn release(&self, resource: Resource) {
        let (k, id) = match resource {
            Resource::Buffer(i) => (kind::BUFFER, i.0),
            Resource::Texture(i) => (kind::TEXTURE, i.0),
            Resource::TextureView(i) => (kind::TEXTURE_VIEW, i.0),
            Resource::Sampler(i) => (kind::SAMPLER, i.0),
            Resource::ShaderModule(i) => (kind::SHADER_MODULE, i.0),
            Resource::BindGroupLayout(i) => (kind::BIND_GROUP_LAYOUT, i.0),
            Resource::PipelineLayout(i) => (kind::PIPELINE_LAYOUT, i.0),
            Resource::RenderPipeline(i) => (kind::RENDER_PIPELINE, i.0),
            Resource::ComputePipeline(i) => (kind::COMPUTE_PIPELINE, i.0),
            Resource::BindGroup(i) => (kind::BIND_GROUP, i.0),
            Resource::QuerySet(i) => (kind::QUERY_SET, i.0),
        };
        self.release_kind(k, id);
    }

    /// `queue.writeBuffer`, also for large writes: unlike `gpu-dawn` on the desktop (`gpu-dawn/src/upload.rs`), no staging pool
    /// of mapped buffers is kept here, by the design of the browser's `writeBuffer`. The data is in wasm memory, so it is copied
    /// once on the page either way (into `writeBuffer`'s transfer memory, or into a pool chunk's `getMappedRange`), and the
    /// browser's GPU process copies it once more into GPU-visible memory either way (its upload ring, or the chunk at `unmap`).
    /// What the desktop pool saves is a dedicated mappable allocation per write larger than Dawn's upload ring; in a browser
    /// that allocation is made in the GPU process, and a pool here would trade it for a `copyBufferToBuffer`, a `mapAsync`
    /// round trip through the GPU process per chunk and use (WebGPU's mapping is asynchronous: only chunks mapped a frame ahead
    /// could be used, `writeBuffer` whenever none is ready), and JS calls to manage the chunks.
    /// (Not measured: a measurement needs a browser on a real GPU; the headless smoke tests run on SwiftShader.)
    fn write_buffer(&self, buffer: BufferId, offset: u64, data: &[u8]) {
        imports::write_buffer(buffer.0, offset, data);
    }

    fn submit(&self, cmds: CommandList) -> SubmissionId {
        self.submit_list(None, &cmds)
    }

    /// The stream's upload arena goes to `writeBuffer` from where it is (the JS side reads it from wasm memory during the call),
    /// and the list keeps its vectors: no copy of the arena per submission.
    fn submit_from(&self, upload: Option<(BufferId, &[u8])>, cmds: &mut CommandList) -> SubmissionId {
        let id = self.submit_list(upload, cmds);
        cmds.writes.clear();
        cmds.commands.clear();
        id
    }

    fn readback(&self, src: &ReadSource) -> Readback {
        let mut st = self.st();
        let st = &mut *st;
        if gpu::defer_active() {
            return Self::readback_deferred(st, src);
        }
        Self::start_readback(st, src)
    }

    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        let mut st = self.st();
        let defer = gpu::defer_active();
        if defer {
            if let Some(data) = st.replay.cur.iter().find(|m| m.readback.is_some_and(|r| r.id == id)).and_then(|m| m.data.clone()) {
                return Some(data);
            }
        }
        let rec = st.readbacks.get(id)?;
        let mut data = vec![0u8; rec.size as usize];
        let taken = imports::readback_take(id.0, &mut data);
        let state = if taken { 1 } else { imports::future_state(rec.future.0 as u32) };
        match take_outcome(taken, state) {
            TakeOutcome::Pending => None,
            outcome => {
                st.readbacks.remove(id);
                imports::future_release(rec.future.0 as u32);
                if outcome == TakeOutcome::Failed {
                    imports::readback_release(id.0);
                }
                if defer && outcome == TakeOutcome::Done {
                    if let Some(m) = st.replay.cur.iter_mut().find(|m| m.readback.is_some_and(|r| r.id == id)) {
                        m.data = Some(data.clone());
                    }
                }
                (outcome == TakeOutcome::Done).then_some(data)
            }
        }
    }

    fn release_readback(&self, id: ReadbackId) {
        let mut st = self.st();
        if gpu::defer_active() {
            if let Some(m) = st.replay.cur.iter_mut().find(|m| m.readback.is_some_and(|r| r.id == id)) {
                m.released = true;
                return;
            }
        }
        if let Some(rec) = st.readbacks.remove(id) {
            imports::readback_release(id.0);
            imports::future_release(rec.future.0 as u32);
        }
    }

    fn on_submitted_work_done(&self) -> FutureId {
        if gpu::defer_active() {
            let mut st = self.st();
            if let Some(m) = st.replay.again(&MadeKey::WorkDone) {
                return FutureId(m.future as u64);
            }
            let future = st.ids.future();
            imports::on_submitted_work_done(future);
            st.replay.cur.push(Made { key: MadeKey::WorkDone, readback: None, future, data: None, released: false });
            return FutureId(future as u64);
        }
        let future = self.st().ids.future();
        imports::on_submitted_work_done(future);
        FutureId(future as u64)
    }

    fn poll(&self, future: FutureId) -> bool {
        imports::future_state(future.0 as u32) != 0
    }

    fn completed_at_ns(&self, future: FutureId) -> Option<u64> {
        let ms = imports::future_time(future.0 as u32);
        (ms.is_finite() && ms >= 0.0).then(|| (ms * 1e6) as u64)
    }

    fn wait(&self, future: FutureId, timeout_ns: u64) -> WaitResult {
        let f = future.0 as u32;
        if gpu::defer_active() {
            // No suspension: a pending future is awaited by the caller in JavaScript, which runs the command again.
            return match imports::future_state(f) {
                0 if imports::device_lost() != 0 => WaitResult::Lost,
                0 if timeout_ns == 0 => WaitResult::TimedOut,
                0 => {
                    gpu::defer_wait(future.0);
                    WaitResult::WouldBlock
                }
                _ => WaitResult::Completed,
            };
        }
        let try_sync = gpu::try_sync_active();
        let plan = plan_wait(
            try_sync,
            blocking_allowed(),
            || imports::future_state(f),
            || imports::device_lost() != 0,
            timeout_ns,
        );
        match plan {
            WaitPlan::Return(r) => {
                if try_sync && r == WaitResult::WouldBlock {
                    gpu::note_would_block();
                }
                r
            }
            WaitPlan::Call(ms) => wait_result(imports::wait(f, ms)),
        }
    }

    fn release_future(&self, future: FutureId) {
        if gpu::defer_active() {
            let mut st = self.st();
            if let Some(m) = st.replay.cur.iter_mut().find(|m| m.future as u64 == future.0) {
                m.released = true;
                return;
            }
        }
        imports::future_release(future.0 as u32);
    }

    fn device_lost(&self) -> Option<LostReason> {
        match imports::device_lost() {
            0 => None,
            code => Some(LostReason { destroyed: code == 2, message: imports::lost_message() }),
        }
    }

    fn take_errors(&self) -> Vec<String> {
        std::iter::from_fn(imports::take_error).collect()
    }

    fn create_surface(&self, desc: &SurfaceDesc) -> SurfaceId {
        let mut st = self.st();
        let id = st.ids.surface();
        st.surfaces.push((id, desc.clone()));
        SurfaceId(id)
    }

    fn present(&self, surface: SurfaceId, texture: TextureId) -> Presented {
        let desc = self.st().surfaces.iter().find(|(id, _)| *id == surface.0).map(|(_, d)| d.clone());
        let desc = desc.expect("present on an unknown surface");
        Presented::Readback(self.readback(&ReadSource::Texture {
            texture,
            mip_level: 0,
            origin: Origin3d::default(),
            size: Extent3d::d2(desc.width, desc.height),
            aspect: TextureAspect::All,
            bytes_per_texel: desc.format.bytes_per_texel(),
        }))
    }

    fn release_surface(&self, surface: SurfaceId) {
        self.st().surfaces.retain(|(id, _)| *id != surface.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The adapter is shared between contexts and threads of the host.
    #[test]
    fn adapter_is_send_and_sync() {
        fn check<T: Send + Sync>() {}
        check::<WebAdapter>();
    }

    /// The submit writes table layout the JS side reads: 5 words per write.
    #[test]
    fn write_table_words() {
        let offset: u64 = (7 << 32) | 5;
        let words = [3u32, offset as u32, (offset >> 32) as u32, 0x100, 16];
        assert_eq!(words[1] as u64 | (words[2] as u64) << 32, offset);
    }
}
