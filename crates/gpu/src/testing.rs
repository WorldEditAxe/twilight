//! [`NullAdapter`]: a [`GraphicsAdapter`] that executes nothing and records what it was asked, for unit tests of
//! the layers above the adapter.

use std::sync::Mutex;

use crate::*;

#[derive(Default)]
struct State {
    next: u32,
    submitted: Vec<CommandList>,
    writes: usize,
    readbacks: Vec<(ReadbackId, u64)>,
    buffers: Vec<(BufferId, u64)>,
    shaders: Vec<String>,
    textures: Vec<(TextureId, TextureDesc)>,
    views: Vec<(TextureViewId, TextureId, TextureViewDesc)>,
    released: Vec<Resource>,
    query_sets: Vec<(QuerySetId, QuerySetDesc)>,
    /// Set by [`NullAdapter::lose`].
    lost: bool,
}

/// Records submissions; readbacks complete at once with zeros; futures are always complete.
pub struct NullAdapter {
    limits: Limits,
    features: Features,
    info: AdapterInfo,
    state: Mutex<State>,
}

impl Default for NullAdapter {
    fn default() -> Self {
        NullAdapter {
            limits: Limits::default(),
            features: Features::empty(),
            info: AdapterInfo { backend: "null".into(), ..AdapterInfo::default() },
            state: Mutex::default(),
        }
    }
}

impl NullAdapter {
    /// An adapter reporting `features` (the default has none).
    pub fn with_features(features: Features) -> Self {
        NullAdapter { features, ..NullAdapter::default() }
    }

    /// Makes the device lost (`device_lost` reports it from then on), as a GPU hang does.
    pub fn lose(&self) {
        self.st().lost = true;
    }

    fn st(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn next(&self) -> u32 {
        let mut s = self.st();
        s.next += 1;
        s.next
    }

    /// Forgets the command lists submitted so far (a test that wants to start from a clean record).
    pub fn clear_submitted(&self) {
        self.st().submitted.clear();
    }

    /// The command lists submitted so far.
    pub fn submitted(&self) -> Vec<CommandList> {
        self.st().submitted.clone()
    }

    /// The buffers created so far, with their sizes.
    pub fn created_buffers(&self) -> Vec<(BufferId, u64)> {
        self.st().buffers.clone()
    }

    /// The textures created so far, with their descriptors.
    pub fn created_textures(&self) -> Vec<(TextureId, TextureDesc)> {
        self.st().textures.clone()
    }

    /// The texture views created so far (view, texture, descriptor).
    pub fn created_views(&self) -> Vec<(TextureViewId, TextureId, TextureViewDesc)> {
        self.st().views.clone()
    }

    /// The query sets created so far, with their descriptors.
    pub fn created_query_sets(&self) -> Vec<(QuerySetId, QuerySetDesc)> {
        self.st().query_sets.clone()
    }

    /// The resources released so far.
    pub fn released(&self) -> Vec<Resource> {
        self.st().released.clone()
    }

    /// WGSL of the shader modules created so far.
    pub fn shaders(&self) -> Vec<String> {
        self.st().shaders.clone()
    }
}

impl GraphicsAdapter for NullAdapter {
    fn limits(&self) -> &Limits {
        &self.limits
    }
    fn features(&self) -> Features {
        self.features
    }
    fn info(&self) -> &AdapterInfo {
        &self.info
    }
    fn create_buffer(&self, d: &BufferDesc) -> BufferId {
        let id = BufferId(self.next());
        self.st().buffers.push((id, d.size));
        id
    }
    fn create_texture(&self, d: &TextureDesc) -> TextureId {
        let id = TextureId(self.next());
        self.st().textures.push((id, d.clone()));
        id
    }
    fn create_texture_view(&self, t: TextureId, d: &TextureViewDesc) -> TextureViewId {
        let id = TextureViewId(self.next());
        self.st().views.push((id, t, d.clone()));
        id
    }
    fn create_sampler(&self, _: &SamplerDesc) -> SamplerId {
        SamplerId(self.next())
    }
    fn create_shader_module(&self, d: &ShaderModuleDesc) -> ShaderModuleId {
        self.st().shaders.push(d.wgsl.clone());
        ShaderModuleId(self.next())
    }
    fn create_bind_group_layout(&self, _: &BindGroupLayoutDesc) -> BindGroupLayoutId {
        BindGroupLayoutId(self.next())
    }
    fn create_pipeline_layout(&self, _: &PipelineLayoutDesc) -> PipelineLayoutId {
        PipelineLayoutId(self.next())
    }
    fn create_render_pipeline(&self, _: &RenderPipelineDesc) -> RenderPipelineId {
        RenderPipelineId(self.next())
    }
    fn create_compute_pipeline(&self, _: &ComputePipelineDesc) -> ComputePipelineId {
        ComputePipelineId(self.next())
    }
    fn create_bind_group(&self, _: &BindGroupDesc) -> BindGroupId {
        BindGroupId(self.next())
    }
    fn create_query_set(&self, d: &QuerySetDesc) -> QuerySetId {
        let id = QuerySetId(self.next());
        self.st().query_sets.push((id, d.clone()));
        id
    }
    fn release(&self, r: Resource) {
        self.st().released.push(r);
    }
    fn write_buffer(&self, _: BufferId, _: u64, _: &[u8]) {
        self.st().writes += 1;
    }
    fn submit(&self, cmds: CommandList) -> SubmissionId {
        let mut s = self.st();
        s.submitted.push(cmds);
        SubmissionId(s.submitted.len() as u64)
    }
    fn readback(&self, src: &ReadSource) -> Readback {
        let (bytes_per_row, rows_per_image, size) = src.layout();
        let id = ReadbackId(self.next());
        self.st().readbacks.push((id, size));
        Readback { id, future: FutureId(id.0 as u64), bytes_per_row, rows_per_image, size }
    }
    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        let mut s = self.st();
        let i = s.readbacks.iter().position(|r| r.0 == id)?;
        let (_, size) = s.readbacks.swap_remove(i);
        Some(vec![0; size as usize])
    }
    fn release_readback(&self, id: ReadbackId) {
        self.st().readbacks.retain(|r| r.0 != id);
    }
    fn on_submitted_work_done(&self) -> FutureId {
        FutureId(self.next() as u64)
    }
    fn poll(&self, _: FutureId) -> bool {
        true
    }
    fn wait(&self, _: FutureId, _: u64) -> WaitResult {
        WaitResult::Completed
    }
    fn release_future(&self, _: FutureId) {}
    fn device_lost(&self) -> Option<LostReason> {
        self.st().lost.then(|| LostReason { destroyed: false, message: "lost by the test".into() })
    }
    fn take_errors(&self) -> Vec<String> {
        Vec::new()
    }
    fn create_surface(&self, _: &SurfaceDesc) -> SurfaceId {
        SurfaceId(self.next())
    }
    fn present(&self, _: SurfaceId, texture: TextureId) -> Presented {
        Presented::Readback(self.readback(&ReadSource::Texture {
            texture,
            mip_level: 0,
            origin: Origin3d::default(),
            size: Extent3d::d2(1, 1),
            aspect: TextureAspect::All,
            bytes_per_texel: 4,
        }))
    }
    fn release_surface(&self, _: SurfaceId) {}
}
