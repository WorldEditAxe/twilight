//! The recording adapter: forwards to the Dawn adapter, records every shader module, and attributes the validation
//! errors Dawn reports to the creation call (or submission) that caused them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use gpu::*;
use gpu_dawn::DawnAdapter;

/// One validation error and the call it was attributed to.
#[derive(Clone, Debug)]
pub struct Failure {
    pub site: String,
    pub message: String,
}

#[derive(Default)]
pub struct RecState {
    /// (label, WGSL) of every module created, in order.
    pub modules: Vec<(String, String)>,
    pub module_index: HashMap<u32, usize>,
    pub render_pipelines: usize,
    pub compute_pipelines: usize,
    pub bind_groups: usize,
    pub submits: usize,
    pub failures: Vec<Failure>,
    /// Labels of the modules whose creation failed (module index).
    pub bad_modules: Vec<usize>,
    /// Set while a scenario step names itself (the attribution of context-driven calls).
    pub step: String,
}

pub struct Rec {
    pub inner: Arc<DawnAdapter>,
    pub st: Mutex<RecState>,
}

impl Rec {
    pub fn new(inner: Arc<DawnAdapter>) -> Arc<Rec> {
        Arc::new(Rec { inner, st: Mutex::new(RecState::default()) })
    }

    pub fn state(&self) -> std::sync::MutexGuard<'_, RecState> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits until Dawn delivered the errors of the work so far and attributes them to `site`. Returns how many.
    pub fn settle(&self, site: &str) -> usize {
        let f = self.inner.on_submitted_work_done();
        self.inner.wait(f, 60_000_000_000);
        self.inner.release_future(f);
        let errs = self.inner.take_errors();
        let n = errs.len();
        if n > 0 {
            let mut s = self.state();
            let step = if s.step.is_empty() { String::new() } else { format!(" [{}]", s.step) };
            for e in errs {
                s.failures.push(Failure { site: format!("{site}{step}"), message: e });
            }
        }
        n
    }

    pub fn set_step(&self, step: &str) {
        self.state().step = step.to_string();
    }

    pub fn take_failures(&self) -> Vec<Failure> {
        std::mem::take(&mut self.state().failures)
    }
}

impl GraphicsAdapter for Rec {
    fn limits(&self) -> &Limits {
        self.inner.limits()
    }
    fn features(&self) -> Features {
        self.inner.features()
    }
    fn info(&self) -> &AdapterInfo {
        self.inner.info()
    }
    fn create_buffer(&self, d: &BufferDesc) -> BufferId {
        let r = self.inner.create_buffer(d);
        r
    }
    fn create_texture(&self, d: &TextureDesc) -> TextureId {
        let r = self.inner.create_texture(d);
        r
    }
    fn create_texture_view(&self, t: TextureId, d: &TextureViewDesc) -> TextureViewId {
        let r = self.inner.create_texture_view(t, d);
        r
    }
    fn create_sampler(&self, d: &SamplerDesc) -> SamplerId {
        self.inner.create_sampler(d)
    }
    fn create_shader_module(&self, d: &ShaderModuleDesc) -> ShaderModuleId {
        let r = self.inner.create_shader_module(d);
        let idx = {
            let mut s = self.state();
            s.modules.push((d.label.clone(), d.wgsl.clone()));
            let i = s.modules.len() - 1;
            s.module_index.insert(r.0, i);
            i
        };
        if self.settle(&format!("create_shader_module({}#{idx})", d.label)) > 0 {
            self.state().bad_modules.push(idx);
        }
        r
    }
    fn create_bind_group_layout(&self, d: &BindGroupLayoutDesc) -> BindGroupLayoutId {
        let r = self.inner.create_bind_group_layout(d);
        r
    }
    fn create_pipeline_layout(&self, d: &PipelineLayoutDesc) -> PipelineLayoutId {
        let r = self.inner.create_pipeline_layout(d);
        r
    }
    fn create_render_pipeline(&self, d: &RenderPipelineDesc) -> RenderPipelineId {
        let r = self.inner.create_render_pipeline(d);
        let site = self.module_site("create_render_pipeline", &d.label, d.vertex.module, d.fragment.as_ref().map(|f| f.module));
        self.state().render_pipelines += 1;
        self.settle(&site);
        r
    }
    fn create_compute_pipeline(&self, d: &ComputePipelineDesc) -> ComputePipelineId {
        let r = self.inner.create_compute_pipeline(d);
        let site = self.module_site("create_compute_pipeline", &d.label, d.compute.module, None);
        self.state().compute_pipelines += 1;
        self.settle(&site);
        r
    }
    fn create_bind_group(&self, d: &BindGroupDesc) -> BindGroupId {
        let r = self.inner.create_bind_group(d);
        self.state().bind_groups += 1;
        self.settle("create_bind_group");
        r
    }
    fn create_query_set(&self, d: &QuerySetDesc) -> QuerySetId {
        let r = self.inner.create_query_set(d);
        self.settle("create_query_set");
        r
    }
    fn release(&self, r: Resource) {
        self.inner.release(r)
    }
    fn write_buffer(&self, b: BufferId, o: u64, data: &[u8]) {
        self.inner.write_buffer(b, o, data)
    }
    fn submit(&self, cmds: CommandList) -> SubmissionId {
        let r = self.inner.submit(cmds);
        self.state().submits += 1;
        self.settle("submit");
        r
    }
    fn readback(&self, src: &ReadSource) -> Readback {
        self.inner.readback(src)
    }
    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        self.inner.take_readback(id)
    }
    fn release_readback(&self, id: ReadbackId) {
        self.inner.release_readback(id)
    }
    fn on_submitted_work_done(&self) -> FutureId {
        self.inner.on_submitted_work_done()
    }
    fn poll(&self, f: FutureId) -> bool {
        self.inner.poll(f)
    }
    fn wait(&self, f: FutureId, t: u64) -> WaitResult {
        self.inner.wait(f, t)
    }
    fn release_future(&self, f: FutureId) {
        self.inner.release_future(f)
    }
    fn device_lost(&self) -> Option<LostReason> {
        self.inner.device_lost()
    }
    fn take_errors(&self) -> Vec<String> {
        // What the context drains is attributed here too (it would otherwise be lost to the test).
        let errs = self.inner.take_errors();
        if !errs.is_empty() {
            let mut s = self.state();
            let step = s.step.clone();
            for e in &errs {
                s.failures.push(Failure { site: format!("context drain [{step}]"), message: e.clone() });
            }
        }
        errs
    }
    fn create_surface(&self, d: &SurfaceDesc) -> SurfaceId {
        self.inner.create_surface(d)
    }
    fn present(&self, s: SurfaceId, t: TextureId) -> Presented {
        self.inner.present(s, t)
    }
    fn release_surface(&self, s: SurfaceId) {
        self.inner.release_surface(s)
    }
}

impl Rec {
    fn module_site(&self, what: &str, label: &str, a: ShaderModuleId, b: Option<ShaderModuleId>) -> String {
        let s = self.state();
        let name = |m: ShaderModuleId| s.module_index.get(&m.0).map_or("?".to_string(), |i| format!("#{i}"));
        match b {
            Some(b) => format!("{what}({label}; vs {}, fs {})", name(a), name(b)),
            None => format!("{what}({label}; module {})", name(a)),
        }
    }
}
