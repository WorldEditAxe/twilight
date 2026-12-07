//! A test adapter wrapping [`NullAdapter`] that records queue writes and readbacks and whose futures, waits and
//! readback data the test controls (for the persistent mapping, coherent copy-back and fence tests).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gpu::testing::NullAdapter;
use gpu::*;

use crate::{Context, ContextAttribs};

/// What `wait` answers.
pub(crate) const WAIT_TIMEOUT: u8 = 0;
pub(crate) const WAIT_COMPLETES: u8 = 1;
pub(crate) const WAIT_LOST: u8 = 2;
pub(crate) const WAIT_WOULD_BLOCK: u8 = 3;

pub(crate) struct Spy {
    pub inner: NullAdapter,
    /// Every `write_buffer`.
    pub writes: Mutex<Vec<(BufferId, u64, Vec<u8>)>>,
    /// Every readback started.
    pub readbacks: Mutex<Vec<ReadSource>>,
    pub released_readbacks: AtomicUsize,
    /// Whether `poll` reports futures as complete.
    pub done: AtomicBool,
    /// One of the `WAIT_*` constants.
    pub wait_mode: AtomicU8,
    /// How long a completing `wait` takes (the GPU is busy that long), in milliseconds.
    pub wait_ms: std::sync::atomic::AtomicU64,
    /// What `take_readback` returns instead of zeros.
    pub readback_bytes: Mutex<Option<Vec<u8>>>,
    /// Each future completes on its own: a completing `wait` finishes the future it waits for and no other (as a readback's map
    /// completes after the queue's work), and `poll` reports a future done when `done` is set or it was waited for.
    pub per_future: AtomicBool,
    pub waited: Mutex<std::collections::HashSet<u64>>,
}

impl Spy {
    pub fn writes(&self) -> Vec<(BufferId, u64, Vec<u8>)> {
        self.writes.lock().unwrap().clone()
    }
}

/// A context over a [`Spy`] whose futures are complete.
pub(crate) fn spy_context() -> (Context, Arc<Spy>) {
    spy_context_with(Features::empty())
}

/// [`spy_context`] over an adapter that reports `features`.
pub(crate) fn spy_context_with(features: Features) -> (Context, Arc<Spy>) {
    let spy = Arc::new(Spy {
        inner: NullAdapter::with_features(features),
        writes: Mutex::default(),
        readbacks: Mutex::default(),
        released_readbacks: AtomicUsize::new(0),
        done: AtomicBool::new(true),
        wait_mode: AtomicU8::new(WAIT_COMPLETES),
        wait_ms: std::sync::atomic::AtomicU64::new(0),
        readback_bytes: Mutex::default(),
        per_future: AtomicBool::new(false),
        waited: Mutex::default(),
    });
    (Context::new(spy.clone(), &ContextAttribs::default(), None), spy)
}

macro_rules! forward {
    ($($name:ident($($arg:ident: $t:ty),*) -> $r:ty;)*) => {$(
        fn $name(&self, $($arg: $t),*) -> $r { self.inner.$name($($arg),*) }
    )*};
}

impl GraphicsAdapter for Spy {
    forward! {
        limits() -> &Limits;
        features() -> Features;
        info() -> &AdapterInfo;
        create_buffer(d: &BufferDesc) -> BufferId;
        create_texture(d: &TextureDesc) -> TextureId;
        create_texture_view(t: TextureId, d: &TextureViewDesc) -> TextureViewId;
        create_sampler(d: &SamplerDesc) -> SamplerId;
        create_shader_module(d: &ShaderModuleDesc) -> ShaderModuleId;
        create_bind_group_layout(d: &BindGroupLayoutDesc) -> BindGroupLayoutId;
        create_pipeline_layout(d: &PipelineLayoutDesc) -> PipelineLayoutId;
        create_render_pipeline(d: &RenderPipelineDesc) -> RenderPipelineId;
        create_compute_pipeline(d: &ComputePipelineDesc) -> ComputePipelineId;
        create_bind_group(d: &BindGroupDesc) -> BindGroupId;
        create_query_set(d: &QuerySetDesc) -> QuerySetId;
        release(r: Resource) -> ();
        submit(c: CommandList) -> SubmissionId;
        on_submitted_work_done() -> FutureId;
        release_future(f: FutureId) -> ();
        device_lost() -> Option<LostReason>;
        take_errors() -> Vec<String>;
        create_surface(d: &SurfaceDesc) -> SurfaceId;
        present(s: SurfaceId, t: TextureId) -> Presented;
        release_surface(s: SurfaceId) -> ();
    }

    fn write_buffer(&self, buffer: BufferId, offset: u64, data: &[u8]) {
        self.writes.lock().unwrap().push((buffer, offset, data.to_vec()));
        self.inner.write_buffer(buffer, offset, data);
    }

    fn readback(&self, src: &ReadSource) -> Readback {
        self.readbacks.lock().unwrap().push(*src);
        self.inner.readback(src)
    }

    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        let zeros = self.inner.take_readback(id)?;
        Some(self.readback_bytes.lock().unwrap().clone().unwrap_or(zeros))
    }

    fn release_readback(&self, id: ReadbackId) {
        self.released_readbacks.fetch_add(1, Ordering::SeqCst);
        self.inner.release_readback(id);
    }

    fn poll(&self, f: FutureId) -> bool {
        self.done.load(Ordering::SeqCst) || (self.per_future.load(Ordering::SeqCst) && self.waited.lock().unwrap().contains(&f.0))
    }

    fn wait(&self, f: FutureId, _: u64) -> WaitResult {
        match self.wait_mode.load(Ordering::SeqCst) {
            WAIT_TIMEOUT => WaitResult::TimedOut,
            WAIT_COMPLETES if self.per_future.load(Ordering::SeqCst) => {
                self.waited.lock().unwrap().insert(f.0);
                WaitResult::Completed
            }
            WAIT_COMPLETES => {
                let ms = self.wait_ms.load(Ordering::SeqCst);
                if ms > 0 && !self.done.load(Ordering::SeqCst) {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
                self.done.store(true, Ordering::SeqCst);
                WaitResult::Completed
            }
            WAIT_LOST => WaitResult::Lost,
            _ => WaitResult::WouldBlock,
        }
    }
}
