//! Submission and GPU→CPU readbacks: the I/O model's flush points and "block only where GL needs a value now"
//! (docs/port/ARCHITECTURE.md).
//!
//! Every GL command submits through [`Context::submit`] (never `self.stream.flush()` directly): it first uploads
//! the client's writes to persistent buffer mappings, and afterwards starts the copy-backs of coherent read
//! mappings. Every blocking GPU→CPU transfer goes through [`Context::wait_readback`] or the read steps below.
//!
//! # Deferred completion
//!
//! The commands that return data to client memory (`glReadPixels`, `glGetTexImage`, `glGetBufferSubData`, ...) are
//! expressed as a list of [`ReadStep`]s run by [`Context::run_read_steps`]. Outside try-sync mode (desktop, the
//! JSPI retry, tests) every step blocks for its data, as before. In try-sync mode (`gpu::try_sync_active`; the
//! browser facade's first attempt) a readback that is not complete immediately does not make the command report
//! would-block: the command has validated and recorded its GL-visible effects, started all readbacks and registered
//! the conversions as a *deferred read*. The embedder finishes it with [`Context::complete_deferred`] once the
//! readbacks' futures complete (awaiting them in JS, no blocking, no JSPI). A deferred read whose destination is
//! client memory ([`ClientMem`]) requires that memory to stay valid until completion; in wasm the facade owns it.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gpu::{BufferId, FutureId, ReadSource, Readback, Resource, SubmissionId, WaitResult};

use crate::passes::StagedRead;
use crate::{Context, GlError, GlResult};

/// Staging memory a deferred read may hold in flight (bands of a large texture all start at once).
const DEFER_LIMIT_BYTES: u64 = 256 << 20;

/// Identifies a deferred read (never 0).
pub type DeferredId = u32;

/// The bytes a readback delivers, with the readback's layout.
pub type ReadData = Vec<(Readback, Vec<u8>)>;

/// The conversion of one step's readback data into its destination.
pub type StepFn = Box<dyn FnOnce(&mut Context, ReadData) -> GlResult<()> + Send>;

/// The completion of a single deferred readback: its data and layout.
pub type FinishFn = Box<dyn FnOnce(&mut Context, &[u8], Readback) -> GlResult<()> + Send>;

/// A region of client memory a readback writes to, possibly after the command returned (see the module docs).
#[derive(Clone, Copy, Debug)]
pub struct ClientMem {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the pointer is only dereferenced by the thread that owns the context (the contract of `from_raw`).
unsafe impl Send for ClientMem {}

impl ClientMem {
    /// Wraps `len` writable bytes at `ptr`.
    ///
    /// # Safety
    /// The memory must stay valid, and not be accessed by anything else, until every command given this value has
    /// completed: for a command that defers its readback that is the matching [`Context::complete_deferred`] (or
    /// `cancel_deferred`, or the context's drop).
    pub unsafe fn from_raw(ptr: *mut u8, len: usize) -> ClientMem {
        ClientMem { ptr, len }
    }

    /// A region over `s` for a transfer that completes before the slice's borrow ends (never deferred).
    pub(crate) fn from_slice(s: &mut [u8]) -> ClientMem {
        ClientMem { ptr: s.as_mut_ptr(), len: s.len() }
    }

    /// The address of the region (`glGetPointerv` of the selection / feedback buffers).
    pub(crate) fn addr(&self) -> usize {
        self.ptr as usize
    }

    /// Bytes of the region.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the region is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Runs `f` on the first `n` bytes of the region.
    pub(crate) fn with<R>(&self, n: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
        let n = n.min(self.len);
        if n == 0 {
            return f(&mut []);
        }
        // SAFETY: `from_raw`'s contract: the memory is valid and exclusively ours for the transfer.
        f(unsafe { std::slice::from_raw_parts_mut(self.ptr, n) })
    }
}

/// Where a step's converted bytes go: client memory, or a buffer the command writes to a pack buffer at the end.
#[derive(Clone, Debug)]
pub(crate) enum OutMem {
    Client(ClientMem),
    Shared(Arc<Mutex<Vec<u8>>>),
}

impl OutMem {
    pub(crate) fn shared(initial: Vec<u8>) -> OutMem {
        OutMem::Shared(Arc::new(Mutex::new(initial)))
    }

    /// Runs `f` on the first `n` bytes.
    pub(crate) fn with<R>(&self, n: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
        match self {
            OutMem::Client(m) => m.with(n, f),
            OutMem::Shared(v) => {
                let mut v = v.lock().unwrap_or_else(|e| e.into_inner());
                let n = n.min(v.len());
                f(&mut v[..n])
            }
        }
    }

    /// The bytes of a shared buffer (empty for client memory).
    pub(crate) fn take_shared(&self) -> Vec<u8> {
        match self {
            OutMem::Shared(v) => std::mem::take(&mut *v.lock().unwrap_or_else(|e| e.into_inner())),
            OutMem::Client(_) => Vec::new(),
        }
    }
}

/// One group of readbacks and the conversion of their data. A step without sources runs `apply` at once (the
/// final write of a pack buffer).
pub(crate) struct ReadStep {
    pub srcs: Vec<ReadSource>,
    /// Staged depth / stencil reads to release once the readbacks started.
    pub staged: Vec<StagedRead>,
    pub apply: StepFn,
}

/// A started step: its readbacks and conversion.
struct Started {
    readbacks: Vec<Readback>,
    /// Further futures the step waits for (`glFinish`: the submitted work, and the coherent copy-backs, which
    /// `apply` polls). Those in `owned_futures` are released when the step completes.
    waits: Vec<FutureId>,
    owned_futures: Vec<FutureId>,
    apply: StepFn,
}

impl Started {
    fn futures(&self) -> impl Iterator<Item = FutureId> + '_ {
        self.readbacks.iter().map(|r| r.future).chain(self.waits.iter().copied())
    }
}

/// Deferred reads of a context.
#[derive(Default)]
pub(crate) struct DeferredReads {
    next: u32,
    pending: BTreeMap<u32, Vec<Started>>,
    /// The id the running command registered (taken by the API layer).
    started: u32,
    /// Scratch buffers owned by steps not started yet (see [`Context::own_read_buffer`]).
    owned: Vec<BufferId>,
}

impl Context {
    pub fn submit_count(&self) -> u64 {
        self.stream.submissions()
    }

    pub fn feedback_copy_allocations(&self) -> u64 {
        self.draw.feedback_copy_allocations
    }

    pub fn peak_transient_buffer_bytes(&self) -> u64 {
        self.stream.peak_transient_buffer_bytes()
    }

    /// Counts of live draw caches for platform diagnostics.
    pub fn draw_cache_sizes(&self) -> (usize, usize) {
        (self.draw.render_pipelines.len(), self.draw.bind_groups.len())
    }

    /// Render passes encoded since the last submission.
    pub fn encoded_passes(&self) -> u32 {
        self.draw.encoded_passes
    }

    /// Submits the recorded work (a flush point): persistent-mapping writes first, coherent copy-backs after.
    #[track_caller]
    pub fn submit(&mut self) -> Option<SubmissionId> {
        if gpu::command_log_on() && !self.stream.is_empty() {
            let at = std::panic::Location::caller();
            gpu::log_event(format!("pass:submit<-{}:{}", at.file().rsplit("src/").next().unwrap_or(""), at.line()));
        }
        crate::draw::before_submit(self);
        crate::buffers::before_submit(self);
        let id = self.stream.flush();
        crate::buffers::after_submit(self);
        crate::draw::after_submit(self);
        id
    }

    /// Waits for a readback started with `adapter.readback` and returns its data (rows padded as
    /// [`ReadSource::layout`] says). `cmd` names the GL command in error messages.
    ///
    /// Errors: `GL_INVALID_OPERATION` when the host cannot block (browser without JSPI, or a command missing from
    /// the blocking list) or the wait timed out, `GL_CONTEXT_LOST` when the device was lost, `GL_OUT_OF_MEMORY` when
    /// the readback failed.
    pub fn wait_readback(&mut self, rb: Readback, cmd: &str) -> GlResult<Vec<u8>> {
        let adapter = self.adapter.clone();
        match crate::waitlog::timed(4, || adapter.wait(rb.future, u64::MAX)) {
            WaitResult::Completed => {}
            r => {
                adapter.release_readback(rb.id);
                return Err(match r {
                    WaitResult::Lost => GlError::context_lost(format!("{cmd}: the device was lost")),
                    WaitResult::WouldBlock => GlError::invalid_operation(format!("{cmd} cannot block here")),
                    _ => GlError::invalid_operation(format!("{cmd}: the readback timed out")),
                });
            }
        }
        // A GPU allocation that failed (out of memory) made the work that uses it not happen: the data would be stale.
        if let Some(e) = self.device_out_of_memory(cmd) {
            adapter.release_readback(rb.id);
            return Err(e);
        }
        adapter.take_readback(rb.id).ok_or_else(|| GlError::out_of_memory(format!("{cmd}: the readback failed")))
    }

    /// Submits the recorded work, then reads `src` back and waits for it.
    pub fn read_now(&mut self, src: &ReadSource, cmd: &str) -> GlResult<(Readback, Vec<u8>)> {
        self.submit();
        let rb = self.adapter.readback(src);
        let data = self.wait_readback(rb, cmd)?;
        Ok((rb, data))
    }

    /// Reads `size` bytes of `buffer` at `offset` (any alignment: the range read is widened to multiples of 4, as
    /// WebGPU copies require, and trimmed afterwards). `gpu_size` is the size of the GPU buffer, which the widened
    /// range must not exceed (GL buffers are allocated with slack, see `buffers`).
    pub fn read_buffer_now(&mut self, buffer: BufferId, gpu_size: u64, offset: u64, size: u64, cmd: &str) -> GlResult<Vec<u8>> {
        if size == 0 {
            return Ok(Vec::new());
        }
        let (src, skip) = buffer_read_source(buffer, gpu_size, offset, size, cmd)?;
        let (_, data) = self.read_now(&src, cmd)?;
        Ok(data[skip..skip + size as usize].to_vec())
    }

    /// Runs the steps of a data-returning command in order (see the module docs). `allow_defer`: the destination
    /// outlives the call (a [`ClientMem`] the facade owns, or a GPU buffer), so in try-sync mode a readback that
    /// is not complete yet is deferred instead of reporting would-block. Errors of the conversions are returned
    /// when the steps ran now; a deferred read records them at completion.
    pub(crate) fn run_read_steps(&mut self, steps: Vec<ReadStep>, cmd: &'static str, allow_defer: bool) -> GlResult<()> {
        let total: u64 = steps.iter().flat_map(|s| s.srcs.iter()).map(|s| s.layout().2).sum();
        if !allow_defer || !gpu::try_sync_active() || total > DEFER_LIMIT_BYTES {
            return self.run_steps_blocking(steps, cmd);
        }
        // Start everything now (one submit; each readback copies its source at call time, in stream order).
        self.submit();
        let started: Vec<Started> = steps.into_iter().map(|s| self.start_step(s)).collect();
        let id = self.register_deferred(started);
        match self.complete_deferred_inner(id) {
            Some(r) => r,
            None => {
                self.deferred.started = id;
                Ok(())
            }
        }
    }

    /// Hands a scratch buffer (a copy target the step's `ReadSource::Buffer` reads) to the read steps: it is
    /// released once the readback of a step reading it started (the readback copies at call time), or when the
    /// step is dropped unstarted by a failing blocking run. It must not be released any other way: a release
    /// issued earlier would be carried out by the submit that precedes the readback.
    pub(crate) fn own_read_buffer(&mut self, b: BufferId) {
        self.deferred.owned.push(b);
    }

    /// Releases the owned scratch buffers among `srcs`.
    fn release_owned(&mut self, srcs: &[ReadSource]) {
        for src in srcs {
            if let ReadSource::Buffer { buffer, .. } = src {
                if let Some(i) = self.deferred.owned.iter().position(|b| b == buffer) {
                    self.deferred.owned.swap_remove(i);
                    self.stream.release_after_submit(Resource::Buffer(*buffer));
                }
            }
        }
    }

    fn start_step(&mut self, s: ReadStep) -> Started {
        let readbacks = s.srcs.iter().map(|src| self.adapter.readback(src)).collect();
        for st in &s.staged {
            self.release_staged_read(st);
        }
        self.release_owned(&s.srcs);
        Started { readbacks, waits: Vec::new(), owned_futures: Vec::new(), apply: s.apply }
    }

    /// The blocking path: every step waits for its data. When a step fails the staged temporaries of the steps
    /// that never ran are released too.
    fn run_steps_blocking(&mut self, steps: Vec<ReadStep>, cmd: &str) -> GlResult<()> {
        // Several steps (the layers / bands of one image): start every readback first, so that their submissions
        // and map requests overlap instead of costing one GPU round trip each (a 3D texture of 48 layers is 48 of
        // them). Each readback copies its source when started, in stream order, so the data is the same.
        let total: u64 = steps.iter().flat_map(|s| s.srcs.iter()).map(|s| s.layout().2).sum();
        if steps.len() > 1 && total <= DEFER_LIMIT_BYTES {
            self.submit();
            let started: Vec<Started> = steps.into_iter().map(|s| self.start_step(s)).collect();
            return self.finish_started_blocking(started, cmd);
        }
        let mut steps = steps.into_iter();
        while let Some(s) = steps.next() {
            if let Err(e) = self.run_step_blocking(s, cmd) {
                for rest in steps {
                    for st in &rest.staged {
                        self.release_staged_read(st);
                    }
                    self.release_owned(&rest.srcs);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    /// Waits for the readbacks of started steps in order and applies each step; the readbacks of the steps after a
    /// failing one are released.
    fn finish_started_blocking(&mut self, started: Vec<Started>, cmd: &str) -> GlResult<()> {
        let mut it = started.into_iter();
        while let Some(Started { readbacks, apply, .. }) = it.next() {
            let mut data = Vec::with_capacity(readbacks.len());
            for (i, rb) in readbacks.iter().enumerate() {
                match self.wait_readback(*rb, cmd) {
                    Ok(d) => data.push((*rb, d)),
                    Err(e) => {
                        for r in &readbacks[i + 1..] {
                            self.adapter.release_readback(r.id);
                        }
                        for rest in it {
                            for r in &rest.readbacks {
                                self.adapter.release_readback(r.id);
                            }
                        }
                        return Err(e);
                    }
                }
            }
            if let Err(e) = apply(self, data) {
                for rest in it {
                    for r in &rest.readbacks {
                        self.adapter.release_readback(r.id);
                    }
                }
                return Err(e);
            }
        }
        Ok(())
    }

    fn run_step_blocking(&mut self, s: ReadStep, cmd: &str) -> GlResult<()> {
        if !s.srcs.is_empty() {
            self.submit();
        }
        let Started { readbacks, apply, .. } = self.start_step(s);
        let mut data = Vec::with_capacity(readbacks.len());
        for (i, rb) in readbacks.iter().enumerate() {
            match self.wait_readback(*rb, cmd) {
                Ok(d) => data.push((*rb, d)),
                Err(e) => {
                    for r in &readbacks[i + 1..] {
                        self.adapter.release_readback(r.id);
                    }
                    return Err(e);
                }
            }
        }
        apply(self, data)
    }

    fn register_deferred(&mut self, steps: Vec<Started>) -> DeferredId {
        self.deferred.next = self.deferred.next.wrapping_add(1).max(1);
        let id = self.deferred.next;
        self.deferred.pending.insert(id, steps);
        id
    }

    /// Starts reading `src` and registers `finish` to run with its data once complete (see the module docs). The
    /// read is deferred even when it would complete at once: [`Context::complete_deferred`] finishes it.
    pub fn read_deferred(
        &mut self,
        src: &ReadSource,
        finish: FinishFn,
    ) -> DeferredId {
        self.submit();
        let step = ReadStep {
            srcs: vec![*src],
            staged: Vec::new(),
            apply: Box::new(move |ctx, mut data| {
                let (rb, d) = data.pop().ok_or_else(|| GlError::out_of_memory("readback without data"))?;
                finish(ctx, &d, rb)
            }),
        };
        let s = self.start_step(step);
        let id = self.register_deferred(vec![s]);
        self.deferred.started = id;
        id
    }

    /// `glFinish` in try-sync mode: submits, then registers a deferred completion that is ready once the submitted
    /// work and the coherent copy-backs it started are done (the completion applies the copy-backs). Like the TS
    /// engine's promise-returning `glFinish`, later GL calls run meanwhile.
    pub(crate) fn finish_deferred(&mut self) -> DeferredId {
        self.submit();
        let done = self.adapter.on_submitted_work_done();
        let mut waits = vec![done];
        waits.extend(crate::buffers::copy_back_futures(self));
        let step = Started {
            readbacks: Vec::new(),
            waits,
            owned_futures: vec![done],
            apply: Box::new(|ctx, _| {
                crate::buffers::poll_copy_backs(ctx);
                Ok(())
            }),
        };
        let id = self.register_deferred(vec![step]);
        self.deferred.started = id;
        id
    }

    /// Registers a deferred completion that runs `apply` once `future` is complete (try-sync mode: the command
    /// returns at once, the embedder awaits the future and calls [`Context::complete_deferred`], so `apply` runs
    /// when the GPU is done, not when something polls). `owns_future`: the completion releases the future.
    pub(crate) fn defer_after(&mut self, future: FutureId, owns_future: bool, apply: impl FnOnce(&mut Context) + Send + 'static) -> DeferredId {
        let step = Started {
            readbacks: Vec::new(),
            waits: vec![future],
            owned_futures: if owns_future { vec![future] } else { Vec::new() },
            apply: Box::new(move |ctx, _| {
                apply(ctx);
                Ok(())
            }),
        };
        let id = self.register_deferred(vec![step]);
        self.deferred.started = id;
        id
    }

    /// The deferred read the running command registered (0: none); clears it. The API layer reports it to the
    /// embedder after each blocking command.
    pub fn take_started_deferred(&mut self) -> DeferredId {
        std::mem::take(&mut self.deferred.started)
    }

    /// Whether `id` is a deferred read that has not completed or been cancelled.
    pub fn has_deferred(&self, id: DeferredId) -> bool {
        self.deferred.pending.contains_key(&id)
    }

    /// The first future of deferred read `id` that is not complete yet (what an embedder awaits before calling
    /// [`Context::complete_deferred`] again); `None` when all are complete or the id is unknown.
    pub fn deferred_future(&self, id: DeferredId) -> Option<FutureId> {
        let steps = self.deferred.pending.get(&id)?;
        steps.iter().flat_map(|s| s.futures()).find(|f| !self.adapter.poll(*f))
    }

    /// Finishes deferred read `id` when all its readbacks are complete: runs the conversions, records their errors
    /// (also returned) and forgets the read. `None` while pending. An unknown id completes as `Some(Ok(()))`.
    pub fn complete_deferred(&mut self, id: DeferredId) -> Option<GlResult<()>> {
        let r = self.complete_deferred_inner(id)?;
        if let Err(e) = &r {
            self.error(e.clone());
        }
        Some(r)
    }

    /// [`Context::complete_deferred`] without recording the error (the running command returns it itself).
    fn complete_deferred_inner(&mut self, id: DeferredId) -> Option<GlResult<()>> {
        let Some(steps) = self.deferred.pending.get(&id) else { return Some(Ok(())) };
        if steps.iter().flat_map(|s| s.futures()).any(|f| !self.adapter.poll(f)) {
            return None;
        }
        let steps = self.deferred.pending.remove(&id)?;
        // (Stale data is not applied after a failed GPU allocation, as in `wait_readback`.)
        let mut result = match self.device_out_of_memory("deferred read") {
            Some(e) => Err(e),
            None => Ok(()),
        };
        for s in steps {
            for f in &s.owned_futures {
                self.adapter.release_future(*f);
            }
            if result.is_err() {
                for r in &s.readbacks {
                    self.adapter.release_readback(r.id);
                }
                continue;
            }
            let mut data = Vec::with_capacity(s.readbacks.len());
            for (i, rb) in s.readbacks.iter().enumerate() {
                match self.adapter.take_readback(rb.id) {
                    Some(d) => data.push((*rb, d)),
                    None => {
                        result = Err(GlError::out_of_memory("the readback failed"));
                        for r in &s.readbacks[i + 1..] {
                            self.adapter.release_readback(r.id);
                        }
                        break;
                    }
                }
            }
            if result.is_ok() {
                result = (s.apply)(self, data);
            }
        }
        Some(result)
    }

    /// Abandons deferred read `id` (its readbacks are released, nothing is written). Used when the device is lost.
    pub fn cancel_deferred(&mut self, id: DeferredId) {
        if let Some(steps) = self.deferred.pending.remove(&id) {
            for s in steps {
                for r in s.readbacks {
                    self.adapter.release_readback(r.id);
                }
                for f in s.owned_futures {
                    self.adapter.release_future(f);
                }
            }
        }
    }

    /// Abandons every deferred read registered after `first` (a command that turned out to have to wait is rolled
    /// back, see `Context::checkpoint`).
    pub fn cancel_deferred_since(&mut self, first: DeferredId) {
        let ids: Vec<u32> = self.deferred.pending.keys().copied().filter(|&i| i > first).collect();
        for i in ids {
            self.cancel_deferred(i);
        }
        self.deferred.started = 0;
    }

    /// The newest deferred id handed out so far (for [`Context::cancel_deferred_since`]).
    pub fn last_deferred_id(&self) -> DeferredId {
        self.deferred.next
    }

    /// Releases the readbacks of every pending deferred read (context drop).
    pub(crate) fn drop_deferred(&mut self) {
        let ids: Vec<u32> = self.deferred.pending.keys().copied().collect();
        for i in ids {
            self.cancel_deferred(i);
        }
    }
}

/// The source of a buffer range read widened to multiples of 4 (as WebGPU copies require), and the bytes to skip
/// at its start. `gpu_size` bounds the widened range.
pub(crate) fn buffer_read_source(buffer: BufferId, gpu_size: u64, offset: u64, size: u64, cmd: &str) -> GlResult<(ReadSource, usize)> {
    let start = offset & !3;
    let end = (offset + size).next_multiple_of(4).min(gpu_size);
    if end < offset + size {
        return Err(GlError::invalid_value(format!("{cmd}: range outside the buffer")));
    }
    Ok((ReadSource::Buffer { buffer, offset: start, size: end - start }, (offset - start) as usize))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use crate::buffers::spy::spy_context;
    use crate::context::test_context;

    use super::*;

    #[test]
    fn buffer_reads_are_widened_to_words() {
        let (mut c, _) = test_context();
        let d = c.read_buffer_now(gpu::BufferId(5), 32, 3, 6, "glTest").unwrap();
        assert_eq!(d.len(), 6);
        assert!(c.read_buffer_now(gpu::BufferId(5), 8, 6, 4, "glTest").is_err());
        assert!(c.read_buffer_now(gpu::BufferId(5), 8, 0, 0, "glTest").unwrap().is_empty());
    }

    #[test]
    fn finish_defers_in_try_sync_mode_and_blocks_otherwise() {
        let (mut c, spy) = spy_context();
        spy.done.store(false, Ordering::SeqCst);
        {
            let _t = gpu::try_sync();
            c.finish().unwrap();
            assert!(!gpu::would_block_hit(), "a deferred glFinish does not roll back");
        }
        let id = c.take_started_deferred();
        assert!(id != 0 && c.has_deferred(id));
        assert!(c.deferred_future(id).is_some());
        // Other calls run meanwhile.
        c.clear(crate::enums::GL_COLOR_BUFFER_BIT).unwrap();
        assert!(c.complete_deferred(id).is_none(), "pending while the queue is busy");
        spy.done.store(true, Ordering::SeqCst);
        assert!(c.complete_deferred(id).unwrap().is_ok());
        assert!(!c.has_deferred(id));
        // Outside try-sync mode glFinish waits (the spy's wait completes) and defers nothing.
        spy.done.store(false, Ordering::SeqCst);
        c.finish().unwrap();
        assert_eq!(c.take_started_deferred(), 0);
    }

    fn src() -> ReadSource {
        ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 8 }
    }

    fn copy_step(out: &OutMem) -> ReadStep {
        let out = out.clone();
        ReadStep {
            srcs: vec![src()],
            staged: Vec::new(),
            apply: Box::new(move |_, data| {
                out.with(8, |o| o.copy_from_slice(&data[0].1));
                Ok(())
            }),
        }
    }

    #[test]
    fn deferred_read_completes_when_the_future_does() {
        let (mut c, spy) = spy_context();
        spy.done.store(false, Ordering::SeqCst);
        *spy.readback_bytes.lock().unwrap() = Some(vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let got = Arc::new(Mutex::new(Vec::new()));
        let g = got.clone();
        let id = c.read_deferred(
            &src(),
            Box::new(move |_, d, _| {
                g.lock().unwrap().extend_from_slice(d);
                Ok(())
            }),
        );
        assert!(id != 0 && c.has_deferred(id));
        assert_eq!(c.take_started_deferred(), id);
        assert!(c.deferred_future(id).is_some());
        assert!(c.complete_deferred(id).is_none(), "pending while the future is");
        assert!(got.lock().unwrap().is_empty());
        spy.done.store(true, Ordering::SeqCst);
        assert!(c.deferred_future(id).is_none());
        assert!(c.complete_deferred(id).unwrap().is_ok());
        assert_eq!(*got.lock().unwrap(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(!c.has_deferred(id));
    }

    #[test]
    fn a_failing_finish_is_recorded() {
        let (mut c, _spy) = spy_context();
        let id = c.read_deferred(&src(), Box::new(|_, _, _| Err(GlError::invalid_operation("boom"))));
        assert!(c.complete_deferred(id).unwrap().is_err());
        assert_eq!(c.take_last_error().unwrap().code, crate::enums::GL_INVALID_OPERATION);
    }

    #[test]
    fn pending_deferred_reads_are_released_on_drop_and_cancel() {
        let (mut c, spy) = spy_context();
        spy.done.store(false, Ordering::SeqCst);
        let a = c.read_deferred(&src(), Box::new(|_, _, _| Ok(())));
        let _b = c.read_deferred(&src(), Box::new(|_, _, _| Ok(())));
        c.cancel_deferred(a);
        assert!(!c.has_deferred(a));
        assert_eq!(spy.released_readbacks.load(Ordering::SeqCst), 1);
        drop(c);
        assert_eq!(spy.released_readbacks.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn steps_defer_only_in_try_sync_mode_when_allowed() {
        let (mut c, spy) = spy_context();
        spy.done.store(false, Ordering::SeqCst);
        *spy.readback_bytes.lock().unwrap() = Some(vec![9; 8]);
        let out = OutMem::shared(vec![0u8; 8]);
        {
            let _t = gpu::try_sync();
            c.run_read_steps(vec![copy_step(&out)], "glTest", true).unwrap();
        }
        let id = c.take_started_deferred();
        assert!(id != 0);
        let OutMem::Shared(first) = &out else { unreachable!() };
        assert_eq!(*first.lock().unwrap(), vec![0; 8], "nothing written before completion");
        let first = out;
        let out = OutMem::shared(vec![0u8; 8]);
        {
            let _t = gpu::try_sync();
            c.run_read_steps(vec![copy_step(&out)], "glTest", true).unwrap();
        }
        let id2 = c.take_started_deferred();
        spy.done.store(true, Ordering::SeqCst);
        assert!(c.complete_deferred(id).unwrap().is_ok());
        assert!(c.complete_deferred(id2).unwrap().is_ok());
        assert_eq!(first.take_shared(), vec![9; 8]);
        assert_eq!(out.take_shared(), vec![9; 8]);
        // Not allowed to defer: the blocking path waits (the spy's wait completes).
        spy.done.store(false, Ordering::SeqCst);
        let out = OutMem::shared(vec![0u8; 8]);
        {
            let _t = gpu::try_sync();
            c.run_read_steps(vec![copy_step(&out)], "glTest", false).unwrap();
        }
        assert_eq!(c.take_started_deferred(), 0);
        assert_eq!(out.take_shared(), vec![9; 8]);
    }

    #[test]
    fn ready_steps_run_at_once_in_try_sync_mode() {
        let (mut c, spy) = spy_context();
        *spy.readback_bytes.lock().unwrap() = Some(vec![7; 8]);
        let out = OutMem::shared(vec![0u8; 8]);
        let _t = gpu::try_sync();
        c.run_read_steps(vec![copy_step(&out)], "glTest", true).unwrap();
        assert_eq!(c.take_started_deferred(), 0);
        assert_eq!(out.take_shared(), vec![7; 8]);
    }

    fn staged_step(temp: u32, fail: bool) -> ReadStep {
        ReadStep {
            srcs: vec![src()],
            staged: vec![StagedRead { source: src(), texels: crate::passes::StagedTexels::F32, temp: Some(gpu::TextureId(temp)) }],
            apply: Box::new(move |_, _| if fail { Err(GlError::invalid_operation("boom")) } else { Ok(()) }),
        }
    }

    #[test]
    fn a_failing_step_releases_the_staged_textures_of_the_later_steps() {
        let (mut c, a) = test_context();
        let steps = vec![staged_step(901, true), staged_step(902, false), staged_step(903, false)];
        assert!(c.run_read_steps(steps, "glTest", false).is_err());
        c.submit();
        let released = a.released();
        for t in [901, 902, 903] {
            assert!(released.contains(&gpu::Resource::Texture(gpu::TextureId(t))), "texture {t} released: {released:?}");
        }
    }

    #[test]
    fn staged_textures_of_successful_steps_are_released_once() {
        let (mut c, a) = test_context();
        c.run_read_steps(vec![staged_step(911, false), staged_step(912, false)], "glTest", false).unwrap();
        c.submit();
        let n = |t| a.released().iter().filter(|r| **r == gpu::Resource::Texture(gpu::TextureId(t))).count();
        assert_eq!((n(911), n(912)), (1, 1));
    }

    fn owned_step(buffer: u32, fail: bool) -> ReadStep {
        ReadStep {
            srcs: vec![ReadSource::Buffer { buffer: gpu::BufferId(buffer), offset: 0, size: 8 }],
            staged: Vec::new(),
            apply: Box::new(move |_, _| if fail { Err(GlError::invalid_operation("boom")) } else { Ok(()) }),
        }
    }

    #[test]
    fn owned_scratch_buffers_are_released_once_even_when_a_step_fails() {
        let (mut c, a) = test_context();
        for b in [51, 52, 53] {
            c.own_read_buffer(gpu::BufferId(b));
        }
        let steps = vec![owned_step(51, true), owned_step(52, false), owned_step(53, false)];
        assert!(c.run_read_steps(steps, "glTest", false).is_err());
        c.submit();
        let n = |b| a.released().iter().filter(|r| **r == gpu::Resource::Buffer(gpu::BufferId(b))).count();
        assert_eq!((n(51), n(52), n(53)), (1, 1, 1));
        // Buffers the steps do not own are left alone.
        c.run_read_steps(vec![owned_step(54, false)], "glTest", false).unwrap();
        c.submit();
        assert_eq!(n(54), 0);
    }
}
