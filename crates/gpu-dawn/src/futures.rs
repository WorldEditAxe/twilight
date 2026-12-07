//! Readbacks and futures. Completion state lives in a per-operation `Arc<OpState>` that the Dawn callback
//! updates through its userdata pointer; the callback never touches the main lock.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpu::*;

use crate::convert::*;
use crate::ffi::*;
use crate::instance::WAIT_SLICE;
use crate::tables::Inner;
use crate::DawnAdapter;

const PENDING: u8 = 0;
const OK: u8 = 1;
const FAILED: u8 = 2;

/// Completion state of one asynchronous operation.
#[derive(Default)]
pub struct OpState(AtomicU8);

impl OpState {
    fn set(&self, ok: bool) {
        self.0.store(if ok { OK } else { FAILED }, Ordering::Release);
    }

    pub fn is_done(&self) -> bool {
        self.0.load(Ordering::Acquire) != PENDING
    }

    pub fn is_ok(&self) -> bool {
        self.0.load(Ordering::Acquire) == OK
    }
}

/// A future in flight.
pub struct FutureRec {
    future: WGPUFuture,
    state: Arc<OpState>,
}

/// A readback in flight: the staging buffer and the map request.
pub struct ReadbackRec {
    staging: WGPUBuffer,
    /// Size of the mapped range.
    size: u64,
    /// Size of the staging buffer (its pool size class).
    cap: u64,
    /// The data size reported to the caller (≤ `size`).
    data_size: u64,
    future: FutureId,
}

/// Staging buffers up to this size are pooled (rounded up to a power of two), like the TS `readbackPool`.
const POOL_MAX_BUFFER: u64 = 64 << 20;
/// Total bytes the idle pool keeps.
const POOL_MAX_BYTES: u64 = 256 << 20;
/// Released readbacks that wait for their map request to finish (so their buffers can be pooled); more are destroyed.
const ZOMBIES_MAX: usize = 1024;

/// The size class of a pooled staging buffer.
fn pool_class(size: u64) -> u64 {
    if size > POOL_MAX_BUFFER { size } else { size.next_power_of_two().max(256) }
}

/// One reference to the state for the callback's userdata (reclaimed by the callback).
fn userdata(state: &Arc<OpState>) -> *mut c_void {
    Arc::into_raw(state.clone()) as *mut c_void
}

/// The userdata of a map request's callback ([`on_map`]): one counted reference to `state`.
pub(crate) fn map_userdata(state: &Arc<OpState>) -> *mut c_void {
    userdata(state)
}

pub(crate) unsafe extern "C" fn on_map(status: WGPUMapAsyncStatus, _message: WGPUStringView, ud1: *mut c_void, _ud2: *mut c_void) {
    // SAFETY: ud1 is the `Arc<OpState>` reference made by `userdata` for this callback, which runs once.
    let state = unsafe { Arc::from_raw(ud1 as *const OpState) };
    state.set(status == WGPUMapAsyncStatus_Success);
}

unsafe extern "C" fn on_work_done(
    status: WGPUQueueWorkDoneStatus,
    _message: WGPUStringView,
    ud1: *mut c_void,
    _ud2: *mut c_void,
) {
    // SAFETY: ud1 is the `Arc<OpState>` reference made by `userdata` for this callback, which runs once.
    let state = unsafe { Arc::from_raw(ud1 as *const OpState) };
    state.set(status == WGPUQueueWorkDoneStatus_Success);
}

impl Inner {
    fn add_future(&mut self, future: WGPUFuture, state: Arc<OpState>) -> FutureId {
        self.next_future += 1;
        let id = self.next_future;
        self.futures.insert(id, FutureRec { future, state });
        FutureId(id)
    }

    /// A copy of `src` into a staging buffer (own encoder and submission), mapped asynchronously.
    pub fn readback(&mut self, src: &ReadSource) -> Readback {
        crate::create::note_event("readback");
        crate::create::note_gauge("readbacks in flight", self.readbacks.len() as u64);
        crate::create::note_gauge("staging pool", self.staging_pool.len() as u64);
        self.sweep_staging_zombies();
        let (bytes_per_row, rows_per_image, size) = src.layout();
        let staging_size = align_up(size.max(1), 4);
        let cap = pool_class(staging_size);
        let mut desc: WGPUBufferDescriptor = zeroed();
        desc.label = sv("Twilight readback");
        desc.usage = (WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst) as WGPUBufferUsage;
        desc.size = cap;
        let state = Arc::new(OpState::default());
        let errors_before = self.shared.reported();
        // SAFETY: device, queue and the looked-up objects are live (main lock held); the staging buffer is owned
        // by the readback record; the encoder and command buffer are released after use; the map callback's
        // userdata is a counted `Arc` reference.
        let (staging, future) = unsafe {
            let staging = match self.staging_pool.iter().position(|(sz, _)| *sz == cap) {
                Some(i) => {
                    let (sz, b) = self.staging_pool.swap_remove(i);
                    self.staging_pool_bytes -= sz;
                    b
                }
                None => {
                    crate::create::note_resource("buffer", "Twilight readback", cap);
                    wgpuDeviceCreateBuffer(self.device, &desc)
                }
            };
            let enc = wgpuDeviceCreateCommandEncoder(self.device, std::ptr::null());
            match *src {
                ReadSource::Buffer { buffer, offset, size } => {
                    let b = self.tables.buffers.ptr(buffer.0);
                    if b.is_null() {
                        self.bad_handle("readback: unknown buffer");
                    } else {
                        wgpuCommandEncoderCopyBufferToBuffer(enc, b, offset, staging, 0, size);
                    }
                }
                ReadSource::Texture { texture, mip_level, origin: o, size, aspect, .. } => {
                    let t = self.tables.textures.ptr(texture.0);
                    if t.is_null() {
                        self.bad_handle("readback: unknown texture");
                    } else {
                        let s = WGPUTexelCopyTextureInfo {
                            texture: t,
                            mipLevel: mip_level,
                            origin: origin(o),
                            aspect: texture_aspect(aspect),
                        };
                        let d = WGPUTexelCopyBufferInfo {
                            layout: WGPUTexelCopyBufferLayout { offset: 0, bytesPerRow: bytes_per_row, rowsPerImage: rows_per_image },
                            buffer: staging,
                        };
                        let e = extent(size);
                        wgpuCommandEncoderCopyTextureToBuffer(enc, &s, &d, &e);
                    }
                }
            }
            let cb = wgpuCommandEncoderFinish(enc, std::ptr::null());
            wgpuCommandEncoderRelease(enc);
            self.queue_submit(cb, errors_before);
            self.submissions += 1;
            let mut info: WGPUBufferMapCallbackInfo = zeroed();
            info.mode = WGPUCallbackMode_AllowProcessEvents;
            info.callback = Some(on_map);
            info.userdata1 = userdata(&state);
            let future = wgpuBufferMapAsync(staging, WGPUMapMode_Read, 0, staging_size as usize, info);
            (staging, future)
        };
        let fid = self.add_future(future, state);
        self.next_readback += 1;
        let id = ReadbackId(self.next_readback);
        self.readbacks.insert(id.0, ReadbackRec { staging, size: staging_size, cap, data_size: size, future: fid });
        Readback { id, future: fid, bytes_per_row, rows_per_image, size }
    }

    /// Releases a record; `reusable`: its buffer is unmapped and idle, so the pool may keep it.
    fn drop_readback(&mut self, rec: ReadbackRec, reusable: bool) {
        self.futures.remove(&rec.future.0);
        if reusable && rec.cap <= POOL_MAX_BUFFER && self.staging_pool_bytes + rec.cap <= POOL_MAX_BYTES {
            self.staging_pool_bytes += rec.cap;
            self.staging_pool.push((rec.cap, rec.staging));
            return;
        }
        // SAFETY: the staging buffer is owned by the record, destroyed and released once.
        unsafe {
            wgpuBufferDestroy(rec.staging);
            wgpuBufferRelease(rec.staging);
        }
    }

    /// The data of a completed readback; releases it.
    pub fn take_readback(&mut self, id: ReadbackId) -> Option<Vec<u8>> {
        crate::create::note_event("take_readback");
        let ready = {
            let rec = self.readbacks.get(&id.0)?;
            self.futures.get(&rec.future.0).is_some_and(|f| f.state.is_ok())
        };
        let rec = self.readbacks.remove(&id.0)?;
        let data = if ready {
            // SAFETY: the buffer is mapped for reading (its map callback reported success); the pointer is valid
            // for the mapped range until `wgpuBufferUnmap`.
            unsafe {
                let p = wgpuBufferGetConstMappedRange(rec.staging, 0, rec.size as usize) as *const u8;
                let v = if p.is_null() { None } else { Some(std::slice::from_raw_parts(p, rec.data_size as usize).to_vec()) };
                wgpuBufferUnmap(rec.staging);
                v
            }
        } else {
            None
        };
        self.drop_readback(rec, ready);
        data
    }

    /// Gives up a readback whose data nobody wants. Its staging buffer is not destroyed (creating a mappable buffer costs
    /// milliseconds on some drivers, and a program that restarts its occlusion queries releases one readback per flush): when
    /// the map request has finished the buffer is unmapped and pooled, otherwise it is pooled once it does.
    pub fn release_readback(&mut self, id: ReadbackId) {
        let Some(rec) = self.readbacks.remove(&id.0) else { return };
        crate::create::note_event("release_readback");
        match self.futures.remove(&rec.future.0).map(|f| f.state) {
            Some(state) if state.is_done() => self.recycle_staging(rec, state.is_ok()),
            Some(state) => {
                crate::create::note_event("release_readback pending");
                if self.staging_zombies.len() >= ZOMBIES_MAX {
                    let (old, _) = self.staging_zombies.remove(0);
                    self.drop_readback(old, false);
                }
                self.staging_zombies.push((rec, state));
            }
            None => self.drop_readback(rec, false),
        }
    }

    /// A released readback whose map request finished: `mapped` (it succeeded) unmaps the buffer for the pool.
    fn recycle_staging(&mut self, rec: ReadbackRec, mapped: bool) {
        if mapped {
            // SAFETY: the map request succeeded, so the buffer is mapped; unmapping makes it idle again.
            unsafe { wgpuBufferUnmap(rec.staging) };
        }
        self.drop_readback(rec, mapped);
    }

    /// Pools (or destroys) the buffers of released readbacks whose map requests have finished since.
    fn sweep_staging_zombies(&mut self) {
        if self.staging_zombies.is_empty() {
            return;
        }
        // SAFETY: the instance is live (main lock held); the callbacks only touch their `OpState`.
        unsafe { wgpuInstanceProcessEvents(self.instance) };
        let mut i = 0;
        while i < self.staging_zombies.len() {
            if self.staging_zombies[i].1.is_done() {
                let (rec, state) = self.staging_zombies.swap_remove(i);
                self.recycle_staging(rec, state.is_ok());
            } else {
                i += 1;
            }
        }
    }

    /// Destroys the idle pooled staging buffers.
    pub fn clear_staging_pool(&mut self) {
        for (rec, _) in std::mem::take(&mut self.staging_zombies) {
            self.drop_readback(rec, false);
        }
        for (_, b) in self.staging_pool.drain(..) {
            // SAFETY: pooled buffers are unmapped, owned by the pool, and destroyed and released once.
            unsafe {
                wgpuBufferDestroy(b);
                wgpuBufferRelease(b);
            }
        }
        self.staging_pool_bytes = 0;
    }

    pub fn on_submitted_work_done(&mut self) -> FutureId {
        // (The staged writes are work submitted before this.)
        self.submit_uploads();
        let state = Arc::new(OpState::default());
        let mut info: WGPUQueueWorkDoneCallbackInfo = zeroed();
        info.mode = WGPUCallbackMode_AllowProcessEvents;
        info.callback = Some(on_work_done);
        info.userdata1 = userdata(&state);
        // SAFETY: the queue is live (main lock held); the callback's userdata is a counted `Arc` reference.
        let future = unsafe { wgpuQueueOnSubmittedWorkDone(self.queue, info) };
        self.add_future(future, state)
    }

    pub fn release_future(&mut self, f: FutureId) {
        self.futures.remove(&f.0);
    }

    #[cfg(not(feature = "browser"))]
    pub(crate) fn collect_gpu_profile(&mut self) {
        if let Some(profiler) = &mut self.gpu_profiler {
            profiler.collect(self.instance, false);
        }
    }
}

impl Inner {
    /// Waits (with the main lock held) until the work submitted so far is done, at most `limit`: `false` when it was not.
    #[cfg(not(feature = "browser"))]
    pub(crate) fn wait_submitted_work(&mut self, limit: Duration) -> bool {
        let future = self.on_submitted_work_done();
        let Some((state, fut)) = self.futures.get(&future.0).map(|r| (r.state.clone(), r.future)) else { return true };
        let start = Instant::now();
        while !state.is_done() && !self.shared.is_lost() && start.elapsed() < limit {
            let mut info = WGPUFutureWaitInfo { future: fut, completed: 0 };
            // SAFETY: the instance is live (main lock held); `info` outlives the call; the callback only touches its `OpState`.
            unsafe { wgpuInstanceWaitAny(self.instance, 1, &mut info, 20_000_000) };
        }
        let done = state.is_done();
        self.release_future(future);
        done
    }

    /// `TWILIGHT_SYNC_SUBMIT`: waits for each command buffer to finish and, when the device is lost by it, prints its commands
    /// (a GPU fault is reported by a later wait, long after the work that caused it was submitted).
    #[cfg(not(feature = "browser"))]
    pub(crate) fn sync_submit_check(&mut self, commands: &[Command]) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("TWILIGHT_SYNC_SUBMIT").is_some_and(|v| !v.is_empty() && v != "0")) || self.shared.is_lost() {
            return;
        }
        let future = self.on_submitted_work_done();
        let Some((state, fut)) = self.futures.get(&future.0).map(|r| (r.state.clone(), r.future)) else { return };
        let start = std::time::Instant::now();
        while !state.is_done() && !self.shared.is_lost() && start.elapsed() < std::time::Duration::from_secs(10) {
            let mut info = WGPUFutureWaitInfo { future: fut, completed: 0 };
            // SAFETY: the instance is live (main lock held); `info` outlives the call.
            unsafe { wgpuInstanceWaitAny(self.instance, 1, &mut info, 20_000_000) };
        }
        // SAFETY: the instance is live (main lock held).
        unsafe { wgpuInstanceProcessEvents(self.instance) };
        if self.shared.is_lost() || !state.is_done() {
            let why = self.shared.lost.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|l| format!("destroyed {} {}", l.destroyed, l.message));
            eprintln!(
                "Twilight: the device was lost or stuck with this command buffer ({} commands): done {} after {:?}, lost {:?}",
                commands.len(),
                state.is_done(),
                start.elapsed(),
                why
            );
            // (`TWILIGHT_SYNC_SUBMIT=all` prints every command.)
            let shown = if std::env::var_os("TWILIGHT_SYNC_SUBMIT").is_some_and(|v| v == "all" || v == "pass") { usize::MAX } else { 120 };
            for (i, c) in commands.iter().enumerate().take(shown) {
                let text = format!("{c:?}");
                eprintln!("  [{i}] {}", &text[..text.len().min(260)]);
            }
        }
        self.release_future(future);
    }
}

/// `TWILIGHT_SYNC_SUBMIT=pass`: `commands` cut after every pass (each part is submitted and waited for on its own, so the one
/// that loses the device is named); `None` when the mode is off or there is nothing to cut.
#[cfg(not(feature = "browser"))]
pub(crate) fn sync_submit_parts(commands: &[Command]) -> Option<Vec<&[Command]>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("TWILIGHT_SYNC_SUBMIT").is_some_and(|v| v == "pass")) {
        return None;
    }
    let mut parts = Vec::new();
    let mut from = 0;
    for (i, c) in commands.iter().enumerate() {
        if matches!(c, Command::EndRenderPass | Command::EndComputePass) {
            parts.push(&commands[from..=i]);
            from = i + 1;
        }
    }
    if from < commands.len() {
        parts.push(&commands[from..]);
    }
    (parts.len() > 1).then_some(parts)
}

impl DawnAdapter {
    pub(crate) fn poll_impl(&self, future: FutureId) -> bool {
        let g = self.lock();
        #[cfg(not(feature = "browser"))]
        let mut g = g;
        #[cfg(not(feature = "browser"))]
        g.collect_gpu_profile();
        let Some(rec) = g.futures.get(&future.0) else { return true };
        if rec.state.is_done() {
            return true;
        }
        // SAFETY: the instance is live (main lock held).
        unsafe { wgpuInstanceProcessEvents(g.instance) };
        g.futures.get(&future.0).is_none_or(|r| r.state.is_done())
    }

    pub(crate) fn wait_impl(&self, future: FutureId, timeout_ns: u64) -> WaitResult {
        let (state, fut) = match self.lock().futures.get(&future.0) {
            Some(r) => (r.state.clone(), r.future),
            None => return WaitResult::Completed,
        };
        let deadline = (timeout_ns != u64::MAX).then(|| Instant::now() + Duration::from_nanos(timeout_ns));
        loop {
            if state.is_done() {
                #[cfg(not(feature = "browser"))]
                self.lock().collect_gpu_profile();
                return WaitResult::Completed;
            }
            let slice = match deadline {
                Some(d) => d.saturating_duration_since(Instant::now()).min(WAIT_SLICE),
                None => WAIT_SLICE,
            };
            {
                // One bounded slice per lock hold: other threads' calls interleave between slices.
                let g = self.lock();
                #[cfg(not(feature = "browser"))]
                let mut g = g;
                let mut info = WGPUFutureWaitInfo { future: fut, completed: 0 };
                // SAFETY: the instance is live (main lock held); `info` outlives the call. Callbacks fired here
                // only touch their own `OpState`.
                unsafe { wgpuInstanceWaitAny(g.instance, 1, &mut info, slice.as_nanos() as u64) };
                #[cfg(not(feature = "browser"))]
                g.collect_gpu_profile();
            }
            if state.is_done() {
                return WaitResult::Completed;
            }
            if self.shared.is_lost() {
                return WaitResult::Lost;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return WaitResult::TimedOut;
            }
        }
    }
}
