//! Buffers and textures made when the GPU is short of memory.
//!
//! WebGPU makes an *error object* when an allocation fails (`vkAllocateMemory` returning `VK_ERROR_OUT_OF_DEVICE_MEMORY`), and every
//! command buffer that uses it is invalid and dropped whole: the work silently does not happen, and readbacks return stale data. The
//! memory is often only briefly short: Dawn frees a destroyed buffer or texture once a submission made after the destruction has
//! finished, and other processes (parallel test runs) free theirs.
//!
//! So a creation is checked by the count of out-of-memory errors the uncaptured-error callback saw during the call. That is exact
//! and costs one atomic load: native Dawn reports a creation's error from inside it (`DeviceBase::APICreateBuffer` /
//! `APICreateTexture` -> `ConsumeError` -> `HandleError` -> `WGPUDeviceCallbackInfos::CallErrorCallback`, which calls the
//! uncaptured-error callback on the calling thread before the creation returns), and no error scope is open around a first try
//! (this module is the only one that pushes scopes), so the error cannot be captured elsewhere. The first try therefore never
//! waits for the GPU (an error-scope pop is a `WaitAny` round trip, ~1 ms per large allocation). Only the retries of a creation
//! that did run out of memory are additionally made in an out-of-memory error scope (belt and braces: the rare slow path).
//!
//! A creation that ran out of memory releases its error object, submits the staged uploads, gives back the memory pooled for
//! staging, waits for the submitted work (so the deferred frees land), and tries again; then again with growing pauses (the main
//! lock is released while it sleeps), for [`retry_budget`] in all. One that still fails keeps the error object, as before, and is
//! counted ([`crate::instance::Shared::oom`], `GraphicsAdapter::out_of_memory_count`): the GL and Vulkan engines report it
//! (`GL_OUT_OF_MEMORY`, `VK_ERROR_OUT_OF_DEVICE_MEMORY`) instead of going on with stale data.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::convert::*;
use crate::ffi::*;
use crate::tables::Inner;
use crate::DawnAdapter;

/// How long a creation keeps trying (`TWILIGHT_OOM_RETRY_MS`, default 10 s).
fn retry_budget() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| std::env::var("TWILIGHT_OOM_RETRY_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(10_000)))
}

/// After a creation failed for good, the ones made within this time try once more only (memory that stays short would make every
/// allocation wait the whole budget).
const AFTER_FAILURE: Duration = Duration::from_secs(2);

const SCOPE_PENDING: u32 = 0;
const SCOPE_CLEAN: u32 = 1;
const SCOPE_OOM: u32 = 2;

unsafe extern "C" fn on_pop_scope(status: WGPUPopErrorScopeStatus, ty: WGPUErrorType, _message: WGPUStringView, ud1: *mut c_void, _ud2: *mut c_void) {
    // SAFETY: ud1 is the `Arc<AtomicU32>` reference made for this callback by `pop_oom_scope`, which runs once.
    let state = unsafe { Arc::from_raw(ud1 as *const AtomicU32) };
    let oom = status == WGPUPopErrorScopeStatus_Success && ty == WGPUErrorType_OutOfMemory;
    state.store(if oom { SCOPE_OOM } else { SCOPE_CLEAN }, Ordering::Release);
}

impl Inner {
    /// Pops the out-of-memory error scope pushed before a creation: whether it caught an error.
    fn pop_oom_scope(&mut self) -> bool {
        let state = Arc::new(AtomicU32::new(SCOPE_PENDING));
        let mut info: WGPUPopErrorScopeCallbackInfo = zeroed();
        info.mode = WGPUCallbackMode_WaitAnyOnly;
        info.callback = Some(on_pop_scope);
        info.userdata1 = Arc::into_raw(state.clone()) as *mut c_void;
        // SAFETY: the device is live (main lock held); the callback's userdata is a counted `Arc` reference it reclaims.
        let future = unsafe { wgpuDevicePopErrorScope(self.device, info) };
        let start = Instant::now();
        // (Dawn knows a creation's errors when the call returns: the first wait completes it.)
        while state.load(Ordering::Acquire) == SCOPE_PENDING && !self.shared.is_lost() && start.elapsed() < Duration::from_secs(5) {
            let mut w = WGPUFutureWaitInfo { future, completed: 0 };
            // SAFETY: the instance is live (main lock held); `w` outlives the call.
            unsafe { wgpuInstanceWaitAny(self.instance, 1, &mut w, 100_000_000) };
        }
        state.load(Ordering::Acquire) == SCOPE_OOM
    }

    /// One try of a creation: the object `make` made, and whether it ran out of memory. `scoped` (retries only) also opens an
    /// out-of-memory error scope around it and waits for its result; the uncaptured-error count alone is exact (module docs).
    fn attempt<P>(&mut self, scoped: bool, make: &mut impl FnMut(&mut Inner) -> *mut P) -> (*mut P, bool) {
        let before = self.shared.oom_in_create.load(Ordering::Acquire);
        self.shared.creating.store(true, Ordering::Release);
        if scoped {
            // SAFETY: the device is live (main lock held); the scope is popped below.
            unsafe { wgpuDevicePushErrorScope(self.device, WGPUErrorFilter_OutOfMemory) };
        }
        let p = make(self);
        let caught = scoped && self.pop_oom_scope();
        self.shared.creating.store(false, Ordering::Release);
        let reported = self.shared.oom_in_create.load(Ordering::Acquire) != before;
        (p, caught || reported)
    }

    /// Gives memory back: the staged uploads are submitted, the pooled staging memory destroyed, and the work submitted so far is
    /// waited for, so that Dawn frees what was destroyed before it.
    fn free_deferred_memory(&mut self) {
        self.submit_uploads();
        self.clear_staging_pool();
        // SAFETY: the instance is live (main lock held).
        unsafe { self.uploads.trim(self.instance) };
        // (A submission after the destructions: Dawn frees their memory once it has finished.)
        // SAFETY: the queue is live (main lock held); an empty submission.
        unsafe { wgpuQueueSubmit(self.queue, 0, std::ptr::null()) };
        self.submissions += 1;
        self.wait_submitted_work(Duration::from_secs(5));
        // SAFETY: device and instance are live (main lock held).
        unsafe {
            wgpuDeviceTick(self.device);
            wgpuInstanceProcessEvents(self.instance);
        }
    }
}

impl DawnAdapter {
    /// Makes a buffer or texture of `bytes` bytes with `make`, trying again while the GPU is out of memory (see the module docs);
    /// `discard` releases an error object, `keep` puts the result in its table.
    pub(crate) fn create_robust<P, R>(
        &self,
        what: &str,
        label: &str,
        bytes: u64,
        mut make: impl FnMut(&mut Inner) -> *mut P,
        discard: unsafe extern "C" fn(*mut P),
        keep: impl FnOnce(&mut Inner, *mut P) -> R,
    ) -> R {
        let mut g = self.lock();
        // (The fast path: no error scope, no wait. See the module docs.)
        let (p, oom) = g.attempt(false, &mut make);
        if !oom {
            return keep(&mut *g, p);
        }
        let start = Instant::now();
        let budget = if g.oom_failed_at.is_some_and(|t| t.elapsed() < AFTER_FAILURE) { Duration::ZERO } else { retry_budget() };
        crate::create::note_event("out of memory: retry");
        let mut p = p;
        let mut tries = 1u32;
        loop {
            // SAFETY: `p` is the error object of the failed try, owned here and released once.
            unsafe { discard(p) };
            if tries > 1 {
                // Memory held by others (other processes) may come free: wait, without the lock, longer each time.
                let pause = Duration::from_millis(10u64 << (tries - 2).min(6)).min(Duration::from_millis(500));
                drop(g);
                std::thread::sleep(pause.min(budget.saturating_sub(start.elapsed())));
                g = self.lock();
            }
            g.free_deferred_memory();
            let (q, oom) = g.attempt(bytes >= gpu::LARGE_ALLOCATION, &mut make);
            tries += 1;
            if !oom {
                if std::env::var_os("TWILIGHT_LOG_ERRORS").is_some() {
                    eprintln!("Twilight: creating the {what} '{label}' ({bytes} bytes) succeeded after {tries} tries in {:.2} s", start.elapsed().as_secs_f64());
                }
                return keep(&mut *g, q);
            }
            p = q;
            if start.elapsed() >= budget || g.shared.is_lost() {
                break;
            }
        }
        // Failed for good: the error object stays (its uses are WebGPU errors, as before) and the failure is counted.
        g.oom_failed_at = Some(Instant::now());
        g.shared.oom.fetch_add(1, Ordering::AcqRel);
        let text = format!("out-of-memory: creating the {what} '{label}' ({bytes} bytes) failed {tries} times in {:.2} s", start.elapsed().as_secs_f64());
        eprintln!("Twilight: {text}");
        g.shared.push_error(text);
        keep(&mut *g, p)
    }
}
