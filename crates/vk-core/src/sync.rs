//! Fences, semaphores (binary and timeline) and events.
//!
//! All queues feed one WebGPU queue, so work executes in submission order and a semaphore only tracks whether its
//! signal operation has been *submitted* yet. A batch whose waits are not satisfied is parked (see
//! [`crate::device::Device`]) and runs when the signal arrives.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gpu::{FutureId, SharedAdapter, WaitResult};
use vk_types::*;

use crate::command::Recorded;
use crate::handle::np_handle;
use crate::util::lock;

pub struct Fence {
    state: Mutex<FenceState>,
}

/// `vkGetFenceStatus` calls that asked the GPU process (`VK_TWILIGHT_EXEC_TIMES` prints them).
pub static FENCE_POLLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Fence waits that asked the GPU process.
pub static FENCE_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct FenceState {
    signaled: bool,
    future: Option<FutureId>,
}

np_handle!(Fence, VkFence);

impl Fence {
    pub fn new(signaled: bool) -> Arc<Fence> {
        Arc::new(Fence { state: Mutex::new(FenceState { signaled, future: None }) })
    }

    /// Arms the fence with the completion of everything submitted so far.
    pub fn arm(&self, adapter: &SharedAdapter) {
        let mut s = lock(&self.state);
        if let Some(old) = s.future.take() {
            adapter.release_future(old);
        }
        s.signaled = false;
        s.future = Some(adapter.on_submitted_work_done());
    }

    pub fn reset(&self, adapter: &SharedAdapter) {
        let mut s = lock(&self.state);
        if let Some(old) = s.future.take() {
            adapter.release_future(old);
        }
        s.signaled = false;
    }

    /// `vkGetFenceStatus`: whether the fence is signaled now.
    pub fn status(&self, adapter: &SharedAdapter) -> bool {
        let mut s = lock(&self.state);
        if s.signaled {
            return true;
        }
        if s.future.is_some() {
            FENCE_POLLS.fetch_add(1, Ordering::Relaxed);
        }
        match s.future {
            Some(f) if adapter.poll(f) => {
                adapter.release_future(f);
                s.future = None;
                s.signaled = true;
                true
            }
            _ => false,
        }
    }

    /// Waits up to `timeout_ns`; `Completed` when signaled.
    pub fn wait(&self, adapter: &SharedAdapter, timeout_ns: u64) -> WaitResult {
        let future = {
            let s = lock(&self.state);
            if s.signaled {
                return WaitResult::Completed;
            }
            match s.future {
                // Never submitted with this fence: it can only time out.
                None => return WaitResult::TimedOut,
                Some(f) => f,
            }
        };
        FENCE_WAITS.fetch_add(1, Ordering::Relaxed);
        let r = adapter.wait(future, timeout_ns);
        if r == WaitResult::Completed {
            let mut s = lock(&self.state);
            if let Some(f) = s.future.take() {
                adapter.release_future(f);
            }
            s.signaled = true;
        }
        r
    }

    pub fn release(&self, adapter: &SharedAdapter) {
        if let Some(f) = lock(&self.state).future.take() {
            adapter.release_future(f);
        }
    }
}

/// A semaphore: binary (`value` is 0 or 1) or timeline.
pub struct Semaphore {
    pub timeline: bool,
    value: Mutex<u64>,
}

np_handle!(Semaphore, VkSemaphore);

impl Semaphore {
    pub fn new(timeline: bool, initial: u64) -> Arc<Semaphore> {
        Arc::new(Semaphore { timeline, value: Mutex::new(initial) })
    }

    pub fn value(&self) -> u64 {
        *lock(&self.value)
    }

    /// Whether a wait for `value` (ignored for binary semaphores) can proceed.
    pub fn ready(&self, value: u64) -> bool {
        let v = *lock(&self.value);
        if self.timeline {
            v >= value
        } else {
            v != 0
        }
    }

    /// Completes a satisfied wait (a binary semaphore becomes unsignaled).
    pub fn consume(&self) {
        if !self.timeline {
            *lock(&self.value) = 0;
        }
    }

    /// Signals: sets a binary semaphore, raises a timeline one to `value`.
    pub fn signal(&self, value: u64) {
        let mut v = lock(&self.value);
        if self.timeline {
            *v = (*v).max(value);
        } else {
            *v = 1;
        }
    }
}

/// `VkEvent`: a flag the host or the queue sets (queue-side set/reset happen in submission order).
pub struct Event {
    pub set: AtomicBool,
}

np_handle!(Event, VkEvent);

impl Event {
    pub fn new() -> Arc<Event> {
        Arc::new(Event { set: AtomicBool::new(false) })
    }

    pub fn is_set(&self) -> bool {
        self.set.load(Ordering::SeqCst)
    }
}

/// One `VkSubmitInfo`, owned: the waits, the recorded command buffers (snapshots) and the signals.
pub struct SubmitBatch {
    pub queue: u64,
    pub waits: Vec<(Arc<Semaphore>, u64)>,
    pub buffers: Vec<Arc<Recorded>>,
    pub signals: Vec<(Arc<Semaphore>, u64)>,
    pub fence: Option<Arc<Fence>>,
    /// The sparse binds the queue executes first (`vkQueueBindSparse`).
    pub sparse: Vec<crate::sparse_bind::SparseOp>,
}

impl SubmitBatch {
    pub fn ready(&self) -> bool {
        self.waits.iter().all(|(s, v)| s.ready(*v))
    }
}

/// Converts a wait outcome to the `VkResult` of the waiting command.
pub fn wait_result(r: WaitResult) -> VkResult {
    match r {
        WaitResult::Completed => VK_SUCCESS,
        WaitResult::TimedOut | WaitResult::WouldBlock => VK_TIMEOUT,
        WaitResult::Lost => VK_ERROR_DEVICE_LOST,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu::testing::NullAdapter;

    fn adapter() -> SharedAdapter {
        Arc::new(NullAdapter::default())
    }

    #[test]
    fn fence_lifecycle() {
        let a = adapter();
        let f = Fence::new(false);
        assert!(!f.status(&a));
        assert_eq!(f.wait(&a, 0), WaitResult::TimedOut);
        f.arm(&a);
        assert!(f.status(&a));
        assert_eq!(f.wait(&a, 0), WaitResult::Completed);
        f.reset(&a);
        assert!(!f.status(&a));
        assert!(Fence::new(true).status(&a));
    }

    #[test]
    fn binary_semaphore_is_consumed_by_a_wait() {
        let s = Semaphore::new(false, 0);
        assert!(!s.ready(0));
        s.signal(0);
        assert!(s.ready(0));
        s.consume();
        assert!(!s.ready(0));
    }

    #[test]
    fn timeline_semaphore_only_rises() {
        let s = Semaphore::new(true, 3);
        assert!(s.ready(3) && !s.ready(4));
        s.signal(10);
        s.signal(5);
        assert_eq!(s.value(), 10);
        s.consume();
        assert_eq!(s.value(), 10);
        assert!(s.ready(10));
    }

    #[test]
    fn wait_results() {
        assert_eq!(wait_result(WaitResult::Completed), VK_SUCCESS);
        assert_eq!(wait_result(WaitResult::TimedOut), VK_TIMEOUT);
        assert_eq!(wait_result(WaitResult::WouldBlock), VK_TIMEOUT);
        assert_eq!(wait_result(WaitResult::Lost), VK_ERROR_DEVICE_LOST);
    }

    #[test]
    fn events() {
        let e = Event::new();
        assert!(!e.is_set());
        e.set.store(true, Ordering::SeqCst);
        assert!(e.is_set());
    }
}
