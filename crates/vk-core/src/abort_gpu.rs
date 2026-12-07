//! `VK_KHR_shader_abort`: the fault buffer of the device, and the loss of the device that an abort is.
//!
//! A shader that can abort has the fault buffer (a storage buffer of the device, `vk_shader::VK_ABORT_BINDING`) in the group
//! of its state buffer. An aborting invocation takes a frame of it and stores its message there (see `vk_shader`'s
//! `declare_fault`): the first word counts the words taken, the frames start at the third. A submission that ran such shaders
//! is read back once it is done; if frames were taken the device is lost, and the frames are what
//! `vkGetDeviceFaultDebugInfoKHR` gives out.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use gpu::{buffer_usage, BufferDesc, BufferId, ReadSource};

use crate::device::Device;
use crate::util::lock;

/// Words of the fault buffer: the count, a spare word, and room for the frames.
const FAULT_WORDS: u64 = 1 << 18;

/// `maxShaderAbortMessageSize`: the most bytes of one message with its length, the least the extension allows.
pub const MAX_MESSAGE_SIZE: u64 = 65536;

#[derive(Default)]
pub struct AbortGpu {
    buffer: Mutex<Option<BufferId>>,
    /// A submission ran shaders that can abort and has not been looked at.
    pending: AtomicBool,
    /// The frames of the messages (`Some` once the device was lost by an abort).
    messages: Mutex<Option<Vec<u8>>>,
    lost: AtomicBool,
    /// Held while the fault buffer is looked at: a call that comes while another looks waits for what it found.
    poll: Mutex<()>,
}

impl Device {
    /// The fault buffer, made when a pipeline that can abort first needs it.
    pub fn abort_buffer(&self) -> BufferId {
        *lock(&self.abort_gpu.buffer).get_or_insert_with(|| {
            self.adapter.create_buffer(&BufferDesc { label: "vk fault buffer", size: FAULT_WORDS * 4, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST })
        })
    }

    /// A submission (already given to the queue) ran shaders that can abort.
    pub fn note_abort_possible(&self) {
        self.abort_gpu.pending.store(true, Ordering::Release);
    }

    /// Whether an abort lost the device (looks at the fault buffer if a submission may have aborted).
    pub fn abort_lost(&self) -> bool {
        self.poll_abort();
        self.abort_gpu.lost.load(Ordering::Acquire)
    }

    /// Whether the device is lost as far as is known without looking at the fault buffer: the submission that aborts
    /// succeeds, and the call after it finds the device lost.
    pub fn lost_known(&self) -> bool {
        self.adapter.device_lost().is_some() || self.abort_gpu.lost.load(Ordering::Acquire)
    }

    /// The frames of the messages of the aborts that lost the device.
    pub fn abort_messages(&self) -> Option<Vec<u8>> {
        self.poll_abort();
        lock(&self.abort_gpu.messages).clone()
    }

    /// Looks at the fault buffer if a submission ran shaders that can abort since the last look.
    fn poll_abort(&self) {
        // (Not taken before the look: a caller that finds the look done by another would see the device not yet lost.)
        let _looking = lock(&self.abort_gpu.poll);
        if !self.abort_gpu.pending.swap(false, Ordering::AcqRel) || self.abort_gpu.lost.load(Ordering::Acquire) {
            return;
        }
        // (Deferred waits, `gpu::defer`: a read that has to wait restarts the call, which is to look again.)
        if gpu::defer_active() {
            let before = gpu::defer_restarts();
            self.poll_abort_buffer();
            if gpu::defer_restarts() != before {
                self.abort_gpu.pending.store(true, Ordering::Release);
            }
            return;
        }
        self.poll_abort_buffer();
    }

    /// [`Device::poll_abort`] once it is to look.
    fn poll_abort_buffer(&self) {
        let Some(buffer) = *lock(&self.abort_gpu.buffer) else { return };
        let a = &self.adapter;
        let read = |offset: u64, size: u64| {
            let rb = a.readback(&ReadSource::Buffer { buffer, offset, size });
            a.wait(rb.future, u64::MAX);
            a.take_readback(rb.id)
        };
        let Some(head) = read(0, 4) else { return };
        let taken = u64::from(u32::from_le_bytes([head[0], head[1], head[2], head[3]]));
        if taken == 0 {
            return;
        }
        let room = FAULT_WORDS - 2;
        let Some(mut frames) = read(8, taken.min(room) * 4) else { return };
        if taken > room {
            // (The frames that did not fit were not stored: the last ones in the buffer may be cut.)
            let mut at = 0;
            while at + 8 <= frames.len() {
                let len = u64::from_le_bytes(frames[at..at + 8].try_into().unwrap());
                let end = at as u64 + 8 + len.div_ceil(8) * 8;
                if end > frames.len() as u64 {
                    break;
                }
                at = end as usize;
            }
            frames.truncate(at);
        }
        *lock(&self.abort_gpu.messages) = Some(frames);
        self.abort_gpu.lost.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_device_that_ran_no_aborting_shader_is_not_lost() {
        let (dev, _null) = crate::testutil::test_device_null();
        assert!(!dev.abort_lost());
        dev.note_abort_possible();
        // (No fault buffer was made: nothing to read.)
        assert!(!dev.abort_lost());
        assert!(dev.abort_messages().is_none());
    }

    #[test]
    fn waiting_for_the_device_after_an_abort_finds_it_lost() {
        let (dev, _null) = crate::testutil::test_device_null();
        assert_eq!(dev.wait_idle(), vk_types::VK_SUCCESS);
        dev.abort_gpu.lost.store(true, std::sync::atomic::Ordering::Release);
        assert_eq!(dev.wait_idle(), vk_types::VK_ERROR_DEVICE_LOST);
    }

    #[test]
    fn a_call_that_comes_during_a_look_at_the_fault_buffer_waits_for_what_it_finds() {
        let (dev, _null) = crate::testutil::test_device_null();
        let looking = crate::util::lock(&dev.abort_gpu.poll);
        let (started, hear) = std::sync::mpsc::channel();
        let at = crate::util::SendPtr(std::sync::Arc::as_ptr(&dev) as *mut crate::device::Device);
        let asker = std::thread::spawn(move || {
            let at = at;
            started.send(()).unwrap();
            // SAFETY: the device outlives the thread (it is joined below); the engine's devices are shared between threads.
            unsafe { (*at.0).abort_lost() }
        });
        hear.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));
        dev.abort_gpu.lost.store(true, std::sync::atomic::Ordering::Release);
        drop(looking);
        assert!(asker.join().unwrap());
    }

    #[test]
    fn the_fault_buffer_is_made_once() {
        let (dev, _null) = crate::testutil::test_device_null();
        assert_eq!(dev.abort_buffer(), dev.abort_buffer());
    }
}
