//! The records of the fragments a multisampled draw shades (`vk_shader::VK_MS_BINDING`).
//!
//! A multisampled image is drawn one sample at a time, so a fragment shader runs once for each covered sample of a fragment. Its
//! effects on memory must happen once: the invocation that shades a fragment first makes them and leaves the results of its
//! atomic operations in the records of the fragment's pixel, which the invocations of the other samples take instead (see
//! `vk_shader`'s `ms_module`). The records are one storage buffer of the device, in the group of the state buffer; each draw
//! (for each layer and viewport of it) has an epoch of its own, which tells its records from the ones an earlier draw
//! left, so the buffer is never cleared.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

use gpu::{buffer_usage, BufferDesc, BufferId, CommandStream, Resource};

use crate::device::Device;
use crate::util::lock;

/// The most bytes of records the device keeps for a draw.
const LIMIT: u64 = 256 << 20;

#[derive(Default)]
pub struct MsGpu {
    current: Mutex<Option<(BufferId, u64)>>,
    epoch: AtomicU32,
}

impl Device {
    /// The slots for the primitives of a pixel (a power of two) and the bytes of the records of a draw of `pixels` pixels; `None`
    /// when even one slot for each pixel is more than the device keeps.
    pub fn ms_plan(&self, pixels: u64) -> Option<(u32, u64)> {
        let limits = self.adapter.limits();
        let limit = LIMIT.min(u64::from(limits.max_storage_buffer_binding_size)).min(u64::from(limits.max_buffer_size)) & !255;
        let record = 4 * u64::from(vk_shader::MS_RECORD_WORDS);
        [8u32, 4, 2, 1].into_iter().find_map(|slots| {
            let bytes = pixels * u64::from(slots) * record;
            (bytes <= limit).then_some((slots, bytes))
        })
    }

    /// An epoch no draw had before (never 0, which the records start as).
    pub fn ms_epoch(&self) -> u32 {
        loop {
            let e = self.ms_gpu.epoch.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
            if e != 0 {
                return e;
            }
        }
    }

    /// The records' buffer, made (or replaced by a bigger one: the records of the draws before are no use to the next) to hold
    /// `bytes`.
    pub fn prepare_ms_cache(&self, stream: &mut CommandStream, bytes: u64) -> BufferId {
        let want = bytes.next_multiple_of(256).max(256);
        let mut cur = lock(&self.ms_gpu.current);
        if let Some((id, size)) = *cur {
            if size >= want {
                return id;
            }
            stream.release_after_submit(Resource::Buffer(id));
        }
        let id = self.adapter.create_buffer(&BufferDesc { label: "vk multisample fragment records", size: want, usage: buffer_usage::STORAGE });
        *cur = Some((id, want));
        id
    }
}
