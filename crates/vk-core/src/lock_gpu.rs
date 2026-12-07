//! The lock of the 64-bit atomic operations of the shaders.
//!
//! WebGPU has no atomics on 64-bit values: a shader does them on the two words of the value, while it holds a lock (see
//! `emit_atomic64` of the SPIR-V front end). A lock is a word of a storage buffer of the device (`vk_shader::VK_LOCKS_BINDING`, in the
//! group of the state buffer, `vk_shader::VK_LOCK_SLOTS` words: an operation takes the one its location's address hashes to); it is
//! zero while it is free, which is how WebGPU makes the buffer, and every critical section gives it back.

use std::sync::Mutex;

use gpu::{buffer_usage, BufferDesc, BufferId};

use crate::device::Device;
use crate::util::lock;

#[derive(Default)]
pub struct LockGpu {
    buffer: Mutex<Option<BufferId>>,
    workgroups: Mutex<Option<BufferId>>,
}

impl Device {
    /// The buffer of the locks, made when a pipeline that does 64-bit atomic operations first needs it.
    /// The buffer that holds the workgroup memory of compute shaders with more of it than the adapter gives a workgroup.
    pub fn workgroup_buffer(&self) -> BufferId {
        *lock(&self.lock_gpu.workgroups).get_or_insert_with(|| {
            self.adapter.create_buffer(&BufferDesc { label: "vk workgroup memory", size: self.workgroup_buffer_bytes(), usage: buffer_usage::STORAGE | buffer_usage::COPY_DST })
        })
    }

    pub fn workgroup_buffer_bytes(&self) -> u64 {
        (64u64 << 20).min(self.adapter.limits().max_storage_buffer_binding_size as u64)
    }

    pub fn lock_buffer(&self) -> BufferId {
        *lock(&self.lock_gpu.buffer).get_or_insert_with(|| self.adapter.create_buffer(&BufferDesc { label: "vk atomic lock", size: 4 * vk_shader::VK_LOCK_SLOTS as u64, usage: buffer_usage::STORAGE }))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_lock_buffer_is_made_once() {
        let (dev, _null) = crate::testutil::test_device_null();
        assert_eq!(dev.lock_buffer(), dev.lock_buffer());
    }
}
