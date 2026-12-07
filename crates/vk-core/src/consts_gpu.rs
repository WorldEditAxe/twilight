//! The constant pools of the shaders.
//!
//! A stage with constant arrays too long for a WGSL value (`vk_shader::ShaderInfo::const_pool`) reads their items from a read-only
//! storage buffer (`vk_kc`; the binding is `vk_shader::consts_binding` of the stage, in the group of the state buffer) instead of
//! constants in the shader: the compiler of NVIDIA keeps constant arrays that are indexed at run time in memory of every thread, and
//! a shader with 256 KiB of them left the device lost by a later submission. A buffer is made once for a set of words and kept.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use gpu::{buffer_usage, BufferDesc, BufferId};

use crate::device::Device;
use crate::util::lock;

#[derive(Default)]
pub struct ConstsGpu {
    /// The buffers, by the number of the words and a hash of them.
    buffers: Mutex<HashMap<(usize, u64), BufferId>>,
}

impl Device {
    /// The buffer that holds `words` (made when they are first asked for).
    pub fn const_buffer(&self, words: &[u32]) -> BufferId {
        let mut hasher = DefaultHasher::new();
        words.hash(&mut hasher);
        let key = (words.len(), hasher.finish());
        *lock(&self.consts_gpu.buffers).entry(key).or_insert_with(|| {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let buffer = self.adapter.create_buffer(&BufferDesc { label: "vk constants", size: bytes.len().max(4) as u64, usage: buffer_usage::STORAGE | buffer_usage::COPY_DST });
            self.adapter.write_buffer(buffer, 0, &bytes);
            buffer
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_buffer_is_made_once_for_the_same_words() {
        let (dev, _null) = crate::testutil::test_device_null();
        let a = dev.const_buffer(&[1, 2, 3]);
        assert_eq!(a, dev.const_buffer(&[1, 2, 3]));
        assert_ne!(a, dev.const_buffer(&[1, 2, 4]));
        assert_ne!(a, dev.const_buffer(&[1, 2, 3, 0]));
    }
}
