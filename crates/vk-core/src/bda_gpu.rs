//! The GPU side of the device addresses ([`crate::bda`] has the bookkeeping).
//!
//! A shader dereferences an address with the low word of it as a byte offset into one storage buffer, the arena. The
//! memory of the buffers with an address does not live there: each `VkBuffer` has a WebGPU buffer of its own. A draw or
//! dispatch that uses addresses copies those buffers into the arena first (at the offsets their addresses say) and
//! copies them back after it, so both ways to reach the bytes (a descriptor, an address) see the same data between two
//! draws.

use std::sync::{Arc, Mutex};

use gpu::{buffer_usage, BufferDesc, BufferId, CommandStream, Resource};
use vk_types::*;

use crate::bda::BDA_BASE;
use crate::device::Device;
use crate::resource::Buffer;
use crate::util::{align_up, lock};

/// The arena's WebGPU buffers (its windows, each as many bytes as one storage binding holds but the last) and their sizes in bytes.
#[derive(Default)]
pub struct ArenaGpu {
    current: Mutex<Vec<(BufferId, u64)>>,
}

/// One buffer's place in the arena.
pub struct ArenaSlot {
    pub buffer: Arc<Buffer>,
    pub gpu: BufferId,
    /// The byte offset of the buffer's first byte in the arena.
    pub offset: u64,
    /// The bytes copied: the buffer's WebGPU size.
    pub size: u64,
}

impl Device {
    /// The first window of the arena as it is now (None until a draw or dispatch that uses addresses made it).
    pub fn bda_arena(&self) -> Option<(BufferId, u64)> {
        lock(&self.arena_gpu.current).first().copied()
    }

    /// The windows of the arena as they are now.
    pub fn bda_arena_windows(&self) -> Vec<BufferId> {
        lock(&self.arena_gpu.current).iter().map(|w| w.0).collect()
    }

    /// The most bytes of the arena one binding reaches.
    pub(crate) fn bda_arena_limit(&self) -> u64 {
        let limits = self.adapter.limits();
        // (`VK_TWILIGHT_ARENA_BYTES`: a test knob, for windows on any adapter.)
        let knob = std::env::var("VK_TWILIGHT_ARENA_BYTES").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&v| v >= 256);
        knob.unwrap_or(u64::MAX).min(u64::from(limits.max_storage_buffer_binding_size)).min(u64::from(limits.max_buffer_size)) & !255
    }

    /// How many windows the pipelines of a large arena bind: as many as the 32-bit offsets of the addresses reach and the bindings of a stage leave.
    pub(crate) fn bda_arena_windows_most(&self) -> u32 {
        let reach = (1u64 << 32).div_ceil(self.bda_arena_limit()) as u32;
        // (`VK_TWILIGHT_ARENA_WINDOWS`: a test knob, past 4 to look at what more windows cost.)
        let most = std::env::var("VK_TWILIGHT_ARENA_WINDOWS").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(4);
        reach.min((self.adapter.limits().max_storage_buffers_per_shader_stage as u32).saturating_sub(4)).clamp(1, most.max(1))
    }

    /// The most bytes of the arena shaders can reach.
    pub(crate) fn bda_arena_reach(&self) -> u64 {
        self.bda_arena_limit() * u64::from(self.bda_arena_windows_most())
    }

    /// Makes the arena big enough for every range handed out so far, and for `staged` bytes (the end of the copies of the buffers without an address,
    /// an arena offset) if that is more, with `windows` windows at least (a bigger one replaces one: the contents are copied in before each use).
    /// The bytes it has.
    pub fn prepare_bda_arena(&self, stream: &mut CommandStream, staged: u64, windows: u32) -> u64 {
        let limit = self.bda_arena_limit();
        let want = align_up(self.addresses.high_water().max(staged), 256).min(self.bda_arena_reach()).max(256);
        let count = want.div_ceil(limit).max(u64::from(windows)) as usize;
        let mut cur = lock(&self.arena_gpu.current);
        for k in 0..count {
            let size = want.saturating_sub(k as u64 * limit).min(limit).max(256);
            if cur.get(k).is_some_and(|w| w.1 >= size) {
                continue;
            }
            let id = self.adapter.create_buffer(&BufferDesc {
                label: "vk device address arena",
                size,
                usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST,
            });
            match cur.get_mut(k) {
                Some(w) => {
                    stream.release_after_submit(Resource::Buffer(w.0));
                    *w = (id, size);
                }
                None => cur.push((id, size)),
            }
        }
        cur.iter().map(|w| w.1).sum()
    }

    /// The windows that hold bytes `[at, at + n)` of the arena: the WebGPU buffer, the offset in it, and how many bytes, in order.
    pub fn arena_pieces(&self, at: u64, n: u64) -> Vec<(BufferId, u64, u64)> {
        let limit = self.bda_arena_limit();
        let cur = lock(&self.arena_gpu.current);
        let mut out = Vec::with_capacity(1);
        let (mut from, end) = (at, at + n);
        while from < end {
            let k = from / limit;
            let m = ((k + 1) * limit).min(end) - from;
            let Some(w) = cur.get(k as usize) else { break };
            out.push((w.0, from - k * limit, m));
            from += m;
        }
        out
    }

    /// The buffers with a device address that lie inside the first `arena_size` bytes of the arena.
    pub fn bda_slots(&self, arena_size: u64) -> Vec<ArenaSlot> {
        let mut slots = Vec::new();
        for region in self.addresses.regions() {
            let Some(memory) = region.memory.upgrade() else { continue };
            for buffer in memory.buffers() {
                if buffer.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT == 0 {
                    continue;
                }
                let Some(address) = buffer.device_address() else { continue };
                let offset = address - BDA_BASE;
                let size = buffer.gpu_size();
                if offset + size > arena_size {
                    continue;
                }
                // (Asked last: a sparse buffer has its WebGPU buffer made by it, see `Buffer::gpu`.)
                let Some(gpu) = buffer.gpu() else { continue };
                slots.push(ArenaSlot { buffer, gpu, offset, size });
            }
        }
        slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arena_is_not_made_until_it_is_asked_for() {
        let arena = ArenaGpu::default();
        assert!(lock(&arena.current).is_empty());
    }
}
