//! `VK_KHR_performance_query`. A WebGPU device has no hardware counters, so the counters are the driver's own: what it ran
//! between the begin and the end of a query (draws, dispatches, transfers, barriers) and the time that took on the host. They are
//! all counted in one pass of the work (`PASSES`), by the commands the submission runs in order, and every counter is of the scope
//! of a command buffer.

use std::sync::Arc;

use vk_types::*;

use crate::command::Cmd;
use crate::query::{timestamp_now, QueryPool};
use crate::util::fixed_cstr;

/// The passes of the work all the counters need.
pub const PASSES: u32 = 1;

/// The commands run so far, by kind.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Counts {
    pub draws: u64,
    pub dispatches: u64,
    pub transfers: u64,
    pub barriers: u64,
}

impl Counts {
    /// Counts the command `cmd` stands for.
    pub fn note(&mut self, cmd: &Cmd) {
        match cmd {
            Cmd::Draw { .. }
            | Cmd::DrawIndexed { .. }
            | Cmd::DrawIndirect { .. }
            | Cmd::DrawIndexedIndirect { .. }
            | Cmd::DrawIndirectCount { .. }
            | Cmd::DrawMeshTasks { .. }
            | Cmd::DrawMeshTasksIndirect { .. }
            | Cmd::DrawMeshTasksIndirectCount { .. }
            | Cmd::DrawByteCount { .. } => self.draws += 1,
            Cmd::Dispatch { .. } | Cmd::DispatchIndirect { .. } => self.dispatches += 1,
            Cmd::CopyBuffer { .. }
            | Cmd::CopyTensor { .. }
            | Cmd::CopyMemoryIndirect { .. }
            | Cmd::CopyMemoryToImageIndirect { .. }
            | Cmd::DecompressMemory { .. }
            | Cmd::DecompressMemoryIndirect { .. }
            | Cmd::CopyImage { .. }
            | Cmd::CopyBufferToImage { .. }
            | Cmd::CopyImageToBuffer { .. }
            | Cmd::BlitImage { .. }
            | Cmd::ResolveImage { .. }
            | Cmd::ClearColorImage { .. }
            | Cmd::ClearDepthStencilImage { .. }
            | Cmd::ClearAttachments { .. }
            | Cmd::FillBuffer { .. }
            | Cmd::UpdateBuffer { .. }
            | Cmd::CopyQueryPoolResults { .. } => self.transfers += 1,
            Cmd::Barrier => self.barriers += 1,
            _ => {}
        }
    }

    /// What was counted after `start`.
    pub fn since(&self, start: &Counts) -> Counts {
        Counts {
            draws: self.draws - start.draws,
            dispatches: self.dispatches - start.dispatches,
            transfers: self.transfers - start.transfers,
            barriers: self.barriers - start.barriers,
        }
    }

    pub fn total(&self) -> u64 {
        self.draws + self.dispatches + self.transfers + self.barriers
    }
}

/// A performance query that has begun: where the counts were, and when.
pub struct Running {
    pool: Arc<QueryPool>,
    query: u32,
    start: Counts,
    began: u64,
}

impl Running {
    pub fn begin(pool: &Arc<QueryPool>, query: u32, now: &Counts) -> Running {
        pool.reset(query, 1);
        Running { pool: pool.clone(), query, start: *now, began: timestamp_now() }
    }

    pub fn is(&self, pool: &Arc<QueryPool>, query: u32) -> bool {
        Arc::ptr_eq(&self.pool, pool) && self.query == query
    }

    /// The query ends: its pool gets the counters it was made for.
    pub fn end(self, now: &Counts) {
        let delta = now.since(&self.start);
        let nanos = timestamp_now().saturating_sub(self.began).max(1);
        self.pool.finish_performance(self.query, self.pool.counters.iter().map(|&c| result(c, &delta, nanos)).collect());
    }
}

/// A counter the device offers.
pub struct Counter {
    pub name: &'static str,
    pub category: &'static str,
    pub description: &'static str,
    pub unit: VkPerformanceCounterUnitKHR,
    pub storage: VkPerformanceCounterStorageKHR,
    pub flags: VkPerformanceCounterDescriptionFlagsKHR,
}

/// The counters, in the order of their indices. The storage types are all six there are.
pub const COUNTERS: [Counter; 7] = [
    Counter {
        name: "Draw commands",
        category: "Commands",
        description: "The draw commands (direct, indirect, counted and byte count ones) the driver ran during the query",
        unit: VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR,
        storage: VK_PERFORMANCE_COUNTER_STORAGE_UINT32_KHR,
        flags: 0,
    },
    Counter {
        name: "Dispatch commands",
        category: "Commands",
        description: "The compute dispatches (direct and indirect) the driver ran during the query",
        unit: VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR,
        storage: VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR,
        flags: 0,
    },
    Counter {
        name: "Transfer commands",
        category: "Commands",
        description: "The copies, blits, resolves, clears, fills and updates the driver ran during the query",
        unit: VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR,
        storage: VK_PERFORMANCE_COUNTER_STORAGE_INT64_KHR,
        flags: 0,
    },
    Counter {
        name: "Barriers",
        category: "Synchronization",
        description: "The pipeline barriers and event waits the driver ran during the query",
        unit: VK_PERFORMANCE_COUNTER_UNIT_GENERIC_KHR,
        storage: VK_PERFORMANCE_COUNTER_STORAGE_INT32_KHR,
        flags: 0,
    },
    Counter {
        name: "Host time",
        category: "Time",
        description: "The time the driver took on the host to run the commands of the query, encoding them for the device included",
        unit: VK_PERFORMANCE_COUNTER_UNIT_NANOSECONDS_KHR,
        storage: VK_PERFORMANCE_COUNTER_STORAGE_UINT64_KHR,
        flags: VK_PERFORMANCE_COUNTER_DESCRIPTION_PERFORMANCE_IMPACTING_BIT_KHR | VK_PERFORMANCE_COUNTER_DESCRIPTION_CONCURRENTLY_IMPACTED_BIT_KHR,
    },
    Counter {
        name: "Host time per command",
        category: "Time",
        description: "The host time divided by the commands counted (zero when none was)",
        unit: VK_PERFORMANCE_COUNTER_UNIT_NANOSECONDS_KHR,
        storage: VK_PERFORMANCE_COUNTER_STORAGE_FLOAT32_KHR,
        flags: VK_PERFORMANCE_COUNTER_DESCRIPTION_CONCURRENTLY_IMPACTED_BIT_KHR,
    },
    Counter {
        name: "Draw share",
        category: "Commands",
        description: "The part of the commands counted that were draws (zero when none was counted)",
        unit: VK_PERFORMANCE_COUNTER_UNIT_PERCENTAGE_KHR,
        storage: VK_PERFORMANCE_COUNTER_STORAGE_FLOAT64_KHR,
        flags: 0,
    },
];

/// The structure that describes counter `index` of `COUNTERS` (the `sType` and `pNext` of `out` are kept).
pub fn describe(index: usize, out: &mut VkPerformanceCounterKHR) {
    let c = &COUNTERS[index];
    out.unit = c.unit;
    // (Every counter counts over a whole command buffer: a query is begun and ended outside the render passes of the buffer.)
    out.scope = VK_PERFORMANCE_COUNTER_SCOPE_COMMAND_BUFFER_KHR;
    out.storage = c.storage;
    out.uuid = uuid(c.name);
}

/// The name, category and description of counter `index` of `COUNTERS` (the `sType` and `pNext` of `out` are kept).
pub fn describe_text(index: usize, out: &mut VkPerformanceCounterDescriptionKHR) {
    let c = &COUNTERS[index];
    out.flags = c.flags;
    out.name = fixed_cstr(c.name);
    out.category = fixed_cstr(c.category);
    out.description = fixed_cstr(c.description);
}

/// A name's 16 bytes (FNV-1a of the name, twice with the second seeded by the first).
fn uuid(name: &str) -> [u8; VK_UUID_SIZE] {
    let fnv = |seed: u64| name.bytes().fold(seed, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
    let first = fnv(0xcbf2_9ce4_8422_2325);
    let second = fnv(first);
    let mut out = [0u8; VK_UUID_SIZE];
    out[..8].copy_from_slice(&first.to_le_bytes());
    out[8..].copy_from_slice(&second.to_le_bytes());
    out
}

/// The result of counter `index` of `COUNTERS` for a query that counted `delta` in `nanos`, as the bytes of its
/// `VkPerformanceCounterResultKHR` (a member narrower than the union fills its low bytes and leaves zero above).
pub fn result(index: u32, delta: &Counts, nanos: u64) -> u64 {
    let total = delta.total();
    match index {
        0 => u64::from(delta.draws as u32),
        1 => delta.dispatches,
        2 => delta.transfers,
        3 => u64::from(delta.barriers as u32),
        4 => nanos,
        5 => u64::from(if total == 0 { 0.0f32 } else { nanos as f32 / total as f32 }.to_bits()),
        6 => (if total == 0 { 0.0f64 } else { 100.0 * delta.draws as f64 / total as f64 }).to_bits(),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_are_counted_by_kind() {
        let mut c = Counts::default();
        c.note(&Cmd::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        c.note(&Cmd::Dispatch { base: [0; 3], groups: [1; 3] });
        c.note(&Cmd::Dispatch { base: [0; 3], groups: [1; 3] });
        c.note(&Cmd::Barrier);
        c.note(&Cmd::EndConditional);
        assert_eq!(c, Counts { draws: 1, dispatches: 2, transfers: 0, barriers: 1 });
        let start = c;
        c.note(&Cmd::ClearAttachments { attachments: Vec::new(), rects: Vec::new() });
        assert_eq!(c.since(&start), Counts { draws: 0, dispatches: 0, transfers: 1, barriers: 0 });
        assert_eq!(c.total(), 5);
    }

    #[test]
    fn results_are_in_the_storage_of_their_counter() {
        let d = Counts { draws: 1, dispatches: 2, transfers: 3, barriers: 4 };
        assert_eq!(result(0, &d, 1000), 1);
        assert_eq!(result(1, &d, 1000), 2);
        assert_eq!(result(2, &d, 1000), 3);
        assert_eq!(result(3, &d, 1000), 4);
        assert_eq!(result(4, &d, 1000), 1000);
        assert_eq!(f32::from_bits(result(5, &d, 1000) as u32), 100.0);
        assert_eq!(f64::from_bits(result(6, &d, 1000)), 10.0);
        // Nothing counted: the ratios are zero, not NaN.
        assert_eq!(f32::from_bits(result(5, &Counts::default(), 7) as u32), 0.0);
        assert_eq!(f64::from_bits(result(6, &Counts::default(), 7)), 0.0);
    }

    #[test]
    fn every_storage_type_is_offered_and_the_uuids_differ() {
        let mut storages: Vec<_> = COUNTERS.iter().map(|c| c.storage).collect();
        storages.sort_unstable();
        storages.dedup();
        assert_eq!(storages.len(), 6);
        let mut ids: Vec<_> = COUNTERS.iter().map(|c| uuid(c.name)).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), COUNTERS.len());
    }
}
