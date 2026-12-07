//! Query pools. Transform feedback stream, primitives generated and pipeline statistics queries count on the host (the
//! engine knows the vertices, primitives and invocations of every draw and dispatch); the fragment shader invocations of
//! a statistics query are counted by the fragment modules into the device's invocation counter, and precise occlusion queries on a
//! backend whose occlusion queries are booleans by count attachments ([`crate::exact_count`]: the pool's count buffer). Occlusion queries use a WebGPU query set and are resolved into a buffer of the pool (256 bytes per
//! query, the resolve alignment) right after the render pass that ran them. Timestamps are the GPU's clock where the device has
//! WebGPU's `timestamp-query`: a timestamp query set of the pool that `vkCmdWriteTimestamp` writes between passes (see
//! `Exec::write_timestamp`) and resolves into the pool's buffer at once; the device's time domain is then that clock (see
//! [`gpu_now`]). Without the feature a timestamp is the host clock once the GPU has done the work before it (the submission
//! waits for it there): the device's time domain is the host's real-time clock.
//!
//! A WebGPU query lives in one render pass. A Vulkan query that spans several (a multiview subpass renders one pass
//! per view, and the passes of pulled draws are split by compute passes) takes a slot of the set for each pass, and
//! its result is the sum of their counts.

use std::sync::{Arc, Mutex};

use gpu::{buffer_usage, BufferDesc, BufferId, QueryKind, QuerySetDesc, QuerySetId, ReadSource, Resource};
use vk_types::*;

use crate::device::Device;
use crate::handle::np_handle;
use crate::util::lock;

/// The host's real-time clock in nanoseconds (`timestampPeriod` is 1): the device's timestamp clock without GPU timestamps.
pub fn timestamp_now() -> u64 {
    crate::clock::realtime_ns()
}

/// Whether the timestamps of `dev` are the GPU's clock (the adapter has `timestamp-query`).
pub fn gpu_timestamps(dev: &Device) -> bool {
    dev.physical.has(gpu::Feature::TimestampQuery)
}

/// The GPU's clock now, in nanoseconds (a device with [`gpu_timestamps`]): a timestamp written and read back in a submission
/// of its own, so it is taken once the work submitted before is done. `None` when the readback failed.
pub fn gpu_now(dev: &Device) -> Option<u64> {
    let a = &dev.adapter;
    let set = a.create_query_set(&QuerySetDesc { label: "vk device clock", kind: QueryKind::Timestamp, count: 1 });
    let buffer = a.create_buffer(&BufferDesc { label: "vk device clock", size: 8, usage: buffer_usage::QUERY_RESOLVE | buffer_usage::COPY_SRC });
    a.submit(gpu::CommandList {
        writes: Vec::new(),
        commands: vec![gpu::Command::WriteTimestamp { set, index: 0 }, gpu::Command::ResolveQuerySet { set, first: 0, count: 1, dst: buffer, dst_offset: 0 }],
    });
    let rb = a.readback(&ReadSource::Buffer { buffer, offset: 0, size: 8 });
    a.wait(rb.future, u64::MAX);
    let value = a.take_readback(rb.id).and_then(|d| d.get(..8).map(|b| u64::from_le_bytes(b.try_into().unwrap())));
    a.release_future(rb.future);
    a.release(Resource::QuerySet(set));
    a.release(Resource::Buffer(buffer));
    value
}

/// WebGPU allows 4096 queries per set.
pub const MAX_QUERIES: u32 = 4096;
/// The most slots of the set a Vulkan query takes.
const MAX_SLOTS_PER_QUERY: u32 = 64;
/// Bytes between the results of two queries in the resolve buffer.
pub const RESOLVE_STRIDE: u64 = 256;
/// The pipeline statistics there are (the bits of `VkQueryPipelineStatisticFlagBits` up to the mesh shader invocations).
pub const STAT_BITS: usize = 13;
/// The bit of the fragment shader invocations, the statistic that is counted on the GPU.
pub const STAT_FRAGMENT: usize = 7;

pub struct QueryPool {
    pub dev: Arc<Device>,
    pub kind: VkQueryType,
    pub count: u32,
    /// The statistics a pipeline statistics pool counts (`VkQueryPipelineStatisticFlags`).
    pub stats: u32,
    pub set: Option<QuerySetId>,
    pub resolve: Option<BufferId>,
    /// The count buffer of the queries counted exactly ([`crate::exact_count`]): [`crate::exact_count::QUERY_WORDS`] words per query
    /// (the samples the count attachments summed, the saturation flag, the invocation counter at the begin and at the end). Occlusion
    /// pools and statistics pools that count fragment shader invocations have one.
    pub exact: Option<BufferId>,
    /// Slots of the set (and of the resolve buffer) for each query.
    pub slots_per_query: u32,
    /// The counters (indices of `perf_query::COUNTERS`) a performance query pool gives for each query.
    pub counters: Vec<u32>,
    /// The results of the performance queries that ended: the bits of the counters' `VkPerformanceCounterResultKHR`.
    perf: Mutex<Vec<Vec<u64>>>,
    state: Mutex<Vec<QueryState>>,
    /// The readbacks of the GPU's timestamps (a pool with [`QueryPool::writes_gpu_timestamps`]).
    stamps: Mutex<Stamps>,
    /// The emulated timestamps (a device without `timestamp-query`) still to be taken: each query and the future of the work
    /// before it (see [`QueryPool::mark_host_pending`]).
    host_stamps: Mutex<Vec<(u32, gpu::FutureId)>>,
}

/// The GPU's timestamps on their way to the host. A submission that wrote timestamps of the pool reads the range it wrote back
/// at once, asynchronously (`schedule_readback`, after the submission: the readback runs once the GPU has done it), so that
/// `vkGetQueryPoolResults` finds the values already here, frames later as applications read their timers, instead of
/// waiting for the GPU to finish everything submitted. A query written again before its readback came back takes the next
/// one's value: each write has a generation, and a value counts for the generation it was read back for.
#[derive(Default)]
struct Stamps {
    /// Readbacks on their way, oldest first: the readback, its first query, and the generation of each query it covers.
    inflight: std::collections::VecDeque<(gpu::Readback, u32, Vec<u64>)>,
    /// The generation of each query's last write (0: never written, or reset).
    written: Vec<u64>,
    /// The value read back for each query, and the generation it is the value of.
    values: Vec<(u64, u64)>,
    /// The queries written since the last readback was scheduled (`lo..hi`).
    dirty: Option<(u32, u32)>,
    next: u64,
    /// The submission count when a call without `VK_QUERY_RESULT_WAIT_BIT` last found a timestamp not back yet.
    refused_at: Option<u64>,
}

/// Batches submitted so far (any device): see `QueryPool::gpu_timestamp_results`.
static SUBMISSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A batch was submitted.
pub fn note_submission() {
    SUBMISSIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[derive(Clone, Copy, Default)]
struct QueryState {
    available: bool,
    value: u64,
    /// The second word of a result (primitives needed, of a transform feedback stream query).
    value2: u64,
    /// The statistics the host counted, by bit.
    stats: [u64; STAT_BITS],
    /// The slots the query's passes took; none: the result is `value`.
    used: u32,
    /// The query is counted exactly: its result (with the slots' counts, if it took any) is in the count buffer.
    exact: bool,
}

np_handle!(QueryPool, VkQueryPool);

impl QueryPool {
    pub fn new(dev: &Arc<Device>, kind: VkQueryType, count: u32) -> Result<Arc<QueryPool>, VkResult> {
        Self::with_statistics(dev, kind, count, 0)
    }

    /// A pool of `count` queries; `stats` are the statistics of a pipeline statistics pool.
    pub fn with_statistics(dev: &Arc<Device>, kind: VkQueryType, count: u32, stats: u32) -> Result<Arc<QueryPool>, VkResult> {
        if count == 0 || count > MAX_QUERIES {
            return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }
        if kind == VK_QUERY_TYPE_PIPELINE_STATISTICS && stats >> STAT_BITS != 0 {
            return Err(VK_ERROR_FEATURE_NOT_PRESENT);
        }
        let stats = if kind == VK_QUERY_TYPE_PIPELINE_STATISTICS { stats } else { 0 };
        // The occlusion queries take slots of a query set (the precise ones of a boolean backend count exactly instead, as do the
        // fragment shader invocations of a statistics query: see `crate::exact_count`).
        let on_gpu = kind == VK_QUERY_TYPE_OCCLUSION;
        let exact = (kind == VK_QUERY_TYPE_OCCLUSION || stats >> STAT_FRAGMENT & 1 != 0).then(|| {
            dev.adapter.create_buffer(&BufferDesc {
                label: "vk exact query counts",
                size: count as u64 * crate::exact_count::QUERY_WORDS * 4,
                usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST,
            })
        });
        if kind == VK_QUERY_TYPE_OCCLUSION {
            // (The probe of whether occlusion queries count starts now, so that it has answered by the first query.)
            let _ = dev.exact_samples_emulated();
        }
        let slots_per_query = if on_gpu { (MAX_QUERIES / count).clamp(1, MAX_SLOTS_PER_QUERY) } else { 1 };
        let (set, resolve) = match kind {
            _ if on_gpu => {
                let set = dev.adapter.create_query_set(&QuerySetDesc { label: "vk occlusion", kind: QueryKind::Occlusion, count: count * slots_per_query });
                let resolve = dev.adapter.create_buffer(&BufferDesc {
                    label: "vk query results",
                    size: (count * slots_per_query) as u64 * RESOLVE_STRIDE,
                    usage: buffer_usage::QUERY_RESOLVE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST,
                });
                (Some(set), Some(resolve))
            }
            // (The GPU writes a timestamp into its query of the set, and resolves it into the query's place in the buffer.)
            VK_QUERY_TYPE_TIMESTAMP if gpu_timestamps(dev) => {
                let set = dev.adapter.create_query_set(&QuerySetDesc { label: "vk timestamps", kind: QueryKind::Timestamp, count });
                let resolve = dev.adapter.create_buffer(&BufferDesc {
                    label: "vk timestamp results",
                    size: count as u64 * RESOLVE_STRIDE,
                    usage: buffer_usage::QUERY_RESOLVE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST,
                });
                (Some(set), Some(resolve))
            }
            VK_QUERY_TYPE_TIMESTAMP
            | VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT
            | VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT
            | VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT
            | VK_QUERY_TYPE_PIPELINE_STATISTICS => (None, None),
            _ => return Err(VK_ERROR_FEATURE_NOT_PRESENT),
        };
        Ok(Arc::new(QueryPool {
            dev: dev.clone(),
            kind,
            count,
            stats,
            set,
            resolve,
            exact,
            slots_per_query,
            counters: Vec::new(),
            perf: Mutex::new(Vec::new()),
            state: Mutex::new(vec![QueryState::default(); count as usize]),
            stamps: Mutex::new(Stamps { written: vec![0; count as usize], values: vec![(0, 0); count as usize], ..Stamps::default() }),
            host_stamps: Mutex::new(Vec::new()),
        }))
    }

    /// A pool of `count` performance queries (`VK_KHR_performance_query`), each giving the counters `counters`.
    pub fn performance(dev: &Arc<Device>, count: u32, counters: &[u32]) -> Result<Arc<QueryPool>, VkResult> {
        if count == 0 || count > MAX_QUERIES || counters.is_empty() || counters.iter().any(|&c| c as usize >= crate::perf_query::COUNTERS.len()) {
            return Err(VK_ERROR_FEATURE_NOT_PRESENT);
        }
        Ok(Arc::new(QueryPool {
            dev: dev.clone(),
            kind: VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR,
            count,
            stats: 0,
            set: None,
            resolve: None,
            exact: None,
            slots_per_query: 1,
            counters: counters.to_vec(),
            perf: Mutex::new(vec![Vec::new(); count as usize]),
            state: Mutex::new(vec![QueryState::default(); count as usize]),
            stamps: Mutex::new(Stamps::default()),
            host_stamps: Mutex::new(Vec::new()),
        }))
    }

    pub fn is_performance(&self) -> bool {
        self.kind == VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR
    }

    /// A performance query ended: its counters' results (the bits of each one's union).
    pub fn finish_performance(&self, query: u32, results: Vec<u64>) {
        if let Some(slot) = lock(&self.perf).get_mut(query as usize) {
            *slot = results;
        }
        self.mark_available(query, 0);
    }

    /// Whether the pool counts on the host (the engine adds up the primitives of the draws between begin and end).
    pub fn is_host_counted(&self) -> bool {
        matches!(self.kind, VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT | VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT | VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT | VK_QUERY_TYPE_PIPELINE_STATISTICS)
    }

    /// Words (32 or 64 bits) of a query's result.
    pub fn words(&self) -> usize {
        match self.kind {
            VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT => 2,
            VK_QUERY_TYPE_PIPELINE_STATISTICS => self.stats.count_ones() as usize,
            VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR => self.counters.len(),
            _ => 1,
        }
    }

    /// Whether the pool counts statistic `bit`.
    pub fn counts_statistic(&self, bit: usize) -> bool {
        self.kind == VK_QUERY_TYPE_PIPELINE_STATISTICS && self.stats >> bit & 1 != 0
    }

    /// The query's host-counted result is known.
    pub fn finish_counted(&self, query: u32, first: u64, second: u64) {
        if let Some(q) = lock(&self.state).get_mut(query as usize) {
            *q = QueryState { available: true, value: first, value2: second, ..QueryState::default() };
        }
    }

    /// A statistics query ended: the host's counts are known (its fragment shader invocations, if it counts them, come
    /// from the slots of the passes it spanned).
    pub fn finish_stats(&self, query: u32, stats: [u64; STAT_BITS]) {
        if let Some(q) = lock(&self.state).get_mut(query as usize) {
            *q = QueryState { available: true, value: 0, value2: 0, stats, used: q.used, exact: q.exact };
        }
    }

    /// The words of the results of `first..first + count` and whether each is available (waits for the GPU for
    /// occlusion queries and the fragment shader invocations).
    pub fn result_words(&self, first: u32, count: u32) -> Vec<(Vec<u64>, bool)> {
        self.result_words_with(first, count, true)
    }

    /// The results of `first..first + count` as words (`wait`: as `VK_QUERY_RESULT_WAIT_BIT`, see [`QueryPool::results_with`]).
    pub fn result_words_with(&self, first: u32, count: u32, wait: bool) -> Vec<(Vec<u64>, bool)> {
        if self.is_performance() {
            let results: Vec<Vec<u64>> = lock(&self.perf).iter().skip(first as usize).take(count as usize).cloned().collect();
            return results
                .into_iter()
                .enumerate()
                .map(|(i, mut words)| {
                    let available = self.is_available(first + i as u32);
                    words.resize(self.counters.len(), 0);
                    (words, available)
                })
                .collect();
        }
        if self.kind == VK_QUERY_TYPE_PIPELINE_STATISTICS {
            let counted: Vec<[u64; STAT_BITS]> = lock(&self.state).iter().skip(first as usize).take(count as usize).map(|q| q.stats).collect();
            return self
                .results(first, count)
                .into_iter()
                .zip(counted)
                .map(|((fragments, available), counted)| {
                    let words = (0..STAT_BITS).filter(|b| self.stats >> b & 1 != 0).map(|b| if b == STAT_FRAGMENT { fragments } else { counted[b] }).collect();
                    (words, available)
                })
                .collect();
        }
        let second: Vec<u64> = lock(&self.state).iter().skip(first as usize).take(count as usize).map(|q| q.value2).collect();
        self.results_with(first, count, wait)
            .into_iter()
            .zip(second)
            .map(|((value, available), value2)| (if self.words() == 2 { vec![value, value2] } else { vec![value] }, available))
            .collect()
    }

    /// The slot of the set that counts the `k`th pass of `query`.
    pub fn slot(&self, query: u32, k: u32) -> u32 {
        query * self.slots_per_query + k
    }

    /// `query` begins: its first pass counts in its first slot.
    pub fn begin(&self, query: u32) {
        if let Some(q) = lock(&self.state).get_mut(query as usize) {
            *q = QueryState { used: 1, ..QueryState::default() };
        }
    }

    /// The next pass of `query` (an occlusion query's after the first, or a statistics query's, which begins outside the
    /// passes it spans): the slot that counts it, or `None` when the query has no slots left.
    pub fn claim_slot(&self, query: u32) -> Option<u32> {
        let mut s = lock(&self.state);
        let q = s.get_mut(query as usize)?;
        (q.used < self.slots_per_query).then(|| {
            q.used += 1;
            self.slot(query, q.used - 1)
        })
    }

    /// `query` ended without a count of its own (the later queries of a multiview subpass): its result is zero.
    pub fn mark_zero(&self, query: u32) {
        if let Some(q) = lock(&self.state).get_mut(query as usize) {
            *q = QueryState { available: true, ..QueryState::default() };
        }
    }

    /// Whether the result of `query` is the count of its first slot alone (else a value the host knows, or a sum).
    pub fn counts_on_gpu(&self, query: u32) -> bool {
        self.kind != VK_QUERY_TYPE_PIPELINE_STATISTICS && lock(&self.state).get(query as usize).is_some_and(|q| q.used == 1 && !q.exact)
    }

    /// Whether the results of `first..first + count` add up the counts of several slots, or come from the count buffer (the host adds
    /// them up once the GPU has them).
    pub fn is_summed(&self, first: u32, count: u32) -> bool {
        lock(&self.state).iter().skip(first as usize).take(count as usize).any(|q| q.used > 1 || q.exact)
    }

    /// `query` begins and is counted exactly ([`crate::exact_count`]): its result comes from its words of the count buffer (which
    /// the caller zeroes), not from slots.
    pub fn begin_exact(&self, query: u32) {
        if let Some(q) = lock(&self.state).get_mut(query as usize) {
            *q = QueryState { exact: true, ..QueryState::default() };
        }
    }

    /// Whether `query` is counted exactly.
    pub fn is_exact(&self, query: u32) -> bool {
        lock(&self.state).get(query as usize).is_some_and(|q| q.exact)
    }

    /// The byte offset of word `word` of `query` in the count buffer.
    pub fn exact_offset(query: u32, word: u64) -> u64 {
        (u64::from(query) * crate::exact_count::QUERY_WORDS + word) * 4
    }

    pub fn reset(&self, first: u32, count: u32) {
        for r in lock(&self.perf).iter_mut().skip(first as usize).take(count as usize) {
            r.clear();
        }
        let mut s = lock(&self.state);
        for q in s.iter_mut().skip(first as usize).take(count as usize) {
            *q = QueryState::default();
        }
        let mut st = lock(&self.stamps);
        for w in st.written.iter_mut().skip(first as usize).take(count as usize) {
            *w = 0;
        }
        self.drop_host_pending(|q| q >= first && q - first < count);
    }

    /// An emulated timestamp (no GPU timestamps): `query` is the time the GPU is done with the work submitted before
    /// `done` (an `on_submitted_work_done` future, which the pool now owns). Nothing waits for it: the time is taken when the
    /// future has completed (`settle_host_stamps`), from the moment the platform saw it complete (the browser notes when
    /// the promise resolved), so the GPU never waits for the host at a timestamp, and the query is unavailable until then.
    pub fn mark_host_pending(&self, query: u32, done: gpu::FutureId) {
        if query >= self.count {
            self.dev.adapter.release_future(done);
            return;
        }
        self.drop_host_pending(|q| q == query);
        if let Some(q) = lock(&self.state).get_mut(query as usize) {
            *q = QueryState { used: q.used, exact: q.exact, ..QueryState::default() };
        }
        lock(&self.host_stamps).push((query, done));
    }

    /// Forgets the emulated timestamps still to be taken of the queries `which` selects.
    fn drop_host_pending(&self, which: impl Fn(u32) -> bool) {
        let a = &self.dev.adapter;
        lock(&self.host_stamps).retain(|&(q, f)| {
            let keep = !which(q);
            if !keep {
                a.release_future(f);
            }
            keep
        });
    }

    /// Takes the emulated timestamps whose work is done (`wait`: waits for those of `first..first + count` first). A
    /// timestamp's value is when the platform saw its future complete, or now where the platform does not note it.
    fn settle_host_stamps(&self, first: u32, count: u32, wait: bool) {
        let a = &self.dev.adapter;
        let pending: Vec<(u32, gpu::FutureId)> = lock(&self.host_stamps).clone();
        if pending.is_empty() {
            return;
        }
        let mut done = Vec::new();
        for (q, f) in pending {
            let wanted = q >= first && q - first < count;
            let complete = a.poll(f) || (wait && wanted && a.wait(f, u64::MAX) == gpu::WaitResult::Completed);
            if complete {
                let value = a.completed_at_ns(f).unwrap_or_else(timestamp_now);
                self.mark_available(q, value);
                done.push(f);
            }
        }
        let mut list = lock(&self.host_stamps);
        list.retain(|&(_, f)| !done.contains(&f));
        drop(list);
        for f in done {
            a.release_future(f);
        }
    }

    /// Whether the pool's timestamps are written by the GPU (into its query set, resolved into its buffer).
    pub fn writes_gpu_timestamps(&self) -> bool {
        self.kind == VK_QUERY_TYPE_TIMESTAMP && self.set.is_some()
    }

    /// The GPU wrote timestamp `query` and resolved it into its place in the buffer, which holds the result once the submission
    /// has run (the submission then reads it back: [`QueryPool::schedule_readback`]).
    pub fn mark_gpu_written(&self, query: u32) {
        if let Some(q) = lock(&self.state).get_mut(query as usize) {
            *q = QueryState { available: true, used: 1, ..QueryState::default() };
        }
        let mut st = lock(&self.stamps);
        let st = &mut *st;
        if let Some(w) = st.written.get_mut(query as usize) {
            st.next += 1;
            *w = st.next;
            st.dirty = Some(st.dirty.map_or((query, query + 1), |(lo, hi)| (lo.min(query), hi.max(query + 1))));
        }
    }

    /// Reads back the timestamps that the submission just made wrote (called once it is submitted), asynchronously: the
    /// values come back while the application goes on.
    pub fn schedule_readback(&self) {
        let (Some(buf), true) = (self.resolve, self.writes_gpu_timestamps()) else { return };
        let mut st = lock(&self.stamps);
        let Some((lo, hi)) = st.dirty.take() else { return };
        let rb = self.dev.adapter.readback(&ReadSource::Buffer { buffer: buf, offset: lo as u64 * RESOLVE_STRIDE, size: (hi - lo) as u64 * RESOLVE_STRIDE });
        let gens = st.written[lo as usize..hi as usize].to_vec();
        st.inflight.push_back((rb, lo, gens));
    }

    /// Takes the readbacks that have come back (`wait`: waits for the oldest one first, if there is one).
    fn absorb(&self, st: &mut Stamps, wait: bool) {
        let a = &self.dev.adapter;
        let mut first = true;
        while let Some((rb, _, _)) = st.inflight.front() {
            let done = if wait && first {
                a.wait(rb.future, u64::MAX);
                true
            } else {
                a.poll(rb.future)
            };
            first = false;
            if !done {
                break;
            }
            let (rb, lo, gens) = st.inflight.pop_front().unwrap();
            if let Some(data) = a.take_readback(rb.id) {
                for (i, g) in gens.iter().enumerate() {
                    let q = lo as usize + i;
                    let o = i * RESOLVE_STRIDE as usize;
                    if let (Some(b), true) = (data.get(o..o + 8), st.written[q] == *g) {
                        st.values[q] = (u64::from_le_bytes(b.try_into().unwrap()), *g);
                    }
                }
            }
            a.release_future(rb.future);
        }
    }

    /// The GPU timestamps `first..first + count`: `(value, available)`. A timestamp is available once its readback is back;
    /// `wait` waits for the readbacks (scheduling one for writes that have none yet) until every written one is.
    ///
    /// Without `wait` a timestamp that is not back is reported not ready, once per submission: the readback completes in the
    /// page's event loop, which does not run while the program spins on the query (NVRHI's `getTimerQueryTime` polls until it is
    /// ready), so a second poll with no submission in between waits instead, as a driver whose GPU runs on its own would have
    /// let that loop end.
    fn gpu_timestamp_results(&self, first: u32, count: u32, wait: bool) -> Vec<(u64, bool)> {
        let range = first.min(self.count) as usize..(first + count).min(self.count) as usize;
        let mut st = lock(&self.stamps);
        let submissions = SUBMISSIONS.load(std::sync::atomic::Ordering::Relaxed);
        let mut wait = wait;
        loop {
            self.absorb(&mut st, false);
            let pending = range.clone().any(|q| st.written[q] != 0 && st.values[q].1 != st.written[q]);
            if !wait && pending {
                if st.refused_at == Some(submissions) {
                    wait = true;
                } else {
                    st.refused_at = Some(submissions);
                }
            }
            if !wait || !pending {
                break;
            }
            if st.inflight.is_empty() {
                drop(st);
                self.schedule_readback();
                st = lock(&self.stamps);
                if st.inflight.is_empty() {
                    break;
                }
            }
            self.absorb(&mut st, true);
        }
        range.map(|q| (st.values[q].0, st.written[q] != 0 && st.values[q].1 == st.written[q])).collect()
    }

    /// The query's result is on its way (occlusion) or known (timestamp, with `value`).
    pub fn mark_available(&self, query: u32, value: u64) {
        if let Some(q) = lock(&self.state).get_mut(query as usize) {
            *q = QueryState { available: true, value, used: q.used, exact: q.exact, ..QueryState::default() };
        }
    }

    pub fn is_available(&self, query: u32) -> bool {
        lock(&self.state).get(query as usize).is_some_and(|q| q.available)
    }

    /// The results of `first..first + count`: `(value, available)`, waiting for the GPU's (see [`QueryPool::results_with`]).
    pub fn results(&self, first: u32, count: u32) -> Vec<(u64, bool)> {
        self.results_with(first, count, true)
    }

    /// The results of `first..first + count`: `(value, available)`. Occlusion results come from the resolve buffer (this waits for
    /// the GPU). GPU timestamps come from their readbacks: without `wait`, the ones not back yet are not available.
    pub fn results_with(&self, first: u32, count: u32, wait: bool) -> Vec<(u64, bool)> {
        if self.writes_gpu_timestamps() {
            return self.gpu_timestamp_results(first, count, wait);
        }
        if self.kind == VK_QUERY_TYPE_TIMESTAMP {
            self.settle_host_stamps(first, count, wait);
        }
        let states: Vec<QueryState> = lock(&self.state).iter().skip(first as usize).take(count as usize).copied().collect();
        let mut gpu_values: Vec<u64> = vec![0; states.len()];
        if let (Some(buf), true) = (self.resolve, states.iter().any(|s| s.available)) {
            let a = &self.dev.adapter;
            let spq = self.slots_per_query as u64;
            let size = states.len() as u64 * spq * RESOLVE_STRIDE;
            let rb = a.readback(&ReadSource::Buffer { buffer: buf, offset: first as u64 * spq * RESOLVE_STRIDE, size });
            a.wait(rb.future, u64::MAX);
            if let Some(data) = a.take_readback(rb.id) {
                for (i, v) in gpu_values.iter_mut().enumerate() {
                    for k in 0..states[i].used as u64 {
                        let o = ((i as u64 * spq + k) * RESOLVE_STRIDE) as usize;
                        if let Some(b) = data.get(o..o + 8) {
                            *v = v.wrapping_add(u64::from_le_bytes(b.try_into().unwrap()));
                        }
                    }
                }
            }
            a.release_future(rb.future);
        }
        let exact_values = self.exact_values(first, &states);
        states
            .iter()
            .zip(gpu_values)
            .zip(exact_values)
            .map(|((s, g), e)| {
                let slots = if self.resolve.is_some() && s.used > 0 { Some(g) } else { None };
                let value = match (s.exact, slots) {
                    (true, Some(g)) => g.wrapping_add(e),
                    (true, None) => e,
                    (false, Some(g)) => g,
                    (false, None) => s.value,
                };
                (value, s.available)
            })
            .collect()
    }

    /// The counts of the exact queries among `states` (of `first..`), from the count buffer (this waits for the GPU): the samples
    /// summed plus the invocations between the counter's copies. A query whose count attachment saturated is reported on stderr.
    fn exact_values(&self, first: u32, states: &[QueryState]) -> Vec<u64> {
        let mut out = vec![0u64; states.len()];
        let (Some(buf), true) = (self.exact, states.iter().any(|s| s.exact && s.available)) else { return out };
        let a = &self.dev.adapter;
        let rb = a.readback(&ReadSource::Buffer { buffer: buf, offset: Self::exact_offset(first, 0), size: states.len() as u64 * crate::exact_count::QUERY_WORDS * 4 });
        a.wait(rb.future, u64::MAX);
        if let Some(data) = a.take_readback(rb.id) {
            for (i, v) in out.iter_mut().enumerate().filter(|(i, _)| states[*i].exact) {
                let word = |k: u64| {
                    let o = ((i as u64 * crate::exact_count::QUERY_WORDS + k) * 4) as usize;
                    data.get(o..o + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
                };
                let (samples, saturated, began, ended) = (word(0), word(1), word(2), word(3));
                *v = crate::exact_count::query_value(samples, began, ended);
                if saturated != 0 {
                    crate::exact_count::loud("a sample of the count attachment of a precise occlusion query passed 2048 times between two folds: its count may be short");
                }
            }
        }
        a.release_future(rb.future);
        out
    }
}

impl Drop for QueryPool {
    fn drop(&mut self) {
        for (rb, _, _) in lock(&self.stamps).inflight.drain(..) {
            self.dev.adapter.release_readback(rb.id);
            self.dev.adapter.release_future(rb.future);
        }
        for (_, f) in lock(&self.host_stamps).drain(..) {
            self.dev.adapter.release_future(f);
        }
        if let Some(s) = self.set {
            self.dev.release_dropped(Resource::QuerySet(s));
        }
        if let Some(b) = self.resolve {
            self.dev.release_dropped(Resource::Buffer(b));
        }
        if let Some(b) = self.exact {
            self.dev.release_dropped(Resource::Buffer(b));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::test_device;

    #[test]
    fn occlusion_pool_has_a_set_and_a_resolve_buffer() {
        let dev = test_device();
        let p = QueryPool::new(&dev, VK_QUERY_TYPE_OCCLUSION, 4).unwrap();
        assert!(p.set.is_some() && p.resolve.is_some());
        assert!(!p.is_available(0));
        p.mark_available(2, 0);
        assert!(p.is_available(2));
        let r = p.results(0, 4);
        assert_eq!(r.iter().map(|x| x.1).collect::<Vec<_>>(), vec![false, false, true, false]);
        p.reset(0, 4);
        assert!(!p.is_available(2));
    }

    #[test]
    fn timestamps_keep_the_host_value() {
        let dev = test_device();
        let p = QueryPool::new(&dev, VK_QUERY_TYPE_TIMESTAMP, 2).unwrap();
        p.mark_available(1, 1234);
        assert_eq!(p.results(0, 2), vec![(0, false), (1234, true)]);
    }

    #[test]
    fn emulated_timestamps_are_taken_when_their_work_is_done_and_reset_forgets_them() {
        let dev = test_device();
        let p = QueryPool::new(&dev, VK_QUERY_TYPE_TIMESTAMP, 3).unwrap();
        if p.writes_gpu_timestamps() {
            return; // (a test adapter with timestamp-query)
        }
        let before = timestamp_now();
        p.mark_host_pending(0, dev.adapter.on_submitted_work_done());
        p.mark_host_pending(2, dev.adapter.on_submitted_work_done());
        // (The test adapter's futures are complete at once; it does not note when: the time is the host's when seen.)
        let r = p.results_with(0, 3, false);
        assert!(r[0].1 && r[0].0 >= before && !r[1].1 && r[2].1, "{r:?}");
        assert!(lock(&p.host_stamps).is_empty());
        p.mark_host_pending(1, dev.adapter.on_submitted_work_done());
        p.reset(0, 3);
        assert!(lock(&p.host_stamps).is_empty());
        assert_eq!(p.results_with(0, 3, false), vec![(0, false); 3]);
    }

    #[test]
    fn transform_feedback_queries_have_two_words_and_count_on_the_host() {
        let dev = test_device();
        let p = QueryPool::new(&dev, VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT, 3).unwrap();
        assert!(p.is_host_counted() && p.set.is_none() && p.resolve.is_none());
        assert_eq!(p.words(), 2);
        assert_eq!(p.result_words(0, 3), vec![(vec![0, 0], false); 3]);
        p.finish_counted(1, 5, 9);
        assert_eq!(p.result_words(0, 3), vec![(vec![0, 0], false), (vec![5, 9], true), (vec![0, 0], false)]);
        p.reset(1, 1);
        assert!(!p.is_available(1));
        // Primitives generated: a single word.
        let g = QueryPool::new(&dev, VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT, 1).unwrap();
        g.finish_counted(0, 7, 0);
        assert_eq!(g.result_words(0, 1), vec![(vec![7], true)]);
        // The primitives of mesh shaders too.
        let m = QueryPool::new(&dev, VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT, 1).unwrap();
        assert!(m.is_host_counted() && m.words() == 1);
        m.finish_counted(0, 9, 0);
        assert_eq!(m.result_words(0, 1), vec![(vec![9], true)]);
    }

    #[test]
    fn statistics_queries_count_on_the_host_and_the_fragment_invocations_on_the_gpu() {
        let dev = test_device();
        // Vertices, primitives and compute invocations: host words in the order of the bits.
        let p = QueryPool::with_statistics(&dev, VK_QUERY_TYPE_PIPELINE_STATISTICS, 2, 0b100_0000_0011).unwrap();
        assert!(p.is_host_counted() && p.set.is_none() && p.resolve.is_none() && !p.is_summed(0, 2));
        assert_eq!(p.words(), 3);
        assert!(p.counts_statistic(10) && !p.counts_statistic(2));
        let mut counted = [0u64; STAT_BITS];
        counted[0] = 16;
        counted[1] = 8;
        counted[10] = 64;
        p.finish_stats(1, counted);
        assert_eq!(p.result_words(0, 2), vec![(vec![0, 0, 0], false), (vec![16, 8, 64], true)]);
        // The fragment shader invocations are counted exactly (a count buffer, no query set): the result mixes the host's counts and
        // the count buffer's.
        let f = QueryPool::with_statistics(&dev, VK_QUERY_TYPE_PIPELINE_STATISTICS, 4, 0b1000_0011).unwrap();
        assert!(f.set.is_none() && f.resolve.is_none() && f.exact.is_some());
        assert!(!f.is_summed(0, 1), "not begun: nothing to add up");
        f.begin_exact(2);
        assert!(f.is_exact(2) && f.is_summed(2, 1) && !f.counts_on_gpu(2));
        let mut counted = [0u64; STAT_BITS];
        counted[0] = 3;
        counted[7] = 99;
        f.finish_stats(2, counted);
        assert!(f.is_exact(2), "the end keeps the query exact");
        let (words, available) = f.result_words(2, 1).remove(0);
        // (The null adapter's readback is zeros: no invocations. The vertex count is the host's, the host's fragment count is unused.)
        assert!(available);
        assert_eq!(words, vec![3, 0, 0]);
        // The words of a query in the count buffer.
        assert_eq!(QueryPool::exact_offset(2, 3), (2 * crate::exact_count::QUERY_WORDS + 3) * 4);
    }

    #[test]
    fn exact_occlusion_queries_take_their_result_from_the_count_buffer() {
        let dev = test_device();
        let p = QueryPool::new(&dev, VK_QUERY_TYPE_OCCLUSION, 4).unwrap();
        assert!(p.set.is_some() && p.exact.is_some());
        p.begin_exact(1);
        assert!(p.is_summed(1, 1) && !p.counts_on_gpu(1) && !p.is_summed(0, 1));
        p.mark_available(1, 0);
        assert!(p.is_exact(1) && p.is_available(1));
        // (Zeros from the null adapter: the count buffer's words, not the host value.)
        assert_eq!(p.results(1, 1), vec![(0, true)]);
        // A reset query is no longer exact; a native one stays on its slot.
        p.reset(1, 1);
        assert!(!p.is_exact(1));
        p.begin(0);
        assert!(p.counts_on_gpu(0) && !p.is_exact(0));
    }

    #[test]
    fn a_query_that_spans_passes_takes_a_slot_for_each_and_sums_them() {
        let dev = test_device();
        // 4096 / 64 queries: every query has the most slots it can have.
        let p = QueryPool::new(&dev, VK_QUERY_TYPE_OCCLUSION, 64).unwrap();
        assert_eq!(p.slots_per_query, MAX_SLOTS_PER_QUERY);
        assert_eq!(p.slot(0, 0), 0);
        assert_eq!(p.slot(3, 2), 3 * MAX_SLOTS_PER_QUERY + 2);
        // A query that began outside the pass claims its first slot when a pass begins.
        assert_eq!(p.claim_slot(5), Some(5 * MAX_SLOTS_PER_QUERY));
        p.begin(0);
        assert!(p.counts_on_gpu(0) && !p.is_summed(0, 1));
        assert_eq!(p.claim_slot(0), Some(1));
        assert_eq!(p.claim_slot(0), Some(2));
        assert!(!p.counts_on_gpu(0) && p.is_summed(0, 2));
        // The slots run out at the pool's share.
        for k in 3..MAX_SLOTS_PER_QUERY {
            assert_eq!(p.claim_slot(0), Some(k));
        }
        assert_eq!(p.claim_slot(0), None);
        // A query that ended without a count is available and zero; a pool of many queries has one slot each.
        p.mark_zero(1);
        assert!(p.is_available(1) && !p.counts_on_gpu(1));
        let many = QueryPool::new(&dev, VK_QUERY_TYPE_OCCLUSION, MAX_QUERIES).unwrap();
        assert_eq!(many.slots_per_query, 1);
    }

    #[test]
    fn unsupported_kinds_and_sizes() {
        let dev = test_device();
        // (No statistic past the mesh shader invocations.)
        assert_eq!(QueryPool::with_statistics(&dev, VK_QUERY_TYPE_PIPELINE_STATISTICS, 1, 1 << 13).err(), Some(VK_ERROR_FEATURE_NOT_PRESENT));
        assert_eq!(QueryPool::new(&dev, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, 1).err(), Some(VK_ERROR_FEATURE_NOT_PRESENT));
        assert!(QueryPool::new(&dev, VK_QUERY_TYPE_OCCLUSION, MAX_QUERIES + 1).is_err());
        assert!(QueryPool::new(&dev, VK_QUERY_TYPE_OCCLUSION, 0).is_err());
    }
}
