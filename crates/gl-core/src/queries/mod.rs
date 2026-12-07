//! Query objects (GL 4.6 section 4.2), conditional rendering and the performance monitors.
//!
//! * `queries`: the commands (`src/gl/queries/queries.ts`).
//! * `perf_monitor`: AMD_performance_monitor and INTEL_performance_query over the context's own counters
//!   (`src/gl/queries/perf-monitor.ts`, `src/gl/perf-monitor.ts`).
//!
//! Query objects are per context (not shared). A query's result comes from CPU counters ([`Query::cpu_count`], bumped
//! by the draw path) plus GPU values that arrive through readbacks:
//!
//! * occlusion queries: the draw path (`draw/pass.rs`) records one occlusion slot per render
//!   pass segment ([`Context::occlusion_slot`]) and, at submit, resolves the slots into a buffer and starts a
//!   readback; [`Context::occlusion_waiting`] / [`Context::occlusion_register`] connect that readback to the queries
//!   (the summing and the result computation live here). A readback owns the slots it resolved ([`OccOwner`]): the
//!   readbacks are applied in submission order as soon as they are done ([`Context::drain_occlusion_reads`], which every
//!   registration and every poll of a query runs), whether or not a query still asks for the result, so none stays
//!   behind holding its staging buffer;
//! * counts only the GPU knows (indirect dispatch / draw sizes, tessellation and geometry emulation counters):
//!   [`Query::pending_counts`] and [`Query::gpu_reads`], started readbacks the query adds up when it ends;
//! * `GL_TIME_ELAPSED` / `GL_TIMESTAMP`: CPU time, taken when the work submitted so far is done (as the TS engine);
//!   `GL_TIME_ELAPSED` on an adapter with timestamp queries is measured by the GPU's clock instead (`timer`), without
//!   waiting.
//!
//! `GL_QUERY_RESULT` blocks (`Context::wait_query`, with the "wait before any state change" rule of the I/O model);
//! `GL_QUERY_RESULT_AVAILABLE` and `GL_QUERY_RESULT_NO_WAIT` poll.

pub mod statistics;
mod conditional;
mod exact_samples;
mod perf_monitor;
mod queries;
mod timer;
#[cfg(test)]
mod tests;

pub use perf_monitor::*;
pub use queries::*;

use std::collections::{BTreeMap, HashMap};

use gpu::{BufferId, FutureId, Readback, WaitResult};

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult, ObjectTable};

/// A count only the GPU knows, to add to the query result: the started readbacks `reads` (copies made when
/// they were started) and the function that turns their bytes into the count (the TS `Promise<number>`).
pub struct PendingCount {
    pub reads: Vec<Readback>,
    pub combine: Box<dyn FnOnce(&[Vec<u8>]) -> u64 + Send>,
}

/// A counter the GPU computed: a started readback of a 4-byte value, added to the result times `scale`.
#[derive(Clone, Copy, Debug)]
pub struct GpuRead {
    pub readback: Readback,
    pub scale: u32,
}

/// What a query is waiting for before its result is available.
#[derive(Default)]
pub(crate) enum Pending {
    #[default]
    None,
    /// `GL_TIME_ELAPSED`: when the work submitted at `end` is done, the result is the time since `start_ns`.
    Elapsed { future: FutureId, start_ns: u64 },
    /// `glQueryCounter`: the result is the clock when the submitted work is done.
    Timestamp { future: FutureId },
    /// `GL_TIME_ELAPSED` on the GPU's clock (`timer`): the slots `pair` of the timer query set hold the two timestamps;
    /// `read` is the readback of the submission that resolved them, once there is one.
    GpuTimer { read: Option<u32>, pair: u32 },
    /// Readbacks to add to `base` (the CPU count).
    Counts { counts: Vec<PendingCount>, reads: Vec<GpuRead>, base: u64 },
    /// The occlusion slot readback `read` (see [`OccRead`]).
    Occlusion(u32),
}

/// What [`Context::idle_time`] found.
pub(crate) enum IdleTime {
    /// The work is done; the clock then (nanoseconds since the epoch).
    Done(u64),
    /// Try-sync mode and the work is not done: the future completes when it is (the command registers a deferred
    /// completion that reads the clock then).
    Deferred(FutureId),
    /// The host cannot wait at all (no JSPI) or the device is lost: fall back to reading the clock later.
    Unavailable,
}

/// A query object.
pub struct Query {
    pub target: GLenum,
    /// Vertex stream of an indexed query (`glBeginQueryIndexed`).
    pub index: u32,
    pub active: bool,
    /// The result once available.
    pub result: u64,
    pub available: bool,
    pub(crate) pending: Pending,
    /// Occlusion slots of the open submission that no readback owns yet (see the module docs).
    pub slots: Vec<u32>,
    /// Counts the begins of the query: a readback that resolves slots of an earlier begin leaves the query alone.
    pub(crate) generation: u32,
    /// Occlusion readbacks (of this generation) that own slots of the query and are not applied yet, and the newest one.
    pub(crate) occ_inflight: u32,
    pub(crate) occ_last: u32,
    pub(crate) cpu_start_ns: u64,
    /// The pair of timestamp slots of a `GL_TIME_ELAPSED` begun on the GPU's clock (`timer`), until it ends.
    pub(crate) gpu_pair: Option<u32>,
    /// `GL_TIME_ELAPSED` begun in try-sync mode: the future whose completion sets `cpu_start_ns` (the time the earlier
    /// work was done) while `cpu_start_ns` holds the issue time.
    pub(crate) start_future: Option<FutureId>,
    /// Whether the name has been bound / used (`glIsQuery`).
    pub(crate) ever_bound: bool,
    /// The query's entry in [`QueryState::unreported`] (ended, its availability not reported yet).
    pub(crate) order: Option<(u32, u64)>,
    /// Number of samples / primitives accumulated on the CPU side (`GL_PRIMITIVES_GENERATED` etc.).
    pub cpu_count: u64,
    /// Counts that need a GPU readback (e.g. indirect dispatch sizes written by the GPU).
    pub pending_counts: Vec<PendingCount>,
    /// Counts computed on the GPU (tessellation, geometry shaders), added to the result (times `scale`).
    pub gpu_reads: Vec<GpuRead>,
    /// `GL_FRAGMENT_SHADER_INVOCATIONS`: a 4-byte counter incremented by the fragment shaders of the draws (atomic
    /// u32); read back when the query ends.
    pub stat_buffer: Option<BufferId>,
    /// An emulated exact `GL_SAMPLES_PASSED` (`exact_samples`): its count targets while it is active, and the buffer its
    /// count was summed into (read back; conditional rendering reads it on the GPU).
    pub(crate) exact: bool,
    pub(crate) count_targets: Vec<exact_samples::CountTarget>,
    pub(crate) sum_buffer: Option<BufferId>,
    /// The passes the count targets may hold since they were last folded into `sum_buffer` (see `exact_samples`).
    pub(crate) count_bound: u64,
    /// Copies of the GPU-computed words added to the result (`gpu_reads`), for conditional rendering to OR on the GPU: the
    /// buffer and the words used; `None` after an overflow of the buffer, or when there is none.
    pub(crate) cond_words: Option<(BufferId, u32)>,
    pub(crate) cond_words_lost: bool,
}

impl Query {
    pub(crate) fn new() -> Query {
        Query {
            target: 0,
            index: 0,
            active: false,
            result: 0,
            available: false,
            pending: Pending::None,
            slots: Vec::new(),
            generation: 0,
            occ_inflight: 0,
            occ_last: 0,
            cpu_start_ns: 0,
            gpu_pair: None,
            start_future: None,
            ever_bound: false,
            order: None,
            cpu_count: 0,
            pending_counts: Vec::new(),
            gpu_reads: Vec::new(),
            stat_buffer: None,
            exact: false,
            count_targets: Vec::new(),
            sum_buffer: None,
            count_bound: 0,
            cond_words: None,
            cond_words_lost: false,
        }
    }
}

impl std::fmt::Debug for Query {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Query")
            .field("target", &self.target)
            .field("active", &self.active)
            .field("available", &self.available)
            .field("result", &self.result)
            .field("cpu_count", &self.cpu_count)
            .finish_non_exhaustive()
    }
}

/// The resolved occlusion slots of one submission: the readback holds 8 bytes per slot.
pub(crate) struct OccRead {
    pub readback: Readback,
    /// The buffer the slots were resolved into, kept until the readback is applied: conditional rendering reads the counts
    /// there on the GPU (`conditional`).
    pub buffer: Option<BufferId>,
    /// The queries that counted into the slots, with the slots of each.
    pub owners: Vec<OccOwner>,
}

/// The slots of one query in an [`OccRead`], as of the generation (begin) of the query that drew into them.
pub(crate) struct OccOwner {
    pub name: u32,
    pub generation: u32,
    pub slots: Vec<u32>,
}

/// The query state of a context.
#[derive(Default)]
pub struct QueryState {
    pub(crate) objects: ObjectTable<Query>,
    /// The active query of each target: key `target` for stream 0, `target + index * 0x10000` otherwise (so that
    /// draw code can look targets up directly), value the query name.
    pub(crate) active: HashMap<u32, u32>,
    /// `glBeginConditionalRender`: the query name and the mode.
    pub(crate) conditional: Option<(u32, GLenum)>,
    pub(crate) occ_reads: BTreeMap<u32, OccRead>,
    /// The queries that counted into slots of the open submission (some may have begun again or been deleted since).
    pub(crate) occ_open: Vec<u32>,
    pub(crate) next_occ: u32,
    /// The ended queries whose availability has not been reported yet, by (target key, end number): a result is reported available
    /// only once the results of every query of the same type ended before it are (see [`Context::update_query`]).
    pub(crate) unreported: BTreeMap<(u32, u64), u32>,
    pub(crate) next_end: u64,
    pub(crate) timers: timer::TimerState,
    pub(crate) perf: PerfState,
    /// The predicate of the conditional render block, once computed on the GPU (`conditional`).
    pub(crate) cond_pred: Option<BufferId>,
    pub(crate) gate_pipelines: Option<gpu::GatePipelines>,
    pub(crate) sum_pipelines: Option<exact_samples::SumPipelines>,
}

/// Key of an active query in [`QueryState::active`].
pub(crate) fn query_key(target: GLenum, index: u32) -> u32 {
    if index != 0 {
        target + index * 0x10000
    } else {
        target
    }
}

pub(crate) fn is_occlusion_target(target: GLenum) -> bool {
    target == GL_SAMPLES_PASSED || target == GL_ANY_SAMPLES_PASSED || target == GL_ANY_SAMPLES_PASSED_CONSERVATIVE
}

#[cfg(test)]
impl QueryState {
    pub(crate) fn timers_set(&self) -> Option<gpu::QuerySetId> {
        self.timers.set()
    }

    pub(crate) fn timers_idle(&self) -> bool {
        self.timers.idle()
    }
}

#[cfg(test)]
impl Query {
    pub(crate) fn pending_kind(&self) -> &'static str {
        match self.pending {
            Pending::None => "none",
            Pending::GpuTimer { .. } => "gpu timer",
            _ => "other",
        }
    }
}

impl QueryState {
    /// The active query of `target` on stream 0.
    pub fn active_query(&self, target: GLenum) -> Option<u32> {
        self.active.get(&target).copied()
    }
}

impl Context {
    /// The active occlusion query (`GL_SAMPLES_PASSED`, `GL_ANY_SAMPLES_PASSED` or `..._CONSERVATIVE`), if any.
    pub fn active_occlusion_query(&self) -> Option<u32> {
        [GL_SAMPLES_PASSED, GL_ANY_SAMPLES_PASSED, GL_ANY_SAMPLES_PASSED_CONSERVATIVE].into_iter().find_map(|t| self.queries.active_query(t))
    }

    /// The active query object of `target` (stream 0), for the draw path to add its counts to
    /// ([`Query::cpu_count`], [`Query::pending_counts`], [`Query::gpu_reads`]).
    pub fn active_query_mut(&mut self, target: GLenum) -> Option<&mut Query> {
        let name = self.queries.active_query(target)?;
        self.queries.objects.get_mut(name)
    }

    /// An occlusion query begins or ends: the open render pass stops counting into the slot it counts into (the pass
    /// needs its query set, see `Context::occlusion_query_boundary`).
    pub(crate) fn query_end_pass(&mut self) {
        self.occlusion_query_boundary();
    }

    // -- occlusion interface of the draw path (`draw/pass.ts`)

    /// `beginOcclusionSlot`: the render pass began occlusion slot `slot` for `query`.
    pub fn occlusion_slot(&mut self, query: u32, slot: u32) {
        if let Some(q) = self.queries.objects.get_mut(query) {
            if q.slots.is_empty() {
                self.queries.occ_open.push(query);
            }
            q.slots.push(slot);
        }
    }

    /// `resolveOcclusionQueries`: the queries that wait for the next resolve, as (ended, still active) names.
    pub fn occlusion_waiting(&self) -> (Vec<u32>, Vec<u32>) {
        let (mut finished, mut active) = (Vec::new(), Vec::new());
        // (A query that began again and counted again is listed twice.)
        let mut open = self.queries.occ_open.clone();
        open.sort_unstable();
        open.dedup();
        for n in open {
            let Some(q) = self.queries.objects.get(n).filter(|q| !q.slots.is_empty()) else { continue };
            if q.active {
                active.push(n);
            } else if !q.available {
                finished.push(n);
            }
        }
        (finished, active)
    }

    /// The resolved slots of the queries from [`Context::occlusion_waiting`] are being read back (`readback`: 8
    /// bytes per slot, little endian, indexed by slot). The queries get their counts when it completes.
    pub fn occlusion_register(&mut self, readback: Readback, finished: Vec<u32>, active: Vec<u32>) {
        self.occlusion_register_buffer(readback, None, finished, active);
    }

    /// [`Context::occlusion_register`] of the slots resolved into `buffer` (kept until the readback is applied, then given
    /// back to the draw path for the next resolve).
    pub(crate) fn occlusion_register_buffer(&mut self, readback: Readback, buffer: Option<BufferId>, finished: Vec<u32>, active: Vec<u32>) {
        let id = self.queries.next_occ;
        self.queries.next_occ += 1;
        let mut owners = Vec::new();
        for (n, ended) in finished.iter().map(|n| (*n, true)).chain(active.iter().map(|n| (*n, false))) {
            let Some(q) = self.queries.objects.get_mut(n) else { continue };
            if q.slots.is_empty() {
                continue;
            }
            // (The slots now belong to the readback: the query's next slots are numbered from the next submission's 0.)
            owners.push(OccOwner { name: n, generation: q.generation, slots: std::mem::take(&mut q.slots) });
            q.occ_inflight += 1;
            q.occ_last = id;
            if ended {
                q.pending = Pending::Occlusion(id);
            }
        }
        self.queries.occ_reads.insert(id, OccRead { readback, buffer, owners });
        let objects = &self.queries.objects;
        self.queries.occ_open.retain(|n| objects.get(*n).is_some_and(|q| !q.slots.is_empty()));
        self.drain_occlusion_reads();
    }

    /// `glFinish`: the occlusion readbacks of the work it waited for are done too. The GPU's work being done does not finish them (a
    /// readback's map completes after the queue's work), and GL has every query whose commands completed give its result, so they are
    /// waited for, oldest first, and applied. (A host that cannot block leaves them to the next poll.)
    pub(crate) fn wait_occlusion_reads(&mut self) {
        let adapter = self.adapter.clone();
        let futures: Vec<FutureId> = self.queries.occ_reads.values().map(|r| r.readback.future).collect();
        for f in futures {
            if adapter.wait(f, u64::MAX) != WaitResult::Completed {
                break;
            }
        }
        self.drain_occlusion_reads();
    }

    /// Applies the occlusion readbacks that are done, oldest first (a query's count may span several of them; the first one not
    /// reported done ends it). Never blocks. (A poll may report a later readback done before an earlier one: whoever waits for a
    /// query's result waits for every read up to its last one, see `query_futures`.)
    pub(crate) fn drain_occlusion_reads(&mut self) {
        let adapter = self.adapter.clone();
        while let Some((&id, r)) = self.queries.occ_reads.iter().next() {
            let rb = r.readback;
            if !adapter.poll(rb.future) {
                break;
            }
            let data = adapter.take_readback(rb.id).unwrap_or_default();
            self.apply_occlusion(id, &data);
        }
    }

    /// Applies the completed occlusion read `id` (`data`: 8 bytes per slot) to the queries that own slots in it.
    fn apply_occlusion(&mut self, id: u32, data: &[u8]) {
        let Some(r) = self.queries.occ_reads.remove(&id) else { return };
        if let Some(b) = r.buffer {
            self.recycle_resolve_buffer(b);
        }
        let slot = |s: u32| data.get(s as usize * 8..s as usize * 8 + 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap_or([0; 8])));
        for o in r.owners {
            // (A deleted query, or one that began again since, no longer waits for these slots.)
            let Some(q) = self.queries.objects.get_mut(o.name).filter(|q| q.generation == o.generation) else { continue };
            q.cpu_count += o.slots.iter().map(|&s| slot(s)).sum::<u64>();
            q.occ_inflight = q.occ_inflight.saturating_sub(1);
            if !q.active && q.slots.is_empty() && q.occ_inflight == 0 {
                q.result = if q.target == GL_SAMPLES_PASSED { q.cpu_count } else { u64::from(q.cpu_count > 0) };
                q.available = true;
                q.pending = Pending::None;
            }
        }
    }

    // -- completion

    /// Query `name` ended (or `glQueryCounter` was issued): its availability is ordered after the queries of the same type that
    /// ended before it ([`Context::update_query`]).
    pub(crate) fn order_query_end(&mut self, name: u32) {
        self.unorder_query(name);
        let seq = self.queries.next_end;
        self.queries.next_end += 1;
        let Some(q) = self.queries.objects.get_mut(name) else { return };
        let k = (query_key(q.target, q.index), seq);
        q.order = Some(k);
        self.queries.unreported.insert(k, name);
    }

    /// Takes query `name` out of the availability order (it was reported available, restarted or deleted).
    fn unorder_query(&mut self, name: u32) {
        if let Some(k) = self.queries.objects.get_mut(name).and_then(|q| q.order.take()) {
            self.queries.unreported.remove(&k);
        }
    }

    /// The queries of the same type as `name` that ended before it and whose availability was not reported yet, oldest first.
    fn earlier_unreported(&self, name: u32) -> impl Iterator<Item = ((u32, u64), u32)> + '_ {
        let range = self.queries.objects.get(name).and_then(|q| q.order).map(|(key, seq)| (key, 0)..(key, seq));
        range.into_iter().flat_map(|r| self.queries.unreported.range(r)).map(|(k, n)| (*k, *n))
    }

    /// Whether the result of query `name`, or of a query its availability is ordered after, depends on recorded work that is not
    /// flushed: occlusion slots of the open submission (resolved at the submit) or a GPU timer pair whose resolve is not
    /// submitted. Polling the availability flushes then, so that it becomes true in a finite time (GL 4.6 section 4.2.1).
    pub(crate) fn query_waits_for_flush(&self, name: u32) -> bool {
        let unflushed = |n: u32| {
            self.queries.objects.get(n).is_some_and(|q| !q.available && (!q.slots.is_empty() || matches!(q.pending, Pending::GpuTimer { read: None, .. })))
        };
        unflushed(name) || self.earlier_unreported(name).any(|(_, n)| unflushed(n))
    }

    /// Whether the result of query `name` is available as GL reports it: its own result is ([`Context::poll_query`]), and so
    /// are the results of every query of the same type ended before it. "If any query object returns a result available of
    /// TRUE, all queries of the same type issued prior to that query must also return TRUE" (ARB_occlusion_query,
    /// ARB_timer_query, GL 4.6 section 4.2.1). The results arrive through readbacks of different kinds (occlusion slot
    /// resolves, the summed counts of emulated queries, timer resolves, CPU counts known at once), which need not complete
    /// in issue order, so the order is enforced here. Never blocks.
    pub(crate) fn update_query(&mut self, name: u32) -> bool {
        if !self.poll_query(name) {
            return false;
        }
        loop {
            let next = self.earlier_unreported(name).next();
            let Some((k, n)) = next else { break };
            if !self.poll_query(n) {
                return false;
            }
            // (Every query before it was checked: it is reported available from now on.)
            self.queries.unreported.remove(&k);
            if let Some(q) = self.queries.objects.get_mut(n) {
                q.order = None;
            }
        }
        self.unorder_query(name);
        true
    }

    /// Whether the result of query `name` itself is known (whatever the queries before it); polls its pending work (never
    /// blocks) and completes the query when that is done.
    pub(crate) fn poll_query(&mut self, name: u32) -> bool {
        let adapter = self.adapter.clone();
        let Some(q) = self.queries.objects.get_mut(name) else { return false };
        if q.available {
            return true;
        }
        let target = q.target;
        match std::mem::take(&mut q.pending) {
            Pending::None => {}
            Pending::Elapsed { future, start_ns } => {
                if adapter.poll(future) {
                    adapter.release_future(future);
                    self.finish_query(name, crate::clock::now_ns().saturating_sub(start_ns));
                } else if let Some(q) = self.queries.objects.get_mut(name) {
                    q.pending = Pending::Elapsed { future, start_ns };
                }
            }
            Pending::Timestamp { future } => {
                if adapter.poll(future) {
                    adapter.release_future(future);
                    self.finish_query(name, crate::clock::now_ns());
                } else if let Some(q) = self.queries.objects.get_mut(name) {
                    q.pending = Pending::Timestamp { future };
                }
            }
            Pending::Counts { counts, reads, base } => {
                let done = counts.iter().all(|c| c.reads.iter().all(|r| adapter.poll(r.future))) && reads.iter().all(|r| adapter.poll(r.readback.future));
                if done {
                    let mut total = base;
                    for c in counts {
                        let data: Vec<Vec<u8>> = c.reads.iter().map(|r| adapter.take_readback(r.id).unwrap_or_default()).collect();
                        total += (c.combine)(&data);
                    }
                    for r in reads {
                        let d = adapter.take_readback(r.readback.id).unwrap_or_default();
                        let v = d.get(..4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
                        total += u64::from(v) * u64::from(r.scale);
                    }
                    // Overflow queries are booleans.
                    if target == GL_TRANSFORM_FEEDBACK_OVERFLOW || target == GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW {
                        total = u64::from(total != 0);
                    }
                    self.finish_query(name, total);
                } else if let Some(q) = self.queries.objects.get_mut(name) {
                    q.pending = Pending::Counts { counts, reads, base };
                }
            }
            Pending::Occlusion(id) => {
                // (The read of the query, and the ones before it, are applied together with every other query of them.)
                self.drain_occlusion_reads();
                if let Some(q) = self.queries.objects.get_mut(name).filter(|q| !q.available) {
                    q.pending = Pending::Occlusion(id);
                }
            }
            Pending::GpuTimer { read, pair } => {
                // (Applying the read finishes every query of it that still waits, this one too.)
                q.pending = Pending::GpuTimer { read, pair };
                if let Some((id, rb)) = read.and_then(|id| self.timer_readback(id).map(|rb| (id, rb))) {
                    // (Not submitted yet otherwise: the readback starts after the submission that resolves it.)
                    if adapter.poll(rb.future) {
                        let data = adapter.take_readback(rb.id).unwrap_or_default();
                        self.apply_timers(id, &data);
                    }
                }
            }
        }
        self.queries.objects.get(name).is_some_and(|q| q.available)
    }

    /// Stores the result of query `name` and makes it available.
    /// Submits and waits until the GPU has finished everything submitted so far, and reads the clock then. In
    /// try-sync mode (which must not wait) a pending future is returned instead.
    pub(crate) fn idle_time(&mut self) -> IdleTime {
        self.flush();
        let adapter = self.adapter.clone();
        let future = adapter.on_submitted_work_done();
        if gpu::try_sync_active() {
            if adapter.poll(future) {
                adapter.release_future(future);
                return IdleTime::Done(crate::clock::now_ns());
            }
            return IdleTime::Deferred(future);
        }
        let r = crate::waitlog::timed(2, || adapter.wait(future, u64::MAX));
        adapter.release_future(future);
        match r {
            WaitResult::Completed => IdleTime::Done(crate::clock::now_ns()),
            _ => IdleTime::Unavailable,
        }
    }

    fn finish_query(&mut self, name: u32, result: u64) {
        if let Some(q) = self.queries.objects.get_mut(name) {
            q.result = result;
            q.available = true;
        }
    }

    /// The futures query `name` waits for.
    fn query_futures(&self, name: u32) -> Vec<FutureId> {
        let Some(q) = self.queries.objects.get(name) else { return Vec::new() };
        match &q.pending {
            Pending::None => Vec::new(),
            Pending::Elapsed { future, .. } | Pending::Timestamp { future } => vec![*future],
            Pending::Counts { counts, reads, .. } => {
                counts.iter().flat_map(|c| c.reads.iter().map(|r| r.future)).chain(reads.iter().map(|r| r.readback.future)).collect()
            }
            // The reads are applied oldest first (`drain_occlusion_reads`), so the query waits for every read up to its last one:
            // that the last one completed says nothing of what a poll reports for the earlier ones (the remote adapter reports a
            // future done once its GPU process published it, and that need not happen in submission order).
            Pending::Occlusion(id) => self.queries.occ_reads.range(..=*id).map(|(_, r)| r.readback.future).collect(),
            Pending::GpuTimer { read, .. } => read.and_then(|id| self.timer_readback(id)).map(|r| r.future).into_iter().collect(),
        }
    }

    /// Blocks until the result of query `name` is available (`GL_QUERY_RESULT`), with the results of the queries of the same type
    /// ended before it (reported available in that order, see [`Context::update_query`]).
    pub(crate) fn wait_query(&mut self, name: u32, cmd: &str) -> GlResult<()> {
        let earlier: Vec<u32> = self.earlier_unreported(name).map(|(_, n)| n).collect();
        for n in earlier {
            self.wait_query_result(n, cmd)?;
        }
        self.wait_query_result(name, cmd)?;
        self.update_query(name);
        Ok(())
    }

    /// Blocks until the result of query `name` itself is known. Every future of the query is waited for before its result is
    /// taken, so that a host that cannot block (`WouldBlock`, reported as `GL_INVALID_OPERATION`: the facade rolls back and
    /// repeats the command where it may block) finds the query unchanged.
    fn wait_query_result(&mut self, name: u32, cmd: &str) -> GlResult<()> {
        // Only work the result depends on needs submitting: a query whose readbacks / futures were started after an
        // earlier submission waits for those (a program that reads last frame's queries every frame submits nothing).
        if self.query_needs_submit(name) {
            self.submit();
        }
        if self.queries.objects.get(name).is_none_or(|q| q.available) || self.poll_query(name) {
            return Ok(());
        }
        let adapter = self.adapter.clone();
        // `TWILIGHT_TEST_NO_BLOCK=1`: a wait outside a blocking command's scope cannot block, as in a browser without JSPI
        // (to reproduce the browser's behaviour natively).
        let no_block = test_no_block() && !gpu::blocking_allowed();
        let wait = |f: FutureId| match if no_block { WaitResult::WouldBlock } else { crate::waitlog::timed(3, || adapter.wait(f, u64::MAX)) } {
            WaitResult::Completed => Ok(()),
            WaitResult::Lost => Err(GlError::context_lost(format!("{cmd}: the device was lost"))),
            WaitResult::WouldBlock => Err(GlError::invalid_operation(format!("{cmd} cannot block here"))),
            WaitResult::TimedOut => Err(GlError::invalid_operation(format!("{cmd}: the query timed out"))),
        };
        for f in self.query_futures(name) {
            wait(f)?;
        }
        if !self.poll_query(name) && matches!(self.queries.objects.get(name).map(|q| &q.pending), Some(Pending::None)) {
            // Nothing to wait for yet (occlusion results are registered at submit): let the queue drain once.
            let f = adapter.on_submitted_work_done();
            let r = wait(f);
            adapter.release_future(f);
            r?;
            self.poll_query(name);
        }
        Ok(())
    }

    /// Whether the result of query `name` depends on recorded work that is not submitted yet: occlusion slots of the open
    /// submission (their readback starts at the submit), a GPU timer pair whose resolve is not submitted, or a query that
    /// has nothing to wait for yet. Readbacks and futures a query holds were started after the submission of their work.
    fn query_needs_submit(&self, name: u32) -> bool {
        let Some(q) = self.queries.objects.get(name) else { return false };
        if q.available {
            return false;
        }
        if !q.slots.is_empty() {
            return true;
        }
        match &q.pending {
            Pending::None | Pending::GpuTimer { read: None, .. } => true,
            Pending::GpuTimer { read: Some(id), .. } => self.timer_readback(*id).is_none(),
            Pending::Occlusion(id) => !self.queries.occ_reads.contains_key(id),
            Pending::Elapsed { .. } | Pending::Timestamp { .. } | Pending::Counts { .. } => false,
        }
    }

    /// Releases what a query still waits for (it was restarted or deleted, or the context is being dropped).
    pub(crate) fn release_pending(&mut self, name: u32) {
        self.unorder_query(name);
        self.release_exact(name);
        self.release_condition_words(name);
        let adapter = self.adapter.clone();
        let (futures, readbacks) = self.pending_handles(name);
        for f in futures {
            adapter.release_future(f);
        }
        for r in readbacks {
            adapter.release_readback(r);
        }
    }

    /// Releases the futures and readbacks of the pending queries (the context is being dropped).
    pub(crate) fn release_queries(&mut self) {
        let adapter = self.adapter.clone();
        let names: Vec<u32> = self.queries.objects.iter().map(|(n, _)| n).collect();
        for n in names {
            self.release_pending(n);
        }
        for (_, r) in std::mem::take(&mut self.queries.occ_reads) {
            adapter.release_readback(r.readback.id);
            if let Some(b) = r.buffer {
                adapter.release(gpu::Resource::Buffer(b));
            }
        }
        if let Some(p) = self.queries.cond_pred.take() {
            adapter.release(gpu::Resource::Buffer(p));
        }
        self.release_timers();
    }

    /// The futures and readbacks a query holds (released when it is deleted).
    fn pending_handles(&mut self, name: u32) -> (Vec<FutureId>, Vec<gpu::ReadbackId>) {
        let Some(q) = self.queries.objects.get_mut(name) else { return (Vec::new(), Vec::new()) };
        let mut futures = Vec::new();
        let mut readbacks: Vec<gpu::ReadbackId> = Vec::new();
        // (The readback of a timer is shared with the other queries of its submission: it stays, and the pair goes back.)
        let pair = q.gpu_pair.take().or(match q.pending {
            Pending::GpuTimer { pair, .. } => Some(pair),
            _ => None,
        });
        match std::mem::take(&mut q.pending) {
            Pending::Elapsed { future, .. } | Pending::Timestamp { future } => futures.push(future),
            Pending::Counts { counts, reads, .. } => {
                readbacks.extend(counts.iter().flat_map(|c| c.reads.iter().map(|r| r.id)));
                readbacks.extend(reads.iter().map(|r| r.readback.id));
            }
            _ => {}
        }
        readbacks.extend(q.pending_counts.drain(..).flat_map(|c| c.reads.into_iter().map(|r| r.id)));
        readbacks.extend(q.gpu_reads.drain(..).map(|r| r.readback.id));
        if let Some(p) = pair {
            self.free_timer_pair(p);
        }
        (futures, readbacks)
    }
}

/// `TWILIGHT_TEST_NO_BLOCK=1` (see `Context::wait_query`).
fn test_no_block() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_TEST_NO_BLOCK").is_some_and(|v| v != "0"))
}

/// Context drop: releases what pending queries hold.
pub(crate) fn on_context_drop(ctx: &mut Context) {
    ctx.release_queries();
}
