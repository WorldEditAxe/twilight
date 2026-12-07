//! `GL_TIME_ELAPSED` on the GPU's clock (adapters with the `timestamp-query` feature).
//!
//! Beginning and ending the query write a timestamp each ([`gpu::Command::WriteTimestamp`], between passes, so the
//! passes around it end), and nothing waits: the next submission resolves the timestamps of the queries that ended
//! into a buffer and starts a readback, whose completion gives the result (the difference of the two clocks, in
//! nanoseconds). Without the feature the query measures the CPU clock around two waits for the GPU to be idle (see
//! [`Context::idle_time`]), which makes the GPU wait for the CPU at both ends of every query.
//!
//! A query holds a pair of slots of one timestamp query set from its begin until its result was applied or it was
//! restarted or deleted; with all the pairs in use a query begun meanwhile takes the CPU path.

use std::collections::BTreeMap;

use gpu::{buffer_usage, BufferDesc, BufferId, Command, Feature, QueryKind, QuerySetDesc, QuerySetId, ReadSource, Readback, Resource};

use super::Pending;
use crate::Context;

/// The pairs of timestamps of the query set (WebGPU allows 4096 queries in a set).
const PAIRS: u32 = 2048;

/// The bytes between the results of two queries in the resolve buffer (the offset of a resolve is a multiple of 256).
const STRIDE: u64 = 256;

/// The timer queries of a context.
#[derive(Default)]
pub(crate) struct TimerState {
    set: Option<QuerySetId>,
    /// Whether each pair of slots belongs to a query.
    busy: Vec<bool>,
    cursor: u32,
    /// The queries that ended and wait for the next submission to resolve them, as (query, pair).
    unresolved: Vec<(u32, u32)>,
    /// The resolve recorded for the submission under way: the buffer and its queries.
    resolving: Option<(BufferId, Vec<(u32, u32)>)>,
    reads: BTreeMap<u32, TimerRead>,
    next_read: u32,
}

/// The started readback of one submission's resolved timestamps: the result of the `i`th query is at `i * STRIDE`.
struct TimerRead {
    readback: Readback,
    entries: Vec<(u32, u32)>,
}

#[cfg(test)]
impl TimerState {
    /// The query set, once there is one.
    pub(crate) fn set(&self) -> Option<QuerySetId> {
        self.set
    }

    /// Whether no pair belongs to a query.
    pub(crate) fn idle(&self) -> bool {
        !self.busy.iter().any(|b| *b)
    }
}

impl Context {
    fn gpu_timers(&self) -> bool {
        self.adapter.features().has(Feature::TimestampQuery)
    }

    fn timer_pair(&mut self) -> Option<u32> {
        let t = &mut self.queries.timers;
        if t.busy.is_empty() {
            t.busy = vec![false; PAIRS as usize];
        }
        let pair = (0..PAIRS).map(|k| (t.cursor + k) % PAIRS).find(|&p| !t.busy[p as usize])?;
        t.busy[pair as usize] = true;
        t.cursor = (pair + 1) % PAIRS;
        Some(pair)
    }

    fn timer_set(&mut self) -> QuerySetId {
        if let Some(s) = self.queries.timers.set {
            return s;
        }
        let s = self.adapter.create_query_set(&QuerySetDesc { label: "Twilight timers", kind: QueryKind::Timestamp, count: PAIRS * 2 });
        self.queries.timers.set = Some(s);
        s
    }

    /// `glBeginQuery(GL_TIME_ELAPSED)`: writes the first timestamp. `None` when the adapter has no timestamps or every
    /// pair is in use (the query then measures the CPU clock).
    pub(crate) fn begin_gpu_timer(&mut self) -> Option<u32> {
        if !self.gpu_timers() {
            return None;
        }
        let pair = self.timer_pair()?;
        let set = self.timer_set();
        self.end_pass();
        self.stream.command(Command::WriteTimestamp { set, index: pair * 2 });
        Some(pair)
    }

    /// `glEndQuery(GL_TIME_ELAPSED)` of query `name`, begun with `pair`: writes the second timestamp; the next submission
    /// resolves the pair.
    pub(crate) fn end_gpu_timer(&mut self, name: u32, pair: u32) {
        let set = self.timer_set();
        self.end_pass();
        self.stream.command(Command::WriteTimestamp { set, index: pair * 2 + 1 });
        self.queries.timers.unresolved.push((name, pair));
        if let Some(q) = self.queries.objects.get_mut(name) {
            q.pending = Pending::GpuTimer { read: None, pair };
        }
    }

    /// Gives back the pair of a query that was restarted or deleted.
    pub(crate) fn free_timer_pair(&mut self, pair: u32) {
        if let Some(b) = self.queries.timers.busy.get_mut(pair as usize) {
            *b = false;
        }
    }

    /// Before a submission: records the resolve of the queries that ended (they are resolved in the order they ended, so
    /// the results are in the order of the timestamps).
    pub(crate) fn resolve_timer_queries(&mut self) {
        let Some(set) = self.queries.timers.set else { return };
        let ended = std::mem::take(&mut self.queries.timers.unresolved);
        let entries: Vec<(u32, u32)> = ended
            .into_iter()
            .filter(|&(name, pair)| {
                self.queries.objects.get(name).is_some_and(|q| matches!(q.pending, Pending::GpuTimer { pair: p, read: None } if p == pair))
            })
            .collect();
        if entries.is_empty() {
            return;
        }
        self.end_pass();
        let size = (entries.len() as u64 - 1) * STRIDE + 16;
        let buffer = self.adapter.create_buffer(&BufferDesc { label: "timer resolve", size, usage: buffer_usage::QUERY_RESOLVE | buffer_usage::COPY_SRC });
        for (i, &(_, pair)) in entries.iter().enumerate() {
            self.stream.command(Command::ResolveQuerySet { set, first: pair * 2, count: 2, dst: buffer, dst_offset: i as u64 * STRIDE });
        }
        self.queries.timers.resolving = Some((buffer, entries));
    }

    /// After the submission: starts the readback of the resolved timestamps and hands it to the queries.
    pub(crate) fn start_timer_readback(&mut self) {
        self.drop_unwanted_timer_reads();
        let Some((buffer, entries)) = self.queries.timers.resolving.take() else { return };
        let size = (entries.len() as u64 - 1) * STRIDE + 16;
        let readback = self.adapter.readback(&ReadSource::Buffer { buffer, offset: 0, size });
        self.adapter.release(Resource::Buffer(buffer));
        let id = self.queries.timers.next_read;
        self.queries.timers.next_read += 1;
        for &(name, pair) in &entries {
            if let Some(q) = self.queries.objects.get_mut(name) {
                if let Pending::GpuTimer { read, pair: p } = &mut q.pending {
                    if *p == pair {
                        *read = Some(id);
                    }
                }
            }
        }
        self.queries.timers.reads.insert(id, TimerRead { readback, entries });
    }

    /// Frees the finished readbacks that no query waits for any more (all of their queries were restarted or deleted).
    fn drop_unwanted_timer_reads(&mut self) {
        let wanted = |objects: &crate::ObjectTable<super::Query>, id: u32, entries: &[(u32, u32)]| {
            entries.iter().any(|&(name, pair)| {
                objects.get(name).is_some_and(|q| matches!(q.pending, Pending::GpuTimer { read: Some(n), pair: p } if n == id && p == pair))
            })
        };
        let unwanted: Vec<u32> = self
            .queries
            .timers
            .reads
            .iter()
            .filter(|(&id, r)| !wanted(&self.queries.objects, id, &r.entries) && self.adapter.poll(r.readback.future))
            .map(|(&id, _)| id)
            .collect();
        for id in unwanted {
            if let Some(r) = self.queries.timers.reads.remove(&id) {
                let _ = self.adapter.take_readback(r.readback.id);
            }
        }
    }

    /// The readback that read `id` is waiting for.
    pub(crate) fn timer_readback(&self, id: u32) -> Option<Readback> {
        self.queries.timers.reads.get(&id).map(|r| r.readback)
    }

    /// Applies the completed read `id` (`data`: the resolved pairs, `STRIDE` bytes apart) to its queries.
    pub(crate) fn apply_timers(&mut self, id: u32, data: &[u8]) {
        let Some(r) = self.queries.timers.reads.remove(&id) else { return };
        let word = |at: usize| data.get(at..at + 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap_or([0; 8])));
        for (i, &(name, pair)) in r.entries.iter().enumerate() {
            let Some(q) = self.queries.objects.get_mut(name) else { continue };
            // (A query that was restarted or deleted since gave its pair back.)
            if !matches!(q.pending, Pending::GpuTimer { read: Some(n), pair: p } if n == id && p == pair) {
                continue;
            }
            let at = i * STRIDE as usize;
            q.result = word(at + 8).saturating_sub(word(at));
            q.available = true;
            q.pending = Pending::None;
            self.free_timer_pair(pair);
        }
    }

    /// Releases the timer objects (the context is being dropped).
    pub(crate) fn release_timers(&mut self) {
        for (_, r) in std::mem::take(&mut self.queries.timers.reads) {
            self.adapter.release_readback(r.readback.id);
        }
        if let Some((buffer, _)) = self.queries.timers.resolving.take() {
            self.stream.release_after_submit(Resource::Buffer(buffer));
        }
        if let Some(s) = self.queries.timers.set.take() {
            self.stream.release_after_submit(Resource::QuerySet(s));
        }
    }
}
