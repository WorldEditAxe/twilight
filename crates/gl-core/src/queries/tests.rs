//! Tests of the query objects: names, the begin / end state machine, results of CPU-counted and GPU-counted
//! queries (with a spy adapter that controls when futures complete), the occlusion slot interface, query buffer
//! objects, conditional rendering and the performance monitors.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::*;
use crate::buffers::spy::{spy_context, spy_context_with, Spy, WAIT_COMPLETES, WAIT_WOULD_BLOCK};
use crate::buffers::BufRef;
use crate::context::{test_context, test_context_with};
use crate::query::Value;
use crate::Profile;

fn query(c: &mut Context) -> u32 {
    c.gen_queries(1).unwrap()[0]
}

/// Begins and ends a query of `target` after `f` ran (the "draw path": counters bumped while it is active).
fn run(c: &mut Context, id: u32, target: GLenum, f: impl FnOnce(&mut Context)) {
    c.begin_query(target, 0, id, "glBeginQuery").unwrap();
    f(c);
    c.end_query(target, 0, "glEndQuery").unwrap();
}

fn result(c: &mut Context, id: u32) -> u64 {
    c.get_query_object(id, GL_QUERY_RESULT, "glGetQueryObjectui64v").unwrap()
}

fn available(c: &mut Context, id: u32) -> bool {
    c.get_query_object(id, GL_QUERY_RESULT_AVAILABLE, "glGetQueryObjectiv").unwrap() != 0
}

fn spy_pending(spy: &Arc<Spy>) {
    spy.done.store(false, Ordering::SeqCst);
}

#[test]
fn names_and_creation() {
    let (mut c, _) = test_context();
    assert_eq!(c.gen_queries(-1).unwrap_err().code, GL_INVALID_VALUE);
    let q = c.gen_queries(2).unwrap();
    assert_eq!(q, vec![1, 2]);
    // A generated name is no query until used.
    assert!(!c.is_query(1));
    assert_eq!(c.get_query_object(1, GL_QUERY_RESULT, "t").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.create_queries(GL_TEXTURE_2D, 1).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.create_queries(GL_TIMESTAMP, -1).unwrap_err().code, GL_INVALID_VALUE);
    let d = c.create_queries(GL_SAMPLES_PASSED, 1).unwrap()[0];
    assert!(c.is_query(d));
    // A new query object holds the (available) result 0 and its target.
    assert!(available(&mut c, d));
    assert_eq!(result(&mut c, d), 0);
    assert_eq!(c.get_query_object(d, GL_QUERY_TARGET, "t").unwrap(), u64::from(GL_SAMPLES_PASSED));
    c.delete_queries(&[d, 99]);
    assert!(!c.is_query(d));
}

#[test]
fn begin_end_validation() {
    let (mut c, _) = test_context();
    let (a, b) = (query(&mut c), query(&mut c));
    let begin = |c: &mut Context, t, i, id| c.begin_query(t, i, id, "glBeginQueryIndexed").map_err(|e| e.code);
    assert_eq!(begin(&mut c, GL_TEXTURE_2D, 0, a), Err(GL_INVALID_ENUM));
    assert_eq!(begin(&mut c, GL_TIMESTAMP, 0, a), Err(GL_INVALID_ENUM));
    assert_eq!(begin(&mut c, GL_SAMPLES_PASSED, 1, a), Err(GL_INVALID_VALUE));
    assert_eq!(begin(&mut c, GL_PRIMITIVES_GENERATED, 4, a), Err(GL_INVALID_VALUE));
    assert_eq!(begin(&mut c, GL_PRIMITIVES_GENERATED, 3, a), Ok(()));
    // The same target and index is busy, another stream is not.
    assert_eq!(begin(&mut c, GL_PRIMITIVES_GENERATED, 3, b), Err(GL_INVALID_OPERATION));
    assert_eq!(begin(&mut c, GL_PRIMITIVES_GENERATED, 2, b), Ok(()));
    assert_eq!(begin(&mut c, GL_PRIMITIVES_GENERATED, 1, a), Err(GL_INVALID_OPERATION));
    // Not a query name (core profile).
    assert_eq!(begin(&mut c, GL_TIME_ELAPSED, 0, 99), Err(GL_INVALID_OPERATION));
    assert_eq!(begin(&mut c, GL_TIME_ELAPSED, 0, 0), Err(GL_INVALID_OPERATION));
    // glGetQueryiv: the active query of a target and stream.
    let cur = |c: &Context, t, i| c.get_query(t, i, GL_CURRENT_QUERY, "glGetQueryIndexediv").unwrap().as_slice().to_vec();
    assert_eq!(cur(&c, GL_PRIMITIVES_GENERATED, 3), vec![Value::Int(i64::from(a))]);
    assert_eq!(cur(&c, GL_PRIMITIVES_GENERATED, 0), vec![Value::Int(0)]);
    assert_eq!(cur(&c, GL_TIMESTAMP, 0), vec![Value::Int(0)]);
    // A query is bound to its first target.
    c.end_query(GL_PRIMITIVES_GENERATED, 3, "glEndQueryIndexed").unwrap();
    c.end_query(GL_PRIMITIVES_GENERATED, 2, "glEndQueryIndexed").unwrap();
    assert_eq!(begin(&mut c, GL_TIME_ELAPSED, 0, a), Err(GL_INVALID_OPERATION));
    assert_eq!(c.end_query(GL_PRIMITIVES_GENERATED, 3, "glEndQueryIndexed").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.end_query(GL_TEXTURE_2D, 0, "glEndQuery").unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.end_query(GL_SAMPLES_PASSED, 1, "glEndQuery").unwrap_err().code, GL_INVALID_VALUE);
    // The same query again with the same target is fine.
    assert_eq!(begin(&mut c, GL_PRIMITIVES_GENERATED, 0, a), Ok(()));
    // Reading an active query is an error.
    assert_eq!(c.get_query_object(a, GL_QUERY_RESULT, "t").unwrap_err().code, GL_INVALID_OPERATION);
    // (So is its target: GL 4.6 section 4.2.3.)
    assert_eq!(c.get_query_object(a, GL_QUERY_TARGET, "t").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_query_object(a, 0x1234, "t").unwrap_err().code, GL_INVALID_ENUM);
    // One occlusion query at a time, whatever the target.
    c.end_query(GL_PRIMITIVES_GENERATED, 0, "glEndQuery").unwrap();
    let (o1, o2) = (query(&mut c), query(&mut c));
    c.begin_query(GL_SAMPLES_PASSED, 0, o1, "glBeginQuery").unwrap();
    assert_eq!(c.begin_query(GL_ANY_SAMPLES_PASSED, 0, o2, "glBeginQuery").unwrap_err().code, GL_INVALID_OPERATION);
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    c.begin_query(GL_ANY_SAMPLES_PASSED_CONSERVATIVE, 0, o2, "glBeginQuery").unwrap();
    assert_eq!(c.active_occlusion_query(), Some(o2));
}

#[test]
fn compat_profile_begin_creates_the_query() {
    let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
    c.begin_query(GL_SAMPLES_PASSED, 0, 7, "glBeginQuery").unwrap();
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    assert!(c.is_query(7));
    // The next generated name skips it.
    assert!(!c.gen_queries(10).unwrap().contains(&7));
}

#[test]
fn query_iv() {
    let (c, _) = test_context();
    let bits = |t| c.get_query(t, 0, GL_QUERY_COUNTER_BITS, "glGetQueryiv").unwrap().as_slice().to_vec();
    assert_eq!(bits(GL_SAMPLES_PASSED), vec![Value::Int(32)]);
    assert_eq!(bits(GL_ANY_SAMPLES_PASSED), vec![Value::Int(1)]);
    assert_eq!(bits(GL_TIME_ELAPSED), vec![Value::Int(64)]);
    assert_eq!(bits(GL_TIMESTAMP), vec![Value::Int(64)]);
    assert_eq!(bits(GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW), vec![Value::Int(1)]);
    assert_eq!(c.get_query(GL_TEXTURE_2D, 0, GL_CURRENT_QUERY, "t").unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_query(GL_SAMPLES_PASSED, 0, GL_QUERY_RESULT, "t").unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_query(GL_SAMPLES_PASSED, 1, GL_CURRENT_QUERY, "t").unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_query(GL_PRIMITIVES_GENERATED, 4, GL_CURRENT_QUERY, "t").unwrap_err().code, GL_INVALID_VALUE);
}

#[test]
fn cpu_counted_results() {
    let (mut c, _) = test_context();
    let q = query(&mut c);
    run(&mut c, q, GL_PRIMITIVES_GENERATED, |c| {
        c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap().cpu_count += 7;
        c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap().cpu_count += 3;
    });
    assert!(available(&mut c, q));
    assert_eq!(result(&mut c, q), 10);
    assert_eq!(c.get_query_object(q, GL_QUERY_RESULT_NO_WAIT, "t").unwrap(), 10);
    // Beginning again resets the count.
    run(&mut c, q, GL_PRIMITIVES_GENERATED, |_| {});
    assert_eq!(result(&mut c, q), 0);
    // Statistics targets count the same way.
    let s = query(&mut c);
    run(&mut c, s, GL_VERTICES_SUBMITTED, |c| c.active_query_mut(GL_VERTICES_SUBMITTED).unwrap().cpu_count = 36);
    assert_eq!(result(&mut c, s), 36);
}

#[test]
fn gpu_counted_results() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    // Two GPU-written counters (scale 3 for the second) and an indirect count: n * instances of (6, 2).
    *spy.readback_bytes.lock().unwrap() = Some(vec![5, 0, 0, 0, 6, 0, 0, 0, 2, 0, 0, 0]);
    spy_pending(&spy);
    run(&mut c, q, GL_PRIMITIVES_GENERATED, |c| {
        let rb = |c: &mut Context| c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 4 });
        let (a, b) = (rb(c), rb(c));
        let cmd = rb(c);
        let query = c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap();
        query.cpu_count = 100;
        query.gpu_reads.push(GpuRead { readback: a, scale: 1 });
        query.gpu_reads.push(GpuRead { readback: b, scale: 3 });
        query.pending_counts.push(PendingCount {
            reads: vec![cmd],
            combine: Box::new(|d| u64::from(u32::from_le_bytes(d[0][0..4].try_into().unwrap())) * 2),
        });
    });
    // Not available while the readbacks are in flight; the data does not matter before they complete.
    assert!(!available(&mut c, q));
    assert_eq!(c.get_query_object(q, GL_QUERY_RESULT_NO_WAIT, "t").unwrap(), 0);
    // Blocking: waits, then adds 100 + 5 + 5 * 3 + 5 * 2 (every readback returns the same bytes here).
    assert_eq!(result(&mut c, q), 100 + 5 + 15 + 10);
    assert!(available(&mut c, q));
    // The readbacks were consumed.
    assert_eq!(spy.released_readbacks.load(Ordering::SeqCst), 0);
}

#[test]
fn overflow_results_are_booleans() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    *spy.readback_bytes.lock().unwrap() = Some(vec![9, 0, 0, 0]);
    run(&mut c, q, GL_TRANSFORM_FEEDBACK_OVERFLOW, |c| {
        let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 4 });
        c.active_query_mut(GL_TRANSFORM_FEEDBACK_OVERFLOW).unwrap().gpu_reads.push(GpuRead { readback: rb, scale: 1 });
    });
    assert_eq!(result(&mut c, q), 1);
    // The CPU path: any count is true; none is false.
    let q2 = query(&mut c);
    run(&mut c, q2, GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW, |_| {});
    assert_eq!(result(&mut c, q2), 0);
}

#[test]
fn stat_buffer_is_read_back_at_end() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    *spy.readback_bytes.lock().unwrap() = Some(vec![64, 0, 0, 0]);
    let counter = c.adapter.create_buffer(&gpu::BufferDesc { label: "t", size: 4, usage: gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_SRC });
    run(&mut c, q, GL_FRAGMENT_SHADER_INVOCATIONS, |c| {
        let query = c.active_query_mut(GL_FRAGMENT_SHADER_INVOCATIONS).unwrap();
        query.stat_buffer = Some(counter);
        query.cpu_count = 1;
    });
    assert_eq!(result(&mut c, q), 65);
    assert!(spy.readbacks.lock().unwrap().contains(&gpu::ReadSource::Buffer { buffer: counter, offset: 0, size: 4 }));
}

#[test]
fn time_elapsed_and_timestamp() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    // A host that cannot block at all: the result is pending until the submitted work is done.
    spy_pending(&spy);
    spy.wait_mode.store(WAIT_WOULD_BLOCK, Ordering::SeqCst);
    run(&mut c, q, GL_TIME_ELAPSED, |_| {});
    assert!(!available(&mut c, q));
    assert_eq!(c.get_query_object(q, GL_QUERY_RESULT_NO_WAIT, "t").unwrap(), 0);
    // The command that asks for the result reports it (the facade repeats it where it may block), the query is
    // unchanged.
    assert_eq!(c.get_query_object(q, GL_QUERY_RESULT, "t").unwrap_err().code, GL_INVALID_OPERATION);
    assert!(!c.queries.objects.get(q).unwrap().available);
    spy.wait_mode.store(WAIT_COMPLETES, Ordering::SeqCst);
    let t = result(&mut c, q);
    assert!(t < 10_000_000_000, "elapsed ns: {t}");
    assert!(available(&mut c, q));
    // Where the host can wait, the query is complete when it ends.
    spy_pending(&spy);
    run(&mut c, q, GL_TIME_ELAPSED, |_| {});
    assert!(available(&mut c, q));
    // The counter: the clock when the work is done.
    let ts = query(&mut c);
    assert_eq!(c.query_counter(ts, GL_TIME_ELAPSED).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.query_counter(99, GL_TIMESTAMP).unwrap_err().code, GL_INVALID_OPERATION);
    c.query_counter(ts, GL_TIMESTAMP).unwrap();
    assert!(c.is_query(ts));
    let v = result(&mut c, ts);
    assert!(v > 1_600_000_000_000_000_000, "timestamp ns: {v}");
    // A timestamp query cannot become another kind.
    assert_eq!(c.begin_query(GL_TIME_ELAPSED, 0, ts, "glBeginQuery").unwrap_err().code, GL_INVALID_OPERATION);
    // A running query cannot take a counter.
    c.begin_query(GL_TIME_ELAPSED, 0, q, "glBeginQuery").unwrap();
    assert_eq!(c.query_counter(q, GL_TIMESTAMP).unwrap_err().code, GL_INVALID_OPERATION);
    c.end_query(GL_TIME_ELAPSED, 0, "glEndQuery").unwrap();
    assert_eq!(c.query_counter(q, GL_TIMESTAMP).unwrap_err().code, GL_INVALID_OPERATION);
}

/// Two clock values, as the 8 bytes each of a resolved pair.
fn ticks(start: u64, end: u64) -> Vec<u8> {
    start.to_le_bytes().into_iter().chain(end.to_le_bytes()).collect()
}

#[test]
fn time_elapsed_on_the_gpu_clock() {
    let (mut c, spy) = spy_context_with([gpu::Feature::TimestampQuery].into_iter().collect());
    let (a, b) = (query(&mut c), query(&mut c));
    // Neither begin nor end waits for the GPU or submits anything: they write the timestamps.
    spy.wait_mode.store(WAIT_WOULD_BLOCK, Ordering::SeqCst);
    run(&mut c, a, GL_TIME_ELAPSED, |_| {});
    run(&mut c, b, GL_TIME_ELAPSED, |_| {});
    assert!(spy.inner.submitted().is_empty());
    assert!(!c.queries.objects.get(a).unwrap().available);
    assert_eq!(c.queries.objects.get(a).unwrap().pending_kind(), "gpu timer");
    // Reading the result submits: the timestamps, then the resolve of both pairs one 256-byte slot apart.
    spy.wait_mode.store(WAIT_COMPLETES, Ordering::SeqCst);
    let mut bytes = ticks(1000, 3500);
    bytes.resize(256, 0);
    bytes.extend(ticks(40, 100));
    *spy.readback_bytes.lock().unwrap() = Some(bytes);
    assert_eq!(result(&mut c, a), 2500);
    assert!(available(&mut c, b));
    assert_eq!(result(&mut c, b), 60);
    let commands: Vec<gpu::Command> = spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect();
    let set = c.queries.timers_set().expect("a timestamp query set");
    let kinds = spy.inner.created_query_sets();
    assert_eq!(kinds.len(), 1);
    assert_eq!(kinds[0].1.kind, gpu::QueryKind::Timestamp);
    let writes: Vec<u32> = commands.iter().filter_map(|c| if let gpu::Command::WriteTimestamp { index, .. } = c { Some(*index) } else { None }).collect();
    assert_eq!(writes.len(), 4);
    assert_eq!((writes[1], writes[3]), (writes[0] + 1, writes[2] + 1));
    let resolves: Vec<(u32, u32, u64)> = commands
        .iter()
        .filter_map(|c| if let gpu::Command::ResolveQuerySet { set: s, first, count, dst_offset, .. } = c { assert_eq!(*s, set); Some((*first, *count, *dst_offset)) } else { None })
        .collect();
    assert_eq!(resolves, vec![(writes[0], 2, 0), (writes[2], 2, 256)]);
    // The pairs are free again.
    assert!(c.queries.timers_idle());
    // A query that is begun again, or deleted, before its result was read gives its pair back and takes no result.
    run(&mut c, a, GL_TIME_ELAPSED, |_| {});
    c.delete_queries(&[a]);
    assert!(c.queries.timers_idle());
    run(&mut c, b, GL_TIME_ELAPSED, |_| {});
    c.begin_query(GL_TIME_ELAPSED, 0, b, "glBeginQuery").unwrap();
    c.end_query(GL_TIME_ELAPSED, 0, "glEndQuery").unwrap();
    *spy.readback_bytes.lock().unwrap() = Some(ticks(7, 107));
    assert_eq!(result(&mut c, b), 100);
    assert!(c.queries.timers_idle());
}

#[test]
fn time_elapsed_without_timestamps_waits_for_the_gpu() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    run(&mut c, q, GL_TIME_ELAPSED, |_| {});
    assert!(available(&mut c, q));
    assert!(spy.inner.created_query_sets().is_empty());
}

#[test]
fn occlusion_slots_and_resolution() {
    let (mut c, spy) = spy_context();
    let (q, r) = (query(&mut c), query(&mut c));
    // The draw path records two slots for q and one for the still active r.
    c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap();
    c.occlusion_slot(q, 0);
    c.occlusion_slot(q, 1);
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    c.begin_query(GL_ANY_SAMPLES_PASSED, 0, r, "glBeginQuery").unwrap();
    c.occlusion_slot(r, 2);
    // Not available before the slots are resolved (and reading flushes, which is where the draw path resolves).
    assert!(!available(&mut c, q));
    let (finished, active) = c.occlusion_waiting();
    assert_eq!((finished.clone(), active.clone()), (vec![q], vec![r]));
    // The resolved slots (8 bytes each): 10, 20 for q, 5 for the active r.
    let mut bytes = Vec::new();
    for v in [10u64, 20, 5] {
        bytes.extend(v.to_le_bytes());
    }
    *spy.readback_bytes.lock().unwrap() = Some(bytes);
    spy_pending(&spy);
    let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 24 });
    c.occlusion_register(rb, finished, active);
    assert!(!available(&mut c, q));
    assert_eq!(result(&mut c, q), 30);
    assert!(c.queries.objects.get(q).unwrap().slots.is_empty());
    // The active query only accumulated its count; ending it later (no slots left) keeps that count. ANY_SAMPLES_PASSED
    // is a boolean.
    assert_eq!(c.queries.objects.get(r).unwrap().cpu_count, 5);
    assert!(!c.queries.objects.get(r).unwrap().available);
    c.end_query(GL_ANY_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    assert_eq!(result(&mut c, r), 1);
    // A query that ended before its slots were resolved gets the boolean from them.
    let s = query(&mut c);
    c.begin_query(GL_ANY_SAMPLES_PASSED, 0, s, "glBeginQuery").unwrap();
    c.occlusion_slot(s, 0);
    c.end_query(GL_ANY_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    let (finished, active) = c.occlusion_waiting();
    assert_eq!((finished.clone(), active.len()), (vec![s], 0));
    *spy.readback_bytes.lock().unwrap() = Some(7u64.to_le_bytes().to_vec());
    let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 8 });
    c.occlusion_register(rb, finished, Vec::new());
    assert_eq!(result(&mut c, s), 1);
    let z = query(&mut c);
    c.begin_query(GL_SAMPLES_PASSED, 0, z, "glBeginQuery").unwrap();
    c.occlusion_slot(z, 0);
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    let (finished, _) = c.occlusion_waiting();
    *spy.readback_bytes.lock().unwrap() = Some(0u64.to_le_bytes().to_vec());
    let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 8 });
    c.occlusion_register(rb, finished, Vec::new());
    assert_eq!(result(&mut c, z), 0);
}

#[test]
fn occlusion_results_come_in_issue_order() {
    let (mut c, spy) = spy_context();
    let (q, r) = (query(&mut c), query(&mut c));
    c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap();
    c.occlusion_slot(q, 0);
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    // r drew nothing: its result is 0, but only available after q's.
    run(&mut c, r, GL_SAMPLES_PASSED, |_| {});
    assert!(!available(&mut c, r));
    let (finished, active) = c.occlusion_waiting();
    *spy.readback_bytes.lock().unwrap() = Some(4u64.to_le_bytes().to_vec());
    spy_pending(&spy);
    let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 8 });
    c.occlusion_register(rb, finished, active);
    assert!(!available(&mut c, r));
    assert_eq!(result(&mut c, r), 0);
    assert!(available(&mut c, q));
    assert_eq!(result(&mut c, q), 4);
}

/// What the draw path hands the queries at a submit: the readback of the resolved slots, with the queries that wait for it.
fn submit_occlusion(c: &mut Context, size: u64) {
    let (finished, active) = c.occlusion_waiting();
    let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size });
    c.occlusion_register(rb, finished, active);
}

#[test]
fn occlusion_reads_are_applied_once_done_even_when_the_queries_begin_again() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    spy_pending(&spy);
    for _ in 0..3 {
        // The query counts, ends, and begins again before anyone looks at its result (the engine drops the result).
        run(&mut c, q, GL_SAMPLES_PASSED, |c| c.occlusion_slot(q, 0));
        submit_occlusion(&mut c, 8);
    }
    assert_eq!(c.queries.occ_reads.len(), 3);
    spy.done.store(true, Ordering::SeqCst);
    // Any poll applies the finished ones: none stays behind holding its staging buffer.
    let other = query(&mut c);
    run(&mut c, other, GL_SAMPLES_PASSED, |c| c.occlusion_slot(other, 1));
    submit_occlusion(&mut c, 16);
    assert!(c.queries.occ_reads.is_empty());
    assert!(c.queries.objects.get(other).unwrap().available);
}

#[test]
fn an_occlusion_result_is_available_after_gl_finish() {
    // The readback of the resolved slots completes after the queue's work (its map is a future of its own): glFinish waits for
    // it too, as GL has every query whose commands completed give its result (dEQP-GLES3.functional.occlusion_query.* under load).
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    spy_pending(&spy);
    spy.per_future.store(true, Ordering::SeqCst);
    *spy.readback_bytes.lock().unwrap() = Some(5u64.to_le_bytes().to_vec());
    run(&mut c, q, GL_SAMPLES_PASSED, |c| c.occlusion_slot(q, 0));
    submit_occlusion(&mut c, 8);
    assert!(!available(&mut c, q), "the readback is still in flight");
    c.finish().unwrap();
    assert!(available(&mut c, q));
    assert_eq!(result(&mut c, q), 5);
}

#[test]
fn an_occlusion_read_of_an_earlier_begin_does_not_count_for_the_next() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    spy_pending(&spy);
    // Slot 0 holds 7 in both reads.
    *spy.readback_bytes.lock().unwrap() = Some(7u64.to_le_bytes().to_vec());
    for _ in 0..2 {
        run(&mut c, q, GL_SAMPLES_PASSED, |c| c.occlusion_slot(q, 0));
        submit_occlusion(&mut c, 8);
    }
    spy.done.store(true, Ordering::SeqCst);
    assert_eq!(result(&mut c, q), 7, "the read of the first begin belongs to a result nobody wanted");
}

#[test]
fn an_occlusion_query_that_spans_submissions_sums_every_read() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    spy_pending(&spy);
    let mut bytes = Vec::new();
    for v in [5u64, 9] {
        bytes.extend(v.to_le_bytes());
    }
    *spy.readback_bytes.lock().unwrap() = Some(bytes);
    c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap();
    c.occlusion_slot(q, 0);
    submit_occlusion(&mut c, 16);
    // The next submission numbers its slots from 0 again; the query ends with no slot of its own left in it.
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    assert!(!c.queries.objects.get(q).unwrap().available, "the first read is not applied yet");
    assert!(!available(&mut c, q));
    spy.done.store(true, Ordering::SeqCst);
    assert!(available(&mut c, q));
    assert_eq!(result(&mut c, q), 5);
    c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap();
    c.occlusion_slot(q, 1);
    submit_occlusion(&mut c, 16);
    c.occlusion_slot(q, 0);
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    submit_occlusion(&mut c, 16);
    assert_eq!(result(&mut c, q), 9 + 5);
}

#[test]
fn query_buffer_objects() {
    let (mut c, _) = test_context();
    let q = query(&mut c);
    run(&mut c, q, GL_PRIMITIVES_GENERATED, |c| c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap().cpu_count = 0x1_0000_0005);
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_COPY_WRITE_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_COPY_WRITE_BUFFER), 24, None, GL_STATIC_DRAW).unwrap();
    c.get_query_buffer_object(q, b, GL_QUERY_RESULT, 8, QueryBufferResultType::Unsigned64, "glGetQueryBufferObjectui64v").unwrap();
    c.get_query_buffer_object(q, b, GL_QUERY_RESULT, 0, QueryBufferResultType::Unsigned32, "glGetQueryBufferObjectuiv").unwrap();
    c.get_query_buffer_object(q, b, GL_QUERY_RESULT_AVAILABLE, 4, QueryBufferResultType::Unsigned32, "glGetQueryBufferObjectuiv").unwrap();
    let mut out = [0u8; 24];
    c.get_buffer_sub_data(BufRef::Named(b), 0, 24, Some(&mut out)).unwrap();
    assert_eq!(u32::from_le_bytes(out[0..4].try_into().unwrap()), u32::MAX, "the 32-bit result clamps to the destination type");
    assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), 1);
    assert_eq!(u64::from_le_bytes(out[8..16].try_into().unwrap()), 0x1_0000_0005);
    // Errors.
    let err = |c: &mut Context, id, buf, pname, off, ty| c.get_query_buffer_object(id, buf, pname, off, ty, "t").unwrap_err().code;
    assert_eq!(err(&mut c, 99, b, GL_QUERY_RESULT, 0, QueryBufferResultType::Unsigned32), GL_INVALID_OPERATION);
    assert_eq!(err(&mut c, q, 999, GL_QUERY_RESULT, 0, QueryBufferResultType::Unsigned32), GL_INVALID_OPERATION);
    assert_eq!(err(&mut c, q, b, 0x1234, 0, QueryBufferResultType::Unsigned32), GL_INVALID_ENUM);
    assert_eq!(err(&mut c, q, b, GL_QUERY_RESULT, -4, QueryBufferResultType::Unsigned32), GL_INVALID_VALUE);
    assert_eq!(err(&mut c, q, b, GL_QUERY_RESULT, 20, QueryBufferResultType::Unsigned64), GL_INVALID_OPERATION);
    c.begin_query(GL_PRIMITIVES_GENERATED, 0, q, "glBeginQuery").unwrap();
    assert_eq!(err(&mut c, q, b, GL_QUERY_RESULT, 0, QueryBufferResultType::Unsigned32), GL_INVALID_OPERATION);
    // (So is its target: GL 4.6 section 4.2.3.)
    assert_eq!(err(&mut c, q, b, GL_QUERY_TARGET, 16, QueryBufferResultType::Unsigned32), GL_INVALID_OPERATION);
    // NO_WAIT leaves the buffer unchanged while the result is unavailable.
    c.end_query(GL_PRIMITIVES_GENERATED, 0, "glEndQuery").unwrap();
}

#[test]
fn query_buffer_result_types_clamp_signed_values() {
    let (mut c, _) = test_context();
    let q = query(&mut c);
    run(&mut c, q, GL_PRIMITIVES_GENERATED, |c| {
        c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap().cpu_count = u64::MAX;
    });
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_COPY_WRITE_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_COPY_WRITE_BUFFER), 32, Some(&[0; 32]), GL_STATIC_DRAW).unwrap();
    c.get_query_buffer_object(q, b, GL_QUERY_RESULT, 0, QueryBufferResultType::Signed32, "t").unwrap();
    c.get_query_buffer_object(q, b, GL_QUERY_RESULT, 8, QueryBufferResultType::Unsigned32, "t").unwrap();
    c.get_query_buffer_object(q, b, GL_QUERY_RESULT, 16, QueryBufferResultType::Signed64, "t").unwrap();
    c.get_query_buffer_object(q, b, GL_QUERY_RESULT, 24, QueryBufferResultType::Unsigned64, "t").unwrap();
    let mut out = [0u8; 32];
    c.get_buffer_sub_data(BufRef::Named(b), 0, 32, Some(&mut out)).unwrap();
    assert_eq!(i32::from_le_bytes(out[0..4].try_into().unwrap()), i32::MAX);
    assert_eq!(u32::from_le_bytes(out[8..12].try_into().unwrap()), u32::MAX);
    assert_eq!(i64::from_le_bytes(out[16..24].try_into().unwrap()), i64::MAX);
    assert_eq!(u64::from_le_bytes(out[24..32].try_into().unwrap()), u64::MAX);
}

#[test]
fn timestamps_are_taken_when_the_earlier_work_is_done() {
    let (mut c, spy) = spy_context();
    spy.wait_ms.store(30, Ordering::SeqCst);
    let ids = c.gen_queries(3).unwrap();
    // Each counter waits for the (30 ms) GPU first: the two counters are 30 ms apart, not the time between two calls.
    spy_pending(&spy);
    c.query_counter(ids[0], GL_TIMESTAMP).unwrap();
    spy_pending(&spy);
    c.query_counter(ids[1], GL_TIMESTAMP).unwrap();
    let (a, b) = (result(&mut c, ids[0]), result(&mut c, ids[1]));
    assert!(b >= a + 25_000_000, "span {} ns", b.saturating_sub(a));
    // A time elapsed query spans the busy GPU the same way: the start is taken when the earlier work is done, the end
    // when the work inside the query is.
    spy_pending(&spy);
    c.begin_query(GL_TIME_ELAPSED, 0, ids[2], "glBeginQuery").unwrap();
    spy_pending(&spy);
    c.end_query(GL_TIME_ELAPSED, 0, "glEndQuery").unwrap();
    let e = result(&mut c, ids[2]);
    assert!((25_000_000..2_000_000_000).contains(&e), "elapsed {e} ns");
}

#[test]
fn try_sync_mode_defers_the_stamp_to_the_completion_of_the_work() {
    let (mut c, spy) = spy_context();
    let ids = c.gen_queries(2).unwrap();
    spy_pending(&spy);
    let (counter, begin, end);
    {
        let _scope = gpu::try_sync();
        // The GPU is busy: the commands return at once, each registering a completion for the embedder.
        c.query_counter(ids[0], GL_TIMESTAMP).unwrap();
        counter = c.take_started_deferred();
        c.begin_query(GL_TIME_ELAPSED, 0, ids[1], "glBeginQuery").unwrap();
        begin = c.take_started_deferred();
        c.end_query(GL_TIME_ELAPSED, 0, "glEndQuery").unwrap();
        end = c.take_started_deferred();
    }
    assert!(counter != 0 && begin != 0 && end != 0);
    assert!(c.is_query(ids[0]) && !c.queries.objects.get(ids[0]).unwrap().available);
    assert!(!c.queries.objects.get(ids[1]).unwrap().available);
    assert!(c.complete_deferred(counter).is_none(), "the work is not done");
    // The work completes; the embedder finishes the completions in order.
    spy.done.store(true, Ordering::SeqCst);
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert!(c.complete_deferred(counter).is_some());
    assert!(c.queries.objects.get(ids[0]).unwrap().available);
    assert!(result(&mut c, ids[0]) > 1_600_000_000_000_000_000);
    assert!(c.complete_deferred(begin).is_some());
    assert!(c.complete_deferred(end).is_some());
    assert!(c.queries.objects.get(ids[1]).unwrap().available);
    let e = result(&mut c, ids[1]);
    assert!(e < 10_000_000_000, "elapsed {e} ns");
    // Work that is already done is stamped at once: nothing to defer.
    {
        let _scope = gpu::try_sync();
        c.query_counter(ids[0], GL_TIMESTAMP).unwrap();
        assert_eq!(c.take_started_deferred(), 0);
    }
    assert!(c.queries.objects.get(ids[0]).unwrap().available);
}

#[test]
fn a_restarted_query_ignores_the_completion_of_its_earlier_stamp() {
    let (mut c, spy) = spy_context();
    let q = c.gen_queries(1).unwrap()[0];
    spy_pending(&spy);
    let first;
    {
        let _scope = gpu::try_sync();
        c.query_counter(q, GL_TIMESTAMP).unwrap();
        first = c.take_started_deferred();
    }
    // The query takes another counter before the first completes.
    spy.done.store(true, Ordering::SeqCst);
    c.query_counter(q, GL_TIMESTAMP).unwrap();
    let second = result(&mut c, q);
    assert!(c.complete_deferred(first).is_some());
    assert_eq!(result(&mut c, q), second, "the stale completion changed nothing");
}

#[test]
fn query_buffer_no_wait_while_pending() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    spy_pending(&spy);
    spy.wait_mode.store(WAIT_WOULD_BLOCK, Ordering::SeqCst);
    run(&mut c, q, GL_TIME_ELAPSED, |_| {});
    spy.wait_mode.store(WAIT_COMPLETES, Ordering::SeqCst);
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_COPY_WRITE_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_COPY_WRITE_BUFFER), 8, Some(&[9; 8]), GL_STATIC_DRAW).unwrap();
    c.get_query_buffer_object(q, b, GL_QUERY_RESULT_NO_WAIT, 0, QueryBufferResultType::Unsigned64, "t").unwrap();
    let mut out = [0u8; 8];
    c.get_buffer_sub_data(BufRef::Named(b), 0, 8, Some(&mut out)).unwrap();
    assert_eq!(out, [9; 8]);
    c.get_query_buffer_object(q, b, GL_QUERY_RESULT, 0, QueryBufferResultType::Unsigned64, "t").unwrap();
    c.get_buffer_sub_data(BufRef::Named(b), 0, 8, Some(&mut out)).unwrap();
    assert_ne!(out, [9; 8]);
}

#[test]
fn conditional_render() {
    let (mut c, _) = test_context();
    let q = query(&mut c);
    assert_eq!(c.begin_conditional_render(q, GL_QUERY_WAIT).unwrap_err().code, GL_INVALID_VALUE);
    run(&mut c, q, GL_SAMPLES_PASSED, |_| {});
    assert_eq!(c.begin_conditional_render(q, GL_POINTS).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.begin_conditional_render(99, GL_QUERY_WAIT).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.end_conditional_render().unwrap_err().code, GL_INVALID_OPERATION);
    assert!(c.conditional_pass(), "no conditional render: draws are executed");
    c.begin_conditional_render(q, GL_QUERY_WAIT).unwrap();
    assert_eq!(c.begin_conditional_render(q, GL_QUERY_WAIT).unwrap_err().code, GL_INVALID_OPERATION);
    // Zero samples: the draw is skipped, or executed when inverted.
    assert!(!c.conditional_pass());
    c.end_conditional_render().unwrap();
    c.begin_conditional_render(q, GL_QUERY_NO_WAIT_INVERTED).unwrap();
    assert!(c.conditional_pass());
    c.end_conditional_render().unwrap();
    // Only occlusion, primitive and overflow queries.
    let t = query(&mut c);
    run(&mut c, t, GL_TIME_ELAPSED, |_| {});
    assert_eq!(c.begin_conditional_render(t, GL_QUERY_WAIT).unwrap_err().code, GL_INVALID_OPERATION);
    // Active queries and the wrong targets.
    let a = query(&mut c);
    c.begin_query(GL_PRIMITIVES_GENERATED, 0, a, "glBeginQuery").unwrap();
    assert_eq!(c.begin_conditional_render(a, GL_QUERY_WAIT).unwrap_err().code, GL_INVALID_OPERATION);
    c.end_query(GL_PRIMITIVES_GENERATED, 0, "glEndQuery").unwrap();
    let p = query(&mut c);
    run(&mut c, p, GL_PRIMITIVES_GENERATED, |c| c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap().cpu_count = 3);
    c.begin_conditional_render(p, GL_QUERY_BY_REGION_WAIT).unwrap();
    assert!(c.conditional_pass());
}

#[test]
fn deleting_queries_cleans_up() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    spy_pending(&spy);
    c.begin_query(GL_TIME_ELAPSED, 0, q, "glBeginQuery").unwrap();
    // An active query is deactivated by deletion.
    c.delete_queries(&[q]);
    assert!(c.queries.active_query(GL_TIME_ELAPSED).is_none());
    let q2 = query(&mut c);
    c.begin_query(GL_TIME_ELAPSED, 0, q2, "glBeginQuery").unwrap();
}

#[test]
fn amd_performance_monitor() {
    let (mut c, _) = test_context();
    assert_eq!(c.get_perf_monitor_groups(), vec![PERF_GROUP]);
    let (counters, max) = c.get_perf_monitor_counters(PERF_GROUP).unwrap();
    assert_eq!((counters, max), (vec![0, 1, 2], 3));
    assert_eq!(c.get_perf_monitor_counters(2).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_perf_monitor_group_string(PERF_GROUP).unwrap(), "Twilight");
    assert_eq!(c.get_perf_monitor_counter_string(PERF_GROUP, 1).unwrap(), "draw calls");
    assert_eq!(c.get_perf_monitor_counter_string(PERF_GROUP, 3).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_perf_monitor_counter_info(PERF_GROUP, 1, GL_COUNTER_TYPE_AMD).unwrap(), GL_UNSIGNED_INT.to_le_bytes());
    assert_eq!(c.get_perf_monitor_counter_info(PERF_GROUP, 0, GL_COUNTER_TYPE_AMD).unwrap(), GL_UNSIGNED_INT64_AMD.to_le_bytes());
    let range = c.get_perf_monitor_counter_info(PERF_GROUP, 0, GL_COUNTER_RANGE_AMD).unwrap();
    assert_eq!(range.len(), 16);
    assert_eq!(c.get_perf_monitor_counter_info(PERF_GROUP, 1, GL_COUNTER_RANGE_AMD).unwrap().len(), 8);
    assert_eq!(c.get_perf_monitor_counter_info(PERF_GROUP, 1, 0x1234).unwrap_err().code, GL_INVALID_ENUM);

    assert_eq!(c.gen_perf_monitors(-1).unwrap_err().code, GL_INVALID_VALUE);
    let m = c.gen_perf_monitors(1).unwrap()[0];
    assert_eq!(c.select_perf_monitor_counters(99, true, PERF_GROUP, &[0]).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.select_perf_monitor_counters(m, true, 5, &[0]).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.select_perf_monitor_counters(m, true, PERF_GROUP, &[7]).unwrap_err().code, GL_INVALID_VALUE);
    c.select_perf_monitor_counters(m, true, PERF_GROUP, &[2, 1]).unwrap();
    // No result yet.
    let avail = |c: &Context| u32::from_le_bytes(c.get_perf_monitor_counter_data(m, GL_PERFMON_RESULT_AVAILABLE_AMD, 4).unwrap().try_into().unwrap());
    assert_eq!(avail(&c), 0);
    assert_eq!(c.end_perf_monitor(m).unwrap_err().code, GL_INVALID_OPERATION);
    c.begin_perf_monitor(m).unwrap();
    assert_eq!(c.begin_perf_monitor(m).unwrap_err().code, GL_INVALID_OPERATION);
    c.perf_stats_mut().draws += 5;
    c.perf_stats_mut().dispatches += 2;
    c.end_perf_monitor(m).unwrap();
    assert_eq!(avail(&c), 1);
    // Counters in ascending order: group, counter, value.
    let size = u32::from_le_bytes(c.get_perf_monitor_counter_data(m, GL_PERFMON_RESULT_SIZE_AMD, 4).unwrap().try_into().unwrap());
    assert_eq!(size, 24);
    let d = c.get_perf_monitor_counter_data(m, GL_PERFMON_RESULT_AMD, 64).unwrap();
    let w: Vec<u32> = d.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(w, vec![PERF_GROUP, 1, 5, PERF_GROUP, 2, 2]);
    // Whole 32-bit values, at most data_size.
    assert_eq!(c.get_perf_monitor_counter_data(m, GL_PERFMON_RESULT_AMD, 10).unwrap().len(), 8);
    assert_eq!(c.get_perf_monitor_counter_data(m, 0x1234, 4).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_perf_monitor_counter_data(99, GL_PERFMON_RESULT_AMD, 4).unwrap_err().code, GL_INVALID_VALUE);
    // Changing the selection discards the result.
    c.select_perf_monitor_counters(m, false, PERF_GROUP, &[1]).unwrap();
    assert_eq!(avail(&c), 0);
    c.delete_perf_monitors(&[m]).unwrap();
    assert_eq!(c.delete_perf_monitors(&[m]).unwrap_err().code, GL_INVALID_VALUE);
    assert!(!c.perf_monitor_exists(m));
}

#[test]
fn intel_performance_query() {
    let (mut c, _) = test_context();
    assert_eq!(c.get_first_perf_query_id(), 1);
    assert_eq!(c.get_next_perf_query_id(1).unwrap(), 0);
    assert_eq!(c.get_next_perf_query_id(2).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_perf_query_id_by_name("Twilight").unwrap(), 1);
    assert_eq!(c.get_perf_query_id_by_name("other").unwrap_err().code, GL_INVALID_VALUE);
    let i = c.get_perf_query_info(1).unwrap();
    assert_eq!((i.name, i.data_size, i.no_counters, i.no_instances, i.caps_mask), ("Twilight", 16, 3, 0, 0));
    // Counters are numbered from 1 with 8-byte alignment for 64-bit ones: (0, 8), (8, 4), (12, 4).
    let infos: Vec<_> = (1..=3).map(|k| c.get_perf_counter_info(1, k).unwrap()).collect();
    assert_eq!(infos.iter().map(|i| (i.offset, i.data_size)).collect::<Vec<_>>(), vec![(0, 8), (8, 4), (12, 4)]);
    assert_eq!(infos[0].data_type, 0x94f9);
    assert_eq!(infos[1].data_type, 0x94f8);
    assert_eq!(c.get_perf_counter_info(1, 0).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_perf_counter_info(1, 4).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.create_perf_query(2).unwrap_err().code, GL_INVALID_VALUE);
    let h = c.create_perf_query(1).unwrap();
    assert_eq!(c.get_perf_query_info(1).unwrap().no_instances, 1);
    assert!(c.get_perf_query_data(h, 16).unwrap().is_empty());
    assert_eq!(c.end_perf_query(h).unwrap_err().code, GL_INVALID_OPERATION);
    c.begin_perf_query(h).unwrap();
    assert_eq!(c.begin_perf_query(h).unwrap_err().code, GL_INVALID_OPERATION);
    c.perf_stats_mut().draws += 4;
    c.perf_stats_mut().dispatches += 9;
    c.end_perf_query(h).unwrap();
    let d = c.get_perf_query_data(h, 16).unwrap();
    assert_eq!(d.len(), 16);
    assert_eq!(u32::from_le_bytes(d[8..12].try_into().unwrap()), 4);
    assert_eq!(u32::from_le_bytes(d[12..16].try_into().unwrap()), 9);
    assert_eq!(c.get_perf_query_data(h, 5).unwrap().len(), 5);
    assert_eq!(c.get_perf_query_data(77, 5).unwrap_err().code, GL_INVALID_VALUE);
    c.delete_perf_query(h).unwrap();
    assert_eq!(c.delete_perf_query(h).unwrap_err().code, GL_INVALID_VALUE);
}

/// GL 4.6 section 4.2: the two "any samples" targets share their objects; the query conditional rendering uses cannot be begun;
/// QUERY_RESULT_NO_WAIT writes nothing while the result is pending; a compatibility context's glQueryCounter takes unused names.
#[test]
fn spec_rules_of_section_4_2() {
    let (mut c, _) = test_context();
    let q = query(&mut c);
    run(&mut c, q, GL_ANY_SAMPLES_PASSED, |_| {});
    assert!(c.begin_query(GL_ANY_SAMPLES_PASSED_CONSERVATIVE, 0, q, "glBeginQuery").is_ok());
    c.end_query(GL_ANY_SAMPLES_PASSED_CONSERVATIVE, 0, "glEndQuery").unwrap();
    assert_eq!(c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap_err().code, GL_INVALID_OPERATION);

    let r = query(&mut c);
    run(&mut c, r, GL_SAMPLES_PASSED, |_| {});
    c.begin_conditional_render(r, GL_QUERY_WAIT).unwrap();
    assert_eq!(c.begin_query(GL_SAMPLES_PASSED, 0, r, "glBeginQuery").unwrap_err().code, GL_INVALID_OPERATION);
    c.end_conditional_render().unwrap();

    let (mut core, _) = test_context();
    assert_eq!(core.query_counter(77, GL_TIMESTAMP).unwrap_err().code, GL_INVALID_OPERATION);
    let (mut compat, _) = test_context_with(|a| a.profile = Profile::Compatibility);
    assert!(compat.query_counter(77, GL_TIMESTAMP).is_ok());
    assert!(compat.is_query(77));
}

#[test]
fn no_wait_writes_nothing_while_pending() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    spy_pending(&spy);
    run(&mut c, q, GL_TIME_ELAPSED, |_| {});
    if !available(&mut c, q) {
        assert_eq!(c.get_query_object_written(q, GL_QUERY_RESULT_NO_WAIT, "t").unwrap(), None);
    }
    assert!(c.get_query_object_written(q, GL_QUERY_RESULT_AVAILABLE, "t").unwrap().is_some());
}

/// Conditional rendering on an occlusion query whose result is still on its way, on a host that cannot block (the browser):
/// the rendering commands are predicated on the GPU (neither discarded nor drawn unconditionally), and nothing waits.
#[test]
fn conditional_render_predicates_on_the_gpu_without_waiting() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap();
    c.occlusion_slot(q, 3);
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    spy_pending(&spy);
    spy.wait_mode.store(WAIT_WOULD_BLOCK, Ordering::SeqCst);
    let (finished, active) = c.occlusion_waiting();
    let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 32 });
    let resolve = c.adapter.create_buffer(&gpu::BufferDesc { label: "resolve", size: 64, usage: gpu::buffer_usage::STORAGE });
    c.occlusion_register_buffer(rb, Some(resolve), finished, active);
    assert_eq!(c.condition_known(q), super::conditional::CondKnown::Gpu);
    c.begin_conditional_render(q, GL_QUERY_WAIT).unwrap();
    // The hook arms the gate (the command runs, predicated) and records the predicate from the resolve buffer once.
    let (r, armed) = c.with_gate_scope(|c| (c.conditional_render_discards(), c.stream.gate_armed()));
    assert!(!r);
    let g = armed.expect("the command is predicated on the GPU");
    assert!(g.draws && !g.dispatches);
    assert!(c.stream.gate_armed().is_none(), "the scope disarms the gate");
    let pred = c.queries.cond_pred.unwrap();
    assert_eq!(g.pred, pred);
    let (_, armed) = c.with_gate_scope(|c| (c.conditional_dispatch_discards(), c.stream.gate_armed()));
    let d = armed.unwrap();
    assert!(d.dispatches && !d.draws && d.pred == pred, "one predicate per block");
    assert!(spy.waited.lock().unwrap().is_empty(), "nothing waited");
    c.stream.flush();
    let cmds: Vec<gpu::Command> = spy.inner.submitted().into_iter().flat_map(|l| l.commands).collect();
    let steps = cmds.iter().filter(|c| matches!(c, gpu::Command::SetComputePipeline(p) if *p == g.pipelines.predicate)).count();
    assert_eq!(steps, 1);
    // The query's own result is untouched: it arrives with its readback.
    *spy.readback_bytes.lock().unwrap() = Some([0u64, 0, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect());
    spy.done.store(true, Ordering::SeqCst);
    assert_eq!(c.condition_known(q), super::conditional::CondKnown::Value(false));
    // Known on the CPU now: decided there (zero samples: discarded; the gate is not armed).
    let (r, armed) = c.with_gate_scope(|c| (c.conditional_render_discards(), c.stream.gate_armed()));
    assert!(r && armed.is_none());
    c.end_conditional_render().unwrap();
    assert!(c.queries.cond_pred.is_none());
    c.begin_conditional_render(q, GL_QUERY_NO_WAIT_INVERTED).unwrap();
    assert!(!c.conditional_render_discards());
}

/// A predicated command under an active counting query: its CPU count is added on the GPU instead, times the predicate (a
/// read of the predicate word scaled by the count), so the query counts it only if the command ran.
#[test]
fn conditional_render_moves_counts_of_predicated_commands_to_the_gpu() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap();
    c.occlusion_slot(q, 0);
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    spy_pending(&spy);
    spy.wait_mode.store(WAIT_WOULD_BLOCK, Ordering::SeqCst);
    let (finished, active) = c.occlusion_waiting();
    let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 8 });
    c.occlusion_register_buffer(rb, Some(gpu::BufferId(5)), finished, active);
    let p = query(&mut c);
    c.begin_query(GL_PRIMITIVES_GENERATED, 0, p, "glBeginQuery").unwrap();
    assert!(c.gate_allowed());
    c.begin_conditional_render(q, GL_QUERY_WAIT).unwrap();
    // The "draw": predicated, and it counts 7 primitives on the CPU.
    let armed = c.with_gate_scope(|c| {
        assert!(!c.conditional_render_discards());
        c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap().cpu_count += 7;
        c.stream.gate_armed()
    });
    assert!(armed.is_some());
    assert_eq!(c.queries.objects.get(p).unwrap().cpu_count, 0, "moved to the GPU");
    assert!(c.query_reads_pending(p));
    c.end_conditional_render().unwrap();
}

/// A query counted in two submissions waits for both reads, whatever order a poll reports them done in: the remote adapter
/// reports a readback done once its GPU process published it, and a wait for the newest read says nothing of the earlier one
/// (occlusion_query_meta_save under load: the first read was not applied yet, the result was taken as 0).
#[test]
fn an_occlusion_result_waits_for_every_read_of_the_query() {
    let (mut c, spy) = spy_context();
    let q = query(&mut c);
    spy_pending(&spy);
    spy.per_future.store(true, Ordering::SeqCst);
    *spy.readback_bytes.lock().unwrap() = Some(64u64.to_le_bytes().to_vec());
    c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap();
    c.occlusion_slot(q, 0);
    // A submit while the query is active (a clear drawn between its draws), then the slot of its second draw.
    submit_occlusion(&mut c, 8);
    c.occlusion_slot(q, 0);
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    submit_occlusion(&mut c, 8);
    assert_eq!(c.queries.occ_reads.len(), 2);
    assert!(!available(&mut c, q));
    assert_eq!(result(&mut c, q), 128);
    assert!(c.queries.occ_reads.is_empty());
}

/// Availability is reported in issue order whatever completes a result: here a query whose count comes from a readback (the
/// GPU-counted primitives of a geometry stage) and a later one known at once (GL 4.6 section 4.2.1: "if any query object returns
/// a result available of TRUE, all queries of the same type issued prior to that query must also return TRUE").
#[test]
fn availability_follows_issue_order_across_result_kinds() {
    let (mut c, spy) = spy_context();
    let (a, b) = (query(&mut c), query(&mut c));
    spy_pending(&spy);
    spy.per_future.store(true, Ordering::SeqCst);
    *spy.readback_bytes.lock().unwrap() = Some(3u32.to_le_bytes().to_vec());
    run(&mut c, a, GL_PRIMITIVES_GENERATED, |c| {
        let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 4 });
        c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap().gpu_reads.push(GpuRead { readback: rb, scale: 1 });
    });
    run(&mut c, b, GL_PRIMITIVES_GENERATED, |c| c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap().cpu_count += 2);
    // b's own result is known, a's is not: neither is reported available, nor is b's result handed out without waiting.
    assert!(!available(&mut c, b));
    assert_eq!(c.get_query_object_written(b, GL_QUERY_RESULT_NO_WAIT, "t").unwrap(), None);
    assert!(!available(&mut c, a));
    // Waiting for b's result waits for a's: both are available after it.
    assert_eq!(result(&mut c, b), 2);
    assert!(available(&mut c, a));
    assert_eq!(result(&mut c, a), 3);
    // A query of another type is not held back.
    let (t, o) = (query(&mut c), query(&mut c));
    spy_pending(&spy);
    run(&mut c, t, GL_PRIMITIVES_GENERATED, |c| {
        let rb = c.adapter.readback(&gpu::ReadSource::Buffer { buffer: gpu::BufferId(1), offset: 0, size: 4 });
        c.active_query_mut(GL_PRIMITIVES_GENERATED).unwrap().gpu_reads.push(GpuRead { readback: rb, scale: 1 });
    });
    run(&mut c, o, GL_SAMPLES_PASSED, |_| {});
    assert!(available(&mut c, o));
    assert!(!available(&mut c, t));
    // A query restarted (or deleted) before its result was read no longer holds the later ones back.
    let u = query(&mut c);
    run(&mut c, u, GL_PRIMITIVES_GENERATED, |_| {});
    assert!(!available(&mut c, u));
    c.delete_queries(&[t]);
    assert!(available(&mut c, u));
}
