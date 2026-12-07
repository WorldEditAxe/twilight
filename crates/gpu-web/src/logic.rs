//! The pure bookkeeping of the adapter (no imports): id allocation, readback records, wait mapping.

use std::collections::HashMap;

use gpu::{FutureId, ReadbackId, WaitResult};

/// Object kinds of the `create` / `release` imports.
pub mod kind {
    pub const BUFFER: u32 = 1;
    pub const TEXTURE: u32 = 2;
    pub const TEXTURE_VIEW: u32 = 3;
    pub const SAMPLER: u32 = 4;
    pub const SHADER_MODULE: u32 = 5;
    pub const BIND_GROUP_LAYOUT: u32 = 6;
    pub const PIPELINE_LAYOUT: u32 = 7;
    pub const RENDER_PIPELINE: u32 = 8;
    pub const COMPUTE_PIPELINE: u32 = 9;
    pub const BIND_GROUP: u32 = 10;
    pub const QUERY_SET: u32 = 11;
    /// Number of kinds (ids are allocated per kind).
    pub const COUNT: usize = 11;
}

/// Counters starting at 1: one per object kind, plus futures, readbacks, surfaces and submissions.
#[derive(Default, Debug)]
pub struct Ids {
    kinds: [u32; kind::COUNT],
    future: u32,
    readback: u32,
    surface: u32,
    submission: u64,
}

impl Ids {
    /// The next id of an object `kind` (1-based, see [`kind`]).
    pub fn object(&mut self, kind: u32) -> u32 {
        let c = &mut self.kinds[kind as usize - 1];
        *c += 1;
        *c
    }

    pub fn future(&mut self) -> u32 {
        self.future += 1;
        self.future
    }

    pub fn readback(&mut self) -> u32 {
        self.readback += 1;
        self.readback
    }

    pub fn surface(&mut self) -> u32 {
        self.surface += 1;
        self.surface
    }

    pub fn submission(&mut self) -> u64 {
        self.submission += 1;
        self.submission
    }
}

/// A readback in flight, as kept by Rust (the data stays in JS until taken).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ReadbackRecord {
    pub future: FutureId,
    pub size: u64,
}

/// What `take_readback` does with a record after asking the host for the data.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TakeOutcome {
    /// The data was copied: forget the record and its future.
    Done,
    /// Not complete yet: keep the record.
    Pending,
    /// The map failed (or the id is unknown): forget the record and its future.
    Failed,
}

/// Maps the future state seen after `readback_take` returned 0 (and the result of the take) to an outcome.
pub fn take_outcome(taken: bool, future_state: i32) -> TakeOutcome {
    match (taken, future_state) {
        (true, _) => TakeOutcome::Done,
        (false, 0) => TakeOutcome::Pending,
        (false, _) => TakeOutcome::Failed,
    }
}

/// The readbacks in flight.
#[derive(Default, Debug)]
pub struct Readbacks {
    map: HashMap<u32, ReadbackRecord>,
}

impl Readbacks {
    pub fn insert(&mut self, id: ReadbackId, future: FutureId, size: u64) {
        self.map.insert(id.0, ReadbackRecord { future, size });
    }

    pub fn get(&self, id: ReadbackId) -> Option<ReadbackRecord> {
        self.map.get(&id.0).copied()
    }

    pub fn remove(&mut self, id: ReadbackId) -> Option<ReadbackRecord> {
        self.map.remove(&id.0)
    }
}

/// Nanoseconds to the milliseconds of the `wait` import (`u64::MAX`: no timeout).
pub fn timeout_ms(timeout_ns: u64) -> f64 {
    if timeout_ns == u64::MAX {
        f64::INFINITY
    } else {
        timeout_ns as f64 / 1e6
    }
}

/// The result code of the `wait` import.
pub fn wait_result(code: i32) -> WaitResult {
    match code {
        0 => WaitResult::Completed,
        1 => WaitResult::TimedOut,
        3 => WaitResult::Lost,
        _ => WaitResult::WouldBlock,
    }
}

/// What `wait` does.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum WaitPlan {
    /// Return this without calling the `wait` import.
    Return(WaitResult),
    /// Call the import with this timeout in milliseconds.
    Call(f64),
}

/// Decides `wait` from the context: in try-sync mode or outside a blocking scope the host cannot suspend, so the future's state
/// answers (`future_state`: 0 pending, 1 completed, 2 failed or unknown, which also ends the wait).
pub fn plan_wait(try_sync: bool, blocking_allowed: bool, future_state: impl FnOnce() -> i32, device_lost: impl FnOnce() -> bool, timeout_ns: u64) -> WaitPlan {
    // In try-sync mode (and outside blocking scopes) the host must not suspend: the future's state answers.
    if blocking_allowed && !try_sync {
        return WaitPlan::Call(timeout_ms(timeout_ns));
    }
    match future_state() {
        0 if device_lost() => WaitPlan::Return(WaitResult::Lost),
        0 => WaitPlan::Return(WaitResult::WouldBlock),
        _ => WaitPlan::Return(WaitResult::Completed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_count_per_kind_from_one() {
        let mut ids = Ids::default();
        assert_eq!(ids.object(kind::BUFFER), 1);
        assert_eq!(ids.object(kind::BUFFER), 2);
        assert_eq!(ids.object(kind::BIND_GROUP), 1);
        assert_eq!(ids.object(kind::TEXTURE), 1);
        assert_eq!((ids.future(), ids.future(), ids.readback(), ids.surface()), (1, 2, 1, 1));
        assert_eq!((ids.submission(), ids.submission()), (1, 2));
    }

    #[test]
    fn readback_records() {
        let mut r = Readbacks::default();
        r.insert(ReadbackId(3), FutureId(7), 1024);
        assert_eq!(r.get(ReadbackId(3)), Some(ReadbackRecord { future: FutureId(7), size: 1024 }));
        assert_eq!(r.get(ReadbackId(4)), None);
        assert!(r.remove(ReadbackId(3)).is_some());
        assert!(r.remove(ReadbackId(3)).is_none());
    }

    #[test]
    fn take_outcomes() {
        assert_eq!(take_outcome(true, 1), TakeOutcome::Done);
        assert_eq!(take_outcome(false, 0), TakeOutcome::Pending);
        assert_eq!(take_outcome(false, 1), TakeOutcome::Failed);
        assert_eq!(take_outcome(false, 2), TakeOutcome::Failed);
    }

    #[test]
    fn timeouts_and_codes() {
        assert_eq!(timeout_ms(u64::MAX), f64::INFINITY);
        assert_eq!(timeout_ms(2_500_000), 2.5);
        assert_eq!(timeout_ms(0), 0.0);
        assert_eq!(wait_result(0), WaitResult::Completed);
        assert_eq!(wait_result(1), WaitResult::TimedOut);
        assert_eq!(wait_result(2), WaitResult::WouldBlock);
        assert_eq!(wait_result(3), WaitResult::Lost);
    }

    #[test]
    fn wait_plans() {
        let never = || -> i32 { panic!("state not needed") };
        assert_eq!(plan_wait(false, true, never, || false, u64::MAX), WaitPlan::Call(f64::INFINITY));
        assert_eq!(plan_wait(false, true, never, || false, 1_000_000), WaitPlan::Call(1.0));
        assert_eq!(plan_wait(false, false, || 1, || false, 5), WaitPlan::Return(WaitResult::Completed));
        assert_eq!(plan_wait(false, false, || 2, || false, 5), WaitPlan::Return(WaitResult::Completed));
        assert_eq!(plan_wait(false, false, || 0, || false, 5), WaitPlan::Return(WaitResult::WouldBlock));
        assert_eq!(plan_wait(false, false, || 0, || true, 5), WaitPlan::Return(WaitResult::Lost));
        // Try-sync: never calls the import, even inside a blocking scope.
        assert_eq!(plan_wait(true, true, || 0, || false, 5), WaitPlan::Return(WaitResult::WouldBlock));
        assert_eq!(plan_wait(true, true, || 1, || false, 5), WaitPlan::Return(WaitResult::Completed));
    }
}
