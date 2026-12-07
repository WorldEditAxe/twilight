//! `VK_TWILIGHT_EXEC_TIMES=1`: the time the draws of the submissions spend in each step of `Exec::draw_once_stages`, printed on
//! stderr every 5 s (a diagnostic of the CPU cost of a draw; off, a lap is one check of a flag).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub(super) const STEPS: [&str; 17] = [
    "pipeline variants",
    "draw words",
    "descriptor buffers, heaps, texel buffers",
    "buffer scope",
    "image feedback, scaled ints, depth decodes, pooled textures",
    "peers, storage image mirrors, device addresses",
    "vertex layout and decoding",
    "stage passes, pass resume",
    "pulled vertex stage",
    "unfilterable mask",
    "draw specs",
    "depth ranges, multisample records",
    "per-target snapshots and state",
    "viewport and scissor",
    "bind groups",
    "vertex and index buffers",
    "pipeline variant and draw commands",
];

static TIMES: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];

/// The kinds of recorded commands the time of `Exec::run` is counted by (with the submissions in parts, last).
pub(super) const KINDS: [&str; 12] = [
    "draws", "bind pipeline", "bind descriptor sets", "push constants", "vertex and index buffers", "render passes", "dynamic state",
    "dispatches", "transfers", "barriers and queries", "other", "submissions in parts",
];
static KIND_TIMES: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static KIND_COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// The start of a timed command or flush: `None` when the times are off.
pub(super) fn start() -> Option<Instant> {
    on().then(Instant::now)
}

/// Counts the time since `at` (from [`start`]) for command kind `kind`.
pub(super) fn command(kind: usize, at: Option<Instant>) {
    if let Some(at) = at {
        KIND_TIMES[kind].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
        KIND_COUNTS[kind].fetch_add(1, Ordering::Relaxed);
    }
}
static DRAWS: AtomicU64 = AtomicU64::new(0);
/// Arena bytes the state records took, and the arena bytes and number of the submissions (`VK_TWILIGHT_EXEC_TIMES`).
pub(crate) static ARENA_STATE: AtomicU64 = AtomicU64::new(0);
static ARENA_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static SUBMITS: AtomicU64 = AtomicU64::new(0);

/// Counts the arena bytes of the submission `stream` is about to make.
pub(crate) fn note_submit(stream: &gpu::CommandStream) {
    if on() {
        ARENA_SUBMITTED.fetch_add((gpu::ARENA_SIZE - stream.arena_remaining()) as u64, Ordering::Relaxed);
        SUBMITS.fetch_add(1, Ordering::Relaxed);
    }
}
static LAST: Mutex<Option<Instant>> = Mutex::new(None);

/// What became of the state records and draw blocks of the draws (`Exec::place_state`): counts, and the arena bytes written.
pub(crate) const RECORDS_WRITTEN: usize = 0;
pub(crate) const LAST_HITS: usize = 1;
pub(crate) const RECENT_HITS: usize = 2;
pub(crate) const DRAWS_WRITTEN: usize = 3;
pub(crate) const DRAW_HITS: usize = 4;
const STATE_KINDS: [&str; 5] = ["records written", "same as the last", "found among the recent", "draw blocks written", "draw blocks same as the last"];
static STATE_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static STATE_BYTES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Counts a state record or draw block of kind `kind` (`bytes`: the arena bytes it took).
pub(crate) fn note_state(kind: usize, bytes: u64) {
    STATE_COUNTS[kind].fetch_add(1, Ordering::Relaxed);
    STATE_BYTES[kind].fetch_add(bytes, Ordering::Relaxed);
}

/// The parts of a state record (`vk_shader`'s offsets), the bytes from each start to the next.
fn record_parts() -> [(&'static str, usize); 22] {
    use vk_shader::*;
    [
        ("push constants", 0),
        ("y flip", Y_FLIP_OFFSET as usize),
        ("draw parameters", Y_FLIP_OFFSET as usize + 4),
        ("viewport transform", VIEWPORT_XFORM_OFFSET as usize),
        ("layer/viewport", TARGET_OFFSET as usize),
        ("line width/fragment flags", LINE_WIDTH_OFFSET as usize),
        ("viewport size", VIEWPORT_SIZE_OFFSET as usize),
        ("line stipple", LINE_STIPPLE_OFFSET as usize),
        ("depth bias", DEPTH_BIAS_OFFSET as usize),
        ("sample position", SAMPLE_POSITION_OFFSET as usize),
        ("fence/depth min", SAMPLE_POSITION_OFFSET as usize + 8),
        ("dispatch", DISPATCH_BASE_OFFSET as usize),
        ("clock", CLOCK_OFFSET as usize),
        ("depth store", DEPTH_STORE_OFFSET as usize),
        ("attachment reads", DST_OFFSET as usize),
        ("discard rectangles", DISCARD_OFFSET as usize),
        ("shading rate/density/heaps", FSR_OFFSET as usize),
        ("conservative", CONSERVATIVE_OFFSET as usize),
        ("multisample", MS_OFFSET as usize),
        ("nv viewport", NV_OFFSET as usize),
        ("descriptor records", STATE_BYTES as usize),
        ("(end)", usize::MAX),
    ]
}
static PART_WRITES: [AtomicU64; 21] = [const { AtomicU64::new(0) }; 21];
static PART_BYTES: [AtomicU64; 21] = [const { AtomicU64::new(0) }; 21];
static COMPARED: AtomicU64 = AtomicU64::new(0);

/// Counts the parts of the state record `data` that differ from those of the record written before it, `prev` (when it is as long:
/// the records of other pipelines are other lengths, mostly).
pub(crate) fn note_changes(prev: Option<&[u8]>, data: &[u8]) {
    let Some(prev) = prev.filter(|p| p.len() == data.len()) else { return };
    COMPARED.fetch_add(1, Ordering::Relaxed);
    let parts = record_parts();
    for (i, w) in parts.windows(2).enumerate() {
        let (start, end) = (w[0].1.min(data.len()), w[1].1.min(data.len()));
        let differ = prev[start..end].iter().zip(&data[start..end]).filter(|(a, b)| a != b).count() as u64;
        if differ > 0 {
            PART_WRITES[i].fetch_add(1, Ordering::Relaxed);
            PART_BYTES[i].fetch_add(differ, Ordering::Relaxed);
        }
    }
}

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VK_TWILIGHT_EXEC_TIMES").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// The laps of one draw: [`Laps::lap`] after each step; the time after the last lap goes to the last step.
pub(super) struct Laps {
    at: Option<Instant>,
}

impl Laps {
    pub(super) fn start() -> Laps {
        Laps { at: on().then(Instant::now) }
    }

    pub(super) fn lap(&mut self, step: usize) {
        if let Some(at) = self.at {
            let now = Instant::now();
            TIMES[step].fetch_add((now - at).as_nanos() as u64, Ordering::Relaxed);
            self.at = Some(now);
        }
    }
}

impl Drop for Laps {
    fn drop(&mut self) {
        if self.at.is_none() {
            return;
        }
        self.lap(STEPS.len() - 1);
        DRAWS.fetch_add(1, Ordering::Relaxed);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let start = *last.get_or_insert(now);
        if now.duration_since(start).as_secs() < 5 {
            return;
        }
        *last = Some(now);
        let draws = DRAWS.swap(0, Ordering::Relaxed).max(1);
        let mut line = format!("Twilight: draw steps over {draws} draws (ns per draw):");
        for (i, name) in STEPS.iter().enumerate() {
            line.push_str(&format!(" {name} {};", TIMES[i].swap(0, Ordering::Relaxed) / draws));
        }
        eprintln!("{line}");
        use crate::descriptor::{GROUPS_CACHED, GROUPS_MADE, GROUPS_SCOPED};
        eprintln!(
            "Twilight: bind groups: {} cached, {} made, {} for one submission",
            GROUPS_CACHED.swap(0, Ordering::Relaxed),
            GROUPS_MADE.swap(0, Ordering::Relaxed),
            GROUPS_SCOPED.swap(0, Ordering::Relaxed)
        );
        let mut line = String::from("Twilight: recorded commands (count, ms per 5 s):");
        for (i, name) in KINDS.iter().enumerate() {
            let (n, t) = (KIND_COUNTS[i].swap(0, Ordering::Relaxed), KIND_TIMES[i].swap(0, Ordering::Relaxed));
            if n > 0 {
                line.push_str(&format!(" {name} {n} {};", t / 1_000_000));
            }
        }
        eprintln!("{line}");
        eprintln!(
            "Twilight: arena: {} submissions, {} MB, of them {} MB state records",
            SUBMITS.swap(0, Ordering::Relaxed),
            ARENA_SUBMITTED.swap(0, Ordering::Relaxed) >> 20,
            ARENA_STATE.swap(0, Ordering::Relaxed) >> 20
        );
        let mut line = String::from("Twilight: state records and draw blocks (count, arena KB):");
        for (i, name) in STATE_KINDS.iter().enumerate() {
            line.push_str(&format!(" {name} {} {};", STATE_COUNTS[i].swap(0, Ordering::Relaxed), STATE_BYTES[i].swap(0, Ordering::Relaxed) >> 10));
        }
        eprintln!("{line}");
        let mut line = format!("Twilight: parts of the records written that differ from the record before ({} compared; records, bytes):", COMPARED.swap(0, Ordering::Relaxed));
        for (i, (name, _)) in record_parts().iter().take(21).enumerate() {
            let (n, b) = (PART_WRITES[i].swap(0, Ordering::Relaxed), PART_BYTES[i].swap(0, Ordering::Relaxed));
            if n > 0 {
                line.push_str(&format!(" {name} {n} {b};"));
            }
        }
        eprintln!("{line}");
        eprintln!(
            "Twilight: mapped memory compared {} MB (of the ranges the commands name), {} MB of it changed",
            crate::memory::HOST_COMPARED.swap(0, Ordering::Relaxed) >> 20,
            crate::memory::HOST_CHANGED.swap(0, Ordering::Relaxed) >> 20
        );
        eprintln!(
            "Twilight: GPU process asked: fence polls {}, fence waits {}, present polls {}",
            crate::sync::FENCE_POLLS.swap(0, Ordering::Relaxed),
            crate::sync::FENCE_WAITS.swap(0, Ordering::Relaxed),
            crate::wsi::PRESENT_POLLS.swap(0, Ordering::Relaxed)
        );
        eprintln!("{}", super::template::stats_line());
        eprintln!("{}", super::pulled::robust_line());
        eprintln!("{}", super::native_ms::stats_line());
    }
}
