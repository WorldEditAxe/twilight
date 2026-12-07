//! `VK_TWILIGHT_API_TIME=1`: how often the application calls the entry points that wait for the GPU or hand work to it, and
//! how long it spends in them, printed to stderr (cumulative) every 200 presents. In the browser, where there is no
//! environment, a page turns the counting on by reading the counts ([`totals`], the export `twilight_vk_api_time`): how much of
//! a frame a program spends waiting for the GPU inside these calls, which a page cannot time itself (they suspend the
//! program's stack inside Twilight).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::clock::Instant;

pub const SUBMIT: usize = 0;
pub const PRESENT: usize = 1;
pub const ACQUIRE: usize = 2;
pub const WAIT_FENCES: usize = 3;
pub const FENCE_STATUS: usize = 4;
pub const RESET_FENCES: usize = 5;
pub const WAIT_IDLE: usize = 6;
pub const WAIT_PRESENT: usize = 7;
pub const WAIT_SEMAPHORES: usize = 8;
pub const QUERY_RESULTS: usize = 9;
/// The number of entries counted.
pub const ENTRIES: usize = 10;

pub const NAMES: [&str; ENTRIES] =
    ["submit", "present", "acquire", "wait_for_fences", "fence_status", "reset_fences", "wait_idle", "wait_for_present", "wait_semaphores", "query_results"];
static CALLS: [AtomicU64; ENTRIES] = [const { AtomicU64::new(0) }; ENTRIES];
static NANOS: [AtomicU64; ENTRIES] = [const { AtomicU64::new(0) }; ENTRIES];
/// Counting asked for by a reader of [`totals`].
static ASKED: AtomicBool = AtomicBool::new(false);

fn enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    ASKED.load(Ordering::Relaxed) || *ENV.get_or_init(|| std::env::var_os("VK_TWILIGHT_API_TIME").is_some_and(|v| !v.is_empty()))
}

/// The calls of each entry ([`NAMES`]) and the nanoseconds spent in them since the counting began, which the first call of this
/// begins (it counts from then on: a reader takes differences).
pub fn totals() -> [(u64, u64); ENTRIES] {
    ASKED.store(true, Ordering::Relaxed);
    std::array::from_fn(|i| (CALLS[i].load(Ordering::Relaxed), NANOS[i].load(Ordering::Relaxed)))
}

/// Times the entry point from here to the end of the scope.
pub struct Timer(Option<(usize, Instant)>);

pub fn time(entry: usize) -> Timer {
    Timer(enabled().then(|| (entry, Instant::now())))
}

impl Drop for Timer {
    fn drop(&mut self) {
        let Some((entry, start)) = self.0 else { return };
        NANOS[entry].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let calls = CALLS[entry].fetch_add(1, Ordering::Relaxed) + 1;
        if entry == PRESENT && calls % 200 == 0 && !ASKED.load(Ordering::Relaxed) {
            report();
        }
    }
}

fn report() {
    let mut line = String::from("vk-core api time:");
    for (i, name) in NAMES.iter().enumerate() {
        let (calls, nanos) = (CALLS[i].load(Ordering::Relaxed), NANOS[i].load(Ordering::Relaxed));
        if calls > 0 {
            line.push_str(&format!(" {name}={calls}x/{:.1}ms", nanos as f64 / 1e6));
        }
    }
    eprintln!("{line}");
}
