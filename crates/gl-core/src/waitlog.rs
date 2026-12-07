//! `TWILIGHT_WAIT_LOG=1`: the time the context waits for the GPU at each place that waits (fences, queries, readbacks, copy-backs,
//! `glFinish`), printed on stderr every 5 s next to `gpu-remote`'s totals by request: which GL command keeps the CPU from running
//! ahead of the GPU.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const SITES: [&str; 6] = ["copy-back of persistent mappings", "glFinish", "query result", "query results (several)", "readback", "glClientWaitSync"];

static COUNT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static NS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static LAST: Mutex<Option<Instant>> = Mutex::new(None);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_WAIT_LOG").is_some_and(|v| v != "0"))
}

/// The wait `f` of site `site` (an index of `SITES`), timed when the log is on.
pub(crate) fn timed<T>(site: usize, f: impl FnOnce() -> T) -> T {
    if !on() {
        return f();
    }
    let at = Instant::now();
    let r = f();
    COUNT[site].fetch_add(1, Ordering::Relaxed);
    NS[site].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if now.duration_since(*last.get_or_insert(now)).as_secs() >= 5 {
        *last = Some(now);
        let mut line = String::from("Twilight: GL waits in the last 5 s:");
        for (i, name) in SITES.iter().enumerate() {
            let (n, ns) = (COUNT[i].swap(0, Ordering::Relaxed), NS[i].swap(0, Ordering::Relaxed));
            if n > 0 {
                line.push_str(&format!(" {name} {n}x {:.1} ms |", ns as f64 / 1e6));
            }
        }
        eprintln!("{line}");
    }
    r
}
