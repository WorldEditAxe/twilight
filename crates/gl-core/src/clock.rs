//! The clock behind `GL_TIME_ELAPSED` / `GL_TIMESTAMP` queries and the performance monitors: the TS engine uses
//! CPU time (`performance.now()`, `performance.timeOrigin`), as WebGPU timestamps are not portable.

/// Nanoseconds since the Unix epoch (wall clock); queries take differences of it, `GL_TIMESTAMP` reports it.
#[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
pub(crate) fn now_ns() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos().min(u128::from(u64::MAX)) as u64)
}

/// `wasm32-unknown-unknown` has no clock in `std`: the platform layer registers one ([`set_clock`], the browser's
/// `performance.timeOrigin + performance.now()` through an import of platform-web); until it does (and in tests), a
/// logical clock that advances 1 microsecond per reading keeps results monotonic.
#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
pub(crate) fn now_ns() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LOGICAL: AtomicU64 = AtomicU64::new(1_700_000_000_000_000_000);
    match CLOCK.get() {
        Some(f) => {
            // Never goes backwards even if the platform clock is coarse.
            static LAST: AtomicU64 = AtomicU64::new(0);
            let v = f();
            LAST.fetch_max(v, Ordering::Relaxed).max(v)
        }
        None => LOGICAL.fetch_add(1000, Ordering::Relaxed),
    }
}

/// The platform clock: nanoseconds since the Unix epoch.
#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
static CLOCK: std::sync::OnceLock<fn() -> u64> = std::sync::OnceLock::new();

/// Registers the platform clock used on wasm32 (the browser's `performance.now()`): nanoseconds since the Unix epoch.
#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
pub fn set_clock(f: fn() -> u64) {
    let _ = CLOCK.set(f);
    // (The command stream times its submit interval with it too.)
    gpu::set_clock(f);
}
