//! The engine's clocks and sleep. Native: `std::time::Instant`, `SystemTime` and `std::thread::sleep`, unchanged. The browser
//! build (wasm32-unknown-unknown, where all three panic): the clock the platform registers with `gpu::set_clock` (the page's
//! `performance.timeOrigin + performance.now()`) and the sleeper it registers with `gpu::set_sleeper` (a JSPI-suspending
//! import: the page's event loop runs while the engine waits).

use std::time::Duration;

#[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
pub use std::time::Instant;

/// A point on the platform's monotonic clock, in nanoseconds (the browser build's `Instant`).
#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Instant(u64);

#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
impl Instant {
    pub fn now() -> Instant {
        Instant(gpu::now_us().unwrap_or(0).saturating_mul(1000))
    }

    pub fn checked_add(self, d: Duration) -> Option<Instant> {
        u64::try_from(d.as_nanos()).ok().and_then(|n| self.0.checked_add(n)).map(Instant)
    }

    pub fn saturating_duration_since(self, earlier: Instant) -> Duration {
        Duration::from_nanos(self.0.saturating_sub(earlier.0))
    }

    pub fn duration_since(self, earlier: Instant) -> Duration {
        self.saturating_duration_since(earlier)
    }

    pub fn elapsed(self) -> Duration {
        Instant::now().saturating_duration_since(self)
    }
}

#[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
impl std::ops::Add<Duration> for Instant {
    type Output = Instant;

    fn add(self, d: Duration) -> Instant {
        self.checked_add(d).expect("overflow when adding a duration to an instant")
    }
}

/// The host's real-time clock in nanoseconds since the Unix epoch (the browser's clock is epoch based too).
pub fn realtime_ns() -> u64 {
    #[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
    return std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    #[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
    return gpu::now_us().unwrap_or(0).saturating_mul(1000);
}

/// Sleeps the calling thread for `d` (the browser build: suspends on the platform's sleeper).
pub fn sleep(d: Duration) {
    #[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
    std::thread::sleep(d);
    #[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
    gpu::sleep(d);
}
