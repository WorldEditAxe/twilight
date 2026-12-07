//! `TWILIGHT_PROFILE=<prefix>`: a sampling profiler that needs no external tools (no `perf`, no `ptrace`: both are off on
//! the workstation).
//!
//! When the variable is set, the first [`start`] of a process (a command stream is created: the game's process for OpenGL and
//! Vulkan; the GPU process `twilight-gpu` calls it too) installs a `SIGPROF` handler and a CPU-time interval timer
//! (`TWILIGHT_PROFILE_HZ`, default 500 samples per second of process CPU time). The kernel may deliver a sample to a thread that
//! is asleep, so each sample is weighted by the CPU time its thread used since the thread's previous sample, and a thread that
//! used none is not recorded. The handler unwinds the interrupted thread with `backtrace` and appends the sample to
//! `<prefix>.<pid>.prof` (while the file named by `TWILIGHT_PROFILE_GATE` exists, when that is set: the benchmark probes create it
//! for the measured frames, so the start-up of the program is not in the profile) with a single `write` (a process that ends with `_exit` loses nothing): little-endian `u64`s of
//! `thread id << 32 | frames`, the weight in nanoseconds, then the return addresses. A helper thread copies `/proc/self/maps` to `<prefix>.<pid>.maps` and the thread names to
//! `<prefix>.<pid>.threads` twice a second, so that `twb profile` can turn addresses into modules, functions and lines.
//!
//! Only Linux with glibc on x86-64 / aarch64 has it; elsewhere [`start`] does nothing.

/// Starts the profiler of this process when `TWILIGHT_PROFILE` is set (once; later calls do nothing).
pub fn start() {
    imp::start();
}

#[cfg(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod imp {
    use std::ffi::c_void;
    use std::os::fd::IntoRawFd;
    use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU64, Ordering};
    use std::sync::Once;

    /// glibc's `struct sigaction` (the same layout on x86-64 and aarch64).
    #[repr(C)]
    struct SigAction {
        handler: usize,
        mask: [u64; 16],
        flags: i32,
        restorer: usize,
    }

    #[repr(C)]
    struct TimeSpec {
        sec: i64,
        nsec: i64,
    }

    #[repr(C)]
    struct TimeVal {
        sec: i64,
        usec: i64,
    }

    #[repr(C)]
    struct ITimerVal {
        interval: TimeVal,
        value: TimeVal,
    }

    extern "C" {
        fn sigaction(sig: i32, act: *const SigAction, old: *mut SigAction) -> i32;
        fn setitimer(which: i32, new: *const ITimerVal, old: *mut ITimerVal) -> i32;
        fn backtrace(buf: *mut *mut c_void, size: i32) -> i32;
        fn write(fd: i32, buf: *const c_void, n: usize) -> isize;
        fn syscall(num: i64, ...) -> i64;
        fn clock_gettime(clock: i32, ts: *mut TimeSpec) -> i32;
        fn access(path: *const std::ffi::c_char, mode: i32) -> i32;
        fn __errno_location() -> *mut i32;
    }

    const SIGPROF: i32 = 27;
    const ITIMER_PROF: i32 = 2;
    const SA_RESTART: i32 = 0x1000_0000;
    const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
    /// Thread CPU time (ns) at each thread's previous sample, by thread id modulo the table size (a collision only blurs two
    /// threads' weights).
    const SLOTS: usize = 4096;
    static LAST_CPU: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    /// Nanoseconds between two samples of the process; samples with less thread CPU time than a tenth of it are dropped.
    static PERIOD_NS: AtomicU64 = AtomicU64::new(2_000_000);
    #[cfg(target_arch = "x86_64")]
    const SYS_GETTID: i64 = 186;
    #[cfg(target_arch = "aarch64")]
    const SYS_GETTID: i64 = 178;
    /// Return addresses kept per sample (the two innermost are the handler and the signal trampoline).
    const DEPTH: usize = 96;

    static FD: AtomicI32 = AtomicI32::new(-1);
    /// The gate file's path as a leaked C string (null: no gate).
    static GATE: AtomicPtr<std::ffi::c_char> = AtomicPtr::new(std::ptr::null_mut());

    extern "C" fn on_sample(_sig: i32) {
        let fd = FD.load(Ordering::Relaxed);
        if fd < 0 {
            return;
        }
        // SAFETY: `__errno_location` is async-signal-safe; errno is restored below so the interrupted code does not see it change.
        let errno = unsafe { *__errno_location() };
        let mut buf = [0usize; DEPTH + 2];
        // SAFETY: `buf` has room for DEPTH addresses after the two header words; `backtrace` was called once before the timer
        // started (so libgcc is loaded); `write`, `syscall` and `clock_gettime` are async-signal-safe.
        unsafe {
            let tid = syscall(SYS_GETTID) as u64;
            let mut ts = TimeSpec { sec: 0, nsec: 0 };
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts);
            let now = (ts.sec as u64) * 1_000_000_000 + ts.nsec as u64;
            let period = PERIOD_NS.load(Ordering::Relaxed);
            let last = LAST_CPU[tid as usize % SLOTS].swap(now, Ordering::Relaxed);
            // a thread seen for the first time counts for one period
            let weight = if last == 0 || last > now { period } else { now - last };
            let gate = GATE.load(Ordering::Relaxed);
            // (the thread's clock was read above even when the gate is closed, so the first weight after it opens is one period)
            if weight >= period / 10 && (gate.is_null() || access(gate, 0) == 0) {
                let n = backtrace(buf.as_mut_ptr().add(2).cast(), DEPTH as i32);
                if n > 0 {
                    buf[0] = ((tid << 32) | n as u64) as usize;
                    buf[1] = weight as usize;
                    write(fd, buf.as_ptr().cast(), (n as usize + 2) * 8);
                }
            }
            *__errno_location() = errno;
        }
    }

    fn snapshot(base: &str) {
        if let Ok(maps) = std::fs::read(format!("/proc/{}/maps", std::process::id())) {
            let tmp = format!("{base}.maps.tmp");
            if std::fs::write(&tmp, maps).is_ok() {
                let _ = std::fs::rename(&tmp, format!("{base}.maps"));
            }
        }
        let mut names = String::new();
        if let Ok(dir) = std::fs::read_dir("/proc/self/task") {
            for t in dir.flatten() {
                let comm = std::fs::read_to_string(t.path().join("comm")).unwrap_or_default();
                names.push_str(&format!("{} {}\n", t.file_name().to_string_lossy(), comm.trim()));
            }
        }
        let tmp = format!("{base}.threads.tmp");
        if std::fs::write(&tmp, names).is_ok() {
            let _ = std::fs::rename(&tmp, format!("{base}.threads"));
        }
    }

    pub fn start() {
        static ONCE: Once = Once::new();
        ONCE.call_once(|| {
            let Some(prefix) = std::env::var_os("TWILIGHT_PROFILE").filter(|p| !p.is_empty()) else {
                return;
            };
            let base = format!("{}.{}", prefix.to_string_lossy(), std::process::id());
            let Ok(file) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{base}.prof")) else {
                return;
            };
            let hz: i64 = std::env::var("TWILIGHT_PROFILE_HZ").ok().and_then(|v| v.parse().ok()).unwrap_or(500).clamp(10, 5000);
            // Load the unwinder before the first signal: its first use allocates.
            let mut probe = [std::ptr::null_mut::<c_void>(); 4];
            // SAFETY: `probe` holds 4 pointers.
            unsafe {
                backtrace(probe.as_mut_ptr(), 4);
            }
            if let Some(gate) = std::env::var_os("TWILIGHT_PROFILE_GATE").filter(|g| !g.is_empty()) {
                if let Ok(c) = std::ffi::CString::new(gate.to_string_lossy().as_bytes()) {
                    GATE.store(c.into_raw(), Ordering::Relaxed);
                }
            }
            FD.store(file.into_raw_fd(), Ordering::Relaxed);
            snapshot(&base);
            let helper_base = base.clone();
            let _ = std::thread::Builder::new().name("twilight-profile".into()).spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                snapshot(&helper_base);
            });
            let act = SigAction { handler: on_sample as usize, mask: [0; 16], flags: SA_RESTART, restorer: 0 };
            PERIOD_NS.store(1_000_000_000 / hz as u64, Ordering::Relaxed);
            let tick = TimeVal { sec: 0, usec: 1_000_000 / hz };
            let timer = ITimerVal { interval: TimeVal { sec: tick.sec, usec: tick.usec }, value: tick };
            // SAFETY: the structs have glibc's layouts; the handler only uses async-signal-safe calls.
            unsafe {
                if sigaction(SIGPROF, &act, std::ptr::null_mut()) == 0 {
                    setitimer(ITIMER_PROF, &timer, std::ptr::null_mut());
                }
            }
        });
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu", any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod imp {
    pub fn start() {}
}
