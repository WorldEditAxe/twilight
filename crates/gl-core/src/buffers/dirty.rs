//! Which pages of a persistent mapping the application wrote since the last look.
//!
//! A persistent write mapping is client memory that the GPU buffer has to follow: every submit finds what changed. Comparing
//! the whole mapping with the copy of what was uploaded costs the size of the mapping for each submit, and an engine that
//! streams through hundreds of megabytes of persistent buffers and fences them thousands of times (Ogre-Next does) spends
//! nearly all its time in that comparison. On Linux 6.7 and later the kernel can say which pages were written: the memory is
//! registered with a userfaultfd in asynchronous write-protect mode (no fault ever reaches the process; the first write to a
//! protected page only marks it written), and `PAGEMAP_SCAN` returns the written pages and protects them again in one
//! atomic step. Only those pages are compared. Writes made by the kernel (`read(2)` into the mapping) are marked the same way.
//!
//! Anything the kernel does not allow (an older kernel, `userfaultfd` forbidden, another architecture, the browser) leaves the
//! mapping untracked, and the caller compares all of it. `TWILIGHT_PAGE_TRACKING=0` turns the tracking off.

/// The smallest mapping that is tracked: a smaller one is cheaper to compare than to ask the kernel about.
pub(crate) const TRACK_MIN: usize = 256 << 10;

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod imp {
    use std::fs::File;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::raw::{c_int, c_long, c_ulong};
    use std::sync::OnceLock;

    extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn sysconf(name: c_int) -> c_long;
    }

    #[cfg(target_arch = "x86_64")]
    const SYS_USERFAULTFD: c_long = 323;
    #[cfg(target_arch = "aarch64")]
    const SYS_USERFAULTFD: c_long = 282;

    const O_CLOEXEC: c_long = 0o2000000;
    const O_NONBLOCK: c_long = 0o4000;
    /// `UFFD_USER_MODE_ONLY`: the only kind of userfaultfd an unprivileged process may make (when `vm.unprivileged_userfaultfd`
    /// is 0, the default).
    const UFFD_USER_MODE_ONLY: c_long = 1;
    const SC_PAGESIZE: c_int = 30;

    const UFFD_API: u64 = 0xAA;
    const UFFD_FEATURE_PAGEFAULT_FLAG_WP: u64 = 1 << 0;
    const UFFD_FEATURE_WP_UNPOPULATED: u64 = 1 << 13;
    const UFFD_FEATURE_WP_ASYNC: u64 = 1 << 15;
    const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;
    const UFFDIO_WRITEPROTECT_MODE_WP: u64 = 1 << 0;
    const PM_SCAN_WP_MATCHING: u64 = 1 << 0;
    const PM_SCAN_CHECK_WPASYNC: u64 = 1 << 1;
    const PAGE_IS_WRITTEN: u64 = 1 << 1;

    /// `_IOC(dir, ty, nr, size)` of the Linux ioctl numbers (the same on x86-64 and aarch64).
    const fn ioc(dir: u64, ty: u64, nr: u64, size: u64) -> c_ulong {
        ((dir << 30) | (size << 16) | (ty << 8) | nr) as c_ulong
    }
    const IOC_READ: u64 = 2;
    const IOC_RW: u64 = 3;
    const UFFDIO_API: c_ulong = ioc(IOC_RW, 0xAA, 0x3F, 24);
    const UFFDIO_REGISTER: c_ulong = ioc(IOC_RW, 0xAA, 0x00, 32);
    const UFFDIO_UNREGISTER: c_ulong = ioc(IOC_READ, 0xAA, 0x01, 16);
    const UFFDIO_WRITEPROTECT: c_ulong = ioc(IOC_RW, 0xAA, 0x06, 24);
    const PAGEMAP_SCAN: c_ulong = ioc(IOC_RW, b'f' as u64, 16, 96);

    #[repr(C)]
    struct UffdioApi {
        api: u64,
        features: u64,
        ioctls: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct UffdioRange {
        start: u64,
        len: u64,
    }

    #[repr(C)]
    struct UffdioRegister {
        range: UffdioRange,
        mode: u64,
        ioctls: u64,
    }

    #[repr(C)]
    struct UffdioWriteprotect {
        range: UffdioRange,
        mode: u64,
    }

    #[repr(C)]
    struct PmScanArg {
        size: u64,
        flags: u64,
        start: u64,
        end: u64,
        walk_end: u64,
        vec: u64,
        vec_len: u64,
        max_pages: u64,
        category_inverted: u64,
        category_mask: u64,
        category_anyof_mask: u64,
        return_mask: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct PageRegion {
        start: u64,
        end: u64,
        categories: u64,
    }

    /// The descriptors of the process: one userfaultfd for all the tracked memory, and the pagemap `PAGEMAP_SCAN` is asked of.
    struct Global {
        uffd: OwnedFd,
        pagemap: File,
        page: usize,
    }

    fn global() -> Option<&'static Global> {
        static G: OnceLock<Option<Global>> = OnceLock::new();
        G.get_or_init(|| {
            if std::env::var("TWILIGHT_PAGE_TRACKING").is_ok_and(|v| v.trim() == "0") {
                return None;
            }
            // SAFETY: plain system calls with valid arguments; the descriptor is owned from here on.
            unsafe {
                let page = sysconf(SC_PAGESIZE);
                if page <= 0 {
                    return None;
                }
                let fd = syscall(SYS_USERFAULTFD, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
                if fd < 0 {
                    return None;
                }
                let uffd = OwnedFd::from_raw_fd(fd as c_int);
                let mut api = UffdioApi {
                    api: UFFD_API,
                    features: UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_PAGEFAULT_FLAG_WP | UFFD_FEATURE_WP_UNPOPULATED,
                    ioctls: 0,
                };
                if ioctl(uffd.as_raw_fd(), UFFDIO_API, &mut api as *mut UffdioApi) < 0 {
                    return None;
                }
                let pagemap = File::open("/proc/self/pagemap").ok()?;
                Some(Global { uffd, pagemap, page: page as usize })
            }
        })
        .as_ref()
    }

    /// The whole pages inside a block of memory, registered for write tracking.
    #[derive(Debug)]
    pub(crate) struct Watch {
        /// The first byte of the watched block (what offsets are relative to) and the registered pages inside it.
        base: usize,
        start: usize,
        end: usize,
    }

    impl Watch {
        /// Starts watching the pages inside `[ptr, ptr + len)` (every one of them is clean now: the caller has just filled the
        /// memory and holds a copy of it). `None` when the kernel does not do this, or when no whole page is inside.
        pub(crate) fn new(ptr: *const u8, len: usize) -> Option<Watch> {
            let g = global()?;
            let base = ptr as usize;
            let start = base.next_multiple_of(g.page);
            let end = (base + len) / g.page * g.page;
            if end <= start {
                return None;
            }
            let range = UffdioRange { start: start as u64, len: (end - start) as u64 };
            let mut reg = UffdioRegister { range, mode: UFFDIO_REGISTER_MODE_WP, ioctls: 0 };
            let mut wp = UffdioWriteprotect { range, mode: UFFDIO_WRITEPROTECT_MODE_WP };
            // SAFETY: the range is whole pages of memory the caller owns, and stays valid until the watch is dropped.
            unsafe {
                if ioctl(g.uffd.as_raw_fd(), UFFDIO_REGISTER, &mut reg as *mut UffdioRegister) < 0 {
                    return None;
                }
                if ioctl(g.uffd.as_raw_fd(), UFFDIO_WRITEPROTECT, &mut wp as *mut UffdioWriteprotect) < 0 {
                    let mut r = range;
                    ioctl(g.uffd.as_raw_fd(), UFFDIO_UNREGISTER, &mut r as *mut UffdioRange);
                    return None;
                }
            }
            Some(Watch { base, start, end })
        }

        /// Appends to `out` the byte ranges (offsets from the start of the block) of `[from, to)` that may have been written
        /// since the last look: the whole pages the kernel reports as written, which are protected again, and the partial pages
        /// at the ends of the block (they are not watched), in so far as they overlap `[from, to)`. Pages that overlap the
        /// range only in part are reported whole, so a write outside `[from, to)` is not lost by their being reset.
        /// `false` when the kernel failed: the caller compares the whole range.
        pub(crate) fn written(&self, from: usize, to: usize, out: &mut Vec<(usize, usize)>) -> bool {
            let Some(g) = global() else { return false };
            let (lo, hi) = (self.base + from, self.base + to);
            // the unwatched ends
            if lo < self.start {
                out.push((from, (self.start.min(hi)) - self.base));
            }
            if hi > self.end {
                out.push((self.end.max(lo) - self.base, to));
            }
            let first = lo.max(self.start) / g.page * g.page;
            let last = hi.min(self.end).next_multiple_of(g.page).min(self.end);
            if last <= first {
                return true;
            }
            let mut vec = [PageRegion::default(); 128];
            let mut cursor = first;
            while cursor < last {
                let mut arg = PmScanArg {
                    size: std::mem::size_of::<PmScanArg>() as u64,
                    flags: PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC,
                    start: cursor as u64,
                    end: last as u64,
                    walk_end: 0,
                    vec: vec.as_mut_ptr() as u64,
                    vec_len: vec.len() as u64,
                    max_pages: 0,
                    category_inverted: 0,
                    category_mask: PAGE_IS_WRITTEN,
                    category_anyof_mask: 0,
                    return_mask: PAGE_IS_WRITTEN,
                };
                // SAFETY: `arg` and `vec` are valid for the call; the range is inside the registered pages.
                let n = unsafe { ioctl(g.pagemap.as_raw_fd(), PAGEMAP_SCAN, &mut arg as *mut PmScanArg) };
                if n < 0 {
                    return false;
                }
                for r in &vec[..n as usize] {
                    out.push((r.start as usize - self.base, r.end as usize - self.base));
                }
                let next = arg.walk_end as usize;
                if next <= cursor {
                    return false;
                }
                cursor = next;
            }
            true
        }
    }

    impl Drop for Watch {
        fn drop(&mut self) {
            if let Some(g) = global() {
                let mut r = UffdioRange { start: self.start as u64, len: (self.end - self.start) as u64 };
                // SAFETY: the range was registered by `new` and is still mapped (the owner drops the watch before the memory).
                unsafe {
                    ioctl(g.uffd.as_raw_fd(), UFFDIO_UNREGISTER, &mut r as *mut UffdioRange);
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn ioctl_numbers() -> [c_ulong; 5] {
        [UFFDIO_API, UFFDIO_REGISTER, UFFDIO_UNREGISTER, UFFDIO_WRITEPROTECT, PAGEMAP_SCAN]
    }
}

#[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod imp {
    /// No tracking on this platform: the caller compares everything.
    #[derive(Debug)]
    pub(crate) struct Watch;

    impl Watch {
        pub(crate) fn new(_ptr: *const u8, _len: usize) -> Option<Watch> {
            None
        }

        pub(crate) fn written(&self, _from: usize, _to: usize, _out: &mut Vec<(usize, usize)>) -> bool {
            false
        }
    }
}

pub(crate) use imp::Watch;

#[cfg(all(test, target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tests {
    use super::*;

    #[test]
    fn the_ioctl_numbers_are_the_kernel_ones() {
        // (Printed by a C program on a Linux 7.0 x86-64 machine from <linux/userfaultfd.h> and <linux/fs.h>.)
        assert_eq!(imp::ioctl_numbers(), [0xc018aa3f, 0xc020aa00, 0x8010aa01, 0xc018aa06, 0xc0606610]);
    }

    /// Writes into a watched block and checks that the written pages are what the kernel reports (skipped where the kernel does
    /// not do it: the caller then compares everything, which is what `Watch::new` returning `None` means).
    #[test]
    fn written_pages_are_reported_once() {
        let mut mem = vec![7u8; 4 << 20];
        let Some(w) = Watch::new(mem.as_ptr(), mem.len()) else {
            eprintln!("dirty: the kernel does not track written pages here; the tracked-path checks are skipped");
            return;
        };
        eprintln!("dirty: tracking written pages through userfaultfd + PAGEMAP_SCAN");
        let page = 4096;
        let mut out = Vec::new();
        // nothing was written: only the unwatched ends (none when the block starts and ends on a page boundary)
        assert!(w.written(0, mem.len(), &mut out));
        let watched = |out: &Vec<(usize, usize)>| out.iter().filter(|r| r.1 - r.0 >= page).count();
        assert_eq!(watched(&out), 0, "{out:?}");
        let base = mem.as_ptr() as usize;
        let first_page = (base.next_multiple_of(page) - base) + 10 * page;
        mem[first_page + 5] = 1;
        mem[first_page + 3 * page] = 2;
        mem[first_page + 3 * page + 1] = 3;
        out.clear();
        assert!(w.written(0, mem.len(), &mut out));
        let inside: Vec<_> = out.iter().filter(|r| r.0 >= first_page && r.1 <= first_page + 4 * page).collect();
        assert_eq!(inside.len(), 2, "{out:?}");
        assert_eq!((inside[0].0, inside[0].1), (first_page, first_page + page));
        assert_eq!((inside[1].0, inside[1].1), (first_page + 3 * page, first_page + 4 * page));
        // and reset: the next look finds nothing new
        out.clear();
        assert!(w.written(0, mem.len(), &mut out));
        assert_eq!(watched(&out), 0, "{out:?}");
        // a range that cuts a page reports the page whole
        mem[first_page + 2 * page + 100] = 4;
        out.clear();
        assert!(w.written(first_page + 2 * page + 200, first_page + 2 * page + 300, &mut out));
        assert!(out.contains(&(first_page + 2 * page, first_page + 3 * page)), "{out:?}");
        drop(w);
        // after the watch the memory is ordinary again
        mem[first_page] = 9;
        assert_eq!(mem[first_page], 9);
    }
}
