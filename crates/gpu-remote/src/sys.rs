//! The few Linux calls the transport needs (the workspace has no `libc` dependency).

use std::ffi::{c_char, c_int, c_long, c_void};
use std::io;

extern "C" {
    fn send(fd: c_int, buf: *const c_void, len: usize, flags: c_int) -> isize;
    fn recv(fd: c_int, buf: *mut c_void, len: usize, flags: c_int) -> isize;
    fn memfd_create(name: *const c_char, flags: u32) -> c_int;
    fn ftruncate(fd: c_int, len: c_long) -> c_int;
    fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: c_long) -> *mut c_void;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn getppid() -> c_int;
    fn _exit(code: c_int) -> !;
    fn ppoll(fds: *mut PollFd, n: u64, timeout: *const TimeSpec, sigmask: *const c_void) -> c_int;
}

#[repr(C)]
struct PollFd {
    fd: c_int,
    events: i16,
    revents: i16,
}

#[repr(C)]
struct TimeSpec {
    sec: i64,
    nsec: i64,
}

const POLLIN: i16 = 1;

const MSG_NOSIGNAL: c_int = 0x4000;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;
const F_GETFD: c_int = 1;
const F_SETFD: c_int = 2;
const FD_CLOEXEC: c_int = 1;
const MFD_CLOEXEC: u32 = 1;

/// Sends all of `buf` (no SIGPIPE: a dead peer is an error).
pub fn send_all(fd: c_int, mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        // SAFETY: `buf` is valid for `buf.len()` bytes during the call.
        let n = unsafe { send(fd, buf.as_ptr().cast(), buf.len(), MSG_NOSIGNAL) };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        buf = &buf[n as usize..];
    }
    Ok(())
}

/// Fills `buf` (an error at end of stream).
pub fn recv_exact(fd: c_int, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        // SAFETY: `buf` is valid and writable for `buf.len()` bytes during the call.
        let n = unsafe { recv(fd, buf.as_mut_ptr().cast(), buf.len(), 0) };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[n as usize..];
    }
    Ok(())
}

/// Receives what has arrived, up to `buf.len()` bytes, waiting for some when nothing has; returns the count (an error at end of
/// stream).
pub fn recv_some(fd: c_int, buf: &mut [u8]) -> io::Result<usize> {
    // SAFETY: `buf` is valid and writable for its length.
    unsafe { recv_some_raw(fd, buf.as_mut_ptr(), buf.len()) }
}

/// [`recv_some`] into `len` bytes at `buf` (which may be uninitialized).
///
/// # Safety
/// `buf` is valid for writes of `len` bytes.
pub unsafe fn recv_some_raw(fd: c_int, buf: *mut u8, len: usize) -> io::Result<usize> {
    loop {
        // SAFETY: by the contract, `buf` is writable for `len` bytes during the call.
        let n = unsafe { recv(fd, buf.cast(), len, 0) };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if n == 0 && len > 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        return Ok(n as usize);
    }
}

/// Whether `fd` has data to read (or is at its end) within `timeout_ns`.
pub fn wait_readable(fd: c_int, timeout_ns: u64) -> io::Result<bool> {
    let mut p = PollFd { fd, events: POLLIN, revents: 0 };
    let t = TimeSpec { sec: (timeout_ns / 1_000_000_000) as i64, nsec: (timeout_ns % 1_000_000_000) as i64 };
    // SAFETY: one valid pollfd and a timespec, both live during the call; no signal mask.
    let n = unsafe { ppoll(&mut p, 1, &t, std::ptr::null()) };
    if n < 0 {
        let e = io::Error::last_os_error();
        return if e.kind() == io::ErrorKind::Interrupted { Ok(false) } else { Err(e) };
    }
    Ok(n > 0)
}

/// A shared-memory file of `len` bytes (close-on-exec).
pub fn shared_file(len: usize) -> io::Result<c_int> {
    // SAFETY: a NUL-terminated name.
    let fd = unsafe { memfd_create(c"twilight-gpu".as_ptr(), MFD_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is the file just created.
    if unsafe { ftruncate(fd, len as c_long) } != 0 {
        let e = io::Error::last_os_error();
        close_fd(fd);
        return Err(e);
    }
    Ok(fd)
}

/// Maps `len` bytes of `fd`, shared and writable. The mapping stays for the life of the process.
pub fn map_shared(fd: c_int, len: usize) -> io::Result<*mut u8> {
    // SAFETY: a fresh mapping chosen by the kernel.
    let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) };
    if p as isize == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(p.cast())
}

/// Sets or clears close-on-exec.
pub fn set_cloexec(fd: c_int, on: bool) -> io::Result<()> {
    // SAFETY: plain fcntl calls on a descriptor of this process.
    unsafe {
        let flags = fcntl(fd, F_GETFD);
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        let flags = if on { flags | FD_CLOEXEC } else { flags & !FD_CLOEXEC };
        if fcntl(fd, F_SETFD, flags) < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

pub fn close_fd(fd: c_int) {
    // SAFETY: closing a descriptor this process owns.
    unsafe { close(fd) };
}

pub fn parent_pid() -> i32 {
    // SAFETY: no arguments.
    unsafe { getppid() }
}

/// Ends the process at once (no exit handlers: the driver's teardown is not needed and may block).
pub fn exit_now(code: i32) -> ! {
    // SAFETY: terminates the process.
    unsafe { _exit(code) }
}
