//! [`RemoteAdapter`]: the `GraphicsAdapter` of a program whose GPU work runs in a separate process.
//!
//! The program keeps the GL engine (state, shader translation, command recording); the GPU process owns Dawn and
//! the driver, so the driver's libraries, threads and shader compiler memory never enter the program's address
//! space (Piglit's `rlimit` tests cap it at 256 MiB, less than the NVIDIA Vulkan driver alone maps).
//!
//! Handles, readback and future ids are allocated here (as in `gpu-web`), so creation never waits. Requests without
//! an answer are buffered and sent with the next request that needs one (or when the buffer fills); a dead GPU
//! process makes the device lost.

use std::ffi::c_int;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use gpu::decode::IdKind;
use gpu::*;

use crate::proto::*;
use crate::sys;

/// `TWILIGHT_WAIT_LOG=1`: where the program waits for the GPU process. Every blocking request (`call`) and every send that the
/// socket made wait is timed; a thread prints the totals on stderr every 5 seconds (cumulative, with the time since the first
/// request: subtract two lines for a stretch of the run).
mod waits {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    const SLOTS: usize = 16;
    /// The slot of the sends (the others are the request codes).
    pub const SEND: usize = 14;
    /// The slot of the waits for submitted work on the shared page.
    pub const DONE: usize = 15;
    static COUNT: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    static NS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    const NAMES: [&str; SLOTS] = [
        "-", "Create", "Release", "WriteBuffer", "Submit", "Readback", "TakeReadback", "ReleaseReadback", "OnSubmittedWorkDone", "Poll", "Wait",
        "ReleaseFuture", "DeviceLost", "TakeErrors", "send", "done (shared page)",
    ];

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("TWILIGHT_WAIT_LOG").is_some_and(|v| v != "0"))
    }

    /// The start of a timed wait (`None`: not logging).
    pub fn begin() -> Option<Instant> {
        enabled().then(Instant::now)
    }

    pub fn end(slot: usize, since: Option<Instant>) {
        if let Some(t) = since {
            COUNT[slot].fetch_add(1, Ordering::Relaxed);
            NS[slot].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    pub fn start_logger() {
        if !enabled() {
            return;
        }
        let t0 = Instant::now();
        let _ = std::thread::Builder::new().name("twilight-waits".into()).spawn(move || loop {
            std::thread::sleep(Duration::from_secs(5));
            let mut line = format!("Twilight waits at {:.1} s:", t0.elapsed().as_secs_f64());
            for s in 0..SLOTS {
                let n = COUNT[s].load(Ordering::Relaxed);
                if n > 0 {
                    line.push_str(&format!(" {} {}x {:.1} ms |", NAMES[s], n, NS[s].load(Ordering::Relaxed) as f64 / 1e6));
                }
            }
            eprintln!("{line}");
        });
    }
}

/// `TWILIGHT_BULK_LOG=1`: how request bytes travel (the bulk ring or the socket), printed on stderr every 5 seconds
/// (cumulative).
mod bulk_log {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    pub const ARENA: usize = 0;
    pub const ARENA_REST: usize = 1;
    pub const RING_COPY: usize = 2;
    pub const SOCKET: usize = 3;
    pub const NO_ARENA: usize = 4;
    pub const HELD: usize = 5;
    const NAMES: [&str; 6] = ["arena in ring", "rest in arena", "copied to ring", "socket", "arena not in ring (count)", "ring held (count)"];
    static N: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = std::env::var_os("TWILIGHT_BULK_LOG").is_some_and(|v| v != "0");
            if on {
                let _ = std::thread::Builder::new().name("twilight-bulk".into()).spawn(|| loop {
                    std::thread::sleep(std::time::Duration::from_secs(5));
                    let line: Vec<String> = (0..6).map(|i| format!("{} {}", NAMES[i], N[i].load(Ordering::Relaxed))).collect();
                    eprintln!("Twilight bulk: {}", line.join(", "));
                });
            }
            on
        })
    }

    pub fn add(what: usize, n: usize) {
        if on() {
            N[what].fetch_add(n as u64, Ordering::Relaxed);
        }
    }
}

/// The start of the error of a GPU process that runs but has no adapter (no usable GPU).
pub const NO_ADAPTER: &str = "GPU process: no adapter: ";

/// Buffered request bytes above which the buffer is sent without waiting for a reply request.
const FLUSH_BYTES: usize = 1 << 20;
/// Request data that large is sent directly instead of being copied into the buffer.
const DIRECT_BYTES: usize = 64 << 10;

/// Request bytes at least this large go through the bulk ring (see [`BulkRing`]), when it has room.
const BULK_MIN: usize = 4 << 10;

/// `TWILIGHT_BULK_RING=0`: every byte goes through the socket (as before; for comparisons).
fn bulk_ring_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_BULK_RING").is_none_or(|v| v != "0"))
}

/// The client's side of the bulk ring: the ring and the end of what it has written.
struct BulkWriter {
    ring: BulkRing,
    written: u64,
    /// Ring memory given out for streams' arenas (`GraphicsAdapter::arena_memory`): (start, length, and once submitted the
    /// number of the request that named it). Its bytes are not free before that request is handled, whatever the GPU
    /// process's read position says (requests after it may have been handled first: they were made later but sent earlier).
    reserved: Vec<(u64, usize, Option<u64>)>,
}

impl BulkWriter {
    /// Where the bytes still in use start: the GPU process's read position, or an earlier arena not handled yet; and whether
    /// that is an arena not submitted yet (its bytes are not freed by waiting).
    fn in_use_from(&mut self, handled: u64) -> (u64, bool) {
        self.reserved.retain(|r| r.2.is_none_or(|seq| handled < seq));
        let read = self.ring.read().load(Ordering::Acquire);
        self.reserved.iter().fold((read, false), |(from, held), r| if r.0 < from { (r.0, r.2.is_none()) } else { (from, held) })
    }
}

/// See [`RemoteAdapter::poll`].
const ASK_AFTER: std::time::Duration = std::time::Duration::from_millis(2);

/// `TWILIGHT_DONE_RING=0`: every poll of submitted work asks the GPU process (as before; for comparisons).
fn done_ring() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_DONE_RING").is_none_or(|v| v != "0"))
}

struct Conn {
    fd: c_int,
    shared: &'static SharedPage,
    out: Vec<u8>,
    dead: bool,
    words: WireWriter,
    /// The device-lost reason, once known.
    lost: Option<LostReason>,
    surfaces: Vec<(u32, SurfaceDesc)>,
    /// Requests queued so far (see [`SharedPage::handled`]).
    sent: u64,
    /// The `OnSubmittedWorkDone` futures not released yet: the GPU process publishes their completion (see [`RemoteAdapter::poll`]).
    work_done: gpu::FxHashSet<u64>,
    /// Futures this client saw complete (by a wait or a poll): they stay complete for `poll` until released, whatever the
    /// published ring (64 slots) still holds.
    completed: gpu::FxHashSet<u64>,
    /// When the last request with a reply was made (see [`RemoteAdapter::poll`]).
    last_call: std::time::Instant,
    bulk: Option<BulkWriter>,
}

impl Conn {
    fn fail(&mut self) {
        self.dead = true;
        self.out.clear();
        self.shared.gone.store(1, Ordering::Release);
    }

    fn flush(&mut self) {
        if !self.dead && !self.out.is_empty() {
            let t = waits::begin();
            if sys::send_all(self.fd, &self.out).is_err() {
                self.fail();
            }
            waits::end(waits::SEND, t);
            self.out.clear();
        }
    }

    /// Puts `parts` (one after the other) in the bulk ring when they are large and it has room: their end and length, the
    /// last words of the request. While the ring is full the queued requests are sent (the GPU process frees what it handles);
    /// a ring still full after a while (a GPU process that is busy for long, or gone) leaves the bytes to the socket.
    fn bulk_put(&mut self, parts: &[&[u8]]) -> Option<[u32; 3]> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if total < BULK_MIN || total > BULK_CAPACITY / 2 || self.dead {
            return None;
        }
        let (ring, end) = self.bulk_room(total, true)?;
        bulk_log::add(bulk_log::RING_COPY, total);
        let cap = BULK_CAPACITY as u64;
        let mut at = ((end - total as u64) % cap) as usize;
        for p in parts {
            // SAFETY: inside the ring's data (`at + total <= cap`), and bytes the GPU process is done with (`bulk_room`).
            unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), ring.data().add(at), p.len()) };
            at += p.len();
        }
        Some([end as u32, (end >> 32) as u32, total as u32])
    }

    /// `len` contiguous bytes of the ring the GPU process is done with, after what was written so far (which is moved past
    /// them): the ring and their end. `None`: no ring, or still no room after a while.
    fn bulk_room(&mut self, len: usize, wait: bool) -> Option<(BulkRing, u64)> {
        if self.dead {
            return None;
        }
        let cap = BULK_CAPACITY as u64;
        let total = len;
        let (ring, mut start) = {
            let b = self.bulk.as_ref()?;
            (b.ring, b.written)
        };
        let at = start % cap;
        if at + total as u64 > cap {
            // (The bytes of a request are contiguous: the rest of the ring is skipped.)
            start += cap - at;
        }
        let end = start + total as u64;
        let mut spins = 0u32;
        let t0 = std::time::Instant::now();
        loop {
            let handled = self.shared.handled.load(Ordering::Acquire);
            let (from, held) = self.bulk.as_mut()?.in_use_from(handled);
            if end.saturating_sub(from) <= cap {
                break;
            }
            if held {
                bulk_log::add(bulk_log::HELD, 1);
            }
            if held || !wait {
                // (An arena a stream still fills: the bytes go through the socket instead.)
                return None;
            }
            if spins == 0 {
                self.flush();
                if self.dead {
                    return None;
                }
            }
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else if t0.elapsed() > std::time::Duration::from_millis(20) {
                return None;
            } else {
                std::thread::sleep(std::time::Duration::from_micros(20));
            }
        }
        if let Some(b) = self.bulk.as_mut() {
            b.written = end;
        }
        Some((ring, end))
    }

    /// When `bytes` starts a stream's arena memory given out by `arena_memory`: it is in the ring already, its end and length
    /// (the reservation is used up).
    /// `rest`: the request's other bytes, copied after them into the rest of the arena memory when they fit there (`true` in
    /// the result; else they go in the frame).
    fn bulk_reserved(&mut self, bytes: &[u8], rest: &[&[u8]]) -> Option<([u32; 3], bool)> {
        let b = self.bulk.as_mut()?;
        let cap = BULK_CAPACITY as u64;
        let i = b.reserved.iter().position(|&(start, len, seq)| {
            // SAFETY: an offset inside the ring's data (a reservation is contiguous inside it).
            let p = unsafe { b.ring.data().add((start % cap) as usize) };
            seq.is_none() && std::ptr::eq(p, bytes.as_ptr()) && bytes.len() <= len
        })?;
        // (The request about to be queued: its number is `sent + 1`.)
        b.reserved[i].2 = Some(self.sent + 1);
        let (start, len, _) = b.reserved[i];
        let more: usize = rest.iter().map(|p| p.len()).sum();
        let inside = more > 0 && bytes.len() + more <= len;
        if inside {
            let mut at = (start % cap) as usize + bytes.len();
            for p in rest {
                // SAFETY: inside the reservation (checked above), which the caller no longer writes (it submits it now).
                unsafe { std::ptr::copy_nonoverlapping(p.as_ptr(), b.ring.data().add(at), p.len()) };
                at += p.len();
            }
        }
        bulk_log::add(bulk_log::ARENA, bytes.len());
        if inside {
            bulk_log::add(bulk_log::ARENA_REST, more);
        }
        let n = bytes.len() + if inside { more } else { 0 };
        let end = start + n as u64;
        Some(([end as u32, (end >> 32) as u32, n as u32], inside))
    }

    /// Queues a request (`words` from `self.words` when `None`).
    fn push(&mut self, msg: Msg, words: Option<&[u32]>, bytes: &[u8]) {
        if self.dead {
            return;
        }
        if let Some(tail) = self.bulk_put(&[bytes]) {
            let mut w = match words {
                Some(w) => w.to_vec(),
                None => std::mem::take(&mut self.words.words),
            };
            let n = w.len();
            w.extend_from_slice(&tail);
            self.sent += 1;
            frame_head(&mut self.out, msg as u32 | BULK_FLAG, &w, 0);
            w.truncate(n);
            if words.is_none() {
                self.words.words = w;
            }
            self.words.clear();
            if self.out.len() >= FLUSH_BYTES {
                self.flush();
            }
            return;
        }
        let words = match words {
            Some(w) => w.to_vec(),
            None => std::mem::take(&mut self.words.words),
        };
        self.sent += 1;
        bulk_log::add(bulk_log::SOCKET, bytes.len());
        frame_head(&mut self.out, msg as u32, &words, bytes.len());
        self.words.words = words;
        self.words.clear();
        if bytes.len() >= DIRECT_BYTES {
            self.flush();
            if !self.dead && sys::send_all(self.fd, bytes).is_err() {
                self.fail();
            }
        } else {
            self.out.extend_from_slice(bytes);
            if self.out.len() >= FLUSH_BYTES {
                self.flush();
            }
        }
    }

    /// [`Conn::push`] of a request (its words from `self.words`) whose bytes are `parts` one after the other.
    fn push_parts(&mut self, msg: Msg, parts: &[&[u8]]) {
        if self.dead {
            return;
        }
        // (A stream's arena in the ring: the bytes are there; the rest of the request's bytes follow in the frame.)
        if let Some((tail, inside)) = parts.first().and_then(|p| self.bulk_reserved(p, &parts[1..])) {
            let rest: &[&[u8]] = if inside { &[] } else { &parts[1..] };
            let mut w = std::mem::take(&mut self.words.words);
            let n = w.len();
            w.extend_from_slice(&tail);
            self.sent += 1;
            frame_head(&mut self.out, msg as u32 | BULK_FLAG, &w, rest.iter().map(|p| p.len()).sum());
            w.truncate(n);
            self.words.words = w;
            self.words.clear();
            self.push_bytes(rest);
            return;
        }
        if let Some(tail) = self.bulk_put(parts) {
            let mut w = std::mem::take(&mut self.words.words);
            let n = w.len();
            w.extend_from_slice(&tail);
            self.sent += 1;
            frame_head(&mut self.out, msg as u32 | BULK_FLAG, &w, 0);
            w.truncate(n);
            self.words.words = w;
            self.words.clear();
            if self.out.len() >= FLUSH_BYTES {
                self.flush();
            }
            return;
        }
        let words = std::mem::take(&mut self.words.words);
        self.sent += 1;
        frame_head(&mut self.out, msg as u32, &words, parts.iter().map(|p| p.len()).sum());
        self.words.words = words;
        self.words.clear();
        self.push_bytes(parts);
    }

    /// The bytes of the request whose frame head was just queued.
    fn push_bytes(&mut self, parts: &[&[u8]]) {
        for part in parts {
            bulk_log::add(bulk_log::SOCKET, part.len());
            if part.len() >= DIRECT_BYTES {
                self.flush();
                let t = waits::begin();
                if !self.dead && sys::send_all(self.fd, part).is_err() {
                    self.fail();
                }
                waits::end(waits::SEND, t);
            } else {
                self.out.extend_from_slice(part);
            }
        }
        if self.out.len() >= FLUSH_BYTES {
            self.flush();
        }
    }

    /// Sends a request with everything queued before it and reads its reply (`None`: the GPU process is gone).
    fn call(&mut self, msg: Msg, words: &[u32]) -> Option<Frame> {
        self.last_call = std::time::Instant::now();
        self.push(msg, Some(words), &[]);
        self.flush();
        if self.dead {
            return None;
        }
        let t = waits::begin();
        let reply = read_frame(self.fd);
        waits::end(msg as usize, t);
        match reply {
            Ok(f) if f.code == REPLY => Some(f),
            _ => {
                self.fail();
                None
            }
        }
    }
}

/// The adapter of a program served by a GPU process (see the module documentation).
pub struct RemoteAdapter {
    limits: Limits,
    features: Features,
    info: AdapterInfo,
    conn: Mutex<Conn>,
    shared: &'static SharedPage,
    next_object: [AtomicU32; KINDS.len()],
    next_readback: AtomicU32,
    next_surface: AtomicU32,
    next_future: AtomicU64,
    next_submission: AtomicU64,
    /// A buffer or texture of `gpu::LARGE_ALLOCATION` bytes or more was queued since `out_of_memory_count` last waited.
    large_pending: AtomicBool,
    _child: Child,
}

fn split(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

impl RemoteAdapter {
    /// Starts the GPU process `exe` and waits for its adapter. It inherits this process's environment changed by `envs`
    /// (a value of `None` removes the variable).
    pub fn spawn(exe: &Path, envs: &[(String, Option<String>)]) -> Result<RemoteAdapter, String> {
        let (ours, theirs) = std::os::unix::net::UnixStream::pair().map_err(|e| format!("socketpair: {e}"))?;
        use std::os::fd::IntoRawFd;
        let (fd, child_fd) = (ours.into_raw_fd(), theirs.into_raw_fd());
        let shm = sys::shared_file(SHARED_BYTES).map_err(|e| format!("shared memory: {e}"))?;
        let page = sys::map_shared(shm, SHARED_BYTES).map_err(|e| format!("shared memory: {e}"))?;
        // The bulk ring (optional: without it every byte goes through the socket).
        let bulk = if bulk_ring_on() {
            sys::shared_file(BULK_BYTES).ok().and_then(|b| match sys::map_shared(b, BULK_BYTES) {
                Ok(p) => Some((b, p)),
                Err(_) => {
                    sys::close_fd(b);
                    None
                }
            })
        } else {
            None
        };
        // The child inherits exactly these descriptors (everything this library opens is close-on-exec).
        let inherit = sys::set_cloexec(child_fd, false)
            .and_then(|_| sys::set_cloexec(shm, false))
            .and_then(|_| bulk.map_or(Ok(()), |(b, _)| sys::set_cloexec(b, false)));
        let child = inherit.map_err(|e| format!("fcntl: {e}")).and_then(|_| {
            let mut cmd = Command::new(exe);
            cmd.arg("--fd").arg(child_fd.to_string()).arg("--shm").arg(shm.to_string()).stdin(Stdio::null());
            if let Some((b, _)) = bulk {
                cmd.arg("--bulk").arg(b.to_string());
            }
            for (k, v) in envs {
                match v {
                    Some(v) => cmd.env(k, v),
                    None => cmd.env_remove(k),
                };
            }
            cmd.spawn().map_err(|e| format!("{}: {e}", exe.display()))
        });
        sys::close_fd(child_fd);
        sys::close_fd(shm);
        if let Some((b, _)) = bulk {
            sys::close_fd(b);
        }
        let child = match child {
            Ok(c) => c,
            Err(e) => {
                sys::close_fd(fd);
                return Err(e);
            }
        };
        let hello = match read_frame(fd) {
            Ok(f) if f.code == HELLO && f.words.first() == Some(&1) => decode_hello(&f.words[1..]),
            Ok(f) if f.code == HELLO => {
                sys::close_fd(fd);
                return Err(format!("{NO_ADAPTER}{}", String::from_utf8_lossy(&f.bytes)));
            }
            Ok(_) => {
                sys::close_fd(fd);
                return Err("GPU process: unexpected first frame".into());
            }
            Err(e) => {
                sys::close_fd(fd);
                return Err(format!("GPU process exited during start-up ({e})"));
            }
        };
        waits::start_logger();
        // SAFETY: the mapping is SHARED_BYTES long, page aligned, never unmapped, and holds only atomics and readback slots (whose
        // data is accessed by the protocol of `ReadbackSlot`).
        let shared: &'static SharedPage = unsafe { &*(page as *const SharedPage) };
        Ok(RemoteAdapter {
            limits: hello.limits,
            features: hello.features,
            info: hello.info,
            conn: Mutex::new(Conn { fd, shared, out: Vec::new(), dead: false, words: WireWriter::new(), lost: None, surfaces: Vec::new(), sent: 0, work_done: Default::default(), completed: Default::default(), last_call: std::time::Instant::now(), bulk: bulk.map(|(_, p)| BulkWriter {
                // SAFETY: a mapping of BULK_BYTES bytes, page aligned, never unmapped.
                ring: unsafe { BulkRing::new(p) },
                written: 0,
                reserved: Vec::new(),
            }) }),
            shared,
            next_object: std::array::from_fn(|_| AtomicU32::new(1)),
            next_readback: AtomicU32::new(1),
            next_surface: AtomicU32::new(1),
            next_future: AtomicU64::new(1),
            next_submission: AtomicU64::new(1),
            large_pending: AtomicBool::new(false),
            _child: child,
        })
    }

    fn conn(&self) -> MutexGuard<'_, Conn> {
        self.conn.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Allocates an object id of `kind` and queues its creation (`encode` writes the descriptor).
    fn create(&self, kind: IdKind, encode: impl FnOnce(&mut WireWriter)) -> u32 {
        let k = kind_index(kind);
        let id = self.next_object[k as usize].fetch_add(1, Ordering::Relaxed);
        let mut c = self.conn();
        c.words.clear();
        c.words.u32(k);
        c.words.u32(id);
        encode(&mut c.words);
        c.push(Msg::Create, None, &[]);
        id
    }

    fn future_id(&self) -> u64 {
        self.next_future.fetch_add(1, Ordering::Relaxed)
    }

    /// Whether the GPU process published `future` complete (see [`RemoteAdapter::poll`]). With `FEATURE_READBACK_RING` it publishes
    /// every future in the order they were made (their ids are made in that order, under the connection's lock), so a later id in
    /// the future's slot means it was published too.
    fn published_done(&self, future: FutureId) -> bool {
        let features = self.shared.features.load(Ordering::Acquire);
        if !done_ring() || features & FEATURE_DONE_RING == 0 {
            return false;
        }
        let v = self.shared.done[(future.0 % DONE_SLOTS as u64) as usize].load(Ordering::Acquire);
        if features & FEATURE_READBACK_RING != 0 { v >= future.0 } else { v == future.0 }
    }

    /// The data of readback `id` when the GPU process put it on the shared page (the slot is freed).
    fn shared_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        if self.shared.features.load(Ordering::Acquire) & FEATURE_READBACK_DATA == 0 {
            return None;
        }
        self.shared.readbacks[id.0 as usize % READBACK_SLOTS].take(id.0)
    }

    /// Whether the GPU process publishes every future without being asked (`FEATURE_READBACK_RING`).
    fn publishes_all(&self) -> bool {
        done_ring() && self.shared.features.load(Ordering::Acquire) & FEATURE_READBACK_RING != 0
    }

    /// `submit` with `upload` (a write the caller keeps the bytes of) ahead of the list's writes: the bytes of every write are
    /// sent from where they are, none is gathered into a buffer of its own.
    fn submit_parts(&self, upload: Option<(BufferId, &[u8])>, cmds: &CommandList) -> SubmissionId {
        let mut c = self.conn();
        let c = &mut *c;
        c.words.clear();
        c.words.u32((cmds.writes.len() + usize::from(upload.is_some())) as u32);
        if let Some((buffer, data)) = upload {
            c.words.u32(buffer.0);
            c.words.u64(0);
            c.words.u32(data.len() as u32);
        }
        for w in &cmds.writes {
            c.words.u32(w.buffer.0);
            c.words.u64(w.offset);
            c.words.u32(w.data.len() as u32);
        }
        encode_commands(&mut c.words, &cmds.commands);
        let mut parts: Vec<&[u8]> = Vec::with_capacity(cmds.writes.len() + 1);
        parts.extend(upload.map(|(_, d)| d));
        parts.extend(cmds.writes.iter().map(|w| w.data.as_slice()));
        c.push_parts(Msg::Submit, &parts);
        // Sent now (no reply is waited for): the GPU process starts on this work while the program records the next.
        c.flush();
        drop(parts);
        SubmissionId(self.next_submission.fetch_add(1, Ordering::Relaxed))
    }

    /// Sends what is queued and waits until the GPU process has handled every request sent (a creation that runs out of memory may
    /// take seconds there: it tries again while memory is freed). Gives up when the GPU process is gone or after a minute.
    fn catch_up(&self) {
        let t0 = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            let behind = {
                let mut c = self.conn();
                c.flush();
                !c.dead && self.shared.handled.load(Ordering::Acquire) < c.sent
            };
            if !behind || self.shared.lost.load(Ordering::Acquire) != 0 || t0.elapsed() > std::time::Duration::from_secs(60) {
                return;
            }
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(40));
            }
        }
    }

    /// [`GraphicsAdapter::wait`]: see there (the trait method remembers a completion for `poll`).
    fn wait_inner(&self, future: FutureId, timeout_ns: u64) -> WaitResult {
        if self.published_done(future) {
            return WaitResult::Completed;
        }
        let deadline = (timeout_ns != u64::MAX).then(|| std::time::Instant::now() + std::time::Duration::from_nanos(timeout_ns));
        // (Every future when the GPU process publishes them all.)
        if (self.publishes_all() || self.conn().work_done.contains(&future.0)) && self.shared.features.load(Ordering::Acquire) & FEATURE_DONE_RING != 0 {
            let t = waits::begin();
            let mut spins = 0u32;
            loop {
                let behind = {
                    let mut c = self.conn();
                    c.flush();
                    !c.dead && self.shared.handled.load(Ordering::Acquire) < c.sent
                };
                if self.published_done(future) {
                    waits::end(waits::DONE, t);
                    return WaitResult::Completed;
                }
                if !behind || self.shared.lost.load(Ordering::Acquire) != 0 {
                    break;
                }
                if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
                    waits::end(waits::DONE, t);
                    return WaitResult::TimedOut;
                }
                spins += 1;
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(40));
                }
            }
            waits::end(waits::DONE, t);
        }
        let timeout_ns = match deadline {
            Some(d) => d.saturating_duration_since(std::time::Instant::now()).as_nanos() as u64,
            None => u64::MAX,
        };
        let [a, b] = split(future.0);
        let [c, d] = split(timeout_ns);
        match self.conn().call(Msg::Wait, &[a, b, c, d]) {
            Some(f) => wait_result(f.words.first().copied().unwrap_or(3)),
            None => WaitResult::Lost,
        }
    }
}

impl GraphicsAdapter for RemoteAdapter {
    fn limits(&self) -> &Limits {
        &self.limits
    }

    fn features(&self) -> Features {
        self.features
    }

    fn info(&self) -> &AdapterInfo {
        &self.info
    }

    fn create_buffer(&self, desc: &BufferDesc) -> BufferId {
        if desc.size >= LARGE_ALLOCATION {
            self.large_pending.store(true, Ordering::Release);
        }
        BufferId(self.create(IdKind::Buffer, |w| encode_buffer_desc(w, desc)))
    }

    fn create_texture(&self, desc: &TextureDesc) -> TextureId {
        if texture_bytes(desc) >= LARGE_ALLOCATION {
            self.large_pending.store(true, Ordering::Release);
        }
        TextureId(self.create(IdKind::Texture, |w| encode_texture_desc(w, desc)))
    }

    fn create_texture_view(&self, texture: TextureId, desc: &TextureViewDesc) -> TextureViewId {
        TextureViewId(self.create(IdKind::TextureView, |w| encode_texture_view_desc(w, texture, desc)))
    }

    fn create_sampler(&self, desc: &SamplerDesc) -> SamplerId {
        SamplerId(self.create(IdKind::Sampler, |w| encode_sampler_desc(w, desc)))
    }

    fn create_shader_module(&self, desc: &ShaderModuleDesc) -> ShaderModuleId {
        ShaderModuleId(self.create(IdKind::ShaderModule, |w| encode_shader_module_desc(w, desc)))
    }

    fn create_bind_group_layout(&self, desc: &BindGroupLayoutDesc) -> BindGroupLayoutId {
        BindGroupLayoutId(self.create(IdKind::BindGroupLayout, |w| encode_bind_group_layout_desc(w, desc)))
    }

    fn create_pipeline_layout(&self, desc: &PipelineLayoutDesc) -> PipelineLayoutId {
        PipelineLayoutId(self.create(IdKind::PipelineLayout, |w| encode_pipeline_layout_desc(w, desc)))
    }

    fn create_render_pipeline(&self, desc: &RenderPipelineDesc) -> RenderPipelineId {
        RenderPipelineId(self.create(IdKind::RenderPipeline, |w| encode_render_pipeline_desc(w, desc)))
    }

    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> ComputePipelineId {
        ComputePipelineId(self.create(IdKind::ComputePipeline, |w| encode_compute_pipeline_desc(w, desc)))
    }

    fn create_bind_group(&self, desc: &BindGroupDesc) -> BindGroupId {
        BindGroupId(self.create(IdKind::BindGroup, |w| encode_bind_group_desc(w, desc)))
    }

    fn create_query_set(&self, desc: &QuerySetDesc) -> QuerySetId {
        QuerySetId(self.create(IdKind::QuerySet, |w| encode_query_set_desc(w, desc)))
    }

    fn release(&self, resource: Resource) {
        let (kind, id) = resource_parts(resource);
        self.conn().push(Msg::Release, Some(&[kind_index(kind), id]), &[]);
    }

    fn write_buffer(&self, buffer: BufferId, offset: u64, data: &[u8]) {
        let [lo, hi] = split(offset);
        self.conn().push(Msg::WriteBuffer, Some(&[buffer.0, lo, hi]), data);
    }

    fn submit(&self, cmds: CommandList) -> SubmissionId {
        self.submit_parts(None, &cmds)
    }

    /// Arena memory in the bulk ring: the submission that uploads it names it there (no copy, see `Conn::bulk_reserved`).
    fn arena_memory(&self, len: usize) -> Option<std::ptr::NonNull<u8>> {
        if len > BULK_CAPACITY / 2 {
            return None;
        }
        let mut c = self.conn();
        // (Not waited for: without room now the stream uses memory of its own for this arena.)
        let Some((ring, end)) = c.bulk_room(len, false) else {
            bulk_log::add(bulk_log::NO_ARENA, 1);
            return None;
        };
        let start = end - len as u64;
        c.bulk.as_mut()?.reserved.push((start, len, None));
        // SAFETY: inside the ring's data (`bulk_room` gives contiguous bytes there).
        std::ptr::NonNull::new(unsafe { ring.data().add((start % BULK_CAPACITY as u64) as usize) })
    }

    fn arena_memory_unused(&self, memory: std::ptr::NonNull<u8>) {
        let mut c = self.conn();
        let Some(b) = c.bulk.as_mut() else { return };
        let cap = BULK_CAPACITY as u64;
        let data = b.ring.data();
        // SAFETY: offsets inside the ring's data (reservations are contiguous inside it).
        b.reserved.retain(|&(start, _, seq)| seq.is_some() || !std::ptr::eq(unsafe { data.add((start % cap) as usize) }, memory.as_ptr()));
    }

    fn submit_from(&self, upload: Option<(BufferId, &[u8])>, cmds: &mut CommandList) -> SubmissionId {
        let id = self.submit_parts(upload, cmds);
        cmds.writes.clear();
        cmds.commands.clear();
        id
    }

    fn readback(&self, src: &ReadSource) -> Readback {
        let id = self.next_readback.fetch_add(1, Ordering::Relaxed);
        let (bytes_per_row, rows_per_image, size) = src.layout();
        let mut c = self.conn();
        // (Made under the lock: future ids are in the order of their requests, see `published_done`.)
        let future = self.future_id();
        c.words.clear();
        c.words.u32(id);
        c.words.u64(future);
        encode_read_source(&mut c.words, src);
        c.push(Msg::Readback, None, &[]);
        Readback { id: ReadbackId(id), future: FutureId(future), bytes_per_row, rows_per_image, size }
    }

    /// The data of a small readback may be on the shared page already (`FEATURE_READBACK_DATA`): then no request is made.
    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        if let Some(d) = self.shared_readback(id) {
            return Some(d);
        }
        let f = self.conn().call(Msg::TakeReadback, &[id.0])?;
        (f.words.first() == Some(&1)).then_some(f.bytes)
    }

    fn release_readback(&self, id: ReadbackId) {
        // (The GPU process frees the slot too, when it filled it after this look.)
        let _ = self.shared_readback(id);
        self.conn().push(Msg::ReleaseReadback, Some(&[id.0]), &[]);
    }

    fn on_submitted_work_done(&self) -> FutureId {
        let mut c = self.conn();
        let future = self.future_id();
        if done_ring() {
            c.work_done.insert(future);
        }
        c.push(Msg::OnSubmittedWorkDone, Some(&split(future)), &[]);
        FutureId(future)
    }

    /// The completion of submitted work (an `OnSubmittedWorkDone` future) is known without a request: the GPU process publishes
    /// it as it notices it, and while it still has requests of this client to handle (a request would wait for them all), a
    /// future it has not published is not complete yet as far as the client can tell. A request asks once the GPU process has
    /// caught up (the answer is then at hand), and for every other kind of future.
    ///
    /// A GPU process that publishes every future (`FEATURE_READBACK_RING`) applies that rule to readbacks too, and once it has
    /// caught up is asked only when no request with a reply was made for [`ASK_AFTER`] (it publishes what completes while it
    /// waits for requests; the request also notices a GPU process that is gone).
    fn poll(&self, future: FutureId) -> bool {
        if self.published_done(future) {
            self.conn().completed.insert(future.0);
            return true;
        }
        let mut c = self.conn();
        if c.completed.contains(&future.0) {
            return true;
        }
        if self.publishes_all() {
            // (The request that makes the future may still be in the buffer.)
            c.flush();
            if c.dead || self.published_done(future) {
                return true;
            }
            // While the GPU process has requests of this client to handle, a request would wait behind all of them: the future
            // is not complete as far as the client can tell (it is published once it is).
            if self.shared.handled.load(Ordering::Acquire) < c.sent || c.last_call.elapsed() < ASK_AFTER {
                return false;
            }
        } else if c.work_done.contains(&future.0) && self.shared.features.load(Ordering::Acquire) & FEATURE_DONE_RING != 0 {
            c.flush();
            if !c.dead && self.shared.handled.load(Ordering::Acquire) < c.sent {
                return false;
            }
        }
        // A dead GPU process completes everything (the results then report failure).
        let done = c.call(Msg::Poll, &split(future.0)).is_none_or(|f| f.words.first() != Some(&0));
        if done {
            c.completed.insert(future.0);
        }
        done
    }

    /// Submitted work (an `OnSubmittedWorkDone` future, any future with `FEATURE_READBACK_RING`) is waited for on the shared page while the GPU process still has requests
    /// of this client to handle: a request would wait for all of them (the GPU process would run out of work while the client
    /// waits, and the client would start on its next work with nothing left in flight). A request waits once it has caught up.
    fn wait(&self, future: FutureId, timeout_ns: u64) -> WaitResult {
        let r = self.wait_inner(future, timeout_ns);
        if r == WaitResult::Completed {
            self.conn().completed.insert(future.0);
        }
        r
    }

    fn release_future(&self, future: FutureId) {
        let mut c = self.conn();
        c.work_done.remove(&future.0);
        c.completed.remove(&future.0);
        c.push(Msg::ReleaseFuture, Some(&split(future.0)), &[]);
    }



    fn device_lost(&self) -> Option<LostReason> {
        // Checked before every draw: no lock (another thread may be waiting on the GPU) while all is well.
        if self.shared.lost.load(Ordering::Acquire) == 0 && self.shared.gone.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut c = self.conn();
        if let Some(l) = &c.lost {
            return Some(l.clone());
        }
        let lost = match c.call(Msg::DeviceLost, &[]) {
            Some(f) if f.words.first().is_some_and(|s| *s != 0) => {
                LostReason { destroyed: f.words[0] == 2, message: String::from_utf8_lossy(&f.bytes).into_owned() }
            }
            Some(_) => return None,
            None => LostReason { destroyed: false, message: "the GPU process exited".into() },
        };
        c.lost = Some(lost.clone());
        Some(lost)
    }

    /// After a large creation the GPU process is waited for until it has handled everything sent (its outcome is published then,
    /// see `SharedPage::oom`); otherwise the count is what it published.
    fn out_of_memory_count(&self) -> u64 {
        if self.large_pending.swap(false, Ordering::AcqRel) {
            self.catch_up();
        }
        self.shared.oom.load(Ordering::Acquire)
    }

    fn out_of_memory_count_async(&self) -> u64 {
        self.shared.oom.load(Ordering::Acquire)
    }

    fn take_errors_async(&self) -> Vec<String> {
        if self.shared.errors.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        self.take_errors()
    }

    fn take_errors(&self) -> Vec<String> {
        let Some(f) = self.conn().call(Msg::TakeErrors, &[]) else { return Vec::new() };
        let n = f.words.first().copied().unwrap_or(0) as usize;
        let mut at = 0usize;
        let mut out = Vec::with_capacity(n);
        for len in f.words.iter().skip(1).take(n) {
            let end = (at + *len as usize).min(f.bytes.len());
            out.push(String::from_utf8_lossy(&f.bytes[at..end]).into_owned());
            at = end;
        }
        out
    }

    fn create_surface(&self, desc: &SurfaceDesc) -> SurfaceId {
        let id = self.next_surface.fetch_add(1, Ordering::Relaxed);
        self.conn().surfaces.push((id, desc.clone()));
        SurfaceId(id)
    }

    fn present(&self, surface: SurfaceId, texture: TextureId) -> Presented {
        let desc = self.conn().surfaces.iter().find(|(id, _)| *id == surface.0).map(|(_, d)| d.clone());
        // As gpu-dawn: an unknown surface presents a 1x1 image (and the read reports the bad texture, if any).
        let (width, height, format) = desc.map_or((1, 1, TextureFormat::Rgba8Unorm), |d| (d.width, d.height, d.format));
        Presented::Readback(self.readback(&ReadSource::Texture {
            texture,
            mip_level: 0,
            origin: Origin3d::default(),
            size: Extent3d::d2(width, height),
            aspect: TextureAspect::All,
            bytes_per_texel: format.bytes_per_texel(),
        }))
    }

    fn release_surface(&self, surface: SurfaceId) {
        self.conn().surfaces.retain(|(id, _)| *id != surface.0);
    }
}
