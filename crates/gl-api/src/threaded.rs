//! Threaded dispatch: the commands of the application's thread run on a worker thread of the context, so that the
//! application's own work (a game's scene traversal between its GL calls) overlaps the engine's (validation, draw
//! preparation, command encoding). `TWILIGHT_THREADED=0` turns it off.
//!
//! A command the generated entry point may queue ([`defer`], [`defer_with`], [`defer_copy`]: draws, binds, state setters,
//! uniform setters, buffer uploads) is written into a ring with its arguments and returns at once; the worker runs the
//! queued commands on the context in their order, each in a command scope of its own as [`crate::runtime`] opens it. Every
//! other command first waits until the worker has run everything queued (`sync`, from the dispatch functions of
//! `runtime`) and then runs on the application's thread as before: queries, blocking commands, anything that returns a
//! value or reads or writes application memory it is not given a copy of. The embedder's calls (`with_context`: swaps,
//! surfaces) and `make_current` wait the same way. So the application observes the commands in its order, and the
//! context is used by one thread at a time (the worker, or the application's thread while the worker is idle).
//!
//! A queued command must not read application memory when it runs: pointer arguments are copied when it is queued (uniform
//! values, buffer data), or are buffer offsets (vertex attribute pointers and draw indices, queued only while a buffer is
//! bound). A draw is queued only when no enabled attribute of the bound vertex array is client memory and, for an element
//! draw, an element array buffer is bound. The worker cannot be asked while it runs, so the dispatch keeps its own account
//! of that state ([`Shadow`]): taken from the context (`Context::threading_facts`) when it is idle, then followed through the
//! queued commands that change it, always on the safe side (a command that might fail leaves the account no less cautious).
//! The facts also say when the context must not be threaded at all (display list compilation, glBegin / glEnd, persistent,
//! coherent or pinned buffer memory, a debug callback, shared contexts): its commands then run on the application's thread.

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use gl_core::enums::{GL_ARRAY_BUFFER, GL_ELEMENT_ARRAY_BUFFER};
use gl_core::threading::{ClientArray, ThreadingFacts};
use gl_core::Context;

use crate::gen::commands::{COMMAND_NAMES, N_COMMANDS};
use crate::runtime::CURRENT;

/// The command number of a queued present (an embedder's swap, see [`queue_present`]).
const PRESENT: u32 = u32::MAX;

/// Bytes of the command ring of a context.
const RING_BYTES: usize = 4 << 20;
/// Pointer arguments up to this size are copied into the ring item (larger ones into an allocation the item holds).
const INLINE_DATA_MAX: usize = 16 << 10;
/// Closures larger than this are boxed (the ring holds a pointer).
const INLINE_MAX: usize = 256;
/// Spins of a waiting thread before it parks.
const SPINS: u32 = 2000;

/// Whether the threaded dispatch is on (`TWILIGHT_THREADED`, default on).
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // (Not in the browser build: wasm32-unknown-unknown has no threads, and no libc for the calls below.)
    !cfg!(all(target_arch = "wasm32", target_os = "unknown")) && *ON.get_or_init(|| std::env::var_os("TWILIGHT_THREADED").is_none_or(|v| v != "0"))
}

/// The queued effect of a command on the dispatch's account of the vertex array state, and what it needs of it to be queued.
#[derive(Clone, Copy, Debug)]
pub enum Mirror {
    /// `glBindBuffer(target, name)`.
    BindBuffer(u32, u32),
    /// `glBindVertexArray(name)`: queued for a vertex array object whose state the account holds.
    BindVao(u32),
    /// `glEnableVertexAttribArray(index)`.
    EnableAttrib(u32),
    /// `glDisableVertexAttribArray(index)`.
    DisableAttrib(u32),
    /// `glVertexAttrib(I)Pointer(index, size, type, normalized, stride, integer, pointer)`: queued while what is bound to
    /// GL_ARRAY_BUFFER is known. With a buffer, the attribute is a buffer attribute after it when it succeeds (checked as
    /// the context checks it, `ThreadingFacts::attrib_pointer_ok`), or when it was one before; without one it is queued only
    /// when it succeeds, and the attribute is then the client array at `pointer`.
    AttribPointer(u32, i32, u32, bool, i32, bool, usize),
    /// `glVertexAttribDivisor(index, divisor)`.
    Divisor(u32, u32),
}

/// The account of the vertex array state of a vertex array object: `Some(true)` / `Some(false)` are known, `None` unknown.
#[derive(Clone, Debug, Default)]
struct VaoShadow {
    /// Slots that may be enabled.
    enabled: u128,
    /// Slots whose binding may be client memory.
    client: u128,
    /// An element array buffer is bound.
    element: Option<bool>,
    /// `ThreadingFacts::client_layout`: the client arrays are where `clients` says.
    layout: bool,
    /// The client arrays by slot (`ThreadingFacts::clients`).
    clients: Vec<Option<ClientArray>>,
    /// The binding divisors by slot.
    divisors: Vec<u32>,
}

/// The dispatch's account of the state that decides what may be queued (see the module docs).
struct Shadow {
    /// The facts the account was taken from (its constants: what `glVertexAttribPointer` validates).
    facts: ThreadingFacts,
    safe: bool,
    bind_any: bool,
    vao: u32,
    cur: VaoShadow,
    /// A buffer is bound to GL_ARRAY_BUFFER.
    array: Option<bool>,
    /// The other vertex array objects (as they were when they were last bound).
    others: HashMap<u32, VaoShadow>,
    /// GL_ARRAY_BUFFER, GL_ELEMENT_ARRAY_BUFFER: the size of the store of zeros a queued `glBufferData` without data made of the
    /// buffer bound there, with nothing queued since that may have changed it or the binding (see [`try_map_orphan`]).
    orphan: [Option<u64>; 2],
    /// GL_ARRAY_BUFFER, GL_ELEMENT_ARRAY_BUFFER: the buffer bound there is mapped by a queued [`try_map_orphan`], and still bound.
    mapped: [bool; 2],
}

/// The index of `target` in `Shadow::orphan` and `Shadow::mapped`.
fn orphan_slot(target: u32) -> Option<usize> {
    match target {
        GL_ARRAY_BUFFER => Some(0),
        GL_ELEMENT_ARRAY_BUFFER => Some(1),
        _ => None,
    }
}

impl Shadow {
    fn from_facts(f: &ThreadingFacts, others: HashMap<u32, VaoShadow>) -> Shadow {
        let mut s = Shadow {
            facts: f.clone(),
            safe: f.safe,
            bind_any: f.bind_any,
            vao: f.vao,
            cur: VaoShadow {
                enabled: f.enabled,
                client: f.client,
                element: Some(f.element),
                layout: f.client_layout,
                clients: f.clients.clone(),
                divisors: f.divisors.clone(),
            },
            array: Some(f.array),
            others,
            orphan: [None; 2],
            mapped: [false; 2],
        };
        s.others.remove(&f.vao);
        s
    }

    fn allows(&self, m: Mirror) -> bool {
        let bit = |i: u32| if i < 128 { Some(1u128 << i) } else { None };
        match m {
            Mirror::BindBuffer(..) => true,
            Mirror::BindVao(n) => n == self.vao || self.others.contains_key(&n),
            Mirror::EnableAttrib(i) | Mirror::DisableAttrib(i) => i < 128,
            Mirror::AttribPointer(i, size, ty, normalized, stride, integer, pointer) => {
                bit(i).is_some()
                    && match self.array {
                        Some(true) => true,
                        Some(false) => self.facts.client_pointer_ok(self.vao, i, size, ty, normalized, stride, integer, pointer),
                        None => false,
                    }
            }
            Mirror::Divisor(..) => true,
        }
    }

    /// What binding `name` makes of a binding that is `old`: 0 binds nothing, another name binds it (or fails, which keeps
    /// the old binding: then the result is known only when that was a buffer too, or when any name binds).
    fn bound(&self, old: Option<bool>, name: u32) -> Option<bool> {
        if name == 0 {
            Some(false)
        } else if self.bind_any || old == Some(true) {
            Some(true)
        } else {
            None
        }
    }

    fn apply(&mut self, m: Mirror) {
        match m {
            Mirror::BindBuffer(GL_ARRAY_BUFFER, n) => {
                self.array = self.bound(self.array, n);
                (self.orphan[0], self.mapped[0]) = (None, false);
            }
            Mirror::BindBuffer(GL_ELEMENT_ARRAY_BUFFER, n) => {
                self.cur.element = self.bound(self.cur.element, n);
                (self.orphan[1], self.mapped[1]) = (None, false);
            }
            Mirror::BindBuffer(..) => {}
            Mirror::BindVao(n) => {
                (self.orphan[1], self.mapped[1]) = (None, false);
                if n != self.vao {
                    let next = self.others.remove(&n).unwrap_or_default();
                    self.others.insert(self.vao, std::mem::replace(&mut self.cur, next));
                    self.vao = n;
                }
            }
            Mirror::EnableAttrib(i) => self.cur.enabled |= 1u128 << i,
            Mirror::DisableAttrib(i) => self.cur.enabled &= !(1u128 << i),
            Mirror::AttribPointer(i, size, ty, normalized, stride, integer, pointer) => {
                let at = i as usize;
                if self.array == Some(true) {
                    if self.facts.attrib_pointer_ok(self.vao, i, size, ty, normalized, stride, integer) {
                        self.cur.client &= !(1u128 << i);
                        if let Some(c) = self.cur.clients.get_mut(at) {
                            *c = None;
                        }
                    }
                } else if pointer == 0 {
                    self.cur.client &= !(1u128 << i);
                    if let Some(c) = self.cur.clients.get_mut(at) {
                        *c = None;
                    }
                } else {
                    // (Checked by `allows`: the command succeeds.)
                    self.cur.client |= 1u128 << i;
                    let divisor = self.cur.divisors.get(at).copied().unwrap_or(0);
                    match self.cur.clients.get_mut(at) {
                        Some(c) => *c = Some(ClientArray::of_pointer(size, ty, stride, pointer, divisor)),
                        // (No account of the slot: its client array cannot be read here.)
                        None => self.cur.layout = false,
                    }
                }
            }
            Mirror::Divisor(i, d) => {
                // (The command sets the slot's binding to its own and that binding's divisor; it fails for an index past the
                // attributes, which no account holds.)
                if (i as usize) < self.facts.attrib_limit {
                    let at = i as usize;
                    if let Some(x) = self.cur.divisors.get_mut(at) {
                        *x = d;
                    }
                    if let Some(Some(c)) = self.cur.clients.get_mut(at) {
                        c.divisor = d;
                    }
                }
            }
        }
    }
}

/// The header of a queued command in the ring (the closure follows it, 16-byte aligned).
#[repr(C, align(16))]
struct Header {
    /// Bytes of the item (header included, a multiple of 16).
    size: u32,
    cmd: u32,
    /// Runs (`Some`) or drops (`None`) the closure at the given address; `None`: the rest of the ring up to its end is unused.
    call: Option<unsafe fn(*mut u8, Option<&mut Context>)>,
}

const HEADER: usize = std::mem::size_of::<Header>();

/// The ring of queued commands of a context, shared by the application's thread (the producer) and the worker.
struct Ring {
    buf: Box<[UnsafeCell<u128>]>,
    /// Bytes ever queued (the producer's position).
    tail: CacheLine<AtomicUsize>,
    /// Bytes ever run (the worker's position).
    head: CacheLine<AtomicUsize>,
    worker_sleeping: AtomicBool,
    /// The worker position the producer waits for (`usize::MAX`: none): the worker unparks it once it got there.
    app_wants: AtomicUsize,
    stop: AtomicBool,
    app: std::thread::Thread,
    ctx: SendPtr,
}

#[repr(align(64))]
struct CacheLine<T>(T);

impl<T> std::ops::Deref for CacheLine<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

#[derive(Clone, Copy)]
struct SendPtr(NonNull<Context>);
// SAFETY: the context is used by one thread at a time: the worker while commands are queued, the application's thread
// while the worker is idle (see the module docs); the registry's documentation says why handing it out is sound.
unsafe impl Send for SendPtr {}
// SAFETY: as above.
unsafe impl Sync for SendPtr {}

// SAFETY: the ring's bytes between `head` and `tail` belong to the worker, the others to the producer; the positions are
// published with release / acquire.
unsafe impl Sync for Ring {}
// SAFETY: as above.
unsafe impl Send for Ring {}

impl Ring {
    fn base(&self) -> *mut u8 {
        self.buf.as_ptr() as *mut u8
    }

    fn cap(&self) -> usize {
        self.buf.len() * 16
    }

    /// Waits (as the producer) until the worker ran the commands before position `want`; the worker unparks it then.
    fn wait_app(&self, want: usize) {
        for _ in 0..SPINS {
            if self.head.load(Ordering::Acquire) >= want {
                return;
            }
            std::hint::spin_loop();
        }
        self.app_wants.store(want, Ordering::SeqCst);
        while self.head.load(Ordering::SeqCst) < want {
            std::thread::park();
        }
        self.app_wants.store(usize::MAX, Ordering::Relaxed);
    }

    /// Waits until the worker ran everything queued.
    fn drain(&self) {
        let tail = self.tail.load(Ordering::Relaxed);
        self.wait_app(tail);
    }

    fn wake_worker(&self, worker: &std::thread::Thread) {
        if self.worker_sleeping.load(Ordering::SeqCst) {
            self.worker_sleeping.store(false, Ordering::Relaxed);
            worker.unpark();
        }
    }

    /// Queues `f` as command `cmd` (the producer).
    fn push<F: FnOnce(&mut Context) + Send + 'static>(&self, worker: &std::thread::Thread, cmd: usize, f: F) {
        if std::mem::size_of::<F>() > INLINE_MAX || std::mem::align_of::<F>() > 16 {
            let b = Box::new(f);
            self.push_inline(worker, cmd, move |c: &mut Context| (*b)(c));
        } else {
            self.push_inline(worker, cmd, f);
        }
    }

    /// [`Ring::push`] of a closure that fits an item.
    fn push_inline<F: FnOnce(&mut Context) + Send + 'static>(&self, worker: &std::thread::Thread, cmd: usize, f: F) {
        unsafe fn call<F: FnOnce(&mut Context)>(p: *mut u8, ctx: Option<&mut Context>) {
            // SAFETY: `p` holds an `F` written by `push`, read once.
            let f = unsafe { std::ptr::read(p as *mut F) };
            if let Some(ctx) = ctx {
                f(ctx);
            }
        }
        let need = HEADER + std::mem::size_of::<F>().next_multiple_of(16);
        let (at, end) = self.reserve(need);
        // SAFETY: `need` bytes from `at` are free and inside the ring; the header and the closure are 16-byte aligned.
        unsafe {
            let base = self.base();
            std::ptr::write(base.add(at) as *mut Header, Header { size: need as u32, cmd: cmd as u32, call: Some(call::<F>) });
            std::ptr::write(base.add(at + HEADER) as *mut F, f);
        }
        self.publish(worker, end);
    }

    /// Queues `g` as command `cmd` with a copy of `data` in the item (`g` receives it; `None`: no data). `g` must fit an item
    /// and `data` be small (see `push_copy`).
    fn push_data<T: Copy, G: FnOnce(&mut Context, Option<&[T]>) + Send + 'static>(&self, worker: &std::thread::Thread, cmd: usize, data: Option<&[T]>, g: G) {
        const { assert!(std::mem::align_of::<T>() <= 16) };
        let gsize = std::mem::size_of::<G>().next_multiple_of(16);
        unsafe fn call<T: Copy, G: FnOnce(&mut Context, Option<&[T]>)>(p: *mut u8, ctx: Option<&mut Context>) {
            let gsize = std::mem::size_of::<G>().next_multiple_of(16);
            // SAFETY: `p` holds a `G`, then the element count (`usize::MAX`: none), then the elements (16-byte aligned), written
            // by `push_data`; the closure is read once.
            unsafe {
                let g = std::ptr::read(p as *mut G);
                let n = std::ptr::read(p.add(gsize) as *const usize);
                let data = (n != usize::MAX).then(|| std::slice::from_raw_parts(p.add(gsize + 16) as *const T, n));
                if let Some(ctx) = ctx {
                    g(ctx, data);
                }
            }
        }
        let bytes = data.map_or(0, std::mem::size_of_val);
        let need = HEADER + gsize + 16 + bytes.next_multiple_of(16);
        let (at, end) = self.reserve(need);
        // SAFETY: `need` bytes from `at` are free and inside the ring, laid out as `call` reads them.
        unsafe {
            let base = self.base();
            std::ptr::write(base.add(at) as *mut Header, Header { size: need as u32, cmd: cmd as u32, call: Some(call::<T, G>) });
            let p = base.add(at + HEADER);
            std::ptr::write(p as *mut G, g);
            std::ptr::write(p.add(gsize) as *mut usize, data.map_or(usize::MAX, <[T]>::len));
            if let Some(d) = data {
                std::ptr::copy_nonoverlapping(d.as_ptr() as *const u8, p.add(gsize + 16), bytes);
            }
        }
        self.publish(worker, end);
    }

    /// Makes room for an item of `need` bytes (waiting for the worker when the ring is full): its offset in the ring and the
    /// producer position after it.
    fn reserve(&self, need: usize) -> (usize, usize) {
        let cap = self.cap();
        let mut tail = self.tail.load(Ordering::Relaxed);
        let room = cap - tail % cap;
        // (An item does not wrap: the rest of the ring is skipped when it does not fit there.)
        let total = if need <= room { need } else { room + need };
        if cap - (tail - self.head.load(Ordering::Acquire)) < total {
            // (Until a quarter of the ring is free: one wake-up for many commands.)
            self.wait_app((tail + total + cap / 4).saturating_sub(cap));
        }
        let base = self.base();
        if need > room {
            // SAFETY: the bytes from `tail` to the end of the ring are free (checked above) and 16-byte aligned.
            unsafe { std::ptr::write(base.add(tail % cap) as *mut Header, Header { size: room as u32, cmd: 0, call: None }) };
            tail += room;
        }
        (tail % cap, tail + need)
    }

    /// Publishes the items written up to producer position `end`.
    fn publish(&self, worker: &std::thread::Thread, end: usize) {
        self.tail.store(end, Ordering::SeqCst);
        self.wake_worker(worker);
    }

    /// The worker: runs the queued commands until stopped.
    fn work(self: Arc<Ring>) {
        let cap = self.cap();
        let base = self.base();
        let mut head = self.head.load(Ordering::Relaxed);
        loop {
            let tail = self.tail.load(Ordering::Acquire);
            if head == tail {
                if self.stop.load(Ordering::Acquire) {
                    return;
                }
                let mut spun = 0;
                while spun < SPINS && self.tail.load(Ordering::Acquire) == head && !self.stop.load(Ordering::Relaxed) {
                    std::hint::spin_loop();
                    spun += 1;
                }
                if spun == SPINS {
                    self.worker_sleeping.store(true, Ordering::SeqCst);
                    if self.tail.load(Ordering::SeqCst) == head && !self.stop.load(Ordering::SeqCst) {
                        std::thread::park();
                    }
                    self.worker_sleeping.store(false, Ordering::Relaxed);
                }
                continue;
            }
            while head != tail {
                let at = head % cap;
                // SAFETY: the producer wrote an item at `at` before publishing `tail` (acquired above).
                let h = unsafe { std::ptr::read(base.add(at) as *const Header) };
                if let Some(call) = h.call {
                    // SAFETY: the context is this thread's while commands are queued (see the module docs).
                    let ctx = unsafe { &mut *self.ctx.0.as_ptr() };
                    if h.cmd == PRESENT {
                        // SAFETY: the closure after the header was written by `push` for `call`.
                        unsafe { call(base.add(at + HEADER), Some(ctx)) };
                    } else {
                        // SAFETY: as above.
                        crate::runtime::run_deferred(ctx, h.cmd as usize, |ctx| unsafe { call(base.add(at + HEADER), ctx) });
                    }
                }
                head += h.size as usize;
                self.head.store(head, Ordering::SeqCst);
                if head >= self.app_wants.load(Ordering::SeqCst) {
                    self.app_wants.store(usize::MAX, Ordering::Relaxed);
                    self.app.unpark();
                }
            }
        }
    }
}

/// A set of CPUs (`cpu_set_t`).
type CpuSet = [u64; 16];

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
extern "C" {
    fn sched_getaffinity(pid: i32, size: usize, mask: *mut CpuSet) -> i32;
    fn sched_setaffinity(pid: i32, size: usize, mask: *const CpuSet) -> i32;
    fn sched_getcpu() -> i32;
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn set_affinity(c: &CpuSet) {
    // SAFETY: `c` is a valid CPU set of its size; pid 0 is the calling thread.
    unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), c) };
}

/// (The browser build has no threads to place.)
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn set_affinity(_: &CpuSet) {}

/// (The browser build: none.)
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn worker_cpus() -> Option<CpuSet> {
    None
}

/// The CPUs the worker runs on, on a processor with cores of different speeds (`None`: wherever the scheduler puts it).
/// Called on the application's thread: of the CPUs it may run on, the fastest ones (largest `cpuinfo_max_freq`), without
/// the core the application's thread is on now (its hyperthread siblings) when others remain. The worker does most of the
/// engine's work for the application's thread, which waits for it at a frame's end: on a slow core it holds the frame
/// back (0 A.D. ran at 191 instead of 250 frames per second when it landed on an efficiency core).
/// `TWILIGHT_WORKER_AFFINITY=0`: no choice.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn worker_cpus() -> Option<CpuSet> {
    if std::env::var_os("TWILIGHT_WORKER_AFFINITY").is_some_and(|v| v == "0") {
        return None;
    }
    let mut allowed: CpuSet = [0; 16];
    // SAFETY: `allowed` is a valid CPU set of its size; pid 0 is the calling thread.
    if unsafe { sched_getaffinity(0, std::mem::size_of::<CpuSet>(), &mut allowed) } != 0 {
        return None;
    }
    let read = |path: String| std::fs::read_to_string(path).ok();
    let mut freqs = Vec::new();
    for cpu in 0..1024usize {
        if allowed[cpu / 64] & (1 << (cpu % 64)) != 0 {
            let f: u64 = read(format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq"))?.trim().parse().ok()?;
            freqs.push((cpu, f));
        }
    }
    let top = freqs.iter().map(|x| x.1).max()?;
    if freqs.iter().all(|x| x.1 == top) {
        return None;
    }
    // SAFETY: no preconditions.
    let here = unsafe { sched_getcpu() };
    let siblings = if here >= 0 { read(format!("/sys/devices/system/cpu/cpu{here}/topology/thread_siblings_list")).unwrap_or_default() } else { String::new() };
    let mut busy: Vec<usize> = Vec::new();
    for part in siblings.trim().split(',').filter(|p| !p.is_empty()) {
        let mut ends = part.split('-').filter_map(|x| x.parse::<usize>().ok());
        if let Some(a) = ends.next() {
            busy.extend(a..=ends.next().unwrap_or(a));
        }
    }
    let mut set: CpuSet = [0; 16];
    let mut any = false;
    for pass in 0..2 {
        for &(cpu, f) in &freqs {
            if f == top && (pass == 1 || !busy.contains(&cpu)) {
                set[cpu / 64] |= 1 << (cpu % 64);
                any = true;
            }
        }
        if any {
            break;
        }
    }
    any.then_some(set)
}

/// The threaded dispatch of the current context of a thread (kept in `runtime::Current`).
pub(crate) struct Threaded {
    ring: Arc<Ring>,
    worker: Option<std::thread::JoinHandle<()>>,
    worker_thread: std::thread::Thread,
    /// The context the worker runs commands on.
    handle: u32,
    /// Commands were queued since the last drain.
    queued: bool,
    /// Commands queued in all (tests).
    pushed: u64,
    /// The ring position after the last queued present (see [`queue_present`]).
    last_present: Option<usize>,
    /// A command ran on the application's thread since the account was taken: take it again before queueing.
    stale: bool,
    shadow: Shadow,
}

impl Threaded {
    fn new(handle: u32, ctx: NonNull<Context>) -> Option<Threaded> {
        let ring = Arc::new(Ring {
            buf: (0..RING_BYTES / 16).map(|_| UnsafeCell::new(0u128)).collect(),
            tail: CacheLine(AtomicUsize::new(0)),
            head: CacheLine(AtomicUsize::new(0)),
            worker_sleeping: AtomicBool::new(false),
            app_wants: AtomicUsize::new(usize::MAX),
            stop: AtomicBool::new(false),
            app: std::thread::current(),
            ctx: SendPtr(ctx),
        });
        let r = ring.clone();
        let cpus = worker_cpus();
        let worker = std::thread::Builder::new()
            .name("twilight-gl".into())
            .spawn(move || {
                if let Some(c) = cpus {
                    set_affinity(&c);
                }
                r.work()
            })
            .ok()?;
        let worker_thread = worker.thread().clone();
        let shadow = Shadow { orphan: [None; 2], mapped: [false; 2], facts: ThreadingFacts::default(), safe: false, bind_any: false, vao: 0, cur: VaoShadow::default(), array: None, others: HashMap::new() };
        Some(Threaded { ring, worker: Some(worker), worker_thread, handle, queued: false, pushed: 0, last_present: None, stale: true, shadow })
    }

    fn drain(&mut self) {
        if self.queued {
            self.ring.drain();
            self.queued = false;
        }
    }

    fn push<F: FnOnce(&mut Context) + Send + 'static>(&mut self, cmd: usize, f: F) {
        self.ring.push(&self.worker_thread, cmd, f);
        self.queued = true;
        self.pushed += 1;
    }
}

impl Drop for Threaded {
    fn drop(&mut self) {
        self.drain();
        self.ring.stop.store(true, Ordering::SeqCst);
        self.worker_thread.unpark();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

/// Runs `f` with the threaded dispatch of this thread's current context when a command may be queued now (`None`: run it on
/// this thread). Takes the account of the context again when a command ran here since (the worker is idle then).
#[inline]
fn with_ready<R>(f: impl FnOnce(&mut Threaded) -> R) -> Option<R> {
    if !enabled() {
        return None;
    }
    CURRENT
        .try_with(|cur| {
            if cur.busy.get() {
                return None;
            }
            let (handle, ptr) = cur.ctx.get()?;
            // SAFETY: only this thread reaches its `Current`, and no reference into the slot outlives this call.
            let slot = unsafe { &mut *cur.threaded.get() };
            if slot.as_ref().is_some_and(|t| t.handle != handle) {
                *slot = None;
            }
            if slot.is_none() {
                *slot = Some(Box::new(Threaded::new(handle, ptr)?));
            }
            let t = slot.as_mut()?;
            if t.stale {
                // SAFETY: nothing is queued since the last drain (a command ran on this thread since, which drained the
                // ring), so the worker does not use the context; this thread runs no command now (`busy` is clear).
                debug_assert!(!t.queued);
                let facts = unsafe { ptr.as_ref() }.threading_facts();
                let others = std::mem::take(&mut t.shadow.others);
                t.shadow = Shadow::from_facts(&facts, others);
                t.stale = false;
            }
            if !t.shadow.safe {
                return None;
            }
            Some(f(t))
        })
        .ok()
        .flatten()
}

/// Queues command `cmd` (an index into `COMMAND_NAMES`), whose arguments `f` holds by value. `false`: not queued, the caller
/// runs it the ordinary way.
#[inline]
pub fn defer<F: FnOnce(&mut Context) + Send + 'static>(cmd: usize, f: F) -> bool {
    with_ready(|t| t.push(cmd, f)).is_some()
}

/// [`defer`] of a command that changes the vertex array state or depends on it (see [`Mirror`]).
#[inline]
pub fn defer_with<F: FnOnce(&mut Context) + Send + 'static>(cmd: usize, m: Mirror, f: F) -> bool {
    with_ready(|t| {
        if !t.shadow.allows(m) {
            return false;
        }
        t.shadow.apply(m);
        t.push(cmd, f);
        true
    })
    .unwrap_or(false)
}

/// What a draw command reads of the vertex arrays: its vertices, instances and indices.
#[derive(Clone, Copy, Debug)]
pub struct DrawShape {
    first: i64,
    count: i64,
    instances: i64,
    base_instance: i64,
    /// Element draws: the index type, the indices argument (a buffer offset or a client address) and the base vertex.
    index: Option<(u32, usize, i64)>,
}

impl DrawShape {
    pub fn arrays(first: i32, count: i32, instances: i32, base_instance: u32) -> DrawShape {
        DrawShape { first: i64::from(first), count: i64::from(count), instances: i64::from(instances), base_instance: i64::from(base_instance), index: None }
    }

    pub fn elements(count: i32, ty: u32, indices: usize, instances: i32, base_vertex: i32, base_instance: u32) -> DrawShape {
        DrawShape {
            first: 0,
            count: i64::from(count),
            instances: i64::from(instances),
            base_instance: i64::from(base_instance),
            index: Some((ty, indices, i64::from(base_vertex))),
        }
    }
}

/// Copies `len` bytes of this process's memory at `addr`, or `None` when they are not all readable (the kernel copies:
/// a bad address fails instead of faulting).
fn read_own_memory(addr: usize, len: usize) -> Option<Vec<u8>> {
    read_own_ranges(&[(addr, len)]).pop().flatten()
}

/// (The browser build has no kernel to ask: none is readable, so client arrays stay on the application's thread.)
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn read_own_ranges(ranges: &[(usize, usize)]) -> Vec<Option<Vec<u8>>> {
    ranges.iter().map(|_| None).collect()
}

/// [`read_own_memory`] of several ranges, in one call to the kernel when they are all readable.
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn read_own_ranges(ranges: &[(usize, usize)]) -> Vec<Option<Vec<u8>>> {
    #[repr(C)]
    struct IoVec {
        base: usize,
        len: usize,
    }
    extern "C" {
        // (C's `unsigned long`: 32 bits on wasm32, which the guest's libc.so declares.)
        fn process_vm_readv(pid: i32, local: *const IoVec, liovcnt: std::ffi::c_ulong, remote: *const IoVec, riovcnt: std::ffi::c_ulong, flags: std::ffi::c_ulong) -> isize;
        fn getpid() -> i32;
    }
    // (Asked each time: a forked child is another process.)
    // SAFETY: getpid has no preconditions.
    let pid = unsafe { getpid() };
    let mut out: Vec<Vec<u8>> = ranges.iter().map(|&(_, len)| Vec::with_capacity(len)).collect();
    let total: usize = ranges.iter().map(|r| r.1).sum();
    let read = |out: &mut [Vec<u8>], ranges: &[(usize, usize)]| -> isize {
        let local: Vec<IoVec> = out.iter_mut().zip(ranges).map(|(v, r)| IoVec { base: v.as_mut_ptr() as usize, len: r.1 }).collect();
        let remote: Vec<IoVec> = ranges.iter().map(|&(base, len)| IoVec { base, len }).collect();
        // SAFETY: each local vector is the capacity of its `Vec`; the kernel checks the remote ones.
        unsafe { process_vm_readv(pid, local.as_ptr(), local.len() as std::ffi::c_ulong, remote.as_ptr(), remote.len() as std::ffi::c_ulong, 0) }
    };
    if total == 0 || (ranges.len() <= 1024 && read(&mut out, ranges) == total as isize) {
        for (v, r) in out.iter_mut().zip(ranges) {
            // SAFETY: the kernel wrote all the bytes.
            unsafe { v.set_len(r.1) };
        }
        return out.into_iter().map(Some).collect();
    }
    // (One by one: the readable ones are copied.)
    out.into_iter()
        .zip(ranges)
        .map(|(mut v, r)| {
            if r.1 == 0 || read(std::slice::from_mut(&mut v), std::slice::from_ref(r)) == r.1 as isize {
                // SAFETY: as above.
                unsafe { v.set_len(r.1) };
                Some(v)
            } else {
                None
            }
        })
        .collect()
}

/// The client memory a queued draw reads, copied when it was queued: served to the context's reads of client addresses
/// (`Context::set_read_client_memory`) while the draw runs.
struct ClientCopies(Vec<(usize, Vec<u8>)>);

impl ClientCopies {
    fn read(&self, addr: usize, len: usize) -> Option<Vec<u8>> {
        let end = addr.checked_add(len)?;
        self.0.iter().find(|(a, d)| addr >= *a && end <= *a + d.len()).map(|(a, d)| d[addr - a..end - a].to_vec())
    }
}

/// The copies of the client memory a draw of `shape` reads with the account `s` (`Some(empty)`: none), or `None` when the
/// draw must run on the application's thread (what it reads is not known here, or the indices are in a buffer while
/// client arrays need their range).
fn client_reads(s: &VaoShadow, shape: &DrawShape) -> Option<Vec<(usize, Vec<u8>)>> {
    let needs = s.enabled & s.client;
    let mut copies = Vec::new();
    // Without vertices or instances: queued only when it could read no client memory anyway.
    if shape.count <= 0 || shape.instances <= 0 {
        let client_indices = shape.index.is_some() && s.element != Some(true);
        return (needs == 0 && !client_indices).then_some(copies);
    }
    let mut range = None;
    match shape.index {
        None => {
            if needs != 0 {
                if shape.first < 0 {
                    return None;
                }
                range = Some((shape.first, shape.first + shape.count - 1));
            }
        }
        Some((ty, ptr, bv)) => match s.element? {
            true => {
                if needs != 0 {
                    return None;
                }
            }
            false => {
                let size = match ty {
                    gl_core::enums::GL_UNSIGNED_BYTE => 1usize,
                    gl_core::enums::GL_UNSIGNED_SHORT => 2,
                    gl_core::enums::GL_UNSIGNED_INT => 4,
                    _ => 0,
                };
                if size == 0 || ptr == 0 {
                    // (No indices are read: the draw fails or draws nothing.)
                    return if needs == 0 { Some(copies) } else { None };
                }
                let n = usize::try_from(shape.count).ok()?;
                let bytes = read_own_memory(ptr, n.checked_mul(size)?)?;
                if needs != 0 {
                    // The vertex range, as `compat::client_draw` takes it; an index that may be the restart index (the type's
                    // largest value) keeps the draw here.
                    let (mut lo, mut hi) = (u32::MAX, 0u32);
                    for c in bytes.chunks_exact(size) {
                        let v = match size {
                            1 => u32::from(c[0]),
                            2 => u32::from(u16::from_le_bytes([c[0], c[1]])),
                            _ => u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        };
                        if v == u32::MAX >> (32 - 8 * size as u32) {
                            return None;
                        }
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    range = Some(((i64::from(lo) + bv).max(0), (i64::from(hi) + bv).max(0)));
                }
                copies.push((ptr, bytes));
            }
        },
    }
    if needs != 0 {
        if !s.layout {
            return None;
        }
        let (lo, hi) = range?;
        let mut total = 0usize;
        let mut ranges = Vec::new();
        for slot in 0..128usize {
            if needs & (1u128 << slot) == 0 {
                continue;
            }
            let c = s.clients.get(slot).copied().flatten()?;
            if c.stride <= 0 {
                return None;
            }
            let (a, b) = if c.divisor != 0 {
                (shape.base_instance, shape.base_instance + (shape.instances - 1) / i64::from(c.divisor))
            } else {
                (lo, hi)
            };
            let start = c.base.checked_add(usize::try_from(a.checked_mul(c.stride)?).ok()?)?;
            let len = usize::try_from((b - a).checked_mul(c.stride)?.checked_add(c.bytes as i64)?).ok()?;
            total = total.checked_add(len)?;
            if total > COPY_MAX {
                return None;
            }
            ranges.push((start, len));
        }
        // A range that cannot be read keeps the draw on the application's thread: the range taken here can be larger than
        // what the draw reads (an index equal to a restart index other than the type's largest value counts here, but the
        // context skips it), so the draw itself may read only memory that is there (piglit primitive-restart DISABLE_VBO:
        // restart index 1000 * 1000 over 50 vertices on the stack).
        for (r, d) in ranges.iter().zip(read_own_ranges(&ranges)) {
            copies.push((r.0, d?));
        }
    }
    Some(copies)
}

/// Queues draw command `cmd` (`f` runs it, its indices argument a buffer offset or a client address as given): with the
/// client memory it reads copied (served to the context while it runs). `false`: it runs the ordinary way.
#[inline]
pub fn defer_draw<F: FnOnce(&mut Context) + Send + 'static>(cmd: usize, shape: DrawShape, f: F) -> bool {
    with_ready(|t| {
        let Some(copies) = client_reads(&t.shadow.cur, &shape) else { return false };
        if copies.is_empty() {
            t.push(cmd, f);
        } else {
            let copies = Arc::new(ClientCopies(copies));
            t.push(cmd, move |ctx: &mut Context| {
                let old = ctx.read_client_memory_hook();
                ctx.set_read_client_memory(Some(Arc::new(move |addr, len| copies.read(addr, len))));
                f(ctx);
                ctx.set_read_client_memory(old);
            });
        }
        true
    })
    .unwrap_or(false)
}

/// The most bytes of pointer arguments a queued command copies (a larger command runs on the application's thread).
const COPY_MAX: usize = 16 << 20;

/// [`defer`] of a command with one pointer argument of `n` elements at `ptr` (as the command reads it), which is copied: `g`
/// receives the copy (`None` for a null pointer). `false` for a negative or too large `n`: the command runs the ordinary way.
///
/// # Safety
/// As the command's: `ptr` is null or points to `n` readable elements.
#[inline]
pub unsafe fn defer_copy<T: Copy + Send + 'static, G: FnOnce(&mut Context, Option<&[T]>) + Send + 'static>(cmd: usize, ptr: *const T, n: i64, g: G) -> bool {
    let Ok(n) = usize::try_from(n) else { return false };
    if n.saturating_mul(std::mem::size_of::<T>()) > COPY_MAX {
        return false;
    }
    with_ready(|t| {
        // SAFETY: the caller's contract.
        let data = (!ptr.is_null()).then(|| unsafe { std::slice::from_raw_parts(ptr, n) });
        if std::mem::size_of::<G>() <= INLINE_MAX && n * std::mem::size_of::<T>() <= INLINE_DATA_MAX {
            t.ring.push_data(&t.worker_thread, cmd, data, g);
            t.queued = true;
            t.pushed += 1;
        } else {
            let data: Option<Vec<T>> = data.map(<[T]>::to_vec);
            t.push(cmd, move |ctx: &mut Context| g(ctx, data.as_deref()));
        }
    })
    .is_some()
}

/// The usages of `glBufferData`.
const USAGES: [u32; 9] = [0x88E0, 0x88E1, 0x88E2, 0x88E4, 0x88E5, 0x88E6, 0x88E8, 0x88E9, 0x88EA];

/// `glBufferData(target, size, data, usage)` (`g` runs it with a copy of the data): [`defer_copy`], which also notes a store
/// of zeros made without data for [`try_map_orphan`].
///
/// # Safety
/// As the command's: `data` is null or points to `size` readable bytes.
#[inline]
pub unsafe fn defer_buffer_data<G: FnOnce(&mut Context, Option<&[u8]>) + Send + 'static>(cmd: usize, target: u32, size: i64, data: *const u8, usage: u32, g: G) -> bool {
    // SAFETY: the caller's contract.
    if !unsafe { defer_copy(cmd, data, size, g) } {
        return false;
    }
    with_ready(|t| {
        let s = &mut t.shadow;
        if let Some(i) = orphan_slot(target) {
            let bound = if i == 0 { s.array } else { s.cur.element };
            // (It succeeds, as `Context::buffer_data` checks: a buffer is bound, the size and usage are valid, no store is
            // immutable; and it ends a mapping of the buffer.)
            let zeros = data.is_null() && bound == Some(true) && s.facts.orphan_maps && USAGES.contains(&usage) && size > 0 && (size as u64) <= (s.facts.max_buffer / 2).min(1 << 28);
            s.orphan[i] = zeros.then_some(size as u64);
            s.mapped[i] = false;
        }
    });
    true
}

/// A queued command writes the store of the buffer bound to `target` (`glBufferSubData`): it is no store of zeros.
#[inline]
pub fn note_buffer_write(target: u32) {
    let _ = CURRENT.try_with(|cur| {
        // SAFETY: only this thread reaches its `Current`, and no reference into the slot outlives this call.
        if let (Some(t), Some(i)) = (unsafe { &mut *cur.threaded.get() }.as_mut(), orphan_slot(target)) {
            t.shadow.orphan[i] = None;
        }
    });
}

/// `glMapBuffer(target, access)` (command `cmd`) of a store of zeros a queued `glBufferData` without data just made (see
/// `Shadow::orphan`): the mapping's memory is taken here (zeros, from the context's pool) and handed out, and the mapping
/// with it is queued (`Context::map_buffer_zeroed`). The command succeeds there: everything it checks is known here. `None`:
/// it runs the ordinary way.
pub fn try_map_orphan(cmd: usize, target: u32, access: u32) -> Option<*mut std::ffi::c_void> {
    // GL_READ_ONLY, GL_WRITE_ONLY, GL_READ_WRITE
    if !(0x88B8..=0x88BA).contains(&access) {
        return None;
    }
    let i = orphan_slot(target)?;
    with_ready(|t| {
        let size = t.shadow.orphan[i]?;
        let mut mem = t.shadow.facts.zero_pool.as_ref()?.take(usize::try_from(size).ok()?);
        let p = mem.as_mut_ptr();
        t.shadow.orphan[i] = None;
        t.shadow.mapped[i] = true;
        t.push(cmd, move |ctx: &mut Context| {
            let r = ctx.map_buffer_zeroed(target, access, mem);
            ctx.record(r);
        });
        Some(p.cast())
    })
    .flatten()
}

/// `glUnmapBuffer(target)` (command `cmd`) of a mapping of [`try_map_orphan`] (queued: it returns `GL_TRUE`, as the
/// command does for any mapping). `false`: it runs the ordinary way.
pub fn try_unmap(cmd: usize, target: u32) -> bool {
    let Some(i) = orphan_slot(target) else { return false };
    with_ready(|t| {
        if !t.shadow.mapped[i] {
            return false;
        }
        t.shadow.mapped[i] = false;
        t.push(cmd, move |ctx: &mut Context| {
            let r = ctx.unmap_buffer(gl_core::buffers::BufRef::Target(target)).map(|_| ());
            ctx.record(r);
        });
        true
    })
    .unwrap_or(false)
}

/// The commands after which the account of the vertex array objects other than the bound one is dropped: those that delete
/// vertex arrays or buffers, or change a vertex array by name.
fn forgets_vaos(cmd: usize) -> bool {
    static BITS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let bits = BITS.get_or_init(|| {
        let mut bits = vec![0u64; N_COMMANDS.div_ceil(64)];
        for (i, name) in COMMAND_NAMES.iter().enumerate() {
            let hit = ["glDeleteVertexArrays", "glDeleteBuffers", "glVertexArray", "glEnableVertexArray", "glDisableVertexArray", "glDeleteObject"]
                .iter()
                .any(|p| name.starts_with(p));
            if hit {
                bits[i / 64] |= 1 << (i % 64);
            }
        }
        bits
    });
    bits.get(cmd / 64).is_some_and(|w| w & (1 << (cmd % 64)) != 0)
}

/// Before a command runs on the application's thread (`cmd`; `usize::MAX`: an embedder's call): waits until the worker ran
/// everything queued, and marks the account to be taken again after it.
#[inline]
pub(crate) fn sync(cmd: usize) {
    let _ = CURRENT.try_with(|cur| {
        // SAFETY: only this thread reaches its `Current`, and no reference into the slot outlives this call.
        let slot = unsafe { &mut *cur.threaded.get() };
        if let Some(t) = slot.as_mut() {
            if t.queued {
                crate::runtime::count_drain(cmd);
            }
            t.drain();
            if !t.stale {
                // (The bound vertex array's account goes with the others: it is taken again from the context.)
                let cur = t.shadow.cur.clone();
                t.shadow.others.insert(t.shadow.vao, cur);
            }
            t.stale = true;
            if cmd != usize::MAX && forgets_vaos(cmd) {
                t.shadow.others.clear();
            }
        }
    });
}

/// Ends the threaded dispatch of this thread (it waits for the queued commands): before the current context changes, or
/// the thread lets it go.
pub(crate) fn shutdown(slot: &UnsafeCell<Option<Box<Threaded>>>) {
    // SAFETY: only the owning thread calls this, with no other reference into the slot.
    let t = unsafe { &mut *slot.get() }.take();
    drop(t);
}

/// The commands this thread queued for its current context so far (0 without threaded dispatch).
pub fn queued_commands() -> u64 {
    CURRENT
        .try_with(|cur| {
            // SAFETY: only this thread reaches its `Current`, and no reference into the slot outlives this call.
            unsafe { &*cur.threaded.get() }.as_ref().map_or(0, |t| t.pushed)
        })
        .unwrap_or(0)
}

/// Queues the embedder's present of context `handle` (`f`: the swap of its default framebuffer's buffers) when it is this
/// thread's current context and its commands are queued: the application goes on with its next frame while the worker
/// finishes this one. At most one present is queued: this waits until the worker ran the one before. `false`: not queued
/// (the caller presents the ordinary way, which waits for the worker).
pub fn queue_present<F: FnOnce(&mut Context) + Send + 'static>(handle: u32, f: F) -> bool {
    let current = CURRENT.try_with(|cur| cur.ctx.get().map(|(h, _)| h)).ok().flatten();
    if current != Some(handle) {
        return false;
    }
    with_ready(|t| {
        if let Some(p) = t.last_present {
            t.ring.wait_app(p);
        }
        // (As `runtime::with_context_present` runs it: an empty command scope, the swap, then the present's bookkeeping.)
        t.ring.push(&t.worker_thread, PRESENT as usize, move |ctx: &mut Context| {
            ctx.begin_gl_command_full(false, false, true);
            ctx.end_gl_command();
            f(ctx);
            ctx.after_present();
        });
        t.queued = true;
        t.last_present = Some(t.ring.tail.load(Ordering::Relaxed));
    })
    .is_some()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use gl_core::enums::*;
    use gl_core::{ContextAttribs, Profile};

    use super::queued_commands;
    use crate::gen::entry::*;
    use crate::runtime;

    fn context(profile: Profile) -> u32 {
        let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
        let h = runtime::create_context(adapter, &ContextAttribs { profile, ..ContextAttribs::default() }, 0).unwrap();
        assert!(runtime::make_current(h));
        h
    }

    fn done(h: u32) {
        runtime::make_current(0);
        runtime::destroy_context(h);
    }

    /// Queued state setters are seen by the queries that follow them, in order.
    #[test]
    fn queued_commands_run_before_a_query() {
        let h = context(Profile::Core);
        let before = queued_commands();
        let mut v = [0.0f32; 4];
        // SAFETY: plain values; `v` has room for GL_COLOR_CLEAR_VALUE.
        unsafe {
            glClearColor(0.25, 0.5, 0.75, 1.0);
            glClearColor(0.5, 0.25, 0.125, 0.0);
            glGetFloatv(GL_COLOR_CLEAR_VALUE, v.as_mut_ptr());
        }
        assert_eq!(v, [0.5, 0.25, 0.125, 0.0]);
        assert!(queued_commands() >= before + 2, "the setters were queued");
        // SAFETY: plain values.
        unsafe {
            glEnable(0x1234);
            assert_eq!(glGetError(), GL_INVALID_ENUM, "the error of a queued command");
            assert_eq!(glGetError(), GL_NO_ERROR);
        }
        done(h);
    }

    /// A queued upload holds a copy of the application's bytes: changing them after the call changes nothing.
    #[test]
    fn queued_buffer_data_is_a_copy() {
        let h = context(Profile::Core);
        let mut name = 0u32;
        let mut data = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut back = [0u8; 8];
        // SAFETY: `name`, `data` and `back` are valid for the sizes given.
        unsafe {
            glGenBuffers(1, &mut name);
            glBindBuffer(GL_ARRAY_BUFFER, name);
            glBufferData(GL_ARRAY_BUFFER, 8, data.as_ptr().cast(), GL_STATIC_DRAW);
            data.copy_from_slice(&[9; 8]);
            glBufferSubData(GL_ARRAY_BUFFER, 2, 2, data.as_ptr().cast());
            data.copy_from_slice(&[7; 8]);
            glGetBufferSubData(GL_ARRAY_BUFFER, 0, 8, back.as_mut_ptr().cast());
        }
        assert_eq!(back, [1, 2, 9, 9, 5, 6, 7, 8]);
        done(h);
    }

    /// Draws of client arrays and client indices are queued with copies of what they read; a draw of client arrays whose
    /// indices are in a buffer (their range unknown here) runs on the application's thread.
    #[test]
    fn draws_of_client_memory_are_queued_with_copies() {
        let h = context(Profile::Compatibility);
        let verts = [0.0f32; 12];
        let idx = [0u16, 1, 2];
        // SAFETY: the arrays outlive the draws that read them; the buffers have the sizes given.
        unsafe {
            glVertexAttribPointer(0, 4, GL_FLOAT, 0, 0, verts.as_ptr().cast());
            glEnableVertexAttribArray(0);
            let n = queued_commands();
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, idx.as_ptr().cast());
            assert_eq!(queued_commands(), n + 2, "client arrays and client indices: queued");
            let mut e = 0u32;
            glGenBuffers(1, &mut e);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, e);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, 6, idx.as_ptr().cast(), GL_STATIC_DRAW);
            let n = queued_commands();
            glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, std::ptr::null());
            assert_eq!(queued_commands(), n, "client arrays, indices in a buffer: runs here");
            let mut name = 0u32;
            glGenBuffers(1, &mut name);
            glBindBuffer(GL_ARRAY_BUFFER, name);
            glBufferData(GL_ARRAY_BUFFER, 48, verts.as_ptr().cast(), GL_STATIC_DRAW);
            glVertexAttribPointer(0, 4, GL_FLOAT, 0, 0, std::ptr::null());
            let n = queued_commands();
            glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, std::ptr::null());
            assert_eq!(queued_commands(), n + 1, "buffers only: queued");
            assert_eq!(glGetError(), GL_NO_ERROR);
        }
        done(h);
    }

    /// The data a queued draw of client memory uploads is what the memory held at the call, not what it holds later.
    #[test]
    fn a_queued_draw_reads_client_memory_as_it_was_at_the_call() {
        let run = |overwrite: bool| {
            let adapter = Arc::new(gpu::testing::NullAdapter::default());
            let shared: gpu::SharedAdapter = adapter.clone();
            let h = runtime::create_context(shared, &ContextAttribs { profile: Profile::Compatibility, ..ContextAttribs::default() }, 0).unwrap();
            assert!(runtime::make_current(h));
            let mut verts: Vec<f32> = (0..24).map(|i| i as f32 * 0.25).collect();
            let mut idx = vec![0u16, 1, 2, 3, 4, 5];
            // SAFETY: the arrays outlive the calls; the draws read 6 vertices of 4 floats and 6 indices.
            unsafe {
                glVertexAttribPointer(0, 4, GL_FLOAT, 0, 0, verts.as_ptr().cast());
                glEnableVertexAttribArray(0);
                glDrawArrays(GL_TRIANGLES, 0, 6);
                glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, idx.as_ptr().cast());
                if overwrite {
                    verts.iter_mut().for_each(|v| *v = -1.0);
                    idx.iter_mut().for_each(|v| *v = 0);
                }
                glFinish();
            }
            let writes: Vec<Vec<u8>> = adapter.submitted().into_iter().flat_map(|l| l.writes.into_iter().map(|w| w.data)).collect();
            done(h);
            writes
        };
        assert_eq!(run(false), run(true));
    }
    /// A mapping of a store just made without data is handed out here (queued) and uploads what the application wrote.
    #[test]
    fn mappings_of_orphaned_stores_are_queued_and_keep_the_writes() {
        let h = context(Profile::Compatibility);
        let mut name = 0u32;
        let mut back = vec![0u8; 300_000];
        // SAFETY: the buffer and the mapping have the sizes given; `back` has room for the read.
        unsafe {
            glGenBuffers(1, &mut name);
            glBindBuffer(GL_ARRAY_BUFFER, name);
            for round in 0..3u8 {
                glBufferData(GL_ARRAY_BUFFER, 300_000, std::ptr::null(), GL_STREAM_DRAW);
                let n = queued_commands();
                let p = glMapBuffer(GL_ARRAY_BUFFER, GL_WRITE_ONLY) as *mut u8;
                assert!(!p.is_null());
                assert_eq!(queued_commands(), n + 1, "the mapping is queued");
                assert!((0..300_000).all(|i| *p.add(i) == 0), "a store without data maps zeros");
                let at = 1000 + 50_000 * round as usize;
                for i in 0..100 {
                    *p.add(at + i) = round + 1;
                }
                assert_eq!(glUnmapBuffer(GL_ARRAY_BUFFER), 1);
                glGetBufferSubData(GL_ARRAY_BUFFER, 0, 300_000, back.as_mut_ptr().cast());
                assert!(back.iter().enumerate().all(|(i, &b)| b == if (at..at + 100).contains(&i) { round + 1 } else { 0 }), "round {round}");
            }
            assert_eq!(glGetError(), GL_NO_ERROR);
            // Not after the store was written: the ordinary way.
            glBufferData(GL_ARRAY_BUFFER, 16, std::ptr::null(), GL_STREAM_DRAW);
            glBufferSubData(GL_ARRAY_BUFFER, 0, 4, [1u8, 2, 3, 4].as_ptr().cast());
            let n = queued_commands();
            let p = glMapBuffer(GL_ARRAY_BUFFER, GL_READ_ONLY) as *const u8;
            assert_eq!(queued_commands(), n);
            assert_eq!(std::slice::from_raw_parts(p, 5), &[1, 2, 3, 4, 0]);
            glUnmapBuffer(GL_ARRAY_BUFFER);
        }
        done(h);
    }
}
