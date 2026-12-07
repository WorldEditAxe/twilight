//! The lock of a share group's tables. A draw locks the tables dozens of times (each step that reads an object locks
//! them for the read), and a mutex's lock and unlock cost a quarter of a draw's time. Within a GL command of a context
//! that shares its group with no other context ([`TablesLock::begin_command`] with `sticky`), the first lock of the
//! command keeps the tables locked until [`TablesLock::end_command`]: the later locks of the command only find this
//! thread the owner. With shared contexts it is an ordinary mutex (a lock is released when its guard drops).
//!
//! One guard at a time: locking the tables again on a thread that holds a guard panics (a mutex would deadlock), so a
//! guard never aliases another. The compiler thread works for the GL thread while that thread waits for it
//! (`compile_stack`): [`lend`] hands it the tables the GL thread keeps locked, [`Lent::adopt`] makes it their owner and
//! [`Lent::restore`] gives them back.
//!
//! A thread is known by `pthread_self` (no thread-local access: in a shared library each costs a call); the one
//! thread-local is the lock a command keeps, for [`lend`].

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

#[cfg(unix)]
fn token() -> usize {
    extern "C" {
        fn pthread_self() -> usize;
    }
    // SAFETY: pthread_self has no preconditions; a thread's value is nonzero and unique among live threads.
    unsafe { pthread_self() }
}

#[cfg(not(unix))]
fn token() -> usize {
    thread_local! {
        static TOKEN: u8 = const { 0 };
    }
    TOKEN.with(|t| t as *const u8 as usize)
}

/// A lock a command keeps: its address and the function that moves its owner (whatever its `T`).
type Kept = (usize, unsafe fn(usize, usize, usize));

thread_local! {
    /// The lock a command of this thread keeps: what [`lend`] lends.
    static KEPT: Cell<Option<Kept>> = const { Cell::new(None) };
}

/// A mutex that a GL command may keep for its whole duration (see the module docs).
pub struct TablesLock<T> {
    /// 0: free, 1: locked, 2: locked and a thread may wait.
    state: AtomicU32,
    /// The token of the owning thread (0: none).
    owner: AtomicUsize,
    /// The thread whose command keeps the lock past its guards (0: none; see `begin_command`).
    sticky_cmd: AtomicUsize,
    /// A guard of the owner is alive (only the owner reads or writes it).
    guarded: UnsafeCell<bool>,
    /// The owner keeps the lock past its guards until the end of its command (only the owner reads or writes it).
    sticky: UnsafeCell<bool>,
    wait: Mutex<()>,
    cv: Condvar,
    data: UnsafeCell<T>,
}

// SAFETY: the data is reached only through a guard, which the lock gives one thread at a time (as `Mutex<T>`).
unsafe impl<T: Send> Send for TablesLock<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for TablesLock<T> {}

impl<T: Default> Default for TablesLock<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> std::fmt::Debug for TablesLock<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TablesLock")
    }
}

impl<T> TablesLock<T> {
    pub fn new(data: T) -> Self {
        TablesLock {
            state: AtomicU32::new(0),
            owner: AtomicUsize::new(0),
            sticky_cmd: AtomicUsize::new(0),
            guarded: UnsafeCell::new(false),
            sticky: UnsafeCell::new(false),
            wait: Mutex::new(()),
            cv: Condvar::new(),
            data: UnsafeCell::new(data),
        }
    }

    /// The start of a GL command on this thread; `sticky`: the tables it locks stay locked until
    /// [`TablesLock::end_command`] (the context shares its group with no other).
    pub(crate) fn begin_command(&self, sticky: bool) {
        let me = token();
        if sticky {
            self.sticky_cmd.store(me, Ordering::Relaxed);
        } else if self.sticky_cmd.load(Ordering::Relaxed) == me {
            self.sticky_cmd.store(0, Ordering::Relaxed);
        }
    }

    /// The end of a GL command on this thread: releases the tables it kept.
    pub(crate) fn end_command(&self) {
        let me = token();
        if self.sticky_cmd.load(Ordering::Relaxed) == me {
            self.sticky_cmd.store(0, Ordering::Relaxed);
        }
        if self.owner.load(Ordering::Relaxed) != me {
            return;
        }
        // SAFETY: this thread owns the lock.
        let sticky = unsafe { &mut *self.sticky.get() };
        if *sticky {
            *sticky = false;
            let _ = KEPT.try_with(|k| k.set(None));
            // SAFETY: as above.
            if unsafe { !*self.guarded.get() } {
                self.raw_unlock();
            }
        }
    }

    /// Locks the data (see the module docs).
    pub fn lock(&self) -> TablesGuard<'_, T> {
        let me = token();
        if self.owner.load(Ordering::Relaxed) != me {
            self.raw_lock();
            self.owner.store(me, Ordering::Relaxed);
            if self.sticky_cmd.load(Ordering::Relaxed) == me {
                // SAFETY: this thread owns the lock.
                unsafe { *self.sticky.get() = true };
                KEPT.with(|k| k.set(Some((self as *const Self as usize, Self::move_owner))));
            }
        }
        // SAFETY: this thread owns the lock (`owner` is only ever set to a thread's own token, or handed over by `Lent`
        // while the previous owner waits).
        let guarded = unsafe { &mut *self.guarded.get() };
        assert!(!*guarded, "the share group's tables were locked twice on one thread");
        *guarded = true;
        TablesGuard { lock: self }
    }

    fn raw_lock(&self) {
        if self.state.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            return;
        }
        for _ in 0..64 {
            std::hint::spin_loop();
            if self.state.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                return;
            }
        }
        // The waiter holds `wait` from its swap to its wait, the unlocker takes `wait` to notify: no lost wake-up.
        let mut g = self.wait.lock().unwrap_or_else(|e| e.into_inner());
        while self.state.swap(2, Ordering::Acquire) != 0 {
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Releases the lock (by its owner, with no guard alive).
    fn raw_unlock(&self) {
        self.owner.store(0, Ordering::Relaxed);
        if self.state.swap(0, Ordering::Release) == 2 {
            let _g = self.wait.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_one();
        }
    }

    /// `KEPT`'s move of the owner (and of the command keeping it) of lock `addr` from thread `from` to thread `to`.
    unsafe fn move_owner(addr: usize, from: usize, to: usize) {
        // SAFETY: `addr` is the live lock a command of thread `from` keeps (`KEPT` is cleared at the command's end and
        // when the lock goes); `from` waits for `to` while it is moved.
        let lock = unsafe { &*(addr as *const Self) };
        if lock.owner.load(Ordering::Relaxed) == from {
            lock.owner.store(to, Ordering::Relaxed);
        }
        if lock.sticky_cmd.load(Ordering::Relaxed) == from {
            lock.sticky_cmd.store(to, Ordering::Relaxed);
        }
    }
}

impl<T> Drop for TablesLock<T> {
    fn drop(&mut self) {
        let me = self as *const Self as usize;
        let _ = KEPT.try_with(|k| {
            if k.get().is_some_and(|(a, _)| a == me) {
                k.set(None);
            }
        });
    }
}

/// The guard of [`TablesLock::lock`].
pub struct TablesGuard<'a, T> {
    lock: &'a TablesLock<T>,
}

impl<T> std::ops::Deref for TablesGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        // SAFETY: the guard is the only one (see `lock`), and its thread owns the lock.
        unsafe { &*self.lock.data.get() }
    }
}

impl<T> std::ops::DerefMut for TablesGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: as in `deref`.
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<T> Drop for TablesGuard<'_, T> {
    fn drop(&mut self) {
        // SAFETY: the guard's thread owns the lock.
        unsafe { *self.lock.guarded.get() = false };
        // SAFETY: as above.
        if unsafe { !*self.lock.sticky.get() } {
            self.lock.raw_unlock();
        }
    }
}

/// The lock a command of a thread keeps, lent to the compiler thread while the thread waits for it.
pub(crate) struct Lent {
    kept: Option<Kept>,
    from: usize,
}

/// Takes the lock this thread's command keeps, for the compiler thread (see the module docs).
pub(crate) fn lend() -> Lent {
    Lent { kept: KEPT.with(Cell::take), from: token() }
}

impl Lent {
    /// On the compiler thread: makes it the owner of the lent lock for the call.
    pub(crate) fn adopt(&self) {
        if let Some((addr, mv)) = self.kept {
            // SAFETY: a live lock the lending thread keeps (it waits for this thread).
            unsafe { mv(addr, self.from, token()) };
            KEPT.with(|k| k.set(self.kept));
        }
    }

    /// On the compiler thread, at the end of the call: forgets the lent lock (it stays locked). Returns its token for
    /// [`Lent::restore`].
    pub(crate) fn leave(&self) -> usize {
        KEPT.with(|k| k.set(None));
        token()
    }

    /// On the lending thread after the compiler thread ended (`by`: its token from [`Lent::leave`]): takes the lock
    /// back.
    pub(crate) fn restore(self, by: usize) {
        if let Some((addr, mv)) = self.kept {
            // SAFETY: a live lock this thread lent.
            unsafe { mv(addr, by, self.from) };
            KEPT.with(|k| k.set(self.kept));
        }
    }
}

/// This thread's token (for [`Lent::restore`]).
pub(crate) fn thread_token() -> usize {
    token()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn a_sticky_command_keeps_the_lock_until_its_end() {
        let l = Arc::new(TablesLock::new(0u32));
        l.begin_command(true);
        *l.lock() += 1;
        // The guard is gone, the lock is kept: another thread waits until the end of the command.
        let (l2, done) = (l.clone(), Arc::new(AtomicBool::new(false)));
        let d2 = done.clone();
        let h = std::thread::spawn(move || {
            *l2.lock() += 10;
            d2.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(Duration::from_millis(50));
        assert!(!done.load(Ordering::SeqCst));
        *l.lock() += 1;
        l.end_command();
        h.join().unwrap();
        assert!(done.load(Ordering::SeqCst));
        assert_eq!(*l.lock(), 12);
    }

    #[test]
    fn outside_a_command_a_guard_releases_the_lock() {
        let l = Arc::new(TablesLock::new(0u32));
        l.begin_command(false);
        *l.lock() += 1;
        let l2 = l.clone();
        std::thread::spawn(move || *l2.lock() += 1).join().unwrap();
        l.end_command();
        assert_eq!(*l.lock(), 2);
    }

    #[test]
    #[should_panic(expected = "locked twice")]
    fn a_second_guard_on_one_thread_panics() {
        let l = TablesLock::new(0u32);
        let _a = l.lock();
        let _b = l.lock();
    }

    #[test]
    fn the_compiler_thread_locks_what_the_command_keeps() {
        let l = TablesLock::new(0u32);
        l.begin_command(true);
        *l.lock() += 1;
        let r = crate::compile_stack::on_compiler_stack(|| {
            *l.lock() += 1;
            *l.lock()
        });
        assert_eq!(r, 2);
        *l.lock() += 1;
        l.end_command();
        assert_eq!(*l.lock(), 3);
    }

    #[test]
    fn a_dropped_lock_leaves_nothing_kept() {
        {
            let l = TablesLock::new(0u32);
            l.begin_command(true);
            *l.lock() += 1;
        }
        assert!(KEPT.with(Cell::get).is_none());
    }
}
