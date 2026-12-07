//! The "blocking allowed" scope: a GL command that needs a value now (`glReadPixels`, `glFinish`, ...) runs inside
//! [`allow_blocking`], and a backend's `GraphicsAdapter::wait` may then block (Dawn: always; the browser: only
//! inside an export wrapped in `WebAssembly.promising`, so `gpu-web` returns `WaitResult::WouldBlock` outside the
//! scope).

use std::cell::Cell;
use std::marker::PhantomData;

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    static TRY_SYNC: Cell<u32> = const { Cell::new(0) };
    static WOULD_BLOCK: Cell<bool> = const { Cell::new(false) };
}

/// RAII scope during which `GraphicsAdapter::wait` may block. Scopes nest; the guard stays on its thread.
#[must_use = "blocking is allowed only while the scope is alive"]
pub struct BlockingScope {
    _not_send: PhantomData<*const ()>,
}

/// Opens a scope in which the current thread may block on the GPU.
pub fn allow_blocking() -> BlockingScope {
    DEPTH.with(|d| d.set(d.get() + 1));
    BlockingScope { _not_send: PhantomData }
}

/// Whether the current thread is inside an [`allow_blocking`] scope.
pub fn blocking_allowed() -> bool {
    DEPTH.with(|d| d.get() > 0)
}

impl Drop for BlockingScope {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get() - 1));
    }
}

/// RAII scope of the "try synchronously" mode: `GraphicsAdapter::wait` must neither block nor suspend. A future that
/// is already complete still returns `Completed`; for a pending one the backend calls [`note_would_block`] and
/// returns `WaitResult::WouldBlock`, and the caller (the facade) re-runs the command in a blocking scope after
/// rolling back its effects. Opening the outermost scope clears the [`would_block_hit`] flag.
#[must_use = "the mode lasts only while the scope is alive"]
pub struct TrySyncScope {
    _not_send: PhantomData<*const ()>,
}

/// Opens a try-sync scope on the current thread.
pub fn try_sync() -> TrySyncScope {
    TRY_SYNC.with(|d| {
        if d.get() == 0 {
            WOULD_BLOCK.with(|w| w.set(false));
        }
        d.set(d.get() + 1);
    });
    TrySyncScope { _not_send: PhantomData }
}

impl Drop for TrySyncScope {
    fn drop(&mut self) {
        TRY_SYNC.with(|d| d.set(d.get() - 1));
    }
}

/// Whether the current thread is inside a [`try_sync`] scope.
pub fn try_sync_active() -> bool {
    TRY_SYNC.with(|d| d.get() > 0)
}

/// Records that a wait could not complete without blocking (called by backends in try-sync mode).
pub fn note_would_block() {
    WOULD_BLOCK.with(|w| w.set(true));
}

/// Whether [`note_would_block`] was called since the outermost [`try_sync`] scope opened.
pub fn would_block_hit() -> bool {
    WOULD_BLOCK.with(|w| w.get())
}

/// Deferred waits: the browser build without JSPI, when the caller of a Vulkan command is JavaScript (platform-web's
/// `js/vulkan.mjs`). A wait that cannot complete now does not suspend: the backend records the future with [`defer_wait`] and
/// returns `WaitResult::WouldBlock`, the command returns early, and its JavaScript caller awaits the future and calls the
/// command again (a *restart*), which finds it complete. So a command may wait only where nothing it did before the wait
/// would be wrong to do again: a wait after the command submitted GPU work, or inside a [`no_restart`] scope, is *fatal*
/// (the caller reports that the command needs JSPI). [`defer_after`] is a wait of a command that is complete (a present's
/// pacing): its caller awaits the future and returns. Backends and the engine call these only inside a [`defer`] scope.
#[derive(Default)]
struct Deferred {
    futures: Vec<u64>,
    /// Waits that asked for a restart.
    restarts: u32,
    restart: bool,
    fatal: bool,
    submitted: bool,
}

thread_local! {
    static DEFER: Cell<u32> = const { Cell::new(0) };
    static NO_RESTART: Cell<u32> = const { Cell::new(0) };
    static DEFERRED: std::cell::RefCell<Deferred> = std::cell::RefCell::new(Deferred::default());
}

/// RAII scope of the deferred-wait mode (see [`Deferred`]). Opening the outermost one clears what the last call recorded.
#[must_use = "the mode lasts only while the scope is alive"]
pub struct DeferScope {
    _not_send: PhantomData<*const ()>,
}

/// Opens a deferred-wait scope on the current thread.
pub fn defer() -> DeferScope {
    DEFER.with(|d| {
        if d.get() == 0 {
            DEFERRED.with(|s| *s.borrow_mut() = Deferred::default());
        }
        d.set(d.get() + 1);
    });
    DeferScope { _not_send: PhantomData }
}

impl Drop for DeferScope {
    fn drop(&mut self) {
        DEFER.with(|d| d.set(d.get() - 1));
    }
}

/// Whether the current thread is inside a [`defer`] scope.
pub fn defer_active() -> bool {
    DEFER.with(|d| d.get() > 0)
}

/// A wait for `future` that cannot complete now (called by backends in a [`defer`] scope): the command is to be run again
/// once it completes, or, after GPU work was submitted ([`defer_note_submit`]) or inside a [`no_restart`] scope, cannot be.
pub fn defer_wait(future: u64) {
    let fatal = NO_RESTART.with(|n| n.get() > 0);
    DEFERRED.with(|s| {
        let mut s = s.borrow_mut();
        if fatal || s.submitted {
            s.fatal = true;
        } else {
            s.restart = true;
            s.restarts += 1;
        }
        s.futures.push(future);
    });
}

/// The command is complete, and its caller waits for `future` before it returns (no restart).
pub fn defer_after(future: u64) {
    DEFERRED.with(|s| s.borrow_mut().futures.push(future));
}

/// GPU work was submitted (called by backends in a [`defer`] scope): a later wait of the same command cannot restart it.
pub fn defer_note_submit() {
    DEFERRED.with(|s| s.borrow_mut().submitted = true);
}

/// How many waits asked for a restart since the outermost [`defer`] scope opened (a part of a command whose effects must not
/// stand when the command is run again compares it before and after, to undo them).
pub fn defer_restarts() -> u32 {
    DEFERRED.with(|s| s.borrow().restarts)
}

/// What the call recorded: `(futures, restart, fatal)`, and clears it.
pub fn take_deferred() -> (Vec<u64>, bool, bool) {
    DEFERRED.with(|s| {
        let s = std::mem::take(&mut *s.borrow_mut());
        (s.futures, s.restart, s.fatal)
    })
}

/// RAII scope in which a deferred wait cannot restart the command (it is fatal): work that is not to be done twice, such as
/// running a queue's batches.
#[must_use = "the scope lasts only while the guard is alive"]
pub struct NoRestartScope {
    _not_send: PhantomData<*const ()>,
}

pub fn no_restart() -> NoRestartScope {
    NO_RESTART.with(|n| n.set(n.get() + 1));
    NoRestartScope { _not_send: PhantomData }
}

impl Drop for NoRestartScope {
    fn drop(&mut self) {
        NO_RESTART.with(|n| n.set(n.get() - 1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scopes_nest_and_are_per_thread() {
        assert!(!blocking_allowed());
        {
            let _a = allow_blocking();
            assert!(blocking_allowed());
            {
                let _b = allow_blocking();
                assert!(blocking_allowed());
            }
            assert!(blocking_allowed());
            std::thread::spawn(|| assert!(!blocking_allowed())).join().unwrap();
        }
        assert!(!blocking_allowed());
    }

    #[test]
    fn try_sync_flag_resets_per_outer_scope() {
        assert!(!try_sync_active());
        {
            let _a = try_sync();
            assert!(try_sync_active() && !would_block_hit());
            note_would_block();
            {
                let _b = try_sync();
                assert!(would_block_hit(), "a nested scope keeps the flag");
            }
            assert!(would_block_hit());
        }
        assert!(!try_sync_active());
        let _c = try_sync();
        assert!(!would_block_hit(), "a new outermost scope clears it");
    }

    #[test]
    fn deferred_waits_restart_until_a_submit_or_a_no_restart_scope() {
        assert!(!defer_active());
        {
            let _d = defer();
            assert!(defer_active() && defer_restarts() == 0);
            defer_wait(3);
            defer_after(4);
            assert_eq!(defer_restarts(), 1);
            assert_eq!(take_deferred(), (vec![3, 4], true, false));
            {
                let _n = no_restart();
                defer_wait(5);
            }
            assert_eq!(take_deferred(), (vec![5], false, true));
            defer_note_submit();
            defer_wait(6);
            assert_eq!(take_deferred(), (vec![6], false, true));
        }
        assert!(!defer_active());
        defer_wait(7);
        let _e = defer();
        assert_eq!(take_deferred(), (vec![], false, false), "a new outermost scope clears it");
    }
}
