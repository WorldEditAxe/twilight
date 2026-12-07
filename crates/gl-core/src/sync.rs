//! Sync objects (GL 4.6 section 4.1): fences.
//!
//! A fence is a `queue.onSubmittedWorkDone` future created after submitting the recorded work. `GLsync` crosses
//! the C ABI as a pointer: the sync's name is the pointer value (name 0 is never used). The future is released
//! once it was observed signaled, or when the sync is deleted; `signaled` then stays true.

use gpu::{FutureId, WaitResult};

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// A fence sync object (shared between the contexts of a share group).
#[derive(Debug)]
pub struct Sync {
    /// The pending future; `None` once signaled.
    future: Option<FutureId>,
    signaled: bool,
}

impl Context {
    /// `glFenceSync`: submits the recorded work and returns the name of a sync that signals when it is done.
    pub fn fence_sync(&mut self, condition: GLenum, flags: u32) -> GlResult<u32> {
        if condition != GL_SYNC_GPU_COMMANDS_COMPLETE {
            return Err(GlError::invalid_enum("glFenceSync: invalid condition"));
        }
        if flags != 0 {
            return Err(GlError::invalid_value("glFenceSync: flags must be 0"));
        }
        self.submit();
        let future = self.adapter.on_submitted_work_done();
        let mut t = self.share.lock();
        let name = t.syncs.gen_names(1)[0];
        t.syncs.insert(name, Sync { future: Some(future), signaled: false });
        Ok(name)
    }

    /// `glDeleteSync`: 0 is ignored, any other name that is not a sync is `GL_INVALID_VALUE`.
    pub fn delete_sync(&mut self, sync: u32) -> GlResult<()> {
        if sync == 0 {
            return Ok(());
        }
        let removed = self.share.lock().syncs.remove(sync);
        match removed {
            Some(s) => {
                if let Some(f) = s.future {
                    self.adapter.release_future(f);
                }
                Ok(())
            }
            None => Err(GlError::invalid_value("glDeleteSync: not a sync object")),
        }
    }

    /// `glIsSync`.
    pub fn is_sync(&self, sync: u32) -> bool {
        self.share.lock().syncs.is_object(sync)
    }

    /// The pending future of a sync (`None` inside: already signaled).
    fn sync_future(&self, sync: u32, cmd: &str) -> GlResult<Option<FutureId>> {
        let t = self.share.lock();
        t.syncs
            .get(sync)
            .map(|s| s.future.filter(|_| !s.signaled))
            .ok_or_else(|| GlError::invalid_value(format!("{cmd}: invalid sync")))
    }

    /// Records that the future of `sync` completed and releases it.
    fn mark_signaled(&self, sync: u32, future: FutureId) {
        if let Some(s) = self.share.lock().syncs.get_mut(sync) {
            s.signaled = true;
            s.future = None;
        }
        self.adapter.release_future(future);
    }

    /// Whether the sync is signaled; polls its future (never blocks).
    fn poll_sync(&self, sync: u32, cmd: &str) -> GlResult<bool> {
        let Some(f) = self.sync_future(sync, cmd)? else { return Ok(true) };
        if self.adapter.poll(f) {
            self.mark_signaled(sync, f);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// `glClientWaitSync` (a blocking command): `GL_ALREADY_SIGNALED`, `GL_CONDITION_SATISFIED` or
    /// `GL_TIMEOUT_EXPIRED`. The error cases return `GL_WAIT_FAILED` at the C level: `GL_INVALID_VALUE` for an
    /// invalid sync or flags, `GL_CONTEXT_LOST` when the device was lost while waiting. A host that cannot block
    /// answers like a timeout 0 wait.
    pub fn client_wait_sync(&mut self, sync: u32, flags: u32, timeout: u64) -> GlResult<GLenum> {
        const CMD: &str = "glClientWaitSync";
        self.sync_future(sync, CMD)?;
        if flags & !GL_SYNC_FLUSH_COMMANDS_BIT != 0 {
            return Err(GlError::invalid_value(format!("{CMD}: invalid flags")));
        }
        if flags & GL_SYNC_FLUSH_COMMANDS_BIT != 0 {
            self.submit();
        }
        crate::buffers::poll_copy_backs(self);
        if self.poll_sync(sync, CMD)? {
            // A fence completion orders GPU work before the client wait, including
            // coherent mapped-buffer readbacks queued for that submission.
            crate::buffers::wait_copy_backs(self);
            // (A fence the application sees signaled: allocation failures are reported by now, see `Context::end_gl_command`.)
            self.out_of_memory_sync_point(CMD);
            return Ok(GL_ALREADY_SIGNALED);
        }
        if timeout == 0 {
            return Ok(GL_TIMEOUT_EXPIRED);
        }
        let Some(f) = self.sync_future(sync, CMD)? else { return Ok(GL_ALREADY_SIGNALED) };
        let r = crate::waitlog::timed(5, || self.adapter.wait(f, timeout));
        crate::buffers::poll_copy_backs(self);
        match r {
            WaitResult::Completed => {
                self.mark_signaled(sync, f);
                crate::buffers::wait_copy_backs(self);
                self.out_of_memory_sync_point(CMD);
                Ok(GL_CONDITION_SATISFIED)
            }
            WaitResult::TimedOut => Ok(GL_TIMEOUT_EXPIRED),
            WaitResult::WouldBlock => {
                Ok(if self.poll_sync(sync, CMD)? { GL_ALREADY_SIGNALED } else { GL_TIMEOUT_EXPIRED })
            }
            WaitResult::Lost => {
                let why = self.adapter.device_lost().map(|l| l.message).filter(|m| !m.is_empty());
                Err(GlError::context_lost(format!("{CMD}: the device was lost{}", why.map(|m| format!(" ({m})")).unwrap_or_default())))
            }
        }
    }

    /// The future an embedder can await until `sync` is signaled (`None`: signaled already, or not a sync). Never
    /// blocks; the browser facade's `glClientWaitSyncAsync` awaits it instead of suspending the wasm stack.
    pub fn sync_wait_future(&mut self, sync: u32) -> Option<FutureId> {
        crate::buffers::poll_copy_backs(self);
        self.poll_sync(sync, "glClientWaitSync").ok()?;
        self.sync_future(sync, "glClientWaitSync").ok().flatten()
    }

    /// `glWaitSync`: validation only (WebGPU queues execute in order, so the GPU never overtakes the fence).
    pub fn wait_sync(&mut self, sync: u32, flags: u32, timeout: u64) -> GlResult<()> {
        const CMD: &str = "glWaitSync";
        if !self.is_sync(sync) {
            return Err(GlError::invalid_value(format!("{CMD}: invalid sync")));
        }
        if flags != 0 {
            return Err(GlError::invalid_value(format!("{CMD}: flags must be 0")));
        }
        // (2^53 - 1: the JS spelling of the 64-bit constant, which a double cannot hold.)
        if timeout != GL_TIMEOUT_IGNORED && timeout != (1 << 53) - 1 {
            return Err(GlError::invalid_value(format!("{CMD}: timeout must be GL_TIMEOUT_IGNORED")));
        }
        Ok(())
    }

    /// `glGetSynciv` for one pname: `GL_OBJECT_TYPE`, `GL_SYNC_STATUS` (polls), `GL_SYNC_CONDITION` or
    /// `GL_SYNC_FLAGS`. Each has one value.
    pub fn get_sync_iv(&mut self, sync: u32, pname: GLenum) -> GlResult<i32> {
        const CMD: &str = "glGetSynciv";
        crate::buffers::poll_copy_backs(self);
        let signaled = self.poll_sync(sync, CMD)?;
        if signaled && pname == GL_SYNC_STATUS {
            self.out_of_memory_sync_point(CMD);
        }
        match pname {
            GL_OBJECT_TYPE => Ok(GL_SYNC_FENCE as i32),
            GL_SYNC_STATUS => Ok(if signaled { GL_SIGNALED } else { GL_UNSIGNALED } as i32),
            GL_SYNC_CONDITION => Ok(GL_SYNC_GPU_COMMANDS_COMPLETE as i32),
            GL_SYNC_FLAGS => Ok(0),
            _ => Err(GlError::invalid_enum(format!("{CMD}: invalid pname 0x{pname:04X}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;
    use crate::buffers::spy::*;
    use crate::context::test_context;

    #[test]
    fn fence_creation_validates_and_submits() {
        let (mut c, a) = test_context();
        assert_eq!(c.fence_sync(GL_SYNC_FLUSH_COMMANDS_BIT, 0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 1).unwrap_err().code, GL_INVALID_VALUE);
        c.clear(GL_COLOR_BUFFER_BIT).unwrap();
        assert!(a.submitted().is_empty());
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert_ne!(s, 0);
        assert_eq!(a.submitted().len(), 1, "creating a fence submits the recorded work");
        assert!(c.is_sync(s));
        assert!(!c.is_sync(s + 1));
        assert_ne!(c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap(), s);
    }

    #[test]
    fn delete_and_is_sync() {
        let (mut c, _) = test_context();
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert!(c.delete_sync(0).is_ok());
        assert_eq!(c.delete_sync(s + 100).unwrap_err().code, GL_INVALID_VALUE);
        assert!(c.delete_sync(s).is_ok());
        assert!(!c.is_sync(s));
        assert_eq!(c.delete_sync(s).unwrap_err().code, GL_INVALID_VALUE);
    }

    #[test]
    fn client_wait_results() {
        let (mut c, a) = test_context();
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        // The null adapter's futures are complete at once.
        assert_eq!(c.client_wait_sync(s, 0, 0).unwrap(), GL_ALREADY_SIGNALED);
        assert_eq!(c.client_wait_sync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 1_000_000).unwrap(), GL_ALREADY_SIGNALED);
        assert_eq!(c.client_wait_sync(s, 0x2, 0).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.client_wait_sync(s + 7, 0, 0).unwrap_err().code, GL_INVALID_VALUE);
        // The flush flag submits.
        c.clear(GL_COLOR_BUFFER_BIT).unwrap();
        let before = a.submitted().len();
        c.client_wait_sync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 0).unwrap();
        assert_eq!(a.submitted().len(), before + 1);
    }

    fn slow_context(mode: u8) -> Context {
        let (c, spy) = spy_context();
        spy.done.store(false, Ordering::SeqCst);
        spy.wait_mode.store(mode, Ordering::SeqCst);
        c
    }

    #[test]
    fn unsignaled_waits() {
        let mut c = slow_context(WAIT_TIMEOUT);
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert_eq!(c.get_sync_iv(s, GL_SYNC_STATUS).unwrap(), GL_UNSIGNALED as i32);
        assert_eq!(c.client_wait_sync(s, 0, 0).unwrap(), GL_TIMEOUT_EXPIRED);
        assert_eq!(c.client_wait_sync(s, 0, 5_000).unwrap(), GL_TIMEOUT_EXPIRED);

        let mut c = slow_context(WAIT_COMPLETES);
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert_eq!(c.client_wait_sync(s, 0, 0).unwrap(), GL_TIMEOUT_EXPIRED);
        assert_eq!(c.client_wait_sync(s, 0, GL_TIMEOUT_IGNORED).unwrap(), GL_CONDITION_SATISFIED);
        assert_eq!(c.get_sync_iv(s, GL_SYNC_STATUS).unwrap(), GL_SIGNALED as i32);
        assert_eq!(c.client_wait_sync(s, 0, 0).unwrap(), GL_ALREADY_SIGNALED);

        let mut c = slow_context(WAIT_LOST);
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert_eq!(c.client_wait_sync(s, 0, 1).unwrap_err().code, GL_CONTEXT_LOST);

        let mut c = slow_context(WAIT_WOULD_BLOCK);
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert_eq!(c.client_wait_sync(s, 0, 1).unwrap(), GL_TIMEOUT_EXPIRED);
    }

    #[test]
    fn sync_wait_future_is_the_pending_future_only() {
        let mut c = slow_context(WAIT_TIMEOUT);
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert!(c.sync_wait_future(s).is_some());
        assert!(c.sync_wait_future(s + 5).is_none());
        let (mut c, _) = test_context();
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert!(c.sync_wait_future(s).is_none(), "signaled");
    }

    #[test]
    fn wait_sync_validation() {
        let (mut c, _) = test_context();
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert!(c.wait_sync(s, 0, GL_TIMEOUT_IGNORED).is_ok());
        assert_eq!(c.wait_sync(s, 1, GL_TIMEOUT_IGNORED).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.wait_sync(s, 0, 5).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.wait_sync(s + 1, 0, GL_TIMEOUT_IGNORED).unwrap_err().code, GL_INVALID_VALUE);
    }

    #[test]
    fn get_sync_values() {
        let (mut c, _) = test_context();
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert_eq!(c.get_sync_iv(s, GL_OBJECT_TYPE).unwrap(), GL_SYNC_FENCE as i32);
        assert_eq!(c.get_sync_iv(s, GL_SYNC_CONDITION).unwrap(), GL_SYNC_GPU_COMMANDS_COMPLETE as i32);
        assert_eq!(c.get_sync_iv(s, GL_SYNC_FLAGS).unwrap(), 0);
        assert_eq!(c.get_sync_iv(s, GL_SYNC_STATUS).unwrap(), GL_SIGNALED as i32);
        assert_eq!(c.get_sync_iv(s, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get_sync_iv(s + 1, GL_SYNC_STATUS).unwrap_err().code, GL_INVALID_VALUE);
    }

    #[test]
    fn syncs_are_shared_between_contexts() {
        let (mut c, a) = test_context();
        let mut d = Context::new(a, &crate::ContextAttribs::default(), Some(c.share_group().clone()));
        let s = c.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0).unwrap();
        assert!(d.is_sync(s));
        assert_eq!(d.client_wait_sync(s, 0, 0).unwrap(), GL_ALREADY_SIGNALED);
        d.delete_sync(s).unwrap();
        assert!(!c.is_sync(s));
    }
}
