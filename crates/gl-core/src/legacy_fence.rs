//! NV_fence and APPLE_fence: fence objects that are set and tested by name, over the sync objects of `sync.rs`.
//!
//! The fences are per context (GenFences / DeleteFences names are not shared). `glSetFence*` replaces the fence's
//! sync object by a fresh `glFenceSync`; testing polls it and finishing waits for it. `glIsFence*` is true once the
//! fence was set (NV_fence: a generated but unset name is not a fence).

use std::collections::HashMap;

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_ALL_COMPLETED_NV`: the only condition of NV_fence.
pub const ALL_COMPLETED_NV: GLenum = 0x84F2;
/// `GL_FENCE_STATUS_NV`.
pub const FENCE_STATUS_NV: GLenum = 0x84F3;
/// `GL_FENCE_CONDITION_NV`.
pub const FENCE_CONDITION_NV: GLenum = 0x84F4;
/// `GL_DRAW_PIXELS_APPLE`.
pub const DRAW_PIXELS_APPLE: GLenum = 0x8A0A;
/// `GL_FENCE_APPLE`.
pub const FENCE_APPLE: GLenum = 0x8A0B;

/// The fences of a context: name to the sync object of its last `glSetFence` (`None`: generated, not set).
#[derive(Default)]
pub(crate) struct LegacyFences {
    next: u32,
    fences: HashMap<u32, Option<u32>>,
}

impl Context {
    /// `glGenFencesNV` / `glGenFencesAPPLE`.
    pub fn gen_legacy_fences(&mut self, n: i32) -> GlResult<Vec<u32>> {
        if n < 0 {
            return Err(GlError::invalid_value("glGenFences: n < 0"));
        }
        let f = &mut self.legacy_fences;
        Ok((0..n)
            .map(|_| {
                f.next += 1;
                f.fences.insert(f.next, None);
                f.next
            })
            .collect())
    }

    /// `glDeleteFencesNV` / `glDeleteFencesAPPLE`: names that are not fences are ignored.
    pub fn delete_legacy_fences(&mut self, names: &[u32]) -> GlResult<()> {
        for &name in names {
            if let Some(Some(sync)) = self.legacy_fences.fences.remove(&name) {
                let _ = self.delete_sync(sync);
            }
        }
        Ok(())
    }

    /// `glIsFenceNV` / `glIsFenceAPPLE`.
    pub fn is_legacy_fence(&self, name: u32) -> bool {
        matches!(self.legacy_fences.fences.get(&name), Some(Some(_)))
    }

    /// `glSetFenceNV` / `glSetFenceAPPLE`: `condition` is `None` for APPLE_fence.
    pub fn set_legacy_fence(&mut self, name: u32, condition: Option<GLenum>) -> GlResult<()> {
        if condition.is_some_and(|c| c != ALL_COMPLETED_NV) {
            return Err(GlError::invalid_enum("glSetFenceNV: condition must be GL_ALL_COMPLETED_NV"));
        }
        if !self.legacy_fences.fences.contains_key(&name) {
            return Err(GlError::invalid_operation("glSetFence: not a fence"));
        }
        let sync = self.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0)?;
        if let Some(Some(old)) = self.legacy_fences.fences.insert(name, Some(sync)) {
            let _ = self.delete_sync(old);
        }
        Ok(())
    }

    /// The sync object of a fence that was set.
    fn legacy_fence_sync(&self, name: u32, cmd: &str) -> GlResult<u32> {
        match self.legacy_fences.fences.get(&name) {
            Some(Some(sync)) => Ok(*sync),
            Some(None) => Err(GlError::invalid_operation(format!("{cmd}: the fence was not set"))),
            None => Err(GlError::invalid_operation(format!("{cmd}: not a fence"))),
        }
    }

    /// `glTestFenceNV` / `glTestFenceAPPLE`: whether the work before the fence is done (never waits).
    pub fn test_legacy_fence(&mut self, name: u32) -> GlResult<bool> {
        let sync = self.legacy_fence_sync(name, "glTestFence")?;
        Ok(self.client_wait_sync(sync, GL_SYNC_FLUSH_COMMANDS_BIT, 0)? != GL_TIMEOUT_EXPIRED)
    }

    /// `glFinishFenceNV` / `glFinishFenceAPPLE`: waits for the work before the fence.
    pub fn finish_legacy_fence(&mut self, name: u32) -> GlResult<()> {
        let sync = self.legacy_fence_sync(name, "glFinishFence")?;
        match self.client_wait_sync(sync, GL_SYNC_FLUSH_COMMANDS_BIT, u64::MAX)? {
            GL_TIMEOUT_EXPIRED => Err(GlError::invalid_operation("glFinishFence: the wait timed out")),
            _ => Ok(()),
        }
    }

    /// `glGetFenceivNV`.
    pub fn get_legacy_fence_iv(&mut self, name: u32, pname: GLenum) -> GlResult<i32> {
        match pname {
            FENCE_STATUS_NV => {
                let sync = self.legacy_fence_sync(name, "glGetFenceivNV")?;
                Ok(i32::from(self.client_wait_sync(sync, GL_SYNC_FLUSH_COMMANDS_BIT, 0)? != GL_TIMEOUT_EXPIRED))
            }
            FENCE_CONDITION_NV => {
                self.legacy_fence_sync(name, "glGetFenceivNV")?;
                Ok(ALL_COMPLETED_NV as i32)
            }
            _ => Err(GlError::invalid_enum("glGetFenceivNV: invalid pname")),
        }
    }

    /// `glTestObjectAPPLE` / `glFinishObjectAPPLE` for `GL_DRAW_PIXELS_APPLE` (the pixel transfers submitted so far) and
    /// `GL_FENCE_APPLE`; `wait` finishes instead of testing.
    pub fn apple_object_fence(&mut self, object: GLenum, name: u32, wait: bool) -> GlResult<bool> {
        match object {
            FENCE_APPLE => {
                if wait {
                    self.finish_legacy_fence(name).map(|()| true)
                } else {
                    self.test_legacy_fence(name)
                }
            }
            DRAW_PIXELS_APPLE => {
                let sync = self.fence_sync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0)?;
                let r = self.client_wait_sync(sync, GL_SYNC_FLUSH_COMMANDS_BIT, if wait { u64::MAX } else { 0 });
                let _ = self.delete_sync(sync);
                Ok(r? != GL_TIMEOUT_EXPIRED)
            }
            _ => Err(GlError::invalid_enum("glTestObjectAPPLE: invalid object")),
        }
    }
}
