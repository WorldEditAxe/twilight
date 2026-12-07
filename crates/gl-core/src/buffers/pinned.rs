//! AMD_pinned_memory: a buffer whose data store is application memory (`glBufferData` to
//! `GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD`). The application keeps writing that memory and the GPU must see the
//! writes; like a persistent write mapping, every submit first uploads the bytes that changed since the last
//! upload, so they land before the commands of the submission (the application fences between its writes and the
//! GPU use of the same bytes).

use super::data::write_range;
use crate::{Context, GlError, GlResult};

/// The application memory behind a buffer, and what the GPU buffer holds of it.
#[derive(Debug)]
pub(crate) struct Pinned {
    ptr: usize,
    uploaded: Vec<u8>,
}

impl Context {
    pub(crate) fn has_pinned_buffers(&self) -> bool {
        !self.buffers.pinned.is_empty()
    }

    /// Records that the data store of the buffer bound to `target` (just specified by `glBufferData`) is the `size`
    /// bytes at `ptr` (the application's memory, which must stay valid while the buffer is not respecified or deleted).
    pub fn pin_buffer_memory(&mut self, target: crate::types::GLenum, ptr: usize, size: u64) -> GlResult<()> {
        let name = self.resolve_buffer(super::BufRef::Target(target), "glBufferData", crate::enums::GL_INVALID_OPERATION)?;
        self.submit_store_init(name);
        let share = self.share_ref();
        let mut t = share.lock();
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation("glBufferData: not a buffer"))?;
        if b.size != size || size == 0 {
            return Ok(());
        }
        // SAFETY: the application passed `size` readable bytes at `ptr` to the glBufferData that sized the buffer.
        let uploaded = unsafe { std::slice::from_raw_parts(ptr as *const u8, size as usize) }.to_vec();
        b.pinned = Some(Pinned { ptr, uploaded });
        if !self.buffers.pinned.contains(&name) {
            self.buffers.pinned.push(name);
        }
        Ok(())
    }
}

/// Uploads the application's writes to pinned memory (before a submit).
pub(super) fn sync(ctx: &mut Context, immediate: bool) {
    if ctx.buffers.pinned.is_empty() {
        return;
    }
    let share = ctx.share_ref();
    let mut t = share.lock();
    let names = std::mem::take(&mut ctx.buffers.pinned);
    let mut keep = Vec::with_capacity(names.len());
    for name in names {
        let Some(b) = t.buffers.get_mut(name) else { continue };
        let Some(p) = b.pinned.as_mut() else { continue };
        keep.push(name);
        // SAFETY: the application keeps the memory valid while the buffer holds it (AMD_pinned_memory).
        let mem = unsafe { std::slice::from_raw_parts(p.ptr as *const u8, p.uploaded.len()) };
        let Some(lo) = mem.iter().zip(&p.uploaded).position(|(a, u)| a != u) else { continue };
        let hi = mem.iter().zip(&p.uploaded).rposition(|(a, u)| a != u).map_or(lo + 1, |h| h + 1);
        // Whole 4-byte words (the memory holds the neighbouring bytes).
        let lo = lo & !3;
        let hi = hi.next_multiple_of(4).min(mem.len());
        let bytes = mem[lo..hi].to_vec();
        p.uploaded[lo..hi].copy_from_slice(&bytes);
        write_range(&mut ctx.buffer_env(), b, lo as u64, &bytes, immediate);
    }
    keep.append(&mut ctx.buffers.pinned);
    ctx.buffers.pinned = keep;
}
