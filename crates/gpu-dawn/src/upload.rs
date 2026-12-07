//! Large queue writes through staging buffers of our own.
//!
//! `queue.writeBuffer` in Dawn copies the data into a 4 MiB ring of mappable memory, and a write larger than that, or one made
//! while the rings it has are still read by the GPU, gets a mappable buffer of its own. Dawn never sub-allocates mappable
//! memory: each such buffer is a dedicated allocation, mapped and later freed with kernel calls (`vkAllocateMemory`,
//! `vkMapMemory`, `vkFreeMemory`: ioctl, mmap, munmap), which a program that uploads several MiB per frame pays every frame.
//!
//! Writes of [`STAGE_MIN`] bytes or more are copied here into chunks of mappable memory that are kept: the data goes into a
//! mapped chunk, the copy into the destination is recorded, and the copies are submitted as a command buffer of their own
//! immediately before the next queue operation (in the same `queue.submit` as the next command buffer when that one is valid).
//! After the submission the chunks are mapped again and come back once the GPU is done with them.
//!
//! The order of queue operations is the one of the calls: while copies wait, every write is staged (a small one too), and
//! everything that puts work on the queue (a submission, a readback, `onSubmittedWorkDone`) submits the copies first. A
//! write Dawn would reject (unaligned, out of bounds, no COPY_DST usage) is made with `queue.writeBuffer`, so the error is
//! the same; a buffer is destroyed only after the copies into it were submitted (see `DawnAdapter::release`).

use std::collections::VecDeque;
use std::ptr::null;
use std::sync::Arc;

use crate::convert::*;
use crate::ffi::*;
use crate::futures::{map_userdata, on_map, OpState};

/// Writes at least this large are staged here.
pub(crate) const STAGE_MIN: usize = 64 << 10;
/// The size of a chunk (a larger write gets a chunk of the next power of two).
const CHUNK: u64 = 8 << 20;
/// Total size of the chunks kept (idle, in use and in flight); beyond it writes go to `queue.writeBuffer`.
const POOL_MAX_BYTES: u64 = 256 << 20;

/// A mapped chunk: `ptr` is its mapped range, `used` bytes of it hold data of copies not submitted yet.
struct Chunk {
    buffer: WGPUBuffer,
    cap: u64,
    ptr: *mut u8,
    used: u64,
}

/// A recorded copy: `len` bytes from `src` (a chunk) at `src_offset` to `dst` at `dst_offset`.
struct Copy {
    src: WGPUBuffer,
    src_offset: u64,
    dst: WGPUBuffer,
    dst_offset: u64,
    len: u64,
}

#[derive(Default)]
pub(crate) struct Uploads {
    /// Mapped chunks that hold nothing.
    idle: Vec<Chunk>,
    /// Mapped chunks that hold data of the recorded copies (the last one is filled next).
    open: Vec<Chunk>,
    /// Chunks whose copies were submitted: unmapped, waiting for their map request (made after the submission).
    unmapped: Vec<(WGPUBuffer, u64)>,
    /// Chunks with a map request in flight, oldest first.
    busy: VecDeque<(WGPUBuffer, u64, Arc<OpState>)>,
    copies: Vec<Copy>,
    /// Size of every chunk there is.
    bytes: u64,
}

impl Uploads {
    /// Whether copies wait for submission.
    pub(crate) fn pending(&self) -> bool {
        !self.copies.is_empty()
    }

    /// Stages a write of `data` into `dst` at `offset`; `false`: not staged (the caller uses `queue.writeBuffer`).
    ///
    /// # Safety
    /// `device` and `instance` are live and used under the main lock; `dst` is a live buffer (not null).
    pub(crate) unsafe fn stage(&mut self, device: WGPUDevice, instance: WGPUInstance, dst: WGPUBuffer, offset: u64, data: &[u8]) -> bool {
        let len = data.len() as u64;
        if len == 0 || len % 4 != 0 || offset % 4 != 0 {
            return false;
        }
        // SAFETY: `dst` is live (contract); getters only.
        let (size, usage) = unsafe { (wgpuBufferGetSize(dst), wgpuBufferGetUsage(dst)) };
        if usage & WGPUBufferUsage_CopyDst == 0 || offset.checked_add(len).is_none_or(|end| end > size) {
            return false;
        }
        // SAFETY: by this function's contract.
        let Some(at) = (unsafe { self.room(device, instance, len) }) else { return false };
        let chunk = self.open.last_mut().expect("room() leaves the chunk to fill last in `open`");
        // SAFETY: the chunk is mapped for writing over its whole size and `at + len <= cap`; the source does not overlap it.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), chunk.ptr.add(at as usize), data.len()) };
        chunk.used = at + len;
        self.copies.push(Copy { src: chunk.buffer, src_offset: at, dst, dst_offset: offset, len });
        true
    }

    /// Makes the last chunk of `open` one with `len` bytes free; returns where they start.
    ///
    /// # Safety
    /// As [`Uploads::stage`].
    unsafe fn room(&mut self, device: WGPUDevice, instance: WGPUInstance, len: u64) -> Option<u64> {
        if let Some(c) = self.open.last() {
            if c.cap - c.used >= len {
                return Some(c.used);
            }
        }
        if let Some(i) = self.idle_fit(len) {
            let c = self.idle.swap_remove(i);
            self.open.push(c);
            return Some(0);
        }
        // Chunks the GPU is done with come back (their map requests finish in submission order).
        if !self.busy.is_empty() {
            if !self.busy.front().is_some_and(|b| b.2.is_done()) {
                // SAFETY: the instance is live (contract); the map callbacks only touch their `OpState`.
                unsafe { wgpuInstanceProcessEvents(instance) };
            }
            // SAFETY: the chunks are live buffers of this adapter.
            unsafe { self.reclaim() };
            if let Some(i) = self.idle_fit(len) {
                let c = self.idle.swap_remove(i);
                self.open.push(c);
                return Some(0);
            }
        }
        let cap = if len > CHUNK { len.next_power_of_two() } else { CHUNK };
        if self.bytes + cap > POOL_MAX_BYTES {
            // Room is made by destroying idle chunks too small for this write.
            while self.bytes + cap > POOL_MAX_BYTES {
                let Some(c) = self.idle.pop() else { return None };
                self.bytes -= c.cap;
                // SAFETY: an idle chunk is owned here and not used by any recorded copy.
                unsafe {
                    wgpuBufferDestroy(c.buffer);
                    wgpuBufferRelease(c.buffer);
                }
            }
        }
        let mut desc: WGPUBufferDescriptor = zeroed();
        desc.label = sv("Twilight upload staging");
        desc.usage = (WGPUBufferUsage_MapWrite | WGPUBufferUsage_CopySrc) as WGPUBufferUsage;
        desc.size = cap;
        desc.mappedAtCreation = 1;
        crate::create::note_resource("buffer", "Twilight upload staging", cap);
        // SAFETY: the device is live (contract); `desc` outlives the call; a mapped-at-creation buffer's range is writable.
        unsafe {
            let buffer = wgpuDeviceCreateBuffer(device, &desc);
            if buffer.is_null() {
                return None;
            }
            let ptr = wgpuBufferGetMappedRange(buffer, 0, cap as usize) as *mut u8;
            if ptr.is_null() {
                wgpuBufferDestroy(buffer);
                wgpuBufferRelease(buffer);
                return None;
            }
            self.bytes += cap;
            self.open.push(Chunk { buffer, cap, ptr, used: 0 });
        }
        Some(0)
    }

    /// The smallest idle chunk that holds `len` bytes.
    fn idle_fit(&self, len: u64) -> Option<usize> {
        self.idle.iter().enumerate().filter(|(_, c)| c.cap >= len).min_by_key(|(_, c)| c.cap).map(|(i, _)| i)
    }

    /// Moves the chunks whose map request finished to `idle` (a failed one is destroyed).
    ///
    /// # Safety
    /// Under the main lock.
    unsafe fn reclaim(&mut self) {
        while self.busy.front().is_some_and(|b| b.2.is_done()) {
            let (buffer, cap, state) = self.busy.pop_front().expect("front checked");
            // SAFETY: the map request of this chunk succeeded (then its whole range is mapped for writing) or failed.
            unsafe {
                let ptr = if state.is_ok() { wgpuBufferGetMappedRange(buffer, 0, cap as usize) as *mut u8 } else { std::ptr::null_mut() };
                if ptr.is_null() {
                    self.bytes -= cap;
                    wgpuBufferDestroy(buffer);
                    wgpuBufferRelease(buffer);
                } else {
                    self.idle.push(Chunk { buffer, cap, ptr, used: 0 });
                }
            }
        }
    }

    /// The command buffer of the recorded copies (`None`: there are none); its chunks are unmapped. The caller submits it, then
    /// calls [`Uploads::submitted`].
    ///
    /// # Safety
    /// `device` is live and used under the main lock; every destination of a recorded copy is still a live buffer.
    pub(crate) unsafe fn take_command_buffer(&mut self, device: WGPUDevice) -> Option<WGPUCommandBuffer> {
        if self.copies.is_empty() {
            return None;
        }
        // SAFETY: by the contract; the chunks are mapped (unmapped once here) and owned by `open`.
        unsafe {
            for c in self.open.drain(..) {
                wgpuBufferUnmap(c.buffer);
                self.unmapped.push((c.buffer, c.cap));
            }
            let enc = wgpuDeviceCreateCommandEncoder(device, null());
            for c in self.copies.drain(..) {
                wgpuCommandEncoderCopyBufferToBuffer(enc, c.src, c.src_offset, c.dst, c.dst_offset, c.len);
            }
            let cb = wgpuCommandEncoderFinish(enc, null());
            wgpuCommandEncoderRelease(enc);
            crate::create::note_event("staged uploads submitted");
            Some(cb)
        }
    }

    /// After the submission of [`Uploads::take_command_buffer`]'s command buffer: the chunks are mapped again (they come back when
    /// the GPU is done with them).
    ///
    /// # Safety
    /// Under the main lock.
    pub(crate) unsafe fn submitted(&mut self) {
        for (buffer, cap) in self.unmapped.drain(..) {
            let state = Arc::new(OpState::default());
            let mut info: WGPUBufferMapCallbackInfo = zeroed();
            info.mode = WGPUCallbackMode_AllowProcessEvents;
            info.callback = Some(on_map);
            info.userdata1 = map_userdata(&state);
            // SAFETY: the chunk is live and unmapped; the callback's userdata is a counted `Arc` reference it reclaims.
            unsafe { wgpuBufferMapAsync(buffer, WGPUMapMode_Write, 0, cap as usize, info) };
            self.busy.push_back((buffer, cap, state));
        }
    }

    /// Destroys the idle chunks (and those whose map request finished): memory given back when the device runs out of it.
    ///
    /// # Safety
    /// `instance` is live and used under the main lock.
    pub(crate) unsafe fn trim(&mut self, instance: WGPUInstance) {
        // SAFETY: by the contract; the map callbacks only touch their `OpState`.
        unsafe {
            wgpuInstanceProcessEvents(instance);
            self.reclaim();
        }
        for c in self.idle.drain(..) {
            self.bytes -= c.cap;
            // SAFETY: an idle chunk is owned here and not used by any recorded copy.
            unsafe {
                wgpuBufferDestroy(c.buffer);
                wgpuBufferRelease(c.buffer);
            }
        }
    }

    /// Destroys every chunk (device teardown; recorded copies are dropped).
    ///
    /// # Safety
    /// Under the main lock, before the device is destroyed.
    pub(crate) unsafe fn clear(&mut self) {
        self.copies.clear();
        let all = self
            .idle
            .drain(..)
            .chain(self.open.drain(..))
            .map(|c| c.buffer)
            .chain(self.unmapped.drain(..).map(|u| u.0))
            .chain(self.busy.drain(..).map(|b| b.0))
            .collect::<Vec<_>>();
        for b in all {
            // SAFETY: each chunk is owned here and released once.
            unsafe {
                wgpuBufferDestroy(b);
                wgpuBufferRelease(b);
            }
        }
        self.bytes = 0;
    }
}
