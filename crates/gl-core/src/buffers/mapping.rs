//! Buffer mappings (GL 4.6 section 6.3): `glMapBuffer*`, `glUnmapBuffer`, `glFlushMappedBufferRange`, and the
//! persistent and coherent mappings of ARB_buffer_storage.
//!
//! A mapping's memory is a boxed slice owned by the buffer (a stable address the entry point hands out). Reads
//! come from the shadow (or a blocking readback when the GPU wrote the buffer); writes are uploaded at unmap and
//! flush, as in the TS engine.
//!
//! **Persistent write mappings** (`GL_MAP_PERSISTENT_BIT`, with or without `GL_MAP_COHERENT_BIT`: being stricter
//! than required is fine) are different: the client may write at any time. Every submit first uploads the bytes
//! that changed since the last upload ([`before_submit`], by comparing with a copy kept in the mapping), with
//! `queue.writeBuffer`, so the writes land *before* the commands of the submission. That is what GL needs: the
//! application has to fence between its CPU writes and the GPU use of the same bytes, so a write made before the
//! commands that use it must be visible to them, and these commands are in the submission or a later one.
//!
//! **Coherent read mappings** (`PERSISTENT | COHERENT | READ`): the GPU may write the bytes while they are mapped.
//! After each submit ([`after_submit`]) a readback of the mapped range starts for every such buffer whose
//! version changed; [`poll_copy_backs`] applies the completed ones, merging in the bytes the GPU changed.

use std::sync::atomic::{AtomicU64, Ordering};

use gpu::{ReadSource, Readback};

use super::data::{write_range, write_range_unsynchronized};
use super::{BufRef, Buffer};
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_MIN_MAP_BUFFER_ALIGNMENT`: a pointer returned for `offset` is `offset` bytes past an address aligned to this.
pub(crate) const MAP_ALIGNMENT: u64 = 64;

/// A mapping's memory: a byte slice whose address is congruent to the mapping's buffer offset modulo
/// [`MAP_ALIGNMENT`] (what GL promises for the pointers of `glMapBuffer*`).
#[derive(Debug, Default)]
pub(crate) struct AlignedBuf {
    raw: Vec<u8>,
    start: usize,
    len: usize,
    /// The kernel's account of which pages the application wrote (see `dirty`); dropped before `raw` is freed.
    watch: Option<super::dirty::Watch>,
    /// A mapping of zeros from `ZeroPooled`: the kernel's account of the pages of all of `raw` written since the last look.
    raw_watch: Option<super::dirty::Watch>,
}

/// The memory of an unmapped mapping that started as zeros (a range of a buffer past its `shadow_dirty`: a store orphaned with
/// glBufferData(NULL) and mapped again, 0 A.D.'s dynamic vertex buffers), kept for the next mapping of zeros of the same size.
/// It is zeros outside `dirty` (offsets in `raw`), and the kernel watches its pages: the next mapping zeros `dirty` and the pages
/// written since (through a stale pointer), not all of it, and its unmap looks at the pages the application wrote, not all of
/// them. (Without the kernel's watch, the memory is not pooled.)
#[derive(Debug)]
pub(crate) struct ZeroPooled {
    buf: AlignedBuf,
    dirty: (usize, usize),
}

/// The memory of mappings of zeros kept for reuse ([`ZeroPooled`]), shared with the threaded dispatch, which takes the
/// memory of a mapping it hands out itself (see [`Context::map_buffer_zeroed`]).
#[derive(Clone, Debug, Default)]
pub struct ZeroPool(std::sync::Arc<std::sync::Mutex<Vec<ZeroPooled>>>);

impl ZeroPool {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<ZeroPooled>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `len` bytes of zeros at an address aligned to `GL_MIN_MAP_BUFFER_ALIGNMENT`, for [`Context::map_buffer_zeroed`].
    pub fn take(&self, len: usize) -> MapMemory {
        MapMemory(AlignedBuf::zeroed_pooled(&mut self.lock(), len, 0))
    }

    fn put(&self, buf: AlignedBuf, dirty: (usize, usize)) {
        let mut pool = self.lock();
        pool.push(ZeroPooled { buf, dirty });
        while pool.iter().map(|p| p.buf.raw.len()).sum::<usize>() > ZERO_POOL_BYTES {
            pool.remove(0);
        }
    }
}

/// The memory of a mapping of zeros the threaded dispatch hands out (see [`ZeroPool::take`]).
#[derive(Debug)]
pub struct MapMemory(AlignedBuf);

impl MapMemory {
    /// The address the application writes at.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// The most memory of mappings of zeros kept for reuse (`ZeroPooled`).
const ZERO_POOL_BYTES: usize = 64 << 20;

impl AlignedBuf {
    /// A copy of `data` at an address with `phase` (0..MAP_ALIGNMENT) modulo [`MAP_ALIGNMENT`].
    pub(crate) fn new(data: &[u8], phase: usize) -> AlignedBuf {
        let a = MAP_ALIGNMENT as usize;
        // (Each byte written once: the padding zeroed, the data copied.)
        let total = data.len() + 2 * a;
        let mut raw = Vec::with_capacity(total);
        let base = raw.as_ptr() as usize;
        let start = (phase + a - base % a) % a;
        raw.resize(start, 0);
        raw.extend_from_slice(data);
        raw.resize(total, 0);
        debug_assert_eq!(raw.as_ptr() as usize, base);
        AlignedBuf { raw, start, len: data.len(), watch: None, raw_watch: None }
    }

    /// [`AlignedBuf::new`] of `len` zeros.
    pub(crate) fn zeroed(len: usize, phase: usize) -> AlignedBuf {
        let a = MAP_ALIGNMENT as usize;
        let raw = vec![0u8; len + 2 * a];
        let base = raw.as_ptr() as usize;
        let start = (phase + a - base % a) % a;
        AlignedBuf { raw, start, len, watch: None, raw_watch: None }
    }

    /// [`AlignedBuf::zeroed`], from `pool` when it holds memory of this size (see [`ZeroPooled`]); a large new one is watched.
    pub(crate) fn zeroed_pooled(pool: &mut Vec<ZeroPooled>, len: usize, phase: usize) -> AlignedBuf {
        let a = MAP_ALIGNMENT as usize;
        if len < super::dirty::TRACK_MIN {
            return AlignedBuf::zeroed(len, phase);
        }
        if let Some(i) = pool.iter().position(|p| p.buf.raw.len() == len + 2 * a) {
            let ZeroPooled { mut buf, dirty } = pool.swap_remove(i);
            buf.raw[dirty.0..dirty.1].fill(0);
            // The pages written since the last look: ours just now, and whatever was written through a stale pointer to the
            // memory (undefined, but the memory must be zeros again). Looking protects them again.
            let mut written = Vec::new();
            let n = buf.raw.len();
            if buf.raw_watch.as_ref().is_some_and(|w| w.written(0, n, &mut written)) {
                for (lo, hi) in written {
                    let r = &mut buf.raw[lo.min(n)..hi.min(n)];
                    if nonzero_range(r).is_some() {
                        r.fill(0);
                    }
                }
            } else {
                buf.raw.fill(0);
                buf.raw_watch = None;
            }
            let base = buf.raw.as_ptr() as usize;
            buf.start = (phase + a - base % a) % a;
            buf.len = len;
            return buf;
        }
        let mut b = AlignedBuf::zeroed(len, phase);
        b.raw_watch = super::dirty::Watch::new(b.raw.as_ptr(), b.raw.len());
        b
    }

    /// For a buffer of [`AlignedBuf::zeroed_pooled`]: the first and one past the last byte that is not zero (what the
    /// application wrote), looking only at the pages written since the mapping began. `None` (and `Some(None)`: all zeros)
    /// when the kernel does not tell.
    fn nonzero_written(&self) -> Option<Option<(usize, usize)>> {
        let w = self.raw_watch.as_ref()?;
        let mut pages = Vec::new();
        if !w.written(self.start, self.start + self.len, &mut pages) {
            return None;
        }
        let (mut lo, mut hi) = (usize::MAX, 0);
        for (a, z) in pages {
            let (a, z) = (a.max(self.start) - self.start, z.min(self.start + self.len).saturating_sub(self.start));
            if a < z {
                if let Some((l, h)) = nonzero_range(&self[a..z]) {
                    lo = lo.min(a + l);
                    hi = hi.max(a + h);
                }
            }
        }
        Some((lo < hi).then_some((lo, hi)))
    }

    /// Starts watching the pages of a large mapping for the application's writes. The memory must be what the application
    /// has not yet written (the caller holds a copy of it). Mappings the kernel cannot watch stay unwatched.
    pub(crate) fn track(&mut self) {
        if self.watch.is_none() && self.len >= super::dirty::TRACK_MIN {
            self.watch = super::dirty::Watch::new(self.raw[self.start..].as_ptr(), self.len);
        }
        if std::env::var_os("TWILIGHT_MAPPING_LOG").is_some() {
            let how = if self.watch.is_some() { "its pages are watched" } else if self.len < super::dirty::TRACK_MIN { "too small to watch" } else { "the kernel does not watch it" };
            eprintln!("Twilight: persistent write mapping of {} bytes: {how}", self.len);
        }
    }

    /// Appends to `out` the ranges of `[from, to)` where the bytes may differ from what they were at the last call (the whole
    /// pages written meanwhile; the range itself when the mapping is not watched).
    pub(crate) fn written(&self, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        let mark = out.len();
        if !self.watch.as_ref().is_some_and(|w| w.written(from, to, out)) {
            out.truncate(mark);
            out.push((from, to));
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // (The watches end before the memory they watch is freed.)
        self.watch = None;
        self.raw_watch = None;
    }
}

impl std::ops::Deref for AlignedBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.raw[self.start..self.start + self.len]
    }
}

impl std::ops::DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.raw[self.start..self.start + self.len]
    }
}

static NEXT_MAP_ID: AtomicU64 = AtomicU64::new(1);

/// A mapped range of a buffer.
#[derive(Debug)]
pub struct Mapping {
    pub(crate) offset: u64,
    pub(crate) length: u64,
    /// The `GL_MAP_*` bits (`glMapBuffer` access enums are translated).
    pub(crate) access: u32,
    /// The client's memory.
    pub(crate) data: AlignedBuf,
    /// `data` started as the buffer's contents (not an invalidated range).
    known: bool,
    /// Distinguishes this mapping from later ones of the same buffer (copy-backs of an old one are dropped).
    id: u64,
    /// Persistent write mappings: the bytes the GPU has (what was last uploaded). Empty otherwise.
    uploaded: Vec<u8>,
    /// Coherent read mappings: the bytes last copied back from the GPU. Empty otherwise.
    gpu_synced: Vec<u8>,
    /// The buffer version the last copy-back was started for.
    copy_version: u64,
    copy_seq: u64,
    applied_seq: u64,
    /// Buffers of finished copy-backs (`CopyBack::base`), reused so a submit does not allocate the mapping's size.
    spare: Vec<Vec<u8>>,
}

impl Mapping {
    /// A persistent write mapping whose writes the GL must pick up by itself (compared before every submit, with the pages
    /// the kernel says were written). Not one with GL_MAP_FLUSH_EXPLICIT_BIT and without GL_MAP_COHERENT_BIT: its writes
    /// reach the buffer through `glFlushMappedBufferRange` only (GL 4.6 section 6.3.1: the unflushed ones are undefined, and a
    /// non-coherent mapping needs the flush or a barrier anyway). Ogre-Next maps its dynamic buffers so; scanning them before
    /// each of the ten submits of a frame was a tenth of Stunt Rally 3's main thread.
    fn persistent_write(&self) -> bool {
        let explicit_only = self.access & GL_MAP_FLUSH_EXPLICIT_BIT != 0 && self.access & GL_MAP_COHERENT_BIT == 0;
        self.access & GL_MAP_PERSISTENT_BIT != 0 && self.access & GL_MAP_WRITE_BIT != 0 && !explicit_only
    }

    fn coherent_read(&self) -> bool {
        // (Non-coherent persistent read mappings are copied back too: being stricter than required is fine, and
        // the stock CTS reads GPU-written bytes of such mappings after a memory barrier and `glFinish`. So are
        // persistent mappings without GL_MAP_READ_BIT: real drivers map plain memory and Piglit's
        // bufferstorage-persistent reads the bytes a GPU copy wrote through a write-only mapping.)
        self.access & GL_MAP_PERSISTENT_BIT != 0
    }
}

/// A copy-back of a coherent mapping in flight.
#[derive(Debug)]
pub(super) struct CopyBack {
    name: u32,
    map_id: u64,
    rb: Readback,
    /// Buffer offset of the readback's first byte.
    start: u64,
    seq: u64,
    /// The mapped range as the GPU started from it (what the client had uploaded when the work was submitted, or
    /// the last copy-back for a mapping the client cannot write): a byte that differs in the readback was written by
    /// the GPU, even if it equals what an earlier copy-back held.
    base: Vec<u8>,
}

/// The size of the pieces mappings are compared in: equal pieces are skipped by one slice comparison, the bytes of the
/// others are looked at (a streaming ring of megabytes changes in a part of one piece or two for each submit).
const COMPARE_BLOCK: usize = 4096;

/// The first and one past the last byte where `a` and `b` (of equal length) differ.
fn changed_range(a: &[u8], b: &[u8]) -> Option<(usize, usize)> {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let blocks = || a.chunks(COMPARE_BLOCK).zip(b.chunks(COMPARE_BLOCK));
    let first = blocks().position(|(x, y)| x != y)?;
    let last = blocks().rposition(|(x, y)| x != y)?;
    let (from, to) = (first * COMPARE_BLOCK, (first * COMPARE_BLOCK + COMPARE_BLOCK).min(a.len()));
    let lo = from + a[from..to].iter().zip(&b[from..to]).position(|(x, y)| x != y)?;
    let (from, to) = (last * COMPARE_BLOCK, (last * COMPARE_BLOCK + COMPARE_BLOCK).min(a.len()));
    let hi = from + a[from..to].iter().zip(&b[from..to]).rposition(|(x, y)| x != y)?;
    Some((lo, hi + 1))
}

/// The first and one past the last byte of `a` that is not zero ([`changed_range`] against zeros).
fn nonzero_range(a: &[u8]) -> Option<(usize, usize)> {
    static ZEROS: [u8; COMPARE_BLOCK] = [0; COMPARE_BLOCK];
    let nonzero = |x: &[u8]| x != &ZEROS[..x.len()];
    let first = a.chunks(COMPARE_BLOCK).position(nonzero)?;
    let last = a.chunks(COMPARE_BLOCK).rposition(nonzero)?;
    let (from, to) = (first * COMPARE_BLOCK, (first * COMPARE_BLOCK + COMPARE_BLOCK).min(a.len()));
    let lo = from + a[from..to].iter().position(|&x| x != 0)?;
    let (from, to) = (last * COMPARE_BLOCK, (last * COMPARE_BLOCK + COMPARE_BLOCK).min(a.len()));
    let hi = from + a[from..to].iter().rposition(|&x| x != 0)?;
    Some((lo, hi + 1))
}

/// Uploads the client's writes to persistent write mappings (the part of [`before_submit`] reads use too).
pub(super) fn sync_persistent(ctx: &mut Context) {
    sync_persistent_in(ctx, None);
}

/// Uploads the client's writes to the bytes `[lo, hi)` of the persistent write mapping of buffer `name`, and to nothing
/// else: what a command that reads only that range needs (a streaming engine copies hundreds of ranges out of one large
/// staging buffer for each frame, and comparing every mapping in full for each of them is quadratic). The other mappings are
/// looked at by the next submit, which is all the contract of a persistent mapping asks.
pub(super) fn sync_persistent_range(ctx: &mut Context, name: u32, lo: u64, hi: u64) {
    sync_persistent_in(ctx, Some((name, lo, hi)));
}

fn sync_persistent_in(ctx: &mut Context, only: Option<(u32, u64, u64)>) {
    if ctx.buffers.persistent.is_empty() {
        return;
    }
    let share = ctx.share_ref();
    let mut t = share.lock();
    let names = std::mem::take(&mut ctx.buffers.persistent);
    let mut keep = Vec::with_capacity(names.len());
    for name in names {
        if only.is_some_and(|(n, _, _)| n != name) {
            keep.push(name);
            continue;
        }
        let Some(b) = t.buffers.get_mut(name) else { continue };
        let Some(m) = b.mapping.as_mut().filter(|m| m.persistent_write()) else { continue };
        keep.push(name);
        // The part of the mapping that is compared (buffer offsets to mapping offsets).
        let n = m.data.len().min(m.uploaded.len());
        let (from, to) = match only {
            Some((_, lo, hi)) => (lo.saturating_sub(m.offset).min(n as u64) as usize, hi.saturating_sub(m.offset).min(n as u64) as usize),
            None => (0, n),
        };
        if from >= to {
            continue;
        }
        // The runs of bytes the application changed. Only the pages it wrote are looked at when the kernel tells which.
        let mut candidates = Vec::new();
        m.data.written(from, to, &mut candidates);
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (a, z) in candidates {
            let (a, z) = (a.min(n), z.min(n));
            if a < z {
                if let Some((lo, hi)) = changed_range(&m.data[a..z], &m.uploaded[a..z]) {
                    runs.push((a + lo, a + hi));
                }
            }
        }
        runs.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        for (lo, hi) in runs {
            match merged.last_mut() {
                // (Runs within a cache line of each other go up as one.)
                Some(last) if lo <= last.1 + 64 => last.1 = last.1.max(hi),
                _ => merged.push((lo, hi)),
            }
        }
        let before = b.version;
        for (lo, hi) in merged {
            let Some(m) = b.mapping.as_mut() else { break };
            // Widen to whole 4-byte words with the mapping's own bytes when it holds them: an unaligned write is
            // merged on the GPU by a command that is ordered after the recorded ones, but this upload must land
            // before them (see `put`).
            let first = (m.offset + lo as u64) & !3;
            let last = (m.offset + hi as u64).next_multiple_of(4);
            let (lo, hi) = if first >= m.offset && last <= m.offset + m.length { ((first - m.offset) as usize, (last - m.offset) as usize) } else { (lo, hi) };
            let bytes = m.data[lo..hi].to_vec();
            m.uploaded[lo..hi].copy_from_slice(&bytes);
            let offset = m.offset + lo as u64;
            write_range(&mut ctx.buffer_env(), b, offset, &bytes, true);
        }
        // (The GPU holds what the mapping holds now: these writes need no copy-back, unless something else changed the buffer
        // since the last one.)
        if b.version != before {
            if let Some(m) = b.mapping.as_mut().filter(|m| m.copy_version == before) {
                m.copy_version = b.version;
            }
        }
    }
    keep.append(&mut ctx.buffers.persistent);
    ctx.buffers.persistent = keep;
}

/// Before a submit: uploads the client's writes to persistent mappings.
pub(crate) fn before_submit(ctx: &mut Context) {
    sync_persistent(ctx);
    super::pinned::sync(ctx, true);
}

/// After a submit: starts copy-backs of coherent read mappings the submitted work may have written.
pub(crate) fn after_submit(ctx: &mut Context) {
    if ctx.buffers.coherent.is_empty() {
        return;
    }
    let share = ctx.share_ref();
    let mut t = share.lock();
    let names = std::mem::take(&mut ctx.buffers.coherent);
    let mut keep = Vec::with_capacity(names.len());
    for name in names {
        let Some(b) = t.buffers.get_mut(name) else { continue };
        let (Some(gpu), Some(m)) = (b.gpu, b.mapping.as_mut()) else { continue };
        if !m.coherent_read() {
            continue;
        }
        keep.push(name);
        if b.version == m.copy_version {
            continue;
        }
        m.copy_version = b.version;
        let start = m.offset & !3;
        let end = (m.offset + m.length).next_multiple_of(4).min(b.gpu_size);
        if end <= start {
            continue;
        }
        let rb = ctx.adapter.readback(&ReadSource::Buffer { buffer: gpu, offset: start, size: end - start });
        m.copy_seq += 1;
        let src = if m.uploaded.is_empty() { &m.gpu_synced } else { &m.uploaded };
        let mut base = m.spare.pop().unwrap_or_default();
        base.clear();
        base.extend_from_slice(src);
        ctx.buffers.pending.push(CopyBack { name, map_id: m.id, rb, start, seq: m.copy_seq, base });
    }
    keep.append(&mut ctx.buffers.coherent);
    ctx.buffers.coherent = keep;
}

/// Applies completed copy-backs to coherent read mappings (never blocks).
pub(crate) fn poll_copy_backs(ctx: &mut Context) {
    if ctx.buffers.pending.is_empty() {
        return;
    }
    let adapter = ctx.adapter.clone();
    let pending = std::mem::take(&mut ctx.buffers.pending);
    // The copy-backs that completed (polled before the out-of-memory count is read: it is exact for the creations before them).
    let mut done = Vec::with_capacity(pending.len());
    for cb in pending {
        if adapter.poll(cb.rb.future) {
            done.push(cb);
        } else {
            ctx.buffers.pending.push(cb);
        }
    }
    if done.is_empty() {
        return;
    }
    // A failed allocation is reported before the mapping can show what the work that used it did not write (see
    // `Context::end_gl_command`; published: never blocks).
    if let Some(e) = ctx.device_out_of_memory_published("coherent mapping read") {
        ctx.error(e);
    }
    let mut t = ctx.share.lock();
    for cb in done {
        let Some(bytes) = adapter.take_readback(cb.rb.id) else { continue };
        let Some(m) = t.buffers.get_mut(cb.name).and_then(|b| b.mapping.as_mut()).filter(|m| m.id == cb.map_id) else {
            continue;
        };
        let (Some(skip), n) = (m.offset.checked_sub(cb.start), m.length as usize) else { continue };
        let skip = skip as usize;
        if cb.seq < m.applied_seq || bytes.len() < skip + n {
            continue;
        }
        m.applied_seq = cb.seq;
        let gpu = &bytes[skip..skip + n];
        // Bytes the GPU changed since the work was submitted replace the mapping's; bytes the client wrote since its
        // last upload stay (the upload is on its way and wins).
        for (block, (g, base)) in gpu.chunks(COMPARE_BLOCK).zip(cb.base.chunks(COMPARE_BLOCK)).enumerate() {
            if g == base {
                continue;
            }
            for (j, (&g, &was)) in g.iter().zip(base).enumerate() {
                let i = block * COMPARE_BLOCK + j;
                if g != was && (m.uploaded.is_empty() || m.data[i] == m.uploaded[i]) {
                    m.data[i] = g;
                    if !m.uploaded.is_empty() {
                        m.uploaded[i] = g;
                    }
                }
            }
        }
        m.gpu_synced.copy_from_slice(gpu);
        if m.spare.len() < 2 {
            m.spare.push(cb.base);
        }
    }
}

/// Blocks until the copy-backs in flight completed and applies them (`glFinish`, `glMemoryBarrier`).
pub(crate) fn wait_copy_backs(ctx: &mut Context) {
    for f in copy_back_futures(ctx) {
        crate::waitlog::timed(0, || ctx.adapter.wait(f, u64::MAX));
    }
    poll_copy_backs(ctx);
}

/// `glMemoryBarrier` with `GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT`: the GPU's writes to persistently mapped buffers
/// become visible to the client's reads. Submits and waits for the copy-backs of the mappings the work wrote.
pub(crate) fn client_mapped_barrier(ctx: &mut Context) {
    if ctx.buffers.coherent.is_empty() || gpu::try_sync_active() {
        return;
    }
    ctx.submit();
    wait_copy_backs(ctx);
}

/// The futures of the copy-backs in flight (what a deferred `glFinish` waits for besides the queue).
pub(crate) fn copy_back_futures(ctx: &Context) -> Vec<gpu::FutureId> {
    ctx.buffers.pending.iter().map(|cb| cb.rb.future).collect()
}

/// Abandons the copy-backs in flight (the context is going away).
pub(super) fn release_pending(ctx: &mut Context) {
    for cb in ctx.buffers.pending.drain(..) {
        ctx.adapter.release_readback(cb.rb.id);
    }
}

fn access_bits(access: GLenum) -> Option<u32> {
    match access {
        GL_READ_ONLY => Some(GL_MAP_READ_BIT),
        GL_WRITE_ONLY => Some(GL_MAP_WRITE_BIT),
        GL_READ_WRITE => Some(GL_MAP_READ_BIT | GL_MAP_WRITE_BIT),
        _ => None,
    }
}

const KNOWN_ACCESS: u32 = GL_MAP_READ_BIT
    | GL_MAP_WRITE_BIT
    | GL_MAP_INVALIDATE_RANGE_BIT
    | GL_MAP_INVALIDATE_BUFFER_BIT
    | GL_MAP_FLUSH_EXPLICIT_BIT
    | GL_MAP_UNSYNCHRONIZED_BIT
    | GL_MAP_PERSISTENT_BIT
    | GL_MAP_COHERENT_BIT;

impl Context {
    /// Nonblocking progress for embedders that expose coherent mappings outside native memory.
    pub fn poll_buffer_mappings(&mut self) {
        poll_copy_backs(self);
    }

    /// The buffer name, offset and access flags of a live mapping address.
    pub fn buffer_mapping_info(&self, address: usize) -> Option<(u32, u64, u32)> {
        let tables = self.share.lock();
        let info = tables.buffers.iter().find_map(|(name, buffer)| {
            let mapping = buffer.mapping.as_ref()?;
            (mapping.data.as_ptr() as usize == address).then_some((name, mapping.offset, mapping.access))
        });
        info
    }

    /// `glMapBuffer` / `glMapNamedBuffer` (a blocking command): maps the whole buffer. The pointer stays valid
    /// until the buffer is unmapped, deleted or reallocated.
    pub fn map_buffer(&mut self, r: BufRef, access: GLenum) -> GlResult<*mut u8> {
        const CMD: &str = "glMapBuffer";
        let bad_access = || GlError::invalid_enum(format!("{CMD}: access must be GL_READ_ONLY, GL_WRITE_ONLY or GL_READ_WRITE"));
        // glMapNamedBuffer checks the buffer first, glMapBuffer the access enum (as the TS engine).
        if matches!(r, BufRef::Target(_)) && access_bits(access).is_none() {
            return Err(bad_access());
        }
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        let bits = access_bits(access).ok_or_else(bad_access)?;
        let size = self.share.lock().buffers.get(name).map_or(0, |b| b.size);
        self.map_impl(name, 0, size, bits, false, CMD)
    }

    /// `glMapBufferRange` / `glMapNamedBufferRange` (a blocking command).
    pub fn map_buffer_range(&mut self, r: BufRef, offset: i64, length: i64, access: u32) -> GlResult<*mut u8> {
        const CMD: &str = "glMapBufferRange";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        let (size, sparse) = self.share.lock().buffers.get(name).map_or((0, false), |b| (b.size, b.sparse_pages.is_some()));
        if sparse {
            return Err(GlError::invalid_operation(format!("{CMD}: sparse buffers cannot be mapped")));
        }
        if offset < 0 || length < 0 || (offset as u64).saturating_add(length as u64) > size {
            return Err(GlError::invalid_value(format!("{CMD}: range out of bounds")));
        }
        self.map_impl(name, offset as u64, length as u64, access, true, CMD)
    }

    /// Submits the recorded work if it still initializes the data store of buffer `name`. The client's writes to persistent
    /// memory go up with `queue.writeBuffer`, ahead of every recorded command: a clear of a reused store or an upload of the
    /// initial data that is still recorded would land on top of them, and they would not go up again, because the mapping's
    /// copy says the GPU has them (SuperTuxKart's instance buffers, made right after its overworld retired stores of the same
    /// size, lost their scale and rotation, and the terrain and the other karts collapsed to a point).
    pub(super) fn submit_store_init(&mut self, name: u32) {
        let epoch = self.stream.retire_epoch();
        if self.share.lock().buffers.get(name).is_some_and(|b| b.store_init_epoch == Some(epoch)) {
            self.submit();
        }
    }

    /// Validates a mapping request of the buffer `name`, reads the initial contents if needed and installs the
    /// mapping. `range`: `glMapBufferRange` (also validates the access bits and the length).
    fn map_impl(&mut self, name: u32, offset: u64, length: u64, access: u32, range: bool, cmd: &str) -> GlResult<*mut u8> {
        self.map_impl_with(name, offset, length, access, range, cmd, &mut None)
    }

    /// The zero pool the threaded dispatch takes the memory of [`Context::map_buffer_zeroed`] from.
    pub fn zero_pool(&self) -> ZeroPool {
        self.buffers.zero_pool.clone()
    }

    /// `glMapBuffer(target, access)` of the whole store that a `glBufferData` without data made just before (by the
    /// threaded dispatch, which handed out `mem`, zeros, as the mapping's memory already): as `glMapBuffer` maps it, with
    /// `mem` as the memory. The application may be writing it, so it is used as it is: a store whose contents are not zeros
    /// (which the dispatch rules out) maps the zeros, and on an error the memory is kept (it stays readable).
    pub fn map_buffer_zeroed(&mut self, target: GLenum, access: GLenum, mem: MapMemory) -> GlResult<()> {
        const CMD: &str = "glMapBuffer";
        let mut given = Some(mem.0);
        let r = (|| {
            let bits = access_bits(access).ok_or_else(|| GlError::invalid_enum(format!("{CMD}: invalid access")))?;
            let name = self.resolve_buffer(BufRef::Target(target), CMD, GL_INVALID_OPERATION)?;
            let size = self.share.lock().buffers.get(name).map_or(0, |b| b.size);
            self.map_impl_with(name, 0, size, bits, false, CMD, &mut given).map(|_| ())
        })();
        if let Some(g) = given {
            self.buffers.retired.push_back(g);
        }
        r
    }

    /// [`Context::map_impl`]; `given`: memory of zeros to map (taken when the mapping is made).
    #[allow(clippy::too_many_arguments)]
    fn map_impl_with(&mut self, name: u32, offset: u64, length: u64, access: u32, range: bool, cmd: &str, given: &mut Option<AlignedBuf>) -> GlResult<*mut u8> {
        super::mapping::poll_copy_backs(self);
        let fail = |code: GLenum, msg: &str| Err(GlError { code, message: format!("{cmd}: {msg}").into() });
        {
            let t = self.share.lock();
            let b = t.buffers.get(name).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: not a buffer")))?;
            if b.sparse_pages.is_some() {
                return fail(GL_INVALID_OPERATION, "sparse buffers cannot be mapped");
            }
            if offset.saturating_add(length) > b.size {
                return fail(GL_INVALID_VALUE, "range out of bounds");
            }
            if range && access & !KNOWN_ACCESS != 0 {
                return fail(GL_INVALID_VALUE, "unknown access bits");
            }
            // (glMapBuffer of an empty buffer is glMapBufferRange with length 0.)
            if length == 0 {
                return fail(GL_INVALID_OPERATION, "length is zero");
            }
            if b.mapping.is_some() {
                return fail(GL_INVALID_OPERATION, "buffer already mapped");
            }
            if access & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT) == 0 {
                return fail(GL_INVALID_OPERATION, "need GL_MAP_READ_BIT or GL_MAP_WRITE_BIT");
            }
            let discards = GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT | GL_MAP_UNSYNCHRONIZED_BIT;
            if access & GL_MAP_READ_BIT != 0 && access & discards != 0 {
                return fail(GL_INVALID_OPERATION, "GL_MAP_READ_BIT with an invalidate or unsynchronized bit");
            }
            if access & GL_MAP_FLUSH_EXPLICIT_BIT != 0 && access & GL_MAP_WRITE_BIT == 0 {
                return fail(GL_INVALID_OPERATION, "GL_MAP_FLUSH_EXPLICIT_BIT without GL_MAP_WRITE_BIT");
            }
            // (A mutable store's flags are those of glBufferData: no persistent or coherent mapping.)
            let need = access & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
            if need & !b.storage_flags != 0 {
                return fail(GL_INVALID_OPERATION, "access not allowed by the buffer storage flags");
            }
        }
        if access & GL_MAP_PERSISTENT_BIT != 0 && access & GL_MAP_WRITE_BIT != 0 {
            self.submit_store_init(name);
        }
        // The contents the client sees: the buffer's, unless the range is invalidated (the GPU may have written
        // the buffer, in which case reading them waits for a readback: the share lock is not held).
        let known = access & (GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT) == 0;
        let phase = (offset % MAP_ALIGNMENT) as usize;
        // (Copied once: from the buffer's shadow when it is valid, as `read_buffer_range` reads it.)
        let buf = if let Some(g) = given.take_if(|g| g.len() == length as usize) {
            g
        } else if known && length > 0 {
            super::mapping::sync_persistent_range(self, name, offset, offset.saturating_add(length));
            let direct = {
                let t = self.share.lock();
                // (The shadow is zeros from `shadow_dirty` on: a range past it, a store orphaned with glBufferData(NULL) and
                // mapped again, is zeroed memory instead of a copy.)
                let pool = &mut self.buffers.zero_pool.lock();
                t.buffers.get(name).filter(|b| b.shadow_valid).map(|b| {
                    if b.shadow_dirty <= offset as usize {
                        // (Not a persistent mapping: that one is watched from its own start, see `track`.)
                        if access & GL_MAP_PERSISTENT_BIT == 0 {
                            AlignedBuf::zeroed_pooled(pool, length as usize, phase)
                        } else {
                            AlignedBuf::zeroed(length as usize, phase)
                        }
                    } else {
                        AlignedBuf::new(&b.shadow[offset as usize..(offset + length) as usize], phase)
                    }
                })
            };
            match direct {
                Some(d) => d,
                None => AlignedBuf::new(&self.read_buffer_range(name, offset, length, cmd)?, phase),
            }
        } else {
            AlignedBuf::zeroed(length as usize, phase)
        };
        let share = self.share_ref();
        let mut t = share.lock();
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: not a buffer")))?;
        if b.mapping.is_some() {
            return fail(GL_INVALID_OPERATION, "buffer already mapped");
        }
        let mut m = Mapping {
            offset,
            length,
            access,
            known,
            id: NEXT_MAP_ID.fetch_add(1, Ordering::Relaxed),
            uploaded: Vec::new(),
            gpu_synced: Vec::new(),
            copy_version: b.version,
            copy_seq: 0,
            applied_seq: 0,
            spare: Vec::new(),
            data: AlignedBuf::default(),
        };
        if m.persistent_write() {
            m.uploaded = buf.to_vec();
            if !self.buffers.persistent.contains(&name) {
                self.buffers.persistent.push(name);
            }
        }
        if m.coherent_read() && length > 0 {
            m.gpu_synced = buf.to_vec();
            if !self.buffers.coherent.contains(&name) {
                self.buffers.coherent.push(name);
            }
        }
        m.data = buf;
        if m.persistent_write() {
            // (`uploaded` holds the bytes just copied: every page is clean, and the kernel tells which ones the application writes.)
            m.data.track();
        }
        let ptr = m.data.as_mut_ptr();
        b.mapping = Some(m);
        Ok(ptr)
    }

    /// `glUnmapBuffer` / `glUnmapNamedBuffer`: uploads the client's writes and ends the mapping. Always
    /// `Ok(true)` (the data store is never corrupted).
    pub fn unmap_buffer(&mut self, r: BufRef) -> GlResult<bool> {
        const CMD: &str = "glUnmapBuffer";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        let share = self.share_ref();
        let mut t = share.lock();
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        let Some(m) = b.mapping.take() else {
            return Err(GlError::invalid_operation(format!("{CMD}: buffer is not mapped")));
        };
        let write = m.access & GL_MAP_WRITE_BIT != 0;
        let explicit = m.access & GL_MAP_FLUSH_EXPLICIT_BIT != 0;
        let mut env = self.buffer_env();
        // (A mapping of zeros: where the bytes that are not zeros are now, once the unmap knows, see `ZeroPooled`.)
        let mut zero_dirty = None;
        if m.access & GL_MAP_PERSISTENT_BIT != 0 {
            // The rest of the client's writes (stream order: the application's commands precede the unmap). (A persistent
            // explicit-flush mapping that is not coherent has had its flushes: the rest is undefined, see `persistent_write`.)
            if m.persistent_write() {
                if let Some((lo, hi)) = changed_range(&m.data, &m.uploaded) {
                    write_range(&mut env, b, m.offset + lo as u64, &m.data[lo..hi], false);
                }
            }
        } else if write && !explicit {
            if m.access & GL_MAP_UNSYNCHRONIZED_BIT != 0 {
                write_range_unsynchronized(&mut env, b, m.offset, &m.data);
            } else if m.known && b.shadow_valid && b.version == m.copy_version && (m.offset as usize).saturating_add(m.data.len()) <= b.shadow.len() {
                // The mapping started as the buffer's contents, which nothing changed since: only the bytes the client
                // changed are stored (from the first to the last; none when it changed nothing).
                let at = m.offset as usize;
                // (Past `shadow_dirty` the shadow is zeros: the mapping is compared with zeros, not read twice.)
                let changed = if b.shadow_dirty <= at {
                    let c = m.data.nonzero_written().unwrap_or_else(|| nonzero_range(&m.data));
                    zero_dirty = Some(c);
                    c
                } else {
                    changed_range(&m.data, &b.shadow[at..at + m.data.len()])
                };
                if let Some((lo, hi)) = changed {
                    write_range(&mut env, b, m.offset + lo as u64, &m.data[lo..hi], false);
                }
            } else {
                write_range(&mut env, b, m.offset, &m.data, false);
            }
        } else if write && m.known && m.access & GL_MAP_UNSYNCHRONIZED_BIT == 0 {
            // GL_MAP_FLUSH_EXPLICIT_BIT: writes outside the flushed ranges are undefined; drivers that map the
            // buffer directly (Mesa) keep them, and the mapping started as the buffer's contents, so the whole
            // range is stored.
            write_range(&mut env, b, m.offset, &m.data, false);
        }
        drop(t);
        if m.data.raw_watch.is_some() {
            // Memory of a mapping of zeros: kept for the next one (readable through the stale pointer meanwhile). Zeros outside
            // what the application wrote: `zero_dirty` when the unmap found it, else the whole mapping.
            let (start, len) = (m.data.start, m.data.len);
            let dirty = match zero_dirty {
                Some(Some((lo, hi))) => (start + lo, start + hi),
                Some(None) => (start, start),
                None => (start, start + len),
            };
            self.buffers.zero_pool.put(m.data, dirty);
            return Ok(true);
        }
        // Keep the memory readable through the stale pointer: the last 16 mappings, at most 16 MiB in all.
        self.buffers.retired.push_back(m.data);
        while self.buffers.retired.len() > 16 || (self.buffers.retired.len() > 1 && self.buffers.retired.iter().map(|d| d.len()).sum::<usize>() > 16 << 20) {
            self.buffers.retired.pop_front();
        }
        Ok(true)
    }

    /// `glFlushMappedBufferRange` / `glFlushMappedNamedBufferRange`: uploads `[offset, offset + length)` of the
    /// mapping (relative to the mapped range).
    pub fn flush_mapped_buffer_range(&mut self, r: BufRef, offset: i64, length: i64) -> GlResult<()> {
        const CMD: &str = "glFlushMappedBufferRange";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        let share = self.share_ref();
        let mut t = share.lock();
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        let Some(m) = b.mapping.as_mut().filter(|m| m.access & GL_MAP_FLUSH_EXPLICIT_BIT != 0) else {
            return Err(GlError::invalid_operation(format!("{CMD}: not mapped with GL_MAP_FLUSH_EXPLICIT_BIT")));
        };
        if offset < 0 || length < 0 || (offset as u64).saturating_add(length as u64) > m.length {
            return Err(GlError::invalid_value(format!("{CMD}: range out of bounds")));
        }
        let (lo, hi) = (offset as usize, (offset + length) as usize);
        let bytes = m.data[lo..hi].to_vec();
        if !m.uploaded.is_empty() {
            m.uploaded[lo..hi].copy_from_slice(&bytes);
        }
        let at = m.offset + offset as u64;
        let before = b.version;
        let unsynchronized = m.access & (GL_MAP_UNSYNCHRONIZED_BIT | GL_MAP_PERSISTENT_BIT) == GL_MAP_UNSYNCHRONIZED_BIT;
        if unsynchronized {
            write_range_unsynchronized(&mut self.buffer_env(), b, at, &bytes);
        } else {
            write_range(&mut self.buffer_env(), b, at, &bytes, false);
        }
        // (The GPU holds what the mapping holds now: a flush needs no copy-back, as for `sync_persistent`, unless something else
        // changed the buffer since the last one. Without this every flush of a persistent staging buffer copied all of it back.)
        if b.version != before {
            if let Some(m) = b.mapping.as_mut().filter(|m| m.copy_version == before) {
                m.copy_version = b.version;
            }
        }
        Ok(())
    }

    /// `glGetBufferPointerv` / `glGetNamedBufferPointerv` with `GL_BUFFER_MAP_POINTER`: the mapping's pointer, or
    /// null when the buffer is not mapped.
    pub fn buffer_pointer(&mut self, r: BufRef, pname: GLenum) -> GlResult<*mut u8> {
        const CMD: &str = "glGetBufferPointerv";
        let name = self.resolve_buffer(r, CMD, GL_INVALID_OPERATION)?;
        if pname != GL_BUFFER_MAP_POINTER {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid pname 0x{pname:04X}")));
        }
        let mut t = self.share.lock();
        let b = t.buffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a buffer")))?;
        Ok(b.mapping.as_mut().map_or(std::ptr::null_mut(), |m| m.data.as_mut_ptr()))
    }
}

impl Buffer {
    /// The mapped range `(offset, length)`, if the buffer is mapped.
    pub fn mapped_range(&self) -> Option<(u64, u64)> {
        self.mapping.as_ref().map(|m| (m.offset, m.length))
    }
}

#[cfg(test)]
mod tests {
    use gpu::{ColorAttachment, LoadOp, RenderPassDesc, TextureViewId, ENCODED_PASS_LIMIT};

    use super::*;
    use crate::buffers::spy::spy_context;

    const A: BufRef = BufRef::Target(GL_ARRAY_BUFFER);

    /// What `changed_range` was before it compared in blocks.
    fn changed_range_by_bytes(a: &[u8], b: &[u8]) -> Option<(usize, usize)> {
        let lo = a.iter().zip(b).position(|(x, y)| x != y)?;
        let hi = a.iter().zip(b).rposition(|(x, y)| x != y)?;
        Some((lo, hi + 1))
    }

    #[test]
    fn changed_range_finds_the_first_and_last_difference_of_any_length() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for len in [0usize, 1, 4, 4095, 4096, 4097, 8191, 8192, 10_000, 3 * COMPARE_BLOCK] {
            let a: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            assert_eq!(changed_range(&a, &a), None, "equal, {len} bytes");
            for _ in 0..40 {
                let mut b = a.clone();
                for _ in 0..1 + next() % 3 {
                    if len > 0 {
                        let at = (next() % len as u64) as usize;
                        b[at] = b[at].wrapping_add(1 + (next() % 255) as u8);
                    }
                }
                assert_eq!(changed_range(&a, &b), changed_range_by_bytes(&a, &b), "{len} bytes");
            }
        }
        // (Slices of unequal lengths compare their common part, as zipping did.)
        let (a, b) = (vec![1u8; 5000], vec![1u8; 4500]);
        assert_eq!(changed_range(&a, &b), None);
    }

    #[test]
    fn nonzero_range_is_changed_range_against_zeros() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for len in [0usize, 1, 4, 4095, 4096, 4097, 8191, 8192, 10_000, 3 * COMPARE_BLOCK] {
            let zeros = vec![0u8; len];
            assert_eq!(nonzero_range(&zeros), None, "zeros, {len} bytes");
            for _ in 0..40 {
                let mut b = zeros.clone();
                for _ in 0..1 + next() % 3 {
                    if len > 0 {
                        let at = (next() % len as u64) as usize;
                        b[at] = 1 + (next() % 255) as u8;
                    }
                }
                assert_eq!(nonzero_range(&b), changed_range_by_bytes(&zeros, &b), "{len} bytes");
            }
        }
    }

    fn pass(view: u32) -> RenderPassDesc {
        RenderPassDesc {
            color: vec![Some(ColorAttachment {
                view: TextureViewId(view),
                resolve_target: None,
                depth_slice: None,
                load: LoadOp::Load,
                store: true,
            })],
            depth_stencil: None,
            occlusion_query_set: None,
        }
    }

    /// A buffer with a persistent coherent write mapping of 16 bytes; the client wrote 9 at byte 4. (Any submit made later
    /// uploads the writes of every persistent mapping: make the buffers of a test first and dirty them after.)
    fn persistent_dirty(c: &mut Context) -> u32 {
        let n = persistent_clean(c);
        c.share.lock().buffers.get_mut(n).unwrap().mapping.as_mut().unwrap().data[4] = 9;
        n
    }

    /// A buffer with a persistent coherent write mapping of 16 bytes that the client has not written.
    fn persistent_clean(c: &mut Context) -> u32 {
        let n = c.gen_buffers(1).unwrap()[0];
        c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
        let flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_DYNAMIC_STORAGE_BIT;
        c.buffer_storage(A, 16, Some(&[0; 16]), flags).unwrap();
        c.submit();
        c.map_buffer_range(A, 0, 16, GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT).unwrap();
        n
    }

    #[test]
    fn many_passes_do_not_submit_behind_the_persistent_mapping() {
        let (mut c, spy) = spy_context();
        let n = persistent_dirty(&mut c);
        let gpu = c.share.lock().buffers.get(n).unwrap().gpu.unwrap();
        let before = spy.inner.submitted().len();
        for i in 0..=ENCODED_PASS_LIMIT {
            c.stream.begin_render_pass(pass(i + 1));
            // (A pass that draws nothing is left out.)
            c.stream.pass_command(gpu::Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
        }
        // The stream asked for a submit but made none: the client's write is not on the GPU yet.
        assert!(c.stream.flush_wanted());
        assert_eq!(spy.inner.submitted().len(), before);
        assert!(spy.writes().is_empty());
        // The context's submit uploads the diff first, then submits the passes.
        c.submit_if_wanted();
        assert_eq!(spy.writes(), vec![(gpu, 4, vec![9, 0, 0, 0])]);
        let subs = spy.inner.submitted();
        assert_eq!(subs.len(), before + 1);
        let begins = subs.last().unwrap().commands.iter().filter(|c| matches!(c, gpu::Command::BeginRenderPass(_))).count();
        assert_eq!(begins, 1025);
        assert!(!c.stream.flush_wanted());
    }

    #[test]
    fn a_full_arena_does_not_submit_behind_the_persistent_mapping() {
        let (mut c, spy) = spy_context();
        let n = persistent_dirty(&mut c);
        let gpu = c.share.lock().buffers.get(n).unwrap().gpu.unwrap();
        let mine = |spy: &crate::buffers::spy::Spy| spy.writes().into_iter().filter(|w| w.0 == gpu).count();
        let other = c.gen_buffers(1).unwrap()[0];
        c.bind_buffer(GL_COPY_WRITE_BUFFER, other).unwrap();
        let size = 1 << 20;
        c.buffer_data(BufRef::Target(GL_COPY_WRITE_BUFFER), size * 5, None, GL_STATIC_DRAW).unwrap();
        c.submit();
        let before = spy.inner.submitted().len();
        let chunk = vec![1u8; size as usize];
        // Distinct destinations keep exact consecutive uploads from coalescing into one arena allocation.
        for i in 0..5 {
            c.buffer_sub_data(BufRef::Target(GL_COPY_WRITE_BUFFER), i * size, size, Some(&chunk)).unwrap();
        }
        assert!(c.stream.flush_wanted(), "the arena filled up");
        assert_eq!(spy.inner.submitted().len(), before);
        // `record` (called after each command) goes through `submit`.
        c.record(Ok(()));
        assert_eq!(mine(&spy), 1, "uploaded exactly once, before the submission");
        assert_eq!(spy.inner.submitted().len(), before + 1);
        assert_eq!(c.share.lock().buffers.get(n).unwrap().shadow[4], 9);
    }

    #[test]
    fn a_copy_uploads_only_the_persistent_range_it_reads() {
        let (mut c, spy) = spy_context();
        let (a, b) = (persistent_clean(&mut c), persistent_clean(&mut c));
        for n in [a, b] {
            c.share.lock().buffers.get_mut(n).unwrap().mapping.as_mut().unwrap().data[4] = 9;
        }
        let gpu = |c: &Context, n: u32| c.share.lock().buffers.get(n).unwrap().gpu.unwrap();
        let (ga, gb) = (gpu(&c, a), gpu(&c, b));
        let dst = c.gen_buffers(1).unwrap()[0];
        c.bind_buffer(GL_COPY_WRITE_BUFFER, dst).unwrap();
        c.buffer_data(BufRef::Target(GL_COPY_WRITE_BUFFER), 16, None, GL_STATIC_DRAW).unwrap();
        let writes_to = |spy: &crate::buffers::spy::Spy, g| spy.writes().into_iter().filter(|w| w.0 == g).count();
        // Bytes 8.. of `a` were not written by the client: nothing of `a` goes up, and nothing of `b` either.
        c.copy_buffer_sub_data(BufRef::Named(a), BufRef::Target(GL_COPY_WRITE_BUFFER), 8, 0, 8).unwrap();
        assert_eq!((writes_to(&spy, ga), writes_to(&spy, gb)), (0, 0));
        // The range with the write goes up for `a` only.
        c.copy_buffer_sub_data(BufRef::Named(a), BufRef::Target(GL_COPY_WRITE_BUFFER), 0, 0, 8).unwrap();
        assert_eq!((writes_to(&spy, ga), writes_to(&spy, gb)), (1, 0));
        // A copy into `b` uploads the client's write to the range it overwrites first, so the copied bytes are not overwritten by it later.
        c.copy_buffer_sub_data(BufRef::Target(GL_COPY_WRITE_BUFFER), BufRef::Named(b), 0, 0, 8).unwrap();
        let after_copy = writes_to(&spy, gb);
        assert!(after_copy >= 1, "the client's write went up before the copy");
        // The submit finds nothing new.
        c.submit();
        assert_eq!((writes_to(&spy, ga), writes_to(&spy, gb)), (1, after_copy));
    }

    #[test]
    fn a_large_persistent_mapping_uploads_exactly_the_bytes_the_application_wrote() {
        let (mut c, spy) = spy_context();
        let n = c.gen_buffers(1).unwrap()[0];
        c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
        let flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
        let size: usize = 1 << 20;
        c.buffer_storage(A, size as i64, Some(&vec![0; size]), flags | GL_DYNAMIC_STORAGE_BIT).unwrap();
        c.submit();
        c.map_buffer_range(A, 0, size as i64, flags).unwrap();
        let gpu = c.share.lock().buffers.get(n).unwrap().gpu.unwrap();
        let mine = |spy: &crate::buffers::spy::Spy| spy.writes().into_iter().filter(|w| w.0 == gpu).collect::<Vec<_>>();
        let before = mine(&spy).len();
        {
            // (Whole pages are what the kernel tells about; the uploads are the bytes that differ, in whole words.)
            let mut t = c.share.lock();
            let m = t.buffers.get_mut(n).unwrap().mapping.as_mut().unwrap();
            m.data[100] = 1;
            m.data[101] = 2;
            m.data[300_000] = 3;
            m.data[size - 1] = 4;
        }
        c.submit();
        let w: Vec<_> = mine(&spy)[before..].iter().map(|w| (w.1, w.2.clone())).collect();
        assert_eq!(w, vec![(100, vec![1, 2, 0, 0]), (300_000, vec![3, 0, 0, 0]), (size as u64 - 4, vec![0, 0, 0, 4])]);
        // nothing changed since: nothing goes up; one more byte: that one
        c.submit();
        assert_eq!(mine(&spy).len(), before + 3);
        c.share.lock().buffers.get_mut(n).unwrap().mapping.as_mut().unwrap().data[500_001] = 5;
        c.submit();
        let w: Vec<_> = mine(&spy)[before + 3..].iter().map(|w| (w.1, w.2.clone())).collect();
        assert_eq!(w, vec![(500_000, vec![0, 5, 0, 0])]);
    }

    #[test]
    fn error_order_of_map_commands() {
        let (mut c, _) = spy_context();
        // glMapBuffer: the access enum before the buffer; glMapNamedBuffer: the buffer before the enum.
        assert_eq!(c.map_buffer(A, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.map_buffer(BufRef::Named(77), 0x1234).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.map_buffer(BufRef::Named(77), GL_READ_ONLY).unwrap_err().code, GL_INVALID_OPERATION);
        let n = c.gen_buffers(1).unwrap()[0];
        c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
        c.buffer_data(A, 16, None, GL_STATIC_DRAW).unwrap();
        assert_eq!(c.map_buffer(BufRef::Named(n), 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn sparse_buffer_range_error_is_invalid_operation_first() {
        let (mut c, _) = spy_context();
        let n = c.gen_buffers(1).unwrap()[0];
        c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
        c.buffer_storage(A, 16, None, GL_DYNAMIC_STORAGE_BIT).unwrap();
        c.share.lock().buffers.get_mut(n).unwrap().sparse_pages = Some(Default::default());
        let r = c.map_buffer_range(A, 0, 1 << 20, GL_MAP_READ_BIT);
        assert_eq!(r.unwrap_err().code, GL_INVALID_OPERATION);
    }
}
