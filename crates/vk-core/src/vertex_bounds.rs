//! What the host knows of the indices in an index buffer, so that a draw with robust vertex access (robustBufferAccess2,
//! `VK_EXT_pipeline_robustness`' vertex inputs) can be proven to fetch only inside its vertex buffers and be drawn with
//! WebGPU's own vertex fetch instead of a pulled vertex stage (see `Exec::fetches_in_range`).
//!
//! WebGPU draws an indexed draw whose index reaches past a vertex buffer either not at all or with some value from the
//! buffer (its specification allows both), while Vulkan's robust access reads zeros (with a W of one): only a draw whose
//! largest vertex is known to stay inside every buffer may be drawn natively. The indices come from one of two places:
//!
//! * the memory's host copy, for a host-visible buffer the GPU has not written since it was last brought up to date;
//! * [`IndexKnowledge`]: the bytes that copies from such memory put into a buffer with index usage (how wgpu, VMA-based
//!   engines and most others upload their index buffers into device-local memory), kept for as long as nothing else
//!   changed the buffer (its version is the one the last tracked copy left).
//!
//! Either way the smallest and largest index of blocks of [`BLOCK`] indices are worked out once per version of the
//! buffer, when a draw first reads them, so a draw costs a lookup per block it spans.

use crate::resource::Buffer;
use crate::util::lock;
use std::sync::Arc;
use vk_types::*;

/// Indices per summarized block.
pub const BLOCK: usize = 1024;

/// The largest buffer whose copied contents are kept on the host.
const MAX_TRACKED: u64 = 64 << 20;

/// A summarized block: the smallest and largest index other than the all-ones value (`u32::MAX..0` when there is none), and
/// whether the all-ones value (the default primitive restart index) is in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    min: u32,
    max: u32,
    ones: bool,
}

/// What the host knows of a buffer's indices (one per buffer, see the module).
#[derive(Default)]
pub struct IndexKnowledge {
    /// The buffer version that the tracked copies left (0: none is known).
    copied_version: u64,
    /// The buffer's contents, where `known` says (empty until a tracked copy).
    bytes: Vec<u8>,
    /// The byte ranges of `bytes` that hold the buffer's contents (sorted, apart).
    known: Vec<(u64, u64)>,
    /// The version, index size and blocks of the summary (`None`: not worked out yet; unknown blocks are not kept).
    table_version: u64,
    table_size: u32,
    blocks: Vec<Option<Block>>,
    /// The answers of [`index_bounds`] at `table_version` by (offset, count, index size, restart) (a draw of the same range again
    /// is a lookup).
    answers: std::collections::HashMap<(u64, u64, u32, bool), Option<(u32, u32)>>,
}

/// The most answers kept per buffer (past this they start over).
const MAX_ANSWERS: usize = 4096;

impl IndexKnowledge {
    fn add_known(&mut self, from: u64, to: u64) {
        let (mut lo, mut hi) = (from, to);
        self.known.retain(|&(a, b)| {
            let touching = a <= hi && lo <= b;
            if touching {
                lo = lo.min(a);
                hi = hi.max(b);
            }
            !touching
        });
        let at = self.known.partition_point(|&(a, _)| a < lo);
        self.known.insert(at, (lo, hi));
    }

    fn covers(&self, from: u64, to: u64) -> bool {
        from >= to || self.known.iter().any(|&(a, b)| a <= from && to <= b)
    }
}

/// Whether the host copy of `buf`'s memory holds its contents.
fn host_readable(buf: &Buffer) -> bool {
    !buf.sparse && !buf.gpu_dirty.load(std::sync::atomic::Ordering::SeqCst) && buf.binding().is_some_and(|b| b.memory.is_host_visible())
}

/// `f` of the bytes `[from, from + len)` of `buf` when the host knows them (`k` is the buffer's knowledge, locked).
fn with_bytes<R>(buf: &Buffer, k: &IndexKnowledge, version: u64, from: u64, len: u64, f: impl FnOnce(&[u8]) -> R) -> Option<R> {
    if from.checked_add(len)? > buf.size {
        return None;
    }
    if host_readable(buf) {
        let b = buf.binding()?;
        // (A memory that was never mapped holds zeros.)
        let mut f = Some(f);
        if let Some(r) = b.memory.with_shadow(b.offset + from, len as usize, |d| (f.take().unwrap())(d)) {
            return Some(r);
        }
        return Some((f.take().unwrap())(&vec![0u8; len as usize]));
    }
    if k.copied_version == version && k.covers(from, from + len) {
        return Some(f(&k.bytes[from as usize..(from + len) as usize]));
    }
    None
}

fn index_at(d: &[u8], i: usize, size: u32) -> u32 {
    match size {
        1 => u32::from(d[i]),
        2 => u32::from(u16::from_le_bytes([d[2 * i], d[2 * i + 1]])),
        _ => u32::from_le_bytes([d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]]),
    }
}

fn summarize(d: &[u8], size: u32) -> Block {
    let ones = crate::restart::restart_index(size);
    let mut b = Block { min: u32::MAX, max: 0, ones: false };
    match size {
        2 => {
            for c in d.chunks_exact(2) {
                let v = u32::from(u16::from_le_bytes([c[0], c[1]]));
                if v == ones {
                    b.ones = true;
                } else {
                    b.min = b.min.min(v);
                    b.max = b.max.max(v);
                }
            }
        }
        4 => {
            for c in d.chunks_exact(4) {
                let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if v == ones {
                    b.ones = true;
                } else {
                    b.min = b.min.min(v);
                    b.max = b.max.max(v);
                }
            }
        }
        _ => {
            for i in 0..d.len() / size as usize {
                let v = index_at(d, i, size);
                if v == ones {
                    b.ones = true;
                } else {
                    b.min = b.min.min(v);
                    b.max = b.max.max(v);
                }
            }
        }
    }
    b
}

fn merge(a: Block, b: Block) -> Block {
    Block { min: a.min.min(b.min), max: a.max.max(b.max), ones: a.ones || b.ones }
}

/// The smallest and largest vertex index of the `count` indices of `size` bytes at byte `offset` of `buf`: `Some(None)` when
/// none of them is a vertex (all restart), `None` when the host does not know them. `restart`: the all-ones value restarts
/// primitives (it is no vertex); otherwise it is an index like the others.
pub fn index_bounds(buf: &Buffer, offset: u64, count: u64, size: u32, restart: bool) -> Option<Option<(u32, u32)>> {
    if count == 0 {
        return Some(None);
    }
    if !matches!(size, 1 | 2 | 4) || offset % u64::from(size) != 0 {
        return None;
    }
    let first = offset / u64::from(size);
    let end = first.checked_add(count)?;
    if end * u64::from(size) > buf.size {
        return None;
    }
    let version = buf.version();
    let mut k = lock(&buf.index_knowledge);
    if !host_readable(buf) && k.copied_version != version {
        return None;
    }
    let total = (buf.size / u64::from(size)) as usize;
    if k.table_version != version || k.table_size != size {
        k.table_version = version;
        k.table_size = size;
        k.blocks.clear();
        k.blocks.resize(total.div_ceil(BLOCK), None);
        k.answers.clear();
    }
    let key = (offset, count, size, restart);
    if let Some(&a) = k.answers.get(&key) {
        return Some(a);
    }
    let mut acc = Block { min: u32::MAX, max: 0, ones: false };
    let (first, end) = (first as usize, end as usize);
    let mut i = first;
    while i < end {
        let block = i / BLOCK;
        let (bstart, bend) = (block * BLOCK, ((block + 1) * BLOCK).min(total));
        let b = if i == bstart && bend <= end {
            match k.blocks[block] {
                Some(b) => b,
                None => {
                    let b = with_bytes(buf, &k, version, (bstart * size as usize) as u64, ((bend - bstart) * size as usize) as u64, |d| summarize(d, size))?;
                    k.blocks[block] = Some(b);
                    b
                }
            }
        } else {
            // (A part of a block at either end of the range.)
            let to = bend.min(end);
            with_bytes(buf, &k, version, (i * size as usize) as u64, ((to - i) * size as usize) as u64, |d| summarize(d, size))?
        };
        acc = merge(acc, b);
        i = bend.min(end);
    }
    if acc.ones && !restart {
        let ones = crate::restart::restart_index(size);
        acc.min = acc.min.min(ones);
        acc.max = acc.max.max(ones);
    }
    let answer = (acc.min <= acc.max).then_some((acc.min, acc.max));
    if k.answers.len() >= MAX_ANSWERS {
        k.answers.clear();
    }
    k.answers.insert(key, answer);
    Some(answer)
}

/// A copy of `size` bytes from `src` at `src_offset` to `dst` at `dst_offset` was recorded, and `before` was `dst`'s version
/// before it (its version now counts the copy): the bytes are kept as `dst`'s known contents when the host knows them and
/// `dst` is an index buffer.
pub fn copied(src: &Arc<Buffer>, src_offset: u64, dst: &Arc<Buffer>, dst_offset: u64, size: u64, before: u64) {
    if dst.usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT == 0 || dst.sparse || dst.size > MAX_TRACKED {
        return;
    }
    let now = dst.version();
    let mut k = lock(&dst.index_knowledge);
    // (Anything but the tracked copies since the last one leaves nothing known.)
    if k.copied_version != before || now != before + 1 {
        k.known.clear();
    }
    k.copied_version = 0;
    let Some(end) = dst_offset.checked_add(size).filter(|&e| e <= dst.size) else { return };
    if src_offset.checked_add(size).is_none_or(|e| e > src.size) || !host_readable(src) {
        return;
    }
    let Some(b) = src.binding() else { return };
    if k.bytes.len() != dst.size as usize {
        k.bytes = vec![0; dst.size as usize];
    }
    let to = &mut k.bytes[dst_offset as usize..end as usize];
    if b.memory.with_shadow(b.offset + src_offset, size as usize, |d| to.copy_from_slice(d)).is_none() {
        to.fill(0);
    }
    k.add_known(dst_offset, end);
    k.copied_version = now;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_skips_the_restart_value() {
        let d: Vec<u8> = [3u16, 0xffff, 7, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(summarize(&d, 2), Block { min: 1, max: 7, ones: true });
        let d: Vec<u8> = [9u32, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(summarize(&d, 4), Block { min: 2, max: 9, ones: false });
        assert_eq!(summarize(&[0xff, 4, 5], 1), Block { min: 4, max: 5, ones: true });
    }

    #[test]
    fn bounds_from_host_memory_and_tracked_copies() {
        use crate::memory::DeviceMemory;
        let (dev, _null) = crate::testutil::test_device_null();
        // A staging buffer in host-visible memory with 3000 u16 indices: i % 700, a restart value at 2000.
        let n = 3000usize;
        let host = DeviceMemory::new(8192, 1);
        let staging = Buffer::new(&dev, (n * 2) as u64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT).unwrap();
        assert_eq!(staging.bind(host.clone(), 0), VK_SUCCESS);
        let p = host.map(0, VK_WHOLE_SIZE).unwrap();
        // SAFETY: 8192 mapped bytes.
        let bytes = unsafe { core::slice::from_raw_parts_mut(p, 8192) };
        for i in 0..n {
            let v: u16 = if i == 2000 { 0xffff } else { (i % 700) as u16 };
            bytes[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        host.unmap();
        assert_eq!(index_bounds(&staging, 0, n as u64, 2, true), Some(Some((0, 699))));
        assert_eq!(index_bounds(&staging, 0, n as u64, 2, false), Some(Some((0, 0xffff))));
        // (Within one block and across the edge of two.)
        assert_eq!(index_bounds(&staging, 2 * 10, 5, 2, true), Some(Some((10, 14))));
        assert_eq!(index_bounds(&staging, 2 * 1020, 10, 2, true), Some(Some((320, 329))));
        assert_eq!(index_bounds(&staging, 2 * 2000, 1, 2, true), Some(None));
        // A device-local index buffer knows what a copy from the staging buffer put in it.
        let local = DeviceMemory::new(8192, 0);
        let index = Buffer::new(&dev, (n * 2) as u64, VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT).unwrap();
        assert_eq!(index.bind(local, 0), VK_SUCCESS);
        assert_eq!(index_bounds(&index, 0, 4, 2, true), None);
        let before = index.version();
        index.mark_range_written(0, (n * 2) as u64);
        copied(&staging, 0, &index, 0, (n * 2) as u64, before);
        assert_eq!(index_bounds(&index, 0, n as u64, 2, true), Some(Some((0, 699))));
        // Any other write leaves nothing known.
        index.mark_range_written(0, 4);
        assert_eq!(index_bounds(&index, 0, n as u64, 2, true), None);
        // A copy of a part after an unknown write knows only that part.
        let before = index.version();
        index.mark_range_written(100, 200);
        copied(&staging, 100, &index, 100, 200, before);
        assert_eq!(index_bounds(&index, 100, 100, 2, true), Some(Some((50, 149))));
        assert_eq!(index_bounds(&index, 0, 100, 2, true), None);
    }

    #[test]
    fn known_ranges_merge() {
        let mut k = IndexKnowledge::default();
        k.add_known(0, 8);
        k.add_known(16, 24);
        assert!(!k.covers(0, 20));
        k.add_known(8, 16);
        assert!(k.covers(0, 24));
        assert_eq!(k.known, vec![(0, 24)]);
    }
}
