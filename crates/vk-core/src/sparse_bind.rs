//! What `vkQueueBindSparse` binds, and the contents that follow the memory.
//!
//! A sparse resource has its WebGPU buffer or texture from the time it is created (see [`crate::sparse`]); the memory
//! bound to a part of it does not hold that part's contents. What the memory keeps is a copy for the time the part is not
//! bound: when a bind replaces or removes the memory of a part, the part is copied into a backing buffer of that memory
//! (laid out as Vulkan lays out buffer-image copies, tightly), and when a part is bound to a memory that has a backing, the
//! part takes the contents from it. A memory that was never bound has no backing and leaves the part as it is: the
//! contents of fresh memory are undefined.
//!
//! Resources bound the same way to the same memory (`VK_BUFFER_CREATE_SPARSE_ALIASED_BIT` buffers, images) hold the same
//! contents: the images are peers (see [`crate::resource::PeerGroup`]), the buffers are kept equal by copies at the
//! synchronization points ([`AliasGroup`]).

use std::sync::{Arc, Weak};

use vk_types::*;

use crate::memory::DeviceMemory;
use crate::resource::{Buffer, Image};

/// A range of a sparse buffer, or of the opaque range of a sparse image, bound to memory (`None`: unbound).
#[derive(Clone)]
pub struct RangeBind {
    pub resource_offset: u64,
    pub size: u64,
    pub memory: Option<Arc<DeviceMemory>>,
    pub memory_offset: u64,
}

/// A box of a subresource of a sparse image bound to memory (`None`: unbound).
#[derive(Clone)]
pub struct BlockBind {
    pub subresource: VkImageSubresource,
    pub offset: VkOffset3D,
    pub extent: VkExtent3D,
    pub memory: Option<Arc<DeviceMemory>>,
    pub memory_offset: u64,
}

/// The binds of one `VkBindSparseInfo`, in the order the queue executes them.
pub enum SparseOp {
    Buffer(Arc<Buffer>, Vec<RangeBind>),
    ImageOpaque(Arc<Image>, Vec<RangeBind>),
    ImageBlocks(Arc<Image>, Vec<BlockBind>),
}

/// The binds of an image of a multi-planar format as the binds of its planes, each an image of its own: the opaque range is the planes'
/// ranges one after the other, and a block of a plane aspect is a block of the plane image. `None` for an op that is not on such an image.
pub fn plane_ops(op: &SparseOp) -> Option<Vec<SparseOp>> {
    match op {
        SparseOp::ImageOpaque(image, binds) if !image.planes.is_empty() => {
            let mut start = 0;
            let mut out = Vec::new();
            for plane in &image.planes {
                let (lo, hi) = (start, start + plane.requirements().size);
                start = hi;
                let binds: Vec<RangeBind> = binds
                    .iter()
                    .filter_map(|b| {
                        let (s, e) = (b.resource_offset.max(lo), (b.resource_offset + b.size).min(hi));
                        (s < e).then(|| RangeBind { resource_offset: s - lo, size: e - s, memory: b.memory.clone(), memory_offset: b.memory_offset + (s - b.resource_offset) })
                    })
                    .collect();
                if !binds.is_empty() {
                    out.push(SparseOp::ImageOpaque(plane.clone(), binds));
                }
            }
            Some(out)
        }
        SparseOp::ImageBlocks(image, binds) if !image.planes.is_empty() => {
            let mut per_plane: Vec<Vec<BlockBind>> = vec![Vec::new(); image.planes.len()];
            for b in binds {
                if let Some(i) = image.plane_index(b.subresource.aspectMask) {
                    per_plane[i].push(BlockBind { subresource: VkImageSubresource { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, ..b.subresource }, ..b.clone() });
                }
            }
            Some(per_plane.into_iter().enumerate().filter(|(_, binds)| !binds.is_empty()).map(|(i, binds)| SparseOp::ImageBlocks(image.planes[i].clone(), binds)).collect())
        }
        _ => None,
    }
}

/// A part of a sparse buffer that is bound: `[start, end)` of the buffer is at `memory_offset` of `memory`.
#[derive(Clone)]
pub struct BufferSeg {
    pub start: u64,
    pub end: u64,
    pub memory: Arc<DeviceMemory>,
    pub memory_offset: u64,
}

impl BufferSeg {
    /// The part `[start, end)` of this one.
    pub fn slice(&self, start: u64, end: u64) -> BufferSeg {
        BufferSeg { start, end, memory: self.memory.clone(), memory_offset: self.memory_offset + (start - self.start) }
    }
}

/// Puts `new` in the sorted, disjoint segments `segs` over `[start, end)`, and returns the pieces of the old segments that
/// it replaced (they keep their memory and offsets). `new` is `None` to unbind the range.
pub fn replace_range(segs: &mut Vec<BufferSeg>, start: u64, end: u64, new: Option<BufferSeg>) -> Vec<BufferSeg> {
    let mut removed = Vec::new();
    let mut kept = Vec::with_capacity(segs.len() + 2);
    for seg in segs.drain(..) {
        if seg.end <= start || seg.start >= end {
            kept.push(seg);
            continue;
        }
        removed.push(seg.slice(seg.start.max(start), seg.end.min(end)));
        if seg.start < start {
            kept.push(seg.slice(seg.start, start));
        }
        if seg.end > end {
            kept.push(seg.slice(end, seg.end));
        }
    }
    kept.extend(new);
    kept.sort_by_key(|s| s.start);
    *segs = kept;
    removed
}

/// Whether two sets of segments bind the same ranges to the same memory at the same offsets.
pub fn same_segments(a: &[BufferSeg], b: &[BufferSeg]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.start == y.start && x.end == y.end && x.memory_offset == y.memory_offset && Arc::ptr_eq(&x.memory, &y.memory))
}

/// What part of a sparse image a bind covers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImagePart {
    /// A box of a level of one layer of an aspect.
    Block { aspect: VkImageAspectFlags, mip: u32, layer: u32, offset: [i32; 3], extent: [u32; 3] },
    /// The mip tail of a layer of an aspect: the levels from the first one in the tail, one after the other.
    Tail { aspect: VkImageAspectFlags, layer: u32 },
    /// An image bound as a whole by its opaque range (no block shape): every subresource, one after the other.
    Whole,
}

/// A part of a sparse image that is bound.
#[derive(Clone)]
pub struct ImageSeg {
    pub part: ImagePart,
    pub memory: Arc<DeviceMemory>,
    pub memory_offset: u64,
}

impl ImageSeg {
    pub fn same_binding(&self, other: &ImageSeg) -> bool {
        self.part == other.part && Arc::ptr_eq(&self.memory, &other.memory) && self.memory_offset == other.memory_offset
    }
}

impl ImagePart {
    /// Whether the two parts are the same place of the image (a block bound again with another extent replaces the old one).
    pub fn same_slot(&self, other: &ImagePart) -> bool {
        match (self, other) {
            (ImagePart::Block { aspect: a, mip: m, layer: l, offset: o, .. }, ImagePart::Block { aspect: a2, mip: m2, layer: l2, offset: o2, .. }) => (a, m, l, o) == (a2, m2, l2, o2),
            _ => self == other,
        }
    }
}

/// Whether two sets of image segments bind the same parts to the same memory at the same offsets.
pub fn same_image_segments(a: &[ImageSeg], b: &[ImageSeg]) -> bool {
    a.len() == b.len() && a.iter().all(|x| b.iter().any(|y| x.same_binding(y)))
}

/// The parts of `img` that lie wholly inside `[start, end)` of its opaque range, each with its offset from `start`: the
/// blocks above the mip tail (in the order of [`crate::sparse::Layout`]) and the mip tails. An image with no block shape is
/// one part when the range is all of it.
pub fn parts_in_range(img: &Image, start: u64, end: u64) -> Vec<(ImagePart, u64)> {
    let three = img.image_type == VK_IMAGE_TYPE_3D;
    let layers = if three { 1 } else { img.array_layers };
    let Some(layout) = img.sparse_layout() else {
        return if start == 0 && end >= img.requirements().size { vec![(ImagePart::Whole, 0)] } else { Vec::new() };
    };
    let block = crate::sparse::BLOCK_BYTES;
    let mut out = Vec::new();
    for a in &layout.aspects {
        let g = a.granularity;
        for layer in 0..layers {
            let mut at = a.offset + u64::from(layer) * a.layer_bytes;
            for mip in 0..a.mip_tail_first_lod {
                let (w, h, d) = img.mip_extent(mip);
                for z in 0..d.div_ceil(g.depth) {
                    for y in 0..h.div_ceil(g.height) {
                        for x in 0..w.div_ceil(g.width) {
                            if at >= start && at + block <= end {
                                let (ox, oy, oz) = (x * g.width, y * g.height, z * g.depth);
                                let extent = [g.width.min(w - ox), g.height.min(h - oy), g.depth.min(d - oz)];
                                out.push((ImagePart::Block { aspect: a.aspect, mip, layer, offset: [ox as i32, oy as i32, oz as i32], extent }, at - start));
                            }
                            at += block;
                        }
                    }
                }
            }
        }
        if a.mip_tail_size > 0 {
            for layer in 0..layers {
                let at = a.mip_tail_offset + u64::from(layer) * a.mip_tail_size;
                if at >= start && at + a.mip_tail_size <= end {
                    out.push((ImagePart::Tail { aspect: a.aspect, layer }, at - start));
                }
            }
        }
    }
    out
}

/// The parts of `img` that `[start, end)` of its opaque range touches without holding them whole, each with the offset of the part in the
/// opaque range: a mip tail of several blocks, or an image with no block shape, bound a piece at a time (as the CTS does, one
/// alignment at a time). Blocks are one alignment each, so they are never touched in part.
pub fn parts_touched(img: &Image, start: u64, end: u64) -> Vec<(ImagePart, u64)> {
    let touches = |at: u64, size: u64| at < end && at + size > start && !(at >= start && at + size <= end);
    let Some(layout) = img.sparse_layout() else {
        return if touches(0, img.requirements().size) { vec![(ImagePart::Whole, 0)] } else { Vec::new() };
    };
    let layers = if img.image_type == VK_IMAGE_TYPE_3D { 1 } else { img.array_layers };
    let mut out = Vec::new();
    for a in layout.aspects.iter().filter(|a| a.mip_tail_size > 0) {
        for layer in 0..layers {
            let at = a.mip_tail_offset + u64::from(layer) * a.mip_tail_size;
            if touches(at, a.mip_tail_size) {
                out.push((ImagePart::Tail { aspect: a.aspect, layer }, at));
            }
        }
    }
    out
}

/// A box of one level of one layer of one aspect of an image.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ImageBox {
    pub aspect: VkImageAspectFlags,
    pub mip: u32,
    pub layer: u32,
    pub offset: [i32; 3],
    pub extent: [u32; 3],
}

/// The buffer-image copy of `b` to or from the buffer at `at` (rows tight), and the bytes it takes.
pub fn box_region(img: &Image, at: u64, b: &ImageBox) -> (VkBufferImageCopy, u64) {
    let (bw, bh, bd) = img.info.block_dim3();
    let bytes = u64::from(b.extent[0].div_ceil(bw)) * u64::from(b.extent[1].div_ceil(bh)) * u64::from(b.extent[2].div_ceil(bd)) * u64::from(img.info.aspect_bytes(b.aspect));
    let copy = VkBufferImageCopy {
        bufferOffset: at,
        bufferRowLength: 0,
        bufferImageHeight: 0,
        imageSubresource: VkImageSubresourceLayers { aspectMask: b.aspect, mipLevel: b.mip, baseArrayLayer: b.layer, layerCount: 1 },
        imageOffset: VkOffset3D { x: b.offset[0], y: b.offset[1], z: b.offset[2] },
        imageExtent: VkExtent3D { width: b.extent[0], height: b.extent[1], depth: b.extent[2] },
    };
    (copy, bytes)
}

/// The pieces of `b` that no part of a sparse image binds. `aspect` is the sparse layout of `b`'s aspect (`None`: the image has no block
/// shape, so it is bound as a whole or not at all), `mip_extent` the size of a level.
pub fn unbound_boxes(aspect: Option<&crate::sparse::AspectLayout>, mip_extent: impl Fn(u32) -> (u32, u32, u32), segs: &[ImageSeg], b: &ImageBox) -> Vec<ImageBox> {
    let Some(a) = aspect else {
        return if segs.is_empty() { vec![*b] } else { Vec::new() };
    };
    if b.mip >= a.mip_tail_first_lod {
        // (A level in the mip tail is bound with the others of its layer.)
        let bound = segs.iter().any(|s| matches!(s.part, ImagePart::Tail { aspect, layer } if aspect == a.aspect && layer == b.layer));
        return if bound { Vec::new() } else { vec![*b] };
    }
    let (w, h, d) = mip_extent(b.mip);
    let g = a.granularity;
    // (A bind may cover several blocks of the level, the whole level at most: a block is bound when a bind contains its origin.)
    let binds: Vec<([i32; 3], [u32; 3])> = segs
        .iter()
        .filter_map(|s| match s.part {
            ImagePart::Block { aspect, mip, layer, offset, extent } if aspect == a.aspect && mip == b.mip && layer == b.layer => Some((offset, extent)),
            _ => None,
        })
        .collect();
    let is_bound = |origin: [i32; 3]| binds.iter().any(|(offset, extent)| (0..3).all(|i| origin[i] >= offset[i] && origin[i] < offset[i] + extent[i] as i32));
    let size = [g.width, g.height, g.depth];
    let level = [w, h, d];
    let first: Vec<u32> = (0..3).map(|i| b.offset[i].max(0) as u32 / size[i]).collect();
    let last: Vec<u32> = (0..3).map(|i| (b.offset[i].max(0) as u32 + b.extent[i]).saturating_sub(1) / size[i]).collect();
    let mut out = Vec::new();
    for z in first[2]..=last[2] {
        for y in first[1]..=last[1] {
            for x in first[0]..=last[0] {
                let origin = [x * size[0], y * size[1], z * size[2]];
                if is_bound([origin[0] as i32, origin[1] as i32, origin[2] as i32]) {
                    continue;
                }
                // The part of the box inside this block (a block at the edge of a level is as big as the level leaves it).
                let mut lo = [0i32; 3];
                let mut extent = [0u32; 3];
                for i in 0..3 {
                    let start = (b.offset[i].max(0) as u32).max(origin[i]);
                    let end = (b.offset[i].max(0) as u32 + b.extent[i]).min(origin[i] + size[i]).min(level[i]);
                    lo[i] = start as i32;
                    extent[i] = end.saturating_sub(start);
                }
                if extent.iter().all(|&e| e > 0) {
                    out.push(ImageBox { offset: lo, extent, ..*b });
                }
            }
        }
    }
    out
}

/// The buffer-image copies that move `part` of `img` to or from a memory's backing buffer, the first one at
/// `memory_offset` and the others after it (each tight), and the bytes each takes. Empty for a multisampled image.
pub fn part_regions(img: &Image, part: &ImagePart, memory_offset: u64) -> Vec<(VkBufferImageCopy, u64)> {
    if img.samples > 1 {
        return Vec::new();
    }
    let region = |at: u64, aspect: VkImageAspectFlags, mip: u32, layer: u32, offset: [i32; 3], extent: [u32; 3]| box_region(img, at, &ImageBox { aspect, mip, layer, offset, extent });
    let three = img.image_type == VK_IMAGE_TYPE_3D;
    let layers = if three { 1 } else { img.array_layers };
    // The levels one after the other from `first`, the way a mip tail (and a whole image) is laid out.
    let levels = |out: &mut Vec<(VkBufferImageCopy, u64)>, running: &mut u64, aspect: VkImageAspectFlags, layer: u32, first: u32| {
        for mip in first..img.mip_levels {
            let (w, h, d) = img.mip_extent(mip);
            let r = region(memory_offset + *running, aspect, mip, layer, [0, 0, 0], [w, h, d]);
            *running += r.1;
            out.push(r);
        }
    };
    let mut out = Vec::new();
    match *part {
        ImagePart::Block { aspect, mip, layer, offset, extent } => out.push(region(memory_offset, aspect, mip, layer, offset, extent)),
        ImagePart::Tail { aspect, layer } => {
            let Some(first) = img.sparse_layout().and_then(|l| l.aspects.iter().find(|a| a.aspect == aspect).map(|a| a.mip_tail_first_lod)) else { return out };
            levels(&mut out, &mut 0, aspect, layer, first);
        }
        ImagePart::Whole => {
            let mut running = 0;
            let all = img.info.aspects();
            for aspect in [VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT].into_iter().filter(|a| all & a != 0) {
                for layer in 0..layers {
                    levels(&mut out, &mut running, aspect, layer, 0);
                }
            }
        }
    }
    out
}

/// The shape of the part of a sparse image a view covers, for [`residency_words`].
pub struct ViewPages {
    pub aspect: VkImageAspectFlags,
    pub granularity: VkExtent3D,
    /// The first level (of the image) in the mip tail (`u32::MAX`: the image has none).
    pub tail_first_lod: u32,
    pub three: bool,
    pub base_mip: u32,
    /// The extent of each level of the view.
    pub extents: Vec<[u32; 3]>,
    pub base_layer: u32,
    pub layers: u32,
    /// The samples of a texel (1: not multisampled). A multisampled image is read and written as a layered image of a layer for
    /// every sample of every layer (layer * samples + sample, see `Image::sample_layer`), so its pages in z are those layers.
    pub samples: u32,
}

/// The residency record of a view (see `vk_shader::BindingEntry::residency`): which pages of each of its levels are in the
/// bound `parts`. The pages of a level that is not 3D are its blocks in x and y and the layers of the view in z (a layer of a
/// multisampled view is one page of each of its samples); a level in the mip tail is one page of each layer, bound with the tail.
pub fn residency_words(view: &ViewPages, parts: &[ImagePart]) -> Vec<u32> {
    let g = view.granularity;
    let (gw, gh, gd) = (g.width.max(1), g.height.max(1), g.depth.max(1));
    let in_tail = |mip: u32| mip >= view.tail_first_lod;
    let samples = view.samples.max(1);
    let z_layers = view.layers * samples;
    // (Pages per level in x, y, z.)
    let grid: Vec<[u32; 3]> = view
        .extents
        .iter()
        .enumerate()
        .map(|(l, e)| {
            if in_tail(view.base_mip + l as u32) {
                [1, 1, if view.three { 1 } else { z_layers }]
            } else {
                [e[0].div_ceil(gw), e[1].div_ceil(gh), if view.three { e[2].div_ceil(gd) } else { z_layers }]
            }
        })
        .collect();
    let first_bit: Vec<u32> = grid
        .iter()
        .scan(0, |at, n| {
            let first = *at;
            *at += n[0] * n[1] * n[2];
            Some(first)
        })
        .collect();
    let bits: u32 = grid.iter().map(|n| n[0] * n[1] * n[2]).sum();
    let n = grid.len();
    let mut out = vec![0u32; 8 + 4 * n + bits.div_ceil(32).max(1) as usize];
    out[..5].copy_from_slice(&[n as u32, 0, gw, gh, if view.three { gd } else { 1 }]);
    for (l, (n, first)) in grid.iter().zip(&first_bit).enumerate() {
        out[8 + 4 * l..12 + 4 * l].copy_from_slice(&[*first, n[0], n[1], n[2]]);
    }
    let bitmap = 8 + 4 * n;
    let mut set = |l: usize, x: u32, y: u32, z: u32| {
        let at = grid[l];
        let bit = first_bit[l] + (z * at[1] + y) * at[0] + x;
        out[bitmap + (bit >> 5) as usize] |= 1 << (bit & 31);
    };
    let layers = view.base_layer..view.base_layer + view.layers;
    for part in parts {
        match *part {
            ImagePart::Block { aspect, mip, layer, offset, extent } if aspect & view.aspect != 0 => {
                let Some(l) = mip.checked_sub(view.base_mip).map(|l| l as usize).filter(|&l| l < n && !in_tail(mip)) else { continue };
                let (x0, y0, z0) = (offset[0] as u32 / gw, offset[1] as u32 / gh, offset[2] as u32 / gd);
                let (x1, y1, z1) = ((offset[0] as u32 + extent[0]).div_ceil(gw), (offset[1] as u32 + extent[1]).div_ceil(gh), (offset[2] as u32 + extent[2]).div_ceil(gd));
                let z_pages = if view.three {
                    z0..z1
                } else if layers.contains(&layer) {
                    (layer - view.base_layer) * samples..(layer - view.base_layer + 1) * samples
                } else {
                    continue;
                };
                for z in z_pages {
                    for y in y0..y1.min(grid[l][1]) {
                        for x in x0..x1.min(grid[l][0]) {
                            set(l, x, y, z);
                        }
                    }
                }
            }
            ImagePart::Tail { aspect, layer } if aspect & view.aspect != 0 && (view.three || layers.contains(&layer)) => {
                let z_pages = if view.three { 0..1 } else { (layer - view.base_layer) * samples..(layer - view.base_layer + 1) * samples };
                for l in 0..n {
                    if in_tail(view.base_mip + l as u32) {
                        for z in z_pages.clone() {
                            set(l, 0, 0, z);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// The residency record of a texel buffer view (see `vk_shader::BindingEntry::residency`): one level of one row of pages, the
/// blocks of the buffer that hold the view's texels (`texels` of `texel_bytes` at `offset`), a set bit for each block that is
/// bound. A texel is resident when the block of its first byte is.
pub fn buffer_residency_words(segs: &[BufferSeg], offset: u64, texels: u32, texel_bytes: u32) -> Vec<u32> {
    let block = crate::sparse::BLOCK_BYTES;
    let per_page = (block / u64::from(texel_bytes.max(1))).max(1) as u32;
    let pages = texels.div_ceil(per_page).max(1);
    let mut out = vec![0u32; 12 + pages.div_ceil(32) as usize];
    out[..5].copy_from_slice(&[1, 0, per_page, 1, 1]);
    out[8..12].copy_from_slice(&[0, pages, 1, 1]);
    for page in 0..pages {
        let first = offset + u64::from(page) * u64::from(per_page) * u64::from(texel_bytes);
        if segs.iter().any(|s| s.start <= first && first < s.end) {
            out[12 + (page >> 5) as usize] |= 1 << (page & 31);
        }
    }
    out
}

/// The residency record of a writable storage block (see `vk_shader::BindingEntry::residency`): the words of the descriptor's range
/// (`bytes` from `offset` of the buffer) that memory is bound to, as `[n, start 0, end 0, start 1, end 1, ...]`, the ranges of word
/// indices (from the start of the range) in order and apart. A word is bound when its first byte is. `None` for a buffer with no
/// sparse binding: all of its words are.
pub fn buffer_range_words(segs: Option<&[BufferSeg]>, offset: u64, bytes: u64) -> Vec<u32> {
    let Some(segs) = segs else { return vec![1, 0, u32::MAX] };
    let end = offset.saturating_add(bytes);
    let mut ranges: Vec<(u64, u64)> = segs
        .iter()
        .filter_map(|s| {
            let (from, to) = (s.start.max(offset), s.end.min(end));
            (from < to).then(|| ((from - offset).div_ceil(4), (to - offset).div_ceil(4)))
        })
        .filter(|(from, to)| from < to)
        .collect();
    ranges.sort();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (from, to) in ranges {
        match merged.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => merged.push((from, to)),
        }
    }
    let mut out = vec![merged.len() as u32];
    out.extend(merged.iter().flat_map(|&(from, to)| [from.min(u64::from(u32::MAX)) as u32, to.min(u64::from(u32::MAX)) as u32]));
    out
}

/// Two ranges of one sparse buffer that are bound to the same bytes of one memory: `[a, a + len)` and `[b, b + len)` hold the
/// same contents (`a < b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliasRange {
    pub a: u64,
    pub b: u64,
    pub len: u64,
}

/// The pairs of ranges of `segs` that share memory.
pub fn alias_ranges(segs: &[BufferSeg]) -> Vec<AliasRange> {
    let mut out = Vec::new();
    let mut order: Vec<&BufferSeg> = segs.iter().collect();
    order.sort_by_key(|s| (Arc::as_ptr(&s.memory) as usize, s.memory_offset));
    for (i, x) in order.iter().enumerate() {
        let x_end = x.memory_offset + (x.end - x.start);
        for y in order[i + 1..].iter().take_while(|y| Arc::ptr_eq(&y.memory, &x.memory) && y.memory_offset < x_end) {
            let y_end = y.memory_offset + (y.end - y.start);
            let (lo, hi) = (x.memory_offset.max(y.memory_offset), x_end.min(y_end));
            let (xs, ys) = (x.start + (lo - x.memory_offset), y.start + (lo - y.memory_offset));
            out.push(AliasRange { a: xs.min(ys), b: xs.max(ys), len: hi - lo });
        }
    }
    out.sort_by_key(|r| (r.a, r.b));
    out
}

/// The parts of the sorted, disjoint ranges `list` inside `[lo, hi)`.
fn clip(list: &[(u64, u64)], lo: u64, hi: u64) -> Vec<(u64, u64)> {
    list.iter().filter_map(|&(s, e)| (s.max(lo) < e.min(hi)).then(|| (s.max(lo), e.min(hi)))).collect()
}

/// The sorted, disjoint ranges that cover what `ranges` cover.
pub fn merge_ranges(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|r| r.0 < r.1);
    ranges.sort();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for r in ranges {
        match out.last_mut() {
            Some(last) if r.0 <= last.1 => last.1 = last.1.max(r.1),
            _ => out.push(r),
        }
    }
    out
}

/// The parts of `list` that `minus` does not cover (both sorted and disjoint).
fn subtract(list: &[(u64, u64)], minus: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for &(mut s, e) in list {
        for &(ms, me) in minus {
            if ms >= e || me <= s {
                continue;
            }
            if ms > s {
                out.push((s, ms));
            }
            s = s.max(me);
        }
        if s < e {
            out.push((s, e));
        }
    }
    out
}

/// The ranges of `[0, size)` of a sparse buffer that none of the sorted, disjoint segments `segs` binds.
pub fn unbound_ranges(segs: &[BufferSeg], size: u64) -> Vec<(u64, u64)> {
    let bound: Vec<(u64, u64)> = segs.iter().map(|s| (s.start, s.end)).collect();
    subtract(&[(0, size)], &bound)
}

/// The parts of the sorted, disjoint `unbound` ranges that the writes `written` reached, widened to whole words (a clear takes
/// nothing smaller): what a device that reports `residencyNonResidentStrict` has to discard.
pub fn discarded(unbound: &[(u64, u64)], written: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let words = merge_ranges(written.iter().map(|&(s, e)| (s & !3, (e + 3) & !3)).collect());
    merge_ranges(unbound.iter().flat_map(|&(s, e)| clip(&words, s, e)).collect())
}

/// The copies `(from, to, len)` that make the aliased ranges equal after the ranges `dirty` were written. Where both sides
/// of a pair were written the lower one wins.
pub fn alias_copies(pairs: &[AliasRange], dirty: &[(u64, u64)]) -> Vec<(u64, u64, u64)> {
    let dirty = merge_ranges(dirty.to_vec());
    let mut out = Vec::new();
    for p in pairs {
        let from_a = clip(&dirty, p.a, p.a + p.len);
        let from_b = clip(&dirty, p.b, p.b + p.len);
        let a_in_b: Vec<(u64, u64)> = from_a.iter().map(|&(s, e)| (s - p.a + p.b, e - p.a + p.b)).collect();
        out.extend(from_a.iter().map(|&(s, e)| (s, s - p.a + p.b, e - s)));
        out.extend(subtract(&from_b, &a_in_b).into_iter().map(|(s, e)| (s, s - p.b + p.a, e - s)));
    }
    out
}

/// The buffers that hold the same contents (sparse buffers bound the same way to the same memory, and buffers bound to the same
/// bytes of a memory), kept equal at the synchronization points.
pub struct AliasGroup {
    members: std::sync::Mutex<Vec<(Weak<Buffer>, u64)>>,
}

impl AliasGroup {
    pub fn new(members: &[Arc<Buffer>]) -> AliasGroup {
        AliasGroup { members: std::sync::Mutex::new(members.iter().map(|b| (Arc::downgrade(b), b.version())).collect()) }
    }

    pub fn contains(&self, buffer: &Arc<Buffer>) -> bool {
        crate::util::lock(&self.members).iter().any(|(w, _)| w.upgrade().is_some_and(|b| Arc::ptr_eq(&b, buffer)))
    }

    /// The members that are still alive.
    pub fn live(&self) -> usize {
        crate::util::lock(&self.members).iter().filter(|(w, _)| w.strong_count() > 0).count()
    }

    pub fn remove(&self, buffer: &Arc<Buffer>) {
        crate::util::lock(&self.members).retain(|(w, _)| w.as_ptr() != Arc::as_ptr(buffer));
    }

    pub fn add(&self, buffer: &Arc<Buffer>) {
        crate::util::lock(&self.members).push((Arc::downgrade(buffer), buffer.version()));
    }

    /// The members the GPU or the host changed since the last synchronization, and all the live members. A member that is
    /// gone is dropped.
    pub fn changed(&self) -> (Vec<Arc<Buffer>>, Vec<Arc<Buffer>>) {
        let mut members = crate::util::lock(&self.members);
        members.retain(|(w, _)| w.strong_count() > 0);
        let all: Vec<Arc<Buffer>> = members.iter().filter_map(|(w, _)| w.upgrade()).collect();
        let changed = members.iter().filter_map(|(w, seen)| w.upgrade().filter(|b| b.version() != *seen)).collect();
        (changed, all)
    }

    /// Every member holds the contents again: the versions are the ones now.
    pub fn synchronized(&self) {
        for (w, seen) in crate::util::lock(&self.members).iter_mut() {
            if let Some(b) = w.upgrade() {
                *seen = b.version();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start: u64, end: u64, memory: &Arc<DeviceMemory>, offset: u64) -> BufferSeg {
        BufferSeg { start, end, memory: memory.clone(), memory_offset: offset }
    }

    fn aspect_layout(tail_first_lod: u32) -> crate::sparse::AspectLayout {
        crate::sparse::AspectLayout {
            aspect: VK_IMAGE_ASPECT_COLOR_BIT,
            granularity: VkExtent3D { width: 128, height: 128, depth: 1 },
            mip_tail_first_lod: tail_first_lod,
            mip_tail_size: 65536,
            mip_tail_offset: 0,
            offset: 0,
            layer_bytes: 0,
        }
    }

    fn image_seg(part: ImagePart, memory: &Arc<DeviceMemory>) -> ImageSeg {
        ImageSeg { part, memory: memory.clone(), memory_offset: 0 }
    }

    fn whole(mip: u32, extent: [u32; 3]) -> ImageBox {
        ImageBox { aspect: VK_IMAGE_ASPECT_COLOR_BIT, mip, layer: 0, offset: [0, 0, 0], extent }
    }

    #[test]
    fn a_level_with_blocks_is_unbound_where_no_block_is() {
        let memory = DeviceMemory::new(1 << 20, 0);
        let a = aspect_layout(3);
        let level = |_: u32| (300u32, 200u32, 1u32);
        // 300 x 200 texels in 128 x 128 blocks: 3 x 2 blocks. Bound: (0,0) and (256,128).
        let segs = [
            image_seg(block(0, 0, [0, 0, 0], [128, 128, 1]), &memory),
            image_seg(block(0, 0, [256, 128, 0], [44, 72, 1]), &memory),
        ];
        let out = unbound_boxes(Some(&a), level, &segs, &whole(0, [300, 200, 1]));
        let mut offsets: Vec<([i32; 3], [u32; 3])> = out.iter().map(|b| (b.offset, b.extent)).collect();
        offsets.sort();
        assert_eq!(
            offsets,
            vec![([0, 128, 0], [128, 72, 1]), ([128, 0, 0], [128, 128, 1]), ([128, 128, 0], [128, 72, 1]), ([256, 0, 0], [44, 128, 1])]
        );
        // A box inside one bound block has nothing unbound; one that straddles two blocks keeps its part of the unbound one.
        let inside = ImageBox { offset: [10, 10, 0], extent: [20, 20, 1], ..whole(0, [0; 3]) };
        assert!(unbound_boxes(Some(&a), level, &segs, &inside).is_empty());
        let straddle = ImageBox { offset: [100, 10, 0], extent: [60, 20, 1], ..whole(0, [0; 3]) };
        let out = unbound_boxes(Some(&a), level, &segs, &straddle);
        assert_eq!(out.iter().map(|b| (b.offset, b.extent)).collect::<Vec<_>>(), vec![([128, 10, 0], [32, 20, 1])]);
    }

    #[test]
    fn the_mip_tail_and_an_image_without_blocks_are_bound_as_a_whole() {
        let memory = DeviceMemory::new(1 << 20, 0);
        let a = aspect_layout(1);
        let level = |_: u32| (64u32, 64u32, 1u32);
        let tail = whole(2, [16, 16, 1]);
        assert_eq!(unbound_boxes(Some(&a), level, &[], &tail), vec![tail]);
        let other_layer = image_seg(ImagePart::Tail { aspect: VK_IMAGE_ASPECT_COLOR_BIT, layer: 1 }, &memory);
        assert_eq!(unbound_boxes(Some(&a), level, &[other_layer], &tail), vec![tail]);
        let bound = image_seg(ImagePart::Tail { aspect: VK_IMAGE_ASPECT_COLOR_BIT, layer: 0 }, &memory);
        assert!(unbound_boxes(Some(&a), level, &[bound], &tail).is_empty());
        let b = whole(0, [64, 64, 1]);
        assert_eq!(unbound_boxes(None, level, &[], &b), vec![b]);
        assert!(unbound_boxes(None, level, &[image_seg(ImagePart::Whole, &memory)], &b).is_empty());
    }

    #[test]
    fn the_unbound_ranges_are_what_no_segment_binds() {
        let memory = DeviceMemory::new(1 << 20, 0);
        let segs = [seg(65536, 131072, &memory, 0), seg(196608, 262144, &memory, 0)];
        assert_eq!(unbound_ranges(&segs, 327680), vec![(0, 65536), (131072, 196608), (262144, 327680)]);
        assert_eq!(unbound_ranges(&[], 4096), vec![(0, 4096)]);
        assert!(unbound_ranges(&[seg(0, 4096, &memory, 0)], 4096).is_empty());
    }

    #[test]
    fn writes_into_unbound_ranges_are_discarded_by_whole_words() {
        let unbound = [(0, 65536), (131072, 196608)];
        // A byte in the first range, a span across the bound page and the second range, a write only to bound memory.
        assert_eq!(discarded(&unbound, &[(5, 6)]), vec![(4, 8)]);
        assert_eq!(discarded(&unbound, &[(65000, 140000)]), vec![(65000, 65536), (131072, 140000)]);
        assert!(discarded(&unbound, &[(70000, 80000)]).is_empty());
        // Touching writes merge.
        assert_eq!(discarded(&unbound, &[(8, 16), (16, 20)]), vec![(8, 20)]);
    }

    fn spans(segs: &[BufferSeg]) -> Vec<(u64, u64, u64)> {
        segs.iter().map(|s| (s.start, s.end, s.memory_offset)).collect()
    }

    fn view(extents: &[[u32; 3]], tail_first_lod: u32, layers: u32) -> ViewPages {
        ViewPages { aspect: VK_IMAGE_ASPECT_COLOR_BIT, granularity: VkExtent3D { width: 128, height: 128, depth: 1 }, tail_first_lod, three: false, base_mip: 0, extents: extents.to_vec(), base_layer: 0, layers, samples: 1 }
    }

    fn block(mip: u32, layer: u32, offset: [i32; 3], extent: [u32; 3]) -> ImagePart {
        ImagePart::Block { aspect: VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, offset, extent }
    }

    /// Whether the record says the texel `(x, y, z)` of the level is resident, the way the shader reads it.
    fn resident(words: &[u32], level: u32, x: u32, y: u32, z: u32) -> bool {
        let nl = words[0];
        let e = (8 + 4 * level) as usize;
        let (nx, ny, nz) = (words[e + 1], words[e + 2], words[e + 3]);
        let (px, py, pz) = ((x / words[2]).min(nx - 1), (y / words[3]).min(ny - 1), (z / words[4]).min(nz - 1));
        let b = words[e] + (pz * ny + py) * nx + px;
        (words[(8 + 4 * nl + (b >> 5)) as usize] >> (b & 31)) & 1 != 0
    }

    #[test]
    fn a_record_lists_the_bound_blocks_of_each_level() {
        // 256x256 (2x2 blocks), 128x128 (one block), then the tail (64x64).
        let extents = [[256, 256, 1], [128, 128, 1], [64, 64, 1]];
        let parts = [block(0, 0, [128, 0, 0], [128, 128, 1]), block(1, 0, [0, 0, 0], [128, 128, 1]), ImagePart::Tail { aspect: VK_IMAGE_ASPECT_COLOR_BIT, layer: 0 }];
        let w = residency_words(&view(&extents, 2, 1), &parts);
        assert_eq!(w[..5], [3, 0, 128, 128, 1]);
        assert_eq!(w[8..12], [0, 2, 2, 1]);
        assert_eq!(w[12..16], [4, 1, 1, 1]);
        assert_eq!(w[16..20], [5, 1, 1, 1]);
        assert!(!resident(&w, 0, 0, 0, 0) && resident(&w, 0, 130, 5, 0) && !resident(&w, 0, 5, 200, 0) && !resident(&w, 0, 200, 200, 0));
        assert!(resident(&w, 1, 77, 100, 0));
        assert!(resident(&w, 2, 3, 3, 0));
    }

    #[test]
    fn the_layers_of_a_view_are_its_depth_pages() {
        let extents = [[128, 128, 1], [64, 64, 1]];
        let parts = [block(0, 1, [0, 0, 0], [128, 128, 1]), block(0, 3, [0, 0, 0], [128, 128, 1]), ImagePart::Tail { aspect: VK_IMAGE_ASPECT_COLOR_BIT, layer: 2 }];
        // A view of layers 1..4.
        let mut v = view(&extents, 1, 3);
        v.base_layer = 1;
        let w = residency_words(&v, &parts);
        assert_eq!(w[8..12], [0, 1, 1, 3]);
        assert_eq!(w[12..16], [3, 1, 1, 3]);
        assert!([true, false, true].iter().enumerate().all(|(z, &r)| resident(&w, 0, 4, 4, z as u32) == r));
        assert!([false, true, false].iter().enumerate().all(|(z, &r)| resident(&w, 1, 4, 4, z as u32) == r));
    }

    #[test]
    fn a_multisampled_view_pages_every_sample_of_a_layer_alike() {
        // Two layers of 4 samples: the shader asks about layer * 4 + sample.
        let extents = [[256, 128, 1]];
        let mut v = view(&extents, u32::MAX, 2);
        v.samples = 4;
        let w = residency_words(&v, &[block(0, 1, [128, 0, 0], [128, 128, 1])]);
        assert_eq!(w[8..12], [0, 2, 1, 8]);
        for z in 0..8 {
            // (Only the right block of the second layer is bound.)
            assert_eq!(resident(&w, 0, 130, 5, z), z >= 4, "sample layer {z}");
            assert!(!resident(&w, 0, 5, 5, z), "sample layer {z}");
        }
    }

    #[test]
    fn a_three_dimensional_view_pages_in_depth() {
        let mut v = view(&[[128, 128, 8], [64, 64, 4]], 2, 1);
        v.three = true;
        v.granularity.depth = 4;
        let w = residency_words(&v, &[block(0, 0, [0, 0, 4], [128, 128, 4]), block(1, 0, [0, 0, 0], [64, 64, 4])]);
        assert_eq!(w[..5], [2, 0, 128, 128, 4]);
        assert!(!resident(&w, 0, 1, 1, 3) && resident(&w, 0, 1, 1, 4) && resident(&w, 0, 1, 1, 7));
        assert!(resident(&w, 1, 1, 1, 3));
    }

    #[test]
    fn a_view_of_later_levels_counts_its_own_levels() {
        let extents = [[128, 128, 1], [64, 64, 1]];
        let mut v = view(&extents, u32::MAX, 1);
        v.base_mip = 1;
        let w = residency_words(&v, &[block(1, 0, [0, 0, 0], [128, 128, 1])]);
        assert_eq!(w[0], 2);
        assert!(resident(&w, 0, 1, 1, 0) && !resident(&w, 1, 1, 1, 0));
    }

    #[test]
    fn a_storage_block_record_lists_the_bound_words_of_its_range() {
        let m = DeviceMemory::new(1 << 20, 0);
        // Pages 0 and 2 of a four page buffer are bound (a page is 16384 words).
        let segs = [seg(0, 65536, &m, 0), seg(131072, 196608, &m, 65536)];
        assert_eq!(buffer_range_words(Some(&segs), 0, 4 * 65536), vec![2, 0, 16384, 32768, 49152]);
        // A range that starts in the middle of the second page, which is not bound, and ends in the third.
        assert_eq!(buffer_range_words(Some(&segs), 65536 + 400, 65536), vec![1, (131072 - 65536 - 400) / 4, 16384]);
        // Pages that touch are one range; the end is the end of the range's bytes.
        let touching = [seg(0, 65536, &m, 0), seg(65536, 131072, &m, 65536)];
        assert_eq!(buffer_range_words(Some(&touching), 0, 100000), vec![1, 0, 25000]);
        // Nothing bound, and a buffer with no sparse binding.
        assert_eq!(buffer_range_words(Some(&[]), 0, 65536), vec![0]);
        assert_eq!(buffer_range_words(None, 0, 65536), vec![1, 0, u32::MAX]);
    }

    #[test]
    fn the_blocks_of_a_texel_buffer_are_its_pages() {
        let m = DeviceMemory::new(1 << 20, 0);
        let segs = [seg(0, 65536, &m, 0), seg(131072, 196608, &m, 65536)];
        // 4-byte texels: 16384 to a block; 40000 texels reach the third.
        let w = buffer_residency_words(&segs, 0, 40000, 4);
        assert_eq!(w[..5], [1, 0, 16384, 1, 1]);
        assert_eq!(w[8..12], [0, 3, 1, 1]);
        assert_eq!(w[12], 0b101);
        // A view that starts in the second block.
        let w = buffer_residency_words(&segs, 65536, 32768, 4);
        assert_eq!(w[12], 0b10);
    }

    #[test]
    fn a_bind_over_the_middle_splits_the_old_segment() {
        let (a, b) = (DeviceMemory::new(1000, 0), DeviceMemory::new(1000, 0));
        let mut segs = vec![seg(0, 100, &a, 0)];
        let removed = replace_range(&mut segs, 40, 60, Some(seg(40, 60, &b, 7)));
        assert_eq!(spans(&removed), [(40, 60, 40)]);
        assert_eq!(spans(&segs), [(0, 40, 0), (40, 60, 7), (60, 100, 60)]);
    }

    #[test]
    fn an_unbind_drops_what_it_covers() {
        let a = DeviceMemory::new(1000, 0);
        let mut segs = vec![seg(0, 50, &a, 100), seg(50, 100, &a, 300)];
        let removed = replace_range(&mut segs, 25, 75, None);
        assert_eq!(spans(&removed), [(25, 50, 125), (50, 75, 300)]);
        assert_eq!(spans(&segs), [(0, 25, 100), (75, 100, 325)]);
    }

    #[test]
    fn a_bind_of_free_space_replaces_nothing() {
        let a = DeviceMemory::new(1000, 0);
        let mut segs = vec![seg(0, 10, &a, 0)];
        assert!(replace_range(&mut segs, 20, 30, Some(seg(20, 30, &a, 20))).is_empty());
        assert_eq!(segs.len(), 2);
    }

    #[test]
    fn segments_are_the_same_when_ranges_memory_and_offsets_are() {
        let (a, b) = (DeviceMemory::new(1000, 0), DeviceMemory::new(1000, 0));
        assert!(same_segments(&[seg(0, 10, &a, 4)], &[seg(0, 10, &a, 4)]));
        assert!(!same_segments(&[seg(0, 10, &a, 4)], &[seg(0, 10, &b, 4)]));
        assert!(!same_segments(&[seg(0, 10, &a, 4)], &[seg(0, 10, &a, 8)]));
    }

    #[test]
    fn a_chunk_bound_twice_is_a_pair_of_ranges() {
        let (a, b) = (DeviceMemory::new(1000, 0), DeviceMemory::new(1000, 0));
        let segs = [seg(0, 100, &a, 0), seg(200, 300, &b, 0), seg(300, 400, &a, 0)];
        assert_eq!(alias_ranges(&segs), [AliasRange { a: 0, b: 300, len: 100 }]);
        // Overlapping memory ranges pair the overlap.
        let segs = [seg(0, 100, &a, 0), seg(500, 600, &a, 50)];
        assert_eq!(alias_ranges(&segs), [AliasRange { a: 50, b: 500, len: 50 }]);
        assert!(alias_ranges(&[seg(0, 100, &a, 0), seg(100, 200, &a, 100)]).is_empty());
    }

    #[test]
    fn a_write_to_one_side_reaches_the_other() {
        let pairs = [AliasRange { a: 0, b: 300, len: 100 }];
        assert_eq!(alias_copies(&pairs, &[(300, 340)]), [(300, 0, 40)]);
        assert_eq!(alias_copies(&pairs, &[(10, 20), (350, 360)]), [(10, 310, 10), (350, 50, 10)]);
        assert!(alias_copies(&pairs, &[(100, 300)]).is_empty());
    }

    #[test]
    fn where_both_sides_were_written_the_lower_one_wins() {
        let pairs = [AliasRange { a: 0, b: 300, len: 100 }];
        assert_eq!(alias_copies(&pairs, &[(0, 400)]), [(0, 300, 100)]);
        // (B's 320..330 is the A-side write's 20..30 again: only 330..340 is B's own.)
        assert_eq!(alias_copies(&pairs, &[(0, 30), (320, 340)]), [(0, 300, 30), (330, 30, 10)]);
    }

    #[test]
    fn written_ranges_merge() {
        assert_eq!(merge_ranges(vec![(10, 20), (0, 5), (15, 30), (5, 6), (40, 40)]), [(0, 6), (10, 30)]);
    }

    #[test]
    fn a_block_bound_again_with_another_extent_is_the_same_slot() {
        let at = |w| ImagePart::Block { aspect: VK_IMAGE_ASPECT_COLOR_BIT, mip: 0, layer: 1, offset: [128, 0, 0], extent: [w, 128, 1] };
        assert!(at(128).same_slot(&at(64)));
        assert!(!at(128).same_slot(&ImagePart::Block { aspect: VK_IMAGE_ASPECT_COLOR_BIT, mip: 0, layer: 1, offset: [0, 0, 0], extent: [128, 128, 1] }));
        assert!(ImagePart::Whole.same_slot(&ImagePart::Whole));
    }
}
