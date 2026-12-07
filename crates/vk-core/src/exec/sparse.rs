//! Sparse binds as the queue executes them, and the sparse resources that hold the same contents (see
//! [`crate::sparse_bind`]).

use super::*;
use crate::memory::DeviceMemory;
use crate::sparse_bind::{
    alias_copies, alias_ranges, parts_in_range, parts_touched, part_regions, plane_ops, replace_range, same_image_segments, same_segments, AliasGroup, BlockBind, BufferSeg, ImagePart, ImageSeg,
    RangeBind, SparseOp,
};
use crate::sparse_bind::{box_region, discarded, unbound_boxes, unbound_ranges, ImageBox};

impl Exec<'_> {
    /// Executes the binds of one `VkBindSparseInfo`.
    pub fn sparse_bind(&mut self, op: &SparseOp) {
        // (The planes of a multi-planar image are the sparse images.)
        if let Some(ops) = plane_ops(op) {
            for op in &ops {
                self.sparse_bind(op);
            }
            return;
        }
        self.sync_alias_groups();
        match op {
            SparseOp::Buffer(buffer, binds) => {
                for bind in binds {
                    self.bind_buffer_range(buffer, bind);
                }
                self.alias_buffer(buffer);
            }
            SparseOp::ImageOpaque(image, binds) => {
                for bind in binds {
                    self.bind_opaque_range(image, bind);
                }
                self.alias_image(image);
            }
            SparseOp::ImageBlocks(image, binds) => {
                for bind in binds {
                    self.bind_block(image, bind);
                }
                self.alias_image(image);
            }
        }
    }

    fn bind_buffer_range(&mut self, buffer: &Arc<Buffer>, bind: &RangeBind) {
        let start = bind.resource_offset;
        let end = (bind.resource_offset + bind.size).min(buffer.size);
        if start >= end {
            return;
        }
        let seg = bind.memory.as_ref().map(|memory| BufferSeg { start, end, memory: memory.clone(), memory_offset: bind.memory_offset });
        let replaced = replace_range(&mut buffer.sparse_segs(), start, end, seg.clone());
        for old in &replaced {
            // The memory keeps what the range held.
            let Some(backing) = old.memory.sparse_backing(self.dev) else { continue };
            let size = old.end - old.start;
            if old.memory_offset + size <= backing.size {
                self.stream.end_pass();
                self.copy_buffer(buffer, &backing, &[VkBufferCopy { srcOffset: old.start, dstOffset: old.memory_offset, size }]);
            }
        }
        let Some(seg) = seg else {
            // What is not bound reads as zero.
            let ranges: Vec<(u64, u64)> = replaced.iter().map(|old| (old.start, old.end)).collect();
            self.clear_buffer_ranges(buffer, &ranges);
            return;
        };
        seg.memory.add_sparse_buffer(buffer);
        if seg.memory.is_host_visible() {
            // The application writes and reads that memory through its mapping: the buffer follows it (see `Buffer::upload_host_changes`).
            self.dev.register_host_buffer(buffer);
            self.stream.end_pass();
            buffer.take_host_segment(self.stream, &seg);
        }
        // The range takes what the new memory holds, if it ever held anything.
        if let Some(backing) = seg.memory.existing_sparse_backing() {
            let size = seg.end - seg.start;
            if seg.memory_offset + size <= backing.size {
                self.stream.end_pass();
                self.copy_buffer(&backing, buffer, &[VkBufferCopy { srcOffset: seg.memory_offset, dstOffset: seg.start, size }]);
            }
        }
    }

    fn bind_block(&mut self, image: &Arc<Image>, bind: &BlockBind) {
        let s = bind.subresource;
        let part = ImagePart::Block {
            aspect: s.aspectMask,
            mip: s.mipLevel,
            layer: s.arrayLayer,
            offset: [bind.offset.x, bind.offset.y, bind.offset.z],
            extent: [bind.extent.width, bind.extent.height, bind.extent.depth],
        };
        self.rebind_image_part(image, part, bind.memory.as_ref().map(|m| (m.clone(), bind.memory_offset)));
    }

    fn bind_opaque_range(&mut self, image: &Arc<Image>, bind: &RangeBind) {
        let (start, end) = (bind.resource_offset, bind.resource_offset + bind.size);
        // The parts the range binds wholly; the ones it unbinds are the parts that were bound there.
        for (part, at) in parts_in_range(image, start, end) {
            self.rebind_image_part(image, part, bind.memory.as_ref().map(|m| (m.clone(), bind.memory_offset + at)));
        }
        // A part bound a piece at a time (a mip tail of several blocks, an image with no block shape) is bound from its first piece on; the
        // memory it holds is not kept when it is unbound or rebound, and a piece that is unbound leaves it bound.
        for (part, at) in parts_touched(image, start, end) {
            let Some(memory) = &bind.memory else { continue };
            if image.sparse_segs().iter().any(|s| s.part.same_slot(&part)) {
                continue;
            }
            let memory_offset = if at >= start { bind.memory_offset + (at - start) } else { bind.memory_offset.saturating_sub(start - at) };
            self.rebind_image_part(image, part, Some((memory.clone(), memory_offset)));
        }
    }

    /// `part` of `image` is bound to `new` (or unbound): what it held goes to the memory it leaves, and it takes what the
    /// memory it comes to holds.
    fn rebind_image_part(&mut self, image: &Arc<Image>, part: ImagePart, new: Option<(Arc<DeviceMemory>, u64)>) {
        let old = {
            let mut segs = image.sparse_segs();
            segs.iter().position(|s| s.part.same_slot(&part)).map(|i| segs.remove(i))
        };
        if let Some(old) = old {
            if let Some(backing) = old.memory.sparse_backing(self.dev) {
                self.stream.end_pass();
                for (region, bytes) in part_regions(image, &old.part, old.memory_offset) {
                    if region.bufferOffset + bytes <= backing.size {
                        self.copy_image_to_buffer(image, &backing, &region);
                    }
                }
            }
            // What is not bound reads as zero.
            if new.is_none() {
                for (region, bytes) in part_regions(image, &old.part, 0) {
                    self.zero_region(image, &VkBufferImageCopy { bufferOffset: 0, ..region }, bytes);
                }
            }
        }
        let Some((memory, memory_offset)) = new else { return };
        memory.add_sparse_image(image);
        let seg = ImageSeg { part, memory, memory_offset };
        image.sparse_segs().push(seg.clone());
        if let Some(backing) = seg.memory.existing_sparse_backing() {
            self.stream.end_pass();
            for (region, bytes) in part_regions(image, &seg.part, seg.memory_offset) {
                if region.bufferOffset + bytes <= backing.size {
                    self.copy_buffer_to_image(&backing, image, &region);
                }
            }
        }
    }

    /// Images with parts bound the same way to the same memory hold the same texels in those parts: they are peers that
    /// copy the shared parts (see [`Image::shared_parts`]).
    fn alias_image(&mut self, image: &Arc<Image>) {
        let segs = image.sparse_segs().clone();
        // (A bind may cover several blocks, so fewer binds than blocks is not yet a part that is not bound.)
        let unbound = segs.len() < parts_in_range(image, 0, u64::MAX).len().max(1) && {
            let layout = image.sparse_layout();
            Self::whole_boxes(image).iter().any(|b| {
                let aspect = layout.as_ref().map(|l| l.aspects.iter().find(|a| a.aspect == b.aspect));
                !matches!(aspect, Some(None)) && !unbound_boxes(aspect.flatten(), |mip| image.mip_extent(mip), &segs, b).is_empty()
            })
        };
        image.set_unbound_parts(unbound);
        let mut linked = false;
        for seg in &segs {
            for other in seg.memory.sparse_images() {
                if Arc::ptr_eq(&other, image) || !image.aliases_in_layout(&other) {
                    continue;
                }
                let theirs = other.sparse_segs().clone();
                let shared: Vec<ImagePart> = segs.iter().filter(|s| theirs.iter().any(|t| s.same_binding(t))).map(|s| s.part).collect();
                if shared.is_empty() {
                    continue;
                }
                let parts = (!same_image_segments(&segs, &theirs)).then_some(shared);
                image.set_shared_parts(parts.clone());
                other.set_shared_parts(parts);
                Image::link(image, &other);
                linked = true;
            }
        }
        if !linked && image.shared_parts().is_some() {
            // (A sparse image that was bound some other way than its peers has none left.)
            image.unlink();
            image.set_shared_parts(None);
        }
    }

    /// Sparse buffers bound the same way to the same memory hold the same contents: they are kept equal at the
    /// synchronization points ([`Exec::sync_alias_groups`]). The ranges of one buffer that are bound to the same memory
    /// are kept equal too.
    fn alias_buffer(&mut self, buffer: &Arc<Buffer>) {
        let segs = buffer.sparse_segs().clone();
        buffer.set_strict(!unbound_ranges(&segs, buffer.gpu_size()).is_empty());
        let ranges = alias_ranges(&segs);
        if !ranges.is_empty() {
            self.dev.register_aliased_buffer(buffer);
        }
        buffer.set_alias_ranges(ranges);
        // A buffer bound another way than the others of its group is not one of them any more.
        if let Some(group) = buffer.alias_group() {
            group.remove(buffer);
            buffer.set_alias_group(None);
        }
        if segs.is_empty() {
            return;
        }
        for seg in &segs {
            for other in seg.memory.sparse_buffers() {
                if Arc::ptr_eq(&other, buffer) || !same_segments(&segs, &other.sparse_segs()) {
                    continue;
                }
                match (buffer.alias_group(), other.alias_group()) {
                    (Some(group), _) if group.contains(&other) => {}
                    (Some(group), None) => {
                        group.add(&other);
                        other.set_alias_group(Some(group));
                    }
                    (None, Some(group)) => {
                        group.add(buffer);
                        buffer.set_alias_group(Some(group));
                    }
                    (None, None) => {
                        let group = Arc::new(AliasGroup::new(&[buffer.clone(), other.clone()]));
                        self.dev.register_alias_group(&group);
                        buffer.set_alias_group(Some(group.clone()));
                        other.set_alias_group(Some(group));
                    }
                    // (Two groups: the buffers stay in theirs.)
                    (Some(_), Some(_)) => {}
                }
            }
        }
    }

    /// `region` of `image`, `bytes` of it, is zero (written outside a pass).
    fn zero_region(&mut self, image: &Arc<Image>, region: &VkBufferImageCopy, bytes: u64) {
        let Some(zeros) = self.dev.zero_source(bytes) else { return };
        self.stream.end_pass();
        self.copy_buffer_to_image(&zeros, image, region);
    }

    /// The boxes `written` of a sparse image (all of it for `None`) are zero where no part of it is bound: what was written to
    /// the parts that are not bound is discarded. (A multisampled image is a texture of a layer for each sample of each layer:
    /// every sample of a texel that is not bound is zeroed.)
    pub(super) fn discard_image_writes(&mut self, image: &Arc<Image>, written: Option<&[ImageBox]>) {
        if !image.has_unbound_parts() {
            return;
        }
        let layout = image.sparse_layout();
        let segs = image.sparse_segs().clone();
        let whole;
        let boxes = match written {
            Some(boxes) => boxes,
            None => {
                whole = Self::whole_boxes(image);
                &whole
            }
        };
        let mut zeros = Vec::new();
        for b in boxes {
            let aspect = layout.as_ref().map(|l| l.aspects.iter().find(|a| a.aspect == b.aspect));
            if let Some(None) = aspect {
                continue;
            }
            zeros.extend(unbound_boxes(aspect.flatten(), |mip| image.mip_extent(mip), &segs, b));
        }
        for b in zeros {
            let (mut region, bytes) = box_region(image, 0, &b);
            for sample in 0..image.samples {
                // (The copy takes the layer as the layer of the texture, which is the sample's.)
                region.imageSubresource.baseArrayLayer = image.sample_layer(b.layer, sample);
                self.zero_region(image, &region, bytes);
            }
        }
    }

    /// A copy wrote the regions `(subresource, offset, extent)` of `image`: what that wrote to parts that are not bound is discarded.
    pub(super) fn discard_copy_writes(&mut self, image: &Arc<Image>, regions: impl Iterator<Item = (VkImageSubresourceLayers, [i32; 3], [u32; 3])>) {
        if !image.planes.is_empty() {
            // (The planes are the sparse images: a copy to a plane of the image writes the plane, in the texels of the plane.)
            for (sub, offset, extent) in regions {
                let Some((plane, (sx, sy))) = image.plane_target(sub.aspectMask) else { continue };
                let plane = plane.clone();
                let sub = VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, ..sub };
                let at = [offset[0] / sx as i32, offset[1] / sy as i32, offset[2]];
                let size = [extent[0].div_ceil(sx), extent[1].div_ceil(sy), extent[2]];
                self.discard_copy_writes(&plane, std::iter::once((sub, at, size)));
            }
            return;
        }
        if !image.has_unbound_parts() {
            return;
        }
        let boxes: Vec<ImageBox> = regions.flat_map(|(sub, offset, extent)| Self::layer_boxes(image, &sub, offset, extent)).collect();
        self.discard_image_writes(image, Some(&boxes));
    }

    /// Every level of every layer of every aspect of `image`, whole.
    fn whole_boxes(image: &Image) -> Vec<ImageBox> {
        let layers = if image.image_type == VK_IMAGE_TYPE_3D { 1 } else { image.array_layers };
        let mut out = Vec::new();
        for aspect in Self::aspect_bits(image.info.aspects()) {
            for layer in 0..layers {
                for mip in 0..image.mip_levels {
                    let (w, h, d) = image.mip_extent(mip);
                    out.push(ImageBox { aspect, mip, layer, offset: [0, 0, 0], extent: [w, h, d] });
                }
            }
        }
        out
    }

    fn aspect_bits(mask: VkImageAspectFlags) -> impl Iterator<Item = VkImageAspectFlags> {
        [VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT].into_iter().filter(move |a| mask & a != 0)
    }

    /// The boxes a copy writes in `sub` of `image` at `offset` with `extent`.
    pub(super) fn layer_boxes(image: &Image, sub: &VkImageSubresourceLayers, offset: [i32; 3], extent: [u32; 3]) -> Vec<ImageBox> {
        let layers = if sub.layerCount == VK_REMAINING_ARRAY_LAYERS { image.array_layers.saturating_sub(sub.baseArrayLayer) } else { sub.layerCount };
        let mut out = Vec::new();
        for aspect in Self::aspect_bits(sub.aspectMask) {
            for layer in sub.baseArrayLayer..sub.baseArrayLayer + layers {
                out.push(ImageBox { aspect, mip: sub.mipLevel, layer, offset, extent });
            }
        }
        out
    }

    /// The boxes a clear of `ranges` writes: the levels whole.
    pub(super) fn range_boxes(image: &Image, ranges: &[VkImageSubresourceRange]) -> Vec<ImageBox> {
        let mut out = Vec::new();
        for r in ranges {
            let mips = if r.levelCount == VK_REMAINING_MIP_LEVELS { image.mip_levels.saturating_sub(r.baseMipLevel) } else { r.levelCount };
            let layers = if r.layerCount == VK_REMAINING_ARRAY_LAYERS { image.array_layers.saturating_sub(r.baseArrayLayer) } else { r.layerCount };
            for aspect in Self::aspect_bits(r.aspectMask) {
                for mip in r.baseMipLevel..r.baseMipLevel + mips {
                    let (w, h, d) = image.mip_extent(mip);
                    for layer in r.baseArrayLayer..r.baseArrayLayer + layers {
                        out.push(ImageBox { aspect, mip, layer, offset: [0, 0, 0], extent: [w, h, d] });
                    }
                }
            }
        }
        out
    }

    /// The ranges `[start, end)` of a sparse buffer are zero (a clear outside a pass).
    fn clear_buffer_ranges(&mut self, buffer: &Arc<Buffer>, ranges: &[(u64, u64)]) {
        // (Asking for the buffer's WebGPU buffer makes it: a sparse buffer nothing has used has none, and every synchronization point looks at
        // all of them.)
        if ranges.is_empty() {
            return;
        }
        let Some(gpu) = buffer.gpu() else { return };
        for &(start, end) in ranges {
            let end = ((end + 3) & !3).min(buffer.gpu_size());
            if start % 4 == 0 && start < end {
                self.stream.end_pass();
                self.stream.command(Command::ClearBuffer { buffer: gpu, offset: start, size: Some(end - start) });
                // (The mirrors of the texel buffer views of the buffer follow its version.)
                buffer.mark_copied();
            }
        }
    }

    /// The sparse buffers that alias each other take the contents of the one that was written since the last
    /// synchronization point (a barrier, the end of a submission, a bind); and the ranges of a buffer that are bound to the
    /// same memory take what was written to either of them.
    pub(super) fn sync_alias_groups(&mut self) {
        for buffer in self.dev.aliased_buffers() {
            let written = buffer.take_written();
            // (What was written to the parts that are not bound is discarded.)
            let lost = discarded(&unbound_ranges(&buffer.sparse_segs(), buffer.gpu_size()), &written);
            self.clear_buffer_ranges(&buffer, &lost);
            let copies = alias_copies(&buffer.alias_ranges(), &written);
            if copies.is_empty() {
                continue;
            }
            let Some(gpu) = buffer.gpu() else { continue };
            self.stream.end_pass();
            for (from, to, len) in copies {
                crate::transfer::copy_bytes(self.dev, self.stream, gpu, from, gpu, to, len);
            }
            buffer.mark_copied();
        }
        for group in self.dev.alias_groups() {
            let (changed, all) = group.changed();
            let Some(writer) = changed.last() else { continue };
            let Some(from) = writer.gpu() else { continue };
            self.stream.end_pass();
            for other in all.iter().filter(|o| !Arc::ptr_eq(o, writer)) {
                if let Some(to) = other.gpu() {
                    self.stream.command(Command::CopyBufferToBuffer { src: from, src_offset: 0, dst: to, dst_offset: 0, size: writer.gpu_size().min(other.gpu_size()) });
                    other.mark_copied();
                    // (The linear image whose memory this is takes the texels before it is next read.)
                    other.mark_host_dirty();
                }
            }
            group.synchronized();
        }
    }
}
