//! Copies to and from block-compressed images (see [`crate::blocks`]).
//!
//! The blocks of such an image live in its shadow on the CPU, so the copies out of it and between two of them never
//! touch the GPU. A copy whose other end the GPU produced (a buffer an earlier command wrote, the texels of an
//! uncompressed image) submits what is recorded and reads that end back first; that is the one place a command waits
//! for the GPU.

use super::*;
use crate::blocks::{self, BlockRegion, BlockStore, Geometry};
use gpu::ReadSource;

/// The region of `store`'s image that the texels `offset` and `extent` of `sub` cover.
fn region_of(img: &Image, store: &BlockStore, sub: &VkImageSubresourceLayers, offset: VkOffset3D, extent: VkExtent3D) -> BlockRegion {
    let layers = if sub.layerCount == VK_REMAINING_ARRAY_LAYERS { img.array_layers - sub.baseArrayLayer } else { sub.layerCount };
    store.layout.region(sub.mipLevel, sub.baseArrayLayer, layers, [offset.x.max(0) as u32, offset.y.max(0) as u32, offset.z.max(0) as u32], [extent.width, extent.height, extent.depth])
}

/// The geometry of a buffer image copy of a block-compressed image.
fn buffer_geometry(store: &BlockStore, r: &VkBufferImageCopy) -> Geometry {
    let row_length = if r.bufferRowLength == 0 { r.imageExtent.width } else { r.bufferRowLength };
    let image_height = if r.bufferImageHeight == 0 { r.imageExtent.height } else { r.bufferImageHeight };
    store.layout.buffer_geometry(r.bufferOffset, row_length, image_height)
}

impl Exec<'_> {
    /// Submits what is recorded, so the GPU's results can be read. The state that refers to the submitted work (the
    /// arena slot of the push constants, what the open pass had applied) is dropped with it.
    fn drain(&mut self) {
        self.stream.flush_holding_transients();
        self.slot = None;
        self.applied = Applied::default();
    }

    /// Bytes `[start, end)` of the GPU buffer `gpu` as the commands recorded so far leave them (`start` and `end` are
    /// multiples of 4).
    fn gpu_bytes(&mut self, gpu: BufferId, start: u64, end: u64) -> Vec<u8> {
        self.drain();
        let a = &self.dev.adapter;
        let rb = a.readback(&ReadSource::Buffer { buffer: gpu, offset: start, size: end - start });
        a.wait(rb.future, u64::MAX);
        let data = a.take_readback(rb.id).unwrap_or_default();
        a.release_future(rb.future);
        data
    }

    /// Bytes `[offset, offset + len)` of `buf` as the commands before this one left them (zeros past what was written).
    pub(super) fn buffer_contents(&mut self, buf: &Arc<Buffer>, offset: u64, len: u64) -> Vec<u8> {
        if len == 0 {
            return Vec::new();
        }
        // (The dispatches before may have written the buffer through the arena, whose copy is kept for the next dispatch: the heaps and
        // the descriptor buffers a dispatch reads its descriptors from are read here, ahead of it.)
        self.settle_arena([buf]);
        if let Some(bytes) = buf.host_bytes(offset, len as usize) {
            return bytes;
        }
        let Some(gpu) = buf.gpu() else { return vec![0; len as usize] };
        // The GPU has the newer contents (it wrote them, or the memory is not host-visible).
        let start = offset & !3;
        let end = align_up(offset + len, 4).min(buf.gpu_size()).max(start);
        let mut out = vec![0u8; len as usize];
        if end > start {
            let data = self.gpu_bytes(gpu, start, end);
            let skip = (offset - start) as usize;
            let n = data.len().saturating_sub(skip).min(out.len());
            out[..n].copy_from_slice(&data[skip..skip + n]);
        }
        out
    }

    /// The texels of an uncompressed image, `size` of them from `offset`, packed (rows of `size.width` texels, no padding)
    /// as the GPU holds them now.
    fn texel_contents(&mut self, img: &Arc<Image>, sub: &VkImageSubresourceLayers, offset: VkOffset3D, size: Extent3d) -> Option<Vec<u8>> {
        let tex = img.tex()?;
        let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
        let texel = img.info.texel_bytes;
        self.drain();
        let a = &self.dev.adapter;
        let rb = a.readback(&ReadSource::Texture {
            texture: tex,
            mip_level: sub.mipLevel,
            origin: Origin3d { x: offset.x.max(0) as u32, y: offset.y.max(0) as u32, z: if is_3d { offset.z.max(0) as u32 } else { sub.baseArrayLayer } },
            size,
            aspect: formats::aspect(sub.aspectMask),
            bytes_per_texel: texel,
        });
        a.wait(rb.future, u64::MAX);
        let data = a.take_readback(rb.id);
        a.release_future(rb.future);
        let data = data?;
        let row = size.width as usize * texel as usize;
        let mut out = Vec::with_capacity(row * size.height as usize * size.depth_or_array_layers as usize);
        for z in 0..size.depth_or_array_layers as usize {
            for y in 0..size.height as usize {
                let at = (z * rb.rows_per_image as usize + y) * rb.bytes_per_row as usize;
                out.extend_from_slice(data.get(at..at + row)?);
            }
        }
        Some(out)
    }

    /// Writes `size` texels (packed rows, as [`Exec::texel_contents`] returns them) to an uncompressed image.
    fn write_texel_contents(&mut self, img: &Arc<Image>, sub: &VkImageSubresourceLayers, offset: VkOffset3D, size: Extent3d, bytes: &[u8]) {
        let Some(tex) = img.tex() else { return };
        let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
        let row = size.width as usize * img.info.texel_bytes as usize;
        let pitch = align_up(row as u64, 256) as usize;
        let rows = size.height as usize * size.depth_or_array_layers as usize;
        let mut data = vec![0u8; pitch * rows];
        for (i, line) in bytes.chunks_exact(row).take(rows).enumerate() {
            data[i * pitch..i * pitch + row].copy_from_slice(line);
        }
        let to = TextureCopy {
            texture: tex,
            mip_level: sub.mipLevel,
            origin: Origin3d { x: offset.x.max(0) as u32, y: offset.y.max(0) as u32, z: if is_3d { offset.z.max(0) as u32 } else { sub.baseArrayLayer } },
            aspect: formats::aspect(sub.aspectMask),
        };
        self.stream.upload_texture(&data, pitch as u32, size.height, to, size);
    }

    /// Brings the blocks of a block-compressed image and the raw images of its texel views into agreement before a command uses
    /// `img` (see [`crate::resource::BlockViews`]): the compressed image takes the texels of the raw images the GPU wrote, and a
    /// raw image (or an alias of one) takes the blocks stored since it last did.
    pub(super) fn block_in(&mut self, img: &Arc<Image>) {
        self.zero_blocks_in(img);
        if let Some(source) = img.twin_of() {
            self.twin_in(img, &source);
            return;
        }
        if img.blocks.is_some() {
            for raw in img.raw_levels() {
                if raw.raw_dirty() {
                    self.block_down(img, &raw);
                }
            }
            return;
        }
        let Some(link) = img.block_link() else { return };
        let (Some(compressed), Some(raw)) = (link.compressed.upgrade(), link.raw.upgrade()) else { return };
        let Some(store) = compressed.blocks.as_ref() else { return };
        let stores = store.generation(link.mip);
        if raw.raw_dirty() || raw.raw_synced() == stores {
            return;
        }
        let (width, height, depth) = compressed.mip_extent(link.mip);
        let layers = if compressed.image_type == VK_IMAGE_TYPE_3D { 1 } else { compressed.array_layers };
        let sub = |mip| VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: mip, baseArrayLayer: 0, layerCount: layers };
        let zero = VkOffset3D { x: 0, y: 0, z: 0 };
        self.stream.end_pass();
        self.copy_image_blocks(&compressed, &raw, &VkImageCopy { srcSubresource: sub(link.mip), srcOffset: zero, dstSubresource: sub(0), dstOffset: zero, extent: VkExtent3D { width, height, depth } });
        raw.set_raw_synced(stores);
        // (The aliases of the raw image take the texels from it.)
        self.peer_out(&raw);
    }

    /// The first use of a block-compressed image on a device with `zeroInitializeDeviceMemory`: its texture takes the texels the
    /// blocks, all zeros, decode to. A block of zeros is not transparent black in every codec (it is opaque black in BC1), and
    /// memory that is zeroed is what an image bound to it holds. (Without the feature the contents are undefined to begin with.)
    fn zero_blocks_in(&mut self, img: &Arc<Image>) {
        if !self.dev.enabled.has_feature("zeroInitializeDeviceMemory") {
            return;
        }
        let (Some(store), Some(tex)) = (img.blocks.as_ref(), img.tex()) else { return };
        if !img.take_zero_blocks() {
            return;
        }
        let l = &store.layout;
        let (bw, bh, bd) = l.codec.block_dim();
        let zero = vec![0u8; l.block_bytes() as usize];
        if blocks::decode_texels(&l.codec, store.decoded, &zero, bw, bh, bd).iter().all(|&b| b == 0) {
            return;
        }
        let layers = if img.image_type == VK_IMAGE_TYPE_3D { 1 } else { img.array_layers };
        for mip in 0..img.mip_levels {
            let (width, height, depth) = img.mip_extent(mip);
            blocks::refresh(self.stream, store, tex, &l.region(mip, 0, layers, [0, 0, 0], [width, height, depth]));
        }
    }

    /// The image `twin`, the other flavour of the ASTC image `source`, takes the blocks stored into `source` since it last did, and
    /// so the texels they decode to in its flavour.
    fn twin_in(&mut self, twin: &Arc<Image>, source: &Arc<Image>) {
        let (Some(from), Some(to), Some(tex)) = (source.blocks.as_ref(), twin.blocks.as_ref(), twin.tex()) else { return };
        let layers = if source.image_type == VK_IMAGE_TYPE_3D { 1 } else { source.array_layers };
        for mip in 0..source.mip_levels {
            let stores = from.generation(mip);
            {
                let mut synced = twin.twin_synced();
                if synced[mip as usize] == stores {
                    continue;
                }
                synced[mip as usize] = stores;
            }
            // (Blocks never stored read as zeros in both images.)
            if stores == 0 {
                continue;
            }
            let (width, height, depth) = source.mip_extent(mip);
            let region = from.layout.region(mip, 0, layers, [0, 0, 0], [width, height, depth]);
            let bytes = from.read_tight(&region);
            self.stream.end_pass();
            to.store(&region, &to.layout.tight(&region), 0, &bytes);
            blocks::refresh(self.stream, to, tex, &region);
        }
    }

    /// The blocks of a block-compressed image take the texels of its raw image `raw` (and so the texture of decoded texels).
    fn block_down(&mut self, compressed: &Arc<Image>, raw: &Arc<Image>) {
        let Some(link) = raw.block_link() else { return };
        // (An alias of the raw image may be the one that wrote last.)
        self.peer_in(raw);
        self.stream.end_pass();
        let layers = if compressed.image_type == VK_IMAGE_TYPE_3D { 1 } else { compressed.array_layers };
        let sub = |mip| VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: mip, baseArrayLayer: 0, layerCount: layers };
        let zero = VkOffset3D { x: 0, y: 0, z: 0 };
        self.copy_image_blocks(raw, compressed, &VkImageCopy { srcSubresource: sub(0), srcOffset: zero, dstSubresource: sub(link.mip), dstOffset: zero, extent: raw.extent });
        raw.set_raw_dirty(false);
        if let Some(store) = compressed.blocks.as_ref() {
            raw.set_raw_synced(store.generation(link.mip));
        }
    }

    /// The GPU wrote `img`: if it is (an alias of) a raw image of a block-compressed image, the blocks take its texels before the
    /// compressed image is used next.
    pub(super) fn block_out(&mut self, img: &Arc<Image>) {
        let Some(link) = img.block_link() else { return };
        let (Some(compressed), Some(raw)) = (link.compressed.upgrade(), link.raw.upgrade()) else { return };
        raw.set_raw_dirty(true);
        if !self.block_pending.iter().any(|p| Arc::ptr_eq(p, &compressed)) {
            self.block_pending.push(compressed);
        }
    }

    /// `vkCmdCopyBufferToImage` into a block-compressed image: the blocks go to the shadow, then the texels they decode to
    /// to the texture.
    pub(super) fn copy_buffer_to_blocks(&mut self, src: &Arc<Buffer>, dst: &Arc<Image>, r: &VkBufferImageCopy) {
        let (Some(store), Some(tex)) = (dst.blocks.as_ref(), dst.tex()) else { return };
        let region = region_of(dst, store, &r.imageSubresource, r.imageOffset, r.imageExtent);
        let g = buffer_geometry(store, r);
        let bytes = self.buffer_contents(src, r.bufferOffset, store.layout.span(&region, &g));
        store.store(&region, &g, r.bufferOffset, &bytes);
        blocks::refresh(self.stream, store, tex, &region);
    }

    /// `vkCmdCopyImageToBuffer` from a block-compressed image: the blocks, byte for byte.
    pub(super) fn copy_blocks_to_buffer(&mut self, src: &Arc<Image>, dst: &Arc<Buffer>, r: &VkBufferImageCopy) {
        let (Some(store), Some(db)) = (src.blocks.as_ref(), dst.gpu()) else { return };
        let region = region_of(src, store, &r.imageSubresource, r.imageOffset, r.imageExtent);
        let g = buffer_geometry(store, r);
        for (offset, bytes) in store.read_runs(&region, &g) {
            if offset % 4 == 0 && bytes.len() % 4 == 0 {
                self.stream.upload_buffer(db, offset, &bytes);
            } else {
                diag("vkCmdCopyImageToBuffer of compressed blocks needs 4-byte aligned runs");
            }
        }
        dst.mark_gpu_written();
    }

    /// `vkCmdCopyImage` with a block-compressed image at either end (or both). A block-compressed image and an
    /// uncompressed one of the block's size exchange blocks and texels; the extent is in texels of the source.
    pub(super) fn copy_image_blocks(&mut self, src: &Arc<Image>, dst: &Arc<Image>, r: &VkImageCopy) {
        let (s, d) = (r.srcSubresource, r.dstSubresource);
        let src3 = src.image_type == VK_IMAGE_TYPE_3D;
        let layers = if s.layerCount == VK_REMAINING_ARRAY_LAYERS { src.array_layers - s.baseArrayLayer } else { s.layerCount };
        let slices = if src3 { r.extent.depth } else { layers };
        let extent = VkExtent3D { depth: slices, ..r.extent };
        let plain = |i: &Image, bytes: usize| i.blocks.is_none() && !i.info.is_depth_stencil() && i.info.texel_bytes as usize == bytes;
        match (src.blocks.as_ref(), dst.blocks.as_ref(), dst.tex()) {
            (Some(ss), Some(ds), Some(dt)) => {
                let sr = region_of(src, ss, &s, r.srcOffset, extent);
                let dr = region_of(dst, ds, &d, r.dstOffset, extent);
                let n = ss.layout.slices(&sr);
                let dr = ds.layout.resized(dr, [sr.count[0], sr.count[1]], n);
                // The source is read whole before the destination is written: the two may overlap.
                let bytes = ss.read_tight(&sr);
                ds.store(&dr, &ds.layout.tight(&dr), 0, &bytes);
                blocks::refresh(self.stream, ds, dt, &dr);
            }
            (Some(ss), None, _) => {
                if !plain(dst, ss.layout.block_bytes() as usize) {
                    diag("vkCmdCopyImage from compressed blocks needs an uncompressed color format of the block's size");
                    return;
                }
                let sr = region_of(src, ss, &s, r.srcOffset, extent);
                let n = ss.layout.slices(&sr);
                let size = Extent3d { width: sr.count[0], height: sr.count[1], depth_or_array_layers: n };
                let bytes = ss.read_tight(&sr);
                if let Some(p) = packedwrite::layout_of(dst, d.aspectMask) {
                    // (The texels of a packed format are converted to the texture's channels by a draw.)
                    let dst3 = dst.image_type == VK_IMAGE_TYPE_3D;
                    let (buffer, at) = self.stage_data(&bytes, buffer_usage::STORAGE);
                    let w = VkBufferImageCopy {
                        bufferOffset: at,
                        bufferRowLength: size.width,
                        bufferImageHeight: size.height,
                        imageSubresource: VkImageSubresourceLayers { layerCount: if dst3 { 1 } else { n }, ..d },
                        imageOffset: r.dstOffset,
                        imageExtent: VkExtent3D { width: size.width, height: size.height, depth: if dst3 { n } else { 1 } },
                    };
                    packedwrite::write_packed(self.dev, self.stream, dst, p, &w, buffer);
                } else {
                    self.write_texel_contents(dst, &d, r.dstOffset, size, &bytes);
                }
            }
            (None, Some(ds), Some(dt)) => {
                let bytes_per_block = ds.layout.block_bytes() as usize;
                if !plain(src, bytes_per_block) {
                    diag("vkCmdCopyImage to compressed blocks needs an uncompressed color format of the block's size");
                    return;
                }
                // Each texel of the source is a block of the destination.
                let size = Extent3d { width: r.extent.width, height: r.extent.height, depth_or_array_layers: slices };
                let bytes = match transfer::packed_plane_of(src, s.aspectMask) {
                    // (The texels of a packed format are converted from the texture's channels by a pass.)
                    Some(plane) => {
                        let len = size.width as u64 * size.height as u64 * slices as u64 * plane.bytes() as u64;
                        // (A buffer of its own: the stream's temporary buffers go when it is submitted, which reading it back does.)
                        let tmp = self.dev.adapter.create_buffer(&gpu::BufferDesc { label: "vk packed texels", size: align_up(len, 4), usage: buffer_usage::COPY_SRC | buffer_usage::STORAGE });
                        let w = VkBufferImageCopy {
                            bufferOffset: 0,
                            bufferRowLength: size.width,
                            bufferImageHeight: size.height,
                            imageSubresource: VkImageSubresourceLayers { layerCount: if src3 { 1 } else { slices }, ..s },
                            imageOffset: r.srcOffset,
                            imageExtent: VkExtent3D { width: size.width, height: size.height, depth: if src3 { slices } else { 1 } },
                        };
                        transfer::read_plane(self.dev, self.stream, src, plane, &w, tmp);
                        let mut data = self.gpu_bytes(tmp, 0, align_up(len, 4));
                        data.truncate(len as usize);
                        self.dev.adapter.release(gpu::Resource::Buffer(tmp));
                        data
                    }
                    None => {
                        let Some(bytes) = self.texel_contents(src, &s, r.srcOffset, size) else { return };
                        bytes
                    }
                };
                let dr = region_of(dst, ds, &d, r.dstOffset, extent);
                let dr = ds.layout.resized(dr, [size.width, size.height], slices);
                ds.store(&dr, &ds.layout.tight(&dr), 0, &bytes);
                blocks::refresh(self.stream, ds, dt, &dr);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::DeviceMemory;
    use gpu::testing::NullAdapter;

    fn image(dev: &Arc<Device>, format: VkFormat, extent: [u32; 3]) -> Arc<Image> {
        image_with(dev, format, extent, 0)
    }

    fn image_with(dev: &Arc<Device>, format: VkFormat, extent: [u32; 3], flags: VkImageCreateFlags) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.flags = flags;
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = if extent[2] > 1 { VK_IMAGE_TYPE_3D } else { VK_IMAGE_TYPE_2D };
        ci.format = format;
        ci.extent = VkExtent3D { width: extent[0], height: extent[1], depth: extent[2] };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let img = Image::new(dev, &ci).unwrap();
        assert_eq!(img.bind(DeviceMemory::new(1 << 20, 0), 0), VK_SUCCESS);
        img
    }

    /// A buffer of `data` in host-visible memory.
    fn buffer(dev: &Arc<Device>, data: &[u8]) -> Arc<Buffer> {
        let memory = DeviceMemory::new(4096, 1);
        memory.write_shadow(0, data);
        let b = Buffer::new(dev, 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT).unwrap();
        assert_eq!(b.bind(memory, 0), VK_SUCCESS);
        b
    }

    fn run(dev: &Arc<Device>, cmds: &[Cmd]) {
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        ex.run(cmds);
        ex.finish();
        stream.flush();
    }

    fn colors() -> VkImageSubresourceLayers {
        VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 }
    }

    fn buffer_image(offset: u64, row_length: u32, extent: [u32; 3]) -> VkBufferImageCopy {
        VkBufferImageCopy {
            bufferOffset: offset,
            bufferRowLength: row_length,
            bufferImageHeight: 0,
            imageSubresource: colors(),
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D { width: extent[0], height: extent[1], depth: extent[2] },
        }
    }

    /// What the submissions staged for texture copies into `tex`: `(size, the bytes of the first texel row)`.
    fn texture_uploads(null: &NullAdapter, tex: gpu::TextureId) -> Vec<(gpu::Extent3d, Vec<u8>)> {
        let mut out = Vec::new();
        for list in null.submitted() {
            let arena = list.writes.first().map(|w| w.data.clone()).unwrap_or_default();
            for c in &list.commands {
                if let Command::CopyBufferToTexture { src, dst, size } = c {
                    if dst.texture == tex {
                        let at = src.offset as usize;
                        out.push((*size, arena[at..at + (size.width as usize * 4).min(arena.len() - at)].to_vec()));
                    }
                }
            }
        }
        out
    }

    /// The `(destination offset, bytes)` of the buffer uploads into `buf` the submissions made.
    fn buffer_uploads(null: &NullAdapter, buf: gpu::BufferId) -> Vec<(u64, Vec<u8>)> {
        let mut out = Vec::new();
        for list in null.submitted() {
            let arena = list.writes.first().map(|w| w.data.clone()).unwrap_or_default();
            for c in &list.commands {
                if let Command::CopyBufferToBuffer { src_offset, dst, dst_offset, size, .. } = c {
                    if *dst == buf {
                        out.push((*dst_offset, arena[*src_offset as usize..(*src_offset + *size) as usize].to_vec()));
                    }
                }
            }
        }
        out
    }

    /// A BC1 block whose four colors are one grey (132, 130, 132).
    const GREY: [u8; 8] = [0x10, 0x84, 0x10, 0x84, 0, 0, 0, 0];

    #[test]
    fn buffer_to_image_keeps_the_blocks_and_uploads_the_decoded_texels() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = image(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [4, 4, 1]);
        let src = buffer(&dev, &GREY);
        run(&dev, &[Cmd::CopyBufferToImage { src, dst: img.clone(), regions: vec![buffer_image(0, 0, [4, 4, 1])] }]);
        let store = img.blocks.as_ref().unwrap();
        let region = store.layout.region(0, 0, 1, [0, 0, 0], [4, 4, 1]);
        assert_eq!(store.read_tight(&region), GREY);
        let uploads = texture_uploads(&null, img.tex().unwrap());
        assert_eq!(uploads.len(), 1);
        assert_eq!((uploads[0].0.width, uploads[0].0.height, uploads[0].0.depth_or_array_layers), (4, 4, 1));
        assert_eq!(&uploads[0].1[..4], &[132, 130, 132, 255]);
    }

    #[test]
    fn the_texture_of_a_new_image_holds_the_texels_its_zero_blocks_decode_to() {
        let (dev, null) = crate::testutil::test_device_with(&["zeroInitializeDeviceMemory"]);
        // (A BC1 block of zeros is opaque black, not transparent black; BC2's is transparent.)
        let bc1 = image(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [8, 4, 1]);
        let bc2 = image(&dev, VK_FORMAT_BC2_UNORM_BLOCK, [4, 4, 1]);
        {
            let mut stream = lock(&dev.stream);
            let mut ex = Exec::new(&dev, &mut stream);
            ex.block_in(&bc1);
            ex.block_in(&bc1);
            ex.block_in(&bc2);
            ex.finish();
            stream.flush();
        }
        let uploads = texture_uploads(&null, bc1.tex().unwrap());
        assert_eq!(uploads.len(), 1);
        assert_eq!((uploads[0].0.width, uploads[0].0.height), (8, 4));
        assert_eq!(&uploads[0].1[..8], &[0, 0, 0, 255, 0, 0, 0, 255]);
        assert!(texture_uploads(&null, bc2.tex().unwrap()).is_empty());
        // A device without the feature leaves the texture alone.
        let (dev, null) = crate::testutil::test_device_null();
        let plain = image(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [4, 4, 1]);
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(&dev, &mut stream);
        ex.block_in(&plain);
        ex.finish();
        stream.flush();
        assert!(texture_uploads(&null, plain.tex().unwrap()).is_empty());
    }

    #[test]
    fn image_to_buffer_returns_the_blocks_and_leaves_the_bytes_between_rows() {
        let (dev, null) = crate::testutil::test_device_null();
        // One block wide, two block rows high.
        let img = image(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [4, 8, 1]);
        let blocks: Vec<u8> = (1..=16).collect();
        run(&dev, &[Cmd::CopyBufferToImage { src: buffer(&dev, &blocks), dst: img.clone(), regions: vec![buffer_image(0, 0, [4, 8, 1])] }]);
        let dst = buffer(&dev, &[]);
        null.clear_submitted();
        // Rows two blocks (16 bytes) apart, from byte 32.
        run(&dev, &[Cmd::CopyImageToBuffer { src: img, dst: dst.clone(), regions: vec![buffer_image(32, 8, [4, 8, 1])] }]);
        let uploads = buffer_uploads(&null, dst.gpu().unwrap());
        assert_eq!(uploads, vec![(32, blocks[..8].to_vec()), (48, blocks[8..].to_vec())]);
        assert!(dst.gpu_dirty.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn copies_between_compressed_images_move_blocks() {
        let (dev, null) = crate::testutil::test_device_null();
        let a = image(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [8, 4, 1]);
        let b = image(&dev, VK_FORMAT_BC1_RGBA_SRGB_BLOCK, [8, 4, 1]);
        let mut two = GREY.to_vec();
        two.extend_from_slice(&[0xFF; 8]);
        run(&dev, &[Cmd::CopyBufferToImage { src: buffer(&dev, &two), dst: a.clone(), regions: vec![buffer_image(0, 0, [8, 4, 1])] }]);
        null.clear_submitted();
        // The second block of `a` becomes the first of `b`.
        let copy = VkImageCopy {
            srcSubresource: colors(),
            srcOffset: VkOffset3D { x: 4, y: 0, z: 0 },
            dstSubresource: colors(),
            dstOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            extent: VkExtent3D { width: 4, height: 4, depth: 1 },
        };
        run(&dev, &[Cmd::CopyImage { src: a, dst: b.clone(), regions: vec![copy] }]);
        let store = b.blocks.as_ref().unwrap();
        assert_eq!(store.read_tight(&store.layout.region(0, 0, 1, [0, 0, 0], [8, 4, 1])), [vec![0xFF; 8], vec![0; 8]].concat());
        let uploads = texture_uploads(&null, b.tex().unwrap());
        assert_eq!(uploads.len(), 1);
        assert_eq!((uploads[0].0.width, uploads[0].0.height), (4, 4));
    }

    #[test]
    fn a_compressed_image_copies_to_an_uncompressed_one_of_the_block_size() {
        let (dev, null) = crate::testutil::test_device_null();
        let a = image(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [4, 4, 1]);
        let texels = image(&dev, VK_FORMAT_R32G32_UINT, [1, 1, 1]);
        run(&dev, &[Cmd::CopyBufferToImage { src: buffer(&dev, &GREY), dst: a.clone(), regions: vec![buffer_image(0, 0, [4, 4, 1])] }]);
        null.clear_submitted();
        let copy = VkImageCopy {
            srcSubresource: colors(),
            srcOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            dstSubresource: colors(),
            dstOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            extent: VkExtent3D { width: 4, height: 4, depth: 1 },
        };
        run(&dev, &[Cmd::CopyImage { src: a, dst: texels.clone(), regions: vec![copy] }]);
        let uploads = texture_uploads(&null, texels.tex().unwrap());
        assert_eq!(uploads.len(), 1);
        assert_eq!((uploads[0].0.width, uploads[0].0.height), (1, 1));
        // The one texel is the block's eight bytes.
        assert_eq!(&uploads[0].1[..4], &GREY[..4]);
    }

    #[test]
    fn a_texel_view_of_blocks_reads_the_blocks_stored_so_far() {
        let (dev, null) = crate::testutil::test_device_null();
        let flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT;
        let img = image_with(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [4, 4, 1], flags);
        run(&dev, &[Cmd::CopyBufferToImage { src: buffer(&dev, &GREY), dst: img.clone(), regions: vec![buffer_image(0, 0, [4, 4, 1])] }]);
        // The raw image of the level is one texel: the block.
        let raw = img.raw_level(0).unwrap();
        assert_eq!((raw.extent.width, raw.extent.height, raw.info.vk), (1, 1, VK_FORMAT_R32G32_UINT));
        assert!(img.raw_level(0).is_ok_and(|again| Arc::ptr_eq(&again, &raw)));
        null.clear_submitted();
        let dst = buffer(&dev, &[]);
        run(&dev, &[Cmd::CopyImageToBuffer { src: raw.clone(), dst, regions: vec![buffer_image(0, 0, [1, 1, 1])] }]);
        let uploads = texture_uploads(&null, raw.tex().unwrap());
        assert_eq!(uploads.len(), 1);
        assert_eq!(&uploads[0].1[..4], &GREY[..4]);
        // Nothing stored since: the next use does not copy the blocks again.
        null.clear_submitted();
        run(&dev, &[Cmd::CopyImageToBuffer { src: raw.clone(), dst: buffer(&dev, &[]), regions: vec![buffer_image(0, 0, [1, 1, 1])] }]);
        assert!(texture_uploads(&null, raw.tex().unwrap()).is_empty());
    }

    #[test]
    fn a_texel_view_needs_the_flag_and_the_size_of_the_block() {
        let (dev, _null) = crate::testutil::test_device_null();
        let plain = image_with(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [4, 4, 1], VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        let flagged = image_with(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [4, 4, 1], VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_BLOCK_TEXEL_VIEW_COMPATIBLE_BIT);
        let view = |image: &Arc<Image>, format| {
            let mut ci: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            ci.format = format;
            ci.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
            ImageView::new(image, &ci)
        };
        assert!(view(&plain, VK_FORMAT_R32G32_UINT).is_err());
        assert!(view(&flagged, VK_FORMAT_R32G32B32A32_UINT).is_err());
        assert!(view(&flagged, VK_FORMAT_R32G32_UINT).is_ok());
        assert!(view(&flagged, VK_FORMAT_R16G16B16A16_UINT).is_ok());
    }

    #[test]
    fn a_buffer_the_gpu_wrote_is_read_back_instead_of_its_stale_shadow() {
        let (dev, _null) = crate::testutil::test_device_null();
        let img = image(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [4, 4, 1]);
        let src = buffer(&dev, &GREY);
        src.mark_gpu_written();
        run(&dev, &[Cmd::CopyBufferToImage { src, dst: img.clone(), regions: vec![buffer_image(0, 0, [4, 4, 1])] }]);
        // The null adapter reads zeros back: the shadow's bytes did not reach the image.
        let store = img.blocks.as_ref().unwrap();
        assert_eq!(store.read_tight(&store.layout.region(0, 0, 1, [0, 0, 0], [4, 4, 1])), [0; 8]);
    }

    fn view(img: &Arc<Image>, format: VkFormat) -> Result<Arc<crate::resource::ImageView>, VkResult> {
        let mut ci: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ci.format = format;
        ci.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        crate::resource::ImageView::new(img, &ci)
    }

    #[test]
    fn views_of_a_compressed_image_keep_its_codec() {
        let (dev, _null) = crate::testutil::test_device_null();
        // BC1 UNORM and SRGB read the same decoded bytes through the two flavours of one texture.
        let bc1 = image_with(&dev, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, [8, 8, 1], VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        assert_eq!(view(&bc1, VK_FORMAT_BC1_RGBA_UNORM_BLOCK).unwrap().info.gpu, gpu::TextureFormat::Rgba8Unorm);
        assert_eq!(view(&bc1, VK_FORMAT_BC1_RGBA_SRGB_BLOCK).unwrap().info.gpu, gpu::TextureFormat::Rgba8UnormSrgb);
        // Not as the other BC1 (a different codec), another codec that decodes alike, or uncompressed texels.
        assert!(view(&bc1, VK_FORMAT_BC1_RGB_UNORM_BLOCK).is_err());
        assert!(view(&bc1, VK_FORMAT_BC2_UNORM_BLOCK).is_err());
        assert!(view(&bc1, VK_FORMAT_R8G8B8A8_UNORM).is_err());
        assert!(view(&bc1, VK_FORMAT_R32G32_UINT).is_err());
        // An ASTC UNORM image is half floats and the sRGB one 8 bits. A view as the other flavour needs the mutable format flag
        // and reads the image of that flavour, which decodes the same blocks its own way.
        let plain = image(&dev, VK_FORMAT_ASTC_6x6_UNORM_BLOCK, [12, 12, 1]);
        assert_eq!(plain.info.gpu, gpu::TextureFormat::Rgba16Float);
        assert_eq!(view(&plain, VK_FORMAT_ASTC_6x6_UNORM_BLOCK).unwrap().info.gpu, gpu::TextureFormat::Rgba16Float);
        assert!(view(&plain, VK_FORMAT_ASTC_6x6_SRGB_BLOCK).is_err());
        let mutable = image_with(&dev, VK_FORMAT_ASTC_6x6_UNORM_BLOCK, [12, 12, 1], VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        assert_eq!(mutable.info.gpu, gpu::TextureFormat::Rgba16Float);
        let own = view(&mutable, VK_FORMAT_ASTC_6x6_UNORM_BLOCK).unwrap();
        assert!(Arc::ptr_eq(own.target(), &mutable));
        let other = view(&mutable, VK_FORMAT_ASTC_6x6_SRGB_BLOCK).unwrap();
        assert_eq!((other.info.gpu, other.target().info.gpu), (gpu::TextureFormat::Rgba8UnormSrgb, gpu::TextureFormat::Rgba8UnormSrgb));
        assert!(other.target().twin_of().is_some_and(|of| Arc::ptr_eq(&of, &mutable)));
        assert!(Arc::ptr_eq(view(&mutable, VK_FORMAT_ASTC_6x6_SRGB_BLOCK).unwrap().target(), other.target()));
        let srgb = image_with(&dev, VK_FORMAT_ASTC_6x6_SRGB_BLOCK, [12, 12, 1], VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        assert_eq!(srgb.info.gpu, gpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(view(&srgb, VK_FORMAT_ASTC_6x6_UNORM_BLOCK).unwrap().target().info.gpu, gpu::TextureFormat::Rgba16Float);
        // The decoded texture of a 3D ASTC image is that of the format.
        let hdr = image(&dev, VK_FORMAT_ASTC_4x4x4_SFLOAT_BLOCK_EXT, [8, 8, 8]);
        assert_eq!(hdr.info.gpu, gpu::TextureFormat::Rgba16Float);
    }

    #[test]
    fn the_other_flavour_of_an_astc_image_takes_the_blocks_stored_into_it() {
        let (dev, null) = crate::testutil::test_device_null();
        let img = image_with(&dev, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, [4, 4, 1], VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        let twin = view(&img, VK_FORMAT_ASTC_4x4_SRGB_BLOCK).unwrap().target().clone();
        let blocks = [0x55u8; 16];
        run(&dev, &[Cmd::CopyBufferToImage { src: buffer(&dev, &blocks), dst: img.clone(), regions: vec![buffer_image(0, 0, [4, 4, 1])] }]);
        let store = twin.blocks.as_ref().unwrap();
        let region = store.layout.region(0, 0, 1, [0, 0, 0], [4, 4, 1]);
        // (It takes them when a command uses it.)
        assert_eq!(store.read_tight(&region), [0; 16]);
        null.clear_submitted();
        run(&dev, &[Cmd::CopyImageToBuffer { src: twin.clone(), dst: buffer(&dev, &[]), regions: vec![buffer_image(0, 0, [4, 4, 1])] }]);
        assert_eq!(store.read_tight(&region), blocks);
        assert_eq!(texture_uploads(&null, twin.tex().unwrap()).len(), 1);
        // Nothing stored since: the next use does not take them again.
        null.clear_submitted();
        run(&dev, &[Cmd::CopyImageToBuffer { src: twin.clone(), dst: buffer(&dev, &[]), regions: vec![buffer_image(0, 0, [4, 4, 1])] }]);
        assert!(texture_uploads(&null, twin.tex().unwrap()).is_empty());
    }
}
