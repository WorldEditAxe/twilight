//! Buffer views: texel buffers.
//!
//! WebGPU has no texel buffers. A `VkBufferView` keeps a 2D texture, the *mirror*, that holds the view's texels in
//! rows of [`MIRROR_WIDTH`] (the translated shaders address texel `i` at `(i % MIRROR_WIDTH, i / MIRROR_WIDTH)`,
//! exactly as the OpenGL translator does for buffer textures). Before a draw or dispatch reads the view the mirror
//! is refreshed from the buffer when the buffer changed since ([`Buffer::version`]); a storage texel buffer the
//! shader writes is copied back to the buffer afterwards.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use gpu::{
    texture_usage, BufferCopy, Command, CommandStream, Extent3d, Origin3d, Resource, TextureAspect, TextureCopy, TextureDesc, TextureDimension,
    TextureId, TextureViewDesc, TextureViewId, ViewDimension,
};
use vk_types::*;

use crate::device::Device;
use crate::formats::{self, Conv, FormatInfo};
use crate::handle::np_handle;
use crate::resource::Buffer;
use crate::transfer;
use crate::util::diag;

/// Texels per row of the mirror (`BUFFER_TEXTURE_WIDTH` of the shader translator).
pub const MIRROR_WIDTH: u32 = vk_shader::TEXEL_BUFFER_WIDTH;

/// The most texels a view can have (the mirror is a texture of at most this many rows of [`MIRROR_WIDTH`]).
pub fn max_texels(max_texture_dimension_2d: u64) -> u32 {
    (MIRROR_WIDTH as u64 * max_texture_dimension_2d).min(1 << 27) as u32
}

struct Mirror {
    texture: TextureId,
    view: TextureViewId,
}

pub struct BufferView {
    pub dev: Arc<Device>,
    pub buffer: Arc<Buffer>,
    pub format: VkFormat,
    pub info: FormatInfo,
    /// Byte offset in the buffer.
    pub offset: u64,
    pub texels: u32,
    mirror: OnceLock<Option<Mirror>>,
    /// The buffer's [`Buffer::version`] the mirror was last made equal to (0: never).
    synced: AtomicU64,
}

np_handle!(BufferView, VkBufferView);

impl BufferView {
    /// The residency record of the view (see `vk_shader::BindingEntry::residency`): a view of a buffer that is not sparse has
    /// all of its texels resident (a record of no levels).
    pub fn residency_words(&self) -> Vec<u32> {
        if !self.buffer.sparse {
            return vec![0; 8];
        }
        crate::sparse_bind::buffer_residency_words(&self.buffer.sparse_segs(), self.offset, self.texels, self.info.texel_bytes)
    }

    /// # Safety
    /// `ci` must be a valid create info naming a live buffer.
    pub unsafe fn from_create_info(dev: &Arc<Device>, ci: &VkBufferViewCreateInfo) -> Result<Arc<BufferView>, VkResult> {
        // SAFETY: a live buffer handle.
        let buffer = unsafe { Buffer::arc_from_vk(ci.buffer) };
        Self::create(dev, buffer, ci.format, ci.offset, ci.range)
    }

    /// The view of `range` bytes of `buffer` from `offset` (`VK_WHOLE_SIZE`: the rest) as texels of `format`.
    pub fn create(dev: &Arc<Device>, buffer: Arc<Buffer>, format: VkFormat, offset: u64, range: u64) -> Result<Arc<BufferView>, VkResult> {
        let info = formats::texel_buffer_info(format)
            .filter(|i| (i.conv == Conv::Direct || formats::texel_unpack(i).is_some()) && !i.is_compressed() && !i.is_depth_stencil())
            .ok_or_else(|| {
                diag(&format!("buffer views of format {format} are not supported"));
                VK_ERROR_FORMAT_NOT_SUPPORTED
            })?;
        if offset >= buffer.size {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        let range = if range == VK_WHOLE_SIZE { buffer.size - offset } else { range.min(buffer.size - offset) };
        let texels = (range / info.texel_bytes as u64).min(u32::MAX as u64) as u32;
        if texels == 0 || texels > max_texels(dev.adapter.limits().max_texture_dimension_2d) {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        Ok(Arc::new(BufferView { dev: dev.clone(), buffer, format, info, offset, texels, mirror: OnceLock::new(), synced: AtomicU64::new(0) }))
    }

    fn rows(&self) -> u32 {
        self.texels.div_ceil(MIRROR_WIDTH)
    }

    fn storage(&self) -> bool {
        self.buffer.usage & VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT != 0
            && formats::buffer_features(self.format, self.dev.physical.features) & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT != 0
    }

    fn mirror(&self) -> Option<&Mirror> {
        self.mirror
            .get_or_init(|| {
                let a = &self.dev.adapter;
                let mut usage = texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST | texture_usage::COPY_SRC;
                // (A format without storage textures is written through a buffer, see `formats::mirrored_storage`.)
                if self.storage() && formats::native_storage(&self.info, self.dev.physical.features) {
                    usage |= texture_usage::STORAGE_BINDING;
                }
                let texture = a.create_texture(&TextureDesc {
                    label: "vk texel buffer",
                    size: Extent3d { width: MIRROR_WIDTH, height: self.rows(), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: self.info.gpu,
                    usage,
                    view_formats: Vec::new(),
                });
                let view = a.create_texture_view(
                    texture,
                    &TextureViewDesc {
                        format: None,
                        dimension: Some(ViewDimension::D2),
                        aspect: TextureAspect::All,
                        base_mip_level: 0,
                        mip_level_count: Some(1),
                        base_array_layer: 0,
                        array_layer_count: Some(1),
                    },
                );
                Some(Mirror { texture, view })
            })
            .as_ref()
    }

    /// The texture of the mirror, its width and its rows (for a lookup by hand: see `crate::bindless`).
    pub(crate) fn mirror_shape(&self) -> Option<(gpu::TextureId, u32, u32)> {
        let m = self.mirror()?;
        Some((m.texture, MIRROR_WIDTH, self.rows()))
    }

    /// What tells this view's texels from those of the others (an address would be taken by a later view).
    pub(crate) fn id(&self) -> (u64, u64, VkFormat) {
        (self.buffer.id, self.offset, self.format)
    }

    /// The WebGPU view of the mirror (created on first use).
    pub fn gpu_view(&self) -> Option<TextureViewId> {
        self.mirror().map(|m| m.view)
    }

    /// Whether the mirror differs from the buffer.
    pub fn stale(&self) -> bool {
        self.synced.load(Ordering::SeqCst) != self.buffer.version()
    }

    /// The copies between the buffer and the mirror: whole rows, then the partial last row.
    fn copies(&self, texture: TextureId, gpu: gpu::BufferId) -> Vec<(BufferCopy, TextureCopy, Extent3d)> {
        self.copies_of(texture, gpu, self.offset, self.info.texel_bytes)
    }

    /// The copies between the mirror and the texels at byte `offset` of `gpu`, `tb` bytes a texel.
    fn copies_of(&self, texture: TextureId, gpu: gpu::BufferId, offset: u64, tb: u32) -> Vec<(BufferCopy, TextureCopy, Extent3d)> {
        let tb = tb as u64;
        let (full, tail) = (self.texels / MIRROR_WIDTH, self.texels % MIRROR_WIDTH);
        let at = |row: u32| TextureCopy { texture, mip_level: 0, origin: Origin3d { x: 0, y: row, z: 0 }, aspect: TextureAspect::All };
        let mut out = Vec::new();
        if full > 0 {
            let src = BufferCopy { buffer: gpu, offset, bytes_per_row: MIRROR_WIDTH * tb as u32, rows_per_image: full };
            out.push((src, at(0), Extent3d { width: MIRROR_WIDTH, height: full, depth_or_array_layers: 1 }));
        }
        if tail > 0 {
            let src = BufferCopy {
                buffer: gpu,
                offset: offset + full as u64 * MIRROR_WIDTH as u64 * tb,
                bytes_per_row: (tail * tb as u32).next_multiple_of(256),
                rows_per_image: 1,
            };
            out.push((src, at(full), Extent3d { width: tail, height: 1, depth_or_array_layers: 1 }));
        }
        out
    }

    fn bytes(&self) -> u64 {
        u64::from(self.texels) * u64::from(self.info.texel_bytes)
    }

    /// The WebGPU buffer and the offset that hold the texels: the part of the buffer, or a stand-in when two parts do (with their bytes, when `fill`).
    fn part(&self, stream: &mut CommandStream, fill: bool) -> Option<(gpu::BufferId, u64)> {
        if let Some(part) = self.buffer.locate(self.offset, self.bytes()) {
            return Some(part);
        }
        let proxy = self.buffer.proxy(self.offset, self.bytes())?;
        let gpu = proxy.gpu()?;
        if fill {
            let mut at = 0;
            for (src, local, n) in self.buffer.pieces(self.offset, self.bytes()) {
                stream.command(Command::CopyBufferToBuffer { src, src_offset: local, dst: gpu, dst_offset: at, size: n });
                at += n;
            }
        }
        Some((gpu, 0))
    }

    /// Copies the buffer's texels into the mirror (outside a pass).
    pub fn refresh(&self, stream: &mut CommandStream) {
        let version = self.buffer.version();
        let (Some(m), Some((gpu, offset))) = (self.mirror(), self.part(stream, true)) else { return };
        // (A packed integer format is unpacked into the bytes of the mirror's texture first.)
        let copies = match formats::texel_unpack(&self.info) {
            Some(p) => {
                let tmp = transfer::unpack_texels(&self.dev, stream, gpu, offset, self.texels, p, MIRROR_WIDTH);
                self.copies_of(m.texture, tmp, 0, transfer::UNPACKED_TEXEL_BYTES)
            }
            None => self.copies_of(m.texture, gpu, offset, self.info.texel_bytes),
        };
        for (src, dst, size) in copies {
            stream.command(Command::CopyBufferToTexture { src, dst, size });
        }
        self.synced.store(version, Ordering::SeqCst);
    }

    /// Copies the mirror's texels back into the buffer (outside a pass), after a shader wrote them.
    pub fn write_back(&self, stream: &mut CommandStream) {
        let (Some(m), Some((gpu, offset))) = (self.mirror(), self.part(stream, false)) else { return };
        for (buffer, texture, size) in self.copies_of(m.texture, gpu, offset, self.info.texel_bytes) {
            stream.command(Command::CopyTextureToBuffer { src: texture, dst: buffer, size });
        }
        // (From the stand-in of a range no one WebGPU buffer holds.)
        if self.buffer.locate(self.offset, self.bytes()).is_none() {
            let mut at = 0;
            for (dst, local, n) in self.buffer.pieces(self.offset, self.bytes()) {
                stream.command(Command::CopyBufferToBuffer { src: gpu, src_offset: at, dst, dst_offset: local, size: n });
                at += n;
            }
        }
        self.buffer.mark_gpu_written();
        self.synced.store(self.buffer.version(), Ordering::SeqCst);
    }
}

impl Drop for BufferView {
    fn drop(&mut self) {
        if let Some(Some(m)) = self.mirror.take() {
            self.dev.release_dropped(Resource::TextureView(m.view));
            self.dev.release_dropped(Resource::Texture(m.texture));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::test_device;

    fn view(dev: &Arc<Device>, size: u64, format: VkFormat, offset: u64, range: u64) -> Result<Arc<BufferView>, VkResult> {
        let buffer = Buffer::new(dev, size, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT).unwrap();
        let handle = buffer.into_vk();
        // SAFETY: a plain create info naming the live buffer made above.
        let mut ci: VkBufferViewCreateInfo = unsafe { core::mem::zeroed() };
        ci.buffer = handle;
        ci.format = format;
        ci.offset = offset;
        ci.range = range;
        // SAFETY: as above.
        let r = unsafe { BufferView::from_create_info(dev, &ci) };
        // SAFETY: the handle was made by `into_vk` above; the view holds its own reference.
        unsafe { Buffer::destroy_vk(handle) };
        r
    }

    #[test]
    fn a_format_with_another_channel_order_than_its_mirror_texture_swizzles_in_its_record() {
        let dev = test_device();
        let word = |r: &[u8], at: usize| i32::from_le_bytes(r[at..at + 4].try_into().unwrap());
        // B8G8R8A8_SNORM: the texture holds the bytes, so the format's red is the texture's blue.
        let r = crate::sampler_state::texel_buffer_record(Some(&view(&dev, 1024, VK_FORMAT_B8G8R8A8_SNORM, 0, VK_WHOLE_SIZE).unwrap()));
        assert_eq!(word(&r, 16), 2 | 1 << 3 | 0 << 6 | 3 << 9);
        assert_eq!(word(&r, 20) & 8, 8);
        // A8_UNORM reads zero in red, green and blue.
        let r = crate::sampler_state::texel_buffer_record(Some(&view(&dev, 1024, VK_FORMAT_A8_UNORM, 0, VK_WHOLE_SIZE).unwrap()));
        assert_eq!(word(&r, 16), 4 | 4 << 3 | 4 << 6 | 0 << 9);
        // A format of the texture's own order has no swizzle to apply.
        let r = crate::sampler_state::texel_buffer_record(Some(&view(&dev, 1024, VK_FORMAT_R8G8B8A8_SNORM, 0, VK_WHOLE_SIZE).unwrap()));
        assert_eq!((word(&r, 16), word(&r, 20) & 8), (0, 0));
    }

    #[test]
    fn a_packed_integer_format_has_a_mirror_of_unpacked_texels() {
        let dev = test_device();
        let v = view(&dev, 40000, VK_FORMAT_A2B10G10R10_UINT_PACK32, 256, VK_WHOLE_SIZE).unwrap();
        assert_eq!(v.texels, (40000 - 256) / 4);
        // The copies into the mirror read the unpacked texels, 8 bytes each, from the start of the buffer they were unpacked into.
        let copies = v.copies_of(TextureId(1), gpu::BufferId(2), 0, transfer::UNPACKED_TEXEL_BYTES);
        let (whole, _, size) = &copies[0];
        assert_eq!((whole.offset, whole.bytes_per_row, size.width, size.height), (0, 4096 * 8, 4096, 2));
        let (tail, at, size) = &copies[1];
        assert_eq!((tail.offset, tail.bytes_per_row % 256, size.width, at.origin.y), (2 * 4096 * 8, 0, 1744, 2));
        // The packed formats the mirror cannot unpack have no view.
        assert_eq!(view(&dev, 1024, VK_FORMAT_R5G6B5_UNORM_PACK16, 0, VK_WHOLE_SIZE).err(), Some(VK_ERROR_FORMAT_NOT_SUPPORTED));
    }

    #[test]
    fn rows_are_as_wide_as_the_translator_assumes() {
        assert_eq!(MIRROR_WIDTH, 4096);
        assert_eq!(max_texels(8192), 4096 * 8192);
    }

    #[test]
    fn views_count_texels_from_the_offset() {
        let dev = test_device();
        assert_eq!(view(&dev, 1 << 20, VK_FORMAT_R8G8B8A8_UNORM, 256, VK_WHOLE_SIZE).unwrap().texels, ((1 << 20) - 256) / 4);
        assert_eq!(view(&dev, 1 << 20, VK_FORMAT_R32_SFLOAT, 0, 64).unwrap().texels, 16);
        // A range past the end is cut; a view of no texel, an offset past the end and block formats are errors.
        assert_eq!(view(&dev, 1024, VK_FORMAT_R8_UNORM, 0, 4096).unwrap().texels, 1024);
        assert!(view(&dev, 1024, VK_FORMAT_R32G32B32A32_SFLOAT, 0, 8).is_err());
        assert!(view(&dev, 1024, VK_FORMAT_R8_UNORM, 1024, VK_WHOLE_SIZE).is_err());
        assert_eq!(view(&dev, 1024, VK_FORMAT_BC1_RGB_UNORM_BLOCK, 0, VK_WHOLE_SIZE).err(), Some(VK_ERROR_FORMAT_NOT_SUPPORTED));
    }

    #[test]
    fn the_mirror_is_whole_rows_then_a_partial_row() {
        let dev = test_device();
        // 10000 RGBA8 texels: two whole rows of 4096 and a row of 1808.
        let v = view(&dev, 40000, VK_FORMAT_R8G8B8A8_UNORM, 0, VK_WHOLE_SIZE).unwrap();
        assert_eq!((v.texels, v.rows()), (10000, 3));
        let copies = v.copies(TextureId(1), gpu::BufferId(1));
        assert_eq!(copies.len(), 2);
        let (whole, _, size) = &copies[0];
        assert_eq!((whole.offset, whole.bytes_per_row, size.width, size.height), (0, 4096 * 4, 4096, 2));
        let (tail, at, size) = &copies[1];
        assert_eq!((tail.offset, tail.bytes_per_row % 256, size.width, size.height, at.origin.y), (2 * 4096 * 4, 0, 1808, 1, 2));
        // Fewer texels than a row: only the partial row.
        let small = view(&dev, 64, VK_FORMAT_R8_UNORM, 0, VK_WHOLE_SIZE).unwrap();
        assert_eq!(small.copies(TextureId(1), gpu::BufferId(1)).len(), 1);
    }
}
