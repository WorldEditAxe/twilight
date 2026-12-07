//! The data path of texture uploads: client memory (or a pixel unpack buffer) -> `formats::convert_upload` ->
//! rows padded to 256 bytes -> `CommandStream::upload_texture`, with the depth / stencil detours of
//! `passes_glue`.

use std::borrow::Cow;

use gpu::{align_up, BufferId, Extent3d, Origin3d, TextureAspect, TextureCopy, TextureFormat, COPY_BYTES_PER_ROW_ALIGNMENT};

use super::object::Texture;
use super::passes_glue;
use super::{cube_face_index, is_cube_face};
use crate::compat::cpu_pixel_transfer::{tight_store, Transferred};
use crate::enums::*;
use crate::formats::{client_datum_size, client_image_size, compute_layout, convert_upload, extract_stencil_upload, FormatError};
use crate::state::PixelStore;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Bytes of a row of `row_bytes` padded to the copy alignment.
pub(crate) fn padded_row_bytes(row_bytes: u32) -> u32 {
    align_up(u64::from(row_bytes.max(1)), u64::from(COPY_BYTES_PER_ROW_ALIGNMENT)) as u32
}

/// `rows` rows of `row_bytes` bytes, each padded to the copy row alignment (borrowed when already aligned).
pub(crate) fn pad_rows(data: &[u8], row_bytes: u32, rows: u32) -> Cow<'_, [u8]> {
    let (rb, pb) = (row_bytes as usize, padded_row_bytes(row_bytes) as usize);
    if rb == pb {
        return Cow::Borrowed(&data[..rb * rows as usize]);
    }
    let mut out = vec![0u8; pb * rows as usize];
    for r in 0..rows as usize {
        out[r * pb..r * pb + rb].copy_from_slice(&data[r * rb..(r + 1) * rb]);
    }
    Cow::Owned(out)
}

/// Converts a conversion failure (a malformed request that validation did not catch) to a GL error.
pub(crate) fn format_error(cmd: &str, e: FormatError) -> GlError {
    GlError::invalid_operation(format!("{cmd}: {e}"))
}

/// A region of one image of a texture, in GL terms.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Region {
    /// The target of the call (a cube face for cube maps).
    pub target: GLenum,
    pub level: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32,
    /// Width; height (rows; layers of a 1D array); depth (3D depth, layers of 2D / cube arrays).
    pub w: u32,
    pub h: u32,
    pub d: u32,
    /// 1, 2 or 3: the dimensionality of the command.
    pub dims: u32,
}

impl Region {
    /// The GPU origin and size of the region (level and view offsets are applied by the callers).
    pub(crate) fn gpu_box(&self, tex_target: GLenum) -> (Origin3d, Extent3d) {
        let (x, y, z, w, h, d) = (self.x, self.y, self.z, self.w, self.h, self.d);
        match tex_target {
            GL_TEXTURE_1D => (Origin3d { x, y: 0, z: 0 }, Extent3d { width: w, height: 1, depth_or_array_layers: 1 }),
            // GL rows are array layers.
            GL_TEXTURE_1D_ARRAY => (Origin3d { x, y: 0, z: y }, Extent3d { width: w, height: 1, depth_or_array_layers: h }),
            _ if is_cube_face(self.target) => {
                (Origin3d { x, y, z: cube_face_index(self.target) }, Extent3d { width: w, height: h, depth_or_array_layers: 1 })
            }
            _ if self.dims == 2 => (Origin3d { x, y, z: 0 }, Extent3d { width: w, height: h, depth_or_array_layers: 1 }),
            _ => (Origin3d { x, y, z }, Extent3d { width: w, height: h, depth_or_array_layers: d }),
        }
    }
}

impl Context {
    /// Bytes of client memory a texture upload of this size reads under the current unpack state (0 for empty or
    /// invalid requests: validation reports them).
    pub fn unpack_image_size(&self, w: i32, h: i32, d: i32, format: GLenum, type_: GLenum, dims: u32) -> usize {
        if w < 0 || h < 0 || d < 0 {
            return 0;
        }
        // ATI_envmap_bumpmap: DUDV_ATI client data is two components (compatibility profile).
        let format = if format == 0x8779 && self.is_compat() { GL_RG } else { format };
        let mut store = self.state.unpack;
        if dims != 3 {
            store.image_height = 0;
            store.skip_images = 0;
        }
        let (h, d) = (if dims == 1 { 1 } else { h as u32 }, if dims == 3 { d as u32 } else { 1 });
        client_image_size(w as u32, h, d, format, type_, &store).map_or(0, |n| usize::try_from(n).unwrap_or(0))
    }

    /// Whether a buffer is bound to `GL_PIXEL_UNPACK_BUFFER` (the `pixels` argument is then an offset).
    pub fn has_unpack_buffer(&self) -> bool {
        self.bound_buffer_name(GL_PIXEL_UNPACK_BUFFER) != 0
    }

    /// Whether a buffer is bound to `GL_PIXEL_PACK_BUFFER`.
    pub fn has_pack_buffer(&self) -> bool {
        self.bound_buffer_name(GL_PIXEL_PACK_BUFFER) != 0
    }

    /// The bytes of an upload: client memory as is, or the unpack buffer's range at the offset (which must be a
    /// multiple of the datum size). `None` for a null source.
    pub(crate) fn unpack_bytes<'a>(&mut self, src: super::PixelSrc<'a>, need: usize, type_: GLenum, cmd: &str) -> GlResult<Option<Cow<'a, [u8]>>> {
        match src {
            super::PixelSrc::None => Ok(None),
            super::PixelSrc::Client(s) => Ok(Some(Cow::Borrowed(s))),
            super::PixelSrc::Offset(o) => {
                let datum = u64::from(client_datum_size(type_).max(1));
                if o % datum != 0 {
                    return Err(GlError::invalid_operation(format!("{cmd}: unpack buffer offset is not a multiple of the datum size")));
                }
                Ok(self.pixel_unpack_data(o, need as u64, cmd)?.map(Cow::Owned))
            }
        }
    }

    /// Converts and uploads client pixels into a region of `tex` (which has storage). `src` holds at least the
    /// bytes [`Context::unpack_image_size`] reports.
    pub(crate) fn upload_texels(&mut self, tex: &mut Texture, r: &Region, format: GLenum, type_: GLenum, src: &[u8], cmd: &str) -> GlResult<()> {
        let info = tex.format.ok_or_else(|| GlError::invalid_operation(format!("{cmd}: texture has no storage")))?;
        if info.compressed.is_some() {
            // Online compression of the client pixels into the compressed storage.
            return self.upload_compressed_online(tex, r, format, type_, src, cmd);
        }
        let mut store: PixelStore = self.state.unpack;
        if r.dims != 3 {
            store.image_height = 0;
            store.skip_images = 0;
        }
        let (ch, cd) = (if r.dims == 1 { 1 } else { r.h }, if r.dims == 3 { r.d } else { 1 });
        // Compatibility profile pixel transfer operations on the CPU (`compat/cpu_pixel_transfer.rs`): the groups
        // become tightly packed RGBA / depth floats, possibly of another size.
        let mut r_t = *r;
        let (src, format, type_, r, store) = if self.upload_transfer_wanted(format, type_, r.dims, &info) {
            match self.upload_transfer(cmd, src, (r.w, ch, cd), format, type_, &store, r.dims, &info)? {
                Transferred::Discard => return Ok(()),
                Transferred::Done { data, format: f, width, height, depth } => {
                    r_t.w = width;
                    if r.dims != 1 {
                        r_t.h = height;
                    }
                    if r.dims == 3 {
                        r_t.d = depth;
                    }
                    if width == 0 || (if r.dims == 1 { 1 } else { height }) == 0 || depth == 0 {
                        return Ok(());
                    }
                    (Cow::Owned(data), f, GL_FLOAT, &r_t, tight_store(&store))
                }
            }
        } else {
            (Cow::Borrowed(src), format, type_, r, store)
        };
        let src: &[u8] = &src;
        let (ch, cd) = (if r.dims == 1 { 1 } else { r.h }, if r.dims == 3 { r.d } else { 1 });
        let texels = convert_upload(src, r.w, ch, cd, format, type_, &store, &info, self.is_es()).map_err(|e| format_error(cmd, e))?;
        let stencil = if info.depth && info.stencil && !info.copy_dst && format == GL_DEPTH_STENCIL {
            Some(extract_stencil_upload(src, r.w, ch, cd, format, type_, &store).map_err(|e| format_error(cmd, e))?)
        } else {
            None
        };
        let (origin, size) = r.gpu_box(tex.target);
        self.write_texels(tex, r.level, origin, size, &texels, stencil.as_deref(), cmd)
    }

    /// Writes tightly packed GPU texels (`size.width` x `size.height` x `size.depth_or_array_layers`, in the
    /// storage's texel format; float depth for formats WebGPU cannot copy into) into a region of `tex`:
    /// `origin` and `size` are in GPU terms of level `level` (the view offsets of a texture view are applied here).
    /// `stencil` carries the stencil bytes of combined depth-stencil uploads.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_texels(
        &mut self,
        tex: &mut Texture,
        level: u32,
        origin: Origin3d,
        size: Extent3d,
        texels: &[u8],
        stencil: Option<&[u8]>,
        cmd: &str,
    ) -> GlResult<()> {
        let (Some(info), Some(gpu)) = (tex.format, tex.gpu) else {
            return Err(GlError::invalid_operation(format!("{cmd}: texture has no storage")));
        };
        if tex.samples > 1 {
            return Err(GlError::invalid_operation(format!("{cmd}: multisample textures cannot be written by copies")));
        }
        self.alias_write(tex);
        let mip = tex.gpu_level(level);
        let layer = tex.gpu_layer(origin.z);
        let (w, h, layers) = (size.width, size.height, size.depth_or_array_layers);
        let ext = tex.gpu_extent(level);
        let partial = origin.x != 0 || origin.y != 0 || w != ext.width || h != ext.height;
        let f32s = |b: &[u8]| -> Vec<f32> { (0..b.len() / 4).map(|i| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])).collect() };
        let (origin_xy, dims, level_size) = ((origin.x, origin.y), (w, h, layers), (ext.width, ext.height));
        if !info.copy_dst {
            passes_glue::upload_depth(self, gpu, info.gpu, mip, layer, origin_xy, dims, level_size, &f32s(texels));
            if let Some(st) = stencil {
                passes_glue::upload_stencil(self, gpu, info.gpu, mip, layer, origin_xy, dims, level_size, st);
            }
        } else if info.depth && !info.stencil && info.gpu == TextureFormat::Depth16Unorm && partial {
            // WebGPU copies into depth formats must cover the whole subresource: write partial regions as float depth.
            let d: Vec<f32> = (0..texels.len() / 2).map(|i| f32::from(u16::from_le_bytes([texels[2 * i], texels[2 * i + 1]])) / 65535.0).collect();
            passes_glue::upload_depth(self, gpu, info.gpu, mip, layer, origin_xy, dims, level_size, &d);
        } else if info.stencil && !info.depth && partial {
            passes_glue::upload_stencil(self, gpu, info.gpu, mip, layer, origin_xy, dims, level_size, texels);
        } else {
            let row_bytes = w * info.bytes_per_texel;
            let padded = pad_rows(texels, row_bytes, h * layers);
            let aspect = if info.depth && info.stencil { TextureAspect::DepthOnly } else { TextureAspect::All };
            self.stream.upload_texture(
                &padded,
                padded_row_bytes(row_bytes),
                h,
                TextureCopy { texture: gpu, mip_level: mip, origin: Origin3d { x: origin.x, y: origin.y, z: layer }, aspect },
                size,
            );
        }
        tex.touch();
        Ok(())
    }

    /// Whether the buffer bound to `GL_PIXEL_UNPACK_BUFFER` is mapped (not persistently): uploads fail.
    pub(crate) fn unpack_buffer_mapped(&self) -> bool {
        let name = self.bound_buffer_name(GL_PIXEL_UNPACK_BUFFER);
        name != 0 && self.share.lock().buffers.get(name).is_some_and(|b| b.is_mapped_non_persistent())
    }

    /// The GPU buffer (and its GL size) of the bound `GL_PIXEL_UNPACK_BUFFER` when only the GPU knows its contents
    /// (no valid CPU shadow): reading it would block.
    pub(crate) fn unpack_gpu_only(&self) -> Option<(BufferId, u64)> {
        let name = self.bound_buffer_name(GL_PIXEL_UNPACK_BUFFER);
        let t = self.share.lock();
        let b = t.buffers.get(name)?;
        (!b.shadow_valid && !b.is_mapped_non_persistent()).then(|| b.gpu().map(|(g, _)| (g, b.size())))?
    }

    /// Uploads pixels of a GPU-written unpack buffer without reading them back, when the client layout is the
    /// texel layout and the copy alignment rules hold (rows realigned through a staging buffer); `Ok(false)`:
    /// the caller reads the buffer and converts. Errors as the unpack buffer helpers (range, datum alignment).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_from_gpu_buffer(
        &mut self,
        tex: &mut Texture,
        r: &Region,
        format: GLenum,
        type_: GLenum,
        offset: u64,
        (buffer, buffer_size): (BufferId, u64),
        cmd: &str,
    ) -> GlResult<bool> {
        let (Some(info), Some(gpu)) = (tex.format, tex.gpu) else { return Ok(false) };
        // Pixel transfer operations (compatibility profile) convert on the CPU.
        if self.upload_transfer_wanted(format, type_, r.dims, &info) {
            return Ok(false);
        }
        let mut store: PixelStore = self.state.unpack;
        if r.dims != 3 {
            store.image_height = 0;
            store.skip_images = 0;
        }
        // GLES RGB5_A1 requires conversion even when its byte layout matches RGBA8.
        if tex.samples > 1 || !info.copy_dst || (self.is_es() && info.internal == GL_RGB5_A1) || !super::get::layouts_identical(&info, format, type_, &store) {
            return Ok(false);
        }
        let datum = u64::from(client_datum_size(type_).max(1));
        if !offset.is_multiple_of(datum) {
            return Err(GlError::invalid_operation(format!("{cmd}: unpack buffer offset is not a multiple of the datum size")));
        }
        let (ch, cd) = (if r.dims == 1 { 1 } else { r.h }, if r.dims == 3 { r.d } else { 1 });
        let bpt = u64::from(info.bytes_per_texel);
        let Some(layout) = compute_layout(r.w, ch, bpt as u32, &store) else { return Ok(false) };
        let row_bytes = u64::from(r.w) * bpt;
        let Some(extent) = layout.extent(r.w, ch, cd) else { return Ok(false) };
        if offset.saturating_add(extent) > buffer_size {
            return Err(GlError::invalid_operation(format!("{cmd}: the unpack region exceeds the pixel unpack buffer")));
        }
        let start = offset + layout.start;
        if !start.is_multiple_of(4) || !row_bytes.is_multiple_of(4) || !layout.row_stride.is_multiple_of(4) || !layout.image_stride.is_multiple_of(4) {
            return Ok(false);
        }
        self.alias_write(tex);
        let (origin, size) = r.gpu_box(tex.target);
        let (gh, gd) = (size.height, size.depth_or_array_layers);
        let one_d_array = tex.target == GL_TEXTURE_1D_ARRAY;
        let pitch = row_bytes.next_multiple_of(256);
        let staging = self.stream.temp_buffer(
            "Twilight unpack staging",
            pitch * u64::from(gh) * u64::from(gd),
            gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST,
        );
        for l in 0..gd {
            for row in 0..gh {
                let src_off = start + if one_d_array { u64::from(l) * layout.row_stride } else { u64::from(l) * layout.image_stride + u64::from(row) * layout.row_stride };
                self.stream.command(gpu::Command::CopyBufferToBuffer {
                    src: buffer,
                    src_offset: src_off,
                    dst: staging,
                    dst_offset: (u64::from(l) * u64::from(gh) + u64::from(row)) * pitch,
                    size: row_bytes,
                });
            }
        }
        let layer = tex.gpu_layer(origin.z);
        self.stream.command(gpu::Command::CopyBufferToTexture {
            src: gpu::BufferCopy { buffer: staging, offset: 0, bytes_per_row: pitch as u32, rows_per_image: gh },
            dst: TextureCopy {
                texture: gpu,
                mip_level: tex.gpu_level(r.level),
                origin: Origin3d { x: origin.x, y: origin.y, z: layer },
                aspect: TextureAspect::All,
            },
            size,
        });
        tex.touch();
        Ok(true)
    }
}
