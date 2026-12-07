//! Compressed texture uploads: `glCompressedTexImage{1,2,3}D`, `glCompressedTexSubImage{1,2,3}D`,
//! `glCompressedTextureSubImage{1,2,3}D` and the online compression of uncompressed uploads into compressed
//! internal formats (ports of `src/gl/textures/compressed.ts` and the compressed branches of `upload.ts`).
//!
//! GPU storage: natively compressed textures hold blocks and are padded to whole blocks at level 0 (the logical GL
//! sizes stay in [`Texture::width`] / `height`); writes cover whole blocks and, at the right / bottom edge of a GL
//! level, also the extra block columns / rows the GPU level has (they repeat the last blocks, so sampling at the
//! edge reads the image's edge). Formats the device lacks (ETC2 / EAC, ASTC) and FXT1 hold their CPU-decoded
//! texels in a plain format; their original blocks are kept for `glGetCompressedTexImage`.
//!
//! The blocks of every image written are also kept on the CPU ([`Texture::compressed_shadow`]) where the
//! engine needs them without a readback: `glGenerateMipmap` (desktop GL generates the levels of S3TC / RGTC /
//! BPTC / FXT1 textures) and the emulated formats.

use std::borrow::Cow;

use gpu::{Extent3d, Origin3d, TextureAspect, TextureCopy};

use super::object::{LevelInfo, Texture};
use super::upload::{pad_rows, padded_row_bytes, Region};
use super::{cube_face_index, is_cube_face, valid_target_for_dims, PixelSrc, TexRef};
use crate::enums::*;
use crate::formats::{
    compressed_image_size, decode_compressed_cpu, decode_emulated_blocks, decoded_format_info, encode_compressed, is_astc, is_bc_rgba,
    is_fxt1, is_rgtc, is_supported, FormatInfo,
};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Whether the GPU stores the blocks of `info` (rather than decoded texels).
pub(crate) fn is_native(info: &FormatInfo) -> bool {
    info.compressed.is_some_and(|c| !c.emulated)
}

fn round_up(v: u32, to: u32) -> u32 {
    v.div_ceil(to.max(1)) * to.max(1)
}

/// Whether 3D textures take the compressed format (BPTC and ASTC: `KHR_texture_compression_astc_sliced_3d`, BPTC).
pub(crate) fn sliced_3d(info: &FormatInfo) -> bool {
    is_astc(info)
        || matches!(
            info.internal,
            GL_COMPRESSED_RGBA_BPTC_UNORM | GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM | GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT | GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT
        )
}

/// Whether 3D textures take the compressed format: BPTC and ASTC only (GL 4.6 8.7), on any device: natively with the
/// `texture-compression-bc-sliced-3d` / `-astc-sliced-3d` feature, else decoded on the CPU (see [`info_for_3d`]).
pub(crate) fn supports_3d(info: &FormatInfo, _features: gpu::Features) -> bool {
    sliced_3d(info)
}

/// The format info a 3D texture of compressed format `info` is stored with: `info` itself where the device holds 3D
/// textures of it natively (or it is decoded anyway), else its CPU-decoded (emulated) form, so that GL 4.6's 3D BPTC
/// images need no optional WebGPU feature.
pub(crate) fn info_for_3d(info: &FormatInfo, features: gpu::Features) -> FormatInfo {
    use gpu::Feature::{TextureCompressionAstc, TextureCompressionAstcSliced3d, TextureCompressionBc, TextureCompressionBcSliced3d};
    if !is_native(info) || !sliced_3d(info) || features.has(if is_astc(info) { TextureCompressionAstcSliced3d } else { TextureCompressionBcSliced3d }) {
        return *info;
    }
    let without: gpu::Features = features.iter().filter(|f| !matches!(*f, TextureCompressionBc | TextureCompressionAstc)).collect();
    crate::formats::format_info(info.internal, without).filter(|i| i.compressed.is_some_and(|c| c.emulated)).unwrap_or(*info)
}

/// The level-0 GPU size of a texture of the logical `size`: whole blocks for natively compressed formats.
pub(crate) fn padded_size(info: &FormatInfo, size: Extent3d) -> Extent3d {
    match info.compressed {
        Some(c) if !c.emulated => Extent3d {
            width: round_up(size.width, c.block_width),
            height: round_up(size.height, c.block_height),
            depth_or_array_layers: size.depth_or_array_layers,
        },
        _ => size,
    }
}

/// The physical (block-rounded) size of GPU level `level` of a natively compressed texture whose logical level 0
/// is `w` x `h` (WebGPU derives level sizes from the padded base size).
pub(crate) fn physical_level_size(info: &FormatInfo, w: u32, h: u32, level: u32) -> (u32, u32) {
    let Some(c) = info.compressed.filter(|c| !c.emulated) else { return ((w >> level).max(1), (h >> level).max(1)) };
    let (pw, ph) = (round_up(w, c.block_width), round_up(h, c.block_height));
    (round_up((pw >> level).max(1), c.block_width), round_up((ph >> level).max(1), c.block_height))
}

impl Texture {
    /// The extent of GL level `level` as a GPU copy covers it: [`Texture::gpu_extent`], but whole blocks for natively
    /// compressed formats.
    pub(crate) fn gpu_copy_extent(&self, level: u32) -> Extent3d {
        let e = self.gpu_extent(level);
        match self.format.filter(is_native) {
            Some(info) => {
                let (w, h) = physical_level_size(&info, self.width, self.height, level);
                Extent3d { width: w, height: if matches!(self.target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY) { e.height } else { h }, ..e }
            }
            None => e,
        }
    }
}

/// The unpack layout of compressed client data (GL 4.6 8.7, ARB_compressed_texture_pixel_storage): with
/// `UNPACK_COMPRESSED_BLOCK_*` set, row length, image height and the skips select blocks of a larger client image.
/// `Some((start, row_bytes, image_bytes))` when the block size state matches the format.
fn unpack_block_layout(ctx: &Context, c: &crate::formats::CompressedInfo, w: u32, h: u32, dims: u32) -> Option<(usize, usize, usize)> {
    let st = &ctx.state.unpack;
    let [cbw, cbh, cbd, cbs] = st.compressed_block.map(|v| v.max(0) as usize);
    let is3d = dims == 3;
    let ok = cbs != 0
        && cbw != 0
        && (if h <= 1 && !is3d { true } else { cbh != 0 })
        && (!is3d || cbd != 0)
        && cbw == c.block_width as usize
        && cbh.max(1) <= c.block_height as usize
        && cbs == c.block_bytes as usize;
    if !ok {
        return None;
    }
    let bhh = if cbh != 0 { cbh } else { c.block_height as usize };
    let row_len = if st.row_length != 0 { st.row_length as usize } else { w as usize };
    let row_bytes = row_len.div_ceil(cbw) * cbs;
    let img_h = if is3d && st.image_height != 0 { st.image_height as usize } else { h as usize };
    let image_bytes = img_h.div_ceil(bhh) * row_bytes;
    let start = (st.skip_pixels.max(0) as usize / cbw) * cbs
        + (st.skip_rows.max(0) as usize / bhh) * row_bytes
        + if is3d { (st.skip_images.max(0) as usize / cbd.max(1)) * image_bytes } else { 0 };
    Some((start, row_bytes, image_bytes))
}

impl Context {
    /// Bytes of client memory a `glCompressedTex(Sub)Image` of this size reads under the current unpack state:
    /// `imageSize` normally, more when the compressed pixel storage skips into a larger client image. `format` is the
    /// internal format (unknown or uncompressed formats: `image_size`).
    pub fn compressed_unpack_size(&self, format: GLenum, w: i32, h: i32, d: i32, dims: u32, image_size: i32) -> usize {
        let base = image_size.max(0) as usize;
        let Some(info) = self.format_of(format).filter(|i| i.compressed.is_some()) else { return base };
        if w < 0 || h < 0 || d < 0 {
            return base;
        }
        let c = info.compressed.expect("filtered");
        let (h, d) = (if dims == 1 { 1 } else { h as u32 }, if dims == 3 { d as u32 } else { 1 });
        let Some((start, row_bytes, image_bytes)) = unpack_block_layout(self, &c, w as u32, h, dims) else { return base };
        let (nbw, nbh) = ((w as u32).div_ceil(c.block_width) as usize, h.div_ceil(c.block_height) as usize);
        if nbw == 0 || nbh == 0 || d == 0 {
            return base;
        }
        let end = start + (d as usize - 1) * image_bytes + (nbh - 1) * row_bytes + nbw * c.block_bytes as usize;
        end.max(base)
    }

    /// The bytes of a compressed upload: client memory as is, or the unpack buffer's range at the offset. `None` for
    /// a null source.
    fn compressed_bytes<'a>(&mut self, src: PixelSrc<'a>, need: usize, cmd: &str) -> GlResult<Option<Cow<'a, [u8]>>> {
        match src {
            PixelSrc::None => Ok(None),
            PixelSrc::Client(s) => Ok(Some(Cow::Borrowed(s))),
            PixelSrc::Offset(o) => Ok(self.pixel_unpack_data(o, need as u64, cmd)?.map(Cow::Owned)),
        }
    }

    /// `glCompressedTexImage1D` / `2D` / `3D` (`dims` 1, 2, 3; `h` / `d` are 1 where the command has no such
    /// argument).
    #[allow(clippy::too_many_arguments)]
    pub fn compressed_tex_image(
        &mut self,
        dims: u32,
        target: GLenum,
        level: i32,
        internalformat: GLenum,
        (w, h, d): (i32, i32, i32),
        border: i32,
        image_size: i32,
        src: PixelSrc<'_>,
    ) -> GlResult<()> {
        let cmd = ["", "glCompressedTexImage1D", "glCompressedTexImage2D", "glCompressedTexImage3D"][dims as usize];
        let es = self.is_native_es();
        if !valid_target_for_dims(target, dims) || (es && matches!(target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_RECTANGLE)) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        let (h, d) = (if dims == 1 { 1 } else { h }, if dims == 3 { d } else { 1 });
        let mut prepared: Option<(Region, FormatInfo)> = None;
        self.with_texture(TexRef::Bound(target), cmd, |ctx, tex| {
            if border != 0 {
                return Err(GlError::invalid_value(format!("{cmd}: border must be 0")));
            }
            if tex.immutable {
                return Err(GlError::invalid_operation(format!("{cmd}: immutable texture")));
            }
            if ctx.texture_bindless_locked(tex.name) {
                return Err(GlError::invalid_operation(format!("{cmd}: a bindless handle references the texture")));
            }
            let features = ctx.adapter.features();
            let Some(info) = ctx.format_of(internalformat).filter(|i| i.compressed.is_some()) else {
                return Err(GlError::invalid_enum(format!("{cmd}: not a compressed format")));
            };
            if !is_supported(&info, features) {
                return Err(GlError::invalid_enum(format!("{cmd}: the device lacks the WebGPU feature of this compressed format")));
            }
            // OpenGL ES 3.2 section 8.7: 3D textures take only ASTC images (KHR_texture_compression_astc_sliced_3d).
            if es && target == GL_TEXTURE_3D && !is_astc(&info) {
                return Err(GlError::invalid_operation(format!("{cmd}: compressed format not allowed for 3D textures")));
            }
            if target == GL_TEXTURE_3D && !supports_3d(&info, features) {
                return Err(GlError::invalid_operation(format!("{cmd}: this compressed format is not allowed for 3D textures")));
            }
            let info = if target == GL_TEXTURE_3D { info_for_3d(&info, features) } else { info };
            // GL 4.6 8.7: the glTexImage size errors (e.g. non-square cube map array images: INVALID_VALUE).
            ctx.check_image_size(cmd, target, level, w, h, d)?;
            let (wu, hu, du, level_u) = (w as u32, h as u32, d as u32, level as u32);
            let expected = compressed_image_size(&info, wu, hu, du);
            let face = cube_face_index(target);
            let li = LevelInfo::new(wu, hu, du, internalformat);
            // An empty image (a zero size): defined, without storage (as glTexImage*).
            if wu == 0 || (dims >= 2 && hu == 0) || (dims == 3 && du == 0) {
                if image_size != 0 {
                    return Err(GlError::invalid_value(format!("{cmd}: imageSize {image_size} does not match expected 0")));
                }
                tex.set_level_info(level_u, li);
                if is_cube_face(target) {
                    tex.cube_faces.insert(level_u * 6 + face, li);
                }
                return Ok(());
            }
            // GL 4.6 / ES 3.2 section 8.7: imageSize must match the image (also without data).
            if image_size < 0 || i64::from(image_size) != expected as i64 {
                return Err(GlError::invalid_value(format!("{cmd}: imageSize {image_size} does not match the image")));
            }
            ctx.orphan_egl_image(tex, target, level_u);
            ctx.ensure_level(tex, level_u, &info, wu, hu, du, false)?;
            tex.set_level_info(level_u, li);
            if is_cube_face(target) {
                tex.cube_faces.insert(level_u * 6 + face, li);
            }
            let region = Region { target, level: level_u, x: 0, y: 0, z: 0, w: wu, h: hu, d: du, dims };
            if matches!(src, PixelSrc::None) {
                // No data: the kept blocks of the previous image are gone (they read as zero blocks).
                let z0 = if is_cube_face(target) { face } else { 0 };
                for l in 0..(if dims == 3 { du } else { 1 }) {
                    tex.compressed_shadow.remove(&(level_u, z0 + l));
                }
                return Ok(());
            }
            prepared = Some((region, info));
            Ok(())
        })?;
        let Some((region, info)) = prepared else { return Ok(()) };
        self.upload_compressed_data(cmd, TexRef::Bound(target), &region, &info, image_size, src)?;
        // GL_GENERATE_MIPMAP (compatibility profile, GL 4.6 8.14.5).
        self.legacy_level_changed(TexRef::Bound(target), level);
        Ok(())
    }

    /// `glCompressedTexSubImage1D` / `2D` / `3D` and `glCompressedTextureSubImage1D` / `2D` / `3D` (`dims` 1, 2, 3; the
    /// DSA forms pass `TexRef::Named`).
    #[allow(clippy::too_many_arguments)]
    pub fn compressed_tex_sub_image(
        &mut self,
        dims: u32,
        r: TexRef,
        level: i32,
        off: (i32, i32, i32),
        size: (i32, i32, i32),
        format: GLenum,
        image_size: i32,
        src: PixelSrc<'_>,
    ) -> GlResult<()> {
        let before = self.texture_shape(r);
        let res = self.compressed_tex_sub_image_impl(dims, r, level, off, size, format, image_size, src);
        if res.is_ok() {
            // GL_GENERATE_MIPMAP (compatibility profile, GL 4.6 8.14.5).
            self.legacy_level_changed(r, level);
        }
        self.texel_write_done(r, before);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn compressed_tex_sub_image_impl(
        &mut self,
        dims: u32,
        r: TexRef,
        level: i32,
        (x, y, z): (i32, i32, i32),
        (w, h, d): (i32, i32, i32),
        format: GLenum,
        image_size: i32,
        src: PixelSrc<'_>,
    ) -> GlResult<()> {
        let dsa = matches!(r, TexRef::Named(_));
        let cmd = match (dsa, dims) {
            (false, 1) => "glCompressedTexSubImage1D",
            (false, 2) => "glCompressedTexSubImage2D",
            (false, _) => "glCompressedTexSubImage3D",
            (true, 1) => "glCompressedTextureSubImage1D",
            (true, 2) => "glCompressedTextureSubImage2D",
            (true, _) => "glCompressedTextureSubImage3D",
        };
        if let TexRef::Bound(target) = r {
            if !valid_target_for_dims(target, dims) {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
            }
        }
        let (y, z, h, d) = (if dims == 1 { 0 } else { y }, if dims == 3 { z } else { 0 }, if dims == 1 { 1 } else { h }, if dims == 3 { d } else { 1 });
        let es = self.is_es();
        let r_target = if let TexRef::Bound(t) = r { t } else { 0 };
        let mut prepared: Option<(Region, FormatInfo)> = None;
        self.with_texture(r, cmd, |ctx, tex| {
            let target = if dsa { tex.target } else { r_target };
            if level < 0 || level as u32 > ctx.max_level_index(target) {
                return Err(GlError::invalid_value(format!("{cmd}: invalid level {level}")));
            }
            // GL 4.6 8.7: format must be the internal format of the image (RGB vs RGBA DXT1 differ, though they share
            // storage).
            let Some(info) = tex.format.filter(|i| i.compressed.is_some() && i.internal == format) else {
                return Err(GlError::invalid_operation(format!("{cmd}: format mismatch")));
            };
            let c = info.compressed.expect("filtered");
            // GL 4.6 8.7: the region must lie in a defined level image.
            if x < 0 || y < 0 || z < 0 || w < 0 || h < 0 || d < 0 {
                return Err(GlError::invalid_value(format!("{cmd}: negative offset or size")));
            }
            let level_u = level as u32;
            // glCompressedTextureSubImage3D of a cube map: the faces are its layers.
            let whole_cube = target == GL_TEXTURE_CUBE_MAP && tex.target == GL_TEXTURE_CUBE_MAP;
            let face = if is_cube_face(target) { tex.cube_faces.get(&(level_u * 6 + cube_face_index(target))).copied() } else { None };
            let li = face
                .or_else(|| tex.level_info(level_u).copied())
                .or_else(|| if whole_cube { tex.cube_faces.get(&(level_u * 6)).copied() } else { None });
            let Some(li) = li.filter(|_| level_u < tex.levels) else {
                return Err(GlError::invalid_operation(format!("{cmd}: level {level} is not defined")));
            };
            let layers = match tex.target {
                GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => li.depth,
                _ if whole_cube => 6,
                _ => 1,
            };
            let (xu, yu, zu, wu, hu, du) = (x as u32, y as u32, z as u32, w as u32, h as u32, d as u32);
            if xu + wu > li.width || yu + hu > li.height || zu + du > layers {
                return Err(GlError::invalid_value(format!("{cmd}: region exceeds the level image")));
            }
            if xu % c.block_width != 0 || yu % c.block_height != 0 {
                return Err(GlError::invalid_operation(format!("{cmd}: offsets must be block aligned")));
            }
            // ES 3.2 / GL 4.6 section 8.7: imageSize must match the region (also without data).
            if es && i64::from(image_size) != compressed_image_size(&info, wu, hu, du) as i64 {
                return Err(GlError::invalid_value(format!("{cmd}: imageSize {image_size} does not match the region")));
            }
            // A partial block only at the right / top edge of the level image (GL 4.6 8.7, KHR_texture_compression_astc_ldr).
            if (wu % c.block_width != 0 && xu + wu != li.width) || (hu % c.block_height != 0 && yu + hu != li.height) {
                return Err(GlError::invalid_operation(format!(
                    "{cmd}: the size must be a multiple of the block size unless the region ends at the image edge"
                )));
            }
            prepared = Some((Region { target, level: level_u, x: xu, y: yu, z: zu, w: wu, h: hu, d: du, dims }, info));
            Ok(())
        })?;
        let Some((region, info)) = prepared else { return Ok(()) };
        self.upload_compressed_data(cmd, r, &region, &info, image_size, src)
    }

    /// Fetches the client / unpack buffer bytes of a validated compressed upload and writes them.
    fn upload_compressed_data(&mut self, cmd: &str, r: TexRef, region: &Region, info: &FormatInfo, image_size: i32, src: PixelSrc<'_>) -> GlResult<()> {
        let (w, h, d) = (region.w as i32, region.h as i32, region.d as i32);
        let need = self.compressed_unpack_size(info.internal, w, h, d, region.dims, image_size);
        let from_buffer = matches!(src, PixelSrc::Offset(_));
        let Some(data) = self.compressed_bytes(src, need, cmd)? else { return Ok(()) };
        let region = *region;
        self.with_texture(r, cmd, |ctx, tex| ctx.compressed_upload(cmd, tex, &region, image_size, &data, from_buffer))
    }

    /// Writes the blocks of a validated region (`glCompressedTex(Sub)Image*`): `data` is the client memory (or the
    /// unpack buffer's bytes), laid out under the unpack state.
    pub(crate) fn compressed_upload(&mut self, cmd: &str, tex: &mut Texture, r: &Region, image_size: i32, data: &[u8], from_buffer: bool) -> GlResult<()> {
        let info = tex.format.filter(|i| i.compressed.is_some()).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: not a compressed texture")))?;
        let c = info.compressed.expect("filtered");
        let expected = compressed_image_size(&info, r.w, r.h, r.d) as usize;
        if image_size < 0 || image_size as usize != expected {
            return Err(GlError::invalid_value(format!("{cmd}: imageSize {image_size} does not match expected {expected}")));
        }
        let mut src: Cow<'_, [u8]> = Cow::Borrowed(data);
        if let Some((start, row_bytes, image_bytes)) = unpack_block_layout(self, &c, r.w, r.h, r.dims) {
            let (nbw, nbh) = ((r.w.div_ceil(c.block_width)) as usize, (r.h.div_ceil(c.block_height)) as usize);
            let bb = c.block_bytes as usize;
            let mut tight = vec![0u8; expected];
            for z in 0..r.d as usize {
                for row in 0..nbh {
                    let so = start + z * image_bytes + row * row_bytes;
                    let Some(s) = data.get(so..so + nbw * bb) else {
                        return Err(GlError::invalid_operation(format!("{cmd}: not enough compressed data")));
                    };
                    let o = (z * nbh + row) * nbw * bb;
                    tight[o..o + nbw * bb].copy_from_slice(s);
                }
            }
            src = Cow::Owned(tight);
        }
        if src.len() < expected {
            // Reading past the end of the bound pixel unpack buffer is INVALID_OPERATION.
            let msg = format!("{cmd}: not enough data for imageSize {image_size}");
            return Err(if from_buffer { GlError::invalid_operation(msg) } else { GlError::invalid_value(msg) });
        }
        if expected == 0 {
            return Ok(());
        }
        let (origin, size) = r.gpu_box(tex.target);
        self.write_compressed(cmd, tex, r.level, origin, size, &src[..expected])
    }

    /// Writes whole compressed blocks covering a region (`origin` / `size` in GPU terms of GL level `level`, texels;
    /// `blocks` tightly packed block rows, image after image).
    pub(crate) fn write_compressed(&mut self, cmd: &str, tex: &mut Texture, level: u32, origin: Origin3d, size: Extent3d, blocks: &[u8]) -> GlResult<()> {
        let info = tex.format.filter(|i| i.compressed.is_some()).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: not a compressed texture")))?;
        let c = info.compressed.expect("filtered");
        let (cw, ch, bb) = (c.block_width, c.block_height, c.block_bytes as usize);
        let (w, h, d) = (size.width, size.height, size.depth_or_array_layers);
        let (bw, bh) = (w.div_ceil(cw) as usize, h.div_ceil(ch) as usize);
        let bpr = bw * bb;
        let (lw, lh) = ((tex.width >> level).max(1), (tex.height >> level).max(1));
        // Desktop GL keeps the blocks of natively compressed textures too (glGenerateMipmap decodes them on the CPU);
        // writes through a texture view do not reach the parent's copy.
        let keep = c.emulated || (!self.is_es() && tex.view_of.is_none());
        if !c.emulated && tex.view_of.is_some() {
            tex.compressed_shadow.clear();
            tex.compressed_shadow_lost = true;
        }
        if keep && !tex.compressed_shadow_lost {
            let (lbw, lbh) = (lw.div_ceil(cw) as usize, lh.div_ceil(ch) as usize);
            let (bx, by) = ((origin.x / cw) as usize, (origin.y / ch) as usize);
            for l in 0..d as usize {
                let img = tex.compressed_shadow.entry((level, origin.z + l as u32)).or_default();
                if img.len() != lbw * lbh * bb {
                    *img = vec![0u8; lbw * lbh * bb];
                }
                for row in 0..bh {
                    let so = (l * bh + row) * bpr;
                    let dst = ((by + row) * lbw + bx) * bb;
                    if let (Some(s), Some(dd)) = (blocks.get(so..so + bpr), img.get_mut(dst..dst + bpr)) {
                        dd.copy_from_slice(s);
                    }
                }
            }
        }
        if c.emulated {
            // The device lacks the format: the blocks are kept for glGetCompressedTexImage, the GPU gets decoded texels.
            let texels = decode_emulated_blocks(&info, blocks, bw, bh, d as usize);
            let bpt = info.bytes_per_texel as usize;
            let row_texels = bw * cw as usize;
            // The decoded texture is uncompressed: its levels are not rounded up to whole blocks.
            let (cw_clip, ch_clip) = (row_texels.min((lw - origin.x) as usize), (bh * ch as usize).min((lh - origin.y) as usize));
            let mut tight = vec![0u8; cw_clip * ch_clip * d as usize * bpt];
            for l in 0..d as usize {
                for row in 0..ch_clip {
                    let s = ((l * bh * ch as usize + row) * row_texels) * bpt;
                    let o = (l * ch_clip + row) * cw_clip * bpt;
                    tight[o..o + cw_clip * bpt].copy_from_slice(&texels[s..s + cw_clip * bpt]);
                }
            }
            let sz = Extent3d { width: cw_clip as u32, height: ch_clip as u32, depth_or_array_layers: d };
            return self.write_texels(tex, level, origin, sz, &tight, None, cmd);
        }
        let Some(gpu) = tex.gpu else { return Err(GlError::invalid_operation(format!("{cmd}: texture has no storage"))) };
        if tex.samples > 1 {
            return Err(GlError::invalid_operation(format!("{cmd}: multisample textures cannot be written by copies")));
        }
        self.alias_write(tex);
        // A base level that is not whole blocks is padded on the GPU (WebGPU sizes level 0 in whole blocks), so later
        // levels can be wider / taller than the GL level (257 -> 260 wide: level 1 is 130 texels for GL's 128).
        // Sampling spans the GPU level: the block columns / rows beyond the GL level repeat the last ones written at
        // its edge.
        let (pw, ph) = physical_level_size(&info, tex.width, tex.height, level);
        let (pbw, pbh) = ((pw / cw) as usize, (ph / ch) as usize);
        let (bx0, by0) = ((origin.x / cw) as usize, (origin.y / ch) as usize);
        let ex = if origin.x + w == lw { pbw.saturating_sub(bx0 + bw) } else { 0 };
        let ey = if origin.y + h == lh && !matches!(tex.target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY) { pbh.saturating_sub(by0 + bh) } else { 0 };
        let (nbw, nbh) = (bw + ex, bh + ey);
        let rows = nbh * d as usize;
        let data: Cow<'_, [u8]> = if ex == 0 && ey == 0 {
            Cow::Borrowed(blocks)
        } else {
            let nbpr = nbw * bb;
            let mut ext = vec![0u8; nbpr * rows];
            for l in 0..d as usize {
                for row in 0..nbh {
                    let sr = row.min(bh - 1);
                    let so = (l * bh + sr) * bpr;
                    let doff = (l * nbh + row) * nbpr;
                    ext[doff..doff + bpr].copy_from_slice(&blocks[so..so + bpr]);
                    for k in 0..ex {
                        ext.copy_within(doff + (bw - 1) * bb..doff + bw * bb, doff + (bw + k) * bb);
                    }
                }
            }
            Cow::Owned(ext)
        };
        let row_bytes = (nbw * bb) as u32;
        let padded = pad_rows(&data, row_bytes, rows as u32);
        self.stream.upload_texture(
            &padded,
            padded_row_bytes(row_bytes),
            nbh as u32,
            TextureCopy {
                texture: gpu,
                mip_level: tex.gpu_level(level),
                origin: Origin3d { x: origin.x, y: origin.y, z: tex.gpu_layer(origin.z) },
                aspect: TextureAspect::All,
            },
            Extent3d { width: nbw as u32 * cw, height: nbh as u32 * ch, depth_or_array_layers: d },
        );
        tex.touch();
        Ok(())
    }

    /// Online compression: client pixels of an upload into a compressed internal format (GL compresses uncompressed
    /// data given to `glTexImage*` / `glTexSubImage*`; the quality is implementation-defined): converted to float
    /// texels, then encoded.
    pub(crate) fn upload_compressed_online(&mut self, tex: &mut Texture, r: &Region, format: GLenum, type_: GLenum, src: &[u8], cmd: &str) -> GlResult<()> {
        let info = tex.format.ok_or_else(|| GlError::invalid_operation(format!("{cmd}: texture has no storage")))?;
        let dec = decoded_format_info(&info).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: cannot compress into this format")))?;
        // Legacy compressed formats (LATC, 3DC): the client components of the base format go to the stored channels.
        let plain = if info.legacy.is_some() { FormatInfo { base: info.base, legacy: info.legacy, ..dec } } else { dec };
        let mut store = self.state.unpack;
        if r.dims != 3 {
            store.image_height = 0;
            store.skip_images = 0;
        }
        let (ch, cd) = (if r.dims == 1 { 1 } else { r.h }, if r.dims == 3 { r.d } else { 1 });
        let flt = crate::formats::convert_upload(src, r.w, ch, cd, format, type_, &store, &plain, false).map_err(|e| super::upload::format_error(cmd, e))?;
        let (words, _) = flt.as_chunks::<4>();
        let texels: Vec<f32> = words.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let (origin, size) = r.gpu_box(tex.target);
        let blocks = encode_compressed(&info, &texels, size.width as usize, size.height as usize, size.depth_or_array_layers as usize);
        self.write_compressed(cmd, tex, r.level, origin, size, &blocks)
    }
}

impl Context {
    /// Can `glGenerateMipmap` build the levels of compressed texture `tex` on the CPU (see
    /// [`Context::compressed_mipmaps`])?
    pub(crate) fn cpu_mipmappable(&self, tex: &Texture) -> bool {
        let Some(info) = tex.format else { return false };
        let codec = decoded_format_info(&info).is_some() && (is_bc_rgba(&info) || is_rgtc(&info) || is_fxt1(&info));
        !self.is_es()
            && tex.view_of.is_none()
            && !tex.compressed_shadow_lost
            && codec
            && matches!(tex.target, GL_TEXTURE_2D | GL_TEXTURE_CUBE_MAP | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY)
    }

    /// `glGenerateMipmap` of an S3TC / RGTC / BPTC / FXT1 texture: each layer's base level blocks (kept by
    /// `write_compressed`; layers never written hold zero blocks, as the GPU texture) are decoded, box filtered level
    /// by level and encoded again.
    pub(crate) fn compressed_mipmaps(&mut self, cmd: &str, tex: &mut Texture, base: u32, last: u32) -> GlResult<()> {
        let info = tex.format.ok_or_else(|| GlError::invalid_operation(format!("{cmd}: texture has no storage")))?;
        let c = info.compressed.expect("compressed");
        let Some(li) = tex.level_info(base).copied() else { return Ok(()) };
        let n = decoded_format_info(&info).map_or(4, |d| usize::from(d.components));
        let layers = match tex.target {
            GL_TEXTURE_CUBE_MAP => 6,
            GL_TEXTURE_2D => 1,
            _ => tex.depth,
        };
        for layer in 0..layers {
            let (mut w, mut h) = (li.width as usize, li.height as usize);
            let (bw, bh) = (w.div_ceil(c.block_width as usize), h.div_ceil(c.block_height as usize));
            let want = bw * bh * c.block_bytes as usize;
            let zeros;
            let blocks: &[u8] = match tex.compressed_shadow.get(&(base, layer)).filter(|b| b.len() == want) {
                Some(b) => b,
                None => {
                    zeros = vec![0u8; want];
                    &zeros
                }
            };
            let decoded = decode_compressed_cpu(&info, blocks, bw, bh)
                .ok_or_else(|| GlError::invalid_operation(format!("{cmd}: cannot decode this format")))?;
            let row_texels = bw * c.block_width as usize;
            let mut cur = vec![0f32; w * h * n];
            for y in 0..h {
                cur[y * w * n..(y + 1) * w * n].copy_from_slice(&decoded[y * row_texels * n..(y * row_texels + w) * n]);
            }
            for l in base + 1..=last {
                let (nw, nh) = ((w >> 1).max(1), (h >> 1).max(1));
                let mut next = vec![0f32; nw * nh * n];
                for y in 0..nh {
                    for x in 0..nw {
                        for k in 0..n {
                            let mut sum = 0.0f64;
                            for dy in 0..2 {
                                for dx in 0..2 {
                                    sum += f64::from(cur[((h - 1).min(y * 2 + dy) * w + (w - 1).min(x * 2 + dx)) * n + k]);
                                }
                            }
                            next[(y * nw + x) * n + k] = (sum / 4.0) as f32;
                        }
                    }
                }
                let blocks = encode_compressed(&info, &next, nw, nh, 1);
                let size = Extent3d { width: nw as u32, height: nh as u32, depth_or_array_layers: 1 };
                self.write_compressed(cmd, tex, l, Origin3d { x: 0, y: 0, z: layer }, size, &blocks)?;
                cur = next;
                w = nw;
                h = nh;
            }
        }
        Ok(())
    }
}
