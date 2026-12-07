//! `glTexImage{1,2,3}D`, `glTexSubImage*`, `glTextureSubImage*`: validation front ends over the storage and upload
//! modules (ports of `texImage` / `texSubImage` of `src/gl/textures/{storage,upload}.ts`).
//!
//! Each command runs in three steps so that nothing blocks while the share group is locked: validate (and
//! allocate storage) inside `with_texture`, fetch the client / unpack buffer bytes, upload inside `with_texture`.
//! Compatibility profile borders (`border == 1`) go through `border.rs`. Compressed internal formats with uncompressed
//! data are compressed on the CPU (`compressed.rs`).

use super::es;
use super::object::LevelInfo;
use super::storage::max_levels_for;
use super::upload::Region;
use super::{cube_face_index, is_cube_face, valid_target_for_dims, PixelSrc, TexRef};
use crate::context::Profile;
use crate::enums::*;
use crate::formats::{
    decoded_format_info, format_info, format_type_error, is_supported, is_integer_client_format, is_known_internal_format, is_legacy_internal_format, legacy_format_info,
    resolve_internal_format, resolve_legacy_internal_format, FormatInfo,
};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

fn err(code: GLenum, msg: String) -> GlError {
    GlError { code, message: msg.into() }
}

/// The generic compressed internal formats (stored uncompressed) and the base format each reports.
pub(crate) const GENERIC_COMPRESSED: [GLenum; 12] = [
    GL_COMPRESSED_RED,
    GL_COMPRESSED_RG,
    GL_COMPRESSED_RGB,
    GL_COMPRESSED_RGBA,
    GL_COMPRESSED_SRGB,
    GL_COMPRESSED_SRGB_ALPHA,
    0x84E9,
    0x84EA,
    0x84EB,
    0x84EC,
    0x8C4A,
    0x8C4B,
];

/// The base internal format `GL_TEXTURE_INTERNAL_FORMAT` reports for a generic compressed format.
pub(crate) fn generic_compressed_base(f: GLenum) -> Option<GLenum> {
    Some(match f {
        GL_COMPRESSED_RED => GL_RED,
        GL_COMPRESSED_RG => GL_RG,
        GL_COMPRESSED_RGB | GL_COMPRESSED_SRGB => GL_RGB,
        GL_COMPRESSED_RGBA | GL_COMPRESSED_SRGB_ALPHA => GL_RGBA,
        0x84E9 => GL_ALPHA,
        0x84EA | 0x8C4A => GL_LUMINANCE,
        0x84EB | 0x8C4B => GL_LUMINANCE_ALPHA,
        0x84EC => 0x8049,
        _ => return None,
    })
}

/// Redefining a level without data zeroes it (see `tex_image`) unless that needs more than this many client bytes.
const ZERO_FILL_MAX: usize = 256 << 20;

/// Unsized color formats of OpenGL ES (tables 8.3 and the luminance / alpha formats).
const ES_UNSIZED_COLOR: [GLenum; 7] = [GL_RGBA, GL_RGB, GL_RG, GL_RED, GL_ALPHA, 0x1909, 0x190A];

impl Context {
    /// Whether the unsized luminance / alpha formats (and, in the compatibility profile, every legacy format) exist.
    pub(crate) fn legacy_formats(&self) -> bool {
        self.is_compat() || self.is_native_es()
    }

    pub(crate) fn is_compat(&self) -> bool {
        self.attribs.profile == Profile::Compatibility
    }

    /// The format info of a sized internal format of this context (compatibility / ES: the legacy formats too).
    pub(crate) fn format_of(&self, internal: GLenum) -> Option<FormatInfo> {
        let features = self.adapter.features();
        format_info(internal, features).or_else(|| if self.legacy_formats() { legacy_format_info(internal, features, None) } else { None })
    }

    /// Known internal format (compatibility profile: legacy formats and component counts too).
    pub(crate) fn known_internal_format(&self, f: GLenum) -> bool {
        is_known_internal_format(f)
            || (self.is_compat() && (is_legacy_internal_format(f) || (1..=4).contains(&f) || generic_compressed_base(f).is_some()))
            || (self.is_native_es() && is_legacy_internal_format(f))
    }

    /// `glTexImage1D` / `2D` / `3D` (`dims` 1, 2, 3). `height` and `depth` are 1 where the command has no such
    /// argument. `internalformat` is the `GLint` argument reinterpreted. In the compatibility profile a change of the
    /// base level regenerates the mipmaps of a texture with `GL_GENERATE_MIPMAP`.
    #[allow(clippy::too_many_arguments)]
    pub fn tex_image(
        &mut self,
        dims: u32,
        target: GLenum,
        level: i32,
        internalformat: GLenum,
        width: i32,
        height: i32,
        depth: i32,
        border: i32,
        format: GLenum,
        type_: GLenum,
        src: PixelSrc<'_>,
    ) -> GlResult<()> {
        // ATI_envmap_bumpmap: DUDV_ATI / DU8DV8_ATI images (two signed components) are RG8_SNORM images.
        let (internalformat, format) = if self.is_compat() && dims == 2 {
            (if internalformat == 0x8779 || internalformat == 0x877a { GL_RG8_SNORM } else { internalformat }, if format == 0x8779 { GL_RG } else { format })
        } else {
            (internalformat, format)
        };
        // Compatibility profile images with a one-texel border: the interior is stored, the border kept aside.
        if border == 1 && self.is_compat() && !self.is_proxy_target(target) {
            self.tex_image_border(dims, target, level, internalformat, width, height, depth, format, type_, src)?;
        } else {
            self.tex_image_impl(dims, target, level, internalformat, width, height, depth, border, format, type_, src)?;
        }
        if self.compressed_auto_mipmaps(dims, target, level, internalformat, width, height, border, format, type_, src) {
            return Ok(());
        }
        self.legacy_level_changed(TexRef::Bound(target), level);
        Ok(())
    }

    /// `GL_GENERATE_MIPMAP` of a 2D texture compressed online (S3TC / RGTC): the levels are box-filtered on the CPU
    /// from the client image and compressed like the base level (the GPU cannot render into compressed formats);
    /// port of `compressedAutoMipmaps` of `src/gl/context-legacy.ts`. Whether the levels were generated.
    #[allow(clippy::too_many_arguments)]
    fn compressed_auto_mipmaps(&mut self, dims: u32, target: GLenum, level: i32, internalformat: GLenum, width: i32, height: i32, border: i32, format: GLenum, type_: GLenum, src: PixelSrc<'_>) -> bool {
        if !self.is_compat() || dims != 2 || target != GL_TEXTURE_2D || border != 0 || level < 0 || width <= 0 || height <= 0 {
            return false;
        }
        let PixelSrc::Client(data) = src else { return false };
        let on = self
            .with_texture(TexRef::Bound(target), "GL_GENERATE_MIPMAP", |_, tex| Ok(tex.params.generate_mipmap && tex.format.is_some_and(|f| f.compressed.is_some()) && tex.params.base_level == level))
            .unwrap_or(false);
        if !on {
            return false;
        }
        let need = self.unpack_image_size(width, height, 1, format, type_, 2);
        if need == 0 || data.len() < need {
            return false;
        }
        let saved = self.state.unpack;
        let mut store = saved;
        store.image_height = 0;
        store.skip_images = 0;
        let Ok(vals) = crate::formats::decode_client_pixels(data, width as u32, height as u32, format, type_, &store) else { return true };
        self.state.unpack = crate::state::PixelStore { alignment: 1, row_length: 0, skip_pixels: 0, skip_rows: 0, image_height: 0, skip_images: 0, swap_bytes: false, ..saved };
        let (mut w, mut h) = (width as usize, height as usize);
        let mut cur: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let mut l = level + 1;
        while w > 1 || h > 1 {
            let (nw, nh) = ((w >> 1).max(1), (h >> 1).max(1));
            let mut next = vec![0f32; nw * nh * 4];
            for y in 0..nh {
                for x in 0..nw {
                    for c in 0..4 {
                        let mut sum = 0f32;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let (sx, sy) = ((x * 2 + dx).min(w - 1), (y * 2 + dy).min(h - 1));
                                sum += cur[(sy * w + sx) * 4 + c];
                            }
                        }
                        next[(y * nw + x) * 4 + c] = sum / 4.0;
                    }
                }
            }
            let bytes: Vec<u8> = next.iter().flat_map(|f| f.to_le_bytes()).collect();
            let _ = self.tex_image_impl(2, target, l, internalformat, nw as i32, nh as i32, 1, 0, GL_RGBA, GL_FLOAT, PixelSrc::Client(&bytes));
            cur = next;
            w = nw;
            h = nh;
            l += 1;
        }
        self.state.unpack = saved;
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn tex_image_impl(
        &mut self,
        dims: u32,
        target: GLenum,
        level: i32,
        internalformat: GLenum,
        width: i32,
        height: i32,
        depth: i32,
        border: i32,
        format: GLenum,
        type_: GLenum,
        src: PixelSrc<'_>,
    ) -> GlResult<()> {
        let cmd = ["", "glTexImage1D", "glTexImage2D", "glTexImage3D"][dims as usize];
        if self.is_proxy_target(target) {
            return self.proxy_tex_image(dims, target, level, internalformat, (width, height, if dims == 3 { depth } else { 1 }), border, format, type_);
        }
        // Compatibility profile images may have a one-texel border (`border.rs`).
        if border == 1 && self.is_compat() {
            return self.tex_image_border(dims, target, level, internalformat, width, height, depth, format, type_, src);
        }
        if border != 0 {
            return Err(GlError::invalid_value(format!("{cmd}: border must be 0")));
        }
        let (es, native_es) = (self.is_es(), self.is_native_es());
        if !valid_target_for_dims(target, dims) || (native_es && matches!(target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_RECTANGLE)) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        if native_es {
            // OpenGL ES 3.2 section 8.4.2: only the combinations of tables 8.2 / 8.3 (errors after the size checks).
            match es::tex_image_error(internalformat, format, type_) {
                0 => {}
                GL_INVALID_ENUM => {
                    return Err(GlError::invalid_enum(format!("{cmd}: invalid format 0x{format:X} or type 0x{type_:X}")))
                }
                GL_INVALID_VALUE => return Err(GlError::invalid_value(format!("{cmd}: invalid internal format 0x{internalformat:X}"))),
                _ => {
                    self.check_image_size(cmd, target, level, width, height, if dims == 3 { depth } else { 1 })?;
                    return Err(GlError::invalid_operation(format!("{cmd}: invalid internalformat / format / type combination")));
                }
            }
        }
        // EXT_texture_format_BGRA8888 (validated above): RGBA8 storage, the level remembers it was BGRA.
        let bgra = native_es && es::bgra_storage(internalformat).is_some();
        let internalformat = if bgra { GL_RGBA8 } else { internalformat };
        // OES_texture_half_float's HALF_FLOAT_OES (validated above against the unsized formats): HALF_FLOAT data.
        let type_ = if native_es && type_ == es::HALF_FLOAT_OES { GL_HALF_FLOAT } else { type_ };
        let ft_err = format_type_error(format, type_, self.legacy_formats(), !es);
        if ft_err == GL_INVALID_ENUM {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid format 0x{format:X} or type 0x{type_:X}")));
        }
        let (depth_arg, level_u) = (if dims == 3 { depth } else { 1 }, level);
        // (Read before the share group is locked.)
        let unpack_mapped = self.unpack_buffer_mapped();
        let mut reuse = None;
        self.with_texture(TexRef::Bound(target), cmd, |ctx, tex| {
            let requested = internalformat;
            let mut internalformat = internalformat;
            if ctx.legacy_formats() && ctx.known_internal_format(internalformat) {
                internalformat = resolve_legacy_internal_format(internalformat, type_);
            }
            if !ctx.known_internal_format(internalformat) {
                return Err(GlError::invalid_value(format!("{cmd}: invalid internal format 0x{internalformat:X}")));
            }
            ctx.check_image_size(cmd, target, level_u, width, height, depth_arg)?;
            if tex.immutable {
                return Err(GlError::invalid_operation(format!("{cmd}: texture has immutable storage")));
            }
            if ctx.texture_bindless_locked(tex.name) {
                return Err(GlError::invalid_operation(format!("{cmd}: a bindless handle references the texture")));
            }
            if ft_err != 0 {
                return Err(err(ft_err, format!("{cmd}: format and type do not match")));
            }
            // Desktop GL: unsized color formats get normalized storage also for float client data; ES keeps float
            // storage for float data (OES_texture_float). Likewise unsized DEPTH_COMPONENT with float data is 24-bit.
            let ci = ctx.is_compat() && format == GL_COLOR_INDEX;
            let unorm_float = !es
                && matches!(type_, GL_FLOAT | GL_HALF_FLOAT)
                && matches!(internalformat, GL_RED | GL_RG | GL_RGB | GL_RGBA);
            let unorm_depth = !es && internalformat == GL_DEPTH_COMPONENT && type_ == GL_FLOAT;
            let sized = if ctx.legacy_formats() && is_legacy_internal_format(internalformat) {
                internalformat
            } else if unorm_depth && format == GL_DEPTH_COMPONENT {
                GL_DEPTH_COMPONENT24
            } else {
                resolve_internal_format(
                    internalformat,
                    if ci { GL_RGBA } else { format },
                    if ci || unorm_float { GL_UNSIGNED_BYTE } else { type_ },
                )
            };
            let info = if sized != 0 { ctx.format_of(sized) } else { None };
            let Some(info) = info else {
                return Err(GlError::invalid_operation(format!(
                    "{cmd}: internal format 0x{internalformat:X} is incompatible with format 0x{format:X} / type 0x{type_:X}"
                )));
            };
            if info.compressed.is_some() {
                // A specific compressed format with uncompressed data: compressed on the CPU where a codec exists (RGTC,
                // S3TC, BPTC, FXT1); desktop GL reports the others as INVALID_OPERATION (as Mesa).
                if decoded_format_info(&info).is_none() || !is_supported(&info, ctx.adapter.features()) {
                    return Err(err(
                        if es { GL_INVALID_ENUM } else { GL_INVALID_OPERATION },
                        format!("{cmd}: internal format 0x{internalformat:X} cannot be compressed online"),
                    ));
                }
                // GL 4.6 8.5 / 8.7: no 1D or rectangle compressed images; 3D ones only of the formats compressed as
                // slices of 2D images (BPTC; the EAC, ETC2 and RGTC formats are 2D / 2D array / cube images only).
                if matches!(target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_RECTANGLE) || (target == GL_TEXTURE_3D && !super::compressed::supports_3d(&info, ctx.adapter.features())) {
                    return Err(GlError::invalid_operation(format!("{cmd}: compressed internal format not allowed for this target")));
                }
            }
            let info = if target == GL_TEXTURE_3D && info.compressed.is_some() { super::compressed::info_for_3d(&info, ctx.adapter.features()) } else { info };
            check_format_class(cmd, &info, format)?;
            if (info.depth || info.stencil) && target == GL_TEXTURE_3D {
                return Err(GlError::invalid_operation(format!("{cmd}: depth/stencil formats are not allowed for 3D textures")));
            }
            let (mut w, mut h, d) = (width as u32, height as u32, depth as u32);
            // Compatibility pixel transfer: a convolution may shrink the image (`compat/cpu_pixel_transfer.rs`).
            if w > 0 && h > 0 && dims != 3 {
                let (tw, th) = ctx.transferred_image_size(format, type_, dims, w, if dims == 1 { 1 } else { h }, &info);
                w = tw;
                if dims == 2 {
                    h = th;
                }
            }
            let (level, face) = (level_u as u32, cube_face_index(target));
            let mut li = LevelInfo::new(w, if dims == 1 { 1 } else { h }, if dims == 3 { d } else { 1 }, sized);
            if is_cube_face(target) {
                tex.cube_faces.insert(level * 6 + face, li);
            }
            if w == 0 || (dims >= 2 && h == 0) || (dims == 3 && d == 0) {
                tex.set_level_info(level, li);
                return Ok(());
            }
            // A mapped pixel unpack buffer is reported before the level is re-specified (GL 4.6 8.4.4).
            if unpack_mapped {
                return Err(GlError::invalid_operation(format!("{cmd}: the pixel unpack buffer is mapped")));
            }
            ctx.orphan_egl_image(tex, target, level);
            let had_storage = tex.gpu;
            // A level past the mipmap chain of a defined base level is never sampled while the base level stays:
            // only its specification is kept (instead of rebuilding the storage around it).
            let base = tex.params.base_level.max(0) as u32;
            let past_chain = tex.gpu.is_some()
                && tex.format.is_some_and(|f| f.gpu == info.gpu)
                && tex.view_of.is_none()
                && tex.samples <= 1
                && level >= tex.levels
                && level > base
                && tex.level_info(base).is_some_and(|b| {
                    b.width > 0 && level - base >= max_levels_for(tex.target, b.width, b.height, b.depth)
                });
            if past_chain {
                tex.orphan_levels.insert(level, li);
                return Ok(());
            }
            ctx.ensure_level(tex, level, &info, w, if dims == 1 { 1 } else { h }, if dims == 3 { d } else { 1 }, false)?;
            if GENERIC_COMPRESSED.contains(&requested) {
                li.generic_compressed = Some(requested);
            }
            li.es_unsized_float = native_es && matches!(type_, GL_FLOAT | GL_UNSIGNED_INT_2_10_10_10_REV) && ES_UNSIZED_COLOR.contains(&requested);
            li.es_bgra = bgra;
            tex.set_level_info(level, li);
            reuse = Some(had_storage.is_some() && had_storage == tex.gpu);
            Ok(())
        })?;
        let Some(reuse) = reuse else { return Ok(()) };
        let (w, h, d) = (width, if dims == 1 { 1 } else { height }, if dims == 3 { depth } else { 1 });
        let region = Region { target, level: level as u32, x: 0, y: 0, z: 0, w: w as u32, h: h as u32, d: d as u32, dims };
        // Pixels a GPU-written unpack buffer holds are copied on the GPU (reading them would block).
        if let (PixelSrc::Offset(o), Some(b)) = (src, self.unpack_gpu_only()) {
            if self.with_texture(TexRef::Bound(target), cmd, |ctx, tex| ctx.upload_from_gpu_buffer(tex, &region, format, type_, o, b, cmd))? {
                return Ok(());
            }
        }
        let need = self.unpack_image_size(w, height, depth, format, type_, dims);
        let data = self.unpack_bytes(src, need, type_, cmd)?;
        // Redefining a level without data: stale texels of the previous image would leak through (WebGL requires
        // zeros); new storage starts zeroed already.
        let data = match data {
            Some(d) => Some(d),
            None if reuse && !self.has_unpack_buffer() && need <= ZERO_FILL_MAX => Some(std::borrow::Cow::Owned(vec![0u8; need])),
            None => None,
        };
        let Some(data) = data else { return Ok(()) };
        self.with_texture(TexRef::Bound(target), cmd, |ctx, tex| ctx.upload_texels(tex, &region, format, type_, &data, cmd))
    }

    /// `glTexSubImage1D` / `2D` / `3D` and `glTextureSubImage1D` / `2D` / `3D` (`dims` 1, 2, 3; for the DSA forms
    /// `r` is `TexRef::Named`, and `target` the face / texture target: pass 0 to use the texture's own).
    #[allow(clippy::too_many_arguments)]
    pub fn tex_sub_image(
        &mut self,
        dims: u32,
        r: TexRef,
        level: i32,
        off: (i32, i32, i32),
        size: (i32, i32, i32),
        format: GLenum,
        type_: GLenum,
        src: PixelSrc<'_>,
    ) -> GlResult<()> {
        let before = self.texture_shape(r);
        let res = self.tex_sub_image_impl(dims, r, level, off, size, format, type_, src);
        if res.is_ok() {
            self.legacy_level_changed(r, level);
        }
        self.texel_write_done(r, before);
        res
    }

    /// What the draw templates depend on of a texture whose texels a command writes (`glTexSubImage*`, which the
    /// dispatcher classifies as leaving the templates valid): its storage and the objects around it. Texels are
    /// read by the GPU, not by the plans.
    pub(crate) fn texture_shape(&mut self, r: TexRef) -> Option<TextureShape> {
        self.with_texture(r, "", |_, t| {
            Ok(TextureShape {
                gpu: t.gpu,
                generation: t.generation,
                size: [t.width, t.height, t.depth, t.levels, t.samples],
                format: t.format.map(|f| f.gpu),
                parts: [t.level_info.len(), t.cube_faces.len(), t.orphan_levels.len(), t.loose_levels.len()],
                flags: [t.alias.is_some(), t.sparse.is_some(), t.sparse_root.is_some(), t.border_store.is_some(), t.slice_mirror.is_some(), t.view_of.is_some()],
                params: t.params_id,
            })
        })
        .ok()
    }

    /// After a texel write of `r` (its shape `before`): a change of the storage moves the templates' generation.
    pub(crate) fn texel_write_done(&mut self, r: TexRef, before: Option<TextureShape>) {
        if self.texture_shape(r) != before {
            crate::planlog::internal_move("texture storage change");
            self.move_template_gen();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn tex_sub_image_impl(
        &mut self,
        dims: u32,
        r: TexRef,
        level: i32,
        (x, y, z): (i32, i32, i32),
        (w, h, d): (i32, i32, i32),
        format: GLenum,
        type_: GLenum,
        src: PixelSrc<'_>,
    ) -> GlResult<()> {
        let dsa = matches!(r, TexRef::Named(_));
        let cmd = match (dsa, dims) {
            (false, 1) => "glTexSubImage1D",
            (false, 2) => "glTexSubImage2D",
            (false, _) => "glTexSubImage3D",
            (true, 1) => "glTextureSubImage1D",
            (true, 2) => "glTextureSubImage2D",
            (true, _) => "glTextureSubImage3D",
        };
        if let TexRef::Bound(target) = r {
            if !valid_target_for_dims(target, dims) {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
            }
        }
        let (h, d) = (if dims == 1 { 1 } else { h }, if dims == 3 { d } else { 1 });
        // glTextureSubImage3D on a cube map addresses faces as layers: one 2D upload per face.
        if dsa && dims == 3 {
            // (The faces must be cube complete: GL 4.6 8.6, INVALID_OPERATION.)
            let cube = self.with_texture(r, cmd, |_, t| {
                let cube = t.target == GL_TEXTURE_CUBE_MAP;
                if cube && level >= 0 && !super::get::cube_level_complete(t, level as u32) {
                    return Err(GlError::invalid_operation(format!("{cmd}: the cube map is not cube complete")));
                }
                Ok(cube)
            })?;
            if cube {
                return self.tex_sub_image_cube_faces(r, level, (x, y, z), (w, h, d), format, type_, src, cmd);
            }
        }
        let mut plan = None;
        let r_target = if let TexRef::Bound(t) = r { t } else { 0 };
        self.with_texture(r, cmd, |ctx, tex| {
            let target = if dsa { tex.target } else { r_target };
            if dsa {
                let ok = match dims {
                    1 => tex.target == GL_TEXTURE_1D,
                    2 => matches!(tex.target, GL_TEXTURE_2D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_RECTANGLE),
                    _ => matches!(tex.target, GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY),
                };
                if !ok {
                    return Err(GlError::invalid_operation(format!("{cmd}: the texture's target does not match the command")));
                }
            }
            let proxy = if level > 0 { ctx.orphan_proxy(tex, level as u32) } else { None };
            plan = Some(match proxy {
                Some(mut p) => ctx.validate_sub_image(cmd, &mut p, target, dims, 0, (x, y, z), (w, h, d), format, type_)?,
                None => ctx.validate_sub_image(cmd, tex, target, dims, level, (x, y, z), (w, h, d), format, type_)?,
            });
            Ok(())
        })?;
        let Some(Some(region)) = plan else { return Ok(()) };
        // (Validated as OES_texture_half_float's type above; the data is HALF_FLOAT data.)
        let type_ = if self.is_native_es() && type_ == es::HALF_FLOAT_OES { GL_HALF_FLOAT } else { type_ };
        if let (PixelSrc::Offset(o), Some(b)) = (src, self.unpack_gpu_only()) {
            let gpu_done = self.with_texture(r, cmd, |ctx, tex| {
                if level > 0 && ctx.orphan_proxy(tex, level as u32).is_some() {
                    return Ok(false);
                }
                ctx.upload_from_gpu_buffer(tex, &region, format, type_, o, b, cmd)
            })?;
            if gpu_done {
                return Ok(());
            }
        }
        let need = self.unpack_image_size(region.w as i32, region.h as i32, region.d as i32, format, type_, dims);
        let Some(data) = self.unpack_bytes(src, need, type_, cmd)? else { return Ok(()) };
        self.with_texture(r, cmd, |ctx, tex| {
            let proxy = if level > 0 { ctx.orphan_proxy(tex, level as u32) } else { None };
            match proxy {
                // An orphan level is written in its loose texture.
                Some(mut p) => ctx.upload_texels(&mut p, &region, format, type_, &data, cmd),
                None => ctx.upload_texels(tex, &region, format, type_, &data, cmd),
            }
        })
    }

    /// `glTextureSubImage3D` of a cube map: faces `z .. z + d` one by one.
    #[allow(clippy::too_many_arguments)]
    fn tex_sub_image_cube_faces(
        &mut self,
        r: TexRef,
        level: i32,
        (x, y, z): (i32, i32, i32),
        (w, h, d): (i32, i32, i32),
        format: GLenum,
        type_: GLenum,
        src: PixelSrc<'_>,
        cmd: &str,
    ) -> GlResult<()> {
        // The unpack layout of 3D data: images are `image_stride` apart (GL 4.6 8.4.4.1).
        let store = self.state.unpack;
        let px = crate::formats::client_pixel_size(format, type_);
        let stride = crate::formats::compute_layout(w.max(0) as u32, h.max(0) as u32, px, &store).map_or(0, |l| l.image_stride as usize);
        let skip_images = store.skip_images.max(0) as usize;
        for f in 0..d.max(0) {
            let face = GL_TEXTURE_CUBE_MAP_POSITIVE_X + (z + f) as u32;
            if (z + f) < 0 || (z + f) >= 6 {
                return Err(GlError::invalid_value(format!("{cmd}: region out of bounds")));
            }
            let off = (skip_images + f as usize) * stride;
            let sub = match src {
                PixelSrc::None => PixelSrc::None,
                PixelSrc::Offset(o) => PixelSrc::Offset(o + off as u64),
                PixelSrc::Client(s) => PixelSrc::Client(s.get(off..).unwrap_or(&[])),
            };
            // Per-face uploads ignore SKIP_IMAGES (already applied above).
            let saved = self.state.unpack;
            self.state.unpack.skip_images = 0;
            let res = self.tex_sub_image_face(r, face, level, (x, y), (w, h), format, type_, sub, cmd);
            self.state.unpack = saved;
            res?;
        }
        Ok(())
    }

    /// One 2D upload to a cube face of a named texture.
    #[allow(clippy::too_many_arguments)]
    fn tex_sub_image_face(
        &mut self,
        r: TexRef,
        face: GLenum,
        level: i32,
        (x, y): (i32, i32),
        (w, h): (i32, i32),
        format: GLenum,
        type_: GLenum,
        src: PixelSrc<'_>,
        cmd: &str,
    ) -> GlResult<()> {
        let mut plan = None;
        self.with_texture(r, cmd, |ctx, tex| {
            plan = Some(ctx.validate_sub_image(cmd, tex, face, 2, level, (x, y, 0), (w, h, 1), format, type_)?);
            Ok(())
        })?;
        let Some(Some(region)) = plan else { return Ok(()) };
        let type_ = if self.is_native_es() && type_ == es::HALF_FLOAT_OES { GL_HALF_FLOAT } else { type_ };
        // Pixels a GPU-written unpack buffer holds are copied on the GPU (reading them would block).
        if let (PixelSrc::Offset(o), Some(b)) = (src, self.unpack_gpu_only()) {
            if self.with_texture(r, cmd, |ctx, tex| ctx.upload_from_gpu_buffer(tex, &region, format, type_, o, b, cmd))? {
                return Ok(());
            }
        }
        let need = self.unpack_image_size(w, h, 1, format, type_, 2);
        let Some(data) = self.unpack_bytes(src, need, type_, cmd)? else { return Ok(()) };
        self.with_texture(r, cmd, |ctx, tex| ctx.upload_texels(tex, &region, format, type_, &data, cmd))
    }

    /// The checks of a sub-image upload (GL 4.6 8.6); returns the region to upload (`None`: nothing to do).
    #[allow(clippy::too_many_arguments)]
    fn validate_sub_image(
        &mut self,
        cmd: &str,
        tex: &mut super::Texture,
        target: GLenum,
        dims: u32,
        level: i32,
        (x, y, z): (i32, i32, i32),
        (w, h, d): (i32, i32, i32),
        format: GLenum,
        type_: GLenum,
    ) -> GlResult<Option<Region>> {
        let (es, native_es) = (self.is_es(), self.is_native_es());
        let type_ = if native_es && type_ == es::HALF_FLOAT_OES { GL_HALF_FLOAT } else { type_ };
        if native_es && (!es::client_format_ok(format) || !es::client_type_ok(type_)) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid format 0x{format:X} or type 0x{type_:X}")));
        }
        let ft_err = format_type_error(format, type_, self.legacy_formats(), !es);
        if ft_err == GL_INVALID_ENUM {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid format 0x{format:X} or type 0x{type_:X}")));
        }
        if level < 0 || level as u32 > self.max_level_index(target) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid level")));
        }
        if es && (w < 0 || h < 0 || d < 0 || x < 0 || y < 0 || z < 0) {
            return Err(GlError::invalid_value(format!("{cmd}: negative offset or size")));
        }
        if ft_err != 0 {
            return Err(err(ft_err, format!("{cmd}: format and type do not match")));
        }
        let level = level as u32;
        // A level specified with a zero size (no storage): any non-empty region exceeds it (GL 4.6 / ES 3.2 8.7).
        if !tex.immutable {
            if let Some(zl) = tex.level_info(level) {
                if zl.width == 0 || (dims >= 2 && zl.height == 0) || (dims == 3 && zl.depth == 0) {
                    if w > 0 && h > 0 && d > 0 {
                        return Err(GlError::invalid_value(format!("{cmd}: region exceeds the (empty) texture level")));
                    }
                    return Ok(None);
                }
            }
        }
        let Some(info) = tex.format.filter(|_| tex.gpu.is_some()) else {
            // GLES reports an undefined level as an invalid image size. This is
            // observable after a rejected compressed image specification.
            return Err(if native_es {
                GlError::invalid_value(format!("{cmd}: texture level has no storage"))
            } else {
                GlError::invalid_operation(format!("{cmd}: texture has no storage"))
            });
        };
        if level >= tex.levels || (!tex.immutable && tex.level_info(level).is_none()) {
            return Err(GlError::invalid_operation(format!("{cmd}: level {level} is not defined")));
        }
        if native_es {
            // EXT_texture_format_BGRA8888: BGRA data goes to BGRA levels and only there (format must match the level).
            let lvl_bgra = tex.level_info(level).is_some_and(|l| l.es_bgra);
            let lf = tex.level_info(level).map_or(info.internal, |l| l.internal_format);
            let ok = if lvl_bgra || format == GL_BGRA_EXT {
                lvl_bgra && format == GL_BGRA_EXT && type_ == GL_UNSIGNED_BYTE
            } else {
                es::tex_sub_image_ok(es::legacy_sized(lf), format, type_) != Some(false)
            };
            if !ok {
                return Err(GlError::invalid_operation(format!("{cmd}: format / type invalid for the texture's internal format")));
            }
        }
        check_format_class(cmd, &info, format)?;
        if x < 0 || y < 0 || z < 0 || w < 0 || h < 0 || d < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative offset or size")));
        }
        let (x, y, z, w, h, d) = (x as u32, y as u32, z as u32, w as u32, h as u32, d as u32);
        let ext = tex.gpu_extent(level);
        let lw = ext.width;
        let lh = if tex.target == GL_TEXTURE_1D_ARRAY { tex.depth } else { ext.height };
        let ld = if tex.target == GL_TEXTURE_3D { ext.depth_or_array_layers } else { tex.depth };
        if x + w > lw || (dims >= 2 && y + h > lh) || (dims == 3 && z + d > ld) {
            return Err(GlError::invalid_value(format!("{cmd}: region out of bounds")));
        }
        if info.compressed.is_some() {
            if decoded_format_info(&info).is_none() {
                return Err(if native_es {
                    GlError::invalid_value(format!("{cmd}: invalid format for compressed texture"))
                } else {
                    GlError::invalid_operation(format!("{cmd}: cannot compress into this format"))
                });
            }
            if !compressed_sub_region_ok(&info, native_es, (x, y), (w, h), (lw, lh)) {
                return Err(GlError::invalid_operation(format!("{cmd}: compressed texture regions must be block aligned")));
            }
        }
        if w == 0 || h == 0 || d == 0 {
            return Ok(None);
        }
        Ok(Some(Region { target, level, x, y, z, w, h, d, dims }))
    }
}

/// The compressed formats of table 8.22 (RGTC, BPTC, ETC2 / EAC): "specific" formats whose images are edited along
/// 4x4 block boundaries, and that `glCopyTex*Image*` may write (except ETC2 / EAC, which are not copyable).
pub(crate) fn is_table_8_22_compressed(internal: GLenum) -> bool {
    matches!(internal, 0x8DBB..=0x8DBE | 0x8E8C..=0x8E8F | 0x9270..=0x9279)
}

/// Whether a `Tex*SubImage*` / `CopyTex*SubImage*` region `(x, y)` + `(w, h)` of a compressed image of size
/// `(lw, lh)` is allowed (GL 4.6 8.6, else INVALID_OPERATION): offsets on block boundaries, and a size that is not a
/// whole number of blocks only where the region ends at the image edge. For the formats of table 8.22 (desktop GL)
/// the partial size is an error only when, in addition, the offset is not the origin.
pub(crate) fn compressed_sub_region_ok(info: &FormatInfo, native_es: bool, (x, y): (u32, u32), (w, h): (u32, u32), (lw, lh): (u32, u32)) -> bool {
    let Some(c) = info.compressed else { return true };
    if x % c.block_width != 0 || y % c.block_height != 0 {
        return false;
    }
    let at_origin = !native_es && is_table_8_22_compressed(info.internal) && x == 0 && y == 0;
    let w_ok = w % c.block_width == 0 || x + w == lw || at_origin;
    let h_ok = h % c.block_height == 0 || y + h == lh || at_origin;
    w_ok && h_ok
}

/// The format / internal-format class checks shared by image specification and sub-image uploads (GL 4.6 8.5):
/// integer formats need `*_INTEGER` client formats and vice versa, depth / stencil formats depth / stencil data.
fn check_format_class(cmd: &str, info: &FormatInfo, format: GLenum) -> GlResult<()> {
    let int_internal = matches!(info.kind, crate::formats::ComponentKind::Sint | crate::formats::ComponentKind::Uint);
    if !info.depth && !info.stencil && int_internal != is_integer_client_format(format) {
        return Err(GlError::invalid_operation(format!("{cmd}: integer internal formats require an *_INTEGER format and vice versa")));
    }
    let ds_format = matches!(format, GL_DEPTH_COMPONENT | GL_DEPTH_STENCIL | GL_STENCIL_INDEX);
    if (info.depth || info.stencil) != ds_format {
        return Err(GlError::invalid_operation(format!("{cmd}: depth/stencil formats require a depth/stencil format and vice versa")));
    }
    // STENCIL_INDEX data only for STENCIL_INDEX textures; depth textures take depth (/ stencil) data.
    if ds_format && (format == GL_STENCIL_INDEX) != (info.stencil && !info.depth) {
        return Err(GlError::invalid_operation(format!("{cmd}: STENCIL_INDEX data requires a STENCIL_INDEX internal format and vice versa")));
    }
    Ok(())
}

/// See [`Context::texture_shape`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct TextureShape {
    gpu: Option<gpu::TextureId>,
    generation: u64,
    size: [u32; 5],
    format: Option<gpu::TextureFormat>,
    parts: [usize; 4],
    flags: [bool; 6],
    params: u32,
}
