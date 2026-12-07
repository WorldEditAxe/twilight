//! `glClearTexImage`, `glClearTexSubImage` (ARB_clear_texture, `src/gl/textures/clear-tex.ts`) and the validation
//! of `glInvalidateTexImage` / `glInvalidateTexSubImage` (GL 4.6 8.20: a hint, the texels stay).
//!
//! The clear converts one client texel to the GPU texel format, replicates it over the region and uploads it (every
//! format, including the depth / stencil detours); a render-pass clear for whole levels is a possible
//! optimization. Multisample textures (color, depth, stencil) are cleared in every sample of their emulated
//! storage (`ms_clear.rs`).

use gpu::{Extent3d, Origin3d};

use super::object::Texture;
use super::upload::format_error;
use super::TexRef;
use crate::enums::*;
use crate::formats::{
    client_pixel_size, convert_upload, extract_stencil_upload, format_type_error, is_integer_client_format, ComponentKind,
};
use crate::state::PixelStore;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// An offset and a size, each `(x, y, z)`.
type Box3 = ((i32, i32, i32), (i32, i32, i32));

impl Context {
    /// `glClearTexImage`: clears the whole image of `level`. `data` holds one texel in `(format, type)` (`None`:
    /// zeros).
    pub fn clear_tex_image(&mut self, texture: u32, level: i32, format: GLenum, type_: GLenum, data: Option<&[u8]>) -> GlResult<()> {
        self.clear_tex("glClearTexImage", texture, level, None, format, type_, data)
    }

    /// `glClearTexSubImage`.
    #[allow(clippy::too_many_arguments)]
    pub fn clear_tex_sub_image(
        &mut self,
        texture: u32,
        level: i32,
        (x, y, z): (i32, i32, i32),
        (w, h, d): (i32, i32, i32),
        format: GLenum,
        type_: GLenum,
        data: Option<&[u8]>,
    ) -> GlResult<()> {
        self.clear_tex("glClearTexSubImage", texture, level, Some(((x, y, z), (w, h, d))), format, type_, data)
    }

    #[allow(clippy::too_many_arguments)]
    fn clear_tex(
        &mut self,
        cmd: &str,
        texture: u32,
        level: i32,
        region: Option<Box3>,
        format: GLenum,
        type_: GLenum,
        data: Option<&[u8]>,
    ) -> GlResult<()> {
        let (compat, es) = (self.is_compat(), self.is_es());
        // A view of natively multisampled storage clears the converted (emulated) root: the share group's lock is
        // held while the texture is in hand, so convert first.
        self.emulate_if_native_ms(texture);
        self.with_texture(TexRef::Named(texture), cmd, |ctx, tex| {
            if tex.target == GL_TEXTURE_BUFFER {
                return Err(GlError::invalid_operation(format!("{cmd}: buffer textures cannot be cleared")));
            }
            let ft_err = format_type_error(format, type_, compat, !es);
            if ft_err != 0 {
                return Err(GlError { code: ft_err, message: format!("{cmd}: invalid format/type").into() });
            }
            if level < 0 {
                return Err(GlError::invalid_value(format!("{cmd}: negative level")));
            }
            let level = level as u32;
            let defined = if tex.immutable {
                level < tex.view_of.map_or(tex.immutable_levels, |v| v.num_levels)
            } else {
                tex.level_info(level).is_some_and(|l| l.width > 0)
            };
            let (Some(info), Some(_)) = (tex.format, tex.gpu) else {
                return Err(GlError::invalid_operation(format!("{cmd}: level {level} is not defined")));
            };
            if !defined || level >= tex.levels {
                return Err(GlError::invalid_operation(format!("{cmd}: level {level} is not defined")));
            }
            if info.compressed.is_some() || tex.level_info(level).is_some_and(|l| l.generic_compressed.is_some()) {
                return Err(GlError::invalid_operation(format!("{cmd}: compressed textures cannot be cleared")));
            }
            let ds_format = matches!(format, GL_DEPTH_COMPONENT | GL_STENCIL_INDEX | GL_DEPTH_STENCIL);
            let mismatch = if info.depth && info.stencil {
                format != GL_DEPTH_STENCIL
            } else if info.depth {
                format != GL_DEPTH_COMPONENT
            } else if info.stencil {
                format != GL_STENCIL_INDEX
            } else {
                ds_format
            };
            if mismatch {
                return Err(GlError::invalid_operation(format!("{cmd}: format does not match the texture's base format")));
            }
            if !ds_format && matches!(info.kind, ComponentKind::Sint | ComponentKind::Uint) != is_integer_client_format(format) {
                return Err(GlError::invalid_operation(format!("{cmd}: integer textures need *_INTEGER formats and vice versa")));
            }
            let tt = tex.target;
            let ext = tex.gpu_extent(level);
            let lw = ext.width;
            let lh = match tt {
                GL_TEXTURE_1D => 1,
                GL_TEXTURE_1D_ARRAY => tex.depth,
                _ => ext.height,
            };
            let ld = match tt {
                GL_TEXTURE_3D => ext.depth_or_array_layers,
                GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY => 1,
                _ => tex.depth.max(1),
            };
            let ((x, y, z), (w, h, d)) = match region {
                None => ((0, 0, 0), (lw as i32, lh as i32, ld as i32)),
                Some(r) => r,
            };
            if w < 0 || h < 0 || d < 0 {
                return Err(GlError::invalid_value(format!("{cmd}: negative size")));
            }
            if x < 0 || y < 0 || z < 0 || i64::from(x) + i64::from(w) > i64::from(lw) || i64::from(y) + i64::from(h) > i64::from(lh) || i64::from(z) + i64::from(d) > i64::from(ld) {
                return Err(GlError::invalid_operation(format!("{cmd}: region exceeds the image")));
            }
            if w == 0 || h == 0 || d == 0 {
                return Ok(());
            }
            let (x, y, z, w, h, d) = (x as u32, y as u32, z as u32, w as u32, h as u32, d as u32);
            let (origin, size) = if tt == GL_TEXTURE_1D_ARRAY {
                (Origin3d { x, y: 0, z: y }, Extent3d { width: w, height: 1, depth_or_array_layers: h })
            } else {
                (Origin3d { x, y, z }, Extent3d { width: w, height: h, depth_or_array_layers: d })
            };
            let px = client_pixel_size(format, type_) as usize;
            let zeros;
            let src: &[u8] = match data {
                Some(s) if s.len() >= px => &s[..px],
                Some(_) => return Err(GlError::invalid_operation(format!("{cmd}: not enough texel data"))),
                None => {
                    zeros = vec![0u8; px];
                    &zeros
                }
            };
            let store = PixelStore { alignment: 1, ..PixelStore::default() };
            let texel = convert_upload(src, 1, 1, 1, format, type_, &store, &info, ctx.is_es()).map_err(|e| format_error(cmd, e))?;
            let n = size.width as usize * size.height as usize * size.depth_or_array_layers as usize;
            let plane: Vec<u8> = texel.iter().copied().cycle().take(n * texel.len()).collect();
            let stencil = if info.depth && info.stencil && !info.copy_dst {
                let s = extract_stencil_upload(src, 1, 1, 1, format, type_, &store).map_err(|e| format_error(cmd, e))?;
                Some(vec![s.first().copied().unwrap_or(0); n])
            } else {
                None
            };
            if tex.samples > 1 {
                return ctx.clear_ms(tex, origin, size, &plane, stencil.as_deref(), cmd);
            }
            ctx.write_texels(tex, level, origin, size, &plane, stencil.as_deref(), cmd)
        })
    }

    /// `glInvalidateTexImage`.
    pub fn invalidate_tex_image(&mut self, texture: u32, level: i32) -> GlResult<()> {
        self.invalidate_texture("glInvalidateTexImage", texture, level, None)
    }

    /// `glInvalidateTexSubImage`.
    #[allow(clippy::too_many_arguments)]
    pub fn invalidate_tex_sub_image(&mut self, texture: u32, level: i32, (x, y, z): (i32, i32, i32), (w, h, d): (i32, i32, i32)) -> GlResult<()> {
        self.invalidate_texture("glInvalidateTexSubImage", texture, level, Some([x, y, z, w, h, d]))
    }

    /// The GL 4.6 8.20 errors of the invalidate commands.
    fn invalidate_texture(&mut self, cmd: &str, texture: u32, level: i32, region: Option<[i32; 6]>) -> GlResult<()> {
        let max_index = |c: &Context, t: &Texture| c.max_level_index(t.target);
        let share = self.share_ref();
        let t = share.lock();
        let Some(tex) = t.textures.get(texture).filter(|_| texture != 0) else {
            return Err(GlError::invalid_operation(format!("{cmd}: {texture} is not a texture object")));
        };
        let single = matches!(tex.target, GL_TEXTURE_RECTANGLE | GL_TEXTURE_BUFFER | GL_TEXTURE_2D_MULTISAMPLE | GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
        if level < 0 || (single && level != 0) || (!single && tex.target != 0 && level as u32 > max_index(self, tex)) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid level")));
        }
        let Some([x, y, z, w, h, d]) = region else { return Ok(()) };
        if w < 0 || h < 0 || d < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative size")));
        }
        let li = tex.level_info(level as u32);
        let lw = i64::from(li.map_or(0, |l| l.width));
        let lh = if tex.target == GL_TEXTURE_1D { 1 } else { i64::from(li.map_or(0, |l| l.height)) };
        let ld = match tex.target {
            GL_TEXTURE_CUBE_MAP => 6,
            GL_TEXTURE_1D_ARRAY => 1,
            GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY => i64::from(li.map_or(0, |l| l.depth)),
            _ => 1,
        };
        let (x, y, z, w, h, d) = (i64::from(x), i64::from(y), i64::from(z), i64::from(w), i64::from(h), i64::from(d));
        if x < 0 || x + w > lw || y < 0 || y + h > lh || z < 0 || z + d > ld {
            return Err(GlError::invalid_operation(format!("{cmd}: region outside the texture image")));
        }
        Ok(())
    }
}
