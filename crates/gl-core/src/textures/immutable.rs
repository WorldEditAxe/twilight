//! Immutable texture storage: `glTexStorage*`, `glTextureStorage*`, and the multisample storage commands
//! (`glTex(ture)Storage{2,3}DMultisample`, `glTexImage{2,3}DMultisample`).
//!
//! Multisample textures: 3 or 4 samples of 2D multisample textures of formats WebGPU can multisample become
//! 4-sample 2D textures; every other count, format and every multisample array is emulated with one array layer
//! per sample (`ms_emulated.rs`, reached through `create_gpu_texture`).

use super::object::LevelInfo;
use super::storage::{gpu_size_for, max_levels_for};
use super::TexRef;
use crate::enums::*;
use crate::formats::{
    is_legacy_internal_format, is_supported, multisample_counts, resolve_internal_format, resolve_legacy_internal_format,
};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The sized format of a base internal format that is renderable (GL 4.6 section 9.4).
pub(crate) fn sized_base_format(f: GLenum) -> GLenum {
    match f {
        GL_RED => GL_R8,
        GL_RG => GL_RG8,
        GL_RGB => GL_RGB8,
        GL_RGBA => GL_RGBA8,
        GL_DEPTH_COMPONENT => GL_DEPTH_COMPONENT24,
        GL_DEPTH_STENCIL => GL_DEPTH24_STENCIL8,
        GL_STENCIL_INDEX => GL_STENCIL_INDEX8,
        f => f,
    }
}

/// The legacy sized internal formats of EXT_texture_storage (ES 2.0 / 3.x) with their ES extensions: ALPHA8_EXT,
/// LUMINANCE8_EXT, LUMINANCE8_ALPHA8_EXT, ALPHA32F_EXT, LUMINANCE32F_EXT, LUMINANCE_ALPHA32F_EXT, ALPHA16F_EXT,
/// LUMINANCE16F_EXT, LUMINANCE_ALPHA16F_EXT.
const ES_EXT_TEXTURE_STORAGE_LEGACY: [GLenum; 9] = [GL_ALPHA8, GL_LUMINANCE8, GL_LUMINANCE8_ALPHA8, 0x8816, 0x8818, 0x8819, 0x881C, 0x881E, 0x881F];

impl Context {
    /// `glTexStorage{1,2,3}D` / `glTextureStorage{1,2,3}D` (`dims` 1, 2, 3; `h` / `d` are 1 where the command has no
    /// such argument).
    #[allow(clippy::too_many_arguments)]
    pub fn tex_storage(&mut self, dims: u32, r: TexRef, levels: i32, internalformat: GLenum, w: i32, h: i32, d: i32) -> GlResult<()> {
        let dsa = matches!(r, TexRef::Named(_));
        let cmd = match (dsa, dims) {
            (false, 1) => "glTexStorage1D",
            (false, 2) => "glTexStorage2D",
            (false, _) => "glTexStorage3D",
            (true, 1) => "glTextureStorage1D",
            (true, 2) => "glTextureStorage2D",
            (true, _) => "glTextureStorage3D",
        };
        let allowed: &[GLenum] = match dims {
            1 => &[GL_TEXTURE_1D],
            2 => &[GL_TEXTURE_2D, GL_TEXTURE_CUBE_MAP, GL_TEXTURE_RECTANGLE, GL_TEXTURE_1D_ARRAY],
            _ => &[GL_TEXTURE_3D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_CUBE_MAP_ARRAY],
        };
        if let TexRef::Bound(t) = r {
            if self.is_proxy_target(t) {
                return self.proxy_tex_storage(dims, t, levels, internalformat, (w, h, d));
            }
            if !allowed.contains(&t) {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
            }
        }
        self.with_texture(r, cmd, |ctx, tex| {
            if dsa && !allowed.contains(&tex.target) {
                return Err(GlError::invalid_operation(format!("{cmd}: invalid effective target")));
            }
            ctx.tex_storage_impl(cmd, tex, levels, internalformat, w, h, d, 1)
        })
    }

    /// `glTexStorage2DMultisample` / `3DMultisample` and the DSA forms (`dims` 2 or 3).
    #[allow(clippy::too_many_arguments)]
    pub fn tex_storage_multisample(&mut self, dims: u32, r: TexRef, samples: i32, internalformat: GLenum, w: i32, h: i32, d: i32, fixed: bool) -> GlResult<()> {
        let dsa = matches!(r, TexRef::Named(_));
        let cmd = match (dsa, dims) {
            (false, 2) => "glTexStorage2DMultisample",
            (false, _) => "glTexStorage3DMultisample",
            (true, 2) => "glTextureStorage2DMultisample",
            (true, _) => "glTextureStorage3DMultisample",
        };
        let want = if dims == 2 { GL_TEXTURE_2D_MULTISAMPLE } else { GL_TEXTURE_2D_MULTISAMPLE_ARRAY };
        if let TexRef::Bound(t) = r {
            if t != want {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
            }
        }
        self.with_texture(r, cmd, |ctx, tex| {
            if dsa && dims == 2 && tex.target != want {
                return Err(GlError::invalid_operation(format!("{cmd}: invalid effective target")));
            }
            if dims == 3 && tex.target != want {
                return Err(GlError::invalid_operation(format!("{cmd}: texture is not a GL_TEXTURE_2D_MULTISAMPLE_ARRAY")));
            }
            if tex.name == 0 {
                return Err(GlError::invalid_operation(format!("{cmd}: zero is bound to target")));
            }
            if samples < 1 {
                return Err(GlError::invalid_value(format!("{cmd}: samples must be at least 1")));
            }
            // ES 3.2 section 8.8: multisample storage needs a color-, depth- or stencil-renderable format.
            if ctx.is_native_es() && !super::es_renderable(internalformat) {
                return Err(GlError::invalid_enum(format!("{cmd}: internal format is not renderable")));
            }
            if dims == 3 && d > ctx.tex_limits().layers as i32 {
                return Err(GlError::invalid_value(format!("{cmd}: too many layers")));
            }
            ctx.tex_storage_impl(cmd, tex, 1, internalformat, w, h, d, samples as u32)?;
            tex.fixed_sample_locations = fixed;
            Ok(())
        })
    }

    /// `glTexImage2DMultisample` / `glTexImage3DMultisample` (`dims` 2 or 3).
    #[allow(clippy::too_many_arguments)]
    pub fn tex_image_multisample(&mut self, dims: u32, target: GLenum, samples: i32, internalformat: GLenum, w: i32, h: i32, d: i32, fixed: bool) -> GlResult<()> {
        self.tex_image_multisample_cov(dims, target, 0, samples, internalformat, w, h, d, fixed)
    }

    /// `glTexImage2DMultisampleCoverageNV` / `glTexImage3DMultisampleCoverageNV` (NV_texture_multisample): the
    /// storage has `samples` color samples; `coverage_samples` (not below them) is what
    /// `GL_TEXTURE_COVERAGE_SAMPLES_NV` reports.
    #[allow(clippy::too_many_arguments)]
    pub fn tex_image_multisample_coverage(&mut self, dims: u32, target: GLenum, coverage_samples: i32, samples: i32, internalformat: GLenum, w: i32, h: i32, d: i32, fixed: bool) -> GlResult<()> {
        if coverage_samples < samples {
            let cmd = if dims == 2 { "glTexImage2DMultisampleCoverageNV" } else { "glTexImage3DMultisampleCoverageNV" };
            return Err(GlError::invalid_value(format!("{cmd}: coverageSamples < colorSamples")));
        }
        self.tex_image_multisample_cov(dims, target, coverage_samples.max(0) as u32, samples, internalformat, w, h, d, fixed)
    }

    #[allow(clippy::too_many_arguments)]
    fn tex_image_multisample_cov(&mut self, dims: u32, target: GLenum, coverage: u32, samples: i32, internalformat: GLenum, w: i32, h: i32, d: i32, fixed: bool) -> GlResult<()> {
        let cmd = if dims == 2 { "glTexImage2DMultisample" } else { "glTexImage3DMultisample" };
        let (want, proxy) = if dims == 2 {
            (GL_TEXTURE_2D_MULTISAMPLE, GL_PROXY_TEXTURE_2D_MULTISAMPLE)
        } else {
            (GL_TEXTURE_2D_MULTISAMPLE_ARRAY, GL_PROXY_TEXTURE_2D_MULTISAMPLE_ARRAY)
        };
        if target != want && target != proxy {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        if target == proxy {
            if self.is_es() {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
            }
            return self.proxy_multisample(cmd, proxy, samples, internalformat, (w, h, if dims == 2 { 1 } else { d }), fixed);
        }
        let max2d = self.tex_limits().dim_2d as i32;
        let max_layers = self.tex_limits().layers as i32;
        self.with_texture(TexRef::Bound(target), cmd, |ctx, tex| {
            if tex.immutable {
                return Err(GlError::invalid_operation(format!("{cmd}: texture has immutable storage")));
            }
            let internalformat = sized_base_format(internalformat);
            let Some(info) = ctx.format_of(internalformat).filter(|i| i.compressed.is_none()) else {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format")));
            };
            if samples < 1 {
                return Err(GlError::invalid_value(format!("{cmd}: samples must be at least 1")));
            }
            if w < 0 || h < 0 || d < 0 || w > max2d || h > max2d || d > max_layers {
                return Err(GlError::invalid_value(format!("{cmd}: invalid size")));
            }
            if samples > 1 && samples as u32 > multisample_counts(&info).first().copied().unwrap_or(0) {
                return Err(GlError::invalid_operation(format!("{cmd}: sample count not supported for this format")));
            }
            let (w, h, d) = (w as u32, h as u32, d as u32);
            let (w, h, d) = (w, h, if dims == 2 { 1 } else { d });
            if w == 0 || h == 0 || d == 0 {
                if tex.view_of.is_none() {
                    ctx.release_storage(tex);
                } else {
                    tex.release_views(&mut ctx.stream);
                }
                tex.release_loose(&mut ctx.stream);
                tex.clear_storage();
                tex.format = Some(info);
                tex.width = w;
                tex.height = h;
                tex.depth = d;
                tex.samples = samples as u32;
                tex.coverage_samples = coverage;
                tex.generation += 1;
                tex.set_level_info(0, LevelInfo::new(w, h, d, internalformat));
                tex.fixed_sample_locations = fixed;
                return Ok(());
            }
            ctx.create_gpu_texture(tex, &info, gpu_size_for(tex.target, w, h, d), 1, samples as u32)?;
            tex.level_info.clear();
            tex.set_level_info(0, LevelInfo::new(w, h, d, internalformat));
            tex.fixed_sample_locations = fixed;
            tex.coverage_samples = coverage;
            Ok(())
        })
    }

    /// The common part of the storage commands (port of `texStorage`).
    #[allow(clippy::too_many_arguments)]
    fn tex_storage_impl(&mut self, cmd: &str, tex: &mut super::Texture, levels: i32, internalformat: GLenum, w: i32, h: i32, d: i32, samples: u32) -> GlResult<()> {
        // OpenGL ES 3.2 section 8.18: the default texture object cannot be given immutable storage.
        if self.is_native_es() && tex.name == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: the default texture is bound")));
        }
        // EXT_texture_format_BGRA8888 (with ES 3.0 / EXT_texture_storage): BGRA8_EXT storage is RGBA8 that takes BGRA data.
        let bgra = self.is_native_es() && internalformat == GL_BGRA8_EXT;
        let internalformat = if bgra { GL_RGBA8 } else { internalformat };
        let info = self.format_of(internalformat);
        // Compatibility profile: the sized legacy formats (ALPHA8, LUMINANCE16, ...) too.
        // OpenGL ES with EXT_texture_storage: the sized ALPHA / LUMINANCE formats (and their float and half-float forms).
        let legacy_sized = if self.is_compat() {
            is_legacy_internal_format(internalformat) && resolve_legacy_internal_format(internalformat, GL_UNSIGNED_BYTE) == internalformat
        } else {
            self.is_native_es() && ES_EXT_TEXTURE_STORAGE_LEGACY.contains(&internalformat)
        };
        let Some(info) = info.filter(|_| legacy_sized || resolve_internal_format(internalformat, 0, 0) == internalformat) else {
            return Err(GlError::invalid_enum(format!("{cmd}: internal format must be sized")));
        };
        if levels < 1 || w < 1 || h < 1 || d < 1 {
            return Err(GlError::invalid_value(format!("{cmd}: invalid levels or size")));
        }
        let tt = tex.target;
        if info.compressed.is_some() {
            // Specific compressed formats exist only as 2D images (and 2D / cube arrays): not 3D (except BPTC / ASTC) nor 1D.
            if matches!(tt, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_RECTANGLE) || (tt == GL_TEXTURE_3D && !super::compressed::supports_3d(&info, self.adapter.features())) {
                return Err(GlError::invalid_operation(format!("{cmd}: compressed format not allowed for this target")));
            }
            if !is_supported(&info, self.adapter.features()) {
                return Err(GlError::invalid_enum(format!("{cmd}: the device lacks the WebGPU feature of this compressed format")));
            }
        }
        if (info.depth || info.stencil) && tt == GL_TEXTURE_3D {
            return Err(GlError::invalid_operation(format!("{cmd}: depth/stencil formats are not allowed for 3D textures")));
        }
        // 3D BPTC / ASTC without the device's sliced-3D feature: decoded on the CPU.
        let info = if tt == GL_TEXTURE_3D && info.compressed.is_some() { super::compressed::info_for_3d(&info, self.adapter.features()) } else { info };
        let layered = matches!(tt, GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
        self.check_image_size(cmd, tt, 0, w, if tt == GL_TEXTURE_1D { 0 } else { h }, if layered { d } else { 1 })?;
        if tex.immutable {
            return Err(GlError::invalid_operation(format!("{cmd}: texture already immutable")));
        }
        if samples > 1 && samples > multisample_counts(&info).first().copied().unwrap_or(0) {
            return Err(GlError::invalid_operation(format!("{cmd}: sample count not supported for this format")));
        }
        let (wu, hu, du, levels) = (w as u32, h as u32, d as u32, levels as u32);
        let max = max_levels_for(tt, wu, if tt == GL_TEXTURE_1D_ARRAY { 1 } else { hu }, if tt == GL_TEXTURE_3D { du } else { 1 });
        if levels > max {
            return Err(GlError::invalid_operation(format!("{cmd}: too many levels")));
        }
        if tt == GL_TEXTURE_CUBE_MAP && w != h {
            return Err(GlError::invalid_value(format!("{cmd}: cube maps must be square")));
        }
        // ARB_sparse_texture: the format needs virtual page sizes, the index must be one of them.
        let sparse_page = self.sparse_storage_page(cmd, tex, internalformat, (w, h, d))?;
        let size = gpu_size_for(tt, wu, hu, du);
        let texels = u64::from(size.width) * u64::from(size.height) * u64::from(size.depth_or_array_layers);
        let bytes = texels * u64::from(info.bytes_per_texel.max(1)) * if levels > 1 { 8 } else { 7 } / 7;
        if bytes > super::MAX_TEXTURE_BYTES {
            return Err(GlError::out_of_memory(format!("{cmd}: texture storage is too large")));
        }
        self.create_gpu_texture(tex, &info, size, levels, samples)?;
        tex.immutable = true;
        tex.release_loose(&mut self.stream);
        tex.immutable_levels = levels;
        tex.sparse = None;
        if let Some(page) = sparse_page {
            tex.init_sparse(page, tt, (wu, hu, du), levels);
        }
        tex.level_info.clear();
        tex.cube_faces.clear();
        for l in 0..levels {
            let li = LevelInfo::new(
                (wu >> l).max(1),
                if tt == GL_TEXTURE_1D_ARRAY { hu } else { (hu >> l).max(1) },
                if tt == GL_TEXTURE_3D { (du >> l).max(1) } else { du },
                internalformat,
            );
            let li = LevelInfo { es_bgra: bgra, ..li };
            tex.set_level_info(l, li);
        }
        Ok(())
    }
}
