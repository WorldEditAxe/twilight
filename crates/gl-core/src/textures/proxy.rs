//! Proxy textures (GL 4.6 section 8.22, port of `src/gl/compat/proxy-textures.ts`): `glTexImage*` / `glTexStorage*` /
//! `glTexImage*Multisample` with a `GL_PROXY_TEXTURE_*` target check whether the image could be created without
//! creating it; `glGetTexLevelParameter` of the proxy target reports the result (all zero if it could not).
//! Desktop GL only: OpenGL ES has no proxy targets (its commands raise `GL_INVALID_ENUM` for them).

use std::collections::HashMap;

use crate::enums::*;
use crate::formats::{
    format_type_error, is_legacy_internal_format, resolve_internal_format, resolve_legacy_internal_format,
};
use crate::query::Values;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The result of the last proxy command for one level.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct ProxyLevel {
    pub width: i32,
    pub height: i32,
    pub depth: i32,
    /// The internal format as passed to the command.
    pub internal: GLenum,
    /// The format the sizes are reported for (the sized one).
    pub sized: GLenum,
    pub samples: u32,
    pub fixed: bool,
}

/// The proxy state of a context: levels per proxy target.
#[derive(Default, Debug)]
pub(crate) struct ProxyState {
    levels: HashMap<GLenum, Vec<ProxyLevel>>,
}

/// The texture target a proxy target stands for.
pub(crate) fn proxy_of(proxy: GLenum) -> Option<GLenum> {
    Some(match proxy {
        GL_PROXY_TEXTURE_1D => GL_TEXTURE_1D,
        GL_PROXY_TEXTURE_2D => GL_TEXTURE_2D,
        GL_PROXY_TEXTURE_3D => GL_TEXTURE_3D,
        GL_PROXY_TEXTURE_1D_ARRAY => GL_TEXTURE_1D_ARRAY,
        GL_PROXY_TEXTURE_2D_ARRAY => GL_TEXTURE_2D_ARRAY,
        GL_PROXY_TEXTURE_RECTANGLE => GL_TEXTURE_RECTANGLE,
        GL_PROXY_TEXTURE_CUBE_MAP => GL_TEXTURE_CUBE_MAP,
        GL_PROXY_TEXTURE_CUBE_MAP_ARRAY => GL_TEXTURE_CUBE_MAP_ARRAY,
        GL_PROXY_TEXTURE_2D_MULTISAMPLE => GL_TEXTURE_2D_MULTISAMPLE,
        GL_PROXY_TEXTURE_2D_MULTISAMPLE_ARRAY => GL_TEXTURE_2D_MULTISAMPLE_ARRAY,
        _ => return None,
    })
}

/// The proxy targets a command with `dims` size arguments accepts.
fn proxies_of_dims(dims: u32) -> &'static [GLenum] {
    match dims {
        1 => &[GL_PROXY_TEXTURE_1D],
        2 => &[GL_PROXY_TEXTURE_2D, GL_PROXY_TEXTURE_1D_ARRAY, GL_PROXY_TEXTURE_RECTANGLE, GL_PROXY_TEXTURE_CUBE_MAP],
        _ => &[GL_PROXY_TEXTURE_3D, GL_PROXY_TEXTURE_2D_ARRAY, GL_PROXY_TEXTURE_CUBE_MAP_ARRAY],
    }
}

/// The multisample sample count limit of proxies (`MAX_SAMPLE_COUNT`).
const MAX_SAMPLE_COUNT: u32 = 32;

impl Context {
    /// Whether `target` is a proxy target of this context (desktop GL only).
    pub(crate) fn is_proxy_target(&self, target: GLenum) -> bool {
        !self.is_es() && proxy_of(target).is_some()
    }

    /// `glTexImage{1,2,3}D` with a proxy target.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn proxy_tex_image(
        &mut self,
        dims: u32,
        proxy: GLenum,
        level: i32,
        internalformat: GLenum,
        (w, h, d): (i32, i32, i32),
        border: i32,
        format: GLenum,
        type_: GLenum,
    ) -> GlResult<()> {
        let cmd = ["", "glTexImage1D", "glTexImage2D", "glTexImage3D"][dims as usize];
        if !proxies_of_dims(dims).contains(&proxy) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        self.proxy_check(cmd, proxy, level, internalformat, (w, h, d), border, 0, true, Some((format, type_)))
    }

    /// `glTexImage2DMultisample` / `glTexImage3DMultisample` with a proxy target.
    pub(crate) fn proxy_multisample(&mut self, cmd: &str, proxy: GLenum, samples: i32, internalformat: GLenum, size: (i32, i32, i32), fixed: bool) -> GlResult<()> {
        self.proxy_check(cmd, proxy, 0, internalformat, size, 0, samples.max(0) as u32, fixed, None)
    }

    /// `glTexStorage{1,2,3}D` with a proxy target (GL 4.6 section 8.19): every level's proxy state is set as for
    /// `glTexImage*` of the level's size, or all of it to zero when the storage could not be created.
    pub(crate) fn proxy_tex_storage(&mut self, dims: u32, proxy: GLenum, levels: i32, internalformat: GLenum, (w, h, d): (i32, i32, i32)) -> GlResult<()> {
        let cmd = ["", "glTexStorage1D", "glTexStorage2D", "glTexStorage3D"][dims as usize];
        if !proxies_of_dims(dims).contains(&proxy) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        if levels < 1 || w < 1 || h < 1 || d < 1 {
            return Err(GlError::invalid_value(format!("{cmd}: invalid levels or size")));
        }
        let legacy_sized = self.is_compat()
            && is_legacy_internal_format(internalformat)
            && resolve_legacy_internal_format(internalformat, GL_UNSIGNED_BYTE) == internalformat;
        if self.format_of(internalformat).is_none() || (!legacy_sized && resolve_internal_format(internalformat, 0, 0) != internalformat) {
            return Err(GlError::invalid_enum(format!("{cmd}: internal format must be sized")));
        }
        let target = proxy_of(proxy).expect("a proxy target");
        let is_3d = target == GL_TEXTURE_3D;
        let one_d = matches!(target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY);
        let biggest = w.max(if one_d { 1 } else { h }).max(if is_3d { d } else { 1 });
        if levels > 32 - biggest.leading_zeros() as i32 {
            return Err(GlError::invalid_operation(format!("{cmd}: too many levels")));
        }
        let before = self.textures.proxies.levels.get(&proxy).cloned().unwrap_or_default();
        let mut ok = true;
        for l in 0..levels {
            let (lw, lh, ld) = ((w >> l).max(1), if one_d { h } else { (h >> l).max(1) }, if is_3d { (d >> l).max(1) } else { d });
            self.proxy_check(cmd, proxy, l, internalformat, (lw, lh, ld), 0, 0, true, None)?;
            ok = self.proxy_level(proxy, l).width > 0;
            if !ok {
                break;
            }
        }
        if !ok {
            // Nothing could be created: every level reads as zero.
            let n = before.len().max(levels as usize);
            self.textures.proxies.levels.insert(proxy, vec![ProxyLevel::default(); n]);
        }
        Ok(())
    }

    fn proxy_level(&self, proxy: GLenum, level: i32) -> ProxyLevel {
        usize::try_from(level).ok().and_then(|l| self.textures.proxies.levels.get(&proxy)?.get(l).copied()).unwrap_or_default()
    }

    /// The common checks of a proxy command; `format_type` is the client format and type of `glTexImage*`.
    #[allow(clippy::too_many_arguments)]
    fn proxy_check(
        &mut self,
        cmd: &str,
        proxy: GLenum,
        level: i32,
        internalformat: GLenum,
        (w, h, d): (i32, i32, i32),
        border: i32,
        samples: u32,
        fixed: bool,
        format_type: Option<(GLenum, GLenum)>,
    ) -> GlResult<()> {
        let target = proxy_of(proxy).expect("a proxy target");
        let lim = self.limits().clone();
        let tl = self.tex_limits();
        let one_d = matches!(target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY);
        let max = i64::from(match target {
            GL_TEXTURE_3D => tl.dim_3d,
            _ if one_d => lim.max_texture_dimension_1d.min(u64::from(tl.dim_2d)) as u32,
            _ => tl.dim_2d,
        });
        let max_levels = 64 - max.leading_zeros() as i32;
        if level < 0 || level >= max_levels {
            return Err(GlError::invalid_value(format!("{cmd}: invalid level")));
        }
        if w < 0 || h < 0 || d < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative size")));
        }
        let compat = self.is_compat();
        // Compatibility profile images may have a one-texel border (included in the sizes).
        if border != 0 && !(compat && border == 1) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid border")));
        }
        // The image specification errors of the non-proxy targets (GL 4.6 section 8.5): the proxy state is unchanged.
        let mut sized = internalformat;
        if let Some((format, type_)) = format_type {
            let fe = format_type_error(format, type_, self.legacy_formats(), true);
            if fe != 0 {
                return Err(GlError { code: fe, message: format!("{cmd}: invalid format / type").into() });
            }
            if compat {
                sized = resolve_legacy_internal_format(sized, type_);
            }
            if !(compat && is_legacy_internal_format(sized)) {
                let r = resolve_internal_format(sized, format, type_);
                sized = if r != 0 { r } else { sized };
            }
            let ds = matches!(format, GL_DEPTH_COMPONENT | GL_DEPTH_STENCIL | GL_STENCIL_INDEX);
            if let Some(info) = self.format_of(sized) {
                if (info.depth || info.stencil) != ds {
                    return Err(GlError::invalid_operation(format!(
                        "{cmd}: depth/stencil internal formats require a depth/stencil format and vice versa"
                    )));
                }
            }
        }
        // Sizes without the border (the limits apply to the image proper).
        let b2 = border * 2;
        let (iw, ih, id) = (w - b2, if one_d { h } else { h - b2 }, if target == GL_TEXTURE_3D { d - b2 } else { d });
        let mut ok = self.format_of(sized).is_some() || (compat && is_legacy_internal_format(sized));
        let lmax = max >> level;
        let layered = match target {
            GL_TEXTURE_1D_ARRAY => i64::from(h),
            GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY => i64::from(d),
            _ => -1,
        };
        ok &= i64::from(iw) <= lmax;
        ok &= one_d || i64::from(ih) <= lmax;
        ok &= target != GL_TEXTURE_3D || i64::from(id) <= lmax;
        ok &= layered < 0 || layered <= i64::from(tl.layers);
        ok &= !matches!(target, GL_TEXTURE_CUBE_MAP | GL_TEXTURE_CUBE_MAP_ARRAY) || w == h;
        ok &= target != GL_TEXTURE_CUBE_MAP_ARRAY || d % 6 == 0;
        ok &= !(target == GL_TEXTURE_RECTANGLE && level > 0);
        ok &= samples <= MAX_SAMPLE_COUNT;
        let lv = self.textures.proxies.levels.entry(proxy).or_default();
        let l = level as usize;
        if lv.len() <= l {
            lv.resize(l + 1, ProxyLevel::default());
        }
        lv[l] = if ok { ProxyLevel { width: w, height: h, depth: d, internal: internalformat, sized, samples, fixed } } else { ProxyLevel::default() };
        Ok(())
    }

    /// `glGetTexLevelParameter*` of a proxy target.
    pub(crate) fn proxy_level_parameter(&self, proxy: GLenum, level: i32, pname: GLenum) -> GlResult<Values> {
        let p = self.proxy_level(proxy, level);
        let info = if p.sized != 0 { self.format_of(p.sized) } else { None };
        if let Some(v) = super::params::image_component_param(info.as_ref(), pname, self.is_compat()) {
            return Ok(super::params::ints(&[v]));
        }
        let v = match pname {
            GL_TEXTURE_WIDTH => i64::from(p.width),
            GL_TEXTURE_HEIGHT => i64::from(p.height),
            GL_TEXTURE_DEPTH => i64::from(p.depth),
            GL_TEXTURE_INTERNAL_FORMAT => i64::from(p.internal),
            GL_TEXTURE_SAMPLES => i64::from(p.samples),
            GL_TEXTURE_FIXED_SAMPLE_LOCATIONS => i64::from(p.fixed),
            GL_TEXTURE_BORDER => 0,
            GL_TEXTURE_COMPRESSED => i64::from(info.is_some_and(|i| i.compressed.is_some())),
            _ => return Err(GlError::invalid_enum("glGetTexLevelParameter: invalid pname")),
        };
        Ok(super::params::ints(&[v]))
    }
}
