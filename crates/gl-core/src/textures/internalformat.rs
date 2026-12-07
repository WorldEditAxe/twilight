//! `glGetInternalformativ` / `glGetInternalformati64v` (GL 4.6 22.3, ARB_internalformat_query2; port of
//! `src/gl/textures/internalformat-query.ts`). Sparse texture page sizes: `sparse_pages.rs`.

use crate::enums::*;
use crate::formats::{
    default_transfer_format, gl_renderable, is_legacy_internal_format, multisample_counts, resolve_internal_format,
    resolve_legacy_internal_format, view_class, ComponentKind, FormatInfo,
};
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

use super::immutable::sized_base_format;
use super::params::{buffer_texel_size, image_component_param};
use super::sparse_pages::virtual_page_size;

/// `GL_NUM_VIRTUAL_PAGE_SIZES_ARB`, `GL_VIRTUAL_PAGE_SIZE_X/Y/Z_ARB`.
const VIRTUAL_PAGE_SIZE_PNAMES: [GLenum; 4] = [GL_NUM_VIRTUAL_PAGE_SIZES_ARB, GL_VIRTUAL_PAGE_SIZE_X_ARB, GL_VIRTUAL_PAGE_SIZE_Y_ARB, GL_VIRTUAL_PAGE_SIZE_Z_ARB];

/// Generic compressed internal formats: not renderable.
const GENERIC_COMPRESSED: [GLenum; 12] = [0x84ED, 0x84EE, 0x84E9, 0x84EA, 0x84EB, 0x84EC, 0x8C48, 0x8C49, 0x8C4A, 0x8C4B, 0x8225, 0x8226];

/// Image unit formats (GL 4.6 table 8.26): (internal format, texel bits, class, pixel format, pixel type).
const IMAGE_FORMATS: &[(GLenum, u32, GLenum, GLenum, GLenum)] = &[
    (GL_RGBA32F, 128, GL_IMAGE_CLASS_4_X_32, GL_RGBA, GL_FLOAT),
    (GL_RGBA16F, 64, GL_IMAGE_CLASS_4_X_16, GL_RGBA, GL_HALF_FLOAT),
    (GL_RG32F, 64, GL_IMAGE_CLASS_2_X_32, GL_RG, GL_FLOAT),
    (GL_RG16F, 32, GL_IMAGE_CLASS_2_X_16, GL_RG, GL_HALF_FLOAT),
    (GL_R11F_G11F_B10F, 32, GL_IMAGE_CLASS_11_11_10, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV),
    (GL_R32F, 32, GL_IMAGE_CLASS_1_X_32, GL_RED, GL_FLOAT),
    (GL_R16F, 16, GL_IMAGE_CLASS_1_X_16, GL_RED, GL_HALF_FLOAT),
    (GL_RGBA32UI, 128, GL_IMAGE_CLASS_4_X_32, GL_RGBA_INTEGER, GL_UNSIGNED_INT),
    (GL_RGBA16UI, 64, GL_IMAGE_CLASS_4_X_16, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT),
    (GL_RGB10_A2UI, 32, GL_IMAGE_CLASS_10_10_10_2, GL_RGBA_INTEGER, GL_UNSIGNED_INT_2_10_10_10_REV),
    (GL_RGBA8UI, 32, GL_IMAGE_CLASS_4_X_8, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE),
    (GL_RG32UI, 64, GL_IMAGE_CLASS_2_X_32, GL_RG_INTEGER, GL_UNSIGNED_INT),
    (GL_RG16UI, 32, GL_IMAGE_CLASS_2_X_16, GL_RG_INTEGER, GL_UNSIGNED_SHORT),
    (GL_RG8UI, 16, GL_IMAGE_CLASS_2_X_8, GL_RG_INTEGER, GL_UNSIGNED_BYTE),
    (GL_R32UI, 32, GL_IMAGE_CLASS_1_X_32, GL_RED_INTEGER, GL_UNSIGNED_INT),
    (GL_R16UI, 16, GL_IMAGE_CLASS_1_X_16, GL_RED_INTEGER, GL_UNSIGNED_SHORT),
    (GL_R8UI, 8, GL_IMAGE_CLASS_1_X_8, GL_RED_INTEGER, GL_UNSIGNED_BYTE),
    (GL_RGBA32I, 128, GL_IMAGE_CLASS_4_X_32, GL_RGBA_INTEGER, GL_INT),
    (GL_RGBA16I, 64, GL_IMAGE_CLASS_4_X_16, GL_RGBA_INTEGER, GL_SHORT),
    (GL_RGBA8I, 32, GL_IMAGE_CLASS_4_X_8, GL_RGBA_INTEGER, GL_BYTE),
    (GL_RG32I, 64, GL_IMAGE_CLASS_2_X_32, GL_RG_INTEGER, GL_INT),
    (GL_RG16I, 32, GL_IMAGE_CLASS_2_X_16, GL_RG_INTEGER, GL_SHORT),
    (GL_RG8I, 16, GL_IMAGE_CLASS_2_X_8, GL_RG_INTEGER, GL_BYTE),
    (GL_R32I, 32, GL_IMAGE_CLASS_1_X_32, GL_RED_INTEGER, GL_INT),
    (GL_R16I, 16, GL_IMAGE_CLASS_1_X_16, GL_RED_INTEGER, GL_SHORT),
    (GL_R8I, 8, GL_IMAGE_CLASS_1_X_8, GL_RED_INTEGER, GL_BYTE),
    (GL_RGBA16, 64, GL_IMAGE_CLASS_4_X_16, GL_RGBA, GL_UNSIGNED_SHORT),
    (GL_RGB10_A2, 32, GL_IMAGE_CLASS_10_10_10_2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV),
    (GL_RGBA8, 32, GL_IMAGE_CLASS_4_X_8, GL_RGBA, GL_UNSIGNED_BYTE),
    (GL_RG16, 32, GL_IMAGE_CLASS_2_X_16, GL_RG, GL_UNSIGNED_SHORT),
    (GL_RG8, 16, GL_IMAGE_CLASS_2_X_8, GL_RG, GL_UNSIGNED_BYTE),
    (GL_R16, 16, GL_IMAGE_CLASS_1_X_16, GL_RED, GL_UNSIGNED_SHORT),
    (GL_R8, 8, GL_IMAGE_CLASS_1_X_8, GL_RED, GL_UNSIGNED_BYTE),
    (GL_RGBA16_SNORM, 64, GL_IMAGE_CLASS_4_X_16, GL_RGBA, GL_SHORT),
    (GL_RGBA8_SNORM, 32, GL_IMAGE_CLASS_4_X_8, GL_RGBA, GL_BYTE),
    (GL_RG16_SNORM, 32, GL_IMAGE_CLASS_2_X_16, GL_RG, GL_SHORT),
    (GL_RG8_SNORM, 16, GL_IMAGE_CLASS_2_X_8, GL_RG, GL_BYTE),
    (GL_R16_SNORM, 16, GL_IMAGE_CLASS_1_X_16, GL_RED, GL_SHORT),
    (GL_R8_SNORM, 8, GL_IMAGE_CLASS_1_X_8, GL_RED, GL_BYTE),
];

/// The `GL_VIEW_COMPATIBILITY_CLASS` value of a view class name of `view_class`.
fn view_class_enum(c: &str) -> Option<GLenum> {
    Some(match c {
        "128" => GL_VIEW_CLASS_128_BITS,
        "96" => GL_VIEW_CLASS_96_BITS,
        "64" => GL_VIEW_CLASS_64_BITS,
        "48" => GL_VIEW_CLASS_48_BITS,
        "32" => GL_VIEW_CLASS_32_BITS,
        "24" => GL_VIEW_CLASS_24_BITS,
        "16" => GL_VIEW_CLASS_16_BITS,
        "8" => GL_VIEW_CLASS_8_BITS,
        "rgtc1" => GL_VIEW_CLASS_RGTC1_RED,
        "rgtc2" => GL_VIEW_CLASS_RGTC2_RG,
        "bptc-unorm" => GL_VIEW_CLASS_BPTC_UNORM,
        "bptc-float" => GL_VIEW_CLASS_BPTC_FLOAT,
        _ => return None,
    })
}

/// The client format / type of whole images of a format (`glTexImage*`, `glGetTexImage`, `glReadPixels`).
fn transfer_format_of(info: &FormatInfo) -> (GLenum, GLenum) {
    if info.depth && info.stencil {
        return (GL_DEPTH_STENCIL, if info.internal == GL_DEPTH32F_STENCIL8 { GL_FLOAT_32_UNSIGNED_INT_24_8_REV } else { GL_UNSIGNED_INT_24_8 });
    }
    if info.depth {
        let ty = match info.internal {
            GL_DEPTH_COMPONENT32F => GL_FLOAT,
            GL_DEPTH_COMPONENT16 => GL_UNSIGNED_SHORT,
            _ => GL_UNSIGNED_INT,
        };
        return (GL_DEPTH_COMPONENT, ty);
    }
    if info.stencil {
        return (GL_STENCIL_INDEX, GL_UNSIGNED_BYTE);
    }
    let (f, t) = default_transfer_format(info.internal);
    if f != 0 && t != 0 {
        return (f, t);
    }
    let integer = matches!(info.kind, ComponentKind::Sint | ComponentKind::Uint);
    let base = info.legacy.map_or([GL_RED, GL_RG, GL_RGB, GL_RGBA][info.components.clamp(1, 4) as usize - 1], |l| l.base);
    let format = match (integer, base) {
        (false, b) => b,
        (true, GL_RED) => GL_RED_INTEGER,
        (true, GL_RG) => GL_RG_INTEGER,
        (true, GL_RGB) => GL_RGB_INTEGER,
        (true, _) => GL_RGBA_INTEGER,
    };
    let bits = info.bytes_per_texel * 8 / u32::from(info.components.max(1));
    let ty = match info.kind {
        ComponentKind::Float => {
            if bits == 16 {
                GL_HALF_FLOAT
            } else {
                GL_FLOAT
            }
        }
        ComponentKind::Snorm => GL_BYTE,
        ComponentKind::Uint => GL_UNSIGNED_INT,
        ComponentKind::Sint => GL_INT,
        ComponentKind::Unorm => {
            if bits == 16 {
                GL_UNSIGNED_SHORT
            } else {
                GL_UNSIGNED_BYTE
            }
        }
    };
    (format, ty)
}

impl Context {
    /// The image a texture / renderbuffer of `target` gets for `fmt` (ARB_internalformat_query2 "resource"),
    /// resolved as the specification commands resolve it; `None` when they would reject it.
    fn internalformat_resource(&self, target: GLenum, fmt: GLenum) -> Option<(FormatInfo, GLenum)> {
        let compat = self.is_compat();
        if target == GL_TEXTURE_BUFFER {
            if self.buffer_format_texel_size(fmt) == 0 {
                return None;
            }
            let info = if buffer_texel_size(fmt) != 0 {
                self.format_of(fmt)
            } else {
                crate::formats::legacy_buffer_format_info(fmt, self.adapter.features())
            };
            return info.map(|i| (i, fmt));
        }
        if target == GL_RENDERBUFFER {
            let mut f = sized_base_format(fmt);
            if compat && f == GL_ALPHA {
                f = 0x803C;
            }
            let info = self.format_of(f)?;
            if info.compressed.is_some() || GENERIC_COMPRESSED.contains(&fmt) {
                return None;
            }
            if !(compat && info.legacy.is_some()) && resolve_internal_format(f, 0, 0) != f {
                return None;
            }
            if info.legacy.is_some_and(|l| l.base != GL_ALPHA) {
                return None;
            }
            return gl_renderable(&info).then_some((info, f));
        }
        if target == GL_TEXTURE_2D_MULTISAMPLE || target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY {
            let f = sized_base_format(fmt);
            let info = self.format_of(f)?;
            if info.compressed.is_some() || info.legacy.is_some_and(|l| l.base != GL_ALPHA) || GENERIC_COMPRESSED.contains(&fmt) || multisample_counts(&info).is_empty() {
                return None;
            }
            return Some((info, f));
        }
        if !self.known_internal_format(fmt) {
            return None;
        }
        let direct = self.format_of(fmt);
        if let Some(d) = direct.filter(|d| d.compressed.is_some()) {
            // Specific compressed formats (glCompressedTexImage*): 2D images, 2D / cube map arrays; 3D for BPTC / ASTC.
            if !crate::formats::is_supported(&d, self.adapter.features()) {
                return None;
            }
            if matches!(target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_RECTANGLE) {
                return None;
            }
            if target == GL_TEXTURE_3D && !super::compressed::supports_3d(&d, self.adapter.features()) {
                return None;
            }
            return Some((d, fmt));
        }
        let depth_only = matches!(fmt, GL_DEPTH_COMPONENT | GL_DEPTH_COMPONENT16 | GL_DEPTH_COMPONENT24 | GL_DEPTH_COMPONENT32 | GL_DEPTH_COMPONENT32F);
        let ds = matches!(fmt, GL_DEPTH_STENCIL | GL_DEPTH24_STENCIL8 | GL_DEPTH32F_STENCIL8);
        let stencil = matches!(fmt, GL_STENCIL_INDEX | GL_STENCIL_INDEX8);
        let integer = direct.is_some_and(|d| matches!(d.kind, ComponentKind::Sint | ComponentKind::Uint) && !d.depth && !d.stencil);
        let format = if depth_only {
            GL_DEPTH_COMPONENT
        } else if ds {
            GL_DEPTH_STENCIL
        } else if stencil {
            GL_STENCIL_INDEX
        } else if integer {
            GL_RGBA_INTEGER
        } else {
            GL_RGBA
        };
        let type_ = if ds { GL_UNSIGNED_INT_24_8 } else { GL_UNSIGNED_BYTE };
        let f = if compat { resolve_legacy_internal_format(fmt, type_) } else { fmt };
        let sized = if compat && is_legacy_internal_format(f) { f } else { resolve_internal_format(f, format, type_) };
        let info = if sized != 0 { self.format_of(sized)? } else { return None };
        if (info.depth || info.stencil) && target == GL_TEXTURE_3D {
            return None;
        }
        Some((info, sized))
    }

    /// `glGetInternalformativ` (`values` are returned; the API layer truncates to `bufSize`).
    pub fn get_internalformat(&mut self, target: GLenum, internalformat: GLenum, pname: GLenum) -> GlResult<Values> {
        let cmd = "glGetInternalformativ";
        let es = self.is_native_es();
        // EXT_texture_storage_compression: no fixed-rate surface compression is supported.
        if pname == GL_NUM_SURFACE_COMPRESSION_FIXED_RATES_EXT {
            return Ok(Values::new(&[Value::Int(0)]));
        }
        if pname == GL_SURFACE_COMPRESSION_EXT {
            return Ok(Values::new(&[]));
        }
        if es {
            // ES 3.2 section 20.3: renderbuffers and multisample textures, SAMPLES / NUM_SAMPLE_COUNTS of renderable formats.
            if !matches!(target, GL_RENDERBUFFER | GL_TEXTURE_2D_MULTISAMPLE | GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
            }
            if pname != GL_SAMPLES && pname != GL_NUM_SAMPLE_COUNTS {
                return Err(GlError::invalid_enum(format!("{cmd}: invalid pname")));
            }
            if !super::es_renderable(internalformat) {
                return Err(GlError::invalid_enum(format!("{cmd}: internal format is not renderable")));
            }
        }
        let valid_target = matches!(
            target,
            GL_TEXTURE_1D
                | GL_TEXTURE_1D_ARRAY
                | GL_TEXTURE_2D
                | GL_TEXTURE_2D_ARRAY
                | GL_TEXTURE_3D
                | GL_TEXTURE_CUBE_MAP
                | GL_TEXTURE_CUBE_MAP_ARRAY
                | GL_TEXTURE_RECTANGLE
                | GL_TEXTURE_BUFFER
                | GL_RENDERBUFFER
                | GL_TEXTURE_2D_MULTISAMPLE
                | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
        );
        if !valid_target {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:04X}")));
        }
        let q2 = (GL_INTERNALFORMAT_SUPPORTED..=GL_VIEW_COMPATIBILITY_CLASS).contains(&pname) && pname != 0x82AB && pname != 0x82B0;
        let others = matches!(
            pname,
            GL_SAMPLES | 0x8191 | GL_NUM_SAMPLE_COUNTS | GL_TEXTURE_COMPRESSED | GL_IMAGE_FORMAT_COMPATIBILITY_TYPE | GL_CLEAR_TEXTURE | GL_TEXTURE_REDUCTION_MODE_ARB
        ) || VIRTUAL_PAGE_SIZE_PNAMES.contains(&pname);
        if !q2 && !others {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid pname 0x{pname:04X}")));
        }
        let one = |v: i64| Ok(Values::new(&[Value::Int(v)]));
        match pname {
            // MIN / MAX filtering of the formats that filter (float, normalized and depth formats) on filterable targets.
            GL_TEXTURE_REDUCTION_MODE_ARB => {
                let ri = self.format_of(sized_base_format(internalformat));
                let filterable = !matches!(target, GL_TEXTURE_BUFFER | GL_RENDERBUFFER | GL_TEXTURE_2D_MULTISAMPLE | GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
                return one(i64::from(ri.is_some_and(|r| filterable && (r.depth || (!r.stencil && !matches!(r.kind, ComponentKind::Sint | ComponentKind::Uint))))));
            }
            // ARB_sparse_texture: one (standard) virtual page size per format with sparse support.
            p if VIRTUAL_PAGE_SIZE_PNAMES.contains(&p) => {
                let page = self.internalformat_resource(target, internalformat).and_then(|_| virtual_page_size(target, internalformat));
                return one(page.map_or(0, |pg| if p == GL_NUM_VIRTUAL_PAGE_SIZES_ARB { 1 } else { i64::from(pg[(p - GL_VIRTUAL_PAGE_SIZE_X_ARB) as usize]) }));
            }
            _ => {}
        }
        let res = self.internalformat_resource(target, internalformat);
        Ok(self.internalformat_param(target, internalformat, pname, res))
    }

    #[allow(clippy::too_many_lines)]
    fn internalformat_param(&self, target: GLenum, fmt: GLenum, pname: GLenum, res: Option<(FormatInfo, GLenum)>) -> Values {
        let compat = self.is_compat();
        let l = self.tex_limits();
        let info = res.map(|r| r.0);
        let sized = res.map_or(0, |r| r.1);
        let none = i64::from(GL_NONE);
        let full = i64::from(GL_FULL_SUPPORT);
        let ms = matches!(target, GL_TEXTURE_2D_MULTISAMPLE | GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
        let rb = target == GL_RENDERBUFFER;
        let buffer = target == GL_TEXTURE_BUFFER;
        let texture = !rb;
        let color = info.is_some_and(|i| !i.depth && !i.stencil);
        let integer = color && info.is_some_and(|i| matches!(i.kind, ComponentKind::Sint | ComponentKind::Uint));
        let mipmapped = texture && !buffer && !ms && target != GL_TEXTURE_RECTANGLE;
        let color_renderable = color
            && !buffer
            && info.is_some_and(|i| i.compressed.is_none() && gl_renderable(&i) && !i.legacy.is_some_and(|l| l.base != GL_ALPHA));
        let attachable = !buffer && (color_renderable || info.is_some_and(|i| i.depth || i.stencil));
        let layered = matches!(
            target,
            GL_TEXTURE_3D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
        );
        let image = IMAGE_FORMATS.iter().find(|e| e.0 == sized);
        let image_ok = image.is_some() && !rb && (!buffer || buffer_texel_size(sized) > 0);
        let yes = |b: bool| if b { full } else { none };
        let max_width = || -> i64 {
            i64::from(match target {
                GL_TEXTURE_3D => l.dim_3d,
                _ => l.dim_2d,
            })
        };
        let max_height = || -> i64 {
            if info.is_none() || target == GL_TEXTURE_1D || buffer {
                0
            } else if target == GL_TEXTURE_1D_ARRAY {
                i64::from(l.layers)
            } else {
                max_width()
            }
        };
        let max_depth = || -> i64 {
            if info.is_none() {
                0
            } else if target == GL_TEXTURE_3D {
                i64::from(l.dim_3d)
            } else if matches!(target, GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
                i64::from(l.layers)
            } else {
                0
            }
        };
        let width = || if info.is_some() { if buffer { l.buffer_texels as i64 } else { max_width() } } else { 0 };
        let samples = || -> Vec<u32> { info.filter(|_| ms || rb).map_or(Vec::new(), |i| multisample_counts(&i).to_vec()) };
        let comp = |p: GLenum, dflt: i64| info.and_then(|i| image_component_param(Some(&i), p, compat)).unwrap_or(dflt);
        let v1 = |v: i64| Values::new(&[Value::Int(v)]);
        match pname {
            GL_INTERNALFORMAT_SUPPORTED => v1(i64::from(info.is_some())),
            GL_INTERNALFORMAT_PREFERRED => v1(if info.is_some() { i64::from(fmt) } else { none }),
            GL_NUM_SAMPLE_COUNTS => v1(samples().len() as i64),
            GL_SAMPLES => {
                let s: Vec<Value> = samples().iter().map(|&n| Value::Int(i64::from(n))).collect();
                Values::new(&s)
            }
            GL_INTERNALFORMAT_RED_SIZE | GL_INTERNALFORMAT_GREEN_SIZE | GL_INTERNALFORMAT_BLUE_SIZE | GL_INTERNALFORMAT_ALPHA_SIZE => {
                v1(comp(pname - GL_INTERNALFORMAT_RED_SIZE + GL_TEXTURE_RED_SIZE, 0))
            }
            GL_INTERNALFORMAT_DEPTH_SIZE => v1(comp(GL_TEXTURE_DEPTH_SIZE, 0)),
            GL_INTERNALFORMAT_STENCIL_SIZE => v1(comp(GL_TEXTURE_STENCIL_SIZE, 0)),
            GL_INTERNALFORMAT_SHARED_SIZE => v1(comp(GL_TEXTURE_SHARED_SIZE, 0)),
            GL_INTERNALFORMAT_RED_TYPE | GL_INTERNALFORMAT_GREEN_TYPE | GL_INTERNALFORMAT_BLUE_TYPE | GL_INTERNALFORMAT_ALPHA_TYPE => {
                v1(comp(pname - GL_INTERNALFORMAT_RED_TYPE + GL_TEXTURE_RED_TYPE, none))
            }
            GL_INTERNALFORMAT_DEPTH_TYPE => v1(comp(GL_TEXTURE_DEPTH_TYPE, none)),
            GL_INTERNALFORMAT_STENCIL_TYPE => v1(if info.is_some_and(|i| i.stencil) { i64::from(GL_UNSIGNED_INT) } else { none }),
            GL_MAX_WIDTH => v1(width()),
            GL_MAX_HEIGHT => v1(max_height()),
            GL_MAX_DEPTH => v1(max_depth()),
            GL_MAX_LAYERS => v1(if info.is_none() {
                0
            } else if target == GL_TEXTURE_1D_ARRAY {
                max_height()
            } else if matches!(target, GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
                max_depth()
            } else {
                // (Targets without layers.)
                0
            }),
            GL_MAX_COMBINED_DIMENSIONS => {
                if info.is_none() {
                    return v1(0);
                }
                let mut n: i64 = 1;
                let first = samples().first().copied().unwrap_or(0);
                for v in [width(), max_height(), max_depth(), if ms { i64::from(first) } else { 0 }] {
                    if v != 0 {
                        n = n.saturating_mul(v);
                    }
                }
                v1(if matches!(target, GL_TEXTURE_CUBE_MAP | GL_TEXTURE_CUBE_MAP_ARRAY) { n * 6 } else { n })
            }
            GL_COLOR_COMPONENTS => v1(i64::from(color)),
            GL_DEPTH_COMPONENTS => v1(i64::from(info.is_some_and(|i| i.depth))),
            GL_STENCIL_COMPONENTS => v1(i64::from(info.is_some_and(|i| i.stencil))),
            GL_COLOR_RENDERABLE => v1(i64::from(color_renderable)),
            GL_DEPTH_RENDERABLE => v1(i64::from(info.is_some_and(|i| i.depth) && !buffer)),
            GL_STENCIL_RENDERABLE => v1(i64::from(info.is_some_and(|i| i.stencil) && !buffer)),
            GL_FRAMEBUFFER_RENDERABLE => v1(yes(attachable)),
            GL_FRAMEBUFFER_RENDERABLE_LAYERED => v1(yes(attachable && layered)),
            GL_FRAMEBUFFER_BLEND => v1(yes(color_renderable && !integer && info.is_some_and(|i| i.blendable))),
            GL_READ_PIXELS => v1(yes(attachable)),
            GL_READ_PIXELS_FORMAT | GL_TEXTURE_IMAGE_FORMAT | GL_GET_TEXTURE_IMAGE_FORMAT | GL_READ_PIXELS_TYPE | GL_TEXTURE_IMAGE_TYPE | GL_GET_TEXTURE_IMAGE_TYPE => {
                let Some(i) = info else { return v1(none) };
                if matches!(pname, GL_READ_PIXELS_FORMAT | GL_READ_PIXELS_TYPE) && !attachable {
                    return v1(none);
                }
                if matches!(pname, GL_TEXTURE_IMAGE_FORMAT | GL_TEXTURE_IMAGE_TYPE) && (rb || ms) {
                    return v1(none);
                }
                if matches!(pname, GL_GET_TEXTURE_IMAGE_FORMAT | GL_GET_TEXTURE_IMAGE_TYPE) && (rb || ms || buffer) {
                    return v1(none);
                }
                let (f, t) = transfer_format_of(&i);
                v1(i64::from(if matches!(pname, GL_READ_PIXELS_FORMAT | GL_TEXTURE_IMAGE_FORMAT | GL_GET_TEXTURE_IMAGE_FORMAT) { f } else { t }))
            }
            GL_MIPMAP => v1(i64::from(info.is_some() && mipmapped)),
            GL_MANUAL_GENERATE_MIPMAP | GL_AUTO_GENERATE_MIPMAP | 0x8191 => {
                let Some(i) = info.filter(|i| mipmapped && !integer && !i.stencil) else { return v1(none) };
                // Compressed: S3TC / RGTC textures on desktop GL (the levels are built on the CPU).
                if i.compressed.is_some() {
                    let name = i.gpu.as_str();
                    let bc15 = ["bc1-", "bc2-", "bc3-", "bc4-", "bc5-"].iter().any(|p| name.starts_with(p));
                    if !(bc15 && !self.is_es() && matches!(target, GL_TEXTURE_2D | GL_TEXTURE_CUBE_MAP | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY)) {
                        return v1(none);
                    }
                }
                // Automatic generation (SGIS_generate_mipmap / GENERATE_MIPMAP) is compatibility profile state.
                v1(if pname == GL_MANUAL_GENERATE_MIPMAP || compat { full } else { none })
            }
            GL_COLOR_ENCODING => v1(if color { i64::from(if info.is_some_and(|i| i.srgb) { GL_SRGB } else { GL_LINEAR }) } else { none }),
            GL_SRGB_READ => v1(yes(info.is_some_and(|i| i.srgb) && texture)),
            GL_SRGB_WRITE => v1(yes(info.is_some_and(|i| i.srgb) && color_renderable)),
            GL_SRGB_DECODE_ARB => v1(none),
            GL_FILTER => v1(yes(info.is_some_and(|i| !(i.stencil && !i.depth)) && texture && !buffer && !ms && !integer)),
            GL_VERTEX_TEXTURE | GL_TESS_CONTROL_TEXTURE | GL_TESS_EVALUATION_TEXTURE | GL_GEOMETRY_TEXTURE | GL_FRAGMENT_TEXTURE | GL_COMPUTE_TEXTURE => {
                v1(yes(info.is_some() && texture))
            }
            GL_TEXTURE_SHADOW | GL_TEXTURE_GATHER_SHADOW => v1(yes(info.is_some_and(|i| i.depth) && texture && !buffer && !ms && target != GL_TEXTURE_3D)),
            GL_TEXTURE_GATHER => v1(yes(info.is_some() && texture && !buffer && !ms && !matches!(target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_3D))),
            GL_SHADER_IMAGE_LOAD | GL_SHADER_IMAGE_STORE => v1(yes(image_ok)),
            GL_SHADER_IMAGE_ATOMIC => v1(yes(image_ok && (sized == GL_R32I || sized == GL_R32UI))),
            GL_IMAGE_TEXEL_SIZE => v1(if image_ok { image.map_or(0, |i| i64::from(i.1)) } else { 0 }),
            GL_IMAGE_COMPATIBILITY_CLASS => v1(if image_ok { image.map_or(none, |i| i64::from(i.2)) } else { none }),
            GL_IMAGE_PIXEL_FORMAT => v1(if image_ok { image.map_or(none, |i| i64::from(i.3)) } else { none }),
            GL_IMAGE_PIXEL_TYPE => v1(if image_ok { image.map_or(none, |i| i64::from(i.4)) } else { none }),
            GL_IMAGE_FORMAT_COMPATIBILITY_TYPE => v1(if info.is_some() && texture && !buffer { i64::from(GL_IMAGE_FORMAT_COMPATIBILITY_BY_SIZE) } else { none }),
            // WebGPU cannot sample an image while it is a depth / stencil attachment.
            GL_SIMULTANEOUS_TEXTURE_AND_DEPTH_TEST
            | GL_SIMULTANEOUS_TEXTURE_AND_STENCIL_TEST
            | GL_SIMULTANEOUS_TEXTURE_AND_DEPTH_WRITE
            | GL_SIMULTANEOUS_TEXTURE_AND_STENCIL_WRITE => v1(none),
            GL_TEXTURE_COMPRESSED => v1(i64::from(info.is_some_and(|i| i.compressed.is_some()))),
            GL_TEXTURE_COMPRESSED_BLOCK_WIDTH => v1(info.and_then(|i| i.compressed).map_or(0, |c| i64::from(c.block_width))),
            GL_TEXTURE_COMPRESSED_BLOCK_HEIGHT => v1(info.and_then(|i| i.compressed).map_or(0, |c| i64::from(c.block_height))),
            GL_TEXTURE_COMPRESSED_BLOCK_SIZE => v1(info.and_then(|i| i.compressed).map_or(0, |c| i64::from(c.block_bytes))),
            GL_CLEAR_BUFFER => v1(yes(info.is_some() && buffer_texel_size(fmt) > 0)),
            GL_CLEAR_TEXTURE => v1(yes(info.is_some_and(|i| i.compressed.is_none()) && texture && !buffer && !GENERIC_COMPRESSED.contains(&fmt))),
            GL_TEXTURE_VIEW => v1(yes(info.is_some() && texture && !buffer && view_class(sized).is_some())),
            GL_VIEW_COMPATIBILITY_CLASS => {
                let c = if info.is_some() && texture && !buffer { view_class(sized) } else { None };
                v1(c.and_then(view_class_enum).map_or(none, i64::from))
            }
            _ => v1(0),
        }
    }
}
