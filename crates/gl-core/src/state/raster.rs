//! Rasterization state: culling, polygon mode / offset, line and point parameters, shading rate, primitive restart,
//! provoking vertex, clip control and patch parameters. Port of `src/gl/state/raster.ts` (hints and pixel store stay
//! in `state.rs`; the stencil `faces` helper is in `fragment_ops.rs`).

use crate::context::Profile;
use crate::enums::*;
use crate::types::*;
use crate::{Context, GlError, GlResult};

/// NV_fill_rectangle polygon mode.
pub(crate) const GL_FILL_RECTANGLE_NV_MODE: GLenum = GL_FILL_RECTANGLE_NV;

/// EXT_fragment_shading_rate: packed rate (log2 width << 2 | log2 height, as gl_ShadingRateEXT) of each rate enum.
/// Every rate up to 4x4 is supported (the fragment shader emulates coarse fragments).
pub(crate) const SHADING_RATES: [(GLenum, u32); 9] = [
    (GL_SHADING_RATE_1X1_PIXELS_EXT, 0),
    (GL_SHADING_RATE_1X2_PIXELS_EXT, 1),
    (GL_SHADING_RATE_1X4_PIXELS_EXT, 2),
    (GL_SHADING_RATE_2X1_PIXELS_EXT, 4),
    (GL_SHADING_RATE_2X2_PIXELS_EXT, 5),
    (GL_SHADING_RATE_2X4_PIXELS_EXT, 6),
    (GL_SHADING_RATE_4X1_PIXELS_EXT, 8),
    (GL_SHADING_RATE_4X2_PIXELS_EXT, 9),
    (GL_SHADING_RATE_4X4_PIXELS_EXT, 10),
];

/// Shading rate combiner operations, in the order of `FsrOptions.ops` (keep, replace, min, max, mul).
pub(crate) const SHADING_RATE_COMBINERS: [GLenum; 5] = [
    GL_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_EXT,
    GL_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_EXT,
    GL_FRAGMENT_SHADING_RATE_COMBINER_OP_MIN_EXT,
    GL_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_EXT,
    GL_FRAGMENT_SHADING_RATE_COMBINER_OP_MUL_EXT,
];

/// Range of the region each shading rate attachment texel covers (powers of two).
pub(crate) const FSR_MIN_TEXEL: u32 = 8;
pub(crate) const FSR_MAX_TEXEL: u32 = 32;

/// Rasterization state of a context (TS context-base.ts fields).
#[derive(Clone, Debug)]
pub(crate) struct Raster {
    pub cull_face: GLenum,
    pub front_face: GLenum,
    /// GL_FILL, GL_LINE, GL_POINT or GL_FILL_RECTANGLE_NV (TS `polygonModeValue`).
    pub polygon_mode: GLenum,
    pub polygon_offset_factor: f32,
    pub polygon_offset_units: f32,
    pub polygon_offset_clamp: f32,
    pub line_width: f32,
    pub point_size: f32,
    pub point_fade_threshold: f32,
    pub point_sprite_coord_origin: GLenum,
    pub shading_rate: GLenum,
    pub shading_rate_combiners: [GLenum; 2],
    pub primitive_restart_index: u32,
    pub provoking_vertex: GLenum,
    pub clip_origin: GLenum,
    pub clip_depth_mode: GLenum,
    pub patch_vertices: i32,
    pub patch_default_outer: [f32; 4],
    pub patch_default_inner: [f32; 2],
}

impl Default for Raster {
    fn default() -> Self {
        Raster {
            cull_face: GL_BACK,
            front_face: GL_CCW,
            polygon_mode: GL_FILL,
            polygon_offset_factor: 0.0,
            polygon_offset_units: 0.0,
            polygon_offset_clamp: 0.0,
            line_width: 1.0,
            point_size: 1.0,
            point_fade_threshold: 1.0,
            point_sprite_coord_origin: GL_UPPER_LEFT,
            shading_rate: GL_SHADING_RATE_1X1_PIXELS_EXT,
            shading_rate_combiners: [GL_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_EXT; 2],
            primitive_restart_index: 0,
            provoking_vertex: GL_LAST_VERTEX_CONVENTION,
            clip_origin: GL_LOWER_LEFT,
            clip_depth_mode: GL_NEGATIVE_ONE_TO_ONE,
            patch_vertices: 3,
            patch_default_outer: [1.0; 4],
            patch_default_inner: [1.0; 2],
        }
    }
}

impl Context {
    pub fn cull_face(&mut self, mode: GLenum) -> GlResult<()> {
        if !matches!(mode, GL_FRONT | GL_BACK | GL_FRONT_AND_BACK) {
            return Err(GlError::invalid_enum("glCullFace: invalid mode"));
        }
        self.state.raster.cull_face = mode;
        Ok(())
    }

    pub fn front_face(&mut self, mode: GLenum) -> GlResult<()> {
        if mode != GL_CW && mode != GL_CCW {
            return Err(GlError::invalid_enum("glFrontFace: invalid mode"));
        }
        self.state.raster.front_face = mode;
        Ok(())
    }

    /// `glPolygonMode` (core: GL_FRONT_AND_BACK only; the compatibility profile's per-face modes are phase 5).
    pub fn polygon_mode(&mut self, face: GLenum, mode: GLenum) -> GlResult<()> {
        // Compatibility profile: FRONT / BACK separately (`compat/legacy_state.rs`).
        if self.is_compat() {
            return self.compat_polygon_mode(face, mode);
        }
        if face != GL_FRONT_AND_BACK {
            return Err(GlError::invalid_enum("glPolygonMode: face must be GL_FRONT_AND_BACK"));
        }
        let ok = matches!(mode, GL_POINT | GL_LINE | GL_FILL) || (mode == GL_FILL_RECTANGLE_NV_MODE && self.attribs.profile != Profile::Es);
        if !ok {
            return Err(GlError::invalid_enum("glPolygonMode: invalid mode"));
        }
        self.state.raster.polygon_mode = mode;
        Ok(())
    }

    pub fn polygon_offset(&mut self, factor: f32, units: f32, clamp: f32) {
        let r = &mut self.state.raster;
        (r.polygon_offset_factor, r.polygon_offset_units, r.polygon_offset_clamp) = (factor, units, clamp);
    }

    pub fn line_width(&mut self, width: f32) -> GlResult<()> {
        if width.is_nan() || width <= 0.0 {
            return Err(GlError::invalid_value("glLineWidth: width must be positive"));
        }
        // (A forward-compatible core context has no wide lines: OpenGL 4.6 appendix E.2.1.)
        if width > 1.0 && self.forward_compatible_core() {
            return Err(GlError::invalid_value("glLineWidth: wide lines are removed from a forward-compatible context"));
        }
        self.state.raster.line_width = width;
        Ok(())
    }

    pub fn point_size(&mut self, size: f32) -> GlResult<()> {
        if size.is_nan() || size <= 0.0 {
            return Err(GlError::invalid_value("glPointSize: size must be positive"));
        }
        self.state.raster.point_size = size;
        Ok(())
    }

    /// `glPointParameter{f,i}{,v}` (core pnames; the compatibility profile's size min / max / attenuation are phase 5).
    pub fn point_parameter(&mut self, pname: GLenum, param: f32) -> GlResult<()> {
        if let Some(r) = self.compat_point_parameter(pname, f64::from(param)) {
            return r;
        }
        match pname {
            GL_POINT_FADE_THRESHOLD_SIZE => {
                if !(param >= 0.0) {
                    return Err(GlError::invalid_value("glPointParameter: negative fade threshold"));
                }
                self.state.raster.point_fade_threshold = param;
                Ok(())
            }
            GL_POINT_SPRITE_COORD_ORIGIN => {
                let p = param as GLenum;
                if f64::from(param) != f64::from(p) || (p != GL_LOWER_LEFT && p != GL_UPPER_LEFT) {
                    return Err(GlError::invalid_enum("glPointParameter: invalid sprite coordinate origin"));
                }
                self.state.raster.point_sprite_coord_origin = p;
                Ok(())
            }
            _ => Err(GlError::invalid_enum("glPointParameter: invalid pname")),
        }
    }

    /// `glGetFragmentShadingRatesEXT`: the supported rates (every rate for every sample count), at most `max_count`.
    pub fn fragment_shading_rates(&mut self, _samples: GLsizei, max_count: GLsizei) -> GlResult<Vec<GLenum>> {
        if max_count < 0 {
            return Err(GlError::invalid_value("glGetFragmentShadingRatesEXT: negative maxCount"));
        }
        Ok(SHADING_RATES.iter().map(|r| r.0).take(max_count as usize).collect())
    }

    pub fn shading_rate(&mut self, rate: GLenum) -> GlResult<()> {
        if !SHADING_RATES.iter().any(|r| r.0 == rate) {
            return Err(GlError::invalid_enum("glShadingRateEXT: invalid rate"));
        }
        self.state.raster.shading_rate = rate;
        Ok(())
    }

    pub fn shading_rate_combiner_ops(&mut self, op0: GLenum, op1: GLenum) -> GlResult<()> {
        if !SHADING_RATE_COMBINERS.contains(&op0) {
            return Err(GlError::invalid_enum("glShadingRateCombinerOpsEXT: invalid combinerOp0"));
        }
        if !SHADING_RATE_COMBINERS.contains(&op1) {
            return Err(GlError::invalid_enum("glShadingRateCombinerOpsEXT: invalid combinerOp1"));
        }
        self.state.raster.shading_rate_combiners = [op0, op1];
        Ok(())
    }

    pub fn primitive_restart_index(&mut self, index: GLuint) {
        self.state.raster.primitive_restart_index = index;
    }

    pub fn provoking_vertex(&mut self, mode: GLenum) -> GlResult<()> {
        if mode != GL_FIRST_VERTEX_CONVENTION && mode != GL_LAST_VERTEX_CONVENTION {
            return Err(GlError::invalid_enum("glProvokingVertex: invalid mode"));
        }
        self.state.raster.provoking_vertex = mode;
        Ok(())
    }

    pub fn clip_control(&mut self, origin: GLenum, depth: GLenum) -> GlResult<()> {
        if (origin != GL_LOWER_LEFT && origin != GL_UPPER_LEFT) || (depth != GL_NEGATIVE_ONE_TO_ONE && depth != GL_ZERO_TO_ONE) {
            return Err(GlError::invalid_enum("glClipControl: invalid value"));
        }
        self.state.raster.clip_origin = origin;
        self.state.raster.clip_depth_mode = depth;
        Ok(())
    }

    pub fn patch_parameteri(&mut self, pname: GLenum, value: GLint) -> GlResult<()> {
        if pname != GL_PATCH_VERTICES {
            return Err(GlError::invalid_enum("glPatchParameteri: invalid pname"));
        }
        if value <= 0 || value > 32 {
            return Err(GlError::invalid_value("glPatchParameteri: invalid patch size"));
        }
        self.state.raster.patch_vertices = value;
        Ok(())
    }

    /// `glPatchParameterfv` (`values` holds 4 (outer) or 2 (inner) levels).
    pub fn patch_parameterfv(&mut self, pname: GLenum, values: &[f32]) -> GlResult<()> {
        let r = &mut self.state.raster;
        match pname {
            GL_PATCH_DEFAULT_OUTER_LEVEL => {
                for (d, s) in r.patch_default_outer.iter_mut().zip(values) {
                    *d = *s;
                }
            }
            GL_PATCH_DEFAULT_INNER_LEVEL => {
                for (d, s) in r.patch_default_inner.iter_mut().zip(values) {
                    *d = *s;
                }
            }
            _ => return Err(GlError::invalid_enum("glPatchParameterfv: invalid pname")),
        }
        Ok(())
    }

    /// `glFramebufferShadingRateEXT`.
    #[allow(clippy::too_many_arguments)]
    pub fn framebuffer_shading_rate(&mut self, target: GLenum, attachment: GLenum, texture: u32, base_layer: i32, num_layers: i32, texel_width: i32, texel_height: i32) -> GlResult<()> {
        let cmd = "glFramebufferShadingRateEXT";
        let fb = self.fb_of_target(target, cmd)?;
        if attachment != GL_SHADING_RATE_ATTACHMENT_EXT {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid attachment")));
        }
        if fb == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: the default framebuffer has no shading rate attachment")));
        }
        if texture == 0 {
            if let Some(f) = self.framebuffers.objects.get_mut(fb) {
                f.shading_rate = None;
            }
            return Ok(());
        }
        let max_layers = self.limits().max_texture_array_layers as i64;
        let (base, n, tw, th) = (i64::from(base_layer), i64::from(num_layers), i64::from(texel_width), i64::from(texel_height));
        {
            let share = self.share_ref();
            let t = share.lock();
            let Some(tex) = t.textures.get(texture).filter(|x| x.immutable) else {
                return Err(GlError::invalid_value(format!("{cmd}: texture is not an immutable texture")));
            };
            if base < 0 || base >= max_layers {
                return Err(GlError::invalid_value(format!("{cmd}: baseLayer must be less than GL_MAX_FRAGMENT_SHADING_RATE_ATTACHMENT_LAYERS_EXT")));
            }
            if n < 0 || n > max_layers {
                return Err(GlError::invalid_value(format!("{cmd}: numLayers exceeds GL_MAX_FRAGMENT_SHADING_RATE_ATTACHMENT_LAYERS_EXT")));
            }
            let (min, max) = (i64::from(FSR_MIN_TEXEL), i64::from(FSR_MAX_TEXEL));
            let pow2 = |v: i64| v > 0 && (v & (v - 1)) == 0;
            if !pow2(tw) || !pow2(th) || tw < min || tw > max || th < min || th > max {
                return Err(GlError::invalid_value(format!("{cmd}: texel size must be a power of two in [{FSR_MIN_TEXEL}, {FSR_MAX_TEXEL}]")));
            }
            if tw / th > max / min || th / tw > max / min {
                return Err(GlError::invalid_value(format!("{cmd}: texel aspect ratio too large")));
            }
            if !matches!(tex.target, GL_TEXTURE_2D | GL_TEXTURE_2D_ARRAY) || tex.format.map(|f| f.gpu) != Some(gpu::TextureFormat::R8Uint) {
                return Err(GlError::invalid_operation(format!("{cmd}: the texture must be a GL_R8UI 2D or 2D array texture")));
            }
            let layers = if tex.target == GL_TEXTURE_2D_ARRAY { i64::from(tex.depth) } else { 1 };
            if base >= layers {
                return Err(GlError::invalid_value(format!("{cmd}: baseLayer is not a layer of the texture")));
            }
        }
        if let Some(f) = self.framebuffers.objects.get_mut(fb) {
            f.shading_rate = Some(crate::framebuffers::ShadingRateAttachment { texture, base_layer: base as u32, num_layers: n as u32, texel_width: tw as u32, texel_height: th as u32 });
        }
        Ok(())
    }
}
