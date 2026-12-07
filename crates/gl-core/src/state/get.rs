//! `glGet*` of the raster / fragment-operation / viewport state (the cases of `GL46.getParameter` in
//! `src/gl/context.ts` that read it), the indexed queries of that state (`src/gl/state/get-indexed.ts`) and
//! `glGetMultisamplefv`.

use super::raster::{FSR_MAX_TEXEL, FSR_MIN_TEXEL};
use super::{MAX_DRAW_BUFFERS, MAX_VIEWPORTS};
use crate::context::Profile;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

impl Context {
    /// `GL_COMPRESSED_TEXTURE_FORMATS` (TS `compressedFormats` of `src/gl/state/get.ts`).
    pub(crate) fn compressed_formats(&self) -> Vec<GLenum> {
        use gpu::Feature;
        let f = self.adapter.features();
        let (es, native) = (self.is_es(), self.is_native_es());
        let mut out = Vec::new();
        if es {
            // OpenGL ES contexts (WebGL layer): unchanged list.
            if f.has(Feature::TextureCompressionBc) {
                out.extend([
                    GL_COMPRESSED_RED_RGTC1,
                    GL_COMPRESSED_SIGNED_RED_RGTC1,
                    GL_COMPRESSED_RG_RGTC2,
                    GL_COMPRESSED_SIGNED_RG_RGTC2,
                    GL_COMPRESSED_RGBA_BPTC_UNORM,
                    GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM,
                    GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT,
                    GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT,
                ]);
            }
            // GL_EXT_texture_compression_s3tc (native ES, advertised with the BC feature): the four DXT formats.
            if native && f.has(Feature::TextureCompressionBc) {
                out.extend([0x83F0, 0x83F1, 0x83F2, 0x83F3]);
            }
            // ETC2 / EAC are core in ES 3.0 and ASTC LDR in ES 3.2; both are decoded on upload without the feature.
            if f.has(Feature::TextureCompressionAstc) || native {
                for i in 0..14 {
                    out.extend([0x93B0 + i, 0x93D0 + i]);
                }
            }
            if native {
                out.push(0x8D64); // ETC1_RGB8_OES
            }
        } else {
            // At least the 18 of table 23.55: BPTC, FXT1 and ETC2 / EAC below, and S3TC (not DXT1 with alpha, nor sRGB). Not RGTC: GL 4.6 section 8.5 enumerates
            // the formats for general-purpose use, and one or two channels are a restriction to know of. A device without the formats has them decoded on upload.
            out.extend([0x83F0, 0x83F2, 0x83F3]);
            out.extend([
                GL_COMPRESSED_RGBA_BPTC_UNORM,
                GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM,
                GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT,
                GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT,
            ]);
        }
        // 3DFX_texture_compression_FXT1 (general purpose: listed, as Mesa).
        if !es {
            out.extend([0x86B0, 0x86B1]);
        }
        if f.has(Feature::TextureCompressionEtc2) || native || !es {
            out.extend([
                GL_COMPRESSED_RGB8_ETC2,
                GL_COMPRESSED_SRGB8_ETC2,
                GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2,
                GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2,
                GL_COMPRESSED_RGBA8_ETC2_EAC,
                GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC,
                GL_COMPRESSED_R11_EAC,
                GL_COMPRESSED_SIGNED_R11_EAC,
                GL_COMPRESSED_RG11_EAC,
                GL_COMPRESSED_SIGNED_RG11_EAC,
            ]);
        }
        out
    }
}

/// The state values of `pname`, or `None` when this subsystem does not own it.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    use Value::*;
    let es = ctx.attribs.profile == Profile::Es;
    let s = &ctx.state;
    let f = &s.frag;
    let r = &s.raster;
    let one = |v: Value| Some(Ok(Values::new(&[v])));
    let flt = |v: f32| Float(f64::from(v));
    let b0 = &f.blend[0];
    // EXT_stencil_two_side: with the extension's test enabled, the plain stencil queries read the active face.
    let sf = if s.enabled(GL_STENCIL_TEST_TWO_SIDE_EXT) == Some(true) && f.active_stencil_face == GL_BACK { &f.stencil_back } else { &f.stencil_front };
    match pname {
        GL_VIEWPORT => Some(Ok(Values::new(&s.viewport.map(flt)))),
        GL_SCISSOR_BOX => Some(Ok(Values::new(&s.scissor.map(|v| Int(i64::from(v)))))),
        GL_DEPTH_RANGE => Some(Ok(Values::new(&s.vp.depth_range.map(|v| Normalized(f64::from(v)))))),
        GL_COLOR_WRITEMASK => Some(Ok(Values::new(&b0.color_mask.map(Bool)))),
        GL_DEPTH_FUNC => one(Enum(f.depth_func)),
        GL_BLEND_COLOR => {
            let clamp = ctx.border_query_clamped();
            Some(Ok(Values::new(&f.blend_color.map(|v| Normalized(f64::from(if clamp { v.clamp(0.0, 1.0) } else { v }))))))
        }
        // ARB_timer_query: the CPU clock the timestamp queries use (nanoseconds since the Unix epoch).
        GL_TIMESTAMP => one(Int(i64::try_from(crate::clock::now_ns()).unwrap_or(i64::MAX))),
        GL_NUM_COMPRESSED_TEXTURE_FORMATS => one(Int(ctx.compressed_formats().len() as i64)),
        GL_COMPRESSED_TEXTURE_FORMATS => Some(Ok(Values::new(&ctx.compressed_formats().into_iter().map(Enum).collect::<Vec<_>>()))),
        GL_PRIMITIVE_BOUNDING_BOX if es => Some(Ok(Values::new(&f.primitive_bounding_box.map(flt)))),
        // GL_BLEND_SRC / GL_BLEND_DST (GL 1.0 names, still core enumerants) alias the RGB factors.
        GL_BLEND_SRC | GL_BLEND_SRC_RGB => one(Enum(b0.src_rgb)),
        GL_BLEND_DST | GL_BLEND_DST_RGB => one(Enum(b0.dst_rgb)),
        GL_BLEND_SRC_ALPHA => one(Enum(b0.src_alpha)),
        GL_BLEND_DST_ALPHA => one(Enum(b0.dst_alpha)),
        GL_BLEND_EQUATION_RGB => one(Enum(b0.eq_rgb)),
        GL_BLEND_EQUATION_ALPHA => one(Enum(b0.eq_alpha)),
        // NV_blend_equation_advanced: the overlap mode of the advanced equations.
        GL_BLEND_OVERLAP_NV => one(Enum(f.blend_overlap)),
        GL_BLEND_PREMULTIPLIED_SRC_NV => one(Bool(f.blend_premultiplied)),
        GL_ACTIVE_STENCIL_FACE_EXT if !es => one(Enum(f.active_stencil_face)),
        GL_STENCIL_FUNC => one(Enum(sf.func)),
        GL_STENCIL_REF => one(Int(i64::from(sf.reference))),
        // Masks are reported as the signed 32-bit value (an all-ones mask reads back as -1), as drivers do.
        GL_STENCIL_VALUE_MASK => one(Mask(sf.value_mask)),
        GL_STENCIL_WRITEMASK => one(Mask(sf.write_mask)),
        GL_STENCIL_FAIL => one(Enum(sf.fail)),
        GL_STENCIL_PASS_DEPTH_FAIL => one(Enum(sf.zfail)),
        GL_STENCIL_PASS_DEPTH_PASS => one(Enum(sf.zpass)),
        GL_STENCIL_BACK_FUNC => one(Enum(f.stencil_back.func)),
        GL_STENCIL_BACK_REF => one(Int(i64::from(f.stencil_back.reference))),
        GL_STENCIL_BACK_VALUE_MASK => one(Mask(f.stencil_back.value_mask)),
        GL_STENCIL_BACK_WRITEMASK => one(Mask(f.stencil_back.write_mask)),
        GL_STENCIL_BACK_FAIL => one(Enum(f.stencil_back.fail)),
        GL_STENCIL_BACK_PASS_DEPTH_FAIL => one(Enum(f.stencil_back.zfail)),
        GL_STENCIL_BACK_PASS_DEPTH_PASS => one(Enum(f.stencil_back.zpass)),
        GL_CULL_FACE_MODE => one(Enum(r.cull_face)),
        GL_FRONT_FACE => one(Enum(r.front_face)),
        // (The compatibility profile reports the front and back modes separately: `compat::legacy_state`.)
        GL_POLYGON_MODE => Some(Ok(Values::new(&[Enum(r.polygon_mode), Enum(r.polygon_mode)]))),
        GL_POLYGON_OFFSET_FACTOR => one(flt(r.polygon_offset_factor)),
        GL_POLYGON_OFFSET_UNITS => one(flt(r.polygon_offset_units)),
        GL_POLYGON_OFFSET_CLAMP => one(flt(r.polygon_offset_clamp)),
        GL_LINE_WIDTH => one(flt(r.line_width)),
        GL_POINT_SIZE => one(flt(r.point_size)),
        GL_SAMPLE_COVERAGE_VALUE => one(flt(f.sample_coverage.0)),
        GL_SAMPLE_COVERAGE_INVERT => one(Bool(f.sample_coverage.1)),
        GL_SAMPLE_MASK_VALUE => one(Int(i64::from(f.sample_mask as i32))),
        GL_SHADING_RATE_EXT => one(Enum(r.shading_rate)),
        GL_MIN_FRAGMENT_SHADING_RATE_ATTACHMENT_TEXEL_WIDTH_EXT | GL_MIN_FRAGMENT_SHADING_RATE_ATTACHMENT_TEXEL_HEIGHT_EXT => {
            one(Int(i64::from(FSR_MIN_TEXEL)))
        }
        GL_MAX_FRAGMENT_SHADING_RATE_ATTACHMENT_TEXEL_WIDTH_EXT | GL_MAX_FRAGMENT_SHADING_RATE_ATTACHMENT_TEXEL_HEIGHT_EXT => {
            one(Int(i64::from(FSR_MAX_TEXEL)))
        }
        GL_MAX_FRAGMENT_SHADING_RATE_ATTACHMENT_TEXEL_ASPECT_RATIO_EXT => one(Int(i64::from(FSR_MAX_TEXEL / FSR_MIN_TEXEL))),
        // Layered attachments: each framebuffer layer / view reads its own layer.
        GL_MAX_FRAGMENT_SHADING_RATE_ATTACHMENT_LAYERS_EXT => one(Int(ctx.adapter.limits().max_texture_array_layers.min(i32::MAX as u64) as i64)),
        GL_FRAGMENT_SHADING_RATE_NON_TRIVIAL_COMBINERS_SUPPORTED_EXT | GL_FRAGMENT_SHADING_RATE_PRIMITIVE_RATE_WITH_MULTI_VIEWPORT_SUPPORTED_EXT => {
            one(Bool(true))
        }
        // A coarse fragment runs one invocation per pixel: per-pixel depth / sample mask outputs could differ.
        GL_FRAGMENT_SHADING_RATE_WITH_SHADER_DEPTH_STENCIL_WRITES_SUPPORTED_EXT
        | GL_FRAGMENT_SHADING_RATE_WITH_SAMPLE_MASK_SUPPORTED_EXT
        | GL_FRAGMENT_SHADING_RATE_ATTACHMENT_WITH_DEFAULT_FRAMEBUFFER_SUPPORTED_EXT => one(Bool(false)),
        GL_PRIMITIVE_RESTART_INDEX => one(Int(i64::from(r.primitive_restart_index))),
        GL_PROVOKING_VERTEX => one(Enum(r.provoking_vertex)),
        GL_CLIP_ORIGIN => one(Enum(r.clip_origin)),
        GL_CLIP_DEPTH_MODE => one(Enum(r.clip_depth_mode)),
        GL_MIN_SAMPLE_SHADING_VALUE => one(flt(f.min_sample_shading)),
        GL_PATCH_VERTICES => one(Int(i64::from(r.patch_vertices))),
        GL_PATCH_DEFAULT_OUTER_LEVEL => Some(Ok(Values::new(&r.patch_default_outer.map(flt)))),
        GL_PATCH_DEFAULT_INNER_LEVEL => Some(Ok(Values::new(&r.patch_default_inner.map(flt)))),
        GL_LOGIC_OP_MODE => one(Enum(f.logic_op)),
        GL_POINT_FADE_THRESHOLD_SIZE => one(flt(r.point_fade_threshold)),
        GL_POINT_SPRITE_COORD_ORIGIN => one(Enum(r.point_sprite_coord_origin)),
        GL_DEPTH_BOUNDS_EXT if !es => Some(Ok(Values::new(&s.vp.depth_bounds.map(Float)))),
        GL_ALPHA_TO_COVERAGE_DITHER_MODE_NV if !es => one(Enum(f.a2c_dither_mode)),
        GL_WINDOW_RECTANGLE_MODE_EXT if !es => one(Enum(s.vp.window_rect_mode)),
        GL_MAX_WINDOW_RECTANGLES_EXT if !es => one(Int(super::viewport::MAX_WINDOW_RECTANGLES as i64)),
        GL_NUM_WINDOW_RECTANGLES_EXT if !es => one(Int(s.vp.window_rects.len() as i64)),
        _ => None,
    }
}

/// The indexed state values of `pname` (`glGet*i_v`), or `None` when this subsystem does not own it.
pub(crate) fn get_indexed(ctx: &mut Context, pname: GLenum, index: u32) -> Option<GlResult<Values>> {
    use Value::*;
    let compat = ctx.attribs.profile == Profile::Compatibility;
    // Compatibility profile (ARB_draw_buffers_blend / EXT_draw_buffers2): GL_BLEND_SRC / DST are the RGB factors.
    let pname = match pname {
        GL_BLEND_SRC if compat => GL_BLEND_SRC_RGB,
        GL_BLEND_DST if compat => GL_BLEND_DST_RGB,
        p => p,
    };
    let i = index as usize;
    // Index ranges of the non-buffer indexed state (GL 4.6 section 22.1: out of range is INVALID_VALUE).
    let range = |n: usize| -> Option<GlResult<Values>> {
        (i >= n).then(|| Err(GlError::invalid_value(format!("glGet*i_v: index {index} out of range"))))
    };
    let s = &ctx.state;
    let flt = |v: f32| Float(f64::from(v));
    let one = |v: Value| Some(Ok(Values::new(&[v])));
    match pname {
        GL_BLEND | GL_COLOR_WRITEMASK | GL_BLEND_SRC_RGB | GL_BLEND_DST_RGB | GL_BLEND_SRC_ALPHA | GL_BLEND_DST_ALPHA | GL_BLEND_EQUATION_RGB
        | GL_BLEND_EQUATION_ALPHA => {
            if let Some(e) = range(MAX_DRAW_BUFFERS) {
                return Some(e);
            }
            let b = &s.frag.blend[i];
            match pname {
                GL_BLEND => one(Bool(b.enabled)),
                GL_COLOR_WRITEMASK => Some(Ok(Values::new(&b.color_mask.map(Bool)))),
                GL_BLEND_SRC_RGB => one(Enum(b.src_rgb)),
                GL_BLEND_DST_RGB => one(Enum(b.dst_rgb)),
                GL_BLEND_SRC_ALPHA => one(Enum(b.src_alpha)),
                GL_BLEND_DST_ALPHA => one(Enum(b.dst_alpha)),
                GL_BLEND_EQUATION_RGB => one(Enum(b.eq_rgb)),
                _ => one(Enum(b.eq_alpha)),
            }
        }
        GL_VIEWPORT | GL_SCISSOR_BOX | GL_DEPTH_RANGE | GL_SCISSOR_TEST | GL_VIEWPORT_SWIZZLE_X_NV..=GL_VIEWPORT_SWIZZLE_W_NV => {
            if let Some(e) = range(MAX_VIEWPORTS) {
                return Some(e);
            }
            let vp = &s.vp;
            match pname {
                GL_VIEWPORT => Some(Ok(Values::new(&vp.viewports[i].map(flt)))),
                GL_SCISSOR_BOX => Some(Ok(Values::new(&vp.scissors[i].map(|v| Int(i64::from(v)))))),
                // (Converted as a plain float: piglit arb_viewport_array-queries expects GetIntegeri_v to match GetFloati_v rounded,
                // as Mesa does, although GL 4.6 2.2.2 maps depth range values to the full integer range.)
                GL_DEPTH_RANGE => Some(Ok(Values::new(&vp.depth_ranges[i].map(flt)))),
                GL_SCISSOR_TEST => one(Bool(vp.scissor_tests[i])),
                _ => one(Enum(vp.swizzles[i][(pname - GL_VIEWPORT_SWIZZLE_X_NV) as usize])),
            }
        }
        GL_WINDOW_RECTANGLE_EXT => {
            if let Some(e) = range(super::viewport::MAX_WINDOW_RECTANGLES) {
                return Some(e);
            }
            let r = s.vp.window_rects.get(i).copied().unwrap_or([0; 4]);
            Some(Ok(Values::new(&r.map(|v| Int(i64::from(v))))))
        }
        GL_SAMPLE_MASK_VALUE => {
            if let Some(e) = range(1) {
                return Some(e);
            }
            // GLint state (bit pattern): sign-extended like any other integer state.
            one(Int(i64::from(s.frag.sample_mask as i32)))
        }
        _ => None,
    }
}

