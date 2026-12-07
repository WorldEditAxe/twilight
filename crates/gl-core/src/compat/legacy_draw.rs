//! The compatibility rasterization of draws (port of the `draw` override of `src/gl/context-legacy.ts` and of
//! `finalPrimitive` / `rasterFor` of `src/gl/compat/select-feedback.ts`): polygon modes per face (draws split by
//! mode, polygons drawn as lines / points filtered by facing and culling), polygon and line stipple, line / point /
//! polygon smoothing and the multisample point discs.
//!
//! Rust has no inheritance: [`Context::legacy_draw_override`] runs from `draw_pre_hook` (draw/hooks.rs) after the
//! legacy vertex array override; the draws it makes itself re-enter [`Context::draw`] with
//! `draw.legacy_raster` set (which makes the override stand aside, as TS `this.legacyRaster` does).

use std::sync::Arc;

use gl_shader::linker::{LineStipple, ModuleOptions};
use gl_shader::pulling::FaceFilter;
use gl_shader::translator::stage_types::{GsOutput, TessDomain};
use gl_shader::translator::ShaderStage;

use crate::draw::{ActiveStages, DrawOpts, LegacyRaster};
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The kind of primitive rasterized for a draw (TS `finalPrimitive`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FinalPrim {
    Tri,
    Line,
    Point,
}

fn is_tri_mode(mode: GLenum) -> bool {
    matches!(mode, GL_TRIANGLES | GL_TRIANGLE_STRIP | GL_TRIANGLE_FAN)
}

fn is_line_mode(mode: GLenum) -> bool {
    matches!(mode, GL_LINES | GL_LINE_STRIP | GL_LINE_LOOP)
}

impl Context {
    /// Whether a legacy capability (`GL_LINE_STIPPLE`, `GL_POLYGON_STIPPLE`, `GL_POINT_SMOOTH`) is enabled.
    fn legacy_cap(&self, cap: GLenum) -> bool {
        super::legacy_state::is_enabled(self, cap).and_then(Result::ok).unwrap_or(false)
    }

    /// The kind of primitive rasterized for a draw: the geometry shader's output, the tessellation output, or the
    /// draw's (TS `finalPrimitive`).
    pub(crate) fn final_primitive(&self, mode: GLenum, st: &ActiveStages) -> Option<FinalPrim> {
        if let Some(gs) = st.gs {
            if let Some(o) = self.with_stage(gs, ShaderStage::Geometry, |s| s.geometry.as_ref().map(|g| g.output)).flatten() {
                return Some(match o {
                    GsOutput::TriangleStrip => FinalPrim::Tri,
                    GsOutput::LineStrip => FinalPrim::Line,
                    GsOutput::Points => FinalPrim::Point,
                });
            }
        }
        if let Some(tes) = st.tes {
            if let Some((point_mode, domain)) = self.with_stage(tes, ShaderStage::TessEvaluation, |s| s.tess.as_ref().map(|t| (t.point_mode, t.domain))).flatten() {
                return Some(if point_mode {
                    FinalPrim::Point
                } else if domain == TessDomain::Isolines {
                    FinalPrim::Line
                } else {
                    FinalPrim::Tri
                });
            }
        }
        if is_tri_mode(mode) {
            Some(FinalPrim::Tri)
        } else if is_line_mode(mode) {
            Some(FinalPrim::Line)
        } else if mode == GL_POINTS {
            Some(FinalPrim::Point)
        } else {
            None
        }
    }

    /// Rasterization extras of primitives rasterized as polygons (`GL_FILL`), lines or points (TS `rasterFor`).
    pub(crate) fn raster_for(&self, mode: GLenum, plain: bool) -> LegacyRaster {
        let mut r = LegacyRaster::default();
        let mut key: Vec<String> = Vec::new();
        let mut fs: Vec<Arc<dyn Fn(&mut ModuleOptions) + Send + Sync>> = Vec::new();
        let on = |c: GLenum| self.state.enabled(c) == Some(true);
        let samples = self.fb_sample_info(self.framebuffers.draw).0;
        // GL 4.6 14.3.1: multisample rasterization (MULTISAMPLE enabled, SAMPLE_BUFFERS 1) ignores smoothing.
        let smoothing = !(on(GL_MULTISAMPLE) && samples > 1);
        if mode == GL_FILL {
            if plain && smoothing && on(GL_POLYGON_SMOOTH) {
                r.polygon_smooth = true;
                fs.push(Arc::new(|m| m.polygon_smooth = true));
                key.push("pgsm".into());
            }
            if self.legacy_cap(GL_POLYGON_STIPPLE) {
                let pat = self.polygon_stipple_pattern();
                let mut rows: Vec<i64> = Vec::with_capacity(32);
                for y in 0..32usize {
                    let mut w: u32 = 0;
                    for x in 0..32usize {
                        if pat.get(y * 32 + x).copied().unwrap_or(0) != 0 {
                            w |= 1 << x;
                        }
                    }
                    rows.push(i64::from(w));
                }
                key.push(format!("ps{}", rows.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(".")));
                fs.push(Arc::new(move |m| m.polygon_stipple = Some(rows.clone())));
            }
        } else if mode == GL_LINE && plain {
            let stipple = self.legacy_cap(GL_LINE_STIPPLE);
            let smooth = smoothing && on(GL_LINE_SMOOTH);
            if stipple || smooth {
                r.line_coord = true;
                r.line_smooth = smooth;
                if stipple {
                    let (pattern, factor) = (i64::from(self.compat.stipple.line_pattern), i64::from(self.compat.stipple.line_factor));
                    fs.push(Arc::new(move |m| m.line_stipple = Some(LineStipple { pattern, factor })));
                    key.push(format!("ls{pattern}x{factor}"));
                }
                if smooth {
                    fs.push(Arc::new(|m| m.line_smooth = true));
                    key.push("lsm".into());
                }
            }
        } else if mode == GL_POINT && plain && smoothing && self.legacy_cap(GL_POINT_SMOOTH) {
            r.point_smooth = true;
            fs.push(Arc::new(|m| m.point_smooth = true));
            key.push("psm".into());
        } else if mode == GL_POINT && plain && !smoothing && self.is_compat() && !self.compat.ff.enabled(GL_POINT_SPRITE) {
            // Multisample rasterization of points without point sprites: discs (compatibility 14.4.3).
            r.point_smooth = true;
            let n = i64::from(samples);
            fs.push(Arc::new(move |m| m.point_disc = Some(n)));
            key.push("pdisc".into());
        }
        if !key.is_empty() {
            r.fs = Some(Arc::new(move |m: &mut ModuleOptions| {
                for f in &fs {
                    f(m);
                }
            }));
            r.fs_key = key.join(",");
        }
        r
    }

    /// A raster with nothing to do: the draw needs no override.
    fn raster_is_empty(r: &LegacyRaster) -> bool {
        r.face_filter.is_none() && !r.line_coord && !r.line_smooth && !r.point_smooth && !r.polygon_smooth && r.fs.is_none()
    }

    /// Runs the core draw with `raster` as the draw's compatibility rasterization (TS: `legacyRaster` around
    /// `super.draw`).
    fn draw_with_raster(&mut self, func: &str, mode: GLenum, opts: DrawOpts, raster: LegacyRaster) -> GlResult<()> {
        let prev = self.draw.legacy_raster.replace(raster);
        let r = self.draw(func, mode, opts);
        self.draw.legacy_raster = prev;
        r
    }

    /// The `draw` override of `GLContextLegacy`: selection / feedback capture; otherwise the regular draw path with
    /// the compatibility rasterization state. `Ok(true)`: the draw was handled (the core routine is skipped).
    pub(crate) fn legacy_draw_override(&mut self, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<bool> {
        if self.draw.internal_depth > 0 || self.draw.legacy_raster.is_some() {
            return Ok(false);
        }
        if !self.is_compat() {
            // Core profile: line and polygon smoothing (one polygon mode for both faces).
            if self.state.enabled(GL_LINE_SMOOTH) != Some(true) && self.state.enabled(GL_POLYGON_SMOOTH) != Some(true) {
                return Ok(false);
            }
            let st = self.core_active_stages();
            let fin = self.final_primitive(mode, &st);
            let raster_mode = match fin {
                Some(FinalPrim::Tri) => {
                    if st.gs.is_some() || st.tes.is_some() {
                        GL_FILL
                    } else {
                        self.state.raster.polygon_mode
                    }
                }
                Some(FinalPrim::Line) => GL_LINE,
                _ => return Ok(false),
            };
            let raster = self.raster_for(raster_mode, true);
            // (Nothing to emulate: the core routine draws the same without the override, as below.)
            if Self::raster_is_empty(&raster) {
                return Ok(false);
            }
            self.draw_with_raster(func, mode, opts.clone(), raster)?;
            return Ok(true);
        }
        if let Some(e) = self.ff_integer_error(func) {
            return Err(e);
        }
        if self.render_mode_pre_draw(func, mode, opts)? {
            return Ok(true);
        }
        let stages = self.core_active_stages();
        let plain = stages.gs.is_none() && stages.tes.is_none();
        if !plain {
            // Geometry / tessellation shaders: rasterization (smoothing, stipple) of the primitives they output.
            let Some(fin) = self.final_primitive(mode, &stages) else { return Ok(false) };
            let raster = self.raster_for(
                match fin {
                    FinalPrim::Tri => GL_FILL,
                    FinalPrim::Line => GL_LINE,
                    FinalPrim::Point => GL_POINT,
                },
                true,
            );
            self.draw_with_raster(func, mode, opts.clone(), raster)?;
            return Ok(true);
        }
        let tri = is_tri_mode(mode);
        let line = is_line_mode(mode);
        let point = mode == GL_POINTS;
        if tri {
            return self.legacy_draw_polygons(func, mode, opts);
        }
        if line || point {
            let raster = self.raster_for(if line { GL_LINE } else { GL_POINT }, true);
            if Self::raster_is_empty(&raster) {
                return Ok(false);
            }
            self.draw_with_raster(func, mode, opts.clone(), raster)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Triangles in the compatibility profile: polygon modes per face (draws split by mode; polygons drawn as lines /
    /// points are filtered by facing and culling), culling restored afterwards.
    fn legacy_draw_polygons(&mut self, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<bool> {
        let [fm, bm] = self.polygon_modes();
        // NV_fill_rectangle: both faces or neither (GL 4.3 compatibility 14.6.4 as amended).
        if (fm == GL_FILL_RECTANGLE_NV) != (bm == GL_FILL_RECTANGLE_NV) {
            return Err(GlError::invalid_operation(format!("{func}: only one of the front and back polygon modes is GL_FILL_RECTANGLE_NV")));
        }
        let saved_polygon = self.state.raster.polygon_mode;
        let saved_cull = self.state.enabled(GL_CULL_FACE) == Some(true);
        let saved_cull_face = self.state.raster.cull_face;
        let cf = saved_cull_face;
        let front_drawn = !saved_cull || cf == GL_BACK;
        let back_drawn = !saved_cull || cf == GL_FRONT;
        // (Polygons rasterized as lines / points keep their facing, gl_FrontFacing: the pulled vertex stage passes each
        // polygon's, `PullConfig::polygon_facing`, so both faces of one mode are drawn together, in primitive order.)
        let plain = true;
        if fm == bm && (fm == GL_FILL || fm == GL_FILL_RECTANGLE_NV || !saved_cull) {
            self.state.raster.polygon_mode = fm;
            let raster = self.raster_for(fm, plain);
            if Self::raster_is_empty(&raster) && fm == saved_polygon {
                // Nothing to add: the core routine does the same (the draw is made without the override).
                return Ok(false);
            }
            let r = self.draw_with_raster(func, mode, opts.clone(), raster);
            self.state.raster.polygon_mode = saved_polygon;
            return r.map(|()| true);
        }
        let mut groups: Vec<(GLenum, bool, bool)> = Vec::new();
        if front_drawn {
            groups.push((fm, true, false));
        }
        if back_drawn {
            match groups.iter_mut().find(|g| g.0 == bm) {
                Some(same) => same.2 = true,
                _ => groups.push((bm, false, true)),
            }
        }
        let mut first = true;
        let mut result = Ok(());
        for (m, front, back) in groups {
            self.state.raster.polygon_mode = m;
            let mut raster = self.raster_for(m, plain);
            if m == GL_FILL {
                // Filled faces: GPU culling of the other face.
                if front && back {
                    self.state.set_cap(GL_CULL_FACE, false);
                } else {
                    self.state.set_cap(GL_CULL_FACE, true);
                    self.state.raster.cull_face = if front { GL_BACK } else { GL_FRONT };
                }
            } else {
                raster.face_filter = Some(FaceFilter { front, back, ccw: false });
            }
            let o = if first { opts.clone() } else { DrawOpts { skip_accounting: true, ..opts.clone() } };
            let r = self.draw_with_raster(func, mode, o, raster);
            self.state.set_cap(GL_CULL_FACE, saved_cull);
            self.state.raster.cull_face = saved_cull_face;
            first = false;
            if r.is_err() {
                result = r;
                break;
            }
        }
        if first && result.is_ok() {
            // Every face culled: still validated / counted.
            result = self.draw_with_raster(func, mode, opts.clone(), LegacyRaster::default());
        }
        self.state.raster.polygon_mode = saved_polygon;
        self.state.set_cap(GL_CULL_FACE, saved_cull);
        self.state.raster.cull_face = saved_cull_face;
        result.map(|()| true)
    }
}
