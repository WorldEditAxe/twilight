//! Draw calls, render pipelines: dynamic state, polygon offset, blending and the render pipeline of a draw. Port of
//! `src/gl/draw/pipeline.ts`.

use std::collections::{BTreeMap, BTreeSet};

use gl_shader::linker::gl_support::sample_position;
use gl_shader::linker::{OutputFactor, PolygonOffsetEmu};
use gpu::{
    BlendComponent, BlendOperation, BlendState, ColorTargetState, Command, CullMode, DepthStencilState, IndexFormat, MultisampleState,
    PipelineLayoutRef, PrimitiveState, PrimitiveTopology, ProgrammableStage, RenderPipelineDesc, RenderPipelineRef, StencilFaceState,
    ModuleRef, ShaderModuleDesc,
};

use super::types::{low_bits, ColorKind, VertexSlot, LEGACY_MODES};
use super::util::{ds_depth, ds_stencil};
use super::PassInfo;
use crate::enums::*;
use crate::framebuffers::{ColorTarget, DrawTargets};
use crate::mappings::{blend_factor, blend_op, compare_func, is_advanced_blend_equation, stencil_op, uses_constant_alpha, uses_constant_color};
use crate::types::GLenum;
use crate::Context;

/// The polygon offset of a draw (TS `polygonOffsetPlan` result): the constant part added to the window z by the
/// vertex stage, and the hardware part set in the pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolygonOffsetPlan {
    pub constant: f64,
    pub hw: Option<HwOffset>,
}

/// The GL polygon offset state of a draw (finite values; see `polygon_offset_params`).
#[derive(Clone, Copy, Debug)]
struct OffsetParams {
    factor: f64,
    units: f64,
    clamp: f64,
    /// Polygon mode GL_FILL.
    fill: bool,
    /// `r` of a fixed-point GL depth format; `None`: floating point.
    fixed_r: Option<f64>,
    /// No geometry / tessellation stage makes the polygons: the (pulled) vertex stage sees the source triangles. (Or the
    /// output triangles of those stages are drawn as lines / points by a stage that sees them: `output_polygon_slope`.)
    direct: bool,
    /// A fixed-point format whose pipeline depth bias moves depths by a measured constant step (`Context::depth_bias_step`,
    /// then `fixed_r`): the bias, GL's units. (Filled polygons with nonzero units only; `None` otherwise.)
    native_bias: Option<i32>,
}

/// The depth bias of a pipeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HwOffset {
    pub bias: i32,
    pub slope: f64,
    pub clamp: f64,
}

/// The blend constant of a draw and the blend factors moved into the fragment shader (TS `blendConstantPlan`).
#[derive(Clone, Debug)]
pub struct BlendConstantPlan {
    pub constant: [f64; 4],
    /// Per color location: the rgb factor and the clamp range of the (fixed-point) target.
    pub shader_factors: BTreeMap<i64, OutputFactor>,
}

/// The cache key of a render pipeline: the layout, the modules by id and the descriptor fields that vary by draw (the
/// floats of the depth bias by their bits).
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct RenderPipelineKey {
    layout: String,
    vs: u32,
    fs: u32,
    vertex_buffers: Vec<gpu::VertexBufferLayout>,
    primitive: PrimitiveState,
    targets: Vec<Option<ColorTargetState>>,
    depth_stencil: Option<DepthStencilKey>,
    multisample: MultisampleState,
}

/// [`DepthStencilState`] with its floats as bits, so that it can be hashed.
#[derive(Clone, PartialEq, Eq, Hash)]
struct DepthStencilKey {
    format: gpu::TextureFormat,
    depth_write_enabled: bool,
    depth_compare: gpu::CompareFunction,
    stencil_front: StencilFaceState,
    stencil_back: StencilFaceState,
    stencil_read_mask: u32,
    stencil_write_mask: u32,
    depth_bias: i32,
    depth_bias_slope_scale: u32,
    depth_bias_clamp: u32,
}

impl DepthStencilKey {
    fn of(d: &DepthStencilState) -> Self {
        DepthStencilKey {
            format: d.format,
            depth_write_enabled: d.depth_write_enabled,
            depth_compare: d.depth_compare,
            stencil_front: d.stencil_front,
            stencil_back: d.stencil_back,
            stencil_read_mask: d.stencil_read_mask,
            stencil_write_mask: d.stencil_write_mask,
            depth_bias: d.depth_bias,
            depth_bias_slope_scale: d.depth_bias_slope_scale.to_bits(),
            depth_bias_clamp: d.depth_bias_clamp.to_bits(),
        }
    }
}

/// JS `Math.round`.
fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

/// The scissor rectangle of a draw intersected with the targets: x, y, width, height (`None`: empty) (TS
/// `scissorRect`).
pub fn scissor_of(scissor_on: bool, scissor: [i32; 4], width: u32, height: u32) -> Option<[u32; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (0i64, 0i64, i64::from(width), i64::from(height));
    if scissor_on {
        let [sx, sy, sw, sh] = scissor.map(i64::from);
        x0 = x0.max(sx);
        y0 = y0.max(sy);
        x1 = x1.min(sx + sw);
        y1 = y1.min(sy + sh);
    }
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some([x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32])
}

/// The text of the empty fragment module.
fn empty_fragment_wgsl() -> String {
    gl_shader::tag_wgsl!(
        "fragment stage of a draw without a fragment shader (depth, stencil or occlusion only, colors masked): it writes nothing, WebGPU only \
         needs a stage when the pipeline has a target.",
        "@fragment fn main() {}"
    )
}

impl Context {
    /// The depth range is applied by the viewport (`HDR_FLAG_DEPTH_RANGE_VIEWPORT`): primitives are clipped against
    /// the near and far planes before it (a range narrower than [0, 1] must not let depths outside the clip volume
    /// through), and with GL_DEPTH_CLAMP fragment depths are clamped to it.
    ///
    /// Exception: WebGPU also clamps a shader-written `frag_depth` to the viewport's depth range, while GL clamps
    /// gl_FragDepth to [0, 1] only (GL 4.6 15.2.3; with GL_DEPTH_CLAMP it is clamped to the depth range, 17.3.4). A
    /// draw whose fragment shader writes gl_FragDepth (without early fragment tests) with a depth range narrower than
    /// [0, 1] (an empty one too) and depth clamping off therefore takes viewport depths [0, 1]: the vertex stage leaves
    /// the clip depth unmapped (header flag clear, `clip_epilogue`), so that WebGPU clips against GL's near / far
    /// planes exactly, and the fragment stage maps the window depth to the depth range itself
    /// (`fragment_outputs::depth_range_map`), so gl_FragCoord.z keeps the depth-range value. (No share lock is taken
    /// when GL_DEPTH_CLAMP is on: `depth_clamp_emulated` calls this under the lock only then.)
    ///
    /// Likewise a draw to `t` whose polygon offset the fragment stage applies (`polygon_offset_fragment`, which then maps
    /// the depth range itself, `PolygonOffsetEmu::range`): GL clamps the offset depth to [0, 1] (GL 4.6 14.6.5), WebGPU
    /// would clamp it to the depth range. (`t`: `None` where no render targets are known, transform feedback captures.)
    pub(crate) fn depth_range_viewport(&self, t: Option<&DrawTargets>) -> bool {
        if self.state.enabled(GL_DEPTH_CLAMP) == Some(true) {
            return true;
        }
        let [n, f] = self.state.vp.depth_range;
        let (lo, hi) = (n.min(f), n.max(f));
        if !(lo >= 0.0 && hi <= 1.0 && (lo > 0.0 || hi < 1.0)) {
            return true;
        }
        if t.is_some_and(|t| self.polygon_offset_fragment(t, None, None).is_some_and(|p| p.range.is_some())) {
            return false;
        }
        let Some(fs) = self.active_stages().fs else { return true };
        let writes = self.with_stage(fs, gl_shader::translator::ShaderStage::Fragment, |s| s.writes_frag_depth && !s.early_fragment_tests).unwrap_or(false);
        !writes
    }

    /// The scissor rectangle of the draw (TS `scissorRect`).
    pub(crate) fn scissor_rect(&self, t: &DrawTargets) -> Option<[u32; 4]> {
        scissor_of(self.scissor_test_on(), self.state.scissor, t.width, t.height)
    }

    /// GL color mask of draw buffer `i` as a WebGPU write mask (alpha disabled for RGB formats stored as RGBA)
    /// (TS `writeMaskOf`).
    pub(crate) fn write_mask_of(&self, i: usize, c: Option<&ColorTarget>) -> u32 {
        let mut w = self.state.frag.blend.get(i).map_or(0xF, |b| b.write_bits());
        if c.is_some_and(|c| c.no_alpha) {
            w &= !8;
        }
        if c.is_some_and(|c| c.no_write) {
            w = 0;
        }
        w
    }

    /// Sets the viewport, scissor, blend constant and stencil reference of the open pass, skipping what the pass
    /// already has (TS `applyDynamicState`). `false`: the scissor is empty, nothing is drawn.
    /// The viewport of the draw: GL's, moved for the sample of an emulated multisample pass.
    pub(crate) fn draw_viewport(&self) -> [f64; 4] {
        let [mut x, mut y, w, h] = self.state.viewport.map(f64::from);
        if let (Some(s), true) = (self.draw.ms_sample, self.state.enabled(GL_MULTISAMPLE) == Some(true)) {
            // Emulated multisampling: pixel centers of this pass sample at the sample's position (with
            // GL_MULTISAMPLE disabled, every sample takes the single-sample rasterization at the pixel center).
            let p = match self.emulated_sample_location(self.framebuffers.draw, s) {
                Some([px, py]) => (f64::from(px), f64::from(py)),
                None => sample_position(i64::from(self.draw.ms_sample_count), i64::from(s)),
            };
            x += 0.5 - p.0;
            y += 0.5 - p.1;
        }
        [x, y, w, h]
    }

    pub(crate) fn apply_dynamic_state(&mut self, info: &mut PassInfo, t: &DrawTargets) -> bool {
        let [mut x, mut y, mut w, mut h] = self.draw_viewport();
        // A pass on a part of the target: the whole part, the vertex stage mapping the viewport to it (header g).
        let tile = self.draw.tile;
        if let Some(tile) = tile {
            (x, y, w, h) = (0.0, 0.0, f64::from(tile.w), f64::from(tile.h));
        }
        // The depth range is applied by the viewport: [min(n, f), max(n, f)], the vertex stage reversing depths for
        // n > f (see HDR_FLAG_DEPTH_RANGE_VIEWPORT). Otherwise (a gl_FragDepth-writing draw, see depth_range_viewport)
        // the viewport takes [0, 1], the clamp GL applies to gl_FragDepth.
        let dr = self.depth_range_viewport(Some(t)).then_some(self.state.vp.depth_range);
        let n = dr.map_or(0.0, |d| f64::from(d[0].min(d[1])));
        let f = dr.map_or(1.0, |d| f64::from(d[0].max(d[1])));
        // Clamp the viewport to WebGPU's allowed range.
        let max_r = (self.adapter.limits().max_texture_dimension_2d * 2) as f64;
        x = x.max(-max_r).min(max_r - 1.0);
        y = y.max(-max_r).min(max_r - 1.0);
        w = w.min(max_r - 1.0 - x);
        h = h.min(max_r - 1.0 - y);
        let vk = [x, y, w, h, n, f].map(f64::to_bits);
        if info.viewport != Some(vk) {
            self.pass_cmd(
                info,
                Command::SetViewport { x: x as f32, y: y as f32, width: w.max(0.0) as f32, height: h.max(0.0) as f32, min_depth: n as f32, max_depth: f as f32 },
            );
            info.viewport = Some(vk);
        }
        let sc = match tile {
            Some(tile) => {
                // (The scissor in the target's window coordinates, cut to the part and moved to its own.)
                let Some([sx, sy, sw, sh]) = scissor_of(self.scissor_test_on(), self.state.scissor, tile.full_w, tile.full_h) else { return false };
                let (x0, y0) = (sx.max(tile.x), sy.max(tile.y));
                let (x1, y1) = ((sx + sw).min(tile.x + tile.w), (sy + sh).min(tile.y + tile.h));
                if x1 <= x0 || y1 <= y0 {
                    return false;
                }
                [x0 - tile.x, y0 - tile.y, x1 - x0, y1 - y0]
            }
            None => {
                let Some(sc) = self.scissor_rect(t) else { return false };
                sc
            }
        };
        let _ = t;
        if info.scissor != Some(sc) {
            self.pass_cmd(info, Command::SetScissorRect { x: sc[0], y: sc[1], width: sc[2], height: sc[3] });
            info.scissor = Some(sc);
        }
        let bc = self.blend_constant_plan(Some(t)).constant;
        let bk = bc.map(f64::to_bits);
        if info.blend_constant != Some(bk) {
            self.pass_cmd(info, Command::SetBlendConstant(bc));
            info.blend_constant = Some(bk);
        }
        if info.has_stencil {
            let r = self.state.frag.stencil_front.reference.clamp(0, 255);
            if info.stencil_ref != r {
                self.pass_cmd(info, Command::SetStencilReference(r as u32));
                info.stencil_ref = r;
            }
        }
        true
    }

    /// Records a command of the open pass, keeping the pass's command count in step (so that commands recorded by
    /// others in the pass are noticed by [`Context::begin_pass`]).
    pub(crate) fn pass_cmd(&mut self, info: &mut PassInfo, cmd: Command) {
        self.stream.pass_command(cmd);
        info.stream_cmds = self.stream.pass_command_count();
    }

    /// Runs `f` on a stage of a linked program: under the share lock, or with the tables of a caller holding it.
    fn stage_info<R>(
        &self,
        tables: Option<&crate::share::ShareTables>,
        prog: u32,
        stage: gl_shader::translator::ShaderStage,
        f: impl FnOnce(&gl_shader::translator::TranslatedStage) -> R,
    ) -> Option<R> {
        match tables {
            Some(t) => {
                let p = t.program_opt(prog)?;
                let l = p.layout.as_ref()?;
                l.stages.get(&stage).map(|s| f(s))
            }
            None => self.with_stage(prog, stage, f),
        }
    }

    /// The geometry and tessellation evaluation programs of the draw (the `gs` / `tes` of `active_stages`, which
    /// compatibility does not substitute), for a caller holding the share lock (`active_stages` takes it).
    fn active_gs_tes_with(&self, t: &crate::share::ShareTables) -> super::ActiveStages {
        use gl_shader::translator::ShaderStage as S;
        let mut res = super::ActiveStages::default();
        let cur = self.programs.current_program;
        if cur != 0 {
            if let Some(f) = t.program_opt(cur).and_then(|p| p.draw_facts()) {
                res.gs = f.gs.then_some(cur);
                res.tes = f.tes.then_some(cur);
            }
            return res;
        }
        let Some(pp) = self.programs.current_pipeline_ref() else { return res };
        let linked = |s: S| {
            let p = pp.stage(s);
            (p != 0 && t.program_opt(p).is_some_and(|x| x.layout.is_some())).then_some(p)
        };
        res.gs = linked(S::Geometry);
        res.tes = linked(S::TessEvaluation);
        res
    }

    /// The polygon offset parameters of the current draw to `t`: `None` when no offset applies (not polygons, the
    /// mode's offset disabled, no depth aspect). (`tables`: the caller holds the share lock.)
    fn polygon_offset_params(&self, t: Option<&DrawTargets>, tables: Option<&crate::share::ShareTables>) -> Option<OffsetParams> {
        self.polygon_offset_params_fmt(t.and_then(|t| t.depth).map(|d| d.format), tables)
    }

    /// The polygon offset cap of the current polygon mode is enabled (a quick test before [`Self::polygon_offset_params`]).
    pub(crate) fn polygon_offset_cap_on(&self) -> bool {
        let cap = match self.state.raster.polygon_mode {
            GL_LINE => GL_POLYGON_OFFSET_LINE,
            GL_POINT => GL_POLYGON_OFFSET_POINT,
            _ => GL_POLYGON_OFFSET_FILL,
        };
        self.state.enabled(cap) == Some(true)
    }

    /// The measured constant step `r` of the pipeline's depth bias on the fixed-point format `fmt` (`bias_probe::probe`: once per
    /// context and format, blocking, at the first polygon offset draw with nonzero units to such a format): `Some(r)` where the
    /// bias is native, GL's `r` of the format then (every path of the offset takes it, see `polygon_offset_params_fmt`); `None`:
    /// the emulation with the format's default `r`. `TWILIGHT_NATIVE_DEPTH_BIAS=0` keeps the emulation; `=force` takes the
    /// pipeline's bias whatever the probe says (a measuring aid: the measured step, else `2^-n`).
    pub(crate) fn depth_bias_step(&self, fmt: gpu::TextureFormat) -> Option<f64> {
        use super::bias_probe::BiasStep;
        let slot = super::bias_probe::format_slot(fmt)?;
        let mut probed = self.depth_bias_probed.get();
        if probed[slot] == BiasStep::Unprobed {
            let env = std::env::var("TWILIGHT_NATIVE_DEPTH_BIAS").unwrap_or_default();
            let measured = if env == "0" { None } else { super::bias_probe::probe(self.adapter.as_ref(), fmt) };
            let forced = (env == "force").then(|| measured.unwrap_or_else(|| super::bias_probe::hw_bits(fmt).map_or(0.0, |b| 2f64.powi(-(b as i32)))));
            probed[slot] = match forced.or(measured) {
                Some(r) if r > 0.0 => BiasStep::Native(r),
                _ => BiasStep::Emulated,
            };
            self.depth_bias_probed.set(probed);
        }
        match probed[slot] {
            BiasStep::Native(r) => Some(r),
            _ => None,
        }
    }

    /// [`Self::polygon_offset_params`] of a depth buffer of GPU format `fmt` (`None`: no depth buffer).
    fn polygon_offset_params_fmt(&self, fmt: Option<gpu::TextureFormat>, tables: Option<&crate::share::ShareTables>) -> Option<OffsetParams> {
        let m = self.draw.offset_prim_mode.unwrap_or(self.draw.offset_draw_mode);
        let st = match tables {
            Some(tb) => self.active_gs_tes_with(tb),
            None => self.active_stages(),
        };
        let gi = st.gs.and_then(|p| self.stage_info(tables, p, gl_shader::translator::ShaderStage::Geometry, |s| s.geometry.as_ref().map(|g| g.output))).flatten();
        let ti = st
            .tes
            .and_then(|p| self.stage_info(tables, p, gl_shader::translator::ShaderStage::TessEvaluation, |s| s.tess.as_ref().map(|t| (t.point_mode, t.domain))))
            .flatten();
        let tri = if let Some(o) = gi {
            o == gl_shader::translator::stage_types::GsOutput::TriangleStrip
        } else if let Some((point_mode, domain)) = ti {
            !point_mode && domain != gl_shader::translator::stage_types::TessDomain::Isolines
        } else {
            matches!(m, GL_TRIANGLES | GL_TRIANGLE_STRIP | GL_TRIANGLE_FAN | GL_TRIANGLES_ADJACENCY | GL_TRIANGLE_STRIP_ADJACENCY) || LEGACY_MODES.contains(&m)
        };
        if !tri {
            return None;
        }
        let pm = self.state.raster.polygon_mode;
        let cap = match pm {
            GL_LINE => GL_POLYGON_OFFSET_LINE,
            GL_POINT => GL_POLYGON_OFFSET_POINT,
            _ => GL_POLYGON_OFFSET_FILL,
        };
        if self.state.enabled(cap) != Some(true) {
            return None;
        }
        let fmt = fmt.filter(|f| f.has_depth())?;
        // WebGPU takes finite values only; a zero, infinite or NaN clamp means no clamping in GL.
        let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
        let r = &self.state.raster;
        // depth16unorm: 2^-16 (OpenGL ES: one step of the 16-bit grid, 1 / 65535, with a margin for the GPU's rounding
        // of interpolated depth; dEQP polygon_offset fixed16 needs it on NVIDIA). depth24plus: 2^-23 (see
        // `polygon_offset_plan`). Floating-point formats: `None`.
        // (The default `r`, where the pipeline's bias is not a measured constant step, `depth_bias_step`.)
        let default_r = if fmt == gpu::TextureFormat::Depth16Unorm {
            Some(if self.is_native_es() { 1.5 / 65535.0 } else { 2f64.powi(-16) })
        } else if fmt.as_str().starts_with("depth24plus") {
            Some(2f64.powi(-23))
        } else {
            None
        };
        let units = fin(f64::from(r.polygon_offset_units));
        // A fixed-point format whose pipeline bias moves depths by a measured constant, resolvable step: that step is GL's `r` of
        // the format (GL 4.6 14.6.5 leaves it to the implementation), in every path of the offset (the fragment-stage
        // emulation, the depth-only module, the vertex constant), so that they agree with the pipeline's bias. (Asked with
        // nonzero units only: `r * 0` is 0 whatever `r`.)
        let hw_r = if default_r.is_some() && units != 0.0 { self.depth_bias_step(fmt) } else { None };
        let fixed_r = hw_r.or(default_r);
        // Filled polygons: the pipeline's bias, the units themselves (not with the GL_DEPTH_CLAMP emulation, whose fragment
        // stage writes the restored depth: a bias of the rasterized depth would be lost; that stage adds `r * units` with the
        // same `r`). (No share lock: `depth_clamp_emulated` takes none while GL_DEPTH_CLAMP is on, and is not asked otherwise.)
        let native_bias = match (hw_r, pm == GL_FILL) {
            (Some(rr), true) => super::bias_probe::native_bias_units(units, rr, rr).filter(|_| !self.depth_clamp_emulated()),
            _ => None,
        };
        Some(OffsetParams {
            factor: fin(f64::from(r.polygon_offset_factor)),
            units,
            clamp: fin(f64::from(r.polygon_offset_clamp)),
            fill: pm == GL_FILL,
            fixed_r,
            direct: (st.gs.is_none() && st.tes.is_none()) || self.draw.output_polygon_slope,
            native_bias,
        })
    }

    /// Polygon mode LINE / POINT with that mode's polygon offset enabled and a nonzero factor: the pulled vertex stage
    /// passes the depth slope of each source triangle to the fragment stage (`PullConfig::polygon_slope`), which applies
    /// the offset (`polygon_offset_fragment`). (Checked before the targets are known: a draw without a depth buffer is
    /// pulled for nothing.)
    pub(crate) fn polygon_slope_wanted(&self) -> bool {
        let r = &self.state.raster;
        let cap = match r.polygon_mode {
            GL_LINE => GL_POLYGON_OFFSET_LINE,
            GL_POINT => GL_POLYGON_OFFSET_POINT,
            _ => return false,
        };
        self.state.enabled(cap) == Some(true) && r.polygon_offset_factor != 0.0 && r.polygon_offset_factor.is_finite()
    }

    /// The polygon offset of the current draw applied by the fragment stage (`ModuleOptions::polygon_offset`), where
    /// WebGPU's depth bias cannot represent GL's exactly (GL 4.6 14.6.5: added per fragment after clipping, the result
    /// clamped to [0, 1]):
    ///
    /// * fixed-point GL depth formats with nonzero units: WebGPU's bias takes integer units only, in the float rule for
    ///   depth24plus (which may be float storage). (Units 0: the slope part alone is the pipeline's
    ///   depthBiasSlopeScale / clamp, exact. Filled polygons with whole units on a format whose bias moves depths by a
    ///   measured constant step: the pipeline's bias, `OffsetParams::native_bias`, that step being GL's `r` here too.)
    /// * floating-point formats filled with units that are not an integer (WebGPU's float rule is GL's, but in
    ///   integer units);
    /// * polygons drawn as lines / points (no hardware bias for those topologies): the slope part is the source
    ///   polygon's, computed by the pulled vertex stage (`polygon_slope_wanted`; for the output triangles of geometry /
    ///   tessellation stages, by the stage drawing their records, `polygon_groups`);
    /// * any offset with a depth range narrower than [0, 1] (without GL_DEPTH_CLAMP): WebGPU clamps fragment depths to
    ///   the viewport's depth range, GL the offset depth to [0, 1]; the viewport takes [0, 1] and the stage maps the
    ///   range (`PolygonOffsetEmu::range`, `depth_range_viewport`).
    ///
    /// With GL_DEPTH_CLAMP the stage clamps the offset depth to the depth range (the emulation restores the depth first;
    /// with depth-clip-control WebGPU clamps the written depth to the viewport's range). With layout(early_fragment_tests)
    /// the offset depth is written too (the plain path: no side effects, late tests cannot be told from early ones; the
    /// emulation tests the offset depth in the shader pass, writes it in the depth / stencil or marker pass). A natively
    /// multisampled draw with GL_MULTISAMPLE keeps per-sample depths only if the stage runs per sample: when it already
    /// does (sample shading, sample-rate built-ins or inputs) or there is no fragment shader (the depth-only or marker
    /// stage then runs per sample, `PolygonOffsetEmu::per_sample`); other such draws run once per sample on
    /// single-sample stand-ins of the attachments (`polygon_offset_needs_per_sample`, `ms_emulation::begin_stand_ins`),
    /// whose passes come here with one sample. (`None` here for them: `polygon_offset_plan`'s approximation is only
    /// left to a draw that could not get stand-ins.) `tables`: the caller holds the share lock; `fs`: the fragment
    /// stage when the caller has it.
    pub(crate) fn polygon_offset_fragment(&self, t: &DrawTargets, tables: Option<&crate::share::ShareTables>, fs: Option<&gl_shader::translator::TranslatedStage>) -> Option<PolygonOffsetEmu> {
        let p = self.polygon_offset_params(Some(t), tables)?;
        self.polygon_offset_fragment_of(&p, t.samples, tables, fs)
    }

    /// The polygon offset `p` needs the fragment stage (see [`Self::polygon_offset_fragment`]): `(slope, range)` of
    /// [`PolygonOffsetEmu`]; `None`: the pipeline's depth bias (or the vertex stage) applies it exactly.
    fn polygon_offset_emulated(&self, p: &OffsetParams) -> Option<(bool, Option<(f64, f64)>)> {
        let on = |cap| self.state.enabled(cap) == Some(true);
        let (_, slope) = self.polygon_offset_emu_factor(p);
        // (Nothing to add: no units, and the slope part is the pipeline's (filled) or missing (no slope input).)
        if p.units == 0.0 && (p.factor == 0.0 || !(p.fill || slope)) {
            return None;
        }
        // The depth range applied by the stage (see depth_range_viewport): narrower than [0, 1], no depth clamping.
        let [n, f] = self.state.vp.depth_range;
        let (lo, hi) = (n.min(f), n.max(f));
        let range = (!on(GL_DEPTH_CLAMP) && lo >= 0.0 && hi <= 1.0 && (lo > 0.0 || hi < 1.0)).then(|| (f64::from(n), f64::from(f)));
        let exact_hw = p.fill && (p.units == 0.0 || (p.fixed_r.is_none() && p.units.fract() == 0.0 && p.units.abs() <= 2147483647.0) || p.native_bias.is_some());
        if exact_hw && range.is_none() {
            return None;
        }
        Some((slope, range))
    }

    /// GL_MULTISAMPLE enabled on a natively multisampled target of `samples` samples with a depth buffer of GPU format
    /// `depth`: the current draw's polygon offset needs the fragment stage (`polygon_offset_emulated`) but that stage
    /// does not run per sample, so the draw must run once per sample on single-sample layers
    /// (`ms_emulation::begin_stand_ins`), where every pass's fragments are its sample's and get that sample's depth on
    /// the polygon's plane plus the offset (exactly GL 4.6 14.6.5 per sample). The fragment shader then runs once per
    /// covered sample, which GL 4.6 7.13.1 allows for a framebuffer with a multisample buffer (between 1 and the number
    /// of samples covered invocations per fragment); its gl_SampleMaskIn keeps the fragment's whole coverage
    /// (`ms_coverage_needed`).
    pub(crate) fn polygon_offset_needs_per_sample(&self, depth: Option<gpu::TextureFormat>, samples: u32) -> bool {
        if samples <= 1 || self.state.enabled(GL_MULTISAMPLE) != Some(true) || !self.polygon_offset_cap_on() {
            return false;
        }
        let Some(p) = self.polygon_offset_params_fmt(depth, None) else { return false };
        self.polygon_offset_emulated(&p).is_some() && self.polygon_offset_fragment_of(&p, samples, None, None).is_none()
    }

    /// The draw header words of the fragment-stage polygon offset of the parameters `p` (factor, constant, clamp: see
    /// `fragment_outputs::PO_HEADER_FACTOR_WORD`), the f32 values the literal form of the statements would hold: those of
    /// [`Self::polygon_offset_fragment`]'s result, whose module reads them. `None`: no offset. (Written whenever an offset
    /// applies: a word no module reads costs nothing.)
    fn polygon_offset_header_values_of(&self, p: &OffsetParams) -> [f32; 3] {
        let (factor, _) = self.polygon_offset_emu_factor(p);
        let constant = match p.fixed_r {
            Some(r) => r * p.units,
            None => p.units,
        };
        [factor as f32, constant as f32, p.clamp as f32]
    }

    /// The polygon offset of a draw for its header (`make_header`): [`Self::polygon_offset_plan`] and
    /// `polygon_offset_header_values_of` from one look at the state (one share lock).
    pub(crate) fn polygon_offset_for_header(&self, t: Option<&DrawTargets>) -> Option<(PolygonOffsetPlan, Option<[f32; 3]>)> {
        let p = self.polygon_offset_params(t, None)?;
        let words = t.map(|_| self.polygon_offset_header_values_of(&p));
        Some((self.polygon_offset_plan_of(&p, t)?, words))
    }

    /// The factor of [`PolygonOffsetEmu`] for the parameters `p` and whether the slope comes from the source polygon (`slope`):
    /// polygons drawn as lines / points without that slope get none.
    fn polygon_offset_emu_factor(&self, p: &OffsetParams) -> (f64, bool) {
        let slope = !p.fill && p.factor != 0.0 && p.direct && self.polygon_slope_wanted();
        (if p.fill || slope { p.factor } else { 0.0 }, slope)
    }

    /// [`Self::polygon_offset_fragment`] of the parameters `p` on a target of `samples` GPU samples.
    fn polygon_offset_fragment_of(&self, p: &OffsetParams, samples: u32, tables: Option<&crate::share::ShareTables>, fs: Option<&gl_shader::translator::TranslatedStage>) -> Option<PolygonOffsetEmu> {
        let on = |cap| self.state.enabled(cap) == Some(true);
        let (slope, range) = self.polygon_offset_emulated(p)?;
        // The fragment stage: whether it runs per sample (`None`: no shader, or suppressed by the early tests emulation).
        fn per_sample_of(s: &gl_shader::translator::TranslatedStage) -> bool {
            s.builtin_inputs.contains("gl_SampleID") || s.builtin_inputs.contains("gl_SamplePosition") || s.inputs.iter().any(|v| v.borrow().sampling.as_deref() == Some("sample"))
        }
        let per_sample = if samples > 1 && on(GL_MULTISAMPLE) {
            let fs_ps: Option<bool> = if self.draw.suppress_fragment || self.draw.early_marker_pass {
                None
            } else {
                match fs {
                    Some(s) => Some(per_sample_of(s)),
                    // (A caller holding the share lock passes the stage it has.)
                    None if tables.is_some() => Some(false),
                    None => self.active_stages().fs.map(|fp| self.with_stage(fp, gl_shader::translator::ShaderStage::Fragment, per_sample_of).unwrap_or(false)),
                }
            };
            let sample_shading = on(GL_SAMPLE_SHADING) && self.state.frag.min_sample_shading > 0.0;
            // (WebGPU multisamples 4x only; the standard sample locations are those of 4x.)
            if samples != 4 || fs_ps.is_some_and(|ps| !ps && !sample_shading) {
                return None;
            }
            true
        } else {
            false
        };
        let (factor, _) = self.polygon_offset_emu_factor(p);
        Some(PolygonOffsetEmu { factor, units: p.units, r: p.fixed_r, clamp: p.clamp, slope, range, per_sample })
    }

    /// Polygon offset of the current draw (GL 4.6 14.6.5): o = m * factor + r * units, clamped. Where WebGPU's depth
    /// bias cannot represent it exactly, the fragment stage applies all of it (`polygon_offset_fragment`): no vertex
    /// constant, no hardware bias. Otherwise (and in the cases that path leaves out): the constant part r * units is
    /// added to the window z in the vertex stage (header e.y) for fixed-point GL depth formats, with r the format's
    /// resolution: WebGPU's depth bias uses the float rule (2^(e - 23), tiny near z = 0) for depth24plus, which is
    /// float storage, and takes integer units only (a format whose bias step was measured constant: that step is `r`, and
    /// filled polygons take the pipeline's bias). Otherwise depth24plus uses r = 2^-23: depth computed in f32 clip coordinates
    /// (z + w with w >= 1) resolves 2^-23, so one unit always separates two polygons. The slope part stays in the
    /// pipeline (depthBiasSlopeScale) with the clamp shifted by the constant (min(s + u, c) = min(s, c - u) + u).
    /// Float GL depth formats keep the hardware float rule. Polygons drawn as lines / points (GL_POLYGON_OFFSET_LINE /
    /// POINT) get the constant part only (for float formats with r bounded from the depth range): the polygon modes are
    /// emulated by rewriting the indices into line / point lists, so no stage sees the polygon's three window
    /// positions and m * factor (eq. 14.13) is missing. `None`: no offset (TS `polygonOffsetPlan`).
    pub(crate) fn polygon_offset_plan(&self, t: Option<&DrawTargets>) -> Option<PolygonOffsetPlan> {
        let p = self.polygon_offset_params(t, None)?;
        self.polygon_offset_plan_of(&p, t)
    }

    /// [`Self::polygon_offset_plan`] of the parameters `p`.
    fn polygon_offset_plan_of(&self, p: &OffsetParams, t: Option<&DrawTargets>) -> Option<PolygonOffsetPlan> {
        let p = *p;
        if t.is_some_and(|t| self.polygon_offset_fragment_of(&p, t.samples, None, None).is_some()) {
            return Some(PolygonOffsetPlan { constant: 0.0, hw: None });
        }
        let OffsetParams { factor, units, clamp, fill, fixed_r, native_bias, .. } = p;
        // A fixed-point format whose pipeline bias is exact (see `OffsetParams::native_bias`): all of it in the pipeline, no
        // vertex constant, no fragment stage (early depth tests stay on).
        if let (Some(bias), true) = (native_bias, fill) {
            return Some(PolygonOffsetPlan { constant: 0.0, hw: Some(HwOffset { bias, slope: factor, clamp }) });
        }
        let res = if let Some(r) = fixed_r {
            r
        } else if !fill {
            // A float depth format with the polygon drawn as lines / points (no hardware bias for those topologies):
            // r = 2^(e - 23) with e the largest exponent of the primitive's depths, bounded here by the depth range's
            // largest depth below its upper end (exact for the primitives with depths in [hi / 2, hi), larger than
            // GL's r for primitives nearer to 0).
            let [n, f] = self.state.vp.depth_range;
            let hi = f64::from(n.abs().max(f.abs())).min(1.0);
            if hi > 0.0 {
                2f64.powi(hi.log2().ceil() as i32 - 24)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let hw_all = || HwOffset { bias: js_round(units).clamp(-2147483648.0, 2147483647.0) as i32, slope: factor, clamp };
        if res == 0.0 {
            return if fill { Some(PolygonOffsetPlan { constant: 0.0, hw: Some(hw_all()) }) } else { None };
        }
        let u = units * res;
        let clamped = |v: f64| {
            if clamp > 0.0 {
                v.min(clamp)
            } else if clamp < 0.0 {
                v.max(clamp)
            } else {
                v
            }
        };
        if !fill || factor == 0.0 {
            return Some(PolygonOffsetPlan { constant: clamped(u), hw: None });
        }
        if clamp == 0.0 {
            return Some(PolygonOffsetPlan { constant: u, hw: Some(HwOffset { bias: 0, slope: factor, clamp: 0.0 }) });
        }
        let c2 = clamp - u;
        if c2.signum() == clamp.signum() && c2 != 0.0 {
            return Some(PolygonOffsetPlan { constant: u, hw: Some(HwOffset { bias: 0, slope: factor, clamp: c2 }) });
        }
        Some(PolygonOffsetPlan { constant: 0.0, hw: Some(hw_all()) })
    }

    /// A blend component (TS `blendComponent`); `src_in_shader`: the source factor is applied in the fragment shader
    /// (the pipeline's is ONE).
    pub(crate) fn blend_component(op: GLenum, src: GLenum, dst: GLenum, src_in_shader: bool) -> BlendComponent {
        let operation = blend_op(op);
        if matches!(operation, BlendOperation::Min | BlendOperation::Max) {
            return BlendComponent { operation, src_factor: gpu::BlendFactor::One, dst_factor: gpu::BlendFactor::One };
        }
        BlendComponent { operation, src_factor: if src_in_shader { gpu::BlendFactor::One } else { blend_factor(src) }, dst_factor: blend_factor(dst) }
    }

    /// WebGPU has one blend constant, read as rgb by the RGB factors and as alpha by the alpha factors. GL's
    /// CONSTANT_COLOR in RGB factors needs the color's rgb, CONSTANT_ALPHA its alpha replicated: when the RGB factors
    /// of a draw need both (and rgb != aaa), the constant serves the destination factors (or the color) and the
    /// source factors of the other kind move into the fragment shader (the output multiplied by the factor, source
    /// factor ONE). The alpha factors always read the constant's alpha (both kinds mean alpha there). (TS
    /// `blendConstantPlan`.)
    pub(crate) fn blend_constant_plan(&self, t: Option<&DrawTargets>) -> BlendConstantPlan {
        let [r, g, b, a] = self.state.frag.blend_color.map(f64::from);
        let mut shader_factors: BTreeMap<i64, OutputFactor> = BTreeMap::new();
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum K {
            C,
            A,
        }
        let kind = |f: GLenum| if uses_constant_color(f) { Some(K::C) } else if uses_constant_alpha(f) { Some(K::A) } else { None };
        let blendable32 = self.adapter.features().has(gpu::Feature::Float32Blendable);
        let mut used: Vec<(usize, Option<K>, Option<K>)> = Vec::new();
        for (i, x) in self.state.frag.blend.iter().enumerate() {
            let c = t.and_then(|t| t.colors.get(i).copied().flatten());
            if !x.enabled || (t.is_some() && c.is_none_or(|c| c.kind != ColorKind::Float || !(c.blendable || blendable32))) {
                continue;
            }
            let op = blend_op(x.eq_rgb);
            if matches!(op, BlendOperation::Min | BlendOperation::Max) || is_advanced_blend_equation(x.eq_rgb) {
                continue;
            }
            let (src, dst) = (kind(x.src_rgb), kind(x.dst_rgb));
            if src.is_some() || dst.is_some() {
                used.push((i, src, dst));
            }
        }
        let color = [r, g, b, a];
        let alpha = [a, a, a, a];
        let has = |k: K| used.iter().any(|u| u.1 == Some(k) || u.2 == Some(k));
        let n_kinds = usize::from(has(K::C)) + usize::from(has(K::A));
        if n_kinds < 2 || (r == a && g == a && b == a) {
            let constant = if has(K::A) { alpha } else { color };
            // (Normalized formats rendered through float stand-ins, `ColorTarget::norm`: the constant is clamped to the format's range as the
            // device clamps it for the formats it renders, when every buffer blending with it is of one such kind.)
            let norms: Vec<Option<crate::framebuffers::NormKind>> =
                used.iter().map(|u| t.and_then(|t| t.colors.get(u.0).copied().flatten()).and_then(|c| c.norm)).collect();
            let constant = match norms.first().copied().flatten() {
                Some(k) if norms.iter().all(|n| *n == Some(k)) => {
                    let lo = if k == crate::framebuffers::NormKind::Snorm { -1.0 } else { 0.0 };
                    constant.map(|v| v.clamp(lo, 1.0))
                }
                _ => constant,
            };
            return BlendConstantPlan { constant, shader_factors };
        }
        let dst_has = |k: K| used.iter().any(|u| u.2 == Some(k));
        // (A draw whose destination factors need both reads the constant color for both: the TS warns.)
        let hw = if dst_has(K::A) && !dst_has(K::C) { K::A } else { K::C };
        for (i, src, _) in &used {
            let Some(src) = src else { continue };
            if *src == hw {
                continue;
            }
            let x = &self.state.frag.blend[*i];
            let c: [f64; 3] = if *src == K::C { [r, g, b] } else { [a, a, a] };
            let name = t.and_then(|t| t.colors.get(*i).copied().flatten()).map_or("", |c| c.format.as_str());
            let (lo, hi) = if name.contains("snorm") {
                (-1.0, 1.0)
            } else if name.contains("unorm") {
                (0.0, 1.0)
            } else {
                (f64::NEG_INFINITY, f64::INFINITY)
            };
            let cl: Vec<f64> = c.iter().map(|v| v.max(lo).min(hi)).collect();
            let one = x.src_rgb == GL_ONE_MINUS_CONSTANT_COLOR || x.src_rgb == GL_ONE_MINUS_CONSTANT_ALPHA;
            shader_factors.insert(*i as i64, OutputFactor { f: if one { cl.iter().map(|v| 1.0 - v).collect() } else { cl }, lo, hi });
        }
        BlendConstantPlan { constant: if hw == K::A { alpha } else { color }, shader_factors }
    }

    /// The fragment module of a draw without fragment shader (TS `emptyFragment`).
    pub(crate) fn empty_fragment(&mut self) -> ModuleRef {
        if let Some(m) = &self.draw.empty_fs {
            return m.clone();
        }
        let m = self.draw.cache.shader_module(&self.adapter, &ShaderModuleDesc { label: "empty fragment".into(), wgsl: empty_fragment_wgsl() });
        self.draw.empty_fs = Some(m.clone());
        m
    }

    /// The render pipeline of a draw (TS `renderPipeline`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_pipeline(
        &mut self,
        layout: &PipelineLayoutRef,
        layout_key: &str,
        vs: &ModuleRef,
        fs: Option<&ModuleRef>,
        slots: &[VertexSlot],
        topology: PrimitiveTopology,
        index_format: Option<IndexFormat>,
        t: &DrawTargets,
        color_targets: &BTreeSet<i64>,
        real_triangles: bool,
    ) -> RenderPipelineRef {
        let on = |cap| self.state.enabled(cap) == Some(true);
        let strip = matches!(topology, PrimitiveTopology::TriangleStrip | PrimitiveTopology::LineStrip);
        let tri = matches!(topology, PrimitiveTopology::TriangleList | PrimitiveTopology::TriangleStrip) && real_triangles;
        let cull = if tri && on(GL_CULL_FACE) { if self.state.raster.cull_face == GL_FRONT { CullMode::Front } else { CullMode::Back } } else { CullMode::None };
        // WebGPU evaluates winding in NDC. Lower-left origin: the vertex shader negates y, inverting the winding.
        // Upper-left origin: GL evaluates facing in window space where y is negated. Either way GL's front face maps
        // to the opposite WebGPU winding. The vertex stage flips y for WebGPU's y-down framebuffer, which mirrors the
        // winding; with a GL_UPPER_LEFT clip origin it does not flip, and GL classifies faces in the flipped window
        // space.
        let cw = (self.state.raster.front_face == GL_CCW) != (self.state.raster.clip_origin == GL_UPPER_LEFT);
        let front_ccw = !cw;
        let unclipped = on(GL_DEPTH_CLAMP) && self.adapter.features().has(gpu::Feature::DepthClipControl);
        let const_plan = self.blend_constant_plan(Some(t));
        // drawEarlyMarker's depth / stencil pass: a fragment stage marking the samples that pass (no blending, all
        // written).
        let marker_pass = fs.is_none() && self.draw.early_marker_pass;
        // The polygon offset of a draw without a fragment shader (or of the marker pass) applied by the fragment stage
        // (`polygon_offset_fragment`): a stage that writes the offset depth (after the GL_DEPTH_CLAMP emulation's
        // restore), the flat slope input of polygons drawn as lines / points at the location the draw gave it.
        let po_stage = if fs.is_none() { self.polygon_offset_fragment(t, None, None) } else { None };
        let po_slope = self.draw.po_slope_location;
        let marker_module;
        let fs = if marker_pass {
            // (With the GL_DEPTH_CLAMP emulation the marker pass tests the restored depth too.)
            let dc = self.depth_clamp_emulation(t).filter(|d| d.write);
            let wgsl = match (dc, po_stage) {
                (dc, Some(po)) => gl_shader::linker::fragment_outputs::polygon_offset_depth_fragment_ex(&po, dc.as_ref(), true, po_slope),
                (Some(dc), None) => gl_shader::linker::depth_clamp::marker_fragment(&dc),
                (None, None) => gl_shader::tag_wgsl!(
                    "fragment stage of the marker pass of the early fragment tests emulation: writes a constant to the marker target for every sample that \
                     passes the depth and stencil tests, so that the shader pass can tell them apart.",
                    "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0f); }"
                ),
            };
            marker_module = self.draw.cache.shader_module(&self.adapter, &ShaderModuleDesc { label: "early tests marker".into(), wgsl });
            Some(&marker_module)
        } else {
            fs
        };
        // A draw without a fragment shader (colors masked): with the GL_DEPTH_CLAMP emulation its depth is still
        // restored and clamped, by a fragment stage that only writes the depth.
        let shaderless = fs.is_none();
        let depth_only_module;
        let fs = match self.depth_clamp_emulation(t).filter(|d| d.write && shaderless && po_stage.is_none()) {
            Some(dc) => {
                depth_only_module = self.draw.cache.shader_module(
                    &self.adapter,
                    &ShaderModuleDesc { label: "depth clamp".into(), wgsl: gl_shader::linker::depth_clamp::depth_only_fragment(&dc) },
                );
                Some(&depth_only_module)
            }
            None => fs,
        };
        // Likewise with the polygon offset applied by the fragment stage (`polygon_offset_fragment`): a stage that only
        // writes the offset depth.
        let po_only_module;
        let fs = match po_stage.filter(|_| fs.is_none()) {
            Some(po) => {
                let dc = self.depth_clamp_emulation(t).filter(|d| d.write);
                po_only_module = self.draw.cache.shader_module(
                    &self.adapter,
                    &ShaderModuleDesc { label: "polygon offset".into(), wgsl: gl_shader::linker::fragment_outputs::polygon_offset_depth_fragment_ex(&po, dc.as_ref(), false, po_slope) },
                );
                Some(&po_only_module)
            }
            None => fs,
        };
        // Exact GL_SAMPLES_PASSED (`queries/exact_samples.rs`) of a draw without a fragment shader: a stage that only writes the
        // count target. (With a depth-writing stage of the emulations above, the count target is written by neither: reported.)
        let count_loc = self.draw.sample_count_output.filter(|_| shaderless && !self.draw.suppress_occlusion);
        let count_only_module;
        let fs = match count_loc {
            Some(k) if fs.is_none() => {
                count_only_module = self.draw.cache.shader_module(
                    &self.adapter,
                    &ShaderModuleDesc { label: "sample count".into(), wgsl: format!("@fragment fn main() -> @location({k}) vec4<f32> {{ return vec4<f32>(1.0); }}") },
                );
                Some(&count_only_module)
            }
            Some(_) => {
                eprintln!("Twilight: GL_SAMPLES_PASSED: a draw without a fragment shader under depth clamp / polygon offset emulation is not counted");
                fs
            }
            None => fs,
        };
        let blendable32 = self.adapter.features().has(gpu::Feature::Float32Blendable);
        let logic_op_on = on(GL_COLOR_LOGIC_OP);
        let targets: Vec<Option<ColorTargetState>> = t
            .colors
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let c = c.as_ref()?;
                if marker_pass || self.draw.mark_output.is_some() {
                    return Some(ColorTargetState { format: c.format, blend: None, write_mask: 0xF });
                }
                let b = &self.state.frag.blend[i];
                let mut write_mask = self.write_mask_of(i, Some(c));
                if count_loc != Some(i as i64) && (shaderless || !color_targets.contains(&(i as i64))) {
                    write_mask = 0;
                }
                let mut st = ColorTargetState { format: c.format, blend: None, write_mask };
                let can_blend = c.kind == ColorKind::Float && (c.blendable || blendable32);
                // An enabled logic op replaces blending (GL 4.6 17.3.9; as Mesa, for every buffer), also with GL_COPY
                // (which needs no logic-op pass).
                // (A device without dual-source blending blends with the second output in a composite pass: see `Redirect::DualSource`.)
                let second = !self.adapter.features().has(gpu::Feature::DualSourceBlending) && [b.src_rgb, b.dst_rgb, b.src_alpha, b.dst_alpha].into_iter().any(crate::mappings::uses_dual_source);
                if b.enabled && can_blend && write_mask != 0 && !logic_op_on && !second {
                    st.blend = Some(BlendState {
                        color: Self::blend_component(b.eq_rgb, b.src_rgb, b.dst_rgb, const_plan.shader_factors.contains_key(&(i as i64))),
                        alpha: Self::blend_component(b.eq_alpha, b.src_alpha, b.dst_alpha, false),
                    });
                }
                Some(st)
            })
            .collect();
        let mut depth_stencil: Option<DepthStencilState> = None;
        if let Some(d) = t.depth {
            let fmt = d.format;
            let d_test = on(GL_DEPTH_TEST);
            let mut ds = DepthStencilState {
                format: fmt,
                depth_write_enabled: false,
                depth_compare: gpu::CompareFunction::Always,
                stencil_front: StencilFaceState::default(),
                stencil_back: StencilFaceState::default(),
                stencil_read_mask: 0xFFFF_FFFF,
                stencil_write_mask: 0xFFFF_FFFF,
                depth_bias: 0,
                depth_bias_slope_scale: 0.0,
                depth_bias_clamp: 0.0,
            };
            if fmt.has_depth() {
                // Without an attached GL depth buffer the depth test always passes and nothing is written.
                let en = d_test && ds_depth(Some(&d));
                ds.depth_compare = if en { compare_func(self.state.frag.depth_func) } else { gpu::CompareFunction::Always };
                ds.depth_write_enabled = en && self.state.depth_mask;
            }
            if ds_stencil(Some(&d)) && on(GL_STENCIL_TEST) {
                let face = |s: &crate::state::fragment_ops::StencilFace| StencilFaceState {
                    compare: compare_func(s.func),
                    fail_op: stencil_op(s.fail),
                    depth_fail_op: stencil_op(s.zfail),
                    pass_op: stencil_op(s.zpass),
                };
                let f = self.state.frag.stencil_front;
                ds.stencil_front = face(&f);
                ds.stencil_back = face(&self.state.frag.stencil_back);
                ds.stencil_read_mask = f.value_mask & 0xff;
                ds.stencil_write_mask = f.write_mask & 0xff;
            }
            if let (true, true, Some(po)) = (tri, fmt.has_depth(), self.polygon_offset_plan(Some(t)).and_then(|p| p.hw)) {
                ds.depth_bias = po.bias;
                ds.depth_bias_slope_scale = po.slope as f32;
                ds.depth_bias_clamp = po.clamp as f32;
            }
            depth_stencil = Some(ds);
        }
        let mut mask: u32 = 0xffff_ffff;
        // GL_MULTISAMPLE disabled: the multisample fragment operations (sample mask, sample coverage, alpha to
        // coverage) are skipped and the fragment has full coverage (GL 4.6 sections 14.3.1, 14.9.3).
        let ms_on = on(GL_MULTISAMPLE);
        if t.samples > 1 && ms_on {
            if on(GL_SAMPLE_MASK) {
                mask &= self.state.frag.sample_mask;
            }
            if on(GL_SAMPLE_COVERAGE) {
                let (value, invert) = self.state.frag.sample_coverage;
                let n = js_round(f64::from(value) * f64::from(t.samples)) as u32;
                let mut m = low_bits(n);
                if invert {
                    m = !m & low_bits(t.samples);
                }
                mask &= m;
            }
            // (Bits of samples beyond the count have no effect; GPURenderPipeline masks are unsigned.)
            mask &= low_bits(t.samples);
        }
        // With alpha-to-one, alpha-to-coverage is computed in the fragment shader (see fragment_variant).
        let a2c = t.samples > 1
            && ms_on
            && on(GL_SAMPLE_ALPHA_TO_COVERAGE)
            && !on(GL_SAMPLE_ALPHA_TO_ONE)
            && !self.draw.draw_fs_sample_mask
            && fs.is_some()
            && !shaderless
            && color_targets.contains(&0)
            && !Self::int_color_buffer0(t)
            && self.state.frag.a2c_dither_mode != GL_ALPHA_TO_COVERAGE_DITHER_ENABLE_NV;
        let vb_layouts: Vec<gpu::VertexBufferLayout> = slots.iter().map(|s| s.layout.clone()).collect();
        let primitive = PrimitiveState { topology, strip_index_format: if strip { index_format } else { None }, front_ccw, cull_mode: cull, unclipped_depth: unclipped };
        let multisample = MultisampleState { count: t.samples, mask, alpha_to_coverage_enabled: a2c };
        let key = RenderPipelineKey {
            layout: layout_key.to_string(),
            vs: vs.id().0,
            fs: fs.map_or(0, |f| f.id().0),
            vertex_buffers: vb_layouts,
            primitive,
            targets,
            depth_stencil: depth_stencil.as_ref().map(DepthStencilKey::of),
            multisample,
        };
        if let Some(p) = self.draw.render_pipelines.get(&key) {
            return p.clone();
        }
        // (A miss: the vectors of the key are the ones of the description.)
        let vb_layouts = key.vertex_buffers.clone();
        let targets = key.targets.clone();
        let empty = if fs.is_none() { Some(self.empty_fragment()) } else { None };
        let frag_module = fs.or(empty.as_ref()).cloned();
        let frag_targets = if !shaderless {
            targets
        } else {
            let count = count_loc;
            targets
                .into_iter()
                .enumerate()
                .map(|(i, x)| x.map(|x| if count == Some(i as i64) { x } else { ColorTargetState { format: x.format, blend: None, write_mask: 0 } }))
                .collect()
        };
        let desc = RenderPipelineDesc {
            label: "Twilight draw".into(),
            layout: layout.id(),
            vertex: ProgrammableStage { module: vs.id(), entry_point: "main".into() },
            vertex_buffers: vb_layouts,
            fragment: frag_module.as_ref().map(|m| ProgrammableStage { module: m.id(), entry_point: "main".into() }),
            targets: frag_targets,
            primitive,
            depth_stencil,
            multisample,
        };
        let p = self.draw.cache.render_pipeline(&self.adapter, &desc, layout, vs, frag_module.as_ref());
        // (An evicted pipeline stays alive until the last lease is dropped: recorded commands may still use it.)
        self.draw.render_pipelines.insert(key, p.clone());
        p
    }

    /// Primitives of `count` vertices of a draw mode (GL 4.6 10.1; a two-vertex line loop is one segment) (TS
    /// `primitivesOf`).
    pub(crate) fn primitives_of(&self, mode: GLenum, count: i64) -> i64 {
        match mode {
            GL_POINTS => count,
            GL_LINES => count / 2,
            GL_LINE_STRIP => (count - 1).max(0),
            GL_LINE_LOOP => {
                if count > 2 {
                    count
                } else if count == 2 {
                    1
                } else {
                    0
                }
            }
            GL_TRIANGLES => count / 3,
            GL_LINES_ADJACENCY => count / 4,
            GL_LINE_STRIP_ADJACENCY => (count - 3).max(0),
            GL_TRIANGLES_ADJACENCY => count / 6,
            GL_TRIANGLE_STRIP_ADJACENCY => {
                if count >= 6 {
                    (count - 4) / 2
                } else {
                    0
                }
            }
            GL_PATCHES => count / i64::from(self.state.raster.patch_vertices.max(1)),
            _ => (count - 2).max(0),
        }
    }
}
