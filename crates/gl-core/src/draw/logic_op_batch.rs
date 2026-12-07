//! Batched primitive order for GL_COLOR_LOGIC_OP (see `crate::logicop`).
//!
//! A logic op that reads the destination must apply the fragments of a draw one after the other. The exact fallback
//! (`redirect_fetch::draw_primitive_ordered`) makes one redirected pass + composite per primitive. Here the window-space
//! bounds of every primitive are captured first (the vertex stage as a compute pass writing gl_Position, read back
//! once), and the primitives are scheduled into passes whose primitives touch pairwise disjoint pixel boxes:
//!
//! * levels: a primitive's level is one more than the highest level of the earlier primitives its box overlaps. Every
//!   pair of overlapping primitives keeps its submission order across levels, and inside a level no pixel is touched
//!   twice, so drawing the levels in order (one composite each) is the result of drawing every primitive in order.
//!   Levels need the draw's indices on the CPU (a level is drawn from a u32 index list).
//! * runs: the primitives cut greedily, in submission order, into consecutive runs without overlaps (drawn as index or
//!   vertex ranges of the draw: no CPU indices needed).
//!
//! The plan with fewer passes is used; a draw whose primitives do not overlap at all becomes a single pass. Boxes are
//! conservative: rasterization rules, sample positions and smoothing (+2 pixels), line width, point size (gl_PointSize
//! captured when the program sets it), and the whole clip rectangle for primitives with a vertex at w <= 0 or
//! non-finite. They are clipped to the scissor rectangle and the framebuffer. Overlaps are found with a uniform grid
//! (cells fully covered by a box keep only the highest value; partially covered ones list their boxes; past a work
//! budget the per-cell maxima are used: more passes, never fewer).
//!
//! The capture blocks on its readback, which drains the GPU queue (the CPU no longer records ahead of the GPU): for draws
//! whose primitives overlap heavily (passes ≈ primitives) that stall is pure loss. So every draw shape remembers what its
//! last capture found ([`LogicOpHistory`]): a shape whose plan did not at least halve the passes is drawn per primitive
//! (no capture) for a while, measured again after a growing number of draws. The choice only picks between two exact
//! paths, so a stale history costs time, never correctness.
//!
//! Draws whose bounds cannot be captured exactly keep the per-primitive path: geometry / tessellation stages, vertex
//! shaders with side effects (the capture would repeat them), gl_ViewportIndex or multiview outputs, fragment shaders
//! reading gl_PrimitiveID (its numbering), transform feedback, primitive restart left in the indices, an upper-left
//! clip origin, viewport swizzles, tiled passes, too many vertices, and hosts that cannot block on the readback.

use std::collections::HashMap;
use std::sync::Arc;

use gl_shader::pulling::{CaptureItem, PullOutput};
use gl_shader::translator::ShaderStage;
use gl_shader::types::{GType, ScalarKind};
use gpu::{buffer_usage, BufferDesc, ReadSource, Resource};

use super::types::{DrawOpts, Indices};
use super::vertex_input::ForcePull;
use crate::enums::*;
use crate::mappings::DrawMode;
use crate::types::GLenum;
use crate::xfb::capture::CaptureItems;
use crate::Context;

/// Fewer primitives (times instances) than this are drawn one at a time (the capture costs a readback).
pub(crate) const MIN_BATCH_PRIMITIVES: i64 = 4;
/// The most vertices (times instances) a bounds capture reads back (16 bytes each, 20 with gl_PointSize).
pub(crate) const MAX_CAPTURE_VERTICES: i64 = 1 << 20;
/// Pixels added to every box (rasterization rules, sample positions, smoothing, compute / vertex precision).
const BASE_PAD: f64 = 2.0;
/// Most grid cells of the overlap search.
const MAX_CELLS: i64 = 1 << 16;

/// Draws of a shape whose last capture did not pay are drawn per primitive this many times before the next capture
/// (doubling while it keeps not paying, up to `MAX_SKIP`).
const MIN_SKIP: u32 = 4;
const MAX_SKIP: u32 = 128;
/// Most draw shapes remembered (the history is cleared when full).
const MAX_SHAPES: usize = 256;

/// What identifies a draw for [`LogicOpHistory`]: the vertex program, the vertex array object, and the draw's range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BatchKey {
    pub vs: u32,
    pub vao: u32,
    pub mode: GLenum,
    pub first: i64,
    pub count: i64,
    pub instances: i64,
    pub index_type: Option<GLenum>,
    /// The element buffer offset (0 for client indices).
    pub indices: u64,
    pub base_vertex: i32,
    pub base_instance: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct ShapeRecord {
    /// Draws left to make per primitive before the next capture.
    skip_left: u32,
    /// The skip set at the last capture that did not pay.
    backoff: u32,
}

/// Per draw shape: whether the last bounds capture paid (see the module docs). Shapes without a record are captured.
#[derive(Debug, Default)]
pub(crate) struct LogicOpHistory {
    shapes: HashMap<BatchKey, ShapeRecord>,
}

impl LogicOpHistory {
    /// Whether to capture the bounds of a draw of shape `key` (else: per primitive, counted as one skipped draw).
    pub(crate) fn should_capture(&mut self, key: &BatchKey) -> bool {
        match self.shapes.get_mut(key) {
            Some(r) if r.skip_left > 0 => {
                r.skip_left -= 1;
                false
            }
            _ => true,
        }
    }

    /// Records what a capture of shape `key` found: `passes` passes for `prims` primitives (units times instances).
    /// It paid when it at least halved the passes.
    pub(crate) fn record(&mut self, key: BatchKey, passes: usize, prims: usize) {
        if passes.saturating_mul(2) <= prims {
            self.shapes.remove(&key);
            return;
        }
        if self.shapes.len() >= MAX_SHAPES && !self.shapes.contains_key(&key) {
            self.shapes.clear();
        }
        let r = self.shapes.entry(key).or_default();
        r.backoff = if r.backoff == 0 { MIN_SKIP } else { r.backoff.saturating_mul(2).min(MAX_SKIP) };
        r.skip_left = r.backoff;
    }
}

/// Pixels [x0, x1) × [y0, y1) in window coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PixBox {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl PixBox {
    pub(crate) fn overlaps(&self, o: &PixBox) -> bool {
        self.x0 < o.x1 && o.x0 < self.x1 && self.y0 < o.y1 && o.y0 < self.y1
    }

    fn contains(&self, o: &PixBox) -> bool {
        self.x0 <= o.x0 && self.y0 <= o.y0 && self.x1 >= o.x1 && self.y1 >= o.y1
    }
}

/// How clip positions become pixel boxes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundsParams {
    /// The GL viewport (x, y, width, height).
    pub viewport: [f64; 4],
    /// Pixels added on every side (also the line width).
    pub pad: f64,
    /// Points (and polygon mode POINT): the point size when no per-vertex size is given; half of it is added.
    pub point_size: Option<f64>,
    /// The pixels any fragment can reach: the scissor rectangle within the framebuffer.
    pub clip: PixBox,
}

/// The pixel box a primitive (its clip positions, and per-vertex point sizes) can touch; `None`: no pixel.
pub(crate) fn primitive_box(verts: &[[f32; 4]], sizes: Option<&[f32]>, p: &BoundsParams) -> Option<PixBox> {
    if verts.is_empty() {
        return None;
    }
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for (j, v) in verts.iter().enumerate() {
        let [x, y, _, w] = v.map(f64::from);
        let half = match p.point_size {
            Some(s) => {
                let s = sizes.and_then(|z| z.get(j)).map_or(s, |&z| f64::from(z));
                if !s.is_finite() {
                    return Some(p.clip);
                }
                0.5 * s.max(1.0)
            }
            None => 0.0,
        };
        // (Clipped primitives with every w > 0 stay within the hull of the projected vertices.)
        if w.is_nan() || w <= 0.0 || !x.is_finite() || !y.is_finite() {
            return Some(p.clip);
        }
        let xw = p.viewport[0] + (x / w + 1.0) * 0.5 * p.viewport[2];
        let yw = p.viewport[1] + (y / w + 1.0) * 0.5 * p.viewport[3];
        if !xw.is_finite() || !yw.is_finite() {
            return Some(p.clip);
        }
        let extra = p.pad + half + 1e-5 * xw.abs().max(yw.abs());
        lo[0] = lo[0].min(xw - extra);
        lo[1] = lo[1].min(yw - extra);
        hi[0] = hi[0].max(xw + extra);
        hi[1] = hi[1].max(yw + extra);
    }
    let lim = f64::from(1i32 << 30);
    let fl = |v: f64| v.floor().clamp(-lim, lim) as i32;
    let ce = |v: f64| v.ceil().clamp(-lim, lim) as i32 + 1;
    let b = PixBox { x0: fl(lo[0]).max(p.clip.x0), y0: fl(lo[1]).max(p.clip.y0), x1: ce(hi[0]).min(p.clip.x1), y1: ce(hi[1]).min(p.clip.y1) };
    (b.x0 < b.x1 && b.y0 < b.y1).then_some(b)
}

/// For each box, in order, the largest value of the earlier boxes it overlaps (values given at insertion).
pub(crate) struct OverlapGrid {
    ox: i64,
    oy: i64,
    cell: i64,
    cols: i64,
    rows: i64,
    /// Per cell: the largest value of the boxes covering the whole cell.
    full: Vec<u32>,
    /// Per cell: the largest value of the boxes covering part of it, and those boxes.
    part_max: Vec<u32>,
    part: Vec<Vec<(PixBox, u32)>>,
    /// Box comparisons left before the per-cell maxima stand in for them.
    budget: u64,
}

impl OverlapGrid {
    /// A grid over `area`, its cells about `typical` pixels wide (at most `MAX_CELLS` cells).
    pub(crate) fn new(area: PixBox, typical: f64, n: usize) -> OverlapGrid {
        let w = i64::from(area.x1) - i64::from(area.x0);
        let h = i64::from(area.y1) - i64::from(area.y0);
        let mut cell = (typical.ceil() as i64).max(1);
        let min_cell = (((w.max(1) * h.max(1)) as f64 / MAX_CELLS as f64).sqrt().ceil() as i64).max(1);
        cell = cell.max(min_cell);
        let mut cols = (w + cell - 1) / cell;
        let mut rows = (h + cell - 1) / cell;
        while cols.max(1) * rows.max(1) > MAX_CELLS {
            cell *= 2;
            cols = (w + cell - 1) / cell;
            rows = (h + cell - 1) / cell;
        }
        let (cols, rows) = (cols.max(1), rows.max(1));
        let cells = (cols * rows) as usize;
        OverlapGrid {
            ox: i64::from(area.x0),
            oy: i64::from(area.y0),
            cell,
            cols,
            rows,
            full: vec![0; cells],
            part_max: vec![0; cells],
            part: vec![Vec::new(); cells],
            budget: 64 * n as u64 + (1 << 20),
        }
    }

    /// The cells a box touches: columns cx0..=cx1, rows cy0..=cy1.
    fn span(&self, b: &PixBox) -> (i64, i64, i64, i64) {
        let c = |v: i64, o: i64, m: i64| ((v - o).div_euclid(self.cell)).clamp(0, m - 1);
        (
            c(i64::from(b.x0), self.ox, self.cols),
            c(i64::from(b.x1) - 1, self.ox, self.cols),
            c(i64::from(b.y0), self.oy, self.rows),
            c(i64::from(b.y1) - 1, self.oy, self.rows),
        )
    }

    fn cell_box(&self, cx: i64, cy: i64) -> PixBox {
        let x0 = self.ox + cx * self.cell;
        let y0 = self.oy + cy * self.cell;
        let c = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        PixBox { x0: c(x0), y0: c(y0), x1: c(x0 + self.cell), y1: c(y0 + self.cell) }
    }

    /// The largest value of the inserted boxes overlapping `b` (0: none); may be larger (never smaller) once the
    /// comparison budget is spent.
    pub(crate) fn query(&mut self, b: &PixBox) -> u32 {
        let (cx0, cx1, cy0, cy1) = self.span(b);
        let mut r = 0u32;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let i = (cy * self.cols + cx) as usize;
                r = r.max(self.full[i]);
                if self.part_max[i] <= r {
                    continue;
                }
                let list = &self.part[i];
                if self.budget >= list.len() as u64 {
                    self.budget -= list.len() as u64;
                    for (e, v) in list {
                        if *v > r && e.overlaps(b) {
                            r = *v;
                        }
                    }
                } else {
                    r = r.max(self.part_max[i]);
                }
            }
        }
        r
    }

    pub(crate) fn insert(&mut self, b: &PixBox, value: u32) {
        let (cx0, cx1, cy0, cy1) = self.span(b);
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let i = (cy * self.cols + cx) as usize;
                if b.contains(&self.cell_box(cx, cy)) {
                    if value > self.full[i] {
                        let f = value;
                        self.full[i] = f;
                        // (Entries at or below the cover can no longer raise a query of this cell.)
                        self.part[i].retain(|e| e.1 > f);
                    }
                } else {
                    self.part[i].push((*b, value));
                    self.part_max[i] = self.part_max[i].max(value);
                }
            }
        }
    }
}

fn grid_for(boxes: &[Option<PixBox>]) -> Option<OverlapGrid> {
    let mut area: Option<PixBox> = None;
    let mut dims = 0f64;
    let mut n = 0usize;
    for b in boxes.iter().flatten() {
        area = Some(match area {
            None => *b,
            Some(a) => PixBox { x0: a.x0.min(b.x0), y0: a.y0.min(b.y0), x1: a.x1.max(b.x1), y1: a.y1.max(b.y1) },
        });
        dims += 0.5 * (f64::from(b.x1 - b.x0) + f64::from(b.y1 - b.y0));
        n += 1;
    }
    area.map(|a| OverlapGrid::new(a, dims / n.max(1) as f64, boxes.len()))
}

/// The level of each box: one more than the highest level of the earlier boxes it overlaps (0 for none, and for
/// boxes touching no pixel).
pub(crate) fn overlap_levels(boxes: &[Option<PixBox>]) -> Vec<u32> {
    let mut out = vec![0u32; boxes.len()];
    let Some(mut g) = grid_for(boxes) else { return out };
    for (i, b) in boxes.iter().enumerate() {
        if let Some(b) = b {
            let l = g.query(b);
            out[i] = l;
            g.insert(b, l + 1);
        }
    }
    out
}

/// The starts of the greedy runs: consecutive boxes of which no two overlap (the first run starts at 0).
pub(crate) fn overlap_runs(boxes: &[Option<PixBox>]) -> Vec<usize> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let mut starts = vec![0usize];
    let Some(mut g) = grid_for(boxes) else { return starts };
    let mut start = 0usize;
    for (i, b) in boxes.iter().enumerate() {
        if let Some(b) = b {
            // (Values are index + 1: an overlap with box q >= start ends the run.)
            if g.query(b) as usize > start {
                start = i;
                starts.push(i);
            }
            g.insert(b, i as u32 + 1);
        }
    }
    starts
}

/// One pass of a batched draw: units (groups of primitives) of instances [inst, inst + instances).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Pass {
    /// Units [first, first + len).
    Range { first: u32, len: u32, inst: u32, instances: u32 },
    /// The listed units (ascending).
    List { units: Vec<u32>, inst: u32, instances: u32 },
}

/// The passes of greedy runs over `units` units per instance (`starts` from `overlap_runs` of every instance's
/// units in order): a run within an instance is one range, across instances a partial head, the whole instances
/// between (one instanced pass) and a partial tail.
pub(crate) fn run_passes(starts: &[usize], units: usize, total: usize) -> Vec<Pass> {
    let mut out = Vec::new();
    if units == 0 {
        return out;
    }
    for (r, &a) in starts.iter().enumerate() {
        let b = starts.get(r + 1).copied().unwrap_or(total);
        if b <= a {
            continue;
        }
        let (ia, ib) = (a / units, (b - 1) / units);
        if ia == ib {
            out.push(Pass::Range { first: (a % units) as u32, len: (b - a) as u32, inst: ia as u32, instances: 1 });
            continue;
        }
        let mut full0 = ia;
        if a % units != 0 {
            out.push(Pass::Range { first: (a % units) as u32, len: (units - a % units) as u32, inst: ia as u32, instances: 1 });
            full0 = ia + 1;
        }
        let full1 = if b % units != 0 { ib } else { ib + 1 };
        if full1 > full0 {
            out.push(Pass::Range { first: 0, len: units as u32, inst: full0 as u32, instances: (full1 - full0) as u32 });
        }
        if b % units != 0 {
            out.push(Pass::Range { first: 0, len: (b % units) as u32, inst: ib as u32, instances: 1 });
        }
    }
    out
}

/// The passes of `overlap_levels` (`levels` of every instance's units in order): per level, one pass per instance
/// (consecutive instances with the same units share an instanced pass); consecutive units become ranges.
pub(crate) fn level_passes(levels: &[u32], units: usize) -> Vec<Pass> {
    let mut out = Vec::new();
    if units == 0 || levels.is_empty() {
        return out;
    }
    let nl = levels.iter().copied().max().unwrap_or(0) as usize + 1;
    let mut by_level: Vec<Vec<usize>> = vec![Vec::new(); nl];
    for (t, &l) in levels.iter().enumerate() {
        by_level[l as usize].push(t);
    }
    for ids in by_level {
        // (inst, units) groups, merged across consecutive instances with the same units.
        let mut groups: Vec<(u32, u32, Vec<u32>)> = Vec::new();
        let mut k = 0;
        while k < ids.len() {
            let inst = ids[k] / units;
            let mut us = Vec::new();
            while k < ids.len() && ids[k] / units == inst {
                us.push((ids[k] % units) as u32);
                k += 1;
            }
            match groups.last_mut() {
                Some((i0, n, u)) if *i0 + *n == inst as u32 && *u == us => *n += 1,
                _ => groups.push((inst as u32, 1, us)),
            }
        }
        for (inst, instances, us) in groups {
            let contiguous = us.windows(2).all(|w| w[1] == w[0] + 1);
            out.push(if contiguous {
                Pass::Range { first: us[0], len: us.len() as u32, inst, instances }
            } else {
                Pass::List { units: us, inst, instances }
            });
        }
    }
    out
}

/// Picks the plan with fewer passes (levels only when `lists_ok` or every level pass is a range); ties go to runs.
pub(crate) fn choose_passes(boxes: &[Option<PixBox>], units: usize, lists_ok: bool) -> Vec<Pass> {
    let runs = run_passes(&overlap_runs(boxes), units, boxes.len());
    let levels = level_passes(&overlap_levels(boxes), units);
    let usable = lists_ok || levels.iter().all(|p| matches!(p, Pass::Range { .. }));
    if usable && levels.len() < runs.len() {
        levels
    } else {
        runs
    }
}

/// Decodes little-endian indices of `size` bytes.
fn decode_indices(bytes: &[u8], size: usize) -> Vec<u32> {
    match size {
        1 => bytes.iter().map(|&b| u32::from(b)).collect(),
        2 => bytes.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
        _ => bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
    }
}

impl Context {
    /// The sub-draws of a logic-op draw batched by primitive bounds (see the module doc), or `None`: draw one
    /// primitive at a time. `mode` is a list mode of `k` vertices per primitive (`base`: the list form of the draw,
    /// `prims` primitives per instance).
    pub(crate) fn logic_op_batches(&mut self, func: &str, mode: GLenum, base: &DrawOpts, k: i64, prims: i64, instances: i64) -> Option<Vec<DrawOpts>> {
        if prims * instances < MIN_BATCH_PRIMITIVES || !matches!(mode, GL_POINTS | GL_LINES | GL_TRIANGLES) || k <= 0 {
            return None;
        }
        if base.indirect.is_some() || base.edge_mask || base.prim_words || base.count < prims * k {
            return None;
        }
        let total = base.count.checked_mul(instances)?;
        if total > MAX_CAPTURE_VERTICES {
            return None;
        }
        let st = self.active_stages();
        let vs = st.vs?;
        if st.gs.is_some() || st.tes.is_some() || st.tcs.is_some() || self.draw.tile.is_some() {
            return None;
        }
        let xfb = self.xfb_draw_state();
        if xfb.active && !xfb.paused {
            return None;
        }
        if base.index_type.is_some() && !base.restart_resolved && self.restart_value(base.index_type).is_some() {
            return None;
        }
        if self.state.raster.clip_origin == GL_UPPER_LEFT {
            return None;
        }
        let identity = [GL_VIEWPORT_SWIZZLE_POSITIVE_X_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_Y_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_Z_NV, GL_VIEWPORT_SWIZZLE_POSITIVE_W_NV];
        if self.state.vp.swizzles[0] != identity {
            return None;
        }
        let (unsafe_vs, psize_out) = self.with_stage(vs, ShaderStage::Vertex, |s| {
            let bad = gl_shader::linker::stage_module::vertex_side_effects(s)
                || s.builtin_outputs.contains("gl_ViewportIndex")
                || s.num_views.is_some_and(|n| n > 1)
                || !s.builtin_outputs.contains("gl_Position");
            (bad, s.builtin_outputs.contains("gl_PointSize"))
        })?;
        if unsafe_vs {
            return None;
        }
        if st.fs.and_then(|p| self.with_stage(p, ShaderStage::Fragment, |s| s.builtin_inputs.contains("gl_PrimitiveID"))).unwrap_or(false) {
            return None;
        }
        let [vx, vy, vw, vh] = self.state.viewport.map(f64::from);
        let max_r = (self.adapter.limits().max_texture_dimension_2d * 2) as f64 - 1.0;
        if vx < -max_r || vy < -max_r || vx + vw > max_r || vy + vh > max_r {
            return None;
        }
        let t = self.draw_render_targets().ok()?;
        let clip = super::pipeline::scissor_of(self.scissor_test_on(), self.state.scissor, t.width, t.height);
        // Window-space padding: lines (and polygons drawn as lines) by their width, points by their size.
        let tri = mode == GL_TRIANGLES;
        let modes = self.polygon_modes();
        let lineish = mode == GL_LINES || (tri && modes.contains(&GL_LINE));
        let pointish = mode == GL_POINTS || (tri && modes.contains(&GL_POINT));
        let mut pad = BASE_PAD;
        if lineish {
            let w = f64::from(self.state.raster.line_width);
            if !w.is_finite() {
                return None;
            }
            pad += w.max(1.0);
        }
        let point_size = pointish.then(|| f64::from(self.state.raster.point_size));
        let capture_psize = pointish && psize_out && self.program_point_size_enabled();
        // Units: the triangles of one decomposed quad / polygon stay together (one GL primitive).
        let u = match base.prim_divisor {
            Some(d) if tri && d > 1 && prims % i64::from(d) == 0 => i64::from(d),
            _ => 1,
        };
        let units = (prims / u) as usize;
        let Some(clip) = clip else {
            // (Nothing can be drawn: one pass, as without logic op.)
            return Some(vec![self.batch_range_opts(base, k, u, &Pass::Range { first: 0, len: units as u32, inst: 0, instances: instances as u32 })]);
        };
        let clip = PixBox { x0: clip[0] as i32, y0: clip[1] as i32, x1: (clip[0] + clip[2]) as i32, y1: (clip[1] + clip[3]) as i32 };
        // (A shape whose last capture did not pay: per primitive, without the capture's stall.)
        let key = BatchKey {
            vs,
            vao: self.vertex.bound,
            mode,
            first: base.first,
            count: base.count,
            instances,
            index_type: base.index_type,
            indices: base.indices.offset(),
            base_vertex: base.base_vertex,
            base_instance: base.base_instance,
        };
        if !self.draw.logic_op_history.should_capture(&key) {
            return None;
        }
        // CPU indices (for level passes drawn from index lists).
        let cpu: Option<Vec<u32>> = match base.index_type {
            None => None,
            Some(ty) => match &base.indices {
                Indices::Client(b) => {
                    let size = base.index_size() as usize;
                    let n = base.count as usize * size;
                    (b.len() >= n).then(|| decode_indices(&b[..n], size))
                }
                _ if self.gpu_only_indices(base) => None,
                _ => {
                    let eb = self.vao_element_buffer();
                    self.read_indices(eb, None, ty, base.indices.offset(), base.count, func).ok().flatten()
                }
            },
        };
        let lists_ok = base.index_type.is_none() || cpu.is_some();
        let (pos, sizes) = self.capture_clip_positions(func, base, vs, instances, capture_psize)?;
        if pos.len() < total as usize {
            return None;
        }
        let params = BoundsParams { viewport: [vx, vy, vw, vh], pad, point_size, clip };
        let per_unit = (u * k) as usize;
        let count = base.count as usize;
        let mut boxes = Vec::with_capacity(units * instances as usize);
        for inst in 0..instances as usize {
            for unit in 0..units {
                let a = inst * count + unit * per_unit;
                let sz = sizes.as_ref().map(|s| &s[a..a + per_unit]);
                boxes.push(primitive_box(&pos[a..a + per_unit], sz, &params));
            }
        }
        let passes = choose_passes(&boxes, units, lists_ok);
        self.draw.logic_op_history.record(key, passes.len(), boxes.len());
        Some(
            passes
                .iter()
                .map(|p| match p {
                    Pass::Range { .. } => self.batch_range_opts(base, k, u, p),
                    Pass::List { units: us, inst, instances } => {
                        let mut idx: Vec<u32> = Vec::with_capacity(us.len() * per_unit);
                        for &unit in us {
                            for v in unit as usize * per_unit..(unit as usize + 1) * per_unit {
                                idx.push(match &cpu {
                                    Some(c) => c[v],
                                    None => (base.first + v as i64) as u32,
                                });
                            }
                        }
                        let bytes: Vec<u8> = idx.iter().flat_map(|v| v.to_le_bytes()).collect();
                        DrawOpts {
                            first: 0,
                            count: idx.len() as i64,
                            instances: i64::from(*instances),
                            base_instance: base.base_instance.wrapping_add(*inst),
                            index_type: Some(GL_UNSIGNED_INT),
                            indices: Indices::Client(Arc::from(bytes)),
                            base_vertex: if base.index_type.is_none() { 0 } else { base.base_vertex },
                            skip_accounting: true,
                            restart_resolved: true,
                            ..base.clone()
                        }
                    }
                })
                .collect(),
        )
    }

    /// A range pass as a sub-draw of `base` (as the per-primitive sub-draws, `u` primitives of `k` vertices per unit).
    fn batch_range_opts(&self, base: &DrawOpts, k: i64, u: i64, p: &Pass) -> DrawOpts {
        let (first, len, inst, instances) = match p {
            Pass::Range { first, len, inst, instances } => (i64::from(*first), i64::from(*len), *inst, i64::from(*instances)),
            Pass::List { inst, instances, .. } => (0, 0, *inst, i64::from(*instances)),
        };
        let p0 = first * u;
        let np = len * u;
        let size = i64::from(base.index_size());
        let mut o = DrawOpts {
            count: np * k,
            instances,
            base_instance: base.base_instance.wrapping_add(inst),
            skip_accounting: true,
            restart_resolved: true,
            ..base.clone()
        };
        if base.index_type.is_none() {
            o.first = base.first + p0 * k;
        } else if let Indices::Client(b) = &base.indices {
            let from = (p0 * k * size) as usize;
            let to = (from + (np * k * size) as usize).min(b.len());
            o.indices = Indices::Client(Arc::from(&b[from.min(to)..to]));
        } else {
            o.indices = Indices::Offset(base.indices.offset() + (p0 * k * size) as u64);
        }
        o
    }

    /// Runs the vertex stage of the draw as a compute pass capturing gl_Position (and gl_PointSize) of every vertex
    /// (instance-major), and reads them back (blocking). `None`: not captured.
    fn capture_clip_positions(&mut self, func: &str, base: &DrawOpts, vs_prog: u32, instances: i64, psize: bool) -> Option<(Vec<[f32; 4]>, Option<Vec<f32>>)> {
        self.end_pass();
        let opts = DrawOpts { instances, ..base.clone() };
        let vao = self.vao_snapshot();
        let force = ForcePull { output: PullOutput::Points, instances, xfb_base: vec![0] };
        let mut plan = match self.plan_pull(func, DrawMode::Points, &opts, &vao, vs_prog, None, Some(&force), false) {
            Ok(Some(p)) => p,
            _ => return None,
        };
        let total = opts.count * instances;
        let item = |offset: u32, acc: &str, ty: GType| CaptureItem { buffer: 0, offset, acc: acc.to_string(), ty, stream: None };
        let mut items = vec![item(0, "gl_Position", GType::Vector(ScalarKind::Float, 4))];
        if psize {
            items.push(item(16, "gl_PointSize", GType::Scalar(ScalarKind::Float)));
        }
        let stride: usize = if psize { 20 } else { 16 };
        let size = ((total as u64) * stride as u64).max(16);
        let buf = self.adapter.create_buffer(&BufferDesc { label: "logic op bounds", size, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC });
        plan.capture_buffers = Some(vec![Some(buf)]);
        let hdr = (opts.base_vertex, opts.base_instance, opts.draw_id);
        match self.vertex_capture_pass(func, vs_prog, &plan, CaptureItems::Given(items), &[stride as u32], total, hdr, None) {
            Ok(true) => {}
            _ => {
                self.stream.release_after_submit(Resource::Buffer(buf));
                return None;
            }
        }
        self.submit();
        let read = self.adapter.readback(&ReadSource::Buffer { buffer: buf, offset: 0, size });
        self.adapter.release(Resource::Buffer(buf));
        let adapter = self.adapter.clone();
        // (A failed GPU allocation leaves the data stale: per primitive then; the error is reported at its sync point.)
        let done = matches!(adapter.wait(read.future, u64::MAX), gpu::WaitResult::Completed) && adapter.out_of_memory_count() <= self.oom_seen;
        if !done {
            adapter.release_readback(read.id);
            return None;
        }
        let bytes = adapter.take_readback(read.id)?;
        let n = total as usize;
        if bytes.len() < n * stride {
            return None;
        }
        let word = |i: usize| f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        let pos: Vec<[f32; 4]> = (0..n).map(|v| {
            let o = v * stride;
            [word(o), word(o + 4), word(o + 8), word(o + 12)]
        }).collect();
        let sizes: Option<Vec<f32>> = psize.then(|| (0..n).map(|v| word(v * stride + 16)).collect());
        Some((pos, sizes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bx(x0: i32, y0: i32, x1: i32, y1: i32) -> Option<PixBox> {
        Some(PixBox { x0, y0, x1, y1 })
    }

    /// Reference: O(n^2) levels.
    fn naive_levels(b: &[Option<PixBox>]) -> Vec<u32> {
        let mut out = vec![0u32; b.len()];
        for i in 0..b.len() {
            for j in 0..i {
                if let (Some(p), Some(q)) = (b[i], b[j]) {
                    if p.overlaps(&q) {
                        out[i] = out[i].max(out[j] + 1);
                    }
                }
            }
        }
        out
    }

    /// Reference: O(n^2) greedy runs.
    fn naive_runs(b: &[Option<PixBox>]) -> Vec<usize> {
        let mut starts = vec![0];
        let mut s = 0;
        for i in 0..b.len() {
            let hit = (s..i).any(|j| matches!((b[i], b[j]), (Some(p), Some(q)) if p.overlaps(&q)));
            if hit {
                s = i;
                starts.push(i);
            }
        }
        starts
    }

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    fn random_boxes(n: usize, extent: u32, max_dim: u32, seed: u64) -> Vec<Option<PixBox>> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                if lcg(&mut s) % 17 == 0 {
                    return None;
                }
                let x = (lcg(&mut s) % extent) as i32;
                let y = (lcg(&mut s) % extent) as i32;
                let w = 1 + (lcg(&mut s) % max_dim) as i32;
                let h = 1 + (lcg(&mut s) % max_dim) as i32;
                bx(x, y, x + w, y + h)
            })
            .collect()
    }

    #[test]
    fn grid_matches_naive_schedules() {
        for (n, extent, dim, seed) in [(200, 100, 10, 1), (500, 1000, 400, 2), (300, 64, 3, 3), (50, 4000, 4000, 4), (400, 300, 1, 5)] {
            let b = random_boxes(n, extent, dim, seed);
            assert_eq!(overlap_levels(&b), naive_levels(&b), "levels n={n} seed={seed}");
            assert_eq!(overlap_runs(&b), naive_runs(&b), "runs n={n} seed={seed}");
        }
    }

    #[test]
    fn levels_keep_overlapping_pairs_ordered() {
        let b = random_boxes(800, 200, 30, 7);
        let lv = overlap_levels(&b);
        for i in 0..b.len() {
            for j in 0..i {
                if let (Some(p), Some(q)) = (b[i], b[j]) {
                    if p.overlaps(&q) {
                        assert!(lv[j] < lv[i]);
                    }
                }
            }
        }
    }

    #[test]
    fn exhausted_budget_stays_conservative() {
        let b = random_boxes(600, 50, 4, 9);
        let mut g = grid_for(&b).unwrap();
        g.budget = 0;
        let mut lv = vec![0u32; b.len()];
        for (i, x) in b.iter().enumerate() {
            if let Some(x) = x {
                lv[i] = g.query(x);
                g.insert(x, lv[i] + 1);
            }
        }
        let exact = naive_levels(&b);
        for i in 0..b.len() {
            assert!(lv[i] >= exact[i]);
            for j in 0..i {
                if let (Some(p), Some(q)) = (b[i], b[j]) {
                    if p.overlaps(&q) {
                        assert!(lv[j] < lv[i]);
                    }
                }
            }
        }
    }

    #[test]
    fn disjoint_primitives_make_one_pass() {
        let b: Vec<_> = (0..100).map(|i| bx(i * 10, 0, i * 10 + 9, 9)).collect();
        assert_eq!(overlap_runs(&b), vec![0]);
        assert_eq!(choose_passes(&b, 100, false), vec![Pass::Range { first: 0, len: 100, inst: 0, instances: 1 }]);
        // Four instances side by side: one instanced pass.
        let b: Vec<_> = (0..40).map(|i| bx(i * 10, 0, i * 10 + 9, 9)).collect();
        assert_eq!(choose_passes(&b, 10, false), vec![Pass::Range { first: 0, len: 10, inst: 0, instances: 4 }]);
    }

    #[test]
    fn touching_boxes_do_not_overlap() {
        assert!(!PixBox { x0: 0, y0: 0, x1: 4, y1: 4 }.overlaps(&PixBox { x0: 4, y0: 0, x1: 8, y1: 4 }));
        assert!(PixBox { x0: 0, y0: 0, x1: 5, y1: 4 }.overlaps(&PixBox { x0: 4, y0: 3, x1: 8, y1: 9 }));
    }

    #[test]
    fn alternating_overlaps_prefer_levels() {
        // A, B over A, C beside, D over C...: runs cut before every second primitive, levels need two passes.
        let mut b = Vec::new();
        for i in 0..20 {
            b.push(bx(i * 20, 0, i * 20 + 10, 10));
            b.push(bx(i * 20 + 5, 5, i * 20 + 15, 15));
        }
        assert_eq!(overlap_runs(&b).len(), 21);
        let p = choose_passes(&b, 40, true);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0], Pass::List { units: (0..40).step_by(2).collect(), inst: 0, instances: 1 });
        // Without CPU indices the list passes are unusable: runs.
        assert_eq!(choose_passes(&b, 40, false).len(), 21);
    }

    #[test]
    fn run_passes_split_at_instances() {
        // 3 units per instance, 4 instances; runs [0,2) [2,10) [10,12).
        let p = run_passes(&[0, 2, 10], 3, 12);
        assert_eq!(
            p,
            vec![
                Pass::Range { first: 0, len: 2, inst: 0, instances: 1 },
                Pass::Range { first: 2, len: 1, inst: 0, instances: 1 },
                Pass::Range { first: 0, len: 3, inst: 1, instances: 2 },
                Pass::Range { first: 0, len: 1, inst: 3, instances: 1 },
                Pass::Range { first: 1, len: 2, inst: 3, instances: 1 },
            ]
        );
        // Every unit of every instance exactly once, in run order.
        let mut seen = Vec::new();
        for q in &p {
            if let Pass::Range { first, len, inst, instances } = q {
                for i in *inst..inst + instances {
                    for u in *first..first + len {
                        seen.push((i * 3 + u) as usize);
                    }
                }
            }
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..12).collect::<Vec<_>>());
    }

    #[test]
    fn level_passes_merge_instances() {
        // 2 units per instance, 3 instances; unit 1 of each instance over its unit 0.
        let lv = [0, 1, 0, 1, 0, 1];
        assert_eq!(
            level_passes(&lv, 2),
            vec![Pass::Range { first: 0, len: 1, inst: 0, instances: 3 }, Pass::Range { first: 1, len: 1, inst: 0, instances: 3 }]
        );
    }

    fn key(first: i64) -> BatchKey {
        BatchKey { vs: 3, vao: 1, mode: GL_TRIANGLES, first, count: 1500, instances: 1, index_type: None, indices: 0, base_vertex: 0, base_instance: 0 }
    }

    #[test]
    fn history_skips_captures_that_did_not_pay_with_backoff() {
        let mut h = LogicOpHistory::default();
        let k = key(0);
        // Unknown shapes are captured.
        assert!(h.should_capture(&k));
        // Heavy overlap (passes ≈ primitives): the next MIN_SKIP draws go per primitive, then one is measured again.
        h.record(k, 480, 500);
        let skipped = |h: &mut LogicOpHistory| {
            let mut n = 0;
            while !h.should_capture(&k) {
                n += 1;
                assert!(n <= MAX_SKIP, "never measured again");
            }
            n
        };
        assert_eq!(skipped(&mut h), MIN_SKIP);
        // Still not paying: the pause doubles, up to MAX_SKIP.
        h.record(k, 300, 500);
        assert_eq!(skipped(&mut h), 2 * MIN_SKIP);
        for _ in 0..10 {
            h.record(k, 400, 500);
            skipped(&mut h);
        }
        h.record(k, 400, 500);
        assert_eq!(skipped(&mut h), MAX_SKIP);
        // Other shapes are independent.
        h.record(k, 500, 500);
        assert!(h.should_capture(&key(3)));
        assert!(!h.should_capture(&k));
    }

    #[test]
    fn history_keeps_capturing_shapes_that_pay() {
        let mut h = LogicOpHistory::default();
        let k = key(0);
        // Disjoint primitives (one pass) and exactly half the passes pay: captured every time.
        for passes in [1, 250, 1, 250] {
            assert!(h.should_capture(&k));
            h.record(k, passes, 500);
        }
        assert!(h.should_capture(&k));
        // A shape that stops paying is skipped; once a later capture pays again, it is captured every time again.
        h.record(k, 251, 500);
        assert!(!h.should_capture(&k));
        while !h.should_capture(&k) {}
        h.record(k, 2, 500);
        assert!(h.should_capture(&k) && h.should_capture(&k));
    }

    #[test]
    fn history_stays_bounded() {
        let mut h = LogicOpHistory::default();
        for i in 0..(3 * MAX_SHAPES) as i64 {
            h.record(key(i), 10, 10);
            assert!(h.shapes.len() <= MAX_SHAPES);
        }
        // The newest shape survives the clearing.
        assert!(!h.should_capture(&key(3 * MAX_SHAPES as i64 - 1)));
    }

    fn params() -> BoundsParams {
        BoundsParams { viewport: [0.0, 0.0, 100.0, 100.0], pad: 2.0, point_size: None, clip: PixBox { x0: 0, y0: 0, x1: 100, y1: 100 } }
    }

    #[test]
    fn primitive_boxes_are_conservative() {
        let p = params();
        // NDC (-0.5..0.5) -> pixels 25..75, padded.
        let tri = [[-0.5, -0.5, 0.0, 1.0], [0.5, -0.5, 0.0, 1.0], [0.0, 0.5, 0.0, 1.0]];
        let b = primitive_box(&tri, None, &p).unwrap();
        assert!(b.x0 <= 23 && b.y0 <= 23 && b.x1 >= 77 && b.y1 >= 77, "{b:?}");
        // Homogeneous coordinates: the same triangle scaled by w = 2.
        let tri2 = tri.map(|v| v.map(|c| c * 2.0));
        assert_eq!(primitive_box(&tri2, None, &p), Some(b));
        // A vertex behind the eye, or not finite: the whole clip rectangle.
        let mut behind = tri;
        behind[1][3] = -1.0;
        assert_eq!(primitive_box(&behind, None, &p), Some(p.clip));
        let mut nan = tri;
        nan[2][0] = f32::NAN;
        assert_eq!(primitive_box(&nan, None, &p), Some(p.clip));
        // Outside the clip rectangle: no pixel.
        let off = [[3.0, 3.0, 0.0, 1.0], [4.0, 3.0, 0.0, 1.0], [3.0, 4.0, 0.0, 1.0]];
        assert_eq!(primitive_box(&off, None, &p), None);
        // Points grow by half their size (per-vertex sizes win).
        let pt = [[0.0, 0.0, 0.0, 1.0]];
        let pp = BoundsParams { point_size: Some(10.0), ..p };
        let b = primitive_box(&pt, None, &pp).unwrap();
        assert!(b.x0 <= 43 && b.x1 >= 57, "{b:?}");
        let b = primitive_box(&pt, Some(&[30.0f32][..]), &pp).unwrap();
        assert!(b.x0 <= 33 && b.x1 >= 67, "{b:?}");
        assert_eq!(primitive_box(&pt, Some(&[f32::INFINITY][..]), &pp), Some(p.clip));
    }

    #[test]
    fn adjacent_pixels_of_neighbours_overlap() {
        // Two triangles sharing an edge (a quad's diagonal) must be ordered.
        let p = params();
        let a = primitive_box(&[[-0.5, -0.5, 0.0, 1.0], [0.5, -0.5, 0.0, 1.0], [0.5, 0.5, 0.0, 1.0]], None, &p).unwrap();
        let b = primitive_box(&[[-0.5, -0.5, 0.0, 1.0], [0.5, 0.5, 0.0, 1.0], [-0.5, 0.5, 0.0, 1.0]], None, &p).unwrap();
        assert!(a.overlaps(&b));
        // One-pixel points one pixel apart overlap through the padding; far apart they do not.
        let pp = BoundsParams { point_size: Some(1.0), ..p };
        let px = |x: f32| primitive_box(&[[x / 50.0 - 1.0, 0.0, 0.0, 1.0]], None, &pp).unwrap();
        assert!(px(10.5).overlaps(&px(11.5)));
        assert!(!px(10.5).overlaps(&px(20.5)));
    }
}
