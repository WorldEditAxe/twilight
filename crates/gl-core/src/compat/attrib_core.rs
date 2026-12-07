//! The core state groups of `glPushAttrib` (port of `registerCoreAttribGroups` in `src/gl/compat/attrib-stacks.ts`):
//! current attributes, points, lines, polygons, depth, stencil, viewport, transform, enables, color buffer, hints,
//! evaluators, list base, texture, scissor and multisample. The fixed-function groups come from
//! [`Context::ff_save_attrib`], the legacy ones (pixel mode, stipple, polygon modes, ...) from
//! [`Context::save_legacy_attrib`]; this module saves the rest.
//!
//! All groups are saved at the same instant, so the order of the restores does not matter.

use crate::enums::*;
use crate::state::fragment_ops::{BlendTarget, ClearColorInt, StencilFace};
use crate::state::{MAX_DRAW_BUFFERS, MAX_VIEWPORTS};
use crate::textures::TextureAttrib;
use crate::types::GLenum;
use crate::vertex::CurrentAttrib;
use crate::Context;

/// `GL_ACCUM_BUFFER_BIT` and the other `glPushAttrib` bits of this module.
pub(crate) mod bits {
    pub const CURRENT: u32 = 0x1;
    pub const POINT: u32 = 0x2;
    pub const LINE: u32 = 0x4;
    pub const POLYGON: u32 = 0x8;
    pub const POLYGON_STIPPLE: u32 = 0x10;
    pub const PIXEL_MODE: u32 = 0x20;
    pub const LIGHTING: u32 = 0x40;
    pub const FOG: u32 = 0x80;
    pub const DEPTH_BUFFER: u32 = 0x100;
    pub const ACCUM_BUFFER: u32 = 0x200;
    pub const STENCIL_BUFFER: u32 = 0x400;
    pub const VIEWPORT: u32 = 0x800;
    pub const TRANSFORM: u32 = 0x1000;
    pub const ENABLE: u32 = 0x2000;
    pub const COLOR_BUFFER: u32 = 0x4000;
    pub const HINT: u32 = 0x8000;
    pub const EVAL: u32 = 0x10000;
    pub const LIST: u32 = 0x20000;
    pub const TEXTURE: u32 = 0x40000;
    pub const SCISSOR: u32 = 0x80000;
    pub const MULTISAMPLE: u32 = 0x2000_0000;
}

/// One saved group.
#[derive(Clone, Debug)]
enum Step {
    Current(Vec<CurrentAttrib>),
    /// Point size, fade threshold and sprite coordinate origin.
    Point([f32; 2], GLenum),
    /// The capabilities `enableSaver` saves for a group (only the ones the core state owns).
    Caps(Vec<(GLenum, bool)>),
    Line(f32),
    Polygon { cull: GLenum, front: GLenum, offset: [f32; 3] },
    /// `GL_DEPTH_BUFFER_BIT`: the depth function, clear value, write mask and the depth bounds (EXT_depth_bounds_test).
    Depth { func: GLenum, clear: f64, mask: bool, bounds: [f64; 2] },
    /// `GL_STENCIL_BUFFER_BIT`: both faces, the clear value and GL_ACTIVE_STENCIL_FACE_EXT.
    Stencil { front: StencilFace, back: StencilFace, clear: i32, active_face: GLenum },
    /// `GL_VIEWPORT_BIT`: the viewports, depth ranges and the NV_viewport_swizzle swizzles of every index.
    Viewport {
        viewport: [f32; 4],
        viewports: [[f32; 4]; MAX_VIEWPORTS],
        range: [f32; 2],
        ranges: [[f32; 2]; MAX_VIEWPORTS],
        swizzles: [[GLenum; 4]; MAX_VIEWPORTS],
    },
    Transform { origin: GLenum, depth_mode: GLenum },
    /// `GL_ENABLE_BIT`: every capability, and the blend enable of every draw buffer.
    Enable { enables: Vec<bool>, blend: Vec<bool> },
    /// `GL_COLOR_BUFFER_BIT`: the blend state, the clear and blend colors, the logic op, the color clamps, and the
    /// draw buffers of the draw framebuffer (`draw_fb`, restored only while it exists).
    ColorBuffer {
        blend: Vec<BlendTarget>,
        blend_color: [f32; 4],
        clear: [f32; 4],
        clear_int: Option<ClearColorInt>,
        logic_op: GLenum,
        clamp_read: GLenum,
        clamp_vertex: GLenum,
        blend_overlap: GLenum,
        blend_premultiplied: bool,
        draw_fb: u32,
        draw_buffers: [GLenum; MAX_DRAW_BUFFERS],
    },
    Hints(Vec<GLenum>),
    /// The evaluator enables (`GL_ENABLE_BIT`, `GL_EVAL_BIT`) and, for `GL_EVAL_BIT`, the map grids.
    Eval(std::collections::BTreeSet<GLenum>, Option<(super::evaluators::Grid1, super::evaluators::Grid2)>),
    ListBase(u32),
    Texture(TextureAttrib),
    Scissor { rect: [i32; 4], rects: [[i32; 4]; MAX_VIEWPORTS], tests: [bool; MAX_VIEWPORTS] },
    /// `GL_MULTISAMPLE_BIT`: the sample coverage, the minimum sample shading value, the sample mask and the
    /// alpha-to-coverage dither mode.
    Multisample { coverage: (f32, bool), min_shading: f32, sample_mask: u32, a2c_dither: GLenum },
}

/// The core part of an attribute stack entry ([`Context::save_core_attrib`]).
#[derive(Clone, Debug)]
pub(crate) struct CoreAttribSnapshot {
    steps: Vec<Step>,
}

impl Context {
    fn caps_step(&self, caps: &[GLenum]) -> Step {
        Step::Caps(caps.iter().filter_map(|&c| self.state.enabled(c).map(|on| (c, on))).collect())
    }

    /// Saves the groups of `mask` that live in the core state.
    pub(crate) fn save_core_attrib(&self, mask: u32) -> CoreAttribSnapshot {
        use bits::*;
        let s = &self.state;
        let mut steps = Vec::new();
        if mask & CURRENT != 0 {
            steps.push(Step::Current(self.vertex.current.clone()));
            // (The raster position state is saved by attrib_stacks.rs: `save_raster_attrib`.)
        }
        if mask & POINT != 0 {
            // (GL_POINT_SMOOTH is a legacy capability, GL_POINT_SPRITE a fixed-function one.)
            steps.push(Step::Point([s.raster.point_size, s.raster.point_fade_threshold], s.raster.point_sprite_coord_origin));
        }
        if mask & LINE != 0 {
            steps.push(Step::Line(s.raster.line_width));
            steps.push(self.caps_step(&[GL_LINE_SMOOTH]));
        }
        if mask & POLYGON != 0 {
            steps.push(Step::Polygon {
                cull: s.raster.cull_face,
                front: s.raster.front_face,
                offset: [s.raster.polygon_offset_factor, s.raster.polygon_offset_units, s.raster.polygon_offset_clamp],
            });
            steps.push(self.caps_step(&[GL_CULL_FACE, GL_POLYGON_SMOOTH, GL_POLYGON_OFFSET_FILL, GL_POLYGON_OFFSET_LINE, GL_POLYGON_OFFSET_POINT]));
        }
        if mask & DEPTH_BUFFER != 0 {
            steps.push(Step::Depth { func: s.frag.depth_func, clear: s.clear_depth, mask: s.depth_mask, bounds: s.vp.depth_bounds });
            steps.push(self.caps_step(&[GL_DEPTH_TEST, GL_DEPTH_BOUNDS_TEST_EXT]));
        }
        if mask & STENCIL_BUFFER != 0 {
            steps.push(Step::Stencil {
                front: s.frag.stencil_front,
                back: s.frag.stencil_back,
                clear: s.clear_stencil,
                active_face: s.frag.active_stencil_face,
            });
            steps.push(self.caps_step(&[GL_STENCIL_TEST, GL_STENCIL_TEST_TWO_SIDE_EXT]));
        }
        if mask & VIEWPORT != 0 {
            steps.push(Step::Viewport {
                viewport: s.viewport,
                viewports: s.vp.viewports,
                range: s.vp.depth_range,
                ranges: s.vp.depth_ranges,
                swizzles: s.vp.swizzles,
            });
        }
        if mask & TRANSFORM != 0 {
            steps.push(Step::Transform { origin: s.raster.clip_origin, depth_mode: s.raster.clip_depth_mode });
            let mut caps: Vec<GLenum> = (0..8).map(|i| GL_CLIP_DISTANCE0 + i).collect();
            caps.extend([GL_DEPTH_CLAMP, GL_DEPTH_CLAMP_NEAR_AMD, GL_DEPTH_CLAMP_FAR_AMD]);
            steps.push(self.caps_step(&caps));
        }
        if mask & ENABLE != 0 {
            steps.push(Step::Enable { enables: s.enables_snapshot(), blend: s.frag.blend.iter().map(|b| b.enabled).collect() });
            steps.push(Step::Eval(self.compat.eval.enables.clone(), None));
        }
        if mask & COLOR_BUFFER != 0 {
            let draw_fb = self.framebuffers.draw;
            steps.push(Step::ColorBuffer {
                blend: s.frag.blend.to_vec(),
                blend_color: s.frag.blend_color,
                clear: s.clear_color,
                clear_int: s.frag.clear_color_int,
                logic_op: s.frag.logic_op,
                clamp_read: self.framebuffers.clamp_read_color,
                clamp_vertex: s.fbops.clamp_vertex,
                blend_overlap: s.frag.blend_overlap,
                blend_premultiplied: s.frag.blend_premultiplied,
                draw_fb,
                draw_buffers: self.framebuffers.get(draw_fb).map_or([GL_NONE; MAX_DRAW_BUFFERS], |f| f.draw_buffers),
            });
            steps.push(self.caps_step(&[GL_DITHER, GL_COLOR_LOGIC_OP, GL_FRAMEBUFFER_SRGB]));
        }
        if mask & HINT != 0 {
            steps.push(Step::Hints(s.hints_snapshot()));
        }
        if mask & EVAL != 0 {
            steps.push(Step::Eval(self.compat.eval.enables.clone(), Some((self.compat.eval.grid1, self.compat.eval.grid2))));
        }
        if mask & LIST != 0 {
            steps.push(Step::ListBase(self.compat.gate.base));
        }
        if mask & TEXTURE != 0 {
            steps.push(Step::Texture(self.save_texture_attrib()));
        }
        if mask & SCISSOR != 0 {
            steps.push(Step::Scissor { rect: s.scissor, rects: s.vp.scissors, tests: s.vp.scissor_tests });
            steps.push(self.caps_step(&[GL_SCISSOR_TEST]));
        }
        if mask & MULTISAMPLE != 0 {
            steps.push(Step::Multisample {
                coverage: s.frag.sample_coverage,
                min_shading: s.frag.min_sample_shading,
                sample_mask: s.frag.sample_mask,
                a2c_dither: s.frag.a2c_dither_mode,
            });
            steps.push(self.caps_step(&[GL_MULTISAMPLE, GL_SAMPLE_ALPHA_TO_COVERAGE, GL_SAMPLE_ALPHA_TO_ONE, GL_SAMPLE_COVERAGE, GL_SAMPLE_SHADING, GL_SAMPLE_MASK]));
        }
        CoreAttribSnapshot { steps }
    }

    /// Restores [`Context::save_core_attrib`] (`glPopAttrib`).
    pub(crate) fn restore_core_attrib(&mut self, snap: CoreAttribSnapshot) {
        for step in snap.steps {
            match step {
                Step::Current(c) => {
                    for (d, s) in self.vertex.current.iter_mut().zip(c) {
                        *d = s;
                    }
                    self.vertex.current_written = u128::MAX;
                }
                Step::Point(size_fade, origin) => {
                    let r = &mut self.state.raster;
                    r.point_size = size_fade[0];
                    r.point_fade_threshold = size_fade[1];
                    r.point_sprite_coord_origin = origin;
                }
                Step::Caps(list) => {
                    for (c, on) in list {
                        self.restore_cap(c, on);
                    }
                }
                Step::Line(w) => self.state.raster.line_width = w,
                Step::Polygon { cull, front, offset } => {
                    let r = &mut self.state.raster;
                    r.cull_face = cull;
                    r.front_face = front;
                    r.polygon_offset_factor = offset[0];
                    r.polygon_offset_units = offset[1];
                    r.polygon_offset_clamp = offset[2];
                }
                Step::Depth { func, clear, mask, bounds } => {
                    self.state.frag.depth_func = func;
                    self.state.clear_depth = clear;
                    self.state.depth_mask = mask;
                    self.state.vp.depth_bounds = bounds;
                }
                Step::Stencil { front, back, clear, active_face } => {
                    self.state.frag.stencil_front = front;
                    self.state.frag.stencil_back = back;
                    self.state.clear_stencil = clear;
                    self.state.frag.active_stencil_face = active_face;
                }
                Step::Viewport { viewport, viewports, range, ranges, swizzles } => {
                    self.state.viewport = viewport;
                    self.state.vp.viewports = viewports;
                    self.state.vp.depth_range = range;
                    self.state.vp.depth_ranges = ranges;
                    self.state.vp.swizzles = swizzles;
                }
                Step::Transform { origin, depth_mode } => {
                    self.state.raster.clip_origin = origin;
                    self.state.raster.clip_depth_mode = depth_mode;
                }
                Step::Enable { enables, blend } => {
                    self.state.restore_enables(&enables);
                    if let Some(on) = self.state.enabled(GL_SCISSOR_TEST) {
                        self.state.vp.scissor_tests[0] = on;
                    }
                    for (b, on) in self.state.frag.blend.iter_mut().zip(blend) {
                        b.enabled = on;
                    }
                }
                Step::ColorBuffer {
                    blend,
                    blend_color,
                    clear,
                    clear_int,
                    logic_op,
                    clamp_read,
                    clamp_vertex,
                    blend_overlap,
                    blend_premultiplied,
                    draw_fb,
                    draw_buffers,
                } => {
                    for (d, s) in self.state.frag.blend.iter_mut().zip(blend) {
                        *d = s;
                    }
                    self.state.frag.blend_color = blend_color;
                    self.state.clear_color = clear;
                    self.state.frag.clear_color_int = clear_int;
                    self.state.frag.logic_op = logic_op;
                    self.framebuffers.clamp_read_color = clamp_read;
                    self.state.fbops.clamp_vertex = clamp_vertex;
                    self.state.frag.blend_overlap = blend_overlap;
                    self.state.frag.blend_premultiplied = blend_premultiplied;
                    // (The draw buffers of the framebuffer that was drawn to; skipped when it was deleted.)
                    if let Some(f) = self.framebuffers.get_mut(draw_fb) {
                        f.draw_buffers = draw_buffers;
                    }
                }
                Step::Hints(h) => self.state.restore_hints(&h),
                Step::Eval(enables, grids) => {
                    self.compat.eval.enables = enables;
                    if let Some((g1, g2)) = grids {
                        self.compat.eval.grid1 = g1;
                        self.compat.eval.grid2 = g2;
                    }
                }
                Step::ListBase(b) => self.compat.gate.base = b,
                Step::Texture(t) => self.restore_texture_attrib(t),
                Step::Scissor { rect, rects, tests } => {
                    self.state.scissor = rect;
                    self.state.vp.scissors = rects;
                    self.state.vp.scissor_tests = tests;
                }
                Step::Multisample { coverage, min_shading, sample_mask, a2c_dither } => {
                    self.state.frag.sample_coverage = coverage;
                    self.state.frag.min_sample_shading = min_shading;
                    self.state.frag.sample_mask = sample_mask;
                    self.state.frag.a2c_dither_mode = a2c_dither;
                }
            }
        }
    }

    /// Restores one capability of a saved group. `glEnable(GL_SCISSOR_TEST)` also sets the test of viewport 0 (the
    /// mirror `state.enabled` reads; `state/enables.rs`), so the restore does too.
    fn restore_cap(&mut self, cap: GLenum, on: bool) {
        self.state.set_cap(cap, on);
        if cap == GL_SCISSOR_TEST {
            self.state.vp.scissor_tests[0] = on;
        }
    }
}
