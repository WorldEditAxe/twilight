//! Selection and feedback (GL 4.6 compatibility 20): `glRenderMode`, `glSelectBuffer`, `glFeedbackBuffer`, the name
//! stack, `glPassThrough` (port of `src/gl/compat/select-feedback.ts`; the resolution at `glRenderMode` is in
//! `select_resolve.rs`).
//!
//! The buffers are client memory the context keeps (`ClientMem`): `glRenderMode` writes the records through it. On
//! desktop that is the application's memory; the wasm facade (`facade-special.mjs`) gives the engine a block of wasm
//! memory and copies the written values back into the JS array.
//!
//! Draws in `GL_SELECT` / `GL_FEEDBACK` mode produce events instead of rendering: the draw path hands the
//! transformed vertices: the capture (a GPU pass over the vertex stage, TS `captureForRenderMode`) is in
//! `select_capture.rs`; its readback starts at draw time and is resolved (blocking) at `glRenderMode`.

use super::legacy_state::MAX_NAME_STACK_DEPTH;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::readback::ClientMem;
use crate::types::GLenum;
use crate::draw::types::DrawOpts;
use crate::{Context, GlError, GlResult};

/// One vertex delivered to selection / feedback (clip coordinates, color, texture coordinates; TS `FbVertex`).
#[derive(Clone, Debug, PartialEq)]
pub struct FbVertex {
    pub clip: [f64; 4],
    pub color: [f64; 4],
    pub tex: [f64; 4],
    pub secondary: Option<[f64; 4]>,
    pub fog: Option<f64>,
    pub tex_all: Vec<[f64; 4]>,
}

impl FbVertex {
    /// A vertex with the given clip position, color and unit-0 texture coordinates.
    pub fn new(clip: [f64; 4], color: [f64; 4], tex: [f64; 4]) -> FbVertex {
        FbVertex { clip, color, tex, secondary: None, fog: None, tex_all: Vec::new() }
    }
}

/// The rasterization state relevant to selection / feedback, captured at draw time (TS `PrimitiveState`).
#[derive(Clone, Debug, PartialEq)]
pub struct PrimitiveState {
    pub viewport: [f64; 4],
    pub depth_range: [f64; 2],
    pub zero_to_one: bool,
    pub cull: bool,
    pub cull_face: GLenum,
    pub front_face: GLenum,
    pub modes: [GLenum; 2],
    pub line_reset: bool,
}

/// A name stack operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NameOp {
    Init,
    Load,
    Push,
    Pop,
}

/// Selection / feedback work recorded in order and resolved at `glRenderMode` (TS `RenderModeEvent`).
#[derive(Clone, Debug, PartialEq)]
pub enum RenderModeEvent {
    /// A draw: its vertices (post vertex processing), the primitive mode and the state at draw time.
    Draw { mode: GLenum, state: PrimitiveState, verts: Vec<FbVertex> },
    Names { op: NameOp, name: u32 },
    Token { token: GLenum, values: Vec<f64> },
    /// A raster position hit (selection).
    Hit { z: f64 },
    /// A draw whose captured vertices are still being read back; resolved into `Draw` at `glRenderMode` (TS: the
    /// event's `data` promise).
    DrawPending(super::select_capture::PendingCapture),
}

/// `glSelectBuffer`'s buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SelectBuffer {
    pub size: i32,
    pub mem: Option<ClientMem>,
}

/// `glFeedbackBuffer`'s buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FeedbackBuffer {
    pub size: i32,
    pub type_: GLenum,
    pub mem: Option<ClientMem>,
    /// `glFeedbackBufferxOES`: the values are written as 16.16 fixed-point numbers.
    pub fixed: bool,
}

/// What the last completed `glRenderMode` wrote (TS `lastRenderModeOutput`).
#[derive(Clone, Debug, PartialEq)]
pub enum RenderModeOutput {
    Select(Vec<u32>),
    Feedback(Vec<f64>),
}

/// Render mode, recorded events, buffers and the name stack of a context.
#[derive(Clone, Debug)]
pub struct RenderModeState {
    pub(crate) mode: GLenum,
    pub(crate) events: Vec<RenderModeEvent>,
    pub(crate) select: Option<SelectBuffer>,
    pub(crate) feedback: Option<FeedbackBuffer>,
    pub(crate) name_stack: Vec<u32>,
    pub(crate) last_output: Option<RenderModeOutput>,
}

impl Default for RenderModeState {
    fn default() -> Self {
        RenderModeState { mode: GL_RENDER, events: Vec::new(), select: None, feedback: None, name_stack: Vec::new(), last_output: None }
    }
}

/// What a feedback buffer type delivers per vertex (z, w, color, texture coordinates).
pub(crate) struct FeedbackType {
    pub z: bool,
    pub w: bool,
    pub color: bool,
    pub tex: bool,
}

pub(crate) fn feedback_type(type_: GLenum) -> Option<FeedbackType> {
    let (z, w, color, tex) = match type_ {
        GL_2D => (false, false, false, false),
        GL_3D => (true, false, false, false),
        GL_3D_COLOR => (true, false, true, false),
        GL_3D_COLOR_TEXTURE => (true, false, true, true),
        GL_4D_COLOR_TEXTURE => (true, true, true, true),
        _ => return None,
    };
    Some(FeedbackType { z, w, color, tex })
}

/// `glGet*` of the selection / feedback state (`None`: not one).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let s = &ctx.compat.select;
    let v = match pname {
        GL_RENDER_MODE => Value::Enum(s.mode),
        GL_SELECTION_BUFFER_SIZE => Value::Int(i64::from(s.select.map_or(0, |b| b.size))),
        GL_FEEDBACK_BUFFER_SIZE => Value::Int(i64::from(s.feedback.map_or(0, |b| b.size))),
        GL_FEEDBACK_BUFFER_TYPE => Value::Enum(s.feedback.map_or(GL_2D, |b| b.type_)),
        GL_NAME_STACK_DEPTH => Value::Int(s.name_stack.len() as i64),
        _ => return None,
    };
    Some(Ok(Values::new(&[v])))
}

impl Context {
    /// The render mode (`GL_RENDER`, `GL_SELECT` or `GL_FEEDBACK`).
    pub fn render_mode_value(&self) -> GLenum {
        self.compat.select.mode
    }

    /// The values the last completed `glRenderMode` wrote.
    pub fn last_render_mode_output(&self) -> Option<&RenderModeOutput> {
        self.compat.select.last_output.as_ref()
    }

    /// `glRenderMode`: switches the mode; leaving `GL_SELECT` / `GL_FEEDBACK` writes the buffer and returns the
    /// number of hit records / feedback values (negative: overflow).
    pub fn render_mode(&mut self, mode: GLenum) -> GlResult<i32> {
        let f = "glRenderMode";
        self.compat_only(f)?;
        if mode != GL_RENDER && mode != GL_SELECT && mode != GL_FEEDBACK {
            return Err(GlError::invalid_enum(format!("{f}: invalid mode")));
        }
        if mode == GL_SELECT && self.compat.select.select.is_none() {
            return Err(GlError::invalid_operation(format!("{f}: no selection buffer")));
        }
        if mode == GL_FEEDBACK && self.compat.select.feedback.is_none() {
            return Err(GlError::invalid_operation(format!("{f}: no feedback buffer")));
        }
        // The captured draws are read back before any state changes (a host that cannot block repeats the command).
        self.resolve_render_mode_draws(f)?;
        let s = &mut self.compat.select;
        let old = s.mode;
        let events = std::mem::take(&mut s.events);
        s.mode = mode;
        if mode == GL_SELECT {
            s.name_stack.clear();
        }
        let sel = if old == GL_SELECT { s.select } else { None };
        let fbk = if old == GL_FEEDBACK { s.feedback } else { None };
        if old == GL_RENDER {
            return Ok(0);
        }
        Ok(self.finish_render_mode(events, sel, fbk))
    }

    /// `glSelectBuffer`. `mem`: client memory for `size` values (`None`: a null pointer).
    pub fn select_buffer(&mut self, size: i32, mem: Option<ClientMem>) -> GlResult<()> {
        let f = "glSelectBuffer";
        self.compat_only(f)?;
        if size < 0 {
            return Err(GlError::invalid_value(format!("{f}: negative size")));
        }
        if self.compat.select.mode == GL_SELECT {
            return Err(GlError::invalid_operation(format!("{f}: in selection mode")));
        }
        self.compat.select.select = Some(SelectBuffer { size, mem });
        Ok(())
    }

    /// `glFeedbackBuffer`. `mem`: client memory for `size` floats (`None`: a null pointer).
    pub fn feedback_buffer(&mut self, size: i32, type_: GLenum, mem: Option<ClientMem>) -> GlResult<()> {
        self.feedback_buffer_impl("glFeedbackBuffer", size, type_, mem, false)
    }

    /// `glFeedbackBufferxOES` (OES_fixed_point): as [`Context::feedback_buffer`], with fixed-point values.
    pub fn feedback_buffer_fixed(&mut self, size: i32, type_: GLenum, mem: Option<ClientMem>) -> GlResult<()> {
        self.feedback_buffer_impl("glFeedbackBufferxOES", size, type_, mem, true)
    }

    fn feedback_buffer_impl(&mut self, f: &str, size: i32, type_: GLenum, mem: Option<ClientMem>, fixed: bool) -> GlResult<()> {
        self.compat_only(f)?;
        if feedback_type(type_).is_none() {
            return Err(GlError::invalid_enum(format!("{f}: invalid type")));
        }
        if size < 0 {
            return Err(GlError::invalid_value(format!("{f}: negative size")));
        }
        if self.compat.select.mode == GL_FEEDBACK {
            return Err(GlError::invalid_operation(format!("{f}: in feedback mode")));
        }
        self.compat.select.feedback = Some(FeedbackBuffer { size, type_, mem, fixed });
        Ok(())
    }

    /// `glInitNames`.
    pub fn init_names(&mut self) -> GlResult<()> {
        self.compat_only("glInitNames")?;
        let s = &mut self.compat.select;
        if s.mode != GL_SELECT {
            return Ok(());
        }
        s.name_stack.clear();
        s.events.push(RenderModeEvent::Names { op: NameOp::Init, name: 0 });
        Ok(())
    }

    /// `glLoadName`.
    pub fn load_name(&mut self, name: u32) -> GlResult<()> {
        self.compat_only("glLoadName")?;
        let s = &mut self.compat.select;
        if s.mode != GL_SELECT {
            return Ok(());
        }
        let Some(top) = s.name_stack.last_mut() else {
            return Err(GlError::invalid_operation("glLoadName: the name stack is empty"));
        };
        *top = name;
        s.events.push(RenderModeEvent::Names { op: NameOp::Load, name });
        Ok(())
    }

    /// `glPushName`.
    pub fn push_name(&mut self, name: u32) -> GlResult<()> {
        self.compat_only("glPushName")?;
        let s = &mut self.compat.select;
        if s.mode != GL_SELECT {
            return Ok(());
        }
        if s.name_stack.len() >= MAX_NAME_STACK_DEPTH as usize {
            return Err(GlError { code: GL_STACK_OVERFLOW, message: "glPushName: name stack overflow".into() });
        }
        s.name_stack.push(name);
        s.events.push(RenderModeEvent::Names { op: NameOp::Push, name });
        Ok(())
    }

    /// `glPopName`.
    pub fn pop_name(&mut self) -> GlResult<()> {
        self.compat_only("glPopName")?;
        let s = &mut self.compat.select;
        if s.mode != GL_SELECT {
            return Ok(());
        }
        if s.name_stack.pop().is_none() {
            return Err(GlError { code: GL_STACK_UNDERFLOW, message: "glPopName: name stack underflow".into() });
        }
        s.events.push(RenderModeEvent::Names { op: NameOp::Pop, name: 0 });
        Ok(())
    }

    /// `glPassThrough`.
    pub fn pass_through(&mut self, token: f32) -> GlResult<()> {
        self.compat_only("glPassThrough")?;
        let s = &mut self.compat.select;
        if s.mode != GL_FEEDBACK {
            return Ok(());
        }
        s.events.push(RenderModeEvent::Token { token: GL_PASS_THROUGH_TOKEN, values: vec![f64::from(token)] });
        Ok(())
    }

    /// Feedback values of one vertex for the buffer type (TS `feedbackVertexValues`).
    pub(crate) fn feedback_vertex_values(&self, win: [f64; 4], color: [f64; 4], tex: [f64; 4]) -> Vec<f64> {
        let ft = feedback_type(self.compat.select.feedback.map_or(GL_2D, |b| b.type_)).unwrap_or(FeedbackType { z: false, w: false, color: false, tex: false });
        let mut out = vec![win[0], win[1]];
        if ft.z {
            out.push(win[2]);
        }
        if ft.w {
            out.push(win[3]);
        }
        if ft.color {
            out.extend_from_slice(&color);
        }
        if ft.tex {
            out.extend_from_slice(&tex);
        }
        out
    }

    /// Records a token (DRAW_PIXEL_TOKEN & co. of the pixel rectangle commands) in feedback mode.
    #[allow(dead_code)]
    pub(crate) fn feedback_token(&mut self, token: GLenum, values: Vec<f64>) {
        self.compat.select.events.push(RenderModeEvent::Token { token, values });
    }

    /// The interface of the draw path: a draw in `GL_SELECT` / `GL_FEEDBACK` mode delivers its vertices (clip
    /// coordinates, colors, texture coordinates after vertex processing) with the primitive `mode` and the state of
    /// the draw; primitive assembly, clipping, culling and tokens happen at `glRenderMode`.
    pub(crate) fn render_mode_draw(&mut self, mode: GLenum, verts: Vec<FbVertex>, state: PrimitiveState) {
        self.compat.select.events.push(RenderModeEvent::Draw { mode, state, verts });
    }

    /// The draw path's pre-hook for selection / feedback: in a render mode other than `GL_RENDER` a draw produces
    /// events instead of rendering (the capture is in `select_capture.rs`). Returns `true` when the draw was
    /// handled (the core routine is skipped).
    pub(crate) fn render_mode_pre_draw(&mut self, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<bool> {
        if !self.is_compat() {
            return Ok(false);
        }
        if self.compat.select.mode != GL_RENDER {
            self.capture_for_render_mode(func, mode, opts)?;
            return Ok(true);
        }
        // (The rest of GLContextLegacy.draw is `legacy_draw.rs`.)
        Ok(false)
    }

    /// Whether `GL_FEEDBACK` render mode is active (the texture coordinates of unit 0 are returned whether or not
    /// texturing uses them).
    pub(crate) fn render_mode_is_feedback(&self) -> bool {
        self.compat.select.mode == GL_FEEDBACK
    }
}
