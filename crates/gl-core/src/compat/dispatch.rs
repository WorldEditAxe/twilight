//! Compatibility dispatch state: glBegin/glEnd command gating and display list compilation (port of
//! `src/gl/compat/dispatch.ts`).
//!
//! In the TS every `gl*` method of a compatibility context is wrapped; only top-level calls are affected. Here the
//! generated gl-api entry points play the wrapper: a command called by a list replay or by another command never
//! goes through them. The entry point asks [`Context::compat_gate_active`] first (one branch in the common case),
//! and only while a list is compiled or between `glBegin` and `glEnd` runs [`Context::gate_decide`].
//!
//! The tables of commands (`IN_BEGIN_END`, `NOT_COMPILED`, `LIST_COMPILE_ERROR`, `CAPTURED_DRAWS`, the proxy
//! targets) are evaluated by `gl-api/gen.mjs` at generation time and arrive here as the `F_*` flags.

use std::sync::Arc;

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError};

/// A compiled command: replays it on a context (the arguments are owned by the closure).
pub type ListFn = Arc<dyn Fn(&mut Context) + Send + Sync>;

/// One command of a display list (TS `ListItem`).
#[derive(Clone)]
pub struct ListItem {
    /// The command name (error messages).
    pub name: &'static str,
    /// The command is allowed between glBegin and glEnd (`IN_BEGIN_END`).
    pub in_begin_end: bool,
    pub run: ListFn,
}

/// The display list being compiled (TS `listCompile`).
pub struct ListCompile {
    pub list: u32,
    pub mode: GLenum,
    pub items: Vec<ListItem>,
}

/// The dispatch state of a compatibility context.
#[derive(Default)]
pub struct Gate {
    pub(crate) compile: Option<ListCompile>,
    /// Between glBegin and glEnd (set by immediate mode).
    pub(crate) in_begin_end: bool,
    /// Display lists being executed (glCallList nesting).
    pub(crate) nesting: u32,
    /// glListBase.
    pub(crate) base: u32,
}

/// The command is allowed between glBegin and glEnd.
pub const F_IN_BEGIN_END: u32 = 1;
/// The command raises GL_INVALID_OPERATION during display list compilation (`LIST_COMPILE_ERROR`).
pub const F_COMPILE_ERROR: u32 = 2;
/// The command is compiled into display lists (not in `NOT_COMPILED`).
pub const F_COMPILED: u32 = 4;
/// glTex(Image|Storage)[123]D*: executes immediately with a proxy texture target (the first argument).
pub const F_PROXY_TEX: u32 = 8;
/// glColorTable / glHistogram: executes immediately with an imaging proxy target (the first argument).
pub const F_PROXY_IMAGING: u32 = 16;
/// `CAPTURED_DRAWS` / glArrayElement: vertex data is dereferenced at compile time.
pub const F_CAPTURED_DRAW: u32 = 32;
/// The command may wait for the GPU (it is in the blocking list of the generator).
pub const F_BLOCKING: u32 = 64;

/// Proxy texture targets (`PROXY_TARGETS` of legacy-vertex-types.ts).
const PROXY_TEXTURE_TARGETS: [GLenum; 10] = [
    GL_PROXY_TEXTURE_1D,
    GL_PROXY_TEXTURE_2D,
    GL_PROXY_TEXTURE_3D,
    GL_PROXY_TEXTURE_CUBE_MAP,
    GL_PROXY_TEXTURE_1D_ARRAY,
    GL_PROXY_TEXTURE_2D_ARRAY,
    GL_PROXY_TEXTURE_RECTANGLE,
    GL_PROXY_TEXTURE_CUBE_MAP_ARRAY,
    GL_PROXY_TEXTURE_2D_MULTISAMPLE,
    GL_PROXY_TEXTURE_2D_MULTISAMPLE_ARRAY,
];

/// Imaging subset proxy targets (`IMAGING_PROXY_TARGETS` of context-imaging.ts).
const IMAGING_PROXY_TARGETS: [GLenum; 4] =
    [GL_PROXY_COLOR_TABLE, GL_PROXY_POST_CONVOLUTION_COLOR_TABLE, GL_PROXY_POST_COLOR_MATRIX_COLOR_TABLE, GL_PROXY_HISTOGRAM];

/// TS `executesImmediately`: commands with arguments that make them execute rather than compile. `flags` holds
/// `F_PROXY_TEX` / `F_PROXY_IMAGING`, `target` is the command's first argument.
pub fn compat_is_proxy_target(flags: u32, target: GLenum) -> bool {
    (flags & F_PROXY_TEX != 0 && PROXY_TEXTURE_TARGETS.contains(&target))
        || (flags & F_PROXY_IMAGING != 0 && IMAGING_PROXY_TARGETS.contains(&target))
}

impl Context {
    /// True while a display list is compiled or between glBegin and glEnd: the only times the dispatcher has to
    /// look at a command at all.
    #[inline]
    pub fn compat_gate_active(&self) -> bool {
        self.compat.gate.compile.is_some() || self.compat.gate.in_begin_end
    }

    /// Between glBegin and glEnd.
    pub fn in_begin_end(&self) -> bool {
        self.compat.gate.in_begin_end
    }

    /// Immediate mode: glBegin / glEnd.
    pub fn set_in_begin_end(&mut self, on: bool) {
        self.compat.gate.in_begin_end = on;
    }

    /// The mode (`GL_COMPILE` / `GL_COMPILE_AND_EXECUTE`) of the display list being compiled.
    pub fn list_compile_mode(&self) -> Option<GLenum> {
        self.compat.gate.compile.as_ref().map(|c| c.mode)
    }

    /// Appends a command to the display list being compiled (nothing when none is).
    pub fn list_record(&mut self, item: ListItem) {
        if let Some(c) = self.compat.gate.compile.as_mut() {
            c.items.push(item);
        }
    }

    /// The captured-draw branch of TS `compileCommand` (`CAPTURED_DRAWS`, glArrayElement): the vertex array data is
    /// dereferenced at compile time. `replay` is the command with copies of its arguments (`None`: it cannot be
    /// replayed, so it cannot be captured either); it runs once in capture mode (see `client_capture.rs`) and the
    /// result is the list item: the captured data, or `replay` itself when errors or unreadable data forbid it.
    pub fn compile_captured_draw(&mut self, _name: &'static str, replay: Option<ListFn>) -> Option<ListFn> {
        Some(self.compile_captured(replay?))
    }

    /// The part of the TS wrapper before a command runs, for a command called at the top level while the gate is
    /// active. Returns whether the command is to run now; when not, its result is the default.
    ///
    /// `capture` makes the replay of the command (`None`: it cannot be captured and executes immediately).
    pub fn gate_decide(&mut self, name: &'static str, flags: u32, target: GLenum, capture: impl FnOnce(&Context) -> Option<ListFn>) -> bool {
        if let Some(mode) = self.list_compile_mode() {
            if flags & F_COMPILE_ERROR != 0 {
                self.error(GlError::invalid_operation(format!("{name}: not allowed during display list compilation")));
                return false;
            }
            if flags & F_COMPILED != 0 && !compat_is_proxy_target(flags, target) {
                let replay = capture(self);
                let run = if flags & F_CAPTURED_DRAW != 0 { self.compile_captured_draw(name, replay.clone()) } else { None };
                let run = run.or(replay);
                if let Some(run) = run {
                    self.list_record(ListItem { name, in_begin_end: flags & F_IN_BEGIN_END != 0, run });
                    if mode == GL_COMPILE {
                        return false;
                    }
                }
            }
        }
        if self.in_begin_end() && flags & F_IN_BEGIN_END == 0 {
            self.error(GlError::invalid_operation(format!("{name}: not allowed between glBegin and glEnd")));
            return false;
        }
        true
    }
}
