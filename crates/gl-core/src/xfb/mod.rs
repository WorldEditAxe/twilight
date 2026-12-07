//! Transform feedback (GL 4.6 section 13.2): the transform feedback objects of a context and their commands.
//! Ports `src/gl/xfb/objects.ts` (`capture.ts` is `capture.rs`, called by the draw path; `glDrawTransformFeedback*` is in `objects.rs`).
//!
//! * `objects`: object names, bind / begin / end / pause / resume, the DSA buffer bindings and the queries.
//! * `program`: the hooks into the program objects (`glTransformFeedbackVaryings`, the linked capture layout of
//!   the current program). They are wired to `programs::Program` (see `program.rs`).
//!
//! Transform feedback objects are container objects: they live in the context ([`XfbState`]). Object 0 is the
//! default one. Each object holds its own indexed `GL_TRANSFORM_FEEDBACK_BUFFER` bindings; the buffer binding
//! commands (`buffers/bindings.rs`) route to the bound object, and the generic `GL_TRANSFORM_FEEDBACK_BUFFER`
//! binding stays context state.

pub mod capture;
mod objects;
mod program;
#[cfg(test)]
mod tests;

pub use objects::{XfbDrawSource, MAX_VERTEX_STREAMS};
pub use program::{XfbProgramInfo, XfbVarying};

use gpu::{BufferId, Resource};

use crate::buffers::{IndexedBinding, MAX_TRANSFORM_FEEDBACK_BUFFERS};
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlResult, ObjectTable};

/// The GPU counter of the vertices a tessellation / geometry capture wrote (the draw path creates it).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GpuBase {
    pub buffer: BufferId,
    /// The capture session (`XfbObject::session`) the counter belongs to.
    pub session: u32,
}

/// A transform feedback object.
#[derive(Clone, Debug)]
pub struct XfbObject {
    /// Whether the name has been bound or created (`glIsTransformFeedback`).
    pub(crate) ever_bound: bool,
    /// Indexed `GL_TRANSFORM_FEEDBACK_BUFFER` bindings (per-object state). Size -1: the whole buffer.
    pub bindings: Vec<IndexedBinding>,
    pub active: bool,
    pub paused: bool,
    pub primitive_mode: u32,
    /// The program (name) that was current when capture began.
    pub program: u32,
    /// The program bindings when capture began (`Context::xfb_program_bindings`): `glResumeTransformFeedback`
    /// checks them.
    pub program_bindings: [u32; 8],
    /// Bytes written into each buffer binding since `glBeginTransformFeedback`.
    pub written: [u64; 4],
    /// Vertices captured by the current capture (`glDrawTransformFeedback`).
    pub vertices: u64,
    pub primitives: u64,
    /// `glEndTransformFeedback` was called at least once (`glDrawTransformFeedback` requires it).
    pub ever_ended: bool,
    /// Incremented by `glBeginTransformFeedback` (resets the GPU-side vertex counter of tessellation captures).
    pub session: u32,
    /// GPU-side count of vertices written by tessellation captures whose size is only known on the GPU.
    pub gpu_base: Option<GpuBase>,
    /// Vertex counts of the last ended capture (`glDrawTransformFeedback`): the CPU count, or the GPU counters.
    pub last_vertices: u64,
    pub last_gpu_counts: Option<BufferId>,
}

impl XfbObject {
    pub(crate) fn new() -> XfbObject {
        XfbObject {
            ever_bound: false,
            bindings: vec![IndexedBinding::UNBOUND; MAX_TRANSFORM_FEEDBACK_BUFFERS],
            active: false,
            paused: false,
            primitive_mode: 0,
            program: 0,
            program_bindings: [0; 8],
            written: [0; 4],
            vertices: 0,
            primitives: 0,
            ever_ended: false,
            session: 0,
            gpu_base: None,
            last_vertices: 0,
            last_gpu_counts: None,
        }
    }
}

/// The transform feedback state of a context.
#[derive(Debug)]
pub struct XfbState {
    pub(crate) objects: ObjectTable<XfbObject>,
    /// Object 0.
    pub(crate) default: XfbObject,
    /// The bound object (0: the default one).
    pub(crate) bound: u32,
    /// Test double of the program hooks (see `program.rs`).
    #[cfg(test)]
    pub(crate) test_program: Option<program::TestProgram>,
}

impl XfbState {
    pub(crate) fn new() -> XfbState {
        XfbState {
            objects: ObjectTable::new(),
            default: XfbObject::new(),
            bound: 0,
            #[cfg(test)]
            test_program: None,
        }
    }

    /// The bound transform feedback object (the default one when none is bound).
    pub fn current(&self) -> &XfbObject {
        self.get(self.bound).unwrap_or(&self.default)
    }

    pub fn current_mut(&mut self) -> &mut XfbObject {
        let b = self.bound;
        if b == 0 {
            &mut self.default
        } else {
            self.objects.get_mut(b).unwrap_or(&mut self.default)
        }
    }

    /// The object with this name (0: the default one).
    pub fn get(&self, name: u32) -> Option<&XfbObject> {
        if name == 0 {
            Some(&self.default)
        } else {
            self.objects.get(name)
        }
    }

    pub fn get_mut(&mut self, name: u32) -> Option<&mut XfbObject> {
        if name == 0 {
            Some(&mut self.default)
        } else {
            self.objects.get_mut(name)
        }
    }

    /// Transform feedback is active and not paused (GL 4.6 section 13.2.2: changing the program or pipeline is an
    /// error then).
    pub fn active_unpaused(&self) -> bool {
        let x = self.current();
        x.active && !x.paused
    }

    /// Unbinds buffer `name` from the bound object's binding points (the buffer was deleted).
    pub(crate) fn unbind_buffer(&mut self, name: u32) {
        for b in self.current_mut().bindings.iter_mut().filter(|b| b.name == name) {
            *b = IndexedBinding::UNBOUND;
        }
    }

    /// Releases the GPU buffers this module owns (the counts of the last capture) of every object (the context is
    /// being dropped).
    fn release_gpu(&mut self, mut f: impl FnMut(BufferId)) {
        let names: Vec<u32> = self.objects.iter().map(|(n, _)| n).collect();
        for n in std::iter::once(0).chain(names) {
            if let Some(x) = self.get_mut(n) {
                if let Some(b) = x.last_gpu_counts.take() {
                    f(b);
                }
                if let Some(g) = x.gpu_base.take() {
                    f(g.buffer);
                }
            }
        }
    }
}

impl Context {
    /// `glUseProgram` / `glBindProgramPipeline` check: transform feedback is active and not paused.
    pub fn xfb_unpaused(&self) -> bool {
        self.xfb.active_unpaused()
    }
}

/// Context drop: releases the GPU counters of the objects.
pub(crate) fn on_context_drop(ctx: &mut Context) {
    let adapter = ctx.adapter.clone();
    ctx.xfb.release_gpu(|b| adapter.release(Resource::Buffer(b)));
}

/// `GL_TRANSFORM_FEEDBACK_BINDING`, `GL_TRANSFORM_FEEDBACK_ACTIVE` and `GL_TRANSFORM_FEEDBACK_PAUSED`. (The generic
/// and indexed `GL_TRANSFORM_FEEDBACK_BUFFER_BINDING` are answered by the buffers, which resolve the indexed ones
/// through the bound object.)
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    let x = ctx.xfb.current();
    let v = match pname {
        GL_TRANSFORM_FEEDBACK_BINDING => i64::from(ctx.xfb.bound),
        GL_TRANSFORM_FEEDBACK_ACTIVE => i64::from(x.active),
        GL_TRANSFORM_FEEDBACK_PAUSED => i64::from(x.paused),
        _ => return None,
    };
    Some(Ok(Values::new(&[Value::Int(v)])))
}
