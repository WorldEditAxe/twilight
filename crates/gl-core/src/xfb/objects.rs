//! Transform feedback objects and their commands. Ports `src/gl/xfb/objects.ts`.

use gpu::{buffer_usage, BufferDesc, BufferId, Command, Resource};

use super::{XfbObject, XfbVarying};
use crate::buffers::Slot;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_MAX_VERTEX_STREAMS`: the GL 4.6 minimum; only stream 0 carries geometry (see `queries`).
pub const MAX_VERTEX_STREAMS: u32 = 4;

/// What `glDrawTransformFeedback*` draws: the vertices captured on a stream by the object's last capture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum XfbDrawSource {
    /// The CPU knows the count: a plain `glDrawArraysInstanced(mode, 0, vertices, instances)`.
    Cpu { vertices: u64 },
    /// Counts of geometry / tessellation captures exist only on the GPU (the object's GPU vertex counters): the draw
    /// is indirect, its vertex count `counts[stream] + cpu` computed on the GPU (`xfbArgsPipeline` of the TS).
    Gpu { counts: BufferId, cpu: u64, stream: u32 },
}

impl Context {
    // -- objects

    /// `glGenTransformFeedbacks`.
    pub fn gen_transform_feedbacks(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value("glGenTransformFeedbacks: n < 0"))?;
        let names = self.xfb.objects.gen_names(n);
        for &name in &names {
            self.xfb.objects.insert(name, XfbObject::new());
        }
        Ok(names)
    }

    /// `glCreateTransformFeedbacks`.
    pub fn create_transform_feedbacks(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let names = self.gen_transform_feedbacks(n).map_err(|_| GlError::invalid_value("glCreateTransformFeedbacks: n < 0"))?;
        for &name in &names {
            if let Some(x) = self.xfb.objects.get_mut(name) {
                x.ever_bound = true;
            }
        }
        Ok(names)
    }

    /// `glDeleteTransformFeedbacks`: an active object cannot be deleted (nothing is deleted then).
    pub fn delete_transform_feedbacks(&mut self, names: &[u32]) -> GlResult<()> {
        if names.iter().any(|&n| self.xfb.objects.get(n).is_some_and(|x| x.active)) {
            return Err(GlError::invalid_operation("glDeleteTransformFeedbacks: transform feedback object is active"));
        }
        for &name in names {
            let Some(x) = self.xfb.objects.remove(name) else { continue };
            if self.xfb.bound == name {
                self.xfb.bound = 0;
            }
            if let Some(b) = x.last_gpu_counts {
                self.stream.release_after_submit(Resource::Buffer(b));
            }
            if let Some(g) = x.gpu_base {
                self.stream.release_after_submit(Resource::Buffer(g.buffer));
            }
        }
        self.sweep_kept_buffers();
        Ok(())
    }

    /// `glIsTransformFeedback`.
    pub fn is_transform_feedback(&self, name: u32) -> bool {
        self.xfb.objects.get(name).is_some_and(|x| x.ever_bound)
    }

    /// `glBindTransformFeedback`.
    pub fn bind_transform_feedback(&mut self, target: GLenum, id: u32) -> GlResult<()> {
        const CMD: &str = "glBindTransformFeedback";
        if target != GL_TRANSFORM_FEEDBACK {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid target")));
        }
        if self.xfb.active_unpaused() {
            return Err(GlError::invalid_operation(format!("{CMD}: transform feedback is active and not paused")));
        }
        if id != 0 {
            let Some(x) = self.xfb.objects.get_mut(id) else {
                return Err(GlError::invalid_operation(format!("{CMD}: invalid name")));
            };
            x.ever_bound = true;
        }
        self.xfb.bound = id;
        Ok(())
    }

    // -- varyings

    /// `glTransformFeedbackVaryings`.
    /// Whether `glTransformFeedbackVaryings` fails on `count` alone (GL_SEPARATE_ATTRIBS with more varyings than
    /// buffers): the names must not be read then, the caller may have passed fewer.
    pub fn xfb_varyings_count_invalid(&self, count: i32, buffer_mode: GLenum) -> bool {
        buffer_mode == GL_SEPARATE_ATTRIBS && count > 0 && count as usize > self.xfb.current().bindings.len()
    }

    pub fn transform_feedback_varyings(&mut self, program: u32, count: i32, varyings: &[String], buffer_mode: GLenum) -> GlResult<()> {
        const CMD: &str = "glTransformFeedbackVaryings";
        self.xfb_check_program(program, CMD)?;
        if buffer_mode != GL_INTERLEAVED_ATTRIBS && buffer_mode != GL_SEPARATE_ATTRIBS {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid buffer mode")));
        }
        if count < 0 {
            return Err(GlError::invalid_value(format!("{CMD}: count < 0")));
        }
        let max = self.xfb.current().bindings.len();
        if buffer_mode == GL_SEPARATE_ATTRIBS && count as usize > max {
            return Err(GlError::invalid_value(format!("{CMD}: count exceeds GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS")));
        }
        let names: Vec<String> = varyings.iter().take(count as usize).cloned().collect();
        // ARB_transform_feedback3 / GL 4.6 section 11.1.2.1: buffer separators and component skips only exist in
        // interleaved mode, with fewer separators than transform feedback buffers.
        if buffer_mode == GL_SEPARATE_ATTRIBS && names.iter().any(|n| n == "gl_NextBuffer" || is_skip_components(n)) {
            return Err(GlError::invalid_operation(format!(
                "{CMD}: gl_NextBuffer / gl_SkipComponents are not allowed with GL_SEPARATE_ATTRIBS"
            )));
        }
        if names.iter().filter(|n| *n == "gl_NextBuffer").count() >= max {
            return Err(GlError::invalid_operation(format!("{CMD}: too many gl_NextBuffer separators")));
        }
        self.xfb_store_varyings(program, names, buffer_mode);
        Ok(())
    }

    /// `glGetTransformFeedbackVarying`.
    pub fn get_transform_feedback_varying(&self, program: u32, index: u32) -> GlResult<XfbVarying> {
        self.xfb_check_program(program, "glGetTransformFeedbackVarying")?;
        self.xfb_linked_varying(program, index)
    }

    // -- begin / end

    /// `glBeginTransformFeedback`.
    pub fn begin_transform_feedback(&mut self, primitive_mode: GLenum) -> GlResult<()> {
        const CMD: &str = "glBeginTransformFeedback";
        if self.xfb.current().active {
            return Err(GlError::invalid_operation(format!("{CMD}: already active")));
        }
        if ![GL_POINTS, GL_LINES, GL_TRIANGLES].contains(&primitive_mode) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid primitive mode")));
        }
        // The varyings come from the program of the last vertex-processing stage.
        let Some(p) = self.xfb_current_program() else {
            return Err(GlError::invalid_operation(format!("{CMD}: the current program has no transform feedback varyings")));
        };
        for (b, &stride) in p.strides.iter().enumerate() {
            // Stride 0: a buffer the program does not capture into (in-shader xfb_buffer numbering may leave gaps).
            if stride != 0 && self.indexed_buffer_binding(GL_TRANSFORM_FEEDBACK_BUFFER, p.binding_of(b) as u32).is_none() {
                return Err(GlError::invalid_operation(format!(
                    "{CMD}: no buffer bound to transform feedback binding {}",
                    p.binding_of(b)
                )));
            }
        }
        let bindings = self.xfb_program_bindings();
        let x = self.xfb.current_mut();
        x.active = true;
        x.paused = false;
        x.primitive_mode = primitive_mode;
        x.program = p.program;
        x.program_bindings = bindings;
        x.written = [0; 4];
        x.session += 1;
        x.vertices = 0;
        x.primitives = 0;
        Ok(())
    }

    /// `glEndTransformFeedback`.
    pub fn end_transform_feedback(&mut self) -> GlResult<()> {
        if !self.xfb.current().active {
            return Err(GlError::invalid_operation("glEndTransformFeedback: transform feedback is not active"));
        }
        let x = self.xfb.current_mut();
        x.active = false;
        x.ever_ended = true;
        x.paused = false;
        // glDrawTransformFeedback draws what this capture wrote, also while the object captures again.
        x.last_vertices = x.vertices;
        let old = x.last_gpu_counts.take();
        let base = x.gpu_base.filter(|g| g.session == x.session);
        if let Some(b) = old {
            self.stream.release_after_submit(Resource::Buffer(b));
        }
        if let Some(g) = base {
            let b = self.adapter.create_buffer(&BufferDesc {
                label: "xfb counts",
                size: 16,
                usage: buffer_usage::STORAGE | buffer_usage::COPY_DST,
            });
            self.stream.command(Command::CopyBufferToBuffer { src: g.buffer, src_offset: 0, dst: b, dst_offset: 0, size: 16 });
            self.xfb.current_mut().last_gpu_counts = Some(b);
        }
        Ok(())
    }

    /// `glPauseTransformFeedback`.
    pub fn pause_transform_feedback(&mut self) -> GlResult<()> {
        let x = self.xfb.current_mut();
        if !x.active || x.paused {
            return Err(GlError::invalid_operation("glPauseTransformFeedback: not active or already paused"));
        }
        x.paused = true;
        Ok(())
    }

    /// `glResumeTransformFeedback`.
    pub fn resume_transform_feedback(&mut self) -> GlResult<()> {
        const CMD: &str = "glResumeTransformFeedback";
        let x = self.xfb.current();
        if !x.active || !x.paused {
            return Err(GlError::invalid_operation(format!("{CMD}: not paused")));
        }
        // GL 4.6 section 13.2.2: the program (or pipeline) the object captures from must still be in use. A program:
        // it is still current. A pipeline: still bound, its stage bindings unchanged, and no program overriding it.
        let (was, now) = (x.program_bindings, self.xfb_program_bindings());
        let in_use = if was[0] != 0 { now[0] == was[0] } else { now == was };
        if !in_use {
            return Err(GlError::invalid_operation(format!(
                "{CMD}: the program or program pipeline used by the transform feedback object is no longer in use"
            )));
        }
        self.xfb.current_mut().paused = false;
        Ok(())
    }

    // -- DSA buffer bindings

    /// Runs a binding command with transform feedback object `xfb` temporarily bound (DSA transform feedback buffer
    /// bindings); the generic `GL_TRANSFORM_FEEDBACK_BUFFER` binding is left as it was.
    fn with_xfb(&mut self, xfb: u32, cmd: &str, f: impl FnOnce(&mut Context) -> GlResult<()>) -> GlResult<()> {
        if self.xfb.get(xfb).is_none() {
            return Err(GlError::invalid_operation(format!("{cmd}: invalid transform feedback object")));
        }
        let prev = self.xfb.bound;
        let prev_generic = self.buffers.generic(Slot::TransformFeedback);
        self.xfb.bound = xfb;
        let r = f(self);
        self.xfb.bound = prev;
        self.buffers.set_generic(Slot::TransformFeedback, prev_generic);
        r
    }

    /// GL 4.6 section 13.2.1: a buffer that is neither zero nor an existing buffer object is `GL_INVALID_VALUE` here.
    fn check_xfb_buffer(&self, buffer: u32, cmd: &str) -> GlResult<()> {
        if buffer != 0 && !self.share.lock().buffers.is_name(buffer) {
            return Err(GlError::invalid_value(format!("{cmd}: not a buffer object")));
        }
        Ok(())
    }

    /// `glTransformFeedbackBufferBase`.
    pub fn transform_feedback_buffer_base(&mut self, xfb: u32, index: u32, buffer: u32) -> GlResult<()> {
        const CMD: &str = "glTransformFeedbackBufferBase";
        self.with_xfb(xfb, CMD, |c| {
            c.check_xfb_buffer(buffer, CMD)?;
            c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, index, buffer)
        })
    }

    /// `glTransformFeedbackBufferRange`.
    pub fn transform_feedback_buffer_range(&mut self, xfb: u32, index: u32, buffer: u32, offset: i64, size: i64) -> GlResult<()> {
        const CMD: &str = "glTransformFeedbackBufferRange";
        self.with_xfb(xfb, CMD, |c| {
            c.check_xfb_buffer(buffer, CMD)?;
            c.bind_buffer_range(GL_TRANSFORM_FEEDBACK_BUFFER, index, buffer, offset, size)
        })
    }

    // -- queries

    /// The object a `glGetTransformFeedback*` command names (a generated name only becomes an object when first bound).
    fn xfb_for_query(&self, xfb: u32, cmd: &str) -> GlResult<&XfbObject> {
        match self.xfb.get(xfb) {
            Some(x) if xfb == 0 || x.ever_bound => Ok(x),
            _ => Err(GlError::invalid_operation(format!("{cmd}: invalid object"))),
        }
    }

    /// `glGetTransformFeedbackiv`.
    pub fn get_transform_feedback_iv(&self, xfb: u32, pname: GLenum) -> GlResult<Values> {
        const CMD: &str = "glGetTransformFeedbackiv";
        let x = self.xfb_for_query(xfb, CMD)?;
        match pname {
            GL_TRANSFORM_FEEDBACK_ACTIVE => Ok(Values::new(&[Value::Int(i64::from(x.active))])),
            GL_TRANSFORM_FEEDBACK_PAUSED => Ok(Values::new(&[Value::Int(i64::from(x.paused))])),
            _ => Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        }
    }

    /// `glGetTransformFeedbacki_v` (`GL_TRANSFORM_FEEDBACK_BUFFER_BINDING`) and `glGetTransformFeedbacki64_v`
    /// (`_START`, `_SIZE`): the value of `pname` of binding `index`. `pnames` lists the pnames the command accepts.
    pub fn get_transform_feedback_indexed(&self, xfb: u32, pname: GLenum, index: u32, cmd: &str, pnames: &[GLenum]) -> GlResult<i64> {
        let x = self.xfb_for_query(xfb, cmd)?;
        if !pnames.contains(&pname) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid pname")));
        }
        let Some(b) = x.bindings.get(index as usize) else {
            return Err(GlError::invalid_value(format!("{cmd}: invalid index")));
        };
        Ok(match pname {
            GL_TRANSFORM_FEEDBACK_BUFFER_START => b.offset as i64,
            GL_TRANSFORM_FEEDBACK_BUFFER_SIZE => b.size.max(0),
            _ => i64::from(self.live_buffer_name(b.name)),
        })
    }

    /// `glGetTransformFeedbacki_v`.
    pub fn get_transform_feedback_i_v(&self, xfb: u32, pname: GLenum, index: u32) -> GlResult<i64> {
        self.get_transform_feedback_indexed(xfb, pname, index, "glGetTransformFeedbacki_v", &[GL_TRANSFORM_FEEDBACK_BUFFER_BINDING])
    }

    /// `glGetTransformFeedbacki64_v`.
    pub fn get_transform_feedback_i64_v(&self, xfb: u32, pname: GLenum, index: u32) -> GlResult<i64> {
        self.get_transform_feedback_indexed(
            xfb,
            pname,
            index,
            "glGetTransformFeedbacki64_v",
            &[GL_TRANSFORM_FEEDBACK_BUFFER_START, GL_TRANSFORM_FEEDBACK_BUFFER_SIZE],
        )
    }

    // -- glDrawTransformFeedback*

    /// Validation of `glDrawTransformFeedback*`: what to draw from the capture `id` made on `stream`. A generated
    /// name only becomes a transform feedback object when first bound.
    pub fn draw_xfb_source(&self, id: u32, instances: i32, cmd: &str, stream: u32) -> GlResult<XfbDrawSource> {
        let Some(x) = self.xfb.get(id).filter(|x| id == 0 || x.ever_bound) else {
            return Err(GlError::invalid_value(format!("{cmd}: invalid transform feedback object")));
        };
        if stream >= MAX_VERTEX_STREAMS {
            return Err(GlError::invalid_value(format!("{cmd}: invalid stream")));
        }
        if instances < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative instance count")));
        }
        if !x.ever_ended {
            return Err(GlError::invalid_operation(format!("{cmd}: glEndTransformFeedback was never called for the object")));
        }
        let cpu = if stream == 0 { x.last_vertices } else { 0 };
        Ok(match x.last_gpu_counts {
            Some(counts) => XfbDrawSource::Gpu { counts, cpu, stream },
            None => XfbDrawSource::Cpu { vertices: cpu },
        })
    }

    /// `glDrawTransformFeedback`, `...Instanced`, `...Stream`, `...StreamInstanced` (TS `drawXfb`): draws the
    /// vertices captured on `stream` by the object's last capture. Counts of geometry / tessellation captures exist
    /// only on the GPU (the object's GPU vertex counters): the draw is then indirect, its vertex count computed on
    /// the GPU. Returns the vertex source it drew from.
    pub fn draw_transform_feedback(&mut self, mode: GLenum, id: u32, stream: u32, instances: i32, cmd: &str) -> GlResult<XfbDrawSource> {
        let src = self.draw_xfb_source(id, instances, cmd, stream)?;
        match src {
            XfbDrawSource::Cpu { vertices } => {
                self.draw_arrays_instanced(cmd, mode, 0, vertices.min(i32::MAX as u64) as i32, instances, 0)?;
            }
            XfbDrawSource::Gpu { counts, cpu, stream } => {
                let args = self.scratch_args(16, "xfb draw args");
                let ub = self.temp_words("xfb draw params", buffer_usage::UNIFORM, &[stream, cpu as u32, instances as u32, 0]);
                self.run_raw_compute(
                    "xfbargs",
                    "xfb draw args",
                    || {
                        gl_shader::tag_wgsl!(
                            "single-invocation compute pass of glDrawTransformFeedback: builds the indirect draw arguments from \
                             the vertex count a transform feedback object captured on the GPU.",
                            "@group(0) @binding(0) var<storage, read> base: array<u32>;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@group(0) @binding(2) var<uniform> p: vec4<u32>;
@compute @workgroup_size(1) fn main() { args[0] = base[p.x] + p.y; args[1] = p.z; args[2] = 0u; args[3] = 0u; }"
                        )
                    },
                    &[
                        crate::draw::emu_util::RawBinding::ro(0, counts),
                        crate::draw::emu_util::RawBinding::rw(1, args),
                        crate::draw::emu_util::RawBinding::uniform(2, ub),
                    ],
                    crate::draw::emu_util::Dispatch::One,
                );
                let ind = std::sync::Arc::new(crate::draw::types::GpuIndirect::new(0, args, 0));
                self.draw(cmd, mode, crate::draw::types::DrawOpts { count: 1, indirect: Some(ind), ..Default::default() })?;
            }
        }
        Ok(src)
    }
}

/// `gl_SkipComponents1..4`.
fn is_skip_components(n: &str) -> bool {
    matches!(n, "gl_SkipComponents1" | "gl_SkipComponents2" | "gl_SkipComponents3" | "gl_SkipComponents4")
}
