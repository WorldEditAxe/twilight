//! The hooks of transform feedback into program objects.
//!
//! Everything the transform feedback commands need from a program goes through the four `Context` methods below,
//! implemented over `programs::Program` (under the share lock; only plain data comes out):
//!
//! * [`Context::xfb_check_program`]: `this.program(program, fn)` of the TS (`INVALID_VALUE` for a name that is no
//!   program, `INVALID_OPERATION` for a shader).
//! * [`Context::xfb_store_varyings`]: `p.tfVaryings = names; p.tfMode = mode` (applied at the next link).
//! * [`Context::xfb_linked_varying`]: `p.xfb.varyings[index]` of the linked layout (`Program.xfb`).
//! * [`Context::xfb_current_program`]: the program transform feedback would capture from
//!   (`currentProgram ?? pipeline.stages.geometry ?? tess_evaluation ?? vertex`) with its linked layout, `None`
//!   when it has no `xfb` layout.

use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The capture layout of a linked program (`GLProgram.xfb` of the TS engine, the parts the commands use).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct XfbProgramInfo {
    /// The program name.
    pub program: u32,
    /// Bytes per captured vertex of each program buffer index (0: a buffer the program does not capture into).
    pub strides: Vec<u32>,
    /// The GL binding point of each program buffer index when they differ from the index (SPIR-V `XfbBuffer`
    /// decorations may skip binding points).
    pub bindings: Option<Vec<u32>>,
}

impl XfbProgramInfo {
    /// The GL transform feedback binding point of program buffer index `k` (`xfbBindingOf`).
    pub fn binding_of(&self, k: usize) -> usize {
        self.bindings.as_ref().and_then(|b| b.get(k)).map_or(k, |&b| b as usize)
    }
}

/// One captured varying (`glGetTransformFeedbackVarying`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct XfbVarying {
    pub name: String,
    pub size: i32,
    pub ty: GLenum,
}

/// Programs for the unit tests of the transform feedback state machine.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct TestProgram {
    pub info: Option<XfbProgramInfo>,
    pub varyings: Vec<XfbVarying>,
    pub stored: Option<(Vec<String>, GLenum)>,
}

impl Context {
    /// `this.program(program, cmd)`: `program` must name a program object.
    pub(crate) fn xfb_check_program(&self, program: u32, cmd: &str) -> GlResult<()> {
        #[cfg(test)]
        if self.xfb.test_program.is_some() && program == 1 {
            return Ok(());
        }
        let share = self.share_ref();
        let t = share.lock();
        t.program(program, cmd).map(|_| ())
    }

    /// Stores the varyings of `glTransformFeedbackVaryings` on the program (they apply at the next link).
    pub(crate) fn xfb_store_varyings(&mut self, program: u32, names: Vec<String>, mode: GLenum) {
        #[cfg(test)]
        if let (Some(t), 1) = (self.xfb.test_program.as_mut(), program) {
            t.stored = Some((names, mode));
            return;
        }
        let share = self.share_ref();
        let mut t = share.lock();
        if let Some(p) = t.program_opt_mut(program) {
            p.tf_varyings = names;
            p.tf_mode = mode;
        }
    }

    /// `p.xfb.varyings[index]` of the linked program (`INVALID_VALUE` when out of range or not linked with varyings).
    pub(crate) fn xfb_linked_varying(&self, program: u32, index: u32) -> GlResult<XfbVarying> {
        #[cfg(test)]
        if let (Some(t), 1) = (self.xfb.test_program.as_ref(), program) {
            if let Some(v) = t.varyings.get(index as usize) {
                return Ok(v.clone());
            }
        }
        let share = self.share_ref();
        let t = share.lock();
        let v = t.program_opt(program).and_then(|p| p.xfb.as_ref()).and_then(|x| x.varyings.get(index as usize));
        match v {
            Some(v) => Ok(XfbVarying { name: v.name.clone(), size: v.size.clamp(0, i64::from(i32::MAX)) as i32, ty: v.ty }),
            None => Err(GlError::invalid_value("glGetTransformFeedbackVarying: index out of range")),
        }
    }

    /// The program bindings capture runs under: `[current program, bound pipeline, the pipeline's vertex, tess
    /// control, tess evaluation, geometry, fragment and compute programs]` (the stages 0 without a bound pipeline).
    pub(crate) fn xfb_program_bindings(&self) -> [u32; 8] {
        use gl_shader::translator::ShaderStage as S;
        let p = &self.programs;
        let mut out = [p.current_program, p.current_pipeline, 0, 0, 0, 0, 0, 0];
        if let Some(pl) = p.current_pipeline_ref() {
            let stages = [S::Vertex, S::TessControl, S::TessEvaluation, S::Geometry, S::Fragment, S::Compute];
            for (o, st) in out[2..].iter_mut().zip(stages) {
                *o = pl.stage(st);
            }
        }
        out
    }

    /// The program transform feedback captures from and its layout; `None`: the current program has no transform
    /// feedback varyings.
    pub(crate) fn xfb_current_program(&self) -> Option<XfbProgramInfo> {
        #[cfg(test)]
        if let Some(t) = &self.xfb.test_program {
            return t.info.clone();
        }
        // Without a current program: the bound pipeline's geometry ?? tess evaluation ?? vertex stage program.
        let mut program = self.programs.current_program;
        if program == 0 {
            use gl_shader::translator::ShaderStage as S;
            let pl = self.programs.current_pipeline_ref()?;
            program = [S::Geometry, S::TessEvaluation, S::Vertex].into_iter().map(|st| pl.stage(st)).find(|&p| p != 0)?;
        }
        let share = self.share_ref();
        let t = share.lock();
        let x = t.program_opt(program)?.xfb.as_ref()?;
        Some(XfbProgramInfo { program, strides: x.strides.clone(), bindings: x.bindings.clone() })
    }
}
