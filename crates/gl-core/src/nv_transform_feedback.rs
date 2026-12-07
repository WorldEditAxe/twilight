//! NV_transform_feedback: the location-based varying selection of the NVIDIA commands over the transform feedback
//! of the GL core model (`xfb`).
//!
//! The varyings of a linked program are addressed by location: the location of a varying is its index among the
//! outputs of the stage transform feedback captures from (geometry ?? tess evaluation ?? vertex). The selection made by
//! `glTransformFeedbackVaryingsNV` is applied to the program at once (no relink), by recomputing its capture layout
//! with the same code the link uses.

use gl_shader::linker::gl_type_enum;
use gl_shader::translator::{ShaderStage, TranslatedStage};
use gl_shader::types::GType;

use crate::buffers::MAX_TRANSFORM_FEEDBACK_BUFFERS;
use crate::enums::*;
use crate::programs::link_xfb::compute_xfb;
use crate::programs::Program;
use crate::types::GLenum;
use crate::xfb::XfbVarying;
use crate::{Context, GlError, GlResult};

/// The stage transform feedback captures from in a linked program.
fn capture_stage(p: &Program) -> Option<&TranslatedStage> {
    [ShaderStage::Geometry, ShaderStage::TessEvaluation, ShaderStage::Vertex].iter().find_map(|s| p.linked_stages.get(s)).map(|s| &**s)
}

/// The outputs of a stage, as the varyings NV_transform_feedback addresses by location: the user outputs, then the
/// built-in outputs the stage writes (the names `compute_xfb` resolves).
fn outputs_of(st: &TranslatedStage) -> Vec<XfbVarying> {
    let outs = match &st.io_reflect {
        Some(r) => r.outputs.clone(),
        None => st.outputs.clone(),
    };
    let mut vs: Vec<XfbVarying> = outs
        .iter()
        .map(|o| {
            let o = o.borrow();
            let (elem, size) = match &o.ty {
                GType::Array(of, n) => ((**of).clone(), *n),
                t => (t.clone(), 1),
            };
            XfbVarying { name: o.name.clone(), size: size as i32, ty: gl_type_enum(&elem) }
        })
        .collect();
    let user: Vec<String> = vs.iter().map(|v| v.name.clone()).collect();
    for name in st.builtin_outputs.iter().filter(|n| !user.contains(n)) {
        let (size, ty) = match name.as_str() {
            "gl_Position" => (1, GL_FLOAT_VEC4),
            "gl_PointSize" => (1, GL_FLOAT),
            "gl_ClipDistance" | "gl_CullDistance" => (st.distance_sizes.as_ref().and_then(|d| d.get(name)).copied().unwrap_or(8) as i32, GL_FLOAT),
            "gl_Layer" | "gl_ViewportIndex" | "gl_PrimitiveID" if st.stage != ShaderStage::Fragment => (1, GL_INT),
            _ => continue,
        };
        vs.push(XfbVarying { name: name.clone(), size, ty });
    }
    vs
}

/// The varyings of a linked program by location (empty when it has no vertex-processing stage).
fn located_varyings(p: &Program) -> Vec<XfbVarying> {
    capture_stage(p).map(outputs_of).unwrap_or_default()
}

/// `GL_ACTIVE_VARYINGS_NV` and `GL_ACTIVE_VARYING_MAX_LENGTH_NV` of a linked program.
pub fn active_varyings_nv(p: &Program) -> (usize, usize) {
    let vs = located_varyings(p);
    (vs.len(), vs.iter().map(|v| v.name.len() + 1).max().unwrap_or(0))
}

fn location_of(vs: &[XfbVarying], name: &str) -> i32 {
    vs.iter().position(|v| v.name == name).map_or(-1, |i| i as i32)
}

impl Context {
    /// `glActiveVaryingNV`. The varyings of a program are never removed at link (the capture layout resolves every
    /// name against the outputs of the capture stage), so marking one active changes nothing; only the program object
    /// is checked.
    pub fn active_varying_nv(&self, program: u32) -> GlResult<()> {
        let share = self.share_ref();
        let t = share.lock();
        match t.program_opt(program) {
            Some(_) => Ok(()),
            None => Err(GlError::invalid_operation("glActiveVaryingNV: not a program object")),
        }
    }

    /// `glGetVaryingLocationNV`: the location of the varying `name` of a linked program, -1 when it is not one.
    pub fn get_varying_location_nv(&self, program: u32, name: &str) -> GlResult<i32> {
        const CMD: &str = "glGetVaryingLocationNV";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program_opt(program).ok_or_else(|| GlError::invalid_operation(format!("{CMD}: not a program object")))?;
        if !p.link_status {
            return Err(GlError::invalid_operation(format!("{CMD}: program is not linked")));
        }
        Ok(location_of(&located_varyings(p), name))
    }

    /// `glGetActiveVaryingNV`: the varying at `index` among the varyings of a program.
    pub fn get_active_varying_nv(&self, program: u32, index: u32) -> GlResult<XfbVarying> {
        const CMD: &str = "glGetActiveVaryingNV";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, CMD)?;
        located_varyings(p).into_iter().nth(index as usize).ok_or_else(|| GlError::invalid_value(format!("{CMD}: index out of range")))
    }

    /// `glGetTransformFeedbackVaryingNV`: the location of the varying captured at `index` of the linked capture layout
    /// (-1 for a varying that is not a location of the program).
    pub fn get_transform_feedback_varying_nv(&self, program: u32, index: u32) -> GlResult<i32> {
        const CMD: &str = "glGetTransformFeedbackVaryingNV";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, CMD)?;
        let v = p.xfb.as_ref().and_then(|x| x.varyings.get(index as usize)).ok_or_else(|| GlError::invalid_value(format!("{CMD}: index out of range")))?;
        if v.ty == GL_NONE {
            return Ok(-1);
        }
        Ok(location_of(&located_varyings(p), &v.name))
    }

    /// `glTransformFeedbackVaryingsNV`: captures the varyings at `locations` (in that order) with `mode`, applied to the
    /// linked program at once.
    pub fn transform_feedback_varyings_nv(&mut self, program: u32, locations: &[i32], mode: GLenum) -> GlResult<()> {
        const CMD: &str = "glTransformFeedbackVaryingsNV";
        if mode != GL_INTERLEAVED_ATTRIBS && mode != GL_SEPARATE_ATTRIBS {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid buffer mode")));
        }
        let in_use = self.programs.current_program == program && self.xfb.current().active;
        let max_separate_components = self.get_limit(GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS);
        let separate = mode == GL_SEPARATE_ATTRIBS;
        let share = self.share_ref();
        let mut t = share.lock();
        let p = t.program_mut(program, CMD)?;
        if !p.link_status {
            return Err(GlError::invalid_operation(format!("{CMD}: program is not linked")));
        }
        if in_use {
            return Err(GlError::invalid_operation(format!("{CMD}: the program is in use while transform feedback is active")));
        }
        if separate && locations.len() > MAX_TRANSFORM_FEEDBACK_BUFFERS {
            return Err(GlError::invalid_value(format!("{CMD}: count exceeds GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS")));
        }
        let vs = located_varyings(p);
        let mut names = Vec::with_capacity(locations.len());
        for (i, &loc) in locations.iter().enumerate() {
            if locations[..i].contains(&loc) {
                return Err(GlError::invalid_operation(format!("{CMD}: a location appears more than once")));
            }
            let v = usize::try_from(loc).ok().and_then(|l| vs.get(l));
            let Some(v) = v else {
                return Err(GlError::invalid_operation(format!("{CMD}: a location references a nonexistent varying")));
            };
            names.push(v.name.clone());
        }
        let Some(src) = capture_stage(p) else {
            return Err(GlError::invalid_operation(format!("{CMD}: the program has no vertex processing stage")));
        };
        let layout = compute_xfb(src, &names, separate, max_separate_components).map_err(|e| {
            if e.contains("GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS") {
                GlError::invalid_value(format!("{CMD}: {e}"))
            } else {
                GlError::invalid_operation(format!("{CMD}: {e}"))
            }
        })?;
        p.tf_varyings = names;
        p.tf_mode = mode;
        p.xfb = Some(layout);
        Ok(())
    }
}
