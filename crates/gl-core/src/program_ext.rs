//! QCOM_extended_get2: the names of the shader and program objects, and the binary state of programs (created with
//! `glProgramBinary`, the only way the engine loads a program binary).

use crate::programs::{stage_of_type, ShaderOrProgram};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

impl Context {
    /// `glExtGetShadersQCOM` (`programs` false) and `glExtGetProgramsQCOM`: the names of the existing shader or program
    /// objects, in name order.
    pub fn ext_object_names(&self, programs: bool) -> Vec<u32> {
        let t = self.share.lock();
        t.shaders_and_programs
            .iter()
            .filter_map(|(n, o)| match (o, programs) {
                (ShaderOrProgram::Program(_), true) | (ShaderOrProgram::Shader(_), false) => Some(n),
                _ => None,
            })
            .collect()
    }

    /// `glExtIsProgramBinaryQCOM`: whether `program` was created from a program binary.
    pub fn ext_is_program_binary(&self, program: u32) -> GlResult<bool> {
        let t = self.share.lock();
        let p = t.program_opt(program).ok_or_else(|| GlError::invalid_value("glExtIsProgramBinaryQCOM: not a program object"))?;
        Ok(p.from_binary)
    }

    /// `glExtGetProgramBinarySourceQCOM`: the source of the `shadertype` stage of a program created from a binary (empty
    /// for other programs and for stages the binary has none of).
    pub fn ext_program_binary_source(&self, program: u32, shadertype: GLenum) -> GlResult<String> {
        const CMD: &str = "glExtGetProgramBinarySourceQCOM";
        if stage_of_type(shadertype).is_none() {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid shader type")));
        }
        let t = self.share.lock();
        let p = t.program_opt(program).ok_or_else(|| GlError::invalid_value(format!("{CMD}: not a program object")))?;
        if !p.from_binary {
            return Ok(String::new());
        }
        Ok(p.binary_snapshot.as_ref().and_then(|s| s.shaders.iter().find(|x| x.ty == shadertype)).map_or_else(String::new, |x| x.source.clone()))
    }
}
