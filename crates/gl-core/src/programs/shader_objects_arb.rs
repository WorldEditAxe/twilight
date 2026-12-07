//! ARB_shader_objects: the GLSL 1.10-era handle API on the shader and program objects (a handle is the object's
//! name; shaders and programs share one namespace).
//!
//! Ports `src/gl/programs/shader-objects-arb.ts`. Commands that only forward to the core ones (`glCreateShaderObjectARB`,
//! `glAttachObjectARB`, ...) are the same functions in the API layer.

use super::ShaderOrProgram;
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// What kind of object a handle names.
enum Kind {
    Shader(GLenum),
    Program,
}

impl Context {
    fn object_kind(&self, obj: u32) -> Option<Kind> {
        let share = self.share_ref();
        let t = share.lock();
        match t.shaders_and_programs.get(obj) {
            Some(ShaderOrProgram::Shader(s)) => Some(Kind::Shader(s.ty)),
            Some(ShaderOrProgram::Program(_)) => Some(Kind::Program),
            None => None,
        }
    }

    /// `glDeleteObjectARB`: deletes a shader or program object (0 is ignored, other names that are neither:
    /// INVALID_VALUE).
    pub fn delete_object_arb(&mut self, obj: u32) -> GlResult<()> {
        if obj == 0 {
            return Ok(());
        }
        match self.object_kind(obj) {
            Some(Kind::Shader(_)) => self.delete_shader(obj),
            Some(Kind::Program) => self.delete_program(obj),
            None => Err(GlError::invalid_value("glDeleteObjectARB: not a shader or program object")),
        }
    }

    /// `glGetHandleARB`: `GL_PROGRAM_OBJECT_ARB`, the program object in use.
    pub fn get_handle_arb(&mut self, pname: GLenum) -> GlResult<u32> {
        if pname != GL_PROGRAM_OBJECT_ARB {
            return Err(GlError::invalid_enum("glGetHandleARB: invalid pname"));
        }
        Ok(self.programs.current_program)
    }

    /// `glGetObjectParameter{i,f}vARB`: `GL_OBJECT_TYPE_ARB` / `GL_OBJECT_SUBTYPE_ARB`, and the glGetShaderiv /
    /// glGetProgramiv parameters of the object's kind (another kind's parameter: INVALID_OPERATION).
    pub fn get_object_parameter_iv_arb(&mut self, obj: u32, pname: GLenum) -> GlResult<Values> {
        let func = "glGetObjectParameterivARB";
        let Some(kind) = self.object_kind(obj) else {
            return Err(GlError::invalid_value(format!("{func}: not a shader or program object")));
        };
        let int = |v: i64| Ok(Values::new(&[Value::Int(v)]));
        if pname == GL_OBJECT_TYPE_ARB {
            return int(i64::from(if matches!(kind, Kind::Shader(_)) { GL_SHADER_OBJECT_ARB } else { GL_PROGRAM_OBJECT_ARB }));
        }
        match kind {
            Kind::Shader(ty) => {
                if pname == GL_OBJECT_SUBTYPE_ARB {
                    return int(i64::from(ty));
                }
                if ![GL_DELETE_STATUS, GL_COMPILE_STATUS, GL_INFO_LOG_LENGTH, GL_SHADER_SOURCE_LENGTH].contains(&pname) {
                    return Err(GlError::invalid_operation(format!("{func}: invalid pname for a shader object")));
                }
                int(i64::from(self.get_shader_iv(obj, pname)?))
            }
            Kind::Program => {
                if ![
                    GL_DELETE_STATUS,
                    GL_LINK_STATUS,
                    GL_VALIDATE_STATUS,
                    GL_INFO_LOG_LENGTH,
                    GL_ATTACHED_SHADERS,
                    GL_ACTIVE_ATTRIBUTES,
                    GL_ACTIVE_ATTRIBUTE_MAX_LENGTH,
                    GL_ACTIVE_UNIFORMS,
                    GL_ACTIVE_UNIFORM_MAX_LENGTH,
                ]
                .contains(&pname)
                {
                    return Err(GlError::invalid_operation(format!("{func}: invalid pname for a program object")));
                }
                self.get_program_iv(obj, pname)
            }
        }
    }

    /// `glGetInfoLogARB`.
    pub fn get_info_log_arb(&mut self, obj: u32) -> GlResult<String> {
        match self.object_kind(obj) {
            Some(Kind::Shader(_)) => self.get_shader_info_log(obj),
            Some(Kind::Program) => self.get_program_info_log(obj),
            None => Err(GlError::invalid_value("glGetInfoLogARB: not a shader or program object")),
        }
    }
}
