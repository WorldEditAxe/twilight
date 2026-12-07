//! GL_ARB_gl_spirv glue: per-shader SPIR-V state for glShaderBinary / glSpecializeShader.
//!
//! Ports `src/spirv/gl.ts` and the SPIR-V commands of `shaders.ts`; the pure parts are in `gl_shader::spirv`
//! (`load_spirv_binary_check`, `specialize_spirv`). The per-shader state is [`SpirvState`] on the shader object.

use std::rc::Rc;

use gl_shader::spirv::{load_spirv_binary_check, specialize_spirv};

use super::{Locked, SpirvState};
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

impl Context {
    /// `glShaderBinary`: `shaders` are the `count` shader names, `binary` the module bytes (`length` is the C
    /// argument: a negative value means the whole of `binary`).
    pub fn shader_binary(&mut self, count: i32, shaders: &[u32], format: GLenum, binary: &[u8], length: i32) -> GlResult<()> {
        if format != GL_SHADER_BINARY_FORMAT_SPIR_V || self.is_native_es() {
            return Err(GlError::invalid_enum("glShaderBinary: unsupported binary format"));
        }
        if count < 0 {
            return Err(GlError::invalid_value("glShaderBinary: negative count"));
        }
        let share = self.share_ref();
        let mut t = share.lock();
        // GL 4.6 section 7.2: several shaders of the same type are allowed with SHADER_BINARY_FORMAT_SPIR_V (the
        // INVALID_OPERATION for them applies to the other binary formats only).
        let mut list: Vec<u32> = Vec::new();
        for i in 0..count as usize {
            let name = shaders.get(i).copied().unwrap_or(0);
            t.shader(name, "glShaderBinary")?;
            list.push(name);
        }
        let words = load_spirv_binary_check(binary, Some(i64::from(length))).map_err(|e| GlError::invalid_value(format!("glShaderBinary: {e}")))?;
        for name in list {
            let s = t.shader_mut(name, "glShaderBinary")?;
            s.spirv = Some(SpirvState { words: words.clone(), ..Default::default() });
            s.source = String::new(); // GL 4.6 section 7.2: any existing source string is removed
            s.compile_status = false;
            s.compiled = None;
            s.info_log = String::new();
        }
        Ok(())
    }

    /// `glSpecializeShader`: validates, compiles the module and updates the shader's compile status.
    pub fn specialize_shader(&mut self, shader: u32, entry: &str, indices: &[u32], values: &[u32], num: u32) -> GlResult<()> {
        {
            let share = self.share_ref();
            let t = share.lock();
            t.shader(shader, "glSpecializeShader")?;
        }
        let settings = self.glsl_options();
        let share = self.share_ref();
        let mut t = share.lock();
        let s = t.shader_mut(shader, "glSpecializeShader")?;
        let Some(st) = s.spirv.as_ref() else {
            return Err(GlError::invalid_operation("glSpecializeShader: shader does not have a SPIR-V binary"));
        };
        if st.specialized {
            return Err(GlError::invalid_operation("glSpecializeShader: shader is already specialized"));
        }
        let opts = settings.options(None);
        match crate::compile_stack::on_compiler_stack(|| specialize_spirv(&st.words, Some(s.stage), entry, indices, values, num as usize, &opts)) {
            Ok(r) => {
                let st = s.spirv.as_mut().expect("checked above");
                st.specialized = true;
                st.entry = Some(entry.to_string());
                st.spec = Some(r.spec);
                s.compile_status = r.compile_status;
                s.compiled = r.compiled.map(|c| Locked::new(Rc::new(c)));
                s.info_log = r.info_log;
                Ok(())
            }
            Err(e) => {
                let msg = format!("glSpecializeShader: {}", e.message);
                Err(if e.error == "INVALID_VALUE" { GlError::invalid_value(msg) } else { GlError::invalid_operation(msg) })
            }
        }
    }
}
