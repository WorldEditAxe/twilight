//! Internal programs for the compatibility layer (phase 5): programs the engine links itself (fixed-function
//! shaders, pixel path shaders), invisible to the application, and a scoped way to draw with them. Ports the
//! program switching of `src/gl/compat/internal-draw.ts` / `ff-programs.ts` (which use negative names).
//!
//! Internal programs live in the share group's program table under names at or above [`INTERNAL_PROGRAM_BASE`]
//! (`0x8000_0000`); the object name allocator never reaches them, so the application cannot name them.

use crate::programs::{Program, Shader, ShaderOrProgram};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The first name of the internal program range.
pub const INTERNAL_PROGRAM_BASE: u32 = 0x8000_0000;

impl Context {
    /// Registers an (unlinked) internal program and returns its name. Attach shaders created the same way and link
    /// it, or use [`Context::create_internal_program_from_sources`].
    pub fn create_internal_program(&mut self) -> GlResult<u32> {
        let mut t = self.share.lock();
        let name = Self::alloc_internal_name(&mut t)?;
        t.shaders_and_programs.insert(name, ShaderOrProgram::Program(Program::new(name)));
        Ok(name)
    }

    fn alloc_internal_name(t: &mut crate::share::ShareTables) -> GlResult<u32> {
        let mut name = INTERNAL_PROGRAM_BASE;
        while t.shaders_and_programs.is_object(name) || t.shaders_and_programs.is_name(name) {
            name = name.checked_add(1).ok_or_else(|| GlError::out_of_memory("internal program names exhausted"))?;
        }
        t.shaders_and_programs.reserve(name);
        Ok(name)
    }

    /// Compiles and links GLSL `sources` (`(shader type, source)` pairs) into an internal program (TS
    /// `internalProgram`: compile each shader, attach, link; the shaders are deleted once linked). A compile or link
    /// failure is an `Err` with the info log (the TS throws).
    pub fn create_internal_program_from_sources(&mut self, sources: &[(GLenum, &str)]) -> Result<u32, String> {
        let prog = self.create_internal_program().map_err(|e| e.to_string())?;
        let mut shaders = Vec::new();
        let r = (|| -> Result<(), String> {
            for (ty, src) in sources {
                let Some(shader) = Shader::new(0, *ty) else { return Err(format!("internal shader: invalid type 0x{ty:x}")) };
                let name = {
                    let mut t = self.share.lock();
                    let name = Self::alloc_internal_name(&mut t).map_err(|e| e.to_string())?;
                    t.shaders_and_programs.insert(name, ShaderOrProgram::Shader(Shader { name, source: (*src).to_string(), ..shader }));
                    name
                };
                shaders.push(name);
                self.compile_shader(name).map_err(|e| e.to_string())?;
                let ok = self.share.lock().shader(name, "internal").map(|s| s.compile_status).unwrap_or(false);
                if !ok {
                    return Err(format!("internal shader: {}", self.get_shader_info_log(name).unwrap_or_default()));
                }
                self.attach_shader(prog, name).map_err(|e| e.to_string())?;
            }
            self.link_program(prog).map_err(|e| e.to_string())?;
            let ok = self.share.lock().program_opt(prog).is_some_and(|p| p.link_status);
            if !ok {
                return Err(format!("internal program: {}", self.get_program_info_log(prog).unwrap_or_default()));
            }
            Ok(())
        })();
        for s in shaders {
            let _ = self.detach_shader(prog, s);
            let _ = self.delete_shader(s);
        }
        match r {
            Ok(()) => Ok(prog),
            Err(e) => {
                self.share.lock().destroy_program(prog);
                Err(e)
            }
        }
    }

    /// Whether `name` is in the internal range.
    pub fn is_internal_program(name: u32) -> bool {
        name >= INTERNAL_PROGRAM_BASE
    }

    /// Runs `f` with `name` as the current program, restoring the application's current program afterwards (TS
    /// `currentProgram` swapped around `this.draw(...)`). The program's use count is not touched.
    pub fn with_internal_program<R>(&mut self, name: u32, f: impl FnOnce(&mut Context) -> R) -> R {
        let saved = std::mem::replace(&mut self.programs.current_program, name);
        self.draw.internal_depth += 1;
        let r = f(self);
        self.draw.internal_depth -= 1;
        self.programs.current_program = saved;
        r
    }
}
