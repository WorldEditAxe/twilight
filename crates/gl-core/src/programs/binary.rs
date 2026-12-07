//! Program binaries and separable-program helpers (EXT_separate_shader_objects, glCreateShaderProgramv).
//!
//! Ports `src/gl/programs/binary.ts` (the encoding is in `program_binary.rs`).
//!
//! glProgramBinary recompiles the stored sources into transient shader objects: the TS creates detached `GLShader`
//! records, here they are table entries under names at the top of the name space (`u32::MAX - 1 - i`, removed again
//! before the call returns; the shader name counter is untouched).

use gl_shader::spirv::load_spirv_binary_check;
use gl_shader::translator::ShaderStage;

use super::pipelines::{ProgramPipeline, EXT_SSO_PIPELINE};
use super::program_binary::{binary_bytes, decode_program_binary, encode_program_binary};
use super::{Program, ProgramBinarySnapshot, Shader, ShaderOrProgram, SpirvState, GL_PROGRAM_BINARY_FORMAT_TWILIGHT};
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The length of a linked program's binary (`GL_PROGRAM_BINARY_LENGTH`; 0 for an unlinked program).
pub(crate) fn binary_length(p: &Program) -> i64 {
    match (&p.binary_snapshot, p.link_status) {
        (Some(s), true) => encode_program_binary(s).len() as i64,
        _ => 0,
    }
}

impl Context {
    /// `glGetProgramBinary`: the binary and its format; `buf_size` is the C argument.
    pub fn get_program_binary(&mut self, program: u32, buf_size: i32) -> GlResult<(GLenum, Vec<u8>)> {
        const FN: &str = "glGetProgramBinary";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, FN)?;
        if buf_size < 0 {
            return Err(GlError::invalid_value(format!("{FN}: bufSize < 0")));
        }
        let (true, Some(snap)) = (p.link_status, p.binary_snapshot.as_ref()) else {
            return Err(GlError::invalid_operation(format!("{FN}: program is not linked")));
        };
        let binary = encode_program_binary(snap);
        if i64::from(buf_size) < binary.len() as i64 {
            return Err(GlError::invalid_operation(format!("{FN}: bufSize is smaller than GL_PROGRAM_BINARY_LENGTH")));
        }
        Ok((GL_PROGRAM_BINARY_FORMAT_TWILIGHT, binary))
    }

    /// `glProgramBinary`: recompiles and relinks the sources stored in the binary; sets `GL_LINK_STATUS` (false with a
    /// log for invalid data). `length` is the C argument (`binary` is already limited to the readable bytes; a negative
    /// length is INVALID_VALUE).
    pub fn program_binary(&mut self, program: u32, format: GLenum, binary: &[u8], length: i32) -> GlResult<()> {
        const FN: &str = "glProgramBinary";
        {
            let share = self.share_ref();
            let mut t = share.lock();
            let p = t.program_mut(program, FN)?;
            if length < 0 {
                return Err(GlError::invalid_value(format!("{FN}: length < 0")));
            }
            if format != GL_PROGRAM_BINARY_FORMAT_TWILIGHT {
                p.link_status = false;
                p.info_log = "error: unsupported program binary format\n".to_string();
                return Err(GlError::invalid_enum(format!("{FN}: unsupported binary format")));
            }
        }
        // A failed glProgramBinary is a failed link (GL 4.6 section 7.5): LINK_STATUS false and the log, but the
        // executable of a program in use stays part of the rendering state (section 7.3), as after glLinkProgram.
        let fail = |ctx: &mut Context, msg: &str| {
            let share = ctx.share_ref();
            let mut t = share.lock();
            if let Some(p) = t.program_opt_mut(program) {
                p.link_status = false;
                p.binary_snapshot = None;
                p.info_log = format!("error: {msg}\n");
            }
        };
        let snap = match decode_program_binary(binary_bytes(binary, Some(i64::from(length)))) {
            Ok(s) => s,
            Err(e) => {
                fail(self, &e);
                return Ok(());
            }
        };
        // Compile the stored sources into transient shaders and link them with the stored link-time state; the
        // program's attached shaders are left untouched.
        let mut transient: Vec<u32> = Vec::new();
        let outcome: Result<GlResult<()>, String> = match self.compile_snapshot_shaders(&snap, &mut transient) {
            Err(msg) => Err(msg),
            Ok(()) => {
                // Transform feedback state and the separable flag become the binary's (they are link results);
                // attribute/frag data bindings only feed this link.
                let saved = {
                    let share = self.share_ref();
                    let mut t = share.lock();
                    t.program_opt_mut(program).map(|p| {
                        let saved = (std::mem::replace(&mut p.shaders, transient.clone()), std::mem::take(&mut p.attrib_bindings), std::mem::take(&mut p.frag_data_bindings));
                        p.attrib_bindings = snap.attrib_bindings.iter().map(|(n, l)| (n.clone(), i64::from(*l))).collect();
                        p.frag_data_bindings = snap.frag_data_bindings.iter().map(|(n, l, i)| (n.clone(), (i64::from(*l), i64::from(*i)))).collect();
                        p.tf_varyings = snap.tf_varyings.clone();
                        p.tf_mode = snap.tf_mode;
                        p.separable = snap.separable;
                        saved
                    })
                };
                match saved {
                    None => Err("program no longer exists".to_string()),
                    Some(saved) => {
                        let linked = self.link_program(program);
                        let share = self.share_ref();
                        let mut t = share.lock();
                        if let Some(p) = t.program_opt_mut(program) {
                            p.shaders = saved.0;
                            p.attrib_bindings = saved.1;
                            p.frag_data_bindings = saved.2;
                        }
                        Ok(linked)
                    }
                }
            }
        };
        {
            let share = self.share_ref();
            let mut t = share.lock();
            for n in &transient {
                t.shaders_and_programs.remove(*n);
            }
        }
        match outcome {
            Err(msg) => {
                fail(self, &msg);
                Ok(())
            }
            Ok(linked) => {
                if linked.is_ok() {
                    let share = self.share_ref();
                    let mut t = share.lock();
                    if let Some(p) = t.program_opt_mut(program) {
                        p.from_binary = true;
                    }
                }
                linked
            }
        }
    }

    /// Compiles the snapshot's shaders into transient shader objects (names appended to `transient`); the error is
    /// the link failure message.
    fn compile_snapshot_shaders(&mut self, snap: &ProgramBinarySnapshot, transient: &mut Vec<u32>) -> Result<(), String> {
        for (i, sh) in snap.shaders.iter().enumerate() {
            let name = u32::MAX - 1 - i as u32;
            let Some(mut s) = Shader::new(name, sh.ty) else {
                return Err("program binary contains an unsupported shader stage".to_string());
            };
            s.source = sh.source.clone();
            if let Some((words, ..)) = &sh.spirv {
                // A SPIR-V module: load it again (specialized below).
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let words = load_spirv_binary_check(&bytes, None).map_err(|e| format!("program binary contains an invalid SPIR-V module: {e}"))?;
                s.spirv = Some(SpirvState { words, ..Default::default() });
            }
            {
                let share = self.share_ref();
                let mut t = share.lock();
                t.shaders_and_programs.insert(name, ShaderOrProgram::Shader(s));
            }
            transient.push(name);
            if let Some((_, entry, spec)) = &sh.spirv {
                let indices: Vec<u32> = spec.iter().map(|e| e.0).collect();
                let values: Vec<u32> = spec.iter().map(|e| e.1).collect();
                self.specialize_shader(name, entry, &indices, &values, spec.len() as u32)
                    .map_err(|e| format!("program binary contains an invalid SPIR-V module: {}", e.message))?;
            } else {
                self.compile_into(name, Vec::new()).map_err(|e| e.message.to_string())?;
            }
            let share = self.share_ref();
            let t = share.lock();
            if let Ok(s) = t.shader(name, "glProgramBinary") {
                if !s.compile_status {
                    return Err(format!("program binary failed to compile: {}", s.info_log.trim()));
                }
            }
        }
        Ok(())
    }

    /// The implicit pipeline made current, starting from the program current for every stage (if any; TS `extSso`).
    pub(crate) fn ext_sso(&mut self) {
        if self.programs.ext_sso_bound() && self.programs.ext_sso_pipeline.is_some() {
            return;
        }
        let cur = self.programs.current_program;
        let mut pp = ProgramPipeline::new(0);
        {
            let share = self.share_ref();
            let t = share.lock();
            let layout = t.program_opt(cur).and_then(|p| p.layout.as_ref());
            for st in [ShaderStage::Vertex, ShaderStage::Geometry, ShaderStage::Fragment] {
                pp.stages.insert(st, if layout.is_some_and(|l| l.stages.contains_key(&st)) { cur } else { 0 });
            }
        }
        pp.active_program = cur;
        pp.ever_bound = true;
        // (The TS leaves the program's use count alone here.)
        self.programs.current_program = 0;
        self.programs.ext_sso_pipeline = Some(pp);
        self.programs.current_pipeline = EXT_SSO_PIPELINE;
    }

    /// `glUseShaderProgramEXT`.
    pub fn use_shader_program_ext(&mut self, ty: GLenum, program: u32) -> GlResult<()> {
        const FN: &str = "glUseShaderProgramEXT";
        let stage = match ty {
            GL_VERTEX_SHADER => ShaderStage::Vertex,
            GL_GEOMETRY_SHADER => ShaderStage::Geometry,
            GL_FRAGMENT_SHADER => ShaderStage::Fragment,
            _ => return Err(GlError::invalid_enum(format!("{FN}: invalid shader type"))),
        };
        if self.xfb_unpaused_hook() {
            return Err(GlError::invalid_operation(format!("{FN}: transform feedback is active and not paused")));
        }
        let mut has_stage = false;
        if program != 0 {
            let share = self.share_ref();
            let t = share.lock();
            let p = t.program(program, FN)?;
            if !p.link_status {
                return Err(GlError::invalid_operation(format!("{FN}: program is not linked")));
            }
            has_stage = p.layout.as_ref().is_some_and(|l| l.stages.contains_key(&stage));
        }
        self.ext_sso();
        // A program without a shader of the stage leaves it to fixed-function processing.
        if let Some(pp) = self.programs.ext_sso_pipeline.as_mut() {
            pp.stages.insert(stage, if has_stage { program } else { 0 });
        }
        self.programs.subroutine_sel.remove(&stage);
        Ok(())
    }

    /// `glActiveProgramEXT`.
    pub fn active_program_ext(&mut self, program: u32) -> GlResult<()> {
        const FN: &str = "glActiveProgramEXT";
        if program != 0 {
            let share = self.share_ref();
            let t = share.lock();
            let p = t.program(program, FN)?;
            if !p.link_status {
                return Err(GlError::invalid_operation(format!("{FN}: program is not linked")));
            }
        }
        self.ext_sso();
        if let Some(pp) = self.programs.ext_sso_pipeline.as_mut() {
            pp.active_program = program;
        }
        Ok(())
    }

    /// `glCreateShaderProgramEXT`.
    pub fn create_shader_program_ext(&mut self, ty: GLenum, source: &str) -> GlResult<u32> {
        if ty != GL_VERTEX_SHADER && ty != GL_GEOMETRY_SHADER && ty != GL_FRAGMENT_SHADER {
            return Err(GlError::invalid_enum("glCreateShaderProgramEXT: invalid shader type"));
        }
        self.create_shader_programv(ty, 1, &[source.to_string()])
    }

    /// `glCreateShaderProgramv`: `strings` are the source strings with the C `length` array already applied.
    pub fn create_shader_programv(&mut self, ty: GLenum, count: i32, strings: &[String]) -> GlResult<u32> {
        if count < 0 {
            return Err(GlError::invalid_value("glCreateShaderProgramv: negative count"));
        }
        let sh = self.create_shader(ty)?;
        self.shader_source(sh, count, strings)?;
        self.compile_shader(sh)?;
        let prog = self.create_program();
        let (ok, log) = {
            let share = self.share_ref();
            let t = share.lock();
            let s = t.shader(sh, "glCreateShaderProgramv")?;
            (s.compile_status, s.info_log.clone())
        };
        // A source that does not compile gives a program that is neither linked nor separable (KHR sepshaderobjs).
        {
            let share = self.share_ref();
            let mut t = share.lock();
            let p = t.program_mut(prog, "glCreateShaderProgramv")?;
            p.separable = ok;
            if !ok {
                p.info_log = log;
            }
        }
        if ok {
            self.attach_shader(prog, sh)?;
            self.link_program(prog)?;
            self.detach_shader(prog, sh)?;
        }
        self.delete_shader(sh)?;
        Ok(prog)
    }
}
