//! ATI_fragment_shader (port of the ATI half of `src/gl/context-arbprog.ts`; the recorder and the GLSL
//! translation are `gl_shader::arbprogram::ati`): shader objects, the definition between
//! `glBeginFragmentShaderATI` and `glEndFragmentShaderATI`, and the constants.
//!
//! The recorded shader is plain data in the share group; building the GPU program from it at draw time
//! (`atiProgram` with the texture targets of the sampled units and the fog mode, `ati_shader_to_glsl`) is the
//! draw-path integration (`arb_draw.rs`).

#![allow(dead_code)]

use std::cell::RefCell;
use std::rc::Rc;

use gl_shader::arbprogram::{AtiRecorder, AtiShader};

use crate::programs::Locked;
use crate::{Context, GlError, GlResult};

const CON_0_ATI: u32 = 0x8941;
/// More shaders than this in one `glGenFragmentShadersATI` are refused (GL_OUT_OF_MEMORY; the TS would allocate them).
const MAX_GEN_RANGE: i32 = 1 << 20;

/// A shader being defined: the recorder and the working copy of the shader it fills.
pub(crate) struct Recording {
    rec: AtiRecorder,
    shader: Rc<RefCell<AtiShader>>,
    /// The name being defined (0: the default shader).
    name: u32,
}

/// Per-context ATI_fragment_shader state.
#[derive(Default)]
pub struct AtiState {
    /// The default shader (name 0).
    pub(crate) default: Option<AtiShader>,
    pub(crate) bound: u32,
    /// `GL_CON_n_ATI` values set outside a shader definition (8 vec4).
    pub(crate) global_constants: [f32; 32],
    /// Only the owning context touches the `Rc`s inside (they never leave the recording), so moving the context
    /// between threads is sound (see `programs::Locked`).
    pub(crate) recording: Option<Locked<Recording>>,
}

impl Context {
    /// The shader bound in this context, copied (`atiCurrent`; draw path).
    pub(crate) fn ati_current(&self) -> AtiShader {
        let name = self.compat.arb.ati.bound;
        if name != 0 {
            if let Some(s) = self.share.lock().ati_shaders.get(&name) {
                return s.clone();
            }
        }
        self.compat.arb.ati.default.clone().unwrap_or_else(|| AtiShader::new(0))
    }

    /// Whether a shader definition is open (draws are INVALID_OPERATION then).
    pub(crate) fn ati_recording(&self) -> bool {
        self.compat.arb.ati.recording.is_some()
    }

    /// `glGenFragmentShadersATI`: the first of `range` consecutive new names.
    pub fn gen_fragment_shaders_ati(&mut self, range: i32) -> GlResult<u32> {
        let func = "glGenFragmentShadersATI";
        self.compat_only(func)?;
        if self.ati_recording() {
            return Err(GlError::invalid_operation(format!("{func}: inside a shader definition")));
        }
        if range == 0 {
            return Err(GlError::invalid_value(format!("{func}: range is 0")));
        }
        if range < 0 {
            return Err(GlError::invalid_value(format!("{func}: negative range")));
        }
        if range > MAX_GEN_RANGE {
            return Err(GlError::out_of_memory(format!("{func}: range too large")));
        }
        let share = self.share_ref();
        let mut t = share.lock();
        let mut first = 1u32;
        'search: loop {
            for i in 0..range as u32 {
                if t.ati_shaders.contains_key(&(first + i)) {
                    first += i + 1;
                    continue 'search;
                }
            }
            break;
        }
        for i in 0..range as u32 {
            t.ati_shaders.insert(first + i, AtiShader::new(i64::from(first + i)));
        }
        Ok(first)
    }

    /// `glBindFragmentShaderATI`.
    pub fn bind_fragment_shader_ati(&mut self, id: u32) -> GlResult<()> {
        let func = "glBindFragmentShaderATI";
        self.compat_only(func)?;
        if self.ati_recording() {
            return Err(GlError::invalid_operation(format!("{func}: inside a shader definition")));
        }
        if id != 0 {
            self.share.lock().ati_shaders.entry(id).or_insert_with(|| AtiShader::new(i64::from(id)));
        }
        self.compat.arb.ati.bound = id;
        Ok(())
    }

    /// `glDeleteFragmentShaderATI`.
    pub fn delete_fragment_shader_ati(&mut self, id: u32) -> GlResult<()> {
        let func = "glDeleteFragmentShaderATI";
        self.compat_only(func)?;
        if self.ati_recording() {
            return Err(GlError::invalid_operation(format!("{func}: inside a shader definition")));
        }
        if id == 0 {
            return Ok(());
        }
        self.share.lock().ati_shaders.remove(&id);
        if self.compat.arb.ati.bound == id {
            self.compat.arb.ati.bound = 0;
        }
        Ok(())
    }

    /// `glBeginFragmentShaderATI`.
    pub fn begin_fragment_shader_ati(&mut self) -> GlResult<()> {
        let func = "glBeginFragmentShaderATI";
        self.compat_only(func)?;
        if self.ati_recording() {
            return Err(GlError::invalid_operation(format!("{func}: already inside a shader definition")));
        }
        let shader = Rc::new(RefCell::new(self.ati_current()));
        let name = self.compat.arb.ati.bound;
        let rec = AtiRecorder::new(shader.clone());
        self.compat.arb.ati.recording = Some(Locked::new(Recording { rec, shader, name }));
        Ok(())
    }

    /// `glEndFragmentShaderATI`: stores the shader (an invalid one stays invalid and is not used).
    pub fn end_fragment_shader_ati(&mut self) -> GlResult<()> {
        let func = "glEndFragmentShaderATI";
        self.compat_only(func)?;
        let Some(mut r) = self.compat.arb.ati.recording.take() else {
            return Err(GlError::invalid_operation(format!("{func}: outside a shader definition")));
        };
        let err = r.rec.end();
        let result = r.shader.borrow().clone();
        if r.name != 0 {
            if let Some(s) = self.share.lock().ati_shaders.get_mut(&r.name) {
                *s = result;
            }
        } else {
            self.compat.arb.ati.default = Some(result);
        }
        match err {
            Some(e) => Err(GlError::invalid_operation(format!("{func}: {e}"))),
            None => Ok(()),
        }
    }

    /// `atiRecord`: runs a recording command; its error invalidates nothing else but is reported with the
    /// command's name.
    fn ati_record(&mut self, func: &str, f: impl FnOnce(&mut AtiRecorder) -> Option<gl_shader::arbprogram::AtiError>) -> GlResult<()> {
        self.compat_only(func)?;
        let Some(r) = self.compat.arb.ati.recording.as_mut() else {
            return Err(GlError::invalid_operation(format!("{func}: outside a shader definition")));
        };
        match f(&mut r.rec) {
            None => Ok(()),
            Some((code, msg)) => {
                r.rec.invalidate();
                Err(GlError { code: code as u32, message: format!("{func}: {msg}").into() })
            }
        }
    }

    /// `glPassTexCoordATI` (`sample` false) and `glSampleMapATI` (`sample` true).
    pub fn ati_tex_op(&mut self, func: &str, sample: bool, dst: u32, coord: u32, swizzle: u32) -> GlResult<()> {
        self.ati_record(func, |r| r.tex_op(sample, i64::from(dst), i64::from(coord), i64::from(swizzle)))
    }

    /// `gl{Color,Alpha}FragmentOp{1,2,3}ATI`: `args` holds `(argN, argNRep, argNMod)` per argument.
    pub fn ati_alu_op(&mut self, func: &str, alpha: bool, op: u32, dst: u32, mask: u32, dst_mod: u32, args: &[[u32; 3]]) -> GlResult<()> {
        let raw: Vec<[i64; 3]> = args.iter().map(|a| [i64::from(a[0]), i64::from(a[1]), i64::from(a[2])]).collect();
        self.ati_record(func, |r| r.alu_op(alpha, i64::from(op), i64::from(dst), i64::from(mask), i64::from(dst_mod), &raw))
    }

    /// `glSetFragmentShaderConstantATI`: a constant of the shader being defined, else a global one.
    pub fn set_fragment_shader_constant_ati(&mut self, dst: u32, value: [f32; 4]) -> GlResult<()> {
        let func = "glSetFragmentShaderConstantATI";
        self.compat_only(func)?;
        let i = dst.wrapping_sub(CON_0_ATI) as usize;
        if i >= 8 {
            return Err(GlError::invalid_enum(format!("{func}: invalid constant")));
        }
        if let Some(r) = self.compat.arb.ati.recording.as_mut() {
            r.rec.set_constant(i, value.iter().map(|&x| f64::from(x)).collect());
        } else {
            self.compat.arb.ati.global_constants[i * 4..i * 4 + 4].copy_from_slice(&value);
            // Shaders reading a global constant see the new value.
            for s in self.share.lock().ati_shaders.values_mut() {
                s.version += 1;
            }
            if let Some(d) = self.compat.arb.ati.default.as_mut() {
                d.version += 1;
            }
        }
        Ok(())
    }
}
