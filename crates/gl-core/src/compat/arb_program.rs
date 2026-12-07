//! ARB_vertex_program / ARB_fragment_program (port of the program-object half of `src/gl/context-arbprog.ts`):
//! program objects, program strings, the `GL_PROGRAM_*` queries and the EXT_direct_state_access named-program
//! commands. Parameters and the `glGet` state are in `arb_params.rs`; ATI_fragment_shader is in `ati.rs`.
//!
//! A loaded program is parsed (`gl_shader::arbprogram::parse_arb_program`) and translated to compatibility GLSL
//! (`arb_program_to_glsl`); the object keeps the source, the counts and the GLSL (plain data: the parse tree holds
//! `Rc`s and stays out of the share group; the draw path re-parses for variants). Compiling the GLSL into a GPU
//! program and using it at draw time is the draw-path integration (`arb_draw.rs`), where the TS builds
//! `GLProgram` objects (`buildFFProgram`, `fragmentProgramVariant`, `uniformSlot`).

#![allow(dead_code)]

use gl_shader::arbprogram::{
    arb_program_to_glsl, parse_arb_program, ArbCounts, ArbGLSL, ArbGLSLOptions, ArbKind, ParseOptions, TexTarget, ARB_LIMITS,
};

use crate::enums::*;
use crate::programs::ShaderOrProgram;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_VERTEX_PROGRAM_ARB`.
pub const VERTEX_PROGRAM_ARB: u32 = 0x8620;
/// `GL_FRAGMENT_PROGRAM_ARB`.
pub const FRAGMENT_PROGRAM_ARB: u32 = 0x8804;
const PROGRAM_STRING_ARB: u32 = 0x8628;

pub(crate) fn kind_index(k: ArbKind) -> usize {
    match k {
        ArbKind::Vp => 0,
        ArbKind::Fp => 1,
    }
}

/// What a successful `glProgramStringARB` produced.
#[derive(Clone, Debug)]
pub struct ArbLoaded {
    pub counts: ArbCounts,
    pub glsl: ArbGLSL,
    /// Texture units sampled with their target (`ArbProgram::tex_units`).
    pub tex_units: Vec<(usize, TexTarget)>,
}

/// An ARB program object (TS `ArbProgramObject`). `source` holds one char per source byte (Latin-1), as the TS
/// builds it from the bytes.
#[derive(Clone, Debug)]
pub struct ArbProgramObject {
    pub name: u32,
    pub kind: Option<ArbKind>,
    pub source: String,
    pub loaded: Option<ArbLoaded>,
    /// Created by glBindProgramARB / a program string (glGenProgramsARB only reserves the name).
    pub created: bool,
    /// The local parameters, allocated on first write (reads of a shorter array are zero).
    pub local: Vec<f32>,
    pub local_version: u64,
    /// The internal GPU program built from the loaded program (TS `program`; `arb_draw.rs`).
    pub program: Option<u32>,
    /// Variants for SHADOW targets sampling non-depth textures (key: the units sampled without comparison).
    pub variants: Vec<(String, Option<u32>)>,
}

impl ArbProgramObject {
    pub fn new(name: u32, kind: Option<ArbKind>) -> Self {
        ArbProgramObject {
            name,
            kind,
            source: String::new(),
            loaded: None,
            created: false,
            local: Vec::new(),
            local_version: 1,
            program: None,
            variants: Vec::new(),
        }
    }
}

/// Per-context ARB program state (the `arb*` fields of the TS context).
#[derive(Default)]
pub struct ArbState {
    /// The default objects (name 0), `[vp, fp]`.
    pub(crate) defaults: [Option<ArbProgramObject>; 2],
    /// Bound program names `[vp, fp]`.
    pub(crate) bound: [u32; 2],
    /// Environment parameters `[vp, fp]` (allocated on first write).
    pub(crate) env: [Vec<f32>; 2],
    pub(crate) env_version: [u64; 2],
    /// `GL_PROGRAM_ERROR_POSITION_ARB` (`None`: no program string yet, -1).
    pub(crate) error_pos: Option<i64>,
    pub(crate) error_string: std::ffi::CString,
    /// ATI_fragment_shader state (`ati.rs`).
    pub(crate) ati: super::ati::AtiState,
}

impl ArbState {
    /// `GL_PROGRAM_ERROR_POSITION_ARB`.
    pub(crate) fn error_position(&self) -> i64 {
        self.error_pos.unwrap_or(-1)
    }
}

/// Parse and translate a program (no GL state touched): the loaded record, or the error position and string.
pub(crate) fn translate_program(src: &str, kind: ArbKind) -> Result<ArbLoaded, (i64, String)> {
    let parsed = match parse_arb_program(src, kind, &ParseOptions { shadow: true, nv: true }) {
        Ok(p) => p,
        Err(e) => {
            // `line N`: the number of line feeds before the error position plus one.
            let line = 1 + src.chars().take(e.pos).filter(|&c| c == '\n').count();
            return Err((e.pos as i64, format!("line {line}: {}", e.message)));
        }
    };
    let glsl = match arb_program_to_glsl(&parsed, &ArbGLSLOptions::default()) {
        Ok(g) => g,
        Err(_) => return Err((0, "internal error: the program could not be translated".to_string())),
    };
    let tex_units = parsed.tex_units.iter().map(|(&u, &t)| (u, t)).collect();
    Ok(ArbLoaded { counts: parsed.counts.clone(), glsl, tex_units })
}

/// The bytes of a program string as Latin-1 chars (TS `programSource`).
fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| char::from(b)).collect()
}

fn source_bytes(s: &str) -> Vec<u8> {
    s.chars().map(|c| c as u32 as u8).collect()
}

impl Context {
    /// `arbKind`: the program kind of a target (INVALID_ENUM otherwise).
    pub(crate) fn arb_kind(target: GLenum, func: &str) -> GlResult<ArbKind> {
        match target {
            VERTEX_PROGRAM_ARB => Ok(ArbKind::Vp),
            FRAGMENT_PROGRAM_ARB => Ok(ArbKind::Fp),
            _ => Err(GlError::invalid_enum(format!("{func}: invalid target 0x{target:x}"))),
        }
    }

    /// Runs `f` on the program object `name` of `kind` (0, or a name another context deleted: the default object).
    pub(crate) fn arb_with<R>(&mut self, kind: ArbKind, name: u32, f: impl FnOnce(&mut ArbProgramObject) -> R) -> R {
        if name != 0 {
            let share = self.share_ref();
            let mut t = share.lock();
            if let Some(o) = t.arb_programs.get_mut(&name) {
                return f(o);
            }
        }
        let d = self.compat.arb.defaults[kind_index(kind)].get_or_insert_with(|| ArbProgramObject::new(0, Some(kind)));
        f(d)
    }

    /// The name of the program bound to `kind` in this context.
    pub(crate) fn arb_bound(&self, kind: ArbKind) -> u32 {
        self.compat.arb.bound[kind_index(kind)]
    }

    /// `glGenProgramsARB`: the new names (reserved: `glIsProgramARB` is false until the first bind).
    pub fn gen_programs_arb(&mut self, n: i32) -> GlResult<Vec<u32>> {
        self.compat_only("glGenProgramsARB")?;
        if n < 0 {
            return Err(GlError::invalid_value("glGenProgramsARB: negative n"));
        }
        let share = self.share_ref();
        let mut t = share.lock();
        let mut out = Vec::new();
        let mut next = 1u32;
        for _ in 0..n {
            while t.arb_programs.contains_key(&next) {
                next = next.checked_add(1).ok_or_else(|| GlError::out_of_memory("glGenProgramsARB: out of names"))?;
            }
            t.arb_programs.insert(next, ArbProgramObject::new(next, None));
            out.push(next);
            next += 1;
        }
        Ok(out)
    }

    /// `glDeleteProgramsARB` (`programs` holds the `n` names; empty for a null pointer).
    pub fn delete_programs_arb(&mut self, n: i32, programs: &[u32]) -> GlResult<()> {
        self.compat_only("glDeleteProgramsARB")?;
        if n < 0 {
            return Err(GlError::invalid_value("glDeleteProgramsARB: negative n"));
        }
        let share = self.share_ref();
        let mut t = share.lock();
        for &name in programs.iter().take(n as usize) {
            if name == 0 || t.arb_programs.remove(&name).is_none() {
                continue;
            }
            for b in &mut self.compat.arb.bound {
                if *b == name {
                    *b = 0;
                }
            }
        }
        Ok(())
    }

    /// `glIsProgramARB`.
    pub fn is_program_arb(&self, program: u32) -> bool {
        if !self.is_compat() {
            return false;
        }
        self.share.lock().arb_programs.get(&program).is_some_and(|o| o.created)
    }

    /// The object `program` for `kind`, created on first use (glBindProgramARB and the DSA commands).
    fn arb_touch(&mut self, kind: ArbKind, program: u32, func: &str) -> GlResult<()> {
        if program == 0 {
            return Ok(());
        }
        let share = self.share_ref();
        let mut t = share.lock();
        let o = t.arb_programs.entry(program).or_insert_with(|| ArbProgramObject::new(program, Some(kind)));
        if o.kind.is_some_and(|k| k != kind) {
            return Err(GlError::invalid_operation(format!("{func}: the program has another target")));
        }
        o.kind = Some(kind);
        o.created = true;
        Ok(())
    }

    /// `glBindProgramARB`.
    pub fn bind_program_arb(&mut self, target: GLenum, program: u32) -> GlResult<()> {
        self.compat_only("glBindProgramARB")?;
        let kind = Self::arb_kind(target, "glBindProgramARB")?;
        self.arb_touch(kind, program, "glBindProgramARB")?;
        self.compat.arb.bound[kind_index(kind)] = program;
        Ok(())
    }

    /// `glProgramStringARB`; `bytes` holds the `len` bytes of the string (empty for a null pointer).
    pub fn program_string_arb(&mut self, target: GLenum, format: GLenum, len: i32, bytes: &[u8]) -> GlResult<()> {
        let func = "glProgramStringARB";
        self.compat_only(func)?;
        let kind = Self::arb_kind(target, func)?;
        if format != GL_PROGRAM_FORMAT_ASCII_ARB {
            return Err(GlError::invalid_enum("glProgramStringARB: invalid format"));
        }
        if len < 0 {
            return Err(GlError::invalid_value("glProgramStringARB: negative length"));
        }
        let name = self.arb_bound(kind);
        self.load_program(name, kind, bytes, len as usize, func)
    }

    /// `loadProgram`: parse + translate, then store in the object; errors set the error position / string.
    fn load_program(&mut self, name: u32, kind: ArbKind, bytes: &[u8], len: usize, func: &str) -> GlResult<()> {
        let src = latin1(&bytes[..bytes.len().min(len)]);
        match translate_program(&src, kind) {
            Err((pos, msg)) => {
                self.compat.arb.error_pos = Some(pos);
                self.compat.arb.error_string = std::ffi::CString::new(msg.replace('\0', " ")).unwrap_or_default();
                Err(GlError::invalid_operation(format!("{func}: {msg}")))
            }
            Ok(loaded) => {
                // The GPU program (TS: built here, so that a program that cannot be compiled is an error at once).
                let Some(program) = self.arb_build_program(name, kind, &loaded.glsl.source) else {
                    let msg = "internal error: the program could not be translated";
                    self.compat.arb.error_pos = Some(0);
                    self.compat.arb.error_string = std::ffi::CString::new(msg).unwrap_or_default();
                    return Err(GlError::invalid_operation(format!("{func}: {msg}")));
                };
                self.arb_with(kind, name, |o| {
                    o.kind = Some(kind);
                    o.created = true;
                    o.source = src;
                    o.loaded = Some(loaded);
                    o.program = Some(program);
                    o.variants.clear();
                });
                self.compat.arb.error_pos = Some(-1);
                self.compat.arb.error_string = std::ffi::CString::default();
                Ok(())
            }
        }
    }

    /// `glGetProgramStringARB`: the bytes of the program source (Latin-1).
    pub fn get_program_string_arb(&mut self, target: GLenum, pname: GLenum) -> GlResult<Vec<u8>> {
        let func = "glGetProgramStringARB";
        self.compat_only(func)?;
        let kind = Self::arb_kind(target, func)?;
        if pname != PROGRAM_STRING_ARB {
            return Err(GlError::invalid_enum("glGetProgramStringARB: invalid pname"));
        }
        let name = self.arb_bound(kind);
        Ok(self.arb_with(kind, name, |o| source_bytes(&o.source)))
    }

    /// `glGetProgramivARB`.
    pub fn get_program_iv_arb(&mut self, target: GLenum, pname: GLenum) -> GlResult<Values> {
        let func = "glGetProgramivARB";
        self.compat_only(func)?;
        let kind = Self::arb_kind(target, func)?;
        let name = self.arb_bound(kind);
        let v = self.arb_with(kind, name, |o| program_param(o, kind, i64::from(name), pname, func))?;
        Ok(Values::new(&[Value::Int(v)]))
    }

    // -- EXT_direct_state_access: the commands on a named program object

    /// `arbNamed`: validates the target, creates the object on first use; returns the kind.
    pub(crate) fn arb_named(&mut self, func: &str, program: u32, target: GLenum) -> GlResult<ArbKind> {
        self.compat_only(func)?;
        let kind = Self::arb_kind(target, func)?;
        self.arb_touch(kind, program, func)?;
        Ok(kind)
    }

    /// `glNamedProgramStringEXT`.
    pub fn named_program_string(&mut self, program: u32, target: GLenum, format: GLenum, len: i32, bytes: &[u8]) -> GlResult<()> {
        let func = "glNamedProgramStringEXT";
        if format != GL_PROGRAM_FORMAT_ASCII_ARB && self.is_compat() {
            Self::arb_kind(target, func)?;
            return Err(GlError::invalid_enum(format!("{func}: invalid format")));
        }
        if len < 0 {
            return Err(GlError::invalid_value(format!("{func}: negative length")));
        }
        let kind = self.arb_named(func, program, target)?;
        self.load_program(program, kind, bytes, len as usize, "glProgramStringARB")
    }

    /// `glGetNamedProgramStringEXT`.
    pub fn get_named_program_string(&mut self, program: u32, target: GLenum, pname: GLenum) -> GlResult<Vec<u8>> {
        let func = "glGetNamedProgramStringEXT";
        let kind = self.arb_named(func, program, target)?;
        if pname != PROGRAM_STRING_ARB {
            return Err(GlError::invalid_enum(format!("{func}: invalid pname")));
        }
        Ok(self.arb_with(kind, program, |o| source_bytes(&o.source)))
    }

    /// `glGetNamedProgramivEXT` (GL_PROGRAM_BINDING answers the name bound to the target).
    pub fn get_named_program_iv(&mut self, program: u32, target: GLenum, pname: GLenum) -> GlResult<Values> {
        let func = "glGetNamedProgramivEXT";
        let kind = self.arb_named(func, program, target)?;
        let bound = i64::from(self.arb_bound(kind));
        let v = self.arb_with(kind, program, |o| program_param(o, kind, bound, pname, func))?;
        Ok(Values::new(&[Value::Int(v)]))
    }

    // -- draw-path accessors (the draw path, `arb_draw.rs`, compiles and binds these)

    /// The GLSL of the program bound to `kind` (`None`: no valid program).
    pub(crate) fn arb_current_glsl(&mut self, kind: ArbKind) -> Option<ArbGLSL> {
        let name = self.arb_bound(kind);
        self.arb_with(kind, name, |o| o.loaded.as_ref().map(|l| l.glsl.clone()))
    }

    /// The program bound to `kind` as `(loaded record, name)` (`None`: no valid program).
    pub(crate) fn arb_current_loaded(&mut self, kind: ArbKind) -> Option<(u32, ArbLoaded)> {
        let name = self.arb_bound(kind);
        self.arb_with(kind, name, |o| o.loaded.clone().map(|l| (o.name, l)))
    }

    /// `invalidProgramError`: drawing with an enabled assembly program that is not valid is INVALID_OPERATION
    /// (a GLSL program supplying the stage replaces it). The draw path and glBegin call it before drawing, and
    /// the `inside glBeginFragmentShaderATI` check (`ati_recording`) belongs to the same hook.
    pub(crate) fn arb_invalid_program_error(&mut self, func: &str) -> Option<GlError> {
        use gl_shader::translator::ShaderStage as S;
        if !self.is_compat() || self.programs.current_pipeline != 0 {
            return None;
        }
        let (mut glsl_vertex, mut glsl_fragment) = (false, false);
        let cur = self.programs.current_program;
        if cur != 0 {
            let share = self.share_ref();
            let t = share.lock();
            if let Some(ShaderOrProgram::Program(p)) = t.shaders_and_programs.get(cur) {
                if let Some(l) = &p.layout {
                    glsl_vertex = [S::Vertex, S::Geometry, S::TessEvaluation].iter().any(|s| l.stages.contains_key(s));
                    glsl_fragment = l.stages.contains_key(&S::Fragment);
                }
            }
        }
        for (kind, cap, glsl, what) in [
            (ArbKind::Vp, VERTEX_PROGRAM_ARB, glsl_vertex, "vertex"),
            (ArbKind::Fp, FRAGMENT_PROGRAM_ARB, glsl_fragment, "fragment"),
        ] {
            if !glsl && self.compat.ff.enabled(cap) && self.arb_current_glsl(kind).is_none() {
                return Some(GlError::invalid_operation(format!("{func}: the current {what} program is not valid")));
            }
        }
        None
    }
}

/// `programParam`: the `GL_PROGRAM_*` queries of a program object (`bound`: the name bound to the target).
fn program_param(o: &ArbProgramObject, kind: ArbKind, bound: i64, pname: GLenum, func: &str) -> GlResult<i64> {
    let c = o.loaded.as_ref().map(|l| &l.counts);
    let l = &ARB_LIMITS;
    let fp = kind == ArbKind::Fp;
    let n = |v: usize| v as i64;
    let cnt = |f: fn(&ArbCounts) -> usize| c.map_or(0, |c| n(f(c)));
    Ok(match pname {
        0x8627 => n(o.source.chars().count()),            // PROGRAM_LENGTH
        0x8876 => i64::from(GL_PROGRAM_FORMAT_ASCII_ARB), // PROGRAM_FORMAT
        0x8677 => bound,                                  // PROGRAM_BINDING
        0x88a0 | 0x88a2 => cnt(|c| c.instructions),       // (NATIVE_)INSTRUCTIONS
        0x88a1 | 0x88a3 => n(l.max_instructions),
        0x88a4 | 0x88a6 => cnt(|c| c.temps), // (NATIVE_)TEMPORARIES
        0x88a5 | 0x88a7 => n(l.max_temps),
        0x88a8 | 0x88aa => cnt(|c| c.params), // (NATIVE_)PARAMETERS
        0x88a9 | 0x88ab => n(l.max_params),
        0x88ac | 0x88ae => cnt(|c| c.attribs), // (NATIVE_)ATTRIBS
        0x88ad | 0x88af => {
            if fp {
                10
            } else {
                n(l.max_attribs)
            }
        }
        0x88b4 => n(l.max_local), // MAX_PROGRAM_LOCAL_PARAMETERS
        0x88b5 => n(l.max_env),   // MAX_PROGRAM_ENV_PARAMETERS
        0x88b6 => 1,              // PROGRAM_UNDER_NATIVE_LIMITS
        // Address registers exist in vertex programs (the fragment target answers 0).
        0x88b0 | 0x88b2 => cnt(|c| c.address),
        0x88b1 | 0x88b3 => {
            if fp {
                0
            } else {
                n(l.max_address)
            }
        }
        0x8805 | 0x8808 if fp => cnt(|c| c.alu),          // (NATIVE_)ALU_INSTRUCTIONS
        0x8806 | 0x8809 if fp => cnt(|c| c.tex),          // (NATIVE_)TEX_INSTRUCTIONS
        0x8807 | 0x880a if fp => cnt(|c| c.indirections), // (NATIVE_)TEX_INDIRECTIONS
        0x880b | 0x880c | 0x880e | 0x880f if fp => n(l.max_instructions),
        0x880d | 0x8810 if fp => n(l.max_tex_indirections),
        _ => return Err(GlError::invalid_enum(format!("{func}: invalid pname"))),
    })
}
