//! ARB_vertex_program / ARB_fragment_program / ATI_fragment_shader in the draw path (port of the "Use in draws" and
//! ATI program parts of `src/gl/context-arbprog.ts`): the internal GPU programs of loaded ARB programs (and their
//! SHADOW variants), the ATI shader programs, the parameter uniforms (environment and local parameters, program
//! matrices, ATI constants), and the draw-time validity checks.
//!
//! Plugged in by `ff_draw.rs` (`ff_draw_prepare`, `uniform_slot_pre`) and `draw/draw.rs` (`arb_draw_checks`).

use std::collections::{BTreeSet, HashMap, HashSet};

use gl_shader::arbprogram::{
    arb_program_to_glsl, ati_shader_to_glsl, parse_arb_program, ArbGLSLOptions, ArbKind, AtiGLSLOptions, AtiShader, AtiTarget, ParseOptions, TexTarget,
    ARB_LIMITS,
};
use gl_shader::linker::ProgramLayout;
use gl_shader::translator::ShaderStage;

use super::arb_program::{kind_index, FRAGMENT_PROGRAM_ARB, VERTEX_PROGRAM_ARB};
use super::ff_draw::ArbInternal;
use crate::enums::*;
use crate::ff::math::{invert, transpose};
use crate::share::ShareTables;
use crate::textures::TexRef;
use crate::{Context, GlError, GlResult};

/// `GL_FRAGMENT_SHADER_ATI`.
pub const FRAGMENT_SHADER_ATI: u32 = 0x8920;

/// One value written into an `_arb_*` / `_ati_*` uniform array.
enum Vals {
    V4([f32; 4]),
    M([f32; 16]),
}

/// TS `write` of `uniformSlot`: fills up to `count` elements of the uniform array `name` of the default block
/// from `fill`.
fn write_array(layout: &ProgramLayout, data: &mut [u8], name: &str, count: usize, fill: &dyn Fn(usize) -> Vals) {
    let alt = format!("{name}[0]");
    let Some(u) = layout.uniforms.iter().find(|x| x.name == name || x.name == alt) else { return };
    let n = (u.size.max(0) as usize).min(count);
    let mut put = |off: i64, v: f32| {
        if let Ok(o) = usize::try_from(off) {
            if let Some(d) = data.get_mut(o..o + 4) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
    };
    for i in 0..n {
        let base = u.offset + (i as i64) * u.array_stride;
        match fill(i) {
            Vals::M(m) => {
                for c in 0..4i64 {
                    for r in 0..4i64 {
                        put(base + c * u.matrix_stride + r * 4, m[(c * 4 + r) as usize]);
                    }
                }
            }
            // (Bit-exact: NaN payloads included.)
            Vals::V4(v) => {
                for (c, x) in v.iter().enumerate() {
                    put(base + (c as i64) * 4, *x);
                }
            }
        }
    }
}

fn vec4_of(src: &[f32], i: usize) -> Vals {
    let mut v = [0f32; 4];
    for (k, x) in v.iter_mut().enumerate() {
        *x = src.get(i * 4 + k).copied().unwrap_or(0.0);
    }
    Vals::V4(v)
}

fn stage_of(kind: ArbKind) -> ShaderStage {
    match kind {
        ArbKind::Vp => ShaderStage::Vertex,
        ArbKind::Fp => ShaderStage::Fragment,
    }
}

impl Context {
    /// Builds the internal program of an ARB program of `kind` (object `obj`; 0: the default object) from its GLSL
    /// and registers its parameter needs; `None` when it cannot be built.
    pub(crate) fn arb_build_program(&mut self, obj: u32, kind: ArbKind, glsl: &str) -> Option<u32> {
        let label = format!("ARB {} program {obj}", if kind == ArbKind::Vp { "vertex" } else { "fragment" });
        let p = self.build_internal_stage_program(stage_of(kind), glsl, &label)?;
        self.compat.ffdraw.arb_info.insert(p, ArbInternal { vertex: kind == ArbKind::Vp, obj: Some(obj), ati: None });
        Some(p)
    }

    /// The internal program of the program bound to `kind` (TS `arbCurrent(kind).program`); `None`: no valid program.
    pub(crate) fn arb_current_program(&mut self, kind: ArbKind) -> Option<u32> {
        let name = self.arb_bound(kind);
        let p = self.arb_with(kind, name, |o| o.program)?;
        // (A program another context built is registered here as well.)
        self.compat.ffdraw.arb_info.entry(p).or_insert(ArbInternal { vertex: kind == ArbKind::Vp, obj: Some(name), ati: None });
        Some(p)
    }

    /// The enabled, valid ARB vertex program as an internal program (TS `arbVertexProgram`), else `None`.
    pub(crate) fn arb_vertex_program(&mut self) -> Option<u32> {
        if !self.is_compat() || !self.compat.ff.enabled(VERTEX_PROGRAM_ARB) {
            return None;
        }
        self.arb_current_program(ArbKind::Vp)
    }

    /// The enabled, valid ARB fragment program or ATI fragment shader as an internal program (TS
    /// `arbFragmentProgram`), else `None`.
    pub(crate) fn arb_fragment_program(&mut self) -> Option<u32> {
        if !self.is_compat() {
            return None;
        }
        if self.compat.ff.enabled(FRAGMENT_PROGRAM_ARB) {
            return self.fragment_program_variant();
        }
        if self.compat.ff.enabled(FRAGMENT_SHADER_ATI) {
            return self.ati_program();
        }
        None
    }

    /// Whether an enabled ARB vertex program is valid and supplies vertex processing (TS `rasterPosVertexProgram`
    /// without the check for a GLSL vertex stage, which the caller makes).
    pub(crate) fn arb_vertex_program_valid(&mut self) -> bool {
        self.arb_vertex_program().is_some()
    }

    /// The fragment program, compiled for SHADOW targets whose bound texture has no depth (sampled without
    /// comparison) (TS `fragmentProgramVariant`).
    pub(crate) fn fragment_program_variant(&mut self) -> Option<u32> {
        let name = self.arb_bound(ArbKind::Fp);
        let base = self.arb_current_program(ArbKind::Fp)?;
        let (units, source) = self.arb_with(ArbKind::Fp, name, |o| (o.loaded.as_ref().map(|l| l.tex_units.clone()), o.source.clone()));
        let Some(units) = units else { return Some(base) };
        let mut plain: BTreeSet<usize> = BTreeSet::new();
        for (unit, target) in units {
            if !target.is_shadow() {
                continue;
            }
            let gt = match target {
                TexTarget::Shadow1D => GL_TEXTURE_1D,
                TexTarget::Shadow2D => GL_TEXTURE_2D,
                _ => GL_TEXTURE_RECTANGLE,
            };
            let is_plain = self
                .with_texture(TexRef::Unit(unit, gt), "ARB fragment program", |_, tex| {
                    Ok(tex.level_info(0).is_some() && !tex.format.as_ref().is_some_and(|f| f.depth))
                })
                .unwrap_or(false);
            if is_plain {
                plain.insert(unit);
            }
        }
        if plain.is_empty() {
            return Some(base);
        }
        let key = plain.iter().map(|u| u.to_string()).collect::<Vec<_>>().join(",");
        if let Some(p) = self.arb_with(ArbKind::Fp, name, |o| o.variants.iter().find(|(k, _)| *k == key).map(|(_, p)| *p)) {
            return p;
        }
        let parsed = parse_arb_program(&source, ArbKind::Fp, &ParseOptions { shadow: true, nv: true }).ok();
        let glsl = parsed.and_then(|pp| {
            let set: HashSet<usize> = plain.iter().copied().collect();
            arb_program_to_glsl(&pp, &ArbGLSLOptions { plain_shadow_units: Some(set) }).ok()
        });
        let p = glsl.and_then(|g| self.arb_build_program(name, ArbKind::Fp, &g.source));
        self.arb_with(ArbKind::Fp, name, |o| o.variants.push((key, p)));
        p
    }

    /// The texture target of the texture unit `unit` sampled by an ATI shader: the enabled target of highest
    /// priority with a complete texture (`None`: no usable texture).
    fn ati_unit_target(&mut self, unit: usize) -> Option<AtiTarget> {
        let u = self.compat.ff.tex_units.get(unit)?.clone();
        let sampler = match self.textures.sampler_name(unit) {
            0 => None,
            n => self.sampler_params(n),
        };
        let order = [
            (GL_TEXTURE_CUBE_MAP, AtiTarget::Cube),
            (GL_TEXTURE_3D, AtiTarget::T3D),
            (GL_TEXTURE_RECTANGLE, AtiTarget::Rect),
            (GL_TEXTURE_2D, AtiTarget::T2D),
            (GL_TEXTURE_1D, AtiTarget::T1D),
        ];
        for (cap, target) in order {
            if !u.target_enabled(cap) {
                continue;
            }
            let complete = self
                .with_texture(TexRef::Unit(unit, cap), "ATI fragment shader", |_, tex| {
                    Ok(tex.is_complete_with_sampler(sampler.as_ref()))
                })
                .unwrap_or(false);
            return complete.then_some(target);
        }
        None
    }

    /// The valid ATI fragment shader as an internal program (TS `atiProgram`), else `None`.
    pub(crate) fn ati_program(&mut self) -> Option<u32> {
        let s: AtiShader = self.ati_current();
        if !s.valid {
            return None;
        }
        // The texture target of each sampled unit.
        let mut targets: Vec<(i64, Option<AtiTarget>)> = Vec::new();
        for pass in &s.passes {
            for t in &pass.tex {
                if !t.sample || targets.iter().any(|(d, _)| *d == t.dst) {
                    continue;
                }
                let target = usize::try_from(t.dst).ok().and_then(|u| self.ati_unit_target(u));
                targets.push((t.dst, target));
            }
        }
        let fog = if self.compat.ff.enabled(GL_FOG) { i64::from(self.compat.ff.fog.mode) } else { 0 };
        let key = format!("{}|{targets:?}|{fog}", s.version);
        let id = s.name.max(0) as u32;
        if let Some((k, p)) = self.compat.ffdraw.ati_programs.get(&id) {
            if *k == key {
                return *p;
            }
        }
        let opts = AtiGLSLOptions { targets: targets.iter().copied().collect::<HashMap<_, _>>(), fog };
        let glsl = ati_shader_to_glsl(&s, &opts);
        let label = format!("ATI fragment shader {}", s.name);
        let prog = self.build_internal_stage_program(ShaderStage::Fragment, &glsl, &label);
        if let Some(p) = prog {
            self.compat.ffdraw.arb_info.insert(p, ArbInternal { vertex: false, obj: None, ati: Some(id) });
        }
        self.compat.ffdraw.ati_programs.insert(id, (key, prog));
        prog
    }

    /// The checks of the ARB program `draw` override (TS `draw`), before the compatibility override: an open
    /// ATI_fragment_shader definition, then an enabled ARB program that is not valid.
    pub(crate) fn arb_draw_checks(&mut self, func: &str, internal: bool) -> GlResult<()> {
        if !self.is_compat() {
            return Ok(());
        }
        if self.ati_recording() {
            return Err(GlError::invalid_operation(format!("{func}: inside glBeginFragmentShaderATI / glEndFragmentShaderATI")));
        }
        if !internal {
            if let Some(e) = self.arb_invalid_program_error(func) {
                return Err(e);
            }
        }
        Ok(())
    }

    /// TS `uniformSlot` of the ARB / ATI program: fills the parameters of an ARB / ATI internal program before its
    /// uniforms are uploaded. `t`: the share group's tables, locked by the caller.
    pub(crate) fn write_arb_parameters(&mut self, t: &mut ShareTables, prog: u32) {
        let Some(info) = self.compat.ffdraw.arb_info.get(&prog).cloned() else { return };
        let serial = self.compat.ffdraw.serial;
        let kind = if info.vertex { ArbKind::Vp } else { ArbKind::Fp };
        let ff_version = self.compat.ff.version;
        // The parameter source and its version.
        let (key, local, ati): (String, Vec<f32>, Option<AtiShader>) = if let Some(id) = info.ati {
            let s = t.ati_shaders.get(&id).cloned().or_else(|| self.compat.arb.ati.default.clone());
            let Some(s) = s else { return };
            (format!("{serial}:{}", s.version), Vec::new(), Some(s))
        } else {
            let obj = info.obj.unwrap_or(0);
            let (lv, local) = match t.arb_programs.get(&obj).filter(|_| obj != 0) {
                Some(o) => (o.local_version, o.local.clone()),
                None => match self.compat.arb.defaults[kind_index(kind)].as_ref() {
                    Some(o) => (o.local_version, o.local.clone()),
                    None => (1, Vec::new()),
                },
            };
            (format!("{serial}:{}:{lv}:{ff_version}", self.compat.arb.env_version[kind_index(kind)]), local, None)
        };
        let Some(p) = t.program_opt_mut(prog) else { return };
        let Some(layout) = p.layout.as_ref().map(|l| std::rc::Rc::clone(l)) else { return };
        let key = format!("{key}:{}", p.link_generation);
        if p.arb_version == key {
            return;
        }
        p.arb_version = key;
        if let Some(s) = ati {
            let g = self.compat.arb.ati.global_constants;
            write_array(&layout, &mut p.uniform_data, "_ati_const", 8, &|i| {
                let c = s.constant(i, &g);
                let mut v = [0f32; 4];
                for (k, x) in v.iter_mut().enumerate() {
                    *x = c.get(k).copied().unwrap_or(0.0) as f32;
                }
                Vals::V4(v)
            });
        } else {
            let env = &self.compat.arb.env[kind_index(kind)];
            write_array(&layout, &mut p.uniform_data, "_arb_env", ARB_LIMITS.max_env, &|i| vec4_of(env, i));
            write_array(&layout, &mut p.uniform_data, "_arb_local", ARB_LIMITS.max_local, &|i| vec4_of(&local, i));
            let pm = &self.compat.ff.program_matrices;
            write_array(&layout, &mut p.uniform_data, "_arb_progmat", pm.len() * 4, &|i| {
                let m = pm[i >> 2].top();
                let r = match i & 3 {
                    0 => *m,
                    1 => invert(m),
                    2 => transpose(m),
                    _ => transpose(&invert(m)),
                };
                let mut f = [0f32; 16];
                for (k, x) in f.iter_mut().enumerate() {
                    *x = r[k] as f32;
                }
                Vals::M(f)
            });
        }
        p.uniform_version += 1;
    }
}
