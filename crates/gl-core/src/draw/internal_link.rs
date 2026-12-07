//! Linking internal programs (port of `internalProgram` / `setU` of `src/gl/compat/internal-draw.ts` and of
//! `buildFFProgram` of `src/gl/compat/ff-programs.ts`): programs the engine builds from GLSL sources or from
//! already translated stages, stored in the share group's program table under names of the internal range
//! (see `internal.rs`), invisible to the application.
//!
//! Compilation runs on the calling thread, like `glCompileShader` (`programs/shaders.rs`): the callers (the draw
//! path, `glProgramStringARB`) run on the application's thread.

use std::collections::HashMap;
use std::rc::Rc;

use gl_shader::linker::{link_program, LinkOptions, StageMap};
use gl_shader::translator::{compile_glsl, ShaderStage, TranslatedStage};

use crate::programs::uniforms::{set_uniform_in, UniformValues};
use crate::programs::Locked;
use crate::Context;

/// Per-context cache of internal programs built from sources, by key (TS `internalPrograms`).
#[derive(Default)]
pub struct InternalPrograms {
    pub(crate) by_key: HashMap<String, u32>,
}

impl Context {
    /// Compiles GLSL `source` for `stage` with the context's GLSL options (the compatibility built-ins in a
    /// compatibility context). `Err`: the compile log.
    pub(crate) fn compile_internal_stage(&mut self, stage: ShaderStage, source: &str) -> Result<TranslatedStage, String> {
        let settings = self.glsl_options();
        let r = compile_glsl(source, stage, &settings.options(None));
        match r.stage {
            Some(st) if r.ok => Ok(st),
            _ => Err(r.log),
        }
    }

    /// Links already translated stages as an internal program and returns its name (TS `buildFFProgram` after the
    /// compile): `separable` programs may lack their neighbouring stages (a single generated stage). `Err`: the
    /// link message.
    pub fn internal_program_from_stages(&mut self, label: &str, stages: StageMap, separable: bool) -> Result<u32, String> {
        let opts = LinkOptions {
            max_vertex_attribs: Some(crate::limits::MAX_VERTEX_ATTRIBS),
            separable,
            allow_empty: self.is_compat(),
            ..Default::default()
        };
        let layout = link_program(&stages, &opts).map_err(|e| e.message)?;
        let name = self.create_internal_program().map_err(|e| e.message.to_string())?;
        let share = self.share_ref();
        let mut t = share.lock();
        let Some(p) = t.program_opt_mut(name) else { return Err(format!("{label}: internal program table error")) };
        p.separable = separable;
        p.separable_linked = separable;
        p.uniform_data = vec![0u8; layout.default_block_size.max(0) as usize];
        p.sampler_records = None;
        for init in &layout.default_init {
            let off = init.offset.max(0) as usize;
            if off < p.uniform_data.len() {
                let n = init.data.len().min(p.uniform_data.len() - off);
                p.uniform_data[off..off + n].copy_from_slice(&init.data[..n]);
            }
        }
        p.uniform_version += 1;
        p.ubo_bindings = layout.uniform_blocks.iter().map(|b| b.binding).collect();
        p.ssbo_bindings = layout.storage_blocks.iter().map(|b| b.binding).collect();
        let mut names = HashMap::new();
        for u in &layout.uniforms {
            if u.block_index >= 0 || u.location < 0 {
                continue;
            }
            if let Some(base) = u.name.strip_suffix("[0]") {
                names.insert(base.to_string(), u.location);
                for i in 0..u.size {
                    names.insert(format!("{base}[{i}]"), u.location + i);
                }
            } else {
                names.insert(u.name.clone(), u.location);
            }
        }
        p.uniform_location_names = names;
        p.link_status = true;
        p.link_generation = 1;
        p.linked_stages = Locked::new(stages);
        p.layout = Some(Locked::new(Rc::new(layout)));
        Ok(name)
    }

    /// Compiles one generated stage and links it as a separable internal program (TS `buildFFProgram`); `None` on
    /// failure (which is a bug: the message is logged through `warn`).
    pub(crate) fn build_internal_stage_program(&mut self, stage: ShaderStage, source: &str, label: &str) -> Option<u32> {
        let st = match self.compile_internal_stage(stage, source) {
            Ok(s) => s,
            Err(log) => {
                self.warn(&format!("{label} {} shader failed to compile: {log}", stage.as_str()));
                return None;
            }
        };
        let mut stages = StageMap::default();
        stages.insert(stage, Rc::new(st));
        match self.internal_program_from_stages(label, stages, true) {
            Ok(p) => Some(p),
            Err(e) => {
                self.warn(&format!("{label} {} shader failed to link: {e}", stage.as_str()));
                None
            }
        }
    }

    /// An internal program from GLSL sources (vertex + fragment), cached per context by `key` (TS
    /// `internalProgram`). `samplers`: sampler uniforms and the texture units they read. `Err`: the compile / link
    /// log.
    pub fn internal_program(&mut self, key: &str, vs: &str, fs: &str, samplers: &[(&str, i32)]) -> Result<u32, String> {
        if let Some(&p) = self.compat.ffdraw.programs.by_key.get(key) {
            return Ok(p);
        }
        // One linking path: the GL compile / link of `internal.rs` (phase 4).
        let p = self
            .create_internal_program_from_sources(&[(crate::enums::GL_VERTEX_SHADER, vs), (crate::enums::GL_FRAGMENT_SHADER, fs)])
            .map_err(|l| format!("internal {key} program: {l}"))?;
        for (name, unit) in samplers {
            self.set_internal_uniform(p, name, UniformValues::I32(&[*unit]));
        }
        self.compat.ffdraw.programs.by_key.insert(key.to_string(), p);
        Ok(p)
    }

    /// TS `setU`: sets the default block uniform `name` (`x[i]` addresses an array element) of an internal
    /// program; unknown names are ignored (the compiler removed an unused uniform).
    pub fn set_internal_uniform(&mut self, prog: u32, name: &str, values: UniformValues) {
        let share = self.share_ref();
        let mut t = share.lock();
        let loc = match t.program_opt(prog).and_then(|p| p.uniform_location_names.get(name).copied()) {
            Some(l) if (0..=i64::from(i32::MAX)).contains(&l) => l as i32,
            _ => return,
        };
        let comps = values.len().clamp(1, 4);
        let _ = set_uniform_in(&mut t, prog, loc, 1, values, comps, "internal");
    }

    /// `set_internal_uniform` of floats.
    pub fn set_internal_uniform_f(&mut self, prog: u32, name: &str, values: &[f32]) {
        self.set_internal_uniform(prog, name, UniformValues::F32(values));
    }

    /// `set_internal_uniform` of an array: `count` elements of `comps` floats each, taken from `values`.
    pub fn set_internal_uniform_array(&mut self, prog: u32, name: &str, values: &[f32], count: usize, comps: usize) {
        let share = self.share_ref();
        let mut t = share.lock();
        let loc = match t.program_opt(prog).and_then(|p| p.uniform_location_names.get(name).copied()) {
            Some(l) if (0..=i64::from(i32::MAX)).contains(&l) => l as i32,
            _ => return,
        };
        let _ = set_uniform_in(&mut t, prog, loc, count as i32, UniformValues::F32(values), comps, "internal");
    }

    /// `set_internal_uniform` of integers.
    pub fn set_internal_uniform_i(&mut self, prog: u32, name: &str, values: &[i32]) {
        self.set_internal_uniform(prog, name, UniformValues::I32(values));
    }
}
