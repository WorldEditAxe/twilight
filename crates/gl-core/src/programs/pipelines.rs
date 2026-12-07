//! Program pipelines (separable programs).
//!
//! Ports `src/gl/programs/pipelines.ts`. Pipeline objects are containers: they live in the context
//! (`ProgramState::pipelines`), not in the share group, and refer to their programs by name (`0`: no program). The
//! implicit pipeline of EXT_separate_shader_objects (`binary.rs`) is [`ProgramState::ext_sso_pipeline`]; while it is
//! bound `ProgramState::current_pipeline` is [`EXT_SSO_PIPELINE`] (and GL_PROGRAM_PIPELINE_BINDING reports 0).
//!
//! For the draw path: [`ProgramState::current_pipeline_ref`] resolves the bound pipeline (either kind),
//! [`ProgramPipeline::stage`] the program of a stage, and [`Context::pipeline_execution_error`] /
//! [`sampler_unit_conflict`] answer the draw-time validity questions.

use gl_shader::linker::match_varyings;
use gl_shader::translator::{ShaderStage, TranslatedStage};
use indexmap::IndexMap;
use std::sync::Arc;

use super::{Program, ProgramState};
use crate::enums::*;
use crate::share::ShareTables;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `ProgramState::current_pipeline` while the implicit EXT_separate_shader_objects pipeline is bound.
pub const EXT_SSO_PIPELINE: u32 = u32::MAX;

/// A program pipeline object (TS `GLProgramPipeline`).
#[derive(Debug, Default)]
pub struct ProgramPipeline {
    /// 0 for the implicit EXT_separate_shader_objects pipeline.
    pub name: u32,
    /// Program of each stage (0: none), in the order the stages were first set (the TS object's key order, which the
    /// first reported sampler conflict depends on).
    pub stages: IndexMap<ShaderStage, u32>,
    /// `glActiveShaderProgram` (0: none).
    pub active_program: u32,
    pub info_log: String,
    pub validate_status: bool,
    /// A generated name becomes a pipeline object when first bound or used (GL 4.6 section 7.4).
    pub ever_bound: bool,
}

impl ProgramPipeline {
    pub fn new(name: u32) -> ProgramPipeline {
        ProgramPipeline { name, ..Default::default() }
    }

    /// The program (name) providing `stage`, 0 for none.
    pub fn stage(&self, stage: ShaderStage) -> u32 {
        self.stages.get(&stage).copied().unwrap_or(0)
    }

    /// The distinct programs of the pipeline (`Object.values(pp.stages)` as a set), in stage order.
    fn programs(&self) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for p in self.stages.values() {
            if *p != 0 && !out.contains(p) {
                out.push(*p);
            }
        }
        out
    }
}

impl ProgramState {
    /// The pipeline object `name` (0: none; [`EXT_SSO_PIPELINE`]: the implicit EXT pipeline once it exists).
    pub fn pipeline_ref(&self, name: u32) -> Option<&ProgramPipeline> {
        match name {
            0 => None,
            EXT_SSO_PIPELINE => self.ext_sso_pipeline.as_ref(),
            n => self.pipelines.get(n),
        }
    }

    /// The bound pipeline (TS `currentPipeline`), if any.
    pub fn current_pipeline_ref(&self) -> Option<&ProgramPipeline> {
        self.pipeline_ref(self.current_pipeline)
    }

    /// The implicit EXT_separate_shader_objects pipeline is bound.
    pub fn ext_sso_bound(&self) -> bool {
        self.current_pipeline == EXT_SSO_PIPELINE
    }
}

/// Stage bits of glUseProgramStages, in the order the TS checks them.
const STAGE_BITS: [(ShaderStage, GLenum); 6] = [
    (ShaderStage::Vertex, GL_VERTEX_SHADER_BIT),
    (ShaderStage::Fragment, GL_FRAGMENT_SHADER_BIT),
    (ShaderStage::Compute, GL_COMPUTE_SHADER_BIT),
    (ShaderStage::Geometry, GL_GEOMETRY_SHADER_BIT),
    (ShaderStage::TessControl, GL_TESS_CONTROL_SHADER_BIT),
    (ShaderStage::TessEvaluation, GL_TESS_EVALUATION_SHADER_BIT),
];

/// The translated `stage` of program `name` (when it is linked and has it).
fn program_stage<'a>(t: &'a ShareTables, name: u32, stage: ShaderStage) -> Option<&'a TranslatedStage> {
    let p = t.program_opt(name)?;
    p.layout.as_ref()?.stages.get(&stage).map(|s| &**s)
}

/// The stages of the programs whose interface the pipeline's last vertex-processing and fragment stages form
/// (TS: `pp.stages.geometry?.layout?.stages.geometry ?? tess_evaluation ... ?? vertex`).
fn interface_stages<'a>(t: &'a ShareTables, pp: &ProgramPipeline) -> (Option<&'a TranslatedStage>, Option<&'a TranslatedStage>) {
    let vs = program_stage(t, pp.stage(ShaderStage::Geometry), ShaderStage::Geometry)
        .or_else(|| program_stage(t, pp.stage(ShaderStage::TessEvaluation), ShaderStage::TessEvaluation))
        .or_else(|| program_stage(t, pp.stage(ShaderStage::Vertex), ShaderStage::Vertex));
    let fs = program_stage(t, pp.stage(ShaderStage::Fragment), ShaderStage::Fragment);
    (vs, fs)
}

/// The program of the pipeline's last vertex-processing stage (`pp.stages.geometry ?? tess_evaluation ?? vertex`).
fn producer_program(pp: &ProgramPipeline) -> u32 {
    [ShaderStage::Geometry, ShaderStage::TessEvaluation, ShaderStage::Vertex].iter().map(|s| pp.stage(*s)).find(|p| *p != 0).unwrap_or(0)
}

/// Active samplers of different types (texture target, shadow comparison and float / int / uint result) referring to
/// the same texture unit (GL 4.6 section 11.1.3.11): draws fail with GL_INVALID_OPERATION, validation fails. Samplers
/// of the same type may share a unit. `programs` are program names (0 and unknown names are skipped); TS
/// `samplerUnitConflict`.
pub(crate) fn sampler_unit_conflict(t: &ShareTables, programs: &[u32]) -> Option<String> {
    type Kind = (gl_shader::types::SamplerDim, bool, bool, bool, gl_shader::types::SampledKind);
    // The units seen so far: on the stack (a draw has a few samplers), then on the heap. The programs seen likewise (a
    // draw has at most six).
    let mut stack: [Option<(i64, Kind)>; 16] = [None; 16];
    let mut n = 0usize;
    let mut heap: Vec<(i64, Kind)> = Vec::new();
    let mut seen = [0u32; 8];
    let mut seen_n = 0usize;
    for name in programs {
        if *name == 0 || seen[..seen_n].contains(name) {
            continue;
        }
        if seen_n < seen.len() {
            seen[seen_n] = *name;
            seen_n += 1;
        }
        let Some(p) = t.program_opt(*name) else { continue };
        let Some(l) = p.layout.as_ref() else { continue };
        if l.samplers.is_empty() {
            continue;
        }
        let active = active_samplers(p);
        for &i in active.iter() {
            let s = &l.samplers[i];
            let ty = (s.ty.dim, s.ty.arrayed, s.ty.ms, s.ty.shadow, s.ty.s);
            match stack[..n].iter().flatten().chain(heap.iter()).find(|(u, _)| *u == s.unit).map(|(_, k)| *k) {
                Some(prev) if prev != ty => return Some(format!("samplers of different types refer to texture unit {}", s.unit)),
                Some(_) => {}
                None if n < stack.len() => {
                    stack[n] = Some((s.unit, ty));
                    n += 1;
                }
                None => heap.push((s.unit, ty)),
            }
        }
    }
    None
}

/// Indices of the samplers some stage of the program uses: their texture variable occurs in the stage body, in code that
/// `main` reaches (SuperTuxKart's degraded_ibl.frag includes a function it never calls, with a samplerCube at unit 0 beside
/// its sampler2D: real drivers drop that sampler, and refusing the draw left the race without ambient light). Cached per
/// link, TS `activeSamplerCache`.
fn active_samplers(p: &Program) -> Arc<[usize]> {
    if let Some((generation, v)) = &*p.active_samplers.borrow() {
        if *generation == p.link_generation {
            return v.clone();
        }
    }
    let Some(l) = p.layout.as_ref() else { return Arc::from([]) };
    let active: Arc<[usize]> = l
        .samplers
        .iter()
        .enumerate()
        .filter(|(_, s)| {
            let key = format!("uniform:{}", super::program_interface::root_name(&s.gl_name));
            s.vars.iter().any(|v| {
                l.stages.get(&v.stage).is_some_and(|st| {
                    st.body.contains(v.tex_var.as_str()) && st.reachable_uses.as_ref().is_none_or(|uses| uses.contains(&key))
                })
            })
        })
        .map(|(i, _)| i)
        .collect();
    *p.active_samplers.borrow_mut() = Some((p.link_generation, active.clone()));
    active
}

/// Why the program pipeline cannot be executed (GL 4.6 section 11.1.3.11), or `None`: a program active for some but
/// not all of the stages it was linked with, or no longer separable (relinked); a program active for two stages with
/// another program for a stage between them; tessellation or geometry without a vertex shader. Draws then fail with
/// GL_INVALID_OPERATION and validation fails (TS `pipelineExecutionError`).
pub(crate) fn pipeline_execution_error(t: &ShareTables, pp: &ProgramPipeline, ext_sso: bool, native_es: bool) -> Option<String> {
    const ORDER: [ShaderStage; 5] =
        [ShaderStage::Vertex, ShaderStage::TessControl, ShaderStage::TessEvaluation, ShaderStage::Geometry, ShaderStage::Fragment];
    let all: Vec<u32> = pp.stages.values().copied().collect();
    // EXT_separate_shader_objects: glUseShaderProgramEXT binds any linked program for any of its stages.
    if ext_sso {
        return sampler_unit_conflict(t, &all);
    }
    for name in pp.programs() {
        let Some(p) = t.program_opt(name) else { continue };
        if !p.separable_linked {
            return Some(format!("program {name} is not separable (relinked since it was attached)"));
        }
        if let Some(l) = &p.layout {
            for s in l.stages.keys() {
                if *s != ShaderStage::Compute && pp.stage(*s) != name {
                    return Some(format!("program {name} is active for some but not all of its {} stages", s.as_str()));
                }
            }
        }
    }
    for i in 0..ORDER.len() {
        let a = pp.stage(ORDER[i]);
        if a == 0 {
            continue;
        }
        for j in i + 2..ORDER.len() {
            if pp.stage(ORDER[j]) != a {
                continue;
            }
            for k in i + 1..j {
                let b = pp.stage(ORDER[k]);
                if b != 0 && b != a {
                    return Some(format!("program {b} is active for a stage between two stages of program {a}"));
                }
            }
        }
    }
    let has = |s: ShaderStage| pp.stage(s) != 0;
    if (has(ShaderStage::TessControl) || has(ShaderStage::TessEvaluation) || has(ShaderStage::Geometry)) && !has(ShaderStage::Vertex) {
        return Some("tessellation or geometry shaders are active without a vertex shader".to_string());
    }
    if native_es {
        // OpenGL ES 3.2 section 11.1.3.11: the interfaces between the programs of a pipeline match (draws fail otherwise).
        let (vs, fs) = interface_stages(t, pp);
        if let (Some(vs), Some(fs)) = (vs, fs) {
            if pp.stage(ShaderStage::Fragment) != producer_program(pp) {
                if let Err(e) = match_varyings(vs, fs, false, true) {
                    return Some(e.message);
                }
            }
        }
    }
    sampler_unit_conflict(t, &all)
}

/// TS `glValidateProgramPipeline` on the locked tables: (validate status, info log).
fn validate_pipeline(t: &ShareTables, pp: &ProgramPipeline, ext_sso: bool, native_es: bool) -> (bool, String) {
    if pp.stages.values().all(|p| *p == 0) {
        return (false, "the pipeline has no program objects\n".to_string());
    }
    if let Some(invalid) = pipeline_execution_error(t, pp, ext_sso, native_es) {
        return (false, format!("{invalid}\n"));
    }
    // The fragment inputs are fed by the last vertex-processing stage.
    let (vs, fs) = interface_stages(t, pp);
    if pp.stage(ShaderStage::TessControl) != 0 && pp.stage(ShaderStage::TessEvaluation) == 0 {
        return (false, "a tessellation control stage requires a tessellation evaluation stage\n".to_string());
    }
    // Mismatched interfaces between programs fail validation in OpenGL ES only (desktop GL: undefined values).
    if let (Some(vs), Some(fs), true) = (vs, fs, native_es) {
        let producer = producer_program(pp);
        if let Err(e) = match_varyings(vs, fs, false, native_es && producer != pp.stage(ShaderStage::Fragment)) {
            return (false, format!("{}\n", e.message));
        }
    }
    (true, String::new())
}

impl Context {
    /// Transform feedback active and not paused (GL 4.6 §13.2.2: program and pipeline changes are errors; TS
    /// `xfbUnpaused`).
    pub(crate) fn xfb_unpaused_hook(&self) -> bool {
        self.xfb_unpaused()
    }

    fn native_es(&self) -> bool {
        self.is_native_es()
    }

    /// `glGenProgramPipelines`.
    pub fn gen_program_pipelines(&mut self, n: i32) -> GlResult<Vec<u32>> {
        if n < 0 {
            return Err(GlError::invalid_value("glGenProgramPipelines: n < 0"));
        }
        let names = self.programs.pipelines.gen_names(n as usize);
        for name in &names {
            self.programs.pipelines.insert(*name, ProgramPipeline::new(*name));
        }
        Ok(names)
    }

    /// `glCreateProgramPipelines`.
    pub fn create_program_pipelines(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let names = self.gen_program_pipelines(n)?;
        for name in &names {
            if let Some(pp) = self.programs.pipelines.get_mut(*name) {
                pp.ever_bound = true;
            }
        }
        Ok(names)
    }

    /// Some pipeline of this context (the implicit EXT one included) has `program` for a stage.
    pub(crate) fn pipelines_use(&self, program: u32) -> bool {
        self.programs.pipelines.iter().any(|(_, pp)| pp.stages.values().any(|&p| p == program))
            || self.programs.ext_sso_pipeline.as_ref().is_some_and(|pp| pp.stages.values().any(|&p| p == program))
    }

    /// A pipeline let go of `programs`: those deleted meanwhile and used by nobody else die now.
    pub(crate) fn release_pipeline_programs(&mut self, programs: &[u32]) {
        for &name in programs {
            if name == 0 || self.programs.current_program == name || self.pipelines_use(name) {
                continue;
            }
            let share = self.share_ref();
            let mut t = share.lock();
            if t.program_opt(name).is_some_and(|p| p.delete_pending && p.use_count == 0) {
                t.destroy_program(name);
            }
        }
    }

    /// `glDeleteProgramPipelines`.
    pub fn delete_program_pipelines(&mut self, n: i32, names: &[u32]) -> GlResult<()> {
        if n < 0 {
            return Err(GlError::invalid_value("glDeleteProgramPipelines: n < 0"));
        }
        for name in names.iter().take(n as usize) {
            if *name == 0 {
                continue;
            }
            if self.programs.pipelines.is_object(*name) && self.programs.current_pipeline == *name {
                self.programs.current_pipeline = 0;
            }
            let held: Vec<u32> = self.programs.pipelines.get(*name).map(|pp| pp.stages.values().copied().collect()).unwrap_or_default();
            self.programs.pipelines.remove(*name);
            self.release_pipeline_programs(&held);
        }
        Ok(())
    }

    /// `glIsProgramPipeline`.
    pub fn is_program_pipeline(&self, name: u32) -> bool {
        self.programs.pipelines.get(name).is_some_and(|p| p.ever_bound)
    }

    /// `glBindProgramPipeline`.
    pub fn bind_program_pipeline(&mut self, pipeline: u32) -> GlResult<()> {
        if self.xfb_unpaused_hook() {
            return Err(GlError::invalid_operation("glBindProgramPipeline: transform feedback is active and not paused"));
        }
        self.programs.subroutine_sel.clear();
        if pipeline == 0 {
            self.programs.current_pipeline = 0;
            return Ok(());
        }
        let Some(pp) = self.programs.pipelines.get_mut(pipeline) else {
            return Err(GlError::invalid_operation("glBindProgramPipeline: invalid pipeline"));
        };
        pp.ever_bound = true;
        self.programs.current_pipeline = pipeline;
        Ok(())
    }

    /// `glUseProgramStages`.
    pub fn use_program_stages(&mut self, pipeline: u32, stages: u32, program: u32) -> GlResult<()> {
        const FN: &str = "glUseProgramStages";
        let Some(pp) = self.programs.pipelines.get_mut(pipeline) else {
            return Err(GlError::invalid_operation(format!("{FN}: invalid pipeline")));
        };
        // A generated pipeline name becomes a pipeline object when first used (GL 4.6 section 7.4).
        pp.ever_bound = true;
        if stages != 0xffff_ffff && (stages & !0x3f) != 0 {
            return Err(GlError::invalid_value(format!("{FN}: invalid stage bits")));
        }
        let is_current = self.programs.current_pipeline == pipeline;
        if is_current && self.xfb_unpaused_hook() {
            return Err(GlError::invalid_operation(format!("{FN}: the current pipeline is in use by active transform feedback")));
        }
        // The stages the program has (when one is given).
        let mut has_stage = [false; 6];
        if program != 0 {
            let share = self.share_ref();
            let t = share.lock();
            let p = t.program(program, FN)?;
            if !p.separable_linked || !p.link_status {
                return Err(GlError::invalid_operation(format!("{FN}: program must be linked and separable")));
            }
            for (i, (s, _)) in STAGE_BITS.iter().enumerate() {
                has_stage[i] = p.layout.as_ref().is_some_and(|l| l.stages.contains_key(s));
            }
        }
        let pp = self.programs.pipelines.get_mut(pipeline).expect("checked above");
        let mut replaced: Vec<u32> = Vec::new();
        for (i, (stage, bit)) in STAGE_BITS.iter().enumerate() {
            if stages & bit != 0 {
                if let Some(old) = pp.stages.insert(*stage, if program != 0 && has_stage[i] { program } else { 0 }) {
                    replaced.push(old);
                }
                if is_current {
                    self.programs.subroutine_sel.remove(stage);
                }
            }
        }
        self.release_pipeline_programs(&replaced);
        Ok(())
    }

    /// `glActiveShaderProgram`.
    pub fn active_shader_program(&mut self, pipeline: u32, program: u32) -> GlResult<()> {
        const FN: &str = "glActiveShaderProgram";
        let Some(pp) = self.programs.pipelines.get_mut(pipeline) else {
            return Err(GlError::invalid_operation(format!("{FN}: invalid pipeline")));
        };
        pp.ever_bound = true;
        if program != 0 {
            let share = self.share_ref();
            let t = share.lock();
            let p = t.program(program, FN)?;
            if !p.link_status {
                return Err(GlError::invalid_operation(format!("{FN}: program is not linked")));
            }
        }
        let pp = self.programs.pipelines.get_mut(pipeline).expect("checked above");
        pp.active_program = program;
        Ok(())
    }

    /// `glGetProgramPipelineiv`.
    pub fn get_program_pipeline_iv(&mut self, pipeline: u32, pname: GLenum) -> GlResult<i32> {
        const FN: &str = "glGetProgramPipelineiv";
        let Some(pp) = self.programs.pipelines.get_mut(pipeline) else {
            return Err(GlError::invalid_operation(format!("{FN}: invalid pipeline")));
        };
        pp.ever_bound = true;
        let stage = |s: ShaderStage| Ok(pp.stage(s) as i32);
        match pname {
            GL_ACTIVE_PROGRAM => Ok(pp.active_program as i32),
            GL_VERTEX_SHADER => stage(ShaderStage::Vertex),
            GL_FRAGMENT_SHADER => stage(ShaderStage::Fragment),
            GL_COMPUTE_SHADER => stage(ShaderStage::Compute),
            GL_GEOMETRY_SHADER => stage(ShaderStage::Geometry),
            GL_TESS_CONTROL_SHADER => stage(ShaderStage::TessControl),
            GL_TESS_EVALUATION_SHADER => stage(ShaderStage::TessEvaluation),
            GL_VALIDATE_STATUS => Ok(i32::from(pp.validate_status)),
            GL_INFO_LOG_LENGTH => Ok(if pp.info_log.is_empty() { 0 } else { pp.info_log.len() as i32 + 1 }),
            _ => Err(GlError::invalid_enum(format!("{FN}: invalid pname"))),
        }
    }

    /// `glValidateProgramPipeline`.
    pub fn validate_program_pipeline(&mut self, pipeline: u32) -> GlResult<()> {
        let native_es = self.native_es();
        let Some(pp) = self.programs.pipelines.get_mut(pipeline) else {
            return Err(GlError::invalid_operation("glValidateProgramPipeline: invalid pipeline"));
        };
        pp.ever_bound = true;
        let share = self.share_ref();
        let t = share.lock();
        let pp = self.programs.pipelines.get(pipeline).expect("checked above");
        let (status, log) = validate_pipeline(&t, pp, false, native_es);
        drop(t);
        let pp = self.programs.pipelines.get_mut(pipeline).expect("checked above");
        pp.validate_status = status;
        pp.info_log = log;
        Ok(())
    }

    /// `glGetProgramPipelineInfoLog`.
    pub fn get_program_pipeline_info_log(&mut self, pipeline: u32) -> GlResult<String> {
        match self.programs.pipelines.get(pipeline) {
            Some(pp) => Ok(pp.info_log.clone()),
            None => Err(GlError::invalid_value("glGetProgramPipelineInfoLog: invalid pipeline")),
        }
    }

    /// TS `pipelineExecutionError` for the pipeline `name` (a pipeline object or [`EXT_SSO_PIPELINE`]) on the locked
    /// tables `t` (the draw path holds the lock).
    pub(crate) fn pipeline_execution_error(&self, t: &ShareTables, name: u32) -> Option<String> {
        let pp = self.programs.pipeline_ref(name)?;
        pipeline_execution_error(t, pp, name == EXT_SSO_PIPELINE, self.native_es())
    }
}
