//! ARB_shader_subroutine: subroutine queries, subroutine uniform selections and what the draw path reads.
//!
//! Ports `src/gl/programs/subroutines.ts` and the helpers of `src/gl/subroutines.ts` (stage enums, reflection
//! lookups, the default selection). The selection state is per context ([`ProgramState::subroutine_sel`]) and is
//! copied into the `_w_sub` table of the default uniform block at draw time ([`ProgramState::update_subroutine_states`]).
//!
//! For the draw path (module / uniform building) the entry points are [`ProgramState::stage_selection`] (the selection
//! words of a stage) and [`ProgramState::update_subroutine_states`] (copy them into a program's uniform data); both
//! take the already locked share tables. [`Context::stage_selection`] / [`Context::update_subroutine_states`] lock
//! themselves.

use gl_shader::translator::stage_types::{SubroutineInfo, SubroutineUniformInfo};
use gl_shader::translator::ShaderStage;

use super::{Program, ProgramState, SubroutineSelection};
use crate::enums::*;
use crate::share::ShareTables;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Shader type enum -> stage (`None` for an invalid enum; TS `subroutineStage`, whose `null` case never occurs).
pub fn subroutine_stage(shadertype: GLenum) -> Option<ShaderStage> {
    match shadertype {
        GL_VERTEX_SHADER => Some(ShaderStage::Vertex),
        GL_FRAGMENT_SHADER => Some(ShaderStage::Fragment),
        GL_GEOMETRY_SHADER => Some(ShaderStage::Geometry),
        GL_COMPUTE_SHADER => Some(ShaderStage::Compute),
        GL_TESS_CONTROL_SHADER => Some(ShaderStage::TessControl),
        GL_TESS_EVALUATION_SHADER => Some(ShaderStage::TessEvaluation),
        _ => None,
    }
}

/// Program interface enum (`GL_*_SUBROUTINE` / `GL_*_SUBROUTINE_UNIFORM`) -> stage and kind (`true`: uniform; TS
/// `subroutineInterface`; used by the interface queries).
pub fn subroutine_interface(iface: GLenum) -> Option<(ShaderStage, bool)> {
    Some(match iface {
        GL_VERTEX_SUBROUTINE => (ShaderStage::Vertex, false),
        GL_FRAGMENT_SUBROUTINE => (ShaderStage::Fragment, false),
        GL_GEOMETRY_SUBROUTINE => (ShaderStage::Geometry, false),
        GL_COMPUTE_SUBROUTINE => (ShaderStage::Compute, false),
        GL_TESS_CONTROL_SUBROUTINE => (ShaderStage::TessControl, false),
        GL_TESS_EVALUATION_SUBROUTINE => (ShaderStage::TessEvaluation, false),
        GL_VERTEX_SUBROUTINE_UNIFORM => (ShaderStage::Vertex, true),
        GL_FRAGMENT_SUBROUTINE_UNIFORM => (ShaderStage::Fragment, true),
        GL_GEOMETRY_SUBROUTINE_UNIFORM => (ShaderStage::Geometry, true),
        GL_COMPUTE_SUBROUTINE_UNIFORM => (ShaderStage::Compute, true),
        GL_TESS_CONTROL_SUBROUTINE_UNIFORM => (ShaderStage::TessControl, true),
        GL_TESS_EVALUATION_SUBROUTINE_UNIFORM => (ShaderStage::TessEvaluation, true),
        _ => return None,
    })
}

/// `GL_ACTIVE_SUBROUTINES`: one past the largest subroutine index (indices may be explicit and sparse).
pub fn active_subroutine_count(info: Option<&SubroutineInfo>) -> i64 {
    info.map_or(0, |i| i.functions.iter().map(|f| f.index + 1).fold(0, i64::max))
}

/// Reported name of a subroutine uniform ("u", "arr[0]" or "aoa[0][0]").
pub fn subroutine_uniform_name(u: &SubroutineUniformInfo) -> String {
    if !u.arrayed {
        return u.name.clone();
    }
    let n = u.dims.as_ref().map_or(1, |d| d.len()).max(1);
    format!("{}{}", u.name, "[0]".repeat(n))
}

/// Splits `name[1][2]` into the identifier and its indices (`^([A-Za-z_][A-Za-z0-9_]*)((?:\[\d+\])*)$`).
fn split_subroutine_name(name: &str) -> Option<(&str, Vec<i64>)> {
    let b = name.as_bytes();
    if b.is_empty() || !(b[0].is_ascii_alphabetic() || b[0] == b'_') {
        return None;
    }
    let mut i = 1;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
        i += 1;
    }
    let ident = &name[..i];
    let mut idx = Vec::new();
    while i < b.len() {
        if b[i] != b'[' {
            return None;
        }
        let s = i + 1;
        let mut j = s;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j == s || j >= b.len() || b[j] != b']' {
            return None;
        }
        // Saturating: an index that large is out of range anyway.
        idx.push(name[s..j].parse::<i64>().unwrap_or(i64::MAX));
        i = j + 1;
    }
    Some((ident, idx))
}

/// Subroutine uniform location of `name` ("u", "arr", "arr[2]", "aoa[1][2]", "aoa[1]"), or -1.
pub fn subroutine_uniform_location(info: Option<&SubroutineInfo>, name: &str) -> i64 {
    let Some(info) = info else { return -1 };
    let Some((ident, idx)) = split_subroutine_name(name) else { return -1 };
    let Some(u) = info.uniforms.iter().find(|x| x.name == ident) else { return -1 };
    if idx.is_empty() {
        return u.location;
    }
    if !u.arrayed {
        return -1;
    }
    let dims: Vec<i64> = match &u.dims {
        Some(d) if !d.is_empty() => d.clone(),
        _ => vec![u.size],
    };
    if idx.len() > dims.len() {
        return -1;
    }
    // Row-major flattening; omitted trailing indices are 0.
    let mut flat: i64 = 0;
    for (i, d) in dims.iter().enumerate() {
        let k = idx.get(i).copied().unwrap_or(0);
        if k >= *d {
            return -1;
        }
        flat = flat * d + k;
    }
    u.location + flat
}

/// The uniform covering a location.
pub fn subroutine_uniform_at(info: &SubroutineInfo, location: i64) -> Option<&SubroutineUniformInfo> {
    info.uniforms.iter().find(|u| location >= u.location && location < u.location + u.size)
}

/// Initial selection for every location: the lowest compatible subroutine index (unused locations: 0).
pub fn default_subroutine_selection(info: &SubroutineInfo) -> Vec<u32> {
    let mut sel = vec![0u32; info.num_locations.max(0) as usize];
    for u in &info.uniforms {
        for i in 0..u.size {
            if let Some(s) = usize::try_from(u.location + i).ok().and_then(|k| sel.get_mut(k)) {
                *s = u.compatible.first().copied().unwrap_or(0) as u32;
            }
        }
    }
    sel
}

/// The subroutine reflection of `stage` of a linked program.
fn stage_info(p: &Program, stage: ShaderStage) -> Option<&SubroutineInfo> {
    p.layout.as_ref()?.stages.get(&stage)?.subroutines.as_ref()
}

/// A copy of a stage's subroutine selection (TS `stageSelection`'s result; the `sel` array is a snapshot).
#[derive(Clone, Debug)]
pub struct StageSelection {
    /// The program providing the stage.
    pub program: u32,
    pub info: SubroutineInfo,
    /// The selected subroutine index of every subroutine uniform location.
    pub sel: Vec<u32>,
}

impl ProgramState {
    /// TS `stageProgram`: the program providing a stage for drawing (the current program, else the bound
    /// pipeline's), when it has an executable with the stage.
    ///
    /// The executable is the last successful link's (`layout`): a failed relink (glLinkProgram or glProgramBinary)
    /// sets LINK_STATUS to FALSE but leaves the existing executable part of the rendering state until UseProgram,
    /// UseProgramStages or BindProgramPipeline replace it (GL 4.6 sections 7.3 and 7.5); a program that never linked
    /// successfully has no layout (and cannot be made current).
    pub fn stage_program(&self, t: &ShareTables, stage: ShaderStage) -> Option<u32> {
        // Without a current program the bound pipeline's program of the stage provides it.
        let name = match self.current_program {
            0 => self.current_pipeline_ref().map_or(0, |pp| pp.stage(stage)),
            c => c,
        };
        if name == 0 {
            return None;
        }
        let p = t.program_opt(name)?;
        p.layout.as_ref().is_some_and(|l| l.stages.contains_key(&stage)).then_some(name)
    }

    /// TS `stageSelection`: the current subroutine selection of a stage (defaults after a program change or relink).
    pub fn stage_selection(&mut self, t: &ShareTables, stage: ShaderStage) -> Option<StageSelection> {
        let name = self.stage_program(t, stage)?;
        let p = t.program_opt(name)?;
        let info = stage_info(p, stage)?;
        let fresh = match self.subroutine_sel.get(&stage) {
            Some(e) => e.program != name || e.generation != p.link_generation,
            None => true,
        };
        if fresh {
            self.subroutine_sel.insert(stage, SubroutineSelection { program: name, generation: p.link_generation, selection: default_subroutine_selection(info) });
        }
        let sel = self.subroutine_sel.get(&stage).map(|e| e.selection.clone()).unwrap_or_default();
        Some(StageSelection { program: name, info: info.clone(), sel })
    }

    /// TS `updateSubroutineStates`: copies the current subroutine selections of every stage program `name` provides
    /// into its default uniform block.
    pub fn update_subroutine_states(&mut self, t: &mut ShareTables, name: u32) {
        let stages: Vec<(ShaderStage, i64)> = match t.program_opt(name).and_then(|p| p.layout.as_ref()) {
            // (Most programs have no subroutines.)
            Some(l) if l.subroutine_base.is_empty() => return,
            Some(l) => l.stages.keys().filter_map(|s| l.subroutine_base.get(s).map(|b| (*s, *b))).collect(),
            None => return,
        };
        let state_offset = t.program_opt(name).and_then(|p| p.layout.as_ref()).map_or(0, |l| l.subroutine_state_offset);
        let mut writes: Vec<(usize, u32)> = Vec::new();
        for (stage, base) in stages {
            if self.stage_program(t, stage) != Some(name) {
                continue;
            }
            let Some(s) = self.stage_selection(t, stage) else { continue };
            for (l, v) in s.sel.iter().enumerate() {
                let off = state_offset + (base + l as i64) * 16;
                if let Ok(off) = usize::try_from(off) {
                    writes.push((off, *v));
                }
            }
        }
        let Some(p) = t.program_opt_mut(name) else { return };
        for (off, v) in writes {
            let Some(w) = p.uniform_data.get_mut(off..off + 4) else { continue };
            if w != v.to_le_bytes() {
                w.copy_from_slice(&v.to_le_bytes());
                p.uniform_version += 1;
            }
        }
    }
}

/// TS `subroutineQuery`: the program and the linked stage reflection for glGet*Subroutine*.
fn subroutine_query<'a>(t: &'a ShareTables, program: u32, shadertype: GLenum, func: &str) -> GlResult<Option<&'a SubroutineInfo>> {
    let p = t.program(program, func)?;
    let stage = subroutine_stage(shadertype).ok_or_else(|| GlError::invalid_enum(format!("{func}: invalid shader type")))?;
    if !p.link_status || p.layout.is_none() {
        return Err(GlError::invalid_operation(format!("{func}: program is not linked")));
    }
    Ok(stage_info(p, stage))
}

impl Context {
    /// TS `stageSelection` (locks the share group).
    pub fn stage_selection(&mut self, stage: ShaderStage) -> Option<StageSelection> {
        let share = self.share_ref();
        let t = share.lock();
        self.programs.stage_selection(&t, stage)
    }

    /// TS `updateSubroutineStates` (locks the share group).
    pub fn update_subroutine_states(&mut self, program: u32) {
        let share = self.share_ref();
        let mut t = share.lock();
        self.programs.update_subroutine_states(&mut t, program);
    }

    /// `glGetSubroutineUniformLocation`.
    pub fn get_subroutine_uniform_location(&mut self, program: u32, shadertype: GLenum, name: &str) -> GlResult<i32> {
        let share = self.share_ref();
        let t = share.lock();
        let info = subroutine_query(&t, program, shadertype, "glGetSubroutineUniformLocation")?;
        Ok(subroutine_uniform_location(info, name) as i32)
    }

    /// `glGetSubroutineIndex` (`GL_INVALID_INDEX` for an unknown name).
    pub fn get_subroutine_index(&mut self, program: u32, shadertype: GLenum, name: &str) -> GlResult<u32> {
        let share = self.share_ref();
        let t = share.lock();
        let info = subroutine_query(&t, program, shadertype, "glGetSubroutineIndex")?;
        Ok(info.and_then(|i| i.functions.iter().find(|f| f.name == name)).map_or(GL_INVALID_INDEX, |f| f.index as u32))
    }

    /// `glGetActiveSubroutineUniformiv` (several values for `GL_COMPATIBLE_SUBROUTINES`).
    pub fn get_active_subroutine_uniform_iv(&mut self, program: u32, shadertype: GLenum, index: u32, pname: GLenum) -> GlResult<Vec<i32>> {
        const F: &str = "glGetActiveSubroutineUniformiv";
        let share = self.share_ref();
        let t = share.lock();
        let info = subroutine_query(&t, program, shadertype, F)?;
        let Some(u) = info.and_then(|i| i.uniforms.get(index as usize)) else {
            return Err(GlError::invalid_value(format!("{F}: invalid subroutine uniform index")));
        };
        match pname {
            GL_NUM_COMPATIBLE_SUBROUTINES => Ok(vec![u.compatible.len() as i32]),
            GL_COMPATIBLE_SUBROUTINES => Ok(u.compatible.iter().map(|c| *c as i32).collect()),
            GL_UNIFORM_SIZE => Ok(vec![u.size as i32]),
            GL_UNIFORM_NAME_LENGTH => Ok(vec![subroutine_uniform_name(u).len() as i32 + 1]),
            _ => Err(GlError::invalid_enum(format!("{F}: invalid pname"))),
        }
    }

    /// `glGetActiveSubroutineUniformName` (the whole name; the API layer truncates to `bufSize`).
    pub fn get_active_subroutine_uniform_name(&mut self, program: u32, shadertype: GLenum, index: u32) -> GlResult<String> {
        const F: &str = "glGetActiveSubroutineUniformName";
        let share = self.share_ref();
        let t = share.lock();
        let info = subroutine_query(&t, program, shadertype, F)?;
        match info.and_then(|i| i.uniforms.get(index as usize)) {
            Some(u) => Ok(subroutine_uniform_name(u)),
            None => Err(GlError::invalid_value(format!("{F}: invalid subroutine uniform index"))),
        }
    }

    /// `glGetActiveSubroutineName`.
    pub fn get_active_subroutine_name(&mut self, program: u32, shadertype: GLenum, index: u32) -> GlResult<String> {
        const F: &str = "glGetActiveSubroutineName";
        let share = self.share_ref();
        let t = share.lock();
        let info = subroutine_query(&t, program, shadertype, F)?;
        match info.and_then(|i| i.functions.iter().find(|x| x.index == i64::from(index))) {
            Some(f) => Ok(f.name.clone()),
            None => Err(GlError::invalid_value(format!("{F}: invalid subroutine index"))),
        }
    }

    /// `glUniformSubroutinesuiv`: sets every subroutine uniform location of the stage (context state, reset by
    /// glUseProgram).
    pub fn uniform_subroutines_uiv(&mut self, shadertype: GLenum, count: i32, indices: &[u32]) -> GlResult<()> {
        const F: &str = "glUniformSubroutinesuiv";
        let stage = subroutine_stage(shadertype).ok_or_else(|| GlError::invalid_enum(format!("{F}: invalid shader type")))?;
        let share = self.share_ref();
        let t = share.lock();
        if self.programs.stage_program(&t, stage).is_none() {
            return Err(GlError::invalid_operation(format!("{F}: no program is active for the stage")));
        }
        let s = self.programs.stage_selection(&t, stage);
        let n = s.as_ref().map_or(0, |s| s.info.num_locations);
        if i64::from(count) != n || (indices.len() as i64) < i64::from(count) {
            return Err(GlError::invalid_value(format!("{F}: count must be GL_ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS ({n})")));
        }
        let Some(s) = s else { return Ok(()) };
        let active = active_subroutine_count(Some(&s.info));
        for l in 0..n {
            let Some(u) = subroutine_uniform_at(&s.info, l) else { continue };
            let idx = indices[l as usize];
            // GL 4.6 section 7.9: an index past ACTIVE_SUBROUTINES, or one no active subroutine has (explicit
            // `index` qualifiers leave gaps), is INVALID_VALUE.
            if i64::from(idx) >= active || !s.info.functions.iter().any(|f| f.index == i64::from(idx)) {
                return Err(GlError::invalid_value(format!("{F}: invalid subroutine index {idx}")));
            }
            if !u.compatible.contains(&i64::from(idx)) {
                return Err(GlError::invalid_operation(format!("{F}: subroutine {idx} is not compatible with '{}'", u.name)));
            }
        }
        if let Some(e) = self.programs.subroutine_sel.get_mut(&stage) {
            for l in 0..n {
                if subroutine_uniform_at(&s.info, l).is_some() {
                    if let Some(d) = e.selection.get_mut(l as usize) {
                        *d = indices[l as usize];
                    }
                }
            }
        }
        Ok(())
    }

    /// `glGetUniformSubroutineuiv`.
    pub fn get_uniform_subroutine_uiv(&mut self, shadertype: GLenum, location: i32) -> GlResult<u32> {
        const F: &str = "glGetUniformSubroutineuiv";
        let stage = subroutine_stage(shadertype).ok_or_else(|| GlError::invalid_enum(format!("{F}: invalid shader type")))?;
        let share = self.share_ref();
        let t = share.lock();
        if self.programs.stage_program(&t, stage).is_none() {
            return Err(GlError::invalid_operation(format!("{F}: no program is active for the stage")));
        }
        let s = self.programs.stage_selection(&t, stage);
        // GL 4.6 section 7.14: a location no active subroutine uniform uses (below
        // ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS) is INVALID_INDEX, without an error.
        match s.and_then(|s| {
            usize::try_from(location)
                .ok()
                .and_then(|l| s.sel.get(l).copied())
                .map(|v| if subroutine_uniform_at(&s.info, i64::from(location)).is_some() { v } else { GL_INVALID_INDEX })
        }) {
            Some(v) => Ok(v),
            None => Err(GlError::invalid_value(format!("{F}: invalid location"))),
        }
    }

    /// `glGetProgramStageiv`.
    pub fn get_program_stage_iv(&mut self, program: u32, shadertype: GLenum, pname: GLenum) -> GlResult<i32> {
        const F: &str = "glGetProgramStageiv";
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, F)?;
        let stage = subroutine_stage(shadertype).ok_or_else(|| GlError::invalid_enum(format!("{F}: invalid shader type")))?;
        let info = if p.link_status { stage_info(p, stage) } else { None };
        let max_len = |it: &mut dyn Iterator<Item = usize>| it.map(|n| n as i32 + 1).fold(0, i32::max);
        match pname {
            GL_ACTIVE_SUBROUTINES => Ok(active_subroutine_count(info) as i32),
            GL_ACTIVE_SUBROUTINE_UNIFORMS => Ok(info.map_or(0, |i| i.uniforms.len() as i32)),
            GL_ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS => Ok(info.map_or(0, |i| i.num_locations as i32)),
            GL_ACTIVE_SUBROUTINE_MAX_LENGTH => Ok(max_len(&mut info.into_iter().flat_map(|i| i.functions.iter().map(|f| f.name.len())))),
            GL_ACTIVE_SUBROUTINE_UNIFORM_MAX_LENGTH => {
                Ok(max_len(&mut info.into_iter().flat_map(|i| i.uniforms.iter().map(|u| subroutine_uniform_name(u).len()))))
            }
            _ => Err(GlError::invalid_enum(format!("{F}: invalid pname"))),
        }
    }
}

#[cfg(test)]
mod relink_tests {
    use crate::context::test_context;
    use crate::enums::*;
    use crate::types::GLenum;
    use crate::Context;
    use gl_shader::translator::ShaderStage;

    fn shader(c: &mut Context, ty: GLenum, src: &str) -> u32 {
        let s = c.create_shader(ty).unwrap();
        c.shader_source(s, 1, &[src.to_string()]).unwrap();
        let _ = c.compile_shader(s);
        s
    }

    fn link_status(c: &mut Context, p: u32) -> bool {
        c.get_program_iv(p, GL_LINK_STATUS).unwrap().as_slice()[0] == crate::Value::Int(1)
    }

    /// GL 4.6 section 7.3: a failed relink of the program in use leaves its executable in the rendering state (and
    /// glUseProgram of it fails until it links again).
    #[test]
    fn a_failed_relink_keeps_the_executable_in_use() {
        let (mut c, _) = test_context();
        let v = shader(&mut c, GL_VERTEX_SHADER, "#version 450\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = pos; }\n");
        let f = shader(&mut c, GL_FRAGMENT_SHADER, "#version 450\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(1.0); }\n");
        let p = c.create_program();
        c.attach_shader(p, v).unwrap();
        c.attach_shader(p, f).unwrap();
        c.link_program(p).unwrap();
        assert!(link_status(&mut c, p));
        c.use_program(p).unwrap();
        // A shader that does not compile: the relink fails.
        let bad = shader(&mut c, GL_FRAGMENT_SHADER, "#version 450\nvoid main() { this is not glsl; }\n");
        c.detach_shader(p, f).unwrap();
        c.attach_shader(p, bad).unwrap();
        let _ = c.link_program(p);
        assert!(!link_status(&mut c, p));
        {
            let share = c.share.clone();
            let t = share.lock();
            assert_eq!(c.programs.stage_program(&t, ShaderStage::Vertex), Some(p));
            assert_eq!(c.programs.stage_program(&t, ShaderStage::Fragment), Some(p));
        }
        assert_eq!(c.programs.current_program, p);
        assert_eq!(c.use_program(p).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.programs.current_program, p);
        // A program that never linked successfully provides no stage.
        let q = c.create_program();
        c.attach_shader(q, bad).unwrap();
        let _ = c.link_program(q);
        assert_eq!(c.use_program(q).unwrap_err().code, GL_INVALID_OPERATION);
        let share = c.share.clone();
        let t = share.lock();
        assert_eq!(c.programs.stage_program(&t, ShaderStage::Vertex), Some(p));
    }
}
