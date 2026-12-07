//! Mesh / task shader objects and programs: compile, link, uniform routing and program queries.
//!
//! Ports the shader and program handling of `src/gl/context-mesh.ts` (`glCreateShader` is the generic one: the
//! mesh / task types map to the compute stage; `glCompileShader`, `glLinkProgram`, `glGetUniformLocation`,
//! `setUniform*`, `getUniform` and `glGetProgramiv` have hooks in the programs module that call the functions here).
//!
//! A program with a mesh shader is linked into internal programs (named programs of the share group, as in the TS):
//! the mesh compute shader, the task compute shader, and the generated vertex shader with the program's fragment
//! shaders. The program object itself keeps `Program::mesh` and borrows the render program's layout.

use std::rc::Rc;

use gl_shader::translator::{compile_glsl, ShaderStage};
use gl_shader::types::layout_of;
use gl_shader::types::BlockLayout;

use super::constants::*;
use super::wgsl::*;
use crate::enums::*;
use crate::programs::uniforms::UniformValues;
use crate::programs::{Locked, Program, ShaderOrProgram};
use crate::query::{Value, Values};
use crate::share::ShareTables;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// What the link reads of one attached shader.
struct Part {
    ty: GLenum,
    compile_status: bool,
    mesh: Option<MeshShaderInfo>,
    task: Option<TaskShaderInfo>,
    source: String,
}

/// The internal programs of a mesh program.
fn internal_programs(m: &MeshProgram) -> Vec<u32> {
    let mut v = vec![m.compute, m.render];
    if let Some((_, t)) = &m.task {
        v.push(*t);
    }
    v
}

/// Array stride of the runtime-sized array of a storage block of an internal program (0 if absent) (TS
/// `recordStride`).
fn record_stride(t: &ShareTables, prog: u32, block: &str) -> i64 {
    let Some(l) = t.program_opt(prog).and_then(|p| p.layout.as_ref()) else { return 0 };
    let ty = l.storage_blocks.iter().find(|b| b.name == block).and_then(|b| b.members.first()).map(|m| m.ty.clone());
    ty.and_then(|ty| layout_of(&ty, BlockLayout::Std430).ok()).and_then(|l| l.stride).unwrap_or(0)
}

/// TS `meshUniform`: the internal uniform behind a synthetic location of a mesh program. `None`: not a mesh program;
/// `Some(None)`: the location is not a uniform of it; else the targets and the array element.
pub(crate) fn route_in(t: &ShareTables, program: u32, location: i32) -> Option<Option<(Vec<(u32, i64)>, i64)>> {
    let m = t.program_opt(program)?.mesh.as_ref()?;
    let loc = i64::from(location);
    Some(m.uniforms.iter().find(|e| loc >= e.base && loc < e.base + e.size).map(|e| (e.targets.clone(), loc - e.base)))
}

/// `glGetProgramiv` of a mesh program (`None`: not one of its pnames).
pub(crate) fn program_iv(p: &Program, pname: GLenum) -> Option<GlResult<Values>> {
    let m = p.mesh.as_ref()?;
    let one = |v: i64| Some(Ok(Values::new(&[Value::Int(v)])));
    let three = |v: [i64; 3]| Some(Ok(Values::new(&v.map(Value::Int))));
    match pname {
        GL_MESH_VERTICES_OUT_EXT => one(m.info.max_vertices),
        GL_MESH_PRIMITIVES_OUT_EXT => one(m.info.max_primitives),
        GL_MESH_OUTPUT_TYPE_EXT => one(i64::from(m.info.prim.mode())),
        GL_MESH_WORK_GROUP_SIZE_EXT => three(m.info.local_size),
        GL_TASK_WORK_GROUP_SIZE_EXT => m.task.as_ref().and_then(|(t, _)| three(t.local_size)),
        _ => None,
    }
}

impl Context {
    /// `glCompileShader` of a mesh or task shader, or of a fragment shader of a mesh pipeline (per-primitive inputs
    /// are flat inputs of the generated vertex shader). `None`: an ordinary shader.
    pub(crate) fn mesh_compile_shader(&mut self, shader: u32) -> Option<GlResult<()>> {
        let (ty, source) = {
            let share = self.share_ref();
            let t = share.lock();
            match t.shaders_and_programs.get(shader) {
                Some(ShaderOrProgram::Shader(s)) => (s.ty, s.source.clone()),
                _ => return None,
            }
        };
        let set = |ctx: &mut Context, f: &mut dyn FnMut(&mut crate::programs::Shader)| {
            let share = ctx.share_ref();
            let mut t = share.lock();
            if let Some(ShaderOrProgram::Shader(s)) = t.shaders_and_programs.get_mut(shader) {
                f(s);
            }
        };
        if ty == GL_FRAGMENT_SHADER && source.contains("GL_EXT_mesh_shader") && regex::Regex::new(r"\bGL_EXT_mesh_shader\b").is_ok_and(|r| r.is_match(&source)) {
            // A fragment shader of a mesh pipeline.
            set(self, &mut |s| s.source = mesh_fragment_source(&source));
            let r = self.compile_shader_base(shader);
            set(self, &mut |s| {
                s.source = source.clone();
                s.compiled_source = source.clone();
            });
            return Some(r);
        }
        if ty != GL_MESH_SHADER_EXT && ty != GL_TASK_SHADER_EXT {
            return None;
        }
        let task = ty == GL_TASK_SHADER_EXT;
        set(self, &mut |s| {
            s.compiled_source = source.clone();
            s.compile_status = false;
            s.compiled = None;
            s.mesh = None;
            s.task = None;
        });
        let has_ext = regex::Regex::new(r"#\s*extension\s+GL_EXT_mesh_shader\s*:\s*(require|enable)").is_ok_and(|r| r.is_match(&source));
        if !has_ext {
            let log = format!("ERROR: 0:0: {} shaders require #extension GL_EXT_mesh_shader\n", if task { "task" } else { "mesh" });
            set(self, &mut |s| s.info_log = log.clone());
            return Some(Ok(()));
        }
        let (compute, mesh, task_info) = if task {
            match rewrite_task_shader(&source) {
                Ok(i) => (i.compute.clone(), None, Some(i)),
                Err(e) => {
                    set(self, &mut |s| s.info_log = format!("ERROR: 0:0: {e}\n"));
                    return Some(Ok(()));
                }
            }
        } else {
            match rewrite_mesh_shader(&source, has_payload(&strip_comments(&source))) {
                Ok(i) => (i.compute.clone(), Some(i), None),
                Err(e) => {
                    set(self, &mut |s| s.info_log = format!("ERROR: 0:0: {e}\n"));
                    return Some(Ok(()));
                }
            }
        };
        let settings = self.glsl_options();
        let r = crate::compile_stack::on_compiler_stack(|| compile_glsl(&compute, ShaderStage::Compute, &settings.options(None)));
        let ok = r.ok;
        let stage = r.stage.map(|st| Locked::new(Rc::new(st)));
        let log = if r.log.is_empty() { String::new() } else { format!("{}\n", r.log) };
        let share = self.share_ref();
        let mut t = share.lock();
        if let Some(ShaderOrProgram::Shader(s)) = t.shaders_and_programs.get_mut(shader) {
            s.compile_status = ok;
            s.compiled = stage;
            s.info_log = log;
            if ok {
                s.mesh = mesh;
                s.task = task_info;
            }
        }
        Some(Ok(()))
    }

    /// An internal program linked from shaders of the given types and sources (TS `make` / `linkOf`).
    fn mesh_make_program(&mut self, shaders: &[(GLenum, String)]) -> GlResult<u32> {
        let mut names = Vec::new();
        for (ty, src) in shaders {
            let sh = self.create_shader(*ty)?;
            self.shader_source(sh, 1, std::slice::from_ref(src))?;
            self.compile_shader(sh)?;
            names.push(sh);
        }
        let id = self.create_program();
        for sh in &names {
            self.attach_shader(id, *sh)?;
        }
        self.link_program(id)?;
        for sh in names {
            self.delete_shader(sh)?;
        }
        Ok(id)
    }

    /// The link status and info log of a program.
    fn mesh_link_result(&self, prog: u32) -> (bool, String) {
        let share = self.share_ref();
        let t = share.lock();
        t.program_opt(prog).map_or((false, String::new()), |p| (p.link_status, p.info_log.clone()))
    }

    /// `glLinkProgram` of a program with a mesh or task shader. `None`: not such a program (the generic link runs;
    /// a previous mesh link of the program is forgotten).
    pub(crate) fn mesh_link_program(&mut self, program: u32) -> Option<GlResult<()>> {
        let (parts, old, has_mesh) = {
            let share = self.share_ref();
            let mut t = share.lock();
            let names = t.program_opt(program)?.shaders.clone();
            let parts: Vec<Part> = names
                .iter()
                .filter_map(|n| match t.shaders_and_programs.get(*n) {
                    Some(ShaderOrProgram::Shader(s)) => Some(Part { ty: s.ty, compile_status: s.compile_status, mesh: s.mesh.clone(), task: s.task.clone(), source: s.source.clone() }),
                    _ => None,
                })
                .collect();
            let has_mesh = parts.iter().any(|s| s.ty == GL_MESH_SHADER_EXT || s.ty == GL_TASK_SHADER_EXT);
            let p = t.program_opt_mut(program)?;
            let old = p.mesh.take();
            if has_mesh {
                p.link_status = false;
            }
            (parts, old, has_mesh)
        };
        if !has_mesh {
            self.mesh_drop_internal(old);
            return None;
        }
        self.mesh_drop_internal(old);
        let r = self.mesh_link_body(program, &parts);
        Some(r)
    }

    /// Deletes the internal programs of a previous link.
    fn mesh_drop_internal(&mut self, old: Option<MeshProgram>) {
        if let Some(m) = old {
            for n in internal_programs(&m) {
                let _ = self.delete_program(n);
            }
        }
    }

    fn mesh_fail(&mut self, program: u32, msg: &str) -> GlResult<()> {
        let share = self.share_ref();
        let mut t = share.lock();
        if let Some(p) = t.program_opt_mut(program) {
            p.info_log = format!("error: {msg}\n");
        }
        Ok(())
    }

    fn mesh_link_body(&mut self, program: u32, parts: &[Part]) -> GlResult<()> {
        let mesh = parts.iter().find(|s| s.ty == GL_MESH_SHADER_EXT);
        let task = parts.iter().find(|s| s.ty == GL_TASK_SHADER_EXT);
        let Some(mesh) = mesh else { return self.mesh_fail(program, "a task shader links only with a mesh shader") };
        let Some(mesh_info) = mesh.mesh.as_ref().filter(|_| mesh.compile_status) else {
            return self.mesh_fail(program, "the attached mesh shader is not compiled");
        };
        let task_info = match task {
            Some(t) => match t.task.as_ref().filter(|_| t.compile_status) {
                Some(i) => Some(i),
                None => return self.mesh_fail(program, "the attached task shader is not compiled"),
            },
            None => None,
        };
        if parts.iter().any(|s| s.ty != GL_MESH_SHADER_EXT && s.ty != GL_TASK_SHADER_EXT && s.ty != GL_FRAGMENT_SHADER) {
            return self.mesh_fail(program, "a mesh shader links only with a task shader and a fragment shader");
        }
        if let (Some(tp), Some(mp)) = (task_info.and_then(|t| t.payload.as_ref()), mesh_info.payload.as_ref()) {
            if tp.ty != mp.ty || tp.arr != mp.arr {
                return self.mesh_fail(program, "the task and mesh shaders declare different taskPayloadSharedEXT types");
            }
        }
        let info = if task.is_some() {
            match rewrite_mesh_shader(&mesh.source, true) {
                Ok(i) => i,
                Err(e) => return self.mesh_fail(program, &e),
            }
        } else {
            mesh_info.clone()
        };
        let mut made: Vec<u32> = Vec::new();
        let r = self.mesh_link_internal(program, parts, &info, task_info, &mut made);
        match r {
            Ok(true) => Ok(()),
            Ok(false) => {
                for n in made {
                    let _ = self.delete_program(n);
                }
                Ok(())
            }
            Err(e) => {
                for n in made {
                    let _ = self.delete_program(n);
                }
                Err(e)
            }
        }
    }

    /// Builds the internal programs and the uniform table of a mesh program. `Ok(false)`: the link failed (the info
    /// log is set).
    fn mesh_link_internal(&mut self, program: u32, parts: &[Part], info: &MeshShaderInfo, task_info: Option<&TaskShaderInfo>, made: &mut Vec<u32>) -> GlResult<bool> {
        macro_rules! fail {
            ($msg:expr) => {{
                let msg = $msg;
                self.mesh_fail(program, &msg)?;
                return Ok(false);
            }};
        }
        let compute = self.mesh_make_program(&[(GL_COMPUTE_SHADER, info.compute.clone())])?;
        made.push(compute);
        let (ok, log) = self.mesh_link_result(compute);
        if !ok {
            fail!(format!("mesh shader: {log}"));
        }
        let task_program = match task_info {
            Some(t) => {
                let id = self.mesh_make_program(&[(GL_COMPUTE_SHADER, t.compute.clone())])?;
                made.push(id);
                let (ok, log) = self.mesh_link_result(id);
                if !ok {
                    fail!(format!("task shader: {log}"));
                }
                Some(id)
            }
            None => None,
        };
        let mut render_shaders = vec![(GL_VERTEX_SHADER, mesh_vertex_shader(info))];
        for s in parts.iter().filter(|s| s.ty == GL_FRAGMENT_SHADER) {
            render_shaders.push((GL_FRAGMENT_SHADER, mesh_fragment_source(&s.source)));
        }
        let render = self.mesh_make_program(&render_shaders)?;
        made.push(render);
        let (ok, log) = self.mesh_link_result(render);
        if !ok {
            fail!(log);
        }
        // Uniform locations: the union of the internal programs' uniforms. A uniform keeps its location when no other
        // uniform claimed it (explicit locations agree between the programs), else it gets one after all others.
        let progs: Vec<u32> = std::iter::once(compute).chain(task_program).chain(std::iter::once(render)).collect();
        let share = self.share_ref();
        let mut t = share.lock();
        let mut found: Vec<(String, i64, Vec<(u32, i64)>)> = Vec::new();
        for &prog in &progs {
            let Some(l) = t.program_opt(prog).and_then(|p| p.layout.as_ref()) else { continue };
            for u in &l.uniforms {
                if u.location < 0 || u.block_index != -1 || u.name.starts_with("_w") {
                    continue;
                }
                let name = u.name.strip_suffix("[0]").unwrap_or(&u.name).to_string();
                match found.iter_mut().find(|e| e.0 == name) {
                    Some(e) => {
                        e.1 = e.1.max(u.size);
                        e.2.push((prog, u.location));
                    }
                    None => found.push((name, u.size, vec![(prog, u.location)])),
                }
            }
        }
        let same = |e: &(String, i64, Vec<(u32, i64)>)| e.2.iter().all(|t| t.1 == e.2[0].1);
        // (Stable: the entries whose targets agree on the location first.)
        found.sort_by_key(|e| !same(e));
        let mut taken: Vec<(i64, i64)> = Vec::new();
        let free = |taken: &[(i64, i64)], a: i64, n: i64| taken.iter().all(|&(b, m)| a + n <= b || b + m <= a);
        let mut uniforms: Vec<MeshUniform> = Vec::new();
        let mut deferred = Vec::new();
        for e in found {
            let loc = e.2[0].1;
            if same(&e) && free(&taken, loc, e.1) {
                taken.push((loc, e.1));
                uniforms.push(MeshUniform { name: e.0, size: e.1, base: loc, targets: e.2 });
            } else {
                deferred.push(e);
            }
        }
        let mut next = taken.iter().fold(0, |m, &(b, n)| m.max(b + n));
        for e in deferred {
            uniforms.push(MeshUniform { name: e.0, size: e.1, base: next, targets: e.2 });
            next += e.1;
        }
        let vtx_stride = record_stride(&t, compute, "_WMVtx");
        let prim_stride = record_stride(&t, compute, "_WMPrm");
        let pay_stride = record_stride(&t, compute, "_WTPayB").max(task_program.map_or(0, |tp| record_stride(&t, tp, "_WTPayB")));
        let layout = t.program_opt(render).and_then(|p| p.layout.as_ref()).map(|l| Locked::new(Rc::clone(l)));
        let Some(p) = t.program_opt_mut(program) else { return Ok(false) };
        // (The TS `glGetUniformLocation` of a mesh program: the name, or `name[i]` below the size.)
        p.uniform_location_names.clear();
        for u in &uniforms {
            p.uniform_location_names.insert(u.name.clone(), u.base);
            for i in 0..u.size {
                p.uniform_location_names.insert(format!("{}[{i}]", u.name), u.base + i);
            }
        }
        p.mesh = Some(MeshProgram {
            info: info.clone(),
            task: task_info.zip(task_program).map(|(i, id)| (i.clone(), id)),
            compute,
            render,
            vtx_stride,
            prim_stride,
            pay_stride,
            uniforms,
        });
        p.layout = layout;
        p.link_status = true;
        p.info_log = String::new();
        p.link_generation += 1;
        Ok(true)
    }

    /// Regular draws with a mesh program are INVALID_OPERATION (EXT_mesh_shader).
    pub(crate) fn mesh_draw_check(&self, func: &str) -> GlResult<()> {
        let cur = self.programs.current_program;
        if cur == 0 {
            return Ok(());
        }
        let share = self.share_ref();
        let t = share.lock();
        if t.program_opt(cur).is_some_and(|p| p.mesh.is_some()) {
            return Err(GlError::invalid_operation(format!("{func}: the current program has a mesh shader (use glDrawMeshTasksEXT)")));
        }
        Ok(())
    }

    /// Sets an internal uniform (`_w*`) of an internal program, if the program uses it.
    pub(crate) fn mesh_internal_uniform(&mut self, prog: u32, name: &str, value: u32) {
        let share = self.share_ref();
        let r = {
            let mut t = share.lock();
            let loc = t.program_opt(prog).and_then(|p| p.layout.as_ref()).and_then(|l| l.uniforms.iter().find(|u| u.name == name).map(|u| u.location));
            match loc.filter(|l| *l >= 0) {
                Some(loc) => crate::programs::uniforms::set_uniform_in(&mut t, prog, loc as i32, 1, UniformValues::U32(&[value]), 1, "glDrawMeshTasksEXT"),
                None => Ok(()),
            }
        };
        self.record(r);
    }
}
