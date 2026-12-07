//! Record buffers and the `glDrawMeshTasks*` entry points of the mesh subsystem.
//!
//! Ports `src/gl/mesh/draw.ts` and the `meshDraw` method of `src/gl/context-mesh.ts`.

use std::rc::Rc;
use std::sync::Arc;

use gl_shader::translator::ShaderStage;

use super::constants::*;
use super::wgsl::prep_shader;
use crate::buffers::BufRef;
use crate::draw::layered;
use crate::draw::types::{DrawOpts, GpuIndirect};
use crate::enums::*;
use crate::{Context, GlError, GlResult};

impl Context {
    /// An internal buffer of at least `size` bytes bound to storage binding `binding` (range [0, size)) (TS
    /// `meshBuffer`). Errors are recorded.
    pub(crate) fn mesh_buffer(&mut self, binding: usize, size: i64) -> u32 {
        let size = (size.max(0) + 15) / 16 * 16;
        let size = size.max(16);
        let (name, mut cur) = match self.mesh.buffers.get(&binding) {
            Some(b) => *b,
            None => match self.gen_buffers(1) {
                Ok(v) => (v[0], 0),
                Err(e) => {
                    self.error(e);
                    return 0;
                }
            },
        };
        if cur < size {
            let r = self.bind_buffer(GL_SHADER_STORAGE_BUFFER, name);
            self.record(r);
            let r = self.buffer_data(BufRef::Target(GL_SHADER_STORAGE_BUFFER), size, None, GL_DYNAMIC_COPY);
            self.record(r);
            cur = size;
        }
        self.mesh.buffers.insert(binding, (name, cur));
        let r = self.bind_buffer_range(GL_SHADER_STORAGE_BUFFER, binding as u32, name, 0, size);
        self.record(r);
        name
    }

    /// Mesh work groups the records hold for a draw of `task_groups` task work groups (TS `meshCapacity`).
    pub(crate) fn mesh_capacity(&self, m: &MeshProgram, task_groups: i64) -> i64 {
        let per = m.info.max_vertices * m.vtx_stride + m.info.max_primitives * m.prim_stride;
        MAX_TOTAL_GROUPS.min(task_groups.max((task_groups * 256).min(TASK_RECORD_BUDGET / per.max(1))))
    }

    /// `glDrawMeshTasksEXT`.
    pub fn draw_mesh_tasks(&mut self, x: u32, y: u32, z: u32) -> GlResult<()> {
        self.mesh_draw("glDrawMeshTasksEXT", x, y, z, 0)
    }

    /// A command of the draw indirect buffer (read from its CPU copy; GPU-only commands: INVALID_OPERATION) (TS
    /// `meshIndirectCommand`).
    fn mesh_indirect_command(&self, func: &str, indirect: i64) -> GlResult<[u32; 3]> {
        let name = self.bound_buffer_name(GL_DRAW_INDIRECT_BUFFER);
        let share = self.share_ref();
        let t = share.lock();
        let Some(b) = t.buffers.get(name).filter(|_| name != 0) else {
            return Err(GlError::invalid_operation(format!("{func}: no GL_DRAW_INDIRECT_BUFFER bound")));
        };
        if b.is_mapped_non_persistent() {
            return Err(GlError::invalid_operation(format!("{func}: the draw indirect buffer is mapped")));
        }
        let at = indirect as u64;
        if at + 12 > b.size {
            return Err(GlError::invalid_operation(format!("{func}: the command is beyond the end of the buffer")));
        }
        if !b.shadow_valid {
            return Err(GlError::invalid_operation(format!("{func}: commands written by the GPU are not supported")));
        }
        let w = |i: usize| {
            let o = at as usize + i * 4;
            b.shadow.get(o..o + 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        Ok([w(0), w(1), w(2)])
    }

    fn mesh_program_check(&self, func: &str) -> GlResult<()> {
        let cur = self.programs.current_program;
        let share = self.share_ref();
        let t = share.lock();
        if cur != 0 && t.program_opt(cur).is_some_and(|p| p.mesh.is_some()) {
            return Ok(());
        }
        Err(GlError::invalid_operation(format!("{func}: the current program has no mesh shader")))
    }

    /// `glDrawMeshTasksIndirectEXT`.
    pub fn draw_mesh_tasks_indirect(&mut self, indirect: i64) -> GlResult<()> {
        let func = "glDrawMeshTasksIndirectEXT";
        if indirect < 0 || indirect % 4 != 0 {
            return Err(GlError::invalid_value(format!("{func}: offset must be a non-negative multiple of 4")));
        }
        self.mesh_program_check(func)?;
        let c = self.mesh_indirect_command(func, indirect)?;
        self.mesh_draw(func, c[0], c[1], c[2], 0)
    }

    /// The size of the buffer bound to `GL_DRAW_INDIRECT_BUFFER` (`None`: none).
    fn mesh_indirect_size(&self) -> Option<u64> {
        let name = self.bound_buffer_name(GL_DRAW_INDIRECT_BUFFER);
        let share = self.share_ref();
        let t = share.lock();
        t.buffers.get(name).filter(|_| name != 0).map(|b| b.size)
    }

    /// `glMultiDrawMeshTasksIndirectEXT`.
    pub fn multi_draw_mesh_tasks_indirect(&mut self, indirect: i64, drawcount: i32, stride: i32) -> GlResult<()> {
        let func = "glMultiDrawMeshTasksIndirectEXT";
        if indirect < 0 || indirect % 4 != 0 {
            return Err(GlError::invalid_value(format!("{func}: offset must be a non-negative multiple of 4")));
        }
        if drawcount <= 0 {
            return Err(GlError::invalid_value(format!("{func}: drawcount must be positive")));
        }
        if stride % 4 != 0 || (stride != 0 && stride < 12) {
            return Err(GlError::invalid_value(format!("{func}: stride must be 0 or a multiple of 4 of at least 12")));
        }
        self.mesh_program_check(func)?;
        let s = if stride != 0 { i64::from(stride) } else { 12 };
        if let Some(size) = self.mesh_indirect_size() {
            if (indirect + (i64::from(drawcount) - 1) * s + 12) as u64 > size {
                return Err(GlError::invalid_operation(format!("{func}: the commands extend beyond the end of the buffer")));
            }
        }
        for i in 0..i64::from(drawcount) {
            let c = self.mesh_indirect_command(func, indirect + i * s)?;
            let r = self.mesh_draw(func, c[0], c[1], c[2], i as u32);
            self.record(r);
        }
        Ok(())
    }

    /// `glMultiDrawMeshTasksIndirectCountEXT`.
    pub fn multi_draw_mesh_tasks_indirect_count(&mut self, indirect: i64, drawcount: i64, maxdrawcount: i32, stride: i32) -> GlResult<()> {
        let func = "glMultiDrawMeshTasksIndirectCountEXT";
        if indirect < 0 || indirect % 4 != 0 || drawcount < 0 || drawcount % 4 != 0 {
            return Err(GlError::invalid_value(format!("{func}: offsets must be non-negative multiples of 4")));
        }
        if maxdrawcount <= 0 {
            return Err(GlError::invalid_value(format!("{func}: maxdrawcount must be positive")));
        }
        if stride % 4 != 0 || (stride != 0 && stride < 12) {
            return Err(GlError::invalid_value(format!("{func}: stride must be 0 or a multiple of 4 of at least 12")));
        }
        self.mesh_program_check(func)?;
        let pname = self.bound_buffer_name(GL_PARAMETER_BUFFER);
        let n = {
            let share = self.share_ref();
            let t = share.lock();
            let Some(pb) = t.buffers.get(pname).filter(|_| pname != 0) else {
                return Err(GlError::invalid_operation(format!("{func}: no GL_PARAMETER_BUFFER bound")));
            };
            let at = drawcount as u64;
            if at + 4 > pb.size {
                return Err(GlError::invalid_operation(format!("{func}: the draw count is beyond the end of the parameter buffer")));
            }
            if !pb.shadow_valid {
                return Err(GlError::invalid_operation(format!("{func}: draw counts written by the GPU are not supported")));
            }
            let o = at as usize;
            let c = pb.shadow.get(o..o + 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
            i64::from(c).min(i64::from(maxdrawcount))
        };
        let s = if stride != 0 { i64::from(stride) } else { 12 };
        if let Some(size) = self.mesh_indirect_size() {
            if (indirect + (i64::from(maxdrawcount) - 1) * s + 12) as u64 > size {
                return Err(GlError::invalid_operation(format!("{func}: the commands extend beyond the end of the buffer")));
            }
        }
        for i in 0..n {
            let c = self.mesh_indirect_command(func, indirect + i * s)?;
            let r = self.mesh_draw(func, c[0], c[1], c[2], i as u32);
            self.record(r);
        }
        Ok(())
    }

    /// Sets the `num_views` of the render program's vertex stage (OVR_multiview: the generated vertex shader serves
    /// any view count); returns the previous value.
    fn mesh_set_num_views(&mut self, prog: u32, v: Option<i64>) -> Option<Option<i64>> {
        let share = self.share_ref();
        let mut t = share.lock();
        let l = t.program_opt_mut(prog)?.layout_mut()?;
        let st = Rc::make_mut(l.stages.get_mut(&ShaderStage::Vertex)?);
        let old = st.num_views;
        st.num_views = v;
        Some(old)
    }

    /// One mesh draw (glDrawMeshTasksEXT, or one command of the indirect draws) (TS `meshDraw`). The work group
    /// counts are unsigned, so the TS check for negative counts is not needed.
    pub(crate) fn mesh_draw(&mut self, func: &str, x: u32, y: u32, z: u32, draw_id: u32) -> GlResult<()> {
        let cur = self.programs.current_program;
        let m = {
            let share = self.share_ref();
            let t = share.lock();
            t.program_opt(cur).and_then(|p| p.mesh.clone())
        };
        let Some(m) = m.filter(|_| cur != 0) else {
            return Err(GlError::invalid_operation(format!("{func}: the current program has no mesh shader")));
        };
        let (x, y, z) = (i64::from(x), i64::from(y), i64::from(z));
        if x > MAX_MESH_GROUPS || y > MAX_MESH_GROUPS || z > MAX_MESH_GROUPS || x * y * z > MAX_TOTAL_GROUPS {
            return Err(GlError::invalid_value(format!("{func}: too many work groups")));
        }
        let total = x * y * z;
        if total == 0 {
            return Ok(());
        }
        let views = i64::from(layered::fb_view_count(self, self.framebuffers.draw));
        let per_view = if m.info.uses_view && views > 1 { views } else { 1 };
        // Internal state: buffers, programs, a vertex array; the application's bindings are restored afterwards.
        let saved_vao = self.vertex.bound;
        let saved_ssbo: Vec<_> = INTERNAL_BINDINGS.iter().map(|&i| self.indexed_buffer_binding(GL_SHADER_STORAGE_BUFFER, i as u32)).collect();
        let saved_targets: Vec<(u32, u32)> =
            [GL_SHADER_STORAGE_BUFFER, GL_DRAW_INDIRECT_BUFFER, GL_DISPATCH_INDIRECT_BUFFER].iter().map(|&t| (t, self.bound_buffer_name(t))).collect();
        if self.mesh.vao == 0 {
            match self.gen_vertex_arrays(1) {
                Ok(v) => self.mesh.vao = v[0],
                Err(e) => self.error(e),
            }
        }
        let declared_views = {
            let share = self.share_ref();
            let t = share.lock();
            t.program_opt(m.render).and_then(|p| p.layout.as_ref()).and_then(|l| l.stages.get(&ShaderStage::Vertex)).map(|s| s.num_views)
        };
        self.mesh_draw_inner(func, &m, [x, y, z], draw_id, per_view, views);
        if views > 0 {
            if let Some(d) = declared_views {
                self.mesh_set_num_views(m.render, d);
            }
        }
        self.programs.current_program = cur;
        let r = self.bind_vertex_array(saved_vao);
        self.record(r);
        for (k, b) in saved_ssbo.iter().enumerate() {
            let i = INTERNAL_BINDINGS[k] as u32;
            let r = match b {
                Some(b) if b.size >= 0 => self.bind_buffer_range(GL_SHADER_STORAGE_BUFFER, i, b.name, b.offset as i64, b.size),
                Some(b) => self.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, i, b.name),
                None => self.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, i, 0),
            };
            self.record(r);
        }
        for (t, name) in saved_targets {
            let r = self.bind_buffer(t, name);
            self.record(r);
        }
        Ok(())
    }

    /// The part of `mesh_draw` between saving and restoring the application's state.
    fn mesh_draw_inner(&mut self, func: &str, m: &MeshProgram, groups: [i64; 3], draw_id: u32, per_view: i64, views: i64) {
        let info = &m.info;
        let [x, y, z] = groups;
        let total = x * y * z;
        let vpp = info.prim.vpp();
        let mode = info.prim.mode();
        let mut cap = total;
        let mut args_buffer = 0u32;
        let dispatch = |ctx: &mut Context, x: i64, y: i64, z: i64| {
            let r = ctx.dispatch_compute(x as u32, y as u32, z as u32);
            ctx.record(r);
        };
        if let Some((task, t)) = &m.task {
            // Task work groups: their counts and payloads, then the table of mesh work groups and the indirect commands.
            self.mesh_buffer(CNT_BINDING, total * 16);
            if task.payload.is_some() || info.payload.is_some() {
                self.mesh_buffer(PAY_BINDING, total * m.pay_stride.max(16));
            }
            self.mesh_internal_uniform(*t, "_wm_drawid", draw_id);
            self.programs.current_program = *t;
            dispatch(self, x, y, z);
            self.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT);
            cap = self.mesh_capacity(m, total);
            self.mesh_buffer(OFF_BINDING, (total + 1) * 4);
            args_buffer = self.mesh_buffer(ARGS_BINDING, 32);
            if self.mesh.prep_program == 0 {
                let r = self.mesh_make_prep();
                match r {
                    Ok(id) => self.mesh.prep_program = id,
                    Err(e) => self.error(e),
                }
            }
            let prep = self.mesh.prep_program;
            self.mesh_internal_uniform(prep, "_wp_n", total as u32);
            self.mesh_internal_uniform(prep, "_wp_cap", cap as u32);
            self.mesh_internal_uniform(prep, "_wp_vc", (info.max_primitives * vpp) as u32);
            self.programs.current_program = prep;
            dispatch(self, 1, 1, 1);
            self.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);
            self.mesh_internal_uniform(m.compute, "_wt_ntask", total as u32);
        } else if info.payload.is_some() {
            self.mesh_buffer(PAY_BINDING, m.pay_stride.max(16));
        }
        self.mesh_buffer(VTX_BINDING, cap * per_view * info.max_vertices * m.vtx_stride);
        self.mesh_buffer(PRIM_BINDING, cap * per_view * info.max_primitives * m.prim_stride);
        self.mesh_internal_uniform(m.compute, "_wm_drawid", draw_id);
        self.programs.current_program = m.compute;
        if args_buffer != 0 {
            let r = self.bind_buffer(GL_DISPATCH_INDIRECT_BUFFER, args_buffer);
            self.record(r);
        }
        for v in 0..per_view {
            self.mesh_internal_uniform(m.compute, "_wm_view", v as u32);
            self.mesh_internal_uniform(m.compute, "_wm_gbase", (v * cap) as u32);
            if args_buffer != 0 {
                let r = self.dispatch_compute_indirect(0);
                self.record(r);
            } else {
                dispatch(self, x, y, z);
            }
        }
        self.memory_barrier(GL_SHADER_STORAGE_BARRIER_BIT);
        self.programs.current_program = m.render;
        self.mesh_internal_uniform(m.render, "_wm_vstride", if per_view > 1 { cap as u32 } else { 0 });
        let r = self.bind_vertex_array(self.mesh.vao);
        self.record(r);
        // OVR_multiview: the generated vertex shader serves any view count.
        if views > 0 {
            self.mesh_set_num_views(m.render, Some(views));
        }
        let r = if args_buffer != 0 {
            let r = self.bind_buffer(GL_DRAW_INDIRECT_BUFFER, args_buffer);
            self.record(r);
            let gpu = {
                let share = self.share_ref();
                let t = share.lock();
                t.buffers.get(args_buffer).and_then(|b| b.gpu()).map(|g| g.0)
            };
            match gpu {
                Some(g) => self.draw(
                    func,
                    mode,
                    DrawOpts { count: 1, indirect: Some(Arc::new(GpuIndirect::new(args_buffer, g, 16))), draw_id, ..DrawOpts::default() },
                ),
                None => Err(GlError::invalid_operation("indirect buffer has no storage")),
            }
        } else {
            self.draw(func, mode, DrawOpts { first: 0, count: total * info.max_primitives * vpp, draw_id, ..DrawOpts::default() })
        };
        self.record(r);
    }

    /// The internal program summing the task work groups (TS `PREP_SHADER`).
    fn mesh_make_prep(&mut self) -> GlResult<u32> {
        let sh = self.create_shader(GL_COMPUTE_SHADER)?;
        self.shader_source(sh, 1, &[prep_shader()])?;
        self.compile_shader(sh)?;
        let id = self.create_program();
        self.attach_shader(id, sh)?;
        self.link_program(id)?;
        self.delete_shader(sh)?;
        Ok(id)
    }
}
