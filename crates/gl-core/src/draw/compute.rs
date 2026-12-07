//! `glDispatchCompute*` and the memory barriers. Port of `src/gl/draw/compute.ts`.

use std::collections::HashSet;

use gpu::{buffer_usage, shader_stage, Command, ComputePipelineDesc, ProgrammableStage};
use gl_shader::linker::ModuleOptions;
use gl_shader::translator::ShaderStage;

use crate::enums::*;
use crate::{Context, GlError, GlResult};

impl Context {
    /// Dispatches the current program's compute shader (TS `dispatch`). `indirect`: the command's buffer name and
    /// byte offset (GPU-readable; counts come from the buffer); `group_size`: ARB_compute_variable_group_size.
    pub(crate) fn dispatch(&mut self, func: &str, x: u32, y: u32, z: u32, indirect: Option<(u32, u64)>, group_size: Option<[i64; 3]>) -> GlResult<()> {
        // (A dispatch predicated by conditional rendering arms the stream's gate: disarmed when it is done.)
        self.with_gate_scope(|c| c.dispatch_scoped(func, x, y, z, indirect, group_size))
    }

    fn dispatch_scoped(&mut self, func: &str, x: u32, y: u32, z: u32, indirect: Option<(u32, u64)>, group_size: Option<[i64; 3]>) -> GlResult<()> {
        self.scrub_sparse();
        self.upgrade_active_mixed_images();
        let stages = self.active_stages();
        let Some(cs) = stages.cs else {
            return Err(GlError::invalid_operation(format!("{func}: no active program with a compute shader")));
        };
        // GL_ARB_compute_variable_group_size: variable-size programs dispatch with glDispatchComputeGroupSizeARB only.
        let variable = self.with_layout(cs, |_, l| l.variable_group_size).unwrap_or(false);
        if variable != group_size.is_some() {
            return Err(GlError::invalid_operation(format!("{func}: the program has a {} work group size", if variable { "variable" } else { "fixed" })));
        }
        let lim = self.adapter.limits();
        if let Some(g) = group_size {
            // (Larger than the device's: `virtual_workgroup`, as for a fixed size.)
            let max = [lim.max_compute_workgroup_size_x.max(1024), lim.max_compute_workgroup_size_y.max(1024), lim.max_compute_workgroup_size_z.max(1024)];
            if g.iter().zip(max).any(|(&v, m)| v <= 0 || v as u64 > m) {
                return Err(GlError::invalid_value(format!("{func}: work group size outside GL_MAX_COMPUTE_VARIABLE_GROUP_SIZE_ARB")));
            }
            if (g[0] * g[1] * g[2]) as u64 > lim.max_compute_invocations_per_workgroup.max(1024) {
                return Err(GlError::invalid_value(format!("{func}: work group size exceeds GL_MAX_COMPUTE_VARIABLE_GROUP_INVOCATIONS_ARB")));
            }
        }
        let max = lim.max_compute_workgroups_per_dimension;
        if indirect.is_none() && (u64::from(x) > max || u64::from(y) > max || u64::from(z) > max) {
            return Err(GlError::invalid_value(format!("{func}: work group count exceeds GL_MAX_COMPUTE_WORK_GROUP_COUNT")));
        }
        if indirect.is_none() && (x == 0 || y == 0 || z == 0) {
            return Ok(());
        }
        // DispatchCompute* are rendering commands discarded by conditional rendering (GL 4.6 10.9).
        if self.conditional_dispatch_discards() {
            return Ok(());
        }
        if self.query_active(GL_COMPUTE_SHADER_INVOCATIONS) {
            let ls = group_size.or_else(|| self.with_layout(cs, |_, l| l.workgroup_size)).unwrap_or([1, 1, 1]);
            self.count_compute_invocations([x, y, z], ls[0] * ls[1] * ls[2], indirect);
        }
        self.end_pass();
        self.get_encoder();
        self.sync_sampled_buffer_textures(&[cs]);
        let buffered = self.prepare_buffered_images(&[cs]);
        let header = self.make_header(0, 0, 0, 1, None);
        if self.stream.arena_remaining() < 512 * 1024 {
            self.submit();
        }
        // A workgroup larger than the device's is several of the device's.
        let size = group_size.map(|g| [g[0] as i64, g[1] as i64, g[2] as i64]).or_else(|| self.with_layout(cs, |_, l| l.workgroup_size)).unwrap_or([1, 1, 1]);
        let limits = self.compute_limits();
        let many = gl_shader::linker::virtual_workgroup(size, limits.0, limits.1).map_or([1, 1, 1], |v| v.1);
        self.draw.dispatch_workgroups = if indirect.is_some() { None } else { Some(u64::from(x) * u64::from(y) * u64::from(z)) };
        let (x, y, z) = (x * many[0] as u32, y * many[1] as u32, z * many[2] as u32);
        let share = self.share_ref();
        self.draw.share_locked = true;
        let prep = {
            let mut guard = share.lock();
            let t: &mut crate::share::ShareTables = &mut guard;
            let r = (|| -> GlResult<Option<_>> {
                let uoff = self.uniform_slot(t, cs, &header)?;
                let mut opts = ModuleOptions { group: 0, ..ModuleOptions::default() };
                let key = match group_size {
                    Some(g) => {
                        opts.workgroup_size = Some(g);
                        format!("wg{}x{}x{}", g[0], g[1], g[2])
                    }
                    None => String::new(),
                };
                let module = self.stage_module(t, cs, ShaderStage::Compute, opts, &key)?;
                let mut written: HashSet<u32> = HashSet::new();
                self.draw.atomic_unpack.clear();
                let attached = gpu::FxHashSet::default();
                // (One group: the default block takes one dynamic buffer of its limits, the blocks of buffer ranges the rest.)
                let dynamic = self.dynamic_buffers(1, 1, 1);
                let Some(b) = self.stage_bindings_with(t, cs, &module.info, shader_stage::COMPUTE, uoff, &mut written, func, None, &attached, dynamic)? else { return Ok(None) };
                Ok(Some((module, b, written)))
            })();
            r
        };
        self.draw.share_locked = false;
        let Some((module, b, mut written)) = prep? else { return Ok(()) };
        let lkey = super::util::concat(&["c:", &b.layout_key]);
        let bgl = self.bind_group_layout_of(&b.entries, &lkey);
        let pl = self.pipeline_layout_of(&[bgl.clone()], &lkey);
        let mut key = String::with_capacity(b.layout_key.len() + 12);
        super::util::push_uint(&mut key, u64::from(module.module.id().0));
        key.push('|');
        key.push_str(&b.layout_key);
        let pipeline = match self.draw.compute_pipelines.get(&key) {
            Some(p) => p.clone(),
            None => {
                let desc = ComputePipelineDesc { label: "Twilight compute".into(), layout: pl.id(), compute: ProgrammableStage { module: module.module.id(), entry_point: "main".into() } };
                let p = self.draw.cache.compute_pipeline(&self.adapter, &desc, &pl, &module.module);
                self.draw.compute_pipelines.insert(key, p.clone());
                p
            }
        };
        let group = self.bind_group_of(&bgl, &lkey, &b.resources, &b.res_key);
        // An indirect buffer the shader also writes (a read-write storage binding) cannot be the indirect argument of
        // the same dispatch in WebGPU: dispatch from a copy of the command.
        let mut ind: Option<(gpu::BufferId, u64)> = None;
        let mut split_table: Option<(gpu::BufferId, u32)> = None;
        if let Some((name, off)) = indirect {
            let g = self.share.lock().buffers.get(name).and_then(|b| b.gpu()).ok_or_else(|| GlError::invalid_operation(format!("{func}: indirect buffer has no storage")))?;
            if many != [1, 1, 1] {
                // (The counts of the command are of the workgroups the shader asks for.)
                let usage = buffer_usage::INDIRECT | buffer_usage::COPY_DST | buffer_usage::STORAGE | buffer_usage::COPY_SRC;
                let copy = self.stream.temp_buffer("dispatch indirect copy", 16, usage);
                self.stream.command(Command::CopyBufferToBuffer { src: g.0, src_offset: off, dst: copy, dst_offset: 0, size: 12 });
                // (How far the command can ask is known only on the GPU: dispatches for all it can ask, those past it of no workgroups, each told where it starts.)
                let most = self.limits().max_compute_workgroups_per_dimension.max(1) as u32;
                let knob = |n: &str| std::env::var(n).ok().and_then(|v| v.parse::<u32>().ok());
                let most = knob("TWILIGHT_MAX_WORKGROUP_COUNT").map_or(most, |k| k.clamp(1, most));
                let worst = knob("TWILIGHT_MAX_INDIRECT_COUNT").unwrap_or(65535).max(1);
                let [mx, my, mz] = many.map(|m| m as u32);
                let piece = |m: u32| (most / m).max(1) * m;
                let (px, py, pz) = (piece(mx), piece(my), piece(mz));
                let parts = |m: u32, p: u32| (worst * m).div_ceil(p);
                let (nx, ny, nz) = (parts(mx, px), parts(my, py), parts(mz, pz));
                let count = nx * ny * nz;
                let table = self.stream.temp_buffer("dispatches of an indirect command", u64::from(count) * 64, buffer_usage::INDIRECT | buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
                self.run_raw_compute(
                    &format!("indirect-split|{mx}|{my}|{mz}|{px}|{py}|{pz}|{nx}|{ny}|{nz}"),
                    "dispatches of an indirect command of a large workgroup",
                    || gl_shader::tag_wgsl!(
                        "the dispatches that make an indirect dispatch of a workgroup larger than the device's: the device's counts of each, where it starts, and the counts in all.",
                        format!(
                            "@group(0) @binding(0) var<storage, read> c: array<u32, 3>;\n@group(0) @binding(1) var<storage, read_write> t: array<u32>;\n@compute @workgroup_size(1) fn main() {{\n  let all = vec3<u32>(c[0] * {mx}u, c[1] * {my}u, c[2] * {mz}u);\n  let p = vec3<u32>({px}u, {py}u, {pz}u);\n  for (var z = 0u; z < {nz}u; z++) {{ for (var y = 0u; y < {ny}u; y++) {{ for (var x = 0u; x < {nx}u; x++) {{\n    let i = ((z * {ny}u + y) * {nx}u + x) * 16u;\n    let o = vec3<u32>(x, y, z) * p;\n    let n = min(max(all, o) - o, p);\n    t[i] = n.x; t[i + 1u] = n.y; t[i + 2u] = n.z;\n    t[i + 4u] = o.x; t[i + 5u] = o.y; t[i + 6u] = o.z;\n    t[i + 8u] = all.x; t[i + 9u] = all.y; t[i + 10u] = all.z;\n  }} }} }}\n}}\n"
                        )
                    ),
                    &[super::emu_util::RawBinding::ro(0, copy), super::emu_util::RawBinding::rw(1, table)],
                    super::emu_util::Dispatch::One,
                );
                split_table = Some((table, count));
                ind = Some((copy, 0));
            } else if written.contains(&name) {
                let copy = self.stream.temp_buffer("dispatch indirect copy", 16, buffer_usage::INDIRECT | buffer_usage::COPY_DST);
                self.stream.command(Command::CopyBufferToBuffer { src: g.0, src_offset: off, dst: copy, dst_offset: 0, size: 12 });
                ind = Some((copy, 0));
            } else {
                ind = Some((g.0, off));
            }
        }
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: b.dynamic_offsets.clone() });
        let virtual_base = self.draw.virtual_base.take();
        if let (Some((table, count)), Some(base)) = (split_table, virtual_base) {
            for i in 0..count {
                let at = u64::from(i) * 64;
                self.stream.end_pass();
                self.stream.command(Command::CopyBufferToBuffer { src: table, src_offset: at + 16, dst: base, dst_offset: 0, size: 32 });
                self.stream.begin_compute_pass();
                self.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
                self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: b.dynamic_offsets.clone() });
                self.stream.pass_command(Command::DispatchIndirect { buffer: table, offset: at });
            }
            ind = None;
        }
        match (ind, virtual_base.filter(|_| split_table.is_none())) {
            (Some((buffer, offset)), base) => {
                if let Some(base) = base {
                    // (The real counts of the command, for what the shader tells its invocations.)
                    self.stream.end_pass();
                    self.stream.command(Command::CopyBufferToBuffer { src: buffer, src_offset: offset, dst: base, dst_offset: 16, size: 12 });
                    self.stream.begin_compute_pass();
                    self.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
                    self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: b.dynamic_offsets.clone() });
                }
                self.stream.pass_command(Command::DispatchIndirect { buffer, offset });
            }
            (None, Some(base)) => {
                // A workgroup that is several of the device's: as many dispatches as the device's counts take, each told where it starts.
                let most = self.limits().max_compute_workgroups_per_dimension.max(1) as u32;
                let most = std::env::var("TWILIGHT_MAX_WORKGROUP_COUNT").ok().and_then(|v| v.parse::<u32>().ok()).map_or(most, |k| k.clamp(1, most));
                // (The device's workgroups of one of the shader's are in one dispatch: a barrier holds them together.)
                let piece = |m: i64| (most / m as u32).max(1) * m as u32;
                let (px, py, pz) = (piece(many[0]), piece(many[1]), piece(many[2]));
                let mut oz = 0;
                while oz < z.max(1) {
                    let cz = (z - oz).min(pz);
                    let mut oy = 0;
                    while oy < y.max(1) {
                        let cy = (y - oy).min(py);
                        let mut ox = 0;
                        while ox < x.max(1) {
                            let cx = (x - ox).min(px);
                            self.stream.end_pass();
                            let words: Vec<u8> = [ox, oy, oz, 0, x, y, z, 0].iter().flat_map(|v: &u32| v.to_le_bytes()).collect();
                            let (src, src_offset) = self.stream.stage(&words, 256);
                            self.stream.command(Command::CopyBufferToBuffer { src, src_offset, dst: base, dst_offset: 0, size: 32 });
                            self.stream.begin_compute_pass();
                            self.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
                            self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: b.dynamic_offsets.clone() });
                            self.stream.pass_command(Command::Dispatch { x: cx, y: cy, z: cz });
                            ox += px;
                        }
                        oy += py;
                    }
                    oz += pz;
                }
            }
            (None, None) if split_table.is_some() => {}
            (None, None) => self.stream.pass_command(Command::Dispatch { x, y, z }),
        }
        self.stream.end_pass();
        for c in std::mem::take(&mut self.draw.atomic_unpack) {
            self.stream.command(c);
        }
        for w in written.drain() {
            self.buffer_written_by_gpu(w);
        }
        if let Some(w) = buffered {
            self.finish_buffered_images(w);
        }
        Ok(())
    }

    /// `glDispatchCompute`.
    pub fn dispatch_compute(&mut self, x: u32, y: u32, z: u32) -> GlResult<()> {
        if self.blackhole() {
            return Ok(());
        }
        self.perf_stats_mut().dispatches += 1;
        self.prepare_draw_resources();
        self.dispatch("glDispatchCompute", x, y, z, None, None)
    }

    /// `glDispatchComputeGroupSizeARB`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_compute_group_size(&mut self, x: u32, y: u32, z: u32, sx: u32, sy: u32, sz: u32) -> GlResult<()> {
        self.dispatch("glDispatchComputeGroupSizeARB", x, y, z, None, Some([i64::from(sx), i64::from(sy), i64::from(sz)]))
    }

    /// `glDispatchComputeIndirect`: GL 4.6 section 19.1: INVALID_VALUE for a negative / unaligned offset;
    /// INVALID_OPERATION without a buffer or when the command would read past its end.
    pub fn dispatch_compute_indirect(&mut self, indirect: i64) -> GlResult<()> {
        if indirect < 0 || indirect % 4 != 0 {
            return Err(GlError::invalid_value("glDispatchComputeIndirect: offset must be a non-negative multiple of 4"));
        }
        let name = self.bound_buffer_name(GL_DISPATCH_INDIRECT_BUFFER);
        let size = self.share.lock().buffers.get(name).filter(|b| b.gpu.is_some()).map(|b| b.size);
        let Some(size) = size else {
            return Err(GlError::invalid_operation("glDispatchComputeIndirect: no GL_DISPATCH_INDIRECT_BUFFER bound"));
        };
        if indirect as u64 + 12 > size {
            return Err(GlError::invalid_operation("glDispatchComputeIndirect: the command is beyond the end of the buffer"));
        }
        if self.blackhole() {
            return Ok(());
        }
        self.perf_stats_mut().dispatches += 1;
        self.prepare_draw_resources();
        self.dispatch("glDispatchComputeIndirect", 0, 0, 0, Some((name, indirect as u64)), None)
    }

    /// `glMemoryBarrier`: WebGPU synchronizes between passes automatically. Writes from draws in the same render
    /// pass are not visible to later draws of that pass, so end it.
    pub fn memory_barrier(&mut self, barriers: u32) {
        self.end_pass();
        if barriers & GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT != 0 {
            crate::buffers::client_mapped_barrier(self);
        }
    }

    /// `glTextureBarrier`.
    pub fn texture_barrier(&mut self) {
        self.end_pass();
    }
}
