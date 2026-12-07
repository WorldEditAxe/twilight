//! Tessellation transform feedback (TES outputs; a geometry shader's outputs are not captured) and
//! PRIMITIVES_GENERATED / TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN accounting. Vertex counts are known on the CPU
//! without a TCS; otherwise a prefix pass computes them on the GPU (output positions, query results read back
//! asynchronously, and a GPU-side vertex counter for further draws of the session). Port of `tessFeedback` of
//! `src/gl/draw/tessellation.ts`.

use gl_shader::linker::ModuleOptions;
use gl_shader::tessellation::{tess_output_prim, tess_output_verts, tess_prefix_module, tess_vertex_count_cpu, TesXfb, TesXfbItem, TESS_PARAMS_BYTES, TESS_PREFIX_HEADER};
use gl_shader::translator::ShaderStage;
use gpu::{buffer_usage, shader_stage};

use super::bindings::TsResources;
use super::emu_util::{Dispatch, RawBinding};
use super::tessellation::TessDraw;
use crate::enums::*;
use crate::{Context, GlError, GlResult};

impl Context {
    /// Counts and captures the output of the tessellation of a draw. `Ok(Some(captured))`: go on (`captured`: the
    /// evaluation shader ran in the capture pass, TS `tesCaptured`); `Ok(None)`: the draw must not go on.
    #[allow(clippy::too_many_lines)]
    pub(super) fn tess_feedback(&mut self, td: &mut TessDraw, known_count: i64, params_offset: u64) -> GlResult<Option<bool>> {
        let (func, stages) = (td.func, td.stages);
        let (Some(vs_prog), Some(tes_prog)) = (stages.vs, stages.tes) else { return Ok(Some(false)) };
        let ti = td.ti.clone();
        let total = td.total;
        let (x_active, x_paused, session, gpu_base, written0, prim_mode) = {
            let x = self.xfb.current();
            (x.active, x.paused, x.session, x.gpu_base, x.written, x.primitive_mode)
        };
        let xfb_on = x_active && !x_paused && stages.gs.is_none();
        // (With a geometry shader, PRIMITIVES_GENERATED counts its output primitives: see the geometry pass.)
        let gen_q = stages.gs.is_none() && self.queries.active_query(GL_PRIMITIVES_GENERATED).is_some();
        let wr_q = self.queries.active_query(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN).is_some();
        // Pipeline statistics: one TES invocation per tessellated vertex the draw evaluates (the vertices of every
        // output primitive); without a geometry shader, the primitives reach the clipper.
        let tes_q = self.queries.active_query(GL_TESS_EVALUATION_SHADER_INVOCATIONS).is_some();
        let clip_keys: Vec<u32> = if stages.gs.is_some() || self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) {
            Vec::new()
        } else {
            [GL_CLIPPING_INPUT_PRIMITIVES, GL_CLIPPING_OUTPUT_PRIMITIVES].into_iter().filter(|&k| self.queries.active_query(k).is_some()).collect()
        };
        if !xfb_on && !gen_q && !tes_q && clip_keys.is_empty() {
            return Ok(Some(false));
        }
        // A malformed/partially linked tessellation info must not turn into an
        // integer divide-by-zero while sizing transform-feedback output.  The
        // shader linker normally guarantees a positive output vertex count,
        // but GLES31 error paths can reach this code before that invariant is
        // established.
        let vpo = i64::from(tess_output_verts(&ti)).max(1);
        let exact = known_count;
        let mut cap_verts: i64 = 0;
        let mut bases = [0u32; 4];
        let mut info: Option<(Vec<u32>, Option<Vec<u32>>)> = None;
        if xfb_on {
            info = self.with_layout(tes_prog, |p, _| p.xfb.as_ref().map(|x| (x.strides.clone(), x.bindings.clone()))).flatten();
            let Some((strides, bindings)) = &info else {
                return Err(GlError::invalid_operation(format!("{func}: the current program has no transform feedback varyings")));
            };
            let want = match tess_output_prim(&ti) {
                "points" => GL_POINTS,
                "lines" => GL_LINES,
                _ => GL_TRIANGLES,
            };
            if prim_mode != want {
                return Err(GlError::invalid_operation(format!("{func}: the tessellation output primitive does not match the transform feedback primitive mode")));
            }
            let mut max_verts: i64 = i64::MAX;
            let share = self.share_ref();
            let t = share.lock();
            for (b, &stride) in strides.iter().enumerate() {
                let bp = bindings.as_ref().and_then(|x| x.get(b)).map_or(b, |&x| x as usize);
                if stride == 0 {
                    continue;
                }
                let bound = self.indexed_buffer(&t, GL_TRANSFORM_FEEDBACK_BUFFER, bp as i64).filter(|(_, buf)| buf.gpu().is_some());
                let Some((bd, buf)) = bound else {
                    return Err(GlError::invalid_operation(format!("{func}: no buffer bound to transform feedback binding {b}")));
                };
                let room = buf.size as i64 - bd.offset as i64;
                let size = (if bd.size < 0 { room } else { bd.size.min(room) }).max(0);
                max_verts = max_verts.min((size - written0[bp] as i64).div_euclid(i64::from(stride)));
                bases[b] = ((bd.offset + written0[bp]) >> 2) as u32;
            }
            cap_verts = (max_verts.min(0xffff_ffff) / vpo * vpo).clamp(0, 0xffff_ffff);
        }
        let xfb_strides: Vec<u32> = info.as_ref().map(|i| i.0.clone()).unwrap_or_default();
        let xfb_bindings: Option<Vec<u32>> = info.as_ref().and_then(|i| i.1.clone());
        let binding_of = |k: usize| xfb_bindings.as_ref().and_then(|b| b.get(k)).map_or(k, |&b| b as usize);
        let xfb = xfb_on && info.is_some();
        if exact >= 0 {
            // CPU-known counts.
            let gen = exact * total;
            let wr = if xfb { gen.min(cap_verts) } else { 0 };
            if gen_q {
                if let Some(q) = self.active_query_mut(GL_PRIMITIVES_GENERATED) {
                    q.cpu_count += (gen / vpo) as u64;
                }
            }
            if tes_q {
                if let Some(q) = self.active_query_mut(GL_TESS_EVALUATION_SHADER_INVOCATIONS) {
                    q.cpu_count += gen as u64;
                }
            }
            for &k in &clip_keys {
                if let Some(q) = self.active_query_mut(k) {
                    q.cpu_count += (gen / vpo) as u64;
                }
            }
            if xfb && wr_q {
                if let Some(q) = self.active_query_mut(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN) {
                    q.cpu_count += (wr / vpo) as u64;
                }
            }
            if !xfb || wr == 0 {
                return Ok(Some(false));
            }
        }
        // Prefix pass (GPU vertex offsets per patch).
        let use_gpu_base = xfb && exact < 0;
        let base_buf = if use_gpu_base {
            let _ = (gpu_base, session);
            self.xfb_gpu_base()
        } else {
            self.dummy_buffer(16)
        };
        const H: i64 = TESS_PREFIX_HEADER as i64;
        let need_reads = exact < 0 && (gen_q || (xfb && wr_q) || tes_q || !clip_keys.is_empty());
        let pre_size = ((H + total + 3) * 4) as u64;
        let pre_buf = self.words_buffer("tess prefix", buffer_usage::STORAGE | buffer_usage::COPY_SRC, pre_size, &[bases[0], bases[1], bases[2], bases[3], cap_verts as u32, u32::from(use_gpu_base), 0, 0], need_reads);
        let arena = self.stream.arena_buffer();
        let mut b = vec![
            RawBinding::uniform(0, arena).range(params_offset, TESS_PARAMS_BYTES as u64),
            RawBinding::rw(1, pre_buf),
            RawBinding::rw(3, base_buf),
        ];
        if let (Some(_), Some(pb)) = (td.patch_stride, td.patch_buf) {
            b.push(RawBinding::ro(2, pb));
        }
        let patch_stride = if td.has_tcs { td.patch_stride } else { None };
        let pkey = format!("tessprefix|{ti:?}|{patch_stride:?}");
        self.run_raw_compute(&pkey, "tess prefix", || tess_prefix_module(&ti, patch_stride), &b, Dispatch::One);
        if exact < 0 {
            let w = ((H + total + 1) * 4) as u64;
            if gen_q {
                self.queue_query_read(GL_PRIMITIVES_GENERATED, pre_buf, w, 1);
            }
            if xfb && wr_q {
                self.queue_query_read(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, pre_buf, ((H + total + 2) * 4) as u64, 1);
            }
            if tes_q {
                self.queue_query_read(GL_TESS_EVALUATION_SHADER_INVOCATIONS, pre_buf, w, vpo as u32);
            }
            for &k in &clip_keys {
                self.queue_query_read(k, pre_buf, w, 1);
            }
        }
        if need_reads {
            self.own_query_read_buffer(pre_buf);
        }
        if !xfb {
            return Ok(Some(false));
        }
        // Capture pass: the TES as a compute shader writing the captured outputs of every emitted vertex.
        let per_patch = if exact >= 0 { exact } else { tess_vertex_count_cpu(&ti, &[64.0; 4], &[64.0; 2]) as i64 };
        if per_patch == 0 {
            return Ok(Some(false));
        }
        let alias = self.xfb_alias(&xfb_strides, xfb_bindings.as_deref());
        self.draw.ts_res = Some(TsResources {
            params_offset,
            cache: td.cache_buf,
            cp: td.cp_buf,
            patch: td.patch_buf.unwrap_or(td.cache_buf),
            args: td.args_buf.unwrap_or(td.cache_buf),
            read_only: true,
            out: None,
            pre: Some(pre_buf),
        });
        let share = self.share_ref();
        self.draw.share_locked = true;
        let header = td.header;
        let pv = td.pv;
        let prep = (|| -> GlResult<Option<_>> {
            let mut guard = share.lock();
            let t: &mut crate::share::ShareTables = &mut guard;
            let l = self.tess_local(t, stages, pv).ok_or_else(|| GlError::invalid_operation(format!("{func}: the program is not linked")))?;
            let items: Vec<TesXfbItem> = t
                .program_opt(tes_prog)
                .and_then(|p| p.xfb.as_ref())
                .map(|x| x.items.iter().map(|it| TesXfbItem { buffer: it.buffer, offset: it.offset, acc: it.acc.clone(), ty: it.ty.clone() }).collect())
                .unwrap_or_default();
            let mut to = l.tes_options();
            to.xfb = Some(TesXfb { items, strides: xfb_strides.clone(), per_patch: per_patch as u32, alias: Some(alias.clone()) });
            let gen = |p: u32| t.program_opt(p).map_or(0, |x| x.link_generation);
            let tcs_key = stages.tcs.map_or("notcs".to_string(), |p| format!("{p}:{}", gen(p)));
            let key = format!("tesxfb|{tcs_key}|{vs_prog}:{}|{pv}|{per_patch}", gen(vs_prog));
            let m = self.stage_module(t, tes_prog, ShaderStage::TessEvaluation, ModuleOptions { group: 0, tes: Some(to), ..ModuleOptions::default() }, &key)?;
            let uoff = self.uniform_slot(t, tes_prog, &header)?;
            let bnd = self.stage_bindings(t, tes_prog, &m.info, shader_stage::COMPUTE, uoff, &mut td.written, func, None, &gpu::FxHashSet::default())?;
            Ok(bnd.map(|b| (m, b)))
        })();
        self.draw.share_locked = false;
        self.draw.ts_res = None;
        let Some((m, bnd)) = prep? else { return Ok(None) };
        self.run_stage_compute(&m, &bnd, "tx", "tesxfb", Dispatch::Threads((total * per_patch) as u64));
        // The capture pass ran the TES once per vertex, with its storage / image / atomic side effects.
        let w = td.written.clone();
        self.mark_gpu_written(&w);
        for (k, &stride) in xfb_strides.iter().enumerate() {
            if stride != 0 {
                let name = self.xfb.current().bindings.get(binding_of(k)).map_or(0, |x| x.name);
                self.buffer_written_by_gpu(name);
            }
        }
        let wrote = if exact >= 0 { (exact * total).min(cap_verts) } else { 0 };
        for (k, &stride) in xfb_strides.iter().enumerate() {
            self.xfb.current_mut().written[binding_of(k)] += wrote as u64 * u64::from(stride);
        }
        let x = self.xfb.current_mut();
        x.vertices += if exact >= 0 { wrote as u64 } else { 0 };
        x.primitives += (wrote / vpo) as u64;
        Ok(Some(true))
    }
}
