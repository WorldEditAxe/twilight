//! Transform feedback of geometry shader outputs and GS primitive queries: primitive counts are only known on the GPU
//! (prefix pass; results read back asynchronously; GPU-side vertex counter). Port of `gsFeedback` of
//! `src/gl/draw/geometry.ts`.

use gl_shader::linker::geometry::{gs_record_layout, gs_xfb_modules, GsXfbItem, GS_PARAMS_BYTES};
use gl_shader::translator::stage_types::{GeometryInfo, GsOutput};
use gl_shader::translator::ShaderStage;
use gpu::{buffer_usage, BufferId};

use super::emu_util::{Dispatch, RawBinding};
use super::geometry::RecInfo;
use crate::enums::*;
use crate::{Context, GlError, GlResult};

/// Key of the active query of `target` on vertex stream `s`.
fn qk(target: u32, s: usize) -> u32 {
    if s > 0 {
        target + s as u32 * 0x10000
    } else {
        target
    }
}

impl Context {
    /// Counts and captures the output of the geometry shader pass. `false`: the draw must not go on (an error was
    /// returned instead when it is one).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(super) fn gs_feedback(
        &mut self,
        func: &str,
        gs_prog: u32,
        gi: &GeometryInfo,
        rec: &RecInfo,
        ipi: i64,
        total: i64,
        params_offset: u64,
        idx_buf: BufferId,
        out_buf: BufferId,
        stream_bases: &[i64],
    ) -> GlResult<bool> {
        let _ = rec;
        let (xfb_on, session, gpu_base, written0) = {
            let x = self.xfb.current();
            (x.active && !x.paused, x.session, x.gpu_base, x.written)
        };
        let per0: i64 = match gi.output {
            GsOutput::TriangleStrip => 3,
            GsOutput::LineStrip => 2,
            _ => 1,
        };
        let info = if xfb_on {
            self.with_layout(gs_prog, |p, _| p.xfb.as_ref().map(|x| (x.strides.clone(), x.bindings.clone()))).flatten()
        } else {
            None
        };
        if xfb_on {
            let Some((strides, bindings)) = &info else {
                return Err(GlError::invalid_operation(format!("{func}: the current program has no transform feedback varyings")));
            };
            let want = match per0 {
                3 => GL_TRIANGLES,
                2 => GL_LINES,
                _ => GL_POINTS,
            };
            if self.xfb.current().primitive_mode != want {
                return Err(GlError::invalid_operation(format!("{func}: the geometry shader output primitive does not match the transform feedback primitive mode")));
            }
            for (b, &stride) in strides.iter().enumerate() {
                let bp = bindings.as_ref().and_then(|x| x.get(b)).map_or(b, |&x| x as usize);
                if stride != 0 {
                    let name = self.xfb.current().bindings.get(bp).map_or(0, |x| x.name);
                    if self.buffer_gpu(name).is_none() {
                        return Err(GlError::invalid_operation(format!("{func}: no buffer bound to transform feedback binding {b}")));
                    }
                }
            }
            if gpu_base.is_none_or(|g| g.session != session) {
                self.xfb_gpu_base();
            }
        }
        let base_buf = if xfb_on { self.xfb.current().gpu_base.map(|g| g.buffer) } else { None };
        let (strides, bindings): (Vec<u32>, Option<Vec<u32>>) = match (xfb_on, &info) {
            (true, Some((s, b))) => (s.clone(), b.clone()),
            _ => (Vec::new(), None),
        };
        let binding_of = |k: usize| bindings.as_ref().and_then(|b| b.get(k)).map_or(k, |&b| b as usize);
        let streams = 1 + stream_bases.len();
        const H: i64 = 8;
        let arena = self.stream.arena_buffer();
        for s in 0..streams {
            // Streams 1-3 are point lists of max_vertices entries per invocation at their index buffer region.
            let per = if s > 0 { 1 } else { per0 };
            let ipi_s = if s > 0 { gi.max_vertices } else { ipi };
            let base = if s > 0 { stream_bases[s - 1] } else { 0 };
            let gen_q = self.queries.active_query(qk(GL_PRIMITIVES_GENERATED, s)).is_some();
            let wr_q = self.queries.active_query(qk(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, s)).is_some();
            // Pipeline statistics: primitives emitted by the geometry shader (every stream); stream 0 is rasterized.
            let mut stat_keys: Vec<u32> = vec![GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED];
            if s == 0 && self.state.enabled(GL_RASTERIZER_DISCARD) != Some(true) {
                stat_keys.extend([GL_CLIPPING_INPUT_PRIMITIVES, GL_CLIPPING_OUTPUT_PRIMITIVES]);
            }
            let stat_keys: Vec<u32> = stat_keys.into_iter().filter(|&k| self.queries.active_query(k).is_some()).collect();
            let mut ov_keys: Vec<u32> = vec![qk(GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW, s)];
            if xfb_on {
                ov_keys.push(GL_TRANSFORM_FEEDBACK_OVERFLOW);
            }
            let ov_keys: Vec<u32> = ov_keys.into_iter().filter(|&k| self.queries.active_query(k).is_some()).collect();
            // The captured items of this stream (their types hold shared values: the modules are built under the
            // share lock).
            let share = self.share_ref();
            let (n_items, buffers, mods) = {
                let t = share.lock();
                let prog = t.program_opt(gs_prog);
                let gst = prog.and_then(|p| p.layout.as_ref()).and_then(|l| l.stages.get(&ShaderStage::Geometry).cloned());
                let items: Vec<gl_shader::pulling::CaptureItem> = if xfb_on {
                    prog.and_then(|p| p.xfb.as_ref()).map(|x| x.items.iter().filter(|it| it.stream.unwrap_or(0) as usize == s).cloned().collect()).unwrap_or_default()
                } else {
                    Vec::new()
                };
                let mut buffers: Vec<u32> = Vec::new();
                for it in &items {
                    if !buffers.contains(&it.buffer) {
                        buffers.push(it.buffer);
                    }
                }
                if !xfb_on && !gen_q && stat_keys.is_empty() {
                    (0usize, buffers, None)
                } else {
                    let alias = self.xfb_alias(&strides, bindings.as_deref());
                    let record = gst.as_ref().map(|g| gs_record_layout(g));
                    let gitems: Vec<GsXfbItem> = items.iter().map(|it| GsXfbItem { buffer: i64::from(it.buffer), offset: i64::from(it.offset), acc: it.acc.clone(), ty: it.ty.clone() }).collect();
                    let mods = record.map(|r| {
                        gs_xfb_modules(&r, per, ipi_s, &gitems, &strides.iter().map(|&x| i64::from(x)).collect::<Vec<_>>(), s as i64, &alias.iter().map(|&x| i64::from(x)).collect::<Vec<_>>())
                    });
                    (items.len(), buffers, mods.map(|m| (m, alias)))
                }
            };
            let Some(((prefix, capture), alias)) = mods else { continue };
            let xfb = xfb_on && info.is_some();
            // Capacity of the buffers of this stream's items.
            let mut cap_verts: i64 = 0xffff_ffff;
            let mut bases = [0u32; 4];
            {
                let t = share.lock();
                for &b in &buffers {
                    let bp = binding_of(b as usize);
                    let Some((bd, buf)) = self.indexed_buffer(&t, GL_TRANSFORM_FEEDBACK_BUFFER, bp as i64) else { continue };
                    let room = buf.size as i64 - bd.offset as i64;
                    let size = (if bd.size < 0 { room } else { bd.size.min(room) }).max(0);
                    let stride = i64::from(strides[b as usize]);
                    if stride > 0 {
                        cap_verts = cap_verts.min(((size - written0[bp] as i64) / stride).max(0));
                    }
                    bases[b as usize] = ((bd.offset + written0[bp]) >> 2) as u32;
                }
            }
            cap_verts = if cap_verts >= 0xffff_ffff { 0xffff_ffff } else { cap_verts / per * per };
            if !xfb {
                cap_verts = 0;
            }
            let need_reads = gen_q || !stat_keys.is_empty() || (xfb && wr_q) || (xfb && n_items > 0 && !ov_keys.is_empty());
            let pre_size = ((H + total + 4) * 4) as u64;
            let pre_buf = self.words_buffer("gs xfb prefix", buffer_usage::STORAGE | buffer_usage::COPY_SRC, pre_size, &[bases[0], bases[1], bases[2], bases[3], cap_verts as u32, u32::from(xfb), 0, 0], need_reads);
            let idx_size = (total * ipi_s * 4).max(4) as u64;
            let idx_off = (base * 4) as u64;
            let params = RawBinding::uniform(0, arena).range(params_offset, GS_PARAMS_BYTES as u64);
            let base_binding = match (xfb, base_buf) {
                (true, Some(b)) => b,
                _ => self.dummy_buffer(16),
            };
            self.run_raw_compute(
                &format!("gsxfb-prefix|{per}|{ipi_s}|{s}"),
                "gsxfb-prefix",
                || prefix,
                &[params, RawBinding::ro(1, idx_buf).range(idx_off, idx_size), RawBinding::rw(2, pre_buf), RawBinding::rw(3, base_binding)],
                Dispatch::One,
            );
            if gen_q {
                self.queue_query_read(qk(GL_PRIMITIVES_GENERATED, s), pre_buf, ((H + total + 1) * 4) as u64, 1);
            }
            for &k in &stat_keys {
                self.queue_query_read(k, pre_buf, ((H + total + 1) * 4) as u64, 1);
            }
            if xfb && wr_q {
                self.queue_query_read(qk(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, s), pre_buf, ((H + total + 2) * 4) as u64, 1);
            }
            if xfb && n_items > 0 {
                for &k in &ov_keys {
                    self.queue_query_read(k, pre_buf, ((H + total + 3) * 4) as u64, 1);
                }
            }
            if need_reads {
                self.own_query_read_buffer(pre_buf);
            }
            if !xfb || n_items == 0 {
                continue;
            }
            // The capture pass.
            let gen = self.with_layout(gs_prog, |p, _| p.link_generation).unwrap_or(0);
            let item_key = {
                let t = share.lock();
                let items = t.program_opt(gs_prog).and_then(|p| p.xfb.as_ref()).map(|x| x.items.iter().map(|i| (i.acc.clone(), i.buffer, i.offset)).collect::<Vec<_>>()).unwrap_or_default();
                format!("{items:?}")
            };
            let key = format!(
                "gsxfb-capture|{gs_prog}:{gen}|{per}|{ipi_s}|{s}|{item_key}|{}|{}",
                strides.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
                alias.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
            );
            let mut bindings_raw = vec![
                RawBinding::uniform(0, arena).range(params_offset, GS_PARAMS_BYTES as u64),
                RawBinding::ro(1, idx_buf).range(idx_off, idx_size),
                RawBinding::ro(2, out_buf),
                RawBinding::ro(3, pre_buf),
            ];
            let mut seen: Vec<u32> = Vec::new();
            let mut wrote: Vec<u32> = Vec::new();
            for &b in &buffers {
                let a = alias[b as usize];
                if seen.contains(&a) {
                    continue;
                }
                seen.push(a);
                let name = self.xfb.current().bindings.get(binding_of(a as usize)).map_or(0, |x| x.name);
                let Some((gbuf, _, _)) = self.buffer_gpu(name) else { continue };
                bindings_raw.push(RawBinding::rw(4 + a, gbuf));
                wrote.push(name);
            }
            let threads = total * (ipi_s / per).max(1);
            self.run_raw_compute(&key, "gsxfb-capture", || capture, &bindings_raw, Dispatch::Threads(threads.max(1) as u64));
            for &b in &buffers {
                let name = self.xfb.current().bindings.get(binding_of(b as usize)).map_or(0, |x| x.name);
                self.buffer_written_by_gpu(name);
            }
            let _ = wrote;
        }
        Ok(true)
    }
}
