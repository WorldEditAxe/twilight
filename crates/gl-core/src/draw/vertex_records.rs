//! The vertex record pass of a draw: a vertex shader with side effects (storage / image writes, atomics) or spilled
//! varyings runs once per sequence element as a compute pass writing vertex records, and the draw pulls from the
//! records. Port of the vertex record section of `drawBody` (`src/gl/draw/draw.ts`), the discarded-draw side effect
//! pass, and `pullIndirectArgs` (`src/gl/draw/vertex-input.ts`).

use gl_shader::linker::stage_module::vertex_side_effects;
use gl_shader::linker::vertex::vertex_outputs;
use gl_shader::linker::{fit_key, spilled_varyings, ModuleOptions};
use gl_shader::pulling::{vertex_record_stride, PullConfig, PullIndex, PullOutput};
use gl_shader::translator::ShaderStage;

use super::types::{DrawOpts, IndCtx, PullPlan};
use super::vertex_input::ForcePull;
use super::vxq_hooks::VaoSnapshot;
use crate::mappings::DrawMode;
use crate::share::ShareTables;
use crate::xfb::capture::{capture_transform_feedback, capture_with_records, Capture, CaptureItems, RecordSpec};
use crate::{Context, GlError, GlResult};

/// What the options of the record module derive from (rebuilt under the share lock, where gl-shader values live).
#[derive(Clone, Debug)]
pub struct RecordCfg {
    pub vs_prog: u32,
    pub fs_prog: Option<u32>,
    /// Inter-stage variables the clip distances / point size take.
    pub clip_slots: i64,
    /// The pull configuration of the draw.
    pub draw_pull: PullConfig,
}

/// The record module's options (TS `recOpts`) and key, and the record layout.
pub struct RecordOptions {
    pub opts: ModuleOptions,
    pub key: String,
    /// Words per vertex record.
    pub stride: u32,
    pub spilled: bool,
    /// How each word of a record is interpolated between vertices (`clip_record_pass`): 0 perspective-correct, 1 flat (the
    /// provoking vertex's), 2 linear in window space.
    pub kinds: Vec<u32>,
}

impl RecordCfg {
    /// Under the share lock: the varyings of the draw fitted as the plain path fits them, the extras, and the key.
    pub(crate) fn options(&self, ctx: &Context, t: &ShareTables) -> GlResult<RecordOptions> {
        self.options_impl(ctx, t, false)
    }

    /// Whether the draw's varyings are spilled (what [`Context::needs_vertex_records`] asks): the options without their key and
    /// record layout.
    fn spilled(&self, ctx: &Context, t: &ShareTables) -> GlResult<bool> {
        Ok(self.options_impl(ctx, t, true)?.spilled)
    }

    fn options_impl(&self, ctx: &Context, t: &ShareTables, spilled_only: bool) -> GlResult<RecordOptions> {
        let (vsl, fsl) = ctx.stage_pair(t, self.vs_prog, self.fs_prog).ok_or_else(|| GlError::invalid_operation("the program is not linked"))?;
        let vs = vsl.stages.get(&ShaderStage::Vertex).cloned().ok_or_else(|| GlError::invalid_operation("no vertex stage"))?;
        let fs = fsl.as_ref().and_then(|l| l.stages.get(&ShaderStage::Fragment).cloned());
        if spilled_only {
            // The varyings of the last draw with these stages and this key (`prepare_draw_state` keeps them).
            let memo = fs.as_deref().zip(fsl.as_ref()).zip(self.fs_prog.and_then(|p| t.program_opt(p))).and_then(|((fs, fsl), prog)| {
                let key = ctx.spill_key(fs, self.clip_slots, Some(&self.draw_pull));
                let memo = prog.varyings_memo.borrow();
                memo.as_ref().filter(|m| m.key == key && std::rc::Rc::ptr_eq(&m.vsl, &vsl) && std::rc::Rc::ptr_eq(&m.fsl, fsl)).map(|m| m.spilled)
            });
            if let Some(spilled) = memo {
                return Ok(RecordOptions { opts: ModuleOptions::default(), key: String::new(), stride: 0, spilled, kinds: Vec::new() });
            }
        }
        let base = ctx.base_varyings(self.vs_prog, self.fs_prog, &vsl, &vs, fs.as_deref())?;
        let pull = Some(&self.draw_pull);
        let mut varyings = base.clone();
        let mut extras = ctx.varying_extras(&vs, fs.as_deref(), &varyings, pull, false);
        if let Some(fs) = &fs {
            varyings = ctx.fit_draw_varyings(&vs, fs, &base, &extras, self.clip_slots, true);
            if fit_key(&varyings) != fit_key(&base) {
                extras = ctx.varying_extras(&vs, Some(fs), &varyings, pull, false);
            }
        }
        let spilled = spilled_varyings(&varyings).is_some();
        if spilled_only {
            return Ok(RecordOptions { opts: ModuleOptions::default(), key: String::new(), stride: 0, spilled, kinds: Vec::new() });
        }
        let vary_key = format!(
            "{}{}",
            match (&fs, self.fs_prog) {
                (None, _) => "nofs".to_string(),
                (Some(_), Some(fp)) if fp != self.vs_prog => {
                    let gen = |p: u32| t.program_opt(p).map_or(0, |x| x.link_generation);
                    format!("p{fp}g{}v{}g{}", gen(fp), self.vs_prog, gen(self.vs_prog))
                }
                _ => String::new(),
            },
            fit_key(&varyings)
        );
        let clip_builtin = ctx.adapter.features().has(gpu::Feature::ClipDistances);
        let key = format!("{vary_key}|{extras:?}|{clip_builtin}");
        let outs = vertex_outputs(&vs, &varyings).map_err(|e| GlError::invalid_operation(format!("vertex outputs: {e}")))?;
        let stride = vertex_record_stride(outs.iter().map(|o| &o.ty));
        // (Header: position, point size (one per vertex: the provoking one's), clip and cull distances; then the outputs.)
        let mut kinds: Vec<u32> = vec![0, 0, 0, 0, 1];
        kinds.extend(std::iter::repeat_n(0, 16));
        for o in &outs {
            let n = if let gl_shader::types::GType::Vector(_, n) = &o.ty { *n } else { 1 };
            let k = if o.interp.contains("flat") { 1 } else if o.interp.contains("linear") { 2 } else { 0 };
            kinds.extend(std::iter::repeat_n(k, n as usize));
        }
        let opts = ModuleOptions { varyings: Some(varyings), extras: Some(extras), clip_distances_builtin: clip_builtin, ..ModuleOptions::default() };
        Ok(RecordOptions { opts, key, stride, spilled, kinds })
    }
}

/// WGSL primitive count of n sequence elements of a pulled draw (TS `pullPrimsWgsl`, see `primitive_count`).
fn pull_prims_wgsl(cfg: &PullConfig) -> String {
    use gl_shader::pulling::{PullPolygon, PullPrim};
    let tri = match cfg.prim {
        PullPrim::Triangles => Some("n / 3u"),
        PullPrim::TriangleStrip | PullPrim::TriangleFan => Some("select(0u, n - 2u, n >= 2u)"),
        _ => None,
    };
    if let Some(tri) = tri {
        return match cfg.polygon {
            PullPolygon::Line => format!("({tri}) * 3u"),
            PullPolygon::Point => {
                if cfg.cull || cfg.face_filter.is_some() || cfg.edge_mask || cfg.polygon_corners {
                    format!("({tri}) * 3u")
                } else {
                    "n".to_string()
                }
            }
            PullPolygon::Fill => tri.to_string(),
        };
    }
    match cfg.prim {
        PullPrim::Lines => "n / 2u",
        PullPrim::LineStrip => "select(0u, n - 1u, n >= 1u)",
        PullPrim::LineLoop => "select(0u, n, n >= 2u)",
        _ => "n",
    }
    .to_string()
}

impl Context {
    /// Whether a pulled draw needs the vertex record pass: the vertex shader has side effects or the varyings are
    /// spilled (TS `pull && (vertexSideEffects(vsStage) || spilled)`).
    pub(crate) fn needs_vertex_records(&self, vs_prog: u32, fs_prog: Option<u32>, pull: &PullPlan, clip_slots: i64) -> bool {
        if self.with_stage(vs_prog, ShaderStage::Vertex, vertex_side_effects).unwrap_or(false) {
            return true;
        }
        let cfg = RecordCfg { vs_prog, fs_prog, clip_slots, draw_pull: pull.cfg.clone() };
        let share = self.share_ref();
        let t = share.lock();
        cfg.spilled(self, &t).unwrap_or(false)
    }

    /// Runs the vertex stage once per sequence element writing vertex records, then switches the pull plan to read
    /// them. `false`: the draw must not go on (nothing more to do, no error).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vertex_record_pass(
        &mut self,
        func: &str,
        vs_prog: u32,
        fs_prog: Option<u32>,
        clip_slots: i64,
        opts: &DrawOpts,
        vao: &VaoSnapshot,
        pull: &mut PullPlan,
        samples: u32,
    ) -> GlResult<bool> {
        let cfg = RecordCfg { vs_prog, fs_prog, clip_slots, draw_pull: pull.cfg.clone() };
        let stride = {
            let share = self.share_ref();
            let t = share.lock();
            let ro = cfg.options(self, &t)?;
            ro.stride
        };
        // The pull arguments patch is already queued. Set its CPU bounds before patches are encoded and before the
        // record buffer is sized; without this, both the patch and this allocation fall back to a single vertex and
        // instance even though the command itself is GPU-written.
        if let Some(ind) = &opts.indirect {
            let ic = IndCtx { ind: ind.clone(), isz: opts.index_size() };
            self.indirect_bound(&ic, u64::from(stride) * 4 + 64);
        }
        // GPU-written command: records for its CPU bound (the bound was fixed before the pull plan).
        let (n, inst) = match &opts.indirect {
            Some(ind) => ind.bound().map_or((1, 1), |b| (i64::from(b.0), i64::from(b.1))),
            None => (opts.count, opts.instances),
        };
        let cache_buf = self.scratch_storage("vertex records", (n * inst * i64::from(stride) * 4) as u64);
        let force = ForcePull { output: PullOutput::Points, instances: opts.instances, xfb_base: vec![0] };
        let Some(mut cap) = self.plan_pull(func, DrawMode::Points, opts, vao, vs_prog, None, Some(&force), false)? else { return Ok(false) };
        cap.capture_buffers = Some(vec![Some(cache_buf)]);
        self.end_pass();
        let spec = RecordSpec { cfg, samples, buffer: cache_buf, stride };
        // Transform feedback of this draw (deferred above): one pass captures it and writes the records.
        let dx = self.draw.deferred_xfb.take();
        let both = match &dx {
            Some(dx) => capture_with_records(self, &dx.func, dx.mode, &dx.opts, &dx.stages, &spec)?,
            None => Capture::Fallback,
        };
        if both == Capture::Done(false) {
            return Ok(false);
        }
        if both == Capture::Fallback {
            if let Some(dx) = &dx {
                if !capture_transform_feedback(self, &dx.func, dx.mode, &dx.opts, &dx.stages)? {
                    return Ok(false);
                }
            }
            let hdr = (opts.base_vertex, opts.base_instance, opts.draw_id);
            if !self.vertex_capture_pass(func, vs_prog, &cap, CaptureItems::None, &[stride * 4], n * inst, hdr, Some(&spec))? {
                return Ok(false);
            }
        }
        pull.cfg.cache = true;
        pull.cfg.slots = 0;
        pull.cfg.index = PullIndex::None;
        pull.key = self.pull_key(&pull.cfg);
        pull.cache_buffer = Some(cache_buf);
        Ok(true)
    }

    /// The clip planes a draw clips its triangles against as geometry (GL 4.6 13.7), a mask of GL_CLIP_DISTANCEi: on a device without
    /// clip distances, filled triangles of a vertex stage writing gl_ClipDistance, drawn directly (no geometry or tessellation stage, no
    /// GPU-written command). Clipping by discarding fragments gives the same region but not the edges clipping makes, which pass
    /// through the snapped vertices clipping creates: `0` keeps the discard.
    pub(crate) fn clip_geometry_mask(&self, mode: DrawMode, opts: &DrawOpts, vs_prog: u32) -> u32 {
        if self.adapter.features().has(gpu::Feature::ClipDistances) || opts.indirect.is_some() {
            return 0;
        }
        if !matches!(mode, DrawMode::Triangles | DrawMode::TriangleStrip | DrawMode::TriangleFan) || self.state.raster.polygon_mode != crate::enums::GL_FILL {
            return 0;
        }
        let stages = self.active_stages();
        if stages.gs.is_some() || stages.tes.is_some() || stages.tcs.is_some() {
            return 0;
        }
        let mut mask = 0u32;
        for k in 0..8u32 {
            if self.state.enabled(crate::enums::GL_CLIP_DISTANCE0 + k) == Some(true) {
                mask |= 1 << k;
            }
        }
        if mask == 0 || !self.with_stage(vs_prog, ShaderStage::Vertex, |s| s.builtin_outputs.contains("gl_ClipDistance")).unwrap_or(false) {
            return 0;
        }
        mask
    }

    /// Clips the triangles of the vertex records of a draw (`vertex_record_pass`) against the clip planes of `mask` (GL 4.6 13.7): each
    /// triangle becomes `1 + planes` triangles of new records (a fan of the clipped polygon, the rest empty), the values of a clipped vertex
    /// interpolated along the edges as clipping does (in clip space; noperspective ones in window space; flat ones the provoking vertex's).
    /// The pull plan then draws the new records as a triangle list, numbering gl_PrimitiveID by the original triangles. `false`: left as
    /// it was (the fragment stage discards).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn clip_record_pass(&mut self, vs_prog: u32, fs_prog: Option<u32>, clip_slots: i64, opts: &DrawOpts, mode: DrawMode, mask: u32, pull: &mut PullPlan, cfg0: &PullConfig) -> GlResult<bool> {
        use gl_shader::pulling::{pulled_vertex_count, write_pull_uniform, PullPrim, PULL_UNIFORM_BYTES};
        let Some(src) = pull.cache_buffer else { return Ok(false) };
        let Some(mut params) = pull.params.clone() else { return Ok(false) };
        let cfg = RecordCfg { vs_prog, fs_prog, clip_slots, draw_pull: cfg0.clone() };
        // (Legacy colors under GL_FLAT shading are flat: the interpolation `vertex_outputs` gives them depends on the switch the module
        // builds set, `set_flat_legacy_colors`.)
        let flat_shading = self.ff_flat_shading();
        let ro = {
            let share = self.share_ref();
            let t = share.lock();
            let was = gl_shader::linker::vertex::flat_legacy_colors();
            gl_shader::linker::vertex::set_flat_legacy_colors(flat_shading);
            let r = cfg.options(self, &t);
            gl_shader::linker::vertex::set_flat_legacy_colors(was);
            r?
        };
        let (stride, kinds) = (ro.stride, ro.kinds);
        if kinds.len() != stride as usize {
            return Ok(false);
        }
        let n = opts.count.max(0) as u64;
        let inst = opts.instances.max(1) as u64;
        let prims = match mode {
            DrawMode::Triangles => n / 3,
            _ => n.saturating_sub(2),
        };
        let k = 1 + u64::from(mask.count_ones());
        let count = prims * k * 3;
        let bytes = count * inst * u64::from(stride) * 4;
        let d = self.adapter.device_limits();
        if prims == 0 || inst > 65535 || bytes == 0 || bytes > d.max_storage_buffer_binding_size.min(d.max_buffer_size) || prims.div_ceil(64) > 65535 {
            return Ok(false);
        }
        let dst = self.scratch_storage("clipped vertex records", bytes);
        let mode_code = match mode {
            DrawMode::Triangles => 0u32,
            DrawMode::TriangleStrip => 1,
            _ => 2,
        };
        let first_conv = u32::from(self.state.raster.provoking_vertex == crate::enums::GL_FIRST_VERTEX_CONVENTION);
        let words: Vec<u8> = [n as u32, prims as u32, inst as u32, mode_code, first_conv, mask, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let align = self.adapter.limits().min_storage_buffer_offset_alignment.max(16) as usize;
        let (pb, po) = self.stream.stage(&words, align);
        let kinds_s = kinds.iter().map(|k| format!("{k}u")).collect::<Vec<_>>().join(", ");
        let key = format!("cliprec:{stride}:{k}:{kinds_s}");
        let wgsl = move || {
            gl_shader::tag_wgsl!(
                "clips the triangles of a draw's vertex records against its enabled clip planes (GL 4.6 13.7, a device without clip distances): a fan of new records per triangle.",
                &format!(
                    "struct P {{ n: u32, prims: u32, inst: u32, mode: u32, first_conv: u32, mask: u32, pad0: u32, pad1: u32 }}
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> p: P;
const S: u32 = {stride}u;
const K: u32 = {k}u;
var<private> KIND: array<u32, {stride}> = array<u32, {stride}>({kinds_s});
fn rd(r: u32, w: u32) -> f32 {{ return bitcast<f32>(src[r * S + w]); }}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
  let prim = g.x;
  let inst = g.y;
  if (prim >= p.prims || inst >= p.inst) {{ return; }}
  let fc = p.first_conv != 0u;
  var e = vec3<u32>(3u * prim, 3u * prim + 1u, 3u * prim + 2u);
  var pv = select(e.z, e.x, fc);
  if (p.mode == 1u) {{
    e = select(vec3<u32>(prim + 1u, prim, prim + 2u), vec3<u32>(prim, prim + 1u, prim + 2u), (prim & 1u) == 0u);
    pv = select(prim + 2u, prim, fc);
  }} else if (p.mode == 2u) {{
    e = vec3<u32>(0u, prim + 1u, prim + 2u);
    pv = select(prim + 2u, prim + 1u, fc);
  }}
  let base = inst * p.n;
  let a = base + e.x;
  let b = base + e.y;
  let c = base + e.z;
  let pr = base + pv;
  var poly: array<vec3<f32>, 11>;
  poly[0] = vec3<f32>(1.0, 0.0, 0.0);
  poly[1] = vec3<f32>(0.0, 1.0, 0.0);
  poly[2] = vec3<f32>(0.0, 0.0, 1.0);
  var cnt = 3u;
  // Cull distances cull the primitive itself, before clipping (GL 4.6 13.6): one negative at its three vertices.
  for (var cu = 0u; cu < 8u; cu = cu + 1u) {{
    if (rd(a, 13u + cu) < 0.0 && rd(b, 13u + cu) < 0.0 && rd(c, 13u + cu) < 0.0) {{ cnt = 0u; }}
  }}
  for (var pl = 0u; pl < 8u; pl = pl + 1u) {{
    if (((p.mask >> pl) & 1u) == 0u || cnt == 0u) {{ continue; }}
    let d = vec3<f32>(rd(a, 5u + pl), rd(b, 5u + pl), rd(c, 5u + pl));
    var out: array<vec3<f32>, 11>;
    var m = 0u;
    for (var i = 0u; i < cnt; i = i + 1u) {{
      let p0 = poly[i];
      let p1 = poly[(i + 1u) % cnt];
      let d0 = dot(p0, d);
      let d1 = dot(p1, d);
      if (d0 >= 0.0) {{ out[m] = p0; m = m + 1u; }}
      if ((d0 >= 0.0) != (d1 >= 0.0) && m < 11u) {{ out[m] = mix(p0, p1, d0 / (d0 - d1)); m = m + 1u; }}
    }}
    poly = out;
    cnt = m;
  }}
  let wv = vec3<f32>(rd(a, 3u), rd(b, 3u), rd(c, 3u));
  let ob = (inst * p.prims + prim) * K * 3u;
  for (var t = 0u; t < K; t = t + 1u) {{
    for (var v = 0u; v < 3u; v = v + 1u) {{
      let o = (ob + t * 3u + v) * S;
      if (t + 2u >= cnt) {{
        for (var w = 0u; w < S; w = w + 1u) {{ dst[o + w] = 0u; }}
        continue;
      }}
      let bc = poly[select(select(t + 2u, t + 1u, v == 1u), 0u, v == 0u)];
      let bl = bc * wv / dot(bc, wv);
      for (var w = 0u; w < S; w = w + 1u) {{
        let kd = KIND[w];
        if (kd == 1u) {{
          dst[o + w] = src[pr * S + w];
        }} else {{
          let q = select(bc, bl, kd == 2u);
          dst[o + w] = bitcast<u32>(q.x * rd(a, w) + q.y * rd(b, w) + q.z * rd(c, w));
        }}
      }}
    }}
  }}
}}"
                )
            )
        };
        let pbind = super::emu_util::RawBinding { binding: 2, ty: gpu::BufferBindingType::ReadOnlyStorage, buffer: pb, offset: po, size: Some(32) };
        self.end_pass();
        self.run_raw_compute(&key, "clipped vertex records", wgsl, &[super::emu_util::RawBinding::ro(0, src), super::emu_util::RawBinding::rw(1, dst), pbind], super::emu_util::Dispatch::Groups3(prims.div_ceil(64) as u32, inst as u32, 1));
        // The draw: a triangle list of the new records, gl_PrimitiveID counting the original triangles.
        pull.cfg.prim = PullPrim::Triangles;
        pull.cfg.clipped = true;
        // (Culled above, by the original triangles: the pieces of a triangle that stays are not culled.)
        pull.cfg.cull = false;
        pull.cfg.prim_divisor = Some(k as u32 * pull.cfg.prim_divisor.unwrap_or(1));
        pull.key = self.pull_key(&pull.cfg);
        pull.cache_buffer = Some(dst);
        let vertex_count = pulled_vertex_count(&pull.cfg, count as i64);
        params.first = 0;
        params.count = count as i64;
        params.verts_per_instance = Some(vertex_count);
        params.total = Some(0);
        let mut ub = vec![0u8; PULL_UNIFORM_BYTES];
        write_pull_uniform(&mut ub, 0, &params).map_err(|e| GlError::invalid_operation(format!("clip: {e}")))?;
        let ualign = 256.max(self.adapter.limits().min_uniform_buffer_offset_alignment as usize);
        pull.uniform_offset = self.arena_write_or_flush(&ub, ualign)?;
        pull.vertex_count = vertex_count;
        pull.params = Some(params);
        Ok(true)
    }

    /// A discarded draw (rasterizer discard, culling everything) whose vertex shader has side effects still runs for
    /// every vertex (TS `drawBody`, `discardAll`).
    pub(crate) fn discarded_vertex_pass(&mut self, func: &str, opts: &DrawOpts, vs_prog: u32) -> GlResult<()> {
        let x = self.xfb_draw_state();
        let side = self.with_stage(vs_prog, ShaderStage::Vertex, vertex_side_effects).unwrap_or(false);
        if !((opts.indirect.is_some() || (opts.count > 0 && opts.instances > 0)) && side && !(x.active && !x.paused)) {
            return Ok(());
        }
        let vao = self.vao_snapshot();
        let force = ForcePull { output: PullOutput::Points, instances: opts.instances, xfb_base: vec![0] };
        let Some(mut cap) = self.plan_pull(func, DrawMode::Points, opts, &vao, vs_prog, None, Some(&force), false)? else { return Ok(()) };
        cap.capture_buffers = Some(Vec::new());
        let wb = self.prepare_buffered_images(&[vs_prog]);
        let total = if opts.indirect.is_some() { 0x7fff_ffff } else { opts.count * opts.instances };
        let r = self.vertex_capture_pass(func, vs_prog, &cap, CaptureItems::None, &[], total, (opts.base_vertex, opts.base_instance, opts.draw_id), None);
        if let Some(w) = wb {
            self.finish_buffered_images(w);
        }
        r.map(|_| ())
    }
}
