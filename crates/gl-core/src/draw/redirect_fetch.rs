//! Draws redirected through snapshots and primitive-ordered sub-draws: framebuffer fetch (and depth bounds),
//! fragment shader interlock and primitive ordering (the second part of `src/gl/draw/redirect.ts`).

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use gl_shader::linker::{FbFetchColor, FbFetchOptions};
use gl_shader::translator::ShaderStage;
use gl_shader::types::GType;
use gpu::SampleType;

use super::layered::{layered_attachment_layers, layered_layer_count};
use super::types::{DrawOpts, Indices};
use super::util::{ds_depth, ds_stencil};
use super::{FetchState, FetchView};
use crate::enums::*;
use crate::fb_fetch::{SnapshotKind, SnapshotSource};
use crate::framebuffers::DrawTargets;
use crate::types::GLenum;
use crate::{Context, GlResult};

/// What a primitive-ordered draw runs per primitive (the TS `each` callbacks).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Ordered {
    /// KHR_blend_equation_advanced_coherent: a draw with an advanced blend composite.
    AdvancedBlend,
    /// Dual-source blending in a composite pass, at the given color location of the second output.
    DualSource(i64),
    /// A blend of 32-bit floats in a composite pass.
    Float32Blend,
    /// GL_COLOR_LOGIC_OP in a composite pass.
    LogicOp,
    /// The stencil test of a format held in two textures.
    SplitStencil,
    /// Coherent framebuffer fetch: a fetch draw with its own snapshot.
    Fetch,
    /// Fragment shader interlock: the draw (per sample passes when `per_sample` > 0, the sample count).
    Interlock { per_sample: u32 },
}

fn color_snapshot_kind(k: super::types::ColorKind) -> SnapshotKind {
    match k {
        super::types::ColorKind::Sint => SnapshotKind::Sint,
        super::types::ColorKind::Uint => SnapshotKind::Uint,
        _ => SnapshotKind::Float,
    }
}

/// Facts of the fragment stage the fetch draw needs (read under the lock).
struct FetchFacts {
    locs: BTreeSet<i64>,
    depth: bool,
    stencil: bool,
}

/// A draw whose fragment shader reads the framebuffer (EXT_shader_framebuffer_fetch, ARM depth / stencil fetch):
/// snapshots of the attachments it reads, then the draw reading them. Coherent fetches order the overlapping
/// primitives of the draw (one snapshot per primitive, `draw_primitive_ordered`).
pub(crate) fn draw_with_fetch(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts, coherent: bool) -> GlResult<()> {
    if coherent && draw_primitive_ordered(ctx, func, mode, &opts, Ordered::Fetch)? {
        return Ok(());
    }
    ctx.fetch_once(func, mode, opts)
}

impl Context {
    /// One fetch draw (the TS `once`).
    fn fetch_once(&mut self, func: &str, m: GLenum, o: DrawOpts) -> GlResult<()> {
        let discard = self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true);
        let t = if discard { None } else { self.draw_render_targets().ok() };
        let Some(t) = t else {
            // Nothing is rasterized (or the framebuffer is incomplete: the draw reports it).
            self.draw.fetch_state = Some(FetchState { desc: FbFetchOptions::default(), views: HashMap::new(), discard: true, read_only_depth: false });
            let r = self.draw(func, m, o);
            self.draw.fetch_state = None;
            return r;
        };
        let Some(fs) = self.active_stages().fs else { return self.draw(func, m, o) };
        let facts = self
            .with_layout(fs, |_, l| {
                let mut locs = BTreeSet::new();
                for x in &l.frag_outputs {
                    if !x.fetch || x.index != 0 {
                        continue;
                    }
                    let n = if let GType::Array(_, n) = &x.ty { *n } else { 1 };
                    for k in 0..n {
                        locs.insert(x.location + k);
                    }
                }
                let st = l.stages.get(&ShaderStage::Fragment);
                let fb = st.and_then(|s| s.fb_fetch);
                if fb.is_some_and(|f| f.last_frag_data) {
                    locs.extend(0..8);
                }
                FetchFacts { locs, depth: fb.is_some_and(|f| f.depth), stencil: fb.is_some_and(|f| f.stencil) }
            })
            .unwrap_or(FetchFacts { locs: BTreeSet::new(), depth: false, stencil: false });
        if let Some(r) = self.fetch_depth_read_only(func, m, &o, &t, &facts) {
            return r;
        }
        self.end_pass();
        let fb = self.framebuffers.draw;
        let layered = if self.draw.layer_override.is_none() && self.draw.mv_view.is_none() { layered_layer_count(self, fb, false) } else { 0 };
        let attachments = self.framebuffers.get(fb).map(|f| (f.color, f.draw_buffers, f.depth, f.stencil));
        let mut desc = FbFetchOptions::default();
        let mut views: HashMap<i64, FetchView> = HashMap::new();
        for &l in &facts.locs {
            let Some(c) = t.colors.get(l as usize).copied().flatten() else { continue };
            if c.no_write {
                continue;
            }
            let a = attachments.as_ref().and_then(|(color, db, _, _)| {
                let b = db.get(l as usize).copied().unwrap_or(GL_NONE);
                if b >= GL_COLOR_ATTACHMENT0 { color.get((b - GL_COLOR_ATTACHMENT0) as usize).copied().flatten() } else { None }
            });
            let layers = if layered > 0 && layered_attachment_layers(self, a.as_ref()) > 0 { layered } else { 0 };
            let src = SnapshotSource { texture: c.texture, format: c.format, width: c.width, height: c.height, samples: t.samples, level: c.level, layer: c.layer, depth_slice: c.depth_slice, kind: color_snapshot_kind(c.kind) };
            let samples = self.take_snapshot(&mut views, l, &src, layers);
            desc.colors.insert(l, FbFetchColor { kind: c.kind, samples: i64::from(samples), layered: layers > 0 && samples == 1 });
        }
        if let Some(d) = t.depth {
            let (dd, ss) = attachments.as_ref().map_or((None, None), |x| (x.2, x.3));
            let d_layers = if layered > 0 && layered_attachment_layers(self, dd.or(ss).as_ref()) > 0 { layered } else { 0 };
            let bounds = self.state.enabled(GL_DEPTH_BOUNDS_TEST_EXT) == Some(true);
            let mk = |kind| SnapshotSource { texture: d.texture, format: d.format, width: d.width, height: d.height, samples: t.samples, level: d.level, layer: d.layer, depth_slice: None, kind };
            if (facts.depth || bounds) && ds_depth(Some(&d)) {
                desc.depth = Some(i64::from(self.take_snapshot(&mut views, 8, &mk(SnapshotKind::Depth), d_layers)));
            }
            desc.depth_bounds = bounds && desc.depth.is_some();
            if facts.stencil && ds_stencil(Some(&d)) {
                desc.stencil = Some(i64::from(self.take_snapshot(&mut views, 9, &mk(SnapshotKind::Stencil), d_layers)));
            }
            if (desc.depth == Some(1) || desc.stencil == Some(1)) && d_layers > 0 {
                desc.layered = true;
            }
        }
        self.draw.fetch_state = Some(FetchState { desc, views, discard: false, read_only_depth: false });
        let r = self.draw(func, m, o);
        self.end_pass();
        self.draw.fetch_state = None;
        r
    }

    /// A fetch draw that reads only the depth (depth fetch, EXT_depth_bounds_test) and writes no depth or stencil: the
    /// stored depth cannot change during the draw, so it reads the depth attachment itself, bound read-only in the
    /// draw's pass (a depth aspect view as an unfilterable-float texture), instead of a snapshot taken in passes of its
    /// own: consecutive such draws (the light volumes of a deferred renderer) stay in one pass. `None`: not such a draw.
    fn fetch_depth_read_only(&mut self, func: &str, m: GLenum, o: &DrawOpts, t: &DrawTargets, facts: &FetchFacts) -> Option<GlResult<()>> {
        let d = t.depth?;
        let bounds = self.state.enabled(GL_DEPTH_BOUNDS_TEST_EXT) == Some(true);
        let colors = facts.locs.iter().any(|&l| t.colors.get(l as usize).copied().flatten().is_some_and(|c| !c.no_write));
        if colors || facts.stencil || !(facts.depth || bounds) || !ds_depth(Some(&d)) {
            return None;
        }
        if t.samples > 1 || !t.proxies.is_empty() || t.ms_emu != 0 || t.split != 1 || t.depth_read_only {
            return None;
        }
        if self.draw.layer_override.is_none() && self.draw.mv_view.is_none() && layered_layer_count(self, self.framebuffers.draw, false) > 0 {
            return None;
        }
        let on = |cap| self.state.enabled(cap) == Some(true);
        if on(GL_DEPTH_TEST) && self.state.depth_mask {
            return None;
        }
        if ds_stencil(Some(&d)) && on(GL_STENCIL_TEST) {
            let keeps = |s: &crate::state::fragment_ops::StencilFace| {
                [s.fail, s.zfail, s.zpass].into_iter().all(|op| crate::mappings::stencil_op(op) == gpu::StencilOperation::Keep)
            };
            let (f, b) = (self.state.frag.stencil_front, self.state.frag.stencil_back);
            if (f.write_mask & 0xff != 0 || b.write_mask & 0xff != 0) && !(keeps(&f) && keeps(&b)) {
                return None;
            }
        }
        let view = self.raw_view(
            d.texture,
            gpu::TextureViewDesc {
                dimension: Some(gpu::ViewDimension::D2),
                aspect: gpu::TextureAspect::DepthOnly,
                base_mip_level: d.level,
                mip_level_count: Some(1),
                base_array_layer: d.layer,
                array_layer_count: Some(1),
                ..gpu::TextureViewDesc::default()
            },
        );
        let mut desc = FbFetchOptions::default();
        desc.depth = Some(1);
        desc.depth_bounds = bounds;
        let mut views = HashMap::new();
        views.insert(8, FetchView { view, sample_type: SampleType::UnfilterableFloat, samples: 1, layered: false });
        self.draw.fetch_state = Some(FetchState { desc, views, discard: false, read_only_depth: true });
        let r = self.draw(func, m, o.clone());
        self.draw.fetch_state = None;
        Some(r)
    }

    /// The TS `take`: a snapshot recorded into `views[index]`; returns the source's sample count.
    fn take_snapshot(&mut self, views: &mut HashMap<i64, FetchView>, index: i64, src: &SnapshotSource, layers: u32) -> u32 {
        let view = self.fb_snapshot(src, &index.to_string(), if src.samples > 1 { 0 } else { layers });
        let samples = src.samples.max(1);
        let st = match src.kind {
            SnapshotKind::Sint => SampleType::Sint,
            SnapshotKind::Uint | SnapshotKind::Stencil => SampleType::Uint,
            _ => SampleType::UnfilterableFloat,
        };
        views.insert(index, FetchView { view, sample_type: st, samples, layered: samples == 1 && layers > 0 });
        samples
    }

    /// One primitive-ordered sub-draw (the TS `each` callbacks).
    fn run_ordered(&mut self, func: &str, how: Ordered, mode: GLenum, o: DrawOpts) -> GlResult<()> {
        match how {
            Ordered::AdvancedBlend => super::redirect::draw_with_advanced_blend(self, func, mode, o),
            Ordered::DualSource(location) => super::redirect::draw_with_dual_source(self, func, mode, o, location),
            Ordered::Float32Blend => super::redirect::draw_with_float32_blend(self, func, mode, o),
            Ordered::LogicOp => super::redirect::draw_with_logic_op(self, func, mode, o),
            Ordered::SplitStencil => super::split_stencil::draw_once(self, func, mode, o),
            Ordered::Fetch => self.fetch_once(func, mode, o),
            Ordered::Interlock { per_sample } => {
                if per_sample == 0 {
                    let r = self.draw(func, mode, o);
                    self.end_pass();
                    return r;
                }
                let had = self.state.enabled(GL_SAMPLE_MASK) == Some(true);
                let mask = self.state.frag.sample_mask;
                let all = if had { mask } else { 0xffff_ffff };
                self.state.set_cap(GL_SAMPLE_MASK, true);
                let mut r = Ok(());
                for s in 0..per_sample {
                    if (all >> s) & 1 == 0 {
                        continue;
                    }
                    self.state.frag.sample_mask = all & (1u32 << s);
                    r = self.draw(func, mode, DrawOpts { skip_accounting: true, restart_resolved: true, ..o.clone() });
                    self.end_pass();
                    if r.is_err() {
                        break;
                    }
                }
                self.state.frag.sample_mask = mask;
                if !had {
                    self.state.set_cap(GL_SAMPLE_MASK, false);
                }
                r
            }
        }
    }
}

/// A draw whose fragment shader has a critical section (ARB_fragment_shader_interlock): one pass per primitive
/// (`draw_primitive_ordered`), and on natively multisampled targets shaded per sample one pass per sample (the
/// pipeline's sample mask), so that the critical sections of a pixel never overlap and run in primitive order.
/// (Emulated multisampling draws each sample in its own pass already.)
pub(crate) fn draw_interlocked(ctx: &mut Context, func: &str, mode: GLenum, opts: DrawOpts) -> GlResult<()> {
    let t: Option<DrawTargets> = ctx.draw_render_targets().ok();
    let fs = ctx.active_stages().fs;
    let shading = ctx.state.enabled(GL_SAMPLE_SHADING) == Some(true) && ctx.state.frag.min_sample_shading > 0.0;
    let per_sample_shader = fs
        .and_then(|p| {
            ctx.with_stage(p, ShaderStage::Fragment, |s| {
                s.builtin_inputs.contains("gl_SampleID") || s.builtin_inputs.contains("gl_SamplePosition") || s.inputs.iter().any(|v| v.borrow().sampling.as_deref() == Some("sample"))
            })
        })
        .unwrap_or(false);
    let samples = t.as_ref().map_or(0, |t| t.samples);
    let per_sample = samples > 1 && ctx.state.enabled(GL_MULTISAMPLE) == Some(true) && (per_sample_shader || shading);
    let how = Ordered::Interlock { per_sample: if per_sample { samples } else { 0 } };
    ctx.draw.in_interlock = true;
    let r = (|| {
        if draw_primitive_ordered(ctx, func, mode, &opts, how)? {
            return Ok(());
        }
        if !per_sample {
            return ctx.draw(func, mode, DrawOpts { restart_resolved: true, ..opts });
        }
        // One primitive: accounting once, then the sample passes.
        if !opts.skip_accounting {
            let had = ctx.state.enabled(GL_RASTERIZER_DISCARD) == Some(true);
            ctx.state.set_cap(GL_RASTERIZER_DISCARD, true);
            let r = ctx.draw(func, mode, DrawOpts { restart_resolved: true, ..opts.clone() });
            if !had {
                ctx.state.set_cap(GL_RASTERIZER_DISCARD, false);
            }
            r?;
        }
        ctx.run_ordered(func, how, mode, opts)
    })();
    ctx.draw.in_interlock = false;
    r
}

/// Primitive-ordered execution of a draw (coherent advanced blending, logic ops, framebuffer fetch, fragment shader
/// interlock): the sub-draw `how` runs once per primitive (per instance, in order), so that the fragments of a
/// primitive see the results of the earlier ones. Transform feedback, queries and statistics are accounted once (a
/// rasterizer-discarded draw). Strips, loops and fans are drawn as the list primitives they decompose into (reading
/// the indices on the CPU). Returns false when the draw is not split: one primitive, GPU-only commands or indices of
/// strips, or instanced draws whose vertex stage reads gl_InstanceID (the sub-draws would restart it). Logic ops batch
/// the primitives into passes of disjoint bounds when they can (`Context::logic_op_batches`).
pub(crate) fn draw_primitive_ordered(ctx: &mut Context, func: &str, mode_enum: GLenum, opts: &DrawOpts, how: Ordered) -> GlResult<bool> {
    if ctx.draw.in_primitive_order || opts.indirect.is_some() || opts.edge_mask || opts.prim_words {
        return Ok(false);
    }
    let st = ctx.active_stages();
    let instances = opts.instances;
    if opts.count <= 0 || instances <= 0 {
        return Ok(false);
    }
    if instances > 1 && st.vs.and_then(|p| ctx.with_stage(p, ShaderStage::Vertex, |s| s.builtin_inputs.contains("gl_InstanceID"))).unwrap_or(false) {
        return Ok(false);
    }
    let list_of = match mode_enum {
        GL_POINTS => 1,
        GL_LINES => 2,
        GL_TRIANGLES => 3,
        GL_LINES_ADJACENCY => 4,
        GL_TRIANGLES_ADJACENCY => 6,
        GL_PATCHES => i64::from(ctx.state.raster.patch_vertices),
        _ => 0,
    };
    let mut k = list_of;
    let mut mode = mode_enum;
    let mut base = opts.clone();
    if k == 0 {
        // Strips, loops and fans: their list decomposition with explicit (client) indices.
        let src: Vec<u32> = match opts.index_type {
            None => (0..opts.count).map(|j| (opts.first + j) as u32).collect(),
            Some(ty) => {
                if ctx.gpu_only_indices(opts) {
                    return Ok(false);
                }
                let client = match &opts.indices {
                    Indices::Client(b) => Some(b.clone()),
                    _ => None,
                };
                let eb = ctx.vao_element_buffer();
                match ctx.read_indices(eb, client.as_deref(), ty, opts.indices.offset(), opts.count, func) {
                    Ok(Some(v)) => v,
                    _ => return Ok(false),
                }
            }
        };
        let n = src.len();
        let mut out: Vec<u32> = Vec::new();
        match mode_enum {
            GL_LINE_STRIP => {
                for i in 0..n.saturating_sub(1) {
                    out.extend([src[i], src[i + 1]]);
                }
                k = 2;
                mode = GL_LINES;
            }
            GL_LINE_LOOP => {
                for i in 0..n.saturating_sub(1) {
                    out.extend([src[i], src[i + 1]]);
                }
                if n > 1 {
                    out.extend([src[n - 1], src[0]]);
                }
                k = 2;
                mode = GL_LINES;
            }
            // Odd strip triangles swap their first two vertices: same winding, same (last) provoking vertex.
            GL_TRIANGLE_STRIP => {
                for i in 0..n.saturating_sub(2) {
                    if i & 1 == 1 {
                        out.extend([src[i + 1], src[i], src[i + 2]]);
                    } else {
                        out.extend([src[i], src[i + 1], src[i + 2]]);
                    }
                }
                k = 3;
                mode = GL_TRIANGLES;
            }
            GL_TRIANGLE_FAN => {
                for i in 1..n.saturating_sub(1) {
                    out.extend([src[0], src[i], src[i + 1]]);
                }
                k = 3;
                mode = GL_TRIANGLES;
            }
            _ => return Ok(false),
        }
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        base = DrawOpts {
            first: 0,
            count: out.len() as i64,
            index_type: Some(GL_UNSIGNED_INT),
            indices: Indices::Client(Arc::from(bytes)),
            base_vertex: if opts.index_type.is_none() { 0 } else { opts.base_vertex },
            ..opts.clone()
        };
    }
    let prims = base.count / k.max(1);
    if prims * instances <= 1 {
        return Ok(false);
    }
    let size = i64::from(base.index_size());
    let sub = |i: i64, inst: i64| -> DrawOpts {
        let mut o = DrawOpts { count: k, instances: 1, base_instance: opts.base_instance.wrapping_add(inst as u32), skip_accounting: true, restart_resolved: true, ..base.clone() };
        if base.index_type.is_none() {
            o.first = base.first + i * k;
        } else if let Indices::Client(b) = &base.indices {
            let from = (i * k * size) as usize;
            let to = (from + (k * size) as usize).min(b.len());
            o.indices = Indices::Client(Arc::from(&b[from.min(to)..to]));
        } else {
            o.indices = Indices::Offset(base.indices.offset() + (i * k * size) as u64);
        }
        o
    };
    // Logic ops: the primitives batched into passes of pairwise disjoint window-space bounds (`logic_op_batch.rs`).
    let batches = match how {
        Ordered::LogicOp => ctx.logic_op_batches(func, mode, &base, k, prims, instances),
        _ => None,
    };
    ctx.draw.in_primitive_order = true;
    let r = (|| {
        // Transform feedback, primitive queries and statistics: once, without rasterization.
        if !opts.skip_accounting {
            let had = ctx.state.enabled(GL_RASTERIZER_DISCARD) == Some(true);
            ctx.state.set_cap(GL_RASTERIZER_DISCARD, true);
            let r = ctx.draw(func, mode_enum, DrawOpts { restart_resolved: true, ..opts.clone() });
            if !had {
                ctx.state.set_cap(GL_RASTERIZER_DISCARD, false);
            }
            r?;
        }
        if let Some(batches) = batches {
            for o in batches {
                ctx.run_ordered(func, how, mode, o)?;
            }
            return Ok(true);
        }
        for inst in 0..instances {
            for i in 0..prims {
                ctx.run_ordered(func, how, mode, sub(i, inst))?;
            }
        }
        Ok(true)
    })();
    ctx.draw.in_primitive_order = false;
    r
}
