//! Exact `GL_SAMPLES_PASSED` on WebGPU backends whose occlusion queries are booleans (WebGPU only promises zero / non-zero:
//! Dawn's Metal backend reports 1 for any number of samples).
//!
//! * The probe ([`probe_counts`]): once per device, a 4x4 quad (16 samples) is drawn with an occlusion query; a result of 16
//!   means the backend counts. Until the probe's readback arrives, queries are emulated (exact everywhere).
//!   `TWILIGHT_EXACT_SAMPLES=1` / `=0` forces the emulation on / off; `TWILIGHT_PROBE_LOG=1` prints the probe's result.
//! * The emulation: while an emulated `GL_SAMPLES_PASSED` query is active, a draw gets an extra color attachment (`r16float`,
//!   the sample count of the targets, at the first free color location) that its fragment stage writes 1 to
//!   (`count_output` of the fragment variant, after any discard and alpha test) with additive blending (ONE, ONE): blending
//!   happens for the samples that passed the depth and stencil tests (and the coverage, sample mask and alpha-to-coverage),
//!   so each sample of the attachment holds the number of times it passed. The attachment is cleared by the query's first
//!   draw into it (one per target size and sample count); at `glEndQuery` a compute pass sums every sample of every one of
//!   them into a 4-byte buffer, read back as a count of the query (`Pending::Counts`). The buffer also serves conditional
//!   rendering on the query (its predicate reads it on the GPU). The native occlusion slots are not used by such a query.
//! * Exactness: f16 counts are exact up to 2048 passes of a sample, so the targets are folded into the query's u32 accumulator
//!   (and cleared) before a draw whose primitives could pass that (`draw_primitive_bound`); a sample that still reaches 2048
//!   within one draw is reported (stderr), never silently. A draw without a fragment shader gets a stage that only writes the
//!   count target (`draw/pipeline.rs`); a draw with no free color slot or no room in a pass's bytes per sample is drawn in color
//!   groups (`draw_in_groups`), the first of which counts. A draw with rasterizer discard produces no samples.

use std::sync::{Arc, Mutex};

use gpu::{
    buffer_usage, texture_usage, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingResource,
    BindingType, BufferBindingType, BufferDesc, BufferId, ColorAttachment, ColorTargetState, Command, CommandList,
    ComputePipelineDesc, ComputePipelineId, Extent3d, LoadOp, MultisampleState, PipelineLayoutDesc, PrimitiveState,
    ProgrammableStage, QueryKind, QuerySetDesc, ReadSource, Readback, RenderPassDesc, RenderPipelineDesc, Resource, SampleType,
    ShaderModuleDesc, SharedAdapter, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewDesc, TextureViewId,
    ViewDimension,
};

use super::{Pending, PendingCount};
use crate::draw::{DrawOpts, PassClears};
use crate::enums::*;
use crate::framebuffers::{ColorTarget, DrawTargets, MAX_DRAW_BUFFERS};
use crate::state::fragment_ops::BlendTarget;
use crate::types::GLenum;
use crate::{Context, GlResult};

/// The count target of an emulated query for one target size and sample count.
#[derive(Clone, Copy, Debug)]
pub struct CountTarget {
    pub texture: TextureId,
    pub view: TextureViewId,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    /// A draw rendered into it (cleared then).
    pub used: bool,
}

/// What the probe found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Backend {
    Counting,
    Boolean,
}

enum Probe {
    Pending(Readback),
    Done(Backend),
}

/// The probes, by adapter.
static PROBES: Mutex<Vec<(usize, Probe)>> = Mutex::new(Vec::new());

#[cfg(test)]
thread_local! {
    /// Unit tests: whether `GL_SAMPLES_PASSED` is emulated (off unless a test turns it on).
    pub(crate) static TEST_EXACT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn test_exact() -> bool {
    TEST_EXACT.with(|c| c.get())
}

#[cfg(not(test))]
fn test_exact() -> bool {
    false
}

/// The samples the probe's quad covers.
const PROBE_SAMPLES: u64 = 16;

fn probe_log(msg: &str) {
    if std::env::var_os("TWILIGHT_PROBE_LOG").is_some_and(|v| v != "0") {
        eprintln!("Twilight probe: {msg}");
    }
}

/// `TWILIGHT_EXACT_SAMPLES`: `Some(true)` forces the emulation, `Some(false)` turns it off.
fn forced() -> Option<bool> {
    static F: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("TWILIGHT_EXACT_SAMPLES").ok().map(|v| v != "0"))
}

/// Whether the backend's occlusion queries count (`None`: the probe has not answered yet; it is started the first time).
pub(crate) fn probe_counts(adapter: &SharedAdapter) -> Option<Backend> {
    let key = Arc::as_ptr(adapter) as *const () as usize;
    let mut probes = PROBES.lock().unwrap_or_else(|e| e.into_inner());
    let i = match probes.iter().position(|p| p.0 == key) {
        Some(i) => i,
        None => {
            let rb = start_probe(adapter);
            probe_log("occlusion query probe started (GL_SAMPLES_PASSED is emulated until it answers)");
            probes.push((key, Probe::Pending(rb)));
            probes.len() - 1
        }
    };
    match probes[i].1 {
        Probe::Done(b) => Some(b),
        Probe::Pending(rb) => {
            if !adapter.poll(rb.future) {
                return None;
            }
            let data = adapter.take_readback(rb.id).unwrap_or_default();
            adapter.release_future(rb.future);
            let n = data.get(..8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap_or([0; 8])));
            let b = if n == PROBE_SAMPLES { Backend::Counting } else { Backend::Boolean };
            probe_log(&format!(
                "occlusion queries {} ({n} for {PROBE_SAMPLES} samples){}",
                if b == Backend::Counting { "count samples" } else { "are booleans" },
                if b == Backend::Boolean { ": GL_SAMPLES_PASSED is counted by the emulation" } else { "" }
            ));
            probes[i].1 = Probe::Done(b);
            Some(b)
        }
    }
}

const PROBE_WGSL: &str = r#"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i & 2u) * 2.0 - 1.0);
    return vec4<f32>(p, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;

/// Draws the probe's quad (4x4 samples, every one passing) with an occlusion query, in a submission of its own, and starts the
/// readback of the result.
fn start_probe(a: &SharedAdapter) -> Readback {
    let tex = a.create_texture(&TextureDesc {
        label: "Twilight occlusion probe",
        size: Extent3d::d2(4, 4),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: texture_usage::RENDER_ATTACHMENT,
        view_formats: Vec::new(),
    });
    let view = a.create_texture_view(tex, &TextureViewDesc::default());
    let module = a.create_shader_module(&ShaderModuleDesc { label: "Twilight occlusion probe".into(), wgsl: PROBE_WGSL.into() });
    let layout = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: Vec::new() });
    let pipeline = a.create_render_pipeline(&RenderPipelineDesc {
        label: "Twilight occlusion probe".into(),
        layout,
        vertex: ProgrammableStage { module, entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module, entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: 0xF })],
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
    });
    let set = a.create_query_set(&QuerySetDesc { label: "Twilight occlusion probe", kind: QueryKind::Occlusion, count: 1 });
    let buffer = a.create_buffer(&BufferDesc { label: "Twilight occlusion probe", size: 256, usage: buffer_usage::QUERY_RESOLVE | buffer_usage::COPY_SRC });
    let pass = RenderPassDesc {
        color: vec![Some(ColorAttachment { view, resolve_target: None, depth_slice: None, load: LoadOp::Clear([0.0; 4]), store: true })],
        depth_stencil: None,
        occlusion_query_set: Some(set),
    };
    a.submit(CommandList {
        writes: Vec::new(),
        commands: vec![
            Command::BeginRenderPass(pass),
            Command::SetRenderPipeline(pipeline),
            Command::BeginOcclusionQuery(0),
            Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
            Command::EndOcclusionQuery,
            Command::EndRenderPass,
            Command::ResolveQuerySet { set, first: 0, count: 1, dst: buffer, dst_offset: 0 },
        ],
    });
    let rb = a.readback(&ReadSource::Buffer { buffer, offset: 0, size: 8 });
    for r in [
        Resource::Buffer(buffer),
        Resource::QuerySet(set),
        Resource::RenderPipeline(pipeline),
        Resource::PipelineLayout(layout),
        Resource::ShaderModule(module),
        Resource::TextureView(view),
        Resource::Texture(tex),
    ] {
        a.release(r);
    }
    rb
}

/// The sum shader: one invocation per row adds every sample of it (counts are integers in f16).
fn sum_wgsl(ms: bool) -> String {
    let (ty, load) = if ms {
        ("texture_multisampled_2d<f32>", "for (var s = 0u; s < textureNumSamples(cnt); s = s + 1u) { let v = u32(round(textureLoad(cnt, vec2<u32>(x, y), s).r)); n = n + v; sat = sat + u32(v >= 2048u); }")
    } else {
        ("texture_2d<f32>", "let v = u32(round(textureLoad(cnt, vec2<u32>(x, y), 0).r)); n = n + v; sat = sat + u32(v >= 2048u);")
    };
    format!(
        r#"
@group(0) @binding(0) var cnt: {ty};
@group(0) @binding(1) var<storage, read_write> sum: array<atomic<u32>, 4>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let dims = textureDimensions(cnt);
    let y = id.x;
    if (y >= dims.y) {{ return; }}
    var n = 0u;
    var sat = 0u;
    for (var x = 0u; x < dims.x; x = x + 1u) {{ {load} }}
    if (n != 0u) {{ atomicAdd(&sum[0], n); }}
    if (sat != 0u) {{ atomicAdd(&sum[1], sat); }}
}}
"#
    )
}

/// The sum pipelines (single-sample, multisample) and their layouts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SumPipelines {
    single: (ComputePipelineId, gpu::BindGroupLayoutId),
    multi: (ComputePipelineId, gpu::BindGroupLayoutId),
}

fn sum_pipelines(a: &SharedAdapter) -> SumPipelines {
    let make = |ms: bool| {
        let bgl = a.create_bind_group_layout(&BindGroupLayoutDesc {
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: gpu::shader_stage::COMPUTE,
                    ty: BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: ViewDimension::D2, multisampled: ms },
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: gpu::shader_stage::COMPUTE,
                    ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
                },
            ],
        });
        let layout = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![bgl] });
        let module = a.create_shader_module(&ShaderModuleDesc { label: "Twilight sample count sum".into(), wgsl: sum_wgsl(ms) });
        let p = a.create_compute_pipeline(&ComputePipelineDesc { label: "Twilight sample count sum".into(), layout, compute: ProgrammableStage { module, entry_point: "main".into() } });
        (p, bgl)
    };
    SumPipelines { single: make(false), multi: make(true) }
}

/// Passes of a sample the f16 count target holds exactly.
const FOLD_AT: u64 = 2048;

/// An upper bound of the primitives of a draw (the passes it can add to one sample); unknown (indirect): the most.
fn draw_primitive_bound(mode: GLenum, opts: &DrawOpts) -> u64 {
    if opts.indirect.is_some() || opts.count < 0 || opts.instances < 0 {
        return FOLD_AT;
    }
    let per = match mode {
        GL_TRIANGLES | GL_TRIANGLES_ADJACENCY => 3,
        GL_LINES | GL_LINES_ADJACENCY => 2,
        _ => 1,
    };
    (opts.count as u64 / per).max(1).saturating_mul(opts.instances.max(1) as u64)
}

/// The color location of the count target among `colors` (the first free one the device has), if any.
pub(crate) fn count_location(colors: &[Option<ColorTarget>], max_color_attachments: usize) -> Option<usize> {
    (0..MAX_DRAW_BUFFERS.min(max_color_attachments)).find(|&i| colors.get(i).is_none_or(Option::is_none))
}

impl Context {
    /// Whether `GL_SAMPLES_PASSED` queries begun now are counted by the emulation (see the module docs).
    pub(crate) fn exact_samples_emulated(&self) -> bool {
        if cfg!(test) {
            return test_exact();
        }
        if let Some(f) = forced() {
            return f;
        }
        probe_counts(&self.adapter) != Some(Backend::Counting)
    }

    /// Whether query `name` is an emulated `GL_SAMPLES_PASSED` (its draws do not count into native occlusion slots).
    pub(crate) fn query_exact(&self, name: u32) -> bool {
        self.queries.objects.get(name).is_some_and(|q| q.exact)
    }

    /// The draw `func` under an emulated active `GL_SAMPLES_PASSED` query: drawn with the count target (`Some`: done). `None`:
    /// not redirected (no such query, already redirected, or a draw the emulation leaves alone).
    pub(crate) fn sample_count_redirect(&mut self, func: &str, mode: GLenum, opts: &DrawOpts) -> Option<GlResult<()>> {
        // (Inside the color groups of a draw split for a free slot, the first group counts: the others repeat the draw with EQUAL
        // tests and occlusion suppressed.)
        let in_count_group = self.draw.count_group_pass && !self.draw.suppress_occlusion;
        if self.draw.sample_count_output.is_some() || (self.draw.logic_op_redirect.is_some() && !in_count_group) {
            return None;
        }
        let q = self.queries.active_query(GL_SAMPLES_PASSED).filter(|&q| self.query_exact(q))?;
        if self.state.enabled(GL_RASTERIZER_DISCARD) == Some(true) {
            return None;
        }
        let t = self.draw_render_targets().ok()?;
        // No free color slot, or no room in a pass's bytes per sample: the color attachments are drawn in groups, the first of
        // which has room for the count target (`draw_in_groups`).
        let k = count_location(&t.colors, self.limits().max_color_attachments as usize);
        let groups = crate::draw::redirect::color_target_groups_reserving(self, &t, 6);
        if k.is_none() || groups.is_some() {
            if in_count_group {
                eprintln!("Twilight: {func}: GL_SAMPLES_PASSED: no room for the count target; the draw is not counted");
                return None;
            }
            let present: Vec<usize> = t.colors.iter().enumerate().filter(|(_, c)| c.is_some()).map(|(i, _)| i).collect();
            let groups = groups.unwrap_or_else(|| {
                let (last, rest) = present.split_last().map_or((Vec::new(), Vec::new()), |(l, r)| (vec![*l], r.to_vec()));
                vec![rest, last]
            });
            self.draw.count_group_pass = true;
            let r = self.draw_in_groups(func, mode, opts.clone(), &t, groups, None);
            self.draw.count_group_pass = false;
            return Some(r);
        }
        let k = k?;
        // f16 counts are exact up to 2048 passes of a sample: the targets are folded into the query's u32 accumulator (and
        // cleared) before a draw whose primitives could take a sample past that.
        let est = draw_primitive_bound(mode, opts);
        let bound = self.queries.objects.get(q).map_or(0, |o| o.count_bound);
        if bound > 0 && bound.saturating_add(est) > FOLD_AT {
            self.fold_count_targets(q);
        }
        if let Some(o) = self.queries.objects.get_mut(q) {
            o.count_bound = o.count_bound.saturating_add(est);
        }
        let samples = t.samples.max(1);
        let ct = self.count_target(q, t.width, t.height, samples);
        let info = self.format_of(GL_R16F)?;
        let target = ColorTarget {
            view: ct.view,
            depth_slice: None,
            format: TextureFormat::R16Float,
            texture: ct.texture,
            info,
            level: 0,
            layer: 0,
            no_alpha: false,
            width: t.width,
            height: t.height,
            resolve: None,
            kind: crate::draw::ColorKind::Float,
            blendable: true,
            norm: None,
            no_write: false,
        };
        let mut colors = t.colors.clone();
        while colors.len() <= k {
            colors.push(None);
        }
        colors[k] = Some(target);
        let redirected = DrawTargets { key: format!("{}|cnt{}", t.key, ct.texture.0), colors, ..t.clone() };
        let mut clears = PassClears::default();
        if !ct.used {
            clears.color.push((k, [0.0; 4]));
        }
        let saved_blend = self.state.frag.blend[k];
        self.state.frag.blend[k] = BlendTarget {
            enabled: true,
            src_rgb: GL_ONE,
            dst_rgb: GL_ONE,
            src_alpha: GL_ONE,
            dst_alpha: GL_ONE,
            eq_rgb: GL_FUNC_ADD,
            eq_alpha: GL_FUNC_ADD,
            color_mask: [true, false, false, false],
        };
        let saved_redirect = self.draw.logic_op_redirect.replace(redirected.clone());
        self.draw.sample_count_output = Some(k as i64);
        let mut r = Ok(());
        if self.begin_pass(&redirected, Some(&clears)) {
            self.mark_count_target_used(q, ct.texture);
            r = self.draw(func, mode, opts.clone());
        }
        self.state.frag.blend[k] = saved_blend;
        self.draw.logic_op_redirect = saved_redirect;
        self.draw.sample_count_output = None;
        Some(r)
    }

    /// The count target of query `q` for targets of `width` x `height` and `samples`.
    fn count_target(&mut self, q: u32, width: u32, height: u32, samples: u32) -> CountTarget {
        if let Some(c) = self.queries.objects.get(q).and_then(|o| o.count_targets.iter().find(|c| (c.width, c.height, c.samples) == (width, height, samples)).copied()) {
            return c;
        }
        let texture = self.adapter.create_texture(&TextureDesc {
            label: "Twilight sample count",
            size: Extent3d::d2(width.max(1), height.max(1)),
            mip_level_count: 1,
            sample_count: samples,
            dimension: TextureDimension::D2,
            format: TextureFormat::R16Float,
            usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
            view_formats: Vec::new(),
        });
        let view = self.adapter.create_texture_view(texture, &TextureViewDesc::default());
        let c = CountTarget { texture, view, width, height, samples, used: false };
        if let Some(o) = self.queries.objects.get_mut(q) {
            o.count_targets.push(c);
        }
        c
    }

    fn mark_count_target_used(&mut self, q: u32, texture: TextureId) {
        if let Some(c) = self.queries.objects.get_mut(q).and_then(|o| o.count_targets.iter_mut().find(|c| c.texture == texture)) {
            c.used = true;
        }
    }

    /// `glEndQuery` of an emulated `GL_SAMPLES_PASSED` query `name`: sums its count targets on the GPU into a buffer and reads
    /// it back as the query's count. Returns whether the query was emulated.
    pub(crate) fn end_exact_query(&mut self, name: u32) -> bool {
        if !self.query_exact(name) {
            return false;
        }
        self.fold_count_targets(name);
        let Some(q) = self.queries.objects.get_mut(name) else { return true };
        let targets = std::mem::take(&mut q.count_targets);
        q.result = 0;
        q.cpu_count = 0;
        q.count_bound = 0;
        let acc = q.sum_buffer;
        for c in targets {
            self.release_count_target(c);
        }
        let Some(acc) = acc else {
            // Nothing was drawn while it was active.
            if let Some(q) = self.queries.objects.get_mut(name) {
                q.available = true;
                q.pending = Pending::None;
            }
            return true;
        };
        self.submit();
        let readback = self.adapter.readback(&ReadSource::Buffer { buffer: acc, offset: 0, size: 8 });
        // (Word 1 counts the samples that reached 2048 within one fold: a single draw with that many layers on one sample, which
        // f16 cannot count past. Never silent: it is reported.)
        let combine = Box::new(|d: &[Vec<u8>]| {
            let w = |i: usize| d.first().and_then(|b| b.get(i * 4..i * 4 + 4)).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or([0; 4])));
            if w(1) != 0 {
                eprintln!("Twilight: GL_SAMPLES_PASSED: {} samples reached the 2048 passes one draw can count exactly; the count may be low", w(1));
            }
            u64::from(w(0))
        });
        if let Some(q) = self.queries.objects.get_mut(name) {
            q.available = false;
            q.pending = Pending::Counts { counts: vec![PendingCount { reads: vec![readback], combine }], reads: Vec::new(), base: 0 };
        }
        true
    }

    /// Adds the counts of the used count targets of query `name` into its u32 accumulator (`sum_buffer`, created zeroed the first
    /// time) on the GPU; the targets are cleared by their next draw.
    pub(crate) fn fold_count_targets(&mut self, name: u32) {
        let Some(q) = self.queries.objects.get_mut(name) else { return };
        let used: Vec<CountTarget> = q.count_targets.iter().filter(|c| c.used).copied().collect();
        q.count_bound = 0;
        if used.is_empty() {
            return;
        }
        for c in q.count_targets.iter_mut() {
            c.used = false;
        }
        let existing = q.sum_buffer;
        let adapter = self.adapter.clone();
        let pipes = *self.queries.sum_pipelines.get_or_insert_with(|| sum_pipelines(&adapter));
        self.end_pass();
        let acc = match existing {
            Some(b) => b,
            None => {
                let b = adapter.create_buffer(&BufferDesc { label: "Twilight sample count sum", size: 16, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
                self.stream.upload_buffer(b, 0, &[0; 16]);
                if let Some(q) = self.queries.objects.get_mut(name) {
                    q.sum_buffer = Some(b);
                }
                b
            }
        };
        for c in &used {
            let (p, bgl) = if c.samples > 1 { pipes.multi } else { pipes.single };
            let group = adapter.create_bind_group(&BindGroupDesc {
                layout: bgl,
                entries: vec![
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(c.view) },
                    BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: acc, offset: 0, size: None } },
                ],
            });
            self.stream.release_after_submit(Resource::BindGroup(group));
            self.stream.begin_compute_pass();
            self.stream.pass_command(Command::SetComputePipeline(p));
            self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
            self.stream.pass_command(Command::Dispatch { x: c.height.div_ceil(64), y: 1, z: 1 });
        }
        self.stream.end_pass();
    }

    fn release_count_target(&mut self, c: CountTarget) {
        self.stream.release_after_submit(Resource::TextureView(c.view));
        self.stream.release_after_submit(Resource::Texture(c.texture));
    }

    /// Releases what an emulated query holds (it begins again or is deleted).
    pub(crate) fn release_exact(&mut self, name: u32) {
        let Some(q) = self.queries.objects.get_mut(name) else { return };
        let targets = std::mem::take(&mut q.count_targets);
        let sum = q.sum_buffer.take();
        for c in targets {
            self.release_count_target(c);
        }
        if let Some(b) = sum {
            self.stream.release_after_submit(Resource::Buffer(b));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_count_target_takes_the_first_free_location() {
        assert_eq!(count_location(&[], 8), Some(0));
        assert_eq!(count_location(&[None, None], 8), Some(0));
        assert_eq!(count_location(&[None; 8], 4), Some(0));
        assert!(sum_wgsl(true).contains("textureNumSamples") && !sum_wgsl(false).contains("textureNumSamples"));
    }

    #[test]
    fn the_probe_of_a_backend_that_reports_zero_finds_booleans() {
        // (The null adapter's readbacks complete at once, with zeros: not the 16 samples of the quad.)
        let a: SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
        assert_eq!(probe_counts(&a), Some(Backend::Boolean));
        assert_eq!(probe_counts(&a), Some(Backend::Boolean), "probed once");
    }

    /// An emulated query: no native slots; its count comes from the summed count targets (a readback), and conditional
    /// rendering on it reads the sum on the GPU.
    #[test]
    fn emulated_queries_sum_their_count_targets() {
        use crate::buffers::spy::spy_context;
        use std::sync::atomic::Ordering;
        TEST_EXACT.with(|c| c.set(true));
        let (mut c, spy) = spy_context();
        let q = c.gen_queries(1).unwrap()[0];
        c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap();
        assert!(c.query_exact(q));
        assert_eq!(c.active_occlusion_query_name_for_pass(), None, "no native slot");
        let t = c.count_target(q, 64, 64, 1);
        c.mark_count_target_used(q, t.texture);
        spy.done.store(false, Ordering::SeqCst);
        c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
        let o = c.queries.objects.get(q).unwrap();
        assert!(!o.available && o.sum_buffer.is_some() && o.count_targets.is_empty());
        assert_eq!(c.condition_known(q), super::super::conditional::CondKnown::Gpu);
        *spy.readback_bytes.lock().unwrap() = Some(4096u32.to_le_bytes().to_vec());
        spy.done.store(true, Ordering::SeqCst);
        assert_eq!(c.get_query_object(q, GL_QUERY_RESULT, "t").unwrap(), 4096);
        // A query that drew nothing is available at once with 0.
        c.begin_query(GL_SAMPLES_PASSED, 0, q, "glBeginQuery").unwrap();
        c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
        assert!(c.queries.objects.get(q).unwrap().available);
        assert_eq!(c.get_query_object(q, GL_QUERY_RESULT, "t").unwrap(), 0);
        TEST_EXACT.with(|c| c.set(false));
    }

    /// An emulated query that drew nothing has its result (0) at once, but it is reported available only after the earlier
    /// queries of its type (occlusion_query_order while the probe has not answered: the last query, empty, was available before
    /// the summed counts of the ones before it were read back).
    #[test]
    fn an_empty_emulated_query_is_available_after_the_earlier_ones() {
        use crate::buffers::spy::spy_context;
        use std::sync::atomic::Ordering;
        TEST_EXACT.with(|c| c.set(true));
        let (mut c, spy) = spy_context();
        let ids = c.gen_queries(2).unwrap();
        spy.done.store(false, Ordering::SeqCst);
        spy.per_future.store(true, Ordering::SeqCst);
        *spy.readback_bytes.lock().unwrap() = Some(64u32.to_le_bytes().to_vec());
        c.begin_query(GL_SAMPLES_PASSED, 0, ids[0], "glBeginQuery").unwrap();
        let t = c.count_target(ids[0], 64, 64, 1);
        c.mark_count_target_used(ids[0], t.texture);
        c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
        c.begin_query(GL_SAMPLES_PASSED, 0, ids[1], "glBeginQuery").unwrap();
        c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
        let avail = |c: &mut Context, q: u32| c.get_query_object(q, GL_QUERY_RESULT_AVAILABLE, "t").unwrap() != 0;
        assert!(!avail(&mut c, ids[1]), "the earlier query's count is still being read back");
        assert_eq!(c.get_query_object(ids[1], GL_QUERY_RESULT, "t").unwrap(), 0);
        assert!(avail(&mut c, ids[0]), "waiting for the later result waited for the earlier one");
        assert_eq!(c.get_query_object(ids[0], GL_QUERY_RESULT, "t").unwrap(), 64);
        TEST_EXACT.with(|c| c.set(false));
    }
}
