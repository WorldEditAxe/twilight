//! Draw templates: the prepared state of a draw (`Exec::draw_once_stages`), kept for the next draw with the same pipeline,
//! descriptor sets (identity, version, dynamic offsets), vertex and index buffers in the same environment, which replays it
//! with its own push constants and draw parameters (see [`Exec::draw_from_template`]). The templates outlive a submission: the
//! device keeps them between batches ([`TemplateStore`]).
//!
//! The environment is everything else a draw's preparation reads from the command buffer's state: the render pass and
//! subpass (attachments, area, locations), viewports, scissors, the other dynamic state, queries, heaps. Commands that set any
//! of it make the environment of the next draw be worked out again ([`Exec::template_env`]); environments with the same
//! contents have the same id, which is part of a template's key. Commands that only change contents (dispatches, transfers,
//! barriers) leave it as it is: what a template depends on beyond the state is the bind groups the device keeps (a template
//! is dropped once the cache let one go: [`crate::descriptor::GROUP_EVICTIONS`]) and the depth ranges of images
//! and the raw levels of block-compressed images ([`crate::resource::IMAGE_EPOCH`]), which every replay compares.
//!
//! The draws a template is made of are the plain ones (each draw into a pass of its target is one draw of one pipeline
//! variant; nothing copied, staged, decoded, mirrored or run ahead for them; no stores), whose preparation then depends on
//! nothing else: [`Exec::pipe_templatable`] and [`Exec::draw_templatable`] say which. A draw into several targets (a
//! multisampled subpass drawn sample by sample) keeps the record of each.
//!
//! `VK_TWILIGHT_TEMPLATES=0` turns them off; `VK_TWILIGHT_TEMPLATE_CHECK=1` prepares every draw that has a template in full
//! anyway and compares what it made with the template (differences are printed on stderr and counted).

use super::*;
use crate::pipeline::VertexLayout;
use std::sync::atomic::{AtomicU64, Ordering};

/// Counters of `VK_TWILIGHT_EXEC_TIMES` (printed with the draw steps).
pub(super) const STAT_NAMES: [&str; 10] =
    ["full", "simple", "repeats", "template hits", "misses", "made", "not templatable", "fallbacks", "environments", "check diffs"];
pub(super) static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(super) const FULL: usize = 0;
pub(super) const SIMPLE: usize = 1;
pub(super) const REPEATS: usize = 2;
const HITS: usize = 3;
const MISSES: usize = 4;
const MADE: usize = 5;
const REFUSED: usize = 6;
const FALLBACKS: usize = 7;
const ENVS: usize = 8;
const DIFFS: usize = 9;

/// Templates kept per pipeline entry, pipeline entries and environments (past these the store starts over).
const MAX_PER_PIPE: usize = 8192;
const MAX_PIPES: usize = 4096;
const MAX_ENVS: usize = 1024;

pub(super) fn count(i: usize) {
    if times::on() {
        STATS[i].fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn stats_on() -> bool {
    times::on()
}

/// Why full draws were not simple (`VK_TWILIGHT_EXEC_TIMES`).
static REASONS: std::sync::Mutex<Vec<(&'static str, u64)>> = std::sync::Mutex::new(Vec::new());

pub(super) fn reason(why: &'static str) {
    if times::on() {
        let mut r = lock(&REASONS);
        match r.iter_mut().find(|(w, _)| *w == why) {
            Some((_, n)) => *n += 1,
            None => r.push((why, 1)),
        }
    }
}

/// The line `times` prints.
pub(super) fn stats_line() -> String {
    let mut line = String::from("Twilight: draw templates:");
    for (i, name) in STAT_NAMES.iter().enumerate() {
        line.push_str(&format!(" {name} {};", STATS[i].swap(0, Ordering::Relaxed)));
    }
    line.push_str(&format!(" group evictions {};", crate::descriptor::GROUP_EVICTIONS.load(Ordering::Relaxed)));
    let mut r = lock(&REASONS);
    r.sort_by(|a, b| b.1.cmp(&a.1));
    line.push_str(" not templatable:");
    for (w, n) in r.drain(..) {
        line.push_str(&format!(" {w} {n};"));
    }
    drop(r);
    if check_on() {
        line.push_str(&format!(" (check so far: {} draws, {} differences)", TOTAL_CHECKED.load(Ordering::Relaxed), TOTAL_DIFFS.load(Ordering::Relaxed)));
    }
    line
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VK_TWILIGHT_TEMPLATES").is_none_or(|v| v != "0"))
}

fn check_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VK_TWILIGHT_TEMPLATE_CHECK").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// A difference the check found (the first ones are printed).
fn report(what: &str) {
    static PRINTED: AtomicU64 = AtomicU64::new(0);
    STATS[DIFFS].fetch_add(1, Ordering::Relaxed);
    TOTAL_DIFFS.fetch_add(1, Ordering::Relaxed);
    if PRINTED.fetch_add(1, Ordering::Relaxed) < 300 {
        eprintln!("Twilight: template check: {what}");
    }
}
static TOTAL_DIFFS: AtomicU64 = AtomicU64::new(0);
static TOTAL_CHECKED: AtomicU64 = AtomicU64::new(0);

/// The per-draw state words of `Exec` that go into the state record (`Exec::state_slot`).
#[derive(Clone, PartialEq, Debug)]
pub(super) struct DrawWords {
    line_width: f32,
    fragment_flags: u32,
    discard: [u32; vk_shader::DISCARD_WORDS as usize],
    nv: [u32; vk_shader::NV_WORDS as usize],
    fsr: [u32; vk_shader::FSR_WORDS as usize],
    fdm: [u32; vk_shader::FDM_WORDS as usize],
    dst: [u32; vk_shader::DST_WORDS as usize],
    early: [u32; 3],
    sample_position: (f32, f32),
    line_stipple: [u32; 2],
    conservative: [f32; vk_shader::CONSERVATIVE_WORDS as usize],
    ms: [u32; vk_shader::MS_WORDS as usize],
    target: [i32; 2],
    neg_one: bool,
    shader_bias: crate::formats::ShaderBias,
    bias_clamp: f32,
    bias_count: f32,
    depth_scale: f32,
    depth_remap: Option<f32>,
    depth_mapped: bool,
    soft_depth: Option<[f32; 8]>,
    bias_scale: f32,
    depth_store: (f32, f32),
}

/// What a draw did in the pass of one of its targets.
#[derive(Clone)]
pub(super) struct TargetRec {
    /// The layer, sample and group of targets (`Exec::set_target`).
    target: (u32, u32, u32),
    words: DrawWords,
    xf: ViewportXform,
    view: [f32; 6],
    scissor: [u32; 4],
    /// The groups: index, bind group, dynamic offsets (the state record's and the draw block's not among them), and how many of
    /// those two it holds (0: none, 1: the record, 2: the draw block and the record).
    groups: Vec<(u32, gpu::BindGroupId, Vec<u32>, u8)>,
    /// The pipeline variant (held: the pipeline's cache may let it go).
    variant: gpu::RenderPipelineRef,
    sref: u32,
    blend: [f32; 4],
    /// The state record the draw bound (its push constants and parameters are the draw's own: a replay writes its own).
    data: Arc<[u8]>,
    state_buf: BufferId,
}

/// A prepared draw (see the module).
#[derive(Clone)]
pub(super) struct DrawTemplate {
    /// The pipeline the draw drew with (the bound one, then its variants for the bound descriptors).
    pipe: Arc<Pipeline>,
    vl: Arc<VertexLayout>,
    /// The range the depth attachment held its depths in, and the epochs of the ranges and of the bind group cache then.
    depth_range: Option<Range>,
    image_epoch: u64,
    evictions: u64,
    /// The draw's passes go to lanes (`CommandStream::set_lanes`).
    lanes: bool,
    /// The buffer uses of the draw (merged into the pass's scope).
    scope: Vec<(u64, u8)>,
    /// The stages read the draw parameters.
    params: bool,
    abort: bool,
    /// The vertex buffers and the index buffer as the draw bound them (WebGPU slot, buffer, offset).
    vertex: Vec<(u32, BufferId, u64)>,
    index: Option<(BufferId, IndexFormat, u64)>,
    /// A draw whose vertex stage pulls its vertices: the plan, the facing test and the module (a replay makes its own pull
    /// parameters and group, which hold the draw's parameters).
    pulled: Option<(pulled::PullPlan, Option<vk_shader::PulledFace>, u64)>,
    targets: Vec<TargetRec>,
}

/// What `draw_once_stages` gives a template made of a pulled draw.
pub(super) type PulledSpec = Option<(pulled::PullPlan, Option<vk_shader::PulledFace>, u64)>;

/// The templates of a pipeline (keyed by the bound pipeline, the variant drawn with and whether the draws are indexed).
struct PipeEntry {
    /// Keeps the pipelines the key names by address.
    _bound: Arc<Pipeline>,
    pipe: Arc<Pipeline>,
    /// Whether draws of the pipeline can have templates at all ([`Exec::pipe_templatable`]).
    templatable: bool,
    /// The set numbers the pipeline's groups read and the vertex bindings its vertex layout reads, which the key holds.
    sets: Vec<u32>,
    vb: Vec<u32>,
    map: gpu::FxHashMap<Vec<u64>, Arc<DrawTemplate>>,
}

/// An environment's id and what keeps the objects its words name by address alive.
struct EnvEntry {
    id: u64,
    _hold: Vec<Arc<dyn std::any::Any>>,
}

/// The templates and environments the device keeps between batches.
#[derive(Default)]
pub struct TemplateStore {
    pipes: gpu::FxHashMap<(usize, usize, bool), PipeEntry>,
    envs: gpu::FxHashMap<Vec<u64>, EnvEntry>,
    next_env: u64,
    /// The render passes by their contents (`vkCmdBeginRendering` makes one for each pass it begins): by id, the id of the contents.
    rp_ids: gpu::FxHashMap<u64, u64>,
    rp_contents: gpu::FxHashMap<String, u64>,
}

/// The id of the contents of `rp` (the same for render passes of the same attachments and subpasses).
fn rp_content(s: &mut TemplateStore, rp: &crate::renderpass::RenderPass) -> u64 {
    if let Some(&id) = s.rp_ids.get(&rp.id) {
        return id;
    }
    if s.rp_ids.len() >= 4096 {
        s.rp_ids.clear();
    }
    let text = format!("{:?} {:?} {:?} {:?} {:?}", rp.attachments, rp.subpasses, rp.first_use, rp.last_use, rp.density);
    let next = s.rp_contents.len() as u64 + 1;
    let id = *s.rp_contents.entry(text).or_insert(next);
    s.rp_ids.insert(rp.id, id);
    id
}

// SAFETY: the store is moved between the device (under its mutex) and the one `Exec` running a batch, which is the only user of
// what it holds; the objects it keeps alive (render passes, framebuffers, views, pipelines, queries) are the ones the recorded
// commands of any thread hold already.
unsafe impl Send for TemplateStore {}

#[derive(Default)]
pub(super) struct Templates {
    store: TemplateStore,
    /// The id of the environment of the next draw (`None`: to be worked out).
    env: Option<u64>,
    serial: u64,
    key: Vec<u64>,
    env_words: Vec<u64>,
    /// The template the draw in hand is checked against (`VK_TWILIGHT_TEMPLATE_CHECK`), and the pass serial when it began.
    check: Option<(Arc<DrawTemplate>, u64)>,
}

impl Templates {
    /// The environment of the next draw may differ.
    pub fn bump(&mut self) {
        self.env = None;
        self.serial += 1;
    }

    /// Moves with every [`Templates::bump`]: what was worked out from the state of the command buffer (the passes `Exec::resume_pass`
    /// begins) holds while it stays.
    pub fn serial(&self) -> u64 {
        self.serial
    }
}

impl Exec<'_> {
    /// Takes the device's templates for this batch.
    pub fn adopt_templates(&mut self) {
        if let Some(s) = lock(&self.dev.draw_templates).take() {
            self.templates.store = s;
        }
        self.templates.env = None;
    }

    /// Gives the templates back to the device.
    pub fn keep_templates(&mut self) {
        *lock(&self.dev.draw_templates) = Some(std::mem::take(&mut self.templates.store));
    }

    pub(super) fn draw_words(&self) -> DrawWords {
        DrawWords {
            line_width: self.draw_line_width,
            fragment_flags: self.draw_fragment_flags,
            discard: self.draw_discard,
            nv: self.draw_nv,
            fsr: self.draw_fsr,
            fdm: self.draw_fdm,
            dst: self.draw_dst,
            early: self.draw_early,
            sample_position: self.draw_sample_position,
            line_stipple: self.draw_line_stipple,
            conservative: self.draw_conservative,
            ms: self.draw_ms,
            target: self.target,
            neg_one: self.draw_neg_one,
            shader_bias: self.draw_shader_bias,
            bias_clamp: self.draw_bias_clamp,
            bias_count: self.draw_bias_count,
            depth_scale: self.draw_depth_scale,
            depth_remap: self.draw_depth_remap,
            depth_mapped: self.draw_depth_mapped,
            soft_depth: self.draw_soft_depth,
            bias_scale: self.draw_bias_scale,
            depth_store: self.draw_depth_store,
        }
    }

    fn set_draw_words(&mut self, w: &DrawWords) {
        self.draw_line_width = w.line_width;
        self.draw_fragment_flags = w.fragment_flags;
        self.draw_discard = w.discard;
        self.draw_nv = w.nv;
        self.draw_fsr = w.fsr;
        self.draw_fdm = w.fdm;
        self.draw_dst = w.dst;
        self.draw_early = w.early;
        self.draw_sample_position = w.sample_position;
        self.draw_line_stipple = w.line_stipple;
        self.draw_conservative = w.conservative;
        self.draw_ms = w.ms;
        self.target = w.target;
        self.draw_neg_one = w.neg_one;
        self.draw_shader_bias = w.shader_bias;
        self.draw_bias_clamp = w.bias_clamp;
        self.draw_bias_count = w.bias_count;
        self.draw_depth_scale = w.depth_scale;
        self.draw_depth_remap = w.depth_remap;
        self.draw_depth_mapped = w.depth_mapped;
        self.draw_soft_depth = w.soft_depth;
        self.draw_bias_scale = w.bias_scale;
        self.draw_depth_store = w.depth_store;
    }

    /// The layer, sample and group of targets of the open subpass's pass.
    fn rp_target(&self) -> Option<(u32, u32, u32)> {
        self.rp.as_ref().map(|a| (a.layer, a.sample, a.group))
    }

    /// The id of the environment of the draw in hand (see the module), worked out when a command may have changed it.
    fn template_env(&mut self) -> u64 {
        if let Some(id) = self.templates.env {
            return id;
        }
        let mut w = std::mem::take(&mut self.templates.env_words);
        let mut hold: Vec<Arc<dyn std::any::Any>> = Vec::new();
        let rp = match self.rp.as_ref() {
            Some(a) => rp_content(&mut self.templates.store, &a.rp),
            None => 0,
        };
        self.env_words(rp, &mut w, &mut hold);
        let s = &mut self.templates.store;
        let id = match s.envs.get(w.as_slice()) {
            Some(e) => e.id,
            None => {
                if s.envs.len() >= MAX_ENVS {
                    s.envs.clear();
                    s.pipes.clear();
                }
                s.next_env += 1;
                let id = s.next_env;
                // (`VK_TWILIGHT_TEMPLATE_ENVS=1`: the words of the new environments, to tell what makes them new.)
                static DUMP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *DUMP.get_or_init(|| std::env::var_os("VK_TWILIGHT_TEMPLATE_ENVS").is_some()) && id % 50 < 6 {
                    eprintln!("Twilight: template env {id}: {w:?}");
                }
                s.envs.insert(w.clone(), EnvEntry { id, _hold: hold });
                count(ENVS);
                id
            }
        };
        self.templates.env_words = w;
        self.templates.env = Some(id);
        id
    }

    /// The words of the environment (see the module); `hold`: the objects they name by address.
    fn env_words(&self, rp: u64, w: &mut Vec<u64>, hold: &mut Vec<Arc<dyn std::any::Any>>) {
        use std::hash::{Hash, Hasher};
        let dbg = |x: &dyn std::fmt::Debug| {
            let mut h = gpu::FxHasher::default();
            format!("{x:?}").hash(&mut h);
            h.finish()
        };
        let f = |x: f32| u64::from(x.to_bits());
        let ob = |x: Option<bool>| x.map_or(2, u64::from);
        let ou = |x: Option<u32>| x.map_or(u64::MAX, u64::from);
        let oi = |x: Option<i32>| x.map_or(u64::MAX, |v| u64::from(v as u32));
        w.clear();
        match self.rp.as_ref() {
            None => w.push(0),
            Some(a) => {
                // (The render pass and the framebuffer by their contents: dynamic rendering makes them for each pass.)
                // (And the attachments by their images and what of them they view: applications make views for each frame.)
                let view = |v: &Arc<ImageView>, w: &mut Vec<u64>, hold: &mut Vec<Arc<dyn std::any::Any>>| {
                    if !v.planes.is_empty() || v.whole.is_some() {
                        hold.push(v.clone());
                        w.extend_from_slice(&[1, Arc::as_ptr(v) as usize as u64]);
                        return;
                    }
                    hold.push(v.image.clone());
                    let alias = v.alias.as_ref().map_or(0, |a| {
                        hold.push(a.clone());
                        Arc::as_ptr(a) as usize as u64
                    });
                    let c = &v.components;
                    w.extend_from_slice(&[
                        2,
                        Arc::as_ptr(&v.image) as usize as u64,
                        alias,
                        v.view_type as u32 as u64,
                        v.info.vk as u32 as u64,
                        u64::from(v.aspect_mask),
                        u64::from(v.base_mip) << 32 | u64::from(v.mip_count),
                        u64::from(v.base_layer) << 32 | u64::from(v.layer_count),
                        (c.r as u32 as u64) << 48 | (c.g as u32 as u64) << 32 | (c.b as u32 as u64) << 16 | c.a as u32 as u64,
                        f(v.min_lod),
                        u64::from(v.shared_exponent) << 32 | u64::from(v.weight_word),
                    ]);
                };
                let fb = &a.fb;
                w.extend_from_slice(&[1, rp, u64::from(fb.width), u64::from(fb.height), u64::from(fb.layers), u64::from(fb.imageless), fb.views.len() as u64]);
                for v in &fb.views {
                    view(v, w, hold);
                }
                w.extend_from_slice(&[a.subpass as u64, a.views.len() as u64]);
                for v in &a.views {
                    view(v, w, hold);
                }
                let r = |r: &VkRect2D| [r.offset.x as u32 as u64, r.offset.y as u32 as u64, u64::from(r.extent.width), u64::from(r.extent.height)];
                w.extend_from_slice(&r(&a.area));
                w.push(a.view_areas.len() as u64);
                for v in &a.view_areas {
                    w.extend_from_slice(&r(v));
                }
                w.push(a.locations.len() as u64);
                w.extend(a.locations.iter().map(|&l| u64::from(l)));
                w.push(a.single.len() as u64);
                for s in &a.single {
                    hold.push(s.orig.clone());
                    hold.push(s.ms.clone());
                    w.extend_from_slice(&[s.idx as u64, Arc::as_ptr(&s.orig) as usize as u64, Arc::as_ptr(&s.ms) as usize as u64]);
                }
                w.push(a.fits.len() as u64);
                for s in &a.fits {
                    hold.push(s.orig.clone());
                    hold.push(s.fit.clone());
                    w.extend_from_slice(&[s.idx as u64, Arc::as_ptr(&s.orig) as usize as u64, Arc::as_ptr(&s.fit) as usize as u64]);
                }
                w.push(a.density_offsets.len() as u64);
                w.extend(a.density_offsets.iter().map(|o| (o.x as u32 as u64) << 32 | o.y as u32 as u64));
            }
        }
        w.push(self.viewports.len() as u64);
        for v in &self.viewports {
            w.extend_from_slice(&[f(v.x), f(v.y), f(v.width), f(v.height), f(v.minDepth), f(v.maxDepth)]);
        }
        w.push(self.scissors.len() as u64);
        for s in &self.scissors {
            w.extend_from_slice(&[s.offset.x as u32 as u64, s.offset.y as u32 as u64, u64::from(s.extent.width), u64::from(s.extent.height)]);
        }
        w.push(self.viewport_count as u64);
        w.extend(self.blend.iter().map(|&x| f(x)));
        for s in &self.stencil {
            w.extend_from_slice(&[u64::from(s.read), u64::from(s.write), u64::from(s.reference)]);
        }
        w.extend_from_slice(&[f(self.bias.0), f(self.bias.1), f(self.bias.2)]);
        w.push(self.bias_representation.map_or(u64::MAX, |r| u64::from(r.representation as u32) << 1 | u64::from(r.exact)));
        w.extend_from_slice(&[f(self.line_width), u64::from(self.line_stipple.0), u64::from(self.line_stipple.1)]);
        w.extend_from_slice(&[u64::from(self.patch_points), u64::from(self.domain_upper_left), u64::from(self.flip_winding), u64::from(self.cond_skip)]);
        for h in [&self.heap_resource, &self.heap_sampler] {
            w.push(h.as_ref().map_or(u64::MAX, |h| h.address));
        }
        w.push(u64::from(self.desc_sets[0].iter().any(Option::is_some)));
        w.extend_from_slice(&[self.host_queries.len() as u64, u64::from(self.xfb.is_some()), u64::from(self.stats_fragments.is_some())]);
        w.extend_from_slice(&[u64::from(self.statistics_queries_active()), u64::from(self.xfb_counting())]);
        w.push(dbg(&self.pass_query_set));
        w.push(self.open_query.as_ref().map_or(0, |(p, q)| (Arc::as_ptr(p) as usize as u64) ^ u64::from(*q) << 48));
        // (A draw under an exact occlusion query draws a count variant into a pass with the count attachment: never a template's.)
        w.push(self.exact_occ.as_ref().map_or(0, |e| (Arc::as_ptr(&e.pool) as usize as u64) ^ u64::from(e.query) << 48 ^ 1));
        if let Some((p, _)) = &self.open_query {
            hold.push(p.clone());
        }
        w.extend(self.dispatch_base.iter().chain(&self.dispatch_groups).map(|&x| u64::from(x)));
        // Every field of the dynamic state (a field added to it is a compile error here until it is added).
        let DynamicState {
            cull,
            front_ccw,
            indirect_front_ccw,
            topology,
            depth_test,
            depth_write,
            depth_compare,
            stencil_test,
            stencil_ops,
            discard,
            restart,
            restart_index,
            bias_enable,
            logic_op,
            logic_enable,
            depth_clamp,
            depth_clip,
            polygon,
            samples,
            sample_mask,
            alpha_to_coverage,
            alpha_to_one,
            coverage_to_color,
            coverage_location,
            blend_enable,
            blend_eq,
            write_mask,
            write_enable,
            provoking,
            raster_stream,
            conservative,
            overestimation,
            sample_locations_enable,
            sample_locations,
            blend_advanced,
            line_mode,
            stipple_enable,
            clip_neg_one,
            clamp_range,
            bounds,
            bounds_enable,
            discard_rects,
            discard_enable,
            discard_mode,
            viewport_swizzles,
            w_scalings,
            w_scaling_enable,
            exclusive_scissors,
            exclusive_enables,
            fragment_rate,
            vertex_input,
            vi_serial,
        } = &self.dynamic;
        w.extend_from_slice(&[ou(*cull), ob(*front_ccw), ob(*indirect_front_ccw), oi(*topology), ob(*depth_test), ob(*depth_write), oi(*depth_compare), ob(*stencil_test)]);
        w.push(dbg(stencil_ops));
        w.extend_from_slice(&[ob(*discard), ob(*restart), ou(*restart_index), ob(*bias_enable), oi(*logic_op), ob(*logic_enable), ob(*depth_clamp), ob(*depth_clip)]);
        w.extend_from_slice(&[oi(*polygon), ou(*samples), sample_mask.unwrap_or(u64::MAX), ob(*alpha_to_coverage), ob(*alpha_to_one), ob(*coverage_to_color), ou(*coverage_location)]);
        w.push(blend_enable.len() as u64);
        w.extend(blend_enable.iter().map(|&x| ob(x)));
        w.push(dbg(blend_eq));
        w.push(write_mask.len() as u64);
        w.extend(write_mask.iter().map(|&x| ou(x)));
        w.push(write_enable.len() as u64);
        w.extend(write_enable.iter().map(|&x| u64::from(x)));
        w.extend_from_slice(&[oi(*provoking), ou(*raster_stream), oi(*conservative), overestimation.map_or(u64::MAX, f), ob(*sample_locations_enable)]);
        w.push(dbg(sample_locations));
        w.push(dbg(blend_advanced));
        w.extend_from_slice(&[oi(*line_mode), ob(*stipple_enable), ob(*clip_neg_one)]);
        w.push(dbg(clamp_range));
        w.push(dbg(bounds));
        w.push(ob(*bounds_enable));
        w.push(dbg(discard_rects));
        w.extend_from_slice(&[ob(*discard_enable), oi(*discard_mode)]);
        w.push(dbg(viewport_swizzles));
        w.push(dbg(w_scalings));
        w.push(ob(*w_scaling_enable));
        w.push(dbg(exclusive_scissors));
        w.push(dbg(exclusive_enables));
        w.push(dbg(fragment_rate));
        w.push(vertex_input.as_ref().map_or(0, |v| dbg(v)));
        w.push(*vi_serial);
    }

    /// The key of a draw with the entry `e` (into `key`): the environment, the sets, the vertex and index buffers. `false`: a
    /// set the pipeline reads is not bound (the full path says so).
    fn build_key(&self, env: u64, e: &PipeEntry, indexed: bool, key: &mut Vec<u64>) -> bool {
        key.clear();
        key.push(env);
        for &n in &e.sets {
            let Some(b) = self.sets[0].get(n as usize).and_then(|b| b.as_ref()) else { return false };
            key.extend_from_slice(&[b.set.id, lock(&b.set.data).version, b.dynamic.len() as u64]);
            key.extend(b.dynamic.iter().map(|&d| u64::from(d)));
        }
        for &v in &e.vb {
            match self.vbufs.get(v as usize) {
                Some(Some((b, off))) => key.extend_from_slice(&[b.id, *off]),
                _ => key.extend_from_slice(&[0, 0]),
            }
            key.push(self.vstrides.get(v as usize).map_or(u64::MAX, |&s| u64::from(s)));
            key.push(self.vsizes.get(v as usize).copied().unwrap_or(VK_WHOLE_SIZE));
        }
        if indexed {
            match &self.index {
                Some((b, off, t)) => key.extend_from_slice(&[b.id, *off, *t as u64, self.index_size]),
                None => key.extend_from_slice(&[0, self.null_index.map_or(u64::MAX, |t| t as u64)]),
            }
        }
        true
    }

    /// Whether draws of `pipe` may have templates: a graphics pipeline of a vertex and a fragment stage that read uniform buffers,
    /// read-only storage buffers, sampled images and samplers only, and draw each draw as it comes (see the module).
    pub(super) fn pipe_templatable(pipe: &Pipeline) -> bool {
        let Kind::Graphics(g) = &pipe.kind else { return false };
        !g.serial_prims
            && g.early.is_none()
            && !g.post_depth
            && g.geom.is_none()
            && g.tess.is_none()
            && g.mesh.is_none()
            && !g.vs_capture
            && g.xfb.is_none()
            && !g.ms_once
            && !g.exports_depth
            && !pipe.reads_clock
            && !pipe.arena_buffers
            && pipe.layout.heap.is_none()
            && !pipe.keeps_heap_arrays()
            && pipe.bindless.is_none()
            && pipe.groups.iter().all(|gs| {
                !gs.with_arena
                    && !gs.with_ms
                    && !gs.with_locks
                    && gs.dst.is_empty()
                    && gs.rate.is_none()
                    && gs.density.is_none()
                    && gs.entries.iter().all(|e| {
                        !e.pooled
                            && e.residency.is_none()
                            && e.ycbcr.is_none()
                            && match e.kind {
                                EntryKind::UniformBuffer | EntryKind::SampledImage | EntryKind::CombinedImageSampler | EntryKind::Sampler => true,
                                EntryKind::StorageBuffer => !e.writable,
                                _ => false,
                            }
                    })
            })
    }

    /// Whether what the draw just made may become a template: no descriptor buffers, the images it samples are plain ones (no
    /// peers, linear memory, blocks, slabs, ranges, sparse parts, planes), every group it bound is one the device keeps (see
    /// [`Exec::group_memo_able`]).
    fn draw_templatable(&self, pipe: &Pipeline, groups: &[GroupSpec]) -> bool {
        if self.desc_sets[0].iter().any(Option::is_some) || self.view_only.is_some() {
            reason("template: descriptor buffers / view");
            return false;
        }
        for gs in &pipe.groups {
            for e in gs.entries.iter().filter(|e| matches!(e.kind, EntryKind::SampledImage | EntryKind::CombinedImageSampler)) {
                if let Some((Some(view), _)) = self.bound_image(0, e.set, e.binding, e.element) {
                    let img = view.target();
                    let why = if !view.planes.is_empty() {
                        Some("template: image planes")
                    } else if img.has_raw_levels() || img.zero_blocks_pending() {
                        Some("template: image blocks")
                    } else if img.is_sparse() || img.has_unbound_parts() {
                        Some("template: image sparse")
                    } else if img.peer_group().is_some() {
                        Some("template: image peers")
                    } else if img.linear_backing().is_some() {
                        Some("template: image linear")
                    } else if img.block_link().is_some() || img.twin_of().is_some() || img.slab_link().is_some() {
                        Some("template: image links")
                    } else if img.is_ranged() {
                        Some("template: image ranged")
                    } else {
                        None
                    };
                    if let Some(why) = why {
                        reason(why);
                        return false;
                    }
                }
            }
        }
        let kept = groups.iter().all(|g| g.is_empty() || self.group_memo_able(g, &g.sets(), 0));
        if !kept {
            reason("template: group not cached");
        }
        kept
    }

    /// Whether the bound pipeline's draws as `pipe` may have templates (cached by pipeline).
    pub(super) fn templatable_now(&self, pipe: &Arc<Pipeline>, indexed: bool) -> bool {
        let bound = self.gfx.as_ref().map_or(0, |p| Arc::as_ptr(p) as usize);
        match self.templates.store.pipes.get(&(bound, Arc::as_ptr(pipe) as usize, indexed)) {
            Some(e) => e.templatable,
            None => Self::pipe_templatable(pipe),
        }
    }

    /// Draws with the template of this draw's key, when there is one and it applies (see the module). `false`: the draw is made in full.
    pub(super) fn draw_from_template(&mut self, pipe: &Arc<Pipeline>, indexed: bool, args: Option<TessArgs>, emit: &impl Fn(&mut Self, bool)) -> bool {
        if self.templates.check.take().is_some() {
            // (The draw checked before returned before it got to make its template.)
            report("the full path of a draw with a template stopped before its end (no draw, or not templatable)");
        }
        // (A draw whose indices primitive restart rewrites is made in full: the templates are of draws made with their indices as they
        // were, and the key does not hold the restart state.)
        if !enabled() || self.restart_list.is_some() {
            return false;
        }
        let bound = self.gfx.as_ref().map_or(0, |p| Arc::as_ptr(p) as usize);
        let at = (bound, Arc::as_ptr(pipe) as usize, indexed);
        if !self.templates.store.pipes.get(&at).is_some_and(|e| e.templatable) {
            return false;
        }
        let env = self.template_env();
        let mut key = std::mem::take(&mut self.templates.key);
        let found = match self.templates.store.pipes.get(&at) {
            Some(e) if self.build_key(env, e, indexed, &mut key) => e.map.get(key.as_slice()).cloned(),
            _ => None,
        };
        self.templates.key = key;
        let Some(t) = found else {
            count(MISSES);
            reason("miss");
            return false;
        };
        // What the key does not hold: the pass is open, the depth range, the vertices a draw without indices reads, the groups and
        // ranges as they were.
        let fits = self.stream.render_pass_open()
            && self.view_only.is_none()
            && t.evictions == crate::descriptor::GROUP_EVICTIONS.load(Ordering::Relaxed)
            && t.image_epoch == crate::resource::IMAGE_EPOCH.load(Ordering::Relaxed)
            && self.depth_image().and_then(|i| i.range()) == t.depth_range
            && (indexed || !self.vertices_past_buffers(&t.vl, self.vrange))
            // (A draw with robust vertex access whose fetches are not proven in range is pulled.)
            && (t.pulled.is_some() || !matches!(&pipe.kind, Kind::Graphics(g) if self.robust_pull(g)));
        // (A use of a buffer that conflicts with the pass's: the full path starts a new pass.)
        let current = self.stream.render_pass_open() && self.stream.pass_serial() == self.scope_serial;
        let conflict = current
            && t.scope.iter().any(|(id, f)| {
                let all = f | self.scope.get(id).copied().unwrap_or(0);
                all & USE_STORAGE_WRITE != 0 && all & (USE_UNIFORM | USE_STORAGE_READ) != 0
            });
        if !fits || conflict {
            count(FALLBACKS);
            reason(if conflict {
                "fallback: buffer use conflict"
            } else if !self.stream.render_pass_open() {
                "fallback: pass not open"
            } else if t.evictions != crate::descriptor::GROUP_EVICTIONS.load(Ordering::Relaxed) {
                "fallback: group evictions"
            } else {
                "fallback: other"
            });
            return false;
        }
        // The vertex and index buffers of now (the key holds the buffers and offsets: these are their WebGPU buffers).
        // (Compared with the template's as they are worked out: a pulled draw's template has none, and the draw binds none.)
        let pulled = t.pulled.is_some();
        let mut same_vertex = pulled || t.vertex.len() == t.vl.bindings.len();
        for (slot, &vb) in t.vl.bindings.iter().enumerate() {
            let Some(Some((buf, off))) = self.vbufs.get(vb as usize) else { return false };
            let Some(gpu) = buf.gpu() else { return false };
            if !pulled && same_vertex {
                same_vertex = t.vertex[slot] == (slot as u32, gpu, off + t.vl.shifts.get(slot).copied().unwrap_or(0));
            }
        }
        let vertex = &t.vertex;
        let index = match (indexed, &self.index) {
            (false, _) => None,
            (true, Some((buf, off, ty))) => match (buf.gpu(), to_index_format(*ty)) {
                (Some(gpu), Some(fmt)) => Some((gpu, fmt, *off)),
                _ => return false,
            },
            (true, None) => return false,
        };
        let index = if pulled { None } else { index };
        if !same_vertex || (pulled && !t.vertex.is_empty()) || index != t.index {
            count(FALLBACKS);
            reason("fallback: vertex/index gpu buffers");
            return false;
        }
        // The state records go to the arena, which every target's group binds (one written before into a buffer of its own is
        // not the one to bind again).
        let arena = self.stream.arena_buffer();
        let draw_bytes = pipe.draw_bytes();
        let room: usize = t.targets.iter().map(|r| r.data.len() + STATE_SLOT as usize + if draw_bytes > 0 { draw_bytes as usize + STATE_SLOT as usize } else { 0 }).sum();
        if t.targets.iter().any(|r| r.state_buf != arena) || self.stream.arena_remaining() < room {
            count(FALLBACKS);
            reason("fallback: arena");
            return false;
        }
        if check_on() {
            self.templates.check = Some((t, self.stream.pass_serial()));
            return false;
        }
        // A pulled draw's own pull parameters and group (the module is the template's: the plan and the buffers are the same).
        let run = match (&t.pulled, args) {
            (None, _) => None,
            (Some((plan, face, module)), Some(a)) => {
                let Kind::Graphics(g) = &pipe.kind else { return false };
                self.merged_vertices = None;
                match self.pulled_run(g, &a, *plan, *face, None) {
                    Some(r) if r.module.id == *module => Some(r),
                    _ => {
                        count(FALLBACKS);
                        reason("fallback: pulled run");
                        return false;
                    }
                }
            }
            (Some(_), None) => return false,
        };
        count(HITS);
        if self.slot.as_ref().is_some_and(|s| s.buffer != arena) {
            self.slot = None;
        }
        // The scratch state of the full path's planning (empty after a draw that can have a template).
        self.snapshots.clear();
        self.view_snapshots.clear();
        self.writebacks.clear();
        self.restart_list = None;
        self.pending_scope.clear();
        self.pending_scope.extend_from_slice(&t.scope);
        self.abort_possible |= t.abort;
        self.flush_bda();
        // (A pulled draw has its parameters in the record: the vertex stage reads them.)
        if !t.params && run.is_none() {
            self.draw_params = [0; 3];
        }
        let single = t.targets.len() == 1;
        let mut last = None;
        for rec in &t.targets {
            self.tile_views.clear();
            self.dst_views.clear();
            self.stream.set_lanes(t.lanes);
            let (layer, sample, group) = rec.target;
            self.set_target(layer, sample, group);
            self.set_draw_words(&rec.words);
            if self.applied.viewport != Some(rec.view) {
                let [x, y, width, height, min_depth, max_depth] = rec.view;
                self.stream.pass_command(Command::SetViewport { x, y, width, height, min_depth, max_depth });
                self.applied.viewport = Some(rec.view);
            }
            if self.applied.scissor != Some(rec.scissor) {
                let [x, y, width, height] = rec.scissor;
                self.stream.pass_command(Command::SetScissorRect { x, y, width, height });
                self.applied.scissor = Some(rec.scissor);
            }
            self.commit_scope();
            // The state record: the template's, with the push constants and parameters of this draw.
            // (A pipeline with a draw block and no push constant banks has the template's record as it is: found by its address once placed.)
            let as_is = draw_bytes > 0 && pipe.push_banks == 0;
            let found = if as_is { self.template_record_hit(&rec.data, draw_bytes) } else { None };
            let (state_buf, state_off, draw_off) = match found {
                Some(at) => at,
                None => {
                    let data = self.template_state(&rec.data, pipe, draw_bytes > 0);
                    let bytes = data.len();
                    let at = self.place_state(data, bytes, draw_bytes);
                    if as_is {
                        self.note_origin(&rec.data);
                    }
                    at
                }
            };
            debug_assert_eq!(state_buf, rec.state_buf);
            self.last_state = (state_buf, state_off);
            // (The offsets of a group that holds the state record end with the draw block's, if it holds one, and the record's.)
            let tail = [draw_off as u32, state_off as u32];
            for (index, group, offsets, held) in &rec.groups {
                if *held > 0 && single {
                    last = Some((*index, *group, offsets.clone(), state_buf, *held == 2));
                }
                if let Some(dynamic_offsets) = self.applied.bind_group(*index, *group, offsets, &tail[2 - usize::from(*held)..]) {
                    self.stream.pass_command(Command::SetBindGroup { index: *index, group: *group, dynamic_offsets });
                }
            }
            for &(slot, buffer, offset) in vertex.iter() {
                let s = slot as usize;
                if self.applied.vbufs.len() <= s {
                    self.applied.vbufs.resize(s + 1, None);
                }
                if self.applied.vbufs[s] != Some((buffer, offset)) {
                    self.stream.pass_command(Command::SetVertexBuffer { slot, buffer, offset, size: None });
                    self.applied.vbufs[s] = Some((buffer, offset));
                }
            }
            if let Some((buffer, format, offset)) = index {
                if self.applied.index != Some((buffer, format, offset)) {
                    self.stream.pass_command(Command::SetIndexBuffer { buffer, format, offset, size: None });
                    self.applied.index = Some((buffer, format, offset));
                }
            }
            if let Some(run) = &run {
                self.stream.pass_command(Command::SetBindGroup { index: run.extra_group, group: run.group, dynamic_offsets: Vec::new() });
                if let Some(slot) = self.applied.groups.get_mut(run.extra_group as usize) {
                    *slot = None;
                }
            }
            let id = rec.variant.id();
            if self.applied.pipeline != Some(id) {
                self.stream.pass_command(Command::SetRenderPipeline(id));
                self.applied.pipeline = Some(id);
            }
            if self.applied.stencil_ref != Some(rec.sref) {
                self.stream.pass_command(Command::SetStencilReference(rec.sref));
                self.applied.stencil_ref = Some(rec.sref);
            }
            if self.applied.blend != Some(rec.blend) {
                self.stream.pass_command(Command::SetBlendConstant(rec.blend.map(|x| x as f64)));
                self.applied.blend = Some(rec.blend);
            }
            match &run {
                Some(run) => self.stream.pass_command(Command::Draw { vertex_count: run.vertex_count, instance_count: run.instances, first_vertex: 0, first_instance: run.first_instance }),
                None => emit(self, false),
            }
        }
        self.stream.set_lanes(false);
        // (A draw of one target may be repeated: see `Repeat`.)
        self.repeat = last.filter(|_| !t.lanes && run.is_none()).map(|(group, bind_group, offsets, state_buf, draw)| Repeat {
            pipe: t.pipe.clone(),
            bound,
            indexed,
            params: t.params,
            stamp: (self.stream.pass_serial(), self.stream.pass_command_count()),
            xf: t.targets[0].xf,
            group,
            bind_group,
            offsets,
            state_buf,
            draw,
        });
        true
    }

    /// `VK_TWILIGHT_EXEC_TIMES`: the first reason [`Exec::pull_plan_for`] finds for pulling a draw's vertices.
    pub(super) fn pull_reason(&self, g: &crate::pipeline::Graphics, reads_past: bool) -> &'static str {
        let limits = self.dev.adapter.limits();
        let (max_buffers, max_attributes) = (limits.max_vertex_buffers as usize, limits.max_vertex_attributes as usize);
        let vi = self.input(g);
        if g.geom.is_some() || g.mesh.is_some() || g.tess.is_some() {
            return "pull: stages";
        }
        if reads_past {
            return "pull: reads past buffers";
        }
        if vi.as_ref().is_some_and(|vi| vi.needs_pull(&g.vs_inputs)) {
            return "pull: needs_pull";
        }
        if vi.as_ref().is_some_and(|vi| vi.needs_reinterpret(&g.vs_input_kinds)) {
            return "pull: reinterpret";
        }
        if vi.as_ref().is_some_and(|vi| vi.exceeds_vertex_limits(&g.vs_inputs, max_buffers, max_attributes, g.dynamic.vertex_stride)) {
            return "pull: vertex limits";
        }
        if g.robust_vertex && !g.vs_inputs.is_empty() {
            return "pull: robust vertex";
        }
        if g.vs_capture || g.reads_primitive_id || g.writes_cull {
            return "pull: capture/primitive id/cull";
        }
        if self.effective_provoking_last(g) {
            return "pull: provoking last";
        }
        if self.ms_active(g) {
            return "pull: ms";
        }
        "pull: other (points/lines/conservative/adjacency)"
    }

    /// The state record of a draw that repeats the one before ([`Repeat`]: only the push constants and the draw's parameters
    /// changed since): the last one written with this draw's (`None`: a record that reads more, the shader clock, is made in full).
    /// `VK_TWILIGHT_TEMPLATE_CHECK` makes it in full as well and compares.
    pub(super) fn repeat_state(&mut self, pipe: &Pipeline, xf: ViewportXform, draw_bytes: u64) -> Option<(BufferId, u64, u64)> {
        if pipe.reads_clock || !enabled() {
            return None;
        }
        // (The record of a pipeline with a draw block and no push constant banks is the last one as it is.)
        if draw_bytes > 0 && pipe.push_banks == 0 && !check_on() {
            if let Some(at) = self.repeat_record_hit(draw_bytes) {
                return Some(at);
            }
        }
        let base = std::mem::take(&mut self.slot.as_mut()?.data);
        let data = self.template_state(&base, pipe, draw_bytes > 0);
        if let Some(s) = self.slot.as_mut() {
            s.data = base;
        }
        if check_on() {
            TOTAL_CHECKED.fetch_add(1, Ordering::Relaxed);
            let at = self.state_slot(pipe, 0, xf, draw_bytes);
            let full = self.slot.as_ref().map(|s| s.data.clone()).unwrap_or_default();
            if full != data {
                let first = full.iter().zip(data.iter()).position(|(a, b)| a != b);
                report(&format!("repeat state record ({} vs {} bytes, first difference at byte {first:?})", data.len(), full.len()));
            }
            self.state_spare = data;
            return Some(at);
        }
        let bytes = data.len();
        Some(self.place_state(data, bytes, draw_bytes))
    }

    /// The template's state record with this draw's push constants and draw parameters (`split`: the pipeline has a draw block,
    /// which holds them: the record's are left as they are).
    fn template_state(&mut self, base: &[u8], pipe: &Pipeline, split: bool) -> Vec<u8> {
        let mut data = std::mem::take(&mut self.state_spare);
        data.clear();
        data.extend_from_slice(base);
        if !split {
            data[..PUSH_CONSTANT_BYTES as usize].copy_from_slice(&self.push);
        }
        let records = pipe.state_records.len() + pipe.pair_records.len();
        for b in 1..=pipe.push_banks {
            if let Some(bank) = self.push_banks.get(b as usize - 1) {
                let at = vk_shader::push_bank_offset(records as u32, b) as usize;
                data[at..at + PUSH_CONSTANT_BYTES as usize].copy_from_slice(bank);
            }
        }
        for (i, w) in self.draw_params.iter().enumerate().filter(|_| !split) {
            let at = Y_FLIP_OFFSET as usize + 4 + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        data
    }

    /// The record of the pass of the target just drawn (after its draw command), from what the open pass has bound; `None`
    /// when it is not what a replay would bind (see [`Exec::make_template`]).
    pub(super) fn target_rec(&self, groups: &[GroupSpec], variant: &gpu::RenderPipelineRef, xf: ViewportXform) -> Option<TargetRec> {
        let a = &self.applied;
        let (Some(pipeline), Some(view), Some(scissor), Some(sref), Some(blend)) = (a.pipeline, a.viewport, a.scissor, a.stencil_ref, a.blend) else { return None };
        if pipeline != variant.id() {
            return None;
        }
        let mut tgroups = Vec::with_capacity(groups.len());
        for g in groups {
            let (group, offsets) = a.groups.get(g.group as usize).cloned().flatten()?;
            let held: u8 = if !g.with_state { 0 } else if g.draw_bytes > 0 { 2 } else { 1 };
            let offsets = offsets[..offsets.len().checked_sub(usize::from(held))?].to_vec();
            tgroups.push((g.group, group, offsets, held));
        }
        let slot = self.slot.as_ref()?;
        if (slot.buffer, slot.offset) != self.last_state {
            return None;
        }
        Some(TargetRec {
            target: self.rp_target()?,
            words: self.draw_words(),
            xf,
            view,
            scissor,
            groups: tgroups,
            variant: variant.clone(),
            sref,
            blend,
            data: Arc::from(&slot.data[..]),
            state_buf: self.last_state.0,
        })
    }

    /// Makes the template of the draw just made in full from the records of its targets, when it may have one (see the module);
    /// or compares it with the one it was checked against.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn make_template(&mut self, pipe: &Arc<Pipeline>, groups: &[GroupSpec], vl: &Arc<VertexLayout>, indexed: bool, params: bool, lanes: bool, pulled: PulledSpec, targets: Vec<TargetRec>) {
        let check = self.templates.check.take();
        let made = self.template_of(pipe, groups, vl, indexed, params, lanes, pulled, targets);
        if let Some((old, serial)) = check {
            TOTAL_CHECKED.fetch_add(1, Ordering::Relaxed);
            match &made {
                None => report("the full path of a draw with a template made a draw that cannot have one"),
                Some(new) => self.compare(&old, new, serial),
            }
        }
        let Some(t) = made else {
            count(REFUSED);
            return;
        };
        let env = self.template_env();
        let bound = self.gfx.as_ref().map_or(0, |p| Arc::as_ptr(p) as usize);
        let at = (bound, Arc::as_ptr(pipe) as usize, indexed);
        let mut key = std::mem::take(&mut self.templates.key);
        let ok = match self.templates.store.pipes.get(&at) {
            Some(e) => self.build_key(env, e, indexed, &mut key),
            None => false,
        };
        if ok {
            if let Some(e) = self.templates.store.pipes.get_mut(&at) {
                if e.map.len() >= MAX_PER_PIPE {
                    e.map.clear();
                }
                e.map.insert(key.clone(), Arc::new(t));
                count(MADE);
            }
        }
        self.templates.key = key;
    }

    /// The draw just made in full makes no template (and is no match for the one it was checked against).
    pub(super) fn template_refused(&mut self) {
        if self.templates.check.take().is_some() {
            TOTAL_CHECKED.fetch_add(1, Ordering::Relaxed);
            report("the full path of a draw with a template made a draw that cannot have one");
        }
        count(REFUSED);
    }

    /// The template of the draw just made, `None` when it cannot have one (the pipeline's entry is made on the way).
    #[allow(clippy::too_many_arguments)]
    fn template_of(&mut self, pipe: &Arc<Pipeline>, groups: &[GroupSpec], vl: &Arc<VertexLayout>, indexed: bool, params: bool, lanes: bool, pulled: PulledSpec, targets: Vec<TargetRec>) -> Option<DrawTemplate> {
        let bound = self.gfx.clone()?;
        let at = (Arc::as_ptr(&bound) as usize, Arc::as_ptr(pipe) as usize, indexed);
        let fresh = match self.templates.store.pipes.get(&at) {
            Some(e) => !Arc::ptr_eq(&e.pipe, pipe) || e.vb != vl.bindings,
            None => true,
        };
        if fresh {
            if self.templates.store.pipes.len() >= MAX_PIPES {
                self.templates.store.pipes.clear();
            }
            let mut sets: Vec<u32> = pipe.groups.iter().flat_map(|g| g.entries.iter().map(|e| e.set)).collect();
            sets.sort_unstable();
            sets.dedup();
            let e = PipeEntry { _bound: bound.clone(), pipe: pipe.clone(), templatable: Self::pipe_templatable(pipe), sets, vb: vl.bindings.clone(), map: Default::default() };
            self.templates.store.pipes.insert(at, e);
        }
        if targets.is_empty() {
            reason("template: no targets");
            return None;
        }
        if !self.templates.store.pipes.get(&at).is_some_and(|e| e.templatable) {
            reason("template: pipeline");
            return None;
        }
        if !self.draw_templatable(pipe, groups) {
            return None;
        }
        // The vertex buffers as the draw bound them (each a binding of the application's, bound as it is).
        let a = &self.applied;
        let mut vertex = Vec::with_capacity(vl.bindings.len());
        // (A pulled draw binds no vertex or index buffer: its stage reads them as storage buffers.)
        let bound_slots = if pulled.is_some() { &[][..] } else { &vl.bindings[..] };
        for (slot, &vb) in bound_slots.iter().enumerate() {
            let Some(Some((buf, off))) = self.vbufs.get(vb as usize) else { return None };
            let want = (buf.gpu()?, off + vl.shifts.get(slot).copied().unwrap_or(0));
            if a.vbufs.get(slot).copied().flatten() != Some(want) {
                reason("template: vertex buffer");
                return None;
            }
            vertex.push((slot as u32, want.0, want.1));
        }
        let index = if indexed && pulled.is_none() {
            let (buf, off, ty) = self.index.as_ref()?;
            let want = (buf.gpu()?, to_index_format(*ty)?, *off);
            if a.index != Some(want) || self.index_size < buf.size.saturating_sub(*off) {
                reason("template: index buffer");
                return None;
            }
            Some(want)
        } else {
            None
        };
        Some(DrawTemplate {
            pipe: pipe.clone(),
            vl: vl.clone(),
            depth_range: self.depth_image().and_then(|i| i.range()),
            image_epoch: crate::resource::IMAGE_EPOCH.load(Ordering::Relaxed),
            evictions: crate::descriptor::GROUP_EVICTIONS.load(Ordering::Relaxed),
            lanes,
            scope: self.scope_uses.clone(),
            params,
            abort: pipe.groups.iter().any(|g| g.with_abort),
            vertex,
            index,
            pulled,
            targets,
        })
    }

    /// `VK_TWILIGHT_TEMPLATE_CHECK`: what the full path made (`new`) against the template `old` as a replay would have drawn
    /// with it (`serial`: the pass serial when the draw began).
    fn compare(&mut self, old: &DrawTemplate, new: &DrawTemplate, serial: u64) {
        let mut diffs: Vec<String> = Vec::new();
        // (A draw of several targets moves from pass to pass: it ends on its last.)
        if serial != self.stream.pass_serial() && old.targets.len() == 1 && !old.lanes {
            diffs.push("the full path began another pass".into());
        }
        if !Arc::ptr_eq(&old.pipe, &new.pipe) {
            diffs.push("pipeline".into());
        }
        if !Arc::ptr_eq(&old.vl, &new.vl) {
            diffs.push("vertex layout".into());
        }
        let mut field = |name: &str, same: bool, a: String, b: String| {
            if !same {
                diffs.push(format!("{name}: template {a}, full {b}"));
            }
        };
        field("depth range", old.depth_range == new.depth_range, format!("{:?}", old.depth_range), format!("{:?}", new.depth_range));
        field("range epoch", old.image_epoch == new.image_epoch, format!("{}", old.image_epoch), format!("{}", new.image_epoch));
        field("lanes", old.lanes == new.lanes, format!("{}", old.lanes), format!("{}", new.lanes));
        field("buffer uses", old.scope == new.scope, format!("{:?}", old.scope), format!("{:?}", new.scope));
        field("params", old.params == new.params, format!("{}", old.params), format!("{}", new.params));
        field("abort", old.abort == new.abort, format!("{}", old.abort), format!("{}", new.abort));
        field("vertex buffers", old.vertex == new.vertex, format!("{:?}", old.vertex), format!("{:?}", new.vertex));
        field("index buffer", old.index == new.index, format!("{:?}", old.index), format!("{:?}", new.index));
        field("pulled", format!("{:?}", old.pulled) == format!("{:?}", new.pulled), format!("{:?}", old.pulled), format!("{:?}", new.pulled));

        field("targets", old.targets.len() == new.targets.len(), format!("{}", old.targets.len()), format!("{}", new.targets.len()));
        for (i, (o, n)) in old.targets.iter().zip(&new.targets).enumerate() {
            let mut field = |name: &str, same: bool, a: String, b: String| {
                if !same {
                    diffs.push(format!("target {i} {name}: template {a}, full {b}"));
                }
            };
            field("target", o.target == n.target, format!("{:?}", o.target), format!("{:?}", n.target));
            field("draw words", o.words == n.words, format!("{:?}", o.words), format!("{:?}", n.words));
            field("viewport transform", format!("{:?}", o.xf) == format!("{:?}", n.xf), format!("{:?}", o.xf), format!("{:?}", n.xf));
            field("viewport", o.view == n.view, format!("{:?}", o.view), format!("{:?}", n.view));
            field("scissor", o.scissor == n.scissor, format!("{:?}", o.scissor), format!("{:?}", n.scissor));
            field("groups", o.groups == n.groups, format!("{:?}", o.groups), format!("{:?}", n.groups));
            field("pipeline variant", o.variant.id() == n.variant.id(), format!("{:?}", o.variant.id()), format!("{:?}", n.variant.id()));
            field("stencil reference", o.sref == n.sref, format!("{}", o.sref), format!("{}", n.sref));
            field("blend constant", o.blend == n.blend, format!("{:?}", o.blend), format!("{:?}", n.blend));
            field("state buffer", o.state_buf == n.state_buf, format!("{:?}", o.state_buf), format!("{:?}", n.state_buf));
            // The record a replay writes: the template's with the push constants and parameters of now (those the full path wrote:
            // the push constants and parameters stay the same over the draw).
            let expected = self.template_state(&o.data, &old.pipe, old.pipe.draw_bytes() > 0);
            if expected[..] != n.data[..] {
                let first = expected.iter().zip(n.data.iter()).position(|(a, b)| a != b);
                diffs.push(format!("target {i} state record ({} vs {} bytes, first difference at byte {first:?})", expected.len(), n.data.len()));
            }
            self.state_spare = expected;
        }
        for d in diffs {
            report(&d);
        }
    }
}
