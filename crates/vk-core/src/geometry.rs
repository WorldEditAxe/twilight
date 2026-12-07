//! Pipelines with a geometry shader.
//!
//! WebGPU has no geometry stage: the vertex shader and the geometry shader run as compute passes ahead of the draw, and
//! the draw reads the vertices the geometry shader emitted through the index list of its primitives (see
//! `vk_shader::geometry` for the shaders). This is what a pipeline keeps of that: the generated vertex passes, the
//! vertex input they pull, and the WebGPU layouts and pipelines of the passes for the draws it is used with.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use vk_shader::{BindingMap, GeometryDraw, GeometryInput, GeometryLayout, GeometryModules, IndexKind, PassModule, StageRef, VertexAttrib};
use vk_types::*;

use crate::descriptor::GroupSpec;
use crate::device::Device;
use crate::pipeline::StageSetup;
use crate::tessellation::{compute_pass, standalone_pass, TessAttrib, TessPass, TessSlot};
use crate::util::{diag, lock};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum GeometryPass {
    /// The vertex pass for a vertex input set at draw time (the number [`DynamicCaches::index`] gave it).
    Dynamic(u32, IndexKind),
    Cache(IndexKind),
    /// The geometry pass for draws of a primitive type, with the first (or last) vertex of a primitive provoking.
    Geometry(GeometryDraw, bool, bool),
    /// The evaluation shader as a compute pass (a pipeline with tessellation and a geometry shader).
    Capture,
}

/// The WebGPU objects for one assignment of unfilterable-float bindings (see `Pipeline::binding_variant`).
pub struct GeometryVariant {
    /// The application groups of the passes of the vertex stage (a pipeline without tessellation), the geometry stage and the
    /// evaluation stage (a pipeline with tessellation).
    vs: Option<Arc<Vec<GroupSpec>>>,
    gs: Arc<Vec<GroupSpec>>,
    tes: Option<Arc<Vec<GroupSpec>>>,
    passes: Mutex<HashMap<GeometryPass, Arc<TessPass>>>,
}

/// A stage's shader as the generators take it.
pub(crate) struct StageData {
    pub(crate) words: Arc<Vec<u32>>,
    pub(crate) entry: String,
    pub(crate) spec: HashMap<u32, Vec<u8>>,
    pub(crate) map: BindingMap,
}

impl StageData {
    pub(crate) fn new(s: &StageSetup, map: &BindingMap) -> StageData {
        StageData { words: s.words.clone(), entry: s.entry.clone(), spec: s.spec.clone(), map: map.clone() }
    }
}

/// What a geometry shader that reads the output of the tessellation needs besides the shaders of the tessellation.
pub struct TessFeed {
    /// Vertex slots per patch in the records the evaluation shader's capture pass writes.
    pub per_patch: u32,
    /// The primitives the tessellator generates (what the geometry shader reads).
    pub draw: GeometryDraw,
    capture: PassModule,
    tcs: StageData,
    tes: StageData,
}

/// The passes that count the primitives the geometry shader emitted to a vertex stream and capture them.
pub struct FeedbackPasses {
    pub per: u32,
    pub ipi: u32,
    pub prefix: Arc<TessPass>,
    pub capture: Option<Arc<TessPass>>,
    /// The transform feedback buffers (by number) the stream captures to, and the ones the capture pass binds (one for
    /// each WebGPU buffer).
    pub buffers: Vec<u32>,
    pub primaries: Vec<u32>,
}

pub struct Geometry {
    pub layout: GeometryLayout,
    /// The tessellation that feeds the geometry shader, if the pipeline has one.
    pub feed: Option<TessFeed>,
    /// The WebGPU group the emulation buffers are bound to.
    pub extra_group: u32,
    pub attribs: Vec<TessAttrib>,
    pub slots: Vec<TessSlot>,
    /// The locations the vertex shader reads (for a dynamic vertex input).
    pub vs_inputs: Vec<u32>,
    dynamic: crate::dyncache::DynamicCaches,
    pulled: Vec<VertexAttrib>,
    modules: GeometryModules,
    vs: StageData,
    gs: StageData,
    geometry_modules: Mutex<HashMap<(GeometryDraw, bool, bool), Arc<PassModule>>>,
    variants: Mutex<HashMap<u64, Arc<GeometryVariant>>>,
    feedback: Mutex<HashMap<(u32, Vec<u32>), Arc<FeedbackPasses>>>,
}

impl Geometry {
    /// The variant for the application groups `groups` (the key is the mask of unfilterable-float bindings).
    pub fn variant(&self, dev: &Device, groups: &[GroupSpec], mask: u64) -> Arc<GeometryVariant> {
        if let Some(v) = lock(&self.variants).get(&mask) {
            return v.clone();
        }
        // (Each pass binds just the descriptors of its own stage.)
        let v = Arc::new(GeometryVariant {
            vs: self.feed.is_none().then(|| crate::descriptor::stage_groups(dev, groups, &self.vs.map)),
            gs: crate::descriptor::stage_groups(dev, groups, &self.gs.map),
            tes: self.feed.as_ref().map(|f| crate::descriptor::stage_groups(dev, groups, &f.tes.map)),
            passes: Mutex::new(HashMap::new()),
        });
        lock(&self.variants).insert(mask, v.clone());
        v
    }

    fn input<'a>(&'a self, spec_vs: &'a HashMap<u32, Vec<u8>>, spec_gs: &'a HashMap<u32, Vec<u8>>) -> GeometryInput<'a> {
        GeometryInput {
            vs: StageRef { words: &self.vs.words, entry: &self.vs.entry, spec: spec_vs, robust: self.vs.map.robust },
            gs: StageRef { words: &self.gs.words, entry: &self.gs.entry, spec: spec_gs, robust: self.gs.map.robust },
            vs_map: &self.vs.map,
            gs_map: &self.gs.map,
            attribs: &self.pulled,
            slots: self.slots.len() as u32,
            extra_group: self.extra_group,
        }
    }

    /// The passes of vertex stream `stream` for counting and capturing to buffers bound as `alias` says (see
    /// `Exec::xfb_alias`; generated on first use); `None` when they cannot be made.
    pub fn feedback(&self, dev: &Device, stream: u32, alias: &[u32]) -> Option<Arc<FeedbackPasses>> {
        let key = (stream, alias.to_vec());
        if let Some(f) = lock(&self.feedback).get(&key) {
            return Some(f.clone());
        }
        let m = match vk_shader::geometry_feedback_modules(&self.input(&self.vs.spec, &self.gs.spec), stream, alias) {
            Ok(m) => m,
            Err(e) => {
                diag(&format!("geometry feedback pass: {e}"));
                return None;
            }
        };
        if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
            eprintln!("vk-core: ---- WGSL of geometry feedback prefix, stream {stream}\n{}\nvk-core: ---- end", m.prefix.wgsl);
            if let Some(c) = &m.capture {
                eprintln!("vk-core: ---- WGSL of geometry feedback capture, stream {stream}\n{}\nvk-core: ---- end", c.wgsl);
            }
        }
        let f = Arc::new(FeedbackPasses {
            per: m.per,
            ipi: m.ipi,
            prefix: standalone_pass(dev, &m.prefix, "vk geometry feedback prefix"),
            capture: m.capture.as_ref().map(|c| standalone_pass(dev, c, "vk geometry feedback capture")),
            buffers: m.buffers,
            primaries: m.primaries,
        });
        lock(&self.feedback).insert(key, f.clone());
        Some(f)
    }

    /// The vertex pass key for the vertex input `fetch` of a draw (generated on first use).
    pub fn dynamic_cache(&self, fetch: &crate::pulled::Fetch, index: IndexKind) -> Option<GeometryPass> {
        let n = self.dynamic.index(fetch, || {
            vk_shader::vertex_cache_modules(&vk_shader::VertexCacheInput {
                vs: StageRef { words: &self.vs.words, entry: &self.vs.entry, spec: &self.vs.spec, robust: self.vs.map.robust },
                consumer: StageRef { words: &self.gs.words, entry: &self.gs.entry, spec: &self.gs.spec, robust: self.gs.map.robust },
                consumer_stage: vk_shader::Stage::Geometry,
                vs_map: &self.vs.map,
                attribs: &fetch.pulled,
                slots: fetch.slots.len() as u32,
                extra_group: self.extra_group,
            })
        })?;
        Some(GeometryPass::Dynamic(n, index))
    }

    /// The geometry pass for draws of `draw` primitives; `None` when it cannot be made.
    fn geometry_module(&self, draw: GeometryDraw, provoking_first: bool, reverse_winding: bool) -> Option<Arc<PassModule>> {
        if let Some(m) = lock(&self.geometry_modules).get(&(draw, provoking_first, reverse_winding)) {
            return Some(m.clone());
        }
        let result = match &self.feed {
            Some(f) => vk_shader::tess_geometry_pass(&f.input(&self.gs, self.extra_group), provoking_first, reverse_winding),
            None => vk_shader::geometry_pass(&self.input(&self.vs.spec, &self.gs.spec), draw, provoking_first),
        };
        let m = match result {
            Ok(m) => Arc::new(m),
            Err(e) => {
                diag(&format!("geometry pass: {e}"));
                return None;
            }
        };
        if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
            eprintln!("vk-core: ---- WGSL of geometry pass {draw:?}\n{}\nvk-core: ---- end", m.wgsl);
        }
        lock(&self.geometry_modules).insert((draw, provoking_first, reverse_winding), m.clone());
        Some(m)
    }
}

impl GeometryVariant {
    /// The compute pass `key` for this variant (created on first use); `None` when its module cannot be made.
    pub fn pass(&self, dev: &Device, g: &Geometry, key: GeometryPass) -> Option<Arc<TessPass>> {
        if let Some(p) = lock(&self.passes).get(&key) {
            return Some(p.clone());
        }
        let p = match key {
            GeometryPass::Cache(k) => compute_pass(dev, self.vs.as_ref()?, g.extra_group, g.modules.cache_for(k), "vk geometry vertex cache"),
            GeometryPass::Dynamic(i, k) => compute_pass(dev, self.vs.as_ref()?, g.extra_group, vk_shader::cache_module_for(&g.dynamic.get(i), k), "vk geometry vertex cache"),
            GeometryPass::Capture => compute_pass(dev, self.tes.as_ref()?, g.extra_group, &g.feed.as_ref()?.capture, "vk tessellation geometry capture"),
            GeometryPass::Geometry(draw, first, reversed) => {
                let m = g.geometry_module(draw, first, reversed)?;
                compute_pass(dev, &self.gs, g.extra_group, &m, "vk geometry pass")
            }
        };
        lock(&self.passes).insert(key, p.clone());
        Some(p)
    }
}

impl TessFeed {
    fn input<'a>(&'a self, gs: &'a StageData, extra_group: u32) -> vk_shader::TessGeometryInput<'a> {
        vk_shader::TessGeometryInput {
            tcs: StageRef { words: &self.tcs.words, entry: &self.tcs.entry, spec: &self.tcs.spec, robust: self.tcs.map.robust },
            tes: StageRef { words: &self.tes.words, entry: &self.tes.entry, spec: &self.tes.spec, robust: self.tes.map.robust },
            gs: StageRef { words: &gs.words, entry: &gs.entry, spec: &gs.spec, robust: gs.map.robust },
            tes_map: &self.tes.map,
            gs_map: &gs.map,
            extra_group,
        }
    }
}

/// What `build` needs of the pipeline's stages: the vertex and the geometry stage with the binding maps the groups
/// gave them.
pub(crate) struct GeometryStages<'a> {
    pub vs: (&'a StageSetup, &'a BindingMap),
    pub gs: (&'a StageSetup, &'a BindingMap),
}

/// Generates the passes of a pipeline with a geometry shader.
pub(crate) fn build(dev: &Device, st: &crate::gfxstate::GraphicsState, stages: &GeometryStages, extra_group: u32) -> Result<Geometry, VkResult> {
    if extra_group as usize >= dev.adapter.limits().max_bind_groups as usize {
        diag("a pipeline with a geometry shader needs one more descriptor set than the device allows");
        return Err(VK_ERROR_TOO_MANY_OBJECTS);
    }
    // The vertex input the vertex pass pulls: the attributes the vertex shader reads, from the bindings behind them.
    let locations: Vec<u32> = stages.vs.0.info.inputs.iter().map(|i| i.location).collect();
    let fetch = match st.vertex_input.as_ref() {
        Some(vi) => crate::pulled::Fetch::new(&locations, &vi.bindings, &vi.attributes, &vi.divisors, dev.enabled.linear_srgb_vertices(), crate::tessellation::pull_slots(dev.adapter.limits()))?,
        None => crate::pulled::Fetch::default(),
    };
    let crate::pulled::Fetch { attribs, slots, pulled } = fetch;
    let (vs, gs) = (StageData::new(stages.vs.0, stages.vs.1), StageData::new(stages.gs.0, stages.gs.1));
    let input = GeometryInput {
        vs: StageRef { words: &vs.words, entry: &vs.entry, spec: &vs.spec, robust: vs.map.robust },
        gs: StageRef { words: &gs.words, entry: &gs.entry, spec: &gs.spec, robust: gs.map.robust },
        vs_map: &vs.map,
        gs_map: &gs.map,
        attribs: &pulled,
        slots: slots.len() as u32,
        extra_group,
    };
    let modules = vk_shader::geometry_modules(&input).map_err(|e| {
        diag(&format!("geometry shader: {e}"));
        VK_ERROR_INVALID_SHADER_NV
    })?;
    if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
        for (i, c) in modules.cache.iter().enumerate() {
            eprintln!("vk-core: ---- WGSL of geometry vertex pass {i}\n{}\nvk-core: ---- end", c.wgsl);
        }
    }
    Ok(Geometry {
        layout: modules.layout,
        feed: None,
        extra_group,
        attribs,
        slots,
        vs_inputs: locations,
        dynamic: Default::default(),
        pulled,
        modules,
        vs,
        gs,
        geometry_modules: Mutex::new(HashMap::new()),
        variants: Mutex::new(HashMap::new()),
        feedback: Mutex::new(HashMap::new()),
    })
}

/// What `build_tess` needs of the pipeline's stages: the vertex, control, evaluation and geometry stage with the binding
/// maps the groups gave them.
pub(crate) struct TessGeometryStages<'a> {
    pub vs: (&'a StageSetup, &'a BindingMap),
    pub tcs: (&'a StageSetup, &'a BindingMap),
    pub tes: (&'a StageSetup, &'a BindingMap),
    pub gs: (&'a StageSetup, &'a BindingMap),
}

/// Generates the passes of a pipeline with tessellation and a geometry shader that run after the tessellation's own (see
/// [`crate::tessellation::build`]): the evaluation shader as a compute pass, and the geometry shader over its records.
pub(crate) fn build_tess(dev: &Device, stages: &TessGeometryStages, extra_group: u32) -> Result<Geometry, VkResult> {
    if extra_group as usize >= dev.adapter.limits().max_bind_groups as usize {
        diag("a pipeline with a geometry shader needs one more descriptor set than the device allows");
        return Err(VK_ERROR_TOO_MANY_OBJECTS);
    }
    let (vs, tcs, tes, gs) = (StageData::new(stages.vs.0, stages.vs.1), StageData::new(stages.tcs.0, stages.tcs.1), StageData::new(stages.tes.0, stages.tes.1), StageData::new(stages.gs.0, stages.gs.1));
    let mut feed = TessFeed { per_patch: 0, draw: GeometryDraw::Triangles, capture: PassModule { wgsl: String::new(), entry_point: String::new(), extras: Vec::new() }, tcs, tes };
    let modules = vk_shader::tess_geometry_modules(&feed.input(&gs, extra_group)).map_err(|e| {
        diag(&format!("geometry shader after tessellation: {e}"));
        VK_ERROR_INVALID_SHADER_NV
    })?;
    if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
        eprintln!("vk-core: ---- WGSL of tessellation geometry capture\n{}\nvk-core: ---- end", modules.capture.wgsl);
    }
    feed.per_patch = modules.per_patch;
    feed.draw = modules.draw;
    feed.capture = modules.capture;
    Ok(Geometry {
        layout: modules.layout,
        feed: Some(feed),
        extra_group,
        attribs: Vec::new(),
        slots: Vec::new(),
        vs_inputs: Vec::new(),
        dynamic: Default::default(),
        pulled: Vec::new(),
        modules: GeometryModules { cache: Vec::new(), layout: modules.layout },
        vs,
        gs,
        geometry_modules: Mutex::new(HashMap::new()),
        variants: Mutex::new(HashMap::new()),
        feedback: Mutex::new(HashMap::new()),
    })
}
