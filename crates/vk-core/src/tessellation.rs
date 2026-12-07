//! Tessellated pipelines.
//!
//! WebGPU has no tessellation stages: the vertex shader, the tessellation control shader and the fixed-function
//! tessellator run as compute passes ahead of the draw, and the evaluation shader is the vertex stage of an indirect
//! draw (see `vk_shader::prerast` for the shaders). This is what a pipeline keeps of that: the generated modules, the
//! vertex input the vertex pass pulls, and the WebGPU layouts and pipelines of the passes. The passes share the
//! application's bind groups (0..n); each pass has one more group, [`Tessellation::extra_group`], for the buffers the
//! emulation passes between them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use gpu::shader_stage;
use gpu::{
    BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingType, BufferBindingType, ComputePipelineDesc, ComputePipelineRef,
    ModuleRef, PipelineLayoutId, PipelineLayoutRef, ProgrammableStage, ShaderModuleDesc, ShaderModuleId,
};
use vk_shader::{ExtraBinding, ExtraType, IndexKind, StageRef, TessInput, TessLayout, TessModules, ENTRY_POINT};
use vk_types::*;

use crate::descriptor::GroupSpec;
use crate::device::Device;
use crate::pipeline::StageSetup;
use crate::util::{diag, lock};

/// A vertex attribute the vertex pass fetches: its location, the slot of the vertex buffer binding it comes from and
/// its byte offset in the vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TessAttrib {
    pub location: u32,
    pub slot: usize,
    pub offset: u32,
    /// The Vulkan binding the attribute comes from, and the stride and divisor it has there (the slot's own, unless
    /// the slots are merged, see [`MERGED_BINDING`]).
    pub binding: u32,
    pub stride: u32,
    pub divisor: u32,
}

/// The binding of the one slot that holds the vertex buffers of every binding (a vertex input with more bindings than
/// a stage can bind storage buffers for): the draw gathers them in a buffer if they are not in one already.
pub const MERGED_BINDING: u32 = u32::MAX;

/// The most vertex bindings a pulled vertex stage binds as buffers of their own.
pub const MAX_PULL_SLOTS: usize = 6;

/// The vertex bindings a pulled vertex stage binds as buffers of their own on an adapter with `limits`: what its storage buffers leave next
/// to the state, the pull parameters, the index buffer, the records it writes and the arena.
pub fn pull_slots(limits: &gpu::Limits) -> usize {
    (limits.max_storage_buffers_per_shader_stage as usize).saturating_sub(5).clamp(1, MAX_PULL_SLOTS)
}

/// A vertex buffer binding the vertex pass reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TessSlot {
    /// The Vulkan binding.
    pub binding: u32,
    /// The stride given at pipeline creation (a dynamic stride replaces it).
    pub stride: u32,
    /// 0: a vertex per vertex; n: the same vertex for n instances.
    pub divisor: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PassKey {
    Cache(IndexKind),
    /// The vertex pass for a vertex input set at draw time (the number [`DynamicCaches::index`] gave it).
    Dynamic(u32, IndexKind),
    Control,
    /// The evaluation shader as a compute pass writing vertex records (see [`TessRecords`]).
    Records,
}

/// A compute pass: its pipeline, the layout of its extra group and the application groups it binds (those of its own stage).
pub struct TessPass {
    pub pipeline: ComputePipelineRef,
    pub bgl: BindGroupLayoutRef,
    pub extras: Vec<ExtraBinding>,
    pub groups: Arc<Vec<GroupSpec>>,
}

/// The WebGPU objects for one assignment of unfilterable-float bindings (see `Pipeline::binding_variant`).
pub struct TessVariant {
    /// The application groups of the passes of the vertex, control and evaluation stage.
    vs: Arc<Vec<GroupSpec>>,
    tcs: Arc<Vec<GroupSpec>>,
    tes: Arc<Vec<GroupSpec>>,
    pub eval_layout: PipelineLayoutRef,
    pub eval_bgl: BindGroupLayoutRef,
    passes: Mutex<HashMap<PassKey, Arc<TessPass>>>,
    feedback: Mutex<HashMap<Vec<u32>, Option<Arc<TessFeedbackPasses>>>>,
}

pub struct Tessellation {
    pub layout: TessLayout,
    /// The input patch size given at pipeline creation (a dynamic one replaces it).
    pub patch_points: u32,
    pub dynamic_patch_points: bool,
    /// The domain origin given at pipeline creation is the upper left one (Vulkan's default), which reverses the
    /// winding of the primitives against OpenGL's lower left one the tessellator generates for.
    pub upper_left: bool,
    pub dynamic_domain_origin: bool,
    /// The WebGPU group the emulation buffers are bound to.
    pub extra_group: u32,
    pub attribs: Vec<TessAttrib>,
    pub slots: Vec<TessSlot>,
    /// The locations the vertex shader reads (for a dynamic vertex input).
    pub vs_inputs: Vec<u32>,
    vs: crate::geometry::StageData,
    dynamic: crate::dyncache::DynamicCaches,
    modules: TessModules,
    /// The evaluation shader's capture pass, for the draws that cannot use it as their vertex stage.
    records: RecordsSource,
    feedback: Mutex<HashMap<Vec<u32>, Option<Arc<vk_shader::TessFeedbackModules>>>>,
    variants: Mutex<HashMap<u64, Arc<TessVariant>>>,
}

/// The evaluation shader as a compute pass writing a vertex record per vertex slot of every patch.
pub struct TessRecords {
    pub module: vk_shader::PassModule,
    /// Vertex slots per patch.
    pub per_patch: u32,
    /// Words of a record.
    pub record_words: u32,
}

/// The passes of a tessellated pipeline's transform feedback and queries (see `vk_shader::tess_feedback_modules`).
pub struct TessFeedbackPasses {
    /// Vertices of a generated primitive, and vertex slots per patch.
    pub per: u32,
    pub per_patch: u32,
    /// The single-invocation pass counting what each patch generates (group 0 only).
    pub prefix: Arc<TessPass>,
    /// The evaluation shader writing the captured outputs; `None` for a pipeline that captures nothing.
    pub capture: Option<Arc<TessPass>>,
    /// The transform feedback buffers (by number) the pipeline captures to, and the ones the capture pass binds (one for
    /// each WebGPU buffer).
    pub buffers: Vec<u32>,
    pub primaries: Vec<u32>,
}

/// What the capture pass of the evaluation shader is made from (generated when a draw first needs it).
struct RecordsSource {
    tcs: crate::geometry::StageData,
    tes: crate::geometry::StageData,
    built: Mutex<Option<Option<Arc<TessRecords>>>>,
}

pub(crate) fn extra_bgl(dev: &Device, extras: &[ExtraBinding], visibility: u32) -> BindGroupLayoutRef {
    let mut entries: Vec<BindGroupLayoutEntry> = extras
        .iter()
        .map(|e| BindGroupLayoutEntry {
            binding: e.binding,
            visibility,
            ty: BindingType::Buffer {
                ty: match e.ty {
                    ExtraType::Uniform => BufferBindingType::Uniform,
                    ExtraType::ReadOnlyStorage => BufferBindingType::ReadOnlyStorage,
                    ExtraType::Storage => BufferBindingType::Storage,
                },
                has_dynamic_offset: false,
                min_binding_size: 0,
            },
        })
        .collect();
    entries.sort_by_key(|e| e.binding);
    dev.cache.bind_group_layout(&dev.adapter, &BindGroupLayoutDesc { entries })
}

/// The compute pass of the module `m` over the application groups `groups` (those of the stage it runs) and one group of
/// the pass's own buffers.
pub(crate) fn compute_pass(dev: &Device, groups: &Arc<Vec<GroupSpec>>, extra_group: u32, m: &vk_shader::PassModule, label: &str) -> Arc<TessPass> {
    let bgl = extra_bgl(dev, &m.extras, shader_stage::COMPUTE);
    let module = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: label.to_string(), wgsl: m.wgsl.clone() });
    let layouts = crate::descriptor::pass_layouts(groups, extra_group, &bgl);
    let layout = dev.cache.pipeline_layout(&dev.adapter, &layouts);
    let desc = ComputePipelineDesc {
        label: label.into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: ENTRY_POINT.into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    Arc::new(TessPass { pipeline, bgl, extras: m.extras.clone(), groups: groups.clone() })
}

/// The compute pass of the module `m` that has no application groups: its buffers are its only group (group 0).
pub(crate) fn standalone_pass(dev: &Device, m: &vk_shader::PassModule, label: &str) -> Arc<TessPass> {
    let bgl = extra_bgl(dev, &m.extras, shader_stage::COMPUTE);
    let module = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: label.to_string(), wgsl: m.wgsl.clone() });
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: label.into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: m.entry_point.clone() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    Arc::new(TessPass { pipeline, bgl, extras: m.extras.clone(), groups: Arc::new(Vec::new()) })
}

impl TessVariant {
    /// The compute pass `key` for this variant (created on first use).
    pub fn pass(&self, dev: &Device, t: &Tessellation, key: PassKey) -> Arc<TessPass> {
        if let Some(p) = lock(&self.passes).get(&key) {
            return p.clone();
        }
        let (m, groups) = match key {
            PassKey::Cache(k) => (t.modules.cache_for(k), &self.vs),
            PassKey::Dynamic(i, k) => {
                let passes = t.dynamic.get(i);
                let p = compute_pass(dev, &self.vs, t.extra_group, vk_shader::cache_module_for(&passes, k), "vk tessellation pass");
                lock(&self.passes).insert(key, p.clone());
                return p;
            }
            PassKey::Control => (&t.modules.control, &self.tcs),
            PassKey::Records => unreachable!("the records pass is made by records_pass"),
        };
        let p = compute_pass(dev, groups, t.extra_group, m, "vk tessellation pass");
        lock(&self.passes).insert(key, p.clone());
        p
    }
}

impl TessVariant {
    /// The compute pass of the evaluation shader writing vertex records; `None` when its module cannot be made.
    pub fn records_pass(&self, dev: &Device, t: &Tessellation) -> Option<(Arc<TessPass>, Arc<TessRecords>)> {
        let records = t.records()?;
        if let Some(p) = lock(&self.passes).get(&PassKey::Records) {
            return Some((p.clone(), records));
        }
        let p = compute_pass(dev, &self.tes, t.extra_group, &records.module, "vk tessellation evaluation capture");
        lock(&self.passes).insert(PassKey::Records, p.clone());
        Some((p, records))
    }
}

impl TessVariant {
    /// The passes of the transform feedback and the primitive counts of this variant, for buffers bound as `alias` says (see
    /// `Exec::xfb_alias`); `None` when they cannot be made.
    pub fn feedback_passes(&self, dev: &Device, t: &Tessellation, alias: &[u32]) -> Option<Arc<TessFeedbackPasses>> {
        if let Some(f) = lock(&self.feedback).get(alias) {
            return f.clone();
        }
        let f = t.feedback(alias).map(|m| {
            Arc::new(TessFeedbackPasses {
                per: m.per,
                per_patch: m.per_patch,
                prefix: standalone_pass(dev, &m.prefix, "vk tessellation feedback prefix"),
                capture: m.capture.as_ref().map(|c| compute_pass(dev, &self.tes, t.extra_group, c, "vk tessellation feedback capture")),
                buffers: m.buffers.clone(),
                primaries: m.primaries.clone(),
            })
        });
        lock(&self.feedback).insert(alias.to_vec(), f.clone());
        f
    }
}

impl Tessellation {
    /// The modules of the transform feedback passes (generated on first use).
    pub fn feedback(&self, alias: &[u32]) -> Option<Arc<vk_shader::TessFeedbackModules>> {
        let mut built = lock(&self.feedback);
        if let Some(r) = built.get(alias) {
            return r.clone();
        }
        let src = &self.records;
        let input = vk_shader::TessRecordsInput {
            tcs: StageRef { words: &src.tcs.words, entry: &src.tcs.entry, spec: &src.tcs.spec, robust: src.tcs.map.robust },
            tes: StageRef { words: &src.tes.words, entry: &src.tes.entry, spec: &src.tes.spec, robust: src.tes.map.robust },
            tes_map: &src.tes.map,
            extra_group: self.extra_group,
        };
        let r = match vk_shader::tess_feedback_modules(&input, alias) {
            Ok(m) => {
                if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
                    eprintln!("vk-core: ---- WGSL of tessellation feedback prefix\n{}\nvk-core: ---- end", m.prefix.wgsl);
                    if let Some(c) = &m.capture {
                        eprintln!("vk-core: ---- WGSL of tessellation feedback capture\n{}\nvk-core: ---- end", c.wgsl);
                    }
                }
                Some(Arc::new(m))
            }
            Err(e) => {
                diag(&format!("tessellation feedback pass: {e}"));
                None
            }
        };
        built.insert(alias.to_vec(), r.clone());
        r
    }

    /// The evaluation shader as a pass writing vertex records (generated on first use).
    pub fn records(&self) -> Option<Arc<TessRecords>> {
        let mut built = lock(&self.records.built);
        if let Some(r) = built.as_ref() {
            return r.clone();
        }
        let src = &self.records;
        let input = vk_shader::TessRecordsInput {
            tcs: StageRef { words: &src.tcs.words, entry: &src.tcs.entry, spec: &src.tcs.spec, robust: src.tcs.map.robust },
            tes: StageRef { words: &src.tes.words, entry: &src.tes.entry, spec: &src.tes.spec, robust: src.tes.map.robust },
            tes_map: &src.tes.map,
            extra_group: self.extra_group,
        };
        let r = match vk_shader::tess_records_module(&input) {
            Ok(m) => {
                if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
                    eprintln!("vk-core: ---- WGSL of tessellation evaluation capture\n{}\nvk-core: ---- end", m.capture.wgsl);
                }
                Some(Arc::new(TessRecords { module: m.capture, per_patch: m.per_patch, record_words: m.record_words }))
            }
            Err(e) => {
                diag(&format!("tessellation evaluation capture: {e}"));
                None
            }
        };
        *built = Some(r.clone());
        r
    }

    /// The vertex pass key for the vertex input `fetch` of a draw (generated on first use).
    pub fn dynamic_cache(&self, fetch: &crate::pulled::Fetch, index: IndexKind) -> Option<PassKey> {
        let n = self.dynamic.index(fetch, || {
            let (vs, tcs) = (&self.vs, &self.records.tcs);
            vk_shader::vertex_cache_modules(&vk_shader::VertexCacheInput {
                vs: StageRef { words: &vs.words, entry: &vs.entry, spec: &vs.spec, robust: vs.map.robust },
                consumer: StageRef { words: &tcs.words, entry: &tcs.entry, spec: &tcs.spec, robust: tcs.map.robust },
                consumer_stage: vk_shader::Stage::TessControl,
                vs_map: &vs.map,
                attribs: &fetch.pulled,
                slots: fetch.slots.len() as u32,
                extra_group: self.extra_group,
            })
        })?;
        Some(PassKey::Dynamic(n, index))
    }

    /// The variant for the application groups `groups` (the key is the mask of unfilterable-float bindings).
    pub fn variant(&self, dev: &Device, mask: u64, groups: &[GroupSpec]) -> Arc<TessVariant> {
        if let Some(v) = lock(&self.variants).get(&mask) {
            return v.clone();
        }
        let eval_bgl = extra_bgl(dev, &self.modules.eval.extras, shader_stage::VERTEX);
        let layouts = crate::descriptor::pass_layouts(groups, self.extra_group, &eval_bgl);
        let eval_layout = dev.cache.pipeline_layout(&dev.adapter, &layouts);
        // (The passes bind just the descriptors of their own stage: the layouts of the three together may be over a stage's limits.)
        let stage = |d: &crate::geometry::StageData| crate::descriptor::stage_groups(dev, groups, &d.map);
        let v = Arc::new(TessVariant {
            vs: stage(&self.vs),
            tcs: stage(&self.records.tcs),
            tes: stage(&self.records.tes),
            eval_layout,
            eval_bgl,
            passes: Mutex::new(HashMap::new()),
            feedback: Mutex::new(HashMap::new()),
        });
        lock(&self.variants).insert(mask, v.clone());
        v
    }

    /// The evaluation shader's module and the layout of the first (all-zero mask) variant.
    pub fn eval_wgsl(&self) -> &str {
        &self.modules.eval.wgsl
    }

    /// The pull parameters of the vertex pass for a draw.
    pub fn index_kind(t: VkIndexType) -> Option<IndexKind> {
        match t {
            VK_INDEX_TYPE_UINT16 => Some(IndexKind::U16),
            VK_INDEX_TYPE_UINT32 => Some(IndexKind::U32),
            VK_INDEX_TYPE_UINT8 => Some(IndexKind::U8),
            _ => None,
        }
    }
}

/// What `build` needs of the pipeline's stages: the vertex, control and evaluation stage with the binding maps the
/// groups gave them.
pub(crate) struct TessStages<'a> {
    pub vs: (&'a StageSetup, &'a vk_shader::BindingMap),
    pub tcs: (&'a StageSetup, &'a vk_shader::BindingMap),
    pub tes: (&'a StageSetup, &'a vk_shader::BindingMap),
}

/// Generates the passes of a tessellated pipeline.
///
pub(crate) fn build(
    dev: &Device,
    st: &crate::gfxstate::GraphicsState,
    stages: &TessStages,
    extra_group: u32,
    dynamic_strides: bool,
    dynamic_patch_points: bool,
    dynamic_domain_origin: bool,
) -> Result<Tessellation, VkResult> {
    if extra_group as usize >= dev.adapter.limits().max_bind_groups as usize {
        diag("a tessellated pipeline needs one more descriptor set than the device allows");
        return Err(VK_ERROR_TOO_MANY_OBJECTS);
    }
    let patch_points = st.tessellation.map_or(0, |t| t.patch_points);
    let upper_left = st.tessellation.is_none_or(|t| t.upper_left);
    if !dynamic_patch_points && (patch_points == 0 || patch_points as usize > vk_shader::MAX_PATCH_POINTS) {
        return Err(VK_ERROR_INITIALIZATION_FAILED);
    }

    // The vertex input the vertex pass pulls: the attributes the vertex shader reads, from the bindings behind them.
    let vinfo = &stages.vs.0.info;
    let locations: Vec<u32> = vinfo.inputs.iter().map(|i| i.location).collect();
    let fetch = match st.vertex_input.as_ref() {
        Some(vi) => crate::pulled::Fetch::new(&locations, &vi.bindings, &vi.attributes, &vi.divisors, dev.enabled.linear_srgb_vertices(), pull_slots(dev.adapter.limits()))?,
        None => crate::pulled::Fetch::default(),
    };
    let crate::pulled::Fetch { attribs, slots, pulled } = fetch;
    let _ = dynamic_strides;

    let input = TessInput {
        vs: StageRef { words: &stages.vs.0.words, entry: &stages.vs.0.entry, spec: &stages.vs.0.spec, robust: stages.vs.0.robust },
        tcs: StageRef { words: &stages.tcs.0.words, entry: &stages.tcs.0.entry, spec: &stages.tcs.0.spec, robust: stages.tcs.0.robust },
        tes: StageRef { words: &stages.tes.0.words, entry: &stages.tes.0.entry, spec: &stages.tes.0.spec, robust: stages.tes.0.robust },
        vs_map: stages.vs.1,
        tcs_map: stages.tcs.1,
        tes_map: stages.tes.1,
        attribs: &pulled,
        slots: slots.len() as u32,
        extra_group,
    };
    let modules = vk_shader::tess_modules(&input).map_err(|e| {
        diag(&format!("tessellation: {e}"));
        VK_ERROR_INVALID_SHADER_NV
    })?;
    if std::env::var_os("VK_TWILIGHT_DUMP_WGSL").is_some() {
        for (i, c) in modules.cache.iter().enumerate() {
            eprintln!("vk-core: ---- WGSL of tessellation vertex pass {i}\n{}\nvk-core: ---- end", c.wgsl);
        }
        eprintln!("vk-core: ---- WGSL of tessellation control\n{}\nvk-core: ---- end", modules.control.wgsl);
        eprintln!("vk-core: ---- WGSL of tessellation evaluation\n{}\nvk-core: ---- end", modules.eval.wgsl);
    }
    let layout = modules.layout;
    Ok(Tessellation {
        layout,
        patch_points,
        dynamic_patch_points,
        upper_left,
        dynamic_domain_origin,
        extra_group,
        attribs,
        slots,
        vs_inputs: locations,
        vs: crate::geometry::StageData::new(stages.vs.0, stages.vs.1),
        dynamic: Default::default(),
        modules,
        records: RecordsSource { tcs: crate::geometry::StageData::new(stages.tcs.0, stages.tcs.1), tes: crate::geometry::StageData::new(stages.tes.0, stages.tes.1), built: Mutex::new(None) },
        feedback: Mutex::new(HashMap::new()),
        variants: Mutex::new(HashMap::new()),
    })
}

/// The module of the evaluation stage (the vertex stage of the draw).
pub fn eval_module(dev: &Device, t: &Tessellation) -> ModuleRef {
    dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk tessellation evaluation".to_string(), wgsl: t.modules.eval.wgsl.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_types() {
        assert_eq!(Tessellation::index_kind(VK_INDEX_TYPE_UINT16), Some(IndexKind::U16));
        assert_eq!(Tessellation::index_kind(VK_INDEX_TYPE_UINT32), Some(IndexKind::U32));
        assert_eq!(Tessellation::index_kind(VK_INDEX_TYPE_UINT8), Some(IndexKind::U8));
        assert_eq!(Tessellation::index_kind(VK_INDEX_TYPE_NONE_KHR), None);
    }
}
