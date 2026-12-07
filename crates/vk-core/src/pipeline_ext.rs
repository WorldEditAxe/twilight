//! What the pipeline introspection extensions know about a pipeline: `VK_EXT_pipeline_properties` (the identifier),
//! `VK_KHR_pipeline_executable_properties` (one executable per shader stage, with statistics and internal
//! representations) and `VK_KHR_pipeline_binary` (the shader stages' code and configuration as data that a pipeline
//! can be made from).
//!
//! The pipelines themselves do not keep their create information, so every pipeline made through
//! [`new_compute`] / [`new_graphics`] leaves a [`PipelineRecord`] in its device's [`Records`], dropped with the
//! pipeline. The record holds the stages as the create info gave them (the code is shared with the shader modules, not
//! copied) and, when the pipeline asked for its internal representations, the WGSL the stages were turned into.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use vk_types::*;

use crate::device::Device;
use crate::handle::np_handle;
use crate::memory::hash_block;
use crate::pipeline::{own_parts, read_dynamic, read_spec, stated_info, targets_of, Pipeline, PipelineLayout, ShaderModule};
use crate::util::{cstr, find, lock, slice};

// ---------------------------------------------------------------------------------------------------------------
// Digests
// ---------------------------------------------------------------------------------------------------------------

/// A 256-bit digest of `bytes` (four 64-bit hashes of the data, each behind a prefix of its own).
pub fn digest256(bytes: &[u8]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(bytes.len() + 8);
    let mut out = [0u8; 32];
    for lane in 0..4u8 {
        buf.clear();
        buf.extend_from_slice(&[lane, 0x54, 0x57, 0x44, 0x49, 0x47, 0x45, 0x53]);
        buf.extend_from_slice(bytes);
        out[lane as usize * 8..lane as usize * 8 + 8].copy_from_slice(&hash_block(&buf).to_le_bytes());
    }
    out
}

/// The code of every module whose identifier an application asked for, by identifier: a stage names its module by
/// it in place of the code (`VK_EXT_shader_module_identifier`).
static MODULE_IDS: Mutex<Option<HashMap<[u8; 32], Arc<Vec<u32>>>>> = Mutex::new(None);

/// The identifier of a module's code, which a stage can name the module by from now on.
pub fn module_identifier(words: &Arc<Vec<u32>>) -> [u8; 32] {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let id = digest256(&bytes);
    lock(&MODULE_IDS).get_or_insert_with(HashMap::new).insert(id, words.clone());
    id
}

/// The code a stage names: a module, a module create info chained in its place (maintenance5), or a module
/// identifier. An identifier nothing was asked for is a pipeline that must be compiled from code.
///
/// # Safety
/// `s` must be a valid stage create info whose module handle, if any, is live.
pub unsafe fn stage_words(s: &VkPipelineShaderStageCreateInfo) -> Result<Arc<Vec<u32>>, VkResult> {
    // SAFETY: per the contract above.
    unsafe {
        if !s.module.is_null() {
            return Ok(ShaderModule::from_vk(s.module).words.clone());
        }
        if let Some(m) = find::<VkShaderModuleCreateInfo>(s.pNext) {
            return Ok(Arc::new(slice(m.pCode, (m.codeSize / 4) as u32).to_vec()));
        }
        let Some(i) = find::<VkPipelineShaderStageModuleIdentifierCreateInfoEXT>(s.pNext) else { return Err(VK_ERROR_INITIALIZATION_FAILED) };
        let id: [u8; 32] = match slice(i.pIdentifier, i.identifierSize).try_into() {
            Ok(id) => id,
            Err(_) => return Err(VK_PIPELINE_COMPILE_REQUIRED),
        };
        lock(&MODULE_IDS).as_ref().and_then(|m| m.get(&id)).cloned().ok_or(VK_PIPELINE_COMPILE_REQUIRED)
    }
}

/// A 128-bit digest of `bytes`.
pub fn digest128(bytes: &[u8]) -> [u8; 16] {
    digest256(bytes)[..16].try_into().unwrap()
}

/// A byte string that tells equal things from different ones: every item is written with its length.
#[derive(Default)]
struct Canon(Vec<u8>);

impl Canon {
    fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend(v.to_le_bytes());
        self
    }

    fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend(v.to_le_bytes());
        self
    }

    fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.u64(b.len() as u64);
        self.0.extend_from_slice(b);
        self
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Capturing the WGSL a pipeline's stages are turned into
// ---------------------------------------------------------------------------------------------------------------

/// A WGSL module a stage was turned into.
struct Captured {
    stage: vk_shader::Stage,
    label: String,
    wgsl: String,
}

thread_local! {
    /// Set while a pipeline that asked for its internal representations or its statistics is made on this thread.
    static CAPTURE: RefCell<Option<Vec<Captured>>> = const { RefCell::new(None) };
}

/// Called wherever a stage becomes a WGSL module: keeps the text when a pipeline is capturing on this thread.
pub(crate) fn note_wgsl(stage: vk_shader::Stage, label: &str, wgsl: &str) {
    CAPTURE.with(|c| {
        if let Some(list) = c.borrow_mut().as_mut() {
            list.push(Captured { stage, label: label.to_string(), wgsl: wgsl.to_string() });
        }
    });
}

/// Starts capturing on this thread; [`CaptureGuard::finish`] returns what was captured.
struct CaptureGuard;

impl CaptureGuard {
    fn start() -> CaptureGuard {
        CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
        CaptureGuard
    }

    fn finish(self) -> Vec<Captured> {
        CAPTURE.with(|c| c.borrow_mut().take()).unwrap_or_default()
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        CAPTURE.with(|c| *c.borrow_mut() = None);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Pipeline records
// ---------------------------------------------------------------------------------------------------------------

/// A shader stage of a pipeline as its create info gave it.
#[derive(Clone)]
pub struct StageRecord {
    /// `VkShaderStageFlagBits` (one bit).
    pub stage: VkShaderStageFlags,
    pub entry: String,
    pub words: Arc<Vec<u32>>,
    /// The specialization constants (id, bytes of the value), by id.
    pub spec: Vec<(u32, Vec<u8>)>,
    /// The WGSL modules the stage became: (label, text).
    pub wgsl: Vec<(String, String)>,
}

/// The stage of `flag` in `vk_shader`'s terms.
fn shader_stage(flag: VkShaderStageFlags) -> Option<vk_shader::Stage> {
    Some(match flag {
        VK_SHADER_STAGE_VERTEX_BIT => vk_shader::Stage::Vertex,
        VK_SHADER_STAGE_FRAGMENT_BIT => vk_shader::Stage::Fragment,
        VK_SHADER_STAGE_COMPUTE_BIT => vk_shader::Stage::Compute,
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT => vk_shader::Stage::TessControl,
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT => vk_shader::Stage::TessEval,
        VK_SHADER_STAGE_GEOMETRY_BIT => vk_shader::Stage::Geometry,
        VK_SHADER_STAGE_TASK_BIT_EXT => vk_shader::Stage::Task,
        VK_SHADER_STAGE_MESH_BIT_EXT => vk_shader::Stage::Mesh,
        _ => return None,
    })
}

fn stage_name(flag: VkShaderStageFlags) -> &'static str {
    match flag {
        VK_SHADER_STAGE_VERTEX_BIT => "vertex",
        VK_SHADER_STAGE_FRAGMENT_BIT => "fragment",
        VK_SHADER_STAGE_COMPUTE_BIT => "compute",
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT => "tessellation control",
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT => "tessellation evaluation",
        VK_SHADER_STAGE_GEOMETRY_BIT => "geometry",
        VK_SHADER_STAGE_TASK_BIT_EXT => "task",
        VK_SHADER_STAGE_MESH_BIT_EXT => "mesh",
        _ => "unknown",
    }
}

impl StageRecord {
    /// The stage a create info describes (`None`: it names no code).
    ///
    /// # Safety
    /// `s` must be a valid stage create info whose module handle is live.
    pub unsafe fn read(s: &VkPipelineShaderStageCreateInfo) -> Option<StageRecord> {
        // SAFETY: a live module handle, or a module create info chained in its place (maintenance5).
        let words = unsafe { stage_words(s).ok()? };
        // SAFETY: a valid specialization info.
        let mut spec: Vec<(u32, Vec<u8>)> = unsafe { read_spec(s.pSpecializationInfo) }.into_iter().collect();
        spec.sort_unstable();
        // SAFETY: a NUL-terminated name.
        Some(StageRecord { stage: s.stage, entry: unsafe { cstr(s.pName) }.to_string(), words, spec, wgsl: Vec::new() })
    }

    /// What the stage is, for keys and identifiers.
    fn canon(&self, c: &mut Canon) {
        c.u32(self.stage).bytes(self.entry.as_bytes()).u64(self.spec.len() as u64);
        for (id, v) in &self.spec {
            c.u32(*id).bytes(v);
        }
        c.u64(self.words.len() as u64);
        for w in self.words.iter() {
            c.0.extend(w.to_le_bytes());
        }
    }
}

/// What a pipeline was made from.
pub struct PipelineRecord {
    pub bind_point: VkPipelineBindPoint,
    /// `VkPipelineCreateFlags` and `VkPipelineCreateFlags2CreateInfo` flags together.
    pub flags: u64,
    pub stages: Vec<StageRecord>,
    /// `VkPipelineIdentifierPropertiesEXT::pipelineIdentifier`.
    pub identifier: [u8; VK_UUID_SIZE],
    pub subgroup_size: u32,
    /// Whether the pipeline kept its data for `vkCreatePipelineBinariesKHR` (created with `CAPTURE_DATA`, not yet
    /// released).
    captured_data: AtomicBool,
}

impl PipelineRecord {
    pub fn has_captured_data(&self) -> bool {
        self.captured_data.load(Ordering::Relaxed)
    }

    /// `vkReleaseCapturedPipelineDataKHR`.
    pub fn release_captured_data(&self) {
        self.captured_data.store(false, Ordering::Relaxed);
    }
}

/// The records of a device's pipelines, by pipeline id.
#[derive(Default)]
pub struct Records {
    map: Mutex<HashMap<u64, Arc<PipelineRecord>>>,
}

impl Records {
    pub fn get(&self, pipeline_id: u64) -> Option<Arc<PipelineRecord>> {
        lock(&self.map).get(&pipeline_id).cloned()
    }

    fn insert(&self, pipeline_id: u64, r: Arc<PipelineRecord>) {
        lock(&self.map).insert(pipeline_id, r);
    }

    /// Forgets a destroyed pipeline.
    pub fn remove(&self, pipeline_id: u64) {
        lock(&self.map).remove(&pipeline_id);
    }

    pub fn len(&self) -> usize {
        lock(&self.map).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The flags of a create info: those of `VkPipelineCreateFlags2CreateInfo` when the chain has them (they replace the 32-bit
/// ones), the 32-bit ones otherwise.
///
/// # Safety
/// `chain` must be a valid `pNext` chain.
pub(crate) unsafe fn flags_of(flags: VkPipelineCreateFlags, chain: *const c_void) -> u64 {
    // SAFETY: per the contract above.
    unsafe { find::<VkPipelineCreateFlags2CreateInfo>(chain) }.map_or(u64::from(flags), |f| f.flags)
}

const CAPTURE_FLAGS: u64 = VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;

/// Whether a pipeline made with `flags` keeps the WGSL its stages become: the statistics count it (a pipeline that asks for them
/// and one that asks for the representations as well have the same statistics), the representations hold it.
fn captures_wgsl(flags: u64) -> bool {
    flags & CAPTURE_FLAGS != 0
}

/// What a layout is, for identifiers: its push constant ranges and the bindings of its sets.
fn layout_canon(l: &PipelineLayout, c: &mut Canon) {
    c.u64(l.push_ranges.len() as u64);
    for r in &l.push_ranges {
        c.u32(r.stageFlags).u32(r.offset).u32(r.size);
    }
    c.u64(l.sets.len() as u64);
    for s in &l.sets {
        c.u32(s.flags).u64(s.bindings.len() as u64);
        for b in &s.bindings {
            c.u32(b.binding).u32(b.ty as u32).u32(b.count).u32(b.stages).u64(b.immutable_samplers.len() as u64);
        }
    }
}

/// The keys of the shader stages a pipeline is made of in pipeline caches (its own, then those of the pipelines it links): what a
/// pipeline compiles is its stages (their translation to WGSL), the rest of what it states is set up whenever it is made.
fn stage_keys(stages: &[StageRecord], linked: &[Arc<PipelineRecord>]) -> Vec<[u8; 16]> {
    stages
        .iter()
        .chain(linked.iter().flat_map(|l| l.stages.iter()))
        .map(|s| {
            let mut c = Canon::default();
            s.canon(&mut c);
            digest128(&c.0)
        })
        .collect()
}

/// The identifier of a pipeline: the digest of what selects the pipeline that is made, which is the stages, the
/// layout and the state (the flags that only ask for captures are left out).
fn identifier(flags: u64, bind_point: VkPipelineBindPoint, stages: &[StageRecord], layout: Option<&PipelineLayout>, state: &str) -> [u8; VK_UUID_SIZE] {
    let mut c = Canon::default();
    c.u64(flags & !CAPTURE_FLAGS & !VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR).u32(bind_point as u32).u64(stages.len() as u64);
    for s in stages {
        s.canon(&mut c);
    }
    c.u32(layout.is_some() as u32);
    if let Some(l) = layout {
        layout_canon(l, &mut c);
    }
    c.bytes(state.as_bytes());
    digest128(&c.0)
}

fn subgroup_size(dev: &Device) -> u32 {
    let info = dev.physical.adapter.info();
    if !dev.physical.has(gpu::Feature::Subgroups) {
        // (Emulated subgroups: `gl_shader::subgroup_emu`.)
        vk_shader::EMULATED_SUBGROUP_SIZE
    } else if info.subgroup_max_size != 0 {
        info.subgroup_max_size
    } else {
        1
    }
}

/// Makes the record of a pipeline created from `stages` and puts the WGSL of `captured` into them.
fn record_of(dev: &Device, flags: u64, bind_point: VkPipelineBindPoint, mut stages: Vec<StageRecord>, layout: Option<&PipelineLayout>, state: &str, captured: Vec<Captured>) -> Arc<PipelineRecord> {
    for c in captured {
        if let Some(s) = stages.iter_mut().find(|s| shader_stage(s.stage) == Some(c.stage)) {
            s.wgsl.push((c.label, c.wgsl));
        }
    }
    Arc::new(PipelineRecord {
        bind_point,
        flags,
        identifier: identifier(flags, bind_point, &stages, layout, state),
        stages,
        subgroup_size: subgroup_size(dev),
        captured_data: AtomicBool::new(flags & VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR != 0),
    })
}

/// The compute pipeline of `ci`, with its record. A `VkPipelineBinaryInfoKHR` in the chain makes it from the binaries.
///
/// # Safety
/// `ci` must be a valid create info whose handles are live.
pub unsafe fn new_compute(dev: &Arc<Device>, ci: &VkComputePipelineCreateInfo, admit: impl FnOnce(&[[u8; 16]]) -> Result<(), VkResult>) -> Result<Arc<Pipeline>, VkResult> {
    // SAFETY: valid create info and chain.
    unsafe {
        let flags = flags_of(ci.flags, ci.pNext);
        let substitute = Substitute::new(ci.pNext, std::slice::from_ref(&ci.stage))?;
        let mut used = *ci;
        if let Some(s) = &substitute {
            used.stage = s.stages[0];
        }
        let stages: Vec<StageRecord> = StageRecord::read(&used.stage).into_iter().collect();
        let layout = (!ci.layout.is_null()).then(|| PipelineLayout::from_vk(ci.layout));
        admit(&stage_keys(&stages, &[]))?;
        let guard = captures_wgsl(flags).then(CaptureGuard::start);
        let made = Pipeline::new_compute(dev, &used);
        let captured = guard.map(CaptureGuard::finish).unwrap_or_default();
        let p = made?;
        // A pipeline the device generated commands bind is named by an address (or by the one an application captured).
        if flags & VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_NV != 0 {
            let replay = find::<VkComputePipelineIndirectBufferInfoNV>(ci.pNext).map_or(0, |i| i.pipelineDeviceAddressCaptureReplay);
            dev.generated_nv.name(&p, replay)?;
        }
        dev.pipeline_records.insert(p.id, record_of(dev, flags, VK_PIPELINE_BIND_POINT_COMPUTE, stages, layout, "", captured));
        Ok(p)
    }
}

/// The graphics pipeline of `ci`, with its record. A `VkPipelineBinaryInfoKHR` in the chain makes it from the binaries.
///
/// # Safety
/// `ci` must be a valid create info whose handles are live.
pub unsafe fn new_graphics(dev: &Arc<Device>, ci: &VkGraphicsPipelineCreateInfo, admit: impl FnOnce(&[[u8; 16]]) -> Result<(), VkResult>) -> Result<Arc<Pipeline>, VkResult> {
    // SAFETY: valid create info and chain.
    unsafe {
        let flags = flags_of(ci.flags, ci.pNext);
        let substitute = Substitute::new(ci.pNext, slice(ci.pStages, ci.stageCount))?;
        let mut used = *ci;
        if let Some(s) = &substitute {
            used.pStages = s.stages.as_ptr();
        }
        let stages = graphics_stages(dev, &used);
        let layout = (!ci.layout.is_null()).then(|| PipelineLayout::from_vk(ci.layout));
        // The state the create info states (what the pipelines it links state is in their identifiers): the attachments are the
        // fragment output interface's, and a library without it carries a rendering info that need not be valid.
        let (own, dynamic) = (own_parts(&used), read_dynamic(used.pDynamicState));
        let stated = stated_info(&used, own, &dynamic);
        let targets = if own & VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT != 0 { targets_of(&stated).ok().flatten() } else { None };
        let state = format!("{:?}", crate::gfxstate::read(&stated, dynamic, targets));
        let linked = linked_libraries(dev, used.pNext);
        admit(&stage_keys(&stages, &linked))?;
        let guard = captures_wgsl(flags).then(CaptureGuard::start);
        let made = Pipeline::new_graphics(dev, &used);
        let captured = guard.map(CaptureGuard::finish).unwrap_or_default();
        let p = made?;
        if let Some(g) = find::<VkGraphicsPipelineShaderGroupsCreateInfoNV>(ci.pNext) {
            shader_groups(dev, &p, &used, g)?;
        }
        let mut record = record_of(dev, flags, VK_PIPELINE_BIND_POINT_GRAPHICS, stages, layout, &state, captured);
        if !linked.is_empty() {
            // The pipelines linked in are part of what this one is: their stages come after its own.
            let r = Arc::get_mut(&mut record).expect("the record is new");
            for l in &linked {
                r.stages.extend(l.stages.iter().cloned());
            }
            let mut c = Canon::default();
            c.0.extend(r.identifier);
            for l in &linked {
                c.0.extend(l.identifier);
            }
            r.identifier = digest128(&c.0);
        }
        dev.pipeline_records.insert(p.id, record);
        Ok(p)
    }
}

/// The shader groups of the graphics pipeline `p` of `ci` (`VK_NV_device_generated_commands`): each group after the first, which is the
/// pipeline itself, is a pipeline of its own that has the stages and the vertex input and tessellation states the group states, then
/// come the groups of the pipelines the group info names.
///
/// # Safety
/// `ci` and `g` must be valid and name live pipelines.
unsafe fn shader_groups(dev: &Arc<Device>, p: &Arc<Pipeline>, ci: &VkGraphicsPipelineCreateInfo, g: &VkGraphicsPipelineShaderGroupsCreateInfoNV) -> Result<(), VkResult> {
    // SAFETY: valid arrays and handles per the contract above.
    unsafe {
        let mut groups = Vec::new();
        for group in slice(g.pGroups, g.groupCount).iter().skip(1) {
            let mut used = *ci;
            used.stageCount = group.stageCount;
            used.pStages = group.pStages;
            if !group.pVertexInputState.is_null() {
                used.pVertexInputState = group.pVertexInputState;
            }
            if !group.pTessellationState.is_null() {
                used.pTessellationState = group.pTessellationState;
            }
            groups.push(Pipeline::new_graphics(dev, &used)?);
        }
        for &named in slice(g.pPipelines, g.pipelineCount) {
            let named = Pipeline::arc_from_vk(named);
            let rest = dev.generated_nv.groups_of(&named);
            groups.push(named);
            groups.extend(rest);
        }
        dev.generated_nv.set_groups(p.id, groups);
        Ok(())
    }
}

/// The stages of a graphics create info that it states itself (a create info that states no shader part, such as a
/// vertex input library, has none).
///
/// # Safety
/// `ci` must be a valid create info.
unsafe fn graphics_stages(dev: &Device, ci: &VkGraphicsPipelineCreateInfo) -> Vec<StageRecord> {
    // SAFETY: valid chains.
    unsafe {
        let linked = !linked_libraries(dev, ci.pNext).is_empty() || find::<VkPipelineLibraryCreateInfoKHR>(ci.pNext).is_some_and(|l| l.libraryCount > 0);
        let own = match find::<VkGraphicsPipelineLibraryCreateInfoEXT>(ci.pNext) {
            Some(g) => g.flags,
            None if linked => 0,
            None => !0,
        };
        slice(ci.pStages, ci.stageCount)
            .iter()
            .filter(|s| {
                let part = if s.stage == VK_SHADER_STAGE_FRAGMENT_BIT { VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT } else { VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT };
                own & part != 0
            })
            .filter_map(|s| StageRecord::read(s))
            .collect()
    }
}

/// The records of the pipeline libraries a create info links.
///
/// # Safety
/// `chain` must be a valid `pNext` chain whose library handles are live.
unsafe fn linked_libraries(dev: &Device, chain: *const c_void) -> Vec<Arc<PipelineRecord>> {
    // SAFETY: per the contract above.
    unsafe {
        let Some(l) = find::<VkPipelineLibraryCreateInfoKHR>(chain) else { return Vec::new() };
        slice(l.pLibraries, l.libraryCount).iter().filter_map(|&p| dev.pipeline_records.get(Pipeline::from_vk(p).id)).collect()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Executables
// ---------------------------------------------------------------------------------------------------------------

/// `VkPipelineExecutablePropertiesKHR`.
pub struct Executable {
    pub name: String,
    pub description: String,
    pub stages: VkShaderStageFlags,
    pub subgroup_size: u32,
}

/// The executables of a pipeline: one per shader stage.
pub fn executables(r: &PipelineRecord) -> Vec<Executable> {
    r.stages
        .iter()
        .map(|s| {
            let name = format!("{} shader", stage_name(s.stage));
            Executable { description: format!("The {} stage (entry point {}), run through WebGPU", stage_name(s.stage), s.entry), name, stages: s.stage, subgroup_size: r.subgroup_size }
        })
        .collect()
}

/// `VkPipelineExecutableStatisticKHR`: a count.
pub struct Statistic {
    pub name: &'static str,
    pub description: &'static str,
    pub value: u64,
}

/// The number of instructions in SPIR-V `words` (after the five-word header).
fn spirv_instructions(words: &[u32]) -> u64 {
    let (mut i, mut n) = (5usize, 0u64);
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        if len == 0 {
            break;
        }
        i += len;
        n += 1;
    }
    n
}

/// The statistics of stage `index` of a pipeline created with `CAPTURE_STATISTICS`, else none.
pub fn statistics(r: &PipelineRecord, index: usize) -> Vec<Statistic> {
    let Some(s) = r.stages.get(index).filter(|_| r.flags & VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR != 0) else { return Vec::new() };
    let mut out = vec![
        Statistic { name: "SPIR-V instructions", description: "The instructions of the stage's SPIR-V module", value: spirv_instructions(&s.words) },
        Statistic { name: "SPIR-V words", description: "The size of the stage's SPIR-V module in 32-bit words", value: s.words.len() as u64 },
        Statistic { name: "Specialization constants", description: "The specialization constants the pipeline sets for the stage", value: s.spec.len() as u64 },
    ];
    if let Some(info) = shader_stage(s.stage).and_then(|st| vk_shader::analyze(&s.words, &s.entry, st).ok()) {
        out.push(Statistic { name: "Descriptor bindings", description: "The descriptors (array elements counted) the stage uses", value: info.resources.len() as u64 });
        out.push(Statistic { name: "Push constant bytes", description: "The bytes of push constants the stage reads", value: u64::from(info.push_constant_bytes) });
        out.push(Statistic { name: "Stage inputs", description: "The input variables the stage reads", value: info.inputs.len() as u64 });
        out.push(Statistic { name: "Stage outputs", description: "The output variables the stage writes", value: info.outputs.len() as u64 });
        if s.stage == VK_SHADER_STAGE_COMPUTE_BIT {
            let size: u64 = info.workgroup_size.iter().map(|&n| u64::from(n.max(1))).product();
            out.push(Statistic { name: "Workgroup invocations", description: "The invocations of a workgroup, from the declared local size", value: size });
        }
    }
    if !s.wgsl.is_empty() {
        out.push(Statistic { name: "WGSL bytes", description: "The size of the WGSL the stage was turned into", value: s.wgsl.iter().map(|(_, t)| t.len() as u64).sum() });
        out.push(Statistic { name: "WGSL lines", description: "The lines of the WGSL the stage was turned into", value: s.wgsl.iter().map(|(_, t)| t.lines().count() as u64).sum() });
    }
    out
}

/// `VkPipelineExecutableInternalRepresentationKHR`.
pub struct Representation {
    pub name: String,
    pub description: String,
    pub is_text: bool,
    pub data: Vec<u8>,
}

/// The internal representations of stage `index` of a pipeline created with `CAPTURE_INTERNAL_REPRESENTATIONS`, else
/// none: the SPIR-V the stage came from and the WGSL it became.
pub fn representations(r: &PipelineRecord, index: usize) -> Vec<Representation> {
    let Some(s) = r.stages.get(index).filter(|_| r.flags & VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR != 0) else { return Vec::new() };
    let mut out = vec![Representation {
        name: "SPIR-V".into(),
        description: "The stage's SPIR-V module, as the application gave it".into(),
        is_text: false,
        data: s.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }];
    for (label, text) in &s.wgsl {
        // (A text is given with the NUL that ends it.)
        let mut data = text.clone().into_bytes();
        data.push(0);
        out.push(Representation { name: format!("WGSL ({label})"), description: "The WGSL module made from the stage, as WebGPU received it".into(), is_text: true, data });
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// Pipeline binaries
// ---------------------------------------------------------------------------------------------------------------

const BINARY_MAGIC: u32 = u32::from_le_bytes(*b"TWPB");
const BINARY_VERSION: u32 = 2;

/// A shader stage's code and configuration: what a pipeline binary holds.
#[derive(Clone, PartialEq, Debug)]
pub struct BinaryStage {
    pub stage: VkShaderStageFlags,
    pub entry: String,
    pub spec: Vec<(u32, Vec<u8>)>,
    pub words: Arc<Vec<u32>>,
}

impl BinaryStage {
    pub fn of(s: &StageRecord) -> BinaryStage {
        BinaryStage { stage: s.stage, entry: s.entry.clone(), spec: s.spec.clone(), words: s.words.clone() }
    }

    /// The data of a binary of this stage.
    pub fn encode(&self) -> Vec<u8> {
        let mut c = Canon::default();
        c.u32(BINARY_MAGIC).u32(BINARY_VERSION).u32(self.stage).bytes(self.entry.as_bytes()).u64(self.spec.len() as u64);
        for (id, v) in &self.spec {
            c.u32(*id).bytes(v);
        }
        c.u64(self.words.len() as u64);
        for w in self.words.iter() {
            c.0.extend(w.to_le_bytes());
        }
        c.0
    }

    /// The stage in binary data (`None`: the data is not a binary of this driver, or is cut or has trailing bytes).
    pub fn decode(data: &[u8]) -> Option<BinaryStage> {
        struct Reader<'a>(&'a [u8]);
        impl<'a> Reader<'a> {
            fn take(&mut self, n: usize) -> Option<&'a [u8]> {
                (self.0.len() >= n).then(|| {
                    let (a, b) = self.0.split_at(n);
                    self.0 = b;
                    a
                })
            }
            fn u32(&mut self) -> Option<u32> {
                Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
            }
            fn u64(&mut self) -> Option<u64> {
                Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
            }
        }
        let mut r = Reader(data);
        if r.u32()? != BINARY_MAGIC || r.u32()? != BINARY_VERSION {
            return None;
        }
        let stage = r.u32()?;
        let entry_len = usize::try_from(r.u64()?).ok()?;
        let entry = String::from_utf8(r.take(entry_len)?.to_vec()).ok()?;
        let spec_count = usize::try_from(r.u64()?).ok()?;
        let mut spec = Vec::new();
        for _ in 0..spec_count.min(r.0.len() / 12) {
            let id = r.u32()?;
            let len = usize::try_from(r.u64()?).ok()?;
            spec.push((id, r.take(len)?.to_vec()));
        }
        let word_count = usize::try_from(r.u64()?).ok()?;
        if spec.len() != spec_count || r.0.len() != word_count.checked_mul(4)? || shader_stage(stage).is_none() {
            return None;
        }
        let words = r.0.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        Some(BinaryStage { stage, entry, spec, words: Arc::new(words) })
    }
}

/// `VkPipelineBinaryKHR`.
pub struct PipelineBinary {
    pub key: [u8; 32],
    pub stage: BinaryStage,
    data: Vec<u8>,
}

np_handle!(PipelineBinary, VkPipelineBinaryKHR);

impl PipelineBinary {
    pub fn new(stage: BinaryStage) -> Arc<PipelineBinary> {
        let data = stage.encode();
        Arc::new(PipelineBinary { key: digest256(&data), stage, data })
    }

    /// The binary of data an application kept (`None`: not ours).
    pub fn from_data(data: &[u8]) -> Option<Arc<PipelineBinary>> {
        Some(PipelineBinary::new(BinaryStage::decode(data)?))
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// `VkPipelineBinaryKeyKHR`.
    pub fn vk_key(&self) -> VkPipelineBinaryKeyKHR {
        vk_key(&self.key)
    }
}

fn vk_key(key: &[u8; 32]) -> VkPipelineBinaryKeyKHR {
    let mut k = VkPipelineBinaryKeyKHR { sType: VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR, pNext: std::ptr::null_mut(), keySize: key.len() as u32, key: [0; VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR] };
    k.key[..key.len()].copy_from_slice(key);
    k
}

/// The binaries of a pipeline's stages (`None`: the pipeline kept no data for them).
pub fn binaries_of(r: &PipelineRecord) -> Option<Vec<Arc<PipelineBinary>>> {
    r.has_captured_data().then(|| r.stages.iter().map(|s| PipelineBinary::new(BinaryStage::of(s))).collect())
}

/// `vkGetPipelineKeyKHR`: the key of the pipeline a create info (the `VkComputePipelineCreateInfo` or
/// `VkGraphicsPipelineCreateInfo` in the chain of the `VkPipelineCreateInfoKHR`) describes. It is the digest of the
/// stages' code and configuration, which is all the binaries hold: pipelines that differ in their state only have the
/// same key. Without a create info the key is the driver's own (shared by every pipeline of this driver).
///
/// # Safety
/// `info` must be null or a valid `VkPipelineCreateInfoKHR` whose chain holds a valid create info with live handles.
pub unsafe fn pipeline_key(dev: &Device, info: *const VkPipelineCreateInfoKHR) -> Result<VkPipelineBinaryKeyKHR, VkResult> {
    let mut c = Canon::default();
    c.bytes(b"Twilight pipeline key");
    // SAFETY: per the contract above.
    unsafe {
        if let Some(info) = info.as_ref() {
            let stages: Vec<StageRecord> = if let Some(ci) = find::<VkComputePipelineCreateInfo>(info.pNext) {
                StageRecord::read(&ci.stage).into_iter().collect()
            } else if let Some(ci) = find::<VkGraphicsPipelineCreateInfo>(info.pNext) {
                let mut s = graphics_stages(dev, ci);
                for l in linked_libraries(dev, ci.pNext) {
                    s.extend(l.stages.iter().cloned());
                }
                s
            } else {
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            };
            c.u64(stages.len() as u64);
            for s in &stages {
                c.0.extend(PipelineBinary::new(BinaryStage::of(s)).key);
            }
        }
    }
    Ok(vk_key(&digest256(&c.0)))
}

/// The create info of a stage made from a binary: its code in a module create info (the stage has no module), its
/// entry point and its specialization constants. Owns what the create info points to.
struct Substitute {
    /// The stages of the create info, in its order.
    stages: Vec<VkPipelineShaderStageCreateInfo>,
    // What `stages` points to: boxed or heap-allocated so that the pointers stay valid when this moves.
    _names: Vec<CString>,
    _modules: Vec<Box<VkShaderModuleCreateInfo>>,
    _words: Vec<Arc<Vec<u32>>>,
    _entries: Vec<Vec<VkSpecializationMapEntry>>,
    _data: Vec<Vec<u8>>,
    _infos: Vec<Box<VkSpecializationInfo>>,
}

impl Substitute {
    /// The stages of a create info made from the binaries its chain lists (`None`: it lists none, and the stages are
    /// the ones the create info states).
    ///
    /// # Safety
    /// `chain` must be a valid `pNext` chain whose binary handles are live; `stages` valid stage create infos.
    unsafe fn new(chain: *const c_void, stages: &[VkPipelineShaderStageCreateInfo]) -> Result<Option<Substitute>, VkResult> {
        // SAFETY: per the contract above.
        let binaries: Vec<&PipelineBinary> = unsafe {
            match find::<VkPipelineBinaryInfoKHR>(chain) {
                Some(b) if b.binaryCount > 0 => slice(b.pPipelineBinaries, b.binaryCount).iter().map(|&h| PipelineBinary::from_vk(h)).collect(),
                _ => return Ok(None),
            }
        };
        let mut sub = Substitute { stages: Vec::new(), _names: Vec::new(), _modules: Vec::new(), _words: Vec::new(), _entries: Vec::new(), _data: Vec::new(), _infos: Vec::new() };
        for s in stages {
            let mut s = *s;
            // A stage no binary is of stays as the create info states it.
            if let Some(b) = binaries.iter().find(|b| b.stage.stage == s.stage) {
                let name = CString::new(b.stage.entry.as_str()).map_err(|_| VK_ERROR_INITIALIZATION_FAILED)?;
                let module = Box::new(VkShaderModuleCreateInfo {
                    sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    pNext: std::ptr::null(),
                    flags: 0,
                    codeSize: b.stage.words.len() * 4,
                    pCode: b.stage.words.as_ptr(),
                });
                let mut offset = 0;
                let entries: Vec<VkSpecializationMapEntry> = b
                    .stage
                    .spec
                    .iter()
                    .map(|(id, v)| {
                        offset += v.len();
                        VkSpecializationMapEntry { constantID: *id, offset: (offset - v.len()) as u32, size: v.len() }
                    })
                    .collect();
                let data: Vec<u8> = b.stage.spec.iter().flat_map(|(_, v)| v.iter().copied()).collect();
                let info = Box::new(VkSpecializationInfo { mapEntryCount: entries.len() as u32, pMapEntries: entries.as_ptr(), dataSize: data.len(), pData: data.as_ptr() as *const c_void });
                s.module = VkShaderModule(0);
                s.pNext = &*module as *const VkShaderModuleCreateInfo as *const c_void;
                s.pName = name.as_ptr();
                s.pSpecializationInfo = if entries.is_empty() { std::ptr::null() } else { &*info };
                sub._names.push(name);
                sub._modules.push(module);
                sub._words.push(b.stage.words.clone());
                sub._entries.push(entries);
                sub._data.push(data);
                sub._infos.push(info);
            }
            sub.stages.push(s);
        }
        Ok(Some(sub))
    }
}

/// `vkCreatePipelineBinariesKHR`'s source: the binaries of the data an application kept (checking the keys), or of a
/// pipeline that kept its data.
pub enum BinarySource<'a> {
    Data(&'a [(&'a [u8], [u8; 32])]),
    Pipeline(&'a PipelineRecord),
}

/// The binaries a source makes.
pub fn create_binaries(source: BinarySource) -> Result<Vec<Arc<PipelineBinary>>, VkResult> {
    match source {
        BinarySource::Data(items) => items
            .iter()
            .map(|(data, key)| PipelineBinary::from_data(data).filter(|b| b.key == *key).ok_or(VK_ERROR_INITIALIZATION_FAILED))
            .collect(),
        BinarySource::Pipeline(r) => binaries_of(r).ok_or(VK_ERROR_INITIALIZATION_FAILED),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(kind: VkShaderStageFlags, words: Vec<u32>) -> StageRecord {
        StageRecord { stage: kind, entry: "main".into(), words: Arc::new(words), spec: vec![(1, 7u64.to_le_bytes().to_vec()), (3, 9u64.to_le_bytes().to_vec())], wgsl: Vec::new() }
    }

    fn record(flags: u64, stages: Vec<StageRecord>) -> PipelineRecord {
        PipelineRecord { bind_point: VK_PIPELINE_BIND_POINT_COMPUTE, flags, identifier: [0; 16], stages, subgroup_size: 1, captured_data: AtomicBool::new(flags & VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR != 0) }
    }

    /// A tiny module: header, one instruction of three words and one of two.
    fn module() -> Vec<u32> {
        vec![0x0723_0203, 0x0001_0600, 0, 9, 0, (3 << 16) | 71, 1, 2, (2 << 16) | 56, 4]
    }

    #[test]
    fn digests_tell_data_apart() {
        assert_eq!(digest256(b"a"), digest256(b"a"));
        assert_ne!(digest256(b"a"), digest256(b"b"));
        assert_ne!(digest256(b""), digest256(b"\0"));
        assert_eq!(digest128(b"x")[..], digest256(b"x")[..16]);
        // the four lanes differ
        let d = digest256(b"lanes");
        assert_ne!(d[..8], d[8..16]);
    }

    #[test]
    fn spirv_instructions_are_counted_after_the_header() {
        assert_eq!(spirv_instructions(&module()), 2);
        assert_eq!(spirv_instructions(&module()[..5]), 0);
        assert_eq!(spirv_instructions(&[]), 0);
    }

    #[test]
    fn binary_data_round_trips() {
        let s = BinaryStage::of(&stage(VK_SHADER_STAGE_COMPUTE_BIT, module()));
        let data = s.encode();
        assert_eq!(BinaryStage::decode(&data), Some(s.clone()));
        let b = PipelineBinary::from_data(&data).unwrap();
        assert_eq!(b.data(), &data[..]);
        assert_eq!(b.key, digest256(&data));
        // another stage, another key
        assert_ne!(PipelineBinary::new(BinaryStage { stage: VK_SHADER_STAGE_VERTEX_BIT, ..s }).key, b.key);
        let k = b.vk_key();
        assert_eq!((k.keySize, &k.key[..32]), (32, &b.key[..]));
    }

    #[test]
    fn data_that_is_not_a_binary_is_refused() {
        let data = BinaryStage::of(&stage(VK_SHADER_STAGE_COMPUTE_BIT, module())).encode();
        assert!(BinaryStage::decode(&[]).is_none());
        assert!(BinaryStage::decode(&data[..data.len() - 1]).is_none());
        let mut long = data.clone();
        long.push(0);
        assert!(BinaryStage::decode(&long).is_none());
        let mut other = data.clone();
        other[0] ^= 1;
        assert!(BinaryStage::decode(&other).is_none());
        // a stage that is none
        let mut stage_bits = data.clone();
        stage_bits[8..12].copy_from_slice(&0x7000u32.to_le_bytes());
        assert!(BinaryStage::decode(&stage_bits).is_none());
        // a count that claims more than the data holds
        let mut count = data.clone();
        let at = 12 + 8 + 4;
        count[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(BinaryStage::decode(&count).is_none());
    }

    #[test]
    fn creating_binaries_checks_the_keys() {
        let b = PipelineBinary::new(BinaryStage::of(&stage(VK_SHADER_STAGE_COMPUTE_BIT, module())));
        let made = create_binaries(BinarySource::Data(&[(b.data(), b.key)])).unwrap();
        assert_eq!(made[0].key, b.key);
        assert_eq!(create_binaries(BinarySource::Data(&[(b.data(), [0; 32])])).err(), Some(VK_ERROR_INITIALIZATION_FAILED));
        assert_eq!(create_binaries(BinarySource::Data(&[(&[1, 2, 3], b.key)])).err(), Some(VK_ERROR_INITIALIZATION_FAILED));
    }

    #[test]
    fn only_pipelines_that_kept_data_make_binaries() {
        let kept = record(VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR, vec![stage(VK_SHADER_STAGE_VERTEX_BIT, module()), stage(VK_SHADER_STAGE_FRAGMENT_BIT, module())]);
        let made = create_binaries(BinarySource::Pipeline(&kept)).unwrap();
        assert_eq!(made.len(), 2);
        assert_eq!(made[1].stage.stage, VK_SHADER_STAGE_FRAGMENT_BIT);
        kept.release_captured_data();
        assert_eq!(create_binaries(BinarySource::Pipeline(&kept)).err(), Some(VK_ERROR_INITIALIZATION_FAILED));
        let plain = record(0, vec![stage(VK_SHADER_STAGE_VERTEX_BIT, module())]);
        assert!(binaries_of(&plain).is_none());
    }

    #[test]
    fn identifiers_follow_what_the_pipeline_is() {
        let a = vec![stage(VK_SHADER_STAGE_COMPUTE_BIT, module())];
        let id = |flags, stages: &[StageRecord], state: &str| identifier(flags, VK_PIPELINE_BIND_POINT_COMPUTE, stages, None, state);
        assert_eq!(id(0, &a, "s"), id(0, &a, "s"));
        // captures do not make another pipeline
        assert_eq!(id(0, &a, "s"), id(VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_2_CAPTURE_DATA_BIT_KHR, &a, "s"));
        assert_ne!(id(0, &a, "s"), id(0, &a, "t"));
        let mut b = a.clone();
        b[0].spec[0].1 = 8u64.to_le_bytes().to_vec();
        assert_ne!(id(0, &a, "s"), id(0, &b, "s"));
        let mut c = a.clone();
        Arc::make_mut(&mut c[0].words)[6] = 3;
        assert_ne!(id(0, &a, "s"), id(0, &c, "s"));
        assert_ne!(id(0, &a, "s"), identifier(0, VK_PIPELINE_BIND_POINT_GRAPHICS, &a, None, "s"));
    }

    #[test]
    fn executables_are_the_stages() {
        let r = record(0, vec![stage(VK_SHADER_STAGE_VERTEX_BIT, module()), stage(VK_SHADER_STAGE_GEOMETRY_BIT, module())]);
        let e = executables(&r);
        assert_eq!(e.len(), 2);
        assert_eq!((e[0].name.as_str(), e[0].stages, e[0].subgroup_size), ("vertex shader", VK_SHADER_STAGE_VERTEX_BIT, 1));
        assert!(e[0].description.contains("entry point main"));
        assert_eq!((e[1].name.as_str(), e[1].stages), ("geometry shader", VK_SHADER_STAGE_GEOMETRY_BIT));
    }

    #[test]
    fn statistics_and_representations_need_their_flags() {
        let mut s = stage(VK_SHADER_STAGE_VERTEX_BIT, module());
        s.wgsl.push(("vk vertex".into(), "a\nb\n".into()));
        let none = record(0, vec![s.clone()]);
        assert!(statistics(&none, 0).is_empty() && representations(&none, 0).is_empty());
        let with = record(VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR, vec![s]);
        let stats = statistics(&with, 0);
        let get = |n: &str| stats.iter().find(|s| s.name == n).map(|s| s.value);
        assert_eq!((get("SPIR-V instructions"), get("SPIR-V words"), get("Specialization constants")), (Some(2), Some(10), Some(2)));
        assert_eq!((get("WGSL bytes"), get("WGSL lines")), (Some(4), Some(2)));
        assert!(statistics(&with, 1).is_empty());
        let reps = representations(&with, 0);
        assert_eq!(reps.len(), 2);
        assert!(!reps[0].is_text && reps[0].data.len() == 40);
        assert!(reps[1].is_text && reps[1].data == b"a\nb\n\0");
    }

    #[test]
    fn a_pipeline_that_asks_for_statistics_alone_has_the_statistics_of_one_that_asks_for_the_representations_too() {
        assert!(captures_wgsl(VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR) && captures_wgsl(VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR) && !captures_wgsl(0));
        let mut s = stage(VK_SHADER_STAGE_VERTEX_BIT, module());
        s.wgsl.push(("vk vertex".into(), "a\nb\n".into()));
        let alone = record(VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR, vec![s.clone()]);
        let both = record(VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_2_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR, vec![s]);
        assert_eq!(statistics(&alone, 0).len(), statistics(&both, 0).len());
        assert!(representations(&alone, 0).is_empty() && !representations(&both, 0).is_empty());
    }

    #[test]
    fn captured_wgsl_goes_to_its_stage() {
        // nothing is kept outside a capture
        note_wgsl(vk_shader::Stage::Vertex, "lost", "x");
        let guard = CaptureGuard::start();
        note_wgsl(vk_shader::Stage::Fragment, "vk fragment", "fs");
        note_wgsl(vk_shader::Stage::Vertex, "vk vertex", "vs");
        let got = guard.finish();
        assert_eq!(got.len(), 2);
        let (dev, _null) = crate::testutil::test_device_null();
        let r = record_of(&dev, 0, VK_PIPELINE_BIND_POINT_GRAPHICS, vec![stage(VK_SHADER_STAGE_VERTEX_BIT, module()), stage(VK_SHADER_STAGE_FRAGMENT_BIT, module())], None, "", got);
        assert_eq!(r.stages[0].wgsl, vec![("vk vertex".to_string(), "vs".to_string())]);
        assert_eq!(r.stages[1].wgsl, vec![("vk fragment".to_string(), "fs".to_string())]);
        // and a finished capture leaves none behind
        note_wgsl(vk_shader::Stage::Vertex, "late", "x");
        assert!(CaptureGuard::start().finish().is_empty());
    }

    #[test]
    fn binaries_replace_the_code_of_the_stages_they_are_of() {
        let words = module();
        let binary = PipelineBinary::new(BinaryStage { stage: VK_SHADER_STAGE_COMPUTE_BIT, entry: "run".into(), spec: vec![(4, 11u64.to_le_bytes().to_vec())], words: Arc::new(words.clone()) });
        let handle = binary.clone().into_vk();
        let list = VkPipelineBinaryInfoKHR { sType: VK_STRUCTURE_TYPE_PIPELINE_BINARY_INFO_KHR, pNext: std::ptr::null(), binaryCount: 1, pPipelineBinaries: &handle };
        let name = CString::new("main").unwrap();
        // SAFETY: plain structures of null pointers.
        let mut original: VkPipelineShaderStageCreateInfo = unsafe { std::mem::zeroed() };
        original.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        original.pName = name.as_ptr();
        let other: VkPipelineShaderStageCreateInfo = VkPipelineShaderStageCreateInfo { stage: VK_SHADER_STAGE_FRAGMENT_BIT, ..original };
        // SAFETY: a chain of one valid structure and live handles.
        let sub = unsafe { Substitute::new(&list as *const _ as *const c_void, &[original, other]) }.unwrap().unwrap();
        assert_eq!(sub.stages.len(), 2);
        // SAFETY: the substitute owns what its stages point to.
        unsafe {
            let s = StageRecord::read(&sub.stages[0]).unwrap();
            assert_eq!((s.entry.as_str(), &s.spec[..], &s.words[..]), ("run", &[(4u32, 11u64.to_le_bytes().to_vec())][..], &words[..]));
            // the stage no binary is of is as it was
            assert_eq!(sub.stages[1].pName, name.as_ptr());
            // no list, no substitute
            assert!(Substitute::new(std::ptr::null(), &[original]).unwrap().is_none());
            PipelineBinary::destroy_vk(handle);
        }
    }
}
