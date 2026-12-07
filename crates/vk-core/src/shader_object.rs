//! `VK_EXT_shader_object`: shaders that are objects of their own, bound per stage.
//!
//! A shader object is a stage's SPIR-V with the descriptor set layouts and push constant ranges it was created with.
//! The pipelines are made when a draw or dispatch needs them: the engine builds the pipeline of the bound stages (all
//! state dynamic) for the attachments of the render pass and keeps it for the next draw with the same stages.

use std::collections::HashMap;
use std::sync::Arc;

use vk_shader::{ShaderInfo, Stage};
use vk_types::*;

use crate::descriptor::DescriptorSetLayout;
use crate::device::Device;
use crate::gfxstate::GraphicsState;
use crate::handle::np_handle;
use crate::pipeline::{bind_to_heap, read_spec, HeapSource, Pipeline, PipelineLayout, StageSetup, Targets};
use crate::util::{cstr, diag, slice};

/// Identifies a shader binary of this driver.
pub const BINARY_UUID: [u8; 16] = *b"TwilightShaderO1";
/// The version of the binary layout (`shaderBinaryVersion`).
pub const BINARY_VERSION: u32 = 4;
const BINARY_MAGIC: u32 = u32::from_le_bytes(*b"TWSO");

/// The slots of the engine: the stages shader objects bind, in order.
pub const SLOTS: usize = 8;

/// The stages shader objects bind, in the order of the engine's slots (the compute shader's is the sixth, the graphics ones are all
/// the others).
pub const STAGES: [VkShaderStageFlagBits; SLOTS] = [
    VK_SHADER_STAGE_VERTEX_BIT,
    VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
    VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
    VK_SHADER_STAGE_GEOMETRY_BIT,
    VK_SHADER_STAGE_FRAGMENT_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT,
    VK_SHADER_STAGE_TASK_BIT_EXT,
    VK_SHADER_STAGE_MESH_BIT_EXT,
];

/// The slot of the compute shader.
pub const COMPUTE_SLOT: usize = 5;

/// The slot of a Vulkan stage (`None`: the ray tracing stages, which are not supported).
pub fn slot_of(stage: VkShaderStageFlagBits) -> Option<usize> {
    STAGES.iter().position(|&s| s == stage)
}

pub struct ShaderObject {
    pub id: u64,
    pub stage_bit: VkShaderStageFlagBits,
    pub next_stage: VkShaderStageFlags,
    pub flags: VkShaderCreateFlagsEXT,
    pub words: Arc<Vec<u32>>,
    pub entry: String,
    pub spec: HashMap<u32, Vec<u8>>,
    pub info: ShaderInfo,
    pub sets: Vec<Arc<DescriptorSetLayout>>,
    pub push_ranges: Vec<VkPushConstantRange>,
    /// What a shader that finds its descriptors in the heaps (`VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT`) was made from.
    pub(crate) heap_source: Option<Arc<HeapSource>>,
    /// The accesses the shader makes exactly.
    pub robust: vk_shader::Robust,
}

np_handle!(ShaderObject, VkShaderEXT);

impl ShaderObject {
    /// # Safety
    /// `ci` must be a valid create info whose set layout handles are live.
    pub unsafe fn create(dev: &Arc<Device>, ci: &VkShaderCreateInfoEXT) -> Result<Arc<ShaderObject>, VkResult> {
        let slot = slot_of(ci.stage).ok_or(VK_ERROR_FEATURE_NOT_PRESENT)?;
        let stage = [Stage::Vertex, Stage::TessControl, Stage::TessEval, Stage::Geometry, Stage::Fragment, Stage::Compute, Stage::Task, Stage::Mesh][slot];
        // SAFETY: a code array of `codeSize` bytes.
        let code = unsafe { std::slice::from_raw_parts(ci.pCode as *const u8, ci.codeSize) };
        let (words, entry, spec, binary_mappings) = match ci.codeType {
            VK_SHADER_CODE_TYPE_BINARY_EXT => parse_binary(code, ci.stage)?,
            VK_SHADER_CODE_TYPE_SPIRV_EXT => {
                if ci.codeSize % 4 != 0 || ci.pCode.is_null() {
                    return Err(VK_ERROR_INVALID_SHADER_NV);
                }
                let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                if words.first() != Some(&0x0723_0203) {
                    return Err(VK_ERROR_INVALID_SHADER_NV);
                }
                // SAFETY: a NUL-terminated name and a valid specialization info.
                let (entry, spec) = unsafe { (cstr(ci.pName).to_string(), read_spec(ci.pSpecializationInfo)) };
                (words, entry, spec, Vec::new())
            }
            _ => return Err(VK_ERROR_INITIALIZATION_FAILED),
        };
        // SAFETY: valid counts; live handles or null ones.
        let sets: Vec<Arc<DescriptorSetLayout>> = unsafe { slice(ci.pSetLayouts, ci.setLayoutCount) }
            .iter()
            .map(|&h| {
                if h.is_null() {
                    Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings: Vec::new() })
                } else {
                    // SAFETY: a live handle.
                    unsafe { DescriptorSetLayout::arc_from_vk(h) }
                }
            })
            .collect();
        let words = Arc::new(words);
        // A shader for the heaps: its variables get the bindings of a plan of its own, by the mappings it carries (the pipeline
        // made of the bound shaders binds them again to one plan).
        let (words, heap_source) = if ci.flags & VK_SHADER_CREATE_DESCRIPTOR_HEAP_BIT_EXT != 0 {
            // (A binary holds the mappings of the shader it was made from.)
            let mappings = if ci.codeType == VK_SHADER_CODE_TYPE_BINARY_EXT {
                crate::heap::decode_mappings(dev, &binary_mappings).ok_or(VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT)?
            } else {
                // SAFETY: a valid chain.
                unsafe { crate::heap::stage_mappings(dev, ci.pNext) }
            };
            let bound = crate::heap::Allocation::default().retarget(words.clone(), &mappings);
            (bound, Some(Arc::new(HeapSource { words, mappings })))
        } else {
            (crate::pipeline::sized_by_layout(words, &sets), None)
        };
        let info = vk_shader::analyze_specialized(&words, &entry, stage, &spec).map_err(|e| {
            diag(&format!("shader object: analyze failed: {e}"));
            VK_ERROR_INVALID_SHADER_NV
        })?;
        // SAFETY: valid count.
        let push_ranges = unsafe { slice(ci.pPushConstantRanges, ci.pushConstantRangeCount) }.to_vec();
        Ok(Arc::new(ShaderObject {
            id: dev.next_id(),
            stage_bit: ci.stage,
            next_stage: ci.nextStage,
            flags: ci.flags,
            words,
            entry,
            spec,
            info,
            sets,
            push_ranges,
            heap_source,
            // SAFETY: a valid chain.
            robust: unsafe { crate::pipeline::robustness(dev, &[ci.pNext]) },
        }))
    }

    /// The data `vkGetShaderBinaryDataEXT` returns: creating a shader from it gives the same shader.
    pub fn binary(&self) -> Vec<u8> {
        let mut spec: Vec<(u32, &Vec<u8>)> = self.spec.iter().map(|(&k, v)| (k, v)).collect();
        spec.sort_unstable();
        let name = self.entry.as_bytes();
        let mut out = Vec::new();
        out.extend_from_slice(&BINARY_MAGIC.to_le_bytes());
        out.extend_from_slice(&BINARY_VERSION.to_le_bytes());
        out.extend_from_slice(&BINARY_UUID);
        let heap = self.heap_source.as_ref().map_or_else(Vec::new, |h| crate::heap::encode_mappings(&h.mappings));
        for w in [self.stage_bit, name.len() as u32, spec.len() as u32, heap.len() as u32] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(name);
        out.resize(out.len().next_multiple_of(4), 0);
        for (k, v) in spec {
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(v);
            out.resize(out.len().next_multiple_of(4), 0);
        }
        for w in &heap {
            out.extend_from_slice(&w.to_le_bytes());
        }
        // (The SPIR-V the shader was made from: the mappings bind its variables again.)
        let source = self.heap_source.as_ref().map_or(&self.words, |h| &h.words);
        for w in source.iter() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn setup(&self) -> StageSetup {
        let mut s = StageSetup::new(self.info.stage, self.words.clone(), self.entry.clone(), self.spec.clone(), self.info.clone());
        s.heap_source = self.heap_source.clone();
        s.robust = self.robust;
        s.wide = self.flags & VK_SHADER_CREATE_64_BIT_INDEXING_BIT_EXT != 0;
        s
    }
}

/// The SPIR-V, entry point and specialization of a binary made by [`ShaderObject::binary`].
fn parse_binary(code: &[u8], stage: VkShaderStageFlagBits) -> Result<(Vec<u32>, String, HashMap<u32, Vec<u8>>, Vec<u32>), VkResult> {
    let word = |at: usize| code.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let bad = VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT;
    if word(0) != Some(BINARY_MAGIC) || word(4) != Some(BINARY_VERSION) || code.get(8..24) != Some(&BINARY_UUID[..]) {
        return Err(bad);
    }
    let (bin_stage, name_len, spec_count, heap_len) = (word(24).ok_or(bad)?, word(28).ok_or(bad)? as usize, word(32).ok_or(bad)? as usize, word(36).ok_or(bad)? as usize);
    if bin_stage != stage {
        return Err(bad);
    }
    let name = code.get(40..40 + name_len).ok_or(bad)?;
    let entry = String::from_utf8(name.to_vec()).map_err(|_| bad)?;
    let mut at = (40 + name_len).next_multiple_of(4);
    let mut spec = HashMap::new();
    for _ in 0..spec_count {
        let (id, len) = (word(at).ok_or(bad)?, word(at + 4).ok_or(bad)? as usize);
        spec.insert(id, code.get(at + 8..at + 8 + len).ok_or(bad)?.to_vec());
        at = (at + 8 + len).next_multiple_of(4);
    }
    let heap_bytes = code.get(at..at + heap_len.checked_mul(4).ok_or(bad)?).ok_or(bad)?;
    let heap: Vec<u32> = heap_bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    at += heap_bytes.len();
    let rest = code.get(at..).ok_or(bad)?;
    if rest.len() % 4 != 0 || rest.is_empty() {
        return Err(bad);
    }
    let words: Vec<u32> = rest.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok((words, entry, spec, heap))
}

/// The pipeline layout the bound shaders state together: per set the richest layout any of them gives, the union of
/// the push constant ranges.
fn merged_layout(dev: &Device, shaders: &[&ShaderObject]) -> Arc<PipelineLayout> {
    let n = shaders.iter().map(|s| s.sets.len()).max().unwrap_or(0);
    let sets = (0..n)
        .map(|i| {
            shaders
                .iter()
                .filter_map(|s| s.sets.get(i))
                .max_by_key(|l| l.bindings.len())
                .cloned()
                .unwrap_or_else(|| Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings: Vec::new() }))
        })
        .collect();
    let mut push_ranges: Vec<VkPushConstantRange> = Vec::new();
    for r in shaders.iter().flat_map(|s| s.push_ranges.iter()) {
        match push_ranges.iter_mut().find(|p| p.offset == r.offset && p.size == r.size) {
            Some(p) => p.stageFlags |= r.stageFlags,
            None => push_ranges.push(*r),
        }
    }
    Arc::new(PipelineLayout { id: dev.next_id(), sets, push_ranges, heap: None })
}

/// What a bound combination of graphics shaders and attachments is cached by.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PipelineKey {
    shaders: Vec<u64>,
    colors: Vec<Option<VkFormat>>,
    depth: Option<VkFormat>,
    unused_aspects: VkImageAspectFlags,
    samples: u32,
    locations: Vec<u32>,
}

/// The pipelines made for bound shader objects.
#[derive(Default)]
pub struct PipelineCache {
    map: HashMap<PipelineKey, Arc<Pipeline>>,
    compute: HashMap<u64, Arc<Pipeline>>,
}

/// The pipeline that draws with the shaders bound in `bound` (indexed by [`slot_of`]) to `targets`.
pub fn graphics_pipeline(dev: &Arc<Device>, bound: &[Option<Arc<ShaderObject>>; SLOTS], targets: &Targets) -> Result<Arc<Pipeline>, VkResult> {
    let graphics = || bound.iter().enumerate().filter(|&(i, _)| i != COMPUTE_SLOT).map(|(_, s)| s);
    let key = PipelineKey {
        shaders: graphics().map(|s| s.as_ref().map_or(0, |s| s.id)).collect(),
        colors: targets.colors.iter().map(|c| c.map(|c| c.vk)).collect(),
        depth: targets.depth.map(|d| d.vk),
        unused_aspects: targets.unused_aspects,
        samples: targets.samples,
        locations: targets.locations.clone(),
    };
    if let Some(p) = crate::util::lock(&dev.shader_pipelines).map.get(&key) {
        return Ok(p.clone());
    }
    let shaders: Vec<&ShaderObject> = graphics().flatten().map(|s| &**s).collect();
    let mut stages: Vec<StageSetup> = shaders.iter().map(|s| s.setup()).collect();
    let layout = if shaders.iter().any(|s| s.heap_source.is_some()) { bind_to_heap(dev, &mut stages)? } else { merged_layout(dev, &shaders) };
    let p = Pipeline::build_graphics(dev, layout, stages, &GraphicsState::for_shader_objects(targets.clone()))?;
    crate::util::lock(&dev.shader_pipelines).map.insert(key, p.clone());
    Ok(p)
}

/// The pipeline that dispatches the compute shader `s`.
pub fn compute_pipeline(dev: &Arc<Device>, s: &Arc<ShaderObject>) -> Result<Arc<Pipeline>, VkResult> {
    if let Some(p) = crate::util::lock(&dev.shader_pipelines).compute.get(&s.id) {
        return Ok(p.clone());
    }
    let mut stage = s.setup();
    let layout = if s.heap_source.is_some() { bind_to_heap(dev, std::slice::from_mut(&mut stage))? } else { merged_layout(dev, &[s]) };
    let p = Pipeline::build_compute(dev, layout, stage)?;
    crate::util::lock(&dev.shader_pipelines).compute.insert(s.id, p.clone());
    Ok(p)
}

/// Drops every pipeline (they hold the device, which holds this cache: destroying a device breaks the cycle here).
pub fn clear(dev: &Device) {
    let mut c = crate::util::lock(&dev.shader_pipelines);
    c.map.clear();
    c.compute.clear();
}

/// Drops the pipelines made with shader `id`.
pub fn forget(dev: &Device, id: u64) {
    let mut c = crate::util::lock(&dev.shader_pipelines);
    c.map.retain(|k, _| !k.shaders.contains(&id));
    c.compute.remove(&id);
}
