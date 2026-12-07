//! `VK_ARM_data_graph` and `VK_ARM_data_graph_instruction_set_tosa`: graph pipelines, their sessions and properties, and the queries about
//! the engine that runs them (see [`crate::datagraph`]).

use std::ffi::c_void;
use std::sync::Arc;

use vk_types::*;

use super::{cmd_of, device_of, physical_of, put, PipelineCache};
use crate::command::Cmd;
use crate::datagraph::{DataGraph, Session};
use crate::memory::DeviceMemory;
use crate::pipeline::{Kind, Pipeline, PipelineLayout};
use crate::util::{diag, enumerate, find, find_mut, slice};

/// The bytes that mark a data graph in the payload of a pipeline cache, then the graph's key.
const RECORD_TAG: &[u8; 4] = b"DGP1";

impl PipelineCache {
    fn record_of(key: &[u8; 16]) -> Vec<u8> {
        let mut r = RECORD_TAG.to_vec();
        r.extend_from_slice(key);
        r
    }

    /// Whether a pipeline of the graph with `key` was made with this cache (or one merged into it).
    fn knows_graph(&self, key: &[u8; 16]) -> bool {
        let record = Self::record_of(key);
        self.payload.lock().unwrap().windows(record.len()).any(|w| w == record.as_slice())
    }

    /// Remembers that a pipeline of the graph with `key` was made.
    fn remember_graph(&self, key: &[u8; 16]) {
        let record = Self::record_of(key);
        let mut payload = self.payload.lock().unwrap();
        if !payload.windows(record.len()).any(|w| w == record.as_slice()) {
            payload.extend_from_slice(&record);
        }
    }
}

/// Fills the `VkPipelineCreationFeedbackCreateInfo` in `chain`: the pipeline took `nanos`, and `hit` says the cache had it.
///
/// # Safety
/// `chain` must be a valid `pNext` chain whose feedback structure, if any, points to writable arrays.
unsafe fn fill_feedback(chain: *const c_void, nanos: u64, hit: bool) {
    // SAFETY: per the contract above.
    unsafe {
        let Some(info) = find::<VkPipelineCreationFeedbackCreateInfo>(chain) else { return };
        let flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT | if hit { VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT } else { 0 };
        let feedback = VkPipelineCreationFeedback { flags, duration: nanos };
        if !info.pPipelineCreationFeedback.is_null() {
            info.pPipelineCreationFeedback.write(feedback);
        }
        if !info.pPipelineStageCreationFeedbacks.is_null() {
            for i in 0..info.pipelineStageCreationFeedbackCount as usize {
                info.pPipelineStageCreationFeedbacks.add(i).write(feedback);
            }
        }
    }
}

/// The pipeline `ci` describes, and whether the cache had it. A pipeline the cache does not have is not made when the create info says it
/// must not be compiled (`VK_PIPELINE_COMPILE_REQUIRED`).
///
/// # Safety
/// `ci` must be a valid create info whose handles are live; `cache` is null or a live cache.
unsafe fn create_one(dev: &Arc<crate::device::Device>, cache: Option<&PipelineCache>, ci: &VkDataGraphPipelineCreateInfoARM) -> Result<(Arc<Pipeline>, bool), VkResult> {
    // SAFETY: per the contract above.
    unsafe {
        let graph = DataGraph::from_create_info(ci)?;
        let hit = cache.is_some_and(|c| c.knows_graph(&graph.key));
        if !hit && ci.flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT != 0 {
            return Err(VK_PIPELINE_COMPILE_REQUIRED);
        }
        if let (Some(c), false) = (cache, hit) {
            c.remember_graph(&graph.key);
        }
        Ok((Pipeline::data_graph(dev, PipelineLayout::arc_from_vk(ci.layout), Arc::new(graph)), hit))
    }
}

pub unsafe extern "system" fn vkCreateDataGraphPipelinesARM(
    device: VkDevice,
    deferredOperation: VkDeferredOperationKHR,
    pipelineCache: VkPipelineCache,
    createInfoCount: u32,
    pCreateInfos: *const VkDataGraphPipelineCreateInfoARM,
    pAllocator: *const VkAllocationCallbacks,
    pPipelines: *mut VkPipeline,
) -> VkResult {
    // SAFETY: valid handles and arrays. (The pipelines are made before the call returns, whatever deferred operation is named.)
    unsafe {
        let dev = device_of(device);
        let cache = (pipelineCache.0 != 0).then(|| PipelineCache::from_vk(pipelineCache));
        let mut result = VK_SUCCESS;
        let mut stopped = false;
        for (i, ci) in slice(pCreateInfos, createInfoCount).iter().enumerate() {
            if stopped {
                pPipelines.add(i).write(VkPipeline(0));
                continue;
            }
            let start = crate::clock::Instant::now();
            match create_one(dev, cache, ci) {
                Ok((p, hit)) => {
                    fill_feedback(ci.pNext, start.elapsed().as_nanos() as u64, hit);
                    pPipelines.add(i).write(p.into_vk());
                }
                Err(e) => {
                    pPipelines.add(i).write(VkPipeline(0));
                    if e != VK_PIPELINE_COMPILE_REQUIRED {
                        dev.report(VK_DEBUG_REPORT_ERROR_BIT_EXT, VK_OBJECT_TYPE_DEVICE, 0, &format!("vkCreateDataGraphPipelinesARM: pipeline {i} was not made (VkResult {e})"));
                    }
                    if result == VK_SUCCESS {
                        result = e;
                    }
                    // (After a failure the pipelines that follow are not made when the failed one asked to return early.)
                    if ci.flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT != 0 {
                        stopped = true;
                    }
                }
            }
        }
        result
    }
}

pub unsafe extern "system" fn vkCreateDataGraphPipelineSessionARM(
    device: VkDevice,
    pCreateInfo: *const VkDataGraphPipelineSessionCreateInfoARM,
    pAllocator: *const VkAllocationCallbacks,
    pSession: *mut VkDataGraphPipelineSessionARM,
) -> VkResult {
    // SAFETY: a valid create info naming a live pipeline.
    unsafe {
        let ci = &*pCreateInfo;
        let pipeline = Pipeline::arc_from_vk(ci.dataGraphPipeline);
        if !matches!(pipeline.kind, Kind::DataGraph(_)) {
            diag("a data graph session needs a data graph pipeline");
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        put(pSession, Arc::new(Session { pipeline, flags: ci.flags, bound: std::sync::Mutex::new(Vec::new()) }).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyDataGraphPipelineSessionARM(device: VkDevice, session: VkDataGraphPipelineSessionARM, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateDataGraphPipelineSessionARM.
    unsafe { Session::destroy_vk(session) }
}

pub unsafe extern "system" fn vkGetDataGraphPipelineSessionBindPointRequirementsARM(
    device: VkDevice,
    pInfo: *const VkDataGraphPipelineSessionBindPointRequirementsInfoARM,
    pBindPointRequirementCount: *mut u32,
    pBindPointRequirements: *mut VkDataGraphPipelineSessionBindPointRequirementARM,
) -> VkResult {
    // SAFETY: a live session and the two-call idiom's outputs.
    unsafe { enumerate(&Session::from_vk((*pInfo).session).bind_points(), pBindPointRequirementCount, pBindPointRequirements) }
}

pub unsafe extern "system" fn vkGetDataGraphPipelineSessionMemoryRequirementsARM(
    device: VkDevice,
    pInfo: *const VkDataGraphPipelineSessionMemoryRequirementsInfoARM,
    pMemoryRequirements: *mut VkMemoryRequirements2,
) {
    // SAFETY: a live session and a valid output chain.
    unsafe {
        let info = &*pInfo;
        (*pMemoryRequirements).memoryRequirements = Session::from_vk(info.session).requirements(info.bindPoint, info.objectIndex);
        if let Some(d) = find_mut::<VkMemoryDedicatedRequirements>((*pMemoryRequirements).pNext) {
            d.prefersDedicatedAllocation = 0;
            d.requiresDedicatedAllocation = 0;
        }
    }
}

pub unsafe extern "system" fn vkBindDataGraphPipelineSessionMemoryARM(device: VkDevice, bindInfoCount: u32, pBindInfos: *const VkBindDataGraphPipelineSessionMemoryInfoARM) -> VkResult {
    // SAFETY: live handles and a valid array.
    unsafe {
        for b in slice(pBindInfos, bindInfoCount) {
            let session = Session::from_vk(b.session);
            if !session.bind(b.bindPoint, b.objectIndex, DeviceMemory::arc_from_vk(b.memory), b.memoryOffset) {
                diag(&format!("the data graph session has no object {} at the bind point {}", b.objectIndex, b.bindPoint));
                return VK_ERROR_UNKNOWN;
            }
        }
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkCmdDispatchDataGraphARM(commandBuffer: VkCommandBuffer, session: VkDataGraphPipelineSessionARM, pInfo: *const VkDataGraphPipelineDispatchInfoARM) {
    // SAFETY: a command buffer in the recording state and a live session.
    unsafe { cmd_of(commandBuffer).record(Cmd::DispatchDataGraph { session: Session::arc_from_vk(session) }) }
}

/// The graph of the data graph pipeline `pipeline`.
///
/// # Safety
/// `pipeline` must be a live data graph pipeline.
unsafe fn graph_of<'a>(pipeline: VkPipeline) -> &'a Arc<DataGraph> {
    // SAFETY: per the contract above.
    match unsafe { &Pipeline::from_vk(pipeline).kind } {
        Kind::DataGraph(g) => g,
        _ => unreachable!("a data graph pipeline query names a pipeline of another kind"),
    }
}

pub unsafe extern "system" fn vkGetDataGraphPipelineAvailablePropertiesARM(
    device: VkDevice,
    pPipelineInfo: *const VkDataGraphPipelineInfoARM,
    pPropertiesCount: *mut u32,
    pProperties: *mut VkDataGraphPipelinePropertyARM,
) -> VkResult {
    // SAFETY: the two-call idiom's outputs.
    unsafe { enumerate(&DataGraph::available_properties(), pPropertiesCount, pProperties) }
}

pub unsafe extern "system" fn vkGetDataGraphPipelinePropertiesARM(
    device: VkDevice,
    pPipelineInfo: *const VkDataGraphPipelineInfoARM,
    propertiesCount: u32,
    pProperties: *mut VkDataGraphPipelinePropertyQueryResultARM,
) -> VkResult {
    // SAFETY: a live data graph pipeline and `propertiesCount` query results, whose data holds the `dataSize` bytes they say.
    unsafe {
        let graph = graph_of((*pPipelineInfo).dataGraphPipeline);
        let mut result = VK_SUCCESS;
        for i in 0..propertiesCount as usize {
            let q = &mut *pProperties.add(i);
            let Some((text, bytes)) = graph.property(q.property) else {
                diag(&format!("the data graph pipeline has no property {}", q.property));
                q.isText = 0;
                q.dataSize = 0;
                continue;
            };
            q.isText = text as VkBool32;
            if q.pData.is_null() {
                q.dataSize = bytes.len();
                continue;
            }
            let n = q.dataSize.min(bytes.len());
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), q.pData as *mut u8, n);
            if n < bytes.len() {
                // (A text that does not fit still ends with NUL.)
                if text && n > 0 {
                    (q.pData as *mut u8).add(n - 1).write(0);
                }
                result = VK_INCOMPLETE;
            }
            q.dataSize = n;
        }
        result
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------------------------------------------

/// The name of the instruction set the graphs use, as a fixed array.
fn set_name() -> [std::ffi::c_char; VK_MAX_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_SET_NAME_SIZE_ARM] {
    let mut name = [0 as std::ffi::c_char; VK_MAX_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_SET_NAME_SIZE_ARM];
    for (d, s) in name.iter_mut().zip(vk_shader::spirv_graph::TOSA_SET.bytes()) {
        *d = s as std::ffi::c_char;
    }
    name
}

pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM(
    physicalDevice: VkPhysicalDevice,
    queueFamilyIndex: u32,
    pQueueFamilyDataGraphPropertyCount: *mut u32,
    pQueueFamilyDataGraphProperties: *mut VkQueueFamilyDataGraphPropertiesARM,
) -> VkResult {
    // SAFETY: a live physical device and the two-call idiom's outputs.
    unsafe {
        let families = physical_of(physicalDevice).queue_families();
        let runs_graphs = families.get(queueFamilyIndex as usize).is_some_and(|f| f.queueFlags & VK_QUEUE_DATA_GRAPH_BIT_ARM != 0);
        let list = if runs_graphs {
            vec![VkQueueFamilyDataGraphPropertiesARM {
                sType: VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_PROPERTIES_ARM,
                pNext: std::ptr::null_mut(),
                engine: VkPhysicalDeviceDataGraphProcessingEngineARM { r#type: VK_PHYSICAL_DEVICE_DATA_GRAPH_PROCESSING_ENGINE_TYPE_DEFAULT_ARM, isForeign: 0 },
                operation: VkPhysicalDeviceDataGraphOperationSupportARM {
                    operationType: VK_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_TYPE_SPIRV_EXTENDED_INSTRUCTION_SET_ARM,
                    name: set_name(),
                    version: 1,
                },
            }]
        } else {
            Vec::new()
        };
        enumerate(&list, pQueueFamilyDataGraphPropertyCount, pQueueFamilyDataGraphProperties)
    }
}

pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM(
    physicalDevice: VkPhysicalDevice,
    pQueueFamilyDataGraphProcessingEngineInfo: *const VkPhysicalDeviceQueueFamilyDataGraphProcessingEngineInfoARM,
    pQueueFamilyDataGraphProcessingEngineProperties: *mut VkQueueFamilyDataGraphProcessingEnginePropertiesARM,
) {
    // SAFETY: a valid output structure.
    unsafe {
        // (The engine is the host: no semaphore or memory is shared with another API.)
        let p = &mut *pQueueFamilyDataGraphProcessingEngineProperties;
        p.foreignSemaphoreHandleTypes = 0;
        p.foreignMemoryHandleTypes = 0;
    }
}

/// A TOSA profile or extension the interpreter runs.
fn tosa_name(name: &str) -> VkDataGraphTOSANameQualityARM {
    let mut out = VkDataGraphTOSANameQualityARM { name: [0; VK_MAX_DATA_GRAPH_TOSA_NAME_SIZE_ARM], qualityFlags: VK_DATA_GRAPH_TOSA_QUALITY_EXPERIMENTAL_ARM };
    for (d, s) in out.name.iter_mut().zip(name.bytes()) {
        *d = s as std::ffi::c_char;
    }
    out
}

pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyDataGraphEngineOperationPropertiesARM(
    physicalDevice: VkPhysicalDevice,
    queueFamilyIndex: u32,
    pQueueFamilyDataGraphProperties: *const VkQueueFamilyDataGraphPropertiesARM,
    pProperties: *mut VkBaseOutStructure,
) -> VkResult {
    // SAFETY: a valid operation description and an output chain whose arrays have the counts they say.
    unsafe {
        let op = &(*pQueueFamilyDataGraphProperties).operation;
        if op.operationType != VK_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_TYPE_SPIRV_EXTENDED_INSTRUCTION_SET_ARM {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        let Some(t) = find_mut::<VkQueueFamilyDataGraphTOSAPropertiesARM>(pProperties as *mut c_void) else { return VK_SUCCESS };
        // Profiles and extensions the host interpreter covers, from the TOSA specification's names (it runs no FFT and no 4-bit integers).
        let profiles = [tosa_name("PRO-INT"), tosa_name("PRO-FP")];
        let extensions = [tosa_name("EXT-INT16"), tosa_name("EXT-BF16"), tosa_name("EXT-DOUBLEROUND")];
        t.level = VK_DATA_GRAPH_TOSA_LEVEL_8K_ARM;
        let copy = |count: &mut u32, out: *const VkDataGraphTOSANameQualityARM, list: &[VkDataGraphTOSANameQualityARM]| -> VkResult {
            if out.is_null() {
                *count = list.len() as u32;
                return VK_SUCCESS;
            }
            let n = (*count as usize).min(list.len());
            std::ptr::copy_nonoverlapping(list.as_ptr(), out as *mut VkDataGraphTOSANameQualityARM, n);
            *count = n as u32;
            if n < list.len() { VK_INCOMPLETE } else { VK_SUCCESS }
        };
        let (p, e) = (t.pProfiles, t.pExtensions);
        let a = copy(&mut t.profileCount, p, &profiles);
        let b = copy(&mut t.extensionCount, e, &extensions);
        if a == VK_INCOMPLETE || b == VK_INCOMPLETE { VK_INCOMPLETE } else { VK_SUCCESS }
    }
}
