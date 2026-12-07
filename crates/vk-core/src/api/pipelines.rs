//! Shader modules, pipeline layouts, pipeline caches and pipelines.

use std::ffi::c_void;
use std::sync::Arc;

use vk_types::*;

use super::{device_of, put};
use crate::handle::np_handle;
use crate::pipeline::{Pipeline, PipelineLayout, ShaderModule};
use crate::util::{find, slice};

const SPIRV_MAGIC: u32 = 0x0723_0203;

pub unsafe extern "system" fn vkCreateShaderModule(
    device: VkDevice,
    pCreateInfo: *const VkShaderModuleCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pShaderModule: *mut VkShaderModule,
) -> VkResult {
    // SAFETY: valid handles and code array.
    unsafe {
        let ci = &*pCreateInfo;
        let words = slice(ci.pCode, (ci.codeSize / 4) as u32);
        if words.first() != Some(&SPIRV_MAGIC) {
            return VK_ERROR_INVALID_SHADER_NV;
        }
        // A diagnostic for whoever debugs a shader problem: the SPIR-V of every module goes to `$VK_TWILIGHT_DUMP_SPIRV/shader-<n>.spv`.
        if let Some(dir) = std::env::var_os("VK_TWILIGHT_DUMP_SPIRV") {
            static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("shader-{n}.spv")), bytes);
        }
        crate::misc_ext::note_module(ci.pNext, words);
        put(pShaderModule, Arc::new(ShaderModule { words: Arc::new(words.to_vec()) }).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyShaderModule(device: VkDevice, shaderModule: VkShaderModule, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateShaderModule.
    unsafe { ShaderModule::destroy_vk(shaderModule) }
}

pub unsafe extern "system" fn vkCreatePipelineLayout(
    device: VkDevice,
    pCreateInfo: *const VkPipelineLayoutCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pPipelineLayout: *mut VkPipelineLayout,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        put(pPipelineLayout, PipelineLayout::from_create_info(device_of(device), &*pCreateInfo).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyPipelineLayout(device: VkDevice, pipelineLayout: VkPipelineLayout, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreatePipelineLayout.
    unsafe { PipelineLayout::destroy_vk(pipelineLayout) }
}

/// `VkPipelineCache`: pipelines are cached by the device's object cache, so this holds what an application can see of a
/// cache: the data it gets back, a header (`VkPipelineCacheHeaderVersionOne`) and the payload of the data it was made
/// from or merged with.
pub struct PipelineCache {
    pub(super) payload: std::sync::Mutex<Vec<u8>>,
}

np_handle!(PipelineCache, VkPipelineCache);

/// The size of the header of a pipeline cache's data.
const CACHE_HEADER_SIZE: usize = 32;

impl PipelineCache {
    /// The header of the data of a cache of this device.
    fn header() -> [u8; CACHE_HEADER_SIZE] {
        let mut h = [0u8; CACHE_HEADER_SIZE];
        h[0..4].copy_from_slice(&(CACHE_HEADER_SIZE as u32).to_le_bytes());
        h[4..8].copy_from_slice(&(VK_PIPELINE_CACHE_HEADER_VERSION_ONE as u32).to_le_bytes());
        h[8..12].copy_from_slice(&crate::instance::VENDOR_ID.to_le_bytes());
        h[12..16].copy_from_slice(&crate::instance::DEVICE_ID.to_le_bytes());
        h[16..].copy_from_slice(&crate::instance::PIPELINE_CACHE_UUID);
        h
    }

    /// The payload of data an application passes in: nothing, when the header is not this device's (the data came from
    /// another implementation or a corrupted blob, which a driver ignores).
    fn payload_of(data: &[u8]) -> Vec<u8> {
        match data.get(..CACHE_HEADER_SIZE) {
            Some(h) if h == Self::header() => data[CACHE_HEADER_SIZE..].to_vec(),
            _ => Vec::new(),
        }
    }

    fn data(&self) -> Vec<u8> {
        let mut d = Self::header().to_vec();
        d.extend_from_slice(&self.payload.lock().unwrap());
        d
    }
}

pub unsafe extern "system" fn vkCreatePipelineCache(
    device: VkDevice,
    pCreateInfo: *const VkPipelineCacheCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pPipelineCache: *mut VkPipelineCache,
) -> VkResult {
    // SAFETY: valid create info (its initial data has the size it says) and output.
    unsafe {
        let ci = &*pCreateInfo;
        let payload = if ci.initialDataSize > 0 && !ci.pInitialData.is_null() {
            PipelineCache::payload_of(std::slice::from_raw_parts(ci.pInitialData as *const u8, ci.initialDataSize))
        } else {
            Vec::new()
        };
        put(pPipelineCache, Arc::new(PipelineCache { payload: std::sync::Mutex::new(payload) }).into_vk());
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkDestroyPipelineCache(device: VkDevice, pipelineCache: VkPipelineCache, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreatePipelineCache.
    unsafe { PipelineCache::destroy_vk(pipelineCache) }
}

pub unsafe extern "system" fn vkGetPipelineCacheData(
    device: VkDevice,
    pipelineCache: VkPipelineCache,
    pDataSize: *mut usize,
    pData: *mut c_void,
) -> VkResult {
    // SAFETY: a live cache and the two-call idiom's outputs.
    unsafe {
        let data = PipelineCache::from_vk(pipelineCache).data();
        if pData.is_null() {
            *pDataSize = data.len();
            return VK_SUCCESS;
        }
        // Less room than the header takes: nothing is written and the size is zero.
        let n = if *pDataSize < CACHE_HEADER_SIZE { 0 } else { (*pDataSize).min(data.len()) };
        std::ptr::copy_nonoverlapping(data.as_ptr(), pData as *mut u8, n);
        *pDataSize = n;
        if n < data.len() { VK_INCOMPLETE } else { VK_SUCCESS }
    }
}

pub unsafe extern "system" fn vkMergePipelineCaches(
    device: VkDevice,
    dstCache: VkPipelineCache,
    srcCacheCount: u32,
    pSrcCaches: *const VkPipelineCache,
) -> VkResult {
    // SAFETY: live caches.
    unsafe {
        let dst = PipelineCache::from_vk(dstCache);
        for src in slice(pSrcCaches, srcCacheCount) {
            let src = PipelineCache::from_vk(*src);
            if std::ptr::eq(src, dst) {
                continue;
            }
            let more = src.payload.lock().unwrap().clone();
            let mut mine = dst.payload.lock().unwrap();
            // (Data the destination already has is not added twice.)
            if !more.is_empty() && !mine.windows(more.len()).any(|w| w == more.as_slice()) {
                mine.extend_from_slice(&more);
            }
        }
    }
    VK_SUCCESS
}

/// The bytes that mark a shader stage of a graphics or compute pipeline in the payload of a pipeline cache, then the stage's key (see
/// `pipeline_ext::stage_keys`).
const STAGE_RECORD_TAG: &[u8; 4] = b"STG1";

impl PipelineCache {
    fn stage_record(key: &[u8; 16]) -> Vec<u8> {
        let mut r = STAGE_RECORD_TAG.to_vec();
        r.extend_from_slice(key);
        r
    }

    /// Whether a pipeline with every stage of `keys` was made with this cache (or one merged into it, or the data it was created from).
    fn knows_stages(&self, keys: &[[u8; 16]]) -> bool {
        let payload = self.payload.lock().unwrap();
        keys.iter().all(|k| {
            let record = Self::stage_record(k);
            payload.windows(record.len()).any(|w| w == record.as_slice())
        })
    }

    /// Remembers that the stages of `keys` were compiled.
    fn remember_stages(&self, keys: &[[u8; 16]]) {
        let mut payload = self.payload.lock().unwrap();
        for k in keys {
            let record = Self::stage_record(k);
            if !payload.windows(record.len()).any(|w| w == record.as_slice()) {
                payload.extend_from_slice(&record);
            }
        }
    }
}

/// Fills the `VkPipelineCreationFeedbackCreateInfo` of a pipeline's create info (`chain`): the pipeline and every
/// stage took `nanos` (the pipelines are made lazily on first use, so the application sees the cost of recording), and `hit` says
/// the application's pipeline cache had the pipeline.
///
/// # Safety
/// `chain` must be a valid `pNext` chain whose feedback structure, if any, points to writable arrays.
unsafe fn fill_feedback(chain: *const c_void, nanos: u64, hit: bool) {
    // SAFETY: per the contract above.
    unsafe {
        let Some(info) = find::<VkPipelineCreationFeedbackCreateInfo>(chain) else { return };
        let flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT | if hit { VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT } else { 0 };
        let valid = VkPipelineCreationFeedback { flags, duration: nanos };
        if !info.pPipelineCreationFeedback.is_null() {
            info.pPipelineCreationFeedback.write(valid);
        }
        if !info.pPipelineStageCreationFeedbacks.is_null() {
            for i in 0..info.pipelineStageCreationFeedbackCount as usize {
                info.pPipelineStageCreationFeedbacks.add(i).write(valid);
            }
        }
    }
}

/// Makes the pipelines of `infos` with `make` (given the create info and the function that admits the keys of its stages) into `out`,
/// for `vkCreateGraphicsPipelines` and `vkCreateComputePipelines`. A pipeline whose create info says it must not be compiled
/// (`FAIL_ON_PIPELINE_COMPILE_REQUIRED`) is made only when the application's cache has its stages, else it is
/// `VK_PIPELINE_COMPILE_REQUIRED`; after a failure of a create info that says `EARLY_RETURN_ON_FAILURE` the rest are not made.
///
/// # Safety
/// `out` must have room for a pipeline per create info; `cache` is null or a live cache.
unsafe fn create_pipelines<T>(
    dev: &Arc<crate::device::Device>,
    cache: VkPipelineCache,
    infos: &[T],
    out: *mut VkPipeline,
    what: &str,
    flags: impl Fn(&T) -> (u64, *const c_void),
    make: impl Fn(&T, &mut dyn FnMut(&[[u8; 16]]) -> Result<(), VkResult>) -> Result<Arc<Pipeline>, VkResult>,
) -> VkResult {
    // SAFETY: per the contract above.
    unsafe {
        let cache = (cache.0 != 0).then(|| PipelineCache::from_vk(cache));
        let mut result = VK_SUCCESS;
        let mut stopped = false;
        for (i, ci) in infos.iter().enumerate() {
            if stopped {
                out.add(i).write(VkPipeline(0));
                continue;
            }
            let (f, chain) = flags(ci);
            let start = crate::clock::Instant::now();
            let mut keys = Vec::new();
            let mut hit = false;
            let mut admit = |k: &[[u8; 16]]| {
                // (A create info that has no stages, such as a vertex input library, compiles nothing.)
                hit = !k.is_empty() && cache.is_some_and(|c| c.knows_stages(k));
                keys = k.to_vec();
                if f & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT != 0 && !hit && !k.is_empty() {
                    return Err(VK_PIPELINE_COMPILE_REQUIRED);
                }
                Ok(())
            };
            match make(ci, &mut admit) {
                Ok(p) => {
                    if let Some(c) = cache {
                        c.remember_stages(&keys);
                    }
                    fill_feedback(chain, start.elapsed().as_nanos() as u64, hit);
                    out.add(i).write(p.into_vk())
                }
                Err(e) => {
                    out.add(i).write(VkPipeline(0));
                    if e != VK_PIPELINE_COMPILE_REQUIRED {
                        dev.report(VK_DEBUG_REPORT_ERROR_BIT_EXT, VK_OBJECT_TYPE_DEVICE, 0, &format!("{what}: pipeline {i} was not made (VkResult {e})"));
                    }
                    if result == VK_SUCCESS {
                        result = e;
                    }
                    if f & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT != 0 {
                        stopped = true;
                    }
                }
            }
        }
        result
    }
}

pub unsafe extern "system" fn vkCreateGraphicsPipelines(
    device: VkDevice,
    pipelineCache: VkPipelineCache,
    createInfoCount: u32,
    pCreateInfos: *const VkGraphicsPipelineCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pPipelines: *mut VkPipeline,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        create_pipelines(
            dev,
            pipelineCache,
            slice(pCreateInfos, createInfoCount),
            pPipelines,
            "vkCreateGraphicsPipelines",
            |ci| (crate::pipeline_ext::flags_of(ci.flags, ci.pNext), ci.pNext),
            |ci, admit| crate::pipeline_ext::new_graphics(dev, ci, admit),
        )
    }
}

pub unsafe extern "system" fn vkCreateComputePipelines(
    device: VkDevice,
    pipelineCache: VkPipelineCache,
    createInfoCount: u32,
    pCreateInfos: *const VkComputePipelineCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pPipelines: *mut VkPipeline,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        create_pipelines(
            dev,
            pipelineCache,
            slice(pCreateInfos, createInfoCount),
            pPipelines,
            "vkCreateComputePipelines",
            |ci| (crate::pipeline_ext::flags_of(ci.flags, ci.pNext), ci.pNext),
            |ci, admit| crate::pipeline_ext::new_compute(dev, ci, admit),
        )
    }
}

pub unsafe extern "system" fn vkDestroyPipeline(device: VkDevice, pipeline: VkPipeline, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreate*Pipelines.
    unsafe {
        if pipeline.0 != 0 {
            let id = Pipeline::from_vk(pipeline).id;
            device_of(device).pipeline_records.remove(id);
            device_of(device).generated_nv.forget(id);
        }
        Pipeline::destroy_vk(pipeline)
    }
}
