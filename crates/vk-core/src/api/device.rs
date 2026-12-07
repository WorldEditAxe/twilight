//! Devices, queues, submission and the debug utils (the labels are accepted and ignored; the messengers get the
//! messages applications submit and the device address binding reports).

use std::sync::Arc;

use vk_types::*;

use super::features::{enabled_from, features_available};
use super::{cmd_of, device_of, instance_of, physical_of, put, queue_of};
use crate::debug_ext::UtilsMessenger;
use crate::device::{Device, Queue};
use crate::handle::Dispatchable;
use crate::instance::{device_extensions_of, extension_version};
use crate::memory::DeviceMemory;
use crate::resource::{Buffer, Image};
use crate::sparse_bind::{BlockBind, RangeBind, SparseOp};
use crate::sync::{Fence, Semaphore, SubmitBatch};
use crate::util::{cstr, find, lock, slice};

pub unsafe extern "system" fn vkCreateDevice(
    physicalDevice: VkPhysicalDevice,
    pCreateInfo: *const VkDeviceCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pDevice: *mut VkDevice,
) -> VkResult {
    // SAFETY: valid per the Vulkan specification.
    unsafe {
        let pd = physical_of(physicalDevice).clone();
        let ci = &*pCreateInfo;
        let extensions: Vec<String> = slice(ci.ppEnabledExtensionNames, ci.enabledExtensionCount).iter().map(|&p| cstr(p).to_string()).collect();
        let listed = device_extensions_of(&pd);
        if extensions.iter().any(|e| extension_version(&listed, e).is_none()) {
            return VK_ERROR_EXTENSION_NOT_PRESENT;
        }
        let families = pd.queue_families();
        for q in slice(ci.pQueueCreateInfos, ci.queueCreateInfoCount) {
            if families.get(q.queueFamilyIndex as usize).is_none_or(|f| q.queueCount > f.queueCount) {
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }
        let mut enabled = enabled_from(ci, extensions);
        if !features_available(&pd, ci, &enabled) {
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        enabled.memory_report = crate::debug_ext::MemoryReportSink::from_chain(ci.pNext);
        enabled.group_devices = find::<VkDeviceGroupDeviceCreateInfo>(ci.pNext).map_or(0, |g| g.physicalDeviceCount);
        let dev = Device::new(pd, enabled);
        // (The WebGPU device was lost and no other could be had: the physical device is lost.)
        if dev.adapter.device_lost().is_some() {
            return VK_ERROR_DEVICE_LOST;
        }
        let mut handles = lock(&dev.queues);
        for q in slice(ci.pQueueCreateInfos, ci.queueCreateInfoCount) {
            for index in 0..q.queueCount {
                let queue = Queue { device: dev.clone(), family: q.queueFamilyIndex, index, id: dev.next_id() };
                handles.push(Dispatchable::<Queue>::alloc(queue) as usize);
            }
        }
        drop(handles);
        put(pDevice, VkDevice(Dispatchable::<Arc<Device>>::alloc(dev)));
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyDevice(device: VkDevice, pAllocator: *const VkAllocationCallbacks) {
    if device.0.is_null() {
        return;
    }
    // SAFETY: a live device handle, destroyed once.
    unsafe {
        let dev = device_of(device).clone();
        dev.wait_idle();
        // (Deferred waits, `gpu::defer`: the device is destroyed by the call made again once the GPU is idle.)
        if gpu::defer_active() && gpu::defer_restarts() > 0 {
            return;
        }
        crate::shader_object::clear(&dev);
        dev.release_zero_sources();
        for q in std::mem::take(&mut *lock(&dev.queues)) {
            Dispatchable::<Queue>::free(q as *mut _);
        }
        drop(dev);
        Dispatchable::<Arc<Device>>::retire(device.0);
    }
}

fn find_queue(dev: &Device, family: u32, index: u32) -> Option<VkQueue> {
    lock(&dev.queues).iter().map(|&h| VkQueue(h as *mut _)).find(|&q| {
        // SAFETY: the handles in the device's list are live queues.
        let q = unsafe { queue_of(q) };
        q.family == family && q.index == index
    })
}

pub unsafe extern "system" fn vkGetDeviceQueue(device: VkDevice, queueFamilyIndex: u32, queueIndex: u32, pQueue: *mut VkQueue) {
    // SAFETY: valid handle and output.
    unsafe { put(pQueue, find_queue(device_of(device), queueFamilyIndex, queueIndex).unwrap_or(VkQueue(std::ptr::null_mut()))) }
}

pub unsafe extern "system" fn vkGetDeviceQueue2(device: VkDevice, pQueueInfo: *const VkDeviceQueueInfo2, pQueue: *mut VkQueue) {
    // SAFETY: valid handle, input and output.
    unsafe {
        let i = &*pQueueInfo;
        put(pQueue, find_queue(device_of(device), i.queueFamilyIndex, i.queueIndex).unwrap_or(VkQueue(std::ptr::null_mut())));
    }
}

pub unsafe extern "system" fn vkDeviceWaitIdle(device: VkDevice) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::WAIT_IDLE);
    // SAFETY: a live device handle.
    unsafe { device_of(device).wait_idle() }
}

pub unsafe extern "system" fn vkQueueWaitIdle(queue: VkQueue) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::WAIT_IDLE);
    // SAFETY: a live queue handle.
    unsafe { queue_of(queue).device.wait_idle() }
}

pub unsafe extern "system" fn vkQueueSubmit(queue: VkQueue, submitCount: u32, pSubmits: *const VkSubmitInfo, fence: VkFence) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::SUBMIT);
    // SAFETY: valid handles and arrays.
    unsafe {
        let q = queue_of(queue);
        let fence = if fence.0 == 0 { None } else { Some(Fence::arc_from_vk(fence)) };
        let submits = slice(pSubmits, submitCount);
        let mut batches = Vec::with_capacity(submits.len().max(1));
        for s in submits {
            let timeline = find::<VkTimelineSemaphoreSubmitInfo>(s.pNext);
            let wait_values = timeline.map_or(&[][..], |t| slice(t.pWaitSemaphoreValues, t.waitSemaphoreValueCount));
            let signal_values = timeline.map_or(&[][..], |t| slice(t.pSignalSemaphoreValues, t.signalSemaphoreValueCount));
            let waits = semaphores(s.pWaitSemaphores, s.waitSemaphoreCount, wait_values);
            let signals = semaphores(s.pSignalSemaphores, s.signalSemaphoreCount, signal_values);
            let buffers = slice(s.pCommandBuffers, s.commandBufferCount).iter().filter_map(|&c| cmd_of(c).recorded()).collect();
            batches.push(SubmitBatch { queue: q.id, waits, buffers, signals, fence: None, sparse: Vec::new() });
        }
        submit_batches(q, batches, fence)
    }
}

/// The semaphores of a submission with the values of the timeline ones (0 for the others).
///
/// # Safety
/// `handles` must point to `count` semaphore handles.
unsafe fn semaphores(handles: *const VkSemaphore, count: u32, values: &[u64]) -> Vec<(Arc<Semaphore>, u64)> {
    // SAFETY: per the contract above.
    unsafe { slice(handles, count).iter().enumerate().map(|(i, &h)| (Semaphore::arc_from_vk(h), values.get(i).copied().unwrap_or(0))).collect() }
}

/// `vkQueueBindSparse`. The memory bound to a sparse resource decides which of its blocks are resident and holds none of the
/// contents (see [`crate::sparse`]), so a binding is a submission that waits and signals.
pub unsafe extern "system" fn vkQueueBindSparse(queue: VkQueue, bindInfoCount: u32, pBindInfo: *const VkBindSparseInfo, fence: VkFence) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let q = queue_of(queue);
        let fence = if fence.0 == 0 { None } else { Some(Fence::arc_from_vk(fence)) };
        let mut batches = Vec::new();
        for info in slice(pBindInfo, bindInfoCount) {
            let timeline = find::<VkTimelineSemaphoreSubmitInfo>(info.pNext);
            let wait_values = timeline.map_or(&[][..], |t| slice(t.pWaitSemaphoreValues, t.waitSemaphoreValueCount));
            let signal_values = timeline.map_or(&[][..], |t| slice(t.pSignalSemaphoreValues, t.signalSemaphoreValueCount));
            let waits = semaphores(info.pWaitSemaphores, info.waitSemaphoreCount, wait_values);
            let signals = semaphores(info.pSignalSemaphores, info.signalSemaphoreCount, signal_values);
            let memory = |m: VkDeviceMemory| (m.0 != 0).then(|| DeviceMemory::arc_from_vk(m));
            let ranges = |binds: &[VkSparseMemoryBind]| -> Vec<RangeBind> {
                binds.iter().map(|b| RangeBind { resource_offset: b.resourceOffset, size: b.size, memory: memory(b.memory), memory_offset: b.memoryOffset }).collect()
            };
            let mut sparse = Vec::new();
            for b in slice(info.pBufferBinds, info.bufferBindCount) {
                sparse.push(SparseOp::Buffer(Buffer::arc_from_vk(b.buffer), ranges(slice(b.pBinds, b.bindCount))));
            }
            for b in slice(info.pImageOpaqueBinds, info.imageOpaqueBindCount) {
                sparse.push(SparseOp::ImageOpaque(Image::arc_from_vk(b.image), ranges(slice(b.pBinds, b.bindCount))));
            }
            for b in slice(info.pImageBinds, info.imageBindCount) {
                let blocks = slice(b.pBinds, b.bindCount)
                    .iter()
                    .map(|k| BlockBind { subresource: k.subresource, offset: k.offset, extent: k.extent, memory: memory(k.memory), memory_offset: k.memoryOffset })
                    .collect();
                sparse.push(SparseOp::ImageBlocks(Image::arc_from_vk(b.image), blocks));
            }
            batches.push(SubmitBatch { queue: q.id, waits, buffers: Vec::new(), signals, fence: None, sparse });
        }
        submit_batches(q, batches, fence)
    }
}

/// Submits `batches`; the fence signals with the last one (or with the queue when nothing was submitted).
pub(super) fn submit_batches(q: &Queue, mut batches: Vec<SubmitBatch>, fence: Option<Arc<Fence>>) -> VkResult {
    match batches.last_mut() {
        Some(last) => last.fence = fence,
        None => batches.push(SubmitBatch { queue: q.id, waits: Vec::new(), buffers: Vec::new(), signals: Vec::new(), fence, sparse: Vec::new() }),
    }
    q.device.submit(batches)
}

pub unsafe extern "system" fn vkCreateDebugUtilsMessengerEXT(
    instance: VkInstance,
    pCreateInfo: *const VkDebugUtilsMessengerCreateInfoEXT,
    pAllocator: *const VkAllocationCallbacks,
    pMessenger: *mut VkDebugUtilsMessengerEXT,
) -> VkResult {
    // SAFETY: a valid create info and output.
    unsafe {
        let ci = &*pCreateInfo;
        if ci.pfnUserCallback.is_none() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let m = UtilsMessenger::new(ci);
        instance_of(instance).utils.add(m.clone());
        put(pMessenger, m.into_vk());
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkDestroyDebugUtilsMessengerEXT(
    instance: VkInstance,
    messenger: VkDebugUtilsMessengerEXT,
    pAllocator: *const VkAllocationCallbacks,
) {
    // SAFETY: a handle made by vkCreateDebugUtilsMessengerEXT (null: nothing to destroy).
    unsafe {
        if messenger.0 != 0 {
            instance_of(instance).utils.remove(&UtilsMessenger::arc_from_vk(messenger));
            UtilsMessenger::destroy_vk(messenger);
        }
    }
}

pub unsafe extern "system" fn vkSubmitDebugUtilsMessageEXT(
    instance: VkInstance,
    messageSeverity: VkDebugUtilsMessageSeverityFlagBitsEXT,
    messageTypes: VkDebugUtilsMessageTypeFlagsEXT,
    pCallbackData: *const VkDebugUtilsMessengerCallbackDataEXT,
) {
    // SAFETY: a live instance and a valid structure.
    unsafe { instance_of(instance).utils.emit(messageSeverity, messageTypes, &*pCallbackData) }
}

pub unsafe extern "system" fn vkSetDebugUtilsObjectNameEXT(device: VkDevice, pNameInfo: *const VkDebugUtilsObjectNameInfoEXT) -> VkResult {
    // SAFETY: a live device and a valid structure.
    unsafe {
        let i = &*pNameInfo;
        device_of(device).names.set_name(i.objectType, i.objectHandle, cstr(i.pObjectName));
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkSetDebugUtilsObjectTagEXT(device: VkDevice, pTagInfo: *const VkDebugUtilsObjectTagInfoEXT) -> VkResult {
    // SAFETY: a live device and a valid structure with `tagSize` bytes at `pTag`.
    unsafe {
        let i = &*pTagInfo;
        let data = slice(i.pTag as *const u8, u32::try_from(i.tagSize).unwrap_or(u32::MAX));
        device_of(device).names.set_tag(i.objectType, i.objectHandle, i.tagName, data);
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkQueueBeginDebugUtilsLabelEXT(queue: VkQueue, pLabelInfo: *const VkDebugUtilsLabelEXT) {}

pub unsafe extern "system" fn vkQueueEndDebugUtilsLabelEXT(queue: VkQueue) {}

pub unsafe extern "system" fn vkQueueInsertDebugUtilsLabelEXT(queue: VkQueue, pLabelInfo: *const VkDebugUtilsLabelEXT) {}

pub unsafe extern "system" fn vkCmdBeginDebugUtilsLabelEXT(commandBuffer: VkCommandBuffer, pLabelInfo: *const VkDebugUtilsLabelEXT) {}

pub unsafe extern "system" fn vkCmdEndDebugUtilsLabelEXT(commandBuffer: VkCommandBuffer) {}

pub unsafe extern "system" fn vkCmdInsertDebugUtilsLabelEXT(commandBuffer: VkCommandBuffer, pLabelInfo: *const VkDebugUtilsLabelEXT) {}

/// The devices of a group share their memory, so a device reaches the memory of another in every way a peer can.
pub unsafe extern "system" fn vkGetDeviceGroupPeerMemoryFeatures(device: VkDevice, heapIndex: u32, localDeviceIndex: u32, remoteDeviceIndex: u32, pPeerMemoryFeatures: *mut VkPeerMemoryFeatureFlags) {
    // SAFETY: a live device handle and an output.
    unsafe {
        let n = device_of(device).enabled.group_size();
        // (A device is not its own peer.)
        let features = if localDeviceIndex >= n || remoteDeviceIndex >= n || localDeviceIndex == remoteDeviceIndex {
            0
        } else {
            VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT | VK_PEER_MEMORY_FEATURE_COPY_DST_BIT | VK_PEER_MEMORY_FEATURE_GENERIC_SRC_BIT | VK_PEER_MEMORY_FEATURE_GENERIC_DST_BIT
        };
        put(pPeerMemoryFeatures, features);
    }
}
