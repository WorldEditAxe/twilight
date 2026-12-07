//! Fences, semaphores and events.

use std::time::Duration;

use crate::clock::Instant;

use gpu::WaitResult;
use vk_types::*;

use super::{device_of, put};
use crate::sync::{Event, Fence, Semaphore};
use crate::util::{find, slice};

/// The point in time a timeout in nanoseconds expires (`None`: never).
fn deadline(timeout_ns: u64) -> Option<Instant> {
    if timeout_ns == u64::MAX {
        None
    } else {
        Instant::now().checked_add(Duration::from_nanos(timeout_ns))
    }
}

fn remaining_ns(deadline: Option<Instant>) -> u64 {
    match deadline {
        None => u64::MAX,
        Some(d) => d.saturating_duration_since(Instant::now()).as_nanos().min(u64::MAX as u128 - 1) as u64,
    }
}

pub unsafe extern "system" fn vkCreateFence(
    device: VkDevice,
    pCreateInfo: *const VkFenceCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pFence: *mut VkFence,
) -> VkResult {
    // SAFETY: valid handles.
    unsafe {
        put(pFence, Fence::new((*pCreateInfo).flags & VK_FENCE_CREATE_SIGNALED_BIT != 0).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyFence(device: VkDevice, fence: VkFence, pAllocator: *const VkAllocationCallbacks) {
    if fence.0 == 0 {
        return;
    }
    // SAFETY: a handle made by vkCreateFence.
    unsafe {
        Fence::from_vk(fence).release(&device_of(device).adapter);
        Fence::destroy_vk(fence);
    }
}

pub unsafe extern "system" fn vkResetFences(device: VkDevice, fenceCount: u32, pFences: *const VkFence) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::RESET_FENCES);
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        for &f in slice(pFences, fenceCount) {
            Fence::from_vk(f).reset(&dev.adapter);
        }
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkGetFenceStatus(device: VkDevice, fence: VkFence) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::FENCE_STATUS);
    // SAFETY: valid handles.
    unsafe {
        let dev = device_of(device);
        if dev.lost() {
            return VK_ERROR_DEVICE_LOST;
        }
        if Fence::from_vk(fence).status(&dev.adapter) {
            dev.sync_gpu_writes();
            VK_SUCCESS
        } else {
            VK_NOT_READY
        }
    }
}

pub unsafe extern "system" fn vkWaitForFences(
    device: VkDevice,
    fenceCount: u32,
    pFences: *const VkFence,
    waitAll: VkBool32,
    timeout: u64,
) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::WAIT_FENCES);
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        // (A device known to be lost answers so whatever its fences are, as the other calls that can report the loss do. A shader
        // abort found only by looking at the fault buffer is not known yet: the wait for its submission completes, with its writes.)
        if dev.lost_known() {
            return lost(dev);
        }
        let fences = slice(pFences, fenceCount);
        let until = deadline(timeout);
        let r = if waitAll != 0 {
            let mut r = VK_SUCCESS;
            for &f in fences {
                // A fence that was not submitted yet may be armed by another thread: poll in short steps.
                loop {
                    match Fence::from_vk(f).wait(&dev.adapter, remaining_ns(until).min(1_000_000)) {
                        WaitResult::Completed => break,
                        WaitResult::Lost => return lost(dev),
                        // (Deferred waits, `gpu::defer`: the caller awaits the fence's future and calls again.)
                        WaitResult::WouldBlock if gpu::defer_active() => return VK_NOT_READY,
                        _ if remaining_ns(until) == 0 => {
                            r = VK_TIMEOUT;
                            break;
                        }
                        _ => crate::clock::sleep(Duration::from_micros(50)),
                    }
                }
                if r != VK_SUCCESS {
                    break;
                }
            }
            r
        } else {
            loop {
                let mut done = fences.is_empty();
                for &f in fences {
                    match Fence::from_vk(f).wait(&dev.adapter, 0) {
                        WaitResult::Completed => done = true,
                        WaitResult::Lost => return lost(dev),
                        _ => {}
                    }
                }
                if done {
                    break VK_SUCCESS;
                }
                if remaining_ns(until) == 0 {
                    break VK_TIMEOUT;
                }
                // (Deferred waits, `gpu::defer`: the caller awaits the first of the fences' futures and calls again.)
                if gpu::defer_active() {
                    let before = gpu::defer_restarts();
                    for &f in fences {
                        Fence::from_vk(f).wait(&dev.adapter, 1);
                    }
                    if gpu::defer_restarts() != before {
                        return VK_NOT_READY;
                    }
                }
                crate::clock::sleep(Duration::from_micros(50));
            }
        };
        if r == VK_SUCCESS {
            dev.sync_gpu_writes();
        }
        r
    }
}

pub unsafe extern "system" fn vkCreateSemaphore(
    device: VkDevice,
    pCreateInfo: *const VkSemaphoreCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pSemaphore: *mut VkSemaphore,
) -> VkResult {
    // SAFETY: valid handles and chain.
    unsafe {
        let (timeline, initial) = match find::<VkSemaphoreTypeCreateInfo>((*pCreateInfo).pNext) {
            Some(t) => (t.semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE, t.initialValue),
            None => (false, 0),
        };
        put(pSemaphore, Semaphore::new(timeline, initial).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroySemaphore(device: VkDevice, semaphore: VkSemaphore, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateSemaphore.
    unsafe { Semaphore::destroy_vk(semaphore) }
}

pub unsafe extern "system" fn vkGetSemaphoreCounterValue(device: VkDevice, semaphore: VkSemaphore, pValue: *mut u64) -> VkResult {
    // SAFETY: valid handles and output.
    unsafe {
        if device_of(device).lost_known() {
            return VK_ERROR_DEVICE_LOST;
        }
        put(pValue, Semaphore::from_vk(semaphore).value());
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkWaitSemaphores(device: VkDevice, pWaitInfo: *const VkSemaphoreWaitInfo, timeout: u64) -> VkResult {
    let _t = crate::apitime::time(crate::apitime::WAIT_SEMAPHORES);
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        let info = &*pWaitInfo;
        let sems = slice(info.pSemaphores, info.semaphoreCount);
        let values = slice(info.pValues, info.semaphoreCount);
        let any = info.flags & VK_SEMAPHORE_WAIT_ANY_BIT != 0;
        let until = deadline(timeout);
        loop {
            // (A device known to be lost answers so even for values that were reached, as the other waits do.)
            if dev.lost_known() {
                return VK_ERROR_DEVICE_LOST;
            }
            let ready = |i: usize| Semaphore::from_vk(sems[i]).ready(values[i]);
            let done = if any { (0..sems.len()).any(ready) } else { (0..sems.len()).all(ready) };
            if done || sems.is_empty() {
                dev.sync_gpu_writes();
                return VK_SUCCESS;
            }
            if dev.lost() {
                return VK_ERROR_DEVICE_LOST;
            }
            // (Deferred waits, `gpu::defer`: the look at the fault buffer above has to wait; the call is made again.)
            if gpu::defer_active() && gpu::defer_restarts() > 0 {
                return VK_NOT_READY;
            }
            if remaining_ns(until) == 0 {
                return VK_TIMEOUT;
            }
            crate::clock::sleep(Duration::from_micros(50));
        }
    }
}

pub unsafe extern "system" fn vkSignalSemaphore(device: VkDevice, pSignalInfo: *const VkSemaphoreSignalInfo) -> VkResult {
    // SAFETY: valid handles.
    unsafe {
        let i = &*pSignalInfo;
        Semaphore::from_vk(i.semaphore).signal(i.value);
        // Batches parked on this semaphore can run now.
        device_of(device).run_parked()
    }
}

pub unsafe extern "system" fn vkCreateEvent(
    device: VkDevice,
    pCreateInfo: *const VkEventCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pEvent: *mut VkEvent,
) -> VkResult {
    // SAFETY: valid output.
    unsafe { put(pEvent, Event::new().into_vk()) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkDestroyEvent(device: VkDevice, event: VkEvent, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateEvent.
    unsafe { Event::destroy_vk(event) }
}

pub unsafe extern "system" fn vkGetEventStatus(device: VkDevice, event: VkEvent) -> VkResult {
    // SAFETY: live handles.
    if unsafe { device_of(device).lost_known() } {
        return VK_ERROR_DEVICE_LOST;
    }
    // SAFETY: a live event handle.
    if unsafe { Event::from_vk(event).is_set() } {
        VK_EVENT_SET
    } else {
        VK_EVENT_RESET
    }
}

pub unsafe extern "system" fn vkSetEvent(device: VkDevice, event: VkEvent) -> VkResult {
    // SAFETY: a live event handle.
    unsafe { Event::from_vk(event).set.store(true, std::sync::atomic::Ordering::SeqCst) };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkResetEvent(device: VkDevice, event: VkEvent) -> VkResult {
    // SAFETY: a live event handle.
    unsafe { Event::from_vk(event).set.store(false, std::sync::atomic::Ordering::SeqCst) };
    VK_SUCCESS
}

/// The result of a wait that found the device lost (with the reason, for whoever debugs a driver problem).
fn lost(dev: &crate::device::Device) -> VkResult {
    crate::util::diag(&format!("{}", crate::misc_ext::fault_description(dev).unwrap_or_else(|| "device lost".into())));
    VK_ERROR_DEVICE_LOST
}
