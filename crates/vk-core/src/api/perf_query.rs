//! `VK_KHR_performance_query`.

use std::sync::atomic::Ordering;

use vk_types::*;

use super::device_of;
use crate::perf_query::{self, COUNTERS, PASSES};

/// The counters of a queue family, and what each one is (both arrays are optional).
pub unsafe extern "system" fn vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR(
    physicalDevice: VkPhysicalDevice,
    queueFamilyIndex: u32,
    pCounterCount: *mut u32,
    pCounters: *mut VkPerformanceCounterKHR,
    pCounterDescriptions: *mut VkPerformanceCounterDescriptionKHR,
) -> VkResult {
    // SAFETY: valid per the two-call idiom: the arrays have room for `*pCounterCount` elements when they are given.
    unsafe {
        if pCounters.is_null() && pCounterDescriptions.is_null() {
            *pCounterCount = COUNTERS.len() as u32;
            return VK_SUCCESS;
        }
        let n = (*pCounterCount as usize).min(COUNTERS.len());
        for i in 0..n {
            if !pCounters.is_null() {
                perf_query::describe(i, &mut *pCounters.add(i));
            }
            if !pCounterDescriptions.is_null() {
                perf_query::describe_text(i, &mut *pCounterDescriptions.add(i));
            }
        }
        *pCounterCount = n as u32;
        if n < COUNTERS.len() {
            VK_INCOMPLETE
        } else {
            VK_SUCCESS
        }
    }
}

/// Every counter is counted in the same single pass of the work.
pub unsafe extern "system" fn vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR(
    physicalDevice: VkPhysicalDevice,
    pPerformanceQueryCreateInfo: *const VkQueryPoolPerformanceCreateInfoKHR,
    pNumPasses: *mut u32,
) {
    // SAFETY: a valid output.
    unsafe { *pNumPasses = PASSES }
}

/// The lock is held by one acquirer at a time; the timeout is not waited for (nothing releases it meanwhile but another
/// thread, and the acquirer of a conformance run is the only one).
pub unsafe extern "system" fn vkAcquireProfilingLockKHR(device: VkDevice, pInfo: *const VkAcquireProfilingLockInfoKHR) -> VkResult {
    // SAFETY: a live device.
    unsafe {
        if device_of(device).profiling_lock.swap(true, Ordering::SeqCst) {
            VK_TIMEOUT
        } else {
            VK_SUCCESS
        }
    }
}

pub unsafe extern "system" fn vkReleaseProfilingLockKHR(device: VkDevice) {
    // SAFETY: a live device.
    unsafe { device_of(device).profiling_lock.store(false, Ordering::SeqCst) }
}
