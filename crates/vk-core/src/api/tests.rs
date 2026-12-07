//! Tests of the C entry points through the engine (see vk-api for the exported symbols).

use std::sync::Arc;

use gpu::testing::NullAdapter;
use gpu::SharedAdapter;

use super::*;
use crate::handle::Dispatchable;
use crate::instance::{Instance, API_VERSION};

fn instance_of_group(size: usize) -> VkInstance {
    let adapter: SharedAdapter = Arc::new(NullAdapter::default());
    let instance = Instance::new("t".into(), API_VERSION, vec![], Some(adapter)).with_group_size(size);
    VkInstance(Dispatchable::<Arc<Instance>>::alloc(Arc::new(instance)))
}

fn groups(instance: VkInstance) -> Vec<VkPhysicalDeviceGroupProperties> {
    let mut count = 0u32;
    // SAFETY: a live instance and the two-call idiom.
    unsafe {
        assert_eq!(vkEnumeratePhysicalDeviceGroups(instance, &mut count, std::ptr::null_mut()), VK_SUCCESS);
        let mut out: Vec<VkPhysicalDeviceGroupProperties> = vec![core::mem::zeroed(); count as usize];
        assert_eq!(vkEnumeratePhysicalDeviceGroups(instance, &mut count, out.as_mut_ptr()), VK_SUCCESS);
        out
    }
}

#[test]
fn every_physical_device_is_a_group_of_its_own_by_default() {
    let instance = instance_of_group(1);
    let g = groups(instance);
    assert_eq!(g.len(), 1);
    assert_eq!((g[0].physicalDeviceCount, g[0].subsetAllocation), (1, 0));
}

#[test]
fn the_physical_devices_of_a_larger_group_are_one_group_that_allocates_on_a_subset() {
    let instance = instance_of_group(2);
    let g = groups(instance);
    assert_eq!(g.len(), 1);
    assert_eq!((g[0].physicalDeviceCount, g[0].subsetAllocation), (2, 1));
    // SAFETY: a live instance.
    let devices = unsafe { instance_of(instance).physical_devices() };
    assert_eq!(&g[0].physicalDevices[..2], &devices[..]);
    assert!(g[0].physicalDevices[2].0.is_null());
}

#[test]
fn peers_of_a_group_copy_and_a_device_is_not_its_own_peer() {
    let (dev, _) = crate::testutil::test_device_null();
    let mut enabled = dev.enabled.clone();
    enabled.group_devices = 2;
    let grouped = Device::new(dev.physical.clone(), enabled);
    let handle = VkDevice(Dispatchable::<Arc<Device>>::alloc(grouped));
    let features = |local, remote| {
        let mut f = 0;
        // SAFETY: a live device and an output.
        unsafe { vkGetDeviceGroupPeerMemoryFeatures(handle, 0, local, remote, &mut f) };
        f
    };
    let all = VK_PEER_MEMORY_FEATURE_COPY_SRC_BIT | VK_PEER_MEMORY_FEATURE_COPY_DST_BIT | VK_PEER_MEMORY_FEATURE_GENERIC_SRC_BIT | VK_PEER_MEMORY_FEATURE_GENERIC_DST_BIT;
    assert_eq!(features(0, 1), all);
    assert_eq!(features(1, 0), all);
    assert_eq!(features(0, 0), 0);
    assert_eq!(features(0, 2), 0);
}
