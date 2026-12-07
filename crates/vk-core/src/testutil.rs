//! Devices over `gpu::testing::NullAdapter` for unit tests.

use std::sync::Arc;

use gpu::testing::NullAdapter;
use gpu::SharedAdapter;
use vk_types::*;

use crate::device::{Device, Enabled};
use crate::instance::{Instance, PhysicalDevice, API_VERSION};

/// A device over a fresh null adapter, with the adapter for inspecting what was submitted.
pub fn test_device_null() -> (Arc<Device>, Arc<NullAdapter>) {
    test_device_with(&[])
}

/// [`test_device_null`] with the device features `features` (names, as [`crate::features`] has them) enabled.
pub fn test_device_with(features: &[&'static str]) -> (Arc<Device>, Arc<NullAdapter>) {
    test_device_extended(features, &[])
}

/// [`test_device_with`] with the device extensions `extensions` enabled too.
pub fn test_device_extended(features: &[&'static str], extensions: &[&str]) -> (Arc<Device>, Arc<NullAdapter>) {
    test_device_on(NullAdapter::default(), features, extensions)
}

/// [`test_device_extended`] over `null` (an adapter with WebGPU features: [`NullAdapter::with_features`]).
pub fn test_device_on(null: NullAdapter, features: &[&'static str], extensions: &[&str]) -> (Arc<Device>, Arc<NullAdapter>) {
    let null = Arc::new(null);
    let adapter: SharedAdapter = null.clone();
    let instance = Arc::new(Instance::new("test".into(), API_VERSION, Vec::new(), Some(adapter.clone())));
    let physical = Arc::new(PhysicalDevice::new(instance, adapter));
    let enabled = Enabled {
        timeline_semaphore: true,
        host_query_reset: true,
        features: features.iter().copied().collect(),
        extensions: extensions.iter().map(|e| e.to_string()).collect(),
        ..Enabled::default()
    };
    let dev = Device::new(physical, enabled);
    // (Tests look at the passes of a submission: one held up by the tests running beside it must not see a timed submit.)
    crate::util::lock(&dev.stream).set_timed_submits(false);
    (dev, null)
}

pub fn test_device() -> Arc<Device> {
    test_device_null().0
}

#[allow(dead_code)]
fn _types(_: VkResult) {}
