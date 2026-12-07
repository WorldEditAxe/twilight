//! The guest's adapter: the page's WebGPU (`navigator.gpu`), reached in this process through `libwebgpu.so.1` of
//! webgpu-browser and the `/dev/webgpu` device (gpu-dawn's `browser` feature). There is no GPU process and no Dawn here:
//! the host's browser and GPU answer for themselves, and the limits and features the engine advertises are the ones the
//! browser's adapter has.

use std::sync::Arc;

use gpu::SharedAdapter;
use gpu_dawn::{DawnAdapter, DawnOptions};

pub(crate) fn install() {
    vk_core::adapter::set_adapter_provider(vk_core::adapter::shared(open));
    // (The browser's WebGPU has no `allow_unsafe_apis`: the shaders keep to WGSL's uniformity analysis.)
    vk_core::adapter::set_uniformity_opt_out(false);
}

fn open() -> Option<SharedAdapter> {
    match DawnAdapter::new(&DawnOptions::default()) {
        Ok(a) => Some(Arc::new(a) as SharedAdapter),
        Err(e) => {
            eprintln!("twilight vulkan: no WebGPU adapter: {e}");
            None
        }
    }
}
