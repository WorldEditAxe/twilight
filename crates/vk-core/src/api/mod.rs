//! The C entry points: one `pub unsafe extern "system" fn vkFoo` per Vulkan command, with exactly the C signature.
//! `vk-api` re-exports them under their C names (its generated shims forward here; commands not implemented here
//! are stubs there). Aliases (`vkFooKHR`) are not repeated: the shim of an alias calls the core command.
//!
//! The functions validate what a missing validation layer would not (null handles are the caller's bug, as in
//! any driver) and translate between the C structures and the engine objects.
#![allow(non_snake_case, unused_variables, clippy::missing_safety_doc, clippy::too_many_arguments)]

use std::sync::Arc;

use vk_types::*;

use crate::command::CommandBuffer;
use crate::device::{Device, Queue};
use crate::handle::Dispatchable;
use crate::instance::{Instance, PhysicalDevice};

mod address_commands;
mod bda;
mod datagraph;
mod commands;
mod cooperative_vector;
mod debug_ext;
mod descriptor_buffer;
mod descriptor_heap;
mod descriptors;
mod device;
mod display;
mod dgc;
mod dgc_nv;
mod features;
mod instance;
mod maintenance_ext;
mod memory;
mod misc_ext;
mod objects;
mod memory_decompression;
mod perf_query;
mod pipeline_ext;
mod pipelines;
mod shader_object;
mod surface;
mod sync;
mod tensor;
mod v13;
mod v14;
mod vendor_ext;
mod xfb;

pub use address_commands::*;
pub use bda::*;
pub use datagraph::*;
pub use commands::*;
pub use cooperative_vector::*;
pub use debug_ext::*;
pub use descriptor_buffer::*;
pub use descriptor_heap::*;
pub use descriptors::*;
pub use device::*;
pub use display::*;
pub use dgc::*;
pub use dgc_nv::*;
pub use instance::*;
pub use memory::*;
pub use misc_ext::*;
pub use objects::*;
pub use memory_decompression::*;
pub use perf_query::*;
pub use pipeline_ext::*;
pub use pipelines::*;
pub use shader_object::*;
pub use surface::*;
pub use sync::*;
pub use tensor::*;
pub use v13::*;
pub use v14::*;
pub use vendor_ext::*;
pub use xfb::*;

/// Leaves the function with the `VkResult` of a failed step.
macro_rules! tri {
    ($e:expr) => {
        match $e {
            Ok(v) => v,
            Err(e) => return e,
        }
    };
}
pub(crate) use tri;

/// # Safety
/// `h` must be a live `VkInstance`.
pub(crate) unsafe fn instance_of<'a>(h: VkInstance) -> &'a Arc<Instance> {
    // SAFETY: per the contract above.
    unsafe { Dispatchable::<Arc<Instance>>::get(h.0) }
}

/// # Safety
/// `h` must be a live `VkPhysicalDevice`.
pub(crate) unsafe fn physical_of<'a>(h: VkPhysicalDevice) -> &'a Arc<PhysicalDevice> {
    // SAFETY: per the contract above.
    unsafe { Dispatchable::<Arc<PhysicalDevice>>::get(h.0) }
}

/// # Safety
/// `h` must be a live `VkDevice`.
pub(crate) unsafe fn device_of<'a>(h: VkDevice) -> &'a Arc<Device> {
    // SAFETY: per the contract above.
    unsafe { Dispatchable::<Arc<Device>>::get(h.0) }
}

/// Whether the device has `extension` enabled (`vkGetDeviceProcAddr` returns the commands of an extension only then).
///
/// # Safety
/// `h` must be a live `VkDevice`.
pub unsafe fn device_has_extension(h: VkDevice, extension: &str) -> bool {
    // SAFETY: per the contract above.
    unsafe { device_of(h) }.enabled.has_extension(extension)
}

/// # Safety
/// `h` must be a live `VkQueue`.
pub(crate) unsafe fn queue_of<'a>(h: VkQueue) -> &'a Queue {
    // SAFETY: per the contract above.
    unsafe { Dispatchable::<Queue>::get(h.0) }
}

/// # Safety
/// `h` must be a live `VkCommandBuffer`.
pub(crate) unsafe fn cmd_of<'a>(h: VkCommandBuffer) -> &'a CommandBuffer {
    // SAFETY: per the contract above.
    unsafe { Dispatchable::<CommandBuffer>::get(h.0) }
}

/// Writes `value` to `*out`.
///
/// # Safety
/// `out` must be valid for writes.
pub(crate) unsafe fn put<T>(out: *mut T, value: T) {
    // SAFETY: per the contract above.
    unsafe { out.write(value) }
}

#[cfg(test)]
mod tests;
