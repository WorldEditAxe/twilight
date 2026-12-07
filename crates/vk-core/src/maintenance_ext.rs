//! The implementation-side data of `VK_KHR_maintenance7` to `VK_KHR_maintenance10`: the layered implementations the
//! device runs on (`VkPhysicalDeviceLayeredApiPropertiesListKHR`) and the ids that describe them.

use vk_types::*;

use gpu::AdapterInfo;

/// One implementation the Vulkan device is layered on: the native API of the WebGPU adapter under it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LayeredApi {
    pub api: VkPhysicalDeviceLayeredApiKHR,
    pub vendor_id: u32,
    pub device_id: u32,
    pub name: String,
}

/// The PCI vendor id of a WebGPU adapter's vendor name (Dawn's `gpu_info` names), 0 for a vendor it has no id for.
pub fn vendor_id(vendor: &str) -> u32 {
    match vendor.trim().to_ascii_lowercase().as_str() {
        "amd" | "ati" => 0x1002,
        "apple" => 0x106b,
        "arm" => 0x13b5,
        "google" => 0x1ae0,
        "img" | "imagination" => 0x1010,
        "intel" => 0x8086,
        "mesa" => 0x10005,
        "microsoft" => 0x1414,
        "nvidia" => 0x10de,
        "qualcomm" => 0x5143,
        "samsung" => 0x144d,
        "huawei" => 0x19e5,
        _ => 0,
    }
}

/// The device id a WebGPU adapter's `device` member holds when it is a number (`0x2684` or `2684` in hex), else 0.
pub fn device_id(device: &str) -> u32 {
    let d = device.trim();
    let d = d.strip_prefix("0x").or_else(|| d.strip_prefix("0X")).unwrap_or(d);
    u32::from_str_radix(d, 16).unwrap_or(0)
}

/// The implementations under the device: the native API the adapter's backend is. A backend that is not a native API
/// (a browser's WebGPU, the null backend) says nothing about what is under it: the list is empty then.
pub fn layered_apis(info: &AdapterInfo) -> Vec<LayeredApi> {
    let api = match info.backend.to_ascii_lowercase().as_str() {
        "vulkan" => VK_PHYSICAL_DEVICE_LAYERED_API_VULKAN_KHR,
        "d3d12" => VK_PHYSICAL_DEVICE_LAYERED_API_D3D12_KHR,
        "metal" => VK_PHYSICAL_DEVICE_LAYERED_API_METAL_KHR,
        "opengl" => VK_PHYSICAL_DEVICE_LAYERED_API_OPENGL_KHR,
        "opengles" => VK_PHYSICAL_DEVICE_LAYERED_API_OPENGLES_KHR,
        _ => return Vec::new(),
    };
    vec![LayeredApi { api, vendor_id: vendor_id(&info.vendor), device_id: device_id(&info.device), name: info.gpu_name() }]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(backend: &str, vendor: &str, device: &str) -> AdapterInfo {
        AdapterInfo { backend: backend.into(), vendor: vendor.into(), device: device.into(), ..AdapterInfo::default() }
    }

    #[test]
    fn the_native_backends_are_layered_apis() {
        let l = layered_apis(&info("vulkan", "nvidia", "0x2684"));
        assert_eq!(l.len(), 1);
        assert_eq!((l[0].api, l[0].vendor_id, l[0].device_id), (VK_PHYSICAL_DEVICE_LAYERED_API_VULKAN_KHR, 0x10de, 0x2684));
        assert_eq!(layered_apis(&info("Metal", "apple", ""))[0].api, VK_PHYSICAL_DEVICE_LAYERED_API_METAL_KHR);
        assert_eq!(layered_apis(&info("d3d12", "intel", "8086"))[0].device_id, 0x8086);
    }

    #[test]
    fn other_backends_are_not() {
        assert!(layered_apis(&info("webgpu", "nvidia", "")).is_empty());
        assert!(layered_apis(&info("null", "", "")).is_empty());
    }

    #[test]
    fn unknown_ids_are_zero() {
        assert_eq!(vendor_id("somebody"), 0);
        assert_eq!(device_id("RTX"), 0);
        assert_eq!(device_id(""), 0);
    }
}
