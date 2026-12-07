//! `VK_LAYER_TWILIGHT_inline_guard`: a Vulkan layer between Dawn and the driver that patches the SPIR-V of
//! `vkCreateShaderModule` with [`spirv::guard`] (explosive call graphs get `DontInline`). Everything else passes
//! through.
//!
//! `gpu_dawn::env::enable_inline_guard` loads it (`libtwilight_vklayer.so` next to the program or library) by
//! writing a manifest for it and naming it in `VK_INSTANCE_LAYERS` before Dawn creates its instance. Dawn uses one instance and one device per
//! process, so the next-layer entry points are process globals.

pub mod spirv;

use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicUsize, Ordering};

type PfnVoid = Option<unsafe extern "system" fn()>;
type PfnGetInstanceProcAddr = unsafe extern "system" fn(instance: *mut c_void, name: *const c_char) -> PfnVoid;
type PfnGetDeviceProcAddr = unsafe extern "system" fn(device: *mut c_void, name: *const c_char) -> PfnVoid;
type PfnCreateInstance = unsafe extern "system" fn(info: *const BaseIn, alloc: *const c_void, out: *mut *mut c_void) -> i32;
type PfnCreateDevice =
    unsafe extern "system" fn(physical: *mut c_void, info: *const BaseIn, alloc: *const c_void, out: *mut *mut c_void) -> i32;
type PfnCreateShaderModule =
    unsafe extern "system" fn(device: *mut c_void, info: *const ShaderModuleCreateInfo, alloc: *const c_void, out: *mut u64) -> i32;

const VK_ERROR_INITIALIZATION_FAILED: i32 = -3;
const STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO: i32 = 47;
const STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO: i32 = 48;
const LAYER_LINK_INFO: i32 = 0;

/// `VkBaseInStructure`.
#[repr(C)]
struct BaseIn {
    s_type: i32,
    p_next: *const BaseIn,
}

/// `VkLayerInstanceLink`.
#[repr(C)]
struct InstanceLink {
    next: *mut InstanceLink,
    next_get_instance_proc_addr: PfnGetInstanceProcAddr,
    next_get_physical_device_proc_addr: PfnVoid,
}

/// `VkLayerDeviceLink`.
#[repr(C)]
struct DeviceLink {
    next: *mut DeviceLink,
    next_get_instance_proc_addr: PfnGetInstanceProcAddr,
    next_get_device_proc_addr: PfnGetDeviceProcAddr,
}

/// `VkLayerInstanceCreateInfo` / `VkLayerDeviceCreateInfo` (the union's pointer member only).
#[repr(C)]
struct LayerCreateInfo<L> {
    s_type: i32,
    p_next: *const BaseIn,
    function: i32,
    layer_info: *mut L,
}

/// `VkShaderModuleCreateInfo`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ShaderModuleCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    code: *const u32,
}

/// `VkNegotiateLayerInterface`.
#[repr(C)]
pub struct NegotiateLayerInterface {
    s_type: i32,
    p_next: *mut c_void,
    loader_layer_interface_version: u32,
    get_instance_proc_addr: Option<PfnGetInstanceProcAddr>,
    get_device_proc_addr: Option<PfnGetDeviceProcAddr>,
    get_physical_device_proc_addr: PfnVoid,
}

static NEXT_INSTANCE: AtomicUsize = AtomicUsize::new(0);
static NEXT_DEVICE: AtomicUsize = AtomicUsize::new(0);
static NEXT_CREATE_SHADER_MODULE: AtomicUsize = AtomicUsize::new(0);

fn next_instance() -> Option<PfnGetInstanceProcAddr> {
    let p = NEXT_INSTANCE.load(Ordering::Acquire);
    // SAFETY: only ever stored from a `PfnGetInstanceProcAddr`.
    (p != 0).then(|| unsafe { std::mem::transmute::<usize, PfnGetInstanceProcAddr>(p) })
}

fn next_device() -> Option<PfnGetDeviceProcAddr> {
    let p = NEXT_DEVICE.load(Ordering::Acquire);
    // SAFETY: only ever stored from a `PfnGetDeviceProcAddr`.
    (p != 0).then(|| unsafe { std::mem::transmute::<usize, PfnGetDeviceProcAddr>(p) })
}

/// The loader's link entry of a create info chain.
///
/// # Safety
/// `info` is a valid Vulkan structure chain.
unsafe fn find_link<L>(info: *const BaseIn, s_type: i32) -> *mut LayerCreateInfo<L> {
    // SAFETY: the caller passes a valid chain; every element starts with a `VkBaseInStructure`.
    let mut p = unsafe { (*info).p_next };
    while !p.is_null() {
        let l = p as *mut LayerCreateInfo<L>;
        // SAFETY: `p` is a chain element; the loader's element has the `LayerCreateInfo` layout.
        if unsafe { (*l).s_type == s_type && (*l).function == LAYER_LINK_INFO } {
            return l;
        }
        // SAFETY: as above.
        p = unsafe { (*p).p_next };
    }
    std::ptr::null_mut()
}

unsafe extern "system" fn create_instance(info: *const BaseIn, alloc: *const c_void, out: *mut *mut c_void) -> i32 {
    // SAFETY: the loader passes a valid create info whose chain holds this layer's link.
    unsafe {
        let link = find_link::<InstanceLink>(info, STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO);
        if link.is_null() || (*link).layer_info.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let gipa = (*(*link).layer_info).next_get_instance_proc_addr;
        NEXT_INSTANCE.store(gipa as usize, Ordering::Release);
        let Some(create) = gipa(std::ptr::null_mut(), c"vkCreateInstance".as_ptr()) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        (*link).layer_info = (*(*link).layer_info).next;
        let create: PfnCreateInstance = std::mem::transmute(create);
        create(info, alloc, out)
    }
}

unsafe extern "system" fn create_device(physical: *mut c_void, info: *const BaseIn, alloc: *const c_void, out: *mut *mut c_void) -> i32 {
    // SAFETY: the loader passes a valid create info whose chain holds this layer's link.
    unsafe {
        let link = find_link::<DeviceLink>(info, STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO);
        if link.is_null() || (*link).layer_info.is_null() {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        let gipa = (*(*link).layer_info).next_get_instance_proc_addr;
        let gdpa = (*(*link).layer_info).next_get_device_proc_addr;
        let Some(create) = gipa(std::ptr::null_mut(), c"vkCreateDevice".as_ptr()) else {
            return VK_ERROR_INITIALIZATION_FAILED;
        };
        (*link).layer_info = (*(*link).layer_info).next;
        let create: PfnCreateDevice = std::mem::transmute(create);
        let r = create(physical, info, alloc, out);
        if r == 0 {
            NEXT_DEVICE.store(gdpa as usize, Ordering::Release);
            if let Some(f) = gdpa(*out, c"vkCreateShaderModule".as_ptr()) {
                NEXT_CREATE_SHADER_MODULE.store(f as usize, Ordering::Release);
            }
        }
        r
    }
}

unsafe extern "system" fn create_shader_module(
    device: *mut c_void,
    info: *const ShaderModuleCreateInfo,
    alloc: *const c_void,
    out: *mut u64,
) -> i32 {
    let p = NEXT_CREATE_SHADER_MODULE.load(Ordering::Acquire);
    if p == 0 {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: stored from the next layer's `vkCreateShaderModule`.
    let next: PfnCreateShaderModule = unsafe { std::mem::transmute(p) };
    // SAFETY: the application passes a valid create info whose code is `code_size` bytes.
    let words = unsafe {
        let i = &*info;
        if i.code.is_null() || i.code_size < 20 {
            return next(device, info, alloc, out);
        }
        std::slice::from_raw_parts(i.code, i.code_size / 4)
    };
    match spirv::guard(words) {
        None => {
            // SAFETY: forwarding the caller's arguments.
            unsafe { next(device, info, alloc, out) }
        }
        Some(patched) => {
            // SAFETY: as above, with the code replaced by `patched` (same size), alive during the call.
            unsafe {
                let mut i = *info;
                i.code = patched.as_ptr();
                next(device, &i, alloc, out)
            }
        }
    }
}

fn name_is(name: *const c_char, what: &CStr) -> bool {
    // SAFETY: the loader passes a NUL-terminated name.
    !name.is_null() && unsafe { CStr::from_ptr(name) } == what
}

unsafe extern "system" fn get_device_proc_addr(device: *mut c_void, name: *const c_char) -> PfnVoid {
    if name_is(name, c"vkGetDeviceProcAddr") {
        // SAFETY: same ABI, transmuted to the generic pointer type as the loader expects.
        return unsafe { std::mem::transmute::<PfnGetDeviceProcAddr, PfnVoid>(get_device_proc_addr) };
    }
    if name_is(name, c"vkCreateShaderModule") {
        // SAFETY: as above.
        return unsafe { std::mem::transmute::<PfnCreateShaderModule, PfnVoid>(create_shader_module) };
    }
    // SAFETY: forwarding to the next layer.
    next_device().and_then(|f| unsafe { f(device, name) })
}

unsafe extern "system" fn get_instance_proc_addr(instance: *mut c_void, name: *const c_char) -> PfnVoid {
    // SAFETY: the transmutes keep the ABI (to the generic pointer type the loader expects); the next layer's
    // entry point is called with the loader's own arguments.
    unsafe {
        if name_is(name, c"vkGetInstanceProcAddr") {
            return std::mem::transmute::<PfnGetInstanceProcAddr, PfnVoid>(get_instance_proc_addr);
        }
        if name_is(name, c"vkGetDeviceProcAddr") {
            return std::mem::transmute::<PfnGetDeviceProcAddr, PfnVoid>(get_device_proc_addr);
        }
        if name_is(name, c"vkCreateInstance") {
            return std::mem::transmute::<PfnCreateInstance, PfnVoid>(create_instance);
        }
        if name_is(name, c"vkCreateDevice") {
            return std::mem::transmute::<PfnCreateDevice, PfnVoid>(create_device);
        }
        if name_is(name, c"vkCreateShaderModule") {
            return std::mem::transmute::<PfnCreateShaderModule, PfnVoid>(create_shader_module);
        }
        next_instance().and_then(|f| f(instance, name))
    }
}

/// The loader's entry point (layer interface version 2).
///
/// # Safety
/// Called by the Vulkan loader with a valid structure.
#[no_mangle]
pub unsafe extern "system" fn vkNegotiateLoaderLayerInterfaceVersion(info: *mut NegotiateLayerInterface) -> i32 {
    if info.is_null() {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // SAFETY: the loader passes a valid, writable structure.
    let i = unsafe { &mut *info };
    if i.loader_layer_interface_version > 2 {
        i.loader_layer_interface_version = 2;
    }
    i.get_instance_proc_addr = Some(get_instance_proc_addr);
    i.get_device_proc_addr = Some(get_device_proc_addr);
    i.get_physical_device_proc_addr = None;
    0
}
