//! The state of the debugging extensions: the callbacks of `VK_EXT_debug_report`, the names and tags applications give
//! objects (`VK_EXT_debug_marker`), the message the driver itself emits, and the callback of a device's memory report
//! (`VK_EXT_device_memory_report`).

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CString};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use vk_types::*;

use crate::device::Device;
use crate::handle::np_handle;
use crate::util::lock;

/// What the driver's own messages name as their layer.
pub const LAYER_PREFIX: &str = "Twilight";

/// `VkDebugReportCallbackEXT`.
pub struct ReportCallback {
    pub flags: VkDebugReportFlagsEXT,
    callback: PFN_vkDebugReportCallbackEXT,
    /// The application's `pUserData` (an address: the callback owns what it points to).
    user_data: usize,
}

np_handle!(ReportCallback, VkDebugReportCallbackEXT);

impl ReportCallback {
    pub fn new(flags: VkDebugReportFlagsEXT, callback: PFN_vkDebugReportCallbackEXT, user_data: *mut c_void) -> Arc<ReportCallback> {
        Arc::new(ReportCallback { flags, callback, user_data: user_data as usize })
    }
}

/// The debug report callbacks of an instance.
#[derive(Default)]
pub struct Reports {
    callbacks: Mutex<Vec<Arc<ReportCallback>>>,
}

/// `s` as a C string (a NUL inside it ends nothing: it becomes a space).
fn c_string(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap_or_default()
}

impl Reports {
    pub fn add(&self, c: Arc<ReportCallback>) {
        lock(&self.callbacks).push(c);
    }

    pub fn remove(&self, c: &Arc<ReportCallback>) {
        lock(&self.callbacks).retain(|x| !Arc::ptr_eq(x, c));
    }

    /// Whether a callback would take a message with `flags`.
    pub fn wants(&self, flags: VkDebugReportFlagsEXT) -> bool {
        lock(&self.callbacks).iter().any(|c| c.flags & flags != 0)
    }

    /// Delivers a message to the callbacks that asked for `flags`. The callbacks' return values are ignored: a message
    /// the driver emits never stops the command that caused it.
    pub fn emit(&self, flags: VkDebugReportFlagsEXT, object_type: VkDebugReportObjectTypeEXT, object: u64, location: usize, code: i32, layer: &str, message: &str) {
        // The list is copied: a callback may destroy itself or register another one.
        let targets: Vec<Arc<ReportCallback>> = lock(&self.callbacks).iter().filter(|c| c.flags & flags != 0).cloned().collect();
        if targets.is_empty() {
            return;
        }
        let (layer, message) = (c_string(layer), c_string(message));
        for t in targets {
            if let Some(f) = t.callback {
                // SAFETY: the application's callback, called with NUL-terminated strings that outlive the call.
                unsafe { f(flags, object_type, object, location, code, layer.as_ptr() as *const c_char, message.as_ptr() as *const c_char, t.user_data as *mut c_void) };
            }
        }
    }
}

impl Device {
    /// Reports a message of the driver to the debug report callbacks of the device's instance.
    pub fn report(&self, flags: VkDebugReportFlagsEXT, object_type: VkObjectType, object: u64, message: &str) {
        self.physical.instance.debug.emit(flags, report_object_type(object_type), object, 0, 0, LAYER_PREFIX, message);
    }
}

/// `VkDebugUtilsMessengerEXT`.
pub struct UtilsMessenger {
    severity: VkDebugUtilsMessageSeverityFlagsEXT,
    types: VkDebugUtilsMessageTypeFlagsEXT,
    callback: PFN_vkDebugUtilsMessengerCallbackEXT,
    /// The application's `pUserData` (an address: the callback owns what it points to).
    user_data: usize,
}

np_handle!(UtilsMessenger, VkDebugUtilsMessengerEXT);

impl UtilsMessenger {
    pub fn new(ci: &VkDebugUtilsMessengerCreateInfoEXT) -> Arc<UtilsMessenger> {
        Arc::new(UtilsMessenger { severity: ci.messageSeverity, types: ci.messageType, callback: ci.pfnUserCallback, user_data: ci.pUserData as usize })
    }
}

/// The `VK_EXT_debug_utils` messengers of an instance.
#[derive(Default)]
pub struct UtilsMessengers {
    list: Mutex<Vec<Arc<UtilsMessenger>>>,
}

impl UtilsMessengers {
    pub fn add(&self, m: Arc<UtilsMessenger>) {
        lock(&self.list).push(m);
    }

    pub fn remove(&self, m: &Arc<UtilsMessenger>) {
        lock(&self.list).retain(|x| !Arc::ptr_eq(x, m));
    }

    /// Whether a messenger would take a message of this severity and type.
    pub fn wants(&self, severity: VkDebugUtilsMessageSeverityFlagBitsEXT, types: VkDebugUtilsMessageTypeFlagsEXT) -> bool {
        lock(&self.list).iter().any(|m| m.severity & severity != 0 && m.types & types != 0)
    }

    /// Delivers a message to the messengers that asked for its severity and type; the callback data is `data` with
    /// `next` chained to it. The callbacks' return values are ignored: a message of the driver never stops a command.
    pub fn emit(&self, severity: VkDebugUtilsMessageSeverityFlagBitsEXT, types: VkDebugUtilsMessageTypeFlagsEXT, data: &VkDebugUtilsMessengerCallbackDataEXT) {
        // The list is copied: a callback may destroy itself or register another one.
        let targets: Vec<Arc<UtilsMessenger>> = lock(&self.list).iter().filter(|m| m.severity & severity != 0 && m.types & types != 0).cloned().collect();
        for t in targets {
            if let Some(f) = t.callback {
                // SAFETY: the application's callback, called with a structure that outlives the call.
                unsafe { f(severity, types, data, t.user_data as *mut c_void) };
            }
        }
    }
}

/// An address that stands for a device memory that has none (one allocated without the device address flag): the
/// binding reports of `VK_EXT_device_address_binding_report` name ranges, and these tell the bindings apart.
const REPORT_ADDRESS_BASE: u64 = 0x7000_0000_0000;

impl Device {
    /// The address a binding report gives for `memory`.
    pub fn report_base(&self, memory: &crate::memory::DeviceMemory) -> u64 {
        memory.address.unwrap_or(REPORT_ADDRESS_BASE + (memory.id << 32))
    }

    /// Tells the messengers that asked for device address binding reports (and a device that enabled the feature) that
    /// `[address, address + size)` was bound to the object, or unbound from it.
    fn address_binding(&self, kind: VkDeviceAddressBindingTypeEXT, object_type: VkObjectType, handle: u64, address: u64, size: u64) {
        let messengers = &self.physical.instance.utils;
        if !self.enabled.features.contains("reportAddressBinding") || !messengers.wants(VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT, VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT) {
            return;
        }
        let mut binding = VkDeviceAddressBindingCallbackDataEXT {
            sType: VK_STRUCTURE_TYPE_DEVICE_ADDRESS_BINDING_CALLBACK_DATA_EXT,
            pNext: std::ptr::null_mut(),
            flags: 0,
            baseAddress: address,
            size,
            bindingType: kind,
        };
        let object = VkDebugUtilsObjectNameInfoEXT { sType: VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT, pNext: std::ptr::null(), objectType: object_type, objectHandle: handle, pObjectName: std::ptr::null() };
        let data = VkDebugUtilsMessengerCallbackDataEXT {
            sType: VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CALLBACK_DATA_EXT,
            pNext: &mut binding as *mut VkDeviceAddressBindingCallbackDataEXT as *const c_void,
            flags: 0,
            pMessageIdName: std::ptr::null(),
            messageIdNumber: 0,
            pMessage: std::ptr::null(),
            queueLabelCount: 0,
            pQueueLabels: std::ptr::null(),
            cmdBufLabelCount: 0,
            pCmdBufLabels: std::ptr::null(),
            objectCount: 1,
            pObjects: &object,
        };
        messengers.emit(VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT, VK_DEBUG_UTILS_MESSAGE_TYPE_DEVICE_ADDRESS_BINDING_BIT_EXT, &data);
    }

    /// An object was bound to `[address, address + size)`; it is unbound by [`Device::report_unbinding`].
    pub fn report_binding(&self, object_type: VkObjectType, handle: u64, address: u64, size: u64) {
        if !self.enabled.features.contains("reportAddressBinding") {
            return;
        }
        lock(&self.address_bindings).insert((object_type, handle), (address, size));
        self.address_binding(VK_DEVICE_ADDRESS_BINDING_TYPE_BIND_EXT, object_type, handle, address, size);
    }

    /// An object is gone (or its memory is): the range it was bound to, if the device told of one, is unbound.
    pub fn report_unbinding(&self, object_type: VkObjectType, handle: u64) {
        if !self.enabled.features.contains("reportAddressBinding") {
            return;
        }
        if let Some((address, size)) = lock(&self.address_bindings).remove(&(object_type, handle)) {
            self.address_binding(VK_DEVICE_ADDRESS_BINDING_TYPE_UNBIND_EXT, object_type, handle, address, size);
        }
    }
}

/// The `VkObjectType` and `VkDebugReportObjectTypeEXT` that name the same kind of object (the report's numbers stop at
/// the display modes and its later types keep the numbers of the extensions that introduced them).
const OBJECT_TYPES: &[(VkObjectType, VkDebugReportObjectTypeEXT)] = &[
    (VK_OBJECT_TYPE_UNKNOWN, VK_DEBUG_REPORT_OBJECT_TYPE_UNKNOWN_EXT),
    (VK_OBJECT_TYPE_INSTANCE, VK_DEBUG_REPORT_OBJECT_TYPE_INSTANCE_EXT),
    (VK_OBJECT_TYPE_PHYSICAL_DEVICE, VK_DEBUG_REPORT_OBJECT_TYPE_PHYSICAL_DEVICE_EXT),
    (VK_OBJECT_TYPE_DEVICE, VK_DEBUG_REPORT_OBJECT_TYPE_DEVICE_EXT),
    (VK_OBJECT_TYPE_QUEUE, VK_DEBUG_REPORT_OBJECT_TYPE_QUEUE_EXT),
    (VK_OBJECT_TYPE_SEMAPHORE, VK_DEBUG_REPORT_OBJECT_TYPE_SEMAPHORE_EXT),
    (VK_OBJECT_TYPE_COMMAND_BUFFER, VK_DEBUG_REPORT_OBJECT_TYPE_COMMAND_BUFFER_EXT),
    (VK_OBJECT_TYPE_FENCE, VK_DEBUG_REPORT_OBJECT_TYPE_FENCE_EXT),
    (VK_OBJECT_TYPE_DEVICE_MEMORY, VK_DEBUG_REPORT_OBJECT_TYPE_DEVICE_MEMORY_EXT),
    (VK_OBJECT_TYPE_BUFFER, VK_DEBUG_REPORT_OBJECT_TYPE_BUFFER_EXT),
    (VK_OBJECT_TYPE_IMAGE, VK_DEBUG_REPORT_OBJECT_TYPE_IMAGE_EXT),
    (VK_OBJECT_TYPE_EVENT, VK_DEBUG_REPORT_OBJECT_TYPE_EVENT_EXT),
    (VK_OBJECT_TYPE_QUERY_POOL, VK_DEBUG_REPORT_OBJECT_TYPE_QUERY_POOL_EXT),
    (VK_OBJECT_TYPE_BUFFER_VIEW, VK_DEBUG_REPORT_OBJECT_TYPE_BUFFER_VIEW_EXT),
    (VK_OBJECT_TYPE_IMAGE_VIEW, VK_DEBUG_REPORT_OBJECT_TYPE_IMAGE_VIEW_EXT),
    (VK_OBJECT_TYPE_SHADER_MODULE, VK_DEBUG_REPORT_OBJECT_TYPE_SHADER_MODULE_EXT),
    (VK_OBJECT_TYPE_PIPELINE_CACHE, VK_DEBUG_REPORT_OBJECT_TYPE_PIPELINE_CACHE_EXT),
    (VK_OBJECT_TYPE_PIPELINE_LAYOUT, VK_DEBUG_REPORT_OBJECT_TYPE_PIPELINE_LAYOUT_EXT),
    (VK_OBJECT_TYPE_RENDER_PASS, VK_DEBUG_REPORT_OBJECT_TYPE_RENDER_PASS_EXT),
    (VK_OBJECT_TYPE_PIPELINE, VK_DEBUG_REPORT_OBJECT_TYPE_PIPELINE_EXT),
    (VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, VK_DEBUG_REPORT_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT_EXT),
    (VK_OBJECT_TYPE_SAMPLER, VK_DEBUG_REPORT_OBJECT_TYPE_SAMPLER_EXT),
    (VK_OBJECT_TYPE_DESCRIPTOR_POOL, VK_DEBUG_REPORT_OBJECT_TYPE_DESCRIPTOR_POOL_EXT),
    (VK_OBJECT_TYPE_DESCRIPTOR_SET, VK_DEBUG_REPORT_OBJECT_TYPE_DESCRIPTOR_SET_EXT),
    (VK_OBJECT_TYPE_FRAMEBUFFER, VK_DEBUG_REPORT_OBJECT_TYPE_FRAMEBUFFER_EXT),
    (VK_OBJECT_TYPE_COMMAND_POOL, VK_DEBUG_REPORT_OBJECT_TYPE_COMMAND_POOL_EXT),
    (VK_OBJECT_TYPE_SURFACE_KHR, VK_DEBUG_REPORT_OBJECT_TYPE_SURFACE_KHR_EXT),
    (VK_OBJECT_TYPE_SWAPCHAIN_KHR, VK_DEBUG_REPORT_OBJECT_TYPE_SWAPCHAIN_KHR_EXT),
    (VK_OBJECT_TYPE_DEBUG_REPORT_CALLBACK_EXT, VK_DEBUG_REPORT_OBJECT_TYPE_DEBUG_REPORT_CALLBACK_EXT_EXT),
    (VK_OBJECT_TYPE_DISPLAY_KHR, VK_DEBUG_REPORT_OBJECT_TYPE_DISPLAY_KHR_EXT),
    (VK_OBJECT_TYPE_DISPLAY_MODE_KHR, VK_DEBUG_REPORT_OBJECT_TYPE_DISPLAY_MODE_KHR_EXT),
    (VK_OBJECT_TYPE_VALIDATION_CACHE_EXT, VK_DEBUG_REPORT_OBJECT_TYPE_VALIDATION_CACHE_EXT),
    (VK_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION, VK_DEBUG_REPORT_OBJECT_TYPE_SAMPLER_YCBCR_CONVERSION_EXT),
    (VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE, VK_DEBUG_REPORT_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_EXT),
    (VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, VK_DEBUG_REPORT_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR_EXT),
    (VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_NV, VK_DEBUG_REPORT_OBJECT_TYPE_ACCELERATION_STRUCTURE_NV_EXT),
    (VK_OBJECT_TYPE_CU_MODULE_NVX, VK_DEBUG_REPORT_OBJECT_TYPE_CU_MODULE_NVX_EXT),
    (VK_OBJECT_TYPE_CU_FUNCTION_NVX, VK_DEBUG_REPORT_OBJECT_TYPE_CU_FUNCTION_NVX_EXT),
    (VK_OBJECT_TYPE_CUDA_MODULE_NV, VK_DEBUG_REPORT_OBJECT_TYPE_CUDA_MODULE_NV_EXT),
    (VK_OBJECT_TYPE_CUDA_FUNCTION_NV, VK_DEBUG_REPORT_OBJECT_TYPE_CUDA_FUNCTION_NV_EXT),
    (VK_OBJECT_TYPE_BUFFER_COLLECTION_FUCHSIA, VK_DEBUG_REPORT_OBJECT_TYPE_BUFFER_COLLECTION_FUCHSIA_EXT),
];

/// The report extension's name for an object type (`UNKNOWN` for the types it predates).
pub fn report_object_type(t: VkObjectType) -> VkDebugReportObjectTypeEXT {
    OBJECT_TYPES.iter().find(|(o, _)| *o == t).map_or(VK_DEBUG_REPORT_OBJECT_TYPE_UNKNOWN_EXT, |(_, r)| *r)
}

/// The object type a debug report object type names (`UNKNOWN` for one that is none).
pub fn object_type_of_report(t: VkDebugReportObjectTypeEXT) -> VkObjectType {
    OBJECT_TYPES.iter().find(|(_, r)| *r == t).map_or(VK_OBJECT_TYPE_UNKNOWN, |(o, _)| *o)
}

/// Objects whose names and tags are kept: the annotations are a debugging aid, and a device that names more is not
/// made to hold them all.
const MAX_ANNOTATED: usize = 1 << 16;

#[derive(Default)]
struct Annotation {
    name: Option<String>,
    tags: HashMap<u64, Vec<u8>>,
}

/// What an application told a device about its objects: names and tags by (object type, handle). Objects are not told
/// when they are destroyed: a new object that gets a destroyed one's handle shows that one's name until it is named.
#[derive(Default)]
pub struct ObjectNames {
    entries: Mutex<HashMap<(VkObjectType, u64), Annotation>>,
}

impl ObjectNames {
    /// Gives an object a name (an empty one removes it).
    pub fn set_name(&self, object_type: VkObjectType, object: u64, name: &str) {
        let mut m = lock(&self.entries);
        if name.is_empty() {
            if let Some(a) = m.get_mut(&(object_type, object)) {
                a.name = None;
            }
        } else if m.len() < MAX_ANNOTATED || m.contains_key(&(object_type, object)) {
            m.entry((object_type, object)).or_default().name = Some(name.to_owned());
        }
    }

    /// Attaches data to an object under `tag_name`.
    pub fn set_tag(&self, object_type: VkObjectType, object: u64, tag_name: u64, data: &[u8]) {
        let mut m = lock(&self.entries);
        if m.len() < MAX_ANNOTATED || m.contains_key(&(object_type, object)) {
            m.entry((object_type, object)).or_default().tags.insert(tag_name, data.to_vec());
        }
    }

    pub fn name(&self, object_type: VkObjectType, object: u64) -> Option<String> {
        lock(&self.entries).get(&(object_type, object)).and_then(|a| a.name.clone())
    }

    pub fn tag(&self, object_type: VkObjectType, object: u64, tag_name: u64) -> Option<Vec<u8>> {
        lock(&self.entries).get(&(object_type, object)).and_then(|a| a.tags.get(&tag_name).cloned())
    }
}

/// Where a device reports its memory: the callback of `VkDeviceDeviceMemoryReportCreateInfoEXT`.
#[derive(Clone, Copy)]
pub struct MemoryReportSink {
    callback: unsafe extern "system" fn(*const VkDeviceMemoryReportCallbackDataEXT, *mut c_void),
    user_data: usize,
}

impl MemoryReportSink {
    /// The sink a `vkCreateDevice` chain asks for.
    ///
    /// # Safety
    /// `chain` must be a valid `pNext` chain.
    pub unsafe fn from_chain(chain: *const c_void) -> Option<MemoryReportSink> {
        // SAFETY: per the contract above.
        let info = unsafe { crate::util::find::<VkDeviceDeviceMemoryReportCreateInfoEXT>(chain) }?;
        Some(MemoryReportSink { callback: info.pfnUserCallback?, user_data: info.pUserData as usize })
    }

    /// Reports an event of a device memory object.
    pub fn report(&self, event: VkDeviceMemoryReportEventTypeEXT, memory_object_id: u64, size: u64, object_handle: u64, heap_index: u32) {
        let data = VkDeviceMemoryReportCallbackDataEXT {
            sType: VK_STRUCTURE_TYPE_DEVICE_MEMORY_REPORT_CALLBACK_DATA_EXT,
            pNext: std::ptr::null_mut(),
            flags: 0,
            r#type: event,
            memoryObjectId: memory_object_id,
            size,
            objectType: VK_OBJECT_TYPE_DEVICE_MEMORY,
            objectHandle: object_handle,
            heapIndex: heap_index,
        };
        // SAFETY: the application's callback, called with a structure that outlives the call.
        unsafe { (self.callback)(&data, self.user_data as *mut c_void) };
    }
}

/// A number for a device memory object that no other has had in this process (what the memory report calls its id).
pub fn next_memory_object_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_types_convert_both_ways() {
        assert_eq!(report_object_type(VK_OBJECT_TYPE_BUFFER), VK_DEBUG_REPORT_OBJECT_TYPE_BUFFER_EXT);
        assert_eq!(report_object_type(VK_OBJECT_TYPE_SURFACE_KHR), VK_DEBUG_REPORT_OBJECT_TYPE_SURFACE_KHR_EXT);
        assert_eq!(object_type_of_report(VK_DEBUG_REPORT_OBJECT_TYPE_VALIDATION_CACHE_EXT), VK_OBJECT_TYPE_VALIDATION_CACHE_EXT);
        assert_eq!(object_type_of_report(VK_DEBUG_REPORT_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_EXT), VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE);
        // a type the report predates, and a number that is none
        assert_eq!(report_object_type(VK_OBJECT_TYPE_PRIVATE_DATA_SLOT), VK_DEBUG_REPORT_OBJECT_TYPE_UNKNOWN_EXT);
        assert_eq!(object_type_of_report(99), VK_OBJECT_TYPE_UNKNOWN);
        for (o, r) in OBJECT_TYPES {
            assert_eq!(object_type_of_report(report_object_type(*o)), *o);
            assert_eq!(report_object_type(object_type_of_report(*r)), *r);
        }
    }

    #[test]
    fn names_and_tags_are_kept_per_object() {
        let n = ObjectNames::default();
        assert_eq!(n.name(VK_OBJECT_TYPE_BUFFER, 7), None);
        n.set_name(VK_OBJECT_TYPE_BUFFER, 7, "vertices");
        n.set_tag(VK_OBJECT_TYPE_BUFFER, 7, 0xCAFE, &[1, 2, 3]);
        assert_eq!(n.name(VK_OBJECT_TYPE_BUFFER, 7).as_deref(), Some("vertices"));
        assert_eq!(n.tag(VK_OBJECT_TYPE_BUFFER, 7, 0xCAFE), Some(vec![1, 2, 3]));
        assert_eq!(n.tag(VK_OBJECT_TYPE_BUFFER, 7, 1), None);
        // the same number of another kind of object is another object
        assert_eq!(n.name(VK_OBJECT_TYPE_IMAGE, 7), None);
        n.set_name(VK_OBJECT_TYPE_BUFFER, 7, "");
        assert_eq!(n.name(VK_OBJECT_TYPE_BUFFER, 7), None);
        assert_eq!(n.tag(VK_OBJECT_TYPE_BUFFER, 7, 0xCAFE), Some(vec![1, 2, 3]));
    }

    thread_local! {
        static SEEN: std::cell::RefCell<Vec<(u32, u64, i32, String, String, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    unsafe extern "system" fn record(
        flags: VkDebugReportFlagsEXT,
        _object_type: VkDebugReportObjectTypeEXT,
        object: u64,
        _location: usize,
        code: i32,
        layer: *const c_char,
        message: *const c_char,
        user: *mut c_void,
    ) -> VkBool32 {
        // SAFETY: the strings are NUL-terminated.
        let (layer, message) = unsafe { (std::ffi::CStr::from_ptr(layer).to_string_lossy().into_owned(), std::ffi::CStr::from_ptr(message).to_string_lossy().into_owned()) };
        SEEN.with(|s| s.borrow_mut().push((flags, object, code, layer, message, user as usize)));
        VK_FALSE
    }

    #[test]
    fn callbacks_get_the_messages_they_asked_for() {
        let reports = Reports::default();
        let errors = ReportCallback::new(VK_DEBUG_REPORT_ERROR_BIT_EXT, Some(record), 5 as *mut c_void);
        let all = ReportCallback::new(VK_DEBUG_REPORT_ERROR_BIT_EXT | VK_DEBUG_REPORT_WARNING_BIT_EXT, Some(record), 6 as *mut c_void);
        reports.add(errors.clone());
        reports.add(all.clone());
        SEEN.with(|s| s.borrow_mut().clear());
        reports.emit(VK_DEBUG_REPORT_WARNING_BIT_EXT, VK_DEBUG_REPORT_OBJECT_TYPE_BUFFER_EXT, 9, 0, 3, "L", "careful\0hidden");
        reports.emit(VK_DEBUG_REPORT_ERROR_BIT_EXT, VK_DEBUG_REPORT_OBJECT_TYPE_BUFFER_EXT, 9, 0, 4, "L", "broken");
        let seen = SEEN.with(|s| s.borrow().clone());
        assert_eq!(seen[0], (VK_DEBUG_REPORT_WARNING_BIT_EXT, 9, 3, "L".into(), "careful hidden".into(), 6));
        assert_eq!(seen.iter().map(|s| (s.3.as_str(), s.4.as_str(), s.5)).collect::<Vec<_>>(), vec![("L", "careful hidden", 6), ("L", "broken", 5), ("L", "broken", 6)]);
        assert!(reports.wants(VK_DEBUG_REPORT_WARNING_BIT_EXT) && !reports.wants(VK_DEBUG_REPORT_INFORMATION_BIT_EXT));
        reports.remove(&all);
        assert!(!reports.wants(VK_DEBUG_REPORT_WARNING_BIT_EXT));
    }

    #[test]
    fn memory_object_ids_are_unique() {
        assert_ne!(next_memory_object_id(), next_memory_object_id());
    }
}
