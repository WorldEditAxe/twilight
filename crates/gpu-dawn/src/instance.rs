//! Bootstrap: instance (with timed `WaitAny`), adapter, device, queue, and the device-level callbacks.

use std::ffi::c_void;
#[cfg(not(feature = "browser"))]
use std::ffi::CString;
use std::ptr::{null, null_mut};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::Duration;

use gpu::{AdapterInfo, Feature, Features, Limits, LostReason, WANTED_FEATURES};

use crate::convert::{feature_name, sv, sv_to_string, zeroed};
use crate::ffi::*;
use crate::DawnOptions;

/// State the Dawn callbacks write. It has locks of its own, never the main one: callbacks can fire inside Dawn
/// calls made with the main lock held.
#[derive(Default)]
pub struct Shared {
    pub errors: Mutex<Vec<String>>,
    pub lost: Mutex<Option<LostReason>>,
    /// Errors pushed so far (Dawn reports a validation error from inside the call that makes it).
    pub reported: std::sync::atomic::AtomicU64,
    /// Allocations that failed for good, and out-of-memory errors reported outside a buffer or texture creation
    /// (`GraphicsAdapter::out_of_memory_count`).
    pub oom: std::sync::atomic::AtomicU64,
    /// Out-of-memory errors reported (uncaptured) while `creating` was set: the creation looks at this count to learn that
    /// its object is an error object, and retries.
    pub oom_in_create: std::sync::atomic::AtomicU64,
    /// Set (under the main lock) around a buffer or texture creation.
    pub creating: std::sync::atomic::AtomicBool,
}

impl Shared {
    /// An out-of-memory error reported to the uncaptured-error callback.
    pub fn note_oom(&self) {
        use std::sync::atomic::Ordering;
        if self.creating.load(Ordering::Acquire) {
            self.oom_in_create.fetch_add(1, Ordering::AcqRel);
        } else {
            self.oom.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// See [`Shared::oom`].
    pub fn oom_count(&self) -> u64 {
        self.oom.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn push_error(&self, message: String) {
        self.reported.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.errors.lock().unwrap_or_else(|e| e.into_inner()).push(message);
    }

    /// The number of errors pushed so far.
    pub fn reported(&self) -> u64 {
        self.reported.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn is_lost(&self) -> bool {
        self.lost.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }
}

/// What bootstrap produced.
pub struct Booted {
    pub instance: WGPUInstance,
    pub adapter: WGPUAdapter,
    pub device: WGPUDevice,
    pub queue: WGPUQueue,
    pub limits: Limits,
    pub features: Features,
    pub info: AdapterInfo,
}

/// Bound of a bootstrap wait (adapter / device requests are quick; Dawn rejects absurd timeouts).
const BOOT_TIMEOUT_NS: u64 = 60_000_000_000;

struct ProcessInstance(WGPUInstance);

// SAFETY: access to the retained handle and adapter discovery is serialized by
// PROCESS_INSTANCE. Dawn instance event waits support concurrent callers.
unsafe impl Send for ProcessInstance {}

// Retain one instance for the process lifetime, with a separate reference owned
// by each adapter. Besides avoiding repeated backend discovery, this keeps the
// Vulkan driver initialized while threads destroy devices and run TLS cleanup.
// NVIDIA 610 can deadlock during that cleanup if instances are torn down while
// other threads create or use devices. Devices and all their resources still
// release normally; only the single shared instance survives until process exit.
static PROCESS_INSTANCE: Mutex<Option<ProcessInstance>> = Mutex::new(None);

struct BootReply(Result<Booted, String>);

// SAFETY: bootstrap has finished before these owned Dawn references cross the
// channel. Dawn handles permit use from another thread; the receiving adapter
// serializes its operations and owns the references from that point onward.
unsafe impl Send for BootReply {}

struct BootRequest {
    options: DawnOptions,
    shared: Arc<Shared>,
    reply: mpsc::SyncSender<BootReply>,
}

// Keep the thread that initializes the driver alive as well as the instance.
// Otherwise the initializing caller can exit and run NVIDIA's TLS destructors
// while another caller is creating a device on the retained instance.
static BOOT_WORKER: OnceLock<Result<mpsc::Sender<BootRequest>, String>> = OnceLock::new();

#[cfg(not(feature = "browser"))]
fn backend_type(name: &str) -> Result<WGPUBackendType, String> {
    match name {
        "vulkan" => Ok(WGPUBackendType_Vulkan),
        "null" => Ok(WGPUBackendType_Null),
        other => Err(format!("unsupported Dawn backend {other:?} (expected \"vulkan\" or \"null\")")),
    }
}

#[allow(non_upper_case_globals)] // the generated constants are `WGPUType_Name`
fn backend_name(t: WGPUBackendType) -> &'static str {
    match t {
        WGPUBackendType_Null => "null",
        WGPUBackendType_WebGPU => "webgpu",
        WGPUBackendType_D3D11 => "d3d11",
        WGPUBackendType_D3D12 => "d3d12",
        WGPUBackendType_Metal => "metal",
        WGPUBackendType_Vulkan => "vulkan",
        WGPUBackendType_OpenGL => "opengl",
        WGPUBackendType_OpenGLES => "opengles",
        _ => "unknown",
    }
}

/// Toggle names as C strings plus the pointer arrays of a `WGPUDawnTogglesDescriptor` (Dawn only: a browser has no
/// toggles).
#[cfg(not(feature = "browser"))]
struct Toggles {
    _enabled: Vec<CString>,
    _disabled: Vec<CString>,
    enabled_ptrs: Vec<*const std::ffi::c_char>,
    disabled_ptrs: Vec<*const std::ffi::c_char>,
}

#[cfg(not(feature = "browser"))]
impl Toggles {
    fn new(opts: &DawnOptions) -> Result<Toggles, String> {
        let conv = |v: &[String]| -> Result<Vec<CString>, String> {
            v.iter().map(|s| CString::new(s.as_str()).map_err(|_| format!("bad toggle name {s:?}"))).collect()
        };
        let mut enabled = conv(&opts.toggles_enable)?;
        let mut disabled = conv(&opts.toggles_disable)?;
        // Embeddings that start the process (the Vulkan driver's GPU process) name more toggles to enable, comma separated.
        if let Ok(names) = std::env::var("TWILIGHT_DAWN_TOGGLES") {
            let names: Vec<String> = names.split(',').map(str::trim).filter(|n| !n.is_empty()).map(String::from).collect();
            enabled.extend(conv(&names)?);
        }
        // (The conformance level `unsafe` adds no toggles: its shortcuts are the ones WebGPU itself allows, which a browser has too.
        // Skipping validation, the robustness transform or the zeroing of workgroup memory is not WebGPU.)
        if crate::profile::enabled() {
            // Dawn's command-encoder timestamps are a native extension gated separately from TimestampQuery.
            enabled.push(CString::new("allow_unsafe_apis").unwrap());
        }
        // Timestamps (the GL timer queries, the profiler) are read in nanoseconds: Dawn rounds them to 100 microseconds,
        // as a browser does against timing attacks, unless this is off.
        disabled.push(CString::new("timestamp_quantization").unwrap());
        let enabled_ptrs = enabled.iter().map(|c| c.as_ptr()).collect();
        let disabled_ptrs = disabled.iter().map(|c| c.as_ptr()).collect();
        Ok(Toggles { _enabled: enabled, _disabled: disabled, enabled_ptrs, disabled_ptrs })
    }

    /// The chained descriptor; valid while `self` is alive.
    fn descriptor(&self) -> WGPUDawnTogglesDescriptor {
        let mut d: WGPUDawnTogglesDescriptor = zeroed();
        d.chain.sType = WGPUSType_DawnTogglesDescriptor;
        d.enabledToggleCount = self.enabled_ptrs.len();
        d.enabledToggles = self.enabled_ptrs.as_ptr();
        d.disabledToggleCount = self.disabled_ptrs.len();
        d.disabledToggles = self.disabled_ptrs.as_ptr();
        d
    }
}

struct AdapterResult {
    status: WGPURequestAdapterStatus,
    adapter: WGPUAdapter,
    message: String,
}

unsafe extern "C" fn on_adapter(
    status: WGPURequestAdapterStatus,
    adapter: WGPUAdapter,
    message: WGPUStringView,
    userdata1: *mut c_void,
    _userdata2: *mut c_void,
) {
    // SAFETY: userdata1 points to the `AdapterResult` on the stack of `boot`, which waits for this callback.
    let r = unsafe { &mut *(userdata1 as *mut AdapterResult) };
    r.status = status;
    r.adapter = adapter;
    // SAFETY: Dawn passes a valid string view for the duration of the callback.
    r.message = unsafe { sv_to_string(message) };
}

struct DeviceResult {
    status: WGPURequestDeviceStatus,
    device: WGPUDevice,
    message: String,
}

unsafe extern "C" fn on_device(
    status: WGPURequestDeviceStatus,
    device: WGPUDevice,
    message: WGPUStringView,
    userdata1: *mut c_void,
    _userdata2: *mut c_void,
) {
    // SAFETY: userdata1 points to the `DeviceResult` on the stack of `boot`, which waits for this callback.
    let r = unsafe { &mut *(userdata1 as *mut DeviceResult) };
    r.status = status;
    r.device = device;
    // SAFETY: Dawn passes a valid string view for the duration of the callback.
    r.message = unsafe { sv_to_string(message) };
}

#[allow(non_upper_case_globals)] // the generated constants are `WGPUType_Name`
unsafe extern "C" fn on_uncaptured_error(
    _device: *const WGPUDevice,
    ty: WGPUErrorType,
    message: WGPUStringView,
    userdata1: *mut c_void,
    _userdata2: *mut c_void,
) {
    // SAFETY: userdata1 is a leaked `Arc<Shared>` (see `boot`), alive for the process.
    let shared = unsafe { &*(userdata1 as *const Shared) };
    let kind = match ty {
        WGPUErrorType_Validation => "validation",
        WGPUErrorType_OutOfMemory => "out-of-memory",
        WGPUErrorType_Internal => "internal",
        _ => "unknown",
    };
    // SAFETY: Dawn passes a valid string view for the duration of the callback.
    let text = format!("{kind}: {}", unsafe { sv_to_string(message) });
    if std::env::var_os("TWILIGHT_LOG_ERRORS").is_some() {
        eprintln!("Twilight: WebGPU error: {text}");
    }
    if ty == WGPUErrorType_OutOfMemory {
        shared.note_oom();
    }
    shared.push_error(text);
}

unsafe extern "C" fn on_device_lost(
    _device: *const WGPUDevice,
    reason: WGPUDeviceLostReason,
    message: WGPUStringView,
    userdata1: *mut c_void,
    _userdata2: *mut c_void,
) {
    // SAFETY: userdata1 is a leaked `Arc<Shared>` (see `boot`), alive for the process.
    let shared = unsafe { &*(userdata1 as *const Shared) };
    // SAFETY: Dawn passes a valid string view for the duration of the callback.
    let message = unsafe { sv_to_string(message) };
    let mut lost = shared.lost.lock().unwrap_or_else(|e| e.into_inner());
    if lost.is_none() {
        *lost = Some(LostReason { destroyed: reason == WGPUDeviceLostReason_Destroyed, message });
    }
}

/// The browser whose WebGPU the library reaches through `/dev/webgpu` ("Chrome 143"); empty for Dawn.
fn host_browser() -> String {
    #[cfg(feature = "browser")]
    {
        // SAFETY: the library returns NULL or a NUL-terminated string it owns for the process's life.
        let p = unsafe { wgpuBrowserLinuxHostBrowser() };
        if !p.is_null() {
            return unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned();
        }
    }
    String::new()
}

/// Reads the limits of a `WGPULimits` into [`Limits`] (`for_each_limit!` names the fields).
pub fn read_limits(raw: &WGPULimits) -> Limits {
    let mut l = Limits::default();
    macro_rules! fill {
        ($(($f:ident, $js:ident)),* $(,)?) => { $( l.$f = raw.$js as u64; )* };
    }
    gpu::for_each_limit!(fill);
    l
}

/// Creates the instance, requests an adapter and a device (`WaitAnyOnly` + `wgpuInstanceWaitAny`).
///
/// `shared` receives the device callbacks; one reference of it is leaked on purpose, so the callbacks stay valid
/// whatever order Dawn tears down in.
pub fn boot(opts: &DawnOptions, shared: &Arc<Shared>) -> Result<Booted, String> {
    let worker = BOOT_WORKER.get_or_init(|| {
        let (send, receive) = mpsc::channel::<BootRequest>();
        std::thread::Builder::new().name("dawn-bootstrap".into()).spawn(move || {
            while let Ok(request) = receive.recv() {
                if let Some(initialize) = request.options.bootstrap_thread_init {
                    initialize();
                }
                let result = boot_on_worker(&request.options, &request.shared);
                let _ = request.reply.send(BootReply(result));
            }
        }).map_err(|e| format!("starting Dawn bootstrap thread: {e}"))?;
        Ok(send)
    }).as_ref().map_err(Clone::clone)?;
    let (reply, receive) = mpsc::sync_channel(1);
    worker.send(BootRequest { options: opts.clone(), shared: shared.clone(), reply })
        .map_err(|_| "Dawn bootstrap thread stopped".to_string())?;
    receive.recv().map_err(|_| "Dawn bootstrap thread stopped".to_string())?.0
}

fn boot_on_worker(opts: &DawnOptions, shared: &Arc<Shared>) -> Result<Booted, String> {
    #[cfg(feature = "browser")]
    let _ = opts;
    #[cfg(not(feature = "browser"))]
    let backend = match &opts.backend {
        Some(b) => b.clone(),
        None => std::env::var("TWILIGHT_DAWN_BACKEND").unwrap_or_else(|_| "vulkan".to_string()),
    };
    // The host's browser chooses the backend.
    #[cfg(feature = "browser")]
    let backend = WGPUBackendType_Undefined;
    #[cfg(not(feature = "browser"))]
    let backend = backend_type(&backend.to_ascii_lowercase())?;
    #[cfg(not(feature = "browser"))]
    let toggles = Toggles::new(opts)?;
    #[cfg(not(feature = "browser"))]
    let mut toggles_desc = toggles.descriptor();
    // The persistent cache of compiled pipelines (see `diskcache`); chained to the device descriptor only.
    #[cfg(not(feature = "browser"))]
    let mut cache_desc = crate::diskcache::descriptor();

    // Serialize bootstrap against the shared backend discovery state. The guard
    // is released once the adapter and device are ready, before ordinary GPU use.
    let mut process_instance = PROCESS_INSTANCE.lock().unwrap_or_else(|e| e.into_inner());

    // SAFETY: plain FFI calls with descriptors that outlive them; every handle is checked before use and the
    // callbacks' userdata (stack structs, a leaked Arc) outlive the waits and the device respectively.
    unsafe {
        let required = [WGPUInstanceFeatureName_TimedWaitAny];
        let mut idesc: WGPUInstanceDescriptor = zeroed();
        idesc.requiredFeatureCount = required.len();
        idesc.requiredFeatures = required.as_ptr();
        let instance = if let Some(retained) = process_instance.as_ref() {
            retained.0
        } else {
            let instance = wgpuCreateInstance(&idesc);
            if instance.is_null() {
                return Err("wgpuCreateInstance failed".into());
            }
            *process_instance = Some(ProcessInstance(instance));
            instance
        };
        wgpuInstanceAddRef(instance);
        let fail = |msg: String, adapter: WGPUAdapter| -> String {
            if !adapter.is_null() {
                wgpuAdapterRelease(adapter);
            }
            wgpuInstanceRelease(instance);
            msg
        };

        // Adapter.
        let mut opt: WGPURequestAdapterOptions = zeroed();
        opt.powerPreference = WGPUPowerPreference_HighPerformance;
        opt.backendType = backend;
        #[cfg(not(feature = "browser"))]
        {
            opt.nextInChain = &mut toggles_desc.chain;
        }
        let mut ar = AdapterResult { status: 0, adapter: null_mut(), message: String::new() };
        let mut cb: WGPURequestAdapterCallbackInfo = zeroed();
        cb.mode = WGPUCallbackMode_WaitAnyOnly;
        cb.callback = Some(on_adapter);
        cb.userdata1 = &mut ar as *mut AdapterResult as *mut c_void;
        let fut = wgpuInstanceRequestAdapter(instance, &opt, cb);
        let mut wait = WGPUFutureWaitInfo { future: fut, completed: 0 };
        if wgpuInstanceWaitAny(instance, 1, &mut wait, BOOT_TIMEOUT_NS) != WGPUWaitStatus_Success || wait.completed == 0
        {
            return Err(fail("requesting the adapter timed out".into(), null_mut()));
        }
        if ar.status != WGPURequestAdapterStatus_Success || ar.adapter.is_null() {
            return Err(fail(format!("no {backend_name} adapter: {}", ar.message, backend_name = backend_name(backend)), null_mut()));
        }
        let adapter = ar.adapter;

        // Adapter info, features, limits.
        let mut raw_info: WGPUAdapterInfo = zeroed();
        // (The memory heaps come with the info where the adapter has Dawn's optional feature for them; nothing relies on them. A
        // device of the limits every WebGPU device has (TWILIGHT_BASE_LIMITS=1), or one told to do without the feature, does not ask:
        // it runs on what an adapter that does not tell gives.)
        #[cfg(not(feature = "browser"))]
        let mut heaps: WGPUAdapterPropertiesMemoryHeaps = zeroed();
        #[cfg(not(feature = "browser"))]
        let with_heaps = wgpuAdapterHasFeature(adapter, WGPUFeatureName_AdapterPropertiesMemoryHeaps) != 0
            && std::env::var("TWILIGHT_BASE_LIMITS").ok().as_deref() != Some("1")
            && !std::env::var("TWILIGHT_DISABLE_FEATURES").unwrap_or_default().split(',').any(|d| d.trim() == "adapter-properties-memory-heaps");
        #[cfg(not(feature = "browser"))]
        if with_heaps {
            heaps.chain.sType = WGPUSType_AdapterPropertiesMemoryHeaps;
            raw_info.nextInChain = &mut heaps.chain;
        }
        let info = if wgpuAdapterGetInfo(adapter, &mut raw_info) == WGPUStatus_Success {
            #[cfg(not(feature = "browser"))]
            let device_memory = if with_heaps && !heaps.heapInfo.is_null() {
                let all = std::slice::from_raw_parts(heaps.heapInfo, heaps.heapCount);
                let size = all.iter().filter(|h| h.properties & WGPUHeapProperty_DeviceLocal != 0).map(|h| h.size).max().unwrap_or(0);
                wgpuAdapterPropertiesMemoryHeapsFreeMembers(heaps);
                size
            } else {
                0
            };
            #[cfg(feature = "browser")]
            let device_memory = 0;
            let i = AdapterInfo {
                vendor: sv_to_string(raw_info.vendor),
                architecture: sv_to_string(raw_info.architecture),
                device: sv_to_string(raw_info.device),
                description: sv_to_string(raw_info.description),
                backend: backend_name(raw_info.backendType).to_string(),
                subgroup_min_size: raw_info.subgroupMinSize,
                subgroup_max_size: raw_info.subgroupMaxSize,
                browser: host_browser(),
                device_memory,
            };
            raw_info.nextInChain = std::ptr::null_mut();
            wgpuAdapterInfoFreeMembers(raw_info);
            i
        } else {
            AdapterInfo { backend: backend_name(backend).to_string(), ..AdapterInfo::default() }
        };
        let mut sup: WGPUSupportedFeatures = zeroed();
        wgpuAdapterGetFeatures(adapter, &mut sup);
        let have: Vec<WGPUFeatureName> =
            if sup.features.is_null() { Vec::new() } else { std::slice::from_raw_parts(sup.features, sup.featureCount).to_vec() };
        wgpuSupportedFeaturesFreeMembers(sup);
        // TWILIGHT_DISABLE_FEATURES=depth-clip-control,...: features the device does not ask for, to exercise the engine's
        // paths for devices without them (the emulations) on a GPU that has them.
        let disabled = std::env::var("TWILIGHT_DISABLE_FEATURES").unwrap_or_default();
        let wanted: Vec<Feature> = WANTED_FEATURES
            .iter()
            .copied()
            .filter(|f| have.contains(&feature_name(*f)) && !disabled.split(',').any(|d| d.trim() == f.as_str()))
            .collect();
        #[cfg(not(feature = "browser"))]
        let mut wanted = wanted;
        #[cfg(not(feature = "browser"))]
        if have.contains(&WGPUFeatureName_TimestampQuery) && !disabled.split(',').any(|d| d.trim() == Feature::TimestampQuery.as_str()) {
            wanted.push(Feature::TimestampQuery);
        }
        let required_features: Vec<WGPUFeatureName> = wanted.iter().map(|f| feature_name(*f)).collect();
        let features: Features = wanted.iter().copied().collect();
        let mut raw_limits: WGPULimits = zeroed();
        if wgpuAdapterGetLimits(adapter, &mut raw_limits) != WGPUStatus_Success {
            return Err(fail("wgpuAdapterGetLimits failed".into(), adapter));
        }

        // Device: the wanted features and the adapter's limits, callbacks into `shared`.
        let leaked = Arc::into_raw(shared.clone()) as *mut c_void;
        let mut ddesc: WGPUDeviceDescriptor = zeroed();
        ddesc.label = sv("Twilight");
        #[cfg(not(feature = "browser"))]
        {
            ddesc.nextInChain = &mut toggles_desc.chain;
            if let Some(c) = cache_desc.as_mut() {
                toggles_desc.chain.next = &mut c.chain;
            }
        }
        ddesc.requiredFeatureCount = required_features.len();
        ddesc.requiredFeatures = if required_features.is_empty() { null() } else { required_features.as_ptr() };
        // TWILIGHT_BASE_LIMITS=1: the device has the limits every WebGPU device has, whatever the adapter's (a conformance run of the
        // driver on what the smallest browser adapter gives it). =tiers: only the numbers of bindings are those, and the sizes the
        // adapter's, as on the lower tiers browsers expose on real hardware.
        let base_limits = std::env::var("TWILIGHT_BASE_LIMITS").ok();
        let mut tier_limits = raw_limits;
        if base_limits.as_deref() == Some("tiers") {
            tier_limits.maxSampledTexturesPerShaderStage = 16;
            tier_limits.maxSamplersPerShaderStage = 16;
            tier_limits.maxStorageBuffersPerShaderStage = 8;
            tier_limits.maxStorageTexturesPerShaderStage = 4;
            tier_limits.maxUniformBuffersPerShaderStage = 12;
            tier_limits.maxInterStageShaderVariables = 16;
            tier_limits.maxDynamicStorageBuffersPerPipelineLayout = 4;
            tier_limits.maxDynamicUniformBuffersPerPipelineLayout = 8;
        }
        if base_limits.as_deref() != Some("1") {
            ddesc.requiredLimits = &tier_limits;
        }
        ddesc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
        ddesc.deviceLostCallbackInfo.callback = Some(on_device_lost);
        ddesc.deviceLostCallbackInfo.userdata1 = leaked;
        ddesc.uncapturedErrorCallbackInfo.callback = Some(on_uncaptured_error);
        ddesc.uncapturedErrorCallbackInfo.userdata1 = leaked;
        let mut dr = DeviceResult { status: 0, device: null_mut(), message: String::new() };
        let mut cb: WGPURequestDeviceCallbackInfo = zeroed();
        cb.mode = WGPUCallbackMode_WaitAnyOnly;
        cb.callback = Some(on_device);
        cb.userdata1 = &mut dr as *mut DeviceResult as *mut c_void;
        let fut = wgpuAdapterRequestDevice(adapter, &ddesc, cb);
        let mut wait = WGPUFutureWaitInfo { future: fut, completed: 0 };
        if wgpuInstanceWaitAny(instance, 1, &mut wait, BOOT_TIMEOUT_NS) != WGPUWaitStatus_Success || wait.completed == 0
        {
            return Err(fail("requesting the device timed out".into(), adapter));
        }
        if dr.status != WGPURequestDeviceStatus_Success || dr.device.is_null() {
            return Err(fail(format!("device request failed: {}", dr.message), adapter));
        }
        let device = dr.device;
        let queue = wgpuDeviceGetQueue(device);
        let mut dev_limits: WGPULimits = zeroed();
        let limits = if wgpuDeviceGetLimits(device, &mut dev_limits) == WGPUStatus_Success {
            read_limits(&dev_limits)
        } else {
            read_limits(&raw_limits)
        };
        // (A test knob: an engine that has to keep images of more layers than a texture holds is run on any adapter.)
        let mut limits = limits;
        if let Some(layers) = std::env::var("TWILIGHT_MAX_ARRAY_LAYERS").ok().and_then(|v| v.parse().ok()) {
            limits.max_texture_array_layers = layers;
        }
        // (And one whose passes cut their draws, the intermediate storage of a whole draw being more than a binding holds, on draws of any size:
        // the engine behaves as if a storage binding held at most this many bytes. Values below WebGPU's guaranteed 128 MiB are outside what
        // any device has: they test the cuts, not the device; some passes, such as mesh shaders' many tiny pieces, may then outrun the GPU.)
        if let Some(bytes) = std::env::var("TWILIGHT_MAX_STORAGE_BINDING").ok().and_then(|v| v.parse::<u64>().ok()) {
            limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.min(bytes.max(256));
        }
        Ok(Booted { instance, adapter, device, queue, limits, features, info })
    }
}

/// The longest single `wgpuInstanceWaitAny` (longer waits loop, releasing the main lock between slices).
pub const WAIT_SLICE: Duration = Duration::from_millis(20);
