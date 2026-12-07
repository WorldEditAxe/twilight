//! Device extensions that are small objects or queries of their own: calibrated timestamps, validation caches,
//! deferred host operations and device faults.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use vk_types::*;

use crate::device::Device;
use crate::handle::np_handle;
use crate::instance::{DEVICE_ID, DRIVER_VERSION, PIPELINE_CACHE_UUID, VENDOR_ID};
use crate::memory::hash_block;
use crate::util::lock;

// ---------------------------------------------------------------------------------------------------------------
// Calibrated timestamps
// ---------------------------------------------------------------------------------------------------------------

/// The time domains a timestamp can be read in: the device's (the clock `vkCmdWriteTimestamp` reads: the GPU's, or without
/// GPU timestamps the host's real-time clock in nanoseconds, see [`crate::query`]) and the host's monotonic clocks.
pub fn time_domains() -> Vec<VkTimeDomainKHR> {
    // (The domains of a swapchain's present stages and of the swapchain itself are the monotonic raw clock: see
    // [`crate::present_timing`].)
    let mut d = vec![VK_TIME_DOMAIN_DEVICE_KHR, VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT, VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT];
    if clock::AVAILABLE {
        d.extend([VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR]);
    }
    d
}

/// The reading of the clock of `domain` in nanoseconds.
pub fn host_time(domain: VkTimeDomainKHR) -> u64 {
    match domain {
        VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR => clock::monotonic(false),
        VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR | VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT | VK_TIME_DOMAIN_SWAPCHAIN_LOCAL_EXT => clock::monotonic(true),
        _ => crate::query::timestamp_now(),
    }
}

/// Samples the clocks of `domains` as close together as the host allows: the timestamps (in nanoseconds) and the
/// largest deviation between them, which is the time the sampling took (every clock was read within it).
pub fn calibrate(domains: &[VkTimeDomainKHR]) -> Result<(Vec<u64>, u64), VkResult> {
    let supported = time_domains();
    if domains.iter().any(|d| !supported.contains(d)) {
        return Err(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
    let start = std::time::Instant::now();
    let stamps: Vec<u64> = domains.iter().map(|&d| host_time(d)).collect();
    // (A clock reads in whole nanoseconds: two reads of one clock differ by at least one.)
    Ok((stamps, (start.elapsed().as_nanos() as u64).max(1)))
}

/// [`calibrate`] on `dev`: where its timestamps are the GPU's clock, the device's domain is a timestamp the GPU writes now
/// ([`crate::query::gpu_now`]), and the deviation is the time from before it was asked for until it was read back and the
/// host's clocks were read (the GPU wrote it somewhere in between).
pub fn calibrate_on(dev: &Device, domains: &[VkTimeDomainKHR]) -> Result<(Vec<u64>, u64), VkResult> {
    if !crate::query::gpu_timestamps(dev) || !domains.contains(&VK_TIME_DOMAIN_DEVICE_KHR) {
        return calibrate(domains);
    }
    let supported = time_domains();
    if domains.iter().any(|d| !supported.contains(d)) {
        return Err(VK_ERROR_OUT_OF_HOST_MEMORY);
    }
    let start = crate::clock::Instant::now();
    let Some(gpu) = gpu_sample(dev) else { return Err(VK_ERROR_DEVICE_LOST) };
    let stamps: Vec<u64> = domains.iter().map(|&d| if d == VK_TIME_DOMAIN_DEVICE_KHR { gpu } else { host_time(d) }).collect();
    Ok((stamps, (start.elapsed().as_nanos() as u64).max(1)))
}

/// The GPU's clock less the monotonic raw clock, by adapter, as the last reading of the GPU's clock bounds it from below: the GPU
/// wrote its timestamp `g` after the raw clock read `t0` and before it read `t1`, so `g - t1` is at most the true difference. A
/// raw time taken after that reading, moved by it, is then never before `g`, and never after a GPU timestamp read later (the clocks
/// run at one rate): the device's time of a present stage falls between the calibrated timestamps read around it.
static DEVICE_CLOCKS: Mutex<Vec<(usize, i128)>> = Mutex::new(Vec::new());

fn adapter_key(dev: &Device) -> usize {
    Arc::as_ptr(&dev.adapter) as *const () as usize
}

/// [`crate::query::gpu_now`], keeping the bound of the GPU's clock against the raw clock it gives (see [`DEVICE_CLOCKS`]).
fn gpu_sample(dev: &Device) -> Option<u64> {
    let t0 = host_time(VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR);
    let gpu = crate::query::gpu_now(dev)?;
    let t1 = host_time(VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR);
    debug_assert!(t0 <= t1);
    let offset = gpu as i128 - t1 as i128;
    let key = adapter_key(dev);
    let mut clocks = lock(&DEVICE_CLOCKS);
    match clocks.iter_mut().find(|c| c.0 == key) {
        Some(c) => c.1 = offset,
        None => clocks.push((key, offset)),
    }
    Some(gpu)
}

/// How far the device's time domain is from the monotonic raw clock, where the device's timestamps are the GPU's clock (`None`:
/// they are the host's real-time clock, read directly). Read once when nothing has calibrated the adapter yet.
pub fn device_clock_offset(dev: &Device) -> Option<i128> {
    if !crate::query::gpu_timestamps(dev) {
        return None;
    }
    let key = adapter_key(dev);
    if let Some(&(_, o)) = lock(&DEVICE_CLOCKS).iter().find(|c| c.0 == key) {
        return Some(o);
    }
    gpu_sample(dev)?;
    lock(&DEVICE_CLOCKS).iter().find(|c| c.0 == key).map(|c| c.1)
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod clock {
    use std::ffi::c_long;

    #[repr(C)]
    struct Timespec {
        tv_sec: c_long,
        tv_nsec: c_long,
    }

    extern "C" {
        fn clock_gettime(clock: i32, ts: *mut Timespec) -> i32;
    }

    pub const AVAILABLE: bool = true;
    const CLOCK_MONOTONIC: i32 = 1;
    const CLOCK_MONOTONIC_RAW: i32 = 4;

    /// `CLOCK_MONOTONIC` or `CLOCK_MONOTONIC_RAW` in nanoseconds.
    pub fn monotonic(raw: bool) -> u64 {
        let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `ts` is a valid `struct timespec` of this platform (64-bit Linux), and both clocks exist.
        unsafe { clock_gettime(if raw { CLOCK_MONOTONIC_RAW } else { CLOCK_MONOTONIC }, &mut ts) };
        ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
    }
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
mod clock {
    pub const AVAILABLE: bool = false;

    pub fn monotonic(_raw: bool) -> u64 {
        0
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Validation caches
// ---------------------------------------------------------------------------------------------------------------

/// The uuid in the header of a validation cache's data (data of another uuid is not ours and is ignored).
const VALIDATION_CACHE_UUID: [u8; VK_UUID_SIZE] = *b"TwilightVkValidn";
/// `headerSize`, `headerVersion` and the uuid.
const VALIDATION_HEADER_SIZE: usize = 8 + VK_UUID_SIZE;

/// `VkValidationCacheEXT`: the hashes of the shader code the device accepted through it. A module made with the cache
/// (`VkShaderModuleValidationCacheCreateInfoEXT`) adds its code's hash; the data a cache gives out is a header and
/// its hashes, and a cache made from that data knows the same code.
#[derive(Default)]
pub struct ValidationCache {
    hashes: Mutex<BTreeSet<u64>>,
}

np_handle!(ValidationCache, VkValidationCacheEXT);

fn code_hash(words: &[u32]) -> u64 {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    hash_block(&bytes)
}

impl ValidationCache {
    /// A cache holding what `initial` (data of an earlier cache, possibly empty) holds. Data that is not ours, or is
    /// cut, is ignored (the specification lets a cache start empty then).
    pub fn new(initial: &[u8]) -> Arc<ValidationCache> {
        let cache = ValidationCache::default();
        let header_ok = initial.len() >= VALIDATION_HEADER_SIZE
            && u32::from_le_bytes(initial[0..4].try_into().unwrap()) as usize == VALIDATION_HEADER_SIZE
            && u32::from_le_bytes(initial[4..8].try_into().unwrap()) == VK_VALIDATION_CACHE_HEADER_VERSION_ONE_EXT as u32
            && initial[8..VALIDATION_HEADER_SIZE] == VALIDATION_CACHE_UUID;
        if header_ok {
            let mut h = lock(&cache.hashes);
            h.extend(initial[VALIDATION_HEADER_SIZE..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())));
        }
        Arc::new(cache)
    }

    /// Notes that the shader code `words` was accepted.
    pub fn record(&self, words: &[u32]) {
        lock(&self.hashes).insert(code_hash(words));
    }

    /// Whether the cache knows the shader code `words`.
    pub fn knows(&self, words: &[u32]) -> bool {
        lock(&self.hashes).contains(&code_hash(words))
    }

    /// The cache's data: the header, then the hashes in increasing order.
    pub fn data(&self) -> Vec<u8> {
        let hashes = lock(&self.hashes);
        let mut out = Vec::with_capacity(VALIDATION_HEADER_SIZE + hashes.len() * 8);
        out.extend((VALIDATION_HEADER_SIZE as u32).to_le_bytes());
        out.extend((VK_VALIDATION_CACHE_HEADER_VERSION_ONE_EXT as u32).to_le_bytes());
        out.extend(VALIDATION_CACHE_UUID);
        for h in hashes.iter() {
            out.extend(h.to_le_bytes());
        }
        out
    }

    /// Adds what `other` knows (a cache merged into itself changes nothing).
    pub fn merge(&self, other: &ValidationCache) {
        if std::ptr::eq(self, other) {
            return;
        }
        let theirs: Vec<u64> = lock(&other.hashes).iter().copied().collect();
        lock(&self.hashes).extend(theirs);
    }
}

/// Notes a new shader module's code in the validation cache its create info chains, if any.
///
/// # Safety
/// `chain` must be a valid `pNext` chain whose validation cache handle, if any, is live.
pub unsafe fn note_module(chain: *const std::ffi::c_void, words: &[u32]) {
    // SAFETY: per the contract above.
    unsafe {
        if let Some(i) = crate::util::find::<VkShaderModuleValidationCacheCreateInfoEXT>(chain) {
            if i.validationCache.0 != 0 {
                ValidationCache::from_vk(i.validationCache).record(words);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Deferred host operations
// ---------------------------------------------------------------------------------------------------------------

/// `VkDeferredOperationKHR`. The commands that take one finish their work before they return (there are no
/// background threads to hand it to), so an operation is always complete: it holds the result of the command that
/// used it, which `vkGetDeferredOperationResultKHR` gives, and joining it has no work to do.
pub struct DeferredOperation {
    result: Mutex<VkResult>,
}

np_handle!(DeferredOperation, VkDeferredOperationKHR);

impl DeferredOperation {
    pub fn new() -> Arc<DeferredOperation> {
        Arc::new(DeferredOperation { result: Mutex::new(VK_SUCCESS) })
    }

    pub fn result(&self) -> VkResult {
        *lock(&self.result)
    }
}

/// Runs a command's work under the deferred operation `op` (null: none) the command was given. The work runs now; the
/// result goes to the operation, and a command that succeeded reports that it was not deferred.
pub fn run_deferred(op: VkDeferredOperationKHR, work: impl FnOnce() -> VkResult) -> VkResult {
    let r = work();
    if op.0 == 0 {
        return r;
    }
    // SAFETY: a live deferred operation handle.
    *lock(&unsafe { DeferredOperation::from_vk(op) }.result) = r;
    if r == VK_SUCCESS {
        VK_OPERATION_NOT_DEFERRED_KHR
    } else {
        r
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Device faults
// ---------------------------------------------------------------------------------------------------------------

/// Whether the report of a lost device was given out (`vkGetDeviceFaultReportsKHR` gives each report once).
#[derive(Default)]
pub struct FaultState {
    taken: AtomicBool,
    reported: AtomicBool,
}

impl FaultState {
    pub fn is_taken(&self) -> bool {
        self.taken.load(Ordering::Acquire)
    }

    pub fn take(&self) {
        self.taken.store(true, Ordering::Release);
    }

    /// `true` for the first call only (the loss is told to the debug report callbacks once).
    pub fn first_report(&self) -> bool {
        !self.reported.swap(true, Ordering::AcqRel)
    }
}

/// The description of the fault a lost device suffered (`None`: the device is not lost). WebGPU says only that the
/// device was lost and why, so there are no addresses and no vendor information to report.
pub fn fault_description(dev: &Device) -> Option<String> {
    let Some(lost) = dev.adapter.device_lost() else {
        return dev.abort_lost().then(|| "a shader aborted".to_string());
    };
    Some(match (lost.destroyed, lost.message.is_empty()) {
        (true, true) => "device destroyed".to_string(),
        (true, false) => format!("device destroyed: {}", lost.message),
        (false, true) => "device lost".to_string(),
        (false, false) => format!("device lost: {}", lost.message),
    })
}

/// The vendor binary of a fault: the standard header (`VkDeviceFaultVendorBinaryHeaderVersionOneKHR`) with the identity of
/// the device, then the application's name as the string the header points to (offset 0: none). The application's version and
/// the engine's name and version are not kept by the instance, so those fields are 0.
fn vendor_binary(application: &str, api_version: u32) -> Vec<u8> {
    let size = std::mem::size_of::<VkDeviceFaultVendorBinaryHeaderVersionOneKHR>();
    let header = VkDeviceFaultVendorBinaryHeaderVersionOneKHR {
        headerSize: size as u32,
        headerVersion: VK_DEVICE_FAULT_VENDOR_BINARY_HEADER_VERSION_ONE_KHR,
        vendorID: VENDOR_ID,
        deviceID: DEVICE_ID,
        driverVersion: DRIVER_VERSION,
        pipelineCacheUUID: PIPELINE_CACHE_UUID,
        applicationNameOffset: if application.is_empty() { 0 } else { size as u32 },
        applicationVersion: 0,
        engineNameOffset: 0,
        engineVersion: 0,
        apiVersion: api_version,
    };
    // SAFETY: a C structure of integers and a byte array, without padding.
    let mut bytes = unsafe { std::slice::from_raw_parts(&header as *const _ as *const u8, size) }.to_vec();
    if !application.is_empty() {
        bytes.extend_from_slice(application.as_bytes());
        bytes.push(0);
    }
    bytes
}

/// The vendor binary of the fault a lost device suffered (empty: the device is not lost).
pub fn fault_vendor_binary(dev: &Device) -> Vec<u8> {
    if fault_description(dev).is_none() {
        return Vec::new();
    }
    let instance = &dev.physical.instance;
    vendor_binary(&instance.app_name, instance.api_version)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_vendor_binary_is_the_header_and_the_name_it_points_to() {
        let named = vendor_binary("app", VK_API_VERSION_1_3);
        let header = std::mem::size_of::<VkDeviceFaultVendorBinaryHeaderVersionOneKHR>();
        assert_eq!(named.len(), header + 4);
        let word = |at: usize| u32::from_le_bytes(named[at..at + 4].try_into().unwrap());
        // (headerSize, headerVersion, vendorID, deviceID, driverVersion; then the 16 bytes of the cache UUID.)
        assert_eq!((word(0), word(4), word(8), word(12), word(16)), (header as u32, 1, VENDOR_ID, DEVICE_ID, DRIVER_VERSION));
        assert_eq!(&named[20..36], &PIPELINE_CACHE_UUID);
        // (applicationNameOffset, applicationVersion, engineNameOffset, engineVersion, apiVersion.)
        assert_eq!((word(36), word(40), word(44), word(48), word(52)), (header as u32, 0, 0, 0, VK_API_VERSION_1_3));
        assert_eq!(&named[header..], b"app\0");
        // No name: no string, and the offset says so.
        let unnamed = vendor_binary("", VK_API_VERSION_1_0);
        assert_eq!(unnamed.len(), header);
        assert_eq!(u32::from_le_bytes(unnamed[36..40].try_into().unwrap()), 0);
    }

    #[test]
    fn a_device_that_is_not_lost_has_no_vendor_binary() {
        let (dev, _null) = crate::testutil::test_device_null();
        assert!(fault_vendor_binary(&dev).is_empty());
    }

    #[test]
    fn the_device_domain_comes_first_and_every_domain_samples() {
        let domains = time_domains();
        assert_eq!(domains[0], VK_TIME_DOMAIN_DEVICE_KHR);
        let (stamps, deviation) = calibrate(&domains).unwrap();
        assert_eq!(stamps.len(), domains.len());
        assert!(deviation >= 1);
        assert!(stamps.iter().all(|&s| s != 0));
        // asking for a domain the device lacks fails
        assert!(calibrate(&[VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR]).is_err());
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn monotonic_clocks_advance() {
        let (a, _) = calibrate(&[VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR, VK_TIME_DOMAIN_DEVICE_KHR]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let (b, _) = calibrate(&[VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR, VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR, VK_TIME_DOMAIN_DEVICE_KHR]).unwrap();
        for i in 0..3 {
            let d = b[i] - a[i];
            assert!((1_000_000..5_000_000_000).contains(&d), "domain {i} advanced {d} ns in 2 ms");
        }
    }

    #[test]
    fn a_validation_cache_round_trips_its_data() {
        let cache = ValidationCache::new(&[]);
        let code = [0x0723_0203u32, 0x0001_0600, 7, 8, 0];
        assert!(!cache.knows(&code));
        cache.record(&code);
        assert!(cache.knows(&code));
        let data = cache.data();
        assert_eq!(data.len(), VALIDATION_HEADER_SIZE + 8);
        assert_eq!(u32::from_le_bytes(data[0..4].try_into().unwrap()), VALIDATION_HEADER_SIZE as u32);
        assert_eq!(u32::from_le_bytes(data[4..8].try_into().unwrap()), 1);
        let copy = ValidationCache::new(&data);
        assert!(copy.knows(&code));
        assert_eq!(copy.data(), data);
        assert!(!copy.knows(&[1, 2, 3]));
    }

    #[test]
    fn foreign_or_cut_data_starts_an_empty_cache() {
        let cache = ValidationCache::new(&[]);
        cache.record(&[1, 2, 3]);
        let mut data = cache.data();
        let empty = ValidationCache::new(&[]).data();
        let mut other_uuid = data.clone();
        other_uuid[8] ^= 0xFF;
        assert_eq!(ValidationCache::new(&other_uuid).data(), empty);
        assert_eq!(ValidationCache::new(&data[..10]).data(), empty);
        // a cut hash is dropped, the whole ones before it stay
        cache.record(&[4, 5, 6]);
        data = cache.data();
        assert_eq!(ValidationCache::new(&data[..data.len() - 3]).data().len(), VALIDATION_HEADER_SIZE + 8);
    }

    #[test]
    fn merging_unites_the_caches() {
        let (a, b) = (ValidationCache::new(&[]), ValidationCache::new(&[]));
        a.record(&[1]);
        b.record(&[2]);
        b.record(&[1]);
        a.merge(&b);
        assert!(a.knows(&[1]) && a.knows(&[2]));
        assert_eq!(a.data().len(), VALIDATION_HEADER_SIZE + 16);
        a.merge(&a);
        assert_eq!(a.data().len(), VALIDATION_HEADER_SIZE + 16);
        assert!(!b.knows(&[3]));
    }

    #[test]
    fn deferred_operations_complete_at_once_and_keep_the_result() {
        let op = DeferredOperation::new();
        let handle = op.clone().into_vk();
        assert_eq!(op.result(), VK_SUCCESS);
        // no operation: the work's result comes back as it is
        assert_eq!(run_deferred(VkDeferredOperationKHR(0), || VK_SUCCESS), VK_SUCCESS);
        assert_eq!(run_deferred(handle, || VK_SUCCESS), VK_OPERATION_NOT_DEFERRED_KHR);
        assert_eq!(op.result(), VK_SUCCESS);
        assert_eq!(run_deferred(handle, || VK_ERROR_OUT_OF_HOST_MEMORY), VK_ERROR_OUT_OF_HOST_MEMORY);
        assert_eq!(op.result(), VK_ERROR_OUT_OF_HOST_MEMORY);
        // SAFETY: the handle was made above and is destroyed once.
        unsafe { DeferredOperation::destroy_vk(handle) };
    }

    #[test]
    fn a_device_that_is_not_lost_has_no_fault() {
        let (dev, _null) = crate::testutil::test_device_null();
        assert_eq!(fault_description(&dev), None);
    }

    #[test]
    fn a_fault_is_given_out_once_and_told_to_the_callbacks_once() {
        let faults = FaultState::default();
        assert!(!faults.is_taken());
        assert!(faults.first_report());
        assert!(!faults.first_report());
        faults.take();
        assert!(faults.is_taken());
    }
}
