//! The `twilight_gpu` import module, as safe wrappers.
//!
//! On wasm32 the functions are imports implemented by `js/gpu-imports.mjs`; on every other target they are
//! stubs that panic, so the crate type-checks (and its pure logic is unit-tested) on the host. Pointers are
//! linear-memory offsets: the JS side reads (or, for `*_take` / `lost_message` / `take_error` / `adapter_info`,
//! writes) exactly the `len` bytes the wrappers pass, and keeps no pointer after the call returns.

#[cfg(target_arch = "wasm32")]
mod sys {
    #[link(wasm_import_module = "twilight_gpu")]
    extern "C" {
        pub fn create(kind: u32, id: u32, words: *const u32, nwords: u32);
        pub fn release(kind: u32, id: u32);
        pub fn write_buffer(buffer: u32, offset: f64, data: *const u8, len: u32);
        pub fn submit(words: *const u32, nwords: u32, nwrites: u32, writes: *const u32);
        pub fn readback(id: u32, future: u32, words: *const u32, nwords: u32);
        pub fn readback_take(id: u32, dst: *mut u8, len: u32) -> i32;
        pub fn readback_release(id: u32);
        pub fn on_submitted_work_done(future: u32);
        pub fn future_state(future: u32) -> i32;
        pub fn future_time(future: u32) -> f64;
        pub fn wait(future: u32, timeout_ms: f64) -> i32;
        pub fn future_release(future: u32);
        pub fn device_lost() -> i32;
        pub fn lost_message(dst: *mut u8, cap: u32) -> i32;
        pub fn take_error(dst: *mut u8, cap: u32) -> i32;
        pub fn limit(index: u32) -> f64;
        pub fn has_feature(feature: u32) -> i32;
        pub fn adapter_info(field: u32, dst: *mut u8, cap: u32) -> i32;
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(unused_variables, clippy::missing_safety_doc)]
mod sys {
    macro_rules! stubs {
        ($(fn $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)?;)*) => {$(
            pub unsafe fn $name($($a: $t),*) $(-> $r)? {
                panic!(concat!("gpu-web: import `", stringify!($name), "` is only available on wasm32"))
            }
        )*};
    }
    stubs! {
        fn create(kind: u32, id: u32, words: *const u32, nwords: u32);
        fn release(kind: u32, id: u32);
        fn write_buffer(buffer: u32, offset: f64, data: *const u8, len: u32);
        fn submit(words: *const u32, nwords: u32, nwrites: u32, writes: *const u32);
        fn readback(id: u32, future: u32, words: *const u32, nwords: u32);
        fn readback_take(id: u32, dst: *mut u8, len: u32) -> i32;
        fn readback_release(id: u32);
        fn on_submitted_work_done(future: u32);
        fn future_state(future: u32) -> i32;
        fn future_time(future: u32) -> f64;
        fn wait(future: u32, timeout_ms: f64) -> i32;
        fn future_release(future: u32);
        fn device_lost() -> i32;
        fn lost_message(dst: *mut u8, cap: u32) -> i32;
        fn take_error(dst: *mut u8, cap: u32) -> i32;
        fn limit(index: u32) -> f64;
        fn has_feature(feature: u32) -> i32;
        fn adapter_info(field: u32, dst: *mut u8, cap: u32) -> i32;
    }
}

/// Calls an import. The imports take plain integers, or a pointer + length of a live slice that the host reads
/// or writes within bounds during the call only.
macro_rules! call {
    ($e:expr) => {
        // SAFETY: see the module documentation: the host honors the pointer and length it is given.
        unsafe { $e }
    };
}

/// Creates object `id` of `kind` from an encoded descriptor.
pub fn create(kind: u32, id: u32, words: &[u32]) {
    call!(sys::create(kind, id, words.as_ptr(), words.len() as u32))
}

pub fn release(kind: u32, id: u32) {
    call!(sys::release(kind, id))
}

pub fn write_buffer(buffer: u32, offset: u64, data: &[u8]) {
    call!(sys::write_buffer(buffer, offset as f64, data.as_ptr(), data.len() as u32))
}

/// `writes`: 5 words per write (buffer, offset lo, offset hi, data ptr, len).
pub fn submit(words: &[u32], writes: &[u32]) {
    call!(sys::submit(words.as_ptr(), words.len() as u32, (writes.len() / 5) as u32, writes.as_ptr()))
}

pub fn readback(id: u32, future: u32, words: &[u32]) {
    call!(sys::readback(id, future, words.as_ptr(), words.len() as u32))
}

/// Copies the mapped data into `dst` and frees the staging buffer: true on success.
pub fn readback_take(id: u32, dst: &mut [u8]) -> bool {
    call!(sys::readback_take(id, dst.as_mut_ptr(), dst.len() as u32) == 1)
}

pub fn readback_release(id: u32) {
    call!(sys::readback_release(id))
}

pub fn on_submitted_work_done(future: u32) {
    call!(sys::on_submitted_work_done(future))
}

/// 0 pending, 1 completed, 2 failed or unknown.
pub fn future_state(future: u32) -> i32 {
    call!(sys::future_state(future))
}

/// When the future completed: milliseconds on the page's clock (`performance.timeOrigin + performance.now()` when its
/// promise resolved), NaN when it has not completed or is unknown.
pub fn future_time(future: u32) -> f64 {
    call!(sys::future_time(future))
}

/// 0 completed, 1 timed out, 2 would block, 3 device lost (suspends the wasm stack under JSPI).
pub fn wait(future: u32, timeout_ms: f64) -> i32 {
    call!(sys::wait(future, timeout_ms))
}

pub fn future_release(future: u32) {
    call!(sys::future_release(future))
}

/// 0 alive, 1 lost, 2 destroyed.
pub fn device_lost() -> i32 {
    call!(sys::device_lost())
}

fn string_from(f: impl FnOnce(*mut u8, u32) -> i32) -> Option<String> {
    let mut buf = vec![0u8; 1024];
    let n = f(buf.as_mut_ptr(), buf.len() as u32);
    if n < 0 {
        return None;
    }
    buf.truncate((n as usize).min(1024));
    Some(String::from_utf8_lossy(&buf).into_owned())
}

pub fn lost_message() -> String {
    string_from(|p, n| call!(sys::lost_message(p, n))).unwrap_or_default()
}

/// The oldest uncaptured error, if any.
pub fn take_error() -> Option<String> {
    string_from(|p, n| call!(sys::take_error(p, n)))
}

pub fn limit(index: u32) -> f64 {
    call!(sys::limit(index))
}

pub fn has_feature(feature: u32) -> bool {
    call!(sys::has_feature(feature) != 0)
}

/// 0 vendor, 1 architecture, 2 device, 3 description, 4 backend, 5 browser, 6 subgroup min size, 7 subgroup max size
/// (the sizes as decimal text, empty when the browser does not tell them).
pub fn adapter_info(field: u32) -> String {
    string_from(|p, n| call!(sys::adapter_info(field, p, n))).unwrap_or_default()
}
