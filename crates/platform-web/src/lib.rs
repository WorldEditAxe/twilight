//! The browser platform layer: the wasm module's exports.
//!
//! The module has both APIs over one WebGPU device: every `gl*` entry point of `gl-api` and every `vk*` entry point of
//! `vk-api` (both re-exported below so the cdylib exports them; the Vulkan engine gets the same adapter as the GL contexts,
//! see [`twilight_init`]). Besides them it exports
//! a small `twilight_*` control surface used by `js/loader.mjs` and `js/facade.mjs`: initialisation, context
//! management, linear-memory allocation for pointer arguments, the `glGet*v` value count, and the counters of
//! unimplemented commands. All of it is plain integers and floats (no wasm-bindgen).

use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

use gl_api::gen::commands::COMMAND_NAMES;
use gl_api::runtime;
use gl_core::{ContextAttribs, GlError, Profile};
use gpu::SharedAdapter;

mod hooks;
pub mod surface;

// Referencing the generated entry points keeps them (and their `#[no_mangle]` exports) in the cdylib.
pub use gl_api::gen::entry::*;
pub use vk_api::gen::entry::*;
pub use vk_api::icd::*;

static ADAPTER: OnceLock<SharedAdapter> = OnceLock::new();
/// The same adapter as its type (its deferred-wait bookkeeping, [`twilight_vk_defer_end`]).
static WEB_ADAPTER: OnceLock<Arc<gpu_web::WebAdapter>> = OnceLock::new();

/// A page has no window system: what vkQueuePresentKHR presents, the page shows from the swapchain image's texture. So a present
/// reads nothing back: the readback is a copy of the whole image and a round trip to the GPU for every frame, which in a
/// fullscreen canvas takes longer than the frame.
struct PageShowsFrames;

impl vk_api::vk_core::wsi::Presenter for PageShowsFrames {
    fn wants(&self, _: &vk_api::vk_core::wsi::SurfaceKind) -> bool {
        false
    }

    fn present(&self, _: &vk_api::vk_core::wsi::Surface, _: &vk_api::vk_core::wsi::Frame) {}
}

/// Select native f16 or binary16 emulation for shaders compiled in this context.
#[no_mangle]
pub extern "C" fn twilight_shader_f16_enabled(enabled: u32) {
    runtime::with_context(runtime::current(), |ctx| ctx.set_shader_f16_enabled(enabled != 0));
}

/// Number of command buffers submitted by the current context.
#[no_mangle]
pub extern "C" fn twilight_submit_count() -> u64 {
    gl_api::runtime::with_context(gl_api::runtime::current(), |ctx| ctx.submit_count()).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn twilight_draw_cache_size(kind: u32) -> usize {
    runtime::with_context(runtime::current(), |ctx| {
        let (pipelines, bindings) = ctx.draw_cache_sizes();
        match kind { 0 => pipelines, 1 => bindings, _ => 0 }
    }).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn twilight_encoded_passes() -> u32 {
    runtime::with_context(runtime::current(), |ctx| ctx.encoded_passes()).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn twilight_peak_transient_buffer_bytes() -> u64 {
    runtime::with_context(runtime::current(), |ctx| ctx.peak_transient_buffer_bytes()).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn twilight_feedback_copy_allocations() -> u64 {
    runtime::with_context(runtime::current(), |ctx| ctx.feedback_copy_allocations()).unwrap_or(0)
}

/// The time Vulkan programs spent in the entry points that wait for the GPU or hand it work (`vk_core::apitime`): for each
/// entry (submit, present, acquire, wait_for_fences, fence_status, reset_fences, wait_idle, wait_for_present, wait_semaphores,
/// query_results), its calls and milliseconds since the first call of this, which turns the counting on, written as pairs
/// of f64 to `out` (room for `max` pairs). Returns the number of entries.
#[no_mangle]
pub extern "C" fn twilight_vk_api_time(out: *mut f64, max: u32) -> u32 {
    let totals = vk_api::vk_core::apitime::totals();
    let n = totals.len().min(max as usize);
    for (i, (calls, nanos)) in totals.iter().take(n).enumerate() {
        // SAFETY: the caller gives room for `max` pairs.
        unsafe {
            *out.add(2 * i) = *calls as f64;
            *out.add(2 * i + 1) = *nanos as f64 / 1e6;
        }
    }
    totals.len() as u32
}

/// Advances coherent mapping readbacks without submitting or blocking.
#[no_mangle]
pub extern "C" fn twilight_poll_buffer_mappings() {
    gl_api::runtime::with_context(gl_api::runtime::current(), |ctx| ctx.poll_buffer_mappings());
}

/// Metadata of a live mapped pointer: field 0 name, 1 buffer offset, 2 access flags.
#[no_mangle]
pub extern "C" fn twilight_buffer_mapping_info(address: usize, field: u32) -> u64 {
    gl_api::runtime::with_context(gl_api::runtime::current(), |ctx| ctx.buffer_mapping_info(address).map_or(0, |(name, offset, access)| {
        match field { 0 => u64::from(name), 1 => offset, 2 => u64::from(access), _ => 0 }
    })).unwrap_or(0)
}

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "twilight_platform")]
extern "C" {
    /// `performance.timeOrigin + performance.now()` in milliseconds.
    fn now_ms() -> f64;
    /// Reads `len` bytes of client memory at address `addr` (linear memory offset), writing them to `dst`.
    /// Returns the number of bytes actually read (0 if unavailable).
    fn read_client_memory(addr: usize, len: usize, dst: *mut u8) -> usize;
    /// Waits `ms` milliseconds (a JSPI-suspending import: the page's event loop runs meanwhile; returns at once without JSPI).
    fn sleep_ms(ms: f64);
}

/// The Vulkan engine's sleep (its polling waits: fences armed later, timeline semaphores).
#[cfg(target_arch = "wasm32")]
fn browser_sleep(ns: u64) {
    // SAFETY: a plain import taking a number.
    unsafe { sleep_ms(ns as f64 / 1e6) }
}

/// The browser clock for `GL_TIME_ELAPSED` / `GL_TIMESTAMP` queries and performance monitors (nanoseconds since the epoch).
#[cfg(target_arch = "wasm32")]
fn browser_now_ns() -> u64 {
    // SAFETY: a plain import taking no arguments and returning a number.
    let ms = unsafe { now_ms() };
    (ms * 1e6).max(0.0) as u64
}

thread_local! {
    static VK_BLOCKING: RefCell<Vec<gpu::BlockingScope>> = const { RefCell::new(Vec::new()) };
}

/// Opens a "blocking allowed" scope around a Vulkan command (js/loader.mjs calls it before every `vk*` export but the
/// recording ones, which it wraps in `WebAssembly.promising`): the engine waits for the GPU wherever it needs to, as over
/// Dawn, and the wait suspends the wasm stack.
#[no_mangle]
pub extern "C" fn twilight_blocking_begin() {
    VK_BLOCKING.with(|v| v.borrow_mut().push(gpu::allow_blocking()));
}

/// Closes the scope of [`twilight_blocking_begin`].
#[no_mangle]
pub extern "C" fn twilight_blocking_end() {
    VK_BLOCKING.with(|v| drop(v.borrow_mut().pop()));
}

thread_local! {
    static VK_DEFER: RefCell<Vec<gpu::DeferScope>> = const { RefCell::new(Vec::new()) };
}

/// Opens a deferred-wait scope around a Vulkan command (js/vulkan.mjs without JSPI, instead of [`twilight_blocking_begin`]):
/// a wait that cannot complete now makes the command return early, and [`twilight_vk_defer_end`] says what to await.
/// `again`: 1 when this is the same command run again after a restart (it gets back the readbacks and futures the last run
/// made), 0 for a new command (what a run that was not followed by its restart left is released).
#[no_mangle]
pub extern "C" fn twilight_vk_defer_begin(again: i32) {
    if again == 0 {
        if let Some(a) = WEB_ADAPTER.get() {
            a.defer_finish(false);
        }
    }
    VK_DEFER.with(|v| v.borrow_mut().push(gpu::defer()));
}

/// Closes the scope of [`twilight_vk_defer_begin`]. Writes the ids of the futures to await (at most `cap`) to `dst` and
/// returns `count << 2 | fatal << 1 | restart`: `restart`, run the command again once one of the futures completes (what it
/// did is to be done again); `fatal`, the command had to wait where it cannot be run again (after it submitted GPU work: it
/// needs JSPI); neither, the command is complete and its caller awaits all the futures before it returns.
///
/// # Safety
/// `dst` points to `cap` writable `u32`s.
#[no_mangle]
pub unsafe extern "C" fn twilight_vk_defer_end(dst: *mut u32, cap: u32) -> u32 {
    let (futures, restart, fatal) = gpu::take_deferred();
    let restart = restart && !fatal;
    if let Some(a) = WEB_ADAPTER.get() {
        a.defer_finish(restart);
    }
    VK_DEFER.with(|v| drop(v.borrow_mut().pop()));
    let n = futures.len().min(cap as usize);
    for (i, f) in futures.iter().take(n).enumerate() {
        // SAFETY: per the contract.
        unsafe { dst.add(i).write(*f as u32) };
    }
    (n as u32) << 2 | u32::from(fatal) << 1 | u32::from(restart)
}

/// Creates the WebGPU adapter (reads limits and features through the `twilight_gpu` imports) once.
/// Returns 1 on success. Call it first, after instantiation.
#[no_mangle]
pub extern "C" fn twilight_init() -> i32 {
    #[cfg(target_arch = "wasm32")]
    {
        gl_core::clock::set_clock(browser_now_ns);
        gpu::set_sleeper(browser_sleep);
    }
    let web = WEB_ADAPTER.get_or_init(|| Arc::new(gpu_web::WebAdapter::new()));
    ADAPTER.get_or_init(|| web.clone() as SharedAdapter);
    // The Vulkan instances get the GL contexts' adapter: one WebGPU device for both APIs.
    vk_api::vk_core::adapter::set_adapter_provider(|| ADAPTER.get().cloned());
    // (A browser's WebGPU rejects `enable chromium_disable_uniformity_analysis`: the shaders keep to WGSL's uniformity analysis.)
    vk_api::vk_core::adapter::set_uniformity_opt_out(false);
    vk_api::vk_core::wsi::set_presenter(Some(Arc::new(PageShowsFrames)));
    // The page's window system for the function pointers of vkGet*ProcAddr (hooks.rs).
    hooks::install();
    1
}

/// Creates a context. `profile`: 0 core, 1 compatibility, 2 ES. `flags`: 2048 native ES (`api: 'gles'`), 4096/8192 clientArrays on/off, 16384/32768 defaultVertexArray on/off, 64 antialias, 128 no preserveDrawingBuffer, 1 debug, 2 forward compatible, 4 no depth buffer,
/// 8 no stencil buffer, 16 no CPU buffer shadows, 32 no alpha channel (RGB8 back buffer), 65536 readClientMemory callback registered; by default the default framebuffer has all of them.
/// `share`: a context handle to share objects with, or 0. Returns the handle (>= 1), or 0 on failure.
#[no_mangle]
pub extern "C" fn twilight_context_create(
    width: u32,
    height: u32,
    profile: u32,
    major: u32,
    minor: u32,
    flags: u32,
    share: u32,
) -> u32 {
    create(width, height, profile, major, minor, flags, share, Vec::new())
}

/// [`twilight_context_create`] with lowered device limits: `limits_ptr` / `limits_len` is a UTF-8 string of
/// `name=value` pairs separated by `;` (WebGPU limit names, see [`twilight_limits_check`]). Fails (0) on a bad string.
///
/// # Safety
/// `limits_ptr` points to `limits_len` readable bytes (or is null with length 0).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn twilight_context_create_ex(
    width: u32,
    height: u32,
    profile: u32,
    major: u32,
    minor: u32,
    flags: u32,
    share: u32,
    limits_ptr: *const u8,
    limits_len: u32,
) -> u32 {
    let Some(limits) = parse_limits(limits_ptr, limits_len) else { return 0 };
    create(width, height, profile, major, minor, flags, share, limits)
}

/// Checks a limits string for [`twilight_context_create_ex`]: 1 when every name is a known WebGPU limit and every
/// value a non-negative integer, else 0.
///
/// # Safety
/// As for [`twilight_context_create_ex`].
#[no_mangle]
pub unsafe extern "C" fn twilight_limits_check(limits_ptr: *const u8, limits_len: u32) -> i32 {
    parse_limits(limits_ptr, limits_len).is_some() as i32
}

fn parse_limits(ptr: *const u8, len: u32) -> Option<Vec<(usize, u64)>> {
    if ptr.is_null() || len == 0 {
        return Some(Vec::new());
    }
    // SAFETY: the callers' contract: `ptr` points to `len` readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    gpu::Limits::parse_overrides(std::str::from_utf8(bytes).ok()?).ok()
}

/// An optional boolean option encoded as an "on" bit and an "off" bit of the context flags (neither: unset).
fn tri(flags: u32, on: u32, off: u32) -> Option<bool> {
    if flags & on != 0 {
        Some(true)
    } else if flags & off != 0 {
        Some(false)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn create(width: u32, height: u32, profile: u32, major: u32, minor: u32, flags: u32, share: u32, limits_override: Vec<(usize, u64)>) -> u32 {
    let Some(adapter) = ADAPTER.get() else { return 0 };
    let profile = match profile {
        0 => Profile::Core,
        1 => Profile::Compatibility,
        2 => Profile::Es,
        _ => return 0,
    };
    let attribs = ContextAttribs {
        profile,
        major,
        minor,
        width,
        height,
        debug: flags & 1 != 0,
        forward_compatible: flags & 2 != 0,
        depth: flags & 4 == 0,
        stencil: flags & 8 == 0,
        alpha: flags & 32 == 0,
        shadow_buffers: flags & 16 == 0,
        // 64: `antialias` (a 4x multisampled default framebuffer), 128: `preserveDrawingBuffer: false`.
        samples: if flags & 64 != 0 { 4 } else { 0 },
        preserve_drawing_buffer: flags & 128 == 0,
        limits_override,
        // `api: 'gles'` with the ES profile: a native OpenGL ES context (the TS `nativeES`); the explicit
        // `clientArrays` / `defaultVertexArray` options are tri-state (unset: the flavour's default).
        api_gles: flags & 2048 != 0,
        client_arrays: tri(flags, 4096, 8192),
        default_vertex_array: tri(flags, 16384, 32768),
        read_client_memory_id: if flags & 65536 != 0 { Some(1) } else { None },
        ..ContextAttribs::default()
    };
    // (OpenGL requires GL_DEPTH32F_STENCIL8; the Vulkan engine has the adapter as it is.)
    static GL_ADAPTER: OnceLock<SharedAdapter> = OnceLock::new();
    let adapter = GL_ADAPTER.get_or_init(|| gpu::for_opengl(adapter.clone()));
    let ctx = runtime::create_context(adapter.clone(), &attribs, share).unwrap_or(0);

    // If readClientMemory is requested, set up the callback
    #[cfg(target_arch = "wasm32")]
    if ctx != 0 && flags & 65536 != 0 {
        runtime::with_context(ctx, |c| {
            c.set_read_client_memory(Some(Arc::new(|addr: usize, len: usize| -> Option<Vec<u8>> {
                let mut buffer = vec![0u8; len];
                // SAFETY: buffer has `len` writable bytes; read_client_memory is a safe import.
                let read = unsafe { read_client_memory(addr, len, buffer.as_mut_ptr()) };
                if read == 0 {
                    None
                } else {
                    buffer.truncate(read);
                    Some(buffer)
                }
            })));
        });
    }

    ctx
}

/// Destroys a context. Returns 1 when the handle was valid.
#[no_mangle]
pub extern "C" fn twilight_context_destroy(ctx: u32) -> i32 {
    runtime::destroy_context(ctx) as i32
}

/// Makes `ctx` current (0 releases). Returns 1 on success.
#[no_mangle]
pub extern "C" fn twilight_make_current(ctx: u32) -> i32 {
    runtime::make_current(ctx) as i32
}

/// Resizes the default framebuffer of `ctx`. Returns 1 on success.
#[no_mangle]
pub extern "C" fn twilight_resize(ctx: u32, width: u32, height: u32) -> i32 {
    runtime::with_context(ctx, |c| c.resize(width, height)).is_some() as i32
}

/// `swapBuffers` of `ctx`'s default framebuffer (a double-buffered one shows its back buffer; without
/// `preserveDrawingBuffer` the back buffer is cleared afterwards) and submits the pending work. Returns 1 on success.
#[no_mangle]
pub extern "C" fn twilight_swap_buffers(ctx: u32, exchange: i32) -> i32 {
    runtime::with_context(ctx, |c| c.swap_buffers(exchange != 0)).is_some() as i32
}

/// Allocates `size` bytes of linear memory (8-aligned) for the JS side; 0 on failure.
#[no_mangle]
pub extern "C" fn twilight_alloc(size: u32) -> *mut u8 {
    match Layout::from_size_align(size.max(1) as usize, 8) {
        // SAFETY: the layout has a non-zero size.
        Ok(layout) => unsafe { alloc(layout) },
        Err(_) => std::ptr::null_mut(),
    }
}

/// Frees memory from [`twilight_alloc`] (`size` as passed there).
///
/// # Safety
/// `ptr` came from `twilight_alloc(size)` and is not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn twilight_free(ptr: *mut u8, size: u32) {
    if ptr.is_null() {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(size.max(1) as usize, 8) {
        // SAFETY: per the contract, `ptr` was allocated with this layout.
        unsafe { dealloc(ptr, layout) };
    }
}

/// Exact client allocation for an imaging getter, including pixel pack skips and alignment.
#[no_mangle]
pub extern "C" fn twilight_imaging_pack_bytes(kind: u32, target: u32, format: u32, type_: u32, column: u32) -> u32 {
    runtime::with_context(runtime::current(), |c| {
        let bytes = match kind {
            0 => c.color_table_pack_bytes(target, format, type_),
            1 => c.convolution_filter_pack_bytes(target, format, type_),
            2 => {
                let (row, col) = c.separable_filter_pack_bytes(target, format, type_);
                if column != 0 { col } else { row }
            }
            3 => c.histogram_pack_bytes(target, format, type_),
            4 => c.minmax_pack_bytes(target, format, type_),
            _ => 0,
        };
        u32::try_from(bytes).unwrap_or(u32::MAX)
    }).unwrap_or(0)
}

/// How many values `glGet*v(pname)` writes on the current context, or -1 when invalid.
#[no_mangle]
pub extern "C" fn twilight_value_count(pname: u32) -> i32 {
    runtime::with_context(runtime::current(), |c| gl_api::imp::value_count(c, pname)).unwrap_or(-1)
}

/// How many values `glGet*i_v(pname, index)` writes on the current context, or -1 when invalid.
#[no_mangle]
pub extern "C" fn twilight_value_count_indexed(pname: u32, index: u32) -> i32 {
    runtime::with_context(runtime::current(), |c| gl_api::imp::value_count_indexed(c, pname, index)).unwrap_or(-1)
}

thread_local! {
    /// The message of the error last returned by [`twilight_take_error`].
    static LAST_ERROR_MESSAGE: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Takes the newest GL error recorded on the current context since the last call (the facade's `throwOnError`
/// polls it after each command). Returns its code, 0 when there is none; its message is then available from
/// [`twilight_error_message`]. The error stays in the `glGetError` flags.
#[no_mangle]
pub extern "C" fn twilight_take_error() -> u32 {
    let e = runtime::with_context(runtime::current(), |c| c.take_last_error()).flatten();
    match e {
        Some(e) => {
            LAST_ERROR_MESSAGE.with(|m| *m.borrow_mut() = e.message.into_owned());
            e.code
        }
        None => 0,
    }
}

/// Copies the message of the error last taken with [`twilight_take_error`] into `dst` (at most `cap` bytes) and
/// returns its length in bytes (the full length, which may exceed `cap`).
///
/// # Safety
/// `dst` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_error_message(dst: *mut u8, cap: u32) -> u32 {
    LAST_ERROR_MESSAGE.with(|m| {
        let m = m.borrow();
        let n = m.len().min(cap as usize);
        // SAFETY: `dst` has room for `cap >= n` bytes.
        unsafe { std::ptr::copy_nonoverlapping(m.as_ptr(), dst, n) };
        m.len() as u32
    })
}

/// Records a GL error on the current context from the facade (a pointer argument it cannot pass on, such as a
/// `data` array shorter than `size`). `msg` points to `len` bytes of UTF-8.
///
/// # Safety
/// `msg` points to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_raise_error(code: u32, msg: *const u8, len: u32) {
    let text = if msg.is_null() {
        String::new()
    } else {
        // SAFETY: per the contract.
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(msg, len as usize) }).into_owned()
    };
    runtime::with_context(runtime::current(), |c| c.error(GlError { code, message: text.into() }));
}

/// Switches the try-synchronously mode of blocking commands (1 on, 0 off). The facade turns it on around a call of
/// the plain (not `promising`) export: a command that would have to wait then returns at once with its effects
/// rolled back, and [`twilight_last_call_would_block`] says so.
#[no_mangle]
pub extern "C" fn twilight_try_sync(on: i32) {
    runtime::set_try_sync(on != 0);
}

/// 1 when the last blocking command called in try-sync mode had to wait (it did nothing: call it again through the
/// `promising` export), else 0.
#[no_mangle]
pub extern "C" fn twilight_last_call_would_block() -> i32 {
    runtime::last_call_would_block() as i32
}

/// The deferred read the last blocking command registered (0: none). When it is not 0, the command validated and
/// started its readback but its data lands in client memory only after [`twilight_complete_deferred`] returns 1;
/// the facade keeps that memory alive until then.
#[no_mangle]
pub extern "C" fn twilight_last_call_deferred() -> u32 {
    runtime::last_call_deferred()
}

/// Finishes deferred read `id` of context `ctx` if its readbacks are complete (converting into client memory,
/// recording errors). Returns 1 when done, 0 while pending, -1 for an unknown id, -2 when the context cannot be
/// entered now (it does not exist, or a suspended blocking call is using it: retry later).
#[no_mangle]
pub extern "C" fn twilight_complete_deferred(ctx: u32, id: u32) -> i32 {
    runtime::with_context(ctx, |c| {
        if !c.has_deferred(id) {
            -1
        } else if c.complete_deferred(id).is_some() {
            1
        } else {
            0
        }
    })
    .unwrap_or(-2)
}

/// The id of the first future of deferred read `id` that is still pending (what the facade awaits through the
/// gpu imports before calling [`twilight_complete_deferred`] again), -1 when none is pending or `id` is unknown,
/// -2 when the context cannot be entered now.
#[no_mangle]
pub extern "C" fn twilight_deferred_future(ctx: u32, id: u32) -> i32 {
    runtime::with_context(ctx, |c| c.deferred_future(id).map_or(-1, |f| f.0 as i32)).unwrap_or(-2)
}

/// The id of the future that completes when sync `sync` of context `ctx` is signaled; -1 when it is signaled
/// already (or unknown), -2 when the context cannot be entered now. The facade awaits it for
/// `glClientWaitSyncAsync` without suspending the wasm stack.
#[no_mangle]
pub extern "C" fn twilight_sync_future(ctx: u32, sync: u32) -> i32 {
    runtime::with_context(ctx, |c| c.sync_wait_future(sync).map_or(-1, |f| f.0 as i32)).unwrap_or(-2)
}

/// Abandons deferred read `id` (its data is never written) and records `GL_CONTEXT_LOST` on the context: the
/// facade does this when the device was lost while it awaited the read. Returns 1 when the read existed.
#[no_mangle]
pub extern "C" fn twilight_cancel_deferred(ctx: u32, id: u32) -> i32 {
    runtime::with_context(ctx, |c| {
        let known = c.has_deferred(id);
        c.cancel_deferred(id);
        if known {
            c.error(GlError::context_lost("a deferred readback was abandoned: the device was lost"));
        }
        known as i32
    })
    .unwrap_or(-2)
}

/// The number of distinct commands called without an implementation.
#[no_mangle]
pub extern "C" fn twilight_unimplemented_count() -> u32 {
    runtime::unimplemented_calls().len() as u32
}

/// Copies the name of the `i`-th unimplemented command into `dst` (at most `cap` bytes). Returns the bytes
/// written, or -1 when `i` is out of range.
///
/// # Safety
/// `dst` points to `cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_unimplemented_name(i: u32, dst: *mut u8, cap: u32) -> i32 {
    let calls = runtime::unimplemented_calls();
    let Some((name, _)) = calls.get(i as usize) else { return -1 };
    let n = name.len().min(cap as usize);
    // SAFETY: `dst` has room for `cap >= n` bytes; the name is a static string.
    unsafe { std::ptr::copy_nonoverlapping(name.as_ptr(), dst, n) };
    n as i32
}

/// The call count of the `i`-th unimplemented command (-1 when out of range).
#[no_mangle]
pub extern "C" fn twilight_unimplemented_calls(i: u32) -> f64 {
    runtime::unimplemented_calls().get(i as usize).map_or(-1.0, |&(_, n)| n as f64)
}

/// The number of `gl*` entry points of gl-api (for the export-count check).
#[no_mangle]
pub extern "C" fn twilight_command_count() -> u32 {
    COMMAND_NAMES.len() as u32
}

/// The GLSL compile settings of the current context (the facade's `setShaderCompileOptions`): `key=value;...` text at
/// `ptr` / `len` (see `Context::set_glsl_options`). Returns 1 on success, 0 for an unknown key, a bad value or no
/// current context.
///
/// # Safety
/// `ptr` points to `len` readable bytes (or is null with length 0).
#[no_mangle]
pub unsafe extern "C" fn twilight_set_shader_options(ptr: *const u8, len: u32) -> i32 {
    let text = if ptr.is_null() || len == 0 {
        String::new()
    } else {
        // SAFETY: per the contract.
        String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(ptr, len as usize) }).into_owned()
    };
    runtime::with_context(runtime::current(), |c| c.set_glsl_options(&text)).unwrap_or(false) as i32
}

/// A GLSL built-in constant override of the current context (the facade's `setConstantOverride`): `name` at
/// `ptr` / `len` (UTF-8), `value`. Returns 1 on success.
///
/// # Safety
/// `ptr` points to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_set_constant_override(ptr: *const u8, len: u32, value: f64) -> i32 {
    if ptr.is_null() {
        return 0;
    }
    // SAFETY: per the contract.
    let name = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(ptr, len as usize) }).into_owned();
    runtime::with_context(runtime::current(), |c| c.set_glsl_constant_override(&name, value as i64)).is_some() as i32
}

/// EGL images (`GL46.createEGLImage` / `destroyEGLImage`): op 1 creates an image of object `name` (EGL `target`,
/// `level`) of context `src` and returns its handle (> 0) or minus the EGL error; op 2 destroys image `name`.
#[no_mangle]
pub extern "C" fn twilight_egl_image(op: i32, src: u32, target: u32, name: u32, level: i32) -> i64 {
    match op {
        1 => runtime::with_context(src, |c| {
            let h = c.create_egl_image(target, name, level);
            c.flush();
            h
        })
        .unwrap_or(-0x300C),
        2 => i64::from(gl_core::external::egl_image::destroy_egl_image(i64::from(name))),
        _ => 0,
    }
}

/// The serialized debug messages `twilight_debug_drain` produced (read through `twilight_debug_blob`).
static DEBUG_BLOB: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

/// Drains the debug messages the current context queued for the JS callback (`glDebugMessageCallback*` in the
/// facade) into a blob: per message `source, type, id, severity, length` (u32 little endian), then the UTF-8 text
/// padded to a multiple of 4 bytes. Returns the blob's length in bytes (0: none).
#[no_mangle]
pub extern "C" fn twilight_debug_drain() -> u32 {
    let msgs = runtime::with_context(runtime::current(), |c| c.take_callback_messages()).unwrap_or_default();
    let mut blob = DEBUG_BLOB.lock().unwrap_or_else(|e| e.into_inner());
    blob.clear();
    for m in msgs {
        for w in [m.source, m.ty, m.id, m.severity, m.text.len() as u32] {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        blob.extend_from_slice(m.text.as_bytes());
        while blob.len() % 4 != 0 {
            blob.push(0);
        }
    }
    blob.len() as u32
}

/// The address of the blob `twilight_debug_drain` filled (valid until the next drain).
#[no_mangle]
pub extern "C" fn twilight_debug_blob() -> *const u8 {
    DEBUG_BLOB.lock().unwrap_or_else(|e| e.into_inner()).as_ptr()
}
