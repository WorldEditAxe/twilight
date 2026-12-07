//! The desktop libGL.so.1 of twilight.
//!
//! Every `gl*` entry point of the registry lives in `gl-api` (`#[no_mangle] extern "system"`); this crate pulls
//! them into the cdylib (see the re-export below) and adds the headless embedding API `twilight_*` (declared in
//! `include/twilight.h`), which mirrors what the wasm build exports: Dawn bring-up, context lifecycle, resize,
//! `get_proc_address` and the unimplemented-command counters. Every entry point is panic-safe.
#![allow(non_snake_case)]

use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, OnceLock};

use gl_core::{ContextAttribs, Profile};
use gpu::SharedAdapter;
use gpu_dawn::{DawnAdapter, DawnOptions};

// Re-exported so that the entry points are reachable from this crate's own symbol set: rustc exports the
// `#[no_mangle]` items of dependencies from a cdylib only when they are reachable from the root crate.
pub use gl_api::gen::entry::*;

mod attribs;
mod egl_glue;
mod stats;
mod surface;
mod surfaces;
pub use attribs::*;
pub use egl_glue::*;
pub use surface::*;

static ADAPTER: OnceLock<Result<SharedAdapter, String>> = OnceLock::new();
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

pub(crate) fn set_error(msg: impl Into<String>) {
    *LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()) = msg.into();
}

/// Runs `f`, turning a panic into `default` and an error message.
pub(crate) fn guarded<R>(name: &str, default: R, f: impl FnOnce() -> R) -> R {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(p) => {
            let m = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            set_error(format!("{name} panicked: {m}"));
            default
        }
    }
}

/// The process-wide adapter (created on first use; it stays alive for the whole process, as Dawn requires).
///
/// By default the GPU work runs in a separate process (`twilight-gpu` next to this library, see `gpu-remote`): the
/// Vulkan driver, its threads and its shader compiler then stay out of the program's address space.
/// `TWILIGHT_GPU_PROCESS=0`, or no `twilight-gpu` beside the library (`TWILIGHT_GPU_SERVER` names another path), runs
/// Dawn in this process; so does a GPU process that fails to start.
pub(crate) fn adapter() -> Result<SharedAdapter, String> {
    // (OpenGL requires GL_DEPTH32F_STENCIL8.)
    ADAPTER.get_or_init(|| open_adapter().map(gpu::for_opengl)).clone()
}

/// The guest's `/dev/webgpu`: `libwebgpu.so.1` reaches the page's `navigator.gpu`, so the GPU, its driver and the
/// browser are the host's and nothing here needs finding.
#[cfg(feature = "browser")]
fn open_adapter() -> Result<SharedAdapter, String> {
    let options = DawnOptions { bootstrap_thread_init: Some(native_bootstrap_thread), ..DawnOptions::default() };
    DawnAdapter::new(&options).map(|a| std::sync::Arc::new(a) as SharedAdapter)
}

#[cfg(not(feature = "browser"))]
fn open_adapter() -> Result<SharedAdapter, String> {
    #[cfg(feature = "gpu-process")]
    if let Some(exe) = gpu_process_exe() {
        match gpu_remote::RemoteAdapter::spawn(&exe, &gpu_process_env()) {
            Ok(a) => return Ok(std::sync::Arc::new(a) as SharedAdapter),
            Err(e) => eprintln!("Twilight: GPU process unavailable ({e}); using Dawn in process"),
        }
    }
    // An unmodified program has no nvenv.sh: find the Vulkan ICD (and what the NVIDIA driver needs) ourselves.
    let env = gpu_dawn::env::GpuEnv::prepare();
    let guard = library_dir().and_then(|d| gpu_dawn::env::enable_inline_guard(&d));
    let options = DawnOptions { bootstrap_thread_init: Some(native_bootstrap_thread), ..DawnOptions::default() };
    let r = DawnAdapter::new(&options).map(|a| std::sync::Arc::new(a) as SharedAdapter);
    if let Some(g) = guard {
        g.finish();
    }
    env.finish();
    r
}

#[cfg(all(feature = "gpu-process", not(feature = "browser")))]
/// The GPU process executable to start, if any (see [`adapter`]).
fn gpu_process_exe() -> Option<std::path::PathBuf> {
    if std::env::var("TWILIGHT_GPU_PROCESS").is_ok_and(|v| v == "0") {
        return None;
    }
    if let Some(p) = std::env::var_os("TWILIGHT_GPU_SERVER").filter(|p| !p.is_empty()) {
        return Some(p.into());
    }
    let exe = library_dir()?.join(gpu_remote::SERVER_EXE);
    exe.is_file().then_some(exe)
}

/// The environment changes of the GPU process: it must load the system's EGL and GL libraries (the NVIDIA Vulkan
/// driver bootstraps through `libEGL.so.1`), not this library, which a program's `LD_LIBRARY_PATH` or glvnd vendor
/// list may put first.
#[cfg(all(feature = "gpu-process", not(feature = "browser")))]
fn gpu_process_env() -> Vec<(String, Option<String>)> {
    let mut out = Vec::new();
    let Some(dir) = library_dir() else { return out };
    let ours = library_file();
    let is_ours = |d: &std::path::Path| {
        std::fs::canonicalize(d).ok().as_deref() == Some(dir.as_path())
            || ["libEGL.so.1", "libGL.so.1", "libGLX.so.0", "libOpenGL.so.0", "libGLESv2.so.2"]
                .iter()
                .any(|n| ours.is_some() && std::fs::canonicalize(d.join(n)).ok() == ours)
    };
    if let Ok(v) = std::env::var("LD_LIBRARY_PATH") {
        let kept: Vec<&str> = v.split(':').filter(|e| !e.is_empty() && !is_ours(std::path::Path::new(e))).collect();
        if kept.len() != v.split(':').filter(|e| !e.is_empty()).count() {
            out.push(("LD_LIBRARY_PATH".into(), (!kept.is_empty()).then(|| kept.join(":"))));
        }
    }
    if let Ok(v) = std::env::var("__EGL_VENDOR_LIBRARY_FILENAMES") {
        // A vendor file of this library's glvnd build names `libEGL_twilight.so.0` (native/build-libs.sh).
        let ours = |e: &str| std::fs::read_to_string(e).is_ok_and(|t| t.contains("libEGL_twilight") || t.contains("libtwilight"));
        let kept: Vec<&str> = v.split(':').filter(|e| !e.is_empty() && !ours(e)).collect();
        if kept.len() != v.split(':').filter(|e| !e.is_empty()).count() {
            out.push(("__EGL_VENDOR_LIBRARY_FILENAMES".into(), (!kept.is_empty()).then(|| kept.join(":"))));
        }
    }
    out
}

/// This shared library's file (symbolic links resolved).
fn library_file() -> Option<std::path::PathBuf> {
    library_path().map(|p| std::fs::canonicalize(&p).unwrap_or(p))
}

/// The directory of this shared library (where `twilight-gpu` and the inline guard layer are installed).
fn library_dir() -> Option<std::path::PathBuf> {
    library_file()?.parent().map(|d| d.to_path_buf())
}

/// The path this shared library was loaded from.
fn library_path() -> Option<std::path::PathBuf> {
    #[repr(C)]
    struct DlInfo {
        fname: *const c_char,
        fbase: *mut c_void,
        sname: *const c_char,
        saddr: *mut c_void,
    }
    #[link(name = "dl")]
    extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> i32;
    }
    let mut info = DlInfo { fname: std::ptr::null(), fbase: std::ptr::null_mut(), sname: std::ptr::null(), saddr: std::ptr::null_mut() };
    // SAFETY: the address of a function of this library; `info` is written by the call.
    if unsafe { dladdr(library_path as *const c_void, &mut info) } == 0 || info.fname.is_null() {
        return None;
    }
    // SAFETY: dladdr returns a NUL-terminated path that lives as long as the library.
    Some(std::path::PathBuf::from(unsafe { CStr::from_ptr(info.fname) }.to_string_lossy().into_owned()))
}

fn native_bootstrap_thread() {
    extern "C" {
        fn twilight_native_bootstrap_thread();
    }
    // SAFETY: initializes only the calling worker's native shim thread state.
    unsafe { twilight_native_bootstrap_thread(); }
}

/// Copies `s` into `dst` (NUL-terminated, truncated to `cap`); returns the full length of `s`.
///
/// # Safety
/// `dst` must be null or valid for `cap` bytes.
unsafe fn copy_out(s: &str, dst: *mut c_char, cap: i32) -> i32 {
    if !dst.is_null() && cap > 0 {
        let n = s.len().min(cap as usize - 1);
        // SAFETY: dst is valid for cap bytes and n + 1 <= cap.
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), dst.cast::<u8>(), n);
            *dst.add(n) = 0;
        }
    }
    s.len() as i32
}

/// Brings up Dawn once per process. Returns 1 on success, 0 on failure (see [`twilight_last_error`]).
#[no_mangle]
pub extern "C" fn twilight_init() -> i32 {
    guarded("twilight_init", 0, || match adapter() {
        Ok(_) => 1,
        Err(e) => {
            set_error(e);
            0
        }
    })
}

/// Copies the last error message into `dst`; returns its full length.
///
/// # Safety
/// `dst` must be null or valid for `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_last_error(dst: *mut c_char, cap: i32) -> i32 {
    let s = LAST_ERROR.lock().unwrap_or_else(|e| e.into_inner()).clone();
    // SAFETY: forwarded contract.
    unsafe { copy_out(&s, dst, cap) }
}

/// Creates a context (profile 0 core, 1 compatibility, 2 ES; flags 1 debug, 2 forward-compatible). 0 on failure.
#[no_mangle]
pub extern "C" fn twilight_context_create(
    width: i32,
    height: i32,
    profile: i32,
    major: i32,
    minor: i32,
    flags: i32,
    share: u32,
) -> u32 {
    guarded("twilight_context_create", 0, || {
        let profile = match profile {
            0 => Profile::Core,
            1 => Profile::Compatibility,
            2 => Profile::Es,
            _ => {
                set_error("invalid profile");
                return 0;
            }
        };
        if width < 1 || height < 1 || major < 1 || minor < 0 {
            set_error("invalid context size or version");
            return 0;
        }
        let attribs = ContextAttribs {
            profile,
            major: major as u32,
            minor: minor as u32,
            width: width as u32,
            height: height as u32,
            debug: flags & 1 != 0,
            forward_compatible: flags & 2 != 0,
            // The embedding API's ES profile is a native OpenGL ES context (the WebGL-style layer is the wasm facade's).
            api_gles: profile == Profile::Es,
            ..ContextAttribs::default()
        };
        create_with(&attribs, share)
    })
}

/// Creates a context from `attribs` in the share group of context `share` (0: none); 0 and a last error on failure.
pub(crate) fn create_with(attribs: &ContextAttribs, share: u32) -> u32 {
    let a = match adapter() {
        Ok(a) => a,
        Err(e) => {
            set_error(e);
            return 0;
        }
    };
    match gl_api::runtime::create_context(a, attribs, share) {
        Some(h) => h,
        None => {
            set_error("context creation failed (unknown or busy share context)");
            0
        }
    }
}

/// Destroys a context (deferred while it is current on a thread). 1 on success.
#[no_mangle]
pub extern "C" fn twilight_context_destroy(ctx: u32) -> i32 {
    guarded("twilight_context_destroy", 0, || gl_api::runtime::destroy_context(ctx) as i32)
}

/// Makes `ctx` current on the calling thread (0 releases the current one). 1 on success.
#[no_mangle]
pub extern "C" fn twilight_make_current(ctx: u32) -> i32 {
    guarded("twilight_make_current", 0, || gl_api::runtime::make_current(ctx) as i32)
}

/// Reallocates the default framebuffer of `ctx`. 1 on success.
#[no_mangle]
pub extern "C" fn twilight_resize(ctx: u32, width: i32, height: i32) -> i32 {
    guarded("twilight_resize", 0, || {
        if width < 1 || height < 1 {
            set_error("invalid size");
            return 0;
        }
        gl_api::runtime::with_context(ctx, |c| c.resize(width as u32, height as u32)).is_some() as i32
    })
}

/// The entry point named `name`, or null.
///
/// # Safety
/// `name` must be null or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn twilight_get_proc_address(name: *const c_char) -> *mut c_void {
    if name.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: NUL-terminated by contract.
    let n = unsafe { CStr::from_ptr(name) };
    guarded("twilight_get_proc_address", std::ptr::null_mut(), || {
        gl_api::gen::commands::proc_address(n.to_bytes()) as *mut c_void
    })
}

/// Number of distinct unimplemented commands called so far.
#[no_mangle]
pub extern "C" fn twilight_unimplemented_count() -> u32 {
    guarded("twilight_unimplemented_count", 0, || gl_api::runtime::unimplemented_calls().len() as u32)
}

/// Copies the name of unimplemented entry `i` into `dst`; returns its length, or -1 for a bad index.
///
/// # Safety
/// `dst` must be null or valid for `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn twilight_unimplemented_name(i: u32, dst: *mut c_char, cap: i32) -> i32 {
    let v = guarded("twilight_unimplemented_name", Vec::new(), gl_api::runtime::unimplemented_calls);
    match v.get(i as usize) {
        // SAFETY: forwarded contract.
        Some((n, _)) => unsafe { copy_out(n, dst, cap) },
        None => -1,
    }
}

/// Number of calls of unimplemented entry `i` (0 for a bad index).
#[no_mangle]
pub extern "C" fn twilight_unimplemented_calls(i: u32) -> u64 {
    guarded("twilight_unimplemented_calls", 0, || {
        gl_api::runtime::unimplemented_calls().get(i as usize).map_or(0, |e| e.1)
    })
}
