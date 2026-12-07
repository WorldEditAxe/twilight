//! Pipelines that Dawn compiles on its own worker threads.
//!
//! `wgpuDeviceCreate*Pipeline` compiles the pipeline (WGSL to SPIR-V to the driver's machine code, the largest cost of a game
//! that loads hundreds of materials) before it returns, with the main lock held, so the game and the GPU process wait for each
//! one in turn. The `*Async` calls return at once and finish on Dawn's worker threads: the compile overlaps with the program
//! that goes on recording commands, and with the next compile. The handle stays valid at once; the first command list that
//! *uses* the pipeline waits for it (a pipeline that is never used costs nobody anything). A failure is reported like any other
//! WebGPU error, and the pipeline is an invalid object (its uses are skipped and reported), as a failed synchronous creation
//! was. `TWILIGHT_ASYNC_PIPELINES=0` goes back to synchronous creation.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::convert::sv_to_string;
use crate::ffi::*;
use crate::instance::Shared;
use crate::tables::Inner;

/// What a pending pipeline will be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Render,
    Compute,
}

enum State {
    Waiting,
    /// The pipeline pointer, owned by this record until it is released.
    Done(usize),
    Failed,
    /// The handle was released while the compile ran: the callback releases the pipeline when it arrives.
    Abandoned,
}

/// One pipeline being compiled.
pub struct Pending {
    kind: Kind,
    created: Instant,
    instance: usize,
    shared: Arc<Shared>,
    /// What the log says of its shaders (see [`describe`]).
    what: String,
    state: Mutex<State>,
    done: Condvar,
}

/// How long a use of a pipeline waits for its compile before it gives up (a hung driver must not hang the process silently).
const GIVE_UP: Duration = Duration::from_secs(900);
const SLICE: Duration = Duration::from_millis(20);

/// `TWILIGHT_PIPELINE_LOG`: one line on stderr for each finished compile and each use that had to wait for one.
fn log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_PIPELINE_LOG").is_some())
}

/// The label and WGSL size of the shader modules made so far, by handle (only with `TWILIGHT_PIPELINE_LOG`): the log names the
/// shaders of each pipeline, to show which ones cost the most to compile.
static SHADERS: Mutex<Option<HashMap<u32, (String, usize)>>> = Mutex::new(None);

/// Notes a shader module (see [`SHADERS`]).
pub fn note_shader(handle: u32, label: &str, wgsl_bytes: usize) {
    if log_enabled() {
        SHADERS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(handle, (label.to_string(), wgsl_bytes));
    }
}

/// What the log says of the pipeline made of these shader modules.
pub fn describe(stages: &[(&str, Option<u32>)]) -> String {
    if !log_enabled() {
        return String::new();
    }
    let guard = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = String::new();
    for (stage, handle) in stages {
        if let Some((label, bytes)) = handle.and_then(|h| guard.as_ref()?.get(&h)) {
            out.push_str(&format!(" {stage}={label} ({:.1} KB WGSL)", *bytes as f64 / 1024.0));
        }
    }
    out
}

/// Whether pipelines are created asynchronously (the default).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TWILIGHT_ASYNC_PIPELINES").map_or(true, |v| v.trim() != "0"))
}

impl Pending {
    fn new(kind: Kind, inner: &Inner, what: String) -> Arc<Pending> {
        Arc::new(Pending {
            kind,
            created: Instant::now(),
            instance: inner.instance as usize,
            shared: inner.shared.clone(),
            what,
            state: Mutex::new(State::Waiting),
            done: Condvar::new(),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Dawn's answer (a worker thread, or the creating thread for an error found at once). Never takes the main lock.
    fn finish(&self, status: WGPUCreatePipelineAsyncStatus, pipeline: usize, message: String) {
        let ok = status == WGPUCreatePipelineAsyncStatus_Success && pipeline != 0;
        if !ok && status != WGPUCreatePipelineAsyncStatus_CallbackCancelled {
            let what = if self.kind == Kind::Render { "render" } else { "compute" };
            let text = format!("validation: creating the {what} pipeline failed: {message}");
            // (Not an uncaptured error: printed here as `on_uncaptured_error` prints those.)
            if std::env::var_os("TWILIGHT_LOG_ERRORS").is_some() {
                eprintln!("Twilight: WebGPU error: {text}{}", self.what);
            }
            self.shared.push_error(text);
        }
        if log_enabled() {
            let what = if self.kind == Kind::Render { "render" } else { "compute" };
            eprintln!("Twilight: {what} pipeline ready {:.1} ms after it was asked for (status {status}){}", self.created.elapsed().as_secs_f64() * 1e3, self.what);
        }
        let mut s = self.lock();
        if matches!(*s, State::Abandoned) {
            drop(s);
            if pipeline != 0 {
                self.release(pipeline);
            }
            return;
        }
        *s = if ok { State::Done(pipeline) } else { State::Failed };
        self.done.notify_all();
    }

    fn release(&self, pipeline: usize) {
        // SAFETY: `pipeline` came from the matching create call and is released once (the state no longer holds it).
        unsafe {
            match self.kind {
                Kind::Render => wgpuRenderPipelineRelease(pipeline as WGPURenderPipeline),
                Kind::Compute => wgpuComputePipelineRelease(pipeline as WGPUComputePipeline),
            }
        }
    }

    /// The pipeline, waiting for its compile; null when it failed.
    pub fn wait(&self) -> usize {
        {
            let s = self.lock();
            match *s {
                State::Done(p) => return p,
                State::Failed | State::Abandoned => return 0,
                State::Waiting => {}
            }
        }
        let started = Instant::now();
        loop {
            {
                let mut s = self.lock();
                if matches!(*s, State::Waiting) {
                    s = self.done.wait_timeout(s, SLICE).unwrap_or_else(|e| e.into_inner()).0;
                }
                let found = match *s {
                    State::Done(p) => Some(p),
                    State::Failed | State::Abandoned => Some(0),
                    State::Waiting => None,
                };
                if let Some(p) = found {
                    if log_enabled() {
                        eprintln!("Twilight: a command list waited {:.1} ms for a pipeline", started.elapsed().as_secs_f64() * 1e3);
                    }
                    return p;
                }
            }
            // SAFETY: the instance lives as long as the device; processing events is allowed from any thread.
            unsafe { wgpuInstanceProcessEvents(self.instance as WGPUInstance) };
            if started.elapsed() > GIVE_UP {
                self.shared.push_error("gpu-dawn: a pipeline took more than 15 minutes to compile; its uses are skipped".into());
                return 0;
            }
        }
    }

    /// The handle is released: returns the pipeline to release now, or 0 (the callback releases it when it comes, or it
    /// failed).
    pub fn abandon(&self) -> usize {
        let mut s = self.lock();
        match std::mem::replace(&mut *s, State::Abandoned) {
            State::Done(p) => p,
            _ => 0,
        }
    }
}

#[allow(non_upper_case_globals)] // the generated constants are `WGPUType_Name`
unsafe extern "C" fn on_render(
    status: WGPUCreatePipelineAsyncStatus,
    pipeline: WGPURenderPipeline,
    message: WGPUStringView,
    userdata1: *mut c_void,
    _userdata2: *mut c_void,
) {
    // SAFETY: `userdata1` is the `Arc` leaked by `create_render`; Dawn calls the callback once.
    let pending = unsafe { Arc::from_raw(userdata1 as *const Pending) };
    // SAFETY: Dawn passes a valid string view for the duration of the callback.
    let text = unsafe { sv_to_string(message) };
    pending.finish(status, pipeline as usize, text);
}

#[allow(non_upper_case_globals)]
unsafe extern "C" fn on_compute(
    status: WGPUCreatePipelineAsyncStatus,
    pipeline: WGPUComputePipeline,
    message: WGPUStringView,
    userdata1: *mut c_void,
    _userdata2: *mut c_void,
) {
    // SAFETY: as in `on_render`.
    let pending = unsafe { Arc::from_raw(userdata1 as *const Pending) };
    // SAFETY: Dawn passes a valid string view for the duration of the callback.
    let text = unsafe { sv_to_string(message) };
    pending.finish(status, pipeline as usize, text);
}

/// Starts the creation of a render pipeline.
///
/// # Safety
/// The device is live and `desc` (with everything it points to) is valid for the call (Dawn copies it).
pub unsafe fn create_render(inner: &Inner, desc: &WGPURenderPipelineDescriptor, what: String) -> Arc<Pending> {
    let pending = Pending::new(Kind::Render, inner, what);
    let info = WGPUCreateRenderPipelineAsyncCallbackInfo {
        nextInChain: null_mut(),
        mode: WGPUCallbackMode_AllowSpontaneous,
        callback: Some(on_render),
        userdata1: Arc::into_raw(pending.clone()) as *mut c_void,
        userdata2: null_mut(),
    };
    // SAFETY: by the contract above.
    unsafe { wgpuDeviceCreateRenderPipelineAsync(inner.device, desc, info) };
    pending
}

/// Starts the creation of a compute pipeline.
///
/// # Safety
/// As for [`create_render`].
pub unsafe fn create_compute(inner: &Inner, desc: &WGPUComputePipelineDescriptor, what: String) -> Arc<Pending> {
    let pending = Pending::new(Kind::Compute, inner, what);
    let info = WGPUCreateComputePipelineAsyncCallbackInfo {
        nextInChain: null_mut(),
        mode: WGPUCallbackMode_AllowSpontaneous,
        callback: Some(on_compute),
        userdata1: Arc::into_raw(pending.clone()) as *mut c_void,
        userdata2: null_mut(),
    };
    // SAFETY: by the contract above.
    unsafe { wgpuDeviceCreateComputePipelineAsync(inner.device, desc, info) };
    pending
}
