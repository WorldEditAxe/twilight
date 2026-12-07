//! Optional native hardware timestamp diagnostics. Enable with TWILIGHT_GPU_PROFILE_DIR.
//! These runs include timestamp/resolve instrumentation and must not be used as uninstrumented performance results.

use std::ffi::c_void;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gpu::Command;

use crate::convert::{sv, zeroed};
use crate::ffi::*;

pub(crate) fn enabled() -> bool {
    std::env::var_os("TWILIGHT_GPU_PROFILE_DIR").is_some_and(|s| !s.is_empty())
}

/// The labels of the buffers by id while profiling: the copies of a command buffer are counted by destination label.
static BUFFER_LABELS: std::sync::Mutex<Option<std::collections::HashMap<u32, &'static str>>> = std::sync::Mutex::new(None);

pub(crate) fn note_buffer_label(id: gpu::BufferId, label: &'static str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(enabled) {
        BUFFER_LABELS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(id.0, label);
    }
}

fn buffer_label(id: gpu::BufferId) -> &'static str {
    BUFFER_LABELS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&id.0).copied()).unwrap_or("?")
}

pub(crate) struct GpuProfiler {
    file: File,
    pending: Vec<Batch>,
    next_batch: u64,
    per_pass: bool,
}

pub(crate) struct Batch {
    id: u64,
    query_set: WGPUQuerySet,
    resolve: WGPUBuffer,
    readback: WGPUBuffer,
    future: WGPUFuture,
    state: Arc<AtomicU8>,
    passes: Vec<(&'static str, u64)>,
    /// Pass mode: the render pipelines each pass sets (`"pipelines"` of its line).
    pipelines: Vec<Vec<u32>>,
    next_pass: u32,
    command_count: usize,
    /// The transfers of the command buffer: `"kind":count/bytes` pairs (`"mix"` of its lines).
    mix: String,
    encode_ns: u128,
    submit_ns: u128,
    per_pass: bool,
}

unsafe extern "C" fn mapped(status: WGPUMapAsyncStatus, _message: WGPUStringView, userdata: *mut c_void, _: *mut c_void) {
    // SAFETY: exactly one Arc reference was transferred to this callback by Batch::submitted.
    let state = unsafe { Arc::from_raw(userdata as *const AtomicU8) };
    state.store(if status == WGPUMapAsyncStatus_Success { 1 } else { 2 }, Ordering::Release);
}

impl GpuProfiler {
    pub(crate) fn new(supported: bool) -> Option<Self> {
        let dir = std::env::var_os("TWILIGHT_GPU_PROFILE_DIR").filter(|s| !s.is_empty())?;
        if !supported {
            eprintln!("Twilight GPU profiling unavailable: hardware timestamp queries are unsupported");
            return None;
        }
        let path = std::path::Path::new(&dir);
        if let Err(e) = std::fs::create_dir_all(path) {
            eprintln!("Twilight GPU profiling: {e}");
            return None;
        }
        let file = match File::create(path.join(format!("gpu-profile-{}.jsonl", std::process::id()))) {
            Ok(f) => f,
            Err(e) => { eprintln!("Twilight GPU profiling: {e}"); return None; }
        };
        let per_pass = std::env::var("TWILIGHT_GPU_PROFILE_MODE").is_ok_and(|s| s == "pass");
        Some(Self { file, pending: Vec::new(), next_batch: 0, per_pass })
    }

    pub(crate) fn begin(&mut self, device: WGPUDevice, instance: WGPUInstance, commands: &[Command]) -> Option<Batch> {
        self.collect(instance, false);
        let mut passes = Vec::new();
        let mut pipelines: Vec<Vec<u32>> = Vec::new();
        for cmd in commands {
            match cmd {
                Command::BeginRenderPass(_) => {
                    passes.push(("render", 0));
                    pipelines.push(Vec::new());
                }
                Command::BeginComputePass => {
                    passes.push(("compute", 0));
                    pipelines.push(Vec::new());
                }
                Command::SetRenderPipeline(p) => {
                    if let Some(v) = pipelines.last_mut().filter(|v| !v.contains(&p.0)) {
                        v.push(p.0);
                    }
                }
                Command::Draw { .. } | Command::DrawIndexed { .. } | Command::DrawIndirect { .. }
                | Command::DrawIndexedIndirect { .. } | Command::Dispatch { .. } | Command::DispatchIndirect { .. } => {
                    if let Some(p) = passes.last_mut() { p.1 += 1; }
                }
                _ => {}
            }
        }
        if commands.is_empty() { return None; }
        let mut kinds: std::collections::BTreeMap<String, (u64, u64)> = Default::default();
        for cmd in commands {
            let (k, bytes) = match cmd {
                Command::CopyBufferToBuffer { size, src, dst, .. } => (format!("b2b {}>{}", buffer_label(*src), buffer_label(*dst)), *size),
                Command::CopyBufferToTexture { size, .. } => ("b2t".to_string(), u64::from(size.width) * u64::from(size.height) * u64::from(size.depth_or_array_layers)),
                Command::CopyTextureToBuffer { size, .. } => ("t2b".to_string(), u64::from(size.width) * u64::from(size.height) * u64::from(size.depth_or_array_layers)),
                Command::CopyTextureToTexture { size, .. } => ("t2t".to_string(), u64::from(size.width) * u64::from(size.height) * u64::from(size.depth_or_array_layers)),
                Command::ClearBuffer { size, .. } => ("clear".to_string(), size.unwrap_or(0)),
                Command::Dispatch { .. } | Command::DispatchIndirect { .. } => ("dispatch".to_string(), 0),
                _ => continue,
            };
            let e = kinds.entry(k).or_default();
            e.0 += 1;
            e.1 += bytes;
        }
        let mix = kinds.iter().map(|(k, (n, b))| format!("{k}:{n}/{b}")).collect::<Vec<_>>().join(", ");
        if !self.per_pass {
            // Two timestamps for the whole command buffer include transfers and barriers without inserting a
            // GPU synchronization at every tiny pass boundary. Pass mode is a separate, more intrusive diagnostic.
            passes = vec![("batch", passes.iter().map(|p| p.1).sum())];
            pipelines.clear();
        } else if passes.is_empty() { return None; }
        // Bound diagnostic resources even if the application queues work much faster than the GPU completes it.
        if self.pending.len() >= 128 || passes.len() > 4096 {
            let _ = writeln!(self.file, "{{\"sample_skipped\":true,\"passes\":{}}}", passes.len());
            return None;
        }
        self.next_batch += 1;
        let mut query: WGPUQuerySetDescriptor = zeroed();
        query.type_ = WGPUQueryType_Timestamp;
        query.count = passes.len() as u32 * 2;
        let mut buffer: WGPUBufferDescriptor = zeroed();
        buffer.label = sv("Twilight hardware timestamp diagnostics");
        buffer.size = u64::from(query.count) * 8;
        buffer.usage = WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc;
        // SAFETY: the device is live under the adapter lock; Batch owns these references until mapping completes.
        let (query_set, resolve, readback) = unsafe {
            let q = wgpuDeviceCreateQuerySet(device, &query);
            let r = wgpuDeviceCreateBuffer(device, &buffer);
            buffer.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
            (q, r, wgpuDeviceCreateBuffer(device, &buffer))
        };
        Some(Batch { id: self.next_batch, query_set, resolve, readback, future: WGPUFuture { id: 0 },
            state: Arc::new(AtomicU8::new(0)), passes, pipelines, next_pass: 0, command_count: commands.len(), mix, encode_ns: 0, submit_ns: 0, per_pass: self.per_pass })
    }

    pub(crate) fn submitted(&mut self, mut batch: Batch, encode_ns: u128, submit_ns: u128) {
        batch.encode_ns = encode_ns;
        batch.submit_ns = submit_ns;
        let mut info: WGPUBufferMapCallbackInfo = zeroed();
        info.mode = WGPUCallbackMode_WaitAnyOnly;
        info.callback = Some(mapped);
        info.userdata1 = Arc::into_raw(batch.state.clone()) as *mut c_void;
        // SAFETY: the owned readback is live and unmapped; the callback owns its Arc reference.
        batch.future = unsafe { wgpuBufferMapAsync(batch.readback, WGPUMapMode_Read, 0, batch.passes.len() * 16, info) };
        self.pending.push(batch);
    }

    pub(crate) fn collect(&mut self, instance: WGPUInstance, drain: bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut i = 0;
        while i < self.pending.len() {
            let batch = &self.pending[i];
            let mut wait = WGPUFutureWaitInfo { future: batch.future, completed: 0 };
            // SAFETY: the live instance and the batch's map future belong to this adapter. Callbacks only touch state.
            unsafe { wgpuInstanceWaitAny(instance, 1, &mut wait, if drain { 10_000_000 } else { 0 }) };
            if batch.state.load(Ordering::Acquire) == 0 && drain && Instant::now() < deadline { continue; }
            if batch.state.load(Ordering::Acquire) == 0 && !drain { i += 1; continue; }
            let batch = self.pending.remove(i);
            if batch.state.load(Ordering::Acquire) == 1 {
                // SAFETY: map callback succeeded; the entire range remains mapped until the unmap below.
                unsafe {
                    let data = wgpuBufferGetConstMappedRange(batch.readback, 0, batch.passes.len() * 16) as *const u8;
                    if !data.is_null() {
                        let bytes = std::slice::from_raw_parts(data, batch.passes.len() * 16);
                        for (pass, ((kind, operations), ts)) in batch.passes.iter().zip(bytes.chunks_exact(16)).enumerate() {
                            let start = u64::from_le_bytes(ts[..8].try_into().unwrap());
                            let end = u64::from_le_bytes(ts[8..].try_into().unwrap());
                            if end >= start && (start != 0 || end != 0) {
                                let pipes = batch.pipelines.get(pass).map(|v| format!("{v:?}")).unwrap_or_else(|| "[]".into());
                                let _ = writeln!(self.file, "{{\"batch\":{},\"pass\":{},\"kind\":\"{}\",\"operations\":{},\"gpu_ns\":{},\"commands\":{},\"encode_ns\":{},\"submit_ns\":{},\"pipelines\":{},\"mix\":\"{}\"}}",
                                    batch.id, pass, kind, operations, end - start, batch.command_count, batch.encode_ns, batch.submit_ns, pipes, batch.mix);
                            } else {
                                let _ = writeln!(self.file, "{{\"batch\":{},\"pass\":{},\"timestamp_invalid\":true}}", batch.id, pass);
                            }
                        }
                    }
                    wgpuBufferUnmap(batch.readback);
                }
            } else {
                let _ = writeln!(self.file, "{{\"batch\":{},\"map_failed\":true}}", batch.id);
            }
            // SAFETY: Batch uniquely owns all three references; outstanding GPU work retains its own references.
            unsafe {
                wgpuBufferDestroy(batch.readback);
                wgpuBufferRelease(batch.readback);
                wgpuBufferDestroy(batch.resolve);
                wgpuBufferRelease(batch.resolve);
                wgpuQuerySetDestroy(batch.query_set);
                wgpuQuerySetRelease(batch.query_set);
            }
        }
        let _ = self.file.flush();
    }
}

impl Batch {
    pub(crate) fn start(&self, encoder: WGPUCommandEncoder) {
        if !self.per_pass {
            // SAFETY: the encoder has no open pass and the live timestamp query set has two entries.
            unsafe { wgpuCommandEncoderWriteTimestamp(encoder, self.query_set, 0) };
        }
    }

    pub(crate) fn next_pass(&mut self) -> Option<WGPUPassTimestampWrites> {
        if !self.per_pass { return None; }
        let index = self.next_pass * 2;
        self.next_pass += 1;
        Some(WGPUPassTimestampWrites { nextInChain: std::ptr::null_mut(), querySet: self.query_set,
            beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1 })
    }

    pub(crate) fn resolve(&self, encoder: WGPUCommandEncoder) {
        // SAFETY: all passes have ended; query results, destination range and copy size fit the owned buffers.
        unsafe {
            if !self.per_pass {
                wgpuCommandEncoderWriteTimestamp(encoder, self.query_set, 1);
            }
            let count = if self.per_pass { self.next_pass * 2 } else { 2 };
            wgpuCommandEncoderResolveQuerySet(encoder, self.query_set, 0, count, self.resolve, 0);
            wgpuCommandEncoderCopyBufferToBuffer(encoder, self.resolve, 0, self.readback, 0, u64::from(count) * 8);
        }
    }
}
