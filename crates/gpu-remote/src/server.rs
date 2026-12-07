//! The GPU process side: decodes requests and runs them on the real adapter (gpu-dawn).
//!
//! The client allocates every handle, readback and future id itself; this side maps them to the adapter's own
//! (a handle the client never created, or already released, maps to 0, the invalid handle: its use is a WebGPU
//! validation error, as in process).

use std::ffi::c_int;
use std::io;
use std::sync::atomic::Ordering;

use gpu::decode::*;
use gpu::*;

use crate::proto::*;
use crate::sys;

#[derive(Default)]
struct Maps {
    objects: [FxHashMap<u32, u32>; KINDS.len()],
    readbacks: FxHashMap<u32, (ReadbackId, u64)>,
    /// Data taken from the adapter for the shared page that did not fit there (answered by `TakeReadback`).
    taken: FxHashMap<u32, Vec<u8>>,
    futures: FxHashMap<u64, FutureId>,
    /// Errors taken from the adapter and not yet asked for (their number is on the shared page).
    errors: Vec<String>,
}

impl IdMap for Maps {
    fn map(&self, kind: IdKind, id: u32) -> u32 {
        self.objects[kind_index(kind) as usize].get(&id).copied().unwrap_or(0)
    }
}

fn u64_at(w: &[u32], i: usize) -> u64 {
    w[i] as u64 | (w[i + 1] as u64) << 32
}

/// While futures are pending and no request is there, the GPU process looks at them this often (see `FEATURE_READBACK_RING`).
const IDLE_LOOK_NS: u64 = 200_000;

/// A future not found complete yet: its client id, the adapter's, and for a small readback its client id (its data goes to the
/// shared page when it completes, see `FEATURE_READBACK_DATA`).
type PendingFuture = (u64, FutureId, Option<u32>);

/// Publishes the pending futures that are complete, oldest first, up to the first one that is not (see `SharedPage::done`); the
/// data of a small readback goes to its slot of the shared page first, when the slot is free.
fn publish_done(adapter: &dyn GraphicsAdapter, shared: &SharedPage, m: &mut Maps, pending: &mut std::collections::VecDeque<PendingFuture>) {
    while let Some(&(id, f, readback)) = pending.front() {
        if !adapter.poll(f) {
            break;
        }
        if let Some(rb) = readback {
            let slot = &shared.readbacks[rb as usize % READBACK_SLOTS];
            if slot.id.load(Ordering::Acquire) == 0 {
                if let Some(&(rid, future)) = m.readbacks.get(&rb) {
                    if let Some(d) = adapter.take_readback(rid) {
                        if slot.put(rb, &d) {
                            m.readbacks.remove(&rb);
                            m.futures.remove(&future);
                        } else {
                            // (Cannot happen: the slot was free and only this thread fills slots.)
                            m.taken.insert(rb, d);
                        }
                    }
                }
            }
        }
        shared.done[(id % DONE_SLOTS as u64) as usize].store(id, Ordering::Release);
        pending.pop_front();
    }
}

/// Serves the client on `fd` until it disconnects (`Ok`) or the connection fails.
pub fn serve(adapter: &dyn GraphicsAdapter, fd: c_int, shared: &SharedPage) -> io::Result<()> {
    serve_with(adapter, fd, shared, None)
}

/// [`serve`] with the bulk ring the client puts the bytes of large requests in (see [`BulkRing`]).
pub fn serve_with(adapter: &dyn GraphicsAdapter, fd: c_int, shared: &SharedPage, bulk: Option<BulkRing>) -> io::Result<()> {
    let mut m = Maps::default();
    // The futures (`OnSubmittedWorkDone` and readbacks) not found complete yet, by client id, in the order they were made (the
    // order they complete in), and when they were last looked at (see `SharedPage::done`).
    let mut pending: std::collections::VecDeque<PendingFuture> = std::collections::VecDeque::new();
    let mut looked = std::time::Instant::now();
    let mut handled = 0u64;
    let mut reader = FrameReader::default();
    let mut f = Frame::default();
    shared.features.store(FEATURE_DONE_RING | FEATURE_READBACK_RING | FEATURE_READBACK_DATA, Ordering::Release);
    loop {
        // No request to handle: the pending futures are published as they complete while the client is waited for (the client
        // does not ask about them, see `FEATURE_READBACK_RING`).
        if !pending.is_empty() && !reader.has_frame() {
            loop {
                publish_done(adapter, shared, &mut m, &mut pending);
                if pending.is_empty() || sys::wait_readable(fd, IDLE_LOOK_NS)? {
                    break;
                }
            }
            looked = std::time::Instant::now();
        }
        match reader.read(fd, &mut f) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
            Err(e) => return Err(e),
        }
        // A request whose bytes are in the bulk ring: its last three words say where.
        let mut bulk_end: Option<u64> = None;
        let mut nw = f.words.len();
        if f.code & BULK_FLAG != 0 {
            if nw < 3 || bulk.is_none() {
                return Err(io::Error::other("a bulk request without a bulk ring"));
            }
            nw -= 3;
            bulk_end = Some(u64_at(&f.words, nw));
        }
        let code = f.code & !BULK_FLAG;
        let msg = Msg::from_raw(code).ok_or_else(|| io::Error::other(format!("unknown request {code}")))?;
        let w = &f.words[..nw];
        // The request's bytes: those in the ring first, then those of the frame (a stream's arena is in the ring, the
        // submission's other writes in the frame).
        let ring_bytes: &[u8] = match (bulk_end, bulk) {
            // SAFETY: the client writes these bytes again only after the request is handled (its end stored below, and its
            // number in `handled`).
            (Some(end), Some(ring)) => unsafe { ring.bytes(end, f.words[nw + 2] as usize) }.ok_or_else(|| io::Error::other("bulk bytes outside the ring"))?,
            _ => &[],
        };
        let frame_bytes: &[u8] = &f.bytes;
        let bytes_at = |at: usize, len: usize| -> io::Result<&[u8]> {
            if at + len <= ring_bytes.len() {
                Ok(&ring_bytes[at..at + len])
            } else if at >= ring_bytes.len() && at - ring_bytes.len() + len <= frame_bytes.len() {
                Ok(&frame_bytes[at - ring_bytes.len()..at - ring_bytes.len() + len])
            } else {
                Err(io::Error::other("request bytes out of range"))
            }
        };
        match msg {
            Msg::Create => create(adapter, &mut m, w),
            Msg::Release => {
                let kind = KINDS[w[0] as usize];
                if let Some(id) = m.objects[w[0] as usize].remove(&w[1]) {
                    adapter.release(resource(kind, id));
                }
            }
            Msg::WriteBuffer => {
                let buffer = BufferId(m.map(IdKind::Buffer, w[0]));
                adapter.write_buffer(buffer, u64_at(w, 1), bytes_at(0, ring_bytes.len() + frame_bytes.len())?);
            }
            Msg::Submit => {
                let n = w[0] as usize;
                let commands = read_commands(&mut WireReader::with_ids(&w[1 + n * 4..], &m));
                // The writes come first, as the submission's own would (`queue.writeBuffer` before the command buffer), written
                // from the request's bytes without a copy of them.
                // (`TWILIGHT_ARENA_COPY=1`: copied into the list, as before; for comparisons.)
                static COPY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let copy = *COPY.get_or_init(|| std::env::var_os("TWILIGHT_ARENA_COPY").is_some_and(|v| v == "1"));
                let mut writes = Vec::new();
                let mut at = 0usize;
                for i in 0..n {
                    let e = &w[1 + i * 4..1 + i * 4 + 4];
                    let len = e[3] as usize;
                    let (buffer, offset, data) = (BufferId(m.map(IdKind::Buffer, e[0])), u64_at(e, 1), bytes_at(at, len)?);
                    if copy {
                        writes.push(BufferWrite { buffer, offset, data: data.to_vec() });
                    } else {
                        adapter.write_buffer(buffer, offset, data);
                    }
                    at += len;
                }
                adapter.submit(CommandList { writes, commands });
            }
            Msg::Readback => {
                let src = read_source(&mut WireReader::with_ids(&w[3..], &m));
                let r = adapter.readback(&src);
                let future = u64_at(w, 1);
                m.readbacks.insert(w[0], (r.id, future));
                m.futures.insert(future, r.future);
                pending.push_back((future, r.future, (r.size <= READBACK_SLOT_DATA as u64).then_some(w[0])));
            }
            Msg::TakeReadback => {
                // (Data already handed to the shared page, while the client was not looking there, is answered from there.)
                let data = match m.taken.remove(&w[0]) {
                    Some(d) => Some(d),
                    None => shared.readbacks[w[0] as usize % READBACK_SLOTS]
                        .take(w[0])
                        .or_else(|| m.readbacks.get(&w[0]).and_then(|(id, _)| adapter.take_readback(*id))),
                };
                match data {
                    Some(d) => {
                        if let Some((_, future)) = m.readbacks.remove(&w[0]) {
                            m.futures.remove(&future);
                            pending.retain(|p| p.0 != future);
                        }
                        write_frame(fd, REPLY, &[1], &d)?;
                    }
                    None => write_frame(fd, REPLY, &[0], &[])?,
                }
            }
            Msg::ReleaseReadback => {
                m.taken.remove(&w[0]);
                let _ = shared.readbacks[w[0] as usize % READBACK_SLOTS].take(w[0]);
                if let Some((id, future)) = m.readbacks.remove(&w[0]) {
                    adapter.release_readback(id);
                    m.futures.remove(&future);
                    pending.retain(|p| p.0 != future);
                }
            }
            Msg::OnSubmittedWorkDone => {
                let f = adapter.on_submitted_work_done();
                m.futures.insert(u64_at(w, 0), f);
                pending.push_back((u64_at(w, 0), f, None));
            }
            Msg::Poll => {
                let done = m.futures.get(&u64_at(w, 0)).is_none_or(|f| adapter.poll(*f));
                write_frame(fd, REPLY, &[done as u32], &[])?;
            }
            Msg::Wait => {
                let r = match m.futures.get(&u64_at(w, 0)) {
                    Some(f) => adapter.wait(*f, u64_at(w, 2)),
                    None => WaitResult::Completed,
                };
                write_frame(fd, REPLY, &[wait_code(r)], &[])?;
            }
            Msg::ReleaseFuture => {
                // (A released future is not looked at again: the adapter's id may name another one later.)
                pending.retain(|p| p.0 != u64_at(w, 0));
                if let Some(f) = m.futures.remove(&u64_at(w, 0)) {
                    adapter.release_future(f);
                }
            }
            Msg::DeviceLost => match adapter.device_lost() {
                None => write_frame(fd, REPLY, &[0], &[])?,
                Some(l) => write_frame(fd, REPLY, &[if l.destroyed { 2 } else { 1 }], l.message.as_bytes())?,
            },
            Msg::TakeErrors => {
                let mut errors = std::mem::take(&mut m.errors);
                errors.extend(adapter.take_errors());
                shared.errors.store(0, Ordering::Release);
                let mut words = vec![errors.len() as u32];
                words.extend(errors.iter().map(|e| e.len() as u32));
                write_frame(fd, REPLY, &words, errors.concat().as_bytes())?;
            }
        }
        // (Published before `handled`: a client that sees its creations handled sees their outcome, see `SharedPage::oom`.)
        // (Stored only when they change: the client reads them for every command, see `SharedPage::handled`.)
        let oom = adapter.out_of_memory_count_async();
        if shared.oom.load(Ordering::Relaxed) != oom {
            shared.oom.store(oom, Ordering::Release);
        }
        let lost = match adapter.device_lost() {
            None => 0,
            Some(l) if l.destroyed => 2,
            Some(_) => 1,
        };
        if shared.lost.load(Ordering::Relaxed) != lost {
            shared.lost.store(lost, Ordering::Release);
        }
        // The errors Dawn has reported by now are published, so the client learns of them without asking.
        let fresh = adapter.take_errors();
        if !fresh.is_empty() {
            m.errors.extend(fresh);
            shared.errors.store(m.errors.len() as u32, Ordering::Release);
        }
        // The submitted work found complete is published: after a submission or a question about it, else at most every 100 us
        // (looking costs the adapter an event poll).
        if !pending.is_empty() && (matches!(msg, Msg::Submit | Msg::Poll | Msg::Wait | Msg::OnSubmittedWorkDone) || looked.elapsed().as_micros() >= 100) {
            looked = std::time::Instant::now();
            publish_done(adapter, shared, &mut m, &mut pending);
        }
        // (The adapter copied what it keeps of the bytes: the client may write over them.)
        if let (Some(end), Some(ring)) = (bulk_end, bulk) {
            // (Monotonic: a stream's arena is named by a request sent after later ring bytes, see `Conn::bulk_reserved`.)
            ring.read().fetch_max(end, Ordering::Release);
        }
        handled += 1;
        shared.handled.store(handled, Ordering::Release);
    }
}

fn create(a: &dyn GraphicsAdapter, m: &mut Maps, w: &[u32]) {
    let k = w[0] as usize;
    let client_id = w[1];
    let mut r = WireReader::with_ids(&w[2..], m);
    let id = match KINDS[k] {
        IdKind::Buffer => a.create_buffer(&read_buffer_desc(&mut r)).0,
        IdKind::Texture => a.create_texture(&read_texture_desc(&mut r)).0,
        IdKind::TextureView => {
            let (texture, desc) = read_view_desc(&mut r);
            a.create_texture_view(texture, &desc).0
        }
        IdKind::Sampler => a.create_sampler(&read_sampler_desc(&mut r)).0,
        IdKind::ShaderModule => a.create_shader_module(&read_shader_module_desc(&mut r)).0,
        IdKind::BindGroupLayout => a.create_bind_group_layout(&read_bgl(&mut r)).0,
        IdKind::PipelineLayout => a.create_pipeline_layout(&read_pipeline_layout_desc(&mut r)).0,
        IdKind::RenderPipeline => a.create_render_pipeline(&read_render_pipeline(&mut r)).0,
        IdKind::ComputePipeline => a.create_compute_pipeline(&read_compute_pipeline(&mut r)).0,
        IdKind::BindGroup => a.create_bind_group(&read_bind_group(&mut r)).0,
        IdKind::QuerySet => a.create_query_set(&read_query_set_desc(&mut r)).0,
    };
    m.objects[k].insert(client_id, id);
}
