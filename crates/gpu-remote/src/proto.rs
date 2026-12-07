//! The protocol between the client adapter and the GPU process.
//!
//! A frame is a 16-byte header (`code`, word count, byte count as two words), the words (descriptors and command
//! lists in the `gpu::wire` encoding) and the bytes (buffer data, readback data, strings). Client frames carry a
//! [`Msg`] code; only the requests marked "reply" get an answer frame (code 0), in order. Everything else is
//! fire-and-forget and buffered by the client until the next reply request or a buffer limit.
//!
//! The GPU process starts with a [`HELLO`] frame (limits, features and adapter info, or the failure). A page of
//! shared memory ([`SharedPage`]) carries the device-lost state, which the engine checks before every draw: reading it
//! costs no round trip.

use std::ffi::c_int;
use std::io;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use gpu::decode::{IdKind, WireReader};
use gpu::*;

use crate::sys;

/// Client requests.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Msg {
    /// `kind id` + descriptor words (a texture view: the texture id first, as `encode_texture_view_desc` writes).
    Create = 1,
    /// `kind id`.
    Release = 2,
    /// `buffer offset:u64`, bytes: the data.
    WriteBuffer = 3,
    /// `nwrites (buffer offset:u64 len)*` + command words; bytes: the write data, concatenated.
    Submit = 4,
    /// `readback future:u64` + read source words.
    Readback = 5,
    /// `readback`. Reply: `taken` (0 / 1), bytes: the data.
    TakeReadback = 6,
    /// `readback`.
    ReleaseReadback = 7,
    /// `future:u64`.
    OnSubmittedWorkDone = 8,
    /// `future:u64`. Reply: `done`.
    Poll = 9,
    /// `future:u64 timeout_ns:u64`. Reply: [`wait_code`].
    Wait = 10,
    /// `future:u64`.
    ReleaseFuture = 11,
    /// Reply: `state` (0 alive, 1 lost, 2 destroyed), bytes: the message.
    DeviceLost = 12,
    /// Reply: `count len*`, bytes: the messages, concatenated.
    TakeErrors = 13,
}

impl Msg {
    pub const ALL: [Msg; 13] = [
        Msg::Create,
        Msg::Release,
        Msg::WriteBuffer,
        Msg::Submit,
        Msg::Readback,
        Msg::TakeReadback,
        Msg::ReleaseReadback,
        Msg::OnSubmittedWorkDone,
        Msg::Poll,
        Msg::Wait,
        Msg::ReleaseFuture,
        Msg::DeviceLost,
        Msg::TakeErrors,
    ];

    pub fn from_raw(raw: u32) -> Option<Msg> {
        Msg::ALL.iter().copied().find(|m| *m as u32 == raw)
    }
}

/// The code of the GPU process's first frame.
pub const HELLO: u32 = 0x4845_4c4f;
/// The code of a reply.
pub const REPLY: u32 = 0;

/// Object kinds of `Create` / `Release`, by their index in this table.
pub const KINDS: [IdKind; 11] = [
    IdKind::Buffer,
    IdKind::Texture,
    IdKind::TextureView,
    IdKind::Sampler,
    IdKind::ShaderModule,
    IdKind::BindGroupLayout,
    IdKind::PipelineLayout,
    IdKind::RenderPipeline,
    IdKind::ComputePipeline,
    IdKind::BindGroup,
    IdKind::QuerySet,
];

pub fn kind_index(k: IdKind) -> u32 {
    KINDS.iter().position(|x| *x == k).expect("kind") as u32
}

/// The kind and raw handle of a resource.
pub fn resource_parts(r: Resource) -> (IdKind, u32) {
    match r {
        Resource::Buffer(i) => (IdKind::Buffer, i.0),
        Resource::Texture(i) => (IdKind::Texture, i.0),
        Resource::TextureView(i) => (IdKind::TextureView, i.0),
        Resource::Sampler(i) => (IdKind::Sampler, i.0),
        Resource::ShaderModule(i) => (IdKind::ShaderModule, i.0),
        Resource::BindGroupLayout(i) => (IdKind::BindGroupLayout, i.0),
        Resource::PipelineLayout(i) => (IdKind::PipelineLayout, i.0),
        Resource::RenderPipeline(i) => (IdKind::RenderPipeline, i.0),
        Resource::ComputePipeline(i) => (IdKind::ComputePipeline, i.0),
        Resource::BindGroup(i) => (IdKind::BindGroup, i.0),
        Resource::QuerySet(i) => (IdKind::QuerySet, i.0),
    }
}

/// The resource of a kind and raw handle.
pub fn resource(kind: IdKind, id: u32) -> Resource {
    match kind {
        IdKind::Buffer => Resource::Buffer(BufferId(id)),
        IdKind::Texture => Resource::Texture(TextureId(id)),
        IdKind::TextureView => Resource::TextureView(TextureViewId(id)),
        IdKind::Sampler => Resource::Sampler(SamplerId(id)),
        IdKind::ShaderModule => Resource::ShaderModule(ShaderModuleId(id)),
        IdKind::BindGroupLayout => Resource::BindGroupLayout(BindGroupLayoutId(id)),
        IdKind::PipelineLayout => Resource::PipelineLayout(PipelineLayoutId(id)),
        IdKind::RenderPipeline => Resource::RenderPipeline(RenderPipelineId(id)),
        IdKind::ComputePipeline => Resource::ComputePipeline(ComputePipelineId(id)),
        IdKind::BindGroup => Resource::BindGroup(BindGroupId(id)),
        IdKind::QuerySet => Resource::QuerySet(QuerySetId(id)),
    }
}

pub fn wait_code(r: WaitResult) -> u32 {
    match r {
        WaitResult::Completed => 0,
        WaitResult::TimedOut => 1,
        WaitResult::WouldBlock => 2,
        WaitResult::Lost => 3,
    }
}

pub fn wait_result(code: u32) -> WaitResult {
    match code {
        0 => WaitResult::Completed,
        1 => WaitResult::TimedOut,
        2 => WaitResult::WouldBlock,
        _ => WaitResult::Lost,
    }
}

/// The shared page: written by the GPU process after every request, read by the client at any time.
#[repr(C)]
pub struct SharedPage {
    /// 0 alive, 1 lost, 2 destroyed (written by the GPU process).
    pub lost: AtomicU32,
    /// 1 once the client lost its connection to the GPU process (written by the client).
    pub gone: AtomicU32,
    /// Errors the GPU process holds that the client has not taken (written by the GPU process): a client that sees 0 has
    /// nothing to ask for.
    pub errors: AtomicU32,
    /// What this GPU process publishes beyond the fields above ([`FEATURE_DONE_RING`]), written before it serves.
    pub features: AtomicU32,
    /// The adapter's `out_of_memory_count` (allocations that failed for good), published by the GPU process after each request
    /// that changed it (before `handled`): once `handled` covers a creation, this covers its outcome.
    pub oom: AtomicU64,
    /// (The fields above are read by the client for every GL command and written by the GPU process only when they change; the
    /// counter below is written after every request: on a cache line of its own, so those reads do not miss each time.)
    _pad: [u64; 5],
    /// Requests handled so far (written by the GPU process after each one): equal to the client's count of the ones it sent, the
    /// GPU process has nothing of the client's left to do.
    pub handled: AtomicU64,
    /// Client ids of `OnSubmittedWorkDone` futures the GPU process found complete, each at `id % DONE_SLOTS` (written by the GPU
    /// process as it notices them): the client learns of the completion of submitted work without a request that waits behind
    /// the work queued before it.
    pub done: [AtomicU64; DONE_SLOTS],
    /// The data of small readbacks found complete, each at `readback id % READBACK_SLOTS` (see [`ReadbackSlot`]).
    pub readbacks: [ReadbackSlot; READBACK_SLOTS],
}

/// One small readback's data, handed to the client without a request (`FEATURE_READBACK_DATA`). `id` 0: free; the GPU process
/// fills a free slot (data and `len` first, then `id`, release), the client takes the data of its readback `id` and frees the
/// slot (`id` 0, release). A slot that is not free is not written: that readback's data comes with `TakeReadback` as before.
#[repr(C)]
pub struct ReadbackSlot {
    pub id: AtomicU32,
    pub len: AtomicU32,
    data: std::cell::UnsafeCell<[u8; READBACK_SLOT_DATA]>,
}

// SAFETY: `data` is written only by the GPU process while `id` is 0 and read only by the client while `id` is its readback, both
// ordered by the release / acquire operations on `id` (see the type's documentation).
unsafe impl Sync for ReadbackSlot {}

impl ReadbackSlot {
    /// The GPU process: puts the data of readback `id` here when the slot is free (`false`: it is not, or the data is too large).
    pub fn put(&self, id: u32, data: &[u8]) -> bool {
        if id == 0 || data.len() > READBACK_SLOT_DATA || self.id.load(Ordering::Acquire) != 0 {
            return false;
        }
        // SAFETY: the slot is free, so the client does not read `data` (only the GPU process's one thread writes slots).
        unsafe { (&mut *self.data.get())[..data.len()].copy_from_slice(data) };
        self.len.store(data.len() as u32, Ordering::Relaxed);
        self.id.store(id, Ordering::Release);
        true
    }

    /// Takes the data of readback `id` when the slot holds it, and frees the slot. (Called by one side at a time for a given
    /// `id`: the client, or the GPU process answering the client's `TakeReadback` / `ReleaseReadback` for it.)
    pub fn take(&self, id: u32) -> Option<Vec<u8>> {
        if id == 0 || self.id.load(Ordering::Acquire) != id {
            return None;
        }
        let len = (self.len.load(Ordering::Relaxed) as usize).min(READBACK_SLOT_DATA);
        // SAFETY: the slot holds readback `id` (acquired above): the GPU process does not write it until it is freed below.
        let v = unsafe { (&*self.data.get())[..len].to_vec() };
        self.id.store(0, Ordering::Release);
        Some(v)
    }
}

/// See [`SharedPage::readbacks`].
pub const READBACK_SLOTS: usize = 128;
/// Bytes of data a [`ReadbackSlot`] holds.
pub const READBACK_SLOT_DATA: usize = 4096 - 8;

pub const SHARED_BYTES: usize = std::mem::size_of::<SharedPage>().next_multiple_of(4096);
/// See [`SharedPage::done`].
pub const DONE_SLOTS: usize = 64;
/// [`SharedPage::features`]: `handled` and `done` are kept.
pub const FEATURE_DONE_RING: u32 = 1;
/// [`SharedPage::features`]: `done` has every future (readbacks too), published in the order of the requests that made them
/// (a slot holding a later id means the future was published), and the GPU process publishes them while it waits for requests:
/// a future not published is not complete yet, and will be published without a request.
pub const FEATURE_READBACK_RING: u32 = 2;
/// [`SharedPage::features`]: small readbacks found complete may have their data in [`SharedPage::readbacks`].
pub const FEATURE_READBACK_DATA: u32 = 4;
const _: () = assert!(std::mem::size_of::<SharedPage>() <= SHARED_BYTES);
const _: () = assert!(std::mem::offset_of!(SharedPage, handled) == 64);

/// Bytes of the bulk ring (see [`BulkRing`]), its header included.
pub const BULK_BYTES: usize = 16 << 20;
/// Bytes of the bulk ring's header (the read counter, on a cache line of its own).
pub const BULK_HEADER: usize = 64;
/// Bytes the bulk ring holds.
pub const BULK_CAPACITY: usize = BULK_BYTES - BULK_HEADER;
/// Request code flag: the request's bytes are in the bulk ring, not in the frame; its last three words are the ring position
/// after them (`end:u64`) and their length.
pub const BULK_FLAG: u32 = 0x8000_0000;

/// The bulk ring: shared memory (a second memfd, `--bulk`) the client puts the bytes of large requests (writes, submissions
/// with their uploads) in, instead of sending them through the socket; the GPU process uses them where they are. Positions
/// are byte counters that only grow (a request's bytes are at `(end - len) % BULK_CAPACITY`, contiguous: the client skips
/// the rest of the ring when they would wrap). The GPU process stores the end of each request it has handled in the header
/// (release); the client writes only bytes the GPU process is done with (acquire). Requests stay in order on the socket, so
/// the bytes of one are always handled before those of the next.
#[derive(Clone, Copy)]
pub struct BulkRing {
    base: *mut u8,
}

// SAFETY: the bytes are written only by the client where the GPU process has finished reading (ordered by the header's
// release / acquire), and read only by the GPU process between the frame that names them and the release of their end.
unsafe impl Send for BulkRing {}
unsafe impl Sync for BulkRing {}

impl BulkRing {
    /// # Safety
    /// `base` is a mapping of [`BULK_BYTES`] bytes, page aligned, never unmapped.
    pub unsafe fn new(base: *mut u8) -> BulkRing {
        BulkRing { base }
    }

    /// The end of the bytes the GPU process has handled.
    pub fn read(&self) -> &AtomicU64 {
        // SAFETY: the header starts the page-aligned mapping and is used only as this atomic.
        unsafe { &*(self.base as *const AtomicU64) }
    }

    /// The GPU process: the bytes of a request (`end`, `len` from its frame). `None`: not inside the ring.
    ///
    /// # Safety
    /// The client does not write them until their end is stored in [`BulkRing::read`], and the slice is not used after that.
    pub unsafe fn bytes<'a>(self, end: u64, len: usize) -> Option<&'a [u8]> {
        let start = end.checked_sub(len as u64)?;
        let at = (start % BULK_CAPACITY as u64) as usize;
        if at + len > BULK_CAPACITY {
            return None;
        }
        // SAFETY: inside the data of the mapping (checked above); not written meanwhile (the caller's contract).
        Some(unsafe { std::slice::from_raw_parts(self.base.add(BULK_HEADER + at), len) })
    }

    /// The client: where the ring's data starts.
    pub fn data(&self) -> *mut u8 {
        // SAFETY: the header is BULK_HEADER bytes of the mapping.
        unsafe { self.base.add(BULK_HEADER) }
    }
}

/// One frame.
#[derive(Default, Debug)]
pub struct Frame {
    pub code: u32,
    pub words: Vec<u32>,
    pub bytes: Vec<u8>,
}

/// The header and words of a frame whose bytes follow (`nbytes` of them).
pub fn frame_head(out: &mut Vec<u8>, code: u32, words: &[u32], nbytes: usize) {
    out.reserve(16 + words.len() * 4);
    out.extend_from_slice(&code.to_le_bytes());
    out.extend_from_slice(&(words.len() as u32).to_le_bytes());
    out.extend_from_slice(&(nbytes as u64).to_le_bytes());
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

/// Reads one frame.
pub fn read_frame(fd: c_int) -> io::Result<Frame> {
    let mut head = [0u8; 16];
    sys::recv_exact(fd, &mut head)?;
    let code = u32::from_le_bytes(head[0..4].try_into().unwrap());
    let nwords = u32::from_le_bytes(head[4..8].try_into().unwrap()) as usize;
    let nbytes = u64::from_le_bytes(head[8..16].try_into().unwrap()) as usize;
    let mut raw = vec![0u8; nwords * 4];
    sys::recv_exact(fd, &mut raw)?;
    let words = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut bytes = vec![0u8; nbytes];
    sys::recv_exact(fd, &mut bytes)?;
    Ok(Frame { code, words, bytes })
}

/// Sends one frame (a small one with one call).
pub fn write_frame(fd: c_int, code: u32, words: &[u32], bytes: &[u8]) -> io::Result<()> {
    let mut out = Vec::new();
    frame_head(&mut out, code, words, bytes.len());
    if bytes.len() <= 64 << 10 {
        out.extend_from_slice(bytes);
        return sys::send_all(fd, &out);
    }
    sys::send_all(fd, &out)?;
    sys::send_all(fd, bytes)
}

/// Reads frames through a buffer: one `recv` takes whatever the peer has sent (many small frames at once), and a frame's words
/// and bytes go into the vectors of the [`Frame`] given, which are kept from one frame to the next (no allocation, no zeroing).
pub struct FrameReader {
    buf: Box<[u8]>,
    start: usize,
    end: usize,
}

impl Default for FrameReader {
    fn default() -> Self {
        FrameReader { buf: vec![0u8; 256 << 10].into_boxed_slice(), start: 0, end: 0 }
    }
}

/// Bytes of a frame above which they are received into the frame directly, not through the buffer.
const DIRECT_RECV: usize = 64 << 10;
/// A frame's byte vector larger than this is not kept for the next frame.
const KEEP_BYTES: usize = 16 << 20;

impl FrameReader {
    fn buffered(&self) -> usize {
        self.end - self.start
    }

    /// Whether a whole frame is in the buffer (reading it does not wait).
    pub fn has_frame(&self) -> bool {
        let b = &self.buf[self.start..self.end];
        if b.len() < 16 {
            return false;
        }
        let nwords = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
        let nbytes = u64::from_le_bytes(b[8..16].try_into().unwrap()) as usize;
        b.len() - 16 >= nwords.saturating_mul(4).saturating_add(nbytes)
    }

    /// Receives more (waiting for some) into the free end of the buffer, moving what is buffered to its start first when needed.
    fn fill(&mut self, fd: c_int) -> io::Result<()> {
        if self.start == self.end {
            self.start = 0;
            self.end = 0;
        } else if self.end == self.buf.len() {
            self.buf.copy_within(self.start..self.end, 0);
            self.end -= self.start;
            self.start = 0;
        }
        let n = sys::recv_some(fd, &mut self.buf[self.end..])?;
        self.end += n;
        Ok(())
    }

    /// Makes `n` bytes (at most the buffer's size) buffered.
    fn want(&mut self, fd: c_int, n: usize) -> io::Result<()> {
        debug_assert!(n <= self.buf.len());
        if self.buf.len() - self.start < n {
            self.buf.copy_within(self.start..self.end, 0);
            self.end -= self.start;
            self.start = 0;
        }
        while self.buffered() < n {
            self.fill(fd)?;
        }
        Ok(())
    }

    /// Passes the next `n` bytes of the stream to `sink`, in pieces.
    fn take(&mut self, fd: c_int, mut n: usize, mut sink: impl FnMut(&[u8])) -> io::Result<()> {
        while n > 0 {
            if self.buffered() == 0 {
                self.fill(fd)?;
            }
            let k = n.min(self.buffered());
            sink(&self.buf[self.start..self.start + k]);
            self.start += k;
            n -= k;
        }
        Ok(())
    }

    /// Reads the next frame into `f` (waiting for it). An end of stream before its first byte is `UnexpectedEof`.
    pub fn read(&mut self, fd: c_int, f: &mut Frame) -> io::Result<()> {
        self.want(fd, 16)?;
        let h = &self.buf[self.start..self.start + 16];
        f.code = u32::from_le_bytes(h[0..4].try_into().unwrap());
        let nwords = u32::from_le_bytes(h[4..8].try_into().unwrap()) as usize;
        let nbytes = u64::from_le_bytes(h[8..16].try_into().unwrap()) as usize;
        self.start += 16;
        f.words.clear();
        let mut carry = [0u8; 4];
        let mut have = 0usize;
        self.take(fd, nwords * 4, |piece| {
            let mut p = piece;
            if have > 0 {
                let k = (4 - have).min(p.len());
                carry[have..have + k].copy_from_slice(&p[..k]);
                have += k;
                p = &p[k..];
                if have < 4 {
                    return;
                }
                f.words.push(u32::from_le_bytes(carry));
                have = 0;
            }
            let whole = p.len() / 4 * 4;
            f.words.extend(p[..whole].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())));
            let rest = &p[whole..];
            carry[..rest.len()].copy_from_slice(rest);
            have = rest.len();
        })?;
        if f.bytes.capacity() > KEEP_BYTES {
            f.bytes = Vec::new();
        }
        f.bytes.clear();
        f.bytes.reserve(nbytes);
        // What is buffered first, then a large rest straight into the frame.
        let first = nbytes.min(self.buffered());
        f.bytes.extend_from_slice(&self.buf[self.start..self.start + first]);
        self.start += first;
        let mut rest = nbytes - first;
        while rest >= DIRECT_RECV {
            let len = f.bytes.len();
            // SAFETY: `reserve(nbytes)` made room for `rest` more bytes after `len`; `recv_some_raw` writes at most `rest` bytes
            // there, and the length grows by exactly what it wrote.
            unsafe {
                let n = sys::recv_some_raw(fd, f.bytes.as_mut_ptr().add(len), rest)?;
                f.bytes.set_len(len + n);
            }
            rest = nbytes - f.bytes.len();
        }
        self.take(fd, rest, |piece| f.bytes.extend_from_slice(piece))?;
        Ok(())
    }
}

/// What the client learns from [`HELLO`].
pub struct Hello {
    pub limits: Limits,
    pub features: Features,
    pub info: AdapterInfo,
}

pub fn encode_hello(w: &mut WireWriter, a: &dyn GraphicsAdapter) {
    let limits = a.limits();
    w.u32(Limits::NAMES.len() as u32);
    for i in 0..Limits::NAMES.len() {
        w.opt_u64(limits.get_by_index(i));
    }
    let features: Vec<Feature> = a.features().iter().collect();
    w.list(&features, |w, f| w.en(*f));
    let i = a.info();
    for s in [&i.vendor, &i.architecture, &i.device, &i.description, &i.backend] {
        w.str(s);
    }
    w.u32(i.subgroup_min_size);
    w.u32(i.subgroup_max_size);
    w.str(&i.browser);
    w.u64(i.device_memory);
}

pub fn decode_hello(words: &[u32]) -> Hello {
    let mut r = WireReader::new(words);
    let mut limits = Limits::default();
    let n = r.u32() as usize;
    for i in 0..n {
        if let Some(v) = r.opt(|r| r.u64()) {
            limits.set_by_index(i, v);
        }
    }
    let features: Features = r.list(|r| r.en::<Feature>()).into_iter().collect();
    let info = AdapterInfo {
        vendor: r.str(),
        architecture: r.str(),
        device: r.str(),
        description: r.str(),
        backend: r.str(),
        subgroup_min_size: r.u32(),
        subgroup_max_size: r.u32(),
        browser: r.str(),
        device_memory: r.u64(),
    };
    Hello { limits, features, info }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames sent in pieces of every size (a frame split anywhere, several in one piece, bytes larger than the buffer) are read
    /// back as they were written.
    #[test]
    fn frame_reader_reassembles_frames() {
        let (a, b) = std::os::unix::net::UnixStream::pair().unwrap();
        use std::os::fd::AsRawFd;
        let frames: Vec<(u32, Vec<u32>, Vec<u8>)> = (0..200u32)
            .map(|i| {
                let nw = (i * 7 % 13) as usize;
                let nb = match i % 5 {
                    0 => 0,
                    1 => 3,
                    2 => 1000,
                    3 => (300 << 10) + i as usize,
                    _ => (70 << 10) + 1,
                };
                (i + 1, (0..nw as u32).map(|w| w ^ i.wrapping_mul(977)).collect(), (0..nb).map(|k| (k as u32 ^ i) as u8).collect())
            })
            .collect();
        let mut stream = Vec::new();
        for (code, words, bytes) in &frames {
            frame_head(&mut stream, *code, words, bytes.len());
            stream.extend_from_slice(bytes);
        }
        let writer = std::thread::spawn(move || {
            let mut at = 0usize;
            let mut k = 1usize;
            while at < stream.len() {
                let n = (k * 7919 % 150_001 + 1).min(stream.len() - at);
                crate::sys::send_all(a.as_raw_fd(), &stream[at..at + n]).unwrap();
                at += n;
                k += 1;
            }
            drop(a);
        });
        let mut r = FrameReader::default();
        let mut f = Frame::default();
        for (code, words, bytes) in &frames {
            r.read(b.as_raw_fd(), &mut f).unwrap();
            assert_eq!(f.code, *code);
            assert_eq!(&f.words, words);
            assert!(&f.bytes == bytes, "bytes of frame {code}");
        }
        assert_eq!(r.read(b.as_raw_fd(), &mut f).unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
        writer.join().unwrap();
    }
}
