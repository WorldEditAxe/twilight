//! Draws and dispatches that dereference device addresses: the buffers that have one are copied into the device's
//! address arena before them and back after them (see [`crate::bda_gpu`]).

use super::*;
use crate::bda_gpu::ArenaSlot;

impl Exec<'_> {
    /// Copies the buffers with a device address into the arena for a draw or dispatch of `pipe` (nothing when its
    /// shaders use no addresses), and those of the descriptors bound for `bp` that a pipeline reading its buffers from the arena
    /// needs and that have none. Ends the open pass: the caller (re)opens it. [`Exec::flush_bda`] copies them back.
    pub(super) fn sync_bda(&mut self, pipe: &Pipeline, bp: usize) {
        self.abort_possible |= pipe.groups.iter().any(|g| g.with_abort);
        // (The storage images the last draw had in the arena go back before anything else takes their place there.)
        if !self.bindless_image_pitches.is_empty() {
            self.flush_bda();
            self.flush_image_mirrors();
            self.bindless_image_pitches.clear();
        }
        if !pipe.groups.iter().any(|g| g.with_arena) {
            // (The buffers of an arena copy kept from the dispatches before are read here as they are.)
            self.flush_bda();
            return;
        }
        let writes = pipe.groups.iter().any(|g| g.with_arena && g.arena_writable);
        let mut wanted = if pipe.arena_buffers { self.unaddressed_buffers(pipe, bp) } else { Vec::new() };
        // (The buffers of the very long arrays, and the storage images, which are copied into the arena for the draw: see `crate::bindless`.)
        let (table_buffers, table_images) = self.bindless_arena_parts(pipe, bp);
        let addressed_tables = table_buffers.iter().any(|b| b.device_address().is_some());
        for b in table_buffers {
            if b.device_address().is_none() && !wanted.iter().any(|w| w.id == b.id) {
                wanted.push(b);
            }
        }
        // (The inline uniform blocks a pipeline reading its buffers from the arena has are copied there for each draw, too.)
        let inline = if pipe.arena_buffers { self.inline_blocks(pipe, bp) } else { Vec::new() };
        if !table_images.is_empty() {
            self.flush_bda();
            self.flush_image_mirrors();
        } else if !inline.is_empty() {
            // (The mirrors of images stay: this draw's are made already, from the images as they are.)
            self.flush_bda();
        }
        let base = if addressed_tables { align_up(self.dev.addresses.high_water(), 256) } else { self.arena_base(pipe, bp, &wanted) };
        if !self.bda_pending.is_empty() {
            // (The arena holds every buffer with an address already, unless the copy before read none: only the copies of the others
            // the pipeline reads can be missing.)
            if wanted.iter().all(|b| self.bda_staged.contains_key(&b.id)) && (base == 0 || !self.bda_bare) {
                self.bda_writes |= writes;
                return;
            }
            self.flush_bda();
        }
        self.bda_writes = writes;
        self.stream.end_pass();
        let (staged, end) = self.stage_buffers(&wanted, base);
        self.bda_bare = base == 0;
        let mut end = end;
        self.bindless_image_places.clear();
        for view in &table_images {
            let Some(bytes) = view.mirror_bytes() else { continue };
            let key = view.mirror_key();
            if !self.bindless_image_places.iter().any(|p| p.0 == key) {
                // (The texels of an image are copied to one window.)
                let window = self.dev.bda_arena_limit();
                let mut at = align_up(end, 256);
                if at / window != (at + bytes.max(1) - 1) / window {
                    at = (at / window + 1) * window;
                }
                self.bindless_image_places.push((key, at, view.clone()));
                end = at + bytes;
            }
        }
        self.bda_inline.clear();
        let mut inline_places = Vec::with_capacity(inline.len());
        for (key, bytes) in inline {
            let at = align_up(end, 256);
            end = at + bytes.len() as u64;
            self.bda_inline.insert(key, (at, bytes.len() as u64));
            inline_places.push((at, bytes));
        }
        let windows = pipe.groups.iter().map(|g| g.arena_windows).max().unwrap_or(1);
        let size = self.dev.prepare_bda_arena(self.stream, end, windows);
        let mut slots = if base == 0 { Vec::new() } else { self.dev.bda_slots(size) };
        slots.extend(staged);
        for s in &slots {
            s.buffer.upload_host_changes(self.stream);
            let mut at = s.offset;
            for (gpu, local, n) in s.buffer.pieces(0, s.size) {
                let mut done = 0;
                for (window, inside, m) in self.dev.arena_pieces(at, n) {
                    self.stream.command(Command::CopyBufferToBuffer { src: gpu, src_offset: local + done, dst: window, dst_offset: inside, size: m });
                    done += m;
                }
                at += n;
            }
        }
        self.bda_pending = slots;
        for (at, mut bytes) in inline_places {
            bytes.resize(bytes.len().next_multiple_of(4), 0);
            if bytes.is_empty() {
                continue;
            }
            let (src, src_offset) = self.stream.stage(&bytes, 256);
            let mut done = 0;
            for (window, inside, m) in self.dev.arena_pieces(at, bytes.len() as u64) {
                self.stream.command(Command::CopyBufferToBuffer { src, src_offset: src_offset + done, dst: window, dst_offset: inside, size: m });
                done += m;
            }
        }
        for (_, at, view) in std::mem::take(&mut self.bindless_image_places).into_iter().collect::<Vec<_>>().iter().cloned().collect::<Vec<_>>() {
            let Some(&(arena, inside, _)) = self.dev.arena_pieces(at, 1).first() else { continue };
            if let Some(m) = view.mirror_in(self.stream, arena, inside) {
                let (id, mip, first, count) = view.mirror_key();
                self.bindless_image_pitches.push((id, mip, first, count, at, m.pitch));
                self.image_pending.push(m);
            }
        }
    }

    /// `pipe` (bound at the bind point `bp`), or the same pipeline with the arena in windows, when it reads its buffers from the arena
    /// and the copies of those that have no address (see [`Exec::stage_buffers`]) end past what one binding of the arena holds: the
    /// range of a storage descriptor may be larger than a WebGPU binding (a pipeline reading its buffers from the arena has no binding
    /// to spare for windows of its own, see `crate::windows`), and the arena in windows reaches all of it. As many windows as the copies
    /// need, and as the stages have storage bindings left for (see [`Exec::arena_room`]); past those, the copies read zeros.
    pub(super) fn with_arena_windows(&self, pipe: Arc<Pipeline>, bp: usize) -> Arc<Pipeline> {
        if !pipe.arena_buffers || (pipe.arena_source.is_none() && pipe.wide_source.is_none()) || pipe.groups.iter().any(|g| g.arena_windows > 1) {
            return pipe;
        }
        let limit = self.dev.bda_arena_limit();
        let wanted = self.unaddressed_buffers(&pipe, bp);
        let end = wanted.iter().fold(self.arena_base(&pipe, bp, &wanted), |end, b| end + align_up(b.gpu_size(), 256));
        if end <= limit {
            return pipe;
        }
        let windows = end.div_ceil(limit).min(u64::from(self.dev.bda_arena_windows_most())).min(1 + u64::from(self.arena_room(&pipe))) as u32;
        if windows < 2 {
            return pipe;
        }
        pipe.arena_variant(windows).unwrap_or(pipe)
    }

    /// The storage bindings the stages of `pipe` have left for more windows of the arena: the device's limit for a stage, less the
    /// storage buffers of the groups that the stage sees and those of the passes it runs in (exact for the task and mesh passes of a
    /// draw, the most a pass can bind for the other stages that run as compute passes, see `pipeline::PULLED_STAGE_BUFFERS`). Only the
    /// stages that bind the arena count.
    fn arena_room(&self, pipe: &Pipeline) -> u32 {
        use gpu::{shader_stage, BindingType, BufferBindingType};
        let most = self.dev.adapter.limits().max_storage_buffers_per_shader_stage as i64;
        let storage = |e: &&gpu::BindGroupLayoutEntry| matches!(e.ty, BindingType::Buffer { ty: BufferBindingType::Storage | BufferBindingType::ReadOnlyStorage, .. });
        // (The storage buffers the stage `stage` sees in `groups`, when it sees the arena there.)
        let used = |groups: &[GroupSpec], stage: u32| {
            let entries = || groups.iter().flat_map(|g| g.desc.entries.iter()).filter(move |e| e.visibility & stage != 0);
            entries().any(|e| e.binding == vk_shader::VK_ARENA_BINDING).then(|| entries().filter(storage).count() as i64)
        };
        let mut room = i64::MAX;
        let mesh = match &pipe.kind {
            Kind::Graphics(g) => g.mesh.as_ref(),
            _ => None,
        };
        // (The task and mesh passes have groups of their own, of the descriptors of their stage: see `crate::mesh`.)
        if let Some(me) = mesh {
            let variant = me.variant(self.dev, &pipe.groups, 0);
            let (mesh_groups, task_groups) = variant.pass_groups();
            let (mesh_own, task_own) = self.mesh_pass_buffers(me);
            if let Some(n) = used(mesh_groups, shader_stage::COMPUTE) {
                room = room.min(most - n - mesh_own);
            }
            if let Some(n) = task_groups.and_then(|t| used(t, shader_stage::COMPUTE)) {
                room = room.min(most - n - task_own);
            }
        }
        for stage in [shader_stage::VERTEX, shader_stage::FRAGMENT, shader_stage::COMPUTE] {
            if mesh.is_some() && stage == shader_stage::COMPUTE {
                continue;
            }
            let Some(n) = used(&pipe.groups, stage) else { continue };
            let own = match &pipe.kind {
                Kind::Graphics(_) if stage != shader_stage::FRAGMENT => crate::pipeline::PULLED_STAGE_BUFFERS as i64,
                _ => 0,
            };
            room = room.min(most - n - own);
        }
        if room == i64::MAX {
            return 0;
        }
        room.clamp(0, i64::from(u32::MAX)) as u32
    }

    /// The storage buffers the mesh pass and the task pass of a draw of `me` bind of their own (see `exec::mesh`).
    fn mesh_pass_buffers(&self, me: &crate::mesh::Mesh) -> (i64, i64) {
        let f = &me.facts;
        // (The outputs and the records with the index list; the table and the payloads of the task workgroups; the workgroup memory, or
        // the count of the primitives.)
        let task = me.task_facts.is_some();
        let mesh = 2 + i64::from(task) + i64::from(task && f.payload_bytes > 0) + i64::from(f.shared_bytes > 0 || self.counts_primitives());
        let task = me.task_facts.as_ref().map_or(0, |t| 1 + i64::from(t.payload_bytes > 0) + i64::from(t.shared_bytes > 0));
        (mesh, task)
    }

    /// The inline uniform blocks that the descriptors bound for `bp` give the records of `pipe`, with their set and binding.
    fn inline_blocks(&self, pipe: &Pipeline, bp: usize) -> Vec<((u32, u32), Vec<u8>)> {
        let mut out: Vec<((u32, u32), Vec<u8>)> = Vec::new();
        for &(set, binding, element) in &pipe.state_records {
            if element != 0 || out.iter().any(|b| b.0 == (set, binding)) {
                continue;
            }
            let Some(bound) = self.sets[bp].get(set as usize).and_then(|b| b.as_ref()) else { continue };
            let Some((bi, _)) = bound.set.layout.find(binding) else { continue };
            let data = lock(&bound.set.data);
            if let Some(crate::descriptor::Descriptor::Inline(bytes)) = data.slots.get(bi).and_then(|s| s.first()) {
                out.push(((set, binding), bytes.clone()));
            }
        }
        out
    }

    /// The buffers without an address that the descriptors bound for `bp` give the records of `pipe` (the arrays of buffers of a
    /// stage past WebGPU's bindings are read through the arena).
    fn unaddressed_buffers(&self, pipe: &Pipeline, bp: usize) -> Vec<Arc<Buffer>> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for &(set, binding, element) in &pipe.state_records {
            let Some((buffer, _, _)) = self.bound_buffer_range(set, bp, binding, element) else { continue };
            if buffer.device_address().is_none() && seen.insert(buffer.id) {
                out.push(buffer);
            }
        }
        out
    }

    /// Where the copies of the buffers without an address that a draw or dispatch of `pipe` reads from the arena start (`wanted`, and
    /// those of the descriptors bound for `bp`): above the ranges of the address space, or at the arena's first byte when the draw reads
    /// nothing at an address (no stage dereferences one, no descriptor it reads from the arena binds a buffer that has one, nor do the
    /// tables of the very long arrays, which the caller tells, and it reads no descriptor heap), so the arena holds no buffer with an
    /// address for it. (A range as large as the windows of the arena that a pipeline can bind then fits them: see
    /// [`Exec::with_arena_windows`].)
    fn arena_base(&self, pipe: &Pipeline, bp: usize, wanted: &[Arc<Buffer>]) -> u64 {
        let addressed = pipe.reads_addresses
            || pipe.layout.heap.is_some()
            || wanted.iter().any(|b| b.device_address().is_some())
            || pipe.state_records.iter().any(|&(set, binding, element)| self.bound_buffer_range(set, bp, binding, element).is_some_and(|(b, _, _)| b.device_address().is_some()));
        if addressed {
            align_up(self.dev.addresses.high_water(), 256)
        } else {
            0
        }
    }

    /// Gives `buffers` places in the arena from `base` (until the arena is full: the rest are left out and read as empty), and returns
    /// their copies to write and the end of the last one.
    fn stage_buffers(&mut self, buffers: &[Arc<Buffer>], base: u64) -> (Vec<ArenaSlot>, u64) {
        self.bda_staged.clear();
        let limit = self.dev.bda_arena_reach();
        let mut cursor = base;
        let mut slots = Vec::new();
        for buffer in buffers {
            let Some(gpu) = buffer.gpu() else { continue };
            let size = buffer.gpu_size();
            let end = cursor + align_up(size, 256);
            if end > limit {
                diag("the buffers of a stage do not fit the arena together: some read as empty");
                continue;
            }
            self.bda_staged.insert(buffer.id, cursor);
            slots.push(ArenaSlot { buffer: buffer.clone(), gpu, offset: cursor, size });
            cursor = end;
        }
        (slots, cursor)
    }

    /// Whether `buffer` holds writes that the dispatches before made through the arena and that the buffer does not have yet: the
    /// arena copy of consecutive dispatches stays until a command uses the buffers themselves (see [`Exec::keeps_arena_copy`]).
    fn arena_holds(&self, buffer: &Buffer) -> bool {
        self.bda_writes && self.bda_pending.iter().any(|s| s.buffer.id == buffer.id)
    }

    /// Copies the arena back when it holds writes to one of `buffers`, which a dispatch is about to read some other way than through
    /// the arena: the bytes of a descriptor heap or a descriptor buffer (see [`Exec::buffer_contents`]), a buffer a descriptor binds, the
    /// buffer under a texel buffer view. Ends the open pass, like [`Exec::flush_bda`].
    pub(super) fn settle_arena<'b>(&mut self, buffers: impl IntoIterator<Item = &'b Arc<Buffer>>) {
        if !self.bda_writes || self.bda_pending.is_empty() {
            return;
        }
        if buffers.into_iter().any(|b| self.arena_holds(b)) {
            self.flush_bda();
        }
    }

    /// [`Exec::settle_arena`] for the buffers that the descriptors bound for `bp` give `pipe` (the sets are resolved: see
    /// `prepare_dispatch`).
    pub(super) fn settle_arena_for(&mut self, pipe: &Pipeline, bp: usize) {
        if !self.bda_writes || self.bda_pending.is_empty() {
            return;
        }
        let mut buffers: Vec<Arc<Buffer>> = Vec::new();
        for e in pipe.groups.iter().flat_map(|g| g.entries.iter()) {
            match e.kind {
                EntryKind::UniformBuffer | EntryKind::StorageBuffer => buffers.extend(self.bound_buffer_range(e.set, bp, e.binding, e.element).map(|b| b.0)),
                EntryKind::UniformTexelBuffer | EntryKind::StorageTexelBuffer | EntryKind::BufferedTexelBuffer => {
                    buffers.extend(self.bound_texel(bp, e.set, e.binding, e.element).map(|v| v.buffer.clone()))
                }
                _ => {}
            }
        }
        self.settle_arena(&buffers);
    }

    /// Whether a draw or dispatch so far ran shaders that can abort (`VK_KHR_shader_abort`).
    pub fn abort_possible(&self) -> bool {
        self.abort_possible
    }

    /// Copies the buffers that [`Exec::sync_bda`] put into the arena back from it (the shaders may have written them).
    pub(super) fn flush_bda(&mut self) {
        if self.bda_pending.is_empty() {
            return;
        }
        self.stream.end_pass();
        let writes = self.bda_writes;
        self.bda_staged.clear();
        for s in std::mem::take(&mut self.bda_pending) {
            if writes {
                let mut at = s.offset;
                for (gpu, local, n) in s.buffer.pieces(0, s.size) {
                    let mut done = 0;
                    for (window, inside, m) in self.dev.arena_pieces(at, n) {
                        self.stream.command(Command::CopyBufferToBuffer { src: window, src_offset: inside, dst: gpu, dst_offset: local + done, size: m });
                        done += m;
                    }
                    at += n;
                }
                s.buffer.mark_gpu_written();
            }
        }
    }
}

/// The buffers of the arena copy a draw or dispatch is using.
pub(super) type Pending = Vec<ArenaSlot>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::DeviceMemory;
    use std::sync::atomic::Ordering;

    fn host_buffer(dev: &Arc<Device>) -> Arc<Buffer> {
        let b = Buffer::new(dev, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT).unwrap();
        assert_eq!(b.bind(DeviceMemory::new(4096, 1), 0), VK_SUCCESS);
        b
    }

    /// The state a dispatch that wrote `buffer` through an address leaves (its copy in the arena is kept for the dispatch after it).
    fn holding(ex: &mut Exec, buffer: &Arc<Buffer>, writes: bool) {
        ex.bda_pending = vec![ArenaSlot { buffer: buffer.clone(), gpu: buffer.gpu().unwrap(), offset: 0, size: 4096 }];
        ex.bda_writes = writes;
    }

    #[test]
    fn a_read_of_a_buffer_the_arena_holds_writes_to_copies_it_back_first() {
        // The bytes of a descriptor heap are read ahead of the dispatch that uses them, after the dispatch that wrote them.
        let (dev, null) = crate::testutil::test_device_null();
        let (written, other) = (host_buffer(&dev), host_buffer(&dev));
        let mut stream = lock(&dev.stream);
        dev.prepare_bda_arena(&mut stream, 4096, 1);
        let arena = dev.bda_arena().unwrap().0;
        let mut ex = Exec::new(&dev, &mut stream);
        holding(&mut ex, &written, true);
        // (A buffer the arena has no writes to is read as it is: the dispatches after the one that wrote keep their copy.)
        ex.buffer_contents(&other, 0, 16);
        assert_eq!(ex.bda_pending.len(), 1);
        assert!(!written.gpu_dirty.load(Ordering::SeqCst));
        ex.buffer_contents(&written, 0, 16);
        assert!(ex.bda_pending.is_empty());
        assert!(written.gpu_dirty.load(Ordering::SeqCst) && !other.gpu_dirty.load(Ordering::SeqCst));
        ex.finish();
        stream.flush();
        let copies = |to| null.submitted().iter().flat_map(|l| l.commands.iter()).filter(|c| matches!(c, Command::CopyBufferToBuffer { src, dst, .. } if *src == arena && *dst == to)).count();
        assert_eq!(copies(written.gpu().unwrap()), 1);
        assert_eq!(copies(other.gpu().unwrap()), 0);
    }

    #[test]
    fn an_arena_that_holds_no_writes_stays_for_the_next_dispatch() {
        // (A dispatch that only reads through addresses leaves the buffers as they are.)
        let (dev, _null) = crate::testutil::test_device_null();
        let buffer = host_buffer(&dev);
        let mut stream = lock(&dev.stream);
        dev.prepare_bda_arena(&mut stream, 4096, 1);
        let mut ex = Exec::new(&dev, &mut stream);
        holding(&mut ex, &buffer, false);
        ex.buffer_contents(&buffer, 0, 16);
        ex.settle_arena(&[buffer.clone()]);
        assert_eq!(ex.bda_pending.len(), 1);
        assert!(!buffer.gpu_dirty.load(Ordering::SeqCst));
        ex.finish();
        stream.flush();
    }

    #[test]
    fn the_arena_is_settled_for_any_of_the_buffers_a_dispatch_binds() {
        let (dev, _null) = crate::testutil::test_device_null();
        let (written, other) = (host_buffer(&dev), host_buffer(&dev));
        let mut stream = lock(&dev.stream);
        dev.prepare_bda_arena(&mut stream, 4096, 1);
        let mut ex = Exec::new(&dev, &mut stream);
        holding(&mut ex, &written, true);
        ex.settle_arena(&[other.clone()]);
        assert_eq!(ex.bda_pending.len(), 1);
        ex.settle_arena(&[other.clone(), written.clone()]);
        assert!(ex.bda_pending.is_empty() && written.gpu_dirty.load(Ordering::SeqCst));
        ex.finish();
        stream.flush();
    }
}
