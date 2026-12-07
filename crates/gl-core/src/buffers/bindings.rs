//! Buffer binding points: the generic targets, the indexed ones, and the queries of both.

use super::bytecopy::ByteCopy;
use super::{MAX_ATOMIC_COUNTER_BINDINGS, MAX_SSBO_BINDINGS, MAX_TRANSFORM_FEEDBACK_BUFFERS, MAX_UNIFORM_BUFFER_BINDINGS};
use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// A buffer binding point (the target of `glBindBuffer`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Slot {
    Array,
    /// Per-VAO state: this slot resolves to the element buffer of the bound vertex array object (`crate::vertex`).
    ElementArray,
    CopyRead,
    CopyWrite,
    PixelPack,
    PixelUnpack,
    Uniform,
    ShaderStorage,
    AtomicCounter,
    TransformFeedback,
    DrawIndirect,
    DispatchIndirect,
    Query,
    Texture,
    Parameter,
    /// `GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD` (AMD_pinned_memory; not in OpenGL ES): an ordinary buffer here.
    ExternalMemory,
}

const N_SLOTS: usize = 16;

impl Slot {
    /// Every binding point.
    pub const ALL: [Slot; N_SLOTS] = [
        Slot::Array,
        Slot::ElementArray,
        Slot::CopyRead,
        Slot::CopyWrite,
        Slot::PixelPack,
        Slot::PixelUnpack,
        Slot::Uniform,
        Slot::ShaderStorage,
        Slot::AtomicCounter,
        Slot::TransformFeedback,
        Slot::DrawIndirect,
        Slot::DispatchIndirect,
        Slot::Query,
        Slot::Texture,
        Slot::Parameter,
        Slot::ExternalMemory,
    ];

    /// The binding point of a `glBindBuffer` target (`None`: not a buffer target).
    pub fn from_target(target: GLenum) -> Option<Slot> {
        Slot::ALL.into_iter().find(|s| s.target() == target)
    }

    /// The target enum.
    pub fn target(self) -> GLenum {
        match self {
            Slot::Array => GL_ARRAY_BUFFER,
            Slot::ElementArray => GL_ELEMENT_ARRAY_BUFFER,
            Slot::CopyRead => GL_COPY_READ_BUFFER,
            Slot::CopyWrite => GL_COPY_WRITE_BUFFER,
            Slot::PixelPack => GL_PIXEL_PACK_BUFFER,
            Slot::PixelUnpack => GL_PIXEL_UNPACK_BUFFER,
            Slot::Uniform => GL_UNIFORM_BUFFER,
            Slot::ShaderStorage => GL_SHADER_STORAGE_BUFFER,
            Slot::AtomicCounter => GL_ATOMIC_COUNTER_BUFFER,
            Slot::TransformFeedback => GL_TRANSFORM_FEEDBACK_BUFFER,
            Slot::DrawIndirect => GL_DRAW_INDIRECT_BUFFER,
            Slot::DispatchIndirect => GL_DISPATCH_INDIRECT_BUFFER,
            Slot::Query => GL_QUERY_BUFFER,
            Slot::Texture => GL_TEXTURE_BUFFER,
            Slot::Parameter => GL_PARAMETER_BUFFER,
            Slot::ExternalMemory => GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD,
        }
    }

    /// The `glGet` pname of the binding (`GL_ARRAY_BUFFER_BINDING`, ...).
    pub fn binding_pname(self) -> GLenum {
        match self {
            Slot::Array => GL_ARRAY_BUFFER_BINDING,
            Slot::ElementArray => GL_ELEMENT_ARRAY_BUFFER_BINDING,
            Slot::CopyRead => GL_COPY_READ_BUFFER_BINDING,
            Slot::CopyWrite => GL_COPY_WRITE_BUFFER_BINDING,
            Slot::PixelPack => GL_PIXEL_PACK_BUFFER_BINDING,
            Slot::PixelUnpack => GL_PIXEL_UNPACK_BUFFER_BINDING,
            Slot::Uniform => GL_UNIFORM_BUFFER_BINDING,
            Slot::ShaderStorage => GL_SHADER_STORAGE_BUFFER_BINDING,
            Slot::AtomicCounter => GL_ATOMIC_COUNTER_BUFFER_BINDING,
            Slot::TransformFeedback => GL_TRANSFORM_FEEDBACK_BUFFER_BINDING,
            Slot::DrawIndirect => GL_DRAW_INDIRECT_BUFFER_BINDING,
            Slot::DispatchIndirect => GL_DISPATCH_INDIRECT_BUFFER_BINDING,
            Slot::Query => GL_QUERY_BUFFER_BINDING,
            Slot::Texture => GL_TEXTURE_BUFFER_BINDING,
            Slot::Parameter => GL_PARAMETER_BUFFER_BINDING,
            // (The extension has no binding query: the target stands for it.)
            Slot::ExternalMemory => GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD,
        }
    }

    /// Index into [`BufferBindings::indexed`] for the context-wide indexed binding points. (The transform feedback
    /// bindings are per transform feedback object: see `Context::indexed_list`.)
    fn indexed(self) -> Option<usize> {
        match self {
            Slot::Uniform => Some(0),
            Slot::ShaderStorage => Some(1),
            Slot::AtomicCounter => Some(2),
            _ => None,
        }
    }
}

/// One indexed binding point (`glBindBufferRange`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct IndexedBinding {
    /// Buffer name; 0: unbound.
    pub name: u32,
    pub offset: u64,
    /// Bound size in bytes; -1: from `offset` to the end of the buffer (`glBindBufferBase`).
    pub size: i64,
}

impl IndexedBinding {
    pub(crate) const UNBOUND: IndexedBinding = IndexedBinding { name: 0, offset: 0, size: -1 };
}

/// The buffer binding points of a context, and the context's buffer bookkeeping (persistent mappings,
/// copy-backs, the byte copy pipeline).
#[derive(Debug)]
pub struct BufferBindings {
    generic: [u32; N_SLOTS],
    /// Uniform, shader storage, atomic counter (see [`Slot::indexed`]).
    indexed: [Vec<IndexedBinding>; 3],
    pub(super) persistent: Vec<u32>,
    /// Buffers backed by application memory (AMD_pinned_memory).
    pub(super) pinned: Vec<u32>,
    pub(super) coherent: Vec<u32>,
    pub(super) pending: Vec<super::mapping::CopyBack>,
    pub(super) byte_copy: ByteCopy,
    /// Memory of unmapped mappings, kept alive for a while: applications read through a stale pointer after
    /// `glUnmapBuffer` (undefined, but drivers that map directly keep the bytes readable).
    pub(super) retired: std::collections::VecDeque<super::mapping::AlignedBuf>,
    /// Memory of unmapped mappings of zeros, watched by the kernel, for the next mapping of zeros (see `ZeroPooled`).
    pub(super) zero_pool: super::mapping::ZeroPool,
}

impl Default for BufferBindings {
    fn default() -> Self {
        BufferBindings {
            generic: [0; N_SLOTS],
            indexed: [
                vec![IndexedBinding::UNBOUND; MAX_UNIFORM_BUFFER_BINDINGS],
                vec![IndexedBinding::UNBOUND; MAX_SSBO_BINDINGS],
                vec![IndexedBinding::UNBOUND; MAX_ATOMIC_COUNTER_BINDINGS],
            ],
            persistent: Vec::new(),
            pinned: Vec::new(),
            coherent: Vec::new(),
            pending: Vec::new(),
            byte_copy: ByteCopy::default(),
            retired: std::collections::VecDeque::new(),
            zero_pool: Default::default(),
        }
    }
}

impl BufferBindings {
    /// The name bound to `slot` (0: none; the object may be gone, see `Context::bound_buffer_name`).
    pub(crate) fn generic(&self, slot: Slot) -> u32 {
        self.generic[slot as usize]
    }

    pub(crate) fn set_generic(&mut self, slot: Slot, name: u32) {
        self.generic[slot as usize] = name;
    }

    /// Buffer memory the GPU work reads or writes without commands: persistent or coherent mappings (and their copy-backs),
    /// application memory of pinned buffers (see `threading`).
    pub(crate) fn has_memory_outside_commands(&self) -> bool {
        !self.persistent.is_empty() || !self.coherent.is_empty() || !self.pending.is_empty() || !self.pinned.is_empty()
    }

    /// Unbinds `name` everywhere (the buffer was deleted).
    pub(super) fn unbind(&mut self, name: u32) {
        for g in &mut self.generic {
            if *g == name {
                *g = 0;
            }
        }
        for list in &mut self.indexed {
            for b in list.iter_mut().filter(|b| b.name == name) {
                *b = IndexedBinding::UNBOUND;
            }
        }
    }
}

impl Context {
    /// The name of the buffer bound to `target` (a `glBindBuffer` target), 0 when none is bound, the target is
    /// not a buffer target, or the buffer object is gone (deleted through another context of the share group).
    pub fn bound_buffer_name(&self, target: GLenum) -> u32 {
        Slot::from_target(target).map_or(0, |s| self.bound_slot_name(s))
    }

    /// The name bound to `target` without checking that the object exists and without locking the share group.
    #[allow(dead_code)]
    pub(crate) fn bound_buffer_name_raw(&self, target: GLenum) -> u32 {
        match Slot::from_target(target) {
            Some(Slot::ElementArray) => self.vertex.current_vao().element_buffer,
            Some(s) => self.buffers.generic(s),
            None => 0,
        }
    }

    /// Like [`Context::bound_buffer_name`] for a binding point.
    pub fn bound_slot_name(&self, slot: Slot) -> u32 {
        let name = if slot == Slot::ElementArray { self.vertex.current_vao().element_buffer } else { self.buffers.generic(slot) };
        if name != 0 && self.share.lock().buffers.is_object(name) {
            name
        } else {
            0
        }
    }

    /// The indexed binding `index` of `target` (uniform, shader storage, atomic counter or transform feedback
    /// buffers); `None` for other targets, indexes out of range and bindings whose buffer is gone.
    pub fn indexed_buffer_binding(&self, target: GLenum, index: u32) -> Option<IndexedBinding> {
        let b = *self.indexed_list(Slot::from_target(target)?)?.get(index as usize)?;
        (b.name != 0 && self.share.lock().buffers.is_object(b.name)).then_some(b)
    }

    /// The indexed binding points of a target (`None`: the target has none). The transform feedback bindings are
    /// those of the bound transform feedback object.
    pub(crate) fn indexed_list(&self, slot: Slot) -> Option<&[IndexedBinding]> {
        if slot == Slot::TransformFeedback {
            return Some(&self.xfb.current().bindings);
        }
        slot.indexed().map(|i| &self.buffers.indexed[i][..])
    }

    /// The indexed binding `index` of `target` without checking that its buffer object still exists and without
    /// locking the share group (for callers that already hold its lock and look the buffer up themselves).
    pub(crate) fn indexed_binding_raw(&self, target: GLenum, index: u32) -> Option<IndexedBinding> {
        let list = self.indexed_list(Slot::from_target(target)?)?;
        list.get(index as usize).copied().filter(|b| b.name != 0)
    }

    /// The number of indexed binding points of `target` (0 when the target has none).
    pub fn indexed_binding_count(&self, target: GLenum) -> usize {
        Slot::from_target(target).and_then(|s| self.indexed_list(s)).map_or(0, <[_]>::len)
    }

    /// Whether the profile has the binding point (AMD_pinned_memory's is not in OpenGL ES).
    pub(super) fn target_exists(&self, slot: Slot) -> bool {
        slot != Slot::ExternalMemory || self.attribs.profile != crate::Profile::Es
    }

    /// `glBindBuffer`.
    pub fn bind_buffer(&mut self, target: GLenum, name: u32) -> GlResult<()> {
        let Some(slot) = Slot::from_target(target).filter(|&s| self.target_exists(s)) else {
            return Err(GlError::invalid_enum(format!("glBindBuffer: invalid target 0x{target:04X}")));
        };
        if name != 0 {
            self.ensure_buffer_object(name, "glBindBuffer")?;
        }
        if slot == Slot::ElementArray {
            // Per-VAO state: the element buffer of the bound vertex array object.
            self.vertex.current_vao_mut().element_buffer = name;
        } else {
            self.buffers.set_generic(slot, name);
        }
        Ok(())
    }

    /// Resolves the target and index of an indexed bind (the errors every variant shares).
    fn indexed_target(&self, target: GLenum, index: u32, cmd: &str) -> GlResult<(Slot, usize)> {
        let slot = Slot::from_target(target).filter(|&s| self.indexed_list(s).is_some());
        let Some(slot) = slot else {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:04X}")));
        };
        let list = self.indexed_list(slot).map_or(0, <[_]>::len);
        if index as usize >= list {
            return Err(GlError::invalid_value(format!("{cmd}: index out of range")));
        }
        if slot == Slot::TransformFeedback && self.xfb.current().active {
            return Err(GlError::invalid_operation(format!("{cmd}: transform feedback is active")));
        }
        Ok((slot, index as usize))
    }

    /// Sets indexed binding `index` of `slot` and, unless `multi` (`glBindBuffers*`, GL 4.6 section 6.1.1), the general
    /// binding of the target.
    fn set_indexed(&mut self, slot: Slot, index: usize, name: u32, b: IndexedBinding, multi: bool) {
        if let Some(i) = slot.indexed() {
            self.buffers.indexed[i][index] = b;
        } else if slot == Slot::TransformFeedback {
            self.xfb.current_mut().bindings[index] = b;
        }
        if !multi {
            self.buffers.set_generic(slot, name);
        }
    }

    /// Makes sure `name` (non-zero) can be bound to an indexed binding point: `glBindBufferBase` and `glBindBufferRange`
    /// create its object (`ensure_buffer_object`); `glBindBuffers*` (`multi`) only bind existing buffer objects.
    fn indexed_buffer_object(&mut self, name: u32, multi: bool, cmd: &str) -> GlResult<()> {
        if !multi {
            return self.ensure_buffer_object(name, cmd);
        }
        if !self.is_buffer(name) {
            return Err(GlError::invalid_operation(format!("{cmd}: {name} is not an existing buffer object")));
        }
        Ok(())
    }

    /// `glBindBufferRange`.
    pub fn bind_buffer_range(&mut self, target: GLenum, index: u32, name: u32, offset: i64, size: i64) -> GlResult<()> {
        self.bind_range_impl(target, index, name, offset, size, false, "glBindBufferRange")
    }

    /// `glBindBufferRange`, or one entry of `glBindBuffersRange` (`multi`).
    #[allow(clippy::too_many_arguments)]
    fn bind_range_impl(&mut self, target: GLenum, index: u32, name: u32, offset: i64, size: i64, multi: bool, cmd: &str) -> GlResult<()> {
        let (slot, i) = self.indexed_target(target, index, cmd)?;
        // A negative offset is an error also when unbinding (GL 4.6 section 6.1.1).
        if offset < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: offset must be non-negative")));
        }
        // Offset alignment errors do not depend on the buffer (GL 4.6 section 6.1.1).
        let align = match slot {
            Slot::Uniform => self.uniform_offset_alignment(),
            Slot::ShaderStorage => self.storage_offset_alignment(),
            _ => 1,
        };
        if align > 1 && (offset as u64) % align != 0 {
            return Err(GlError::invalid_value(format!(
                "{cmd}: offset must be a multiple of the buffer offset alignment ({align})"
            )));
        }
        if name != 0 {
            if !multi && !self.share.lock().buffers.is_name(name) && !self.may_bind_unreserved() {
                return Err(GlError::invalid_operation(format!("{cmd}: {name} is not a buffer")));
            }
            if size <= 0 {
                return Err(GlError::invalid_value(format!("{cmd}: size must be positive")));
            }
            let quad = (slot == Slot::TransformFeedback && (offset % 4 != 0 || size % 4 != 0))
                || (slot == Slot::AtomicCounter && offset % 4 != 0);
            if quad {
                return Err(GlError::invalid_value(format!("{cmd}: offset and size must be multiples of 4")));
            }
            self.indexed_buffer_object(name, multi, cmd)?;
            self.set_indexed(slot, i, name, IndexedBinding { name, offset: offset as u64, size }, multi);
        } else {
            self.set_indexed(slot, i, 0, IndexedBinding::UNBOUND, multi);
        }
        Ok(())
    }

    /// `glBindBufferBase`.
    pub fn bind_buffer_base(&mut self, target: GLenum, index: u32, name: u32) -> GlResult<()> {
        self.bind_base_impl(target, index, name, false, "glBindBufferBase")
    }

    /// `glBindBufferBase`, or one entry of `glBindBuffersBase` / `glBindBuffersRange` (`multi`).
    fn bind_base_impl(&mut self, target: GLenum, index: u32, name: u32, multi: bool, cmd: &str) -> GlResult<()> {
        let (slot, i) = self.indexed_target(target, index, cmd)?;
        if name != 0 {
            self.indexed_buffer_object(name, multi, cmd)?;
        }
        self.set_indexed(slot, i, name, IndexedBinding { name, ..IndexedBinding::UNBOUND }, multi);
        Ok(())
    }

    /// `glBindBufferOffsetEXT` (EXT_transform_feedback): binds `name` from `offset` to its end.
    pub fn bind_buffer_offset_ext(&mut self, target: GLenum, index: u32, name: u32, offset: i64) -> GlResult<()> {
        const CMD: &str = "glBindBufferOffsetEXT";
        if target != GL_TRANSFORM_FEEDBACK_BUFFER {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid target")));
        }
        let (slot, i) = self.indexed_target(target, index, CMD)?;
        if offset < 0 || offset % 4 != 0 {
            return Err(GlError::invalid_value(format!("{CMD}: offset must be a non-negative multiple of 4")));
        }
        if name != 0 {
            self.ensure_buffer_object(name, CMD)?;
            self.set_indexed(slot, i, name, IndexedBinding { name, offset: offset as u64, size: -1 }, false);
        } else {
            self.set_indexed(slot, i, 0, IndexedBinding::UNBOUND, false);
        }
        Ok(())
    }

    /// `glBindBuffersBase` (`ranges` `None`) and `glBindBuffersRange` (`ranges`: offsets and sizes), GL 4.6
    /// section 6.1.1: an invalid entry is skipped with its error, the others are bound. `names` `None` unbinds. Unlike
    /// `glBindBufferBase` / `glBindBufferRange`, the general binding of the target is left alone and names without a
    /// buffer object are errors (no object is created).
    pub fn bind_buffers(
        &mut self,
        target: GLenum,
        first: u32,
        count: i32,
        names: Option<&[u32]>,
        ranges: Option<(&[i64], &[i64])>,
    ) -> GlResult<()> {
        let cmd = if ranges.is_some() { "glBindBuffersRange" } else { "glBindBuffersBase" };
        let n = self.indexed_binding_count(target);
        if n == 0 {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target 0x{target:04X}")));
        }
        if count < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative count")));
        }
        if first as usize + count as usize > n {
            return Err(GlError::invalid_operation(format!("{cmd}: first + count exceeds the number of binding points")));
        }
        for i in 0..count as usize {
            let name = names.map_or(0, |v| v[i]);
            let r = match ranges {
                Some((offsets, sizes)) if name != 0 => {
                    self.bind_range_impl(target, first + i as u32, name, offsets[i], sizes[i], true, cmd)
                }
                _ => self.bind_base_impl(target, first + i as u32, name, true, cmd),
            };
            if let Err(e) = r {
                self.error(e);
            }
        }
        Ok(())
    }
}

/// `GL_*_BUFFER_BINDING`, `GL_MAX_*_BUFFER_BINDINGS` and the offset alignments.
pub(super) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    let one = |v: i64| Some(Ok(Values::new(&[Value::Int(v)])));
    if let Some(slot) = Slot::ALL.into_iter().find(|s| s.binding_pname() == pname) {
        let n = ctx.bound_slot_name(slot);
        // A kept buffer (deleted, still referenced by the bound vertex array) reports the name it had.
        return one(i64::from(if n >= crate::vertex::KEPT_BUFFER_BASE { ctx.live_buffer_name(n) } else { n }));
    }
    match pname {
        GL_MAX_UNIFORM_BUFFER_BINDINGS => one(MAX_UNIFORM_BUFFER_BINDINGS as i64),
        GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS => one(MAX_SSBO_BINDINGS as i64),
        GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS => one(MAX_ATOMIC_COUNTER_BINDINGS as i64),
        GL_MAX_TRANSFORM_FEEDBACK_BUFFERS => one(MAX_TRANSFORM_FEEDBACK_BUFFERS as i64),
        GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT => one(ctx.uniform_offset_alignment() as i64),
        GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT => one(ctx.storage_offset_alignment() as i64),
        _ => None,
    }
}

/// `GL_*_BUFFER_BINDING`, `_START` and `_SIZE` of the indexed targets.
pub(super) fn get_indexed(ctx: &mut Context, pname: GLenum, index: u32) -> Option<GlResult<Values>> {
    let (slot, what) = match pname {
        GL_UNIFORM_BUFFER_BINDING => (Slot::Uniform, 0),
        GL_UNIFORM_BUFFER_START => (Slot::Uniform, 1),
        GL_UNIFORM_BUFFER_SIZE => (Slot::Uniform, 2),
        GL_SHADER_STORAGE_BUFFER_BINDING => (Slot::ShaderStorage, 0),
        GL_SHADER_STORAGE_BUFFER_START => (Slot::ShaderStorage, 1),
        GL_SHADER_STORAGE_BUFFER_SIZE => (Slot::ShaderStorage, 2),
        GL_ATOMIC_COUNTER_BUFFER_BINDING => (Slot::AtomicCounter, 0),
        GL_ATOMIC_COUNTER_BUFFER_START => (Slot::AtomicCounter, 1),
        GL_ATOMIC_COUNTER_BUFFER_SIZE => (Slot::AtomicCounter, 2),
        GL_TRANSFORM_FEEDBACK_BUFFER_BINDING => (Slot::TransformFeedback, 0),
        GL_TRANSFORM_FEEDBACK_BUFFER_START => (Slot::TransformFeedback, 1),
        GL_TRANSFORM_FEEDBACK_BUFFER_SIZE => (Slot::TransformFeedback, 2),
        _ => return None,
    };
    let list = ctx.indexed_list(slot)?;
    let Some(&b) = list.get(index as usize) else {
        return Some(Err(GlError::invalid_value("glGet*i_v: index out of range")));
    };
    let alive = b.name == 0 || ctx.share.lock().buffers.is_object(b.name);
    let b = if alive { b } else { IndexedBinding::UNBOUND };
    let v = match what {
        // A kept buffer (deleted, still referenced by an unbound transform feedback object) reports the name it had.
        0 => i64::from(if b.name >= crate::vertex::KEPT_BUFFER_BASE { ctx.live_buffer_name(b.name) } else { b.name }),
        1 => b.offset as i64,
        _ => b.size.max(0),
    };
    Some(Ok(Values::new(&[Value::Int(v)])))
}

/// The offset alignments OpenGL reports for uniform and storage buffer bindings: at most these, whatever the device's (a binding at an offset the
/// device cannot bind is a copy of the range: `Context::misaligned_binding`).
const UNIFORM_OFFSET_ALIGNMENT: u64 = 64;
const STORAGE_OFFSET_ALIGNMENT: u64 = 16;

impl Context {
    /// `GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT`.
    pub(crate) fn uniform_offset_alignment(&self) -> u64 {
        self.limits().min_uniform_buffer_offset_alignment.clamp(1, UNIFORM_OFFSET_ALIGNMENT)
    }

    /// `GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT`.
    pub(crate) fn storage_offset_alignment(&self) -> u64 {
        self.limits().min_storage_buffer_offset_alignment.clamp(1, STORAGE_OFFSET_ALIGNMENT)
    }

    /// Whether bindings can be at offsets the device cannot bind (its alignments are larger than OpenGL's).
    pub(crate) fn binding_offsets_emulated(&self) -> bool {
        let l = self.adapter.limits();
        l.min_uniform_buffer_offset_alignment > self.uniform_offset_alignment() || l.min_storage_buffer_offset_alignment > self.storage_offset_alignment()
    }

    /// Whether a block of the draw's programs is bound at an offset the device cannot bind (each of those draws has passes of its own:
    /// the ranges are copied in before and back after).
    pub(crate) fn draw_has_misaligned_bindings(&self) -> bool {
        if !self.binding_offsets_emulated() {
            return false;
        }
        let l = self.adapter.limits();
        let (ua, sa) = (l.min_uniform_buffer_offset_alignment.max(1), l.min_storage_buffer_offset_alignment.max(1));
        let stages = self.active_stages();
        let share = self.share_ref();
        let t = share.lock();
        [stages.vs, stages.fs, stages.gs, stages.tcs, stages.tes].iter().flatten().any(|&p| {
            let Some(prog) = t.program_opt(p) else { return false };
            prog.ubo_bindings.iter().any(|&bp| self.indexed_buffer(&t, GL_UNIFORM_BUFFER, bp).is_some_and(|(bb, _)| bb.offset % ua != 0))
                || prog.ssbo_bindings.iter().any(|&bp| self.indexed_buffer(&t, GL_SHADER_STORAGE_BUFFER, bp).is_some_and(|(bb, _)| bb.offset % sa != 0))
        })
    }
}
