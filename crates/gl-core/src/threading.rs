//! What the API layer's threaded dispatch (`gl_api::threaded`) needs to know of a context: whether its commands may run on
//! a thread of their own at all, and what decides whether a command reads the application's memory when it runs (client
//! vertex arrays and client indices) rather than when it is called.
//!
//! The threaded dispatch queues the commands of the application's thread for a worker thread that runs them on the context
//! in their order. A queued command must not read application memory (the application may change or free it as soon as the
//! command returns): its pointer arguments are copied when it is queued, and a draw is queued only when it reads no client
//! array and no client indices. The worker cannot be asked while it runs, so the dispatch keeps its own account of the
//! vertex array state from these facts (taken when the worker is idle) and from the commands it queues.

use crate::buffers::Slot;
use crate::Context;

/// The facts of [`Context::threading_facts`].
#[derive(Clone, Debug, Default)]
pub struct ThreadingFacts {
    /// Commands may run on another thread than the application's: no display list being compiled and not between glBegin
    /// and glEnd, no memory the GPU work reads or writes without commands (persistent, coherent or pinned buffer memory), no
    /// debug callback (it is called on the thread of the command), no other context in the share group.
    pub safe: bool,
    /// Binding a buffer name that was not generated is not an error (the compatibility profile): a `glBindBuffer` of a name
    /// that is not 0 binds it.
    pub bind_any: bool,
    /// The bound vertex array object (0: the default one).
    pub vao: u32,
    /// The enabled attribute slots of the bound vertex array (bit per slot of `VertexArray::attribs`).
    pub enabled: u128,
    /// The attribute slots whose binding is client memory (bit per slot).
    pub client: u128,
    /// The bound vertex array has an element array buffer.
    pub element: bool,
    /// A buffer is bound to `GL_ARRAY_BUFFER`.
    pub array: bool,
    /// What `glVertexAttribPointer` validates (see [`ThreadingFacts::attrib_pointer_ok`]): `GL_MAX_VERTEX_ATTRIBS`,
    /// `GL_MAX_VERTEX_ATTRIB_STRIDE`, whether vertex array object 0 may be used, a native OpenGL ES context.
    pub attrib_limit: usize,
    pub max_stride: u64,
    pub default_usable: bool,
    pub native_es: bool,
    /// Client arrays may be used by `glVertexAttribPointer` (the compatibility profile's vertex array object 0).
    pub client_arrays: bool,
    /// Every attribute slot of the bound vertex array reads the binding of its own index, and no client array is gathered
    /// another way (GL_INTEL_parallel_arrays, GL_IBM_vertex_array_lists): a draw reads client array `s` as `clients[s]` says.
    pub client_layout: bool,
    /// The client arrays of the bound vertex array by slot (`None`: the slot's binding is not client memory).
    pub clients: Vec<Option<ClientArray>>,
    /// The divisor of each binding of the bound vertex array (slots below 128).
    pub divisors: Vec<u32>,
    /// A `glBufferData` without data of a buffer bound to a target succeeds for every valid size and usage, and makes a
    /// store of zeros that `glMapBuffer` maps: no buffer of the share group has immutable storage, no bindless handle holds
    /// a buffer's texture.
    pub orphan_maps: bool,
    /// The largest buffer (`GL_MAX_..._SIZE` of a store).
    pub max_buffer: u64,
    /// The memory of mappings of zeros (see `Context::map_buffer_zeroed`).
    pub zero_pool: Option<crate::buffers::ZeroPool>,
}

/// Where a draw reads the elements of a client array: element `i` is the `bytes` bytes at `base + i * stride` (as
/// `compat::client_draw` reads them, `ArraySpec`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClientArray {
    pub base: usize,
    pub stride: i64,
    pub bytes: usize,
    pub divisor: u32,
}

impl ClientArray {
    /// The array `glVertexAttribPointer(size, ty, stride, pointer)` makes of a slot with no buffer bound.
    pub fn of_pointer(size: i32, ty: u32, stride: i32, pointer: usize, divisor: u32) -> ClientArray {
        let stride = if stride != 0 { i64::from(stride) } else { i64::from(crate::mappings::attrib_byte_size(size, ty)) };
        ClientArray { base: pointer, stride, bytes: crate::compat::legacy_vertex_types::elem_bytes(size, ty), divisor }
    }
}

impl ThreadingFacts {
    /// Whether `glVertexAttribPointer` / `glVertexAttribIPointer` (`integer`) with these arguments succeeds on vertex array
    /// object `vao` while a buffer is bound to `GL_ARRAY_BUFFER` (`Context::vertex_attrib_pointer` checks the same).
    #[allow(clippy::too_many_arguments)]
    pub fn attrib_pointer_ok(&self, vao: u32, index: u32, size: i32, ty: u32, normalized: bool, stride: i32, integer: bool) -> bool {
        self.attrib_pointer_valid(vao, index, size, ty, normalized, stride, integer)
    }

    /// [`ThreadingFacts::attrib_pointer_ok`] with no buffer bound and `pointer` (the client array of vertex array object 0).
    #[allow(clippy::too_many_arguments)]
    pub fn client_pointer_ok(&self, vao: u32, index: u32, size: i32, ty: u32, normalized: bool, stride: i32, integer: bool, pointer: usize) -> bool {
        self.attrib_pointer_valid(vao, index, size, ty, normalized, stride, integer) && (pointer == 0 || (self.client_arrays && vao == 0))
    }

    #[allow(clippy::too_many_arguments)]
    fn attrib_pointer_valid(&self, vao: u32, index: u32, size: i32, ty: u32, normalized: bool, stride: i32, integer: bool) -> bool {
        let ty = if self.native_es && ty == 0x8D61 { crate::enums::GL_HALF_FLOAT } else { ty };
        crate::vertex::arrays::attrib_format_check(self.attrib_limit, "", index, size, ty, normalized, integer, false).is_ok()
            && stride >= 0
            && stride as u64 <= self.max_stride
            && (vao != 0 || self.default_usable)
    }
}

impl Context {
    /// The facts the threaded dispatch needs (see the module docs).
    pub fn threading_facts(&self) -> ThreadingFacts {
        let v = self.vertex.current_vao();
        let mut f = ThreadingFacts {
            safe: true,
            bind_any: self.legacy_formats(),
            vao: self.vertex.bound,
            enabled: 0,
            client: 0,
            element: v.element_buffer != 0,
            array: self.buffers.generic(Slot::Array) != 0,
            attrib_limit: self.vertex.limit,
            max_stride: self.max_vertex_stride(),
            default_usable: self.vertex.default_usable,
            native_es: self.is_native_es(),
            client_arrays: self.vertex.client_arrays,
            client_layout: self.compat.imm.gather.is_empty() && !self.compat.imm.parallel_mode,
            clients: Vec::new(),
            divisors: Vec::new(),
            orphan_maps: !self.share.ever_immutable_buffer() && self.ext.bindless.handles.is_empty(),
            max_buffer: self.limits().max_buffer_size,
            zero_pool: Some(self.zero_pool()),
        };
        for (i, a) in v.attribs.iter().enumerate() {
            let b = v.bindings.get(a.binding as usize);
            let client = b.is_some_and(|b| b.client != 0);
            if a.binding as usize != i {
                f.client_layout = false;
            }
            if i < 128 {
                f.divisors.push(v.bindings.get(i).map_or(0, |b| b.divisor));
                f.clients.push(b.filter(|b| b.client != 0).map(|b| ClientArray {
                    base: b.client.wrapping_add(a.relative_offset as usize),
                    stride: i64::from(b.stride),
                    bytes: crate::compat::legacy_vertex_types::elem_bytes(a.size, a.ty),
                    divisor: b.divisor,
                }));
            }
            if i >= 128 {
                // (No bit for the slot: a client array there keeps the commands on the application's thread.)
                if a.enabled && client {
                    f.safe = false;
                }
                continue;
            }
            if a.enabled {
                f.enabled |= 1 << i;
            }
            if client {
                f.client |= 1 << i;
            }
        }
        f.safe &= !self.compat_gate_active()
            && !self.buffers.has_memory_outside_commands()
            && self.dbg.callback == 0
            && self.read_client_memory.is_none()
            && !self.share.has_shared_contexts();
        f
    }
}
