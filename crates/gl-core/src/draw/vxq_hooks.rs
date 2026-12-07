//! What the draw path needs from the vertex array, current attribute, transform feedback and query objects, which
//! the vertex, transform feedback and query modules provide (`vertex/`, `xfb/`, `queries/`), as plain data.
//!
//! Notes:
//! * the element array buffer of the bound vertex array is [`VaoSnapshot::element_buffer`] (a buffer name); the
//!   stand-in falls back to the context-wide `GL_ELEMENT_ARRAY_BUFFER` binding of `BufferBindings` (the phase-2
//!   state, which the vertex array wave turns into per-VAO state);
//! * attribute slots are the TS `VertexArray.attribs` indices: generic attributes `0..32`, then the conventional
//!   arrays (`FF_ATTRIB`) of the compatibility profile; `bindings` is indexed like `attribs`' `binding` field;
//! * a client-side array (vertex array object 0 of the compatibility profile / ES without a buffer) is
//!   [`VaoBinding::client`]: the bytes of the memory the array pointer addresses, copied by the compatibility layer
//!   before the draw (starting at the pointer; `VaoBinding::offset` is 0 for such a binding);
//! * transform feedback: only "active and not paused" matters to the plain draw path; `xfb::capture` is a stub;
//! * occlusion queries: the active occlusion query (`GL_SAMPLES_PASSED` / `GL_ANY_SAMPLES_PASSED[_CONSERVATIVE]`) is a
//!   query name, each pass slot is reported with [`Context::note_occlusion_slot`]; the resolved slots are read back
//!   after the submit and handed to the queries (`occlusion_waiting` / `occlusion_register` of `queries/`).

use std::sync::Arc;

use crate::enums::*;
use crate::types::GLenum;
use crate::Context;

/// One vertex attribute of a vertex array (TS `VertexAttrib`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VaoAttrib {
    pub enabled: bool,
    pub size: i32,
    pub ty: GLenum,
    pub normalized: bool,
    /// glVertexAttribIPointer / IFormat.
    pub integer: bool,
    /// glVertexAttribLPointer.
    pub long: bool,
    pub relative_offset: u32,
    /// The binding index (into [`VaoSnapshot::bindings`]).
    pub binding: u32,
}

impl Default for VaoAttrib {
    fn default() -> Self {
        VaoAttrib { enabled: false, size: 4, ty: GL_FLOAT, normalized: false, integer: false, long: false, relative_offset: 0, binding: 0 }
    }
}

/// One vertex buffer binding of a vertex array (TS `VertexBinding`).
#[derive(Clone, Debug, Default)]
pub struct VaoBinding {
    /// The buffer name (0: none).
    pub buffer: u32,
    pub offset: u64,
    pub stride: i32,
    pub divisor: u32,
    /// Compatibility profile: the memory of a client-side array (see the module documentation).
    pub client: Option<Arc<[u8]>>,
}

/// The state of the bound vertex array a draw reads (TS `GLVertexArray`).
#[derive(Clone, Debug, Default)]
pub struct VaoSnapshot {
    /// Generic attributes, then the conventional arrays; slots beyond the list are disabled defaults.
    pub attribs: Vec<VaoAttrib>,
    /// Indexed like the attributes' `binding` field.
    pub bindings: Vec<VaoBinding>,
    /// The element array buffer name (0: none).
    pub element_buffer: u32,
    /// The default vertex array object (name 0).
    pub is_default: bool,
}

impl VaoSnapshot {
    /// The attribute of `slot` (a default disabled one beyond the list).
    pub fn attrib(&self, slot: usize) -> VaoAttrib {
        // (Slots beyond the list hold what a new vertex array has.)
        self.attribs.get(slot).copied().unwrap_or_else(|| {
            let d = crate::vertex::initial_attrib(slot);
            VaoAttrib { enabled: d.enabled, size: d.size, ty: d.ty, normalized: d.normalized, integer: d.integer, long: d.long, relative_offset: d.relative_offset, binding: d.binding }
        })
    }

    /// The binding of an attribute.
    pub fn binding(&self, a: &VaoAttrib) -> VaoBinding {
        self.bindings.get(a.binding as usize).cloned().unwrap_or_default()
    }
}

/// The scalar kind of a current attribute value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurrentKind {
    Float,
    Sint,
    Uint,
    Double,
}

/// A current generic vertex attribute value (TS `currentAttribs[i]`): 4 x 32 bits, or 4 doubles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurrentAttrib {
    pub kind: CurrentKind,
    pub value: [u8; 32],
}

impl Default for CurrentAttrib {
    /// (0, 0, 0, 1).
    fn default() -> Self {
        let mut value = [0u8; 32];
        value[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        CurrentAttrib { kind: CurrentKind::Float, value }
    }
}

impl CurrentAttrib {
    /// The 16 bytes of the value as 32-bit components (doubles are converted to floats, as the draw path does
    /// for attributes read through vertex buffers).
    pub fn as_32bit(&self) -> (CurrentKind, [u8; 16]) {
        match self.kind {
            CurrentKind::Double => {
                let mut o = [0u8; 16];
                for k in 0..4 {
                    let d = f64::from_le_bytes(self.value[k * 8..k * 8 + 8].try_into().unwrap_or([0; 8]));
                    o[k * 4..k * 4 + 4].copy_from_slice(&(d as f32).to_le_bytes());
                }
                (CurrentKind::Float, o)
            }
            k => (k, self.value[..16].try_into().unwrap_or([0; 16])),
        }
    }
}

/// Transform feedback state of a draw (TS `(currentTransformFeedback ?? defaultTransformFeedback)`).
#[derive(Clone, Copy, Debug, Default)]
pub struct XfbDrawState {
    pub active: bool,
    pub paused: bool,
}

/// The transform feedback bindings and write positions a draw's capture ranges derive from (TS
/// `transformFeedbackBindings`, `xo.written`, `xo.gpuBase?.session === xo.session`).
#[derive(Clone, Debug)]
pub struct XfbKeepState {
    pub bindings: Vec<crate::buffers::IndexedBinding>,
    pub written: [u64; 4],
    /// The capture position is counted on the GPU (the ranges start at the binding offset).
    pub gpu_count: bool,
}

impl Context {
    /// The state of an active, unpaused transform feedback object (`None` otherwise).
    pub(crate) fn xfb_keep_state(&self) -> Option<XfbKeepState> {
        let x = self.xfb.current();
        if !x.active || x.paused {
            return None;
        }
        Some(XfbKeepState { bindings: x.bindings.clone(), written: x.written, gpu_count: x.gpu_base.is_some_and(|g| g.session == x.session) })
    }

    /// The bound vertex array as plain data (no share-group lock: callable while the draw holds it; bindings of the
    /// current vertex array never name deleted buffers, `glDeleteBuffers` unbinds them).
    pub(crate) fn vao_snapshot(&self) -> VaoSnapshot {
        #[cfg(test)]
        if let Some(v) = &self.draw.vao_stub {
            return v.clone();
        }
        // A legacy draw (client arrays, immediate mode) draws from a temporary vertex array (compat/client_draw.rs).
        if let Some(mut v) = self.override_vao() {
            v.element_buffer = self.draw.element_override.unwrap_or(v.element_buffer);
            return v;
        }
        let v = self.vertex.current_vao();
        // Trailing slots that still hold the defaults of a new vertex array (disabled, nothing set) are left out: beyond
        // the list `attrib` gives exactly those defaults, and only the bindings the listed attributes name are needed (a
        // disabled attribute's binding is never read).
        let n_attribs = v.attribs.iter().enumerate().rposition(|(i, a)| !crate::vertex::is_initial_attrib(i, a)).map_or(0, |i| i + 1);
        let n_bindings = v.attribs[..n_attribs].iter().map(|a| a.binding as usize + 1).max().unwrap_or(0).min(v.bindings.len());
        VaoSnapshot {
            attribs: v.attribs[..n_attribs]
                .iter()
                .map(|a| VaoAttrib {
                    enabled: a.enabled,
                    size: a.size,
                    ty: a.ty,
                    normalized: a.normalized,
                    integer: a.integer,
                    long: a.long,
                    relative_offset: a.relative_offset,
                    binding: a.binding,
                })
                .collect(),
            bindings: v.bindings[..n_bindings]
                .iter()
                .map(|b| VaoBinding {
                    buffer: b.buffer,
                    offset: b.offset.max(0) as u64,
                    stride: b.stride,
                    divisor: b.divisor,
                    // `b.client` is a client address; the compatibility layer copies the addressed bytes for the draw
                    // (`client_draw.rs`, it knows the vertex range).
                    client: None,
                })
                .collect(),
            element_buffer: self.draw.element_override.unwrap_or(v.element_buffer),
            is_default: self.vertex.default_bound(),
        }
    }

    /// The element array buffer name of [`Context::vao_snapshot`], without building the snapshot.
    pub(crate) fn vao_element_buffer(&self) -> u32 {
        #[cfg(test)]
        if let Some(v) = &self.draw.vao_stub {
            return v.element_buffer;
        }
        if let Some(v) = self.override_vao_ref() {
            return self.draw.element_override.unwrap_or(v.element_buffer);
        }
        self.draw.element_override.unwrap_or(self.vertex.current_vao().element_buffer)
    }

    /// Whether [`Context::vao_snapshot`] is the default vertex array object, without building the snapshot.
    pub(crate) fn vao_is_default(&self) -> bool {
        #[cfg(test)]
        if let Some(v) = &self.draw.vao_stub {
            return v.is_default;
        }
        if let Some(v) = self.override_vao_ref() {
            return v.is_default;
        }
        self.vertex.default_bound()
    }

    /// The current generic attribute value of `slot` as the draw path's plain bytes.
    pub(crate) fn draw_current_attrib(&self, slot: usize) -> CurrentAttrib {
        use crate::vertex::CurrentAttrib as C;
        if let Some(c) = self.override_current(slot) {
            return c;
        }
        let mut value = [0u8; 32];
        let kind = match self.current_attrib(slot) {
            C::Float(v) => {
                v.iter().enumerate().for_each(|(k, x)| value[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes()));
                CurrentKind::Float
            }
            C::Int(v) => {
                v.iter().enumerate().for_each(|(k, x)| value[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes()));
                CurrentKind::Sint
            }
            C::Uint(v) => {
                v.iter().enumerate().for_each(|(k, x)| value[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes()));
                CurrentKind::Uint
            }
            C::Double(v) => {
                v.iter().enumerate().for_each(|(k, x)| value[k * 8..k * 8 + 8].copy_from_slice(&x.to_le_bytes()));
                CurrentKind::Double
            }
        };
        CurrentAttrib { kind, value }
    }

    /// The double-precision current value of `slot` (TS `currentAttribDoubles`; 4 doubles as bytes).
    pub(crate) fn draw_current_attrib_doubles(&self, slot: usize) -> [u8; 32] {
        let mut o = [0u8; 32];
        if let Some(c) = self.override_current(slot) {
            // (An override value is 32-bit; double inputs read the same numbers as doubles.)
            if c.kind != CurrentKind::Double {
                let (_, b) = c.as_32bit();
                for k in 0..4 {
                    let x = match c.kind {
                        CurrentKind::Sint => f64::from(i32::from_le_bytes(b[k * 4..k * 4 + 4].try_into().unwrap_or([0; 4]))),
                        CurrentKind::Uint => f64::from(u32::from_le_bytes(b[k * 4..k * 4 + 4].try_into().unwrap_or([0; 4]))),
                        _ => f64::from(f32::from_le_bytes(b[k * 4..k * 4 + 4].try_into().unwrap_or([0; 4]))),
                    };
                    o[k * 8..k * 8 + 8].copy_from_slice(&x.to_le_bytes());
                }
                return o;
            }
        }
        let d = self.current_attrib_doubles(slot.min(crate::vertex::VAO_ATTRIB_SLOTS - 1));
        d.iter().enumerate().for_each(|(k, x)| o[k * 8..k * 8 + 8].copy_from_slice(&x.to_le_bytes()));
        o
    }

    /// The transform feedback object's state (`(current ?? default).active / .paused`).
    pub(crate) fn xfb_draw_state(&self) -> XfbDrawState {
        let x = self.xfb.current();
        XfbDrawState { active: x.active, paused: x.paused }
    }

    /// Conditional rendering (TS `conditionalRender && !conditionalPass()`): the rendering command is discarded. When the
    /// condition is not known on the CPU, the command's draws are predicated on the GPU instead (the stream's gate is armed:
    /// the command runs inside [`Context::with_gate_scope`], which disarms it; see `queries/conditional.rs`).
    pub(crate) fn conditional_render_discards(&mut self) -> bool {
        self.queries.conditional.is_some() && self.conditional_gate(true)
    }

    /// [`Context::conditional_render_discards`] of `glDispatchCompute*`: its dispatches are predicated.
    pub(crate) fn conditional_dispatch_discards(&mut self) -> bool {
        self.queries.conditional.is_some() && self.conditional_gate(false)
    }

    /// The occlusion query being counted (TS `activeOcclusionQuery`); its name.
    pub(crate) fn active_occlusion_query_name(&self) -> Option<u32> {
        self.active_occlusion_query()
    }

    /// Whether a query of `target` is active (TS `activeQueries.has(target)`).
    pub(crate) fn query_active(&self, target: GLenum) -> bool {
        self.queries.active_query(target).is_some()
    }

    /// Whether any query is active (TS `activeQueries.size`).
    pub(crate) fn any_query_active(&self) -> bool {
        !self.queries.active.is_empty()
    }

    /// Whether an active query looks at the draws between its begin and end: every one but `GL_TIME_ELAPSED`, which only
    /// waits for the work before its begin and after its end, so the draws in between take the fast paths.
    pub(crate) fn draw_query_active(&self) -> bool {
        self.queries.active.keys().any(|&t| t != GL_TIME_ELAPSED)
    }

    /// A query is active that the draw itself must account for (primitive counts, statistics): not an occlusion query,
    /// which the pass counts (see `Context::begin_pass`), nor a timer.
    pub(crate) fn draw_query_active_counted(&self) -> bool {
        self.queries.active.keys().any(|&t| !matches!(t, GL_TIME_ELAPSED | GL_SAMPLES_PASSED | GL_ANY_SAMPLES_PASSED | GL_ANY_SAMPLES_PASSED_CONSERVATIVE))
    }

    /// The GPU counter buffer of the active `GL_FRAGMENT_SHADER_INVOCATIONS` query (TS `statBuffer`, created on
    /// demand), if one is active.
    pub(crate) fn fragment_invocations_buffer(&mut self) -> Option<gpu::BufferId> {
        let adapter = self.adapter.clone();
        let q = self.active_query_mut(GL_FRAGMENT_SHADER_INVOCATIONS)?;
        if q.stat_buffer.is_none() {
            q.stat_buffer = Some(adapter.create_buffer(&gpu::BufferDesc {
                label: "fragment shader invocations",
                size: 16,
                usage: gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_SRC,
            }));
        }
        q.stat_buffer
    }

    /// Records that query `query` has counted into occlusion `slot` of the current query set (TS `q.slots.push`).
    pub(crate) fn note_occlusion_slot(&mut self, query: u32, slot: u32) {
        self.draw.occlusion_pending.push((query, slot));
        self.occlusion_slot(query, slot);
    }
}
