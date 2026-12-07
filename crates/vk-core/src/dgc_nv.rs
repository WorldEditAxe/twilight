//! `VK_NV_device_generated_commands` and `VK_NV_device_generated_commands_compute`: the sequences of commands that streams of
//! buffers hold.
//!
//! The layout of a sequence names tokens, each with the stream it reads from and its offset in a sequence of the stream; the
//! commands are made when the submission reaches [`Cmd::ExecuteGeneratedNv`], from the bytes the streams hold then (the ones the
//! application wrote, or those a shader wrote, read back), and run as the ordinary commands they stand for, as for the extension of
//! the Khronos group ([`crate::dgc`]; preprocessing has nothing to prepare). The compute pipelines the sequences switch to are
//! named by addresses, and the graphics pipelines have shader groups, which are pipelines of their own that differ in the stages and
//! in the vertex input and tessellation states.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, Weak};

use vk_types::*;

use crate::command::Cmd;
use crate::device::Device;
use crate::dgc::Reader;
use crate::handle::np_handle;
use crate::memory::UNPROTECTED_TYPE_BITS;
use crate::pipeline::Pipeline;
use crate::resource::Buffer;
use crate::util::{diag, lock, slice};

/// The most streams a layout reads (`maxIndirectCommandsStreamCount`).
pub const MAX_STREAMS: u32 = 32;
/// The most shader groups a graphics pipeline has (`maxGraphicsShaderGroupCount`).
pub const MAX_SHADER_GROUPS: u32 = 4096;
/// What the offsets of the streams, the counts and the indices must be a multiple of: the size of a word.
pub const MIN_ALIGNMENT: u32 = 4;
/// The bytes the metadata of a compute pipeline would take (`vkGetPipelineIndirectMemoryRequirementsNV`): the pipelines are named by
/// addresses of their own, so the memory the application keeps for them is not read.
const METADATA_BYTES: u64 = 256;
/// The address of the first pipeline named by an address, and the distance between two (no device memory is at these addresses).
const PIPELINE_ADDRESS_BASE: u64 = 0x0000_7000_0000_0000;
const PIPELINE_ADDRESS_STEP: u64 = 256;

/// What a token of a layout is, with the properties its data does not have.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// The index of a shader group of the graphics pipeline.
    ShaderGroup,
    /// `front_face`: bit 0 of the data says the front face winding (set: clockwise).
    StateFlags { front_face: bool },
    /// The values the streams hold for an index type, and the type each stands for (none: the value is the type).
    IndexBuffer(Vec<(u32, VkIndexType)>),
    VertexBuffer { unit: u32, dynamic_stride: bool },
    /// The range (push data of the descriptor heaps is push constants here, as for the extension of the Khronos group).
    PushConstant { offset: u32, size: u32 },
    /// The address of a compute pipeline.
    Pipeline,
    Draw,
    DrawIndexed,
    Dispatch,
    /// `VkDrawMeshTasksIndirectCommandNV`: a row of task (else mesh) workgroups from a first one (`VK_NV_mesh_shader`).
    DrawTasks,
    /// `VkDrawMeshTasksIndirectCommandEXT`: the workgroups of the launch in three dimensions (`VK_EXT_mesh_shader`).
    DrawMeshTasks,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub kind: Kind,
    pub stream: u32,
    /// Byte offset of the token's data in a sequence of its stream.
    pub offset: u32,
}

pub struct Layout {
    pub flags: VkIndirectCommandsLayoutUsageFlagsNV,
    pub tokens: Vec<Token>,
    /// Bytes from a sequence of a stream to the next.
    pub strides: Vec<u32>,
}

np_handle!(Layout, VkIndirectCommandsLayoutNV);

impl Layout {
    /// `Err` with the result for a token the device does not run.
    ///
    /// # Safety
    /// `ci` must be a valid create info whose tokens and their index type arrays are readable.
    pub unsafe fn create(ci: &VkIndirectCommandsLayoutCreateInfoNV) -> Result<Arc<Layout>, VkResult> {
        let mut tokens = Vec::with_capacity(ci.tokenCount as usize);
        // SAFETY: per the contract above.
        unsafe {
            for t in slice(ci.pTokens, ci.tokenCount) {
                let kind = match t.tokenType {
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_SHADER_GROUP_NV => Kind::ShaderGroup,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_STATE_FLAGS_NV => Kind::StateFlags { front_face: t.indirectStateFlags & VK_INDIRECT_STATE_FLAG_FRONTFACE_BIT_NV != 0 },
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_NV => {
                        let values = slice(t.pIndexTypeValues, t.indexTypeCount);
                        let types = slice(t.pIndexTypes, t.indexTypeCount);
                        Kind::IndexBuffer(values.iter().copied().zip(types.iter().copied()).collect())
                    }
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_NV => Kind::VertexBuffer { unit: t.vertexBindingUnit, dynamic_stride: t.vertexDynamicStride != 0 },
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_NV | VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_NV => {
                        Kind::PushConstant { offset: t.pushconstantOffset, size: t.pushconstantSize }
                    }
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_PIPELINE_NV => Kind::Pipeline,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_NV => Kind::Draw,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_NV => Kind::DrawIndexed,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_NV => Kind::Dispatch,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_TASKS_NV => Kind::DrawTasks,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_NV => Kind::DrawMeshTasks,
                    _ => return Err(VK_ERROR_FEATURE_NOT_PRESENT),
                };
                tokens.push(Token { kind, stream: t.stream, offset: t.offset });
            }
            Ok(Arc::new(Layout { flags: ci.flags, tokens, strides: slice(ci.pStreamStrides, ci.streamCount).to_vec() }))
        }
    }
}

/// The pipelines named by addresses, and the shader groups of the graphics pipelines.
#[derive(Default)]
pub struct Registry {
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    /// The number of the next address.
    next: u64,
    /// The compute pipelines named by an address, with their ids (the address is free again when the application destroys the pipeline, whatever
    /// still holds it).
    by_address: BTreeMap<u64, (u64, Weak<Pipeline>)>,
    /// The shader groups 1.. of a graphics pipeline (group 0 is the pipeline), by the id of the pipeline.
    groups: HashMap<u64, Vec<Arc<Pipeline>>>,
}

impl Registry {
    /// Gives the compute pipeline `p` its address: `replay` when the application captured one (it must be free), else the next.
    pub fn name(&self, p: &Arc<Pipeline>, replay: u64) -> Result<u64, VkResult> {
        let mut inner = lock(&self.inner);
        let address = if replay != 0 {
            let in_range = replay >= PIPELINE_ADDRESS_BASE && (replay - PIPELINE_ADDRESS_BASE) % PIPELINE_ADDRESS_STEP == 0;
            if !in_range || inner.by_address.contains_key(&replay) {
                return Err(VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
            }
            // (An address that was handed out goes on from the one after it.)
            inner.next = inner.next.max((replay - PIPELINE_ADDRESS_BASE) / PIPELINE_ADDRESS_STEP + 1);
            replay
        } else {
            let mut at = PIPELINE_ADDRESS_BASE + inner.next * PIPELINE_ADDRESS_STEP;
            while inner.by_address.contains_key(&at) {
                inner.next += 1;
                at = PIPELINE_ADDRESS_BASE + inner.next * PIPELINE_ADDRESS_STEP;
            }
            inner.next += 1;
            at
        };
        inner.by_address.insert(address, (p.id, Arc::downgrade(p)));
        Ok(address)
    }

    /// The address of `p` (0: it has none).
    pub fn address_of(&self, p: &Arc<Pipeline>) -> u64 {
        lock(&self.inner).by_address.iter().find(|(_, (id, _))| *id == p.id).map_or(0, |(a, _)| *a)
    }

    /// The compute pipeline at `address`.
    pub fn pipeline_at(&self, address: u64) -> Option<Arc<Pipeline>> {
        lock(&self.inner).by_address.get(&address).and_then(|(_, w)| w.upgrade())
    }

    /// Keeps the shader groups 1.. of a graphics pipeline.
    pub fn set_groups(&self, pipeline: u64, groups: Vec<Arc<Pipeline>>) {
        lock(&self.inner).groups.insert(pipeline, groups);
    }

    /// The shader groups 1.. of `p` (none: it has one).
    pub fn groups_of(&self, p: &Pipeline) -> Vec<Arc<Pipeline>> {
        lock(&self.inner).groups.get(&p.id).cloned().unwrap_or_default()
    }

    /// The shader group `index` of `p` (0: the pipeline itself).
    pub fn group(&self, p: &Arc<Pipeline>, index: u32) -> Option<Arc<Pipeline>> {
        if index == 0 {
            return Some(p.clone());
        }
        lock(&self.inner).groups.get(&p.id).and_then(|g| g.get(index as usize - 1)).cloned()
    }

    /// Forgets the address and the groups of a destroyed pipeline.
    pub fn forget(&self, pipeline: u64) {
        let mut inner = lock(&self.inner);
        inner.groups.remove(&pipeline);
        inner.by_address.retain(|_, (id, _)| *id != pipeline);
    }
}

/// One stream of a `vkCmdExecuteGeneratedCommandsNV`.
pub struct Stream {
    pub buffer: Arc<Buffer>,
    pub offset: u64,
}

/// One `vkCmdExecuteGeneratedCommandsNV`.
pub struct Generated {
    pub layout: Arc<Layout>,
    /// The pipeline the info names.
    pub pipeline: Option<Arc<Pipeline>>,
    pub streams: Vec<Stream>,
    pub sequences: u32,
    /// The buffer and offset of the 32-bit number of sequences to run, at most `sequences`.
    pub count: Option<(Arc<Buffer>, u64)>,
    /// The buffer and offset of the 32-bit sequence numbers (layouts made to be indexed).
    pub indices: Option<(Arc<Buffer>, u64)>,
}

/// What `vkGetGeneratedCommandsMemoryRequirementsNV` answers: as for the extension of the Khronos group, a token room that grows
/// with the number of sequences.
pub fn memory_requirements(max_sequences: u32) -> VkMemoryRequirements {
    crate::dgc::memory_requirements(max_sequences, 0)
}

/// What `vkGetPipelineIndirectMemoryRequirementsNV` answers.
pub fn pipeline_memory_requirements() -> VkMemoryRequirements {
    VkMemoryRequirements { size: METADATA_BYTES, alignment: METADATA_BYTES, memoryTypeBits: UNPROTECTED_TYPE_BITS }
}

fn address(w: &[u32], at: usize) -> u64 {
    u64::from(w[at]) | u64::from(w[at + 1]) << 32
}

/// The words of a stream: `sequences` sequences of `stride` bytes from its offset, as far as the buffer goes.
fn stream_words(s: &Stream, stride: u32, sequences: u64, read: &mut Reader) -> Vec<u32> {
    let available = s.buffer.size.saturating_sub(s.offset);
    let words = (u64::from(stride) * sequences).min(available) / 4;
    if words == 0 {
        return Vec::new();
    }
    read(&s.buffer, s.offset, words as usize).unwrap_or_else(|| {
        diag("a stream of generated commands is not readable");
        Vec::new()
    })
}

/// The commands the sequences of `g` stand for. `bound` is the graphics pipeline bound when the command runs.
pub fn expand(dev: &Device, g: &Generated, bound: Option<Arc<Pipeline>>, read: &mut Reader) -> Vec<Cmd> {
    let mut out = Vec::new();
    let mut count = g.sequences;
    if let Some((buffer, offset)) = &g.count {
        match read(buffer, *offset, 1) {
            Some(w) => count = count.min(w[0]),
            None => {
                diag("the count of generated sequences is not readable");
                return out;
            }
        }
    }
    if count == 0 {
        return out;
    }
    // The sequence each of the `count` runs reads the data of.
    let indices: Option<Vec<u32>> = match (&g.indices, g.layout.flags & VK_INDIRECT_COMMANDS_LAYOUT_USAGE_INDEXED_SEQUENCES_BIT_NV != 0) {
        (Some((buffer, offset)), true) => match read(buffer, *offset, count as usize) {
            Some(w) => Some(w),
            None => {
                diag("the sequence indices of generated commands are not readable");
                return out;
            }
        },
        _ => None,
    };
    let span = indices.as_ref().map_or(u64::from(count), |i| i.iter().copied().max().map_or(0, |m| u64::from(m) + 1));
    let words: Vec<Vec<u32>> = (0..g.streams.len())
        .map(|s| match (g.layout.tokens.iter().any(|t| t.stream as usize == s), g.layout.strides.get(s)) {
            (true, Some(&stride)) => stream_words(&g.streams[s], stride, span, read),
            _ => Vec::new(),
        })
        .collect();
    let pipeline = g.pipeline.clone().or(bound);
    let mut front_face = false;
    for run in 0..count {
        let seq = indices.as_ref().map_or(run, |i| i[run as usize]);
        for token in &g.layout.tokens {
            let (Some(w), Some(&stride)) = (words.get(token.stream as usize), g.layout.strides.get(token.stream as usize)) else { continue };
            let at = (u64::from(seq) * u64::from(stride) + u64::from(token.offset)) as usize / 4;
            // (The words the data of the token takes.)
            let need = match &token.kind {
                Kind::ShaderGroup | Kind::StateFlags { .. } => 1,
                Kind::Pipeline => 2,
                Kind::PushConstant { size, .. } => (*size as usize).div_ceil(4),
                Kind::IndexBuffer(_) | Kind::VertexBuffer { .. } | Kind::Draw => 4,
                Kind::DrawIndexed => 5,
                Kind::Dispatch | Kind::DrawMeshTasks => 3,
                Kind::DrawTasks => 2,
            };
            if at + need > w.len() {
                continue;
            }
            match &token.kind {
                Kind::ShaderGroup => match pipeline.as_ref().and_then(|p| dev.generated_nv.group(p, w[at])) {
                    Some(p) => out.push(Cmd::BindPipeline(p.into())),
                    None => diag("a generated shader group token names a group the bound pipeline does not have"),
                },
                Kind::StateFlags { front_face: true } => {
                    front_face = true;
                    out.push(Cmd::SetFrontFaceIndirect(Some(w[at] & 1 == 0)));
                }
                Kind::StateFlags { front_face: false } => {}
                Kind::IndexBuffer(types) => {
                    let (base, size, value) = (address(w, at), w[at + 2], w[at + 3]);
                    let index_type = if types.is_empty() { Some(value as VkIndexType) } else { types.iter().find(|(v, _)| *v == value).map(|(_, t)| *t) };
                    match (index_type, dev.resolve_address(base, u64::from(size).max(1))) {
                        (Some(index_type), Some((buffer, offset))) => out.push(Cmd::BindIndexBuffer { buffer: Some(buffer), offset, size: u64::from(size), index_type }),
                        _ => diag("a generated index buffer is not a buffer range or has no index type"),
                    }
                }
                Kind::VertexBuffer { unit, dynamic_stride } => {
                    let (base, size, stride) = (address(w, at), w[at + 2], w[at + 3]);
                    // (The address 0 binds no buffer: the vertices it supplies read zeros.)
                    let bound = if base == 0 { Some(None) } else { dev.resolve_address(base, u64::from(size).max(1)).map(Some) };
                    match bound {
                        Some(buffer) => out.push(Cmd::BindVertexBuffers {
                            first: *unit,
                            buffers: vec![buffer].into(),
                            strides: if *dynamic_stride { vec![stride].into() } else { Default::default() },
                            sizes: vec![u64::from(size)].into(),
                        }),
                        None => diag("a generated vertex buffer is not a buffer range"),
                    }
                }
                Kind::PushConstant { offset, size } => {
                    let data = w[at..at + need].iter().flat_map(|x| x.to_le_bytes()).take(*size as usize).collect();
                    out.push(Cmd::PushConstants { offset: *offset, data, bank: 0 });
                }
                Kind::Pipeline => match dev.generated_nv.pipeline_at(address(w, at)) {
                    Some(p) => out.push(Cmd::BindPipeline(p.into())),
                    None => diag("a generated pipeline token names an address that no compute pipeline has"),
                },
                Kind::Draw => out.push(Cmd::Draw { vertex_count: w[at], instance_count: w[at + 1], first_vertex: w[at + 2], first_instance: w[at + 3] }),
                Kind::DrawIndexed => {
                    out.push(Cmd::DrawIndexed { index_count: w[at], instance_count: w[at + 1], first_index: w[at + 2], vertex_offset: w[at + 3] as i32, first_instance: w[at + 4] })
                }
                Kind::Dispatch => out.push(Cmd::Dispatch { base: [0; 3], groups: [w[at], w[at + 1], w[at + 2]] }),
                Kind::DrawTasks => out.push(Cmd::DrawMeshTasks { groups: [w[at], 1, 1], first: w[at + 1] }),
                Kind::DrawMeshTasks => out.push(Cmd::DrawMeshTasks { groups: [w[at], w[at + 1], w[at + 2]], first: 0 }),
            }
        }
    }
    if front_face {
        out.push(Cmd::SetFrontFaceIndirect(None));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(ty: VkIndirectCommandsTokenTypeNV, stream: u32, offset: u32) -> VkIndirectCommandsLayoutTokenNV {
        // SAFETY: a zeroed token has no pipeline layout and no index types.
        let mut t: VkIndirectCommandsLayoutTokenNV = unsafe { std::mem::zeroed() };
        t.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_NV;
        t.tokenType = ty;
        t.stream = stream;
        t.offset = offset;
        t
    }

    fn layout(tokens: &[VkIndirectCommandsLayoutTokenNV], strides: &[u32]) -> Result<Arc<Layout>, VkResult> {
        // SAFETY: a zeroed create info is a valid one with no tokens.
        let mut ci: VkIndirectCommandsLayoutCreateInfoNV = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_NV;
        ci.pipelineBindPoint = VK_PIPELINE_BIND_POINT_COMPUTE;
        ci.tokenCount = tokens.len() as u32;
        ci.pTokens = tokens.as_ptr();
        ci.streamCount = strides.len() as u32;
        ci.pStreamStrides = strides.as_ptr();
        // SAFETY: the arrays are alive for the call.
        unsafe { Layout::create(&ci) }
    }

    #[test]
    fn a_layout_keeps_the_tokens_with_their_streams_and_offsets() {
        let mut push = token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_NV, 1, 4);
        push.pushconstantOffset = 8;
        push.pushconstantSize = 8;
        let tokens = [push, token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_NV, 0, 16)];
        let l = layout(&tokens, &[32, 16]).unwrap_or_else(|_| panic!("the layout is made"));
        assert_eq!(l.strides, vec![32, 16]);
        assert_eq!((l.tokens[0].stream, l.tokens[0].offset), (1, 4));
        assert_eq!(l.tokens[0].kind, Kind::PushConstant { offset: 8, size: 8 });
        assert_eq!(l.tokens[1].kind, Kind::Dispatch);
    }

    #[test]
    fn the_index_types_of_a_token_map_the_values_of_the_stream() {
        let values = [7u32, 9];
        let types = [VK_INDEX_TYPE_UINT16, VK_INDEX_TYPE_UINT32];
        let mut t = token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_NV, 0, 0);
        t.indexTypeCount = 2;
        t.pIndexTypeValues = values.as_ptr();
        t.pIndexTypes = types.as_ptr();
        let l = layout(&[t], &[16]).unwrap_or_else(|_| panic!("the layout is made"));
        assert_eq!(l.tokens[0].kind, Kind::IndexBuffer(vec![(7, VK_INDEX_TYPE_UINT16), (9, VK_INDEX_TYPE_UINT32)]));
    }

    #[test]
    fn a_layout_takes_the_mesh_task_tokens_of_both_extensions() {
        let tokens = [token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_TASKS_NV, 0, 0), token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_NV, 0, 8)];
        let l = layout(&tokens, &[20]).unwrap_or_else(|_| panic!("the layout is made"));
        assert_eq!((l.tokens[0].kind.clone(), l.tokens[1].kind.clone()), (Kind::DrawTasks, Kind::DrawMeshTasks));
        // (A token the device does not run is still refused.)
        let t = token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_NV + 1, 0, 0);
        assert_eq!(layout(&[t], &[16]).err(), Some(VK_ERROR_FEATURE_NOT_PRESENT));
    }

    #[test]
    fn requirements_grow_with_the_sequences() {
        let (a, b) = (memory_requirements(1024), memory_requirements(2048));
        assert!(a.size > 0 && a.size % a.alignment == 0 && b.size >= a.size);
        let p = pipeline_memory_requirements();
        assert!(p.size > 0 && p.alignment.is_power_of_two());
    }
}
