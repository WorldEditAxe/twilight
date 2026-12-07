//! `VK_EXT_device_generated_commands`: sequences of commands that a buffer holds as tokens.
//!
//! A layout says which commands a sequence has and where the data of each lies in it; an execution set holds the pipelines or
//! shader objects a sequence picks from by index. The commands are made when the submission reaches [`Cmd::ExecuteGenerated`]:
//! the sequences are read (the bytes the application wrote, or those a shader wrote, read back) and become the ordinary
//! commands they stand for, so a draw, a push constant or a pipeline of a sequence is run as the application's own would be.
//! (Preprocessing has nothing to prepare: the sequences are read where they are.)

use std::sync::{Arc, Mutex};

use vk_types::*;

use crate::command::Cmd;
use crate::device::Device;
use crate::handle::np_handle;
use crate::memory::UNPROTECTED_TYPE_BITS;
use crate::pipeline::{Kind, Pipeline};
use crate::resource::Buffer;
use crate::shader_object::ShaderObject;
use crate::util::{diag, lock};

/// The most sequences one execution runs (`maxIndirectSequenceCount`).
pub const MAX_SEQUENCES: u32 = 1 << 20;
/// The most tokens a layout has (`maxIndirectCommandsTokenCount`).
pub const MAX_TOKENS: u32 = 128;
/// The farthest offset of a token in a sequence (`maxIndirectCommandsTokenOffset`).
pub const MAX_TOKEN_OFFSET: u32 = 4095;
/// The longest sequence (`maxIndirectCommandsIndirectStride`).
pub const MAX_STRIDE: u32 = 4096;
/// The most pipelines (`maxIndirectPipelineCount`) and shader objects (`maxIndirectShaderObjectCount`) an execution set holds.
pub const MAX_ENTRIES: u32 = 1 << 16;
/// The stages sequences run (no ray tracing stage).
pub const STAGES: VkShaderStageFlags = VK_SHADER_STAGE_VERTEX_BIT
    | VK_SHADER_STAGE_TASK_BIT_EXT
    | VK_SHADER_STAGE_MESH_BIT_EXT
    | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT
    | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT
    | VK_SHADER_STAGE_GEOMETRY_BIT
    | VK_SHADER_STAGE_FRAGMENT_BIT
    | VK_SHADER_STAGE_COMPUTE_BIT;

/// What a token of a layout is, with the properties its data does not have.
#[derive(Clone, Copy, Debug)]
pub enum TokenKind {
    /// An index (pipelines) or one index for each stage (shader objects) into the execution set.
    ExecutionSet { shaders: bool, stages: VkShaderStageFlags },
    /// The range, and the push constant bank (`VkPushConstantBankInfoNV` in the token's chain).
    PushConstant(VkPushConstantRange, u32),
    /// The index of the sequence, pushed to the range.
    SequenceIndex(VkPushConstantRange, u32),
    /// `dxgi`: the index type is a DXGI format.
    IndexBuffer { dxgi: bool },
    VertexBuffer { unit: u32 },
    Draw,
    DrawIndexed,
    DrawCount,
    DrawIndexedCount,
    DrawMeshTasks,
    DrawMeshTasksCount,
    Dispatch,
}

#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub kind: TokenKind,
    /// Byte offset of the token's data in a sequence.
    pub offset: u32,
}

pub struct CommandsLayout {
    pub flags: VkIndirectCommandsLayoutUsageFlagsEXT,
    pub stages: VkShaderStageFlags,
    /// Bytes from a sequence to the next.
    pub stride: u32,
    pub tokens: Vec<Token>,
}

np_handle!(CommandsLayout, VkIndirectCommandsLayoutEXT);

impl CommandsLayout {
    /// `Err` with the result for a token the device does not run (ray tracing).
    pub fn create(ci: &VkIndirectCommandsLayoutCreateInfoEXT) -> Result<Arc<CommandsLayout>, VkResult> {
        let mut tokens = Vec::with_capacity(ci.tokenCount as usize);
        // SAFETY: `pTokens` has `tokenCount` tokens whose data pointer is that of their type.
        unsafe {
            for t in crate::util::slice(ci.pTokens, ci.tokenCount) {
                let kind = match t.r#type {
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT => {
                        let e = &*t.data.pExecutionSet;
                        TokenKind::ExecutionSet { shaders: e.r#type == VK_INDIRECT_EXECUTION_SET_INFO_TYPE_SHADER_OBJECTS_EXT, stages: e.shaderStages }
                    }
                    // (The push data of the descriptor heaps is the push constants of this device.)
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT | VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_EXT => TokenKind::PushConstant((*t.data.pPushConstant).updateRange, crate::util::push_bank(t.pNext)),
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT | VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_SEQUENCE_INDEX_EXT => TokenKind::SequenceIndex((*t.data.pPushConstant).updateRange, crate::util::push_bank(t.pNext)),
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT => TokenKind::IndexBuffer { dxgi: (*t.data.pIndexBuffer).mode == VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT },
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_VERTEX_BUFFER_EXT => TokenKind::VertexBuffer { unit: (*t.data.pVertexBuffer).vertexBindingUnit },
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT => TokenKind::Draw,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT => TokenKind::DrawIndexed,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_COUNT_EXT => TokenKind::DrawCount,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_COUNT_EXT => TokenKind::DrawIndexedCount,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT => TokenKind::DrawMeshTasks,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT => TokenKind::DrawMeshTasksCount,
                    VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT => TokenKind::Dispatch,
                    _ => return Err(VK_ERROR_FEATURE_NOT_PRESENT),
                };
                tokens.push(Token { kind, offset: t.offset });
            }
        }
        Ok(Arc::new(CommandsLayout { flags: ci.flags, stages: ci.shaderStages, stride: ci.indirectStride, tokens }))
    }
}

/// The pipelines or the shader objects of an execution set, by index.
pub enum Entries {
    Pipelines(Vec<Option<Arc<Pipeline>>>),
    Shaders(Vec<Option<Arc<ShaderObject>>>),
}

pub struct ExecutionSet {
    pub entries: Mutex<Entries>,
}

np_handle!(ExecutionSet, VkIndirectExecutionSetEXT);

impl ExecutionSet {
    pub fn create(ci: &VkIndirectExecutionSetCreateInfoEXT) -> Result<Arc<ExecutionSet>, VkResult> {
        // SAFETY: the info of the type `ci.type` names.
        unsafe {
            let entries = if ci.r#type == VK_INDIRECT_EXECUTION_SET_INFO_TYPE_SHADER_OBJECTS_EXT {
                let i = &*ci.info.pShaderInfo;
                let mut v: Vec<Option<Arc<ShaderObject>>> = vec![None; i.maxShaderCount.max(i.shaderCount) as usize];
                for (at, s) in crate::util::slice(i.pInitialShaders, i.shaderCount).iter().enumerate() {
                    v[at] = Some(ShaderObject::arc_from_vk(*s));
                }
                Entries::Shaders(v)
            } else {
                let i = &*ci.info.pPipelineInfo;
                let mut v: Vec<Option<Arc<Pipeline>>> = vec![None; i.maxPipelineCount.max(1) as usize];
                v[0] = Some(Pipeline::arc_from_vk(i.initialPipeline));
                Entries::Pipelines(v)
            };
            Ok(Arc::new(ExecutionSet { entries: Mutex::new(entries) }))
        }
    }

    pub fn set_pipeline(&self, index: u32, pipeline: Arc<Pipeline>) {
        if let Entries::Pipelines(v) = &mut *lock(&self.entries) {
            if let Some(slot) = v.get_mut(index as usize) {
                *slot = Some(pipeline);
            }
        }
    }

    pub fn set_shader(&self, index: u32, shader: Arc<ShaderObject>) {
        if let Entries::Shaders(v) = &mut *lock(&self.entries) {
            if let Some(slot) = v.get_mut(index as usize) {
                *slot = Some(shader);
            }
        }
    }
}

/// One `vkCmdExecuteGeneratedCommandsEXT`.
pub struct Generated {
    pub layout: Arc<CommandsLayout>,
    pub set: Option<Arc<ExecutionSet>>,
    /// The pipeline (`VkGeneratedCommandsPipelineInfoEXT`) or the shader objects of a layout with no execution set token.
    pub pipeline: Option<Arc<Pipeline>>,
    pub shaders: Vec<Arc<ShaderObject>>,
    pub address: u64,
    pub size: u64,
    pub max_sequences: u32,
    pub count_address: u64,
}

/// What `vkGetGeneratedCommandsMemoryRequirementsEXT` answers: nothing is preprocessed, so the room is a token one, growing with the
/// number of sequences and the same for any layout.
pub fn memory_requirements(max_sequences: u32, max_draws: u32) -> VkMemoryRequirements {
    let bytes = 256 + 8 * (u64::from(max_sequences) + u64::from(max_draws));
    VkMemoryRequirements { size: bytes.next_multiple_of(256), alignment: 256, memoryTypeBits: UNPROTECTED_TYPE_BITS }
}

/// Reads `n` words at `offset` of a buffer as they are at this point of the submission.
pub type Reader<'a> = dyn FnMut(&Arc<Buffer>, u64, usize) -> Option<Vec<u32>> + 'a;

/// The `n` words at the device address (`None`: no buffer holds them, or they cannot be read).
fn words_at(dev: &Device, address: u64, n: usize, read: &mut Reader) -> Option<Vec<u32>> {
    let (buffer, offset) = dev.resolve_address(address, n as u64 * 4)?;
    read(&buffer, offset, n)
}

fn address(w: &[u32], at: usize) -> u64 {
    u64::from(w[at]) | u64::from(w[at + 1]) << 32
}

/// The index type of a DXGI format (`DXGI_FORMAT_R32_UINT`, `_R16_UINT`, `_R8_UINT`).
fn dxgi_index_type(format: u32) -> Option<VkIndexType> {
    match format {
        42 => Some(VK_INDEX_TYPE_UINT32),
        57 => Some(VK_INDEX_TYPE_UINT16),
        62 => Some(VK_INDEX_TYPE_UINT8),
        _ => None,
    }
}

/// Whether the draws of `p` that follow one another in the vertices may be one (see [`crate::pipeline::Graphics::merges_point_draws`]).
fn merges_point_draws(p: &Arc<Pipeline>) -> bool {
    matches!(&p.kind, Kind::Graphics(g) if g.merges_point_draws())
}

/// Adds the draw of `[vertex_count, instance_count, first_vertex, first_instance]`, to the draw before it when `merge` and the two
/// are of vertices that follow one another in one instance (a million sequences of a point each are one draw of a million vertices).
fn push_draw(out: &mut Vec<Cmd>, merge: bool, [vertex_count, instance_count, first_vertex, first_instance]: [u32; 4]) {
    if let (true, 1, Some(Cmd::Draw { vertex_count: n, instance_count: 1, first_vertex: from, first_instance: instance })) = (merge, instance_count, out.last_mut()) {
        if *instance == first_instance && from.checked_add(*n) == Some(first_vertex) && n.checked_add(vertex_count).is_some() {
            *n += vertex_count;
            return;
        }
    }
    out.push(Cmd::Draw { vertex_count, instance_count, first_vertex, first_instance });
}

/// The commands the sequences of `g` stand for.
pub fn expand(dev: &Device, g: &Generated, read: &mut Reader) -> Vec<Cmd> {
    let mut out = Vec::new();
    // (Whether the pipeline the draws are made with lets them merge; a pipeline bound before the execution is not known here.)
    let mut merge = g.pipeline.as_ref().is_some_and(|p| merges_point_draws(p));
    if let Some(p) = &g.pipeline {
        out.push(Cmd::BindPipeline(p.clone().into()));
    }
    if !g.shaders.is_empty() {
        out.push(Cmd::BindShaders(g.shaders.iter().map(|s| (s.stage_bit, Some(s.clone().into()))).collect()));
    }
    let stride = u64::from(g.layout.stride);
    let mut count = g.max_sequences;
    if g.count_address != 0 {
        match words_at(dev, g.count_address, 1, read) {
            Some(w) => count = count.min(w[0]),
            None => {
                diag("the count of generated sequences is not readable");
                return out;
            }
        }
    }
    if count == 0 || stride == 0 {
        return out;
    }
    let sequences = if g.size > 0 { count.min((g.size / stride).min(u64::from(u32::MAX)) as u32) } else { count };
    let Some(w) = words_at(dev, g.address, (stride * u64::from(sequences) / 4) as usize, read) else {
        diag("the generated sequences are not readable");
        return out;
    };
    let words = (stride / 4) as usize;
    for seq in 0..sequences {
        let base = seq as usize * words;
        for token in &g.layout.tokens {
            let at = base + token.offset as usize / 4;
            if at >= w.len() {
                continue;
            }
            match token.kind {
                TokenKind::ExecutionSet { shaders, stages } => {
                    let Some(set) = &g.set else { continue };
                    match &*lock(&set.entries) {
                        Entries::Pipelines(v) if !shaders => {
                            if let Some(Some(p)) = v.get(w[at] as usize) {
                                merge = merges_point_draws(p);
                                out.push(Cmd::BindPipeline(p.clone().into()));
                            }
                        }
                        Entries::Shaders(v) if shaders => {
                            // (One index for each stage of the token, the stages in the order of their bits.)
                            let list = (0..stages.count_ones() as usize)
                                .filter_map(|k| w.get(at + k).and_then(|&i| v.get(i as usize)).cloned().flatten())
                                .map(|s| (s.stage_bit, Some(s.into())))
                                .collect();
                            merge = false;
                            out.push(Cmd::BindShaders(list));
                        }
                        _ => diag("an execution set token does not match the kind of the set"),
                    }
                }
                TokenKind::PushConstant(r, bank) => {
                    let n = (r.size as usize).div_ceil(4);
                    let data = w[at..(at + n).min(w.len())].iter().flat_map(|x| x.to_le_bytes()).take(r.size as usize).collect();
                    out.push(Cmd::PushConstants { offset: r.offset, data, bank });
                }
                TokenKind::SequenceIndex(r, bank) => {
                    let mut data = seq.to_le_bytes().to_vec();
                    data.resize(r.size as usize, 0);
                    out.push(Cmd::PushConstants { offset: r.offset, data: data.into(), bank });
                }
                TokenKind::IndexBuffer { dxgi } => {
                    let (address, size, kind) = (address(&w, at), w[at + 2], w[at + 3]);
                    let index_type = if dxgi { dxgi_index_type(kind) } else { Some(kind as VkIndexType) };
                    match (index_type, dev.resolve_address(address, u64::from(size).max(1))) {
                        (Some(index_type), Some((buffer, offset))) => out.push(Cmd::BindIndexBuffer { buffer: Some(buffer), offset, size: u64::from(size), index_type }),
                        _ => diag("a generated index buffer is not a buffer range or has no index type"),
                    }
                }
                TokenKind::VertexBuffer { unit } => {
                    let (address, size, vertex_stride) = (address(&w, at), w[at + 2], w[at + 3]);
                    // (The address 0 binds no buffer: the vertices it supplies read zeros.)
                    let bound = if address == 0 { Some(None) } else { dev.resolve_address(address, u64::from(size).max(1)).map(Some) };
                    match bound {
                        Some(buffer) => out.push(Cmd::BindVertexBuffers { first: unit, buffers: vec![buffer].into(), strides: vec![vertex_stride].into(), sizes: vec![u64::from(size)].into() }),
                        None => diag("a generated vertex buffer is not a buffer range"),
                    }
                }
                TokenKind::Draw => push_draw(&mut out, merge, [w[at], w[at + 1], w[at + 2], w[at + 3]]),
                TokenKind::DrawIndexed => {
                    out.push(Cmd::DrawIndexed { index_count: w[at], instance_count: w[at + 1], first_index: w[at + 2], vertex_offset: w[at + 3] as i32, first_instance: w[at + 4] })
                }
                TokenKind::DrawCount | TokenKind::DrawIndexedCount => {
                    let indexed = matches!(token.kind, TokenKind::DrawIndexedCount);
                    let (list, step, n) = (address(&w, at), w[at + 2], w[at + 3]);
                    let size = if indexed { 20 } else { 16 };
                    let step = if step == 0 { size } else { step as u64 };
                    for i in 0..u64::from(n) {
                        let Some(d) = words_at(dev, list + i * step, size as usize / 4, read) else {
                            diag("a generated draw count token points to draws that are not readable");
                            break;
                        };
                        out.push(Cmd::DrawId(i as u32));
                        out.push(if indexed {
                            Cmd::DrawIndexed { index_count: d[0], instance_count: d[1], first_index: d[2], vertex_offset: d[3] as i32, first_instance: d[4] }
                        } else {
                            Cmd::Draw { vertex_count: d[0], instance_count: d[1], first_vertex: d[2], first_instance: d[3] }
                        });
                    }
                    out.push(Cmd::DrawId(0));
                }
                TokenKind::DrawMeshTasks => out.push(Cmd::DrawMeshTasks { groups: [w[at], w[at + 1], w[at + 2]], first: 0 }),
                TokenKind::DrawMeshTasksCount => {
                    let (list, step, n) = (address(&w, at), w[at + 2], w[at + 3]);
                    let step = if step == 0 { 12 } else { step as u64 };
                    for i in 0..u64::from(n) {
                        let Some(d) = words_at(dev, list + i * step, 3, read) else {
                            diag("a generated mesh tasks count token points to draws that are not readable");
                            break;
                        };
                        out.push(Cmd::DrawId(i as u32));
                        out.push(Cmd::DrawMeshTasks { groups: [d[0], d[1], d[2]], first: 0 });
                    }
                    out.push(Cmd::DrawId(0));
                }
                TokenKind::Dispatch => out.push(Cmd::Dispatch { base: [0; 3], groups: [w[at], w[at + 1], w[at + 2]] }),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_requirements_grow_with_the_sequences_and_are_aligned() {
        let (a, b) = (memory_requirements(1024, 0), memory_requirements(2048, 0));
        assert!(a.size > 0 && a.size % 256 == 0 && a.alignment == 256);
        assert!(b.size >= a.size);
        assert_eq!(a.memoryTypeBits, b.memoryTypeBits);
    }

    fn draws(out: &[Cmd]) -> Vec<[u32; 4]> {
        out.iter()
            .map(|c| match c {
                Cmd::Draw { vertex_count, instance_count, first_vertex, first_instance } => [*vertex_count, *instance_count, *first_vertex, *first_instance],
                _ => panic!("a draw"),
            })
            .collect()
    }

    #[test]
    fn draws_of_the_vertices_that_follow_one_another_merge_when_the_pipeline_allows() {
        let mut out = Vec::new();
        for i in 0..1000 {
            push_draw(&mut out, true, [1, 1, 5 + i, 3]);
        }
        push_draw(&mut out, true, [4, 1, 1005, 3]);
        assert_eq!(draws(&out), [[1004, 1, 5, 3]]);
        // (Not at a gap, in another instance, with more than one instance, or at the end of the 32-bit vertices.)
        push_draw(&mut out, true, [1, 1, 1010, 3]);
        push_draw(&mut out, true, [1, 1, 1011, 4]);
        push_draw(&mut out, true, [1, 2, 1012, 4]);
        push_draw(&mut out, true, [1, 1, 1013, 4]);
        assert_eq!(draws(&out), [[1004, 1, 5, 3], [1, 1, 1010, 3], [1, 1, 1011, 4], [1, 2, 1012, 4], [1, 1, 1013, 4]]);
        let mut wrap = vec![Cmd::Draw { vertex_count: 2, instance_count: 1, first_vertex: u32::MAX - 1, first_instance: 0 }];
        push_draw(&mut wrap, true, [1, 1, u32::MAX, 0]);
        push_draw(&mut wrap, true, [1, 1, 0, 0]);
        assert_eq!(draws(&wrap), [[2, 1, u32::MAX - 1, 0], [1, 1, u32::MAX, 0], [1, 1, 0, 0]]);
    }

    #[test]
    fn draws_do_not_merge_when_the_pipeline_tells_them_apart() {
        let mut out = Vec::new();
        for i in 0..3 {
            push_draw(&mut out, false, [1, 1, i, 0]);
        }
        assert_eq!(draws(&out), [[1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 2, 0]]);
    }

    #[test]
    fn dxgi_formats_name_the_index_types() {
        assert_eq!(dxgi_index_type(42), Some(VK_INDEX_TYPE_UINT32));
        assert_eq!(dxgi_index_type(57), Some(VK_INDEX_TYPE_UINT16));
        assert_eq!(dxgi_index_type(62), Some(VK_INDEX_TYPE_UINT8));
        assert_eq!(dxgi_index_type(1), None);
    }

    fn token(ty: VkIndirectCommandsTokenTypeEXT, data: VkIndirectCommandsTokenDataEXT, offset: u32) -> VkIndirectCommandsLayoutTokenEXT {
        VkIndirectCommandsLayoutTokenEXT { sType: VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT, pNext: std::ptr::null(), r#type: ty, data, offset }
    }

    fn layout(tokens: &[VkIndirectCommandsLayoutTokenEXT]) -> Result<Arc<CommandsLayout>, VkResult> {
        // SAFETY: a zeroed create info is a valid one with no pipeline layout.
        let mut ci: VkIndirectCommandsLayoutCreateInfoEXT = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT;
        ci.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.indirectStride = 32;
        ci.tokenCount = tokens.len() as u32;
        ci.pTokens = tokens.as_ptr();
        CommandsLayout::create(&ci)
    }

    #[test]
    fn a_layout_keeps_the_tokens_with_their_ranges_and_offsets() {
        let push = VkIndirectCommandsPushConstantTokenEXT { updateRange: VkPushConstantRange { stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, offset: 8, size: 8 } };
        let none = VkIndirectCommandsTokenDataEXT { pPushConstant: std::ptr::null::<VkIndirectCommandsPushConstantTokenEXT>() };
        let tokens = [
            token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT, VkIndirectCommandsTokenDataEXT { pPushConstant: &push }, 4),
            token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT, none, 16),
        ];
        let l = layout(&tokens).unwrap_or_else(|_| panic!("the layout is made"));
        assert_eq!((l.stride, l.tokens.len()), (32, 2));
        assert!(matches!(l.tokens[0].kind, TokenKind::PushConstant(r, 0) if r.offset == 8 && r.size == 8));
        assert_eq!(l.tokens[0].offset, 4);
        assert!(matches!(l.tokens[1].kind, TokenKind::Dispatch));
    }

    #[test]
    fn a_layout_takes_the_mesh_task_tokens_and_refuses_the_ray_tracing_one() {
        let none = VkIndirectCommandsTokenDataEXT { pPushConstant: std::ptr::null::<VkIndirectCommandsPushConstantTokenEXT>() };
        let tokens = [token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_EXT, none, 0), token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_MESH_TASKS_COUNT_EXT, none, 16)];
        let l = layout(&tokens).unwrap_or_else(|_| panic!("the layout is made"));
        assert!(matches!((l.tokens[0].kind, l.tokens[1].kind), (TokenKind::DrawMeshTasks, TokenKind::DrawMeshTasksCount)));
        let tokens = [token(VK_INDIRECT_COMMANDS_TOKEN_TYPE_TRACE_RAYS2_EXT, none, 0)];
        assert_eq!(layout(&tokens).err(), Some(VK_ERROR_FEATURE_NOT_PRESENT));
    }
}
