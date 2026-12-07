//! Decoders of the wire encoding (the Rust mirror of `gpu-web/js/gpu-decode.mjs`), used by the GPU process of
//! `gpu-remote` and by the round-trip tests.
//!
//! Malformed input (a truncated buffer, an unknown enum value, tag or opcode) panics: the words come from the
//! encoders of this module's sibling, never from an untrusted source.

use std::collections::HashSet;
use std::sync::Mutex;

use super::{Opcode, WireEnum};
use crate::*;

/// The kinds of object handles inside descriptors and commands (what [`IdMap`] translates).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum IdKind {
    Buffer,
    Texture,
    TextureView,
    Sampler,
    ShaderModule,
    BindGroupLayout,
    PipelineLayout,
    RenderPipeline,
    ComputePipeline,
    BindGroup,
    QuerySet,
}

/// Translates the handles a reader decodes (the GPU process maps the client's handles to its adapter's).
pub trait IdMap {
    fn map(&self, kind: IdKind, id: u32) -> u32;
}

/// Handles stay as encoded.
pub struct Identity;

impl IdMap for Identity {
    fn map(&self, _kind: IdKind, id: u32) -> u32 {
        id
    }
}

/// Decodes a word buffer.
pub struct WireReader<'a> {
    words: &'a [u32],
    pos: usize,
    ids: &'a dyn IdMap,
}

impl<'a> WireReader<'a> {
    /// A reader that keeps handles as encoded.
    pub fn new(words: &'a [u32]) -> Self {
        WireReader { words, pos: 0, ids: &Identity }
    }

    /// A reader that translates every handle through `ids`.
    pub fn with_ids(words: &'a [u32], ids: &'a dyn IdMap) -> Self {
        WireReader { words, pos: 0, ids }
    }

    /// Whether every word was read.
    pub fn done(&self) -> bool {
        self.pos == self.words.len()
    }

    pub fn u32(&mut self) -> u32 {
        self.pos += 1;
        self.words[self.pos - 1]
    }

    /// A handle of `kind`, translated.
    pub fn id(&mut self, kind: IdKind) -> u32 {
        let raw = self.u32();
        self.ids.map(kind, raw)
    }

    pub fn i32(&mut self) -> i32 {
        self.u32() as i32
    }

    pub fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }

    pub fn u64(&mut self) -> u64 {
        let lo = self.u32() as u64;
        lo | (self.u32() as u64) << 32
    }

    pub fn f64(&mut self) -> f64 {
        f64::from_bits(self.u64())
    }

    pub fn bool(&mut self) -> bool {
        self.u32() != 0
    }

    pub fn str(&mut self) -> String {
        let len = self.u32() as usize;
        let mut bytes = Vec::with_capacity(len.next_multiple_of(4));
        for _ in 0..len.div_ceil(4) {
            bytes.extend_from_slice(&self.u32().to_le_bytes());
        }
        bytes.truncate(len);
        String::from_utf8(bytes).expect("wire string: UTF-8")
    }

    pub fn en<T: WireEnum>(&mut self) -> T {
        let raw = self.u32();
        *T::ALL.iter().find(|v| v.raw() == raw).unwrap_or_else(|| panic!("wire enum {} {raw}", T::NAME))
    }

    pub fn opt<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> Option<T> {
        (self.u32() != 0).then(|| f(self))
    }

    pub fn list<T>(&mut self, mut f: impl FnMut(&mut Self) -> T) -> Vec<T> {
        let n = self.u32();
        (0..n).map(|_| f(self)).collect()
    }

    fn f64x4(&mut self) -> [f64; 4] {
        [self.f64(), self.f64(), self.f64(), self.f64()]
    }
}

/// A `&'static str` for a decoded label: labels are a small set of literals on the encoding side, so each distinct
/// one is leaked once and reused.
pub fn intern(s: String) -> &'static str {
    static LABELS: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let mut g = LABELS.lock().unwrap_or_else(|e| e.into_inner());
    let set = g.get_or_insert_with(HashSet::new);
    if let Some(l) = set.get(s.as_str()) {
        return l;
    }
    let l: &'static str = Box::leak(s.into_boxed_str());
    set.insert(l);
    l
}

pub fn read_buffer_desc(r: &mut WireReader) -> BufferDesc {
    BufferDesc { label: intern(r.str()), size: r.u64(), usage: r.u32() }
}

pub fn read_texture_desc(r: &mut WireReader) -> TextureDesc {
    TextureDesc {
        label: intern(r.str()),
        size: Extent3d { width: r.u32(), height: r.u32(), depth_or_array_layers: r.u32() },
        mip_level_count: r.u32(),
        sample_count: r.u32(),
        dimension: r.en(),
        format: r.en(),
        usage: r.u32(),
        view_formats: r.list(|r| r.en()),
    }
}

pub fn read_view_desc(r: &mut WireReader) -> (TextureId, TextureViewDesc) {
    let t = TextureId(r.id(IdKind::Texture));
    let d = TextureViewDesc {
        format: r.opt(|r| r.en()),
        dimension: r.opt(|r| r.en()),
        aspect: r.en(),
        base_mip_level: r.u32(),
        mip_level_count: r.opt(|r| r.u32()),
        base_array_layer: r.u32(),
        array_layer_count: r.opt(|r| r.u32()),
    };
    (t, d)
}

pub fn read_sampler_desc(r: &mut WireReader) -> SamplerDesc {
    SamplerDesc {
        address_mode_u: r.en(),
        address_mode_v: r.en(),
        address_mode_w: r.en(),
        mag_filter: r.en(),
        min_filter: r.en(),
        mipmap_filter: r.en(),
        lod_min_clamp: r.f32(),
        lod_max_clamp: r.f32(),
        compare: r.opt(|r| r.en()),
        max_anisotropy: r.u32() as u16,
    }
}

pub fn read_bgl(r: &mut WireReader) -> BindGroupLayoutDesc {
    BindGroupLayoutDesc {
        entries: r.list(|r| {
            let binding = r.u32();
            let visibility = r.u32();
            let ty = match r.u32() {
                0 => BindingType::Buffer { ty: r.en(), has_dynamic_offset: r.bool(), min_binding_size: r.u64() },
                1 => BindingType::Sampler(r.en()),
                2 => BindingType::Texture { sample_type: r.en(), view_dimension: r.en(), multisampled: r.bool() },
                3 => BindingType::StorageTexture { access: r.en(), format: r.en(), view_dimension: r.en() },
                t => panic!("tag {t}"),
            };
            BindGroupLayoutEntry { binding, visibility, ty }
        }),
    }
}

pub fn read_stage(r: &mut WireReader) -> ProgrammableStage {
    ProgrammableStage { module: ShaderModuleId(r.id(IdKind::ShaderModule)), entry_point: r.str() }
}

pub fn read_face(r: &mut WireReader) -> StencilFaceState {
    StencilFaceState { compare: r.en(), fail_op: r.en(), depth_fail_op: r.en(), pass_op: r.en() }
}

pub fn read_blend(r: &mut WireReader) -> BlendComponent {
    BlendComponent { operation: r.en(), src_factor: r.en(), dst_factor: r.en() }
}

pub fn read_render_pipeline(r: &mut WireReader) -> RenderPipelineDesc {
    RenderPipelineDesc {
        label: r.str(),
        layout: PipelineLayoutId(r.id(IdKind::PipelineLayout)),
        vertex: read_stage(r),
        vertex_buffers: r.list(|r| VertexBufferLayout {
            array_stride: r.u64(),
            step_instance: r.bool(),
            attributes: r.list(|r| VertexAttribute { format: r.en(), offset: r.u64(), shader_location: r.u32() }),
        }),
        fragment: r.opt(read_stage),
        targets: r.list(|r| {
            r.opt(|r| ColorTargetState {
                format: r.en(),
                blend: r.opt(|r| BlendState { color: read_blend(r), alpha: read_blend(r) }),
                write_mask: r.u32(),
            })
        }),
        primitive: PrimitiveState {
            topology: r.en(),
            strip_index_format: r.opt(|r| r.en()),
            front_ccw: r.bool(),
            cull_mode: r.en(),
            unclipped_depth: r.bool(),
        },
        depth_stencil: r.opt(|r| DepthStencilState {
            format: r.en(),
            depth_write_enabled: r.bool(),
            depth_compare: r.en(),
            stencil_front: read_face(r),
            stencil_back: read_face(r),
            stencil_read_mask: r.u32(),
            stencil_write_mask: r.u32(),
            depth_bias: r.i32(),
            depth_bias_slope_scale: r.f32(),
            depth_bias_clamp: r.f32(),
        }),
        multisample: MultisampleState { count: r.u32(), mask: r.u32(), alpha_to_coverage_enabled: r.bool() },
    }
}

pub fn read_bind_group(r: &mut WireReader) -> BindGroupDesc {
    BindGroupDesc {
        layout: BindGroupLayoutId(r.id(IdKind::BindGroupLayout)),
        entries: r.list(|r| {
            let binding = r.u32();
            let resource = match r.u32() {
                0 => BindingResource::Buffer { buffer: BufferId(r.id(IdKind::Buffer)), offset: r.u64(), size: r.opt(|r| r.u64()) },
                1 => BindingResource::Sampler(SamplerId(r.id(IdKind::Sampler))),
                2 => BindingResource::TextureView(TextureViewId(r.id(IdKind::TextureView))),
                t => panic!("tag {t}"),
            };
            BindGroupEntry { binding, resource }
        }),
    }
}

pub fn read_source(r: &mut WireReader) -> ReadSource {
    match r.u32() {
        0 => ReadSource::Buffer { buffer: BufferId(r.id(IdKind::Buffer)), offset: r.u64(), size: r.u64() },
        1 => ReadSource::Texture {
            texture: TextureId(r.id(IdKind::Texture)),
            mip_level: r.u32(),
            origin: Origin3d { x: r.u32(), y: r.u32(), z: r.u32() },
            size: Extent3d { width: r.u32(), height: r.u32(), depth_or_array_layers: r.u32() },
            aspect: r.en(),
            bytes_per_texel: r.u32(),
        },
        t => panic!("tag {t}"),
    }
}

pub fn read_load<T>(r: &mut WireReader, v: impl FnOnce(&mut WireReader) -> T) -> LoadOp<T> {
    match r.u32() {
        0 => LoadOp::Load,
        _ => LoadOp::Clear(v(r)),
    }
}

pub fn read_buffer_copy(r: &mut WireReader) -> BufferCopy {
    BufferCopy { buffer: BufferId(r.id(IdKind::Buffer)), offset: r.u64(), bytes_per_row: r.u32(), rows_per_image: r.u32() }
}

pub fn read_texture_copy(r: &mut WireReader) -> TextureCopy {
    TextureCopy {
        texture: TextureId(r.id(IdKind::Texture)),
        mip_level: r.u32(),
        origin: Origin3d { x: r.u32(), y: r.u32(), z: r.u32() },
        aspect: r.en(),
    }
}

pub fn read_extent(r: &mut WireReader) -> Extent3d {
    Extent3d { width: r.u32(), height: r.u32(), depth_or_array_layers: r.u32() }
}

pub fn read_commands(r: &mut WireReader) -> Vec<Command> {
    let mut out = Vec::new();
    while !r.done() {
        let op = Opcode::from_raw(r.u32()).expect("opcode");
        out.push(match op {
            Opcode::BeginRenderPass => Command::BeginRenderPass(RenderPassDesc {
                color: r.list(|r| {
                    r.opt(|r| ColorAttachment {
                        view: TextureViewId(r.id(IdKind::TextureView)),
                        resolve_target: r.opt(|r| TextureViewId(r.id(IdKind::TextureView))),
                        depth_slice: r.opt(|r| r.u32()),
                        load: read_load(r, |r| r.f64x4()),
                        store: r.bool(),
                    })
                }),
                depth_stencil: r.opt(|r| DepthStencilAttachment {
                    view: TextureViewId(r.id(IdKind::TextureView)),
                    depth: r.opt(|r| (read_load(r, |r| r.f32()), r.bool())),
                    stencil: r.opt(|r| (read_load(r, |r| r.u32()), r.bool())),
                    depth_read_only: r.bool(),
                    stencil_read_only: r.bool(),
                }),
                occlusion_query_set: r.opt(|r| QuerySetId(r.id(IdKind::QuerySet))),
            }),
            Opcode::EndRenderPass => Command::EndRenderPass,
            Opcode::BeginComputePass => Command::BeginComputePass,
            Opcode::EndComputePass => Command::EndComputePass,
            Opcode::SetRenderPipeline => Command::SetRenderPipeline(RenderPipelineId(r.id(IdKind::RenderPipeline))),
            Opcode::SetComputePipeline => Command::SetComputePipeline(ComputePipelineId(r.id(IdKind::ComputePipeline))),
            Opcode::SetBindGroup => Command::SetBindGroup {
                index: r.u32(),
                group: BindGroupId(r.id(IdKind::BindGroup)),
                dynamic_offsets: r.list(|r| r.u32()),
            },
            Opcode::SetViewport => Command::SetViewport {
                x: r.f32(),
                y: r.f32(),
                width: r.f32(),
                height: r.f32(),
                min_depth: r.f32(),
                max_depth: r.f32(),
            },
            Opcode::SetScissorRect => {
                Command::SetScissorRect { x: r.u32(), y: r.u32(), width: r.u32(), height: r.u32() }
            }
            Opcode::SetStencilReference => Command::SetStencilReference(r.u32()),
            Opcode::SetBlendConstant => Command::SetBlendConstant(r.f64x4()),
            Opcode::SetVertexBuffer => Command::SetVertexBuffer {
                slot: r.u32(),
                buffer: BufferId(r.id(IdKind::Buffer)),
                offset: r.u64(),
                size: r.opt(|r| r.u64()),
            },
            Opcode::SetIndexBuffer => Command::SetIndexBuffer {
                buffer: BufferId(r.id(IdKind::Buffer)),
                format: r.en(),
                offset: r.u64(),
                size: r.opt(|r| r.u64()),
            },
            Opcode::Draw => Command::Draw {
                vertex_count: r.u32(),
                instance_count: r.u32(),
                first_vertex: r.u32(),
                first_instance: r.u32(),
            },
            Opcode::DrawIndexed => Command::DrawIndexed {
                index_count: r.u32(),
                instance_count: r.u32(),
                first_index: r.u32(),
                base_vertex: r.i32(),
                first_instance: r.u32(),
            },
            Opcode::Dispatch => Command::Dispatch { x: r.u32(), y: r.u32(), z: r.u32() },
            Opcode::CopyBufferToBuffer => Command::CopyBufferToBuffer {
                src: BufferId(r.id(IdKind::Buffer)),
                src_offset: r.u64(),
                dst: BufferId(r.id(IdKind::Buffer)),
                dst_offset: r.u64(),
                size: r.u64(),
            },
            Opcode::CopyBufferToTexture => {
                Command::CopyBufferToTexture { src: read_buffer_copy(r), dst: read_texture_copy(r), size: read_extent(r) }
            }
            Opcode::CopyTextureToBuffer => {
                Command::CopyTextureToBuffer { src: read_texture_copy(r), dst: read_buffer_copy(r), size: read_extent(r) }
            }
            Opcode::CopyTextureToTexture => Command::CopyTextureToTexture {
                src: read_texture_copy(r),
                dst: read_texture_copy(r),
                size: read_extent(r),
            },
            Opcode::ClearBuffer => {
                Command::ClearBuffer { buffer: BufferId(r.id(IdKind::Buffer)), offset: r.u64(), size: r.opt(|r| r.u64()) }
            }
            Opcode::DrawIndirect => Command::DrawIndirect { buffer: BufferId(r.id(IdKind::Buffer)), offset: r.u64() },
            Opcode::DrawIndexedIndirect => Command::DrawIndexedIndirect { buffer: BufferId(r.id(IdKind::Buffer)), offset: r.u64() },
            Opcode::DispatchIndirect => Command::DispatchIndirect { buffer: BufferId(r.id(IdKind::Buffer)), offset: r.u64() },
            Opcode::BeginOcclusionQuery => Command::BeginOcclusionQuery(r.u32()),
            Opcode::EndOcclusionQuery => Command::EndOcclusionQuery,
            Opcode::ResolveQuerySet => Command::ResolveQuerySet {
                set: QuerySetId(r.id(IdKind::QuerySet)),
                first: r.u32(),
                count: r.u32(),
                dst: BufferId(r.id(IdKind::Buffer)),
                dst_offset: r.u64(),
            },
            Opcode::WriteTimestamp => Command::WriteTimestamp { set: QuerySetId(r.id(IdKind::QuerySet)), index: r.u32() },
        });
    }
    out
}

/// `ShaderModuleDesc`.
pub fn read_shader_module_desc(r: &mut WireReader) -> ShaderModuleDesc {
    ShaderModuleDesc { label: r.str(), wgsl: r.str() }
}

/// `PipelineLayoutDesc`.
pub fn read_pipeline_layout_desc(r: &mut WireReader) -> PipelineLayoutDesc {
    PipelineLayoutDesc { bind_group_layouts: r.list(|r| BindGroupLayoutId(r.id(IdKind::BindGroupLayout))) }
}

/// `ComputePipelineDesc`.
pub fn read_compute_pipeline(r: &mut WireReader) -> ComputePipelineDesc {
    ComputePipelineDesc { label: r.str(), layout: PipelineLayoutId(r.id(IdKind::PipelineLayout)), compute: read_stage(r) }
}

/// `QuerySetDesc`.
pub fn read_query_set_desc(r: &mut WireReader) -> QuerySetDesc {
    QuerySetDesc { label: intern(r.str()), kind: r.en(), count: r.u32() }
}
