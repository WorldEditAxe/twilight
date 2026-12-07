//! Shader modules, layouts, pipelines and bind groups: plain-data descriptors.

use crate::{
    BindGroupLayoutId, BufferId, CompareFunction, PipelineLayoutId, SamplerId, ShaderModuleId, TextureFormat,
    TextureViewId, ViewDimension,
};

/// A WGSL shader module.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ShaderModuleDesc {
    pub label: String,
    pub wgsl: String,
}

/// `GPUShaderStage` bits.
pub mod shader_stage {
    pub const VERTEX: u32 = 0x1;
    pub const FRAGMENT: u32 = 0x2;
    pub const COMPUTE: u32 = 0x4;
}

/// `GPUBufferBindingType`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum BufferBindingType {
    Uniform = 1,
    Storage = 2,
    ReadOnlyStorage = 3,
}

impl BufferBindingType {
    pub const fn as_str(self) -> &'static str {
        match self {
            BufferBindingType::Uniform => "uniform",
            BufferBindingType::Storage => "storage",
            BufferBindingType::ReadOnlyStorage => "read-only-storage",
        }
    }
}

/// `GPUTextureSampleType`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum SampleType {
    Float = 1,
    UnfilterableFloat = 2,
    Depth = 3,
    Sint = 4,
    Uint = 5,
}

impl SampleType {
    pub const fn as_str(self) -> &'static str {
        match self {
            SampleType::Float => "float",
            SampleType::UnfilterableFloat => "unfilterable-float",
            SampleType::Depth => "depth",
            SampleType::Sint => "sint",
            SampleType::Uint => "uint",
        }
    }
}

/// `GPUSamplerBindingType`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum SamplerBindingType {
    Filtering = 1,
    NonFiltering = 2,
    Comparison = 3,
}

impl SamplerBindingType {
    pub const fn as_str(self) -> &'static str {
        match self {
            SamplerBindingType::Filtering => "filtering",
            SamplerBindingType::NonFiltering => "non-filtering",
            SamplerBindingType::Comparison => "comparison",
        }
    }
}

/// `GPUStorageTextureAccess`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum StorageTextureAccess {
    WriteOnly = 1,
    ReadOnly = 2,
    ReadWrite = 3,
}

impl StorageTextureAccess {
    pub const fn as_str(self) -> &'static str {
        match self {
            StorageTextureAccess::WriteOnly => "write-only",
            StorageTextureAccess::ReadOnly => "read-only",
            StorageTextureAccess::ReadWrite => "read-write",
        }
    }
}

/// What a bind group layout entry binds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BindingType {
    Buffer { ty: BufferBindingType, has_dynamic_offset: bool, min_binding_size: u64 },
    Sampler(SamplerBindingType),
    Texture { sample_type: SampleType, view_dimension: ViewDimension, multisampled: bool },
    StorageTexture { access: StorageTextureAccess, format: TextureFormat, view_dimension: ViewDimension },
}

/// A `GPUBindGroupLayoutEntry`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BindGroupLayoutEntry {
    pub binding: u32,
    /// [`shader_stage`] bits.
    pub visibility: u32,
    pub ty: BindingType,
}

/// A `GPUBindGroupLayoutDescriptor`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct BindGroupLayoutDesc {
    pub entries: Vec<BindGroupLayoutEntry>,
}

/// A `GPUPipelineLayoutDescriptor`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PipelineLayoutDesc {
    pub bind_group_layouts: Vec<BindGroupLayoutId>,
}

/// A resource bound by a bind group entry.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BindingResource {
    /// `size` `None`: the rest of the buffer.
    Buffer { buffer: BufferId, offset: u64, size: Option<u64> },
    Sampler(SamplerId),
    TextureView(TextureViewId),
}

/// A `GPUBindGroupEntry`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BindGroupEntry {
    pub binding: u32,
    pub resource: BindingResource,
}

/// A `GPUBindGroupDescriptor`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct BindGroupDesc {
    pub layout: BindGroupLayoutId,
    pub entries: Vec<BindGroupEntry>,
}

macro_rules! vertex_formats {
    ($($v:ident = $n:literal, $s:literal;)*) => {
        /// `GPUVertexFormat` (standard `webgpu.h` values).
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        #[repr(u32)]
        pub enum VertexFormat { $($v = $n,)* }

        impl VertexFormat {
            pub const fn as_str(self) -> &'static str {
                match self { $(VertexFormat::$v => $s,)* }
            }
        }
    };
}

vertex_formats! {
    Uint8 = 0x01, "uint8"; Uint8x2 = 0x02, "uint8x2"; Uint8x4 = 0x03, "uint8x4";
    Sint8 = 0x04, "sint8"; Sint8x2 = 0x05, "sint8x2"; Sint8x4 = 0x06, "sint8x4";
    Unorm8 = 0x07, "unorm8"; Unorm8x2 = 0x08, "unorm8x2"; Unorm8x4 = 0x09, "unorm8x4";
    Snorm8 = 0x0A, "snorm8"; Snorm8x2 = 0x0B, "snorm8x2"; Snorm8x4 = 0x0C, "snorm8x4";
    Uint16 = 0x0D, "uint16"; Uint16x2 = 0x0E, "uint16x2"; Uint16x4 = 0x0F, "uint16x4";
    Sint16 = 0x10, "sint16"; Sint16x2 = 0x11, "sint16x2"; Sint16x4 = 0x12, "sint16x4";
    Unorm16 = 0x13, "unorm16"; Unorm16x2 = 0x14, "unorm16x2"; Unorm16x4 = 0x15, "unorm16x4";
    Snorm16 = 0x16, "snorm16"; Snorm16x2 = 0x17, "snorm16x2"; Snorm16x4 = 0x18, "snorm16x4";
    Float16 = 0x19, "float16"; Float16x2 = 0x1A, "float16x2"; Float16x4 = 0x1B, "float16x4";
    Float32 = 0x1C, "float32"; Float32x2 = 0x1D, "float32x2"; Float32x3 = 0x1E, "float32x3"; Float32x4 = 0x1F, "float32x4";
    Uint32 = 0x20, "uint32"; Uint32x2 = 0x21, "uint32x2"; Uint32x3 = 0x22, "uint32x3"; Uint32x4 = 0x23, "uint32x4";
    Sint32 = 0x24, "sint32"; Sint32x2 = 0x25, "sint32x2"; Sint32x3 = 0x26, "sint32x3"; Sint32x4 = 0x27, "sint32x4";
    Unorm10_10_10_2 = 0x28, "unorm10-10-10-2"; Unorm8x4Bgra = 0x29, "unorm8x4-bgra";
}

/// A `GPUVertexAttribute`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct VertexAttribute {
    pub format: VertexFormat,
    pub offset: u64,
    pub shader_location: u32,
}

/// A `GPUVertexBufferLayout`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct VertexBufferLayout {
    pub array_stride: u64,
    /// Per instance (else per vertex).
    pub step_instance: bool,
    pub attributes: Vec<VertexAttribute>,
}

/// `GPUPrimitiveTopology`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum PrimitiveTopology {
    PointList = 1,
    LineList = 2,
    LineStrip = 3,
    TriangleList = 4,
    TriangleStrip = 5,
}

impl PrimitiveTopology {
    pub const fn as_str(self) -> &'static str {
        match self {
            PrimitiveTopology::PointList => "point-list",
            PrimitiveTopology::LineList => "line-list",
            PrimitiveTopology::LineStrip => "line-strip",
            PrimitiveTopology::TriangleList => "triangle-list",
            PrimitiveTopology::TriangleStrip => "triangle-strip",
        }
    }
}

/// `GPUIndexFormat`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum IndexFormat {
    Uint16 = 1,
    Uint32 = 2,
}

impl IndexFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            IndexFormat::Uint16 => "uint16",
            IndexFormat::Uint32 => "uint32",
        }
    }
}

/// `GPUCullMode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum CullMode {
    None = 1,
    Front = 2,
    Back = 3,
}

impl CullMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            CullMode::None => "none",
            CullMode::Front => "front",
            CullMode::Back => "back",
        }
    }
}

/// A `GPUPrimitiveState`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PrimitiveState {
    pub topology: PrimitiveTopology,
    pub strip_index_format: Option<IndexFormat>,
    /// Counter-clockwise front faces (else clockwise).
    pub front_ccw: bool,
    pub cull_mode: CullMode,
    /// `unclippedDepth` (feature depth-clip-control).
    pub unclipped_depth: bool,
}

impl Default for PrimitiveState {
    fn default() -> Self {
        PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_ccw: true,
            cull_mode: CullMode::None,
            unclipped_depth: false,
        }
    }
}

/// `GPUStencilOperation`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum StencilOperation {
    Keep = 1,
    Zero = 2,
    Replace = 3,
    Invert = 4,
    IncrementClamp = 5,
    DecrementClamp = 6,
    IncrementWrap = 7,
    DecrementWrap = 8,
}

impl StencilOperation {
    pub const fn as_str(self) -> &'static str {
        match self {
            StencilOperation::Keep => "keep",
            StencilOperation::Zero => "zero",
            StencilOperation::Replace => "replace",
            StencilOperation::Invert => "invert",
            StencilOperation::IncrementClamp => "increment-clamp",
            StencilOperation::DecrementClamp => "decrement-clamp",
            StencilOperation::IncrementWrap => "increment-wrap",
            StencilOperation::DecrementWrap => "decrement-wrap",
        }
    }
}

/// A `GPUStencilFaceState`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StencilFaceState {
    pub compare: CompareFunction,
    pub fail_op: StencilOperation,
    pub depth_fail_op: StencilOperation,
    pub pass_op: StencilOperation,
}

impl Default for StencilFaceState {
    fn default() -> Self {
        StencilFaceState {
            compare: CompareFunction::Always,
            fail_op: StencilOperation::Keep,
            depth_fail_op: StencilOperation::Keep,
            pass_op: StencilOperation::Keep,
        }
    }
}

/// A `GPUDepthStencilState`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DepthStencilState {
    pub format: TextureFormat,
    pub depth_write_enabled: bool,
    pub depth_compare: CompareFunction,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
    pub stencil_read_mask: u32,
    pub stencil_write_mask: u32,
    pub depth_bias: i32,
    pub depth_bias_slope_scale: f32,
    pub depth_bias_clamp: f32,
}

/// A `GPUMultisampleState`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MultisampleState {
    pub count: u32,
    pub mask: u32,
    pub alpha_to_coverage_enabled: bool,
}

impl Default for MultisampleState {
    fn default() -> Self {
        MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false }
    }
}

/// `GPUBlendFactor` (standard `webgpu.h` values).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum BlendFactor {
    Zero = 0x01,
    One = 0x02,
    Src = 0x03,
    OneMinusSrc = 0x04,
    SrcAlpha = 0x05,
    OneMinusSrcAlpha = 0x06,
    Dst = 0x07,
    OneMinusDst = 0x08,
    DstAlpha = 0x09,
    OneMinusDstAlpha = 0x0A,
    SrcAlphaSaturated = 0x0B,
    Constant = 0x0C,
    OneMinusConstant = 0x0D,
    Src1 = 0x0E,
    OneMinusSrc1 = 0x0F,
    Src1Alpha = 0x10,
    OneMinusSrc1Alpha = 0x11,
}

impl BlendFactor {
    pub const fn as_str(self) -> &'static str {
        match self {
            BlendFactor::Zero => "zero",
            BlendFactor::One => "one",
            BlendFactor::Src => "src",
            BlendFactor::OneMinusSrc => "one-minus-src",
            BlendFactor::SrcAlpha => "src-alpha",
            BlendFactor::OneMinusSrcAlpha => "one-minus-src-alpha",
            BlendFactor::Dst => "dst",
            BlendFactor::OneMinusDst => "one-minus-dst",
            BlendFactor::DstAlpha => "dst-alpha",
            BlendFactor::OneMinusDstAlpha => "one-minus-dst-alpha",
            BlendFactor::SrcAlphaSaturated => "src-alpha-saturated",
            BlendFactor::Constant => "constant",
            BlendFactor::OneMinusConstant => "one-minus-constant",
            BlendFactor::Src1 => "src1",
            BlendFactor::OneMinusSrc1 => "one-minus-src1",
            BlendFactor::Src1Alpha => "src1-alpha",
            BlendFactor::OneMinusSrc1Alpha => "one-minus-src1-alpha",
        }
    }
}

/// `GPUBlendOperation` (standard `webgpu.h` values).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum BlendOperation {
    Add = 1,
    Subtract = 2,
    ReverseSubtract = 3,
    Min = 4,
    Max = 5,
}

impl BlendOperation {
    pub const fn as_str(self) -> &'static str {
        match self {
            BlendOperation::Add => "add",
            BlendOperation::Subtract => "subtract",
            BlendOperation::ReverseSubtract => "reverse-subtract",
            BlendOperation::Min => "min",
            BlendOperation::Max => "max",
        }
    }
}

/// A `GPUBlendComponent`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BlendComponent {
    pub operation: BlendOperation,
    pub src_factor: BlendFactor,
    pub dst_factor: BlendFactor,
}

/// A `GPUBlendState`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BlendState {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

/// A `GPUColorTargetState`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ColorTargetState {
    pub format: TextureFormat,
    pub blend: Option<BlendState>,
    /// `GPUColorWrite` bits: red 1, green 2, blue 4, alpha 8.
    pub write_mask: u32,
}

/// A programmable stage: module + entry point.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ProgrammableStage {
    pub module: ShaderModuleId,
    pub entry_point: String,
}

/// A `GPURenderPipelineDescriptor` (explicit layouts only: `layout: 'auto'` would need a query back across the
/// interface).
#[derive(Clone, PartialEq, Debug)]
pub struct RenderPipelineDesc {
    pub label: String,
    pub layout: PipelineLayoutId,
    pub vertex: ProgrammableStage,
    pub vertex_buffers: Vec<VertexBufferLayout>,
    pub fragment: Option<ProgrammableStage>,
    /// Color targets (`None`: a hole in the attachment list).
    pub targets: Vec<Option<ColorTargetState>>,
    pub primitive: PrimitiveState,
    pub depth_stencil: Option<DepthStencilState>,
    pub multisample: MultisampleState,
}

/// A `GPUComputePipelineDescriptor`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ComputePipelineDesc {
    pub label: String,
    pub layout: PipelineLayoutId,
    pub compute: ProgrammableStage,
}
