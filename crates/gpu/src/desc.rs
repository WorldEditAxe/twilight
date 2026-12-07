//! Descriptors of buffers, textures, views and samplers: plain data.

use crate::{TextureAspect, TextureFormat};

/// `GPUBufferUsage` bits (the standard values).
pub mod buffer_usage {
    pub const MAP_READ: u32 = 0x0001;
    pub const MAP_WRITE: u32 = 0x0002;
    pub const COPY_SRC: u32 = 0x0004;
    pub const COPY_DST: u32 = 0x0008;
    pub const INDEX: u32 = 0x0010;
    pub const VERTEX: u32 = 0x0020;
    pub const UNIFORM: u32 = 0x0040;
    pub const STORAGE: u32 = 0x0080;
    pub const INDIRECT: u32 = 0x0100;
    pub const QUERY_RESOLVE: u32 = 0x0200;
}

/// `GPUTextureUsage` bits (the standard values).
pub mod texture_usage {
    pub const COPY_SRC: u32 = 0x01;
    pub const COPY_DST: u32 = 0x02;
    pub const TEXTURE_BINDING: u32 = 0x04;
    pub const STORAGE_BINDING: u32 = 0x08;
    pub const RENDER_ATTACHMENT: u32 = 0x10;
}

/// A `GPUBufferDescriptor`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BufferDesc {
    pub label: &'static str,
    pub size: u64,
    /// [`buffer_usage`] bits.
    pub usage: u32,
}

/// Width, height and depth or array layers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Extent3d {
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
}

impl Extent3d {
    /// A 2D extent with one layer.
    pub const fn d2(width: u32, height: u32) -> Self {
        Extent3d { width, height, depth_or_array_layers: 1 }
    }
}

/// A texel origin.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Origin3d {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// `GPUTextureDimension`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum TextureDimension {
    D1 = 1,
    D2 = 2,
    D3 = 3,
}

impl TextureDimension {
    pub const fn as_str(self) -> &'static str {
        match self {
            TextureDimension::D1 => "1d",
            TextureDimension::D2 => "2d",
            TextureDimension::D3 => "3d",
        }
    }
}

/// A `GPUTextureDescriptor`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TextureDesc {
    pub label: &'static str,
    pub size: Extent3d,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub dimension: TextureDimension,
    pub format: TextureFormat,
    /// [`texture_usage`] bits.
    pub usage: u32,
    /// Formats views may reinterpret the texture as.
    pub view_formats: Vec<TextureFormat>,
}

/// `GPUTextureViewDimension`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum ViewDimension {
    D1 = 1,
    D2 = 2,
    D2Array = 3,
    Cube = 4,
    CubeArray = 5,
    D3 = 6,
}

impl ViewDimension {
    pub const fn as_str(self) -> &'static str {
        match self {
            ViewDimension::D1 => "1d",
            ViewDimension::D2 => "2d",
            ViewDimension::D2Array => "2d-array",
            ViewDimension::Cube => "cube",
            ViewDimension::CubeArray => "cube-array",
            ViewDimension::D3 => "3d",
        }
    }
}

/// A `GPUTextureViewDescriptor` (`None` fields take the texture's values).
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct TextureViewDesc {
    pub format: Option<TextureFormat>,
    pub dimension: Option<ViewDimension>,
    pub aspect: TextureAspect,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
}

/// `GPUAddressMode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum AddressMode {
    ClampToEdge = 1,
    Repeat = 2,
    MirrorRepeat = 3,
}

impl AddressMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            AddressMode::ClampToEdge => "clamp-to-edge",
            AddressMode::Repeat => "repeat",
            AddressMode::MirrorRepeat => "mirror-repeat",
        }
    }
}

/// `GPUFilterMode` / `GPUMipmapFilterMode`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum FilterMode {
    Nearest = 1,
    Linear = 2,
}

impl FilterMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            FilterMode::Nearest => "nearest",
            FilterMode::Linear => "linear",
        }
    }
}

/// `GPUCompareFunction`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum CompareFunction {
    Never = 1,
    Less = 2,
    Equal = 3,
    LessEqual = 4,
    Greater = 5,
    NotEqual = 6,
    GreaterEqual = 7,
    Always = 8,
}

impl CompareFunction {
    pub const fn as_str(self) -> &'static str {
        match self {
            CompareFunction::Never => "never",
            CompareFunction::Less => "less",
            CompareFunction::Equal => "equal",
            CompareFunction::LessEqual => "less-equal",
            CompareFunction::Greater => "greater",
            CompareFunction::NotEqual => "not-equal",
            CompareFunction::GreaterEqual => "greater-equal",
            CompareFunction::Always => "always",
        }
    }
}

/// A `GPUSamplerDescriptor`.
#[derive(Clone, PartialEq, Debug)]
pub struct SamplerDesc {
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mipmap_filter: FilterMode,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub compare: Option<CompareFunction>,
    pub max_anisotropy: u16,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        SamplerDesc {
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            max_anisotropy: 1,
        }
    }
}

/// `GPUQueryType`. Only occlusion queries are used by the engine; timestamps are accepted by the interface (the
/// `timestamp-query` feature) but nothing writes them yet.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u32)]
pub enum QueryKind {
    Occlusion = 1,
    Timestamp = 2,
}

impl QueryKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            QueryKind::Occlusion => "occlusion",
            QueryKind::Timestamp => "timestamp",
        }
    }
}

/// A `GPUQuerySetDescriptor`. Resolve results (`resolveQuerySet`) are 8 bytes per query into a buffer with
/// [`buffer_usage::QUERY_RESOLVE`]; the destination offset is a multiple of 256.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct QuerySetDesc {
    pub label: &'static str,
    pub kind: QueryKind,
    pub count: u32,
}

/// A presentation surface. Only the readback fallback exists so far: [`crate::GraphicsAdapter::present`] copies
/// the presented texture into a [`crate::Readback`] that the platform layer shows (canvas `putImageData`, X11
/// `XPutImage`, ...).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SurfaceDesc {
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
}
