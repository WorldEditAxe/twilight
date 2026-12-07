//! Conversions from the `gpu` enums to `webgpu.h`'s. Every table is an explicit `match`: although `gpu` documents
//! the standard discriminants, several differ at this Dawn revision (buffer / sampler binding types, storage
//! texture access and texture sample type are shifted by one: `webgpu.h` has `BindingNotUsed = 0` and
//! `Undefined = 1` before the real values), and a table keeps any future drift a compile error.

use std::ffi::c_char;

use gpu::*;

use crate::ffi::*;

/// A zero-initialised FFI struct (null pointers, `Undefined`/`BindingNotUsed` enum values, no callback).
pub fn zeroed<T>() -> T {
    // SAFETY: only used for the plain-data `webgpu.h` structs, for which all-zero bytes are valid (integers,
    // raw pointers, `Option<fn>` = None).
    unsafe { std::mem::zeroed() }
}

/// A string view of `s` (borrowed: valid while `s` is). Empty strings are the null string.
pub fn sv(s: &str) -> WGPUStringView {
    if s.is_empty() {
        WGPUStringView { data: std::ptr::null(), length: usize::MAX }
    } else {
        WGPUStringView { data: s.as_ptr() as *const c_char, length: s.len() }
    }
}

/// Copies a string view into a `String` (lossy UTF-8).
///
/// # Safety
/// `v` must be a valid string view (`data` readable for `length` bytes, or NUL-terminated for `WGPU_STRLEN`).
pub unsafe fn sv_to_string(v: WGPUStringView) -> String {
    if v.data.is_null() {
        return String::new();
    }
    // SAFETY: by the contract above.
    unsafe {
        if v.length == usize::MAX {
            std::ffi::CStr::from_ptr(v.data).to_string_lossy().into_owned()
        } else {
            String::from_utf8_lossy(std::slice::from_raw_parts(v.data as *const u8, v.length)).into_owned()
        }
    }
}

/// `$name($ty) -> $raw` as an explicit `match`.
macro_rules! table {
    ($(#[$m:meta])* $name:ident($ty:ident) -> $raw:ty { $($v:ident => $c:ident,)* }) => {
        $(#[$m])*
        pub fn $name(v: $ty) -> $raw {
            match v { $($ty::$v => $c,)* }
        }
    };
}

table! {
    /// `WGPUQueryType` of a query kind.
    query_type(QueryKind) -> WGPUQueryType {
        Occlusion => WGPUQueryType_Occlusion, Timestamp => WGPUQueryType_Timestamp,
    }
}

table! {
    /// `WGPUTextureFormat` of a format.
    texture_format(TextureFormat) -> WGPUTextureFormat {
        R8Unorm => WGPUTextureFormat_R8Unorm, R8Snorm => WGPUTextureFormat_R8Snorm,
        R8Uint => WGPUTextureFormat_R8Uint, R8Sint => WGPUTextureFormat_R8Sint,
        R16Unorm => WGPUTextureFormat_R16Unorm, R16Snorm => WGPUTextureFormat_R16Snorm,
        R16Uint => WGPUTextureFormat_R16Uint, R16Sint => WGPUTextureFormat_R16Sint,
        R16Float => WGPUTextureFormat_R16Float,
        Rg8Unorm => WGPUTextureFormat_RG8Unorm, Rg8Snorm => WGPUTextureFormat_RG8Snorm,
        Rg8Uint => WGPUTextureFormat_RG8Uint, Rg8Sint => WGPUTextureFormat_RG8Sint,
        R32Float => WGPUTextureFormat_R32Float, R32Uint => WGPUTextureFormat_R32Uint,
        R32Sint => WGPUTextureFormat_R32Sint,
        Rg16Unorm => WGPUTextureFormat_RG16Unorm, Rg16Snorm => WGPUTextureFormat_RG16Snorm,
        Rg16Uint => WGPUTextureFormat_RG16Uint, Rg16Sint => WGPUTextureFormat_RG16Sint,
        Rg16Float => WGPUTextureFormat_RG16Float,
        Rgba8Unorm => WGPUTextureFormat_RGBA8Unorm, Rgba8UnormSrgb => WGPUTextureFormat_RGBA8UnormSrgb,
        Rgba8Snorm => WGPUTextureFormat_RGBA8Snorm, Rgba8Uint => WGPUTextureFormat_RGBA8Uint,
        Rgba8Sint => WGPUTextureFormat_RGBA8Sint,
        Bgra8Unorm => WGPUTextureFormat_BGRA8Unorm, Bgra8UnormSrgb => WGPUTextureFormat_BGRA8UnormSrgb,
        Rgb10a2Uint => WGPUTextureFormat_RGB10A2Uint, Rgb10a2Unorm => WGPUTextureFormat_RGB10A2Unorm,
        Rg11b10Ufloat => WGPUTextureFormat_RG11B10Ufloat, Rgb9e5Ufloat => WGPUTextureFormat_RGB9E5Ufloat,
        Rg32Float => WGPUTextureFormat_RG32Float, Rg32Uint => WGPUTextureFormat_RG32Uint,
        Rg32Sint => WGPUTextureFormat_RG32Sint,
        Rgba16Unorm => WGPUTextureFormat_RGBA16Unorm, Rgba16Snorm => WGPUTextureFormat_RGBA16Snorm,
        Rgba16Uint => WGPUTextureFormat_RGBA16Uint, Rgba16Sint => WGPUTextureFormat_RGBA16Sint,
        Rgba16Float => WGPUTextureFormat_RGBA16Float,
        Rgba32Float => WGPUTextureFormat_RGBA32Float, Rgba32Uint => WGPUTextureFormat_RGBA32Uint,
        Rgba32Sint => WGPUTextureFormat_RGBA32Sint,
        Stencil8 => WGPUTextureFormat_Stencil8, Depth16Unorm => WGPUTextureFormat_Depth16Unorm,
        Depth24Plus => WGPUTextureFormat_Depth24Plus, Depth24PlusStencil8 => WGPUTextureFormat_Depth24PlusStencil8,
        Depth32Float => WGPUTextureFormat_Depth32Float,
        Depth32FloatStencil8 => WGPUTextureFormat_Depth32FloatStencil8,
        Bc1RgbaUnorm => WGPUTextureFormat_BC1RGBAUnorm, Bc1RgbaUnormSrgb => WGPUTextureFormat_BC1RGBAUnormSrgb,
        Bc2RgbaUnorm => WGPUTextureFormat_BC2RGBAUnorm, Bc2RgbaUnormSrgb => WGPUTextureFormat_BC2RGBAUnormSrgb,
        Bc3RgbaUnorm => WGPUTextureFormat_BC3RGBAUnorm, Bc3RgbaUnormSrgb => WGPUTextureFormat_BC3RGBAUnormSrgb,
        Bc4RUnorm => WGPUTextureFormat_BC4RUnorm, Bc4RSnorm => WGPUTextureFormat_BC4RSnorm,
        Bc5RgUnorm => WGPUTextureFormat_BC5RGUnorm, Bc5RgSnorm => WGPUTextureFormat_BC5RGSnorm,
        Bc6hRgbUfloat => WGPUTextureFormat_BC6HRGBUfloat, Bc6hRgbFloat => WGPUTextureFormat_BC6HRGBFloat,
        Bc7RgbaUnorm => WGPUTextureFormat_BC7RGBAUnorm, Bc7RgbaUnormSrgb => WGPUTextureFormat_BC7RGBAUnormSrgb,
        Etc2Rgb8Unorm => WGPUTextureFormat_ETC2RGB8Unorm, Etc2Rgb8UnormSrgb => WGPUTextureFormat_ETC2RGB8UnormSrgb,
        Etc2Rgb8a1Unorm => WGPUTextureFormat_ETC2RGB8A1Unorm, Etc2Rgb8a1UnormSrgb => WGPUTextureFormat_ETC2RGB8A1UnormSrgb,
        Etc2Rgba8Unorm => WGPUTextureFormat_ETC2RGBA8Unorm, Etc2Rgba8UnormSrgb => WGPUTextureFormat_ETC2RGBA8UnormSrgb,
        EacR11Unorm => WGPUTextureFormat_EACR11Unorm, EacR11Snorm => WGPUTextureFormat_EACR11Snorm,
        EacRg11Unorm => WGPUTextureFormat_EACRG11Unorm, EacRg11Snorm => WGPUTextureFormat_EACRG11Snorm,
        Astc4x4Unorm => WGPUTextureFormat_ASTC4x4Unorm, Astc4x4UnormSrgb => WGPUTextureFormat_ASTC4x4UnormSrgb,
        Astc5x4Unorm => WGPUTextureFormat_ASTC5x4Unorm, Astc5x4UnormSrgb => WGPUTextureFormat_ASTC5x4UnormSrgb,
        Astc5x5Unorm => WGPUTextureFormat_ASTC5x5Unorm, Astc5x5UnormSrgb => WGPUTextureFormat_ASTC5x5UnormSrgb,
        Astc6x5Unorm => WGPUTextureFormat_ASTC6x5Unorm, Astc6x5UnormSrgb => WGPUTextureFormat_ASTC6x5UnormSrgb,
        Astc6x6Unorm => WGPUTextureFormat_ASTC6x6Unorm, Astc6x6UnormSrgb => WGPUTextureFormat_ASTC6x6UnormSrgb,
        Astc8x5Unorm => WGPUTextureFormat_ASTC8x5Unorm, Astc8x5UnormSrgb => WGPUTextureFormat_ASTC8x5UnormSrgb,
        Astc8x6Unorm => WGPUTextureFormat_ASTC8x6Unorm, Astc8x6UnormSrgb => WGPUTextureFormat_ASTC8x6UnormSrgb,
        Astc8x8Unorm => WGPUTextureFormat_ASTC8x8Unorm, Astc8x8UnormSrgb => WGPUTextureFormat_ASTC8x8UnormSrgb,
        Astc10x5Unorm => WGPUTextureFormat_ASTC10x5Unorm, Astc10x5UnormSrgb => WGPUTextureFormat_ASTC10x5UnormSrgb,
        Astc10x6Unorm => WGPUTextureFormat_ASTC10x6Unorm, Astc10x6UnormSrgb => WGPUTextureFormat_ASTC10x6UnormSrgb,
        Astc10x8Unorm => WGPUTextureFormat_ASTC10x8Unorm, Astc10x8UnormSrgb => WGPUTextureFormat_ASTC10x8UnormSrgb,
        Astc10x10Unorm => WGPUTextureFormat_ASTC10x10Unorm, Astc10x10UnormSrgb => WGPUTextureFormat_ASTC10x10UnormSrgb,
        Astc12x10Unorm => WGPUTextureFormat_ASTC12x10Unorm, Astc12x10UnormSrgb => WGPUTextureFormat_ASTC12x10UnormSrgb,
        Astc12x12Unorm => WGPUTextureFormat_ASTC12x12Unorm, Astc12x12UnormSrgb => WGPUTextureFormat_ASTC12x12UnormSrgb,
    }
}

table! {
    texture_aspect(TextureAspect) -> WGPUTextureAspect {
        All => WGPUTextureAspect_All, StencilOnly => WGPUTextureAspect_StencilOnly,
        DepthOnly => WGPUTextureAspect_DepthOnly,
    }
}

table! {
    texture_dimension(TextureDimension) -> WGPUTextureDimension {
        D1 => WGPUTextureDimension_1D, D2 => WGPUTextureDimension_2D, D3 => WGPUTextureDimension_3D,
    }
}

table! {
    view_dimension(ViewDimension) -> WGPUTextureViewDimension {
        D1 => WGPUTextureViewDimension_1D, D2 => WGPUTextureViewDimension_2D,
        D2Array => WGPUTextureViewDimension_2DArray, Cube => WGPUTextureViewDimension_Cube,
        CubeArray => WGPUTextureViewDimension_CubeArray, D3 => WGPUTextureViewDimension_3D,
    }
}

table! {
    address_mode(AddressMode) -> WGPUAddressMode {
        ClampToEdge => WGPUAddressMode_ClampToEdge, Repeat => WGPUAddressMode_Repeat,
        MirrorRepeat => WGPUAddressMode_MirrorRepeat,
    }
}

table! {
    filter_mode(FilterMode) -> WGPUFilterMode {
        Nearest => WGPUFilterMode_Nearest, Linear => WGPUFilterMode_Linear,
    }
}

table! {
    mipmap_filter_mode(FilterMode) -> WGPUMipmapFilterMode {
        Nearest => WGPUMipmapFilterMode_Nearest, Linear => WGPUMipmapFilterMode_Linear,
    }
}

table! {
    compare_function(CompareFunction) -> WGPUCompareFunction {
        Never => WGPUCompareFunction_Never, Less => WGPUCompareFunction_Less,
        Equal => WGPUCompareFunction_Equal, LessEqual => WGPUCompareFunction_LessEqual,
        Greater => WGPUCompareFunction_Greater, NotEqual => WGPUCompareFunction_NotEqual,
        GreaterEqual => WGPUCompareFunction_GreaterEqual, Always => WGPUCompareFunction_Always,
    }
}

table! {
    /// (shifted by one against `gpu`)
    buffer_binding_type(BufferBindingType) -> WGPUBufferBindingType {
        Uniform => WGPUBufferBindingType_Uniform, Storage => WGPUBufferBindingType_Storage,
        ReadOnlyStorage => WGPUBufferBindingType_ReadOnlyStorage,
    }
}

table! {
    /// (shifted by one against `gpu`)
    sample_type(SampleType) -> WGPUTextureSampleType {
        Float => WGPUTextureSampleType_Float, UnfilterableFloat => WGPUTextureSampleType_UnfilterableFloat,
        Depth => WGPUTextureSampleType_Depth, Sint => WGPUTextureSampleType_Sint,
        Uint => WGPUTextureSampleType_Uint,
    }
}

table! {
    /// (shifted by one against `gpu`)
    sampler_binding_type(SamplerBindingType) -> WGPUSamplerBindingType {
        Filtering => WGPUSamplerBindingType_Filtering, NonFiltering => WGPUSamplerBindingType_NonFiltering,
        Comparison => WGPUSamplerBindingType_Comparison,
    }
}

table! {
    /// (shifted by one against `gpu`)
    storage_texture_access(StorageTextureAccess) -> WGPUStorageTextureAccess {
        WriteOnly => WGPUStorageTextureAccess_WriteOnly, ReadOnly => WGPUStorageTextureAccess_ReadOnly,
        ReadWrite => WGPUStorageTextureAccess_ReadWrite,
    }
}

table! {
    vertex_format(VertexFormat) -> WGPUVertexFormat {
        Uint8 => WGPUVertexFormat_Uint8, Uint8x2 => WGPUVertexFormat_Uint8x2, Uint8x4 => WGPUVertexFormat_Uint8x4,
        Sint8 => WGPUVertexFormat_Sint8, Sint8x2 => WGPUVertexFormat_Sint8x2, Sint8x4 => WGPUVertexFormat_Sint8x4,
        Unorm8 => WGPUVertexFormat_Unorm8, Unorm8x2 => WGPUVertexFormat_Unorm8x2,
        Unorm8x4 => WGPUVertexFormat_Unorm8x4,
        Snorm8 => WGPUVertexFormat_Snorm8, Snorm8x2 => WGPUVertexFormat_Snorm8x2,
        Snorm8x4 => WGPUVertexFormat_Snorm8x4,
        Uint16 => WGPUVertexFormat_Uint16, Uint16x2 => WGPUVertexFormat_Uint16x2,
        Uint16x4 => WGPUVertexFormat_Uint16x4,
        Sint16 => WGPUVertexFormat_Sint16, Sint16x2 => WGPUVertexFormat_Sint16x2,
        Sint16x4 => WGPUVertexFormat_Sint16x4,
        Unorm16 => WGPUVertexFormat_Unorm16, Unorm16x2 => WGPUVertexFormat_Unorm16x2,
        Unorm16x4 => WGPUVertexFormat_Unorm16x4,
        Snorm16 => WGPUVertexFormat_Snorm16, Snorm16x2 => WGPUVertexFormat_Snorm16x2,
        Snorm16x4 => WGPUVertexFormat_Snorm16x4,
        Float16 => WGPUVertexFormat_Float16, Float16x2 => WGPUVertexFormat_Float16x2,
        Float16x4 => WGPUVertexFormat_Float16x4,
        Float32 => WGPUVertexFormat_Float32, Float32x2 => WGPUVertexFormat_Float32x2,
        Float32x3 => WGPUVertexFormat_Float32x3, Float32x4 => WGPUVertexFormat_Float32x4,
        Uint32 => WGPUVertexFormat_Uint32, Uint32x2 => WGPUVertexFormat_Uint32x2,
        Uint32x3 => WGPUVertexFormat_Uint32x3, Uint32x4 => WGPUVertexFormat_Uint32x4,
        Sint32 => WGPUVertexFormat_Sint32, Sint32x2 => WGPUVertexFormat_Sint32x2,
        Sint32x3 => WGPUVertexFormat_Sint32x3, Sint32x4 => WGPUVertexFormat_Sint32x4,
        Unorm10_10_10_2 => WGPUVertexFormat_Unorm10_10_10_2, Unorm8x4Bgra => WGPUVertexFormat_Unorm8x4BGRA,
    }
}

table! {
    primitive_topology(PrimitiveTopology) -> WGPUPrimitiveTopology {
        PointList => WGPUPrimitiveTopology_PointList, LineList => WGPUPrimitiveTopology_LineList,
        LineStrip => WGPUPrimitiveTopology_LineStrip, TriangleList => WGPUPrimitiveTopology_TriangleList,
        TriangleStrip => WGPUPrimitiveTopology_TriangleStrip,
    }
}

table! {
    index_format(IndexFormat) -> WGPUIndexFormat {
        Uint16 => WGPUIndexFormat_Uint16, Uint32 => WGPUIndexFormat_Uint32,
    }
}

table! {
    cull_mode(CullMode) -> WGPUCullMode {
        None => WGPUCullMode_None, Front => WGPUCullMode_Front, Back => WGPUCullMode_Back,
    }
}

table! {
    stencil_operation(StencilOperation) -> WGPUStencilOperation {
        Keep => WGPUStencilOperation_Keep, Zero => WGPUStencilOperation_Zero,
        Replace => WGPUStencilOperation_Replace, Invert => WGPUStencilOperation_Invert,
        IncrementClamp => WGPUStencilOperation_IncrementClamp,
        DecrementClamp => WGPUStencilOperation_DecrementClamp,
        IncrementWrap => WGPUStencilOperation_IncrementWrap,
        DecrementWrap => WGPUStencilOperation_DecrementWrap,
    }
}

table! {
    blend_factor(BlendFactor) -> WGPUBlendFactor {
        Zero => WGPUBlendFactor_Zero, One => WGPUBlendFactor_One, Src => WGPUBlendFactor_Src,
        OneMinusSrc => WGPUBlendFactor_OneMinusSrc, SrcAlpha => WGPUBlendFactor_SrcAlpha,
        OneMinusSrcAlpha => WGPUBlendFactor_OneMinusSrcAlpha, Dst => WGPUBlendFactor_Dst,
        OneMinusDst => WGPUBlendFactor_OneMinusDst, DstAlpha => WGPUBlendFactor_DstAlpha,
        OneMinusDstAlpha => WGPUBlendFactor_OneMinusDstAlpha,
        SrcAlphaSaturated => WGPUBlendFactor_SrcAlphaSaturated, Constant => WGPUBlendFactor_Constant,
        OneMinusConstant => WGPUBlendFactor_OneMinusConstant, Src1 => WGPUBlendFactor_Src1,
        OneMinusSrc1 => WGPUBlendFactor_OneMinusSrc1, Src1Alpha => WGPUBlendFactor_Src1Alpha,
        OneMinusSrc1Alpha => WGPUBlendFactor_OneMinusSrc1Alpha,
    }
}

table! {
    blend_operation(BlendOperation) -> WGPUBlendOperation {
        Add => WGPUBlendOperation_Add, Subtract => WGPUBlendOperation_Subtract,
        ReverseSubtract => WGPUBlendOperation_ReverseSubtract, Min => WGPUBlendOperation_Min,
        Max => WGPUBlendOperation_Max,
    }
}

table! {
    /// `WGPUFeatureName` of a feature.
    feature_name(Feature) -> WGPUFeatureName {
        CoreFeaturesAndLimits => WGPUFeatureName_CoreFeaturesAndLimits,
        DepthClipControl => WGPUFeatureName_DepthClipControl,
        Depth32FloatStencil8 => WGPUFeatureName_Depth32FloatStencil8,
        TextureCompressionBc => WGPUFeatureName_TextureCompressionBC,
        TextureCompressionBcSliced3d => WGPUFeatureName_TextureCompressionBCSliced3D,
        TextureCompressionEtc2 => WGPUFeatureName_TextureCompressionETC2,
        TextureCompressionAstc => WGPUFeatureName_TextureCompressionASTC,
        TextureCompressionAstcSliced3d => WGPUFeatureName_TextureCompressionASTCSliced3D,
        TimestampQuery => WGPUFeatureName_TimestampQuery,
        IndirectFirstInstance => WGPUFeatureName_IndirectFirstInstance,
        ShaderF16 => WGPUFeatureName_ShaderF16,
        Rg11b10UfloatRenderable => WGPUFeatureName_RG11B10UfloatRenderable,
        Bgra8UnormStorage => WGPUFeatureName_BGRA8UnormStorage,
        Float32Filterable => WGPUFeatureName_Float32Filterable,
        Float32Blendable => WGPUFeatureName_Float32Blendable,
        ClipDistances => WGPUFeatureName_ClipDistances,
        DualSourceBlending => WGPUFeatureName_DualSourceBlending,
        Subgroups => WGPUFeatureName_Subgroups,
        TextureFormatsTier1 => WGPUFeatureName_TextureFormatsTier1,
        TextureFormatsTier2 => WGPUFeatureName_TextureFormatsTier2,
        PrimitiveIndex => WGPUFeatureName_PrimitiveIndex,
    }
}

/// `WGPUBool` of a Rust bool.
pub fn bool32(b: bool) -> WGPUBool {
    b as WGPUBool
}

/// `WGPUOptionalBool` of a Rust bool.
pub fn optional_bool(b: bool) -> WGPUOptionalBool {
    if b {
        WGPUOptionalBool_True
    } else {
        WGPUOptionalBool_False
    }
}

/// `WGPUExtent3D`.
pub fn extent(e: Extent3d) -> WGPUExtent3D {
    WGPUExtent3D { width: e.width, height: e.height, depthOrArrayLayers: e.depth_or_array_layers }
}

/// `WGPUOrigin3D`.
pub fn origin(o: Origin3d) -> WGPUOrigin3D {
    WGPUOrigin3D { x: o.x, y: o.y, z: o.z }
}

/// `WGPUColor`.
pub fn color(c: [f64; 4]) -> WGPUColor {
    WGPUColor { r: c[0], g: c[1], b: c[2], a: c[3] }
}

/// A buffer size / range: `None` is the rest of the buffer (`WGPU_WHOLE_SIZE`).
pub fn whole_size(size: Option<u64>) -> u64 {
    size.unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tables must agree with the names of `gpu`'s discriminants where gpu claims the standard values.
    #[test]
    fn standard_values_agree() {
        for f in TextureFormat::ALL {
            assert_eq!(texture_format(*f) as u32, *f as u32, "{f:?}");
        }
        for f in Feature::ALL {
            assert_eq!(feature_name(*f) as u32, *f as u32, "{f:?}");
        }
        assert_eq!(blend_factor(BlendFactor::Constant) as u32, BlendFactor::Constant as u32);
        assert_eq!(vertex_format(VertexFormat::Unorm8x4Bgra) as u32, VertexFormat::Unorm8x4Bgra as u32);
        // The shifted ones.
        assert_eq!(buffer_binding_type(BufferBindingType::Uniform), BufferBindingType::Uniform as u32 + 1);
        assert_eq!(sample_type(SampleType::Float), SampleType::Float as u32 + 1);
        assert_eq!(sampler_binding_type(SamplerBindingType::Filtering), SamplerBindingType::Filtering as u32 + 1);
        assert_eq!(storage_texture_access(StorageTextureAccess::WriteOnly), StorageTextureAccess::WriteOnly as u32 + 1);
    }
}
