//! Per-WebGPU-format channel layout and capabilities (core WebGPU, per the spec's format tables).
//!
//! The converters use [`GpuDesc`] to read and write the texels of a format; [`crate::formats::FormatInfo`]
//! copies the capability fields.

use gpu::{Feature, TextureFormat};

/// How a shader samples a format (`GPUTextureSampleType`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SampleType {
    /// Filterable float.
    Float,
    /// Float that cannot be filtered (32-bit float and 16-bit normalized formats without the matching feature).
    UnfilterableFloat,
    /// Depth.
    Depth,
    /// Signed integer.
    Sint,
    /// Unsigned integer.
    Uint,
}

/// Storage texture access a format supports.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StorageAccess {
    /// Not usable as a storage texture.
    None,
    /// `write-only` storage.
    WriteOnly,
    /// `read-write` storage.
    ReadWrite,
}

/// The type of each stored channel of a format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Chan {
    /// 8-bit unsigned normalized.
    U8N,
    /// 8-bit signed normalized.
    S8N,
    /// 16-bit unsigned normalized.
    U16N,
    /// 16-bit signed normalized.
    S16N,
    /// IEEE half float.
    F16,
    /// IEEE float.
    F32,
    /// 8-bit unsigned integer.
    U8,
    /// 8-bit signed integer.
    S8,
    /// 16-bit unsigned integer.
    U16,
    /// 16-bit signed integer.
    S16,
    /// 32-bit unsigned integer.
    U32,
    /// 32-bit signed integer.
    S32,
    /// Stencil byte.
    St8,
}

/// Formats whose texel is one packed 32-bit word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Special {
    /// `rgb10a2unorm`.
    Rgb10A2Unorm,
    /// `rgb10a2uint`.
    Rgb10A2Uint,
    /// `rg11b10ufloat`.
    Rg11B10,
    /// `rgb9e5ufloat`.
    Rgb9E5,
}

/// The texel layout of a format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TexelLayout {
    /// `n` channels of one type, in memory order given by [`GpuDesc::order`].
    Chan(Chan),
    /// One packed 32-bit word.
    Special(Special),
}

/// The channel layout and core capabilities of a WebGPU format.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct GpuDesc {
    /// The format.
    pub format: TextureFormat,
    /// Bytes per texel (the float32 staging texel, 4, for depth formats without direct copy support).
    pub bytes: u32,
    /// Stored channels per texel (for [`TexelLayout::Chan`]).
    pub n: u8,
    /// Texel layout.
    pub layout: TexelLayout,
    /// Slot (0 = R / depth, 1 = G / stencil, 2 = B, 3 = A) of each stored channel; the first `n` entries count.
    pub order: [u8; 4],
    /// Usable as a render attachment.
    pub renderable: bool,
    /// Blendable as a render attachment.
    pub blendable: bool,
    /// Storage texture access.
    pub storage: StorageAccess,
    /// Sample type.
    pub sample_type: SampleType,
    /// Can be the source of a texture-to-buffer copy.
    pub copy_src: bool,
    /// Can be the destination of a buffer-to-texture copy.
    pub copy_dst: bool,
    /// Optional feature the format needs.
    pub feature: Option<Feature>,
}

const RGBA: [u8; 4] = [0, 1, 2, 3];

#[allow(clippy::too_many_arguments)]
const fn gd(
    format: TextureFormat,
    bytes: u32,
    n: u8,
    layout: TexelLayout,
    renderable: bool,
    blendable: bool,
    storage: StorageAccess,
    sample_type: SampleType,
) -> GpuDesc {
    GpuDesc {
        format,
        bytes,
        n,
        layout,
        order: RGBA,
        renderable,
        blendable,
        storage,
        sample_type,
        copy_src: true,
        copy_dst: true,
        feature: None,
    }
}

const fn ch(c: Chan) -> TexelLayout {
    TexelLayout::Chan(c)
}

/// The layout and capabilities of `f`, with the optional features it needs listed in [`GpuDesc::feature`].
///
/// Notes (as in the TS table): the 16-bit normalized formats exist only with `texture-formats-tier1`, which also
/// makes them renderable, blendable and write-only storage (the entries describe them with the feature
/// enabled); snorm8 formats are not renderable in core WebGPU; `rg11b10ufloat` is renderable only with
/// `rg11b10ufloat-renderable`; float32 formats are unfilterable and not blendable without
/// `float32-filterable` / `float32-blendable`.
pub fn gpu_desc(f: TextureFormat) -> GpuDesc {
    use Chan::*;
    use SampleType as S;
    use StorageAccess::{None as SNone, ReadWrite as RW, WriteOnly as WO};
    use TextureFormat as T;
    let t1 = Some(Feature::TextureFormatsTier1);
    match f {
        T::R8Unorm => gd(f, 1, 1, ch(U8N), true, true, SNone, S::Float),
        T::R8Snorm => gd(f, 1, 1, ch(S8N), false, false, SNone, S::Float),
        T::R8Uint => gd(f, 1, 1, ch(U8), true, false, SNone, S::Uint),
        T::R8Sint => gd(f, 1, 1, ch(S8), true, false, SNone, S::Sint),
        T::R16Unorm => GpuDesc { feature: t1, ..gd(f, 2, 1, ch(U16N), true, true, WO, S::UnfilterableFloat) },
        T::R16Snorm => GpuDesc { feature: t1, ..gd(f, 2, 1, ch(S16N), true, true, WO, S::UnfilterableFloat) },
        T::R16Uint => gd(f, 2, 1, ch(U16), true, false, SNone, S::Uint),
        T::R16Sint => gd(f, 2, 1, ch(S16), true, false, SNone, S::Sint),
        T::R16Float => gd(f, 2, 1, ch(F16), true, true, SNone, S::Float),
        T::Rg8Unorm => gd(f, 2, 2, ch(U8N), true, true, SNone, S::Float),
        T::Rg8Snorm => gd(f, 2, 2, ch(S8N), false, false, SNone, S::Float),
        T::Rg8Uint => gd(f, 2, 2, ch(U8), true, false, SNone, S::Uint),
        T::Rg8Sint => gd(f, 2, 2, ch(S8), true, false, SNone, S::Sint),
        T::R32Uint => gd(f, 4, 1, ch(U32), true, false, RW, S::Uint),
        T::R32Sint => gd(f, 4, 1, ch(S32), true, false, RW, S::Sint),
        T::R32Float => gd(f, 4, 1, ch(F32), true, false, RW, S::UnfilterableFloat),
        T::Rg16Unorm => GpuDesc { feature: t1, ..gd(f, 4, 2, ch(U16N), true, true, WO, S::UnfilterableFloat) },
        T::Rg16Snorm => GpuDesc { feature: t1, ..gd(f, 4, 2, ch(S16N), true, true, WO, S::UnfilterableFloat) },
        T::Rg16Uint => gd(f, 4, 2, ch(U16), true, false, SNone, S::Uint),
        T::Rg16Sint => gd(f, 4, 2, ch(S16), true, false, SNone, S::Sint),
        T::Rg16Float => gd(f, 4, 2, ch(F16), true, true, SNone, S::Float),
        T::Rgba8Unorm => gd(f, 4, 4, ch(U8N), true, true, WO, S::Float),
        T::Rgba8UnormSrgb => gd(f, 4, 4, ch(U8N), true, true, SNone, S::Float),
        T::Rgba8Snorm => gd(f, 4, 4, ch(S8N), false, false, WO, S::Float),
        T::Rgba8Uint => gd(f, 4, 4, ch(U8), true, false, WO, S::Uint),
        T::Rgba8Sint => gd(f, 4, 4, ch(S8), true, false, WO, S::Sint),
        T::Bgra8Unorm => GpuDesc { order: [2, 1, 0, 3], ..gd(f, 4, 4, ch(U8N), true, true, SNone, S::Float) },
        T::Bgra8UnormSrgb => GpuDesc { order: [2, 1, 0, 3], ..gd(f, 4, 4, ch(U8N), true, true, SNone, S::Float) },
        T::Rgb9e5Ufloat => gd(f, 4, 3, TexelLayout::Special(Special::Rgb9E5), false, false, SNone, S::Float),
        T::Rgb10a2Uint => gd(f, 4, 4, TexelLayout::Special(Special::Rgb10A2Uint), true, false, SNone, S::Uint),
        T::Rgb10a2Unorm => gd(f, 4, 4, TexelLayout::Special(Special::Rgb10A2Unorm), true, true, SNone, S::Float),
        T::Rg11b10Ufloat => GpuDesc { feature: Some(Feature::Rg11b10UfloatRenderable), ..gd(f, 4, 3, TexelLayout::Special(Special::Rg11B10), false, false, SNone, S::Float) },
        T::Rg32Uint => gd(f, 8, 2, ch(U32), true, false, WO, S::Uint),
        T::Rg32Sint => gd(f, 8, 2, ch(S32), true, false, WO, S::Sint),
        T::Rg32Float => gd(f, 8, 2, ch(F32), true, false, WO, S::UnfilterableFloat),
        T::Rgba16Unorm => GpuDesc { feature: t1, ..gd(f, 8, 4, ch(U16N), true, true, WO, S::UnfilterableFloat) },
        T::Rgba16Snorm => GpuDesc { feature: t1, ..gd(f, 8, 4, ch(S16N), true, true, WO, S::UnfilterableFloat) },
        T::Rgba16Uint => gd(f, 8, 4, ch(U16), true, false, WO, S::Uint),
        T::Rgba16Sint => gd(f, 8, 4, ch(S16), true, false, WO, S::Sint),
        T::Rgba16Float => gd(f, 8, 4, ch(F16), true, true, WO, S::Float),
        T::Rgba32Uint => gd(f, 16, 4, ch(U32), true, false, WO, S::Uint),
        T::Rgba32Sint => gd(f, 16, 4, ch(S32), true, false, WO, S::Sint),
        T::Rgba32Float => gd(f, 16, 4, ch(F32), true, false, WO, S::UnfilterableFloat),
        // depth / stencil: slot 0 = depth, slot 1 = stencil
        T::Stencil8 => GpuDesc { order: [1, 1, 2, 3], ..gd(f, 1, 1, ch(St8), true, false, SNone, S::Uint) },
        T::Depth16Unorm => gd(f, 2, 1, ch(U16N), true, false, SNone, S::Depth),
        T::Depth24Plus => GpuDesc { copy_src: false, copy_dst: false, ..gd(f, 4, 1, ch(F32), true, false, SNone, S::Depth) },
        T::Depth24PlusStencil8 => {
            GpuDesc { copy_src: false, copy_dst: false, ..gd(f, 4, 1, ch(F32), true, false, SNone, S::Depth) }
        }
        T::Depth32Float => GpuDesc { copy_dst: false, ..gd(f, 4, 1, ch(F32), true, false, SNone, S::Depth) },
        T::Depth32FloatStencil8 => GpuDesc {
            copy_dst: false,
            feature: Some(Feature::Depth32FloatStencil8),
            ..gd(f, 4, 1, ch(F32), true, false, SNone, S::Depth)
        },
        // Block-compressed formats: `bytes` is the block size; no channel layout (the converters reject them).
        _ => {
            let feature = if f.as_str().starts_with("bc") {
                Feature::TextureCompressionBc
            } else if f.as_str().starts_with("astc") {
                Feature::TextureCompressionAstc
            } else {
                Feature::TextureCompressionEtc2
            };
            GpuDesc { feature: Some(feature), ..gd(f, f.bytes_per_texel(), 0, ch(U8), false, false, SNone, S::Float) }
        }
    }
}
