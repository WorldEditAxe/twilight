//! The GL internal format -> WebGPU format table.

use std::collections::HashMap;
use std::sync::LazyLock;

use gpu::{Feature, TextureFormat};

use super::gpu_desc::{gpu_desc, SampleType, StorageAccess};
use crate::enums::*;
use crate::types::GLenum;

/// The numeric interpretation of a GL internal format's components.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ComponentKind {
    /// Unsigned normalized.
    Unorm,
    /// Signed normalized.
    Snorm,
    /// Floating point (and depth).
    Float,
    /// Unsigned integer (and stencil).
    Uint,
    /// Signed integer.
    Sint,
}

/// Compatibility profile ALPHA / LUMINANCE / LUMINANCE_ALPHA / INTENSITY formats, stored in a plain format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Legacy {
    /// The GL base format (`GL_ALPHA`, `GL_LUMINANCE`, `GL_LUMINANCE_ALPHA`, `GL_INTENSITY`).
    pub base: GLenum,
    /// `source[c]` is the RGBA slot (4: constant 0, 5: constant 1) stored in channel `c` on upload.
    pub source: &'static [u8],
    /// `swizzle[i]` is the stored channel (4: constant 0, 5: constant 1) sampled as component `i`.
    pub swizzle: &'static [u8],
}

/// Block-compressed format description (see the `compressed` module for the entries).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CompressedInfo {
    /// Block width in texels.
    pub block_width: u32,
    /// Block height in texels.
    pub block_height: u32,
    /// Bytes per block.
    pub block_bytes: u32,
    /// The GPU holds CPU-decoded texels instead of blocks.
    pub emulated: bool,
    /// The WebGPU feature the compressed GPU format needs (`None`: always decoded on the CPU, FXT1).
    pub feature: Option<Feature>,
}

/// Everything the engine needs to know about a GL internal format.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FormatInfo {
    /// The GL sized internal format enum.
    pub internal: GLenum,
    /// The WebGPU format that stores it.
    pub gpu: TextureFormat,
    /// The GL base format (`GL_RGBA`, `GL_DEPTH_STENCIL`, ...).
    pub base: GLenum,
    /// Number of GL components (1-4; 2 for depth-stencil).
    pub components: u8,
    /// Numeric interpretation.
    pub kind: ComponentKind,
    /// sRGB-encoded.
    pub srgb: bool,
    /// Has a depth aspect.
    pub depth: bool,
    /// Has a stencil aspect.
    pub stencil: bool,
    /// Bytes per texel of `gpu` (for depth formats without direct copy support: the float32 staging texel, 4).
    pub bytes_per_texel: u32,
    /// The optional feature the GPU format needs, if any.
    pub required_feature: Option<Feature>,
    /// How shaders sample the format.
    pub sample_type: SampleType,
    /// Usable as a render attachment in WebGPU.
    pub renderable: bool,
    /// Blendable as a render attachment.
    pub blendable: bool,
    /// Storage texture access.
    pub storage_access: StorageAccess,
    /// Buffer-to-texture copies can write the texture.
    pub copy_dst: bool,
    /// Texture-to-buffer copies can read the texture.
    pub copy_src: bool,
    /// Compatibility profile legacy format data.
    pub legacy: Option<Legacy>,
    /// Block compression data (`None` for uncompressed formats).
    pub compressed: Option<CompressedInfo>,
}

pub(crate) struct Entry {
    pub info: FormatInfo,
    /// The default client `(format, type)` of the format.
    pub transfer: (GLenum, GLenum),
    /// Used when the GPU format's feature is not available.
    pub fallback: Option<FormatInfo>,
}

pub(crate) struct Table {
    pub entries: Vec<Entry>,
    pub index: gpu::FxHashMap<GLenum, usize>,
}

pub(crate) static TABLE: LazyLock<Table> = LazyLock::new(build);

fn make(internal: GLenum, gpu: TextureFormat, base: GLenum, components: u8, kind: ComponentKind, srgb: bool) -> FormatInfo {
    let g = gpu_desc(gpu);
    FormatInfo {
        internal,
        gpu,
        base,
        components,
        kind,
        srgb,
        depth: base == GL_DEPTH_COMPONENT || base == GL_DEPTH_STENCIL,
        stencil: base == GL_STENCIL_INDEX || base == GL_DEPTH_STENCIL,
        bytes_per_texel: g.bytes,
        required_feature: g.feature,
        sample_type: g.sample_type,
        renderable: g.renderable,
        blendable: g.blendable,
        storage_access: g.storage,
        copy_dst: g.copy_dst,
        copy_src: g.copy_src,
        legacy: None,
        compressed: None,
    }
}

struct Builder {
    t: Table,
}

impl Builder {
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        internal: GLenum,
        gpu: TextureFormat,
        base: GLenum,
        components: u8,
        kind: ComponentKind,
        transfer: (GLenum, GLenum),
        srgb: bool,
        fallback: Option<TextureFormat>,
    ) {
        let info = make(internal, gpu, base, components, kind, srgb);
        let fallback = fallback.map(|f| make(internal, f, base, components, kind, srgb));
        self.t.index.insert(internal, self.t.entries.len());
        self.t.entries.push(Entry { info, transfer, fallback });
    }

    fn push(&mut self, e: Entry) {
        self.t.index.insert(e.info.internal, self.t.entries.len());
        self.t.entries.push(e);
    }

    fn plain(&mut self, internal: GLenum, gpu: TextureFormat, base: GLenum, n: u8, kind: ComponentKind, transfer: (GLenum, GLenum)) {
        self.add(internal, gpu, base, n, kind, transfer, false, None);
    }

    fn srgb(&mut self, internal: GLenum, base: GLenum, n: u8, transfer: (GLenum, GLenum)) {
        self.add(internal, TextureFormat::Rgba8UnormSrgb, base, n, ComponentKind::Unorm, transfer, true, None);
    }

    #[allow(clippy::too_many_arguments)]
    fn with_fallback(
        &mut self,
        internal: GLenum,
        gpu: TextureFormat,
        base: GLenum,
        n: u8,
        kind: ComponentKind,
        transfer: (GLenum, GLenum),
        fallback: TextureFormat,
    ) {
        self.add(internal, gpu, base, n, kind, transfer, false, Some(fallback));
    }
}

fn build() -> Table {
    use ComponentKind::*;
    use TextureFormat as T;
    let (r, rg, rgb, rgba) = (GL_RED, GL_RG, GL_RGB, GL_RGBA);
    let (ri, rgi, rgbi, rgbai) = (GL_RED_INTEGER, GL_RG_INTEGER, GL_RGB_INTEGER, GL_RGBA_INTEGER);
    let (ub, b, us, s, ui, i, hf, f) = (
        GL_UNSIGNED_BYTE,
        GL_BYTE,
        GL_UNSIGNED_SHORT,
        GL_SHORT,
        GL_UNSIGNED_INT,
        GL_INT,
        GL_HALF_FLOAT,
        GL_FLOAT,
    );
    let mut t = Builder { t: Table { entries: Vec::with_capacity(160), index: Default::default() } };

    // normalized 8 bit
    t.plain(GL_R8, T::R8Unorm, r, 1, Unorm, (r, ub));
    t.plain(GL_R8_SNORM, T::R8Snorm, r, 1, Snorm, (r, b));
    t.plain(GL_RG8, T::Rg8Unorm, rg, 2, Unorm, (rg, ub));
    t.plain(GL_RG8_SNORM, T::Rg8Snorm, rg, 2, Snorm, (rg, b));
    t.plain(GL_RGB8, T::Rgba8Unorm, rgb, 3, Unorm, (rgb, ub));
    t.plain(GL_RGB8_SNORM, T::Rgba8Snorm, rgb, 3, Snorm, (rgb, b));
    t.plain(GL_RGBA8, T::Rgba8Unorm, rgba, 4, Unorm, (rgba, ub));
    t.plain(GL_RGBA8_SNORM, T::Rgba8Snorm, rgba, 4, Snorm, (rgba, b));
    t.srgb(GL_SRGB8, rgb, 3, (rgb, ub));
    t.srgb(GL_SRGB8_ALPHA8, rgba, 4, (rgba, ub));
    // EXT_texture_sRGB_R8 / _RG8 (WebGPU has no one- / two-channel sRGB formats: RGBA8 sRGB storage).
    t.srgb(GL_SR8_EXT, r, 1, (r, ub));
    t.srgb(0x8FBE /* GL_SRG8_EXT */, rg, 2, (rg, ub));
    // low precision formats stored with 8 bits per channel (GL allows more precision)
    for e in [GL_R3_G3_B2, GL_RGB4, GL_RGB5, GL_RGB565] {
        t.plain(e, T::Rgba8Unorm, rgb, 3, Unorm, (rgb, ub));
    }
    for e in [GL_RGBA2, GL_RGBA4, GL_RGB5_A1] {
        t.plain(e, T::Rgba8Unorm, rgba, 4, Unorm, (rgba, ub));
    }
    // normalized 16 bit: need 'texture-formats-tier1'; fallback to half float (loses precision: 11-bit mantissa)
    t.with_fallback(GL_R16, T::R16Unorm, r, 1, Unorm, (r, us), T::R32Float);
    t.with_fallback(GL_R16_SNORM, T::R16Snorm, r, 1, Snorm, (r, s), T::R32Float);
    t.with_fallback(GL_RG16, T::Rg16Unorm, rg, 2, Unorm, (rg, us), T::Rg32Float);
    t.with_fallback(GL_RG16_SNORM, T::Rg16Snorm, rg, 2, Snorm, (rg, s), T::Rg32Float);
    t.with_fallback(GL_RGB16, T::Rgba16Unorm, rgb, 3, Unorm, (rgb, us), T::Rgba32Float);
    t.with_fallback(GL_RGB16_SNORM, T::Rgba16Snorm, rgb, 3, Snorm, (rgb, s), T::Rgba32Float);
    t.with_fallback(GL_RGBA16, T::Rgba16Unorm, rgba, 4, Unorm, (rgba, us), T::Rgba32Float);
    t.with_fallback(GL_RGBA16_SNORM, T::Rgba16Snorm, rgba, 4, Snorm, (rgba, s), T::Rgba32Float);
    // 10 bit normalized: RGB10_A2 storage, exactly 10 unsigned normalized bits (GL 4.6 8.5.1: a required texture format
    // allocates at least its sizes and exactly its component type): writes, blending included, are clamped to [0, 1]
    // and quantized like any unorm attachment (a float storage would keep unclamped blend results, GL 4.6 17.3.6).
    t.plain(GL_RGB10, T::Rgb10a2Unorm, rgb, 3, Unorm, (rgb, us));
    // 12 bit normalized: 16-bit unorm with 'texture-formats-tier1'; else half float (values clamped to [0,1] on upload
    // and on fragment output, but not after hardware blending; 11-bit mantissa).
    t.with_fallback(GL_RGB12, T::Rgba16Unorm, rgb, 3, Unorm, (rgb, us), T::Rgba16Float);
    t.with_fallback(GL_RGBA12, T::Rgba16Unorm, rgba, 4, Unorm, (rgba, us), T::Rgba16Float);
    t.plain(GL_RGB10_A2, T::Rgb10a2Unorm, rgba, 4, Unorm, (rgba, GL_UNSIGNED_INT_2_10_10_10_REV));
    t.plain(GL_RGB10_A2UI, T::Rgb10a2Uint, rgba, 4, Uint, (rgbai, GL_UNSIGNED_INT_2_10_10_10_REV));
    // float
    t.plain(GL_R16F, T::R16Float, r, 1, Float, (r, hf));
    t.plain(GL_RG16F, T::Rg16Float, rg, 2, Float, (rg, hf));
    t.plain(GL_RGB16F, T::Rgba16Float, rgb, 3, Float, (rgb, hf));
    t.plain(GL_RGBA16F, T::Rgba16Float, rgba, 4, Float, (rgba, hf));
    t.plain(GL_R32F, T::R32Float, r, 1, Float, (r, f));
    t.plain(GL_RG32F, T::Rg32Float, rg, 2, Float, (rg, f));
    t.plain(GL_RGB32F, T::Rgba32Float, rgb, 3, Float, (rgb, f));
    t.plain(GL_RGBA32F, T::Rgba32Float, rgba, 4, Float, (rgba, f));
    // GL requires it color-renderable: without 'rg11b10ufloat-renderable' it is drawn to through a stand-in (see `lookup::packed_render_target`).
    t.plain(GL_R11F_G11F_B10F, T::Rg11b10Ufloat, rgb, 3, Float, (rgb, GL_UNSIGNED_INT_10F_11F_11F_REV));
    t.plain(GL_RGB9_E5, T::Rgb9e5Ufloat, rgb, 3, Float, (rgb, GL_UNSIGNED_INT_5_9_9_9_REV));
    // integer: (internal, gpu, base, components, kind, type)
    let ints: [(GLenum, TextureFormat, GLenum, u8, ComponentKind, GLenum); 24] = [
        (GL_R8I, T::R8Sint, r, 1, Sint, b),
        (GL_R8UI, T::R8Uint, r, 1, Uint, ub),
        (GL_R16I, T::R16Sint, r, 1, Sint, s),
        (GL_R16UI, T::R16Uint, r, 1, Uint, us),
        (GL_R32I, T::R32Sint, r, 1, Sint, i),
        (GL_R32UI, T::R32Uint, r, 1, Uint, ui),
        (GL_RG8I, T::Rg8Sint, rg, 2, Sint, b),
        (GL_RG8UI, T::Rg8Uint, rg, 2, Uint, ub),
        (GL_RG16I, T::Rg16Sint, rg, 2, Sint, s),
        (GL_RG16UI, T::Rg16Uint, rg, 2, Uint, us),
        (GL_RG32I, T::Rg32Sint, rg, 2, Sint, i),
        (GL_RG32UI, T::Rg32Uint, rg, 2, Uint, ui),
        (GL_RGB8I, T::Rgba8Sint, rgb, 3, Sint, b),
        (GL_RGB8UI, T::Rgba8Uint, rgb, 3, Uint, ub),
        (GL_RGB16I, T::Rgba16Sint, rgb, 3, Sint, s),
        (GL_RGB16UI, T::Rgba16Uint, rgb, 3, Uint, us),
        (GL_RGB32I, T::Rgba32Sint, rgb, 3, Sint, i),
        (GL_RGB32UI, T::Rgba32Uint, rgb, 3, Uint, ui),
        (GL_RGBA8I, T::Rgba8Sint, rgba, 4, Sint, b),
        (GL_RGBA8UI, T::Rgba8Uint, rgba, 4, Uint, ub),
        (GL_RGBA16I, T::Rgba16Sint, rgba, 4, Sint, s),
        (GL_RGBA16UI, T::Rgba16Uint, rgba, 4, Uint, us),
        (GL_RGBA32I, T::Rgba32Sint, rgba, 4, Sint, i),
        (GL_RGBA32UI, T::Rgba32Uint, rgba, 4, Uint, ui),
    ];
    for (ifmt, gpu, base, n, kind, ty) in ints {
        let fmt = match base {
            GL_RED => ri,
            GL_RG => rgi,
            GL_RGB => rgbi,
            _ => rgbai,
        };
        t.plain(ifmt, gpu, base, n, kind, (fmt, ty));
    }
    // depth / stencil
    let (dc, ds, si) = (GL_DEPTH_COMPONENT, GL_DEPTH_STENCIL, GL_STENCIL_INDEX);
    t.plain(GL_DEPTH_COMPONENT16, T::Depth16Unorm, dc, 1, Float, (dc, us));
    t.plain(GL_DEPTH_COMPONENT24, T::Depth24Plus, dc, 1, Float, (dc, ui));
    t.plain(GL_DEPTH_COMPONENT32, T::Depth32Float, dc, 1, Float, (dc, ui));
    t.plain(GL_DEPTH_COMPONENT32F, T::Depth32Float, dc, 1, Float, (dc, f));
    t.plain(GL_DEPTH24_STENCIL8, T::Depth24PlusStencil8, ds, 2, Float, (ds, GL_UNSIGNED_INT_24_8));
    // without 'depth32float-stencil8' the fallback loses float depth range (values clamped to [0,1])
    t.with_fallback(
        GL_DEPTH32F_STENCIL8,
        T::Depth32FloatStencil8,
        ds,
        2,
        Float,
        (ds, GL_FLOAT_32_UNSIGNED_INT_24_8_REV),
        T::Depth24PlusStencil8,
    );
    for e in [GL_STENCIL_INDEX1, GL_STENCIL_INDEX4, GL_STENCIL_INDEX8, GL_STENCIL_INDEX16] {
        t.plain(e, T::Stencil8, si, 1, Uint, (si, ub));
    }
    for e in super::compressed::entries() {
        t.push(e);
    }
    t.t
}

/// The table entry of an internal format (preferred GPU format, no feature fallback).
pub(crate) fn entry(internal: GLenum) -> Option<&'static Entry> {
    TABLE.index.get(&internal).map(|&i| &TABLE.entries[i])
}

/// The preferred format info of a sized internal format, ignoring device features: check
/// [`FormatInfo::required_feature`], or use [`super::format_info`] for the feature-aware variant.
pub fn base_format_info(internal: GLenum) -> Option<&'static FormatInfo> {
    entry(internal).map(|e| &e.info)
}

/// Every internal format of the table, in table order.
pub fn known_internal_formats() -> Vec<GLenum> {
    TABLE.entries.iter().map(|e| e.info.internal).collect()
}

/// The `*_INTEGER` client formats (and the legacy `ALPHA_INTEGER` / `LUMINANCE*_INTEGER_EXT`).
pub const INTEGER_FORMATS: [GLenum; 11] = [
    GL_RED_INTEGER,
    GL_GREEN_INTEGER,
    GL_BLUE_INTEGER,
    GL_RG_INTEGER,
    GL_RGB_INTEGER,
    GL_BGR_INTEGER,
    GL_RGBA_INTEGER,
    GL_BGRA_INTEGER,
    0x8D97,
    0x8D9C,
    0x8D9D,
];

/// The unsized signed normalized base formats (GL 4.6 table 8.11: `RED_SNORM` ... `RGBA_SNORM`) and the sized
/// format used for each.
pub const UNSIZED_SNORM: [(GLenum, GLenum); 4] =
    [(0x8F90, GL_R8_SNORM), (0x8F91, GL_RG8_SNORM), (0x8F92, GL_RGB8_SNORM), (0x8F93, GL_RGBA8_SNORM)];

/// The sized format of an unsized signed normalized base format, if `f` is one.
pub fn unsized_snorm(f: GLenum) -> Option<GLenum> {
    UNSIZED_SNORM.iter().find(|(u, _)| *u == f).map(|(_, s)| *s)
}
