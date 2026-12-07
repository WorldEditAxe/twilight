//! GL formats: the internal format table (GL internal format -> WebGPU format and properties), client pixel
//! formats and types under the pixel store state, and the conversions of uploads and readbacks.
//!
//! A pure module: no `Context`, no GPU calls. Units: dimensions are texels, sizes and offsets are bytes.
//!
//! - [`FormatInfo`] / [`format_info`] / [`base_format_info`]: the table (uncompressed color, depth and stencil
//!   formats and the block-compressed formats, [`FormatInfo::compressed`]).
//! - compressed formats: [`compressed_image_size`], the CPU decoders / online encoders ([`decode_compressed_cpu`],
//!   [`encode_compressed`], [`decode_emulated_blocks`]) and the format kinds ([`is_etc`], [`is_astc`], [`is_fxt1`]).
//! - lookups: [`resolve_internal_format`], [`default_transfer_format`], [`gl_renderable`],
//!   [`multisample_counts`], [`view_class`], [`copy_image_compatible`].
//! - client formats: [`client_desc`], [`format_type_error`], [`client_pixel_size`] and, under a pixel store,
//!   the layout functions (`client_image_size`, `client_image_segments`, bitmaps).
//! - conversions: `convert_upload`, `extract_stencil_upload`, `convert_readback` and the float helpers.
//! - legacy (compatibility profile) formats: [`legacy_format_info`] and friends.
//!
//! The functions taking a pixel store are `pub(crate)` because `PixelStore` is crate-private.

mod astc;
mod bc;
pub mod bptc;
mod client;
mod compressed;
mod compressed_cpu;
mod convert;
mod etc;
mod fxt1;
mod gpu_desc;
// The compatibility pixel path (glBitmap, pixel maps, color index images) consumes the bitmap and row decoding helpers
// of `layout` / `rows`; until it lands only the tests do.
#[allow(dead_code)]
mod layout;
mod legacy;
mod lookup;
mod packed;
#[allow(dead_code)]
mod rows;
mod table;
mod view_class;

#[cfg(test)]
mod tests;

pub use compressed::{astc_block_index, compressed_image_size, is_astc, is_etc, is_fxt1, is_supported, ASTC_BLOCK_SIZES};
pub use compressed_cpu::{
    decode_compressed_cpu, decode_emulated_blocks, decode_rgtc, decoded_format_info, emulated_plain_info, encode_compressed, is_bc_rgba,
    is_rgtc,
};
pub use client::{
    client_datum_size, client_desc, client_pixel_size, format_type_error, is_integer_client_format, is_known_internal_format,
    is_legacy_client_format, ClientDesc, ClientKind, PackedSpecial,
};
pub use gpu_desc::{gpu_desc, Chan, GpuDesc, SampleType, Special, StorageAccess, TexelLayout};
pub use legacy::{is_legacy_internal_format, legacy_buffer_format_info, legacy_format_info, resolve_legacy_internal_format};
pub use lookup::{
    default_transfer_format, format_info, gl_renderable, held_norm, multisampled_info, norm16_held, packed_render_target, has_format_info, multisample_counts, native_multisample,
    resolve_internal_format,
};
pub use packed::{decode_ufloat, f16_to_f32, f32_to_f16, pack_r11g11b10f, pack_rgb9e5, unpack_r11g11b10f, unpack_rgb9e5};
pub use table::{
    base_format_info, known_internal_formats, unsized_snorm, CompressedInfo, ComponentKind, FormatInfo, Legacy, INTEGER_FORMATS,
    UNSIZED_SNORM,
};
pub use view_class::{copy_image_compatible, view_class};

pub(crate) use convert::{convert_readback, convert_upload, extract_stencil_upload};
pub(crate) use layout::{client_image_segments, client_image_size, compute_layout, Layout};
// (The compatibility pixel path: pixel transfer, polygon stipple, color index reads.)
pub(crate) use layout::{pack_bitmap, unpack_bitmap};
pub(crate) use rows::decode_client_image;
// (Used by the tests; the DrawPixels / Bitmap port will use them.)
#[cfg(test)]
pub(crate) use layout::bitmap_image_size;
pub(crate) use rows::decode_client_pixels;

use crate::types::GLenum;

/// A conversion failure. These are engine bugs or missing validation by the caller (the GL entry points check
/// formats, types, sizes and buffer extents first), never GL errors by themselves.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FormatError {
    /// The client `(format, type)` pair is invalid.
    InvalidCombination {
        /// Client format.
        format: GLenum,
        /// Client type.
        type_: GLenum,
    },
    /// The client format cannot be converted to / from the internal format.
    Incompatible {
        /// Client format.
        format: GLenum,
        /// Client type.
        type_: GLenum,
        /// Internal format.
        internal: GLenum,
        /// What does not match.
        why: &'static str,
    },
    /// Pixel conversion is not supported for block-compressed formats.
    Compressed {
        /// Internal format.
        internal: GLenum,
    },
    /// The client data of an upload is shorter than the transfer needs.
    ClientDataTooSmall {
        /// Bytes needed.
        needed: u64,
        /// Bytes given.
        have: u64,
    },
    /// The client destination of a readback is shorter than the transfer needs.
    ClientBufferTooSmall {
        /// Bytes needed.
        needed: u64,
        /// Bytes given.
        have: u64,
    },
    /// The GPU texel data of a readback is too short.
    TexelDataTooSmall,
    /// Reading the stencil of a depth-stencil format needs the separate stencil bytes.
    StencilRequired,
    /// The client format / type carries no stencil.
    NoStencil {
        /// Client format.
        format: GLenum,
        /// Client type.
        type_: GLenum,
    },
    /// A size overflowed.
    TooLarge,
}

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FormatError::InvalidCombination { format, type_ } => {
                write!(f, "invalid client format/type combination 0x{format:X} / 0x{type_:X}")
            }
            FormatError::Incompatible { format, type_, internal, why } => write!(
                f,
                "incompatible format 0x{format:X} / type 0x{type_:X} with internal format 0x{internal:X}: {why}"
            ),
            FormatError::Compressed { internal } => {
                write!(f, "pixel conversion is not supported for compressed internal format 0x{internal:X}")
            }
            FormatError::ClientDataTooSmall { needed, have } => {
                write!(f, "client pixel data too small: need {needed} bytes, have {have}")
            }
            FormatError::ClientBufferTooSmall { needed, have } => {
                write!(f, "client buffer too small: need {needed} bytes, have {have}")
            }
            FormatError::TexelDataTooSmall => write!(f, "texel data too small"),
            FormatError::StencilRequired => {
                write!(f, "stencil data required for reading the stencil of a depth-stencil format")
            }
            FormatError::NoStencil { format, type_ } => {
                write!(f, "client format/type 0x{format:X} / 0x{type_:X} has no stencil")
            }
            FormatError::TooLarge => write!(f, "image size overflow"),
        }
    }
}

impl std::error::Error for FormatError {}
