//! Upload / readback conversion between client pixel data and WebGPU texels (fast paths and the generic path).
//!
//! Conventions of the converters:
//! - Client memory is in host byte order (little-endian on every target we build for); `swap_bytes` reverses
//!   each element.
//! - Depth formats WebGPU cannot copy into directly (`depth24plus`, `depth24plus-stencil8`, `depth32float`,
//!   `depth32float-stencil8`) use float32 depth "staging" texels: [`convert_upload`] emits one float32 per
//!   texel (depth only) and [`convert_readback`] expects one float32 per texel as its source. The stencil part
//!   of a combined depth-stencil upload comes from [`extract_stencil_upload`]; for a readback it is passed
//!   separately as tight 1 byte per texel.
//! - sRGB formats store the bytes as given (GL does not convert on upload).

use std::borrow::Cow;

use gpu::TextureFormat as T;

use super::client::{client_desc, ClientDesc, ClientKind};
use super::gpu_desc::{gpu_desc, GpuDesc, TexelLayout};
use super::layout::compute_layout;
use super::rows::{
    client_le, decode_gpu_row, encode_gpu_row, legacy_readback, mask_base, pack_client_row, remap_slots, unpack_client_row,
};
use super::table::{ComponentKind, FormatInfo};
use super::FormatError;
use crate::enums::*;
use crate::state::PixelStore;
use crate::types::GLenum;

/// Client layouts identical to the GPU layout of the listed formats.
const IDENTITY: &[(GLenum, GLenum, &[T])] = &[
    (GL_RED, GL_UNSIGNED_BYTE, &[T::R8Unorm]),
    (GL_RG, GL_UNSIGNED_BYTE, &[T::Rg8Unorm]),
    (GL_RGBA, GL_UNSIGNED_BYTE, &[T::Rgba8Unorm, T::Rgba8UnormSrgb]),
    (GL_RGBA, GL_UNSIGNED_INT_8_8_8_8_REV, &[T::Rgba8Unorm, T::Rgba8UnormSrgb]),
    (GL_BGRA, GL_UNSIGNED_BYTE, &[T::Bgra8Unorm, T::Bgra8UnormSrgb]),
    (GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, &[T::Bgra8Unorm, T::Bgra8UnormSrgb]),
    (GL_RED, GL_BYTE, &[T::R8Snorm]),
    (GL_RG, GL_BYTE, &[T::Rg8Snorm]),
    (GL_RGBA, GL_BYTE, &[T::Rgba8Snorm]),
    (GL_RED_INTEGER, GL_UNSIGNED_BYTE, &[T::R8Uint]),
    (GL_RG_INTEGER, GL_UNSIGNED_BYTE, &[T::Rg8Uint]),
    (GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, &[T::Rgba8Uint]),
    (GL_RED_INTEGER, GL_BYTE, &[T::R8Sint]),
    (GL_RG_INTEGER, GL_BYTE, &[T::Rg8Sint]),
    (GL_RGBA_INTEGER, GL_BYTE, &[T::Rgba8Sint]),
    (GL_RED, GL_UNSIGNED_SHORT, &[T::R16Unorm]),
    (GL_RG, GL_UNSIGNED_SHORT, &[T::Rg16Unorm]),
    (GL_RGBA, GL_UNSIGNED_SHORT, &[T::Rgba16Unorm]),
    (GL_RED, GL_SHORT, &[T::R16Snorm]),
    (GL_RG, GL_SHORT, &[T::Rg16Snorm]),
    (GL_RGBA, GL_SHORT, &[T::Rgba16Snorm]),
    (GL_RED_INTEGER, GL_UNSIGNED_SHORT, &[T::R16Uint]),
    (GL_RG_INTEGER, GL_UNSIGNED_SHORT, &[T::Rg16Uint]),
    (GL_RGBA_INTEGER, GL_UNSIGNED_SHORT, &[T::Rgba16Uint]),
    (GL_RED_INTEGER, GL_SHORT, &[T::R16Sint]),
    (GL_RG_INTEGER, GL_SHORT, &[T::Rg16Sint]),
    (GL_RGBA_INTEGER, GL_SHORT, &[T::Rgba16Sint]),
    (GL_RED, GL_HALF_FLOAT, &[T::R16Float]),
    (GL_RG, GL_HALF_FLOAT, &[T::Rg16Float]),
    (GL_RGBA, GL_HALF_FLOAT, &[T::Rgba16Float]),
    (GL_RED, GL_FLOAT, &[T::R32Float]),
    (GL_RG, GL_FLOAT, &[T::Rg32Float]),
    (GL_RGBA, GL_FLOAT, &[T::Rgba32Float]),
    (GL_RED_INTEGER, GL_UNSIGNED_INT, &[T::R32Uint]),
    (GL_RG_INTEGER, GL_UNSIGNED_INT, &[T::Rg32Uint]),
    (GL_RGBA_INTEGER, GL_UNSIGNED_INT, &[T::Rgba32Uint]),
    (GL_RED_INTEGER, GL_INT, &[T::R32Sint]),
    (GL_RG_INTEGER, GL_INT, &[T::Rg32Sint]),
    (GL_RGBA_INTEGER, GL_INT, &[T::Rgba32Sint]),
    (GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, &[T::Rgb10a2Unorm]),
    (GL_RGBA_INTEGER, GL_UNSIGNED_INT_2_10_10_10_REV, &[T::Rgb10a2Uint]),
    (GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, &[T::Rg11b10Ufloat]),
    (GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, &[T::Rgb9e5Ufloat]),
    (GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, &[T::Depth16Unorm]),
    (GL_DEPTH_COMPONENT, GL_FLOAT, &[T::Depth32Float, T::Depth24Plus, T::Depth24PlusStencil8, T::Depth32FloatStencil8]),
    (GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &[T::Stencil8]),
];

/// True when the depth is a real float32 depth (not clamped to [0, 1] by a fixed-point or fallback format).
fn is_float_depth(info: &FormatInfo) -> bool {
    info.internal == GL_DEPTH_COMPONENT32F || (info.internal == GL_DEPTH32F_STENCIL8 && info.gpu == T::Depth32FloatStencil8)
}

fn is_identity(d: &ClientDesc, info: &FormatInfo, g: &GpuDesc, store: &PixelStore, upload: bool) -> bool {
    if !cfg!(target_endian = "little") || (store.swap_bytes && d.elem_size > 1) {
        return false;
    }
    let ok = IDENTITY.iter().any(|(f, t, gs)| *f == d.format && *t == d.type_ && gs.contains(&info.gpu));
    if !ok {
        return false;
    }
    // (Normalized components held in floats: an upload clamps them and rounds them to the format's steps.)
    if upload && super::lookup::norm16_held(info).is_some() {
        return false;
    }
    match d.kind {
        ClientKind::Color => info.components == g.n || (matches!(g.layout, TexelLayout::Special(_)) && info.components == 4),
        ClientKind::Depth if upload && d.type_ == GL_FLOAT => is_float_depth(info),
        _ => true,
    }
}

fn check_compat(d: &ClientDesc, info: &FormatInfo, upload: bool) -> Result<(), FormatError> {
    let bad = |why: &'static str| FormatError::Incompatible { format: d.format, type_: d.type_, internal: info.internal, why };
    if info.compressed.is_some() {
        return Err(FormatError::Compressed { internal: info.internal });
    }
    if info.depth || info.stencil {
        let ok = match d.kind {
            ClientKind::Stencil => info.stencil && (!upload || !info.depth),
            ClientKind::Depth => info.depth,
            ClientKind::Ds => {
                if upload {
                    info.depth
                } else {
                    info.depth && info.stencil
                }
            }
            ClientKind::Color => false,
        };
        return if ok { Ok(()) } else { Err(bad("depth / stencil data does not match the format")) };
    }
    if d.kind != ClientKind::Color {
        return Err(bad("depth/stencil data for a color format"));
    }
    let int_fmt = matches!(info.kind, ComponentKind::Uint | ComponentKind::Sint);
    if d.integer != int_fmt {
        return Err(bad("integer formats require *_INTEGER client formats and vice versa"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_rows(src: &[u8], src_off: usize, src_stride: usize, dst: &mut [u8], dst_off: usize, dst_stride: usize, row_bytes: usize, rows: usize) {
    for y in 0..rows {
        let s = src_off + y * src_stride;
        let o = dst_off + y * dst_stride;
        dst[o..o + row_bytes].copy_from_slice(&src[s..s + row_bytes]);
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_impl<'a>(
    src: &'a [u8],
    width: u32,
    height: u32,
    depth: u32,
    d: &ClientDesc,
    store: &PixelStore,
    g: &GpuDesc,
    comps: u8,
    (lo, hi): (f64, f64),
    identity: bool,
    remap: Option<&[u8]>,
) -> Result<Cow<'a, [u8]>, FormatError> {
    if width == 0 || height == 0 || depth == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    let l = compute_layout(width, height, d.pixel_size, store).ok_or(FormatError::TooLarge)?;
    let needed = l.extent(width, height, depth).ok_or(FormatError::TooLarge)?;
    if (src.len() as u64) < needed {
        return Err(FormatError::ClientDataTooSmall { needed, have: src.len() as u64 });
    }
    let (w, h, dp) = (width as usize, height as usize, depth as usize);
    let out_row = width as u64 * g.bytes as u64;
    let total = out_row
        .checked_mul(height as u64)
        .and_then(|v| v.checked_mul(depth as u64))
        .and_then(|v| usize::try_from(v).ok())
        .ok_or(FormatError::TooLarge)?;
    let out_row = out_row as usize;
    let (start, row_stride, image_stride) = (l.start as usize, l.row_stride as usize, l.image_stride as usize);
    if identity {
        // tightly packed and contiguous: borrow the client data
        if row_stride == out_row && image_stride == out_row * h {
            return Ok(Cow::Borrowed(&src[start..start + total]));
        }
        let mut out = vec![0u8; total];
        for z in 0..dp {
            copy_rows(src, start + z * image_stride, row_stride, &mut out, z * out_row * h, out_row, out_row, h);
        }
        return Ok(Cow::Owned(out));
    }
    let mut out = vec![0u8; total];
    let mut vals = vec![0f64; w * 4];
    let le = client_le(store.swap_bytes);
    let normalize = !d.integer;
    for z in 0..dp {
        for y in 0..h {
            unpack_client_row(src, start + z * image_stride + y * row_stride, w, d, le, normalize, &mut vals);
            if let Some(r) = remap {
                remap_slots(&mut vals, w, r);
            }
            if comps < 4 {
                mask_base(&mut vals, w, comps);
            }
            encode_gpu_row(&vals, w, g, lo, hi, &mut out, (z * h + y) * out_row);
        }
    }
    Ok(Cow::Owned(out))
}

/// Converts client pixel data (GL unpack under `store`) into tightly packed texels of `info.gpu`
/// (`bytes_per_row = width * info.bytes_per_texel`, `height` rows per image, `width * height * depth` texels).
/// `src` starts at the client pointer; `width`, `height`, `depth` are texels.
///
/// For depth24plus, depth24plus-stencil8, depth32float and depth32float-stencil8 the output is float32 depth per
/// texel (staging data for a shader-based upload); the stencil of combined formats is obtained with
/// [`extract_stencil_upload`]. When the client layout already matches the GPU one the result borrows `src`.
/// Pass a store with `skip_images` and `image_height` zero for 2D (non-array, non-3D) targets.
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_upload<'a>(
    src: &'a [u8],
    width: u32,
    height: u32,
    depth: u32,
    format: GLenum,
    type_: GLenum,
    store: &PixelStore,
    info: &FormatInfo,
    quantize_rgb5_a1: bool,
) -> Result<Cow<'a, [u8]>, FormatError> {
    let d = client_desc(format, type_).ok_or(FormatError::InvalidCombination { format, type_ })?;
    check_compat(&d, info, true)?;
    let g = gpu_desc(info.gpu);
    let range = if info.depth {
        if is_float_depth(info) {
            (f64::NEG_INFINITY, f64::INFINITY)
        } else {
            (0.0, 1.0)
        }
    } else {
        match info.kind {
            ComponentKind::Unorm => (0.0, 1.0),
            ComponentKind::Snorm => (-1.0, 1.0),
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        }
    };
    let comps = if info.depth || info.stencil { 4 } else { info.components };
    let identity = info.legacy.is_none() && is_identity(&d, info, &g, store, true);
    let mut out = upload_impl(src, width, height, depth, &d, store, &g, comps, range, identity, info.legacy.as_ref().map(|l| l.source))?;
    // GLES RGB5_A1 uploads retain one-bit alpha, including EGLImages.
    // Desktop GL permits the extra precision reported by RGBA8 backing.
    if quantize_rgb5_a1 && info.internal == GL_RGB5_A1 && info.gpu == T::Rgba8Unorm {
        for pixel in out.to_mut().chunks_exact_mut(4) {
            pixel[3] = if pixel[3] >= 128 { 255 } else { 0 };
        }
    }
    // 16-bit normalized formats held in 32-bit floats: the texture holds 16-bit values, so the floats are those of the 16-bit values (the ones
    // every other path of these formats makes: `f32::from(v) / 65535.0`), not the client's.
    if let Some(h) = super::norm16_held(info) {
        for c in out.to_mut().chunks_exact_mut(4) {
            let f = f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            let q = if h.signed {
                let v = js_round_sym(f.clamp(-1.0, 1.0) * 32767.0) as i16;
                (f32::from(v) / 32767.0).max(-1.0)
            } else {
                let v = (f.clamp(0.0, 1.0) * 65535.0).round() as u16;
                f32::from(v) / 65535.0
            };
            c.copy_from_slice(&q.to_le_bytes());
        }
    }
    Ok(out)
}

/// Rounding to the nearest integer, halves away from zero (the conversion to signed normalized integers).
fn js_round_sym(v: f64) -> f64 {
    v.round()
}

/// Extracts the stencil part of `DEPTH_STENCIL` (or `STENCIL_INDEX`) client data as tightly packed stencil8
/// bytes (`width * height * depth`), for uploading the stencil aspect of a combined depth-stencil texture.
pub(crate) fn extract_stencil_upload<'a>(
    src: &'a [u8],
    width: u32,
    height: u32,
    depth: u32,
    format: GLenum,
    type_: GLenum,
    store: &PixelStore,
) -> Result<Cow<'a, [u8]>, FormatError> {
    let d = match client_desc(format, type_) {
        Some(d) if matches!(d.kind, ClientKind::Ds | ClientKind::Stencil) => d,
        _ => return Err(FormatError::NoStencil { format, type_ }),
    };
    let g = gpu_desc(T::Stencil8);
    let identity = d.type_ == GL_UNSIGNED_BYTE && d.kind == ClientKind::Stencil;
    upload_impl(src, width, height, depth, &d, store, &g, 4, (f64::NEG_INFINITY, f64::INFINITY), identity, None)
}

/// Converts GPU texel rows (`src_bytes_per_row` apart, `height` rows per image, rows of an image back to back
/// as a texture readback returns them) of `info.gpu` into client memory per `(format, type)` and the PACK
/// `store` (the `glReadPixels` / `glGetTexImage` direction). `dst` starts at the client pointer; only the bytes
/// of the pixels are written (padding and skipped bytes keep their contents).
///
/// For depth formats with float32 staging texels (see [`convert_upload`]) `src` holds one float32 per texel.
/// Reading stencil from a combined depth-stencil format requires `stencil_src`: tightly packed stencil bytes
/// (`width` per row, `height` rows per image). With `store.invert` (`GL_PACK_INVERT_MESA`) the rows of each image
/// are stored in reverse order (a caller reading in bands adjusts `skip_rows` itself). `clamp_color` implements
/// `CLAMP_READ_COLOR` (GL 4.6 18.2.8):
/// color components of signed normalized and floating-point formats are clamped to [0, 1].
#[allow(clippy::too_many_arguments)]
pub(crate) fn convert_readback(
    src: &[u8],
    src_bytes_per_row: usize,
    width: u32,
    height: u32,
    depth: u32,
    info: &FormatInfo,
    format: GLenum,
    type_: GLenum,
    store: &PixelStore,
    dst: &mut [u8],
    stencil_src: Option<&[u8]>,
    clamp_color: bool,
) -> Result<(), FormatError> {
    let d = client_desc(format, type_).ok_or(FormatError::InvalidCombination { format, type_ })?;
    check_compat(&d, info, false)?;
    if width == 0 || height == 0 || depth == 0 {
        return Ok(());
    }
    let g = gpu_desc(info.gpu);
    let l = compute_layout(width, height, d.pixel_size, store).ok_or(FormatError::TooLarge)?;
    let needed = l.extent(width, height, depth).ok_or(FormatError::TooLarge)?;
    if (dst.len() as u64) < needed {
        return Err(FormatError::ClientBufferTooSmall { needed, have: dst.len() as u64 });
    }
    let (w, h, dp) = (width as usize, height as usize, depth as usize);
    let combined = info.depth && info.stencil;
    let needs_stencil = combined && matches!(d.kind, ClientKind::Stencil | ClientKind::Ds);
    let needs_main = !(combined && d.kind == ClientKind::Stencil);
    if needs_stencil && stencil_src.is_none_or(|s| s.len() < w * h * dp) {
        return Err(FormatError::StencilRequired);
    }
    let texel_row = w * g.bytes as usize;
    if needs_main && src.len() < (dp * h - 1) * src_bytes_per_row + texel_row {
        return Err(FormatError::TexelDataTooSmall);
    }
    let (start, row_stride, image_stride) = (l.start as usize, l.row_stride as usize, l.image_stride as usize);
    // CLAMP_READ_COLOR clamps color components to [0, 1] (signed normalized / floating-point buffers).
    let clamp_vals =
        clamp_color && !info.depth && !info.stencil && !d.integer && matches!(info.kind, ComponentKind::Snorm | ComponentKind::Float);
    if info.legacy.is_none() && is_identity(&d, info, &g, store, false) && !needs_stencil && !clamp_vals {
        for z in 0..dp {
            if store.invert {
                // MESA_pack_invert: the last row of the image is stored first.
                for y in 0..h {
                    copy_rows(src, (z * h + y) * src_bytes_per_row, src_bytes_per_row, dst, start + z * image_stride + (h - 1 - y) * row_stride, row_stride, texel_row, 1);
                }
            } else {
                copy_rows(src, z * h * src_bytes_per_row, src_bytes_per_row, dst, start + z * image_stride, row_stride, texel_row, h);
            }
        }
        return Ok(());
    }
    let mut vals = vec![0f64; w * 4];
    let le = client_le(store.swap_bytes);
    let normalize = !d.integer;
    let comps = if info.depth || info.stencil { 4 } else { info.components };
    for z in 0..dp {
        for y in 0..h {
            let row = z * h + y;
            if needs_main {
                decode_gpu_row(src, row * src_bytes_per_row, w, &g, &mut vals);
                if let Some(lg) = &info.legacy {
                    legacy_readback(&mut vals, w, lg.base, comps);
                } else if comps < 4 {
                    mask_base(&mut vals, w, comps);
                }
                if clamp_vals {
                    for v in vals.iter_mut() {
                        *v = v.clamp(0.0, 1.0);
                    }
                }
            }
            if needs_stencil {
                let st = stencil_src.expect("checked above");
                for i in 0..w {
                    vals[i * 4 + 1] = st[row * w + i] as f64;
                }
            }
            let dy = if store.invert { h - 1 - y } else { y };
            pack_client_row(&vals, w, &d, le, normalize, dst, start + z * image_stride + dy * row_stride);
        }
    }
    Ok(())
}
