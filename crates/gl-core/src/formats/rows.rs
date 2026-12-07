//! Row converters between client pixel layouts, `f64` slot values and GPU texel layouts.
//!
//! The intermediate form is four `f64` slot values per pixel (R, G, B, A; depth in slot 0, stencil in slot 1).
//! Values are bit-exact with the TypeScript engine (JavaScript number semantics for rounding and clamping).

use super::client::{client_desc, ClientDesc, ClientKind, PackedSpecial};
use super::gpu_desc::{Chan, GpuDesc, Special, TexelLayout};
use super::layout::{compute_layout, unpack_bitmap};
use super::packed::{
    decode_ufloat, f16_to_f32, f32_to_f16, js_round, pack_r11g11b10f, pack_rgb9e5,
};
use super::FormatError;
use crate::enums::*;
use crate::state::PixelStore;
use crate::types::GLenum;

/// The first `width` RGBA pixels of a slot buffer.
fn pixels(v: &mut [f64], width: usize) -> impl Iterator<Item = &mut [f64]> {
    #[allow(clippy::chunks_exact_to_as_chunks)] // the chunk size is a runtime-checked slice, not an array
    v[..width * 4].chunks_exact_mut(4)
}

fn u16_at(b: &[u8], p: usize, le: bool) -> u16 {
    let a = [b[p], b[p + 1]];
    if le {
        u16::from_le_bytes(a)
    } else {
        u16::from_be_bytes(a)
    }
}

fn u32_at(b: &[u8], p: usize, le: bool) -> u32 {
    let a = [b[p], b[p + 1], b[p + 2], b[p + 3]];
    if le {
        u32::from_le_bytes(a)
    } else {
        u32::from_be_bytes(a)
    }
}

fn put_u16(b: &mut [u8], p: usize, v: u16, le: bool) {
    b[p..p + 2].copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
}

fn put_u32(b: &mut [u8], p: usize, v: u32, le: bool) {
    b[p..p + 4].copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() });
}

/// The `le` flag of client memory reads / writes: client memory is in host byte order, `swap_bytes` reverses it.
pub(crate) fn client_le(swap_bytes: bool) -> bool {
    cfg!(target_endian = "little") != swap_bytes
}

/// JavaScript `ToInt32` of a number (truncate, wrap modulo 2^32; NaN and infinities give 0).
fn js_i32(v: f64) -> i32 {
    if !v.is_finite() {
        return 0;
    }
    (v.trunc().rem_euclid(4294967296.0) as u32) as i32
}

fn clamp_to(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Rounds half away from zero (symmetric for signed normalized values).
fn round_sym(v: f64) -> f64 {
    if v < 0.0 {
        -js_round(-v)
    } else {
        js_round(v)
    }
}

/// Decodes client pixels (GL unpack) into 4 slot values per pixel with fixed-point color / depth data
/// normalized and LUMINANCE replicated into R, G, B; stencil and color indices land in slot 0. Rows are row 0
/// first. Used by `glDrawPixels` and the compatibility pixel path. `UNPACK_SKIP_IMAGES` / `IMAGE_HEIGHT` are
/// ignored (2D transfer).
pub(crate) fn decode_client_pixels(
    src: &[u8],
    width: u32,
    height: u32,
    format: GLenum,
    type_: GLenum,
    store: &PixelStore,
) -> Result<Vec<f64>, FormatError> {
    let mut out = vec![0f64; width as usize * height as usize * 4];
    if width == 0 || height == 0 {
        return Ok(out);
    }
    if type_ == GL_BITMAP {
        let bits = unpack_bitmap(src, width, height, store);
        for (i, b) in bits.iter().enumerate() {
            out[i * 4] = *b as f64;
        }
        return Ok(out);
    }
    let d = client_desc(format, type_).ok_or(FormatError::InvalidCombination { format, type_ })?;
    let flat = PixelStore { image_height: 0, skip_images: 0, ..*store };
    let l = compute_layout(width, height, d.pixel_size, &flat).ok_or(FormatError::TooLarge)?;
    let needed = l.extent(width, height, 1).ok_or(FormatError::TooLarge)?;
    if (src.len() as u64) < needed {
        return Err(FormatError::ClientDataTooSmall { needed, have: src.len() as u64 });
    }
    let le = client_le(store.swap_bytes);
    // Stencil indices are not normalized.
    let normalize = !d.integer && d.kind != ClientKind::Stencil;
    let w = width as usize;
    for y in 0..height as usize {
        let row = &mut out[y * w * 4..(y + 1) * w * 4];
        unpack_client_row(src, l.start as usize + y * l.row_stride as usize, width as usize, &d, le, normalize, row);
        if d.kind == ClientKind::Stencil {
            for i in 0..w {
                row[i * 4] = row[i * 4 + 1];
            }
        }
    }
    Ok(out)
}

/// [`decode_client_pixels`] for a `width` x `height` x `depth` image (3D / array uploads): the slices are found
/// with `UNPACK_IMAGE_HEIGHT` / `UNPACK_SKIP_IMAGES`. Returns `depth` slices of RGBA groups.
pub(crate) fn decode_client_image(
    src: &[u8],
    width: u32,
    height: u32,
    depth: u32,
    format: GLenum,
    type_: GLenum,
    store: &PixelStore,
) -> Result<Vec<f64>, FormatError> {
    let ih = if store.image_height > 0 { store.image_height } else { height as i32 };
    let slice = |z: i32| PixelStore {
        skip_rows: store.skip_rows.saturating_add(z.saturating_mul(ih)),
        skip_images: 0,
        image_height: 0,
        ..*store
    };
    if depth <= 1 {
        return decode_client_pixels(src, width, height, format, type_, &slice(store.skip_images));
    }
    let mut out = Vec::with_capacity(width as usize * height as usize * depth as usize * 4);
    for z in 0..depth as i32 {
        out.extend(decode_client_pixels(src, width, height, format, type_, &slice(store.skip_images + z))?);
    }
    Ok(out)
}

/// Client row -> slot values (4 per pixel) in `out` (`width * 4` entries). `normalize` maps fixed-point types to
/// [0, 1] / [-1, 1]. `off` is the byte offset of the row in `src` (bounds were checked by the caller).
pub(crate) fn unpack_client_row(src: &[u8], off: usize, width: usize, d: &ClientDesc, le: bool, normalize: bool, out: &mut [f64]) {
    for px in pixels(out, width) {
        px.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
    }
    let slots = d.slots;
    if !d.packed {
        let n = d.n;
        let t = d.type_;
        let is_float = t == GL_FLOAT || t == GL_HALF_FLOAT;
        let scale = d.scales[0];
        for i in 0..width {
            for c in 0..n {
                let k = i * n + c;
                let raw: f64 = match t {
                    GL_UNSIGNED_BYTE => src[off + k] as f64,
                    GL_BYTE => src[off + k] as i8 as f64,
                    GL_UNSIGNED_SHORT => u16_at(src, off + 2 * k, le) as f64,
                    GL_SHORT => u16_at(src, off + 2 * k, le) as i16 as f64,
                    GL_UNSIGNED_INT => u32_at(src, off + 4 * k, le) as f64,
                    GL_INT => u32_at(src, off + 4 * k, le) as i32 as f64,
                    GL_HALF_FLOAT => f16_to_f32(u16_at(src, off + 2 * k, le)) as f64,
                    _ => f32::from_bits(u32_at(src, off + 4 * k, le)) as f64,
                };
                let v = if normalize && !is_float {
                    let v = raw * scale;
                    if d.signed && v < -1.0 {
                        -1.0
                    } else {
                        v
                    }
                } else {
                    raw
                };
                out[i * 4 + slots[c] as usize] = v;
            }
        }
        if d.lum {
            for px in pixels(out, width) {
                px[1] = px[0];
                px[2] = px[0];
            }
        }
        return;
    }
    match d.special {
        PackedSpecial::None => {
            let sz = d.pixel_size as usize;
            for i in 0..width {
                let p = off + i * sz;
                let w = match sz {
                    1 => src[p] as u32,
                    2 => u16_at(src, p, le) as u32,
                    _ => u32_at(src, p, le),
                };
                for c in 0..d.n {
                    let v = ((w >> d.shifts[c]) & d.masks[c]) as f64;
                    out[i * 4 + slots[c] as usize] = if normalize { v * d.scales[c] } else { v };
                }
            }
        }
        PackedSpecial::R11G11B10 => {
            for i in 0..width {
                let w = u32_at(src, off + i * 4, le);
                out[i * 4] = decode_ufloat(w & 0x7ff, 6);
                out[i * 4 + 1] = decode_ufloat((w >> 11) & 0x7ff, 6);
                out[i * 4 + 2] = decode_ufloat((w >> 22) & 0x3ff, 5);
            }
        }
        PackedSpecial::Rgb9E5 => {
            for i in 0..width {
                let w = u32_at(src, off + i * 4, le);
                let s = 2f64.powi((w >> 27) as i32 - 24);
                out[i * 4] = (w & 0x1ff) as f64 * s;
                out[i * 4 + 1] = ((w >> 9) & 0x1ff) as f64 * s;
                out[i * 4 + 2] = ((w >> 18) & 0x1ff) as f64 * s;
            }
        }
        PackedSpecial::D24S8 => {
            for i in 0..width {
                let w = u32_at(src, off + i * 4, le);
                out[i * 4] = (w >> 8) as f64 / 16777215.0;
                out[i * 4 + 1] = (w & 0xff) as f64;
            }
        }
        PackedSpecial::F32S8 => {
            for i in 0..width {
                out[i * 4] = f32::from_bits(u32_at(src, off + i * 8, le)) as f64;
                out[i * 4 + 1] = (u32_at(src, off + i * 8 + 4, le) & 0xff) as f64;
            }
        }
    }
}

/// Slot values -> client row (the pack direction); writes only the row's pixel bytes at `dst[off..]`.
pub(crate) fn pack_client_row(vals: &[f64], width: usize, d: &ClientDesc, le: bool, normalize: bool, dst: &mut [u8], off: usize) {
    let slots = d.slots;
    if !d.packed {
        let n = d.n;
        let t = d.type_;
        let is_float = t == GL_FLOAT || t == GL_HALF_FLOAT;
        let (lo, hi) = match t {
            GL_UNSIGNED_BYTE => (0.0, 255.0),
            GL_BYTE => (-128.0, 127.0),
            GL_UNSIGNED_SHORT => (0.0, 65535.0),
            GL_SHORT => (-32768.0, 32767.0),
            GL_UNSIGNED_INT => (0.0, 4294967295.0),
            GL_INT => (-2147483648.0, 2147483647.0),
            _ => (0.0, 0.0),
        };
        let s = 1.0 / d.scales[0];
        for i in 0..width {
            for c in 0..n {
                let k = i * n + c;
                let mut v = vals[i * 4 + slots[c] as usize];
                if !is_float {
                    v = if normalize {
                        if d.signed {
                            round_sym(clamp_to(v, -1.0, 1.0) * s)
                        } else {
                            js_round(clamp_to(v, 0.0, 1.0) * s)
                        }
                    } else if v.is_nan() {
                        0.0
                    } else {
                        clamp_to(js_round(v), lo, hi)
                    };
                }
                match t {
                    GL_UNSIGNED_BYTE | GL_BYTE => dst[off + k] = (v as i64) as u8,
                    GL_UNSIGNED_SHORT | GL_SHORT => put_u16(dst, off + 2 * k, (v as i64) as u16, le),
                    GL_UNSIGNED_INT | GL_INT => put_u32(dst, off + 4 * k, (v as i64) as u32, le),
                    GL_HALF_FLOAT => put_u16(dst, off + 2 * k, f32_to_f16(v as f32), le),
                    _ => put_u32(dst, off + 4 * k, (v as f32).to_bits(), le),
                }
            }
        }
        return;
    }
    match d.special {
        PackedSpecial::None => {
            let sz = d.pixel_size as usize;
            for i in 0..width {
                let mut w = 0u64;
                for c in 0..d.n {
                    let v = vals[i * 4 + slots[c] as usize];
                    let m = d.masks[c] as f64;
                    let q = if normalize {
                        js_round(clamp_to(v, 0.0, 1.0) * m)
                    } else if v.is_nan() {
                        0.0
                    } else {
                        clamp_to(js_round(v), 0.0, m)
                    };
                    w += (q as u64) << d.shifts[c];
                }
                let p = off + i * sz;
                match sz {
                    1 => dst[p] = w as u8,
                    2 => put_u16(dst, p, w as u16, le),
                    _ => put_u32(dst, p, w as u32, le),
                }
            }
        }
        PackedSpecial::R11G11B10 => {
            for i in 0..width {
                put_u32(dst, off + i * 4, pack_r11g11b10f(vals[i * 4], vals[i * 4 + 1], vals[i * 4 + 2]), le);
            }
        }
        PackedSpecial::Rgb9E5 => {
            for i in 0..width {
                put_u32(dst, off + i * 4, pack_rgb9e5(vals[i * 4], vals[i * 4 + 1], vals[i * 4 + 2]), le);
            }
        }
        PackedSpecial::D24S8 => {
            for i in 0..width {
                let dd = js_round(clamp_to(vals[i * 4], 0.0, 1.0) * 16777215.0) as u32;
                let st = js_i32(vals[i * 4 + 1]) as u32 & 0xff;
                put_u32(dst, off + i * 4, dd.wrapping_mul(256).wrapping_add(st), le);
            }
        }
        PackedSpecial::F32S8 => {
            for i in 0..width {
                put_u32(dst, off + i * 8, (vals[i * 4] as f32).to_bits(), le);
                put_u32(dst, off + i * 8 + 4, js_i32(vals[i * 4 + 1]) as u32 & 0xff, le);
            }
        }
    }
}

/// Slot values -> GPU texels (little-endian, as WebGPU stores them). `lo` / `hi` clamp values stored into
/// float channels.
pub(crate) fn encode_gpu_row(vals: &[f64], width: usize, g: &GpuDesc, lo: f64, hi: f64, out: &mut [u8], off: usize) {
    let n = g.n as usize;
    match g.layout {
        TexelLayout::Special(sp) => {
            for i in 0..width {
                let (r, gg, b, a) = (vals[i * 4], vals[i * 4 + 1], vals[i * 4 + 2], vals[i * 4 + 3]);
                let q = |v: f64, m: f64| js_round(clamp_to(v, 0.0, 1.0) * m) as u32;
                let c = |v: f64, m: f64| clamp_to(v, 0.0, m) as u32;
                let w = match sp {
                    Special::Rgb10A2Unorm => q(r, 1023.0) | (q(gg, 1023.0) << 10) | (q(b, 1023.0) << 20) | (q(a, 3.0) << 30),
                    Special::Rgb10A2Uint => c(r, 1023.0) | (c(gg, 1023.0) << 10) | (c(b, 1023.0) << 20) | (c(a, 3.0) << 30),
                    Special::Rg11B10 => pack_r11g11b10f(r, gg, b),
                    Special::Rgb9E5 => pack_rgb9e5(r, gg, b),
                };
                put_u32(out, off + i * 4, w, true);
            }
        }
        TexelLayout::Chan(ch) => {
            let bps = (g.bytes / n as u32) as usize;
            for i in 0..width {
                for c in 0..n {
                    let v = vals[i * 4 + g.order[c] as usize];
                    let p = off + (i * n + c) * bps;
                    match ch {
                        Chan::U8N => out[p] = js_round(clamp_to(v, 0.0, 1.0) * 255.0) as u8,
                        Chan::S8N => out[p] = (round_sym(clamp_to(v, -1.0, 1.0) * 127.0) as i8) as u8,
                        Chan::U16N => put_u16(out, p, js_round(clamp_to(v, 0.0, 1.0) * 65535.0) as u16, true),
                        Chan::S16N => put_u16(out, p, (round_sym(clamp_to(v, -1.0, 1.0) * 32767.0) as i16) as u16, true),
                        Chan::F16 => put_u16(out, p, f32_to_f16(clamp_to(v, lo, hi) as f32), true),
                        Chan::F32 => put_u32(out, p, (clamp_to(v, lo, hi) as f32).to_bits(), true),
                        Chan::U8 => out[p] = clamp_to(v, 0.0, 255.0) as u8,
                        Chan::S8 => out[p] = js_i32(clamp_to(v, -128.0, 127.0)) as u8,
                        Chan::U16 => put_u16(out, p, clamp_to(v, 0.0, 65535.0) as u16, true),
                        Chan::S16 => put_u16(out, p, clamp_to(v, -32768.0, 32767.0) as i16 as u16, true),
                        Chan::U32 => put_u32(out, p, clamp_to(v, 0.0, 4294967295.0) as u32, true),
                        Chan::S32 => put_u32(out, p, clamp_to(v, -2147483648.0, 2147483647.0) as i32 as u32, true),
                        Chan::St8 => out[p] = js_i32(v) as u8,
                    }
                }
            }
        }
    }
}

/// GPU texels -> slot values (4 per pixel, defaults 0, 0, 0, 1) in `out`.
pub(crate) fn decode_gpu_row(src: &[u8], off: usize, width: usize, g: &GpuDesc, out: &mut [f64]) {
    for px in pixels(out, width) {
        px.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
    }
    let n = g.n as usize;
    match g.layout {
        TexelLayout::Special(sp) => {
            for i in 0..width {
                let w = u32_at(src, off + i * 4, true);
                let o = i * 4;
                match sp {
                    Special::Rgb10A2Unorm => {
                        out[o] = (w & 0x3ff) as f64 / 1023.0;
                        out[o + 1] = ((w >> 10) & 0x3ff) as f64 / 1023.0;
                        out[o + 2] = ((w >> 20) & 0x3ff) as f64 / 1023.0;
                        out[o + 3] = (w >> 30) as f64 / 3.0;
                    }
                    Special::Rgb10A2Uint => {
                        out[o] = (w & 0x3ff) as f64;
                        out[o + 1] = ((w >> 10) & 0x3ff) as f64;
                        out[o + 2] = ((w >> 20) & 0x3ff) as f64;
                        out[o + 3] = (w >> 30) as f64;
                    }
                    Special::Rg11B10 => {
                        out[o] = decode_ufloat(w & 0x7ff, 6);
                        out[o + 1] = decode_ufloat((w >> 11) & 0x7ff, 6);
                        out[o + 2] = decode_ufloat((w >> 22) & 0x3ff, 5);
                    }
                    Special::Rgb9E5 => {
                        let s = 2f64.powi((w >> 27) as i32 - 24);
                        out[o] = (w & 0x1ff) as f64 * s;
                        out[o + 1] = ((w >> 9) & 0x1ff) as f64 * s;
                        out[o + 2] = ((w >> 18) & 0x1ff) as f64 * s;
                    }
                }
            }
        }
        TexelLayout::Chan(ch) => {
            let bps = (g.bytes / n as u32) as usize;
            for i in 0..width {
                for c in 0..n {
                    let p = off + (i * n + c) * bps;
                    let v = match ch {
                        Chan::U8N => src[p] as f64 / 255.0,
                        Chan::S8N => (src[p] as i8 as f64 / 127.0).max(-1.0),
                        Chan::U16N => u16_at(src, p, true) as f64 / 65535.0,
                        Chan::S16N => (u16_at(src, p, true) as i16 as f64 / 32767.0).max(-1.0),
                        Chan::F16 => f16_to_f32(u16_at(src, p, true)) as f64,
                        Chan::F32 => f32::from_bits(u32_at(src, p, true)) as f64,
                        Chan::U8 | Chan::St8 => src[p] as f64,
                        Chan::S8 => src[p] as i8 as f64,
                        Chan::U16 => u16_at(src, p, true) as f64,
                        Chan::S16 => u16_at(src, p, true) as i16 as f64,
                        Chan::U32 => u32_at(src, p, true) as f64,
                        Chan::S32 => u32_at(src, p, true) as i32 as f64,
                    };
                    out[i * 4 + g.order[c] as usize] = v;
                }
            }
        }
    }
}

/// Upload of a legacy format: stored channel `c` takes slot `remap[c]` (4: constant 0, 5: constant 1); channels
/// beyond `remap` become 0.
pub(crate) fn remap_slots(vals: &mut [f64], width: usize, remap: &[u8]) {
    for px in pixels(vals, width) {
        let v = [px[0], px[1], px[2], px[3], 0.0, 1.0];
        for c in 0..4 {
            px[c] = if c < remap.len() { v[remap[c] as usize] } else { 0.0 };
        }
    }
}

/// Stored legacy texels -> RGBA as `glGetTexImage` reports them: LUMINANCE (L, 0, 0, 1), LUMINANCE_ALPHA
/// (L, 0, 0, A), INTENSITY (I, 0, 0, 1), ALPHA (0, 0, 0, A).
pub(crate) fn legacy_readback(vals: &mut [f64], width: usize, base: GLenum, comps: u8) {
    for px in pixels(vals, width) {
        let r = px[0];
        let second = if comps == 4 { px[3] } else { px[1] };
        px[1] = 0.0;
        px[2] = 0.0;
        if base == GL_ALPHA {
            px[0] = 0.0;
            px[3] = if comps == 1 { r } else { second };
        } else if base == GL_LUMINANCE_ALPHA {
            px[0] = r;
            px[3] = second;
        } else {
            px[0] = r;
            px[3] = 1.0;
        }
    }
}

/// Forces the components a GL base format does not have (R -> G = B = 0, A = 1 etc).
pub(crate) fn mask_base(vals: &mut [f64], width: usize, comps: u8) {
    if comps >= 4 {
        return;
    }
    for px in pixels(vals, width) {
        if comps < 2 {
            px[1] = 0.0;
        }
        if comps < 3 {
            px[2] = 0.0;
        }
        px[3] = 1.0;
    }
}
