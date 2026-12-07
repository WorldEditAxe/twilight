//! Unit tests of the formats module (ported from the TypeScript `formats.test.ts`, plus layout, error and
//! legacy format tests).

use gpu::{Feature, Features, TextureFormat as T};

use super::*;
use crate::enums::*;
use crate::state::PixelStore;


pub(super) fn info(f: GLenum) -> FormatInfo {
    *base_format_info(f).unwrap_or_else(|| panic!("no info for {f:#x}"))
}

pub(super) fn features(list: &[Feature]) -> Features {
    list.iter().copied().collect()
}

pub(super) fn store(f: impl FnOnce(&mut PixelStore)) -> PixelStore {
    let mut s = PixelStore::default();
    f(&mut s);
    s
}

pub(super) fn tight() -> PixelStore {
    store(|s| s.alignment = 1)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn up(src: &[u8], w: u32, h: u32, d: u32, fmt: GLenum, ty: GLenum, s: &PixelStore, i: &FormatInfo) -> Vec<u8> {
    convert_upload(src, w, h, d, fmt, ty, s, i, true).unwrap().into_owned()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rb(src: &[u8], bpr: usize, w: u32, h: u32, d: u32, i: &FormatInfo, fmt: GLenum, ty: GLenum, s: &PixelStore, dst: &mut [u8]) {
    convert_readback(src, bpr, w, h, d, i, fmt, ty, s, dst, None, false).unwrap();
}

pub(super) fn f32b(a: &[f32]) -> Vec<u8> {
    a.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
pub(super) fn u16b(a: &[u16]) -> Vec<u8> {
    a.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
pub(super) fn i16b(a: &[i16]) -> Vec<u8> {
    a.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
pub(super) fn u32b(a: &[u32]) -> Vec<u8> {
    a.iter().flat_map(|v| v.to_ne_bytes()).collect()
}
pub(super) fn as_f32(u: &[u8]) -> Vec<f32> {
    u.chunks(4).map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect()
}
pub(super) fn as_u16(u: &[u8]) -> Vec<u16> {
    u.chunks(2).map(|c| u16::from_ne_bytes([c[0], c[1]])).collect()
}
pub(super) fn as_u32(u: &[u8]) -> Vec<u32> {
    u.chunks(4).map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect()
}
pub(super) fn size(w: u32, h: u32, d: u32, fmt: GLenum, ty: GLenum, s: &PixelStore) -> u64 {
    client_image_size(w, h, d, fmt, ty, s).unwrap()
}

mod client;
mod compressed;
mod convert;
mod legacy;
mod table;
