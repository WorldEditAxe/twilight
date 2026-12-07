//! Compatibility profile pixel commands: pixel zoom / transfer / maps, polygon and line stipple, color index state,
//! texture priorities and residency, `glPolygonMode` is `state.rs`. gl-core: `compat/{pixel_transfer,
//! color_index_stipple,legacy_textures}.rs`.

use std::ffi::c_void;
use std::slice;

use gl_core::compat::color_index_stipple::StippleSrc;
use gl_core::compat::pixel_transfer::{MapDst, MapKind, PixelMapSrc};
use gl_core::textures::PixelDst;
use gl_core::types::*;
use gl_core::{Context, GlError};

/// `glPixelZoom`.
pub fn glPixelZoom(ctx: &mut Context, xfactor: GLfloat, yfactor: GLfloat) {
    let r = ctx.pixel_zoom(f64::from(xfactor), f64::from(yfactor));
    ctx.record(r);
}

/// `glPixelTransferf`.
pub fn glPixelTransferf(ctx: &mut Context, pname: GLenum, param: GLfloat) {
    let r = ctx.pixel_transfer(pname, f64::from(param));
    ctx.record(r);
}

/// `glPixelTransferi`.
pub fn glPixelTransferi(ctx: &mut Context, pname: GLenum, param: GLint) {
    let r = ctx.pixel_transfer(pname, f64::from(param));
    ctx.record(r);
}

/// The values of a `glPixelMap*` call: an offset into the unpack buffer when one is bound, else client memory.
///
/// # Safety
/// `values` is null, an offset into the bound unpack buffer, or points to `mapsize` values of `kind`.
unsafe fn map_src<'a>(ctx: &Context, values: *const c_void, mapsize: GLsizei, kind: MapKind) -> PixelMapSrc<'a> {
    if ctx.has_unpack_buffer() {
        PixelMapSrc::Offset(values as usize as u64)
    } else if values.is_null() {
        PixelMapSrc::None
    } else {
        // (An out-of-range size is reported by the command before the values are read: read nothing then.)
        let n = if (1..=gl_core::compat::pixel_transfer::MAX_PIXEL_MAP_TABLE as GLsizei).contains(&mapsize) { mapsize as usize * kind.elem() } else { 0 };
        // SAFETY: non-null, and the caller guarantees `mapsize` values.
        PixelMapSrc::Bytes(unsafe { slice::from_raw_parts(values.cast::<u8>(), n) })
    }
}

/// `glPixelMapfv`.
///
/// # Safety
/// `values` is null, an offset into the bound unpack buffer, or points to `mapsize` floats.
pub unsafe fn glPixelMapfv(ctx: &mut Context, map: GLenum, mapsize: GLsizei, values: *const GLfloat) {
    // SAFETY: forwarded contract.
    let src = unsafe { map_src(ctx, values.cast(), mapsize, MapKind::F) };
    let r = ctx.pixel_map("glPixelMapfv", map, mapsize, MapKind::F, src);
    ctx.record(r);
}

/// `glPixelMapuiv`.
///
/// # Safety
/// `values` is null, an offset into the bound unpack buffer, or points to `mapsize` values.
pub unsafe fn glPixelMapuiv(ctx: &mut Context, map: GLenum, mapsize: GLsizei, values: *const GLuint) {
    // SAFETY: forwarded contract.
    let src = unsafe { map_src(ctx, values.cast(), mapsize, MapKind::Ui) };
    let r = ctx.pixel_map("glPixelMapuiv", map, mapsize, MapKind::Ui, src);
    ctx.record(r);
}

/// `glPixelMapusv`.
///
/// # Safety
/// `values` is null, an offset into the bound unpack buffer, or points to `mapsize` values.
pub unsafe fn glPixelMapusv(ctx: &mut Context, map: GLenum, mapsize: GLsizei, values: *const GLushort) {
    // SAFETY: forwarded contract.
    let src = unsafe { map_src(ctx, values.cast(), mapsize, MapKind::Us) };
    let r = ctx.pixel_map("glPixelMapusv", map, mapsize, MapKind::Us, src);
    ctx.record(r);
}

/// The destination of `glGetPixelMap*`: a pack buffer offset, or client memory of the map's size.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to room for the map (or `limit` bytes).
unsafe fn map_dst<'a>(ctx: &Context, map: GLenum, kind: MapKind, limit: Option<usize>, values: *mut c_void) -> MapDst<'a> {
    if ctx.has_pack_buffer() {
        MapDst::Offset(values as usize as u64)
    } else if values.is_null() {
        MapDst::None
    } else {
        let n = ctx.pixel_map_bytes(map, kind);
        // (With an explicit buffer size a command that needs more reports its error without writing.)
        let n = if limit.is_some_and(|l| n > l) { 0 } else { n };
        // SAFETY: non-null, and the caller guarantees room for the map.
        MapDst::Client(unsafe { slice::from_raw_parts_mut(values.cast::<u8>(), n) })
    }
}

fn get_map(ctx: &mut Context, cmd: &str, map: GLenum, kind: MapKind, buf_size: Option<GLsizei>, values: *mut c_void) {
    let limit = buf_size.map(|b| usize::try_from(b).unwrap_or(0));
    // SAFETY: forwarded contract of the callers.
    let dst = unsafe { map_dst(ctx, map, kind, limit, values) };
    let r = ctx.get_pixel_map(cmd, map, kind, buf_size, dst);
    ctx.record(r);
}

/// `glGetPixelMapfv`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to room for the map.
pub unsafe fn glGetPixelMapfv(ctx: &mut Context, map: GLenum, values: *mut GLfloat) {
    get_map(ctx, "glGetPixelMapfv", map, MapKind::F, None, values.cast());
}

/// `glGetPixelMapuiv`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to room for the map.
pub unsafe fn glGetPixelMapuiv(ctx: &mut Context, map: GLenum, values: *mut GLuint) {
    get_map(ctx, "glGetPixelMapuiv", map, MapKind::Ui, None, values.cast());
}

/// `glGetPixelMapusv`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to room for the map.
pub unsafe fn glGetPixelMapusv(ctx: &mut Context, map: GLenum, values: *mut GLushort) {
    get_map(ctx, "glGetPixelMapusv", map, MapKind::Us, None, values.cast());
}

/// `glGetnPixelMapfv`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnPixelMapfv(ctx: &mut Context, map: GLenum, buf_size: GLsizei, values: *mut GLfloat) {
    get_map(ctx, "glGetnPixelMapfv", map, MapKind::F, Some(buf_size), values.cast());
}

/// `glGetnPixelMapuiv`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnPixelMapuiv(ctx: &mut Context, map: GLenum, buf_size: GLsizei, values: *mut GLuint) {
    get_map(ctx, "glGetnPixelMapuiv", map, MapKind::Ui, Some(buf_size), values.cast());
}

/// `glGetnPixelMapusv`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnPixelMapusv(ctx: &mut Context, map: GLenum, buf_size: GLsizei, values: *mut GLushort) {
    get_map(ctx, "glGetnPixelMapusv", map, MapKind::Us, Some(buf_size), values.cast());
}

/// `glPolygonStipple`.
///
/// # Safety
/// `mask` is null, an offset into the bound unpack buffer, or points to the 32x32 bitmap (as the unpack state lays it
/// out).
pub unsafe fn glPolygonStipple(ctx: &mut Context, mask: *const GLubyte) {
    let size = ctx.polygon_stipple_bytes(false);
    let src = if ctx.has_unpack_buffer() {
        StippleSrc::Offset(mask as usize as u64)
    } else if mask.is_null() {
        StippleSrc::None
    } else {
        // SAFETY: non-null, and the caller guarantees the bitmap.
        StippleSrc::Bytes(unsafe { slice::from_raw_parts(mask, size) })
    };
    let r = ctx.polygon_stipple(src);
    ctx.record(r);
}

fn stipple_dst<'a>(ctx: &Context, pattern: *mut GLubyte, size: usize) -> PixelDst<'a> {
    if ctx.has_pack_buffer() {
        PixelDst::Offset(pattern as usize as u64)
    } else if pattern.is_null() {
        PixelDst::None
    } else {
        // SAFETY: non-null, and the callers guarantee room for `size` bytes that stay valid until the command
        // completes (the pack runs now: the pattern is a CPU value).
        PixelDst::Deferred(unsafe { gl_core::ClientMem::from_raw(pattern, size) })
    }
}

/// `glGetPolygonStipple`.
///
/// # Safety
/// `mask` is null, an offset into the bound pack buffer, or points to room for the bitmap.
pub unsafe fn glGetPolygonStipple(ctx: &mut Context, mask: *mut GLubyte) {
    let size = ctx.polygon_stipple_bytes(true);
    let dst = stipple_dst(ctx, mask, size);
    let r = ctx.get_polygon_stipple(None, dst);
    ctx.record(r);
}

/// `glGetnPolygonStipple`.
///
/// # Safety
/// `pattern` is null, an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnPolygonStipple(ctx: &mut Context, buf_size: GLsizei, pattern: *mut GLubyte) {
    let size = ctx.polygon_stipple_bytes(true);
    // (A buffer smaller than the bitmap is reported without writing.)
    let dst = if usize::try_from(buf_size).map_or(true, |b| b < size) && !ctx.has_pack_buffer() { PixelDst::None } else { stipple_dst(ctx, pattern, size) };
    let r = ctx.get_polygon_stipple(Some(buf_size), dst);
    ctx.record(r);
}

/// `glLineStipple`.
pub fn glLineStipple(ctx: &mut Context, factor: GLint, pattern: GLushort) {
    let r = ctx.line_stipple(factor, pattern);
    ctx.record(r);
}

/// `glClearIndex`.
pub fn glClearIndex(ctx: &mut Context, c: GLfloat) {
    let r = ctx.clear_index(f64::from(c));
    ctx.record(r);
}

/// `glIndexMask`.
pub fn glIndexMask(ctx: &mut Context, mask: GLuint) {
    let r = ctx.index_mask(mask);
    ctx.record(r);
}

/// `glPrioritizeTextures`.
///
/// # Safety
/// `textures` and `priorities` are null or point to `n` values.
pub unsafe fn glPrioritizeTextures(ctx: &mut Context, n: GLsizei, textures: *const GLuint, priorities: *const GLclampf) {
    if n < 0 {
        return ctx.error(GlError::invalid_value("glPrioritizeTextures: negative count"));
    }
    let (t, p) = if n == 0 || textures.is_null() || priorities.is_null() {
        (&[][..], &[][..])
    } else {
        // SAFETY: non-null, and the caller guarantees `n` values.
        unsafe { (slice::from_raw_parts(textures, n as usize), slice::from_raw_parts(priorities, n as usize)) }
    };
    let r = ctx.prioritize_textures(t, p);
    ctx.record(r);
}

/// `glAreTexturesResident`: all textures are resident (the residences array is not touched).
///
/// # Safety
/// `textures` is null or points to `n` names; `residences` is unused.
pub unsafe fn glAreTexturesResident(ctx: &mut Context, n: GLsizei, textures: *const GLuint, _residences: *mut GLboolean) -> GLboolean {
    if n < 0 {
        ctx.error(GlError::invalid_value("glAreTexturesResident: negative count"));
        return 0;
    }
    let t = if n == 0 || textures.is_null() {
        &[][..]
    } else {
        // SAFETY: non-null, and the caller guarantees `n` names.
        unsafe { slice::from_raw_parts(textures, n as usize) }
    };
    match ctx.are_textures_resident(t) {
        Ok(b) => GLboolean::from(b),
        Err(e) => {
            ctx.error(e);
            0
        }
    }
}
