//! The imaging subset (GL_ARB_imaging) commands: color tables, convolution filters, histogram and minmax. gl-core:
//! `compat/imaging*.rs`. The extension spellings gl.xml gives no `<alias>` (the `EXT` / `SGI` queries, the `ARB`
//! `glGetn*` forms) are wrappers at the end.

use std::ffi::c_void;
use std::slice;

use gl_core::textures::{PixelDst, PixelSrc};
use gl_core::types::*;
use gl_core::{ClientMem, Context};

/// The source of an imaging image: an offset into the unpack buffer when one is bound, else client memory of `size`
/// bytes.
///
/// # Safety
/// `p` is null or (without a bound unpack buffer) points to `size` readable bytes that stay valid for `'a`.
unsafe fn src<'a>(ctx: &Context, p: *const c_void, size: usize) -> PixelSrc<'a> {
    if ctx.has_unpack_buffer() {
        PixelSrc::Offset(p as usize as u64)
    } else if p.is_null() {
        PixelSrc::None
    } else {
        // SAFETY: non-null, and the caller guarantees `size` readable bytes.
        PixelSrc::Client(unsafe { slice::from_raw_parts(p.cast::<u8>(), size) })
    }
}

/// The destination of a getter: an offset into the pack buffer when one is bound, else client memory of `size` bytes
/// (a `glGetn*` buffer smaller than that is reported by the command without writing: `limit`).
///
/// # Safety
/// `p` is null, an offset into the bound pack buffer, or points to `size` writable bytes (`limit` when smaller).
unsafe fn dst<'a>(ctx: &Context, p: *mut c_void, size: usize, limit: Option<GLsizei>) -> PixelDst<'a> {
    if ctx.has_pack_buffer() {
        PixelDst::Offset(p as usize as u64)
    } else if p.is_null() || limit.is_some_and(|l| usize::try_from(l).map_or(true, |l| l < size)) {
        PixelDst::None
    } else {
        // SAFETY: non-null, and the caller guarantees `size` writable bytes; the pack runs before the command returns.
        PixelDst::Deferred(unsafe { ClientMem::from_raw(p.cast::<u8>(), size) })
    }
}

/// `n` values at `p` as `f64` (null: none).
///
/// # Safety
/// `p` is null or points to `n` readable values.
unsafe fn values_f(p: *const GLfloat, n: usize) -> Vec<f64> {
    if p.is_null() {
        return Vec::new();
    }
    // SAFETY: non-null, and the caller guarantees `n` values.
    unsafe { slice::from_raw_parts(p, n) }.iter().map(|&v| f64::from(v)).collect()
}

/// # Safety
/// `p` is null or points to `n` readable values.
unsafe fn values_i(p: *const GLint, n: usize) -> Vec<f64> {
    if p.is_null() {
        return Vec::new();
    }
    // SAFETY: non-null, and the caller guarantees `n` values.
    unsafe { slice::from_raw_parts(p, n) }.iter().map(|&v| f64::from(v)).collect()
}

/// Writes query results (`int`: as integers).
///
/// # Safety
/// `out` is null or points to room for `v.len()` values.
unsafe fn write_f(out: *mut GLfloat, v: &[f64]) {
    if !out.is_null() {
        for (i, &x) in v.iter().enumerate() {
            // SAFETY: the caller guarantees room for the values.
            unsafe { *out.add(i) = x as GLfloat };
        }
    }
}

/// # Safety
/// `out` is null or points to room for `v.len()` values.
unsafe fn write_i(out: *mut GLint, v: &[f64]) {
    if !out.is_null() {
        for (i, &x) in v.iter().enumerate() {
            // SAFETY: the caller guarantees room for the values.
            unsafe { *out.add(i) = x as GLint };
        }
    }
}

// -- color tables

/// `glColorTable`.
///
/// # Safety
/// `table` is null, an offset into the bound unpack buffer, or points to the image.
pub unsafe fn glColorTable(ctx: &mut Context, target: GLenum, internalformat: GLenum, width: GLsizei, format: GLenum, type_: GLenum, table: *const c_void) {
    let size = ctx.imaging_unpack_bytes(width, 1, format, type_);
    // SAFETY: forwarded contract.
    let s = unsafe { src(ctx, table, size) };
    let r = ctx.color_table(target, internalformat, width, format, type_, s);
    ctx.record(r);
}

/// `glColorSubTable`.
///
/// # Safety
/// `data` is null, an offset into the bound unpack buffer, or points to the image.
pub unsafe fn glColorSubTable(ctx: &mut Context, target: GLenum, start: GLsizei, count: GLsizei, format: GLenum, type_: GLenum, data: *const c_void) {
    let size = ctx.imaging_unpack_bytes(count, 1, format, type_);
    // SAFETY: forwarded contract.
    let s = unsafe { src(ctx, data, size) };
    let r = ctx.color_sub_table(target, start, count, format, type_, s);
    ctx.record(r);
}

/// `glCopyColorTable`.
pub fn glCopyColorTable(ctx: &mut Context, target: GLenum, internalformat: GLenum, x: GLint, y: GLint, width: GLsizei) {
    let r = ctx.copy_color_table(target, internalformat, x, y, width);
    ctx.record(r);
}

/// `glCopyColorSubTable`.
pub fn glCopyColorSubTable(ctx: &mut Context, target: GLenum, start: GLsizei, x: GLint, y: GLint, width: GLsizei) {
    let r = ctx.copy_color_sub_table(target, start, x, y, width);
    ctx.record(r);
}

/// `glColorTableParameterfv`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glColorTableParameterfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values_f(params, Context::color_table_parameter_count(pname)) };
    let r = ctx.color_table_parameter("glColorTableParameterfv", target, pname, &v);
    ctx.record(r);
}

/// `glColorTableParameteriv`.
///
/// # Safety
/// `params` is null or points to four values.
pub unsafe fn glColorTableParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values_i(params, Context::color_table_parameter_count(pname)) };
    let r = ctx.color_table_parameter("glColorTableParameteriv", target, pname, &v);
    ctx.record(r);
}

/// `glGetColorTableParameterfv`.
///
/// # Safety
/// `params` is null or points to room for the values.
pub unsafe fn glGetColorTableParameterfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_color_table_parameter("glGetColorTableParameterfv", target, pname, false) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_f(params, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetColorTableParameteriv`.
///
/// # Safety
/// `params` is null or points to room for the values.
pub unsafe fn glGetColorTableParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_color_table_parameter("glGetColorTableParameteriv", target, pname, true) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_i(params, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetColorTable`.
///
/// # Safety
/// `table` is null, an offset into the bound pack buffer, or points to room for the table.
pub unsafe fn glGetColorTable(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, table: *mut c_void) {
    let size = ctx.color_table_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let d = unsafe { dst(ctx, table, size, None) };
    let r = ctx.get_color_table("glGetColorTable", target, format, type_, None, d);
    ctx.record(r);
}

/// `glGetnColorTable`.
///
/// # Safety
/// `table` is null, an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnColorTable(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, buf_size: GLsizei, table: *mut c_void) {
    let size = ctx.color_table_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let d = unsafe { dst(ctx, table, size, Some(buf_size)) };
    let r = ctx.get_color_table("glGetnColorTable", target, format, type_, Some(buf_size), d);
    ctx.record(r);
}

// -- convolution

/// `glConvolutionFilter1D`.
///
/// # Safety
/// `image` is null, an offset into the bound unpack buffer, or points to the image.
pub unsafe fn glConvolutionFilter1D(ctx: &mut Context, target: GLenum, internalformat: GLenum, width: GLsizei, format: GLenum, type_: GLenum, image: *const c_void) {
    let size = ctx.imaging_unpack_bytes(width, 1, format, type_);
    // SAFETY: forwarded contract.
    let s = unsafe { src(ctx, image, size) };
    let r = ctx.convolution_filter_1d(target, internalformat, width, format, type_, s);
    ctx.record(r);
}

/// `glConvolutionFilter2D`.
///
/// # Safety
/// `image` is null, an offset into the bound unpack buffer, or points to the image.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glConvolutionFilter2D(ctx: &mut Context, target: GLenum, internalformat: GLenum, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, image: *const c_void) {
    let size = ctx.imaging_unpack_bytes(width, height, format, type_);
    // SAFETY: forwarded contract.
    let s = unsafe { src(ctx, image, size) };
    let r = ctx.convolution_filter_2d(target, internalformat, width, height, format, type_, s);
    ctx.record(r);
}

/// `glSeparableFilter2D`.
///
/// # Safety
/// `row` and `column` are null, offsets into the bound unpack buffer, or point to the images.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glSeparableFilter2D(ctx: &mut Context, target: GLenum, internalformat: GLenum, width: GLsizei, height: GLsizei, format: GLenum, type_: GLenum, row: *const c_void, column: *const c_void) {
    let (rs, cs) = (ctx.imaging_unpack_bytes(width, 1, format, type_), ctx.imaging_unpack_bytes(height, 1, format, type_));
    // SAFETY: forwarded contract.
    let (r_src, c_src) = unsafe { (src(ctx, row, rs), src(ctx, column, cs)) };
    let r = ctx.separable_filter_2d(target, internalformat, width, height, format, type_, r_src, c_src);
    ctx.record(r);
}

/// `glCopyConvolutionFilter1D`.
pub fn glCopyConvolutionFilter1D(ctx: &mut Context, target: GLenum, internalformat: GLenum, x: GLint, y: GLint, width: GLsizei) {
    let r = ctx.copy_convolution_filter_1d(target, internalformat, x, y, width);
    ctx.record(r);
}

/// `glCopyConvolutionFilter2D`.
pub fn glCopyConvolutionFilter2D(ctx: &mut Context, target: GLenum, internalformat: GLenum, x: GLint, y: GLint, width: GLsizei, height: GLsizei) {
    let r = ctx.copy_convolution_filter_2d(target, internalformat, x, y, width, height);
    ctx.record(r);
}

/// `glConvolutionParameterf`.
pub fn glConvolutionParameterf(ctx: &mut Context, target: GLenum, pname: GLenum, params: GLfloat) {
    let r = ctx.convolution_parameter("glConvolutionParameterf", target, pname, &[f64::from(params)], false, false);
    ctx.record(r);
}

/// `glConvolutionParameteri`.
pub fn glConvolutionParameteri(ctx: &mut Context, target: GLenum, pname: GLenum, params: GLint) {
    let r = ctx.convolution_parameter("glConvolutionParameteri", target, pname, &[f64::from(params)], false, true);
    ctx.record(r);
}

/// `glConvolutionParameterfv`.
///
/// # Safety
/// `params` is null or points to the values of `pname` (four for the border color, scale and bias).
pub unsafe fn glConvolutionParameterfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLfloat) {
    // SAFETY: forwarded contract.
    let v = unsafe { values_f(params, Context::convolution_parameter_count(pname)) };
    let r = ctx.convolution_parameter("glConvolutionParameterfv", target, pname, &v, true, false);
    ctx.record(r);
}

/// `glConvolutionParameteriv`.
///
/// # Safety
/// `params` is null or points to the values of `pname` (four for the border color, scale and bias).
pub unsafe fn glConvolutionParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *const GLint) {
    // SAFETY: forwarded contract.
    let v = unsafe { values_i(params, Context::convolution_parameter_count(pname)) };
    let r = ctx.convolution_parameter("glConvolutionParameteriv", target, pname, &v, true, true);
    ctx.record(r);
}

/// `glGetConvolutionParameterfv`.
///
/// # Safety
/// `params` is null or points to room for the values.
pub unsafe fn glGetConvolutionParameterfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_convolution_parameter("glGetConvolutionParameterfv", target, pname, false) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_f(params, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetConvolutionParameteriv`.
///
/// # Safety
/// `params` is null or points to room for the values.
pub unsafe fn glGetConvolutionParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_convolution_parameter("glGetConvolutionParameteriv", target, pname, true) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_i(params, &v) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetConvolutionFilter`.
///
/// # Safety
/// `image` is null, an offset into the bound pack buffer, or points to room for the filter.
pub unsafe fn glGetConvolutionFilter(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, image: *mut c_void) {
    let size = ctx.convolution_filter_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let d = unsafe { dst(ctx, image, size, None) };
    let r = ctx.get_convolution_filter("glGetConvolutionFilter", target, format, type_, None, d);
    ctx.record(r);
}

/// `glGetnConvolutionFilter`.
///
/// # Safety
/// `image` is null, an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnConvolutionFilter(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, buf_size: GLsizei, image: *mut c_void) {
    let size = ctx.convolution_filter_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let d = unsafe { dst(ctx, image, size, Some(buf_size)) };
    let r = ctx.get_convolution_filter("glGetnConvolutionFilter", target, format, type_, Some(buf_size), d);
    ctx.record(r);
}

/// `glGetSeparableFilter` (the span argument is unused).
///
/// # Safety
/// `row` and `column` are null, offsets into the bound pack buffer, or point to room for the filters.
pub unsafe fn glGetSeparableFilter(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, row: *mut c_void, column: *mut c_void, _span: *mut c_void) {
    let (rs, cs) = ctx.separable_filter_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let (r_dst, c_dst) = unsafe { (dst(ctx, row, rs, None), dst(ctx, column, cs, None)) };
    let r = ctx.get_separable_filter("glGetSeparableFilter", target, format, type_, None, r_dst, c_dst);
    ctx.record(r);
}

/// `glGetnSeparableFilter` (the span argument is unused).
///
/// # Safety
/// `row` and `column` are null, offsets into the bound pack buffer, or point to `rowBufSize` / `columnBufSize`
/// writable bytes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn glGetnSeparableFilter(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, row_buf_size: GLsizei, row: *mut c_void, column_buf_size: GLsizei, column: *mut c_void, _span: *mut c_void) {
    let (rs, cs) = ctx.separable_filter_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let (r_dst, c_dst) = unsafe { (dst(ctx, row, rs, Some(row_buf_size)), dst(ctx, column, cs, Some(column_buf_size))) };
    let r = ctx.get_separable_filter("glGetnSeparableFilter", target, format, type_, Some((row_buf_size, column_buf_size)), r_dst, c_dst);
    ctx.record(r);
}

// -- histogram and minmax

/// `glHistogram`.
pub fn glHistogram(ctx: &mut Context, target: GLenum, width: GLsizei, internalformat: GLenum, sink: GLboolean) {
    let r = ctx.histogram(target, width, internalformat, sink != 0);
    ctx.record(r);
}

/// `glResetHistogram`.
pub fn glResetHistogram(ctx: &mut Context, target: GLenum) {
    let r = ctx.reset_histogram(target);
    ctx.record(r);
}

/// `glGetHistogram`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to room for the histogram.
pub unsafe fn glGetHistogram(ctx: &mut Context, target: GLenum, reset: GLboolean, format: GLenum, type_: GLenum, values: *mut c_void) {
    let size = ctx.histogram_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let d = unsafe { dst(ctx, values, size, None) };
    let r = ctx.get_histogram("glGetHistogram", target, reset != 0, format, type_, None, d);
    ctx.record(r);
}

/// `glGetnHistogram`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnHistogram(ctx: &mut Context, target: GLenum, reset: GLboolean, format: GLenum, type_: GLenum, buf_size: GLsizei, values: *mut c_void) {
    let size = ctx.histogram_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let d = unsafe { dst(ctx, values, size, Some(buf_size)) };
    let r = ctx.get_histogram("glGetnHistogram", target, reset != 0, format, type_, Some(buf_size), d);
    ctx.record(r);
}

/// `glGetHistogramParameterfv`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetHistogramParameterfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_histogram_parameter("glGetHistogramParameterfv", target, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_f(params, &[v as f64]) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetHistogramParameteriv`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetHistogramParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_histogram_parameter("glGetHistogramParameteriv", target, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_i(params, &[v as f64]) },
        Err(e) => ctx.error(e),
    }
}

/// `glMinmax`.
pub fn glMinmax(ctx: &mut Context, target: GLenum, internalformat: GLenum, sink: GLboolean) {
    let r = ctx.minmax(target, internalformat, sink != 0);
    ctx.record(r);
}

/// `glResetMinmax`.
pub fn glResetMinmax(ctx: &mut Context, target: GLenum) {
    let r = ctx.reset_minmax(target);
    ctx.record(r);
}

/// `glGetMinmax`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to room for the two groups.
pub unsafe fn glGetMinmax(ctx: &mut Context, target: GLenum, reset: GLboolean, format: GLenum, type_: GLenum, values: *mut c_void) {
    let size = ctx.minmax_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let d = unsafe { dst(ctx, values, size, None) };
    let r = ctx.get_minmax("glGetMinmax", target, reset != 0, format, type_, None, d);
    ctx.record(r);
}

/// `glGetnMinmax`.
///
/// # Safety
/// `values` is null, an offset into the bound pack buffer, or points to `bufSize` writable bytes.
pub unsafe fn glGetnMinmax(ctx: &mut Context, target: GLenum, reset: GLboolean, format: GLenum, type_: GLenum, buf_size: GLsizei, values: *mut c_void) {
    let size = ctx.minmax_pack_bytes(target, format, type_);
    // SAFETY: forwarded contract.
    let d = unsafe { dst(ctx, values, size, Some(buf_size)) };
    let r = ctx.get_minmax("glGetnMinmax", target, reset != 0, format, type_, Some(buf_size), d);
    ctx.record(r);
}

/// `glGetMinmaxParameterfv`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetMinmaxParameterfv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    match ctx.get_minmax_parameter("glGetMinmaxParameterfv", target, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_f(params, &[v as f64]) },
        Err(e) => ctx.error(e),
    }
}

/// `glGetMinmaxParameteriv`.
///
/// # Safety
/// `params` is null or points to room for one value.
pub unsafe fn glGetMinmaxParameteriv(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    match ctx.get_minmax_parameter("glGetMinmaxParameteriv", target, pname) {
        // SAFETY: forwarded contract.
        Ok(v) => unsafe { write_i(params, &[v as f64]) },
        Err(e) => ctx.error(e),
    }
}

// -- spellings without a gl.xml alias

/// `glGetColorTableSGI`.
///
/// # Safety
/// As [`glGetColorTable`].
pub unsafe fn glGetColorTableSGI(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, table: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetColorTable(ctx, target, format, type_, table) }
}

/// `glGetColorTableParameterfvSGI`.
///
/// # Safety
/// As [`glGetColorTableParameterfv`].
pub unsafe fn glGetColorTableParameterfvSGI(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { glGetColorTableParameterfv(ctx, target, pname, params) }
}

/// `glGetColorTableParameterivSGI`.
///
/// # Safety
/// As [`glGetColorTableParameteriv`].
pub unsafe fn glGetColorTableParameterivSGI(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { glGetColorTableParameteriv(ctx, target, pname, params) }
}

/// `glGetnColorTableARB`.
///
/// # Safety
/// As [`glGetnColorTable`].
pub unsafe fn glGetnColorTableARB(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, buf_size: GLsizei, table: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetnColorTable(ctx, target, format, type_, buf_size, table) }
}

/// `glGetConvolutionFilterEXT`.
///
/// # Safety
/// As [`glGetConvolutionFilter`].
pub unsafe fn glGetConvolutionFilterEXT(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, image: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetConvolutionFilter(ctx, target, format, type_, image) }
}

/// `glGetnConvolutionFilterARB`.
///
/// # Safety
/// As [`glGetnConvolutionFilter`].
pub unsafe fn glGetnConvolutionFilterARB(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, buf_size: GLsizei, image: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetnConvolutionFilter(ctx, target, format, type_, buf_size, image) }
}

/// `glGetConvolutionParameterfvEXT`.
///
/// # Safety
/// As [`glGetConvolutionParameterfv`].
pub unsafe fn glGetConvolutionParameterfvEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { glGetConvolutionParameterfv(ctx, target, pname, params) }
}

/// `glGetConvolutionParameterivEXT`.
///
/// # Safety
/// As [`glGetConvolutionParameteriv`].
pub unsafe fn glGetConvolutionParameterivEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { glGetConvolutionParameteriv(ctx, target, pname, params) }
}

/// `glGetSeparableFilterEXT`.
///
/// # Safety
/// As [`glGetSeparableFilter`].
pub unsafe fn glGetSeparableFilterEXT(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, row: *mut c_void, column: *mut c_void, span: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetSeparableFilter(ctx, target, format, type_, row, column, span) }
}

/// `glGetnSeparableFilterARB`.
///
/// # Safety
/// As [`glGetnSeparableFilter`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn glGetnSeparableFilterARB(ctx: &mut Context, target: GLenum, format: GLenum, type_: GLenum, row_buf_size: GLsizei, row: *mut c_void, column_buf_size: GLsizei, column: *mut c_void, span: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetnSeparableFilter(ctx, target, format, type_, row_buf_size, row, column_buf_size, column, span) }
}

/// `glGetHistogramEXT`.
///
/// # Safety
/// As [`glGetHistogram`].
pub unsafe fn glGetHistogramEXT(ctx: &mut Context, target: GLenum, reset: GLboolean, format: GLenum, type_: GLenum, values: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetHistogram(ctx, target, reset, format, type_, values) }
}

/// `glGetnHistogramARB`.
///
/// # Safety
/// As [`glGetnHistogram`].
pub unsafe fn glGetnHistogramARB(ctx: &mut Context, target: GLenum, reset: GLboolean, format: GLenum, type_: GLenum, buf_size: GLsizei, values: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetnHistogram(ctx, target, reset, format, type_, buf_size, values) }
}

/// `glGetHistogramParameterfvEXT`.
///
/// # Safety
/// As [`glGetHistogramParameterfv`].
pub unsafe fn glGetHistogramParameterfvEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { glGetHistogramParameterfv(ctx, target, pname, params) }
}

/// `glGetHistogramParameterivEXT`.
///
/// # Safety
/// As [`glGetHistogramParameteriv`].
pub unsafe fn glGetHistogramParameterivEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { glGetHistogramParameteriv(ctx, target, pname, params) }
}

/// `glGetMinmaxEXT`.
///
/// # Safety
/// As [`glGetMinmax`].
pub unsafe fn glGetMinmaxEXT(ctx: &mut Context, target: GLenum, reset: GLboolean, format: GLenum, type_: GLenum, values: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetMinmax(ctx, target, reset, format, type_, values) }
}

/// `glGetnMinmaxARB`.
///
/// # Safety
/// As [`glGetnMinmax`].
pub unsafe fn glGetnMinmaxARB(ctx: &mut Context, target: GLenum, reset: GLboolean, format: GLenum, type_: GLenum, buf_size: GLsizei, values: *mut c_void) {
    // SAFETY: forwarded contract.
    unsafe { glGetnMinmax(ctx, target, reset, format, type_, buf_size, values) }
}

/// `glGetMinmaxParameterfvEXT`.
///
/// # Safety
/// As [`glGetMinmaxParameterfv`].
pub unsafe fn glGetMinmaxParameterfvEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLfloat) {
    // SAFETY: forwarded contract.
    unsafe { glGetMinmaxParameterfv(ctx, target, pname, params) }
}

/// `glGetMinmaxParameterivEXT`.
///
/// # Safety
/// As [`glGetMinmaxParameteriv`].
pub unsafe fn glGetMinmaxParameterivEXT(ctx: &mut Context, target: GLenum, pname: GLenum, params: *mut GLint) {
    // SAFETY: forwarded contract.
    unsafe { glGetMinmaxParameteriv(ctx, target, pname, params) }
}
