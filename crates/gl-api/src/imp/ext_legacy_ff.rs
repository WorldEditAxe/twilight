//! Compatibility-profile fixed-function commands of GL_EXT_coordinate_frame: the tangent and binormal setters
//! (`glTangent3*EXT`, `glBinormal3*EXT`) and pointers, the GL_INTEL_parallel_arrays and GL_IBM_vertex_array_lists
//! pointer commands, the GL_SUN_global_alpha factors, glTbufferMask3DFX, and the vertex weighting, vertex blend and
//! matrix palette commands, and the GL_SUN_triangle_list replacement codes and GL_SUN_mesh_array commands. The state
//! lives in `gl_core::legacy_ff`.
#![allow(non_snake_case)]

use std::ffi::c_void;

use gl_core::enums::GL_UNSIGNED_BYTE;
use gl_core::legacy_ff::ArrayKind;
use gl_core::types::*;
use gl_core::{Context, GlError};

/// The first `n` entries of a pointer array (none when the pointer is null).
///
/// # Safety
/// `pointer` is null or points to at least `n` pointers.
unsafe fn pointer_array(pointer: *const *const c_void, n: usize) -> Vec<usize> {
    if pointer.is_null() {
        return Vec::new();
    }
    // SAFETY: the caller guarantees `n` readable entries.
    (0..n).map(|c| unsafe { *pointer.add(c) } as usize).collect()
}

/// `glTangent3bEXT`.
pub fn glTangent3bEXT(ctx: &mut Context, x: GLbyte, y: GLbyte, z: GLbyte) {
    let r = ctx.coordinate_frame_cmd("glTangent3bEXT", false, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glTangent3bvEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glTangent3bvEXT(ctx: &mut Context, v: *const GLbyte) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glTangent3bvEXT", false, c.map(f64::from));
    ctx.record(r);
}

/// `glTangent3sEXT`.
pub fn glTangent3sEXT(ctx: &mut Context, x: GLshort, y: GLshort, z: GLshort) {
    let r = ctx.coordinate_frame_cmd("glTangent3sEXT", false, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glTangent3svEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glTangent3svEXT(ctx: &mut Context, v: *const GLshort) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glTangent3svEXT", false, c.map(f64::from));
    ctx.record(r);
}

/// `glTangent3iEXT`.
pub fn glTangent3iEXT(ctx: &mut Context, x: GLint, y: GLint, z: GLint) {
    let r = ctx.coordinate_frame_cmd("glTangent3iEXT", false, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glTangent3ivEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glTangent3ivEXT(ctx: &mut Context, v: *const GLint) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glTangent3ivEXT", false, c.map(f64::from));
    ctx.record(r);
}

/// `glTangent3fEXT`.
pub fn glTangent3fEXT(ctx: &mut Context, x: GLfloat, y: GLfloat, z: GLfloat) {
    let r = ctx.coordinate_frame_cmd("glTangent3fEXT", false, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glTangent3fvEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glTangent3fvEXT(ctx: &mut Context, v: *const GLfloat) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glTangent3fvEXT", false, c.map(f64::from));
    ctx.record(r);
}

/// `glTangent3dEXT`.
pub fn glTangent3dEXT(ctx: &mut Context, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.coordinate_frame_cmd("glTangent3dEXT", false, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glTangent3dvEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glTangent3dvEXT(ctx: &mut Context, v: *const GLdouble) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glTangent3dvEXT", false, c.map(f64::from));
    ctx.record(r);
}

/// `glBinormal3bEXT`.
pub fn glBinormal3bEXT(ctx: &mut Context, x: GLbyte, y: GLbyte, z: GLbyte) {
    let r = ctx.coordinate_frame_cmd("glBinormal3bEXT", true, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glBinormal3bvEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glBinormal3bvEXT(ctx: &mut Context, v: *const GLbyte) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glBinormal3bvEXT", true, c.map(f64::from));
    ctx.record(r);
}

/// `glBinormal3sEXT`.
pub fn glBinormal3sEXT(ctx: &mut Context, x: GLshort, y: GLshort, z: GLshort) {
    let r = ctx.coordinate_frame_cmd("glBinormal3sEXT", true, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glBinormal3svEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glBinormal3svEXT(ctx: &mut Context, v: *const GLshort) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glBinormal3svEXT", true, c.map(f64::from));
    ctx.record(r);
}

/// `glBinormal3iEXT`.
pub fn glBinormal3iEXT(ctx: &mut Context, x: GLint, y: GLint, z: GLint) {
    let r = ctx.coordinate_frame_cmd("glBinormal3iEXT", true, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glBinormal3ivEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glBinormal3ivEXT(ctx: &mut Context, v: *const GLint) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glBinormal3ivEXT", true, c.map(f64::from));
    ctx.record(r);
}

/// `glBinormal3fEXT`.
pub fn glBinormal3fEXT(ctx: &mut Context, x: GLfloat, y: GLfloat, z: GLfloat) {
    let r = ctx.coordinate_frame_cmd("glBinormal3fEXT", true, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glBinormal3fvEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glBinormal3fvEXT(ctx: &mut Context, v: *const GLfloat) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glBinormal3fvEXT", true, c.map(f64::from));
    ctx.record(r);
}

/// `glBinormal3dEXT`.
pub fn glBinormal3dEXT(ctx: &mut Context, x: GLdouble, y: GLdouble, z: GLdouble) {
    let r = ctx.coordinate_frame_cmd("glBinormal3dEXT", true, [f64::from(x), f64::from(y), f64::from(z)]);
    ctx.record(r);
}

/// `glBinormal3dvEXT`.
///
/// # Safety
/// `v` points to three values.
pub unsafe fn glBinormal3dvEXT(ctx: &mut Context, v: *const GLdouble) {
    // SAFETY: the caller guarantees three readable values at `v`.
    let c = unsafe { [*v, *v.add(1), *v.add(2)] };
    let r = ctx.coordinate_frame_cmd("glBinormal3dvEXT", true, c.map(f64::from));
    ctx.record(r);
}
/// `glTangentPointerEXT`.
pub fn glTangentPointerEXT(ctx: &mut Context, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.coordinate_frame_pointer("glTangentPointerEXT", false, type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glBinormalPointerEXT`.
pub fn glBinormalPointerEXT(ctx: &mut Context, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.coordinate_frame_pointer("glBinormalPointerEXT", true, type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glVertexPointervINTEL`.
///
/// # Safety
/// `pointer` is null or points to `size` pointers (2 to 4 of them are read).
pub unsafe fn glVertexPointervINTEL(ctx: &mut Context, size: GLint, type_: GLenum, pointer: *const *const c_void) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    // SAFETY: forwarded contract.
    let pointers = unsafe { pointer_array(pointer, n) };
    let r = ctx.parallel_pointer("glVertexPointervINTEL", ArrayKind::Vertex, size, type_, pointers, pointer as usize);
    ctx.record(r);
}

/// `glNormalPointervINTEL`.
///
/// # Safety
/// `pointer` is null or points to three pointers.
pub unsafe fn glNormalPointervINTEL(ctx: &mut Context, type_: GLenum, pointer: *const *const c_void) {
    // SAFETY: forwarded contract.
    let pointers = unsafe { pointer_array(pointer, 3) };
    let r = ctx.parallel_pointer("glNormalPointervINTEL", ArrayKind::Normal, 3, type_, pointers, pointer as usize);
    ctx.record(r);
}

/// `glColorPointervINTEL`.
///
/// # Safety
/// `pointer` is null or points to `size` pointers (3 or 4 of them are read).
pub unsafe fn glColorPointervINTEL(ctx: &mut Context, size: GLint, type_: GLenum, pointer: *const *const c_void) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    // SAFETY: forwarded contract.
    let pointers = unsafe { pointer_array(pointer, n) };
    let r = ctx.parallel_pointer("glColorPointervINTEL", ArrayKind::Color, size, type_, pointers, pointer as usize);
    ctx.record(r);
}

/// `glTexCoordPointervINTEL`.
///
/// # Safety
/// `pointer` is null or points to `size` pointers (1 to 4 of them are read).
pub unsafe fn glTexCoordPointervINTEL(ctx: &mut Context, size: GLint, type_: GLenum, pointer: *const *const c_void) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    // SAFETY: forwarded contract.
    let pointers = unsafe { pointer_array(pointer, n) };
    let r = ctx.parallel_pointer("glTexCoordPointervINTEL", ArrayKind::TexCoord, size, type_, pointers, pointer as usize);
    ctx.record(r);
}

/// `glVertexPointerListIBM`.
pub fn glVertexPointerListIBM(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLint, pointer: *const *const c_void, ptrstride: GLint) {
    let r = ctx.array_list_pointer("glVertexPointerListIBM", ArrayKind::Vertex, size, type_, stride, pointer as usize, ptrstride);
    ctx.record(r);
}

/// `glNormalPointerListIBM`.
pub fn glNormalPointerListIBM(ctx: &mut Context, type_: GLenum, stride: GLint, pointer: *const *const c_void, ptrstride: GLint) {
    let r = ctx.array_list_pointer("glNormalPointerListIBM", ArrayKind::Normal, 3, type_, stride, pointer as usize, ptrstride);
    ctx.record(r);
}

/// `glColorPointerListIBM`.
pub fn glColorPointerListIBM(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLint, pointer: *const *const c_void, ptrstride: GLint) {
    let r = ctx.array_list_pointer("glColorPointerListIBM", ArrayKind::Color, size, type_, stride, pointer as usize, ptrstride);
    ctx.record(r);
}

/// `glSecondaryColorPointerListIBM`.
pub fn glSecondaryColorPointerListIBM(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLint, pointer: *const *const c_void, ptrstride: GLint) {
    let r = ctx.array_list_pointer("glSecondaryColorPointerListIBM", ArrayKind::SecondaryColor, size, type_, stride, pointer as usize, ptrstride);
    ctx.record(r);
}

/// `glIndexPointerListIBM`.
pub fn glIndexPointerListIBM(ctx: &mut Context, type_: GLenum, stride: GLint, pointer: *const *const c_void, ptrstride: GLint) {
    let r = ctx.array_list_pointer("glIndexPointerListIBM", ArrayKind::Index, 1, type_, stride, pointer as usize, ptrstride);
    ctx.record(r);
}

/// `glTexCoordPointerListIBM`.
pub fn glTexCoordPointerListIBM(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLint, pointer: *const *const c_void, ptrstride: GLint) {
    let r = ctx.array_list_pointer("glTexCoordPointerListIBM", ArrayKind::TexCoord, size, type_, stride, pointer as usize, ptrstride);
    ctx.record(r);
}

/// `glFogCoordPointerListIBM`.
pub fn glFogCoordPointerListIBM(ctx: &mut Context, type_: GLenum, stride: GLint, pointer: *const *const c_void, ptrstride: GLint) {
    let r = ctx.array_list_pointer("glFogCoordPointerListIBM", ArrayKind::FogCoord, 1, type_, stride, pointer as usize, ptrstride);
    ctx.record(r);
}

/// `glEdgeFlagPointerListIBM`.
pub fn glEdgeFlagPointerListIBM(ctx: &mut Context, stride: GLint, pointer: *const *const GLboolean, ptrstride: GLint) {
    let r = ctx.array_list_pointer("glEdgeFlagPointerListIBM", ArrayKind::EdgeFlag, 1, GL_UNSIGNED_BYTE, stride, pointer as usize, ptrstride);
    ctx.record(r);
}

/// `glGlobalAlphaFactorbSUN`.
pub fn glGlobalAlphaFactorbSUN(ctx: &mut Context, factor: GLbyte) {
    let r = ctx.global_alpha_factor_cmd("glGlobalAlphaFactorbSUN", f64::from(factor));
    ctx.record(r);
}

/// `glGlobalAlphaFactorsSUN`.
pub fn glGlobalAlphaFactorsSUN(ctx: &mut Context, factor: GLshort) {
    let r = ctx.global_alpha_factor_cmd("glGlobalAlphaFactorsSUN", f64::from(factor));
    ctx.record(r);
}

/// `glGlobalAlphaFactoriSUN`.
pub fn glGlobalAlphaFactoriSUN(ctx: &mut Context, factor: GLint) {
    let r = ctx.global_alpha_factor_cmd("glGlobalAlphaFactoriSUN", f64::from(factor));
    ctx.record(r);
}

/// `glGlobalAlphaFactorfSUN`.
pub fn glGlobalAlphaFactorfSUN(ctx: &mut Context, factor: GLfloat) {
    let r = ctx.global_alpha_factor_cmd("glGlobalAlphaFactorfSUN", f64::from(factor));
    ctx.record(r);
}

/// `glGlobalAlphaFactordSUN`.
pub fn glGlobalAlphaFactordSUN(ctx: &mut Context, factor: GLdouble) {
    let r = ctx.global_alpha_factor_cmd("glGlobalAlphaFactordSUN", f64::from(factor));
    ctx.record(r);
}

/// `glGlobalAlphaFactorubSUN`.
pub fn glGlobalAlphaFactorubSUN(ctx: &mut Context, factor: GLubyte) {
    let r = ctx.global_alpha_factor_cmd("glGlobalAlphaFactorubSUN", f64::from(factor));
    ctx.record(r);
}

/// `glGlobalAlphaFactorusSUN`.
pub fn glGlobalAlphaFactorusSUN(ctx: &mut Context, factor: GLushort) {
    let r = ctx.global_alpha_factor_cmd("glGlobalAlphaFactorusSUN", f64::from(factor));
    ctx.record(r);
}

/// `glGlobalAlphaFactoruiSUN`.
pub fn glGlobalAlphaFactoruiSUN(ctx: &mut Context, factor: GLuint) {
    let r = ctx.global_alpha_factor_cmd("glGlobalAlphaFactoruiSUN", f64::from(factor));
    ctx.record(r);
}

/// `glTbufferMask3DFX`.
pub fn glTbufferMask3DFX(ctx: &mut Context, mask: GLuint) {
    let r = ctx.tbuffer_mask_cmd(mask);
    ctx.record(r);
}

/// `glVertexWeightfEXT`.
pub fn glVertexWeightfEXT(ctx: &mut Context, weight: GLfloat) {
    let r = ctx.vertex_weight_cmd(f64::from(weight));
    ctx.record(r);
}

/// `glVertexWeightfvEXT`.
///
/// # Safety
/// `weight` is null or points to one value.
pub unsafe fn glVertexWeightfvEXT(ctx: &mut Context, weight: *const GLfloat) {
    if weight.is_null() {
        return ctx.record(Err(GlError::invalid_value("glVertexWeightfvEXT: null weight")));
    }
    // SAFETY: forwarded contract (one value).
    let w = unsafe { *weight };
    let r = ctx.vertex_weight_cmd(f64::from(w));
    ctx.record(r);
}

/// `glVertexWeightPointerEXT`.
pub fn glVertexWeightPointerEXT(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.vertex_weight_pointer_cmd(size, type_, stride, pointer as usize);
    ctx.record(r);
}

/// Reads `n` values of a weight or index vector (none when the pointer is null).
///
/// # Safety
/// `values` is null or points to at least `n` values of `T`.
unsafe fn read_values<T: Copy + Into<f64>>(values: *const T, n: usize) -> Vec<f64> {
    if values.is_null() {
        return Vec::new();
    }
    // SAFETY: forwarded contract.
    (0..n).map(|i| unsafe { *values.add(i) }.into()).collect()
}


/// `glWeightPointerARB`.
pub fn glWeightPointerARB(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.weight_pointer_cmd("glWeightPointerARB", size, type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glVertexBlendARB`.
pub fn glVertexBlendARB(ctx: &mut Context, count: GLint) {
    let r = ctx.vertex_blend_cmd(count);
    ctx.record(r);
}

/// `glCurrentPaletteMatrixARB`.
pub fn glCurrentPaletteMatrixARB(ctx: &mut Context, index: GLint) {
    let r = ctx.current_palette_cmd(index);
    ctx.record(r);
}


/// `glMatrixIndexPointerARB`.
pub fn glMatrixIndexPointerARB(ctx: &mut Context, size: GLint, type_: GLenum, stride: GLsizei, pointer: *const c_void) {
    let r = ctx.matrix_index_pointer_cmd(size, type_, stride, pointer as usize);
    ctx.record(r);
}

/// `glWeightbvARB`.
///
/// # Safety
/// `weights` is null or points to `size` values.
pub unsafe fn glWeightbvARB(ctx: &mut Context, size: GLint, weights: *const GLbyte) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glWeightbvARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let w = unsafe { read_values(weights, n) };
    let r = if w.is_empty() { Err(GlError::invalid_value("glWeightbvARB: null weights")) } else { ctx.weights_cmd("glWeightbvARB", &w) };
    ctx.record(r);
}

/// `glWeightubvARB`.
///
/// # Safety
/// `weights` is null or points to `size` values.
pub unsafe fn glWeightubvARB(ctx: &mut Context, size: GLint, weights: *const GLubyte) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glWeightubvARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let w = unsafe { read_values(weights, n) };
    let r = if w.is_empty() { Err(GlError::invalid_value("glWeightubvARB: null weights")) } else { ctx.weights_cmd("glWeightubvARB", &w) };
    ctx.record(r);
}

/// `glWeightsvARB`.
///
/// # Safety
/// `weights` is null or points to `size` values.
pub unsafe fn glWeightsvARB(ctx: &mut Context, size: GLint, weights: *const GLshort) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glWeightsvARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let w = unsafe { read_values(weights, n) };
    let r = if w.is_empty() { Err(GlError::invalid_value("glWeightsvARB: null weights")) } else { ctx.weights_cmd("glWeightsvARB", &w) };
    ctx.record(r);
}

/// `glWeightusvARB`.
///
/// # Safety
/// `weights` is null or points to `size` values.
pub unsafe fn glWeightusvARB(ctx: &mut Context, size: GLint, weights: *const GLushort) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glWeightusvARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let w = unsafe { read_values(weights, n) };
    let r = if w.is_empty() { Err(GlError::invalid_value("glWeightusvARB: null weights")) } else { ctx.weights_cmd("glWeightusvARB", &w) };
    ctx.record(r);
}

/// `glWeightivARB`.
///
/// # Safety
/// `weights` is null or points to `size` values.
pub unsafe fn glWeightivARB(ctx: &mut Context, size: GLint, weights: *const GLint) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glWeightivARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let w = unsafe { read_values(weights, n) };
    let r = if w.is_empty() { Err(GlError::invalid_value("glWeightivARB: null weights")) } else { ctx.weights_cmd("glWeightivARB", &w) };
    ctx.record(r);
}

/// `glWeightuivARB`.
///
/// # Safety
/// `weights` is null or points to `size` values.
pub unsafe fn glWeightuivARB(ctx: &mut Context, size: GLint, weights: *const GLuint) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glWeightuivARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let w = unsafe { read_values(weights, n) };
    let r = if w.is_empty() { Err(GlError::invalid_value("glWeightuivARB: null weights")) } else { ctx.weights_cmd("glWeightuivARB", &w) };
    ctx.record(r);
}

/// `glWeightfvARB`.
///
/// # Safety
/// `weights` is null or points to `size` values.
pub unsafe fn glWeightfvARB(ctx: &mut Context, size: GLint, weights: *const GLfloat) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glWeightfvARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let w = unsafe { read_values(weights, n) };
    let r = if w.is_empty() { Err(GlError::invalid_value("glWeightfvARB: null weights")) } else { ctx.weights_cmd("glWeightfvARB", &w) };
    ctx.record(r);
}

/// `glWeightdvARB`.
///
/// # Safety
/// `weights` is null or points to `size` values.
pub unsafe fn glWeightdvARB(ctx: &mut Context, size: GLint, weights: *const GLdouble) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glWeightdvARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let w = unsafe { read_values(weights, n) };
    let r = if w.is_empty() { Err(GlError::invalid_value("glWeightdvARB: null weights")) } else { ctx.weights_cmd("glWeightdvARB", &w) };
    ctx.record(r);
}

/// `glMatrixIndexubvARB`.
///
/// # Safety
/// `indices` is null or points to `size` values.
pub unsafe fn glMatrixIndexubvARB(ctx: &mut Context, size: GLint, indices: *const GLubyte) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glMatrixIndexubvARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let v = unsafe { read_values(indices, n) };
    let r = if v.is_empty() { Err(GlError::invalid_value("glMatrixIndexubvARB: null indices")) } else { ctx.matrix_indices_cmd("glMatrixIndexubvARB", &v) };
    ctx.record(r);
}

/// `glMatrixIndexusvARB`.
///
/// # Safety
/// `indices` is null or points to `size` values.
pub unsafe fn glMatrixIndexusvARB(ctx: &mut Context, size: GLint, indices: *const GLushort) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glMatrixIndexusvARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let v = unsafe { read_values(indices, n) };
    let r = if v.is_empty() { Err(GlError::invalid_value("glMatrixIndexusvARB: null indices")) } else { ctx.matrix_indices_cmd("glMatrixIndexusvARB", &v) };
    ctx.record(r);
}

/// `glMatrixIndexuivARB`.
///
/// # Safety
/// `indices` is null or points to `size` values.
pub unsafe fn glMatrixIndexuivARB(ctx: &mut Context, size: GLint, indices: *const GLuint) {
    let n = if (1..=4).contains(&size) { size as usize } else { 0 };
    if n == 0 {
        return ctx.record(Err(GlError::invalid_value(format!("glMatrixIndexuivARB: invalid size {size}"))));
    }
    // SAFETY: forwarded contract.
    let v = unsafe { read_values(indices, n) };
    let r = if v.is_empty() { Err(GlError::invalid_value("glMatrixIndexuivARB: null indices")) } else { ctx.matrix_indices_cmd("glMatrixIndexuivARB", &v) };
    ctx.record(r);
}


/// `glReplacementCodeuiSUN`.
pub fn glReplacementCodeuiSUN(ctx: &mut Context, code: GLuint) {
    ctx.replacement_code_cmd(code);
}

/// `glReplacementCodeusSUN`.
pub fn glReplacementCodeusSUN(ctx: &mut Context, code: GLushort) {
    ctx.replacement_code_cmd(u32::from(code));
}

/// `glReplacementCodeubSUN`.
pub fn glReplacementCodeubSUN(ctx: &mut Context, code: GLubyte) {
    ctx.replacement_code_cmd(u32::from(code));
}

/// `glReplacementCodeuivSUN`.
///
/// # Safety
/// `code` is null or points to one value.
pub unsafe fn glReplacementCodeuivSUN(ctx: &mut Context, code: *const GLuint) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
}

/// `glReplacementCodeusvSUN`.
///
/// # Safety
/// `code` is null or points to one value.
pub unsafe fn glReplacementCodeusvSUN(ctx: &mut Context, code: *const GLushort) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
}

/// `glReplacementCodeubvSUN`.
///
/// # Safety
/// `code` is null or points to one value.
pub unsafe fn glReplacementCodeubvSUN(ctx: &mut Context, code: *const GLubyte) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
}

/// `glReplacementCodePointerSUN` (the registry takes a pointer to the array's pointer, `const void **`).
pub fn glReplacementCodePointerSUN(ctx: &mut Context, type_: GLenum, stride: GLsizei, pointer: *mut *const c_void) {
    // SAFETY: the application passes a pointer to one client address (as for every client array command).
    let address: *const c_void = if pointer.is_null() { std::ptr::null() } else { unsafe { *pointer } };
    let r = ctx.replacement_code_pointer_cmd(type_, stride, address as usize);
    ctx.record(r);
}

/// `glDrawMeshArraysSUN`.
pub fn glDrawMeshArraysSUN(ctx: &mut Context, mode: GLenum, first: GLint, count: GLsizei, width: GLsizei) {
    let r = ctx.draw_mesh_arrays_cmd(mode, first, count, width);
    ctx.record(r);
}

/// `glReplacementCodeuiColor3fVertex3fSUN`: the replacement code, then the vertex.
pub fn glReplacementCodeuiColor3fVertex3fSUN(ctx: &mut Context, code: GLuint, r: GLfloat, g: GLfloat, b: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    ctx.replacement_code_cmd(code);
    super::glColor3f(ctx, r, g, b);
    super::glVertex3f(ctx, x, y, z);
}

/// `glReplacementCodeuiColor4fNormal3fVertex3fSUN`: the replacement code, then the vertex.
pub fn glReplacementCodeuiColor4fNormal3fVertex3fSUN(ctx: &mut Context, code: GLuint, r: GLfloat, g: GLfloat, b: GLfloat, a: GLfloat, nx: GLfloat, ny: GLfloat, nz: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    ctx.replacement_code_cmd(code);
    super::glColor4f(ctx, r, g, b, a);
    super::glNormal3f(ctx, nx, ny, nz);
    super::glVertex3f(ctx, x, y, z);
}

/// `glReplacementCodeuiColor4ubVertex3fSUN`: the replacement code, then the vertex.
pub fn glReplacementCodeuiColor4ubVertex3fSUN(ctx: &mut Context, code: GLuint, r: GLubyte, g: GLubyte, b: GLubyte, a: GLubyte, x: GLfloat, y: GLfloat, z: GLfloat) {
    ctx.replacement_code_cmd(code);
    super::glColor4ub(ctx, r, g, b, a);
    super::glVertex3f(ctx, x, y, z);
}

/// `glReplacementCodeuiNormal3fVertex3fSUN`: the replacement code, then the vertex.
pub fn glReplacementCodeuiNormal3fVertex3fSUN(ctx: &mut Context, code: GLuint, nx: GLfloat, ny: GLfloat, nz: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    ctx.replacement_code_cmd(code);
    super::glNormal3f(ctx, nx, ny, nz);
    super::glVertex3f(ctx, x, y, z);
}

/// `glReplacementCodeuiTexCoord2fColor4fNormal3fVertex3fSUN`: the replacement code, then the vertex.
pub fn glReplacementCodeuiTexCoord2fColor4fNormal3fVertex3fSUN(ctx: &mut Context, code: GLuint, s: GLfloat, t: GLfloat, r: GLfloat, g: GLfloat, b: GLfloat, a: GLfloat, nx: GLfloat, ny: GLfloat, nz: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    ctx.replacement_code_cmd(code);
    super::glTexCoord2f(ctx, s, t);
    super::glColor4f(ctx, r, g, b, a);
    super::glNormal3f(ctx, nx, ny, nz);
    super::glVertex3f(ctx, x, y, z);
}

/// `glReplacementCodeuiTexCoord2fNormal3fVertex3fSUN`: the replacement code, then the vertex.
pub fn glReplacementCodeuiTexCoord2fNormal3fVertex3fSUN(ctx: &mut Context, code: GLuint, s: GLfloat, t: GLfloat, nx: GLfloat, ny: GLfloat, nz: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    ctx.replacement_code_cmd(code);
    super::glTexCoord2f(ctx, s, t);
    super::glNormal3f(ctx, nx, ny, nz);
    super::glVertex3f(ctx, x, y, z);
}

/// `glReplacementCodeuiTexCoord2fVertex3fSUN`: the replacement code, then the vertex.
pub fn glReplacementCodeuiTexCoord2fVertex3fSUN(ctx: &mut Context, code: GLuint, s: GLfloat, t: GLfloat, x: GLfloat, y: GLfloat, z: GLfloat) {
    ctx.replacement_code_cmd(code);
    super::glTexCoord2f(ctx, s, t);
    super::glVertex3f(ctx, x, y, z);
}

/// `glReplacementCodeuiVertex3fSUN`: the replacement code, then the vertex.
pub fn glReplacementCodeuiVertex3fSUN(ctx: &mut Context, code: GLuint, x: GLfloat, y: GLfloat, z: GLfloat) {
    ctx.replacement_code_cmd(code);
    super::glVertex3f(ctx, x, y, z);
}

/// `glReplacementCodeuiColor3fVertex3fvSUN`: the replacement code, then the vertex.
///
/// # Safety
/// Each pointer is null or points to the values of its part.
pub unsafe fn glReplacementCodeuiColor3fVertex3fvSUN(ctx: &mut Context, code: *const GLuint, c: *const GLfloat, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
    // SAFETY: forwarded contract.
    unsafe { super::glColor3fv(ctx, c) };
    // SAFETY: forwarded contract.
    unsafe { super::glVertex3fv(ctx, v) };
}

/// `glReplacementCodeuiColor4fNormal3fVertex3fvSUN`: the replacement code, then the vertex.
///
/// # Safety
/// Each pointer is null or points to the values of its part.
pub unsafe fn glReplacementCodeuiColor4fNormal3fVertex3fvSUN(ctx: &mut Context, code: *const GLuint, c: *const GLfloat, n: *const GLfloat, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
    // SAFETY: forwarded contract.
    unsafe { super::glColor4fv(ctx, c) };
    // SAFETY: forwarded contract.
    unsafe { super::glNormal3fv(ctx, n) };
    // SAFETY: forwarded contract.
    unsafe { super::glVertex3fv(ctx, v) };
}

/// `glReplacementCodeuiColor4ubVertex3fvSUN`: the replacement code, then the vertex.
///
/// # Safety
/// Each pointer is null or points to the values of its part.
pub unsafe fn glReplacementCodeuiColor4ubVertex3fvSUN(ctx: &mut Context, code: *const GLuint, c: *const GLubyte, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
    // SAFETY: forwarded contract.
    unsafe { super::glColor4ubv(ctx, c) };
    // SAFETY: forwarded contract.
    unsafe { super::glVertex3fv(ctx, v) };
}

/// `glReplacementCodeuiNormal3fVertex3fvSUN`: the replacement code, then the vertex.
///
/// # Safety
/// Each pointer is null or points to the values of its part.
pub unsafe fn glReplacementCodeuiNormal3fVertex3fvSUN(ctx: &mut Context, code: *const GLuint, n: *const GLfloat, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
    // SAFETY: forwarded contract.
    unsafe { super::glNormal3fv(ctx, n) };
    // SAFETY: forwarded contract.
    unsafe { super::glVertex3fv(ctx, v) };
}

/// `glReplacementCodeuiTexCoord2fColor4fNormal3fVertex3fvSUN`: the replacement code, then the vertex.
///
/// # Safety
/// Each pointer is null or points to the values of its part.
pub unsafe fn glReplacementCodeuiTexCoord2fColor4fNormal3fVertex3fvSUN(ctx: &mut Context, code: *const GLuint, tc: *const GLfloat, c: *const GLfloat, n: *const GLfloat, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
    // SAFETY: forwarded contract.
    unsafe { super::glTexCoord2fv(ctx, tc) };
    // SAFETY: forwarded contract.
    unsafe { super::glColor4fv(ctx, c) };
    // SAFETY: forwarded contract.
    unsafe { super::glNormal3fv(ctx, n) };
    // SAFETY: forwarded contract.
    unsafe { super::glVertex3fv(ctx, v) };
}

/// `glReplacementCodeuiTexCoord2fNormal3fVertex3fvSUN`: the replacement code, then the vertex.
///
/// # Safety
/// Each pointer is null or points to the values of its part.
pub unsafe fn glReplacementCodeuiTexCoord2fNormal3fVertex3fvSUN(ctx: &mut Context, code: *const GLuint, tc: *const GLfloat, n: *const GLfloat, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
    // SAFETY: forwarded contract.
    unsafe { super::glTexCoord2fv(ctx, tc) };
    // SAFETY: forwarded contract.
    unsafe { super::glNormal3fv(ctx, n) };
    // SAFETY: forwarded contract.
    unsafe { super::glVertex3fv(ctx, v) };
}

/// `glReplacementCodeuiTexCoord2fVertex3fvSUN`: the replacement code, then the vertex.
///
/// # Safety
/// Each pointer is null or points to the values of its part.
pub unsafe fn glReplacementCodeuiTexCoord2fVertex3fvSUN(ctx: &mut Context, code: *const GLuint, tc: *const GLfloat, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
    // SAFETY: forwarded contract.
    unsafe { super::glTexCoord2fv(ctx, tc) };
    // SAFETY: forwarded contract.
    unsafe { super::glVertex3fv(ctx, v) };
}

/// `glReplacementCodeuiVertex3fvSUN`: the replacement code, then the vertex.
///
/// # Safety
/// Each pointer is null or points to the values of its part.
pub unsafe fn glReplacementCodeuiVertex3fvSUN(ctx: &mut Context, code: *const GLuint, v: *const GLfloat) {
    // SAFETY: forwarded contract.
    if let Some(&c) = unsafe { read_values(code, 1) }.first() {
        ctx.replacement_code_cmd(c as u32);
    }
    // SAFETY: forwarded contract.
    unsafe { super::glVertex3fv(ctx, v) };
}
