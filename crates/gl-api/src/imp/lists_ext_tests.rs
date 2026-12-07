//! Display lists of the extension commands with pointer arguments: the arguments are copied when the list is
//! compiled (so the memory may change before the call), the command is not executed while compiling, and the same
//! command runs at once outside a list. Each command has a `*_compiled` and an `*_immediate` test.

use std::ffi::c_void;
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

fn compat() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs { profile: Profile::Compatibility, ..ContextAttribs::default() }, 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

fn done(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

fn err() -> u32 {
    // SAFETY: plain call.
    unsafe { glGetError() }
}

fn getf<const N: usize>(p: u32) -> [f32; N] {
    let mut v = [0.0f32; N];
    // SAFETY: room for N values.
    unsafe { glGetFloatv(p, v.as_mut_ptr()) };
    v
}

fn geti(p: u32) -> i32 {
    let mut v = [0i32; 4];
    // SAFETY: room for the values.
    unsafe { glGetIntegerv(p, v.as_mut_ptr()) };
    v[0]
}

/// Marks an array as read after its memory was changed (the list must not see the change).
fn touch<T>(x: &T) {
    std::hint::black_box(x);
}

#[test]
fn combiner_stage_parameterfv_compiled_copies_its_values() {
    let h = compat();
    let mut v = [0.25f32, 0.5, 0.75, 1.0];
    let mut out = [0.0f32; 4];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glCombinerStageParameterfvNV(GL_COMBINER0_NV, GL_CONSTANT_COLOR0_NV, [0.125f32; 4].as_ptr());
        glNewList(1, GL_COMPILE);
        glCombinerStageParameterfvNV(GL_COMBINER0_NV, GL_CONSTANT_COLOR0_NV, v.as_ptr());
        glEndList();
        glGetCombinerStageParameterfvNV(GL_COMBINER0_NV, GL_CONSTANT_COLOR0_NV, out.as_mut_ptr());
        assert_eq!(out, [0.125; 4], "not executed while compiling");
        v[0] = 0.0;
        touch(&v);
        glCallList(1);
        glGetCombinerStageParameterfvNV(GL_COMBINER0_NV, GL_CONSTANT_COLOR0_NV, out.as_mut_ptr());
        assert_eq!(out, [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn combiner_stage_parameterfv_immediate() {
    let h = compat();
    let v = [0.25f32, 0.5, 0.75, 1.0];
    let mut out = [0.0f32; 4];
    // SAFETY: the arrays live for the call.
    unsafe {
        glCombinerStageParameterfvNV(GL_COMBINER0_NV, GL_CONSTANT_COLOR0_NV, v.as_ptr());
        glGetCombinerStageParameterfvNV(GL_COMBINER0_NV, GL_CONSTANT_COLOR0_NV, out.as_mut_ptr());
    }
    assert_eq!(out, v);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

/// A deformation map with orders below 1 is an INVALID_VALUE when executed: it must not run while compiling.
#[test]
fn deformation_map3d_is_compiled_not_executed() {
    let h = compat();
    let pts = [0.0f64; 24];
    // SAFETY: `pts` lives for the whole test.
    unsafe {
        glNewList(1, GL_COMPILE);
        glDeformationMap3dSGIX(GL_GEOMETRY_DEFORMATION_SGIX, 0.0, 1.0, 3, 0, 0.0, 1.0, 6, 2, 0.0, 1.0, 12, 2, pts.as_ptr());
        glEndList();
        assert_eq!(err(), GL_NO_ERROR, "not executed while compiling");
        glCallList(1);
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn deformation_map3d_immediate() {
    let h = compat();
    let pts = [0.0f64; 24];
    // SAFETY: `pts` lives for the call.
    unsafe { glDeformationMap3dSGIX(GL_GEOMETRY_DEFORMATION_SGIX, 0.0, 1.0, 3, 0, 0.0, 1.0, 6, 2, 0.0, 1.0, 12, 2, pts.as_ptr()) };
    assert_eq!(err(), GL_INVALID_VALUE);
    done(h);
}

#[test]
fn deformation_map3f_is_compiled_not_executed() {
    let h = compat();
    let pts = [0.0f32; 24];
    // SAFETY: `pts` lives for the whole test.
    unsafe {
        glNewList(1, GL_COMPILE);
        glDeformationMap3fSGIX(GL_GEOMETRY_DEFORMATION_SGIX, 0.0, 1.0, 3, 0, 0.0, 1.0, 6, 2, 0.0, 1.0, 12, 2, pts.as_ptr());
        glEndList();
        assert_eq!(err(), GL_NO_ERROR, "not executed while compiling");
        glCallList(1);
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn deformation_map3f_immediate() {
    let h = compat();
    let pts = [0.0f32; 24];
    // SAFETY: `pts` lives for the call.
    unsafe { glDeformationMap3fSGIX(GL_GEOMETRY_DEFORMATION_SGIX, 0.0, 1.0, 3, 0, 0.0, 1.0, 6, 2, 0.0, 1.0, 12, 2, pts.as_ptr()) };
    assert_eq!(err(), GL_INVALID_VALUE);
    done(h);
}

#[test]
fn image_transform_parameterfv_compiled_copies_its_value() {
    let h = compat();
    let mut v = [2.5f32];
    let mut out = [0.0f32];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, [1.5f32].as_ptr());
        glNewList(1, GL_COMPILE);
        glImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, v.as_ptr());
        glEndList();
        glGetImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, out.as_mut_ptr());
        assert_eq!(out, [1.5], "not executed while compiling");
        v[0] = 9.0;
        touch(&v);
        glCallList(1);
        glGetImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, out.as_mut_ptr());
        assert_eq!(out, [2.5]);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn image_transform_parameterfv_immediate() {
    let h = compat();
    let v = [2.5f32];
    let mut out = [0.0f32];
    // SAFETY: the arrays live for the call.
    unsafe {
        glImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, v.as_ptr());
        glGetImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, out.as_mut_ptr());
    }
    assert_eq!(out, v);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn image_transform_parameteriv_compiled_copies_its_value() {
    let h = compat();
    let mut v = [3i32];
    let mut out = [0.0f32];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glImageTransformParameterivHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, [2i32].as_ptr());
        glNewList(1, GL_COMPILE);
        glImageTransformParameterivHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, v.as_ptr());
        glEndList();
        glGetImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, out.as_mut_ptr());
        assert_eq!(out, [2.0], "not executed while compiling");
        v[0] = 9;
        touch(&v);
        glCallList(1);
        glGetImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, out.as_mut_ptr());
        assert_eq!(out, [3.0]);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn image_transform_parameteriv_immediate() {
    let h = compat();
    let v = [3i32];
    let mut out = [0.0f32];
    // SAFETY: the arrays live for the call.
    unsafe {
        glImageTransformParameterivHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, v.as_ptr());
        glGetImageTransformParameterfvHP(GL_IMAGE_TRANSFORM_2D_HP, GL_IMAGE_SCALE_X_HP, out.as_mut_ptr());
    }
    assert_eq!(out, [3.0]);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

/// A negative count in the copied array is INVALID_VALUE when the draw runs; the list must run the copy.
#[test]
fn multi_draw_elements_ext_compiled_copies_its_arrays() {
    let h = compat();
    let idx = [0u8, 1, 2];
    let ptrs: [*const c_void; 1] = [idx.as_ptr().cast()];
    let mut counts = [3i32];
    // SAFETY: the arrays live for the whole test; the list reads its copies.
    unsafe {
        glNewList(1, GL_COMPILE);
        glMultiDrawElementsEXT(GL_TRIANGLES, counts.as_ptr(), GL_UNSIGNED_BYTE, ptrs.as_ptr(), 1);
        glEndList();
        assert_eq!(err(), GL_NO_ERROR);
        counts[0] = -1;
        touch(&counts);
        glCallList(1);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn multi_draw_elements_ext_immediate() {
    let h = compat();
    let idx = [0u8, 1, 2];
    let ptrs: [*const c_void; 1] = [idx.as_ptr().cast()];
    let counts = [-1i32];
    // SAFETY: the arrays live for the call.
    unsafe { glMultiDrawElementsEXT(GL_TRIANGLES, counts.as_ptr(), GL_UNSIGNED_BYTE, ptrs.as_ptr(), 1) };
    assert_eq!(err(), GL_INVALID_VALUE);
    done(h);
}

#[test]
fn multi_draw_elements_base_vertex_ext_compiled_copies_its_arrays() {
    let h = compat();
    let idx = [0u8, 1, 2];
    let ptrs: [*const c_void; 1] = [idx.as_ptr().cast()];
    let mut counts = [3i32];
    let base = [0i32];
    // SAFETY: the arrays live for the whole test; the list reads its copies.
    unsafe {
        glNewList(1, GL_COMPILE);
        glMultiDrawElementsBaseVertexEXT(GL_TRIANGLES, counts.as_ptr(), GL_UNSIGNED_BYTE, ptrs.as_ptr(), 1, base.as_ptr());
        glEndList();
        assert_eq!(err(), GL_NO_ERROR);
        counts[0] = -1;
        touch(&counts);
        glCallList(1);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn multi_draw_elements_base_vertex_ext_immediate() {
    let h = compat();
    let idx = [0u8, 1, 2];
    let ptrs: [*const c_void; 1] = [idx.as_ptr().cast()];
    let counts = [-1i32];
    let base = [0i32];
    // SAFETY: the arrays live for the call.
    unsafe { glMultiDrawElementsBaseVertexEXT(GL_TRIANGLES, counts.as_ptr(), GL_UNSIGNED_BYTE, ptrs.as_ptr(), 1, base.as_ptr()) };
    assert_eq!(err(), GL_INVALID_VALUE);
    done(h);
}

/// An invalid mode in the copied array is INVALID_ENUM when the draw runs; the list must run the copy.
#[test]
fn multi_mode_draw_arrays_ibm_compiled_copies_its_arrays() {
    let h = compat();
    let mut modes = [GL_TRIANGLES];
    let firsts = [0i32];
    let counts = [3i32];
    // SAFETY: the arrays live for the whole test; the list reads its copies.
    unsafe {
        glNewList(1, GL_COMPILE);
        glMultiModeDrawArraysIBM(modes.as_ptr(), firsts.as_ptr(), counts.as_ptr(), 1, 0);
        glEndList();
        assert_eq!(err(), GL_NO_ERROR);
        modes[0] = 0x1234;
        touch(&modes);
        glCallList(1);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn multi_mode_draw_arrays_ibm_immediate() {
    let h = compat();
    let modes = [0x1234u32];
    let firsts = [0i32];
    let counts = [3i32];
    // SAFETY: the arrays live for the call.
    unsafe { glMultiModeDrawArraysIBM(modes.as_ptr(), firsts.as_ptr(), counts.as_ptr(), 1, 0) };
    assert_eq!(err(), GL_INVALID_ENUM);
    done(h);
}

#[test]
fn multi_mode_draw_elements_ibm_compiled_copies_its_arrays() {
    let h = compat();
    let idx = [0u8, 1, 2];
    let ptrs: [*const c_void; 1] = [idx.as_ptr().cast()];
    let mut modes = [GL_TRIANGLES];
    let counts = [3i32];
    // SAFETY: the arrays live for the whole test; the list reads its copies.
    unsafe {
        glNewList(1, GL_COMPILE);
        glMultiModeDrawElementsIBM(modes.as_ptr(), counts.as_ptr(), GL_UNSIGNED_BYTE, ptrs.as_ptr(), 1, 0);
        glEndList();
        assert_eq!(err(), GL_NO_ERROR);
        modes[0] = 0x1234;
        touch(&modes);
        glCallList(1);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn multi_mode_draw_elements_ibm_immediate() {
    let h = compat();
    let idx = [0u8, 1, 2];
    let ptrs: [*const c_void; 1] = [idx.as_ptr().cast()];
    let modes = [0x1234u32];
    let counts = [3i32];
    // SAFETY: the arrays live for the call.
    unsafe { glMultiModeDrawElementsIBM(modes.as_ptr(), counts.as_ptr(), GL_UNSIGNED_BYTE, ptrs.as_ptr(), 1, 0) };
    assert_eq!(err(), GL_INVALID_ENUM);
    done(h);
}

#[test]
fn replacement_code_ubv_compiled_copies_its_code() {
    let h = compat();
    let mut code = [7u8];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glReplacementCodeubvSUN([3u8].as_ptr());
        glNewList(1, GL_COMPILE);
        glReplacementCodeubvSUN(code.as_ptr());
        glEndList();
        assert_eq!(geti(GL_REPLACEMENT_CODE_SUN), 3, "not executed while compiling");
        code[0] = 2;
        touch(&code);
        glCallList(1);
        assert_eq!(geti(GL_REPLACEMENT_CODE_SUN), 7);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn replacement_code_ubv_immediate() {
    let h = compat();
    // SAFETY: the array lives for the call.
    unsafe { glReplacementCodeubvSUN([7u8].as_ptr()) };
    assert_eq!(geti(GL_REPLACEMENT_CODE_SUN), 7);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn replacement_code_usv_compiled_copies_its_code() {
    let h = compat();
    let mut code = [7u16];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glReplacementCodeusvSUN([3u16].as_ptr());
        glNewList(1, GL_COMPILE);
        glReplacementCodeusvSUN(code.as_ptr());
        glEndList();
        assert_eq!(geti(GL_REPLACEMENT_CODE_SUN), 3, "not executed while compiling");
        code[0] = 2;
        touch(&code);
        glCallList(1);
        assert_eq!(geti(GL_REPLACEMENT_CODE_SUN), 7);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn replacement_code_usv_immediate() {
    let h = compat();
    // SAFETY: the array lives for the call.
    unsafe { glReplacementCodeusvSUN([7u16].as_ptr()) };
    assert_eq!(geti(GL_REPLACEMENT_CODE_SUN), 7);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn replacement_code_uiv_compiled_copies_its_code() {
    let h = compat();
    let mut code = [7u32];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glReplacementCodeuivSUN([3u32].as_ptr());
        glNewList(1, GL_COMPILE);
        glReplacementCodeuivSUN(code.as_ptr());
        glEndList();
        assert_eq!(geti(GL_REPLACEMENT_CODE_SUN), 3, "not executed while compiling");
        code[0] = 2;
        touch(&code);
        glCallList(1);
        assert_eq!(geti(GL_REPLACEMENT_CODE_SUN), 7);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn replacement_code_uiv_immediate() {
    let h = compat();
    // SAFETY: the array lives for the call.
    unsafe { glReplacementCodeuivSUN([7u32].as_ptr()) };
    assert_eq!(geti(GL_REPLACEMENT_CODE_SUN), 7);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn tex_storage_attribs_2d_compiled_copies_its_list() {
    let h = compat();
    let mut tex = 0u32;
    let mut list = [GL_SURFACE_COMPRESSION_EXT as i32, 0x1234, 0];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glGenTextures(1, &mut tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glNewList(1, GL_COMPILE);
        glTexStorageAttribs2DEXT(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4, list.as_ptr());
        glEndList();
        assert_eq!(err(), GL_NO_ERROR, "not executed while compiling");
        list[1] = GL_SURFACE_COMPRESSION_FIXED_RATE_4BPC_EXT as i32;
        touch(&list);
        glCallList(1);
        assert_eq!(err(), GL_INVALID_VALUE, "the copied list keeps the invalid value");
    }
    done(h);
}

#[test]
fn tex_storage_attribs_2d_immediate() {
    let h = compat();
    let list = [GL_SURFACE_COMPRESSION_EXT as i32, 0x1234, 0];
    // SAFETY: the list lives for the call.
    unsafe { glTexStorageAttribs2DEXT(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4, list.as_ptr()) };
    assert_eq!(err(), GL_INVALID_VALUE);
    done(h);
}

#[test]
fn tex_storage_attribs_3d_compiled_copies_its_list() {
    let h = compat();
    let mut tex = 0u32;
    let mut list = [GL_SURFACE_COMPRESSION_EXT as i32, 0x1234, 0];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glGenTextures(1, &mut tex);
        glBindTexture(GL_TEXTURE_3D, tex);
        glNewList(1, GL_COMPILE);
        glTexStorageAttribs3DEXT(GL_TEXTURE_3D, 1, GL_RGBA8, 4, 4, 2, list.as_ptr());
        glEndList();
        assert_eq!(err(), GL_NO_ERROR, "not executed while compiling");
        list[1] = GL_SURFACE_COMPRESSION_FIXED_RATE_4BPC_EXT as i32;
        touch(&list);
        glCallList(1);
        assert_eq!(err(), GL_INVALID_VALUE, "the copied list keeps the invalid value");
    }
    done(h);
}

#[test]
fn tex_storage_attribs_3d_immediate() {
    let h = compat();
    let list = [GL_SURFACE_COMPRESSION_EXT as i32, 0x1234, 0];
    // SAFETY: the list lives for the call.
    unsafe { glTexStorageAttribs3DEXT(GL_TEXTURE_3D, 1, GL_RGBA8, 4, 4, 2, list.as_ptr()) };
    assert_eq!(err(), GL_INVALID_VALUE);
    done(h);
}

#[test]
fn sprite_parameteriv_compiled_copies_its_mode() {
    let h = compat();
    let mut mode = [0x1234i32];
    // SAFETY: the array lives for the whole test; the list reads its copy.
    unsafe {
        glNewList(1, GL_COMPILE);
        glSpriteParameterivSGIX(GL_SPRITE_MODE_SGIX, mode.as_ptr());
        glEndList();
        assert_eq!(err(), GL_NO_ERROR, "not executed while compiling");
        mode[0] = GL_SPRITE_AXIAL_SGIX as i32;
        touch(&mode);
        glCallList(1);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn sprite_parameteriv_immediate_rejects_invalid_mode() {
    let h = compat();
    let mode = [0x1234i32];
    // SAFETY: the array lives for the call.
    unsafe { glSpriteParameterivSGIX(GL_SPRITE_MODE_SGIX, mode.as_ptr()) };
    assert_eq!(err(), GL_INVALID_ENUM);
    done(h);
}

#[test]
fn sprite_parameterfv_compiled_copies_its_mode() {
    let h = compat();
    let mut mode = [0x1234 as f32];
    // SAFETY: the array lives for the whole test; the list reads its copy.
    unsafe {
        glNewList(1, GL_COMPILE);
        glSpriteParameterfvSGIX(GL_SPRITE_MODE_SGIX, mode.as_ptr());
        glEndList();
        assert_eq!(err(), GL_NO_ERROR, "not executed while compiling");
        mode[0] = GL_SPRITE_AXIAL_SGIX as f32;
        touch(&mode);
        glCallList(1);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn sprite_parameterfv_immediate_rejects_invalid_mode() {
    let h = compat();
    let mode = [0x1234 as f32];
    // SAFETY: the array lives for the call.
    unsafe { glSpriteParameterfvSGIX(GL_SPRITE_MODE_SGIX, mode.as_ptr()) };
    assert_eq!(err(), GL_INVALID_ENUM);
    done(h);
}

/// A stride of 0 is one mode for all primitives (IBM_multimode_draw_arrays.txt:66-68): one value is read.
#[test]
fn multi_mode_draw_arrays_ibm_stride_zero_reads_one_mode() {
    let h = compat();
    let modes = [GL_TRIANGLES];
    let firsts = [0i32, 0, 0];
    let counts = [3i32, 3, 3];
    // SAFETY: the arrays live for the call; stride 0 reads the single mode three times.
    unsafe { glMultiModeDrawArraysIBM(modes.as_ptr(), firsts.as_ptr(), counts.as_ptr(), 3, 0) };
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn multi_mode_draw_arrays_ibm_stride_zero_compiled_copies_one_mode() {
    let h = compat();
    let mut modes = [0x1234u32];
    let firsts = [0i32, 0];
    let counts = [3i32, 3];
    // SAFETY: the arrays live for the whole test; the list reads its copy of the one mode.
    unsafe {
        glNewList(1, GL_COMPILE);
        glMultiModeDrawArraysIBM(modes.as_ptr(), firsts.as_ptr(), counts.as_ptr(), 2, 0);
        glEndList();
        assert_eq!(err(), GL_NO_ERROR, "not executed while compiling");
        modes[0] = GL_TRIANGLES;
        touch(&modes);
        glCallList(1);
        assert_eq!(err(), GL_INVALID_ENUM, "the copied mode is invalid");
    }
    done(h);
}

/// With a stride of 4 the second primitive reads the second mode.
#[test]
fn multi_mode_draw_arrays_ibm_stride_reads_each_mode() {
    let h = compat();
    let modes = [GL_TRIANGLES, 0x1234];
    let firsts = [0i32, 0];
    let counts = [3i32, 3];
    // SAFETY: the arrays live for the call.
    unsafe { glMultiModeDrawArraysIBM(modes.as_ptr(), firsts.as_ptr(), counts.as_ptr(), 2, 4) };
    assert_eq!(err(), GL_INVALID_ENUM);
    done(h);
}

/// The global constant colors are read back with glGetFloatv: the list copies the values at compile time.
#[test]
fn combiner_parameterfv_compiled_copies_its_values() {
    let h = compat();
    let mut v = [0.25f32, 0.5, 0.75, 1.0];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glCombinerParameterfvNV(GL_CONSTANT_COLOR0_NV, [0.125f32; 4].as_ptr());
        glNewList(1, GL_COMPILE);
        glCombinerParameterfvNV(GL_CONSTANT_COLOR0_NV, v.as_ptr());
        glEndList();
        assert_eq!(getf::<4>(GL_CONSTANT_COLOR0_NV), [0.125; 4], "not executed while compiling");
        v[0] = 0.0;
        touch(&v);
        glCallList(1);
        assert_eq!(getf::<4>(GL_CONSTANT_COLOR0_NV), [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn combiner_parameterfv_immediate() {
    let h = compat();
    let v = [0.25f32, 0.5, 0.75, 1.0];
    // SAFETY: the array lives for the call.
    unsafe { glCombinerParameterfvNV(GL_CONSTANT_COLOR0_NV, v.as_ptr()) };
    assert_eq!(getf::<4>(GL_CONSTANT_COLOR0_NV), v);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn combiner_parameteriv_compiled_copies_its_values() {
    let h = compat();
    let mut v = [0i32, 0, 0, i32::MAX];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glCombinerParameterivNV(GL_CONSTANT_COLOR0_NV, [0i32; 4].as_ptr());
        glNewList(1, GL_COMPILE);
        glCombinerParameterivNV(GL_CONSTANT_COLOR0_NV, v.as_ptr());
        glEndList();
        assert!(getf::<4>(GL_CONSTANT_COLOR0_NV)[3].abs() < 1e-6, "not executed while compiling");
        v[3] = 0;
        touch(&v);
        glCallList(1);
        let out = getf::<4>(GL_CONSTANT_COLOR0_NV);
        assert!(out[3] > 0.999 && out[0].abs() < 1e-6, "the copied values {out:?}");
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn combiner_parameteriv_immediate() {
    let h = compat();
    let v = [0i32, 0, 0, i32::MAX];
    // SAFETY: the array lives for the call.
    unsafe { glCombinerParameterivNV(GL_CONSTANT_COLOR0_NV, v.as_ptr()) };
    assert!(getf::<4>(GL_CONSTANT_COLOR0_NV)[3] > 0.999);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

/// The sprite axis is copied at compile time and read back with glGetFloatv (SGIX_sprite.txt:261).
#[test]
fn sprite_parameterfv_compiled_copies_its_axis() {
    let h = compat();
    let mut axis = [1.0f32, 0.0, 0.0];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glSpriteParameterfvSGIX(GL_SPRITE_AXIS_SGIX, [0.0f32, 1.0, 0.0].as_ptr());
        glNewList(1, GL_COMPILE);
        glSpriteParameterfvSGIX(GL_SPRITE_AXIS_SGIX, axis.as_ptr());
        glEndList();
        assert_eq!(getf::<3>(GL_SPRITE_AXIS_SGIX), [0.0, 1.0, 0.0], "not executed while compiling");
        axis = [0.0, 0.0, 1.0];
        touch(&axis);
        glCallList(1);
        assert_eq!(getf::<3>(GL_SPRITE_AXIS_SGIX), [1.0, 0.0, 0.0]);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn sprite_parameterfv_immediate_sets_its_axis() {
    let h = compat();
    let v = [0.0f32, 0.0, 1.0];
    // SAFETY: the array lives for the call.
    unsafe { glSpriteParameterfvSGIX(GL_SPRITE_AXIS_SGIX, v.as_ptr()) };
    assert_eq!(getf::<3>(GL_SPRITE_AXIS_SGIX), v);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn sprite_parameteriv_compiled_copies_its_axis() {
    let h = compat();
    let mut axis = [1i32, 0, 0];
    // SAFETY: the arrays live for the whole test; the list reads its copy.
    unsafe {
        glSpriteParameterivSGIX(GL_SPRITE_AXIS_SGIX, [0i32, 1, 0].as_ptr());
        glNewList(1, GL_COMPILE);
        glSpriteParameterivSGIX(GL_SPRITE_AXIS_SGIX, axis.as_ptr());
        glEndList();
        assert_eq!(getf::<3>(GL_SPRITE_AXIS_SGIX), [0.0, 1.0, 0.0], "not executed while compiling");
        axis = [0, 0, 1];
        touch(&axis);
        glCallList(1);
        assert_eq!(getf::<3>(GL_SPRITE_AXIS_SGIX), [1.0, 0.0, 0.0]);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn sprite_parameteriv_immediate_sets_its_axis() {
    let h = compat();
    let v = [0i32, 0, 1];
    // SAFETY: the array lives for the call.
    unsafe { glSpriteParameterivSGIX(GL_SPRITE_AXIS_SGIX, v.as_ptr()) };
    assert_eq!(getf::<3>(GL_SPRITE_AXIS_SGIX), [0.0, 0.0, 1.0]);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}
