//! GL_EXT_coordinate_frame: the current tangent and binormal through the C ABI.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::types::GLboolean;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

fn new_ctx() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs { profile: Profile::Compatibility, ..ContextAttribs::default() }, 0)
        .expect("context");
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

fn floats(pname: u32) -> [f32; 3] {
    let mut v = [0f32; 3];
    // SAFETY: room for three values.
    unsafe { glGetFloatv(pname, v.as_mut_ptr()) };
    v
}

#[test]
fn current_tangent_and_binormal_have_their_initial_values() {
    let h = new_ctx();
    assert_eq!(floats(GL_CURRENT_TANGENT_EXT), [1.0, 0.0, 0.0]);
    assert_eq!(floats(GL_CURRENT_BINORMAL_EXT), [0.0, 1.0, 0.0]);
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn scalar_and_vector_setters_update_the_current_values() {
    let h = new_ctx();
    // SAFETY: the vector forms read three values from the given arrays.
    unsafe {
        glTangent3fEXT(0.5, 0.25, -1.0);
        assert_eq!(floats(GL_CURRENT_TANGENT_EXT), [0.5, 0.25, -1.0]);
        let v = [3i32, -4, 5];
        glBinormal3ivEXT(v.as_ptr());
        assert_eq!(floats(GL_CURRENT_BINORMAL_EXT), [3.0, -4.0, 5.0]);
        glBinormal3bEXT(-2, 1, 0);
        assert_eq!(floats(GL_CURRENT_BINORMAL_EXT), [-2.0, 1.0, 0.0]);
        let t = [0.5f64, 0.5, 0.0];
        glTangent3dvEXT(t.as_ptr());
        assert_eq!(floats(GL_CURRENT_TANGENT_EXT), [0.5, 0.5, 0.0]);
        let s = [7i16, 8, 9];
        glTangent3svEXT(s.as_ptr());
        assert_eq!(floats(GL_CURRENT_TANGENT_EXT), [7.0, 8.0, 9.0]);
    }
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn tangent_and_binormal_arrays_are_enabled_and_queried() {
    let h = new_ctx();
    let data = [0.5f32, 0.25, 1.0, 2.0, 3.0, 4.0];
    // SAFETY: the pointers refer to live arrays, and the commands only record them.
    unsafe {
        assert_eq!(glIsEnabled(GL_TANGENT_ARRAY_EXT), GL_FALSE as GLboolean);
        glEnableClientState(GL_TANGENT_ARRAY_EXT);
        glEnableClientState(GL_BINORMAL_ARRAY_EXT);
        assert_eq!(glIsEnabled(GL_TANGENT_ARRAY_EXT), GL_TRUE as GLboolean);
        assert_eq!(glIsEnabled(GL_BINORMAL_ARRAY_EXT), GL_TRUE as GLboolean);
        glTangentPointerEXT(GL_FLOAT, 12, data.as_ptr() as *const c_void);
        glBinormalPointerEXT(GL_SHORT, 0, ptr::null());
        assert_eq!(err(), GL_NO_ERROR);

        let mut ty = 0i32;
        glGetIntegerv(GL_TANGENT_ARRAY_TYPE_EXT, &mut ty);
        assert_eq!(ty as u32, GL_FLOAT);
        let mut stride = 0i32;
        glGetIntegerv(GL_TANGENT_ARRAY_STRIDE_EXT, &mut stride);
        assert_eq!(stride, 12);
        glGetIntegerv(GL_BINORMAL_ARRAY_TYPE_EXT, &mut ty);
        assert_eq!(ty as u32, GL_SHORT);
        let mut p: *mut c_void = ptr::null_mut();
        glGetPointerv(GL_TANGENT_ARRAY_POINTER_EXT, &mut p);
        assert_eq!(p as *const c_void, data.as_ptr() as *const c_void);

        glDisableClientState(GL_TANGENT_ARRAY_EXT);
        assert_eq!(glIsEnabled(GL_TANGENT_ARRAY_EXT), GL_FALSE as GLboolean);
    }
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn coordinate_frame_pointer_errors() {
    let h = new_ctx();
    // SAFETY: plain calls; the pointers are never read.
    unsafe {
        glTangentPointerEXT(GL_UNSIGNED_BYTE, 0, ptr::null());
        assert_eq!(err(), GL_INVALID_ENUM);
        glBinormalPointerEXT(GL_FLOAT, -4, ptr::null());
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn tangent_inside_begin_end_is_accepted() {
    let h = new_ctx();
    // SAFETY: plain immediate-mode calls.
    unsafe {
        glBegin(GL_TRIANGLES);
        glTangent3fEXT(0.0, 1.0, 0.0);
        glVertex3f(0.0, 0.0, 0.0);
        glBinormal3fEXT(1.0, 0.0, 0.0);
        glVertex3f(1.0, 0.0, 0.0);
        glEnd();
    }
    assert_eq!(err(), GL_NO_ERROR);
    floats_eq(GL_CURRENT_TANGENT_EXT, [0.0, 1.0, 0.0]);
    floats_eq(GL_CURRENT_BINORMAL_EXT, [1.0, 0.0, 0.0]);
    done(h);
}

fn floats_eq(pname: u32, want: [f32; 3]) {
    assert_eq!(floats(pname), want);
}

#[test]
fn parallel_arrays_are_enabled_and_pointers_queried() {
    let h = new_ctx();
    let comps = [[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let mut ptrs: [*const c_void; 3] = [comps[0].as_ptr() as *const c_void, comps[1].as_ptr() as *const c_void, comps[2].as_ptr() as *const c_void];
    // SAFETY: the pointer array and the components are live for the whole test.
    unsafe {
        glEnable(GL_PARALLEL_ARRAYS_INTEL);
        assert_eq!(glIsEnabled(GL_PARALLEL_ARRAYS_INTEL), GL_TRUE as GLboolean);
        glEnableClientState(GL_VERTEX_ARRAY);
        glVertexPointervINTEL(3, GL_FLOAT, ptrs.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut p: *mut c_void = ptr::null_mut();
        glGetPointerv(GL_VERTEX_ARRAY_PARALLEL_POINTERS_INTEL, &mut p);
        assert_eq!(p as *const c_void, ptrs.as_ptr() as *const c_void);
        let mut first: *mut c_void = ptr::null_mut();
        glGetPointerv(GL_VERTEX_ARRAY_POINTER, &mut first);
        assert_eq!(first as *const c_void, ptrs[0]);

        // Invalid size and type.
        glVertexPointervINTEL(5, GL_FLOAT, ptrs.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glColorPointervINTEL(3, GL_UNSIGNED_INT_2_10_10_10_REV, ptrs.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);

        glDisable(GL_PARALLEL_ARRAYS_INTEL);
        assert_eq!(glIsEnabled(GL_PARALLEL_ARRAYS_INTEL), GL_FALSE as GLboolean);
    }
    done(h);
}

#[test]
fn list_arrays_point_at_their_entries_and_report_the_stride() {
    let h = new_ctx();
    let a = [1.0f32, 2.0, 3.0];
    let b = [4.0f32, 5.0, 6.0];
    let mut list: [*const c_void; 2] = [a.as_ptr() as *const c_void, b.as_ptr() as *const c_void];
    // SAFETY: the list and the arrays are live for the whole test; the draws only read their pointers.
    unsafe {
        glVertexPointerListIBM(3, GL_FLOAT, 0, list.as_mut_ptr(), 8);
        assert_eq!(err(), GL_NO_ERROR);
        let mut stride = -1i32;
        glGetIntegerv(GL_VERTEX_ARRAY_LIST_STRIDE_IBM, &mut stride);
        assert_eq!(stride, 8);
        let mut l: *mut c_void = ptr::null_mut();
        glGetPointerv(GL_VERTEX_ARRAY_LIST_IBM, &mut l);
        assert_eq!(l as *const c_void, list.as_ptr() as *const c_void);
        let mut first: *mut c_void = ptr::null_mut();
        glGetPointerv(GL_VERTEX_ARRAY_POINTER, &mut first);
        assert_eq!(first as *const c_void, list[0]);

        // Multi-draw sub-draw i reads entry i; afterwards the pointer is entry 0 again.
        let modes = [GL_POINTS, GL_POINTS];
        let firsts = [0i32, 0];
        let counts = [3i32, 3];
        glEnableClientState(GL_VERTEX_ARRAY);
        glMultiModeDrawArraysIBM(modes.as_ptr(), firsts.as_ptr(), counts.as_ptr(), 2, 0);
        assert_eq!(err(), GL_NO_ERROR);
        let mut first: *mut c_void = ptr::null_mut();
        glGetPointerv(GL_VERTEX_ARRAY_POINTER, &mut first);
        assert_eq!(first as *const c_void, list[0]);
    }
    done(h);
}

#[test]
fn list_arrays_take_negative_strides_and_glarrayelement_fetches_them() {
    let h = new_ctx();
    let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    // Element 0 is the last triple; a stride of -12 bytes walks back through the array.
    let mut list: [*const c_void; 1] = [data[6..].as_ptr() as *const c_void];
    // SAFETY: the list and the array are live for the whole test; the calls only read their pointers.
    unsafe {
        glNormalPointerListIBM(GL_FLOAT, -12, list.as_mut_ptr(), 8);
        assert_eq!(err(), GL_NO_ERROR);
        glEnableClientState(GL_NORMAL_ARRAY);
        glArrayElement(0);
        assert_eq!(floats(GL_CURRENT_NORMAL), [7.0, 8.0, 9.0]);
        glArrayElement(2);
        assert_eq!(floats(GL_CURRENT_NORMAL), [1.0, 2.0, 3.0]);
        glDrawArrays(GL_POINTS, 0, 3);
        assert_eq!(err(), GL_NO_ERROR);

        // The ordinary (non-list) pointer still rejects a negative stride.
        glNormalPointer(GL_FLOAT, -12, data.as_ptr() as *const c_void);
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn global_alpha_factor_and_enable_are_stored_and_queried() {
    let h = new_ctx();
    // SAFETY: plain calls with scalar arguments.
    unsafe {
        let mut f = 0f32;
        glGetFloatv(GL_GLOBAL_ALPHA_FACTOR_SUN, &mut f);
        assert_eq!(f, 1.0, "the initial factor");
        glGlobalAlphaFactorubSUN(128);
        glGetFloatv(GL_GLOBAL_ALPHA_FACTOR_SUN, &mut f);
        assert_eq!(f, 128.0);
        glGlobalAlphaFactorfSUN(0.5);
        glGetFloatv(GL_GLOBAL_ALPHA_FACTOR_SUN, &mut f);
        assert_eq!(f, 0.5);
        assert_eq!(glIsEnabled(GL_GLOBAL_ALPHA_SUN), GL_FALSE as GLboolean);
        glEnable(GL_GLOBAL_ALPHA_SUN);
        assert_eq!(glIsEnabled(GL_GLOBAL_ALPHA_SUN), GL_TRUE as GLboolean);
        glDisable(GL_GLOBAL_ALPHA_SUN);
        assert_eq!(glIsEnabled(GL_GLOBAL_ALPHA_SUN), GL_FALSE as GLboolean);
    }
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn tbuffer_mask_is_an_error_between_begin_and_end() {
    let h = new_ctx();
    // SAFETY: plain immediate-mode calls.
    unsafe {
        glTbufferMask3DFX(0x3);
        assert_eq!(err(), GL_NO_ERROR);
        glBegin(GL_POINTS);
        glTbufferMask3DFX(0x1);
        glEnd();
    }
    assert_eq!(err(), GL_INVALID_OPERATION);
    done(h);
}

fn int_of(pname: u32) -> i32 {
    let mut v = 0i32;
    // SAFETY: room for one value.
    unsafe { glGetIntegerv(pname, &mut v) };
    v
}

#[test]
fn vertex_weighting_selects_the_second_modelview_stack() {
    let h = new_ctx();
    // SAFETY: plain calls with scalar arguments.
    unsafe {
        glVertexWeightfEXT(0.25);
        let mut w = 0f32;
        glGetFloatv(GL_CURRENT_VERTEX_WEIGHT_EXT, &mut w);
        assert_eq!(w, 0.25);
        glEnable(GL_VERTEX_WEIGHTING_EXT);
        assert_eq!(glIsEnabled(GL_VERTEX_WEIGHTING_EXT), GL_TRUE as GLboolean);
        glMatrixMode(GL_MODELVIEW1_EXT);
        glLoadIdentity();
        glTranslatef(3.0, 0.0, 0.0);
        let mut m = [0f32; 16];
        glGetFloatv(GL_MODELVIEW1_MATRIX_EXT, m.as_mut_ptr());
        assert_eq!(m[12], 3.0, "the translation lands in the second modelview matrix");
        glGetFloatv(GL_MODELVIEW0_MATRIX_EXT, m.as_mut_ptr());
        assert_eq!(m[12], 0.0, "the first modelview matrix is unchanged");
        glMatrixMode(GL_MODELVIEW);
    }
    assert_eq!(err(), GL_NO_ERROR);
    done(h);
}

#[test]
fn weights_follow_the_sum_unity_rule_and_the_unit_limits() {
    let h = new_ctx();
    // SAFETY: the arrays hold the values the size argument names.
    unsafe {
        let w = [0.5f32, 0.25];
        glWeightfvARB(2, w.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut c = [0f32; 4];
        glGetFloatv(GL_CURRENT_WEIGHT_ARB, c.as_mut_ptr());
        assert_eq!(c, [0.5, 0.25, 0.0, 0.0], "without WEIGHT_SUM_UNITY the rest is zero");
        glEnable(GL_WEIGHT_SUM_UNITY_ARB);
        glWeightfvARB(2, w.as_ptr());
        glGetFloatv(GL_CURRENT_WEIGHT_ARB, c.as_mut_ptr());
        assert_eq!(c, [0.5, 0.25, 0.25, 0.0], "with WEIGHT_SUM_UNITY the next unit takes the remainder");
        glWeightfvARB(4, [0.1f32, 0.1, 0.1, 0.1].as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE, "all units with WEIGHT_SUM_UNITY is an error");
        glWeightfvARB(5, [0.1f32; 5].as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glDisable(GL_WEIGHT_SUM_UNITY_ARB);
        let b = [1i8, 2];
        glWeightbvARB(2, b.as_ptr());
        glGetFloatv(GL_CURRENT_WEIGHT_ARB, c.as_mut_ptr());
        assert_eq!(c, [1.0, 2.0, 0.0, 0.0]);
        glMatrixIndexubvARB(2, [3u8, 1].as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        glWeightPointerARB(5, GL_FLOAT, 0, std::ptr::null());
        assert_eq!(err(), GL_INVALID_VALUE);
        glWeightPointerARB(2, GL_INT_2_10_10_10_REV, 0, std::ptr::null());
        assert_eq!(err(), GL_INVALID_ENUM);
        glVertexWeightPointerEXT(2, GL_FLOAT, 0, std::ptr::null());
        assert_eq!(err(), GL_INVALID_VALUE);
        glMatrixIndexPointerARB(2, GL_FLOAT, 0, std::ptr::null());
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn vertex_blend_count_and_palette_index_are_stored_and_checked() {
    let h = new_ctx();
    // SAFETY: plain calls with scalar arguments.
    unsafe {
        glVertexBlendARB(0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glVertexBlendARB(2);
        assert_eq!(int_of(GL_ACTIVE_VERTEX_UNITS_ARB), 2);
        assert_eq!(int_of(GL_MAX_VERTEX_UNITS_ARB), 4);
        glCurrentPaletteMatrixARB(3);
        assert_eq!(int_of(GL_CURRENT_PALETTE_MATRIX_ARB), 3);
        glCurrentPaletteMatrixARB(16);
        assert_eq!(err(), GL_INVALID_VALUE);
        glEnable(GL_MATRIX_PALETTE_ARB);
        assert_eq!(glIsEnabled(GL_MATRIX_PALETTE_ARB), GL_TRUE as GLboolean);
        glBegin(GL_POINTS);
        glVertexBlendARB(1);
        glEnd();
        assert_eq!(err(), GL_INVALID_OPERATION);
    }
    done(h);
}

#[test]
fn replacement_codes_are_state_and_combine_with_the_vertex() {
    let h = new_ctx();
    // SAFETY: plain calls with scalar arguments.
    unsafe {
        assert_eq!(int_of(GL_REPLACEMENT_CODE_SUN), GL_REPLACE_OLDEST_SUN as i32, "the initial code");
        glReplacementCodeuiSUN(7);
        assert_eq!(int_of(GL_REPLACEMENT_CODE_SUN), 7);
        glReplacementCodeubSUN(2);
        assert_eq!(int_of(GL_REPLACEMENT_CODE_SUN), 2);
        glBegin(GL_TRIANGLE_LIST_SUN);
        glReplacementCodeuiVertex3fSUN(1, 0.0, 0.0, 0.0);
        glVertex3f(1.0, 0.0, 0.0);
        glReplacementCodeuiColor3fVertex3fSUN(3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
        let (mut rc, mut tc, mut v) = (2u32, [0.5f32, 0.5], [1.0f32, 1.0, 0.0]);
        glReplacementCodeuiTexCoord2fVertex3fvSUN(&mut rc, tc.as_mut_ptr(), v.as_mut_ptr());
        glEnd();
    }
    assert_eq!(err(), GL_NO_ERROR);
    assert_eq!(int_of(GL_REPLACEMENT_CODE_SUN), 2, "a combined command sets the code once");
    done(h);
}

#[test]
fn mesh_arrays_check_their_mode_and_count() {
    let h = new_ctx();
    // SAFETY: plain calls; nothing is read because no array is enabled.
    unsafe {
        glDrawMeshArraysSUN(GL_TRIANGLE_MESH_SUN, 0, 5, 2);
        assert_eq!(err(), GL_INVALID_VALUE);
        glDrawMeshArraysSUN(GL_POINTS, 0, 4, 2);
        assert_eq!(err(), GL_INVALID_ENUM);
        glDrawMeshArraysSUN(GL_QUAD_MESH_SUN, 0, 4, 2);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}
