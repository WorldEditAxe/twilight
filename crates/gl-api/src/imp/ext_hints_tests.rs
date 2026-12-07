//! GL_PGI_misc_hints, GL_QCOM_tiled_rendering, GL_QCOM_driver_control and GL_ARM_shader_core_properties through the C ABI.

use std::sync::Arc;

use gl_core::enums::*;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

fn new_ctx(profile: Profile) -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs { profile, ..ContextAttribs::default() }, 0).expect("context");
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

fn int(pname: u32) -> i32 {
    let mut v = 0i32;
    // SAFETY: room for one value.
    unsafe { glGetIntegerv(pname, &mut v) };
    v
}

#[test]
fn pgi_hints_store_their_modes_and_reject_others() {
    let h = new_ctx(Profile::Compatibility);
    unsafe {
        assert_eq!(int(GL_CONSERVE_MEMORY_HINT_PGI), GL_FALSE as i32);
        glHintPGI(GL_CONSERVE_MEMORY_HINT_PGI, GL_NICEST as i32);
        assert_eq!((err(), int(GL_CONSERVE_MEMORY_HINT_PGI)), (GL_NO_ERROR, GL_NICEST as i32));
        glHintPGI(GL_CONSERVE_MEMORY_HINT_PGI, 7);
        assert_eq!(err(), GL_INVALID_ENUM);
        glHintPGI(GL_WIDE_LINE_HINT_PGI, GL_TRUE as i32);
        assert_eq!(err(), GL_INVALID_ENUM);
        glHintPGI(GL_WIDE_LINE_HINT_PGI, GL_FASTEST as i32);
        assert_eq!((err(), int(GL_WIDE_LINE_HINT_PGI)), (GL_NO_ERROR, GL_FASTEST as i32));
        assert_eq!(int(GL_NATIVE_GRAPHICS_HANDLE_PGI), 0);
    }
    done(h);
}

#[test]
fn qcom_tiling_nests_and_ends_in_order() {
    let h = new_ctx(Profile::Es);
    unsafe {
        glEndTilingQCOM(0);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glStartTilingQCOM(0, 0, 64, 64, GL_COLOR_BUFFER_BIT0_QCOM);
        assert_eq!(err(), GL_NO_ERROR);
        glStartTilingQCOM(0, 0, 64, 64, 0);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glEndTilingQCOM(GL_COLOR_BUFFER_BIT0_QCOM);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn driver_controls_are_none() {
    let h = new_ctx(Profile::Es);
    unsafe {
        let mut num = -1i32;
        glGetDriverControlsQCOM(&mut num, 0, std::ptr::null_mut());
        assert_eq!((err(), num), (GL_NO_ERROR, 0));
        glEnableDriverControlQCOM(0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glDisableDriverControlQCOM(3);
        assert_eq!(err(), GL_INVALID_VALUE);
        let mut buf = [0i8; 8];
        glGetDriverControlStringQCOM(0, 8, std::ptr::null_mut(), buf.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}

#[test]
fn shader_core_counts_and_active_cores() {
    let h = new_ctx(Profile::Es);
    unsafe {
        assert_eq!(int(GL_SHADER_CORE_COUNT_ARM), 1);
        assert_eq!(int(GL_SHADER_CORE_ACTIVE_COUNT_ARM), 1);
        glMaxActiveShaderCoresARM(0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glMaxActiveShaderCoresARM(2);
        assert_eq!(err(), GL_INVALID_VALUE);
        glMaxActiveShaderCoresARM(1);
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(int(GL_SHADER_CORE_ACTIVE_COUNT_ARM), 1);
    }
    done(h);
}
