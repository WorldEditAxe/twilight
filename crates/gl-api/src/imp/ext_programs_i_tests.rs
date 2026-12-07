//! NV_gpu_program4 integer program parameters (stored as bit patterns of the ARB parameter slots) through the C ABI.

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

#[test]
fn integer_program_parameters_keep_their_bit_patterns() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        glProgramEnvParameterI4iNV(GL_VERTEX_PROGRAM_ARB, 3, -1, 2, 3, 4);
        assert_eq!(err(), GL_NO_ERROR);
        let mut i = [0i32; 4];
        glGetProgramEnvParameterIivNV(GL_VERTEX_PROGRAM_ARB, 3, i.as_mut_ptr());
        assert_eq!(i, [-1, 2, 3, 4]);
        let mut u = [0u32; 4];
        glGetProgramEnvParameterIuivNV(GL_VERTEX_PROGRAM_ARB, 3, u.as_mut_ptr());
        assert_eq!(u, [u32::MAX, 2, 3, 4]);

        let v: [u32; 8] = [0x7fc0_0001, 1, 0x8000_0000, 9, 10, 11, 12, 13];
        glProgramLocalParametersI4uivNV(GL_FRAGMENT_PROGRAM_ARB, 1, 2, v.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        glGetProgramLocalParameterIuivNV(GL_FRAGMENT_PROGRAM_ARB, 2, u.as_mut_ptr());
        assert_eq!(u, [10, 11, 12, 13]);
        glGetProgramLocalParameterIivNV(GL_FRAGMENT_PROGRAM_ARB, 1, i.as_mut_ptr());
        assert_eq!(i, [0x7fc0_0001, 1, i32::MIN, 9]);

        let w: [i32; 4] = [-5, 6, -7, 8];
        glProgramLocalParameterI4ivNV(GL_VERTEX_PROGRAM_ARB, 0, w.as_ptr());
        glGetProgramLocalParameterIivNV(GL_VERTEX_PROGRAM_ARB, 0, i.as_mut_ptr());
        assert_eq!(i, w);
        assert_eq!(err(), GL_NO_ERROR);

        glProgramEnvParameterI4uiNV(GL_VERTEX_PROGRAM_ARB, 1_000_000, 1, 2, 3, 4);
        assert_eq!(err(), GL_INVALID_VALUE);
        glProgramEnvParameterI4iNV(GL_GEOMETRY_PROGRAM_NV, 0, 1, 2, 3, 4);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}
