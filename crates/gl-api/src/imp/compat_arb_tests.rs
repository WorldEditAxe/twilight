//! ARB_vertex_program / ARB_fragment_program / ATI_fragment_shader tests through the C ABI.

use std::ffi::{c_void, CStr};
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

fn compat() -> u32 {
    new_ctx(Profile::Compatibility)
}

fn done(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

fn err() -> u32 {
    // SAFETY: plain call.
    unsafe { glGetError() }
}

const VP: &str = "!!ARBvp1.0\nPARAM c = program.local[0];\nMOV result.position, vertex.position;\nMOV result.color, c;\nEND\n";
const FP: &str = "!!ARBfp1.0\nMOV result.color, fragment.color;\nEND\n";

fn load(target: u32, src: &str) {
    // SAFETY: the string covers `len` bytes.
    unsafe { glProgramStringARB(target, GL_PROGRAM_FORMAT_ASCII_ARB, src.len() as i32, src.as_ptr().cast::<c_void>()) };
}

fn iv(target: u32, pname: u32) -> i32 {
    let mut v = -77;
    // SAFETY: one value.
    unsafe { glGetProgramivARB(target, pname, &mut v) };
    v
}

fn program_string(target: u32, len: usize) -> String {
    let mut buf = vec![0u8; len + 1];
    // SAFETY: room for `len` bytes.
    unsafe { glGetProgramStringARB(target, GL_PROGRAM_STRING_ARB, buf.as_mut_ptr().cast::<c_void>()) };
    buf.truncate(len);
    String::from_utf8(buf).unwrap()
}

#[test]
fn program_objects_bind_and_delete() {
    let h = compat();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        let mut p = [0u32; 3];
        glGenProgramsARB(3, p.as_mut_ptr());
        assert_eq!(p, [1, 2, 3]);
        // Reserved names are not programs until bound.
        assert_eq!(glIsProgramARB(1), 0);
        glBindProgramARB(GL_VERTEX_PROGRAM_ARB, 1);
        assert_eq!(glIsProgramARB(1), 1);
        // Another target for the same program is INVALID_OPERATION.
        glBindProgramARB(GL_FRAGMENT_PROGRAM_ARB, 1);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glBindProgramARB(GL_TEXTURE_2D, 1);
        assert_eq!(err(), GL_INVALID_ENUM);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_BINDING_ARB), 1);
        // Binding an unused name creates it.
        glBindProgramARB(GL_FRAGMENT_PROGRAM_ARB, 77);
        assert_eq!(glIsProgramARB(77), 1);
        glDeleteProgramsARB(2, [1u32, 77].as_ptr());
        assert_eq!(glIsProgramARB(1), 0);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_BINDING_ARB), 0);
        assert_eq!(iv(GL_FRAGMENT_PROGRAM_ARB, GL_PROGRAM_BINDING_ARB), 0);
        glGenProgramsARB(-1, p.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        assert_eq!(err(), 0);
    }
    done(h);
}

#[test]
fn load_valid_and_invalid_programs() {
    let h = compat();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        let mut p = 0u32;
        glGenProgramsARB(1, &mut p);
        glBindProgramARB(GL_VERTEX_PROGRAM_ARB, p);
        load(GL_VERTEX_PROGRAM_ARB, VP);
        assert_eq!(err(), 0);
        let mut pos = 5;
        glGetIntegerv(GL_PROGRAM_ERROR_POSITION_ARB, &mut pos);
        assert_eq!(pos, -1);
        assert_eq!(program_string(GL_VERTEX_PROGRAM_ARB, VP.len()), VP);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_LENGTH_ARB), VP.len() as i32);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_FORMAT_ARB), GL_PROGRAM_FORMAT_ASCII_ARB as i32);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_INSTRUCTIONS_ARB), 2);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_NATIVE_INSTRUCTIONS_ARB), 2);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_UNDER_NATIVE_LIMITS_ARB), 1);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_MAX_PROGRAM_ENV_PARAMETERS_ARB), 256);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_MAX_PROGRAM_LOCAL_PARAMETERS_ARB), 4096);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_MAX_PROGRAM_ADDRESS_REGISTERS_ARB), 2);
        assert_eq!(iv(GL_FRAGMENT_PROGRAM_ARB, GL_MAX_PROGRAM_ADDRESS_REGISTERS_ARB), 0);
        // The fragment-only queries are invalid on the vertex target.
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_ALU_INSTRUCTIONS_ARB), -77);
        assert_eq!(err(), GL_INVALID_ENUM);
        load(GL_FRAGMENT_PROGRAM_ARB, FP);
        assert_eq!(err(), 0);
        assert_eq!(iv(GL_FRAGMENT_PROGRAM_ARB, GL_PROGRAM_ALU_INSTRUCTIONS_ARB), 1);
        assert_eq!(iv(GL_FRAGMENT_PROGRAM_ARB, GL_MAX_PROGRAM_TEX_INDIRECTIONS_ARB), 512);
        assert_eq!(iv(GL_FRAGMENT_PROGRAM_ARB, GL_MAX_PROGRAM_ATTRIBS_ARB), 10);

        // A syntax error: INVALID_OPERATION with position and string; the old program stays.
        let bad = "!!ARBvp1.0\nBOGUS result.position, vertex.position;\nEND\n";
        load(GL_VERTEX_PROGRAM_ARB, bad);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glGetIntegerv(GL_PROGRAM_ERROR_POSITION_ARB, &mut pos);
        assert!(pos >= 0);
        let s = glGetString(GL_PROGRAM_ERROR_STRING_ARB);
        assert!(!s.is_null());
        let s = CStr::from_ptr(s.cast()).to_str().unwrap();
        assert!(s.starts_with("line 2: "), "{s}");
        assert_eq!(program_string(GL_VERTEX_PROGRAM_ARB, VP.len()), VP);
        // A wrong header for the target.
        load(GL_FRAGMENT_PROGRAM_ARB, VP);
        assert_eq!(err(), GL_INVALID_OPERATION);
        // A good load clears the position.
        load(GL_FRAGMENT_PROGRAM_ARB, FP);
        glGetIntegerv(GL_PROGRAM_ERROR_POSITION_ARB, &mut pos);
        assert_eq!(pos, -1);

        glProgramStringARB(GL_VERTEX_PROGRAM_ARB, GL_TEXTURE_2D, 1, VP.as_ptr().cast());
        assert_eq!(err(), GL_INVALID_ENUM);
        glProgramStringARB(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_FORMAT_ASCII_ARB, -1, VP.as_ptr().cast());
        assert_eq!(err(), GL_INVALID_VALUE);
        glProgramStringARB(GL_TEXTURE_2D, GL_PROGRAM_FORMAT_ASCII_ARB, 1, VP.as_ptr().cast());
        assert_eq!(err(), GL_INVALID_ENUM);
        // An empty string is a parse error, not a crash.
        glProgramStringARB(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_FORMAT_ASCII_ARB, 0, std::ptr::null());
        assert_eq!(err(), GL_INVALID_OPERATION);
    }
    done(h);
}

#[test]
fn env_and_local_parameters() {
    let h = compat();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        let mut p = 0u32;
        glGenProgramsARB(1, &mut p);
        glBindProgramARB(GL_VERTEX_PROGRAM_ARB, p);
        glProgramEnvParameter4fARB(GL_VERTEX_PROGRAM_ARB, 3, 1.0, 2.0, 3.0, 4.0);
        glProgramEnvParameter4dvARB(GL_FRAGMENT_PROGRAM_ARB, 255, [5.0f64, 6.0, 7.0, 8.0].as_ptr());
        glProgramLocalParameter4dARB(GL_VERTEX_PROGRAM_ARB, 4095, 9.0, 10.0, 11.0, 12.0);
        assert_eq!(err(), 0);
        let mut f = [0.0f32; 4];
        glGetProgramEnvParameterfvARB(GL_VERTEX_PROGRAM_ARB, 3, f.as_mut_ptr());
        assert_eq!(f, [1.0, 2.0, 3.0, 4.0]);
        // Env parameters are per target.
        glGetProgramEnvParameterfvARB(GL_FRAGMENT_PROGRAM_ARB, 3, f.as_mut_ptr());
        assert_eq!(f, [0.0; 4]);
        let mut d = [0.0f64; 4];
        glGetProgramEnvParameterdvARB(GL_FRAGMENT_PROGRAM_ARB, 255, d.as_mut_ptr());
        assert_eq!(d, [5.0, 6.0, 7.0, 8.0]);
        glGetProgramLocalParameterdvARB(GL_VERTEX_PROGRAM_ARB, 4095, d.as_mut_ptr());
        assert_eq!(d, [9.0, 10.0, 11.0, 12.0]);
        // Local parameters belong to the bound program.
        let mut q = 0u32;
        glGenProgramsARB(1, &mut q);
        glBindProgramARB(GL_VERTEX_PROGRAM_ARB, q);
        glGetProgramLocalParameterfvARB(GL_VERTEX_PROGRAM_ARB, 4095, f.as_mut_ptr());
        assert_eq!(f, [0.0; 4]);
        glBindProgramARB(GL_VERTEX_PROGRAM_ARB, p);
        glGetProgramLocalParameterfvARB(GL_VERTEX_PROGRAM_ARB, 4095, f.as_mut_ptr());
        assert_eq!(f, [9.0, 10.0, 11.0, 12.0]);

        // Limits and errors.
        glProgramEnvParameter4fARB(GL_VERTEX_PROGRAM_ARB, 256, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glProgramLocalParameter4fARB(GL_VERTEX_PROGRAM_ARB, 4096, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glProgramLocalParameter4fARB(GL_TEXTURE_2D, 0, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(err(), GL_INVALID_ENUM);
        glGetProgramEnvParameterfvARB(GL_VERTEX_PROGRAM_ARB, 256, f.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);

        // EXT_gpu_program_parameters.
        let many: Vec<f32> = (0..12).map(|i| i as f32).collect();
        glProgramEnvParameters4fvEXT(GL_VERTEX_PROGRAM_ARB, 10, 3, many.as_ptr());
        glGetProgramEnvParameterfvARB(GL_VERTEX_PROGRAM_ARB, 12, f.as_mut_ptr());
        assert_eq!(f, [8.0, 9.0, 10.0, 11.0]);
        glProgramEnvParameters4fvEXT(GL_VERTEX_PROGRAM_ARB, 254, 3, many.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glProgramLocalParameters4fvEXT(GL_VERTEX_PROGRAM_ARB, 0, -1, many.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glProgramLocalParameters4fvEXT(GL_VERTEX_PROGRAM_ARB, 1, 2, many.as_ptr());
        glGetProgramLocalParameterfvARB(GL_VERTEX_PROGRAM_ARB, 2, f.as_mut_ptr());
        assert_eq!(f, [4.0, 5.0, 6.0, 7.0]);

        // NaN payloads of float parameters survive bit for bit.
        let nan = f32::from_bits(0x7fa0_0001);
        glProgramEnvParameter4fvARB(GL_FRAGMENT_PROGRAM_ARB, 0, [nan, 0.0, 0.0, 0.0].as_ptr());
        glGetProgramEnvParameterfvARB(GL_FRAGMENT_PROGRAM_ARB, 0, f.as_mut_ptr());
        assert_eq!(f[0].to_bits(), 0x7fa0_0001);
    }
    done(h);
}

#[test]
fn named_programs_ext() {
    let h = compat();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        glNamedProgramStringEXT(5, GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_FORMAT_ASCII_ARB, VP.len() as i32, VP.as_ptr().cast());
        assert_eq!(err(), 0);
        // The named program was created; the bound one was not touched.
        assert_eq!(glIsProgramARB(5), 1);
        assert_eq!(iv(GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_LENGTH_ARB), 0);
        let mut v = 0;
        glGetNamedProgramivEXT(5, GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_LENGTH_ARB, &mut v);
        assert_eq!(v, VP.len() as i32);
        let mut buf = vec![0u8; VP.len()];
        glGetNamedProgramStringEXT(5, GL_VERTEX_PROGRAM_ARB, GL_PROGRAM_STRING_ARB, buf.as_mut_ptr().cast());
        assert_eq!(buf, VP.as_bytes());
        glNamedProgramLocalParameter4fEXT(5, GL_VERTEX_PROGRAM_ARB, 7, 1.0, 2.0, 3.0, 4.0);
        glNamedProgramLocalParameters4fvEXT(5, GL_VERTEX_PROGRAM_ARB, 8, 1, [5.0f32, 6.0, 7.0, 8.0].as_ptr());
        let mut d = [0.0f64; 4];
        glGetNamedProgramLocalParameterdvEXT(5, GL_VERTEX_PROGRAM_ARB, 7, d.as_mut_ptr());
        assert_eq!(d, [1.0, 2.0, 3.0, 4.0]);
        let mut f = [0.0f32; 4];
        glGetNamedProgramLocalParameterfvEXT(5, GL_VERTEX_PROGRAM_ARB, 8, f.as_mut_ptr());
        assert_eq!(f, [5.0, 6.0, 7.0, 8.0]);
        assert_eq!(err(), 0);
        // Wrong target for the named program; bad format; bad index.
        glNamedProgramLocalParameter4fEXT(5, GL_FRAGMENT_PROGRAM_ARB, 0, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glNamedProgramStringEXT(5, GL_VERTEX_PROGRAM_ARB, GL_TEXTURE_2D, 1, VP.as_ptr().cast());
        assert_eq!(err(), GL_INVALID_ENUM);
        glNamedProgramLocalParameter4fEXT(5, GL_VERTEX_PROGRAM_ARB, 4096, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glGetNamedProgramStringEXT(5, GL_VERTEX_PROGRAM_ARB, GL_TEXTURE_2D, buf.as_mut_ptr().cast());
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn program_matrices_and_queries() {
    let h = compat();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        let mut n = 0;
        glGetIntegerv(GL_MAX_PROGRAM_MATRICES_ARB, &mut n);
        assert_eq!(n, 8);
        glGetIntegerv(GL_MAX_PROGRAM_MATRIX_STACK_DEPTH_ARB, &mut n);
        assert_eq!(n, 4);
        glMatrixMode(GL_MATRIX2_ARB);
        glOrtho(0.0, 2.0, 0.0, 2.0, -1.0, 1.0);
        let mut out = [0.0f32; 16];
        glGetFloatv(GL_CURRENT_MATRIX_ARB, out.as_mut_ptr());
        assert_eq!((out[0], out[5], out[10], out[12], out[13]), (1.0, 1.0, -1.0, -1.0, -1.0));
        glGetFloatv(GL_TRANSPOSE_CURRENT_MATRIX_ARB, out.as_mut_ptr());
        assert_eq!((out[0], out[5], out[10], out[3], out[7]), (1.0, 1.0, -1.0, -1.0, -1.0));
        glGetIntegerv(GL_CURRENT_MATRIX_STACK_DEPTH_ARB, &mut n);
        assert_eq!(n, 1);
        glPushMatrix();
        glGetIntegerv(GL_CURRENT_MATRIX_STACK_DEPTH_ARB, &mut n);
        assert_eq!(n, 2);
        // The modelview matrix is the current one in its own mode.
        glMatrixMode(GL_MODELVIEW);
        glGetFloatv(GL_CURRENT_MATRIX_ARB, out.as_mut_ptr());
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(err(), 0);
    }
    done(h);
}

#[test]
fn core_profile_refuses_arb_programs() {
    let h = new_ctx(Profile::Core);
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        let mut p = 0u32;
        glGenProgramsARB(1, &mut p);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glBindProgramARB(GL_VERTEX_PROGRAM_ARB, 1);
        assert_eq!(err(), GL_INVALID_OPERATION);
        assert_eq!(glIsProgramARB(1), 0);
        glBeginFragmentShaderATI();
        assert_eq!(err(), GL_INVALID_OPERATION);
        assert_eq!(glGenFragmentShadersATI(1), 0);
        assert_eq!(err(), GL_INVALID_OPERATION);
    }
    done(h);
}

#[test]
fn ati_fragment_shader_recording() {
    let h = compat();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        assert_eq!(glGenFragmentShadersATI(0), 0);
        assert_eq!(err(), GL_INVALID_VALUE);
        let id = glGenFragmentShadersATI(2);
        assert_eq!(id, 1);
        assert_eq!(glGenFragmentShadersATI(1), 3);
        glBindFragmentShaderATI(id);
        // Recording commands outside a definition.
        glPassTexCoordATI(GL_REG_0_ATI, GL_TEXTURE0, GL_SWIZZLE_STR_ATI);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glEndFragmentShaderATI();
        assert_eq!(err(), GL_INVALID_OPERATION);

        glBeginFragmentShaderATI();
        // Nested definition, and the commands that need no definition open.
        glBeginFragmentShaderATI();
        assert_eq!(err(), GL_INVALID_OPERATION);
        glBindFragmentShaderATI(2);
        assert_eq!(err(), GL_INVALID_OPERATION);
        glDeleteFragmentShaderATI(2);
        assert_eq!(err(), GL_INVALID_OPERATION);
        assert_eq!(glGenFragmentShadersATI(1), 0);
        assert_eq!(err(), GL_INVALID_OPERATION);
        // Argument errors.
        glPassTexCoordATI(GL_TEXTURE0, GL_TEXTURE0, GL_SWIZZLE_STR_ATI);
        assert_eq!(err(), GL_INVALID_ENUM);
        glSetFragmentShaderConstantATI(GL_CON_7_ATI + 1, [0.0f32; 4].as_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
        // A valid body.
        glColorFragmentOp1ATI(GL_MOV_ATI, GL_REG_0_ATI, GL_NONE, GL_NONE, GL_PRIMARY_COLOR, GL_NONE, GL_NONE);
        glAlphaFragmentOp1ATI(GL_MOV_ATI, GL_REG_0_ATI, GL_NONE, GL_PRIMARY_COLOR, GL_NONE, GL_NONE);
        glSetFragmentShaderConstantATI(GL_CON_0_ATI, [1.0f32, 0.5, 0.25, 0.0].as_ptr());
        assert_eq!(err(), 0);
        glEndFragmentShaderATI();
        assert_eq!(err(), 0);

        // An empty definition is invalid at the end.
        glBindFragmentShaderATI(2);
        glBeginFragmentShaderATI();
        glEndFragmentShaderATI();
        assert_eq!(err(), GL_INVALID_OPERATION);
        // A failed operation does not abort the definition.
        glBeginFragmentShaderATI();
        glColorFragmentOp1ATI(0, GL_REG_0_ATI, GL_NONE, GL_NONE, GL_PRIMARY_COLOR, GL_NONE, GL_NONE);
        assert_eq!(err(), GL_INVALID_ENUM);
        glColorFragmentOp2ATI(GL_ADD_ATI, GL_REG_0_ATI, GL_NONE, GL_NONE, GL_PRIMARY_COLOR, GL_NONE, GL_NONE, GL_ONE, GL_NONE, GL_NONE);
        glEndFragmentShaderATI();
        assert_eq!(err(), 0);

        // Deleting the bound shader unbinds it; deleting nothing is fine.
        glDeleteFragmentShaderATI(2);
        glDeleteFragmentShaderATI(0);
        assert_eq!(err(), 0);
        // Global constants outside a definition.
        glSetFragmentShaderConstantATI(GL_CON_7_ATI, [1.0f32; 4].as_ptr());
        assert_eq!(err(), 0);
    }
    done(h);
}

#[test]
fn parameters_compile_into_display_lists() {
    let h = compat();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        let mut p = 0u32;
        glGenProgramsARB(1, &mut p);
        glBindProgramARB(GL_VERTEX_PROGRAM_ARB, p);
        let l = glGenLists(1);
        glNewList(l, GL_COMPILE);
        let v = [1.0f32, 2.0, 3.0, 4.0];
        glProgramLocalParameter4fvARB(GL_VERTEX_PROGRAM_ARB, 1, v.as_ptr());
        glEndList();
        let mut f = [0.0f32; 4];
        glGetProgramLocalParameterfvARB(GL_VERTEX_PROGRAM_ARB, 1, f.as_mut_ptr());
        assert_eq!(f, [0.0; 4]);
        glCallList(l);
        glGetProgramLocalParameterfvARB(GL_VERTEX_PROGRAM_ARB, 1, f.as_mut_ptr());
        assert_eq!(f, v);
        assert_eq!(err(), 0);
    }
    done(h);
}

#[test]
fn shader_objects_arb_handle_api_round_trip() {
    let h = compat();
    // SAFETY: every pointer is valid for the sizes passed.
    unsafe {
        let s = glCreateShaderObjectARB(GL_VERTEX_SHADER);
        let p = glCreateProgramObjectARB();
        glAttachObjectARB(p, s);
        let mut v = 0;
        glGetObjectParameterivARB(s, GL_OBJECT_TYPE_ARB, &mut v);
        assert_eq!(v as u32, GL_SHADER_OBJECT_ARB);
        glGetObjectParameterivARB(s, GL_OBJECT_SUBTYPE_ARB, &mut v);
        assert_eq!(v as u32, GL_VERTEX_SHADER);
        glGetObjectParameterivARB(p, GL_OBJECT_TYPE_ARB, &mut v);
        assert_eq!(v as u32, GL_PROGRAM_OBJECT_ARB);
        glGetObjectParameterivARB(p, GL_COMPILE_STATUS, &mut v);
        assert_eq!(err(), GL_INVALID_OPERATION);
        let mut n = 0;
        let mut objs = [0u32; 2];
        glGetAttachedObjectsARB(p, 2, &mut n, objs.as_mut_ptr());
        assert_eq!((n, objs[0]), (1, s));
        glUseProgramObjectARB(p);
        assert_eq!(glGetHandleARB(GL_PROGRAM_OBJECT_ARB), 0, "an unlinked program cannot be used");
        err();
        glDetachObjectARB(p, s);
        glDeleteObjectARB(s);
        glDeleteObjectARB(p);
        glDeleteObjectARB(12345);
        assert_eq!(err(), GL_INVALID_VALUE);
        glGetObjectParameterivARB(p, GL_OBJECT_TYPE_ARB, &mut v);
        assert_eq!(err(), GL_INVALID_VALUE);
    }
    done(h);
}
