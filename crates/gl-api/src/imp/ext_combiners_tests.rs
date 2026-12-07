//! GL_NV_register_combiners and GL_NV_register_combiners2 through the C ABI.

use std::sync::Arc;

use gl_core::enums::*;
use gl_core::types::GLenum;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

const COMBINER0: GLenum = 0x8550;
const COMBINER1: GLenum = 0x8551;
const RGB: GLenum = 0x1907;
const ALPHA: GLenum = 0x1906;
const BLUE: GLenum = 0x1905;
const VARIABLE_A: GLenum = 0x8523;
const VARIABLE_B: GLenum = 0x8524;
const VARIABLE_D: GLenum = 0x8526;
const VARIABLE_G: GLenum = 0x8529;
const SPARE0: GLenum = 0x852E;
const SPARE1: GLenum = 0x852F;
const DISCARD: GLenum = 0x8530;
const E_TIMES_F: GLenum = 0x8531;
const SPARE0_PLUS: GLenum = 0x8532;
const UNSIGNED_IDENTITY: GLenum = 0x8536;
const SIGNED_NEGATE: GLenum = 0x853D;
const SCALE_BY_FOUR: GLenum = 0x853F;
const BIAS_NEG_HALF: GLenum = 0x8541;
const COMBINER_INPUT: GLenum = 0x8542;
const COMBINER_AB_OUTPUT: GLenum = 0x854A;
const NUM_GENERAL: GLenum = 0x854E;
const REGISTER_COMBINERS: GLenum = 0x8522;
const PER_STAGE_CONSTANTS: GLenum = 0x8535;
const CONSTANT_COLOR0: GLenum = 0x852A;
const PRIMARY_COLOR: GLenum = 0x852C;
const TEXTURE0: GLenum = 0x84C0;
const FOG_TOKEN: GLenum = 0x0B60;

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
fn combiner_parameters_and_enables() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        glEnable(REGISTER_COMBINERS);
        assert_eq!((glIsEnabled(REGISTER_COMBINERS), err()), (1, GL_NO_ERROR));
        glDisable(REGISTER_COMBINERS);
        assert_eq!(glIsEnabled(REGISTER_COMBINERS), 0);
        glEnable(PER_STAGE_CONSTANTS);
        assert_eq!(glIsEnabled(PER_STAGE_CONSTANTS), 1);
        glDisable(PER_STAGE_CONSTANTS);

        let mut n = 0i32;
        glGetIntegerv(NUM_GENERAL, &mut n);
        assert_eq!(n, 1);
        glCombinerParameteriNV(NUM_GENERAL, 2);
        glGetIntegerv(NUM_GENERAL, &mut n);
        assert_eq!((n, err()), (2, GL_NO_ERROR));
        glCombinerParameteriNV(NUM_GENERAL, 0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glCombinerParameteriNV(NUM_GENERAL, 9);
        assert_eq!(err(), GL_INVALID_VALUE);
        glCombinerParameteriNV(0x1234, 1);
        assert_eq!(err(), GL_INVALID_ENUM);
        let c = [2.0f32, -1.0, 0.25, 1.0];
        glCombinerParameterfvNV(CONSTANT_COLOR0, c.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let s = [1.0f32, 0.5, 0.0, 0.0];
        glCombinerStageParameterfvNV(COMBINER1, CONSTANT_COLOR0, s.as_ptr());
        let mut back = [0f32; 4];
        glGetCombinerStageParameterfvNV(COMBINER1, CONSTANT_COLOR0, back.as_mut_ptr());
        assert_eq!((back, err()), (s, GL_NO_ERROR));
        glGetCombinerStageParameterfvNV(0x1234, CONSTANT_COLOR0, back.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn combiner_input_output_and_final_validate_and_query() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context.
    unsafe {
        glCombinerInputNV(COMBINER0, RGB, VARIABLE_A, PRIMARY_COLOR, UNSIGNED_IDENTITY, RGB);
        assert_eq!(err(), GL_NO_ERROR);
        let mut v = 0i32;
        glGetCombinerInputParameterivNV(COMBINER0, RGB, VARIABLE_A, COMBINER_INPUT, &mut v);
        assert_eq!((v as u32, err()), (PRIMARY_COLOR, GL_NO_ERROR));
        glCombinerInputNV(COMBINER0, ALPHA, VARIABLE_B, TEXTURE0, SIGNED_NEGATE, BLUE);
        assert_eq!(err(), GL_NO_ERROR);
        glCombinerInputNV(COMBINER0, RGB, VARIABLE_B, TEXTURE0, SIGNED_NEGATE, BLUE);
        assert_eq!(err(), GL_INVALID_OPERATION, "BLUE on the RGB portion");
        glCombinerInputNV(COMBINER0, ALPHA, VARIABLE_B, TEXTURE0, SIGNED_NEGATE, RGB);
        assert_eq!(err(), GL_INVALID_OPERATION, "RGB on the alpha portion");
        glCombinerInputNV(COMBINER0, RGB, VARIABLE_B, FOG_TOKEN, UNSIGNED_IDENTITY, ALPHA);
        assert_eq!(err(), GL_INVALID_OPERATION, "FOG with ALPHA in a general stage");
        glCombinerInputNV(COMBINER0, RGB, VARIABLE_B, E_TIMES_F, UNSIGNED_IDENTITY, RGB);
        assert_eq!(err(), GL_INVALID_ENUM);
        glCombinerInputNV(COMBINER0, RGB, VARIABLE_B, TEXTURE0, 0x1234, RGB);
        assert_eq!(err(), GL_INVALID_ENUM);

        glCombinerOutputNV(COMBINER0, RGB, SPARE0, SPARE0, DISCARD, 0, 0, 1, 0, 0);
        assert_eq!(err(), GL_INVALID_OPERATION, "duplicate output registers");
        glCombinerOutputNV(COMBINER0, ALPHA, SPARE0, DISCARD, DISCARD, 0, 0, 1, 0, 0);
        assert_eq!(err(), GL_INVALID_VALUE, "dot product on the alpha portion");
        glCombinerOutputNV(COMBINER0, RGB, SPARE0, DISCARD, SPARE1, SCALE_BY_FOUR, BIAS_NEG_HALF, 0, 0, 0);
        assert_eq!(err(), GL_INVALID_OPERATION, "bias -1/2 with scale by four");
        glCombinerOutputNV(COMBINER0, RGB, SPARE0, DISCARD, SPARE1, 0x853F, 0, 0, 0, 1);
        assert_eq!(err(), GL_NO_ERROR);
        let mut o = 0i32;
        glGetCombinerOutputParameterivNV(COMBINER0, RGB, COMBINER_AB_OUTPUT, &mut o);
        assert_eq!((o as u32, err()), (SPARE0, GL_NO_ERROR));

        glFinalCombinerInputNV(VARIABLE_G, PRIMARY_COLOR, UNSIGNED_IDENTITY, RGB);
        assert_eq!(err(), GL_INVALID_OPERATION, "G with RGB usage");
        glFinalCombinerInputNV(VARIABLE_D, E_TIMES_F, UNSIGNED_IDENTITY, ALPHA);
        assert_eq!(err(), GL_INVALID_OPERATION, "pseudo input with ALPHA usage");
        glFinalCombinerInputNV(VARIABLE_A, SPARE0_PLUS, UNSIGNED_IDENTITY, RGB);
        assert_eq!(err(), GL_INVALID_OPERATION, "A with SPARE0_PLUS_SECONDARY_COLOR");
        glFinalCombinerInputNV(VARIABLE_B, SPARE0_PLUS, UNSIGNED_IDENTITY, BLUE);
        assert_eq!(err(), GL_INVALID_OPERATION, "BLUE on a non-G variable");
        glFinalCombinerInputNV(VARIABLE_B, SPARE0_PLUS, UNSIGNED_IDENTITY, RGB);
        assert_eq!(err(), GL_NO_ERROR);
        let mut f = 0i32;
        glGetFinalCombinerInputParameterivNV(VARIABLE_B, COMBINER_INPUT, &mut f);
        assert_eq!((f as u32, err()), (SPARE0_PLUS, GL_NO_ERROR));
        glGetFinalCombinerInputParameterivNV(VARIABLE_B, 0x1234, &mut f);
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn combiners_are_compatibility_only() {
    let h = new_ctx(Profile::Core);
    // SAFETY: plain call on the current context.
    unsafe {
        glCombinerParameteriNV(NUM_GENERAL, 2);
        assert_eq!(err(), GL_INVALID_OPERATION);
    }
    done(h);
}
