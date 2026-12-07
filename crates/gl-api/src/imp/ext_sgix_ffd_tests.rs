//! GL_SGIX_polynomial_ffd through the C ABI.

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
fn deformation_maps_and_mask_validate() {
    let h = new_ctx(Profile::Compatibility);
    // SAFETY: plain calls on the current context; the control point arrays cover every value the orders address.
    unsafe {
        let mut mask = 1i32;
        glGetIntegerv(GL_DEFORMATIONS_MASK_SGIX, &mut mask);
        assert_eq!(mask, 0);
        glDeformSGIX(GL_GEOMETRY_DEFORMATION_BIT_SGIX | GL_TEXTURE_DEFORMATION_BIT_SGIX);
        assert_eq!(err(), GL_NO_ERROR);
        glGetIntegerv(GL_DEFORMATIONS_MASK_SGIX, &mut mask);
        assert_eq!(mask as u32, GL_GEOMETRY_DEFORMATION_BIT_SGIX | GL_TEXTURE_DEFORMATION_BIT_SGIX);
        glDeformSGIX(0x8);
        assert_eq!(err(), GL_INVALID_VALUE);
        glLoadIdentityDeformationMapSGIX(0x8);
        assert_eq!(err(), GL_NO_ERROR);

        // A 2 x 2 x 2 map that is the identity over [0,2]^3 with the control points scaled by 2.
        let mut pts = [0f32; 3 * 2 * 2 * 2];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let at = 3 * (i * 4 + j * 2 + k) as usize;
                    pts[at..at + 3].copy_from_slice(&[2.0 * i as f32, 2.0 * j as f32, 2.0 * k as f32]);
                }
            }
        }
        glDeformationMap3fSGIX(GL_GEOMETRY_DEFORMATION_SGIX, 0.0, 2.0, 3, 2, 0.0, 2.0, 6, 2, 0.0, 2.0, 12, 2, pts.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let p = [0f64; 24];
        glDeformationMap3dSGIX(GL_TEXTURE_DEFORMATION_SGIX, 0.0, 1.0, 3, 2, 0.0, 1.0, 6, 2, 0.0, 1.0, 12, 2, p.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);

        glDeformationMap3fSGIX(0x1234, 0.0, 1.0, 3, 2, 0.0, 1.0, 6, 2, 0.0, 1.0, 12, 2, pts.as_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
        glDeformationMap3fSGIX(GL_GEOMETRY_DEFORMATION_SGIX, 0.0, 1.0, 2, 2, 0.0, 1.0, 6, 2, 0.0, 1.0, 12, 2, pts.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE, "a stride below 3");
        glDeformationMap3fSGIX(GL_GEOMETRY_DEFORMATION_SGIX, 0.0, 1.0, 3, 0, 0.0, 1.0, 6, 2, 0.0, 1.0, 12, 2, pts.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE, "an order below 1");
        glDeformationMap3fSGIX(GL_GEOMETRY_DEFORMATION_SGIX, 1.0, 1.0, 3, 2, 0.0, 1.0, 6, 2, 0.0, 1.0, 12, 2, pts.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE, "equal bounds");
        glDeformationMap3fSGIX(GL_GEOMETRY_DEFORMATION_SGIX, 0.0, 1.0, 3, 65, 0.0, 1.0, 6, 1, 0.0, 1.0, 12, 1, pts.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE, "too many control points");
    }
    done(h);
}
