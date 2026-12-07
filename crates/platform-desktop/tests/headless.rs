//! The smoke test through the Rust API: the gl-api entry points called as functions, context lifecycle through the
//! `twilight_*` embedding API. Needs a GPU (Dawn); run on the build server.
#![allow(clippy::undocumented_unsafe_blocks)]

use gl_api::gen::entry::*;
use gl_core::enums::*;

fn near(a: u8, b: u8) -> bool {
    a.abs_diff(b) <= 1
}

#[test]
fn headless_clear_and_readback() {
    if GL::twilight_init() != 1 {
        eprintln!("skipped: no Dawn adapter");
        return;
    }
    let ctx = GL::twilight_context_create(16, 16, 0, 4, 6, 0, 0);
    assert_ne!(ctx, 0);
    assert_eq!(GL::twilight_make_current(ctx), 1);
    unsafe {
        assert_eq!(glGetError(), 0);
        for name in [GL_VENDOR, GL_RENDERER, GL_VERSION, GL_SHADING_LANGUAGE_VERSION] {
            let s = glGetString(name);
            assert!(!s.is_null(), "glGetString({name:#x})");
            let s = std::ffi::CStr::from_ptr(s.cast()).to_string_lossy().into_owned();
            assert!(!s.is_empty());
            println!("{name:#x}: {s}");
        }
        glClearColor(0.25, 0.5, 0.75, 1.0);
        glClear(GL_COLOR_BUFFER_BIT);
        let mut px = [0u8; 16 * 16 * 4];
        glReadPixels(0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, px.as_mut_ptr().cast());
        assert_eq!(glGetError(), 0);
        for p in px.chunks(4) {
            assert!(near(p[0], 64) && near(p[1], 128) && near(p[2], 191) && near(p[3], 255), "{p:?}");
        }

        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, 8, 8);
        glClearColor(1.0, 0.0, 0.0, 1.0);
        glClear(GL_COLOR_BUFFER_BIT);
        glReadPixels(0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, px.as_mut_ptr().cast());
        for y in 0..16 {
            for x in 0..16 {
                let p = &px[(y * 16 + x) * 4..][..4];
                let want = if x < 8 && y < 8 { [255, 0, 0, 255] } else { [64, 128, 191, 255] };
                assert!((0..4).all(|i| near(p[i], want[i])), "({x},{y}) {p:?} != {want:?}");
            }
        }

        let mut vp = [-1i32; 4];
        glGetIntegerv(GL_VIEWPORT, vp.as_mut_ptr());
        assert_eq!(vp, [0, 0, 16, 16]);
        let mut cc = [-1f32; 4];
        glGetFloatv(GL_COLOR_CLEAR_VALUE, cc.as_mut_ptr());
        assert_eq!(cc, [1.0, 0.0, 0.0, 1.0]);

        glBindBuffer(GL_ARRAY_BUFFER, 1);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        // (an unnamed buffer in a core context: GL_INVALID_OPERATION from the implemented command)
        glFinish();
        assert_eq!(glGetError(), 0);
    }
    assert_eq!(GL::twilight_make_current(0), 1);
    assert_eq!(GL::twilight_context_destroy(ctx), 1);
}
