//! The modern ES / desktop extension commands (`ext_modern.rs`) through the C ABI.

use std::sync::Arc;

use gl_core::enums::*;
use gl_core::{ContextAttribs, Profile};

use crate::gen::entry::*;
use crate::runtime;

fn new_es_ctx() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let attribs = ContextAttribs { profile: Profile::Es, major: 3, minor: 2, api_gles: true, ..ContextAttribs::default() };
    let h = runtime::create_context(adapter, &attribs, 0).expect("context");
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

fn gen_texture() -> u32 {
    let mut t = [0u32];
    // SAFETY: room for one name.
    unsafe { glGenTextures(1, t.as_mut_ptr()) };
    t[0]
}

/// An immutable 2D texture of `levels` levels of RGBA8, 4x4 at level 0.
fn immutable_2d(levels: i32, format: u32) -> u32 {
    let t = gen_texture();
    // SAFETY: a bound texture of the storage command.
    unsafe {
        glBindTexture(GL_TEXTURE_2D, t);
        glTexStorage2D(GL_TEXTURE_2D, levels, format, 4, 4);
    }
    t
}

#[test]
fn copy_texture_levels_copies_matching_levels_and_checks_errors() {
    let h = new_es_ctx();
    unsafe {
        let src = immutable_2d(3, GL_RGBA8);
        let dst = immutable_2d(3, GL_RGBA8);
        glCopyTextureLevelsAPPLE(dst, src, 0, 3);
        assert_eq!(err(), GL_NO_ERROR);
        // Levels 1..3 (2x2, 1x1) are copied to the destination levels of the same sizes.
        glCopyTextureLevelsAPPLE(dst, src, 1, 2);
        assert_eq!(err(), GL_NO_ERROR);
        glCopyTextureLevelsAPPLE(dst, src, -1, 1);
        assert_eq!(err(), GL_INVALID_VALUE);
        glCopyTextureLevelsAPPLE(dst, src, 0, 0);
        assert_eq!(err(), GL_INVALID_VALUE);
        glCopyTextureLevelsAPPLE(dst, src, 2, 2);
        assert_eq!(err(), GL_INVALID_VALUE);
        glCopyTextureLevelsAPPLE(0, src, 0, 1);
        assert_eq!(err(), GL_INVALID_VALUE);
        // A mutable destination is not allowed.
        let mutable = gen_texture();
        glBindTexture(GL_TEXTURE_2D, mutable);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8 as i32, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, std::ptr::null());
        glCopyTextureLevelsAPPLE(mutable, src, 0, 1);
        assert_eq!(err(), GL_INVALID_OPERATION);
        // Different internal formats.
        let other = immutable_2d(3, GL_RGBA16F);
        glCopyTextureLevelsAPPLE(other, src, 0, 1);
        assert_eq!(err(), GL_INVALID_OPERATION);
        // Different sizes: no destination level matches the source level.
        let small = gen_texture();
        glBindTexture(GL_TEXTURE_2D, small);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 3, 3);
        glCopyTextureLevelsAPPLE(small, src, 0, 1);
        assert_eq!(err(), GL_INVALID_OPERATION);
    }
    done(h);
}

#[test]
fn multisample_multiview_attaches_views_and_samples() {
    let h = new_es_ctx();
    unsafe {
        let (mut fb, mut max) = ([0u32], [0i32]);
        glGenFramebuffers(1, fb.as_mut_ptr());
        glGetIntegerv(GL_MAX_SAMPLES_EXT, max.as_mut_ptr());
        glBindFramebuffer(GL_FRAMEBUFFER, fb[0]);
        let arr = gen_texture();
        glBindTexture(GL_TEXTURE_2D_ARRAY, arr);
        glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 4, 4, 2);
        let attach = |samples: i32, base: i32, views: i32| {
            glFramebufferTextureMultisampleMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, arr, 0, samples, base, views);
            err()
        };
        assert_eq!(attach(max[0] + 1, 0, 2), GL_INVALID_VALUE);
        assert_eq!(attach(max[0], 0, 0), GL_INVALID_VALUE);
        assert_eq!(attach(max[0], 0, 2), GL_NO_ERROR);
        let mut v = [-1i32];
        glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT, v.as_mut_ptr());
        assert_eq!(v[0], max[0]);
        // A 2D texture is not a 2D array texture.
        let flat = gen_texture();
        glBindTexture(GL_TEXTURE_2D, flat);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
        glFramebufferTextureMultisampleMultiviewOVR(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, flat, 0, max[0], 0, 2);
        assert_eq!(err(), GL_INVALID_OPERATION);
    }
    done(h);
}

fn new_compat_ctx() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::default());
    let h = runtime::create_context(adapter, &ContextAttribs { profile: Profile::Compatibility, ..ContextAttribs::default() }, 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

#[test]
fn name_gen_delete_amd_generates_and_deletes_names() {
    let h = new_compat_ctx();
    unsafe {
        let mut names = [0u32; 2];
        glGenNamesAMD(GL_TEXTURE, 2, names.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert!(names[0] != 0 && names[1] != 0 && names[0] != names[1]);
        assert_eq!(glIsNameAMD(GL_TEXTURE, names[0]), 0);
        glBindTexture(GL_TEXTURE_2D, names[0]);
        assert_eq!(glIsNameAMD(GL_TEXTURE, names[0]), 1);
        glDeleteNamesAMD(GL_TEXTURE, 2, names.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        glGenNamesAMD(GL_TEXTURE, 0, names.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glGenNamesAMD(0x1234, 1, names.as_mut_ptr());
        assert_eq!(err(), GL_INVALID_ENUM);
    }
    done(h);
}

#[test]
fn texture_storage_attribs_accept_compression_pairs_and_report_none() {
    let h = new_es_ctx();
    unsafe {
        let t = gen_texture();
        glBindTexture(GL_TEXTURE_2D, t);
        let none = [GL_SURFACE_COMPRESSION_EXT as i32, GL_SURFACE_COMPRESSION_FIXED_RATE_NONE_EXT as i32, 0];
        glTexStorageAttribs2DEXT(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4, none.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut v = [0i32];
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_IMMUTABLE_FORMAT, v.as_mut_ptr());
        assert_eq!(v[0], 1);
        let mut c = [0i32];
        glGetTexParameteriv(GL_TEXTURE_2D, GL_SURFACE_COMPRESSION_EXT, c.as_mut_ptr());
        assert_eq!(c[0], GL_SURFACE_COMPRESSION_FIXED_RATE_NONE_EXT as i32);
        // A fixed rate is accepted and stored uncompressed.
        let t2 = gen_texture();
        glBindTexture(GL_TEXTURE_3D, t2);
        let rate = [GL_SURFACE_COMPRESSION_EXT as i32, GL_SURFACE_COMPRESSION_FIXED_RATE_4BPC_EXT as i32, 0];
        glTexStorageAttribs3DEXT(GL_TEXTURE_3D, 1, GL_RGBA8, 4, 4, 2, rate.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        // Any other key or value is INVALID_VALUE.
        let bad_key = [GL_TEXTURE_BORDER as i32, GL_SURFACE_COMPRESSION_FIXED_RATE_NONE_EXT as i32, 0];
        glTexStorageAttribs2DEXT(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4, bad_key.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        let bad_value = [GL_SURFACE_COMPRESSION_EXT as i32, 0x1234, 0];
        glTexStorageAttribs2DEXT(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4, bad_value.as_ptr());
        assert_eq!(err(), GL_INVALID_VALUE);
        glBindTexture(GL_TEXTURE_2D, gen_texture());
        glTexStorageAttribs2DEXT(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4, std::ptr::null());
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn surface_compression_queries_report_no_fixed_rates() {
    let h = new_compat_ctx();
    unsafe {
        let mut v = [-1i32];
        glGetInternalformativ(GL_TEXTURE_2D, GL_RGBA8, GL_NUM_SURFACE_COMPRESSION_FIXED_RATES_EXT, 1, v.as_mut_ptr());
        assert_eq!(v[0], 0);
        assert_eq!(err(), GL_NO_ERROR);
    }
    done(h);
}

#[test]
fn sparse_amd_storage_is_sparse_when_the_flag_is_set() {
    let h = new_compat_ctx();
    unsafe {
        glTextureStorageSparseAMD(0, GL_TEXTURE_2D, GL_RGBA8, 256, 256, 1, 1, GL_TEXTURE_STORAGE_SPARSE_BIT_AMD);
        assert_eq!(err(), GL_INVALID_VALUE);
        let t = gen_texture();
        glBindTexture(GL_TEXTURE_2D, t);
        glTexStorageSparseAMD(GL_TEXTURE_2D, GL_RGBA8, 256, 256, 1, 1, GL_TEXTURE_STORAGE_SPARSE_BIT_AMD);
        assert_eq!(err(), GL_NO_ERROR);
        let mut v = [0i32];
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, v.as_mut_ptr());
        assert_eq!(v[0], 1);
        let u = gen_texture();
        glBindTexture(GL_TEXTURE_2D, u);
        glTextureStorageSparseAMD(u, GL_TEXTURE_2D, GL_RGBA8, 4, 4, 1, 1, 0);
        assert_eq!(err(), GL_NO_ERROR);
        glBindTexture(GL_TEXTURE_2D, u);
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, v.as_mut_ptr());
        assert_eq!(v[0], 0, "without the flag the storage is not sparse");
    }
    done(h);
}

#[test]
fn integer64_vertex_attributes_store_and_read_back() {
    let h = new_compat_ctx();
    unsafe {
        glVertexAttribL1i64NV(0, -1);
        assert_eq!(err(), GL_NO_ERROR);
        let mut out = [0i64; 2];
        glGetVertexAttribLi64vNV(0, GL_CURRENT_VERTEX_ATTRIB, out.as_mut_ptr());
        assert_eq!(out[0], -1);
        let v = [1u64 << 40, 2];
        glVertexAttribL2ui64vNV(1, v.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        let mut back = [0u64; 2];
        glGetVertexAttribLui64vNV(1, GL_CURRENT_VERTEX_ATTRIB, back.as_mut_ptr());
        assert_eq!(back, v);
    }
    done(h);
}

#[test]
fn translated_shader_source_is_written_for_compiled_shaders() {
    let h = new_es_ctx();
    unsafe {
        let s = glCreateShader(GL_FRAGMENT_SHADER);
        let src = b"#version 300 es\nprecision mediump float;\nout vec4 c;\nvoid main() { c = vec4(1.0); }\0";
        let ps = [src.as_ptr().cast::<std::ffi::c_char>()];
        glShaderSource(s, 1, ps.as_ptr(), std::ptr::null());
        glCompileShader(s);
        let mut status = [0i32];
        glGetShaderiv(s, GL_COMPILE_STATUS, status.as_mut_ptr());
        let mut len = [0i32];
        let mut buf = [0u8; 65536];
        glGetTranslatedShaderSourceANGLE(s, buf.len() as i32, len.as_mut_ptr(), buf.as_mut_ptr().cast());
        assert_eq!(err(), GL_NO_ERROR);
        if status[0] == GL_TRUE as i32 {
            assert!(len[0] > 0);
        } else {
            assert_eq!(len[0], 0);
        }
    }
    done(h);
}

#[test]
fn name_gen_amd_query_names_are_objects_before_first_use() {
    let h = new_compat_ctx();
    unsafe {
        let mut names = [0u32; 2];
        glGenNamesAMD(GL_QUERY_OBJECT_AMD, 2, names.as_mut_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(glIsNameAMD(GL_QUERY_OBJECT_AMD, names[0]), 1);
        assert_eq!(glIsNameAMD(GL_QUERY_OBJECT_AMD, names[1]), 1);
        assert_eq!(glIsNameAMD(GL_QUERY_OBJECT_AMD, 0x7777), 0);
        glDeleteNamesAMD(GL_QUERY_OBJECT_AMD, 1, names.as_ptr());
        assert_eq!(err(), GL_NO_ERROR);
        assert_eq!(glIsNameAMD(GL_QUERY_OBJECT_AMD, names[0]), 0);
        assert_eq!(glIsNameAMD(GL_QUERY_OBJECT_AMD, names[1]), 1);
    }
    done(h);
}
