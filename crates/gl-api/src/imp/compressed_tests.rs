//! Tests of the compressed texture entry points through the generated C ABI.

use std::ffi::c_void;
use std::sync::Arc;

use gl_core::enums::*;
use gl_core::ContextAttribs;

use crate::gen::entry::*;
use crate::runtime;

/// A current context over an adapter with `texture-compression-bc`.
fn current() -> u32 {
    let adapter: gpu::SharedAdapter = Arc::new(gpu::testing::NullAdapter::with_features(
        [gpu::Feature::TextureCompressionBc, gpu::Feature::TextureCompressionBcSliced3d].into_iter().collect(),
    ));
    let h = runtime::create_context(adapter, &ContextAttribs::default(), 0).expect("context");
    assert!(runtime::make_current(h));
    h
}

fn release(h: u32) {
    runtime::make_current(0);
    runtime::destroy_context(h);
}

#[test]
fn compressed_images_through_the_c_abi() {
    let h = current();
    let mut t = 0u32;
    let blocks: Vec<u8> = (0..32).collect();
    let (mut compressed, mut size) = (0i32, 0i32);
    let mut out = [0xEEu8; 40];
    // SAFETY: pointers are valid for the sizes the commands read and write.
    unsafe {
        glGenTextures(1, &mut t);
        glBindTexture(GL_TEXTURE_2D, t);
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, 8, 0, 32, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &mut compressed);
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &mut size);
        // the null adapter reads back zeros; the room beyond the image keeps its bytes
        glGetCompressedTexImage(GL_TEXTURE_2D, 0, out.as_mut_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        // bufSize too small
        glGetnCompressedTexImage(GL_TEXTURE_2D, 0, 31, out.as_mut_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glGetnCompressedTexImage(GL_TEXTURE_2D, 0, 32, out.as_mut_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetnCompressedTexImage(GL_TEXTURE_2D, 0, -1, out.as_mut_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glGetCompressedTextureImage(t, 0, 32, out.as_mut_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetCompressedTextureSubImage(t, 0, 4, 4, 0, 4, 4, 1, 8, out.as_mut_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetCompressedTextureSubImage(t, 0, 2, 4, 0, 4, 4, 1, 8, out.as_mut_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
    }
    assert_eq!((compressed, size), (1, 32));
    assert_eq!(&out[..32], &[0u8; 32]);
    assert_eq!(&out[32..], &[0xEEu8; 8]);
    release(h);
}

#[test]
fn compressed_sub_images_and_errors_through_the_c_abi() {
    let h = current();
    let mut t = 0u32;
    let blocks = [9u8; 32];
    // SAFETY: pointers are valid for the sizes the commands read.
    unsafe {
        glGenTextures(1, &mut t);
        glBindTexture(GL_TEXTURE_2D, t);
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, 8, 0, 32, std::ptr::null());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 4, 0, 4, 4, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glCompressedTextureSubImage2D(t, 0, 0, 4, 8, 4, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 16, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        // wrong imageSize, unaligned offset, wrong format, bad target, the ARB alias
        glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_INVALID_VALUE);
        glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 1, 0, 4, 4, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 16, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        glCompressedTexSubImage2D(GL_TEXTURE_3D, 0, 0, 0, 4, 4, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        glCompressedTexImage2DARB(GL_TEXTURE_2D, 1, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, 4, 0, 8, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, 8, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_INVALID_ENUM);
        // 1D and 3D entry points
        let mut t3 = 0u32;
        glGenTextures(1, &mut t3);
        glBindTexture(GL_TEXTURE_3D, t3);
        glCompressedTexImage3D(GL_TEXTURE_3D, 0, GL_COMPRESSED_RGBA_BPTC_UNORM, 4, 4, 2, 0, 32, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glCompressedTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 1, 4, 4, 1, GL_COMPRESSED_RGBA_BPTC_UNORM, 16, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glCompressedTextureSubImage3D(t3, 0, 0, 0, 0, 4, 4, 1, GL_COMPRESSED_RGBA_BPTC_UNORM, 16, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_NO_ERROR);
        let mut t1 = 0u32;
        glGenTextures(1, &mut t1);
        glBindTexture(GL_TEXTURE_1D, t1);
        glCompressedTexSubImage1D(GL_TEXTURE_1D, 0, 0, 4, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, blocks.as_ptr().cast::<c_void>());
        assert_eq!(glGetError(), GL_INVALID_OPERATION, "no image");
    }
    release(h);
}

#[test]
fn compressed_data_from_a_pixel_unpack_buffer() {
    let h = current();
    let (mut t, mut b) = (0u32, 0u32);
    let data = [3u8; 64];
    // SAFETY: pointers are valid; with a pixel unpack buffer bound the data argument is an offset.
    unsafe {
        glGenTextures(1, &mut t);
        glBindTexture(GL_TEXTURE_2D, t);
        glGenBuffers(1, &mut b);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, b);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, 64, data.as_ptr().cast::<c_void>(), GL_STATIC_DRAW);
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, 8, 0, 32, 16usize as *const c_void);
        assert_eq!(glGetError(), GL_NO_ERROR);
        // past the end of the buffer
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8, 8, 0, 32, 40usize as *const c_void);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
        // a pack buffer receives the blocks
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, b);
        glGetCompressedTexImage(GL_TEXTURE_2D, 0, std::ptr::null_mut());
        assert_eq!(glGetError(), GL_NO_ERROR);
        glGetCompressedTexImage(GL_TEXTURE_2D, 0, 40usize as *mut c_void);
        assert_eq!(glGetError(), GL_INVALID_OPERATION);
    }
    release(h);
}
