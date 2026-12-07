//! Deferred completion of the data-returning commands (see `readback.rs`): in try-sync mode with readbacks that are
//! not complete yet, the commands validate at once, leave the client memory alone and finish on
//! `complete_deferred`; the results equal those of the blocking path.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::buffers::spy::{spy_context, Spy};
use crate::buffers::BufRef;
use crate::enums::*;
use crate::readback::ClientMem;
use crate::textures::{PixelDst, PixelSrc};
use crate::Context;

/// A deferred destination over `v` (which must outlive the completion).
fn mem(v: &mut [u8]) -> ClientMem {
    // SAFETY: the vectors of these tests outlive every completion and are not touched meanwhile.
    unsafe { ClientMem::from_raw(v.as_mut_ptr(), v.len()) }
}

fn pending(spy: &Arc<Spy>) {
    spy.done.store(false, Ordering::SeqCst);
}

fn finish(c: &mut Context, spy: &Arc<Spy>) {
    spy.done.store(true, Ordering::SeqCst);
    let id = c.take_started_deferred();
    assert!(id != 0, "the command deferred its read");
    assert!(c.complete_deferred(id).expect("complete").is_ok());
    assert!(!c.has_deferred(id));
}

/// Two rows of 256 bytes (the readback pitch) starting with `row0` / `row1`.
fn rows(row0: &[u8], row1: &[u8]) -> Vec<u8> {
    let mut v = vec![0u8; 512];
    v[..row0.len()].copy_from_slice(row0);
    v[256..256 + row1.len()].copy_from_slice(row1);
    v
}

#[test]
fn read_pixels_defers_and_matches_the_blocking_result() {
    let (mut c, spy) = spy_context();
    let data = rows(&[1, 2, 3, 4, 5, 6, 7, 8], &[9, 10, 11, 12, 13, 14, 15, 16]);
    *spy.readback_bytes.lock().unwrap() = Some(data);
    // The blocking result.
    let mut expected = vec![0u8; 16];
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Client(&mut expected)).unwrap();
    assert!(expected.iter().any(|&b| b != 0));
    // Deferred.
    pending(&spy);
    let mut out = vec![0u8; 16];
    {
        let _t = gpu::try_sync();
        c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Deferred(mem(&mut out))).unwrap();
        assert!(!gpu::would_block_hit());
    }
    assert_eq!(out, vec![0u8; 16], "nothing is written before completion");
    finish(&mut c, &spy);
    assert_eq!(out, expected);
}

#[test]
fn invalid_reads_fail_at_once_and_do_not_defer() {
    let (mut c, spy) = spy_context();
    pending(&spy);
    let mut out = vec![0u8; 16];
    let _t = gpu::try_sync();
    let e = c.read_pixels(0, 0, 2, 2, 0xFFFF, GL_UNSIGNED_BYTE, PixelDst::Deferred(mem(&mut out))).unwrap_err();
    assert_eq!(e.code, GL_INVALID_ENUM);
    let e = c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Deferred(mem(&mut out[..8]))).unwrap_err();
    assert_eq!(e.code, GL_INVALID_OPERATION);
    assert_eq!(c.take_started_deferred(), 0);
    assert_eq!(spy.readbacks.lock().unwrap().len(), 0);
}

#[test]
fn ready_reads_complete_at_once_in_try_sync_mode() {
    let (mut c, spy) = spy_context();
    *spy.readback_bytes.lock().unwrap() = Some(rows(&[200; 8], &[100; 8]));
    let mut out = vec![0u8; 16];
    let _t = gpu::try_sync();
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Deferred(mem(&mut out))).unwrap();
    assert_eq!(c.take_started_deferred(), 0);
    assert!(out.iter().any(|&b| b != 0));
}

#[test]
fn depth_stencil_reads_start_both_readbacks_and_defer() {
    let (mut c, spy) = spy_context();
    pending(&spy);
    let mut out = vec![0u8; 16];
    {
        let _t = gpu::try_sync();
        c.read_pixels(0, 0, 2, 2, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, PixelDst::Deferred(mem(&mut out))).unwrap();
    }
    assert_eq!(spy.readbacks.lock().unwrap().len(), 2, "depth and stencil are read back separately");
    let id = c.take_started_deferred();
    assert!(id != 0 && c.has_deferred(id));
    spy.done.store(true, Ordering::SeqCst);
    assert!(c.complete_deferred(id).expect("complete").is_ok());
}

#[test]
fn two_deferred_reads_complete_independently() {
    let (mut c, spy) = spy_context();
    pending(&spy);
    let (mut a, mut b) = (vec![0u8; 16], vec![0u8; 16]);
    let _t = gpu::try_sync();
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Deferred(mem(&mut a))).unwrap();
    let ia = c.take_started_deferred();
    *spy.readback_bytes.lock().unwrap() = Some(rows(&[50; 8], &[60; 8]));
    c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Deferred(mem(&mut b))).unwrap();
    let ib = c.take_started_deferred();
    assert!(ia != 0 && ib != 0 && ia != ib);
    spy.done.store(true, Ordering::SeqCst);
    assert!(c.complete_deferred(ib).unwrap().is_ok());
    assert!(c.has_deferred(ia));
    assert!(c.complete_deferred(ia).unwrap().is_ok());
    assert!(b.iter().any(|&x| x != 0));
}

#[test]
fn read_pixels_into_a_pack_buffer_converts_after_completion() {
    let (mut c, spy) = spy_context();
    *spy.readback_bytes.lock().unwrap() = Some(vec![255; 512]);
    let buf = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_PIXEL_PACK_BUFFER, buf).unwrap();
    c.buffer_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), 64, None, GL_STREAM_READ).unwrap();
    pending(&spy);
    {
        let _t = gpu::try_sync();
        c.read_pixels(0, 0, 2, 2, GL_RGBA, GL_FLOAT, PixelDst::Offset(0)).unwrap();
    }
    let mut before = [0u8; 64];
    c.get_buffer_sub_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), 0, 64, Some(&mut before)).unwrap();
    assert!(before.iter().all(|&b| b == 0), "the buffer is written at completion");
    finish(&mut c, &spy);
    let mut after = [0u8; 64];
    c.get_buffer_sub_data(BufRef::Target(GL_PIXEL_PACK_BUFFER), 0, 64, Some(&mut after)).unwrap();
    assert!(after.iter().any(|&b| b != 0));
}

#[test]
fn get_tex_image_defers() {
    let (mut c, spy) = spy_context();
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    c.tex_image(2, GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelSrc::None).unwrap();
    *spy.readback_bytes.lock().unwrap() = Some(rows(&[1, 2, 3, 4, 5, 6, 7, 8], &[9, 10, 11, 12, 13, 14, 15, 16]));
    pending(&spy);
    let mut out = vec![0u8; 16];
    {
        let _t = gpu::try_sync();
        c.get_tex_image(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Deferred(mem(&mut out))).unwrap();
        // Validation errors are immediate.
        assert_eq!(c.get_tex_image(GL_TEXTURE_2D, 5, GL_RGBA, GL_UNSIGNED_BYTE, PixelDst::Deferred(mem(&mut out))).unwrap_err().code, GL_INVALID_VALUE);
    }
    assert_eq!(out, vec![0u8; 16]);
    finish(&mut c, &spy);
    assert_eq!(out, (1..=16).collect::<Vec<u8>>());
}

#[test]
fn get_buffer_sub_data_defers_only_when_the_shadow_is_stale() {
    let (mut c, spy) = spy_context();
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_ARRAY_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_ARRAY_BUFFER), 16, Some(&[7u8; 16]), GL_STATIC_DRAW).unwrap();
    pending(&spy);
    let _t = gpu::try_sync();
    // Valid shadow: an immediate answer.
    let mut out = vec![0u8; 8];
    c.get_buffer_sub_data_deferred(BufRef::Target(GL_ARRAY_BUFFER), 4, 8, Some(mem(&mut out))).unwrap();
    assert_eq!(out, vec![7u8; 8]);
    assert_eq!(c.take_started_deferred(), 0);
    // GPU wrote the buffer: stale shadow, the read is deferred; the whole-buffer read refreshes the shadow.
    c.buffer_written_by_gpu(b);
    *spy.readback_bytes.lock().unwrap() = Some((4..12).collect());
    let mut out = vec![0u8; 8];
    c.get_buffer_sub_data_deferred(BufRef::Target(GL_ARRAY_BUFFER), 4, 8, Some(mem(&mut out))).unwrap();
    assert_eq!(out, vec![0u8; 8]);
    finish(&mut c, &spy);
    assert_eq!(out, (4..12).collect::<Vec<u8>>());
    // A write that lands before a deferred whole-buffer read completes keeps the shadow from going stale.
    c.buffer_written_by_gpu(b);
    *spy.readback_bytes.lock().unwrap() = Some((0..16).collect());
    spy.done.store(false, Ordering::SeqCst);
    let mut all = vec![0u8; 16];
    c.get_buffer_sub_data_deferred(BufRef::Target(GL_ARRAY_BUFFER), 0, 16, Some(mem(&mut all))).unwrap();
    let id = c.take_started_deferred();
    assert!(id != 0);
    c.buffer_written_by_gpu(b);
    spy.done.store(true, Ordering::SeqCst);
    assert!(c.complete_deferred(id).unwrap().is_ok());
    assert_eq!(all, (0..16).collect::<Vec<u8>>(), "the caller still gets the snapshot of the call");
    let mut again = vec![9u8; 4];
    *spy.readback_bytes.lock().unwrap() = Some(vec![42; 16]);
    spy.done.store(false, Ordering::SeqCst);
    c.get_buffer_sub_data_deferred(BufRef::Target(GL_ARRAY_BUFFER), 0, 4, Some(mem(&mut again))).unwrap();
    assert!(c.take_started_deferred() != 0, "the shadow stayed invalid");
}
