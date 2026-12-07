//! Tests of buffer allocation limits and of the DSA object-creation rules.

use super::objects::{alloc_shadow, fits_gpu, gpu_size_of, store_class, wants_shadow, MAX_SHADOW_SIZE};
use super::*;
use crate::context::test_context;
use crate::enums::*;
use crate::GlResult;

fn code<T>(r: GlResult<T>) -> GLenum {
    r.err().map_or(GL_NO_ERROR, |e| e.code)
}

#[test]
fn huge_sizes_are_out_of_memory_not_aborts() {
    let (mut c, _) = test_context();
    let n = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let a = BufRef::Target(GL_ARRAY_BUFFER);
    for size in [i64::MAX, i64::MAX - 8, 1 << 40, 1 << 33] {
        assert_eq!(code(c.buffer_data(a, size, None, GL_STATIC_DRAW)), GL_OUT_OF_MEMORY, "{size}");
        assert_eq!(code(c.buffer_storage(a, size, None, GL_DYNAMIC_STORAGE_BIT)), GL_OUT_OF_MEMORY, "{size}");
    }
    // The failed calls left the buffer usable.
    c.buffer_data(a, 16, Some(&[1; 16]), GL_STATIC_DRAW).unwrap();
    assert_eq!(c.buffer_parameter(a, GL_BUFFER_SIZE).unwrap(), 16);
}

#[test]
fn the_oom_check_uses_the_allocated_size() {
    let max = 1 << 20;
    // The GPU buffer is the size plus 16 slack bytes rounded up to 16.
    assert_eq!(gpu_size_of(0), Some(16));
    assert_eq!(gpu_size_of(17), Some(48));
    assert_eq!(gpu_size_of(u64::MAX), None);
    assert!(fits_gpu(max - 16, max));
    assert!(!fits_gpu(max - 15, max), "size + slack exceeds the maximum");
    assert!(!fits_gpu(u64::MAX - 8, max));
    let (mut c, _) = test_context();
    let n = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let a = BufRef::Target(GL_ARRAY_BUFFER);
    let limit = c.adapter.limits().max_buffer_size as i64;
    assert_eq!(code(c.buffer_data(a, limit - 15, None, GL_STATIC_DRAW)), GL_OUT_OF_MEMORY);
    assert_eq!(code(c.buffer_data(a, limit, None, GL_STATIC_DRAW)), GL_OUT_OF_MEMORY);
}

#[test]
fn shadows_are_fallible_and_bounded() {
    assert!(wants_shadow(MAX_SHADOW_SIZE, false));
    assert!(!wants_shadow(MAX_SHADOW_SIZE + 1, false), "very large buffers read from the GPU");
    assert!(!wants_shadow(16, true), "sparse buffers have none");
    assert_eq!(alloc_shadow(8), Ok(vec![0; 8]));
    assert_eq!(alloc_shadow(u64::MAX), Err(()), "no abort, no truncation");
    assert_eq!(alloc_shadow(i64::MAX as u64), Err(()));
}

#[test]
fn dsa_on_a_generated_name_needs_a_bind_first() {
    let (mut c, _) = test_context();
    let n = c.gen_buffers(1).unwrap()[0];
    assert!(!c.is_buffer(n));
    // A generated name is not an existing buffer object until it is bound (GL 4.6 section 6.2).
    assert_eq!(code(c.buffer_data(BufRef::Named(n), 8, Some(&[3; 8]), GL_STATIC_DRAW)), GL_INVALID_OPERATION);
    assert!(!c.is_buffer(n));
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    assert!(c.is_buffer(n));
    c.buffer_data(BufRef::Named(n), 8, Some(&[3; 8]), GL_STATIC_DRAW).unwrap();
    assert_eq!(c.buffer_parameter(BufRef::Named(n), GL_BUFFER_SIZE).unwrap(), 8);
    // Names that were never generated stay invalid.
    assert_eq!(code(c.buffer_data(BufRef::Named(999), 8, None, GL_STATIC_DRAW)), GL_INVALID_OPERATION);
    assert!(!c.is_buffer(999));
}

#[test]
fn create_buffers_and_ext_commands_make_buffers() {
    let (mut c, _) = test_context();
    let n = c.create_buffers(2).unwrap();
    assert!(n.iter().all(|&b| c.is_buffer(b)));
    let g = c.gen_buffers(1).unwrap()[0];
    c.ext_buffer(g);
    assert!(c.is_buffer(g), "EXT_direct_state_access creates the object");
    c.ext_buffer(0);
    c.ext_buffer(500);
    assert!(c.is_buffer(500));
}

#[test]
fn shadow_buffers_off_keeps_no_shadow_and_is_decided_per_allocating_context() {
    use crate::context::test_context_with;
    let (mut c, _) = test_context_with(|a| a.shadow_buffers = false);
    let n = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let a = BufRef::Target(GL_ARRAY_BUFFER);
    c.buffer_data(a, 8, Some(&[1; 8]), GL_STATIC_DRAW).unwrap();
    {
        let t = c.share.lock();
        let b = t.buffers.get(n).unwrap();
        assert!(!b.shadow_valid && b.shadow.is_empty());
    }
    c.buffer_sub_data(a, 0, 4, Some(&[2; 4])).unwrap();
    assert!(!c.share.lock().buffers.get(n).unwrap().shadow_valid, "writes do not create a shadow");
    // A context with shadows sharing the group: its own allocations keep one, the other context's do not.
    let mut d = Context::new(c.adapter.clone(), &crate::ContextAttribs::default(), Some(c.share_group().clone()));
    let m = d.gen_buffers(1).unwrap()[0];
    d.bind_buffer(GL_ARRAY_BUFFER, m).unwrap();
    d.buffer_data(a, 8, Some(&[3; 8]), GL_STATIC_DRAW).unwrap();
    assert!(d.share.lock().buffers.get(m).unwrap().shadow_valid);
}

#[test]
fn stores_from_16_kib_to_64_mib_get_quarter_power_of_two_classes() {
    let max = 1 << 30;
    assert_eq!(store_class(4096, max), 4096, "small stores keep their size");
    assert_eq!(store_class(16 << 10, max), 16 << 10);
    assert_eq!(store_class((16 << 10) + 16, max), 20 << 10);
    assert_eq!(store_class(370_000, max), 393_216);
    assert_eq!(store_class(360_000, max), 393_216, "near sizes share a class");
    assert_eq!(store_class(1 << 20, max), 1 << 20);
    assert_eq!(store_class(65 << 20, max), 65 << 20, "huge stores keep their size");
    assert_eq!(store_class(370_000, 380_000), 370_000, "never above the device limit");
    for s in (16u64 << 10..64 << 20).step_by(77_777) {
        let c = store_class(s, max);
        assert!(c >= s && c - s <= s / 4, "{s} -> {c}");
    }
}
