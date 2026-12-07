//! Tests of the buffer objects against the null adapter (recorded commands) and the spy adapter (queue writes,
//! readbacks).

use std::sync::atomic::Ordering;

use gpu::testing::NullAdapter;
use gpu::{BufferId, Command, ReadSource};

use super::spy::*;
use super::*;
use crate::context::{test_context, test_context_with};
use crate::enums::*;
use crate::query::Value;
use crate::{Context, Profile};

const A: BufRef = BufRef::Target(GL_ARRAY_BUFFER);
const R: BufRef = BufRef::Target(GL_COPY_READ_BUFFER);
const W: BufRef = BufRef::Target(GL_COPY_WRITE_BUFFER);

fn gen(c: &mut Context) -> u32 {
    c.gen_buffers(1).unwrap()[0]
}

/// A buffer bound to `target` with `data` as contents.
fn make(c: &mut Context, target: u32, data: &[u8]) -> u32 {
    let n = gen(c);
    c.bind_buffer(target, n).unwrap();
    c.buffer_data(BufRef::Target(target), data.len() as i64, Some(data), GL_STATIC_DRAW).unwrap();
    n
}

fn read(c: &mut Context, n: u32, off: i64, len: usize) -> Vec<u8> {
    let mut out = vec![0; len];
    c.get_buffer_sub_data(BufRef::Named(n), off, len as i64, Some(&mut out)).unwrap();
    out
}

/// The uploads recorded as buffer-to-buffer copies from the upload arena: (destination, offset, bytes).
fn uploads(a: &NullAdapter) -> Vec<(BufferId, u64, Vec<u8>)> {
    let mut out = Vec::new();
    for list in a.submitted() {
        for cmd in &list.commands {
            if let Command::CopyBufferToBuffer { src, src_offset, dst, dst_offset, size } = cmd {
                if let Some(w) = list.writes.iter().find(|w| w.buffer == *src) {
                    out.push((*dst, *dst_offset, w.data[*src_offset as usize..(*src_offset + *size) as usize].to_vec()));
                }
            }
        }
    }
    out
}

fn all_commands(a: &NullAdapter) -> Vec<Command> {
    a.submitted().into_iter().flat_map(|l| l.commands).collect()
}

fn client_write(c: &Context, n: u32, at: usize, bytes: &[u8]) {
    let mut t = c.share.lock();
    let m = t.buffers.get_mut(n).unwrap().mapping.as_mut().unwrap();
    m.data[at..at + bytes.len()].copy_from_slice(bytes);
}

fn mapping_data(c: &Context, n: u32) -> Vec<u8> {
    c.share.lock().buffers.get(n).unwrap().mapping.as_ref().unwrap().data.to_vec()
}

fn shadow_valid(c: &Context, n: u32) -> bool {
    c.share.lock().buffers.get(n).unwrap().shadow_valid
}

fn code<T: std::fmt::Debug>(r: crate::GlResult<T>) -> u32 {
    r.unwrap_err().code
}

#[test]
fn names_objects_and_binding() {
    let (mut c, _) = test_context();
    assert_eq!(c.gen_buffers(2).unwrap(), vec![1, 2]);
    assert!(!c.is_buffer(1), "a generated name has no object until it is bound");
    c.bind_buffer(GL_ARRAY_BUFFER, 1).unwrap();
    assert!(c.is_buffer(1) && !c.is_buffer(2));
    assert_eq!(c.bound_buffer_name(GL_ARRAY_BUFFER), 1);
    assert_eq!(c.bound_buffer_name(GL_COPY_READ_BUFFER), 0);
    assert_eq!(c.bound_buffer_name(0xDEAD), 0);
    assert_eq!(c.get(GL_ARRAY_BUFFER_BINDING).unwrap().as_slice(), &[Value::Int(1)]);
    assert_eq!(code(c.bind_buffer(0xDEAD, 1)), GL_INVALID_ENUM);
    assert_eq!(code(c.bind_buffer(GL_ARRAY_BUFFER, 99)), GL_INVALID_OPERATION);
    assert_eq!(c.bound_buffer_name(GL_ARRAY_BUFFER), 1, "a failed bind changes nothing");
    c.bind_buffer(GL_ARRAY_BUFFER, 0).unwrap();
    assert_eq!(c.bound_buffer_name(GL_ARRAY_BUFFER), 0);
    assert_eq!(code(c.gen_buffers(-1)), GL_INVALID_VALUE);
    assert_eq!(code(c.create_buffers(-1)), GL_INVALID_VALUE);
    let made = c.create_buffers(2).unwrap();
    assert!(made.iter().all(|&n| c.is_buffer(n)));
}

#[test]
fn every_target_has_a_binding_and_a_pname() {
    let (mut c, _) = test_context();
    let targets = [
        (GL_ARRAY_BUFFER, GL_ARRAY_BUFFER_BINDING),
        (GL_ELEMENT_ARRAY_BUFFER, GL_ELEMENT_ARRAY_BUFFER_BINDING),
        (GL_COPY_READ_BUFFER, GL_COPY_READ_BUFFER_BINDING),
        (GL_COPY_WRITE_BUFFER, GL_COPY_WRITE_BUFFER_BINDING),
        (GL_PIXEL_PACK_BUFFER, GL_PIXEL_PACK_BUFFER_BINDING),
        (GL_PIXEL_UNPACK_BUFFER, GL_PIXEL_UNPACK_BUFFER_BINDING),
        (GL_UNIFORM_BUFFER, GL_UNIFORM_BUFFER_BINDING),
        (GL_SHADER_STORAGE_BUFFER, GL_SHADER_STORAGE_BUFFER_BINDING),
        (GL_ATOMIC_COUNTER_BUFFER, GL_ATOMIC_COUNTER_BUFFER_BINDING),
        (GL_TRANSFORM_FEEDBACK_BUFFER, GL_TRANSFORM_FEEDBACK_BUFFER_BINDING),
        (GL_DRAW_INDIRECT_BUFFER, GL_DRAW_INDIRECT_BUFFER_BINDING),
        (GL_DISPATCH_INDIRECT_BUFFER, GL_DISPATCH_INDIRECT_BUFFER_BINDING),
        (GL_QUERY_BUFFER, GL_QUERY_BUFFER_BINDING),
        (GL_TEXTURE_BUFFER, GL_TEXTURE_BUFFER_BINDING),
        (GL_PARAMETER_BUFFER, GL_PARAMETER_BUFFER_BINDING),
        (GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD, GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD),
    ];
    assert_eq!(targets.len(), Slot::ALL.len());
    for (target, pname) in targets {
        let n = gen(&mut c);
        c.bind_buffer(target, n).unwrap();
        assert_eq!(c.bound_buffer_name(target), n, "{target:#x}");
        assert_eq!(c.get(pname).unwrap().as_slice(), &[Value::Int(i64::from(n))], "{pname:#x}");
        assert_eq!(Slot::from_target(target).unwrap().binding_pname(), pname);
    }
}

#[test]
fn unreserved_names_bind_except_in_the_core_profile() {
    let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
    c.bind_buffer(GL_ARRAY_BUFFER, 77).unwrap();
    assert!(c.is_buffer(77));
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    es.bind_buffer(GL_ARRAY_BUFFER, 77).unwrap();
    assert!(es.is_buffer(77));
    let (mut core, _) = test_context();
    assert_eq!(code(core.bind_buffer(GL_ARRAY_BUFFER, 77)), GL_INVALID_OPERATION);
}

#[test]
fn the_pinned_memory_target_is_not_an_es_target() {
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    let b = es.gen_buffers(1).unwrap()[0];
    assert_eq!(code(es.bind_buffer(GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD, b)), GL_INVALID_ENUM);
    let (mut c, _) = test_context();
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD, b).unwrap();
    assert_eq!(c.bound_buffer_name(GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD), b);
}

#[test]
fn delete_unbinds_and_other_contexts_see_unbound() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[1, 2, 3, 4]);
    c.bind_buffer_base(GL_UNIFORM_BUFFER, 3, n).unwrap();
    let mut d = Context::new(a, &crate::ContextAttribs::default(), Some(c.share_group().clone()));
    d.bind_buffer(GL_COPY_READ_BUFFER, n).unwrap();
    assert_eq!(d.bound_buffer_name(GL_COPY_READ_BUFFER), n);
    c.delete_buffers(&[0, n, 12345]);
    assert!(!c.is_buffer(n));
    assert_eq!(c.bound_buffer_name(GL_ARRAY_BUFFER), 0);
    assert!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 3).is_none());
    assert_eq!(c.get_indexed(GL_UNIFORM_BUFFER_BINDING, 3).unwrap().as_slice(), &[Value::Int(0)]);
    // The other context keeps the stale name; its lookups behave as unbound.
    assert_eq!(d.bound_buffer_name(GL_COPY_READ_BUFFER), 0);
    assert_eq!(code(d.buffer_data(R, 4, None, GL_STATIC_DRAW)), GL_INVALID_OPERATION);
    assert_eq!(code(c.bind_buffer(GL_ARRAY_BUFFER, n)), GL_INVALID_OPERATION, "the name is free again");
}

#[test]
fn buffer_data_allocates_with_slack_and_uploads_aligned() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[1, 2, 3, 4, 5, 6]);
    let (gpu, gpu_size, size) = c.buffer_gpu(n).unwrap();
    assert_eq!((gpu_size, size), (32, 6));
    c.submit();
    assert_eq!(uploads(&a), vec![(gpu, 0, vec![1, 2, 3, 4, 5, 6, 0, 0])]);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_SIZE).unwrap(), 6);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_USAGE).unwrap(), i64::from(GL_STATIC_DRAW));
    // Reallocation: a new GPU buffer, a new shadow.
    c.buffer_data(A, 2, None, GL_DYNAMIC_DRAW).unwrap();
    let (gpu2, gpu_size2, _) = c.buffer_gpu(n).unwrap();
    assert_ne!(gpu2, gpu);
    assert_eq!(gpu_size2, 32);
    assert_eq!(read(&mut c, n, 0, 2), vec![0, 0]);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_USAGE).unwrap(), i64::from(GL_DYNAMIC_DRAW));
}

#[test]
fn buffer_data_errors() {
    let (mut c, _) = test_context();
    assert_eq!(code(c.buffer_data(A, 4, None, GL_STATIC_DRAW)), GL_INVALID_OPERATION);
    assert_eq!(code(c.buffer_data(BufRef::Target(0xDEAD), 4, None, GL_STATIC_DRAW)), GL_INVALID_ENUM);
    assert_eq!(code(c.buffer_data(BufRef::Named(5), 4, None, GL_STATIC_DRAW)), GL_INVALID_OPERATION);
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    assert_eq!(code(c.buffer_data(A, -1, None, GL_STATIC_DRAW)), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_data(A, 4, None, 0x1234)), GL_INVALID_ENUM);
    assert_eq!(code(c.buffer_data(A, 4, Some(&[1, 2]), GL_STATIC_DRAW)), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_data(A, i64::MAX, None, GL_STATIC_DRAW)), GL_OUT_OF_MEMORY);
    c.buffer_data(A, 0, None, GL_STATIC_DRAW).unwrap();
    assert_eq!(c.buffer_gpu(n).unwrap().1, 16);
}

#[test]
fn dsa_rejects_generated_names_without_an_object() {
    let (mut c, _) = test_context();
    let n = gen(&mut c);
    // GL 4.6 sections 6.2, 6.3: a generated name that was never bound is not an existing buffer object.
    assert_eq!(code(c.buffer_data(BufRef::Named(n), 8, Some(&[7; 8]), GL_STATIC_DRAW)), GL_INVALID_OPERATION);
    assert_eq!(code(c.buffer_storage(BufRef::Named(n), 8, None, 0)), GL_INVALID_OPERATION);
    assert_eq!(code(c.buffer_sub_data(BufRef::Named(n), 0, 4, Some(&[0; 4]))), GL_INVALID_OPERATION);
    assert_eq!(code(c.map_buffer_range(BufRef::Named(n), 0, 4, GL_MAP_READ_BIT)), GL_INVALID_OPERATION);
    assert_eq!(code(c.buffer_parameter(BufRef::Named(n), GL_BUFFER_SIZE)), GL_INVALID_OPERATION);
    assert!(!c.is_buffer(n));
    // Names of glCreateBuffers are objects.
    let d = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(d), 8, Some(&[7; 8]), GL_STATIC_DRAW).unwrap();
    assert_eq!(read(&mut c, d, 0, 8), vec![7; 8]);
    assert_eq!(code(c.buffer_data(BufRef::Named(0), 8, None, GL_STATIC_DRAW)), GL_INVALID_OPERATION);
}

#[test]
fn buffer_storage_flags_and_immutability() {
    let (mut c, _) = test_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    assert_eq!(code(c.buffer_storage(A, 0, None, 0)), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_storage(A, 8, None, 0x8000_0000)), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_storage(A, 8, None, GL_MAP_PERSISTENT_BIT)), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_storage(A, 8, None, GL_MAP_COHERENT_BIT | GL_MAP_READ_BIT)), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_storage(A, 8, None, GL_SPARSE_STORAGE_BIT_ARB | GL_MAP_READ_BIT)), GL_INVALID_VALUE);
    c.buffer_storage(A, 8, Some(&[1; 8]), GL_MAP_READ_BIT).unwrap();
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_IMMUTABLE_STORAGE).unwrap(), 1);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_STORAGE_FLAGS).unwrap(), i64::from(GL_MAP_READ_BIT));
    assert_eq!(code(c.buffer_storage(A, 8, None, 0)), GL_INVALID_OPERATION);
    assert_eq!(code(c.buffer_data(A, 8, None, GL_STATIC_DRAW)), GL_INVALID_OPERATION);
    assert_eq!(code(c.buffer_sub_data(A, 0, 4, Some(&[0; 4]))), GL_INVALID_OPERATION, "no GL_DYNAMIC_STORAGE_BIT");
    let d = c.create_buffers(1).unwrap()[0];
    c.buffer_storage(BufRef::Named(d), 8, None, GL_DYNAMIC_STORAGE_BIT).unwrap();
    c.buffer_sub_data(BufRef::Named(d), 0, 4, Some(&[9; 4])).unwrap();
    assert_eq!(read(&mut c, d, 0, 8), vec![9, 9, 9, 9, 0, 0, 0, 0]);
}

/// Table 6.3: glBufferData sets the storage flags, glBufferStorage the usage; a mutable store is not mapped
/// persistently (GL 4.6 section 6.3), and glMapBuffer of an empty buffer fails as a zero-length range does.
#[test]
fn buffer_data_and_storage_state_of_table_6_3() {
    let (mut c, _) = test_context();
    make(&mut c, GL_ARRAY_BUFFER, &[0; 16]);
    let rwd = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_DYNAMIC_STORAGE_BIT;
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_STORAGE_FLAGS).unwrap(), i64::from(rwd));
    assert_eq!(code(c.map_buffer_range(A, 0, 16, GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT)), GL_INVALID_OPERATION);
    let rpc = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    assert_eq!(code(c.map_buffer_range(A, 0, 16, rpc)), GL_INVALID_OPERATION);
    c.map_buffer_range(A, 0, 16, GL_MAP_READ_BIT | GL_MAP_WRITE_BIT).unwrap();
    c.unmap_buffer(A).unwrap();
    c.buffer_data(A, 0, None, GL_STATIC_DRAW).unwrap();
    assert_eq!(code(c.map_buffer(A, GL_READ_ONLY)), GL_INVALID_OPERATION, "zero-size buffer");
    let s = c.create_buffers(1).unwrap()[0];
    c.buffer_storage(BufRef::Named(s), 8, None, GL_MAP_READ_BIT).unwrap();
    assert_eq!(c.buffer_parameter(BufRef::Named(s), GL_BUFFER_USAGE).unwrap(), i64::from(GL_DYNAMIC_DRAW));
}

#[test]
fn sparse_storage_and_page_commitment() {
    let (mut c, _) = test_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    assert_eq!(code(c.buffer_page_commitment(A, 0, 0, true)), GL_INVALID_OPERATION, "not sparse");
    let size = 3 * SPARSE_BUFFER_PAGE_SIZE as i64;
    c.buffer_storage(A, size, Some(&[1; 4]), GL_SPARSE_STORAGE_BIT_ARB | GL_DYNAMIC_STORAGE_BIT).unwrap();
    assert!(!shadow_valid(&c, n), "sparse buffers have no shadow");
    c.buffer_page_commitment(A, 0, SPARSE_BUFFER_PAGE_SIZE as i64, true).unwrap();
    assert_eq!(code(c.buffer_page_commitment(A, 1, 4, true)), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_page_commitment(A, 0, size + 1, true)), GL_INVALID_VALUE);
    assert_eq!(code(c.map_buffer_range(A, 0, 4, GL_MAP_READ_BIT).map(|_| ())), GL_INVALID_OPERATION);
    assert_eq!(c.share.lock().buffers.get(n).unwrap().sparse_pages.as_ref().unwrap(), &vec![true, false, false]);
}

#[test]
fn sub_data_writes_covering_words_from_the_shadow() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0xAA; 16]);
    c.submit();
    c.buffer_sub_data(A, 5, 2, Some(&[1, 2])).unwrap();
    c.submit();
    let last = uploads(&a).pop().unwrap();
    assert_eq!((last.1, last.2), (4, vec![0xAA, 1, 2, 0xAA]), "the covering word, completed from the shadow");
    assert_eq!(read(&mut c, n, 4, 4), vec![0xAA, 1, 2, 0xAA]);
    // Aligned writes go as they are; a larger write spans words.
    c.buffer_sub_data(A, 8, 8, Some(&[5; 8])).unwrap();
    c.submit();
    let last = uploads(&a).pop().unwrap();
    assert_eq!((last.1, last.2), (8, vec![5; 8]));
    // Nothing is written without data or with size 0.
    c.buffer_sub_data(A, 0, 4, None).unwrap();
    c.buffer_sub_data(A, 3, 0, Some(&[])).unwrap();
    c.submit();
    assert_eq!(uploads(&a).len(), 3);
}

#[test]
fn sub_data_errors() {
    let (mut c, _) = test_context();
    make(&mut c, GL_ARRAY_BUFFER, &[0; 8]);
    assert_eq!(code(c.buffer_sub_data(A, -1, 2, Some(&[0; 2]))), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_sub_data(A, 0, -2, Some(&[0; 2]))), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_sub_data(A, 6, 4, Some(&[0; 4]))), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_sub_data(A, 0, 4, Some(&[0; 2]))), GL_INVALID_VALUE);
    assert_eq!(code(c.buffer_sub_data(R, 0, 4, None)), GL_INVALID_OPERATION);
    c.map_buffer_range(A, 2, 4, GL_MAP_WRITE_BIT).unwrap();
    assert_eq!(code(c.buffer_sub_data(A, 4, 2, Some(&[0; 2]))), GL_INVALID_OPERATION, "overlaps the mapping");
    c.buffer_sub_data(A, 6, 2, Some(&[0; 2])).unwrap();
}

#[test]
fn copy_between_buffers_is_a_gpu_copy() {
    let (mut c, a) = test_context();
    let s = make(&mut c, GL_COPY_READ_BUFFER, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let d = make(&mut c, GL_COPY_WRITE_BUFFER, &[0; 16]);
    let (sg, _, _) = c.buffer_gpu(s).unwrap();
    let (dg, _, _) = c.buffer_gpu(d).unwrap();
    c.copy_buffer_sub_data(R, W, 4, 8, 8).unwrap();
    c.submit();
    assert!(all_commands(&a).contains(&Command::CopyBufferToBuffer { src: sg, src_offset: 4, dst: dg, dst_offset: 8, size: 8 }));
    assert_eq!(read(&mut c, d, 8, 8), vec![5, 6, 7, 8, 9, 10, 11, 12]);
    // Zero size does nothing; errors.
    c.copy_buffer_sub_data(R, W, 0, 0, 0).unwrap();
    assert_eq!(code(c.copy_buffer_sub_data(R, W, 8, 0, 8)), GL_INVALID_VALUE);
    assert_eq!(code(c.copy_buffer_sub_data(R, W, 0, 12, 8)), GL_INVALID_VALUE);
    assert_eq!(code(c.copy_buffer_sub_data(R, W, -1, 0, 4)), GL_INVALID_VALUE);
    assert_eq!(code(c.copy_buffer_sub_data(R, BufRef::Target(GL_PIXEL_PACK_BUFFER), 0, 0, 4)), GL_INVALID_OPERATION);
    c.map_buffer_range(R, 0, 4, GL_MAP_READ_BIT).unwrap();
    assert_eq!(code(c.copy_buffer_sub_data(R, W, 0, 0, 4)), GL_INVALID_OPERATION, "mapped");
}

#[test]
fn copy_within_a_buffer_goes_through_a_temporary() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_COPY_READ_BUFFER, &[1, 2, 3, 4, 0, 0, 0, 0]);
    c.bind_buffer(GL_COPY_WRITE_BUFFER, n).unwrap();
    assert_eq!(code(c.copy_buffer_sub_data(R, W, 0, 2, 4)), GL_INVALID_VALUE, "overlap");
    c.copy_buffer_sub_data(R, W, 0, 4, 4).unwrap();
    c.submit();
    let copies: Vec<_> = all_commands(&a).into_iter().filter(|c| matches!(c, Command::CopyBufferToBuffer { .. })).collect();
    let (g, _, _) = c.buffer_gpu(n).unwrap();
    // The initial upload, then source -> temporary -> destination.
    assert_eq!(copies.len(), 3);
    let Command::CopyBufferToBuffer { src, dst, .. } = copies[1] else { unreachable!() };
    let Command::CopyBufferToBuffer { src: src2, dst: dst2, .. } = copies[2] else { unreachable!() };
    assert_eq!((src, dst2), (g, g));
    assert_eq!(dst, src2);
    assert_ne!(dst, g);
    assert_eq!(read(&mut c, n, 0, 8), vec![1, 2, 3, 4, 1, 2, 3, 4]);
}

#[test]
fn unaligned_copy_uses_the_shadow_or_the_byte_copy_shader() {
    let (mut c, a) = test_context();
    let s = make(&mut c, GL_COPY_READ_BUFFER, &[1, 2, 3, 4, 5, 6, 7, 8]);
    let d = make(&mut c, GL_COPY_WRITE_BUFFER, &[0xEE; 8]);
    c.submit();
    c.copy_buffer_sub_data(R, W, 1, 2, 3).unwrap();
    c.submit();
    let last = uploads(&a).pop().unwrap();
    assert_eq!((last.1, last.2), (0, vec![0xEE, 0xEE, 2, 3, 4, 0xEE, 0xEE, 0xEE]), "covering words from the shadow");
    assert!(a.shaders().is_empty());

    // The source written by the GPU: merge on the GPU with the compute shader.
    c.buffer_written_by_gpu(s);
    c.copy_buffer_sub_data(R, W, 1, 2, 3).unwrap();
    assert!(!shadow_valid(&c, s));
    assert!(!shadow_valid(&c, d));
    c.submit();
    assert_eq!(a.shaders().len(), 1);
    let cmds = all_commands(&a);
    assert!(cmds.contains(&Command::BeginComputePass));
    assert!(cmds.iter().any(|c| matches!(c, Command::Dispatch { x: 1, y: 1, z: 1 })));
    // The pipeline is cached.
    c.copy_buffer_sub_data(R, W, 3, 1, 5).unwrap();
    c.submit();
    assert_eq!(a.shaders().len(), 1);
    assert!(!shadow_valid(&c, d), "the destination was written by the GPU");
}

#[test]
fn sub_data_into_a_gpu_written_buffer_merges_on_the_gpu() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0; 16]);
    c.buffer_written_by_gpu(n);
    c.buffer_sub_data(A, 5, 2, Some(&[1, 2])).unwrap();
    c.submit();
    assert_eq!(a.shaders().len(), 1);
    assert!(all_commands(&a).iter().any(|c| matches!(c, Command::Dispatch { .. })));
    // Aligned writes need no shader.
    c.buffer_sub_data(A, 4, 4, Some(&[1; 4])).unwrap();
    assert_eq!(a.shaders().len(), 1);
}

#[test]
fn get_buffer_sub_data_reads_the_shadow_or_blocks() {
    let (mut c, spy) = spy_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(read(&mut c, n, 2, 4), vec![3, 4, 5, 6]);
    assert!(spy.readbacks.lock().unwrap().is_empty(), "the shadow answers without a readback");
    c.buffer_written_by_gpu(n);
    let (gpu, _, _) = c.buffer_gpu(n).unwrap();
    // A partial read: widened to words, shadow stays invalid.
    *spy.readback_bytes.lock().unwrap() = Some(vec![9, 9, 9, 9, 9, 9, 9, 9]);
    assert_eq!(read(&mut c, n, 3, 3), vec![9, 9, 9]);
    assert_eq!(spy.readbacks.lock().unwrap()[0], ReadSource::Buffer { buffer: gpu, offset: 0, size: 8 });
    assert!(!shadow_valid(&c, n));
    // Reading everything refreshes the shadow.
    *spy.readback_bytes.lock().unwrap() = Some(vec![1, 1, 2, 2, 3, 3, 4, 4]);
    assert_eq!(read(&mut c, n, 0, 8), vec![1, 1, 2, 2, 3, 3, 4, 4]);
    assert!(shadow_valid(&c, n));
    assert_eq!(read(&mut c, n, 1, 2), vec![1, 2]);
    assert_eq!(spy.readbacks.lock().unwrap().len(), 2);
}

#[test]
fn get_buffer_sub_data_errors() {
    let (mut c, _) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0; 8]);
    let mut out = [0u8; 8];
    assert_eq!(code(c.get_buffer_sub_data(A, -1, 2, Some(&mut out))), GL_INVALID_VALUE);
    assert_eq!(code(c.get_buffer_sub_data(A, 6, 4, Some(&mut out))), GL_INVALID_VALUE);
    assert_eq!(code(c.get_buffer_sub_data(R, 0, 4, Some(&mut out))), GL_INVALID_OPERATION);
    c.get_buffer_sub_data(A, 0, 4, None).unwrap();
    c.map_buffer(A, GL_READ_ONLY).unwrap();
    assert_eq!(code(c.get_buffer_sub_data(A, 0, 4, Some(&mut out))), GL_INVALID_OPERATION);
    c.unmap_buffer(A).unwrap();
    c.get_buffer_sub_data(BufRef::Named(n), 0, 4, Some(&mut out)).unwrap();
}

#[test]
fn invalidate_checks_only() {
    let (mut c, _) = test_context();
    let g = gen(&mut c);
    assert_eq!(code(c.invalidate_buffer(g, 0, None)), GL_INVALID_VALUE, "no object yet");
    assert_eq!(code(c.invalidate_buffer(0, 0, None)), GL_INVALID_VALUE);
    let n = make(&mut c, GL_ARRAY_BUFFER, &[3; 8]);
    c.invalidate_buffer(n, 0, None).unwrap();
    c.invalidate_buffer(n, 4, Some(4)).unwrap();
    assert_eq!(code(c.invalidate_buffer(n, 4, Some(8))), GL_INVALID_VALUE);
    assert_eq!(code(c.invalidate_buffer(n, -1, Some(1))), GL_INVALID_VALUE);
    c.map_buffer_range(A, 0, 4, GL_MAP_READ_BIT).unwrap();
    assert_eq!(code(c.invalidate_buffer(n, 0, None)), GL_INVALID_OPERATION);
    assert_eq!(code(c.invalidate_buffer(n, 2, Some(4))), GL_INVALID_OPERATION);
    c.invalidate_buffer(n, 4, Some(4)).unwrap();
    c.unmap_buffer(A).unwrap();
    assert_eq!(read(&mut c, n, 0, 8), vec![3; 8], "the contents stay");
}

#[test]
fn clear_zero_uses_clear_buffer() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[9; 16]);
    let (g, _, _) = c.buffer_gpu(n).unwrap();
    c.clear_buffer_sub_data(A, GL_R8, 4, 8, GL_RED, GL_UNSIGNED_BYTE, Some(&[0])).unwrap();
    c.submit();
    assert!(all_commands(&a).contains(&Command::ClearBuffer { buffer: g, offset: 4, size: Some(8) }));
    assert_eq!(read(&mut c, n, 0, 16), [vec![9; 4], vec![0; 8], vec![9; 4]].concat());
    // No data clears to zero; the whole-buffer form.
    c.clear_buffer_data(A, GL_R32F, GL_RED, GL_FLOAT, None).unwrap();
    assert_eq!(read(&mut c, n, 0, 16), vec![0; 16]);
    c.submit();
    // An unaligned zero clear cannot use ClearBuffer.
    let before = all_commands(&a).len();
    c.clear_buffer_sub_data(A, GL_R8, 1, 2, GL_RED, GL_UNSIGNED_BYTE, Some(&[0])).unwrap();
    c.submit();
    assert!(!all_commands(&a)[before..].iter().any(|c| matches!(c, Command::ClearBuffer { .. })));
}

#[test]
fn clear_converts_elements() {
    let (mut c, _) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0xFF; 16]);
    let f = |v: f32| v.to_le_bytes();
    // R8 from a float (normalized conversion).
    c.clear_buffer_sub_data(A, GL_R8, 0, 2, GL_RED, GL_FLOAT, Some(&f(0.5))).unwrap();
    assert_eq!(read(&mut c, n, 0, 2), vec![128, 128]);
    // RGBA8 from RGBA unsigned bytes.
    c.clear_buffer_sub_data(A, GL_RGBA8, 0, 8, GL_RGBA, GL_UNSIGNED_BYTE, Some(&[1, 2, 3, 4])).unwrap();
    assert_eq!(read(&mut c, n, 0, 8), vec![1, 2, 3, 4, 1, 2, 3, 4]);
    // BGRA order.
    c.clear_buffer_sub_data(A, GL_RGBA8, 0, 4, GL_BGRA, GL_UNSIGNED_BYTE, Some(&[1, 2, 3, 4])).unwrap();
    assert_eq!(read(&mut c, n, 0, 4), vec![3, 2, 1, 4]);
    // R16F from a float; RG16 from unsigned bytes (widened); missing components are 0.
    c.clear_buffer_sub_data(A, GL_R16F, 0, 4, GL_RED, GL_FLOAT, Some(&f(1.0))).unwrap();
    assert_eq!(read(&mut c, n, 0, 4), vec![0x00, 0x3C, 0x00, 0x3C]);
    c.clear_buffer_sub_data(A, GL_RG16, 0, 4, GL_RED, GL_UNSIGNED_BYTE, Some(&[255])).unwrap();
    assert_eq!(read(&mut c, n, 0, 4), vec![0xFF, 0xFF, 0, 0]);
    // Alpha defaults to 1 when the client format has no alpha.
    c.clear_buffer_sub_data(A, GL_RGBA8, 0, 4, GL_RGB, GL_UNSIGNED_BYTE, Some(&[10, 20, 30])).unwrap();
    assert_eq!(read(&mut c, n, 0, 4), vec![10, 20, 30, 255]);
    // RGB32F drops the alpha of RGBA data.
    let rgba: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    c.clear_buffer_sub_data(A, GL_RGB32F, 0, 12, GL_RGBA, GL_FLOAT, Some(&rgba)).unwrap();
    assert_eq!(read(&mut c, n, 0, 12), rgba[..12].to_vec());
    // Integer formats clamp.
    c.clear_buffer_sub_data(A, GL_R8I, 0, 4, GL_RED_INTEGER, GL_INT, Some(&300i32.to_le_bytes())).unwrap();
    assert_eq!(read(&mut c, n, 0, 4), vec![127; 4]);
    c.clear_buffer_sub_data(A, GL_RG16UI, 0, 4, GL_RG_INTEGER, GL_INT, Some(&[1, 0, 0, 0, 0xFE, 0xFF, 0xFF, 0xFF])).unwrap();
    assert_eq!(read(&mut c, n, 0, 4), vec![1, 0, 0, 0]);
    c.clear_buffer_sub_data(A, GL_RGBA32UI, 0, 16, GL_RGBA_INTEGER, GL_UNSIGNED_INT, Some(&[7, 0, 0, 0, 8, 0, 0, 0, 9, 0, 0, 0, 10, 0, 0, 0])).unwrap();
    assert_eq!(read(&mut c, n, 0, 16)[12], 10);
}

#[test]
fn clear_errors() {
    let (mut c, _) = test_context();
    assert_eq!(code(c.clear_buffer_data(A, GL_R8, GL_RED, GL_UNSIGNED_BYTE, None)), GL_INVALID_VALUE, "no buffer bound");
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0; 16]);
    let one = Some(&[1u8][..]);
    assert_eq!(code(c.clear_buffer_data(A, GL_RGB8, GL_RED, GL_UNSIGNED_BYTE, one)), GL_INVALID_ENUM);
    assert_eq!(code(c.clear_buffer_sub_data(A, GL_R8, -1, 1, GL_RED, GL_UNSIGNED_BYTE, one)), GL_INVALID_VALUE);
    assert_eq!(code(c.clear_buffer_sub_data(A, GL_R8, 0, 17, GL_RED, GL_UNSIGNED_BYTE, one)), GL_INVALID_VALUE);
    assert_eq!(code(c.clear_buffer_sub_data(A, GL_R32F, 2, 4, GL_RED, GL_FLOAT, None)), GL_INVALID_VALUE, "offset not a multiple of 4");
    assert_eq!(code(c.clear_buffer_sub_data(A, GL_R32F, 0, 6, GL_RED, GL_FLOAT, None)), GL_INVALID_VALUE);
    assert_eq!(code(c.clear_buffer_data(A, GL_R8, 0x1234, GL_UNSIGNED_BYTE, one)), GL_INVALID_VALUE);
    assert_eq!(code(c.clear_buffer_data(A, GL_R8, GL_RED, 0x1234, one)), GL_INVALID_VALUE);
    assert_eq!(code(c.clear_buffer_data(A, GL_R8, GL_DEPTH_COMPONENT, GL_FLOAT, one)), GL_INVALID_OPERATION);
    assert_eq!(code(c.clear_buffer_data(A, GL_R8, GL_RED, GL_UNSIGNED_SHORT_5_6_5, one)), GL_INVALID_OPERATION);
    // Integer and floating-point data convert to each other (GL 4.6 section 6.5).
    c.clear_buffer_data(A, GL_R8I, GL_RED, GL_UNSIGNED_BYTE, one).unwrap();
    c.clear_buffer_data(A, GL_R8, GL_RED_INTEGER, GL_UNSIGNED_BYTE, one).unwrap();
    assert_eq!(code(c.clear_buffer_data(A, GL_R8I, GL_RED_INTEGER, GL_FLOAT, one)), GL_INVALID_OPERATION);
    c.map_buffer_range(A, 0, 4, GL_MAP_WRITE_BIT).unwrap();
    assert_eq!(code(c.clear_buffer_sub_data(A, GL_R8, 0, 4, GL_RED, GL_UNSIGNED_BYTE, one)), GL_INVALID_OPERATION);
    c.clear_buffer_sub_data(BufRef::Named(n), GL_R8, 8, 4, GL_RED, GL_UNSIGNED_BYTE, one).unwrap();
    assert_eq!(Context::clear_data_len(GL_RGBA, GL_FLOAT), 16);
    assert_eq!(Context::clear_data_len(GL_RG_INTEGER, GL_SHORT), 4);
    assert_eq!(Context::clear_data_len(0x1234, GL_FLOAT), 0);
}

#[test]
fn half_float_encoding() {
    use super::clear::*;
    assert_eq!(f32_to_f16(1.0), 0x3C00);
    assert_eq!(f32_to_f16(-2.0), 0xC000);
    assert_eq!(f32_to_f16(65504.0), 0x7BFF);
    assert_eq!(f32_to_f16(65520.0), 0x7C00, "rounds to infinity");
    assert_eq!(f32_to_f16(1e-8), 0);
    assert_eq!(f32_to_f16(5.960_464_5e-8), 1, "the smallest subnormal");
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16(0.1) & 0x7FFF, 0x2E66);
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
    assert!(f16_to_f32(0x7E00).is_nan());
    for h in [0u16, 1, 0x3FF, 0x400, 0x3555, 0x7BFF, 0x8001, 0xBC00] {
        assert_eq!(f32_to_f16(f16_to_f32(h)), h);
    }
}

#[test]
fn map_write_uploads_at_unmap() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0xAA; 8]);
    let p = c.map_buffer_range(A, 2, 4, GL_MAP_WRITE_BIT).unwrap();
    assert!(!p.is_null());
    assert_eq!(c.buffer_pointer(A, GL_BUFFER_MAP_POINTER).unwrap(), p);
    assert_eq!(mapping_data(&c, n), vec![0xAA; 4], "a write mapping starts as the contents");
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_MAPPED).unwrap(), 1);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_MAP_OFFSET).unwrap(), 2);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_MAP_LENGTH).unwrap(), 4);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_ACCESS).unwrap(), i64::from(GL_WRITE_ONLY));
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_ACCESS_FLAGS).unwrap(), i64::from(GL_MAP_WRITE_BIT));
    client_write(&c, n, 0, &[1, 2, 3, 4]);
    c.submit();
    assert_eq!(uploads(&a).len(), 1, "nothing is uploaded before the unmap");
    assert!(c.unmap_buffer(A).unwrap());
    c.submit();
    let last = uploads(&a).pop().unwrap();
    assert_eq!((last.1, last.2), (0, vec![0xAA, 0xAA, 1, 2, 3, 4, 0xAA, 0xAA]));
    assert_eq!(read(&mut c, n, 0, 8), vec![0xAA, 0xAA, 1, 2, 3, 4, 0xAA, 0xAA]);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_MAPPED).unwrap(), 0);
    assert!(c.buffer_pointer(A, GL_BUFFER_MAP_POINTER).unwrap().is_null());
    assert_eq!(code(c.unmap_buffer(A)), GL_INVALID_OPERATION);
}

/// A store orphaned with glBufferData(NULL) and mapped again reads as zeros and keeps exactly what the client wrote, also when
/// the memory of an earlier mapping of zeros is reused (`ZeroPooled`, for large mappings) and the client writes elsewhere.
#[test]
fn mappings_of_orphaned_stores_start_as_zeros_and_keep_the_writes() {
    let (mut c, _) = test_context();
    let size = 1usize << 20;
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    for (round, (at, len)) in [(5000usize, 70_000usize), (300_000, 9), (0, 4096), (size - 13, 13), (123_457, 400_001), (17, 0)].into_iter().enumerate() {
        c.buffer_data(A, size as i64, None, GL_STREAM_DRAW).unwrap();
        for access in [GL_WRITE_ONLY, GL_READ_WRITE] {
            if access == GL_READ_WRITE {
                c.buffer_data(A, size as i64, None, GL_STREAM_DRAW).unwrap();
            }
            c.map_buffer(A, access).unwrap();
            assert!(mapping_data(&c, n).iter().all(|&b| b == 0), "round {round}: a mapping of an orphaned store reads zeros");
            let bytes: Vec<u8> = (0..len).map(|i| (i % 251 + 1) as u8).collect();
            client_write(&c, n, at, &bytes);
            assert!(c.unmap_buffer(A).unwrap());
            let mut want = vec![0u8; size];
            want[at..at + len].copy_from_slice(&bytes);
            assert!(read(&mut c, n, 0, size) == want, "round {round}: the buffer holds what was written and zeros");
        }
    }
    // A mapping of contents that are not zeros is a copy of them.
    c.map_buffer(A, GL_READ_WRITE).unwrap();
    assert_eq!(mapping_data(&c, n)[17..20], [0, 0, 0]);
    c.unmap_buffer(A).unwrap();
    c.buffer_data(A, size as i64, None, GL_STREAM_DRAW).unwrap();
    c.buffer_sub_data(A, 1000, 3, Some(&[7; 3])).unwrap();
    c.map_buffer(A, GL_READ_WRITE).unwrap();
    assert_eq!(mapping_data(&c, n)[999..1004], [0, 7, 7, 7, 0]);
    c.unmap_buffer(A).unwrap();
}

#[test]
fn map_read_sees_the_contents_and_writes_nothing() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[1, 2, 3, 4, 5, 6, 7, 8]);
    c.submit();
    c.map_buffer(A, GL_READ_ONLY).unwrap();
    assert_eq!(mapping_data(&c, n), vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_ACCESS).unwrap(), i64::from(GL_READ_ONLY));
    c.unmap_buffer(A).unwrap();
    c.submit();
    assert_eq!(uploads(&a).len(), 1);
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_ACCESS).unwrap(), i64::from(GL_READ_WRITE), "unmapped");
    let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
    make(&mut es, GL_ARRAY_BUFFER, &[0; 4]);
    assert_eq!(es.buffer_parameter(A, GL_BUFFER_ACCESS).unwrap(), i64::from(GL_WRITE_ONLY));
}

#[test]
fn map_of_gpu_written_contents_reads_back() {
    let (mut c, spy) = spy_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0; 8]);
    c.buffer_written_by_gpu(n);
    *spy.readback_bytes.lock().unwrap() = Some(vec![4, 5, 6, 7, 8, 9, 10, 11]);
    c.map_buffer_range(A, 2, 4, GL_MAP_READ_BIT).unwrap();
    assert_eq!(mapping_data(&c, n), vec![6, 7, 8, 9]);
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
    c.unmap_buffer(A).unwrap();
    // Invalidated mappings need no readback.
    c.buffer_written_by_gpu(n);
    c.map_buffer_range(A, 0, 8, GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT).unwrap();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
}

#[test]
fn map_errors() {
    let (mut c, _) = test_context();
    assert_eq!(code(c.map_buffer(A, GL_READ_ONLY).map(|_| ())), GL_INVALID_OPERATION, "no buffer");
    make(&mut c, GL_ARRAY_BUFFER, &[0; 8]);
    let err = |r: crate::GlResult<*mut u8>| r.unwrap_err().code;
    assert_eq!(err(c.map_buffer(A, 0x1234)), GL_INVALID_ENUM);
    assert_eq!(err(c.map_buffer_range(A, -1, 4, GL_MAP_READ_BIT)), GL_INVALID_VALUE);
    assert_eq!(err(c.map_buffer_range(A, 4, 8, GL_MAP_READ_BIT)), GL_INVALID_VALUE);
    assert_eq!(err(c.map_buffer_range(A, 0, 4, GL_MAP_READ_BIT | 0x8000)), GL_INVALID_VALUE);
    assert_eq!(err(c.map_buffer_range(A, 0, 0, GL_MAP_READ_BIT)), GL_INVALID_OPERATION);
    assert_eq!(err(c.map_buffer_range(A, 0, 4, 0)), GL_INVALID_OPERATION);
    assert_eq!(err(c.map_buffer_range(A, 0, 4, GL_MAP_INVALIDATE_RANGE_BIT)), GL_INVALID_OPERATION);
    assert_eq!(err(c.map_buffer_range(A, 0, 4, GL_MAP_READ_BIT | GL_MAP_INVALIDATE_RANGE_BIT)), GL_INVALID_OPERATION);
    assert_eq!(err(c.map_buffer_range(A, 0, 4, GL_MAP_READ_BIT | GL_MAP_UNSYNCHRONIZED_BIT)), GL_INVALID_OPERATION);
    assert_eq!(err(c.map_buffer_range(A, 0, 4, GL_MAP_READ_BIT | GL_MAP_FLUSH_EXPLICIT_BIT)), GL_INVALID_OPERATION);
    c.map_buffer(A, GL_READ_WRITE).unwrap();
    assert_eq!(err(c.map_buffer(A, GL_READ_WRITE)), GL_INVALID_OPERATION, "already mapped");
    assert_eq!(err(c.map_buffer_range(A, 0, 4, GL_MAP_READ_BIT)), GL_INVALID_OPERATION);
    c.unmap_buffer(A).unwrap();
    // Immutable storage limits the access.
    let n = c.create_buffers(1).unwrap()[0];
    c.buffer_storage(BufRef::Named(n), 8, None, GL_MAP_READ_BIT).unwrap();
    assert_eq!(err(c.map_buffer_range(BufRef::Named(n), 0, 4, GL_MAP_WRITE_BIT)), GL_INVALID_OPERATION);
    assert_eq!(err(c.map_buffer(BufRef::Named(n), GL_READ_WRITE)), GL_INVALID_OPERATION);
    c.map_buffer_range(BufRef::Named(n), 0, 4, GL_MAP_READ_BIT).unwrap();
    // Reallocating and deleting unmap.
    c.delete_buffers(&[n]);
    assert!(!c.is_buffer(n));
}

#[test]
fn buffer_data_unmaps() {
    let (mut c, _) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0; 8]);
    c.map_buffer(A, GL_WRITE_ONLY).unwrap();
    c.buffer_data(A, 4, None, GL_STATIC_DRAW).unwrap();
    assert_eq!(c.buffer_parameter(A, GL_BUFFER_MAPPED).unwrap(), 0);
    assert_eq!(code(c.unmap_buffer(A)), GL_INVALID_OPERATION);
    assert!(c.is_buffer(n));
}

#[test]
fn explicit_flush_uploads_only_the_flushed_range() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0; 16]);
    assert_eq!(code(c.flush_mapped_buffer_range(A, 0, 4)), GL_INVALID_OPERATION, "not mapped");
    let access = GL_MAP_WRITE_BIT | GL_MAP_FLUSH_EXPLICIT_BIT | GL_MAP_INVALIDATE_RANGE_BIT;
    c.map_buffer_range(A, 4, 8, access).unwrap();
    client_write(&c, n, 0, &[1, 2, 3, 4, 5, 6, 7, 8]);
    c.submit();
    let before = uploads(&a).len();
    c.flush_mapped_buffer_range(A, 4, 4).unwrap();
    assert_eq!(code(c.flush_mapped_buffer_range(A, 4, 8)), GL_INVALID_VALUE);
    assert_eq!(code(c.flush_mapped_buffer_range(A, -1, 1)), GL_INVALID_VALUE);
    c.submit();
    let ups = uploads(&a);
    assert_eq!(ups.len(), before + 1);
    assert_eq!((ups[before].1, ups[before].2.clone()), (8, vec![5, 6, 7, 8]));
    // An invalidated explicit mapping stores only what is flushed.
    c.unmap_buffer(A).unwrap();
    c.submit();
    assert_eq!(uploads(&a).len(), before + 1);
    // A known one stores the whole range at unmap.
    c.map_buffer_range(A, 0, 4, GL_MAP_WRITE_BIT | GL_MAP_FLUSH_EXPLICIT_BIT).unwrap();
    client_write(&c, n, 0, &[9, 9, 9, 9]);
    c.unmap_buffer(A).unwrap();
    c.submit();
    assert_eq!(uploads(&a).pop().unwrap().2, vec![9, 9, 9, 9]);
    assert_eq!(code(c.flush_mapped_buffer_range(A, 0, 1)), GL_INVALID_OPERATION);
}

/// A buffer that reuses the store of a deleted one of the same size: the clear of the store is recorded.
fn over_a_recycled_store(c: &mut Context, flags: u32) -> (u32, BufferId) {
    let old = gen(c);
    c.bind_buffer(GL_ARRAY_BUFFER, old).unwrap();
    c.buffer_storage(A, 64, None, flags).unwrap();
    let (store, _, _) = c.buffer_gpu(old).unwrap();
    c.delete_buffers(&[old]);
    c.submit();
    let n = gen(c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    c.buffer_storage(A, 64, None, flags).unwrap();
    let (gpu, _, _) = c.buffer_gpu(n).unwrap();
    assert_eq!(gpu, store, "the store is reused");
    (n, gpu)
}

#[test]
fn a_persistent_mapping_of_a_recycled_store_submits_its_clear_first() {
    let (mut c, spy) = spy_context();
    let flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    let (n, gpu) = over_a_recycled_store(&mut c, flags);
    assert!(!c.stream.is_empty(), "the clear is recorded");
    c.map_buffer_range(A, 0, 64, flags).unwrap();
    // The queue now orders the clear before the client's writes (a recorded clear would land after them, and they are not
    // uploaded twice).
    assert!(c.stream.is_empty(), "the clear is submitted");
    client_write(&c, n, 0, &[1, 2, 3, 4]);
    c.submit();
    assert_eq!(spy.writes(), vec![(gpu, 0, vec![1, 2, 3, 4])]);
}

#[test]
fn a_persistent_mapping_submits_the_recorded_initial_data_first() {
    let (mut c, _spy) = spy_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    c.buffer_storage(A, 16, Some(&[7; 16]), flags).unwrap();
    assert!(!c.stream.is_empty());
    c.map_buffer_range(A, 0, 16, flags).unwrap();
    assert!(c.stream.is_empty(), "the data is submitted");
}

#[test]
fn only_a_persistent_write_mapping_of_a_store_being_initialized_submits() {
    let (mut c, _spy) = spy_context();
    let flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    // A new store without data has nothing recorded for it (a new GPU buffer is zeroed).
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    c.buffer_storage(A, 64, None, flags).unwrap();
    let before = c.stream.retire_epoch();
    c.map_buffer_range(A, 0, 64, flags).unwrap();
    assert_eq!(c.stream.retire_epoch(), before);
    // Nor does a mapping that is not persistent: its writes are recorded after the clear.
    let (m, _) = over_a_recycled_store(&mut c, GL_MAP_WRITE_BIT);
    let before = c.stream.retire_epoch();
    c.map_buffer_range(A, 0, 64, GL_MAP_WRITE_BIT).unwrap();
    assert_eq!(c.stream.retire_epoch(), before);
    assert!(c.share.lock().buffers.get(m).is_some());
}

#[test]
fn persistent_write_mappings_upload_changes_before_each_submit() {
    let (mut c, spy) = spy_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_DYNAMIC_STORAGE_BIT;
    c.buffer_storage(A, 16, Some(&[0; 16]), flags).unwrap();
    let p = c.map_buffer_range(A, 0, 16, GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT).unwrap();
    assert!(!p.is_null());
    let (gpu, _, _) = c.buffer_gpu(n).unwrap();
    c.submit();
    assert!(spy.writes().is_empty());
    // The client writes at any time: the next submit uploads the covering words.
    client_write(&c, n, 5, &[9, 9]);
    c.submit();
    assert_eq!(spy.writes(), vec![(gpu, 4, vec![0, 9, 9, 0])]);
    assert_eq!(read(&mut c, n, 4, 4), vec![0, 9, 9, 0], "the shadow follows");
    // Unchanged bytes are not uploaded again.
    c.submit();
    assert_eq!(spy.writes().len(), 1);
    client_write(&c, n, 0, &[3]);
    client_write(&c, n, 14, &[4]);
    c.flush();
    let expect = vec![3, 0, 0, 0, 0, 9, 9, 0, 0, 0, 0, 0, 0, 0, 4, 0];
    assert_eq!(spy.writes()[1], (gpu, 0, expect));
    // Reads see the client's writes without a submit.
    client_write(&c, n, 8, &[1, 2, 3, 4]);
    assert_eq!(read(&mut c, n, 8, 4), vec![1, 2, 3, 4]);
    // The unmap stores the rest, in stream order.
    client_write(&c, n, 12, &[7]);
    c.unmap_buffer(A).unwrap();
    c.submit();
    assert_eq!(spy.writes().len(), 3, "the read synchronized the write at 8");
    assert_eq!(read(&mut c, n, 12, 1), vec![7]);
    // The mapping is gone: later submits upload nothing.
    c.submit();
    assert_eq!(spy.writes().len(), 3);
}

#[test]
fn coherent_read_mappings_are_updated_by_copy_backs() {
    let (mut c, spy) = spy_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_DYNAMIC_STORAGE_BIT;
    c.buffer_storage(A, 16, Some(&[0; 16]), flags).unwrap();
    c.map_buffer_range(A, 4, 8, GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT).unwrap();
    let (gpu, _, _) = c.buffer_gpu(n).unwrap();
    c.submit();
    assert!(spy.readbacks.lock().unwrap().is_empty(), "nothing changed the buffer");
    // The GPU writes the buffer; the submit starts a copy-back of the mapped range.
    spy.done.store(false, Ordering::SeqCst);
    c.buffer_written_by_gpu(n);
    c.submit();
    assert_eq!(spy.readbacks.lock().unwrap().as_slice(), &[ReadSource::Buffer { buffer: gpu, offset: 4, size: 8 }]);
    poll_copy_backs(&mut c);
    assert_eq!(mapping_data(&c, n), vec![0; 8], "not complete yet");
    assert_eq!(c.buffers.pending.len(), 1);
    // Another submit without changes starts nothing.
    c.submit();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
    *spy.readback_bytes.lock().unwrap() = Some(vec![1, 2, 3, 4, 5, 6, 7, 8]);
    spy.done.store(true, Ordering::SeqCst);
    poll_copy_backs(&mut c);
    assert_eq!(mapping_data(&c, n), vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(c.buffers.pending.is_empty());
}

#[test]
fn copy_backs_keep_client_writes_and_unaligned_ranges_are_widened() {
    let (mut c, spy) = spy_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let flags = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_DYNAMIC_STORAGE_BIT;
    c.buffer_storage(A, 16, Some(&[0; 16]), flags).unwrap();
    c.map_buffer_range(A, 5, 6, flags & !GL_DYNAMIC_STORAGE_BIT).unwrap();
    let (gpu, _, _) = c.buffer_gpu(n).unwrap();
    spy.done.store(false, Ordering::SeqCst);
    c.buffer_written_by_gpu(n);
    c.submit();
    assert_eq!(spy.readbacks.lock().unwrap()[0], ReadSource::Buffer { buffer: gpu, offset: 4, size: 8 });
    // The client writes byte 0 of the mapping after the copy-back started; the GPU changed bytes 0 and 1.
    client_write(&c, n, 0, &[0x55]);
    let mut gpu_bytes = vec![0u8; 8];
    gpu_bytes[1] = 0x11; // buffer byte 5 = mapping byte 0
    gpu_bytes[2] = 0x22; // mapping byte 1
    *spy.readback_bytes.lock().unwrap() = Some(gpu_bytes);
    spy.done.store(true, Ordering::SeqCst);
    poll_copy_backs(&mut c);
    let m = mapping_data(&c, n);
    assert_eq!(m[0], 0x55, "the client's pending write wins");
    assert_eq!(m[1], 0x22, "the GPU's change is applied");
}

#[test]
fn copy_backs_apply_gpu_writes_that_equal_the_previous_copy_back() {
    let (mut c, spy) = spy_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let flags = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_DYNAMIC_STORAGE_BIT;
    c.buffer_storage(A, 8, Some(&[0; 8]), flags).unwrap();
    c.map_buffer_range(A, 0, 8, flags & !GL_DYNAMIC_STORAGE_BIT).unwrap();
    // The client writes 83 and 9; the GPU's result for byte 0 is 0, the value of the last copy-back (the initial
    // contents), so only a comparison with what the GPU started from sees that it wrote.
    client_write(&c, n, 0, &[83, 9]);
    spy.done.store(false, Ordering::SeqCst);
    c.buffer_written_by_gpu(n);
    c.submit();
    *spy.readback_bytes.lock().unwrap() = Some(vec![0, 9, 0, 0, 0, 0, 0, 0]);
    spy.done.store(true, Ordering::SeqCst);
    poll_copy_backs(&mut c);
    assert_eq!(mapping_data(&c, n), vec![0, 9, 0, 0, 0, 0, 0, 0], "the GPU's 0 replaces the client's 83");
}

#[test]
fn context_drop_releases_pending_copy_backs() {
    let (mut c, spy) = spy_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    c.buffer_storage(A, 8, None, flags).unwrap();
    c.map_buffer_range(A, 0, 8, flags).unwrap();
    spy.done.store(false, Ordering::SeqCst);
    c.buffer_written_by_gpu(n);
    c.submit();
    assert_eq!(spy.released_readbacks.load(Ordering::SeqCst), 0);
    drop(c);
    assert_eq!(spy.released_readbacks.load(Ordering::SeqCst), 1);
}

#[test]
fn indexed_bindings() {
    let (mut c, _) = test_context();
    let n = make(&mut c, GL_UNIFORM_BUFFER, &[0; 1024]);
    assert_eq!(c.indexed_binding_count(GL_UNIFORM_BUFFER), MAX_UNIFORM_BUFFER_BINDINGS);
    assert_eq!(c.indexed_binding_count(GL_SHADER_STORAGE_BUFFER), MAX_SSBO_BINDINGS);
    assert_eq!(c.indexed_binding_count(GL_ATOMIC_COUNTER_BUFFER), MAX_ATOMIC_COUNTER_BINDINGS);
    assert_eq!(c.indexed_binding_count(GL_TRANSFORM_FEEDBACK_BUFFER), MAX_TRANSFORM_FEEDBACK_BUFFERS);
    assert_eq!(c.indexed_binding_count(GL_ARRAY_BUFFER), 0);
    c.bind_buffer_range(GL_UNIFORM_BUFFER, 2, n, 256, 64).unwrap();
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 2), Some(IndexedBinding { name: n, offset: 256, size: 64 }));
    let get = |c: &mut Context, p: u32, i: u32| c.get_indexed(p, i).unwrap().as_slice().to_vec();
    assert_eq!(get(&mut c, GL_UNIFORM_BUFFER_BINDING, 2), vec![Value::Int(i64::from(n))]);
    assert_eq!(get(&mut c, GL_UNIFORM_BUFFER_START, 2), vec![Value::Int(256)]);
    assert_eq!(get(&mut c, GL_UNIFORM_BUFFER_SIZE, 2), vec![Value::Int(64)]);
    assert_eq!(c.bound_buffer_name(GL_UNIFORM_BUFFER), n, "also sets the generic binding");
    // Base binds the whole buffer: size 0 in the queries.
    c.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 5, n).unwrap();
    assert_eq!(get(&mut c, GL_SHADER_STORAGE_BUFFER_SIZE, 5), vec![Value::Int(0)]);
    assert_eq!(c.indexed_buffer_binding(GL_SHADER_STORAGE_BUFFER, 5).unwrap().size, -1);
    // Unbinding.
    c.bind_buffer_range(GL_UNIFORM_BUFFER, 2, 0, 0, 0).unwrap();
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 2), None);
    assert_eq!(get(&mut c, GL_UNIFORM_BUFFER_START, 2), vec![Value::Int(0)]);
    c.bind_buffer_offset_ext(GL_TRANSFORM_FEEDBACK_BUFFER, 1, n, 8).unwrap();
    assert_eq!(c.indexed_buffer_binding(GL_TRANSFORM_FEEDBACK_BUFFER, 1).unwrap().offset, 8);
}

#[test]
fn indexed_binding_errors() {
    let (mut c, _) = test_context();
    let n = make(&mut c, GL_UNIFORM_BUFFER, &[0; 1024]);
    assert_eq!(code(c.bind_buffer_range(GL_ARRAY_BUFFER, 0, n, 0, 4)), GL_INVALID_ENUM);
    assert_eq!(code(c.bind_buffer_base(GL_ARRAY_BUFFER, 0, n)), GL_INVALID_ENUM);
    assert_eq!(code(c.bind_buffer_range(GL_UNIFORM_BUFFER, 84, n, 0, 4)), GL_INVALID_VALUE);
    assert_eq!(code(c.bind_buffer_base(GL_TRANSFORM_FEEDBACK_BUFFER, 4, n)), GL_INVALID_VALUE);
    assert_eq!(code(c.bind_buffer_range(GL_UNIFORM_BUFFER, 0, n, 32, 4)), GL_INVALID_VALUE, "alignment 64");
    assert_eq!(code(c.bind_buffer_range(GL_UNIFORM_BUFFER, 0, 0, 32, 4)), GL_INVALID_VALUE, "even when unbinding");
    assert_eq!(code(c.bind_buffer_range(GL_UNIFORM_BUFFER, 0, n, 0, 0)), GL_INVALID_VALUE);
    assert_eq!(code(c.bind_buffer_range(GL_UNIFORM_BUFFER, 0, n, 0, -4)), GL_INVALID_VALUE);
    assert_eq!(code(c.bind_buffer_range(GL_UNIFORM_BUFFER, 0, 999, 0, 4)), GL_INVALID_OPERATION);
    assert_eq!(code(c.bind_buffer_range(GL_TRANSFORM_FEEDBACK_BUFFER, 0, n, 0, 6)), GL_INVALID_VALUE);
    assert_eq!(code(c.bind_buffer_range(GL_ATOMIC_COUNTER_BUFFER, 0, n, 2, 4)), GL_INVALID_VALUE);
    assert_eq!(code(c.bind_buffer_offset_ext(GL_UNIFORM_BUFFER, 0, n, 4)), GL_INVALID_ENUM);
    assert_eq!(code(c.bind_buffer_offset_ext(GL_TRANSFORM_FEEDBACK_BUFFER, 0, n, 2)), GL_INVALID_VALUE);
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 0), None, "failed binds change nothing");
    assert_eq!(code(c.get_indexed(GL_UNIFORM_BUFFER_START, 84)), GL_INVALID_VALUE);
    assert_eq!(code(c.get_indexed(0x1234, 0)), GL_INVALID_ENUM);
    // Storage buffers use their own alignment: 16 (the null adapter's 256 is emulated).
    assert_eq!(code(c.bind_buffer_range(GL_SHADER_STORAGE_BUFFER, 0, n, 4, 4)), GL_INVALID_VALUE);
    c.bind_buffer_range(GL_SHADER_STORAGE_BUFFER, 0, n, 16, 4).unwrap();
}

#[test]
fn multi_bind() {
    let (mut c, _) = test_context();
    let a = make(&mut c, GL_ARRAY_BUFFER, &[0; 512]);
    let b = make(&mut c, GL_ARRAY_BUFFER, &[0; 512]);
    c.bind_buffers(GL_UNIFORM_BUFFER, 1, 3, Some(&[a, 777, b]), None).unwrap();
    assert_eq!(c.get_error(), GL_INVALID_OPERATION, "the invalid entry is skipped with its error");
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 1).unwrap().name, a);
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 2), None);
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 3).unwrap().name, b);
    c.bind_buffers(GL_UNIFORM_BUFFER, 1, 3, None, None).unwrap();
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 1), None);
    c.bind_buffers(GL_UNIFORM_BUFFER, 0, 2, Some(&[a, b]), Some((&[0, 256], &[16, 32]))).unwrap();
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 1), Some(IndexedBinding { name: b, offset: 256, size: 32 }));
    assert_eq!(code(c.bind_buffers(GL_ARRAY_BUFFER, 0, 1, None, None)), GL_INVALID_ENUM);
    assert_eq!(code(c.bind_buffers(GL_UNIFORM_BUFFER, 0, -1, None, None)), GL_INVALID_VALUE);
    assert_eq!(code(c.bind_buffers(GL_TRANSFORM_FEEDBACK_BUFFER, 3, 2, None, None)), GL_INVALID_OPERATION);
}

/// GL 4.6 section 6.1.1: glBindBuffers* leave the general binding alone and do not create buffer objects.
#[test]
fn multi_bind_keeps_the_general_binding_and_creates_nothing() {
    let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
    let a = make(&mut c, GL_ARRAY_BUFFER, &[0; 512]);
    let b = make(&mut c, GL_ARRAY_BUFFER, &[0; 512]);
    c.bind_buffer(GL_UNIFORM_BUFFER, b).unwrap();
    c.bind_buffers(GL_UNIFORM_BUFFER, 0, 1, Some(&[a]), None).unwrap();
    c.bind_buffers(GL_UNIFORM_BUFFER, 1, 1, Some(&[a]), Some((&[0], &[16]))).unwrap();
    assert_eq!(c.get_error(), GL_NO_ERROR);
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 1).unwrap().name, a);
    assert_eq!(c.bound_buffer_name(GL_UNIFORM_BUFFER), b, "glBindBuffers* do not change the general binding");
    c.bind_buffers(GL_UNIFORM_BUFFER, 0, 2, None, None).unwrap();
    assert_eq!(c.bound_buffer_name(GL_UNIFORM_BUFFER), b);
    // A generated name without an object, and a name never generated (which glBindBuffer would accept here).
    let g = gen(&mut c);
    c.bind_buffers(GL_UNIFORM_BUFFER, 0, 1, Some(&[g]), None).unwrap();
    assert_eq!(c.get_error(), GL_INVALID_OPERATION);
    c.bind_buffers(GL_UNIFORM_BUFFER, 0, 1, Some(&[555]), Some((&[0], &[16]))).unwrap();
    assert_eq!(c.get_error(), GL_INVALID_OPERATION);
    assert!(!c.is_buffer(g) && !c.is_buffer(555));
    assert_eq!(c.indexed_buffer_binding(GL_UNIFORM_BUFFER, 0), None);
    // glBindBufferBase does change it.
    c.bind_buffer_base(GL_UNIFORM_BUFFER, 0, a).unwrap();
    assert_eq!(c.bound_buffer_name(GL_UNIFORM_BUFFER), a);
}

#[test]
fn bind_buffer_range_rejects_a_negative_offset_also_when_unbinding() {
    let (mut c, _) = test_context();
    assert_eq!(code(c.bind_buffer_range(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0, -4, 0)), GL_INVALID_VALUE);
    c.bind_buffer_range(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0, 0, 0).unwrap();
}

#[test]
fn binding_queries() {
    let (mut c, _) = test_context();
    let one = |c: &mut Context, p: u32| c.get(p).unwrap().as_slice().to_vec();
    assert_eq!(one(&mut c, GL_MAX_UNIFORM_BUFFER_BINDINGS), vec![Value::Int(84)]);
    assert_eq!(one(&mut c, GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS), vec![Value::Int(96)]);
    assert_eq!(one(&mut c, GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS), vec![Value::Int(8)]);
    assert_eq!(one(&mut c, GL_MAX_TRANSFORM_FEEDBACK_BUFFERS), vec![Value::Int(4)]);
    // (OpenGL's alignments, whatever the device's: a range at an offset the device cannot bind is bound through a copy.)
    assert_eq!(one(&mut c, GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT), vec![Value::Int(64)]);
    assert_eq!(one(&mut c, GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT), vec![Value::Int(16)]);
    assert_eq!(one(&mut c, GL_ELEMENT_ARRAY_BUFFER_BINDING), vec![Value::Int(0)]);
}

#[test]
fn pixel_buffer_helpers() {
    let (mut c, _) = test_context();
    assert_eq!(c.pixel_unpack_data(0, 4, "glTexImage2D").unwrap(), None);
    assert_eq!(c.pixel_pack_target(0, 4, "glReadPixels").unwrap(), None);
    let n = make(&mut c, GL_PIXEL_UNPACK_BUFFER, &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(c.pixel_unpack_data(2, 4, "glTexImage2D").unwrap(), Some(vec![3, 4, 5, 6]));
    assert_eq!(code(c.pixel_unpack_data(6, 4, "glTexImage2D")), GL_INVALID_OPERATION);
    c.map_buffer(BufRef::Target(GL_PIXEL_UNPACK_BUFFER), GL_READ_ONLY).unwrap();
    assert_eq!(code(c.pixel_unpack_data(0, 4, "glTexImage2D")), GL_INVALID_OPERATION, "mapped");
    c.unmap_buffer(BufRef::Target(GL_PIXEL_UNPACK_BUFFER)).unwrap();

    let p = make(&mut c, GL_PIXEL_PACK_BUFFER, &[0; 16]);
    let (g, gsize, _) = c.buffer_gpu(p).unwrap();
    assert_eq!(c.pixel_pack_target(4, 8, "glReadPixels").unwrap(), Some(PackTarget { name: p, gpu: g, gpu_size: gsize, offset: 4 }));
    assert_eq!(code(c.pixel_pack_target(12, 8, "glReadPixels")), GL_INVALID_OPERATION);
    // GPU-written contents are read back (a blocking read).
    c.buffer_written_by_gpu(n);
    assert_eq!(c.pixel_unpack_data(0, 8, "glTexImage2D").unwrap(), Some(vec![0; 8]));
    assert!(shadow_valid(&c, n));
}

#[test]
fn cpu_bytes_into_buffers() {
    let (mut c, a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[0; 8]);
    let v0 = c.share.lock().buffers.get(n).unwrap().version;
    c.write_buffer_bytes(n, 3, &[1, 2, 3]);
    assert_eq!(read(&mut c, n, 0, 8), vec![0, 0, 0, 1, 2, 3, 0, 0]);
    assert!(c.share.lock().buffers.get(n).unwrap().version > v0);
    // Bytes past the end are dropped; unknown buffers are ignored.
    c.write_buffer_bytes(n, 6, &[9, 9, 9, 9]);
    c.write_buffer_bytes(n, 100, &[9]);
    c.write_buffer_bytes(1234, 0, &[9]);
    assert_eq!(read(&mut c, n, 6, 2), vec![9, 9]);
    c.submit();
    // The initial contents and first aligned CPU write are consecutive exact uploads, so the stream keeps one copy.
    assert_eq!(uploads(&a).len(), 2);
    let v1 = c.share.lock().buffers.get(n).unwrap().version;
    c.buffer_written_by_gpu(n);
    assert!(!shadow_valid(&c, n));
    assert!(c.share.lock().buffers.get(n).unwrap().version > v1);
}

/// A buffer with a persistent coherent write mapping of 16 bytes that is on the GPU (`spy` sees what is uploaded and read back).
fn persistent_write_mapping(c: &mut Context) -> u32 {
    let n = gen(c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_DYNAMIC_STORAGE_BIT;
    c.buffer_storage(A, 16, Some(&[0; 16]), flags).unwrap();
    c.map_buffer_range(A, 0, 16, GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT).unwrap();
    c.submit();
    n
}

fn client_writes(c: &Context, name: u32, at: usize, value: u8) {
    c.share.lock().buffers.get_mut(name).unwrap().mapping.as_mut().unwrap().data[at] = value;
}

#[test]
fn an_upload_through_a_persistent_write_mapping_starts_no_copy_back() {
    let (mut c, spy) = spy_context();
    let n = persistent_write_mapping(&mut c);
    let (gpu, _, _) = c.buffer_gpu(n).unwrap();
    // (The client's write goes to the GPU with the next submit, which holds what the mapping holds afterwards.)
    client_writes(&c, n, 4, 9);
    c.submit();
    assert_eq!(spy.writes().last(), Some(&(gpu, 4, vec![9, 0, 0, 0])));
    client_writes(&c, n, 8, 7);
    c.submit();
    assert!(spy.readbacks.lock().unwrap().is_empty(), "the mapping already holds what the GPU has");
    // The GPU writes the buffer: that is read back.
    c.buffer_written_by_gpu(n);
    c.submit();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
}

#[test]
fn flushing_a_persistent_explicit_flush_mapping_starts_no_copy_back() {
    let (mut c, spy) = spy_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    c.buffer_storage(A, 16, Some(&[0; 16]), GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_DYNAMIC_STORAGE_BIT).unwrap();
    c.map_buffer_range(A, 0, 16, GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_FLUSH_EXPLICIT_BIT).unwrap();
    c.submit();
    // The flush uploads the range the client wrote; the mapping already holds what the GPU has afterwards.
    client_writes(&c, n, 4, 9);
    c.flush_mapped_buffer_range(A, 4, 4).unwrap();
    c.submit();
    assert!(spy.readbacks.lock().unwrap().is_empty(), "the mapping already holds what the GPU has");
    client_writes(&c, n, 8, 7);
    c.flush_mapped_buffer_range(A, 8, 4).unwrap();
    c.submit();
    assert!(spy.readbacks.lock().unwrap().is_empty(), "the mapping already holds what the GPU has");
    // The GPU writes the buffer, then the client flushes: the GPU's bytes still have to be read back.
    c.buffer_written_by_gpu(n);
    client_writes(&c, n, 12, 5);
    c.flush_mapped_buffer_range(A, 12, 4).unwrap();
    c.submit();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
}

/// A persistent explicit-flush mapping that is not coherent is not compared at submits: only its flushes upload (unflushed
/// writes are undefined, GL 4.6 section 6.3.1), and the unmap stores nothing more.
#[test]
fn a_persistent_explicit_flush_mapping_uploads_its_flushes_only() {
    let (mut c, spy) = spy_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    c.buffer_storage(A, 16, Some(&[0; 16]), GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_DYNAMIC_STORAGE_BIT).unwrap();
    c.map_buffer_range(A, 0, 16, GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_FLUSH_EXPLICIT_BIT).unwrap();
    c.submit();
    assert!(!c.buffers.persistent.contains(&n), "not compared before submits");
    client_writes(&c, n, 4, 9);
    c.submit();
    assert!(spy.writes().is_empty());
    assert_eq!(read(&mut c, n, 4, 4), vec![0, 0, 0, 0]);
    c.flush_mapped_buffer_range(A, 4, 4).unwrap();
    c.submit();
    assert_eq!(read(&mut c, n, 4, 4), vec![9, 0, 0, 0]);
    client_writes(&c, n, 12, 5);
    c.unmap_buffer(A).unwrap();
    c.submit();
    assert_eq!(read(&mut c, n, 12, 4), vec![0, 0, 0, 0]);
}

#[test]
fn a_gpu_write_before_a_client_write_through_a_persistent_mapping_is_read_back() {
    let (mut c, spy) = spy_context();
    let n = persistent_write_mapping(&mut c);
    // The GPU writes and the client writes before the submit that makes both known: the readback is still needed.
    c.buffer_written_by_gpu(n);
    client_writes(&c, n, 4, 9);
    c.submit();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
}

#[test]
fn a_client_write_to_the_buffer_of_a_persistent_read_mapping_is_read_back() {
    let (mut c, spy) = spy_context();
    let n = gen(&mut c);
    c.bind_buffer(GL_ARRAY_BUFFER, n).unwrap();
    let flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_DYNAMIC_STORAGE_BIT;
    c.buffer_storage(A, 16, Some(&[0; 16]), flags).unwrap();
    c.map_buffer_range(A, 0, 16, GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT).unwrap();
    c.submit();
    // glBufferSubData changes the buffer behind the mapping, which the client reads: the copy-back brings it in.
    c.buffer_sub_data(A, 4, 4, Some(&[1, 2, 3, 4])).unwrap();
    c.submit();
    assert_eq!(spy.readbacks.lock().unwrap().len(), 1);
}

/// A new store without data reads zeros, also when it takes the shadow of the store it orphans (written in parts since).
#[test]
fn orphaning_without_data_reads_zeros() {
    let (mut c, _a) = test_context();
    let n = make(&mut c, GL_ARRAY_BUFFER, &[7u8; 64]);
    c.buffer_data(BufRef::Named(n), 64, None, GL_STREAM_DRAW).unwrap();
    assert_eq!(read(&mut c, n, 0, 64), vec![0u8; 64]);
    c.buffer_sub_data(BufRef::Named(n), 8, 4, Some(&[1, 2, 3, 4])).unwrap();
    c.buffer_sub_data(BufRef::Named(n), 40, 2, Some(&[5, 6])).unwrap();
    c.buffer_data(BufRef::Named(n), 64, None, GL_STREAM_DRAW).unwrap();
    assert_eq!(read(&mut c, n, 0, 64), vec![0u8; 64]);
    c.buffer_data(BufRef::Named(n), 32, Some(&[9u8; 32]), GL_STREAM_DRAW).unwrap();
    c.buffer_data(BufRef::Named(n), 32, None, GL_STREAM_DRAW).unwrap();
    assert_eq!(read(&mut c, n, 0, 32), vec![0u8; 32]);
}
