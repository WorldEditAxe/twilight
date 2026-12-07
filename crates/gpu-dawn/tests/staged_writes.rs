//! Large queue writes go through the adapter's own staging chunks (`upload`): the order of queue operations stays the one
//! of the calls (writes, submissions, readbacks), chunks are used again once the GPU is done with them, and a write Dawn
//! rejects still reports its error.

use gpu::*;
use gpu_dawn::{DawnAdapter, DawnOptions};

fn adapter() -> Option<DawnAdapter> {
    match DawnAdapter::new(&DawnOptions::default()) {
        Ok(a) => Some(a),
        Err(e) => {
            eprintln!("skipped: no Dawn adapter ({e})");
            None
        }
    }
}

fn buffer(a: &DawnAdapter, size: u64) -> BufferId {
    a.create_buffer(&BufferDesc { label: "staged test", size, usage: buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::STORAGE })
}

fn read(a: &DawnAdapter, buffer: BufferId, offset: u64, size: u64) -> Vec<u8> {
    let rb = a.readback(&ReadSource::Buffer { buffer, offset, size });
    assert_eq!(a.wait(rb.future, 10_000_000_000), WaitResult::Completed);
    a.take_readback(rb.id).expect("buffer data")
}

fn pattern(len: usize, seed: u32) -> Vec<u8> {
    (0..len / 4).flat_map(|i| (i as u32).wrapping_mul(2654435761).wrapping_add(seed).to_le_bytes()).collect()
}

#[test]
fn large_writes_keep_queue_order() {
    let Some(a) = adapter() else { return };
    const N: usize = 6 << 20;
    let dst = buffer(&a, N as u64);
    let copy = buffer(&a, N as u64);
    for round in 0..6u32 {
        // A large write, a small one over part of it, a copy of the buffer, then a large write again: the copy sees the first
        // two, the buffer the last.
        let big = pattern(N, round);
        a.write_buffer(dst, 0, &big);
        let small = pattern(4096, 0xABCD_0000 + round);
        a.write_buffer(dst, 8192, &small);
        a.submit(CommandList {
            writes: vec![],
            commands: vec![Command::CopyBufferToBuffer { src: dst, src_offset: 0, dst: copy, dst_offset: 0, size: N as u64 }],
        });
        let later = pattern(N, 0x5555_0000 + round);
        a.submit(CommandList { writes: vec![BufferWrite { buffer: dst, offset: 0, data: later.clone() }], commands: vec![] });
        let mut want = big.clone();
        want[8192..8192 + 4096].copy_from_slice(&small);
        assert!(read(&a, copy, 0, N as u64) == want, "round {round}: the copy does not hold the writes before it");
        assert!(read(&a, dst, 0, N as u64) == later, "round {round}: the buffer does not hold the last write");
    }
    // A write released before its copy is submitted is not lost to the release (the copy is submitted first).
    let gone = buffer(&a, N as u64);
    a.write_buffer(gone, 0, &pattern(N, 7));
    a.release(Resource::Buffer(gone));
    let after = read(&a, dst, 0, 64);
    assert_eq!(after.len(), 64);
    assert!(a.take_errors().is_empty(), "no WebGPU errors expected");
}

#[test]
fn rejected_large_write_reports_its_error() {
    let Some(a) = adapter() else { return };
    let dst = buffer(&a, 1 << 20);
    // (Out of bounds: Dawn's `queue.writeBuffer` reports it.)
    a.write_buffer(dst, 0, &pattern(2 << 20, 1));
    let rb = a.readback(&ReadSource::Buffer { buffer: dst, offset: 0, size: 16 });
    assert_eq!(a.wait(rb.future, 10_000_000_000), WaitResult::Completed);
    let _ = a.take_readback(rb.id);
    assert!(!a.take_errors().is_empty(), "the out-of-bounds write must be a validation error");
}
