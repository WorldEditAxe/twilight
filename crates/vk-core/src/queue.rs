//! Queue submission: a batch's command buffers become WebGPU commands, then its semaphores and fence are signaled.

use std::sync::Arc;

use vk_types::*;

use crate::device::Device;
use crate::exec::Exec;
use crate::sync::SubmitBatch;
use crate::util::lock;

/// Runs one batch whose waits are satisfied.
pub fn execute_batch(dev: &Arc<Device>, batch: SubmitBatch) -> VkResult {
    // (A shader of an earlier submission aborted: nothing runs on the lost device.)
    if dev.abort_lost() {
        crate::util::diag("device lost: a shader of an earlier submission aborted");
        return VK_ERROR_DEVICE_LOST;
    }
    for (s, _) in &batch.waits {
        s.consume();
    }
    let aborts;
    let stamps;
    {
        let mut stream = lock(&dev.stream);
        dev.sync_host_writes_for(&mut stream, |uses| uses.recordings(&batch.buffers));
        let mut ex = Exec::new(dev, &mut stream);
        ex.set_host_scope(&batch.buffers);
        ex.inherit(batch.queue);
        ex.adopt_templates();
        for op in &batch.sparse {
            ex.sparse_bind(op);
        }
        for rec in &batch.buffers {
            ex.run(&rec.cmds);
        }
        ex.keep_templates();
        ex.leave(batch.queue);
        ex.finish();
        aborts = ex.abort_possible();
        stamps = ex.take_timestamp_pools();
        crate::exec::times::note_submit(&stream);
        stream.flush();
        dev.release_deferred(&mut stream);
    }
    crate::query::note_submission();
    // The timestamps the batch wrote come back while the application goes on (see `QueryPool::schedule_readback`).
    for pool in stamps {
        pool.schedule_readback();
    }
    if aborts {
        // (The device is lost if one of the shaders aborted: the next call that asks finds out.)
        dev.note_abort_possible();
    }
    // WebGPU reports errors asynchronously: a submission forwards the ones that have arrived and does not wait for the GPU process
    // to catch up (that stopped the program for the whole frame's encoding). With `VK_TWILIGHT_DEBUG` each submission asks.
    static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let debug = *DEBUG.get_or_init(|| std::env::var_os("VK_TWILIGHT_DEBUG").is_some());
    let errors = if debug { dev.adapter.take_errors() } else { dev.adapter.take_errors_async() };
    for e in errors {
        if debug {
            eprintln!("vk-core: WebGPU error: {e}");
        }
        // The error belongs to a command of some command buffer of the batch: WebGPU does not say which.
        dev.report(VK_DEBUG_REPORT_ERROR_BIT_EXT, VK_OBJECT_TYPE_UNKNOWN, 0, &format!("WebGPU error: {e}"));
    }
    // Everything runs in submission order on one WebGPU queue, so signals can be raised at submission.
    for (s, v) in &batch.signals {
        s.signal(*v);
    }
    if let Some(f) = &batch.fence {
        f.arm(&dev.adapter);
    }
    if dev.lost_known() {
        if let Some(m) = crate::misc_ext::fault_description(dev).filter(|_| dev.faults.first_report()) {
            crate::util::diag(&format!("a submission found the device lost: {m}"));
            dev.report(VK_DEBUG_REPORT_ERROR_BIT_EXT, VK_OBJECT_TYPE_UNKNOWN, 0, &m);
        }
        VK_ERROR_DEVICE_LOST
    } else {
        VK_SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::{Fence, Semaphore};

    #[test]
    fn empty_batch_signals_its_semaphore_and_fence() {
        let (dev, _null) = crate::testutil::test_device_null();
        let sem = Semaphore::new(false, 0);
        let fence = Fence::new(false);
        let batch = SubmitBatch { queue: 1, waits: Vec::new(), buffers: Vec::new(), signals: vec![(sem.clone(), 0)], fence: Some(fence.clone()), sparse: Vec::new() };
        assert_eq!(dev.submit(vec![batch]), VK_SUCCESS);
        assert!(sem.ready(0));
        assert!(fence.status(&dev.adapter) || fence.wait(&dev.adapter, 1_000_000_000) == gpu::WaitResult::Completed);
    }

    #[test]
    fn a_batch_waits_for_its_semaphore() {
        let (dev, _null) = crate::testutil::test_device_null();
        let sem = Semaphore::new(false, 0);
        let fence = Fence::new(false);
        let waiting = SubmitBatch { queue: 1, waits: vec![(sem.clone(), 0)], buffers: Vec::new(), signals: Vec::new(), fence: Some(fence.clone()), sparse: Vec::new() };
        dev.submit(vec![waiting]);
        assert_eq!(dev.parked_batches(), 1);
        assert!(!fence.status(&dev.adapter));
        let signal = SubmitBatch { queue: 2, waits: Vec::new(), buffers: Vec::new(), signals: vec![(sem.clone(), 0)], fence: None, sparse: Vec::new() };
        dev.submit(vec![signal]);
        assert_eq!(dev.parked_batches(), 0);
        // The semaphore was consumed by the wait.
        assert!(!sem.ready(0));
    }

    #[test]
    fn timeline_waits_do_not_consume() {
        let (dev, _null) = crate::testutil::test_device_null();
        let sem = Semaphore::new(true, 0);
        let waiting = SubmitBatch { queue: 1, waits: vec![(sem.clone(), 5)], buffers: Vec::new(), signals: vec![(sem.clone(), 6)], fence: None, sparse: Vec::new() };
        dev.submit(vec![waiting]);
        assert_eq!(dev.parked_batches(), 1);
        sem.signal(5);
        dev.run_parked();
        assert_eq!(dev.parked_batches(), 0);
        assert_eq!(sem.value(), 6);
    }
}
