//! `twilight-gpu --fd <socket> --shm <shared memory>`: the GPU process of a program using `RemoteAdapter`.
//!
//! It prepares the GPU environment (gpu_dawn::env, including the inline guard layer next to this executable),
//! creates the Dawn adapter, reports it in the HELLO frame and serves requests until the program closes the socket.
//! A watchdog ends it when the program is gone even while a request runs (a shader compile can take minutes).

use std::sync::atomic::Ordering;

use gpu::WireWriter;
use gpu_dawn::{DawnAdapter, DawnOptions};
use gpu_remote::proto::{encode_hello, write_frame, BulkRing, SharedPage, BULK_BYTES, HELLO, SHARED_BYTES};
use gpu_remote::{serve_with, sys};

fn arg(name: &str) -> Option<i32> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok())
}

fn main() {
    gpu::profile::start();
    let (Some(fd), Some(shm)) = (arg("--fd"), arg("--shm")) else {
        eprintln!("usage: twilight-gpu --fd <socket> --shm <shared memory> (started by the Twilight library)");
        std::process::exit(2);
    };
    let parent = sys::parent_pid();
    std::thread::Builder::new()
        .name("twilight-watchdog".into())
        .spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_millis(250));
            if sys::parent_pid() != parent {
                sys::exit_now(0);
            }
        })
        .expect("watchdog thread");
    let page = match sys::map_shared(shm, SHARED_BYTES) {
        Ok(p) => p,
        Err(e) => {
            let _ = write_frame(fd, HELLO, &[0], format!("twilight-gpu: shared memory: {e}").as_bytes());
            sys::exit_now(1);
        }
    };
    sys::close_fd(shm);
    // SAFETY: the mapping is SHARED_BYTES long, page aligned, never unmapped, and holds only atomics and readback slots (whose
    // data is accessed by the protocol of `ReadbackSlot`).
    let shared: &SharedPage = unsafe { &*(page as *const SharedPage) };
    // The bulk ring (`--bulk`, optional: a client without one sends every byte through the socket).
    let bulk = arg("--bulk").and_then(|b| {
        let r = sys::map_shared(b, BULK_BYTES).ok();
        sys::close_fd(b);
        // SAFETY: a mapping of BULK_BYTES bytes, page aligned, never unmapped.
        r.map(|p| unsafe { BulkRing::new(p) })
    });

    let env = gpu_dawn::env::GpuEnv::prepare();
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let guard = exe_dir.as_deref().and_then(gpu_dawn::env::enable_inline_guard);
    let adapter = DawnAdapter::new(&DawnOptions::default());
    if let Some(g) = guard {
        g.finish();
    }
    env.finish();
    let adapter = match adapter {
        Ok(a) => a,
        Err(e) => {
            let _ = write_frame(fd, HELLO, &[0], e.as_bytes());
            sys::exit_now(1);
        }
    };
    let mut w = WireWriter::new();
    w.u32(1);
    encode_hello(&mut w, &adapter);
    if write_frame(fd, HELLO, &w.words, &[]).is_err() {
        sys::exit_now(1);
    }
    let code = match serve_with(&adapter, fd, shared, bulk) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("twilight-gpu: {e}");
            shared.lost.store(1, Ordering::Release);
            1
        }
    };
    sys::exit_now(code);
}
