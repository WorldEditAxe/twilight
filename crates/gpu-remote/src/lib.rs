//! The `GraphicsAdapter` in a separate GPU process.
//!
//! [`RemoteAdapter`] runs in the program: it forwards the adapter interface (descriptors and command lists in the
//! `gpu::wire` encoding) over a socket to `twilight-gpu`, which serves it with gpu-dawn ([`serve`]). The desktop
//! libGL uses it by default (see `platform-desktop`): the Vulkan driver then never loads into the program, whose
//! address space Piglit's `rlimit` tests cap below what the NVIDIA driver alone maps.

mod client;
pub mod proto;
mod server;
pub mod sys;

pub use client::{RemoteAdapter, NO_ADAPTER};
pub use server::{serve, serve_with};

/// The file name of the GPU process, looked up next to the library that starts it.
pub const SERVER_EXE: &str = "twilight-gpu";
