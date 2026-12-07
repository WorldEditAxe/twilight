//! The interface between the GL engine and WebGPU.
//!
//! [`GraphicsAdapter`] is implemented by `gpu-dawn` (Dawn's `webgpu.h`, desktop) and `gpu-web` (wasm imports
//! implemented over `navigator.gpu`). The interface is *serializable*: handles are small integers, descriptors
//! are plain data, GPU work travels as a [`CommandList`], and asynchronous results are [`FutureId`]s that are
//! polled or waited on. No callbacks or borrowed data cross it, so a remote backend can forward it over a ring
//! buffer to another thread or process.
//!
//! [`CommandStream`] sits above the adapter: it records GL work lazily into a [`CommandList`] (merging render
//! passes where WebGPU allows), owns the upload arena, and submits at flush points.

mod adapter;
mod blocking;
mod cache;
mod command;
mod conformance;
mod desc;
pub mod exact_samples;
mod features;
mod format;
mod fx;
mod handles;
mod limits;
mod pass_state;
mod pipeline;
pub mod profile;
pub mod write_log;
mod large_texture;
mod sparse_range;
mod stencil_split;
mod stream;
mod wire;

#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub use large_texture::TexturePiece;
pub use sparse_range::{sparse_piece_bytes, SPARSE_RANGE_LABEL};
pub use stencil_split::with_split_stencil;

/// The adapter of the OpenGL engine: what OpenGL requires of `inner` that WebGPU leaves out.
pub fn for_opengl(inner: SharedAdapter) -> SharedAdapter {
    // Textures of OpenGL's minimum sizes (16384 texels a side, 2048 layers) on devices with smaller ones: held in pieces.
    let inner = large_texture::with_large_textures(inner);
    sparse_range::with_sparse_ranges(with_split_stencil(inner))
}

pub use adapter::*;
pub use blocking::*;
pub use cache::*;
pub use command::*;
pub use conformance::*;
pub use desc::*;
pub use features::*;
pub use format::*;
pub use fx::*;
pub use handles::*;
pub use limits::*;
pub use pass_state::*;
pub use pipeline::*;
pub use stream::*;
pub use wire::*;
