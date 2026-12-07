//! The OpenGL state machine of Twilight, split by subsystem.
//!
//! [`Context`] owns the state of one GL context and records GPU work into a `gpu::CommandStream`. Commands
//! return [`GlResult`]; the API layer (`gl-api`) records errors with [`Context::record`]. See
//! `docs/port/ARCHITECTURE.md`.

pub mod gen;
pub use gen::enums;
pub mod types;

pub mod bindless;
pub mod blend_advanced;
pub mod buffers;
pub mod clock;
pub mod compat;
mod compile_stack;
mod trace;
mod context;
mod debug;
pub mod debug_api;
pub mod ff;
mod error;
pub mod external;
mod ext_vertex;
pub mod fb_fetch;
pub mod feedback_composite;
pub mod fb_ext;
pub mod program_ext;
mod indirect;
pub mod legacy_fence;
mod legacy_hints;
pub mod legacy_ff;
mod legacy_sgi;
pub mod legacy_arrays;
mod limits;
pub mod logicop;
pub mod mesh;
pub mod modern_ext;
pub mod mappings;
pub mod draw;
pub mod formats;
pub mod framebuffers;
mod object_table;
pub mod passes;
pub mod nv_transform_feedback;
pub mod pixel_legacy;
pub mod register_combiners;
pub mod sgix_ffd;
pub mod sgix_sprite;
pub mod programs;
pub mod queries;
mod query;
mod readback;
mod waitlog;
mod planlog;
pub mod tables_lock;
pub mod threading;
#[cfg(test)]
mod es_tests;
#[cfg(test)]
mod readback_tests;
pub mod sample_locations;
pub mod sample_positions;
pub mod samplers;
mod share;
mod state;
mod strings;
mod strings_lists;
pub mod sync;
pub mod textures;
pub mod vertex;
pub mod xfb;
#[cfg(any(test, feature = "wgsl-variants"))]
pub mod wgsl_variants;

pub use context::{Checkpoint, Context, ContextAttribs, Profile};
pub use debug::DebugMessage;
pub use error::{GlError, GlResult};
pub use object_table::ObjectTable;
pub use query::{Value, Values};
pub use readback::{ClientMem, DeferredId};
pub use share::{ShareGroup, ShareTables};

/// The version in the GL version strings.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
