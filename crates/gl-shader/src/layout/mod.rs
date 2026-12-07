//! Mapping of std140/std430 block layouts onto WGSL types (port of `src/glsl/layout.ts`).
//!
//! A value stored in a uniform/storage block may need a WGSL representation that
//! differs from its natural WGSL type (std140 pads scalar arrays to 16 bytes per
//! element, columns of matCx2 to 16 bytes, structs to 16 byte multiples...). A
//! MemRep describes the stored representation; LayoutEmitter emits the WGSL
//! declarations and conversion helpers for it.
//!
//! This module is the public interface; the implementation lives in the submodules:
//!   rep.rs      MemRep, Layout, BlockMemberLayout and the atomic / offset helpers.
//!   emitter.rs  LayoutEmitter.

pub mod emitter;
mod emitter_raw;
pub mod rep;

pub use emitter::{BlockMemberIn, BlockStruct, LayoutEmitter};
pub use rep::{
    atomic_bits, atomic_capable, is_atomic_rep, is_natural, make_atomic_rep, same_type, struct_offsets, BlockMemberLayout, Layout,
    MemField, MemRep, RawRep,
};
