//! Hand-written implementations of the GL commands, called by the generated entry points
//! (`gen/entry.rs`) with the current context. A function `pub (unsafe) fn glXxx(ctx, ...)` here is picked up by
//! `gen.mjs` (it must be a gl.xml command); its parameters and return type are those of the C entry point, after
//! the context. Raw pointers are turned into slices here (size from `Values::len()` or the pixel store state,
//! null does nothing), results go through `ctx.record(..)`.
#![allow(non_snake_case)]

mod buffers;
mod compat_arb;
mod compat_attrib;
mod compat_pixel;
mod compat_pixrect;
mod compat_raster;
mod compat_select;
#[cfg(test)]
mod compat_pixel_tests;
mod compat_eval;
mod compat_ff;
mod compat_vertex;
mod compat_vertex_cmds;
mod compat_imaging;
mod compat_ff_ext;
mod cstr;
mod ext_aliases;
mod draw;
mod ext_dsa;
mod ext_egl_image;
mod ext_bindless;
mod ext_external;
mod ext_misc;
mod ext_fixed;
mod ext_hints;
mod ext_sgi;
mod ext_nv_tf;
mod ext_pixel_legacy;
mod ext_sgis_fog;
mod ext_sgix_sprite;
mod ext_sgix_ffd;
mod ext_combiners;
mod ext_legacy_arrays;
mod ext_legacy_objects;
mod ext_modern;
mod ext_fb_misc;
mod ext_programs_i;
mod ext_sample_locations;
mod ext_legacy_ff;
mod ext_legacy_vertex;
mod ext_dsa_rest;
mod ext_debug;
mod compressed;
#[cfg(test)]
mod compressed_tests;
mod framebuffer;
pub mod list_size;
mod lists;
mod mesh;
mod program_uniforms;
mod pipelines;
mod program_interface;
mod programs;
mod perf_monitor;
mod queries;
mod query;
mod renderbuffers;
mod samplers;
mod shaders;
mod sparse;
mod state;
mod subroutines;
mod sync;
mod textures;
mod uniform_queries;
mod uniforms;
mod uniforms_int64;
mod vertex;
mod vertex_attribs;
mod xfb;
#[cfg(test)]
mod ext_dsa_tests;
#[cfg(test)]
mod ext_legacy_tests;
#[cfg(test)]
mod ext_hints_tests;
#[cfg(test)]
mod ext_sgi_tests;
#[cfg(test)]
mod ext_nv_tf_tests;
#[cfg(test)]
mod ext_pixel_legacy_tests;
#[cfg(test)]
mod ext_sgis_fog_tests;
#[cfg(test)]
mod ext_sgix_sprite_tests;
#[cfg(test)]
mod ext_sgix_ffd_tests;
#[cfg(test)]
mod ext_combiners_tests;
#[cfg(test)]
mod ext_legacy_ff_tests;
#[cfg(test)]
mod ext_legacy_arrays_tests;
#[cfg(test)]
mod ext_modern_tests;
#[cfg(test)]
mod ext_fb_misc_tests;
#[cfg(test)]
mod ext_programs_i_tests;
#[cfg(test)]
mod ext_sample_locations_tests;
#[cfg(test)]
mod textures_tests;

pub use buffers::*;
pub use compat_arb::*;
pub use compat_attrib::*;
pub use compat_pixel::*;
pub use compat_pixrect::*;
pub use compat_raster::*;
pub use compat_select::*;
pub use compat_eval::*;
pub use compat_ff::*;
pub use compat_vertex::*;
pub use compat_vertex_cmds::*;
pub use compat_imaging::*;
pub use compat_ff_ext::*;
pub use ext_aliases::*;
pub use ext_misc::*;
pub use ext_fixed::*;
pub use ext_hints::*;
pub use ext_sgi::*;
pub use ext_nv_tf::*;
pub use ext_pixel_legacy::*;
pub use ext_sgis_fog::*;
pub use ext_sgix_sprite::*;
pub use ext_sgix_ffd::*;
pub use ext_combiners::*;
pub use ext_legacy_arrays::*;
pub use ext_legacy_objects::*;
pub use ext_modern::*;
pub use ext_fb_misc::*;
pub use ext_programs_i::*;
pub use ext_sample_locations::*;
pub use ext_legacy_ff::*;
pub use ext_legacy_vertex::*;
pub use draw::*;
pub use ext_dsa::*;
pub use ext_egl_image::*;
pub use ext_bindless::*;
pub use ext_external::*;
pub use ext_dsa_rest::*;
pub use ext_debug::*;
pub use compressed::*;
pub use framebuffer::*;
pub use lists::*;
pub use mesh::*;
pub use program_uniforms::*;
pub use pipelines::*;
pub use program_interface::*;
pub use programs::*;
pub use perf_monitor::*;
pub use queries::*;
pub use query::*;
pub use renderbuffers::*;
pub use samplers::*;
pub use shaders::*;
pub use sparse::*;
pub use state::*;
pub use subroutines::*;
pub use sync::*;
pub use textures::*;
pub use uniform_queries::*;
pub use uniforms::*;
pub use uniforms_int64::*;
#[cfg(test)]
mod param_tests;
#[cfg(test)]
mod lists_tests;
#[cfg(test)]
mod lists_ext_tests;
#[cfg(test)]
mod programs_tests;
#[cfg(test)]
mod compat_arb_tests;
pub use vertex::*;
pub use vertex_attribs::*;
pub use xfb::*;
#[cfg(test)]
mod vertex_tests;
