//! The compatibility profile (port of `src/gl/compat/*`, the compatibility halves of `src/gl/context-compat.ts`,
//! `context-legacy.ts`, `context-legacy-vertex.ts`) and the legacy / extension APIs built on it.
//!
//! [`Compat`] is one field of [`Context`] holding every compatibility-profile state group; each group lives in the
//! module that ports the corresponding TS module and owns its commands (`impl Context` blocks there). The hooks
//! below are how the core subsystems consult the compatibility layer before their own handling (the TS overrides
//! `glEnable`, `getParameter`, ... in the subclasses):
//!
//! * [`set_cap`] / [`is_enabled`]: `glEnable` / `glDisable` / `glIsEnabled` of compatibility capabilities;
//! * [`get_state`] / [`get_indexed`]: `glGet*` / `glGet*i_v` pnames of compatibility state.
//!
//! Each returns `None` for anything it does not own, so the core handling continues. A module adds its own
//! `get_state` / `set_cap` function and one line to the chains here.

mod arb_params;
pub mod accum;
pub mod arb_draw;
pub mod arb_program;
mod attrib_core;
pub mod attrib_stacks;
#[cfg(test)]
mod attrib_stacks_tests;
pub mod ati;
pub mod color_index_stipple;
pub(crate) mod cpu_pixel_transfer;
pub mod ff_draw;
mod ff_attrib;
mod ff_get;
pub mod ff_math;
pub mod ff_programs;
mod fog_clip;
mod lighting;
mod matrices;
mod points;
mod texenv;

pub use arb_params::ArbParamSet;
pub use arb_program::ArbProgramObject;
pub use ff_attrib::{ff_caps, is_ff_cap, FfAttribSnapshot};
pub use fog_clip::fog_param_count;
pub use lighting::{light_model_param_count, light_param_count, material_param_count};
pub use points::point_param_count;
pub use texenv::{tex_env_param_count, tex_gen_param_count};
pub mod client_arrays;
pub mod client_capture;
pub mod client_draw;
pub mod current_attribs;
pub mod dispatch;
pub mod display_lists;
pub mod evaluators;
pub mod immediate;
pub mod legacy_prims;
pub mod legacy_vertex_types;
mod imaging;
mod imaging_filters;
mod imaging_hist;
mod imaging_hooks;
mod imaging_ops;
mod imaging_pack;
mod imaging_tables;
pub mod legacy_state;
pub(crate) mod internal_draw;
pub(crate) mod legacy_draw;
pub(crate) mod pixel_rectangles;
mod legacy_textures;
pub mod pixel_transfer;
pub mod raster_pos;
mod read_pixels;
mod select_capture;
pub mod select_feedback;
mod select_resolve;
#[cfg(test)]
mod select_tests;

pub use imaging::ImagingAttribSnapshot;
pub use dispatch::{compat_is_proxy_target, ListFn, ListItem};

use crate::query::Values;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Every compatibility-profile state group of a context (one field per ported module).
#[derive(Default)]
pub struct Compat {
    /// Fixed-function state (`ff`: matrices, lighting, texture environments, fog, clip planes, points).
    pub(crate) ff: crate::ff::FFState,
    /// The built-in uniform values derived from `ff` (cache).
    pub(crate) builtin: crate::ff::BuiltinUniforms,
    /// glBegin/glEnd gating and display list compilation (`dispatch.rs`).
    pub(crate) gate: dispatch::Gate,
    /// Immediate mode, client arrays state, display list draw capture (`immediate.rs`, `client_arrays.rs`).
    pub(crate) imm: immediate::ImmState,
    /// Evaluators (`evaluators.rs`).
    pub(crate) eval: evaluators::EvalState,
    /// ARB_vertex_program / ARB_fragment_program / ATI_fragment_shader state (`arb_program.rs`, `ati.rs`).
    pub(crate) arb: arb_program::ArbState,
    /// Pixel zoom, pixel transfer and pixel maps (`pixel_transfer.rs`).
    pub(crate) pixel: pixel_transfer::PixelState,
    /// Color index state, line and polygon stipple (`color_index_stipple.rs`).
    pub(crate) stipple: color_index_stipple::StippleState,
    /// Legacy capabilities and polygon modes (`legacy_state.rs`).
    pub(crate) legacy: legacy_state::LegacyState,
    /// The `glPushAttrib` / `glPushClientAttrib` stacks (`attrib_stacks.rs`).
    pub(crate) attribs: attrib_stacks::AttribStacks,
    /// > 0 while internal uploads write groups already transferred on the CPU (TS `uploadTransferBypass`).
    pub(crate) upload_bypass: u32,
    /// The imaging subset: color tables, convolution, histogram, minmax (`imaging.rs`).
    pub(crate) imaging: imaging::ImagingState,
    /// Fixed-function / ARB / ATI programs in the draw path (`ff_draw.rs`, `arb_draw.rs`).
    pub(crate) ffdraw: ff_draw::FfDrawState,
    /// The current raster position (`raster_pos.rs`).
    pub(crate) raster: raster_pos::RasterState,
    /// Render mode, selection / feedback buffers, the name stack (`select_feedback.rs`).
    pub(crate) select: select_feedback::RenderModeState,
    /// The accumulation buffer (`accum.rs`).
    pub(crate) accum: accum::AccumState,
    /// Internal textures / vertex array of the pixel rectangle draws (`internal_draw.rs`).
    pub(crate) pixdraw: internal_draw::InternalDrawState,
    /// HP image transform and EXT pixel transform state (`pixel_legacy.rs`).
    pub(crate) pixel_legacy: crate::pixel_legacy::PixelLegacyState,
}

impl Context {
    /// TS `compatOnly(fn)`: `GL_INVALID_OPERATION` for a compatibility-profile command in a core / ES context.
    pub(crate) fn compat_only(&self, cmd: &str) -> GlResult<()> {
        // (`is_compat`: textures/image.rs)
        if self.is_compat() {
            Ok(())
        } else {
            Err(GlError::invalid_operation(format!(
                "{cmd}: not available in the core profile (not implemented there)"
            )))
        }
    }
}

/// `glEnable` / `glDisable` of a compatibility capability (`None`: not one).
pub(crate) fn set_cap(ctx: &mut Context, cap: GLenum, on: bool) -> Option<GlResult<()>> {
    if let Some(r) = client_arrays::set_cap(ctx, cap, on) {
        return Some(r);
    }
    if let Some(r) = evaluators::set_cap(ctx, cap, on) {
        return Some(r);
    }
    if let Some(r) = ff_attrib::set_cap(ctx, cap, on) {
        return Some(r);
    }
    if let Some(r) = imaging::set_cap(ctx, cap, on) {
        return Some(r);
    }
    if let Some(r) = ctx.pixel_legacy_set_cap(cap, on) {
        return Some(r);
    }
    if let Some(r) = ctx.sprite_set_cap(cap, on) {
        return Some(r);
    }
    if let Some(r) = ctx.register_combiners_set_cap(cap, on) {
        return Some(r);
    }
    legacy_state::set_cap(ctx, cap, on)
}

/// `glIsEnabled` of a compatibility capability (`None`: not one).
pub(crate) fn is_enabled(ctx: &Context, cap: GLenum) -> Option<GlResult<bool>> {
    if let Some(r) = client_arrays::is_enabled(ctx, cap) {
        return Some(r);
    }
    if let Some(r) = evaluators::is_enabled(ctx, cap) {
        return Some(r);
    }
    if let Some(r) = ff_attrib::is_enabled(ctx, cap) {
        return Some(r);
    }
    if let Some(r) = imaging::is_enabled(ctx, cap) {
        return Some(r);
    }
    if let Some(b) = ctx.pixel_legacy_is_enabled(cap) {
        return Some(Ok(b));
    }
    if let Some(b) = ctx.sprite_is_enabled(cap) {
        return Some(Ok(b));
    }
    if let Some(b) = ctx.register_combiners_is_enabled(cap) {
        return Some(Ok(b));
    }
    legacy_state::is_enabled(ctx, cap)
}

/// `glGet*` of compatibility state (`None`: not a compatibility pname).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if let Some(r) = ff_get::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = ctx.pixel_transform_get(pname) {
        return Some(r);
    }
    if let Some(r) = display_lists::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = client_arrays::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = current_attribs::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = evaluators::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = arb_params::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = imaging::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = legacy_state::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = attrib_stacks::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = raster_pos::get_state(ctx, pname) {
        return Some(r);
    }
    if let Some(r) = select_feedback::get_state(ctx, pname) {
        return Some(r);
    }
    accum::get_state(ctx, pname)
}

/// `glGet*i_v` of compatibility state (`None`: not a compatibility pname).
pub(crate) fn get_indexed(ctx: &mut Context, pname: GLenum, index: u32) -> Option<GlResult<Values>> {
    ff_get::get_indexed(ctx, pname, index)
}
