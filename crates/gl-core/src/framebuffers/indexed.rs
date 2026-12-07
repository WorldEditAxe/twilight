//! Framebuffer-write state that is not part of the phase-4 `state` modules: INTEL_blackhole_render (a capability
//! of `state`, read here for clears and blits) and the compatibility profile's color clamps. Per-draw-buffer color
//! masks, the stencil faces, per-index enables, scissor boxes and the integer clear color moved to
//! `state::{fragment_ops, enables, viewport}` when the draw-path state was ported.

use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::*;
use crate::{Context, GlResult};

/// `GL_MAX_VIEWPORTS`: scissor boxes and tests per viewport index.
pub const MAX_VIEWPORTS: usize = crate::state::MAX_VIEWPORTS;

/// The compatibility profile's color clamps, held by [`crate::state::State`].
#[derive(Clone, Debug)]
pub(crate) struct FbOps {
    /// `GL_CLAMP_VERTEX_COLOR` / `GL_CLAMP_FRAGMENT_COLOR` (compatibility profile).
    pub clamp_vertex: GLenum,
    pub clamp_fragment: GLenum,
}

impl Default for FbOps {
    fn default() -> Self {
        FbOps { clamp_vertex: GL_TRUE as GLenum, clamp_fragment: GL_FIXED_ONLY }
    }
}

impl Context {
    /// INTEL_blackhole_render: clears, blits and draws do nothing while it is enabled.
    pub(crate) fn blackhole(&self) -> bool {
        self.state.enabled(GL_BLACKHOLE_RENDER_INTEL) == Some(true)
    }

    /// `glClampColor` of the compatibility profile's vertex and fragment color clamps.
    pub(crate) fn set_clamp_color(&mut self, target: GLenum, clamp: GLenum) {
        if target == GL_CLAMP_VERTEX_COLOR {
            self.state.fbops.clamp_vertex = clamp;
        } else {
            self.state.fbops.clamp_fragment = clamp;
        }
    }
}

/// `glGet*` of this module's state; `None`: not one of its pnames.
pub(crate) fn get_state(ctx: &Context, pname: GLenum) -> Option<GlResult<Values>> {
    let o = &ctx.state.fbops;
    match pname {
        GL_CLAMP_VERTEX_COLOR if ctx.is_compat() => Some(Ok(Values::new(&[Value::Enum(o.clamp_vertex)]))),
        GL_CLAMP_FRAGMENT_COLOR if ctx.is_compat() => Some(Ok(Values::new(&[Value::Enum(o.clamp_fragment)]))),
        _ => None,
    }
}
