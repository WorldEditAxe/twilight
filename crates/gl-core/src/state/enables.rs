//! Capability enables: `glEnable` / `glDisable` / `glIsEnabled` and the indexed forms. Port of
//! `src/gl/state/enables.ts` (capability sets of `src/gl/context-draw.ts`).

use super::{CAPS, MAX_DRAW_BUFFERS};
use crate::context::Profile;
use crate::enums::*;
use crate::types::*;
use crate::{Context, GlError, GlResult};

/// Capabilities of OpenGL ES 3.2 and of the ES extensions advertised (clip distances, sRGB writes) (TS `ES_CAPS`).
const ES_CAPS: [GLenum; 25] = [
    GL_BLEND,
    GL_CULL_FACE,
    GL_DEPTH_TEST,
    GL_STENCIL_TEST,
    GL_SCISSOR_TEST,
    GL_DITHER,
    GL_POLYGON_OFFSET_FILL,
    GL_SAMPLE_ALPHA_TO_COVERAGE,
    GL_SAMPLE_COVERAGE,
    GL_SAMPLE_MASK,
    GL_SAMPLE_SHADING,
    GL_RASTERIZER_DISCARD,
    GL_PRIMITIVE_RESTART_FIXED_INDEX,
    GL_DEBUG_OUTPUT,
    GL_DEBUG_OUTPUT_SYNCHRONOUS,
    GL_FRAMEBUFFER_SRGB,
    GL_CLIP_DISTANCE0,
    GL_CLIP_DISTANCE0 + 1,
    GL_CLIP_DISTANCE0 + 2,
    GL_CLIP_DISTANCE0 + 3,
    GL_CLIP_DISTANCE0 + 4,
    GL_CLIP_DISTANCE0 + 5,
    GL_CLIP_DISTANCE0 + 6,
    GL_CLIP_DISTANCE0 + 7,
    GL_BLEND_ADVANCED_COHERENT_KHR,
];

/// Capabilities of desktop-only vendor extensions (EXT_depth_bounds_test, AMD_depth_clamp_separate,
/// INTEL_blackhole_render) (TS `DESKTOP_CAPS`).
const DESKTOP_CAPS: [GLenum; 5] =
    [GL_DEPTH_BOUNDS_TEST_EXT, GL_DEPTH_CLAMP_NEAR_AMD, GL_DEPTH_CLAMP_FAR_AMD, GL_BLACKHOLE_RENDER_INTEL, GL_STENCIL_TEST_TWO_SIDE_EXT];

/// Enables that are texture unit state (`glEnablei` of the compatibility profile with these selects the unit:
/// EXT_direct_state_access `glEnableIndexedEXT`).
fn texture_unit_cap(cap: GLenum) -> bool {
    matches!(
        cap,
        GL_TEXTURE_1D | GL_TEXTURE_2D | GL_TEXTURE_3D | GL_TEXTURE_CUBE_MAP | GL_TEXTURE_RECTANGLE | GL_TEXTURE_GEN_S | GL_TEXTURE_GEN_T | GL_TEXTURE_GEN_R | GL_TEXTURE_GEN_Q
    )
}

impl Context {
    /// Whether `cap` is a capability of this context's API (TS `capOk`).
    pub(crate) fn cap_ok(&self, cap: GLenum) -> bool {
        if self.is_native_es() {
            ES_CAPS.contains(&cap)
        } else {
            self.valid_cap(cap)
        }
    }

    /// TS `validCap`: a desktop capability.
    pub(crate) fn valid_cap(&self, cap: GLenum) -> bool {
        // (The compatibility profile's fixed-function capabilities (GL_LIGHTING, GL_TEXTURE_2D, ...) are answered by
        // `compat::{set_cap, is_enabled}` before this.)
        CAPS.contains(&cap) && !(self.attribs.profile == Profile::Es && DESKTOP_CAPS.contains(&cap))
    }

    /// Whether the scissor test applies to the viewport being drawn (TS `scissorTestOn`).
    #[allow(dead_code)] // (the draw path)
    pub(crate) fn scissor_test_on(&self) -> bool {
        match self.state.vp.scissor_viewport {
            None => self.state.enabled(GL_SCISSOR_TEST) == Some(true),
            Some(v) => self.state.vp.scissor_tests[v],
        }
    }

    /// AMD_depth_clamp_separate: GL_DEPTH_CLAMP sets both planes' clamping and reads as either.
    fn sync_depth_clamp(&mut self, cap: GLenum, on: bool) {
        let s = &mut self.state;
        if cap == GL_DEPTH_CLAMP {
            s.set_cap(GL_DEPTH_CLAMP_NEAR_AMD, on);
            s.set_cap(GL_DEPTH_CLAMP_FAR_AMD, on);
        } else if cap == GL_DEPTH_CLAMP_NEAR_AMD || cap == GL_DEPTH_CLAMP_FAR_AMD {
            let either = s.enabled(GL_DEPTH_CLAMP_NEAR_AMD) == Some(true) || s.enabled(GL_DEPTH_CLAMP_FAR_AMD) == Some(true);
            s.set_cap(GL_DEPTH_CLAMP, either);
        }
    }

    /// `glEnable`.
    pub fn enable(&mut self, cap: GLenum) -> GlResult<()> {
        self.set_enable(cap, true, "glEnable")
    }

    /// `glDisable`.
    pub fn disable(&mut self, cap: GLenum) -> GlResult<()> {
        self.set_enable(cap, false, "glDisable")
    }

    fn set_enable(&mut self, cap: GLenum, on: bool, cmd: &str) -> GlResult<()> {
        if let Some(r) = crate::compat::set_cap(self, cap, on) {
            // (Kept outside `State`, so outside the fingerprint the draw templates are keyed with.)
            crate::planlog::internal_move("compatibility capability");
            self.move_template_gen();
            return r;
        }
        if !self.cap_ok(cap) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid capability 0x{cap:x}")));
        }
        self.state.set_cap(cap, on);
        self.sync_depth_clamp(cap, on);
        if cap == GL_SCISSOR_TEST {
            self.state.vp.scissor_tests = [on; super::MAX_VIEWPORTS];
        }
        if cap == GL_BLEND {
            for b in &mut self.state.frag.blend {
                b.enabled = on;
            }
        }
        // (GL_DEPTH_CLAMP without the WebGPU depth-clip-control feature: the TS warns; clamping is then emulated or
        // ignored by the draw path.)
        Ok(())
    }

    /// `glIsEnabled`.
    pub fn is_enabled(&self, cap: GLenum) -> GlResult<bool> {
        if let Some(r) = crate::compat::is_enabled(self, cap) {
            return r;
        }
        if let Some(on) = self.legacy_array_enabled(cap) {
            return Ok(on);
        }
        if cap == GL_BLEND {
            return Ok(self.state.frag.blend[0].enabled);
        }
        if !self.cap_ok(cap) {
            return Err(GlError::invalid_enum("glIsEnabled: invalid capability"));
        }
        Ok(self.state.enabled(cap) == Some(true))
    }

    /// `glEnablei` / `glDisablei`.
    pub fn enable_indexed(&mut self, cap: GLenum, index: GLuint, on: bool) -> GlResult<()> {
        let cmd = if on { "glEnablei" } else { "glDisablei" };
        if self.is_compat() && texture_unit_cap(cap) {
            return self.with_active_unit(cmd, GL_TEXTURE0.wrapping_add(index), |c| if on { c.enable(cap) } else { c.disable(cap) });
        }
        if cap == GL_BLEND {
            let Some(b) = self.state.frag.blend.get_mut(index as usize) else {
                return Err(GlError::invalid_value(format!("{cmd}: invalid index")));
            };
            b.enabled = on;
            return Ok(());
        }
        if cap == GL_SCISSOR_TEST {
            return self.set_scissor_test(index, on, cmd);
        }
        Err(GlError::invalid_enum(format!("{cmd}: invalid capability")))
    }

    /// `glIsEnabledi`.
    pub fn is_enabled_indexed(&mut self, cap: GLenum, index: GLuint) -> GlResult<bool> {
        if self.is_compat() && texture_unit_cap(cap) {
            return self.with_active_unit("glIsEnabledi", GL_TEXTURE0.wrapping_add(index), |c| c.is_enabled(cap));
        }
        let i = index as usize;
        if cap == GL_BLEND {
            if i >= MAX_DRAW_BUFFERS {
                return Err(GlError::invalid_value("glIsEnabledi: invalid index"));
            }
            return Ok(self.state.frag.blend[i].enabled);
        }
        if cap == GL_SCISSOR_TEST {
            return self.state.vp.scissor_tests.get(i).copied().ok_or_else(|| GlError::invalid_value("glIsEnabledi: invalid index"));
        }
        Err(GlError::invalid_enum("glIsEnabledi: invalid capability"))
    }

    fn set_scissor_test(&mut self, index: GLuint, on: bool, cmd: &str) -> GlResult<()> {
        let i = index as usize;
        let Some(t) = self.state.vp.scissor_tests.get_mut(i) else {
            return Err(GlError::invalid_value(format!("{cmd}: invalid index")));
        };
        *t = on;
        if i == 0 {
            self.state.set_cap(GL_SCISSOR_TEST, on);
        }
        Ok(())
    }
}
