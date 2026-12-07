//! Hint-like state of the legacy and vendor extensions: `GL_PGI_misc_hints` (`glHintPGI` and its modes), the tile of
//! `GL_QCOM_tiled_rendering`, the (empty) driver controls of `GL_QCOM_driver_control`, and the shader core counts of
//! `GL_ARM_shader_core_properties`.

use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::{GLbitfield, GLenum, GLint, GLuint};
use crate::{Context, GlError, GlResult};

/// `GL_PGI_misc_hints` targets (accepted by `glHintPGI`): the accepted modes and the initial value.
const PGI_HINTS: [(GLenum, &[GLenum], GLenum); 19] = {
    const TF: &[GLenum] = &[GL_TRUE, GL_FALSE];
    const TF_NICEST: &[GLenum] = &[GL_TRUE, GL_NICEST, GL_FALSE, GL_FASTEST, GL_DONT_CARE];
    const NATIVE_BEGIN: &[GLenum] = &[GL_POINT, GL_LINE, GL_FILL, GL_TRUE, GL_NICEST, GL_DONT_CARE, GL_FASTEST, GL_FALSE];
    const NATIVE_END: &[GLenum] = &[GL_NICEST, GL_TRUE, GL_DONT_CARE, GL_FASTEST, GL_FALSE];
    const MEMORY: &[GLenum] = &[GL_FALSE, GL_FASTEST, GL_DONT_CARE, GL_TRUE, GL_NICEST];
    const CLIP: &[GLenum] = &[GL_NICEST, GL_TRUE, GL_FALSE, GL_DONT_CARE, GL_FASTEST];
    const WIDE: &[GLenum] = &[GL_FASTEST, GL_NICEST, GL_DONT_CARE];
    const BACK: &[GLenum] = &[GL_FASTEST, GL_TRUE, GL_FALSE, GL_DONT_CARE, GL_NICEST];
    [
        (GL_PREFER_DOUBLEBUFFER_HINT_PGI, TF, GL_TRUE),
        (GL_STRICT_DEPTHFUNC_HINT_PGI, TF_NICEST, GL_TRUE),
        (GL_STRICT_LIGHTING_HINT_PGI, TF_NICEST, GL_TRUE),
        (GL_STRICT_SCISSOR_HINT_PGI, TF_NICEST, GL_TRUE),
        (GL_FULL_STIPPLE_HINT_PGI, TF_NICEST, GL_TRUE),
        (GL_NATIVE_GRAPHICS_BEGIN_HINT_PGI, NATIVE_BEGIN, GL_DONT_CARE),
        (GL_NATIVE_GRAPHICS_END_HINT_PGI, NATIVE_END, GL_DONT_CARE),
        (GL_CONSERVE_MEMORY_HINT_PGI, MEMORY, GL_FALSE),
        (GL_RECLAIM_MEMORY_HINT_PGI, MEMORY, GL_FALSE),
        (GL_ALWAYS_FAST_HINT_PGI, TF, GL_FALSE),
        (GL_ALWAYS_SOFT_HINT_PGI, TF, GL_FALSE),
        (GL_ALLOW_DRAW_OBJ_HINT_PGI, TF, GL_TRUE),
        (GL_ALLOW_DRAW_WIN_HINT_PGI, TF, GL_TRUE),
        (GL_ALLOW_DRAW_FRG_HINT_PGI, TF, GL_TRUE),
        (GL_ALLOW_DRAW_MEM_HINT_PGI, TF, GL_TRUE),
        (GL_CLIP_NEAR_HINT_PGI, CLIP, GL_TRUE),
        (GL_CLIP_FAR_HINT_PGI, CLIP, GL_TRUE),
        (GL_WIDE_LINE_HINT_PGI, WIDE, GL_DONT_CARE),
        (GL_BACK_NORMALS_HINT_PGI, BACK, GL_FALSE),
    ]
};

/// The shader cores of `GL_ARM_shader_core_properties`: one core, as the engine is one device to the application.
const SHADER_CORE_COUNT: GLuint = 1;

/// The state of this module, per context.
#[derive(Debug)]
pub(crate) struct LegacyHints {
    /// The mode of each of [`PGI_HINTS`].
    pgi: [GLenum; PGI_HINTS.len()],
    /// The active shader cores (`glMaxActiveShaderCoresARM`).
    active_cores: GLuint,
    /// The tile of `glStartTilingQCOM` (`x`, `y`, `width`, `height`), `None` outside tiling.
    tile: Option<[GLuint; 4]>,
}

impl Default for LegacyHints {
    fn default() -> Self {
        LegacyHints { pgi: PGI_HINTS.map(|h| h.2), active_cores: SHADER_CORE_COUNT, tile: None }
    }
}

impl LegacyHints {
    /// The tile of the current `glStartTilingQCOM`, if any (the clears of a tile are restricted to it).
    pub(crate) fn tile(&self) -> Option<[GLuint; 4]> {
        self.tile
    }

    /// Ends the tile (a change of the render target ends tiling).
    pub(crate) fn end_tile(&mut self) {
        self.tile = None;
    }
}

impl Context {
    /// `glHintPGI` (`GL_PGI_misc_hints`, not in OpenGL ES). `mode` is a `GLint`: a boolean or a hint mode.
    pub fn hint_pgi(&mut self, target: GLenum, mode: GLint) -> GlResult<()> {
        if self.is_es() {
            return Err(GlError::invalid_enum("glHintPGI: not in OpenGL ES"));
        }
        let Some(i) = PGI_HINTS.iter().position(|h| h.0 == target) else {
            return Err(GlError::invalid_enum("glHintPGI: invalid target"));
        };
        let m = u32::try_from(mode).ok().filter(|m| PGI_HINTS[i].1.contains(m));
        let Some(m) = m else {
            return Err(GlError::invalid_enum("glHintPGI: invalid mode"));
        };
        self.legacy_hints.pgi[i] = m;
        Ok(())
    }

    /// `glStartTilingQCOM` (OpenGL ES). The tile is recorded; the framebuffer keeps the contents of all its buffers,
    /// which the spec allows for the buffers the preserve mask lists (the others are undefined).
    pub fn start_tiling_qcom(&mut self, x: GLuint, y: GLuint, width: GLuint, height: GLuint, _preserve: GLbitfield) -> GlResult<()> {
        if !self.is_es() {
            return Err(GlError::invalid_operation("glStartTilingQCOM: OpenGL ES only"));
        }
        if self.legacy_hints.tile.is_some() {
            return Err(GlError::invalid_operation("glStartTilingQCOM: tiling is already active"));
        }
        if self.check_framebuffer_status(GL_DRAW_FRAMEBUFFER)? != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_operation("glStartTilingQCOM: the draw framebuffer is not complete"));
        }
        self.legacy_hints.tile = Some([x, y, width, height]);
        Ok(())
    }

    /// `glEndTilingQCOM` (OpenGL ES).
    pub fn end_tiling_qcom(&mut self, _preserve: GLbitfield) -> GlResult<()> {
        if !self.is_es() {
            return Err(GlError::invalid_operation("glEndTilingQCOM: OpenGL ES only"));
        }
        if self.legacy_hints.tile.take().is_none() {
            return Err(GlError::invalid_operation("glEndTilingQCOM: tiling is not active"));
        }
        Ok(())
    }

    /// `glGetDriverControlsQCOM`, `glGetDriverControlStringQCOM`, `glEnableDriverControlQCOM` and
    /// `glDisableDriverControlQCOM`: the driver exposes no controls, so no control ID is valid.
    pub fn check_driver_control(&self, cmd: &str, driver_control: GLuint) -> GlResult<()> {
        Err(GlError::invalid_value(format!("{cmd}: invalid driver control {driver_control}")))
    }

    /// `glMaxActiveShaderCoresARM` (OpenGL ES).
    pub fn max_active_shader_cores_arm(&mut self, count: GLuint) -> GlResult<()> {
        if !self.is_es() {
            return Err(GlError::invalid_operation("glMaxActiveShaderCoresARM: OpenGL ES only"));
        }
        if count == 0 || count > SHADER_CORE_COUNT {
            return Err(GlError::invalid_value("glMaxActiveShaderCoresARM: count out of range"));
        }
        self.legacy_hints.active_cores = count;
        Ok(())
    }
}

/// `glGet*` of the PGI hints, the native graphics handle and the shader core properties; `None`: not one of them.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if ctx.is_es() {
        return match pname {
            GL_SHADER_CORE_COUNT_ARM => Some(Ok(Values::new(&[Value::Int(SHADER_CORE_COUNT.into())]))),
            GL_SHADER_CORE_ACTIVE_COUNT_ARM => Some(Ok(Values::new(&[Value::Int(ctx.legacy_hints.active_cores.into())]))),
            GL_SHADER_CORE_PRESENT_MASK_ARM => Some(Ok(Values::new(&[Value::Int(1)]))),
            GL_SHADER_CORE_MAX_WARP_COUNT_ARM => Some(Ok(Values::new(&[Value::Int(1)]))),
            // (0: the rate cannot be determined.)
            GL_SHADER_CORE_PIXEL_RATE_ARM | GL_SHADER_CORE_TEXEL_RATE_ARM | GL_SHADER_CORE_FMA_RATE_ARM => Some(Ok(Values::new(&[Value::Int(0)]))),
            _ => None,
        };
    }
    // GL_NATIVE_GRAPHICS_HANDLE_PGI: 0, no direct rendering to a native API.
    if pname == GL_NATIVE_GRAPHICS_HANDLE_PGI {
        return Some(Ok(Values::new(&[Value::Int(0)])));
    }
    let i = PGI_HINTS.iter().position(|h| h.0 == pname)?;
    Some(Ok(Values::new(&[Value::Enum(ctx.legacy_hints.pgi[i])])))
}

#[cfg(test)]
mod tests {
    use crate::context::test_context_with;
    use crate::enums::*;
    use crate::query::Value;
    use crate::Profile;

    #[test]
    fn pgi_hint_modes_and_defaults() {
        let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
        assert_eq!(c.hint_pgi(GL_CONSERVE_MEMORY_HINT_PGI, GL_TRUE as i32), Ok(()));
        assert!(c.hint_pgi(GL_CONSERVE_MEMORY_HINT_PGI, 0x1234).is_err());
        assert!(c.hint_pgi(GL_WIDE_LINE_HINT_PGI, GL_TRUE as i32).is_err());
        assert!(c.hint_pgi(0x1, 0).is_err());
        assert_eq!(c.get(GL_CONSERVE_MEMORY_HINT_PGI).unwrap().as_slice(), &[Value::Enum(GL_TRUE)]);
        assert_eq!(c.get(GL_BACK_NORMALS_HINT_PGI).unwrap().as_slice(), &[Value::Enum(GL_FALSE)]);
    }
}
