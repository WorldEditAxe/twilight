//! Compatibility profile capabilities, `glPolygonMode` per face and the legacy `glGet` values (the
//! `legacyParameter` of `src/gl/compat/legacy-textures.ts`, `LEGACY_CAPS` of `src/gl/compat/shared.ts`, `glEnable` /
//! `glIsEnabled` / `glPolygonMode` of `src/gl/context-legacy.ts`). The legacy hints live with the core hints
//! (`state.rs`); the bit depths of the framebuffer, `GL_INDEX_MODE` & co. are answered by `framebuffers` / `limits`.

use crate::enums::*;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Capabilities of the compatibility profile handled here (TS `LEGACY_CAPS`).
const LEGACY_CAPS: [GLenum; 4] = [GL_LINE_STIPPLE, GL_POLYGON_STIPPLE, GL_POINT_SMOOTH, GL_INDEX_LOGIC_OP];

/// `GL_MAX_NAME_STACK_DEPTH`.
pub const MAX_NAME_STACK_DEPTH: u32 = 64;

/// NV_fill_rectangle.
const FILL_RECTANGLE_NV: GLenum = 0x933C;

/// Capabilities and polygon modes.
#[derive(Clone, Debug)]
pub(crate) struct LegacyState {
    caps: [bool; 4],
    /// `glPolygonMode` per face (front, back).
    polygon_modes: [GLenum; 2],
    /// A zeroed storage buffer standing for a disabled edge flag array with a FALSE current edge flag in the GPU
    /// decomposition of polygons (`Context::legacy_edge_flag_source`: read at offset 0 with stride 0, every vertex
    /// takes the flag FALSE). Made on the first draw that needs it, never written.
    pub(crate) edge_flag_false: Option<gpu::BufferId>,
}

impl Default for LegacyState {
    fn default() -> Self {
        LegacyState { caps: [false; 4], polygon_modes: [GL_FILL; 2], edge_flag_false: None }
    }
}

fn cap_index(cap: GLenum) -> Option<usize> {
    LEGACY_CAPS.iter().position(|&c| c == cap)
}

/// `glEnable` / `glDisable` of a legacy capability (`None`: not one, or not a compatibility context).
pub(crate) fn set_cap(ctx: &mut Context, cap: GLenum, on: bool) -> Option<GlResult<()>> {
    let i = cap_index(cap).filter(|_| ctx.is_compat())?;
    ctx.compat.legacy.caps[i] = on;
    Some(Ok(()))
}

/// `glIsEnabled` of a legacy capability.
pub(crate) fn is_enabled(ctx: &Context, cap: GLenum) -> Option<GlResult<bool>> {
    let i = cap_index(cap).filter(|_| ctx.is_compat())?;
    Some(Ok(ctx.compat.legacy.caps[i]))
}

/// `glGet*` of the legacy state of the pixel, stipple, polygon and capability groups (the compatibility
/// `getParameter` of the TS: `None` outside the compatibility profile or for other pnames).
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let one = |v: Value| Some(Ok(Values::new(&[v])));
    if let Some(v) = ctx.pixel_state_value(pname).or_else(|| ctx.stipple_value(pname)) {
        return one(v);
    }
    if let Some(i) = cap_index(pname) {
        return one(Value::Bool(ctx.compat.legacy.caps[i]));
    }
    match pname {
        GL_POLYGON_MODE => {
            let m = ctx.compat.legacy.polygon_modes;
            Some(Ok(Values::new(&[Value::Enum(m[0]), Value::Enum(m[1])])))
        }
        GL_MAX_NAME_STACK_DEPTH => one(Value::Int(i64::from(MAX_NAME_STACK_DEPTH))),
        _ => None,
    }
}

impl Context {
    /// `glPolygonMode` of the compatibility profile: front and back may differ (called by `state/raster.rs`).
    pub(crate) fn compat_polygon_mode(&mut self, face: GLenum, mode: GLenum) -> GlResult<()> {
        if !matches!(face, GL_FRONT | GL_BACK | GL_FRONT_AND_BACK) {
            return Err(GlError::invalid_enum("glPolygonMode: invalid face"));
        }
        if !matches!(mode, GL_POINT | GL_LINE | GL_FILL | FILL_RECTANGLE_NV) {
            return Err(GlError::invalid_enum("glPolygonMode: invalid mode"));
        }
        let m = &mut self.compat.legacy.polygon_modes;
        if face != GL_BACK {
            m[0] = mode;
        }
        if face != GL_FRONT {
            m[1] = mode;
        }
        // The core draw path renders both faces with `raster.polygon_mode`; differing modes split draws.
        self.state.raster.polygon_mode = m[0];
        Ok(())
    }

    /// The polygon modes of the front and back faces (compatibility profile; core / ES contexts: the one mode twice).
    #[allow(dead_code)]
    pub(crate) fn polygon_modes(&self) -> [GLenum; 2] {
        if self.is_compat() {
            self.compat.legacy.polygon_modes
        } else {
            [self.state.raster.polygon_mode; 2]
        }
    }

    /// Restores the polygon modes (attribute stack pop, `GL_POLYGON_BIT`).
    pub(crate) fn set_polygon_modes(&mut self, modes: [GLenum; 2]) {
        self.compat.legacy.polygon_modes = modes;
        self.state.raster.polygon_mode = modes[0];
    }
}

/// `glPushAttrib` bits of the groups saved here (`GL_*_BIT`).
pub mod attrib_bits {
    pub const POINT: u32 = 0x2;
    pub const LINE: u32 = 0x4;
    pub const POLYGON: u32 = 0x8;
    pub const POLYGON_STIPPLE: u32 = 0x10;
    pub const PIXEL_MODE: u32 = 0x20;
    pub const ENABLE: u32 = 0x2000;
    pub const COLOR_BUFFER: u32 = 0x4000;
}

/// The state of this module's `glPushAttrib` groups (TS `legacyAttribGroups` and the `enableSaver`s of
/// `registerCoreAttribGroups`), restored by [`Context::restore_legacy_attrib`].
#[derive(Clone, Debug, Default)]
pub struct LegacyAttribSnapshot {
    pixel: Option<super::pixel_transfer::PixelState>,
    index: Option<(f64, u32)>,
    line: Option<(i32, u16)>,
    polygon_modes: Option<[GLenum; 2]>,
    polygon_stipple: Option<Vec<u8>>,
    /// The legacy capabilities of the saved groups (`None`: not saved).
    caps: [Option<bool>; 4],
}

impl Context {
    /// Saves the groups of `mask` (`GL_PIXEL_MODE_BIT`: zoom, transfer, maps; `GL_COLOR_BUFFER_BIT`: clear index,
    /// index mask, `GL_INDEX_LOGIC_OP`; `GL_LINE_BIT`: line stipple, `GL_LINE_STIPPLE`; `GL_POLYGON_BIT`: polygon
    /// modes, `GL_POLYGON_STIPPLE`; `GL_POLYGON_STIPPLE_BIT`: the pattern; `GL_POINT_BIT`: `GL_POINT_SMOOTH`;
    /// `GL_ENABLE_BIT`: all four capabilities).
    pub fn save_legacy_attrib(&self, mask: u32) -> LegacyAttribSnapshot {
        use attrib_bits::*;
        let mut s = LegacyAttribSnapshot::default();
        if mask & PIXEL_MODE != 0 {
            s.pixel = Some(self.compat.pixel.clone());
        }
        if mask & COLOR_BUFFER != 0 {
            s.index = Some((self.compat.stipple.clear_index, self.compat.stipple.index_mask));
        }
        if mask & LINE != 0 {
            s.line = Some((self.compat.stipple.line_factor, self.compat.stipple.line_pattern));
        }
        if mask & POLYGON != 0 {
            s.polygon_modes = Some(self.compat.legacy.polygon_modes);
        }
        if mask & POLYGON_STIPPLE != 0 {
            s.polygon_stipple = Some(self.compat.stipple.polygon.clone());
        }
        // (LEGACY_CAPS order: LINE_STIPPLE, POLYGON_STIPPLE, POINT_SMOOTH, INDEX_LOGIC_OP.)
        let c = self.compat.legacy.caps;
        let all = mask & ENABLE != 0;
        // (GL_POLYGON_STIPPLE is the enable of both the polygon and the polygon stipple groups.)
        let want = [
            mask & LINE != 0 || all,
            mask & POLYGON != 0 || mask & POLYGON_STIPPLE != 0 || all,
            mask & POINT != 0 || all,
            mask & COLOR_BUFFER != 0 || all,
        ];
        for i in 0..4 {
            if want[i] {
                s.caps[i] = Some(c[i]);
            }
        }
        s
    }

    /// Restores a snapshot of [`Context::save_legacy_attrib`] (`glPopAttrib`).
    pub fn restore_legacy_attrib(&mut self, s: LegacyAttribSnapshot) {
        if let Some(p) = s.pixel {
            self.compat.pixel = p;
        }
        if let Some((c, m)) = s.index {
            self.compat.stipple.clear_index = c;
            self.compat.stipple.index_mask = m;
        }
        if let Some((f, p)) = s.line {
            self.compat.stipple.line_factor = f;
            self.compat.stipple.line_pattern = p;
        }
        if let Some(m) = s.polygon_modes {
            self.set_polygon_modes(m);
        }
        if let Some(p) = s.polygon_stipple {
            self.compat.stipple.polygon = p;
        }
        for (i, c) in s.caps.iter().enumerate() {
            if let Some(on) = c {
                self.compat.legacy.caps[i] = *on;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};
    use crate::Profile;

    fn compat() -> Context {
        test_context_with(|a| a.profile = Profile::Compatibility).0
    }

    fn enums(v: &Values) -> Vec<Value> {
        v.as_slice().to_vec()
    }

    #[test]
    fn caps_are_compat_only() {
        let (mut core, _) = test_context();
        assert_eq!(core.enable(GL_LINE_STIPPLE).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(core.is_enabled(GL_POLYGON_STIPPLE).unwrap_err().code, GL_INVALID_ENUM);
        let mut c = compat();
        for cap in LEGACY_CAPS {
            assert_eq!(c.is_enabled(cap), Ok(false));
            c.enable(cap).unwrap();
            assert_eq!(c.is_enabled(cap), Ok(true));
            assert_eq!(c.get(cap).unwrap().as_slice(), &[Value::Bool(true)]);
            c.disable(cap).unwrap();
            assert_eq!(c.is_enabled(cap), Ok(false));
        }
    }

    #[test]
    fn polygon_mode_per_face() {
        let mut c = compat();
        assert_eq!(enums(&c.get(GL_POLYGON_MODE).unwrap()), vec![Value::Enum(GL_FILL), Value::Enum(GL_FILL)]);
        c.polygon_mode(GL_FRONT, GL_LINE).unwrap();
        assert_eq!(enums(&c.get(GL_POLYGON_MODE).unwrap()), vec![Value::Enum(GL_LINE), Value::Enum(GL_FILL)]);
        assert_eq!(c.polygon_modes(), [GL_LINE, GL_FILL]);
        c.polygon_mode(GL_BACK, GL_POINT).unwrap();
        assert_eq!(c.polygon_modes(), [GL_LINE, GL_POINT]);
        c.polygon_mode(GL_FRONT_AND_BACK, GL_FILL).unwrap();
        assert_eq!(c.polygon_modes(), [GL_FILL, GL_FILL]);
        assert_eq!(c.polygon_mode(0x1234, GL_FILL).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.polygon_mode(GL_FRONT, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
        // Core: GL_FRONT_AND_BACK only.
        let (mut core, _) = test_context();
        assert_eq!(core.polygon_mode(GL_FRONT, GL_LINE).unwrap_err().code, GL_INVALID_ENUM);
        core.polygon_mode(GL_FRONT_AND_BACK, GL_LINE).unwrap();
        assert_eq!(core.polygon_modes(), [GL_LINE, GL_LINE]);
    }

    #[test]
    fn attrib_snapshot_restores_the_groups() {
        use super::attrib_bits::*;
        let mut c = compat();
        let snap = c.save_legacy_attrib(COLOR_BUFFER | LINE | POLYGON | PIXEL_MODE | POLYGON_STIPPLE | ENABLE);
        c.clear_index(5.5).unwrap();
        c.index_mask(0xf0).unwrap();
        c.enable(GL_INDEX_LOGIC_OP).unwrap();
        c.enable(GL_LINE_STIPPLE).unwrap();
        c.line_stipple(7, 3).unwrap();
        c.polygon_mode(GL_FRONT, GL_LINE).unwrap();
        c.pixel_transfer(GL_RED_SCALE, 3.0).unwrap();
        c.pixel_zoom(2.0, 2.0).unwrap();
        c.restore_legacy_attrib(snap);
        assert_eq!(c.get(GL_INDEX_CLEAR_VALUE).unwrap().as_slice(), &[Value::Float(0.0)]);
        assert_eq!(c.get(GL_INDEX_WRITEMASK).unwrap().as_slice(), &[Value::Int(-1)]);
        assert_eq!(c.is_enabled(GL_INDEX_LOGIC_OP), Ok(false));
        assert_eq!(c.is_enabled(GL_LINE_STIPPLE), Ok(false));
        assert_eq!(c.get(GL_LINE_STIPPLE_REPEAT).unwrap().as_slice(), &[Value::Int(1)]);
        assert_eq!(c.polygon_modes(), [GL_FILL, GL_FILL]);
        assert_eq!(c.get(GL_RED_SCALE).unwrap().as_slice(), &[Value::Float(1.0)]);
        assert_eq!(c.get(GL_ZOOM_X).unwrap().as_slice(), &[Value::Float(1.0)]);
        // Groups not in the mask stay as they are.
        let snap = c.save_legacy_attrib(POLYGON);
        c.clear_index(2.0).unwrap();
        c.restore_legacy_attrib(snap);
        assert_eq!(c.get(GL_INDEX_CLEAR_VALUE).unwrap().as_slice(), &[Value::Float(2.0)]);
    }

    #[test]
    fn legacy_parameters() {
        let mut c = compat();
        assert_eq!(c.get(GL_MAX_NAME_STACK_DEPTH).unwrap().as_slice(), &[Value::Int(64)]);
        assert_eq!(c.get(GL_MAX_PIXEL_MAP_TABLE).unwrap().as_slice(), &[Value::Int(256)]);
        assert_eq!(c.get(GL_ZOOM_Y).unwrap().as_slice(), &[Value::Float(1.0)]);
        assert_eq!(c.get(GL_LINE_STIPPLE_REPEAT).unwrap().as_slice(), &[Value::Int(1)]);
        assert_eq!(c.get(GL_PIXEL_MAP_S_TO_S_SIZE).unwrap().as_slice(), &[Value::Int(1)]);
        let (mut core, _) = test_context();
        assert_eq!(core.get(GL_MAX_NAME_STACK_DEPTH).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(core.get(GL_ZOOM_X).unwrap_err().code, GL_INVALID_ENUM);
    }
}
