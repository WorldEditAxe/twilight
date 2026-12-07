//! Polygon modes of the triangles a geometry or tessellation stage outputs (GL 4.6 14.6: polygon rasterization, its
//! culling, polygon modes and polygon offset apply to every polygon that reaches the rasterizer, after those stages).
//!
//! The output triangles of one draw are rasterized in groups of faces that share a polygon mode ([`polygon_groups`],
//! the split `legacy_draw_polygons` makes for plain draws): filled faces keep the GPU's culling of the other face;
//! faces drawn as lines / points are drawn from the stage's records by a pulled vertex stage that converts each
//! triangle into its edges / corners after testing its facing in window space (`PullConfig::face_filter`: culling
//! before the polygon mode), with flat varyings and gl_PrimitiveID of the triangle and the depth slope of the triangle
//! for the polygon offset (`PullConfig::polygon_slope`) and its facing for gl_FrontFacing (`PullConfig::polygon_facing`,
//! where the fragment stage reads it: both faces of one mode stay in one group, drawn in primitive order). Every edge of
//! an output triangle is a boundary edge (edge flags do not reach these stages). The stage itself runs once: only its
//! rasterization is repeated per group.

use gl_shader::pulling::FaceFilter;

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlResult};

/// One rasterization of the output triangles: the polygon mode, and the faces it draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PolygonGroup {
    pub mode: GLenum,
    pub front: bool,
    pub back: bool,
}

fn filled(m: GLenum) -> bool {
    m == GL_FILL || m == GL_FILL_RECTANGLE_NV
}

/// The groups of output triangles of the polygon modes `modes` (front, back) with the culled face `cull` (`None`:
/// culling disabled). Faces drawn as lines / points keep their facing through the varying of the stage drawing them
/// (`PullConfig::polygon_facing`), so both faces of one mode share a group. `None`: both faces filled and something
/// drawn, the plain draw is exact (the pipeline culls). An empty list: every face is culled.
pub(crate) fn polygon_groups(modes: [GLenum; 2], cull: Option<GLenum>) -> Option<Vec<PolygonGroup>> {
    if cull == Some(GL_FRONT_AND_BACK) {
        return Some(Vec::new());
    }
    let [fm, bm] = modes;
    if filled(fm) && filled(bm) {
        return None;
    }
    let front_drawn = cull.is_none_or(|c| c == GL_BACK);
    let back_drawn = cull.is_none_or(|c| c == GL_FRONT);
    let mut groups: Vec<PolygonGroup> = Vec::new();
    if front_drawn {
        groups.push(PolygonGroup { mode: fm, front: true, back: false });
    }
    if back_drawn {
        match groups.iter_mut().find(|g| g.mode == bm) {
            Some(same) => same.back = true,
            _ => groups.push(PolygonGroup { mode: bm, front: false, back: true }),
        }
    }
    Some(groups)
}

impl Context {
    /// [`polygon_groups`] of the current state (compatibility profile: the modes of both faces; core: the one mode).
    pub(crate) fn output_polygon_groups(&self) -> Option<Vec<PolygonGroup>> {
        let cull = (self.state.enabled(GL_CULL_FACE) == Some(true)).then_some(self.state.raster.cull_face);
        polygon_groups(self.polygon_modes(), cull)
    }

    /// Whether counter-clockwise polygons are front-facing in the window coordinates GL decides facing in (GL 4.6
    /// 14.6.1): GL_FRONT_FACE, reversed by a GL_UPPER_LEFT clip origin (which flips y, GL 4.6 13.8.1: the window's y runs
    /// against the clip coordinates' y). For the facing a pulled vertex stage finds from clip positions (face filters,
    /// `PullConfig::polygon_facing`).
    pub(crate) fn front_ccw(&self) -> bool {
        (self.state.raster.front_face == GL_CCW) != (self.state.raster.clip_origin == GL_UPPER_LEFT)
    }

    /// Runs `f` (the rasterization of the output triangles) with the state of group `g`: its polygon mode; for filled
    /// faces, the GPU culling of the other face; for faces drawn as lines / points, no GPU culling but the compatibility
    /// rasterization of that mode with the face filter, and the slope part of the polygon offset passed by the stage
    /// drawing the records (which passes the facing too, `PullConfig::polygon_facing`). The state is restored after.
    pub(crate) fn with_polygon_group<R>(&mut self, g: PolygonGroup, f: impl FnOnce(&mut Self) -> GlResult<R>) -> GlResult<R> {
        let saved_mode = self.state.raster.polygon_mode;
        let saved_cull = self.state.enabled(GL_CULL_FACE) == Some(true);
        let saved_cull_face = self.state.raster.cull_face;
        let saved_raster = self.draw.legacy_raster.clone();
        let saved_slope = self.draw.output_polygon_slope;
        let saved_po = self.draw.po_slope_location;
        let fill = filled(g.mode);
        let mut raster = self.raster_for(if fill { GL_FILL } else { g.mode }, true);
        if fill {
            self.state.raster.polygon_mode = GL_FILL;
            if g.front && g.back {
                self.state.set_cap(GL_CULL_FACE, false);
            } else {
                self.state.set_cap(GL_CULL_FACE, true);
                self.state.raster.cull_face = if g.front { GL_BACK } else { GL_FRONT };
            }
            self.draw.output_polygon_slope = false;
        } else {
            self.state.raster.polygon_mode = g.mode;
            self.state.set_cap(GL_CULL_FACE, false);
            if !(g.front && g.back) {
                raster.face_filter = Some(FaceFilter { front: g.front, back: g.back, ccw: false });
            }
            let slope = self.polygon_slope_wanted();
            self.draw.output_polygon_slope = slope;
            // (Without a fragment shader, the polygon offset stage reads the slope at location 0: `varying_extras`.)
            self.draw.po_slope_location = slope.then_some(0);
        }
        self.draw.legacy_raster = Some(raster);
        let r = f(self);
        self.state.raster.polygon_mode = saved_mode;
        self.state.set_cap(GL_CULL_FACE, saved_cull);
        self.state.raster.cull_face = saved_cull_face;
        self.draw.legacy_raster = saved_raster;
        self.draw.output_polygon_slope = saved_slope;
        self.draw.po_slope_location = saved_po;
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g(mode: GLenum, front: bool, back: bool) -> PolygonGroup {
        PolygonGroup { mode, front, back }
    }

    #[test]
    fn filled_faces_keep_the_plain_draw() {
        assert_eq!(polygon_groups([GL_FILL, GL_FILL], None), None);
        assert_eq!(polygon_groups([GL_FILL, GL_FILL], Some(GL_BACK)), None);
        assert_eq!(polygon_groups([GL_FILL_RECTANGLE_NV, GL_FILL_RECTANGLE_NV], None), None);
        // (Every face culled: nothing drawn, whatever the modes.)
        assert_eq!(polygon_groups([GL_FILL, GL_FILL], Some(GL_FRONT_AND_BACK)), Some(Vec::new()));
        assert_eq!(polygon_groups([GL_LINE, GL_POINT], Some(GL_FRONT_AND_BACK)), Some(Vec::new()));
    }

    #[test]
    fn line_and_point_modes_split_by_face() {
        // One mode for both faces: one group (the facing reaches gl_FrontFacing through a varying, in primitive order).
        assert_eq!(polygon_groups([GL_LINE, GL_LINE], None), Some(vec![g(GL_LINE, true, true)]));
        // Culling before the polygon mode.
        assert_eq!(polygon_groups([GL_LINE, GL_LINE], Some(GL_BACK)), Some(vec![g(GL_LINE, true, false)]));
        assert_eq!(polygon_groups([GL_POINT, GL_POINT], Some(GL_FRONT)), Some(vec![g(GL_POINT, false, true)]));
        // Different modes per face (compatibility profile).
        assert_eq!(polygon_groups([GL_FILL, GL_LINE], None), Some(vec![g(GL_FILL, true, false), g(GL_LINE, false, true)]));
        assert_eq!(polygon_groups([GL_POINT, GL_FILL], Some(GL_FRONT)), Some(vec![g(GL_FILL, false, true)]));
        assert_eq!(polygon_groups([GL_POINT, GL_LINE], Some(GL_BACK)), Some(vec![g(GL_POINT, true, false)]));
    }
}
