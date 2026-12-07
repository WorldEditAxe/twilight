//! GL_SGIX_polynomial_ffd: the geometry deformation of the fixed-function vertex stage. A deformation map is a
//! trivariate Bernstein polynomial over a domain box (`glDeformationMap3{d,f}SGIX`); while its mask bit is enabled
//! (`glDeformSGIX`) the vertex positions are replaced by the map of their coordinates before the model-view
//! transform, and the normals by the inverse transpose of the map's Jacobian (`ff/uniforms` is not involved: the
//! vertex shader evaluates the map from the uniforms written by `compat/ff_programs.rs`).
//!
//! The texture deformation (`TEXTURE_DEFORMATION_BIT_SGIX`) maps the (s, t, r) texture coordinates of every unit by the
//! texture map in the same way (the `_ff_tffd_*` uniforms and `_tffd_eval` of the vertex shader), before texture
//! coordinate generation and the texture matrix.

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_MAX_DEFORMATION_ORDER_SGIX`: the largest product of the three orders of a map.
pub const MAX_DEFORMATION_ORDER: usize = 64;
/// `GL_TEXTURE_DEFORMATION_BIT_SGIX`.
pub const TEXTURE_DEFORMATION_BIT: u32 = 0x1;
/// `GL_GEOMETRY_DEFORMATION_BIT_SGIX`.
pub const GEOMETRY_DEFORMATION_BIT: u32 = 0x2;

/// One deformation map: the orders, the domain of (u, v, w) and the control points R(i, j, k) at index
/// `(i * order_v + j) * order_w + k`.
#[derive(Clone, Debug, PartialEq)]
pub struct DeformMap {
    pub order: [usize; 3],
    pub domain: [[f64; 2]; 3],
    pub points: Vec<[f64; 3]>,
}

impl DeformMap {
    /// The identity map: order 2 in each direction over [0, 1]^3, control points at the corners of the unit cube.
    pub fn identity() -> DeformMap {
        let mut points = Vec::with_capacity(8);
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    points.push([i as f64, j as f64, k as f64]);
                }
            }
        }
        DeformMap { order: [2; 3], domain: [[0.0, 1.0]; 3], points }
    }
}

/// The polynomial deformation state of a context.
#[derive(Clone, Debug, PartialEq)]
pub struct FfdState {
    /// `glDeformSGIX` mask: the enabled deformations.
    pub mask: u32,
    pub geometry: DeformMap,
    pub texture: DeformMap,
}

impl Default for FfdState {
    fn default() -> Self {
        FfdState { mask: 0, geometry: DeformMap::identity(), texture: DeformMap::identity() }
    }
}

impl Context {
    /// `glDeformationMap3{d,f}SGIX`: the map of `target` from the control points at `points`. `strides` and `orders`
    /// are the registry's values (strides in values of the points' type); `points` holds every value the map reads.
    #[allow(clippy::too_many_arguments)]
    pub fn deformation_map3(&mut self, target: GLenum, u: [f64; 2], ustride: i32, uorder: i32, v: [f64; 2], vstride: i32, vorder: i32, w: [f64; 2], wstride: i32, worder: i32, points: &[f64]) -> GlResult<()> {
        const CMD: &str = "glDeformationMap3SGIX";
        self.compat_only(CMD)?;
        if target != GL_GEOMETRY_DEFORMATION_SGIX && target != GL_TEXTURE_DEFORMATION_SGIX {
            return Err(GlError::invalid_enum(format!("{CMD}: target is neither geometry nor texture deformation")));
        }
        let orders = [uorder, vorder, worder];
        let strides = [ustride, vstride, wstride];
        if orders.iter().any(|&o| o < 1) {
            return Err(GlError::invalid_value(format!("{CMD}: an order is below 1")));
        }
        if strides.iter().any(|&s| s < 3) {
            return Err(GlError::invalid_value(format!("{CMD}: a stride is below 3")));
        }
        let order = orders.map(|o| o as usize);
        if order[0] * order[1] * order[2] > MAX_DEFORMATION_ORDER {
            return Err(GlError::invalid_value(format!("{CMD}: the product of the orders exceeds GL_MAX_DEFORMATION_ORDER_SGIX")));
        }
        let domain = [u, v, w];
        if domain.iter().any(|d| d[0] == d[1]) {
            return Err(GlError::invalid_value(format!("{CMD}: a lower bound equals its upper bound")));
        }
        let mut map = DeformMap { order, domain, points: Vec::with_capacity(order[0] * order[1] * order[2]) };
        let st = strides.map(|s| s as usize);
        for i in 0..order[0] {
            for j in 0..order[1] {
                for k in 0..order[2] {
                    let at = i * st[0] + j * st[1] + k * st[2];
                    let p = points.get(at..at + 3).ok_or_else(|| GlError::invalid_value(format!("{CMD}: too few control points")))?;
                    map.points.push([p[0], p[1], p[2]]);
                }
            }
        }
        if target == GL_GEOMETRY_DEFORMATION_SGIX {
            self.compat.ff.ffd.geometry = map;
        } else {
            self.compat.ff.ffd.texture = map;
        }
        self.compat.ff.touch();
        Ok(())
    }

    /// `glDeformSGIX`: the enabled deformations are those of `mask`.
    pub fn deform_sgix(&mut self, mask: u32) -> GlResult<()> {
        const CMD: &str = "glDeformSGIX";
        self.compat_only(CMD)?;
        if mask & !(TEXTURE_DEFORMATION_BIT | GEOMETRY_DEFORMATION_BIT) != 0 {
            return Err(GlError::invalid_value(format!("{CMD}: unknown deformation bits")));
        }
        self.compat.ff.ffd.mask = mask;
        self.compat.ff.touch();
        Ok(())
    }

    /// `glLoadIdentityDeformationMapSGIX`: the maps of the deformations of `mask` become the identity map (other bits
    /// are ignored).
    pub fn load_identity_deformation_map(&mut self, mask: u32) -> GlResult<()> {
        self.compat_only("glLoadIdentityDeformationMapSGIX")?;
        if mask & GEOMETRY_DEFORMATION_BIT != 0 {
            self.compat.ff.ffd.geometry = DeformMap::identity();
        }
        if mask & TEXTURE_DEFORMATION_BIT != 0 {
            self.compat.ff.ffd.texture = DeformMap::identity();
        }
        self.compat.ff.touch();
        Ok(())
    }
}
