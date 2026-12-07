//! Uniform values: `glGetUniform*` and `glGetnUniform*` queries.
//!
//! Ports `src/gl/programs/uniform-queries.ts`. [`Context::get_uniform`] reads every component of a uniform as a JS
//! number (an `f64`; 64-bit integers lose precision above 2^53 as in the TS); the typed queries convert it.

use gl_shader::consteval::half_value;
use gl_shader::types::{scalar_kind, GType, ScalarKind};

use super::uniforms::{element_offset, get};
use crate::{Context, GlError, GlResult};

/// JS `x >>> 0`.
fn to_uint32(x: f64) -> u32 {
    if !x.is_finite() {
        return 0;
    }
    let m = x.trunc() % 4_294_967_296.0;
    (if m < 0.0 { m + 4_294_967_296.0 } else { m }) as u32
}

/// `Math.sign(x) * Math.floor(Math.abs(x) + 0.5)`: round to nearest, ties away from zero (GL 4.6 section 2.2.2).
pub(crate) fn round_half_away(x: f64) -> f64 {
    if x == 0.0 || x.is_nan() {
        return 0.0;
    }
    x.signum() * (x.abs() + 0.5).floor()
}

impl Context {
    /// TS `getUniform`: reads back a uniform value (all components; matrices column-major).
    pub fn get_uniform(&mut self, program: u32, location: i32, func: &str) -> GlResult<Vec<f64>> {
        // EXT_mesh_shader: a mesh program's uniform is read from its first internal program.
        let route = crate::mesh::programs::route_in(&self.share.lock(), program, location);
        if let Some(route) = route {
            let Some((targets, element)) = route else {
                return Err(GlError::invalid_operation(format!("{func}: invalid location")));
            };
            let (prog, loc) = targets[0];
            return self.get_uniform(prog, (loc + element) as i32, func);
        }
        let share = self.share_ref();
        let t = share.lock();
        let p = t.program(program, func)?;
        let Some(layout) = p.layout.as_ref() else { return Err(GlError::invalid_operation(format!("{func}: program not linked"))) };
        let li = usize::try_from(location).ok().and_then(|l| layout.locations.get(l).copied().flatten());
        let Some(li) = li else { return Err(GlError::invalid_operation(format!("{func}: invalid location"))) };
        let Some(u) = layout.uniforms.get(li.uniform as usize) else { return Err(GlError::invalid_operation(format!("{func}: invalid location"))) };
        let buf = &p.uniform_data;
        let unit_at = |first: Option<i64>, units: &dyn Fn(usize) -> Option<i64>| {
            first.map(|f| f + li.element).and_then(|i| usize::try_from(i).ok()).and_then(units).unwrap_or(0) as f64
        };
        let off = element_offset(u, li.element);
        match &u.ty {
            GType::Sampler(s) if s.bh => return Ok(vec![f64::from(u32::from_le_bytes(get(buf, off)))]),
            GType::Image(i) if i.bh => return Ok(vec![f64::from(u32::from_le_bytes(get(buf, off)))]),
            GType::Sampler(_) => return Ok(vec![unit_at(u.sampler_index, &|i| layout.samplers.get(i).map(|s| s.unit))]),
            GType::Image(_) => return Ok(vec![unit_at(u.image_index, &|i| layout.images.get(i).map(|s| s.unit))]),
            _ => {}
        }
        let mut out = Vec::new();
        if let GType::Matrix(m) = &u.ty {
            for c in 0..i64::from(m.c) {
                for r in 0..i64::from(m.r) {
                    out.push(if m.d {
                        f64::from_le_bytes(get(buf, off + c * u.matrix_stride + r * 8))
                    } else {
                        f64::from(f32::from_le_bytes(get(buf, off + c * u.matrix_stride + r * 4)))
                    });
                }
            }
            return Ok(out);
        }
        let sk = scalar_kind(&u.ty);
        let n = if let GType::Vector(_, n) = &u.ty { i64::from(*n) } else { 1 };
        for i in 0..n {
            out.push(match sk {
                Some(ScalarKind::Double) => f64::from_le_bytes(get(buf, off + i * 8)),
                Some(ScalarKind::Int64) => i64::from_le_bytes(get(buf, off + i * 8)) as f64,
                Some(ScalarKind::Uint64) => u64::from_le_bytes(get(buf, off + i * 8)) as f64,
                Some(ScalarKind::Float16) if u.half_as_float => f64::from(f32::from_le_bytes(get(buf, off + i * 4))),
                Some(ScalarKind::Float16) => half_value(u32::from(u16::from_le_bytes(get(buf, off + i * 2)))),
                Some(ScalarKind::Float) => f64::from(f32::from_le_bytes(get(buf, off + i * 4))),
                Some(ScalarKind::Uint | ScalarKind::Bool) => f64::from(u32::from_le_bytes(get(buf, off + i * 4))),
                _ => f64::from(i32::from_le_bytes(get(buf, off + i * 4))),
            });
        }
        Ok(out)
    }

    /// `glGetUniformfv`.
    pub fn get_uniform_fv(&mut self, program: u32, location: i32) -> GlResult<Vec<f32>> {
        Ok(self.get_uniform(program, location, "glGetUniformfv")?.into_iter().map(|x| x as f32).collect())
    }

    /// `glGetUniformiv`: floating-point values queried as integers are rounded to the nearest integer (GL 4.6
    /// section 2.2.2).
    pub fn get_uniform_iv(&mut self, program: u32, location: i32) -> GlResult<Vec<i32>> {
        Ok(self.get_uniform(program, location, "glGetUniformiv")?.into_iter().map(|x| round_half_away(x) as i32).collect())
    }

    /// `glGetUniformuiv`.
    pub fn get_uniform_uiv(&mut self, program: u32, location: i32) -> GlResult<Vec<u32>> {
        let v = self.get_uniform(program, location, "glGetUniformuiv")?;
        let share = self.share_ref();
        let t = share.lock();
        let sk = t.program_opt(program).and_then(|p| {
            let l = p.layout.as_ref()?;
            let li = l.locations.get(usize::try_from(location).ok()?).copied().flatten()?;
            scalar_kind(&l.uniforms.get(li.uniform as usize)?.ty)
        });
        // Floating-point values: rounded, negative values clamp to 0.
        let float = matches!(sk, Some(ScalarKind::Float | ScalarKind::Double));
        Ok(v.into_iter().map(|x| if float { if x > 0.0 { to_uint32((x + 0.5).floor()) } else { 0 } } else { to_uint32(x) }).collect())
    }

    /// `glGetUniformdv`.
    pub fn get_uniform_dv(&mut self, program: u32, location: i32) -> GlResult<Vec<f64>> {
        self.get_uniform(program, location, "glGetUniformdv")
    }

    /// `glGetnUniformfv`.
    pub fn get_nuniform_fv(&mut self, program: u32, location: i32, buf_size: i32) -> GlResult<Vec<f32>> {
        let v = self.get_uniform_fv(program, location)?;
        getn("glGetnUniformfv", buf_size, 4, v)
    }

    /// `glGetnUniformiv`.
    pub fn get_nuniform_iv(&mut self, program: u32, location: i32, buf_size: i32) -> GlResult<Vec<i32>> {
        let v = self.get_uniform_iv(program, location)?;
        getn("glGetnUniformiv", buf_size, 4, v)
    }

    /// `glGetnUniformuiv`.
    pub fn get_nuniform_uiv(&mut self, program: u32, location: i32, buf_size: i32) -> GlResult<Vec<u32>> {
        let v = self.get_uniform_uiv(program, location)?;
        getn("glGetnUniformuiv", buf_size, 4, v)
    }

    /// `glGetnUniformdv`.
    pub fn get_nuniform_dv(&mut self, program: u32, location: i32, buf_size: i32) -> GlResult<Vec<f64>> {
        let v = self.get_uniform_dv(program, location)?;
        getn("glGetnUniformdv", buf_size, 8, v)
    }
}

/// TS `getnUniform`: INVALID_OPERATION when the value needs more than `buf_size` bytes (GL 4.6 section 7.10).
pub(crate) fn getn<T>(func: &str, buf_size: i32, elem: usize, v: Vec<T>) -> GlResult<Vec<T>> {
    if (v.len() * elem) as i64 > i64::from(buf_size) {
        return Err(GlError::invalid_operation(format!("{func}: bufSize too small")));
    }
    Ok(v)
}
