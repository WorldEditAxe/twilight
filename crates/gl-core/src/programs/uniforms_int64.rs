//! GL_ARB_gpu_shader_int64 uniform queries.
//!
//! Ports `src/gl/programs/uniforms-int64.ts`. The setters (`glUniform*i64`, `glUniform*ui64`, `glProgramUniform*`) are
//! the generic ones of [`super::uniforms`] called with [`super::uniforms::UniformValues::I64`] / `U64` (base `'l'` /
//! `'L'` of the TS); the queries here read 64-bit integer uniforms exactly.

use gl_shader::types::{scalar_kind, GType, ScalarKind};

use super::uniform_queries::{getn, round_half_away};
use super::uniforms::{element_offset, get};
use crate::{Context, GlResult};

impl Context {
    /// TS `getUniform64`: uniform values as 64-bit integers (exact for 64-bit integer uniforms; other types converted
    /// as by glGetUniformiv). Returns the two's complement bits (a signed and an unsigned read share them).
    fn get_uniform64(&mut self, program: u32, location: i32, func: &str, unsigned: bool) -> GlResult<Vec<u64>> {
        {
            let share = self.share_ref();
            let t = share.lock();
            let exact = t.program_opt(program).and_then(|p| {
                let l = p.layout.as_ref()?;
                let li = l.locations.get(usize::try_from(location).ok()?).copied().flatten()?;
                let u = l.uniforms.get(li.uniform as usize)?;
                // Bindless sampler / image uniforms hold a 64-bit handle (glUniformHandleui64ARB) or a texture unit.
                let bindless = match &u.ty {
                    GType::Sampler(s) => s.bh,
                    GType::Image(i) => i.bh,
                    _ => false,
                };
                (bindless || matches!(scalar_kind(&u.ty), Some(ScalarKind::Int64 | ScalarKind::Uint64))).then(|| {
                    let n = if let GType::Vector(_, n) = &u.ty { i64::from(*n) } else { 1 };
                    let off = element_offset(u, li.element);
                    (0..n).map(|i| u64::from_le_bytes(get(&p.uniform_data, off + i * 8))).collect::<Vec<u64>>()
                })
            });
            if let Some(v) = exact {
                return Ok(v);
            }
        }
        let v = self.get_uniform(program, location, func)?;
        Ok(v.into_iter()
            .map(|x| {
                let r = round_half_away(x);
                // BigInt.asUintN / asIntN: the low 64 bits (negative values clamp to 0 for the unsigned query).
                if unsigned && r < 0.0 { 0 } else { (r as i128) as u64 }
            })
            .collect())
    }

    /// `glGetUniformi64vARB`.
    pub fn get_uniform_i64v(&mut self, program: u32, location: i32) -> GlResult<Vec<i64>> {
        Ok(self.get_uniform64(program, location, "glGetUniformi64vARB", false)?.into_iter().map(|x| x as i64).collect())
    }

    /// `glGetUniformui64vARB`.
    pub fn get_uniform_ui64v(&mut self, program: u32, location: i32) -> GlResult<Vec<u64>> {
        self.get_uniform64(program, location, "glGetUniformui64vARB", true)
    }

    /// `glGetnUniformi64vARB`.
    pub fn get_nuniform_i64v(&mut self, program: u32, location: i32, buf_size: i32) -> GlResult<Vec<i64>> {
        let v = self.get_uniform_i64v(program, location)?;
        getn("glGetnUniformi64vARB", buf_size, 8, v)
    }

    /// `glGetnUniformui64vARB`.
    pub fn get_nuniform_ui64v(&mut self, program: u32, location: i32, buf_size: i32) -> GlResult<Vec<u64>> {
        let v = self.get_uniform_ui64v(program, location)?;
        getn("glGetnUniformui64vARB", buf_size, 8, v)
    }
}
