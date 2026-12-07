//! Uniform values: the `glProgramUniform*` setters (DSA / separable programs).
//!
//! Ports `src/gl/programs/program-uniforms.ts`: the same setters as [`super::uniforms`] on a named program.

use super::uniforms::UniformValues;
use crate::{Context, GlResult};

impl Context {
    /// TS `progU`: the program of a glProgramUniform* call (INVALID_VALUE / INVALID_OPERATION for a bad name).
    pub fn prog_u(&mut self, program: u32, func: &str) -> GlResult<u32> {
        let share = self.share_ref();
        let t = share.lock();
        t.program(program, func)?;
        Ok(program)
    }

    /// `glProgramUniform{1,2,3,4}{f,i,ui,d}{,v}` (and the 64-bit forms).
    pub fn program_uniform(&mut self, program: u32, location: i32, count: i32, values: UniformValues, comps: usize, func: &str) -> GlResult<()> {
        let p = self.prog_u(program, func)?;
        self.set_uniform(p, location, count, values, comps, func)
    }

    /// `glProgramUniformMatrix*{f,d}v`.
    pub fn program_uniform_matrix(&mut self, program: u32, location: i32, count: i32, transpose: bool, cols: usize, rows: usize, values: UniformValues, func: &str) -> GlResult<()> {
        let p = self.prog_u(program, func)?;
        self.set_uniform_matrix(p, location, count, transpose, cols, rows, values, func)
    }
}
