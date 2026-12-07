//! More helpers of the scenario context.

use std::ffi::c_void;

use gl_api::imp::*;
use gl_core::enums::*;
use gl_core::types::*;

use crate::harness::Sc;

impl Sc {
    /// `glEnable`, the error recorded.
    pub fn en(&mut self, cap: GLenum) {
        let r = self.c.enable(cap);
        self.c.record(r);
    }

    pub fn dis(&mut self, cap: GLenum) {
        let r = self.c.disable(cap);
        self.c.record(r);
    }

    /// Reads `n` 32-bit words of the buffer (bound to `target` meanwhile).
    pub fn read_words(&mut self, target: GLenum, buf: u32, n: usize) -> Vec<u32> {
        let mut out = vec![0u32; n];
        glBindBuffer(&mut self.c, target, buf);
        // SAFETY: `out` holds `n * 4` writable bytes.
        unsafe { glGetBufferSubData(&mut self.c, target, 0, (n * 4) as isize, out.as_mut_ptr().cast::<c_void>()) };
        out
    }

    pub fn read_f32(&mut self, target: GLenum, buf: u32, n: usize) -> Vec<f32> {
        self.read_words(target, buf, n).into_iter().map(f32::from_bits).collect()
    }

    /// Records a problem unless `got[i]` is within 1e-3 of `want[i]` for every i.
    pub fn expect_f32(&mut self, what: &str, got: &[f32], want: &[f32]) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            if (g - w).abs() > 1e-3 {
                self.problem(format!("{what}: word {i} is {g}, expected {w} (all: {got:?})"));
                return;
            }
        }
    }

    /// A draw indirect buffer (bound) whose command words a compute shader writes on the GPU, so the engine has no
    /// CPU copy of the command (the draw then takes the GPU paths: rewrite / patches). Leaves the compute program
    /// current: the caller sets its own program after.
    pub fn gpu_command(&mut self, words: &[u32]) -> u32 {
        let mut body = String::new();
        for (i, w) in words.iter().enumerate() {
            body.push_str(&format!("cmd[{i}] = {w}u; "));
        }
        let cs = format!("#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer C {{ uint cmd[]; }};\nvoid main() {{ {body}}}\n");
        let cp = self.program(&[(GL_COMPUTE_SHADER, cs.as_str())]);
        let cmd = self.buffer_empty(GL_DRAW_INDIRECT_BUFFER, 64);
        glBindBufferBase(&mut self.c, GL_SHADER_STORAGE_BUFFER, 0, cmd);
        glUseProgram(&mut self.c, cp);
        glDispatchCompute(&mut self.c, 1, 1, 1);
        glMemoryBarrier(&mut self.c, GL_COMMAND_BARRIER_BIT);
        glBindBuffer(&mut self.c, GL_DRAW_INDIRECT_BUFFER, cmd);
        cmd
    }

    /// A 16x16 RGBA8 render target (bound, viewport set, cleared to black).
    pub fn target16(&mut self) {
        let t = self.tex2d(GL_RGBA8, 16, 16);
        self.fbo_color(t);
        glViewport(&mut self.c, 0, 0, 16, 16);
        self.clear_target();
    }

    pub fn clear_target(&mut self) {
        glClearColor(&mut self.c, 0.0, 0.0, 0.0, 0.0);
        glClear(&mut self.c, GL_COLOR_BUFFER_BIT);
    }

    /// The pixels of the render target (RGBA8, 16x16).
    pub fn read_target(&mut self) -> Vec<u8> {
        let mut out = vec![0u8; 16 * 16 * 4];
        // SAFETY: `out` holds the 16x16 RGBA8 pixels.
        unsafe { glReadPixels(&mut self.c, 0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, out.as_mut_ptr().cast::<c_void>()) };
        out
    }

    /// Records a problem unless the two renderings are equal and not empty.
    pub fn expect_same_pixels(&mut self, what: &str, reference: &[u8], got: &[u8]) {
        let covered = reference.chunks(4).filter(|p| p[3] != 0).count();
        if covered == 0 {
            self.problem(format!("{what}: the reference rendering is empty"));
        } else if reference != got {
            let diff = reference.iter().zip(got).filter(|(a, b)| a != b).count();
            self.problem(format!("{what}: the rendering differs from the reference in {diff} bytes ({covered} reference pixels covered, {} drawn)", got.chunks(4).filter(|p| p[3] != 0).count()));
        }
    }
}
