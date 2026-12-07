//! Hooks the TS subclasses override (Rust has no inheritance): the compatibility profile, legacy vertex arrays,
//! ARB programs, mesh shaders and bindless textures plug into the draw path here. Each function has the TS name
//! and the core behaviour; **phase 5 edits only this file** to plug in.

use std::sync::Arc;

use gl_shader::linker::ModuleOptions;

use super::types::{ActiveStages, DrawOpts};
use crate::enums::*;
use crate::textures::Texture;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The vertex module variant of the current state (TS `vertexVariant`; compatibility: flat legacy colors).
#[derive(Clone, Default)]
pub struct VertexVariant {
    /// Adds the variant's options to the vertex stage's module options.
    pub apply: Option<Arc<dyn Fn(&mut ModuleOptions) + Send + Sync>>,
    pub key: String,
    /// `opts.flatLegacyColors`.
    pub flat_legacy_colors: bool,
}

/// Extra draw header flags and the alpha test reference (TS `headerCompat`).
#[derive(Clone, Copy, Debug, Default)]
pub struct HeaderCompat {
    pub flags: u32,
    pub alpha_ref: f32,
}

impl Context {
    /// The programs of the draw / dispatch (TS `activeStages`; compatibility substitutes fixed-function programs).
    pub(crate) fn active_stages(&self) -> ActiveStages {
        let mut res = self.core_active_stages();
        // Compatibility: stages no program supplies use the programs `ff_draw_prepare` resolved for this draw.
        if let (Some(r), None) = (self.compat.ffdraw.resolved, res.cs) {
            if res.fs.is_none() {
                res.fs = r.fs;
            }
            if res.vs.is_none() && res.tes.is_none() && res.gs.is_none() {
                res.vs = r.vs;
            }
        }
        res
    }

    /// Vertex module variant of the current state (compatibility: flat legacy colors).
    pub(crate) fn vertex_variant(&self) -> VertexVariant {
        if self.ff_flat_shading() {
            let apply: Arc<dyn Fn(&mut ModuleOptions) + Send + Sync> = Arc::new(|m| m.flat_legacy_colors = true);
            return VertexVariant { apply: Some(apply), key: "|flat".into(), flat_legacy_colors: true };
        }
        VertexVariant::default()
    }

    /// Extra draw header flags (compatibility: two-sided color, vertex color clamping) and the alpha test
    /// reference (header d.w).
    pub(crate) fn header_compat(&self) -> HeaderCompat {
        self.ff_header_compat()
    }

    /// Compatibility point sprites: bit i set when GL_COORD_REPLACE replaces gl_TexCoord[i] (read by `fs`) with
    /// the point sprite coordinate for the current draw.
    pub(crate) fn point_coord_replace(&self, fs: &gl_shader::translator::TranslatedStage) -> u32 {
        self.ff_point_coord_replace(fs)
    }

    /// Swizzle (3 bits per component over (r, 0, 0, 1, 0, 1)) expanding a shadow comparison result into the legacy
    /// shadow*() vec4 (compatibility GL_DEPTH_TEXTURE_MODE); `None` when there is none (core profile).
    pub(crate) fn shadow_result_swizzle(&self, tex: Option<&Texture>) -> Option<u32> {
        self.ff_shadow_result_swizzle(tex)
    }

    /// The compatibility part of TS `fragmentVariant`, added to the core variant's options and key (flat legacy
    /// colors, the alpha test, point sprite coordinate replacement, fragment color clamping).
    pub(crate) fn fragment_variant_compat(
        &self,
        tables: &crate::share::ShareTables,
        int_buffer0: bool,
        fs: Option<&gl_shader::translator::TranslatedStage>,
        m: &mut ModuleOptions,
        key: &mut Vec<String>,
    ) {
        self.ff_fragment_variant(tables, int_buffer0, fs, m, key);
    }

    /// Per-draw resource tables (ARB_bindless_texture handles).
    pub(crate) fn prepare_draw_resources(&mut self) {
        self.bindless_prepare_draw();
    }

    /// Compatibility profile: the edge flag array (in a buffer object) of polygons drawn in polygon mode LINE /
    /// POINT, for the GPU decomposition of quads / quad strips / polygons: (buffer, offset, stride).
    pub(crate) fn edge_flag_source(&self) -> Option<(gpu::BufferId, u64, u64)> {
        self.legacy_edge_flag_source()
    }

    /// GL_PRIMITIVE_RESTART (with the restart index); the compatibility profile adds NV_primitive_restart's client
    /// state.
    pub(crate) fn primitive_restart_on(&self) -> bool {
        self.state.enabled(GL_PRIMITIVE_RESTART) == Some(true) || self.vertex.current_vao().primitive_restart_nv
    }

    /// Core profile: drawing requires a bound vertex array object (GL 4.6 10.4); `GlError` when none is.
    pub(crate) fn vao_bound_for_draw(&self, func: &str) -> GlResult<()> {
        if !self.vao_is_default() || self.draw.allow_default_vao || self.default_vertex_array() {
            return Ok(());
        }
        Err(GlError::invalid_operation(format!("{func}: no vertex array object is bound")))
    }

    /// The draw pre-hook for the legacy / compat / arbprog / mesh `draw` overrides: runs before the core draw
    /// routine; `true`: the draw was handled (or replaced by draws it made itself) and the core routine is skipped.
    pub(crate) fn draw_pre_hook(&mut self, func: &str, mode: GLenum, opts: &DrawOpts) -> GlResult<bool> {
        // EXT_mesh_shader: regular draws with a mesh program are errors.
        self.mesh_draw_check(func)?;
        // TS class order: GLContextLegacyVertex.draw (client arrays, quads) runs first and re-enters the draw with
        // converted data; GLContextLegacy.draw (selection / feedback render modes, ...) then sees the inner draw.
        if self.legacy_pre_draw(func, mode, opts)? {
            return Ok(true);
        }
        // GLContextLegacy.draw: integer check, render modes, then stipple / smoothing / polygon modes per face.
        self.legacy_draw_override(func, mode, opts)
    }

    /// Compatibility profile: indirect commands in client memory (no GL_DRAW_INDIRECT_BUFFER bound, GL 4.6
    /// compatibility 10.4). `None`: not applicable (use the buffer); `Some(Err)`: the memory cannot be read. The
    /// words are copied by the API layer into `DrawState`-independent storage; this hook returns them.
    pub(crate) fn client_indirect_words(&self, func: &str, address: u64, words: usize) -> Option<GlResult<Vec<u32>>> {
        self.legacy_client_indirect_words(func, address, words)
    }

    /// The context's reset-notification state (TS `lostReason`): draws do nothing after a device loss.
    pub(crate) fn context_lost_for_draw(&self) -> bool {
        let lost = self.adapter.device_lost();
        #[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
        if let Some(l) = &lost {
            // Said once per process (a program that goes on drawing nothing otherwise looks like a slow one).
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("Twilight: the GPU device was lost: {}", l.message.lines().next().unwrap_or("")));
        }
        lost.is_some()
    }
}
