//! Draw calls, stage setup: active stages, the draw header, sampler states, uniform slots and dummy resources.
//! Port of `src/gl/draw/stages.ts`.

use gl_shader::linker::{DRAW_HEADER_BYTES, HDR_RECORDS_WORD, HDR_FLAG_DEPTH_CLAMP_EMU, HDR_FLAG_DEPTH_RANGE_VIEWPORT, HDR_FLAG_DEPTH_ZERO_TO_ONE, HDR_FLAG_PROGRAM_POINT_SIZE, HDR_FLAG_UPPER_LEFT, HDR_VIEW_SHIFT, SAMPLER_STATE_BYTES};
use gl_shader::types::SampledKind;
use gpu::{buffer_usage, texture_usage, BufferDesc, BufferId, TextureDesc, TextureDimension, TextureFormat, TextureViewDesc, TextureViewId, ViewDimension};

use super::{ActiveStages, UniformSlot};
use crate::enums::*;
use crate::framebuffers::DrawTargets;
use crate::mappings::sampler_target;
use crate::types::GLenum;
use crate::share::ShareTables;
use crate::textures::Texture;

/// Arena space a draw may need after its transient data (uniform records, more transient data): kept free at the start
/// of a draw and after each transient write.
pub(crate) const ARENA_DRAW_RESERVE: usize = 512 * 1024;
use crate::{Context, GlError, GlResult};

/// Words of the per-draw header (`DRAW_HEADER_BYTES / 4`).
pub const HEADER_WORDS: usize = DRAW_HEADER_BYTES as usize / 4;

/// Bytes of a window of per-draw default block records (WebGPU's least maxUniformBufferBindingSize).
pub(crate) const RECORD_WINDOW: usize = 64 * 1024;

/// Where a draw's default uniform block is: at `offset` of the arena (the dynamic offset of its binding), or, with `rec`,
/// record `rec` of the window of records at `offset` (a stage module whose binding is an array of records, see
/// `gl_shader::linker::DrawRecords`: the draw is drawn with `rec` as its first instance). Consecutive draws in one window
/// set the bind group once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DefaultSlot {
    pub offset: u64,
    pub rec: Option<u32>,
}

/// What a default block lookup synchronises first (see [`Context::default_slot`]).
#[derive(Clone, Copy)]
pub(crate) enum SlotSync<'a> {
    /// Sampler states, subroutines and compatibility built-ins ([`Context::uniform_slot`]).
    Full,
    /// Nothing ([`Context::uniform_slot_preserved`]).
    Preserved,
    /// The given sampler state records, then as `Full` without sampler states ([`Context::uniform_slot_with_samplers`]).
    Samplers(&'a [(usize, [u8; 4])]),
    /// [`SlotSync::Samplers`] of a draw template's records (see [`apply_sampler_records`]).
    Records(&'a std::sync::Arc<[(usize, [u8; 4])]>),
}

/// The window of per-draw records being filled: `used` bytes from `base`, in the arena epoch `epoch`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RecordWindow {
    pub epoch: u64,
    pub base: u64,
    pub used: u32,
    pub id: u64,
}

/// Per-draw records of the default block (`TWILIGHT_DRAW_RECORDS=1`: on; off, every draw has a block of its own).
pub(crate) fn draw_records_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TWILIGHT_DRAW_RECORDS").is_some_and(|v| v != "0"))
}

/// The WebGPU format with this JS API name (`None`: unknown).
pub fn texture_format_by_name(name: &str) -> Option<TextureFormat> {
    TextureFormat::ALL.iter().copied().find(|f| f.as_str() == name)
}

impl Context {
    /// The programs providing each stage of a draw / dispatch for the current program (TS `activeStages` without
    /// the compatibility substitution, see `hooks.rs`). A stage comes from the current program; with no current
    /// program, from the bound program pipeline's stage programs.
    pub(crate) fn core_active_stages(&self) -> ActiveStages {
        let mut res = ActiveStages::default();
        let cur = self.programs.current_program;
        let suppress_fs = self.draw.suppress_fragment;
        if cur != 0 {
            let t = self.share.lock();
            if let Some(f) = t.program_opt(cur).and_then(|p| p.draw_facts()) {
                res.vs = f.vs.then_some(cur);
                res.gs = f.gs.then_some(cur);
                res.tcs = f.tcs.then_some(cur);
                res.tes = f.tes.then_some(cur);
                res.fs = (f.fs && !suppress_fs).then_some(cur);
                res.cs = f.cs.then_some(cur);
            }
            return res;
        }
        // The bound program pipeline's stage programs (linked ones).
        let Some(pp) = self.programs.current_pipeline_ref() else { return res };
        use gl_shader::translator::ShaderStage as S;
        let t = self.share.lock();
        let linked = |s: S| {
            let p = pp.stage(s);
            (p != 0 && t.program_opt(p).is_some_and(|x| x.layout.is_some())).then_some(p)
        };
        res.vs = linked(S::Vertex);
        res.gs = linked(S::Geometry);
        res.tcs = linked(S::TessControl);
        res.tes = linked(S::TessEvaluation);
        res.fs = if suppress_fs { None } else { linked(S::Fragment) };
        res.cs = linked(S::Compute);
        res
    }

    /// Programs of the draw / dispatch with images of different formats on one texture region (TS
    /// `upgradeActiveMixedImages`).
    pub(crate) fn upgrade_active_mixed_images(&mut self) {
        let stages = self.active_stages().all_programs();
        // (A device with smaller textures than OpenGL's holds some in pieces: an image on one is buffer-backed whatever the program's other images.)
        let pieces = self.texture_pieces_possible();
        let progs = {
            let t = self.share.lock();
            let mut v = super::types::Progs::default();
            for p in stages {
                if t.program_opt(p).and_then(|x| x.draw_facts()).is_some_and(|f| f.images > 1 || (pieces && f.images > 0)) {
                    v.push(p);
                }
            }
            v
        };
        for p in progs {
            self.upgrade_mixed_images(p);
        }
    }

    /// Runs `f` on the linked program `prog` (its layout) under the share lock; `None` for a name that is no linked
    /// program. Results must be plain data (gl-shader values must not escape the lock).
    pub(crate) fn with_layout<R>(&self, prog: u32, f: impl FnOnce(&crate::programs::Program, &gl_shader::linker::ProgramLayout) -> R) -> Option<R> {
        let t = self.share.lock();
        let p = t.program_opt(prog)?;
        let l = p.layout.as_ref()?;
        Some(f(p, l))
    }

    /// Runs `f` on one stage of a linked program (its translation) under the share lock.
    pub(crate) fn with_stage<R>(
        &self,
        prog: u32,
        stage: gl_shader::translator::ShaderStage,
        f: impl FnOnce(&gl_shader::translator::TranslatedStage) -> R,
    ) -> Option<R> {
        self.with_layout(prog, |_, l| l.stages.get(&stage).map(|s| f(s)))?
    }

    /// Builds the 80-byte per-draw header (see the linker's `COMMON_WGSL`) (TS `makeHeader`). `targets` are the
    /// draw's render targets (the framebuffer height and the polygon offset); `None` for dispatches.
    pub(crate) fn make_header(&mut self, base_vertex: i32, base_instance: u32, draw_id: u32, samples: u32, targets: Option<&DrawTargets>) -> [i32; HEADER_WORDS] {
        let mut w = [0u32; HEADER_WORDS];
        let r = &self.state.raster;
        let on = |cap| self.state.enabled(cap) == Some(true);
        let mut flags: i64 = 0;
        if r.clip_depth_mode == GL_ZERO_TO_ONE {
            flags |= HDR_FLAG_DEPTH_ZERO_TO_ONE;
        }
        if r.clip_origin == GL_UPPER_LEFT {
            flags |= HDR_FLAG_UPPER_LEFT;
        }
        if self.program_point_size_enabled() {
            flags |= HDR_FLAG_PROGRAM_POINT_SIZE;
        }
        if self.depth_range_viewport(targets) {
            flags |= HDR_FLAG_DEPTH_RANGE_VIEWPORT;
        }
        // (Draws only: the fragment stage of the draw restores the depth; transform feedback captures take none.)
        if targets.is_some() && self.depth_clamp_emulated() {
            flags |= HDR_FLAG_DEPTH_CLAMP_EMU;
        }
        // gl_PointCoord origin (point quads).
        if r.point_sprite_coord_origin == GL_LOWER_LEFT {
            flags |= 1 << 23;
        }
        // gl_ViewID_OVR.
        if let Some(v) = self.draw.mv_view {
            flags |= i64::from(v) << HDR_VIEW_SHIFT;
        }
        for k in 0..8 {
            if on(GL_CLIP_DISTANCE0 + k) {
                flags |= 1 << (8 + k);
            }
        }
        let hc = self.header_compat();
        flags |= i64::from(hc.flags);
        let f = |x: f32| x.to_bits();
        let depth_range = self.state.vp.depth_range;
        w[15] = f(hc.alpha_ref);
        w[0] = base_vertex as u32;
        w[1] = base_instance;
        w[2] = draw_id;
        w[3] = flags as u32;
        w[4] = f(depth_range[0]);
        w[5] = f(depth_range[1]);
        w[6] = f(r.line_width);
        w[7] = f(r.point_size);
        // (The viewport, w[8..12], and the depth bounds, w[20..22]: `header_dynamic_words`.)
        let ns = if self.draw.ms_sample.is_some() { self.draw.ms_sample_count } else { samples } as f32;
        // GL_MULTISAMPLE disabled: negated (single-sample rasterization: centroid = center, no sample mask output,
        // interpolateAtSample at the center); gl_NumSamples reads |n|.
        w[12] = f(if ns > 1.0 && !on(GL_MULTISAMPLE) { -ns } else { ns });
        // Draw framebuffer height (gl_FragCoord with an upper-left origin).
        w[16] = f(self.draw.tile.map_or_else(|| targets.map_or(0, |t| t.height), |t| t.full_h) as f32);
        // A pass on a part of the target: the viewport's clip coordinates mapped to the part's (g), and where the part starts (h).
        if let Some(tile) = self.draw.tile {
            let [vx, vy, vw, vh] = self.draw_viewport();
            let (tx, ty, tw, th) = (f64::from(tile.x), f64::from(tile.y), f64::from(tile.w), f64::from(tile.h));
            let g = [vw / tw, vw / tw + (2.0 * vx - 2.0 * tx) / tw - 1.0, vh / th, 1.0 - (2.0 * (vy - ty) + vh) / th];
            for (k, v) in g.iter().enumerate() {
                w[24 + k] = f(*v as f32);
            }
            w[28] = f(tx as f32);
            w[29] = f(ty as f32);
        }
        // Constant part of the polygon offset (window z, see polygon_offset_plan).
        if on(GL_POLYGON_OFFSET_FILL) || on(GL_POLYGON_OFFSET_LINE) || on(GL_POLYGON_OFFSET_POINT) {
            let po = self.polygon_offset_for_header(targets);
            let mut c = po.map_or(0.0, |(p, _)| p.constant) as f32;
            // Depth range applied by the viewport (GL_DEPTH_CLAMP): the offset is scaled by the range with the depth.
            let span = (depth_range[1] - depth_range[0]).abs();
            if self.depth_range_viewport(targets) && span > 0.0 {
                c /= span;
            }
            w[17] = f(c);
            // The fragment-stage offset's values (`fragment_outputs::polygon_offset_stmts_with`: the module reads them here).
            {
                if let Some((_, Some([pf, pc, pk]))) = po {
                    use gl_shader::linker::fragment_outputs::{PO_HEADER_CLAMP_WORD, PO_HEADER_CONSTANT_WORD, PO_HEADER_FACTOR_WORD};
                    w[PO_HEADER_FACTOR_WORD] = f(pf);
                    w[PO_HEADER_CONSTANT_WORD] = f(pc);
                    w[PO_HEADER_CLAMP_WORD] = f(pk);
                }
            }
        }
        if let Some(g) = self.draw.gs_filter {
            if g.layer >= 0 {
                w[3] |= 1 << 16;
                w[13] = g.layer as u32;
            }
            if g.viewport >= 0 {
                w[3] |= 1 << 17;
                w[14] = g.viewport as u32;
            }
        }
        // NV_viewport_swizzle of the viewport drawn (clipEpilogue).
        let vpi = self.draw.gs_filter.filter(|g| g.viewport >= 0).map_or(0, |g| g.viewport as usize);
        w[18] = self.viewport_swizzle_bits(vpi);
        let mut out = w.map(|x| x as i32);
        self.header_dynamic_words(&mut out);
        out
    }

    /// The header words of the viewport (w[8..12]) and of the depth bounds (w[20..22], EXT_depth_bounds_test: the
    /// fragment stage compares the stored depth with them). The key of the draw templates leaves these values out (its
    /// state fingerprint, `State::fingerprint`): a template replay writes them again into its header.
    pub(crate) fn header_dynamic_words(&self, w: &mut [i32; HEADER_WORDS]) {
        for (k, v) in self.state.viewport.iter().enumerate() {
            w[8 + k] = v.to_bits() as i32;
        }
        if self.state.enabled(GL_DEPTH_BOUNDS_TEST_EXT) == Some(true) {
            let [lo, hi] = self.state.vp.depth_bounds;
            w[20] = (lo as f32).to_bits() as i32;
            w[21] = (hi as f32).to_bits() as i32;
        }
    }

    /// Component swizzle of a compatibility profile texture format (stored channel per component; 4: 0, 5: 1) (TS
    /// `legacySwizzle`).
    pub(crate) fn legacy_swizzle(tex: &Texture, shadow: bool) -> Option<Vec<u8>> {
        let info = tex.format.as_ref()?;
        if let Some(l) = info.legacy {
            return Some(l.swizzle.to_vec());
        }
        if info.depth && !shadow && tex.params.depth_stencil_mode != GL_STENCIL_INDEX {
            return match tex.params.depth_texture_mode.unwrap_or(0x1909) {
                0x1909 => Some(vec![0, 0, 0, 5]),
                0x8049 => Some(vec![0, 0, 0, 0]),
                GL_ALPHA => Some(vec![4, 4, 4, 0]),
                _ => None,
            };
        }
        None
    }

    /// Writes the emulated sampler state records (border color, swizzle, LOD bias) of a program into its default
    /// uniform block (TS `updateSamplerStates`). `t`: the share group's tables, locked by the caller.
    pub(crate) fn update_sampler_states(&self, t: &mut ShareTables, prog: u32) {
        // (offset, bytes) writes computed from the shared state, applied to the program afterwards.
        let mut writes: Vec<(usize, [u8; 4])> = Vec::new();
        self.sampler_state_bytes(t, prog, false, &mut writes);
        apply_sampler_state_bytes(t, prog, &writes);
    }

    /// The bytes of a program's sampler state records (see [`Context::update_sampler_states`]) as (offset, bytes):
    /// those that differ from the program's uniform data, or every one of them (`all`).
    pub(crate) fn sampler_state_bytes(&self, tbl: &ShareTables, prog: u32, all: bool, writes: &mut Vec<(usize, [u8; 4])>) {
        {
            let Some(p) = tbl.program_opt(prog) else { return };
            let Some(l) = p.layout.as_ref() else { return };
            if l.samplers.is_empty() {
                return;
            }
            let data = &p.uniform_data;
            let compat = self.is_compat();
            let native_es = self.is_native_es();
            for (idx, s) in l.samplers.iter().enumerate() {
                let target = sampler_target(s.ty.dim.as_str(), s.ty.arrayed, s.ty.ms);
                let tex = self.unit_texture(tbl, s.unit, target);
                let smp = self.unit_sampler_params(tbl, s.unit);
                let pr = smp.or(tex.map(|x| &x.params));
                let mut flags: i32 = 0;
                let mut swz: i32 = 0 | (1 << 3) | (2 << 6) | (3 << 9);
                let mut bias = 0.0f32;
                let mut border = [0.0f64; 4];
                if let Some(pr) = pr {
                    if pr.wrap_s == GL_CLAMP_TO_BORDER {
                        flags |= 1;
                    }
                    if pr.wrap_t == GL_CLAMP_TO_BORDER {
                        flags |= 2;
                    }
                    if pr.wrap_r == GL_CLAMP_TO_BORDER {
                        flags |= 4;
                    }
                    // GL_CLAMP (compatibility profile): coordinates clamped to [0, 1], linear filtering blends the border.
                    if pr.wrap_s == 0x2900 {
                        flags |= 16;
                    }
                    if pr.wrap_t == 0x2900 {
                        flags |= 32;
                    }
                    if pr.wrap_r == 0x2900 {
                        flags |= 64;
                    }
                    if pr.wrap_s == GL_MIRROR_CLAMP_TO_EDGE {
                        flags |= 128;
                    }
                    if pr.wrap_t == GL_MIRROR_CLAMP_TO_EDGE {
                        flags |= 256;
                    }
                    if pr.wrap_r == GL_MIRROR_CLAMP_TO_EDGE {
                        flags |= 512;
                    }
                    // Stored border texels (compatibility images with a border; read by borderTexelHelpers, and for the
                    // depth comparison of shadow samplers by the `_w_btd` helpers).
                    if self.is_compat() && tex.is_some_and(|x| x.has_border_texels()) {
                        flags |= 1024;
                    }
                    let fi = tex.and_then(|x| x.format.as_ref());
                    // Shadow lookups on fixed-point depth formats clamp the reference to [0, 1] (GL 4.6 8.23.1).
                    if s.ty.shadow && fi.is_some_and(|i| i.depth && !i.gpu.as_str().starts_with("depth32float")) {
                        flags |= 2048;
                    }
                    // EXT_texture_sRGB_decode SKIP_DECODE_EXT (a linear view is bound): texelFetch still decodes.
                    if s.ty.s == SampledKind::Float && !s.ty.shadow && pr.srgb_decode == 0x8a4a && fi.is_some_and(|i| i.gpu.as_str().ends_with("-srgb")) {
                        flags |= 4096;
                    }
                    border = pr.border_color;
                    // The border color is converted to the texture's base format (GL 4.6 section 8.14.2): missing color
                    // components are 0, a missing alpha 1. Legacy formats (ALPHA, LUMINANCE, ...) store the border like
                    // their texels (stored channel c holds RGBA component source[c]); their swizzle expands it after
                    // filtering.
                    let src = fi.and_then(|i| i.legacy).map(|l| l.source);
                    if let Some(src) = src {
                        let b0 = border;
                        for (k, v) in border.iter_mut().enumerate() {
                            if k < src.len() {
                                *v = if src[k] < 4 { b0[src[k] as usize] } else { f64::from(src[k] - 4) };
                            }
                        }
                    } else if let Some(i) = fi.filter(|i| !i.depth && !i.stencil && i.components < 4) {
                        for (k, v) in border.iter_mut().enumerate() {
                            if k >= i.components as usize {
                                *v = if k == 3 { 1.0 } else { 0.0 };
                            }
                        }
                    } else if fi.is_some_and(|i| i.depth) && tex.is_some_and(|x| x.params.depth_stencil_mode != GL_STENCIL_INDEX) {
                        // Depth textures: the first component of the border color is a depth value (GL 4.6 8.14.2), which reads
                        // like a depth texel, (D, 0, 0, 1) (table 15.1); GL_DEPTH_TEXTURE_MODE and the swizzle then apply to it
                        // as to the texels (the shadow comparisons read the depth, `border.x`).
                        border = [border[0], 0.0, 0.0, 1.0];
                    }
                    bias = pr.lod_bias;
                    // Compatibility profile: the unit's GL_TEXTURE_LOD_BIAS (glTexEnv GL_TEXTURE_FILTER_CONTROL) adds to the
                    // texture's / sampler's (GL 4.6 equation 8.9). Fixed-function programs (internal) bake it in themselves.
                    if compat && !Self::is_internal_program(prog) {
                        let unit_bias = usize::try_from(s.unit).ok().and_then(|u| self.compat.ff.tex_units.get(u)).map_or(0.0, |u| u.lod_bias);
                        if unit_bias.is_finite() {
                            bias += unit_bias as f32;
                        }
                    }
                }
                // An incomplete texture reads (0, 0, 0, 1) without swizzles (the dummy texture is bound, see texture binding).
                // Completeness with a sampler object bound uses the texture's base / max level (GL 4.6 8.2, 8.17.1).
                let sw = match tex {
                    Some(x) if !x.is_complete_with_sampler(smp) => None,
                    Some(x) => Some(x.params.swizzle),
                    None => None,
                };
                let depth_mode = if s.ty.shadow && sw.is_some() { self.shadow_result_swizzle(tex) } else { None };
                if let Some(d) = depth_mode {
                    // Shadow samplers: GL_DEPTH_TEXTURE_MODE of the legacy shadow*() results (compatibility profile).
                    flags |= 8;
                    swz = d as i32;
                } else if let (Some(sw), Some(tex)) = (sw, tex) {
                    let code = |c: GLenum, i: u8| match c {
                        GL_RED => 0,
                        GL_GREEN => 1,
                        GL_BLUE => 2,
                        GL_ALPHA => 3,
                        GL_ZERO => 4,
                        GL_ONE => 5,
                        _ => i,
                    };
                    let mut v: [u8; 4] = std::array::from_fn(|i| code(sw[i], i as u8));
                    // Compatibility profile: legacy base formats and GL_DEPTH_TEXTURE_MODE, applied before the texture
                    // swizzle.
                    let fmt = if compat {
                        Self::legacy_swizzle(tex, s.ty.shadow)
                    } else if native_es {
                        tex.format.as_ref().and_then(|i| i.legacy).map(|l| l.swizzle.to_vec())
                    } else {
                        None
                    };
                    if let Some(fmt) = fmt {
                        for c in v.iter_mut() {
                            if *c < 4 {
                                *c = fmt[*c as usize];
                            }
                        }
                    }
                    // RGB formats stored as RGBA read alpha 1: BC1 RGBA (GL_COMPRESSED_RGB_S3TC_DXT1) decodes the black
                    // texels of 3-color blocks transparent, and bit copies between RGB formats (glCopyImageSubData,
                    // texture views of another type) carry the hidden alpha of the other type (RGB8UI's 1 reads 1/255
                    // as RGB8).
                    if let Some(fi) = tex.format.as_ref() {
                        let name = fi.gpu.as_str();
                        if fi.components == 3 && !fi.depth && fi.legacy.is_none() && !(name.starts_with("rg11b10") || name.starts_with("rgb9e5") || name.starts_with("bc6h")) {
                            for c in v.iter_mut() {
                                if *c == 3 {
                                    *c = 5;
                                }
                            }
                        }
                    }
                    if v[0] != 0 || v[1] != 1 || v[2] != 2 || v[3] != 3 {
                        flags |= 8;
                        swz = i32::from(v[0]) | (i32::from(v[1]) << 3) | (i32::from(v[2]) << 6) | (i32::from(v[3]) << 9);
                    }
                }
                let off = (l.sampler_state_offset + idx as i64 * SAMPLER_STATE_BYTES) as usize;
                // Multisample arrays of more sample slots than array layers (GLTexture.msWrap): the border holds the GL
                // layer count and the width of a block of columns (see msSamplerBinding).
                if let (true, Some(x)) = (s.ty.ms, tex) {
                    if crate::draw::ms_emulation::ms_wrap_of(self, tbl, x) {
                        border = [f64::from(x.depth), f64::from(x.width), 0.0, 0.0];
                    }
                }
                let vals = [border[0] as f32, border[1] as f32, border[2] as f32, border[3] as f32];
                let mut put = |at: usize, bytes: [u8; 4]| {
                    if all || data.get(at..at + 4) != Some(&bytes[..]) {
                        writes.push((at, bytes));
                    }
                };
                for (k, v) in vals.iter().enumerate() {
                    put(off + k * 4, v.to_le_bytes());
                }
                put(off + 16, swz.to_le_bytes());
                put(off + 20, flags.to_le_bytes());
                put(off + 24, bias.to_le_bytes());
                // p.w: emulated multisample arrays read their layer count (textureSize); other samplers carry the
                // wrap / filter / compare state used by manual sampling (see manualSampleHelper).
                let mut wv: i32 = 0;
                if s.ty.ms {
                    wv = tex.map_or(1, |x| x.samples.max(1) as i32);
                } else if s.ty.dim == gl_shader::types::SamplerDim::Buffer {
                    wv = tex.map_or(0, |x| self.buffer_texture_size(tbl, x) as i32);
                } else if let Some(pr) = pr {
                    let wrap = |m: GLenum| -> i32 {
                        if m == GL_CLAMP_TO_EDGE || m == 0x2900 {
                            1
                        } else if m == GL_MIRRORED_REPEAT {
                            2
                        } else if m == GL_CLAMP_TO_BORDER {
                            3
                        } else {
                            0
                        }
                    };
                    let min_f = pr.min_filter;
                    let mip = if matches!(min_f, GL_NEAREST_MIPMAP_NEAREST | GL_LINEAR_MIPMAP_NEAREST) {
                        1
                    } else if matches!(min_f, GL_NEAREST_MIPMAP_LINEAR | GL_LINEAR_MIPMAP_LINEAR) {
                        2
                    } else {
                        0
                    };
                    let min_lin = matches!(min_f, GL_LINEAR | GL_LINEAR_MIPMAP_NEAREST | GL_LINEAR_MIPMAP_LINEAR);
                    wv = wrap(pr.wrap_s)
                        | (wrap(pr.wrap_t) << 2)
                        | (wrap(pr.wrap_r) << 4)
                        | if pr.mag_filter == GL_LINEAR { 64 } else { 0 }
                        | if min_lin { 128 } else { 0 }
                        | (mip << 8)
                        | ((((pr.compare_func.wrapping_sub(GL_NEVER)) & 7) as i32) << 10)
                        | if pr.reduction_mode == GL_MIN { 1 << 13 } else if pr.reduction_mode == GL_MAX { 2 << 13 } else { 0 };
                }
                put(off + 28, wv.to_le_bytes());
                let lods = pr.map_or([-1000.0f32, 1000.0], |p| [p.min_lod, p.max_lod]);
                put(off + 32, lods[0].to_le_bytes());
                put(off + 36, lods[1].to_le_bytes());
                // l.z: the texture unit (the handle value of a bound sampler converted to a bindless value).
                put(off + 40, (s.unit as u32).to_le_bytes());
            }
        }
    }

    /// The slot of a program's default uniform block (with the draw header) in the upload arena (TS `uniformSlot`).
    /// Slots are cached per program while its uniform data, the header and the arena epoch are unchanged. `t`: the
    /// share group's tables, locked by the caller.
    pub(crate) fn uniform_slot(&mut self, t: &mut ShareTables, prog: u32, header: &[i32; HEADER_WORDS]) -> GlResult<u64> {
        Ok(self.uniform_slot_sync(t, prog, header, true, true, 0)?.offset)
    }

    /// The same slot lookup for a preserved core draw after only direct default-uniform writes; sampler state,
    /// subroutines and compatibility overrides are guaranteed unchanged by the preserving API scope.
    pub(crate) fn uniform_slot_preserved(&mut self, t: &mut ShareTables, prog: u32, header: &[i32; HEADER_WORDS]) -> GlResult<u64> {
        Ok(self.uniform_slot_sync(t, prog, header, false, false, 0)?.offset)
    }

    /// [`Context::uniform_slot`] with the program's sampler state records given (`samplers`, every byte of them, as
    /// [`Context::sampler_state_bytes`] computed them for the same textures, samplers and parameters).
    pub(crate) fn uniform_slot_with_samplers(&mut self, t: &mut ShareTables, prog: u32, header: &[i32; HEADER_WORDS], samplers: &[(usize, [u8; 4])]) -> GlResult<u64> {
        apply_sampler_state_bytes(t, prog, samplers);
        Ok(self.uniform_slot_sync(t, prog, header, true, false, 0)?.offset)
    }

    /// The three lookups above for a stage module whose default block binding is an array of per-draw records
    /// (`stride`: their size; 0: a block of its own, as above): with a stride, the block is a record in the window of
    /// records being filled (see [`DefaultSlot`]).
    pub(crate) fn default_slot(&mut self, t: &mut ShareTables, prog: u32, header: &[i32; HEADER_WORDS], sync: SlotSync, stride: u32) -> GlResult<DefaultSlot> {
        match sync {
            SlotSync::Full => self.uniform_slot_sync(t, prog, header, true, true, stride),
            SlotSync::Preserved => self.uniform_slot_sync(t, prog, header, false, false, stride),
            SlotSync::Samplers(b) => {
                apply_sampler_state_bytes(t, prog, b);
                self.uniform_slot_sync(t, prog, header, true, false, stride)
            }
            SlotSync::Records(r) => {
                apply_sampler_records(t, prog, r);
                self.uniform_slot_sync(t, prog, header, true, false, stride)
            }
        }
    }

    /// `synchronize`: the subroutine states and compatibility built-ins are written first; `samplers`: the sampler
    /// state records too. `record`: the stride of per-draw records (0: a block of its own).
    fn uniform_slot_sync(&mut self, t: &mut ShareTables, prog: u32, header: &[i32; HEADER_WORDS], synchronize: bool, samplers: bool, record: u32) -> GlResult<DefaultSlot> {
        if samplers {
            self.update_sampler_states(t, prog);
        }
        if synchronize {
            self.programs.update_subroutine_states(t, prog);
            // Compatibility: the built-in uniforms and the ARB / ATI program parameters (TS `uniformSlot` overrides).
            self.uniform_slot_pre(t, prog);
        }
        let version = match t.program_opt(prog) {
            Some(p) => p.uniform_version,
            None => return Err(GlError::invalid_operation("uniform slot: not a program")),
        };
        let data_len = t.program_opt(prog).map_or(0, |p| p.uniform_data.len());
        let bytes_len = data_len.max(HEADER_WORDS * 4);
        let write = |bytes: &mut [u8], marker: bool| {
            if let Some(data) = t.program_opt(prog).map(|p| p.uniform_data.as_slice()) {
                bytes[..data.len()].copy_from_slice(data);
            }
            for (i, w) in header.iter().enumerate() {
                bytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
            bytes[HDR_RECORDS_WORD * 4..HDR_RECORDS_WORD * 4 + 4].copy_from_slice(&u32::from(marker).to_le_bytes());
        };
        if record != 0 && self.draw.gpu_header.is_none() && bytes_len <= record as usize {
            // A record of the window being filled: the same one while nothing changed and the window is current.
            let window = self.draw.record_window.filter(|w| w.epoch == self.draw.arena_epoch);
            if let (Some(c), Some(w)) = (self.draw.uniform_slots.get(&prog), window) {
                if c.version == version && c.header == *header && c.epoch == self.draw.arena_epoch && c.record.is_some_and(|r| r.0 == w.id) {
                    return Ok(DefaultSlot { offset: c.offset, rec: c.record.map(|r| r.1) });
                }
            }
            let (base, rec, id) = self.record_write(record as usize, bytes_len, |b| write(b, true))?;
            let slot = UniformSlot { version, header: *header, epoch: self.draw.arena_epoch, offset: base, record: Some((id, rec)) };
            match self.draw.uniform_slots.get_mut(&prog) {
                Some(c) => *c = slot,
                None => {
                    self.draw.uniform_slots.insert(prog, slot);
                }
            }
            return Ok(DefaultSlot { offset: base, rec: Some(rec) });
        }
        // The slot of an unchanged block (not a GPU-written header's: that one has a slot of its own).
        if self.draw.gpu_header.is_none() {
            if let Some(c) = self.draw.uniform_slots.get(&prog) {
                if c.version == version && c.header == *header && c.epoch == self.draw.arena_epoch && c.record.is_none() {
                    return Ok(DefaultSlot { offset: c.offset, rec: None });
                }
            }
        }
        let align = 256.max(self.adapter.limits().min_uniform_buffer_offset_alignment).max(self.adapter.limits().min_storage_buffer_offset_alignment) as usize;
        if self.draw.gpu_header.is_some() {
            // GPU-written indirect command: a slot of its own whose base vertex / base instance the GPU writes.
            let off = self.arena_write_with_or_flush(bytes_len, align, |b| write(b, false))?;
            self.draw.uniform_slots.remove(&prog);
            if let Some(ic) = self.draw.gpu_header.clone() {
                use super::types::PatchWrite;
                let w = (off >> 2) as u32;
                self.queue_indirect_patch(
                    &ic,
                    vec![
                        PatchWrite { dst: 0, word: w, expr: "bitcast<u32>(bv)".into() },
                        PatchWrite { dst: 0, word: w + 1, expr: "bi".into() },
                    ],
                    Vec::new(),
                );
            }
            return Ok(DefaultSlot { offset: off, rec: None });
        }
        let off = self.arena_write_with_or_flush(bytes_len, align, |b| write(b, false))?;
        let slot = UniformSlot { version, header: *header, epoch: self.draw.arena_epoch, offset: off, record: None };
        match self.draw.uniform_slots.get_mut(&prog) {
            Some(c) => *c = slot,
            None => {
                self.draw.uniform_slots.insert(prog, slot);
            }
        }
        Ok(DefaultSlot { offset: off, rec: None })
    }

    /// Writes a record of `stride` bytes (`bytes` of them filled by `write`) into the window of per-draw records being
    /// filled, or a new one (see [`DefaultSlot`]). Returns the window's offset, the record's index and the window's id.
    pub(crate) fn record_write(&mut self, stride: usize, bytes: usize, write: impl FnOnce(&mut [u8])) -> GlResult<(u64, u32, u64)> {
        let window = self.draw.record_window.filter(|w| w.epoch == self.draw.arena_epoch);
        let (w, at) = match window.map(|w| (w, (w.used as usize).next_multiple_of(stride))) {
            Some((w, at)) if at + stride <= RECORD_WINDOW => (w, at),
            _ => {
                let align = 256.max(self.adapter.limits().min_uniform_buffer_offset_alignment) as usize;
                let base = self.arena_alloc_or_flush_locked(RECORD_WINDOW, align)?;
                self.draw.record_windows += 1;
                (RecordWindow { epoch: self.draw.arena_epoch, base, used: 0, id: self.draw.record_windows }, 0)
            }
        };
        self.stream.arena_fill(w.base + at as u64, bytes, write);
        self.draw.record_window = Some(RecordWindow { used: (at + stride) as u32, ..w });
        Ok((w.base, (at / stride) as u32, w.id))
    }

    /// [`Context::arena_alloc_or_flush`] that fails instead of submitting while the share group's tables are locked.
    fn arena_alloc_or_flush_locked(&mut self, bytes: usize, align: usize) -> GlResult<u64> {
        if let Some(o) = self.stream.arena_alloc(bytes, align) {
            return Ok(o);
        }
        if self.draw.share_locked {
            return Err(GlError::out_of_memory("the upload arena is full"));
        }
        self.submit();
        self.stream.arena_alloc(bytes, align).ok_or_else(|| GlError::out_of_memory("upload too large for the arena"))
    }

    /// Writes `data` into the upload arena (TS `arenaWrite`): submits and retries when the arena is full.
    pub(crate) fn arena_write_or_flush(&mut self, data: &[u8], align: usize) -> GlResult<u64> {
        if let Some(o) = self.stream.arena_write(data, align) {
            return Ok(o);
        }
        if self.draw.share_locked {
            return Err(GlError::out_of_memory("the upload arena is full"));
        }
        self.submit();
        self.stream.arena_write(data, align).ok_or_else(|| GlError::out_of_memory("upload too large for the arena"))
    }

    pub(crate) fn arena_write_with_or_flush(&mut self, bytes: usize, align: usize, mut write: impl FnMut(&mut [u8])) -> GlResult<u64> {
        if let Some(o) = self.stream.arena_write_with(bytes, align, &mut write) {
            return Ok(o);
        }
        if self.draw.share_locked {
            return Err(GlError::out_of_memory("the upload arena is full"));
        }
        self.submit();
        self.stream.arena_write_with(bytes, align, write).ok_or_else(|| GlError::out_of_memory("upload too large for the arena"))
    }

    /// Reserves `bytes` of arena space (TS `arenaAlloc`): submits and retries when the arena is full.
    pub(crate) fn arena_alloc_or_flush(&mut self, bytes: usize, align: usize) -> GlResult<u64> {
        if let Some(o) = self.stream.arena_alloc(bytes, align) {
            return Ok(o);
        }
        self.submit();
        self.stream.arena_alloc(bytes, align).ok_or_else(|| GlError::out_of_memory("upload too large for the arena"))
    }

    /// Transient data read by commands recorded from now on (client indices, expanded index lists): in the upload
    /// arena, or, too large for it, in a buffer of its own released after the next submission (TS `transientWrite`).
    /// Returns the buffer and the offset.
    pub(crate) fn transient_write(&mut self, data: &[u8], align: usize) -> (BufferId, u64) {
        let padded;
        let d = if data.len() % 4 != 0 {
            let mut v = data.to_vec();
            v.resize(data.len().next_multiple_of(4), 0);
            padded = v;
            &padded[..]
        } else {
            data
        };
        // Arena space stays in reserve for what the draw writes after this (uniform records, more transient data):
        // an arena write that finds the arena full submits, which would release the temporary buffers and make the
        // arena offsets of the draw being encoded stale. Data that does not leave the reserve gets a buffer of its own,
        // and the next command submits (a full arena is emptied between draws, never inside one).
        const RESERVE: usize = ARENA_DRAW_RESERVE;
        self.draw.transient_live = true;
        if d.len() <= gpu::ARENA_SIZE / 2 && d.len() + align + RESERVE <= self.stream.arena_remaining() {
            if let Some(off) = self.stream.arena_write(d, align) {
                return (self.stream.arena_buffer(), off);
            }
        }
        self.stream.want_flush();
        let b = self.stream.temp_buffer("Twilight transient upload", d.len() as u64, buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::INDEX | buffer_usage::VERTEX | buffer_usage::STORAGE | buffer_usage::UNIFORM);
        self.adapter.write_buffer(b, 0, d);
        (b, 0)
    }

    /// A 1x1 storage texture view of the given format and dimension (`None` if the format cannot be stored). `slot`
    /// (the shader binding) keeps writable dummies of one draw distinct: WebGPU forbids aliasing writable storage
    /// texture bindings (TS `dummyStorageView`). Storage support is decided from the format table (the TS used a
    /// validation error scope).
    pub(crate) fn dummy_storage_view(&mut self, format: &str, dim: ViewDimension, slot: &str) -> Option<TextureViewId> {
        let key = format!("{format}:{}:{slot}", dim.as_str());
        if let Some(v) = self.draw.dummy_storage_views.get(&key) {
            return *v;
        }
        let view = self.create_dummy_storage_view(format, dim);
        self.draw.dummy_storage_views.insert(key, view);
        view
    }

    fn create_dummy_storage_view(&mut self, format: &str, dim: ViewDimension) -> Option<TextureViewId> {
        let f = texture_format_by_name(format)?;
        let features = self.adapter.features();
        let access = crate::formats::gpu_desc(f).storage;
        let ok = access != crate::formats::StorageAccess::None
            || (features.has(gpu::Feature::TextureFormatsTier1) && crate::programs::modules::TIER1_STORAGE_FORMATS.contains(&format))
            || (features.has(gpu::Feature::Bgra8UnormStorage) && f == TextureFormat::Bgra8Unorm);
        if !ok {
            return None;
        }
        let tex = self.adapter.create_texture(&TextureDesc {
            label: "dummy storage image",
            size: gpu::Extent3d::d2(1, 1),
            mip_level_count: 1,
            sample_count: 1,
            dimension: if dim == ViewDimension::D3 { TextureDimension::D3 } else { TextureDimension::D2 },
            format: f,
            usage: texture_usage::STORAGE_BINDING,
            view_formats: Vec::new(),
        });
        let view = self.adapter.create_texture_view(tex, &TextureViewDesc { dimension: Some(dim), ..TextureViewDesc::default() });
        // The view is cached for the context's lifetime: its texture lives as long (releasing it after the first
        // submit destroyed it under the cached view).
        Some(view)
    }

    /// A zeroed buffer of at least `size` bytes standing in for an unbound uniform / storage / vertex buffer (TS
    /// `dummyBuffer`).
    pub(crate) fn dummy_buffer(&mut self, size: u64) -> BufferId {
        let s = size.max(256).div_ceil(256) * 256;
        if let Some(b) = self.draw.dummy_buffers.get(&s) {
            return *b;
        }
        let b = self.adapter.create_buffer(&BufferDesc {
            label: "dummy buffer",
            size: s,
            usage: buffer_usage::UNIFORM | buffer_usage::STORAGE | buffer_usage::VERTEX | buffer_usage::COPY_DST,
        });
        self.draw.dummy_buffers.insert(s, b);
        b
    }

    /// Brings buffer textures sampled by these stages up to date. Their copies are encoded outside render passes,
    /// so this runs before a draw opens its pass (TS `syncSampledBufferTextures`).
    pub(crate) fn sync_sampled_buffer_textures(&mut self, progs: &[u32]) {
        let mut names: Vec<u32> = Vec::new();
        {
            let share = self.share_ref();
            let t = share.lock();
            for &p in progs {
                let Some(l) = t.program_opt(p).and_then(|x| x.layout.as_ref()) else { continue };
                for s in &l.samplers {
                    if s.ty.dim != gl_shader::types::SamplerDim::Buffer {
                        continue;
                    }
                    if let Some(tex) = self.unit_texture(&t, s.unit, GL_TEXTURE_BUFFER) {
                        names.push(tex.name);
                    }
                }
                for im in &l.images {
                    if let Some((tex, _)) = self.image_unit_texture(&t, im.unit) {
                        if tex.target == GL_TEXTURE_BUFFER {
                            names.push(tex.name);
                        }
                    }
                }
            }
        }
        for n in names {
            self.sync_buffer_texture(n);
        }
    }
}

/// [`apply_sampler_state_bytes`] of the records of a draw template (every byte of them): nothing to do when they are
/// the ones the program's uniform data got last (the same records: `Program::sampler_records`).
pub(crate) fn apply_sampler_records(t: &mut ShareTables, prog: u32, records: &std::sync::Arc<[(usize, [u8; 4])]>) {
    if t.program_opt(prog).and_then(|p| p.sampler_records.as_ref()).is_some_and(|r| std::sync::Arc::ptr_eq(r, records)) {
        return;
    }
    apply_sampler_state_bytes(t, prog, records);
    if let Some(p) = t.program_opt_mut(prog) {
        p.sampler_records = Some(records.clone());
    }
}

/// Writes the sampler state bytes `writes` into a program's uniform data, moving its uniform version when one differs.
pub(crate) fn apply_sampler_state_bytes(t: &mut ShareTables, prog: u32, writes: &[(usize, [u8; 4])]) {
    let Some(p) = t.program_opt_mut(prog) else { return };
    p.sampler_records = None;
    let mut changed = false;
    for (at, b) in writes {
        if let Some(s) = p.uniform_data.get_mut(*at..*at + 4) {
            if s != b {
                s.copy_from_slice(b);
                changed = true;
            }
        }
    }
    if changed {
        p.uniform_version += 1;
    }
}
