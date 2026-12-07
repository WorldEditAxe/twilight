//! Internal programs and draws behind pixel rectangles (port of `src/gl/compat/internal-draw.ts`): the GLSL of the
//! pixel rectangle fragments, internal textures holding unpacked pixel groups as floats, the pixel maps as a
//! texture, `withInternalDraw` (the state of an internal draw, saved and restored), `drawRect`, `pixelProgram`,
//! `pixelFragmentProgram` / `pixelFragmentOps` and `drawPixelRect`.
//!
//! Internal textures live in the share group's texture table under names at or above [`INTERNAL_TEXTURE_BASE`]
//! (like the internal programs, the application cannot name them) and are bound on the highest texture units of the
//! draw. The internal vertex array (no attributes) has a name of its own in the context's vertex array table.

use gpu::Extent3d;
use gl_shader::arbprogram::ArbKind;
use gl_shader::ff::{ff_pixel_function, FFFragmentKey};

use super::pixel_transfer::{MAX_PIXEL_MAP_TABLE, PIXEL_MAPS};
use crate::draw::DrawOpts;
use crate::enums::*;
use crate::state::fragment_ops::StencilFace;
use crate::textures::{LevelInfo, Texture, MAX_TEXTURE_UNITS};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The first name of the internal texture range.
pub(crate) const INTERNAL_TEXTURE_BASE: u32 = 0xC000_0000;
/// The name of the internal (attribute-less) vertex array object.
const INTERNAL_VAO: u32 = 0xFFFF_FF00;

/// TS `PIXEL_VS`.
pub(crate) const PIXEL_VS: &str = r#"#version 460 core
uniform vec4 uRect;
uniform vec2 uFb;
void main() {
  vec2 c = vec2((gl_VertexID & 1) != 0 ? uRect.z : uRect.x, (gl_VertexID & 2) != 0 ? uRect.w : uRect.y);
  gl_Position = vec4(c / uFb * 2.0 - 1.0, 0.0, 1.0);
}"#;

/// Pixel rectangle fragments (glDrawPixels / glCopyPixels / glBitmap) with the pixel transfer operations (GL 4.6
/// compatibility 8.4.4 / 18.1): scale and bias, index shift and offset, pixel map lookups. `uImg` holds the unpacked
/// groups as floats (indices as values). Modes: 0 RGBA, 1 color index (to RGBA through the I_TO_* maps), 2 depth,
/// 3 stencil bit pass (discards fragments whose index has bit uIndex.z clear; -1: none), 4 bitmap (TS `PIXEL_FS`).
pub(crate) const PIXEL_FS: &str = r#"#version 460 core
uniform sampler2D uImg;
uniform sampler2D uMaps;
uniform vec4 uOrigin;
uniform ivec4 uInfo;
uniform vec4 uScale;
uniform vec4 uBias;
uniform vec4 uDepthTx;
uniform ivec4 uIndex;
uniform ivec4 uMapSizeA;
uniform ivec4 uMapSizeB;
uniform ivec4 uMapSizeC;
uniform vec4 uRasterColor;
layout(location = 0) out vec4 oColor[8];

float mapIndex(int row, int size, float idx) {
  int i = int(floor(idx)) & (size - 1);
  return texelFetch(uMaps, ivec2(i, row), 0).r;
}
float mapColor(int row, int size, float c) {
  int i = int(round(clamp(c, 0.0, 1.0) * float(size - 1)));
  return texelFetch(uMaps, ivec2(i, row), 0).r;
}
float shiftIndex(float v) {
  return v * exp2(float(uIndex.x)) + float(uIndex.y);
}
void main() {
  vec2 t = (gl_FragCoord.xy - uOrigin.xy) / uOrigin.zw;
  ivec2 tc = ivec2(floor(t));
  if (tc.x < 0 || tc.y < 0 || tc.x >= uInfo.x || tc.y >= uInfo.y) discard;
  vec4 v = texelFetch(uImg, tc, 0);
  int mode = uInfo.z;
  int flags = uInfo.w;
  vec4 color = uRasterColor;
  float depth = uDepthTx.z;
  if (mode == 0) {
    color = v * uScale + uBias;
    if ((flags & 1) != 0) {
      color = vec4(mapColor(6, uMapSizeB.z, color.r), mapColor(7, uMapSizeB.w, color.g),
                   mapColor(8, uMapSizeC.x, color.b), mapColor(9, uMapSizeC.y, color.a));
    }
  } else if (mode == 1) {
    float i = shiftIndex(v.r);
    color = vec4(mapIndex(2, uMapSizeA.z, i), mapIndex(3, uMapSizeA.w, i), mapIndex(4, uMapSizeB.x, i), mapIndex(5, uMapSizeB.y, i));
  } else if (mode == 2) {
    depth = clamp(v.r * uDepthTx.x + uDepthTx.y, 0.0, 1.0);
  } else if (mode == 3) {
    float s = shiftIndex(v.r);
    if ((flags & 2) != 0) s = mapIndex(1, uMapSizeA.y, s);
    int si = int(floor(s));
    if (uIndex.z >= 0 && ((si >> uIndex.z) & 1) == 0) discard;
  } else {
    if (v.r == 0.0) discard;
  }
  gl_FragDepth = depth;
  for (int k = 0; k < 8; k++) oColor[k] = color;
}"#;

const FRAG_DEPTH_LINE: &str = "  gl_FragDepth = depth;\n";
const FILL_COLORS_LINE: &str = "  for (int k = 0; k < 8; k++) oColor[k] = color;";

/// The kind of a pixel rectangle (TS `drawPixelRect` `kind`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PixelKind {
    Rgba,
    Index,
    Depth,
    Stencil,
    DepthStencil,
    Bitmap,
}

/// Fixed-function fragment processing of pixel rectangles (TS `PixelFragmentOps`): GLSL defining
/// `vec4 _ff_pixel(vec4)` and the sampled units.
pub(crate) struct PixelFragmentOps {
    pub key: String,
    pub source: String,
    pub units: Vec<usize>,
}

/// An ARB fragment program for pixel rectangles (TS `PixelFragmentProgram`).
pub(crate) struct PixelFragmentProgram {
    pub key: String,
    pub glsl: String,
    /// The ARB program object (parameters of the combined program).
    pub obj: u32,
}

/// Extra options of [`Context::with_internal_draw`] (TS `extra`).
#[derive(Default)]
pub(crate) struct InternalDrawExtra<'a> {
    /// Capabilities disabled besides the standard set.
    pub disable: &'a [GLenum],
    /// Draw into this framebuffer instead of the bound one.
    pub draw_framebuffer: Option<u32>,
}

/// State of the internal draws of a context.
#[derive(Default)]
pub(crate) struct InternalDrawState {
    next_texture: u32,
    vao_ready: bool,
    /// The pixel maps texture (TS `pixelMapsTexture`) and the maps it holds.
    maps: Option<(u32, Vec<Vec<f32>>)>,
}

/// Replaces whole-identifier occurrences of `from` in `s`.
fn replace_ident(s: &str, from: &str, to: &str) -> String {
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    let mut prev: Option<char> = None;
    while let Some(i) = rest.find(from) {
        let before = if i == 0 { prev } else { rest[..i].chars().next_back() };
        let after = rest[i + from.len()..].chars().next();
        let ok = !before.is_some_and(is_id) && !after.is_some_and(is_id);
        out.push_str(&rest[..i]);
        out.push_str(if ok { to } else { from });
        prev = from.chars().next_back();
        rest = &rest[i + from.len()..];
    }
    out.push_str(rest);
    out
}

impl Context {
    // -- internal objects

    /// Creates the internal vertex array (no attributes) on first use and returns its name (TS `internalVao`).
    fn internal_vao(&mut self) -> u32 {
        if !self.compat.pixdraw.vao_ready {
            self.vertex.vaos.reserve(INTERNAL_VAO);
            self.vertex.vaos.insert(INTERNAL_VAO, crate::vertex::VertexArray::new());
            self.compat.pixdraw.vao_ready = true;
        }
        INTERNAL_VAO
    }

    /// An internal (unnamed) 2D RGBA32F texture, nearest filtered, single level, without contents (TS
    /// `internalTexture`, which takes the format as a parameter; every caller used RGBA32F).
    pub(crate) fn internal_texture_object(&mut self, width: u32, height: u32) -> GlResult<Texture> {
        let (w, h) = (width.max(1), height.max(1));
        let info = crate::formats::format_info(GL_RGBA32F, self.adapter.features()).ok_or_else(|| GlError::invalid_operation("RGBA32F is not available"))?;
        let st = &mut self.compat.pixdraw;
        st.next_texture = st.next_texture.wrapping_add(1);
        let name = INTERNAL_TEXTURE_BASE + (st.next_texture & 0x0fff_ffff);
        let mut tex = Texture::new(name, 0);
        tex.init_target(GL_TEXTURE_2D);
        tex.params.min_filter = GL_NEAREST;
        tex.params.mag_filter = GL_NEAREST;
        tex.params.wrap_s = GL_CLAMP_TO_EDGE;
        tex.params.wrap_t = GL_CLAMP_TO_EDGE;
        self.create_gpu_texture(&mut tex, &info, Extent3d { width: w, height: h, depth_or_array_layers: 1 }, 1, 1)?;
        tex.set_level_info(0, LevelInfo::new(w, h, 1, GL_RGBA32F));
        Ok(tex)
    }

    /// Puts a texture object into the share group's table (internal name) and returns the name.
    pub(crate) fn internal_texture_register(&mut self, tex: Texture) -> u32 {
        let name = tex.name;
        let mut t = self.share.lock();
        t.textures.reserve(name);
        t.textures.insert(name, tex);
        name
    }

    /// An internal RGBA32F texture without contents (TS `internalTexture`); returns its name.
    pub(crate) fn internal_texture(&mut self, width: u32, height: u32) -> GlResult<u32> {
        let tex = self.internal_texture_object(width, height)?;
        Ok(self.internal_texture_register(tex))
    }

    /// Uploads float RGBA groups (row 0 first) into an internal RGBA32F texture (TS `floatTexture`); returns its
    /// name.
    pub(crate) fn float_texture(&mut self, values: &[f32], width: u32, height: u32) -> GlResult<u32> {
        let (w, h) = (width.max(1), height.max(1));
        let mut tex = self.internal_texture_object(w, h)?;
        let mut bytes: Vec<u8> = Vec::with_capacity(w as usize * h as usize * 16);
        for i in 0..w as usize * h as usize * 4 {
            bytes.extend_from_slice(&values.get(i).copied().unwrap_or(0.0).to_le_bytes());
        }
        self.write_texels(&mut tex, 0, gpu::Origin3d { x: 0, y: 0, z: 0 }, Extent3d { width: w, height: h, depth_or_array_layers: 1 }, &bytes, None, "internal texture")?;
        Ok(self.internal_texture_register(tex))
    }

    /// Releases an internal texture (TS `retire(tex.gpu)`).
    pub(crate) fn release_internal_texture(&mut self, name: u32) {
        let share = self.share_ref();
        let tex = share.lock().textures.remove(name);
        self.textures.unbind_texture(name);
        if let Some(mut t) = tex {
            t.release(&mut self.stream);
        }
    }

    /// The pixel maps as an R32F-in-RGBA32F texture, one row per map (TS `mapsTexture`); cached until a map changes.
    pub(crate) fn maps_texture(&mut self) -> GlResult<u32> {
        let maps: Vec<Vec<f32>> = self.compat.pixel.maps.to_vec();
        if let Some((name, held)) = &self.compat.pixdraw.maps {
            if *held == maps {
                return Ok(*name);
            }
        }
        if let Some((old, _)) = self.compat.pixdraw.maps.take() {
            self.release_internal_texture(old);
        }
        let mut data = vec![0f32; MAX_PIXEL_MAP_TABLE * PIXEL_MAPS.len() * 4];
        for (row, m) in maps.iter().enumerate() {
            for (i, v) in m.iter().enumerate().take(MAX_PIXEL_MAP_TABLE) {
                data[(row * MAX_PIXEL_MAP_TABLE + i) * 4] = *v;
            }
        }
        let name = self.float_texture(&data, MAX_PIXEL_MAP_TABLE as u32, PIXEL_MAPS.len() as u32)?;
        self.compat.pixdraw.maps = Some((name, maps));
        Ok(name)
    }

    // -- queries

    /// Whether the application supplies the fragment stage (a GLSL program or pipeline with a fragment shader) (TS
    /// `userFragmentStage`).
    pub(crate) fn user_fragment_stage(&self) -> bool {
        self.core_active_stages().fs.is_some()
    }

    /// EXT_texture_integer (compatibility profile, as Mesa): fixed-function fragment processing (no fragment shader)
    /// into an integer color draw buffer is INVALID_OPERATION, for draws, glBegin and the pixel rectangle commands
    /// (TS `ffIntegerError`).
    pub(crate) fn ff_integer_error(&self, func: &str) -> Option<GlError> {
        if !self.is_compat() || self.draw.internal_depth > 0 || self.user_fragment_stage() {
            return None;
        }
        let fb = self.framebuffers.draw;
        if fb == 0 {
            return None;
        }
        let f = self.framebuffers.get(fb)?;
        let dbs = f.draw_buffers;
        let mut attachments = Vec::new();
        for db in dbs {
            if (GL_COLOR_ATTACHMENT0..GL_COLOR_ATTACHMENT0 + 32).contains(&db) {
                attachments.push(db - GL_COLOR_ATTACHMENT0);
            }
        }
        let share = self.share_ref();
        let t = share.lock();
        let f = self.framebuffers.get(fb)?;
        for i in attachments {
            let Some(a) = f.color.get(i as usize).copied().flatten() else { continue };
            if let Some(ai) = crate::framebuffers::targets::attachment_info(&t, &a) {
                if matches!(ai.info.map(|i| i.kind), Some(crate::formats::ComponentKind::Sint | crate::formats::ComponentKind::Uint)) {
                    return Some(GlError::invalid_operation(format!("{func}: fixed-function fragment processing into an integer color buffer")));
                }
            }
        }
        None
    }

    // -- the state of an internal draw

    /// Runs `f` (internal draws) with the state of an internal draw: the internal program and vertex array,
    /// textures on the highest units, fill mode without culling / polygon offset / smoothing, a viewport covering
    /// the target, the default clip control and depth range. Everything is restored afterwards (TS `withInternalDraw`).
    /// `f` receives the target's size. Errors: the target framebuffer is incomplete.
    pub(crate) fn with_internal_draw(
        &mut self,
        prog: u32,
        textures: &[u32],
        extra: &InternalDrawExtra<'_>,
        f: impl FnOnce(&mut Context, u32, u32) -> GlResult<()>,
    ) -> GlResult<()> {
        let units: Vec<usize> = (0..textures.len()).map(|i| MAX_TEXTURE_UNITS - 1 - i).collect();
        let fb = extra.draw_framebuffer.unwrap_or(self.framebuffers.draw);
        let t = self.fb_targets(fb, None).map_err(|_| GlError::invalid_framebuffer_operation("framebuffer incomplete"))?;
        let vao = self.internal_vao();
        let saved_state = self.state.clone();
        let saved_program = self.programs.current_program;
        let saved_pipeline = self.programs.current_pipeline;
        let saved_vao = self.vertex.bound;
        let saved_layer = self.draw.layer_override;
        let saved_gs = self.draw.gs_filter;
        let saved_fb = self.framebuffers.draw;
        let saved_units: Vec<(u32, u32)> = units.iter().map(|&u| (self.textures.bound_name(u, GL_TEXTURE_2D), self.textures.sampler_name(u))).collect();
        self.draw.internal_depth += 1;
        self.programs.current_program = prog;
        self.programs.current_pipeline = 0;
        self.vertex.bound = vao;
        let (w, h) = (t.width, t.height);
        let vp = [0.0, 0.0, w as f32, h as f32];
        let s = &mut self.state;
        s.raster.polygon_mode = GL_FILL;
        s.viewport = vp;
        s.vp.viewports[0] = vp;
        s.vp.depth_range = [0.0, 1.0];
        s.vp.depth_ranges[0] = [0.0, 1.0];
        s.raster.clip_origin = GL_LOWER_LEFT;
        s.raster.clip_depth_mode = GL_NEGATIVE_ONE_TO_ONE;
        self.draw.layer_override = None;
        self.draw.gs_filter = None;
        let mut disable: Vec<GLenum> = vec![GL_CULL_FACE, GL_POLYGON_OFFSET_FILL, GL_PROGRAM_POINT_SIZE, GL_POLYGON_SMOOTH];
        disable.extend((0..8).map(|i| GL_CLIP_DISTANCE0 + i));
        disable.extend_from_slice(extra.disable);
        for c in disable {
            self.internal_disable(c);
        }
        self.framebuffers.draw = fb;
        for (i, &u) in units.iter().enumerate() {
            self.textures.set_bound(u, GL_TEXTURE_2D, textures[i]);
            self.textures.set_sampler(u, 0);
        }
        let r = f(self, w, h);
        // Restore.
        self.draw.internal_depth -= 1;
        self.programs.current_program = saved_program;
        self.programs.current_pipeline = saved_pipeline;
        self.vertex.bound = saved_vao;
        self.draw.layer_override = saved_layer;
        self.draw.gs_filter = saved_gs;
        self.framebuffers.draw = saved_fb;
        self.state = saved_state;
        for (i, &u) in units.iter().enumerate() {
            let (tex, smp) = saved_units[i];
            self.textures.set_bound(u, GL_TEXTURE_2D, tex);
            self.textures.set_sampler(u, smp);
        }
        r
    }

    /// Disables a capability for the duration of an internal draw (`GL_BLEND` for every draw buffer).
    pub(crate) fn internal_disable(&mut self, cap: GLenum) {
        if cap == GL_BLEND {
            for b in &mut self.state.frag.blend {
                b.enabled = false;
            }
        } else {
            self.state.set_cap(cap, false);
        }
        if cap == GL_SCISSOR_TEST {
            self.state.vp.scissor_tests = [false; crate::state::MAX_VIEWPORTS];
        }
    }

    /// Draws an axis-aligned window-space rectangle with the current internal program (TS `drawRect`).
    pub(crate) fn draw_rect(&mut self, func: &str, prog: u32, x0: f64, y0: f64, x1: f64, y1: f64, fbw: u32, fbh: u32) -> GlResult<()> {
        self.set_internal_uniform_f(prog, "uRect", &[x0.min(x1) as f32, y0.min(y1) as f32, x0.max(x1) as f32, y0.max(y1) as f32]);
        self.set_internal_uniform_f(prog, "uFb", &[fbw as f32, fbh as f32]);
        self.draw(func, GL_TRIANGLE_STRIP, DrawOpts { first: 0, count: 4, skip_accounting: true, ..Default::default() })
    }

    // -- fragment processing of the pixel rectangles

    /// Fixed-function fragment operations applying to pixel rectangles (TS `pixelFragmentOps` of the compatibility
    /// layer): texturing, color sum and fog of the current state, when no program is in use.
    pub(crate) fn pixel_fragment_ops(&mut self) -> Option<PixelFragmentOps> {
        if !self.is_compat() || self.programs.current_program != 0 || self.programs.current_pipeline != 0 {
            return None;
        }
        let k: FFFragmentKey = self.ff_fragment_key();
        if k.units.is_empty() && k.fog == 0 && !k.color_sum {
            return None;
        }
        let mut units: Vec<usize> = Vec::new();
        for u in k.units.iter().chain(k.extra_samples.iter()) {
            let u = u.unit.max(0) as usize;
            if !units.contains(&u) {
                units.push(u);
            }
        }
        Some(PixelFragmentOps { key: format!("{k:?}"), source: ff_pixel_function(&k), units })
    }

    /// The enabled ARB fragment program processing pixel rectangle fragments (TS `pixelFragmentProgram` of
    /// `GLContextArbProgram`).
    pub(crate) fn pixel_fragment_program(&mut self) -> Option<PixelFragmentProgram> {
        if !self.is_compat() || self.programs.current_program != 0 || self.programs.current_pipeline != 0 || !self.compat.ff.enabled(super::arb_program::FRAGMENT_PROGRAM_ARB) {
            return None;
        }
        let obj = self.arb_bound(ArbKind::Fp);
        let id = self.arb_current_program(ArbKind::Fp)?;
        let glsl = self.arb_current_glsl(ArbKind::Fp)?;
        Some(PixelFragmentProgram { key: id.to_string(), glsl: glsl.source, obj })
    }

    /// The pixel rectangle program. WebGPU forbids writing frag_depth without a depth attachment, so targets
    /// without a depth buffer use a variant that leaves the depth alone (TS `pixelProgram`). `Err`: the compile /
    /// link log of the generated program (a bug).
    pub(crate) fn pixel_program(&mut self, ff: Option<&PixelFragmentOps>, fp: Option<&PixelFragmentProgram>) -> Result<u32, String> {
        let unit_img = (MAX_TEXTURE_UNITS - 1) as i32;
        let unit_maps = (MAX_TEXTURE_UNITS - 2) as i32;
        let mut samplers: Vec<(String, i32)> = vec![("uImg".into(), unit_img), ("uMaps".into(), unit_maps)];
        let fb = self.framebuffers.draw;
        let depth = self.fb_targets(fb, None).ok().and_then(|t| t.depth).is_some_and(|d| d.info.depth);
        let mut fs = if depth { PIXEL_FS.to_string() } else { PIXEL_FS.replace(FRAG_DEPTH_LINE, "") };
        let base_key = if depth { "pixels" } else { "pixels-nodepth" };
        if let Some(fp) = fp {
            // An enabled ARB fragment program processes the pixel fragments (GL 4.6 compatibility 18.1): its GLSL
            // with the fragment attributes it reads (color, secondary color, texture coordinates, fog) taken from
            // the pixel / raster position and its results replacing the fragment's color / depth.
            let bcast = fp.glsl.contains("gl_FragColor");
            let body = match fp.glsl.strip_prefix("#version") {
                Some(r) => r.split_once('\n').map_or("", |(_, rest)| rest).to_string(),
                None => fp.glsl.clone(),
            };
            let mut arb = replace_ident(&body, "main", "_arb_main");
            // (`void main()` only: the replacement above renames the entry point.)
            arb = replace_ident(&arb, "gl_FragColor", "_px_frag[0]");
            arb = replace_ident(&arb, "gl_FragData", "_px_frag");
            arb = replace_ident(&arb, "gl_FragDepth", "_px_depth");
            arb = replace_ident(&arb, "gl_Color", "_px_color");
            arb = replace_ident(&arb, "gl_SecondaryColor", "_px_sec");
            arb = replace_ident(&arb, "gl_TexCoord", "_px_tc");
            arb = replace_ident(&arb, "gl_FogFragCoord", "_px_fog");
            let out_expr = if bcast { "color" } else { "mode != 3 ? _px_frag[k] : color" };
            fs = fs.replacen("#version 460 core", "#version 460 compatibility", 1);
            fs = fs.replacen(
                "float mapIndex(",
                &format!(
                    "vec4 _px_color; vec4 _px_sec; vec4 _px_tc[8]; float _px_fog; vec4 _px_frag[8]; float _px_depth;\nuniform vec4 _px_rtex[8];\nuniform vec4 _px_rsec;\nuniform float _px_rfog;\n{arb}\nfloat mapIndex("
                ),
                1,
            );
            let mut tail = format!(
                "  if (mode != 3) {{\n    _px_color = color; _px_sec = _px_rsec; _px_fog = _px_rfog; _px_depth = depth;\n    for (int k = 0; k < 8; k++) {{ _px_tc[k] = _px_rtex[k]; _px_frag[k] = color; }}\n    _arb_main();\n    color = _px_frag[0];\n    depth = _px_depth;\n  }}\n  for (int k = 0; k < 8; k++) oColor[k] = {out_expr};"
            );
            // (gl_FragDepth from the program's result, after it ran.)
            if depth {
                fs = fs.replacen(FRAG_DEPTH_LINE, "", 1);
                tail.push_str("\n  gl_FragDepth = depth;");
            }
            fs = fs.replacen(FILL_COLORS_LINE, &tail, 1);
            let key = format!("{base_key}-arb:{}", fp.key);
            let p = self.internal_program_dyn(&key, PIXEL_VS, &fs, &samplers)?;
            // The combined program takes the ARB program's parameters.
            self.compat.ffdraw.arb_info.entry(p).or_insert(super::ff_draw::ArbInternal { vertex: false, obj: Some(fp.obj), ati: None });
            return Ok(p);
        }
        let mut key = base_key.to_string();
        if let Some(ff) = ff {
            // Fixed-function texturing / color sum / fog of the fragments (no fragment shader).
            fs = fs.replacen("#version 460 core", "#version 460 compatibility", 1);
            fs = fs.replacen("void main() {", &format!("{}void main() {{", ff.source), 1);
            fs = fs.replacen(FILL_COLORS_LINE, "  if (mode != 3) color = _ff_pixel(color);\n  for (int k = 0; k < 8; k++) oColor[k] = color;", 1);
            for &u in &ff.units {
                samplers.push((format!("_ff_tex{u}"), u as i32));
            }
            key = format!("{key}-ff:{}", ff.key);
        }
        self.internal_program_dyn(&key, PIXEL_VS, &fs, &samplers)
    }

    /// [`Context::internal_program`] with owned sampler names.
    fn internal_program_dyn(&mut self, key: &str, vs: &str, fs: &str, samplers: &[(String, i32)]) -> Result<u32, String> {
        let refs: Vec<(&str, i32)> = samplers.iter().map(|(n, u)| (n.as_str(), *u)).collect();
        self.internal_program(key, vs, fs, &refs)
    }

    /// Draws a pixel rectangle: `img` (an internal texture) holds `width` x `height` groups (RGBA / depth / index in
    /// R), drawn with its lower left corner at window (x, y) scaled by (zx, zy), through the pixel transfer of
    /// `kind` (TS `drawPixelRect`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_pixel_rect(
        &mut self,
        func: &str,
        img: u32,
        width: u32,
        height: u32,
        x: f64,
        y: f64,
        zx: f64,
        zy: f64,
        kind: PixelKind,
        stencil_img: Option<u32>,
    ) -> GlResult<()> {
        self.draw_pixel_rect_clip(func, img, width, height, x, y, zx, zy, kind, stencil_img, None)
    }

    /// [`Context::draw_pixel_rect`] restricted to the window rectangle `clip` (x0, y0, x1, y1) of the image's quad: the
    /// texels are still those of the image at `x`, `y`, `zx`, `zy` (the EXT pixel transform draws the covered runs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_pixel_rect_clip(
        &mut self,
        func: &str,
        img: u32,
        width: u32,
        height: u32,
        x: f64,
        y: f64,
        zx: f64,
        zy: f64,
        kind: PixelKind,
        stencil_img: Option<u32>,
        clip: Option<[f64; 4]>,
    ) -> GlResult<()> {
        let fp = if kind == PixelKind::Stencil { None } else { self.pixel_fragment_program() };
        let ff = if kind == PixelKind::Stencil || fp.is_some() { None } else { self.pixel_fragment_ops() };
        let p = self.pixel_program(ff.as_ref(), fp.as_ref()).map_err(|e| GlError::invalid_operation(format!("{func}: {e}")))?;
        let maps = self.maps_texture()?;
        let t = self.compat.pixel.transfer.clone();
        let u = PixelUniforms {
            p,
            origin: [x as f32, y as f32, zx as f32, zy as f32],
            width: width as i32,
            height: height as i32,
            map_flags: i32::from(t.map_color) | (i32::from(t.map_stencil) << 1),
            scale: t.scale.map(|v| v as f32),
            bias: t.bias.map(|v| v as f32),
            depth_tx: [t.depth_scale as f32, t.depth_bias as f32, self.compat.raster.pos[2] as f32, 0.0],
            sizes: self.compat.pixel.maps.iter().map(|m| m.len() as i32).collect(),
            raster: self.compat.raster.clone(),
            arb: fp.is_some(),
            ff_units: ff.as_ref().map(|f| f.units.clone()),
        };
        let (x1, y1) = (x + zx * f64::from(width), y + zy * f64::from(height));
        let [x0, y0, x1, y1] = clip.unwrap_or([x, y, x1, y1]);
        if kind != PixelKind::Stencil {
            let mode = match kind {
                PixelKind::Rgba => 0,
                PixelKind::Index => 1,
                PixelKind::Bitmap => 4,
                _ => 2,
            };
            let depth_stencil = kind == PixelKind::DepthStencil;
            let (shift, offset) = (t.index_shift, t.index_offset);
            self.with_internal_draw(p, &[img, maps], &InternalDrawExtra::default(), |c, fw, fh| {
                if depth_stencil {
                    // DEPTH_STENCIL writes depth and stencil only (EXT_packed_depth_stencil, as Mesa): the depth values
                    // are written as by a depth test that always passes (subject to the depth write mask).
                    for b in &mut c.state.frag.blend {
                        b.color_mask = [false; 4];
                    }
                    c.state.frag.depth_func = GL_ALWAYS;
                    c.state.set_cap(GL_DEPTH_TEST, true);
                }
                c.set_pixel_uniforms(&u, mode);
                c.set_internal_uniform_i(p, "uIndex", &[shift, offset, -1, 0]);
                c.draw_rect(func, p, x0, y0, x1, y1, fw, fh)
            })?;
            if !depth_stencil {
                return Ok(());
            }
        }
        // Stencil: shaders cannot write stencil values, so the rectangle's stencil is set to 0 and then each bit set
        // by a pass that discards fragments whose index has that bit clear (REPLACE with reference 0xff and a
        // one-bit write mask). Only the scissor test and the front stencil write mask apply (18.1.4).
        let wm = self.state.frag.stencil_front.write_mask & 0xff;
        let (shift, offset) = (t.index_shift, t.index_offset);
        let extra = InternalDrawExtra { disable: &[GL_DEPTH_TEST, GL_BLEND, GL_COLOR_LOGIC_OP, GL_SAMPLE_ALPHA_TO_COVERAGE], draw_framebuffer: None };
        self.with_internal_draw(p, &[stencil_img.unwrap_or(img), maps], &extra, |c, fw, fh| {
            for b in &mut c.state.frag.blend {
                b.color_mask = [false; 4];
            }
            c.state.depth_mask = false;
            c.set_pixel_uniforms(&u, 3);
            c.state.set_cap(GL_STENCIL_TEST, true);
            for bit in -1i32..8 {
                let mask = if bit < 0 { wm } else { wm & (1 << bit) };
                if mask == 0 {
                    continue;
                }
                let face = StencilFace {
                    func: GL_ALWAYS,
                    reference: if bit < 0 { 0 } else { 0xff },
                    value_mask: 0xff,
                    write_mask: mask,
                    fail: GL_REPLACE,
                    zfail: GL_REPLACE,
                    zpass: GL_REPLACE,
                };
                c.state.frag.stencil_front = face;
                c.state.frag.stencil_back = face;
                c.set_internal_uniform_i(p, "uIndex", &[shift, offset, bit, 0]);
                c.draw_rect(func, p, x0, y0, x1, y1, fw, fh)?;
            }
            Ok(())
        })
    }

    /// Sets the uniforms every pixel rectangle mode shares (TS `setCommon`).
    fn set_pixel_uniforms(&mut self, u: &PixelUniforms, mode: i32) {
        let p = u.p;
        let f4 = |v: [f64; 4]| [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32];
        self.set_internal_uniform_f(p, "uOrigin", &u.origin);
        self.set_internal_uniform_i(p, "uInfo", &[u.width, u.height, mode, u.map_flags]);
        self.set_internal_uniform_f(p, "uScale", &u.scale);
        self.set_internal_uniform_f(p, "uBias", &u.bias);
        self.set_internal_uniform_f(p, "uDepthTx", &u.depth_tx);
        self.set_internal_uniform_i(p, "uMapSizeA", &u.sizes[0..4]);
        self.set_internal_uniform_i(p, "uMapSizeB", &u.sizes[4..8]);
        self.set_internal_uniform_i(p, "uMapSizeC", &[u.sizes[8], u.sizes[9], 0, 0]);
        self.set_internal_uniform_f(p, "uRasterColor", &f4(u.raster.color));
        let tex_of = |n: usize| f4(u.raster.tex.get(n).copied().unwrap_or([0.0, 0.0, 0.0, 1.0]));
        if u.arb {
            for n in 0..8 {
                self.set_internal_uniform_f(p, &format!("_px_rtex[{n}]"), &tex_of(n));
            }
            self.set_internal_uniform_f(p, "_px_rsec", &f4(u.raster.secondary));
            self.set_internal_uniform_f(p, "_px_rfog", &[u.raster.distance as f32]);
        }
        if let Some(units) = &u.ff_units {
            for &n in units {
                self.set_internal_uniform_f(p, &format!("_ff_rtex{n}"), &tex_of(n));
            }
            self.set_internal_uniform_f(p, "_ff_rsec", &f4(u.raster.secondary));
            self.set_internal_uniform_f(p, "_ff_rfog", &[u.raster.distance as f32]);
        }
    }
}

/// The values of the pixel rectangle uniforms (plain data: the draw closure needs no borrow of the context).
struct PixelUniforms {
    p: u32,
    origin: [f32; 4],
    width: i32,
    height: i32,
    map_flags: i32,
    scale: [f32; 4],
    bias: [f32; 4],
    depth_tx: [f32; 4],
    sizes: Vec<i32>,
    raster: super::raster_pos::RasterState,
    arb: bool,
    ff_units: Option<Vec<usize>>,
}
