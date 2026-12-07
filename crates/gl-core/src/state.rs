//! Rasterizer-side state of a context: viewport, scissor, clear values, write masks, enables, pixel store.

use crate::context::Profile;
use crate::enums::*;
use crate::query::Value;
use crate::types::*;
use crate::{Context, GlError, GlResult};

pub(crate) mod attrib;
pub(crate) mod enables;
pub(crate) mod fragment_ops;
pub(crate) mod get;
pub(crate) mod raster;
pub(crate) mod viewport;
#[cfg(test)]
mod tests_p4;

pub(crate) use fragment_ops::FragmentOps;
pub(crate) use raster::Raster;
pub(crate) use viewport::Viewports;

/// Draw buffers with their own blend state and color mask (TS `MAX_DRAW_BUFFERS`).
pub(crate) const MAX_DRAW_BUFFERS: usize = crate::framebuffers::MAX_DRAW_BUFFERS;
/// `GL_MAX_VIEWPORTS`.
pub(crate) const MAX_VIEWPORTS: usize = 16;

/// The capabilities of `glEnable` (TS `GLContextDraw.CAPS`; `GL_CLIP_DISTANCE0..7` follow `GL_CLIP_DISTANCE0`).
/// The profile filters them (`enables.rs`: `ES_CAPS`, `DESKTOP_CAPS`).
pub(crate) const CAPS: [GLenum; 42] = [
    GL_SCISSOR_TEST,
    GL_DEPTH_TEST,
    GL_STENCIL_TEST,
    GL_BLEND,
    GL_CULL_FACE,
    GL_DITHER,
    GL_POLYGON_OFFSET_FILL,
    GL_POLYGON_OFFSET_LINE,
    GL_POLYGON_OFFSET_POINT,
    GL_RASTERIZER_DISCARD,
    GL_MULTISAMPLE,
    GL_SAMPLE_ALPHA_TO_COVERAGE,
    GL_SAMPLE_ALPHA_TO_ONE,
    GL_SAMPLE_COVERAGE,
    GL_SAMPLE_SHADING,
    GL_SAMPLE_MASK,
    GL_PRIMITIVE_RESTART,
    GL_PRIMITIVE_RESTART_FIXED_INDEX,
    GL_DEPTH_CLAMP,
    GL_PROGRAM_POINT_SIZE,
    GL_LINE_SMOOTH,
    GL_POLYGON_SMOOTH,
    GL_FRAMEBUFFER_SRGB,
    GL_TEXTURE_CUBE_MAP_SEAMLESS,
    GL_COLOR_LOGIC_OP,
    GL_DEBUG_OUTPUT,
    GL_DEBUG_OUTPUT_SYNCHRONOUS,
    GL_CLIP_DISTANCE0,
    GL_CLIP_DISTANCE0 + 1,
    GL_CLIP_DISTANCE0 + 2,
    GL_CLIP_DISTANCE0 + 3,
    GL_CLIP_DISTANCE0 + 4,
    GL_CLIP_DISTANCE0 + 5,
    GL_CLIP_DISTANCE0 + 6,
    GL_CLIP_DISTANCE0 + 7,
    GL_BLEND_ADVANCED_COHERENT_KHR,
    GL_CONSERVATIVE_RASTERIZATION_INTEL,
    // EXT_depth_bounds_test, AMD_depth_clamp_separate (DEPTH_CLAMP_NEAR / _FAR), INTEL_blackhole_render.
    GL_DEPTH_BOUNDS_TEST_EXT,
    GL_DEPTH_CLAMP_NEAR_AMD,
    GL_DEPTH_CLAMP_NEAR_AMD + 1,
    GL_BLACKHOLE_RENDER_INTEL,
    // EXT_stencil_two_side.
    GL_STENCIL_TEST_TWO_SIDE_EXT,
];
const N_CAPS: usize = CAPS.len();

/// The `glHint` targets: the core ones, then the compatibility profile's (`GL_PERSPECTIVE_CORRECTION_HINT`,
/// `GL_POINT_SMOOTH_HINT`, `GL_FOG_HINT`) and `GL_GENERATE_MIPMAP_HINT`.
const HINTS: [GLenum; 8] = [
    GL_LINE_SMOOTH_HINT,
    GL_POLYGON_SMOOTH_HINT,
    GL_TEXTURE_COMPRESSION_HINT,
    GL_FRAGMENT_SHADER_DERIVATIVE_HINT,
    GL_PERSPECTIVE_CORRECTION_HINT,
    GL_POINT_SMOOTH_HINT,
    GL_FOG_HINT,
    GL_GENERATE_MIPMAP_HINT,
];

/// One pixel store parameter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StoreField {
    Alignment,
    RowLength,
    SkipRows,
    SkipPixels,
    ImageHeight,
    SkipImages,
    SwapBytes,
    LsbFirst,
    /// `GL_{PACK,UNPACK}_COMPRESSED_BLOCK_{WIDTH,HEIGHT,DEPTH,SIZE}` (ARB_compressed_texture_pixel_storage).
    CompressedBlock(usize),
    /// `GL_PACK_INVERT_MESA`: rows of a read are stored bottom to top.
    InvertMesa,
}

/// The `GL_PACK_*` or `GL_UNPACK_*` pixel store state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct PixelStore {
    pub alignment: i32,
    pub row_length: i32,
    pub skip_rows: i32,
    pub skip_pixels: i32,
    pub image_height: i32,
    pub skip_images: i32,
    pub swap_bytes: bool,
    pub lsb_first: bool,
    /// Block width, height, depth and size in bytes of the compressed pixel store (0: the format's own).
    pub compressed_block: [i32; 4],
    /// `GL_PACK_INVERT_MESA` (pack store only).
    pub invert: bool,
}

impl Default for PixelStore {
    fn default() -> Self {
        PixelStore {
            alignment: 4,
            row_length: 0,
            skip_rows: 0,
            skip_pixels: 0,
            image_height: 0,
            skip_images: 0,
            swap_bytes: false,
            lsb_first: false,
            compressed_block: [0; 4],
            invert: false,
        }
    }
}

impl PixelStore {
    fn set(&mut self, f: StoreField, param: GLint) -> GlResult<()> {
        let counted = !matches!(f, StoreField::Alignment | StoreField::SwapBytes | StoreField::LsbFirst | StoreField::InvertMesa);
        if counted && param < 0 {
            return Err(GlError::invalid_value("glPixelStorei: negative parameter"));
        }
        match f {
            StoreField::Alignment => {
                if !matches!(param, 1 | 2 | 4 | 8) {
                    return Err(GlError::invalid_value("glPixelStorei: alignment must be 1, 2, 4 or 8"));
                }
                self.alignment = param;
            }
            StoreField::RowLength => self.row_length = param,
            StoreField::SkipRows => self.skip_rows = param,
            StoreField::SkipPixels => self.skip_pixels = param,
            StoreField::ImageHeight => self.image_height = param,
            StoreField::SkipImages => self.skip_images = param,
            StoreField::SwapBytes => self.swap_bytes = param != 0,
            StoreField::LsbFirst => self.lsb_first = param != 0,
            StoreField::CompressedBlock(i) => self.compressed_block[i] = param,
            StoreField::InvertMesa => self.invert = param != 0,
        }
        Ok(())
    }

    fn get(&self, f: StoreField) -> Value {
        match f {
            StoreField::Alignment => Value::Int(self.alignment.into()),
            StoreField::RowLength => Value::Int(self.row_length.into()),
            StoreField::SkipRows => Value::Int(self.skip_rows.into()),
            StoreField::SkipPixels => Value::Int(self.skip_pixels.into()),
            StoreField::ImageHeight => Value::Int(self.image_height.into()),
            StoreField::SkipImages => Value::Int(self.skip_images.into()),
            StoreField::SwapBytes => Value::Bool(self.swap_bytes),
            StoreField::LsbFirst => Value::Bool(self.lsb_first),
            StoreField::CompressedBlock(i) => Value::Int(self.compressed_block[i].into()),
            StoreField::InvertMesa => Value::Bool(self.invert),
        }
    }
}

/// Maps a pixel store pname to (is pack, field).
fn store_field(pname: GLenum) -> Option<(bool, StoreField)> {
    use StoreField::*;
    Some(match pname {
        GL_PACK_ALIGNMENT => (true, Alignment),
        GL_PACK_ROW_LENGTH => (true, RowLength),
        GL_PACK_SKIP_ROWS => (true, SkipRows),
        GL_PACK_SKIP_PIXELS => (true, SkipPixels),
        GL_PACK_IMAGE_HEIGHT => (true, ImageHeight),
        GL_PACK_SKIP_IMAGES => (true, SkipImages),
        GL_PACK_SWAP_BYTES => (true, SwapBytes),
        GL_PACK_LSB_FIRST => (true, LsbFirst),
        GL_UNPACK_ALIGNMENT => (false, Alignment),
        GL_UNPACK_ROW_LENGTH => (false, RowLength),
        GL_UNPACK_SKIP_ROWS => (false, SkipRows),
        GL_UNPACK_SKIP_PIXELS => (false, SkipPixels),
        GL_UNPACK_IMAGE_HEIGHT => (false, ImageHeight),
        GL_UNPACK_SKIP_IMAGES => (false, SkipImages),
        GL_UNPACK_SWAP_BYTES => (false, SwapBytes),
        GL_UNPACK_LSB_FIRST => (false, LsbFirst),
        GL_UNPACK_COMPRESSED_BLOCK_WIDTH..=GL_UNPACK_COMPRESSED_BLOCK_SIZE => (false, CompressedBlock((pname - GL_UNPACK_COMPRESSED_BLOCK_WIDTH) as usize)),
        GL_PACK_COMPRESSED_BLOCK_WIDTH..=GL_PACK_COMPRESSED_BLOCK_SIZE => (true, CompressedBlock((pname - GL_PACK_COMPRESSED_BLOCK_WIDTH) as usize)),
        GL_PACK_INVERT_MESA => (true, InvertMesa),
        _ => return None,
    })
}

/// The state of the rasterizer stage and framebuffer writes.
#[derive(Clone, Debug)]
pub(crate) struct State {
    /// x, y, width, height of viewport 0 (the viewport draws use; `vp.viewports[0]` unless a multi-viewport draw
    /// selected another one, see `select_viewport`). Floating point (VIEWPORT_SUBPIXEL_BITS).
    pub viewport: [f32; 4],
    /// The scissor box draws use (mirror of `vp.scissors[0]`, like `viewport`).
    pub scissor: [i32; 4],
    pub clear_color: [f32; 4],
    pub clear_depth: f64,
    pub clear_stencil: i32,
    pub depth_mask: bool,
    /// The compatibility profile's color clamps (framebuffers module).
    pub fbops: crate::framebuffers::FbOps,
    enables: [bool; N_CAPS],
    /// Depth range, blending, stencil, write masks, sample state, logic op (`fragment_ops.rs`).
    pub frag: FragmentOps,
    /// Faces, polygon mode / offset, lines, points, shading rate, restart, provoking vertex, clip control, patches.
    pub raster: Raster,
    /// The viewport / scissor / depth range arrays, window rectangles, depth bounds.
    pub vp: Viewports,
    pub pack: PixelStore,
    pub unpack: PixelStore,
    /// The mode of each of [`HINTS`].
    hints: [GLenum; HINTS.len()],
}

impl State {
    /// The GL 4.6 initial state of a context with a `width` x `height` default framebuffer.
    pub fn new(width: u32, height: u32, _max_viewport: u32, debug: bool) -> Self {
        let (w, h) = (width.min(i32::MAX as u32) as i32, height.min(i32::MAX as u32) as i32);
        let mut s = State {
            viewport: [0.0, 0.0, w as f32, h as f32],
            scissor: [0, 0, w, h],
            clear_color: [0.0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            depth_mask: true,
            fbops: crate::framebuffers::FbOps::default(),
            enables: [false; N_CAPS],
            frag: FragmentOps::default(),
            raster: Raster::default(),
            vp: Viewports::new(w, h),
            pack: PixelStore::default(),
            unpack: PixelStore::default(),
            hints: [GL_DONT_CARE; HINTS.len()],
        };
        s.set_cap(GL_DITHER, true);
        s.set_cap(GL_MULTISAMPLE, true);
        s.set_cap(GL_BLEND_ADVANCED_COHERENT_KHR, true);
        s.set_cap(GL_DEBUG_OUTPUT, debug);
        s
    }

    fn cap_index(cap: GLenum) -> Option<usize> {
        CAPS.iter().position(|&c| c == cap)
    }

    pub(crate) fn set_cap(&mut self, cap: GLenum, on: bool) {
        if let Some(i) = Self::cap_index(cap) {
            self.enables[i] = on;
        }
    }

    /// The state of a capability; `None` when `cap` is not one of the phase-1 capabilities.
    pub fn enabled(&self, cap: GLenum) -> Option<bool> {
        Self::cap_index(cap).map(|i| self.enables[i])
    }

    /// `glPixelStorei`.
    pub fn pixel_store(&mut self, pname: GLenum, param: GLint) -> GlResult<()> {
        match store_field(pname) {
            Some((true, f)) => self.pack.set(f, param),
            Some((false, f)) => self.unpack.set(f, param),
            None => Err(GlError::invalid_enum("glPixelStorei: invalid pname")),
        }
    }

    /// The value of a pixel store pname for `glGet`.
    pub fn pixel_store_value(&self, pname: GLenum) -> Option<Value> {
        store_field(pname).map(|(pack, f)| if pack { self.pack.get(f) } else { self.unpack.get(f) })
    }
}

impl Context {
    /// A forward-compatible context of the core profile: the features deprecated but still in the core profile are removed from it
    /// (OpenGL 4.6 appendix E.2.1: wide lines, the global varying component limit, the list of compressed texture formats and the
    /// bitmap pack/unpack state).
    pub(crate) fn forward_compatible_core(&self) -> bool {
        self.attribs.forward_compatible && self.attribs.profile == Profile::Core
    }

    /// Whether `pname` names a query removed from a forward-compatible core context (see [`Context::forward_compatible_core`]).
    /// None is: appendix E.2.1 also removes MAX_VARYING_COMPONENTS, the compressed format list and the LSB_FIRST pixel store
    /// state there, but piglit (gl-3.1-minmax, shader_runner, which ask for forward-compatible contexts) reads them as Mesa
    /// keeps them; only the wide lines are removed, as Mesa does.
    pub(crate) fn removed_query(&self, _pname: GLenum) -> bool {
        false
    }

    pub fn pixel_store(&mut self, pname: GLenum, param: GLint) -> GlResult<()> {
        // (OpenGL ES has no GL_PACK_INVERT_MESA.)
        if pname == GL_PACK_INVERT_MESA && self.attribs.profile == Profile::Es || self.removed_query(pname) {
            return Err(GlError::invalid_enum("glPixelStorei: invalid pname"));
        }
        self.state.pixel_store(pname, param)
    }

    /// The `HINTS` index of a hint target the profile has (OpenGL ES 3.2 section 19.1: only
    /// `GL_GENERATE_MIPMAP_HINT` and `GL_FRAGMENT_SHADER_DERIVATIVE_HINT`; the compatibility hints need that profile).
    fn hint_index(&self, target: GLenum) -> Option<usize> {
        let i = HINTS.iter().position(|&h| h == target)?;
        let ok = match self.attribs.profile {
            Profile::Es if self.is_native_es() => target == GL_GENERATE_MIPMAP_HINT || target == GL_FRAGMENT_SHADER_DERIVATIVE_HINT,
            // (WebGL-style ES: the desktop core hints.)
            Profile::Es | Profile::Core => i < 4,
            Profile::Compatibility => true,
        };
        ok.then_some(i)
    }

    /// `glHint`.
    pub fn hint(&mut self, target: GLenum, mode: GLenum) -> GlResult<()> {
        let Some(i) = self.hint_index(target) else {
            return Err(GlError::invalid_enum("glHint: invalid target"));
        };
        if !matches!(mode, GL_FASTEST | GL_NICEST | GL_DONT_CARE) {
            return Err(GlError::invalid_enum("glHint: invalid mode"));
        }
        self.state.hints[i] = mode;
        Ok(())
    }

    /// The mode of a hint target for `glGet`; `None`: not a hint of this profile.
    pub fn hint_value(&self, pname: GLenum) -> Option<Value> {
        self.hint_index(pname).map(|i| Value::Enum(self.state.hints[i]))
    }
}

#[cfg(test)]
mod tests {
    use crate::context::{test_context, test_context_with};
    use crate::query::Value;
    use crate::Profile;
    use crate::enums::*;

    #[test]
    fn enables() {
        let (mut c, _) = test_context();
        assert_eq!(c.is_enabled(GL_DITHER), Ok(true));
        assert_eq!(c.is_enabled(GL_MULTISAMPLE), Ok(true));
        assert_eq!(c.is_enabled(GL_BLEND), Ok(false));
        assert_eq!(c.is_enabled(GL_DEBUG_OUTPUT), Ok(false));
        c.enable(GL_BLEND).unwrap();
        c.enable(GL_CLIP_DISTANCE0 + 7).unwrap();
        assert_eq!(c.is_enabled(GL_BLEND), Ok(true));
        assert_eq!(c.is_enabled(GL_CLIP_DISTANCE0 + 7), Ok(true));
        c.disable(GL_BLEND).unwrap();
        assert_eq!(c.is_enabled(GL_BLEND), Ok(false));
        assert_eq!(c.enable(GL_TEXTURE_2D).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.disable(0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.is_enabled(GL_CLIP_DISTANCE0 + 8).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn debug_output_follows_attribs() {
        let (c, _) = crate::context::test_context_with(|a| a.debug = true);
        assert_eq!(c.is_enabled(GL_DEBUG_OUTPUT), Ok(true));
    }

    #[test]
    fn viewport_and_scissor() {
        let (mut c, _) = test_context();
        assert_eq!(c.state.viewport, [0.0, 0.0, 64.0, 64.0]);
        assert_eq!(c.state.scissor, [0, 0, 64, 64]);
        assert_eq!(c.viewport(0.0, 0.0, -1.0, 4.0).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.scissor(0, 0, 4, -1).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.state.viewport, [0.0, 0.0, 64.0, 64.0]);
        c.viewport(-5.0, 3.0, 100_000.0, 7.0).unwrap();
        assert_eq!(c.state.viewport, [-5.0, 3.0, 8192.0, 7.0]);
        c.scissor(1, 2, 3, 4).unwrap();
        assert_eq!(c.state.scissor, [1, 2, 3, 4]);
    }

    #[test]
    fn clear_values() {
        let (mut c, _) = test_context();
        c.clear_depth(2.0);
        assert_eq!(c.state.clear_depth, 1.0);
        c.clear_depth(-1.0);
        assert_eq!(c.state.clear_depth, 0.0);
        assert_eq!(c.state.frag.stencil_front.write_mask, u32::MAX);
        assert!(c.state.frag.blend[0].color_mask.iter().all(|&m| m) && c.state.depth_mask);
    }

    #[test]
    fn compressed_block_and_mesa_invert_pixel_store() {
        let (mut c, _) = test_context();
        assert_eq!(c.state.unpack.compressed_block, [0; 4]);
        c.pixel_store(GL_UNPACK_COMPRESSED_BLOCK_WIDTH, 4).unwrap();
        c.pixel_store(GL_UNPACK_COMPRESSED_BLOCK_SIZE, 16).unwrap();
        c.pixel_store(GL_PACK_COMPRESSED_BLOCK_HEIGHT, 8).unwrap();
        assert_eq!(c.state.unpack.compressed_block, [4, 0, 0, 16]);
        assert_eq!(c.state.pack.compressed_block, [0, 8, 0, 0]);
        assert_eq!(c.get(GL_UNPACK_COMPRESSED_BLOCK_SIZE).unwrap().as_slice(), &[Value::Int(16)]);
        assert_eq!(c.pixel_store(GL_UNPACK_COMPRESSED_BLOCK_DEPTH, -1).unwrap_err().code, GL_INVALID_VALUE);
        // Swap bytes / LSB first take any value; counts do not take negative ones.
        c.pixel_store(GL_PACK_SWAP_BYTES, -5).unwrap();
        assert!(c.state.pack.swap_bytes);
        c.pixel_store(GL_PACK_INVERT_MESA, 1).unwrap();
        assert_eq!(c.get(GL_PACK_INVERT_MESA).unwrap().as_slice(), &[Value::Bool(true)]);
        let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
        assert_eq!(es.pixel_store(GL_PACK_INVERT_MESA, 1).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(es.get(GL_PACK_INVERT_MESA).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn pixel_store() {
        let (mut c, _) = test_context();
        assert_eq!(c.state.pack.alignment, 4);
        c.pixel_store(GL_PACK_ALIGNMENT, 1).unwrap();
        c.pixel_store(GL_UNPACK_ALIGNMENT, 8).unwrap();
        assert_eq!((c.state.pack.alignment, c.state.unpack.alignment), (1, 8));
        assert_eq!(c.pixel_store(GL_PACK_ALIGNMENT, 3).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.pixel_store(GL_PACK_ROW_LENGTH, -1).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.pixel_store(GL_VIEWPORT, 1).unwrap_err().code, GL_INVALID_ENUM);
        c.pixel_store(GL_PACK_SWAP_BYTES, 1).unwrap();
        c.pixel_store(GL_UNPACK_SKIP_IMAGES, 5).unwrap();
        assert!(c.state.pack.swap_bytes);
        assert_eq!(c.state.unpack.skip_images, 5);
    }
}

impl State {
    /// Everything of the state a draw may read, as words (into `out`): the enables, depth mask, color clamps, fragment
    /// operations, rasterization and viewport state; not the clear values, pixel stores and hints (no draw reads them).
    /// The draw templates are keyed with it. Not the viewport and scissor rectangles and the depth bounds either: what a
    /// draw of a template reads of them is set per draw anyway (the pass's viewport and scissor, `apply_dynamic_state`;
    /// the header words, `header_dynamic_words`). (Draws per viewport index are made one level down, without templates.)
    pub(crate) fn fingerprint(&self, out: &mut Vec<u32>) {
        let f = |x: f32| x.to_bits();
        out.push(u32::from(self.depth_mask));
        out.extend([self.fbops.clamp_vertex, self.fbops.clamp_fragment]);
        let mut bits = [0u32; N_CAPS.div_ceil(32)];
        for (i, &on) in self.enables.iter().enumerate() {
            bits[i / 32] |= u32::from(on) << (i % 32);
        }
        out.extend(bits);
        let fr = &self.frag;
        out.push(fr.depth_func);
        for b in &fr.blend {
            out.extend([u32::from(b.enabled), b.src_rgb, b.dst_rgb, b.src_alpha, b.dst_alpha, b.eq_rgb, b.eq_alpha, b.write_bits()]);
        }
        out.extend(fr.blend_color.map(f));
        for s in [&fr.stencil_front, &fr.stencil_back] {
            out.extend([s.func, s.reference as u32, s.value_mask, s.write_mask, s.fail, s.zfail, s.zpass]);
        }
        out.extend([f(fr.sample_coverage.0), u32::from(fr.sample_coverage.1), fr.sample_mask, f(fr.min_sample_shading), fr.logic_op, fr.blend_overlap]);
        out.extend([u32::from(fr.blend_premultiplied), fr.a2c_dither_mode, fr.active_stencil_face]);
        out.extend(fr.primitive_bounding_box.map(f));
        let r = &self.raster;
        out.extend([r.cull_face, r.front_face, r.polygon_mode, f(r.polygon_offset_factor), f(r.polygon_offset_units), f(r.polygon_offset_clamp)]);
        out.extend([f(r.line_width), f(r.point_size), f(r.point_fade_threshold), r.point_sprite_coord_origin, r.shading_rate]);
        out.extend(r.shading_rate_combiners);
        out.extend([r.primitive_restart_index, r.provoking_vertex, r.clip_origin, r.clip_depth_mode, r.patch_vertices as u32]);
        out.extend(r.patch_default_outer.map(f));
        out.extend(r.patch_default_inner.map(f));
        let v = &self.vp;
        for i in 0..v.viewports.len() {
            out.extend(v.depth_ranges[i].map(f));
            out.push(u32::from(v.scissor_tests[i]));
            out.extend(v.swizzles[i]);
        }
        out.extend(v.depth_range.map(f));
        out.push(v.scissor_viewport.map_or(u32::MAX, |x| x as u32));
        out.push(v.window_rect_mode);
        out.push(v.window_rects.len() as u32);
        for w in &v.window_rects {
            out.extend(w.map(|x| x as u32));
        }
    }
}
