//! [`Texture`], its per-level specification and its sampler / parameter state, and the helpers other subsystems
//! (framebuffers, draw, copies) use to reach its GPU storage.

use std::collections::{BTreeMap, HashMap};

use gpu::{
    CommandStream, Extent3d, GraphicsAdapter, Resource, TextureFormat, TextureId, TextureViewDesc, TextureViewId,
    ViewDimension,
};

use crate::enums::*;
use crate::formats::FormatInfo;
use crate::types::GLenum;

/// How `GL_TEXTURE_BORDER_COLOR` was specified (it decides how the integer queries convert it).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BorderKind {
    /// Floating point (and the normalized `glTexParameteriv`).
    Float,
    /// Signed integers (`glTexParameterIiv`).
    Int,
    /// Unsigned integers (`glTexParameterIuiv`).
    Uint,
}

/// Sampler state and texture parameters (`GL_TEXTURE_*`): the state of a texture and of a sampler object.
#[derive(Clone, PartialEq, Debug)]
pub struct TextureParams {
    pub min_filter: GLenum,
    pub mag_filter: GLenum,
    pub wrap_s: GLenum,
    pub wrap_t: GLenum,
    pub wrap_r: GLenum,
    pub min_lod: f32,
    pub max_lod: f32,
    pub lod_bias: f32,
    pub base_level: i32,
    pub max_level: i32,
    pub compare_mode: GLenum,
    pub compare_func: GLenum,
    pub max_anisotropy: f32,
    /// `GL_TEXTURE_REDUCTION_MODE_ARB`.
    pub reduction_mode: GLenum,
    /// `GL_TEXTURE_CUBE_MAP_SEAMLESS` of the texture / sampler (AMD_seamless_cubemap_per_texture).
    pub cube_seamless: bool,
    /// `GL_TEXTURE_SRGB_DECODE_EXT` (`GL_DECODE_EXT` = 0x8A49 or `GL_SKIP_DECODE_EXT` = 0x8A4A).
    pub srgb_decode: GLenum,
    pub border_color: [f64; 4],
    pub border_kind: BorderKind,
    pub swizzle: [GLenum; 4],
    pub depth_stencil_mode: GLenum,
    /// Compatibility profile: `GL_DEPTH_TEXTURE_MODE` (`None`: `GL_LUMINANCE`), `GL_GENERATE_MIPMAP`,
    /// `GL_TEXTURE_PRIORITY` (`None`: 1).
    pub depth_texture_mode: Option<GLenum>,
    pub generate_mipmap: bool,
    pub priority: Option<f32>,
}

/// `GL_DECODE_EXT`.
pub(crate) const SRGB_DECODE: GLenum = 0x8A49;
/// `GL_SKIP_DECODE_EXT`.
pub(crate) const SRGB_SKIP_DECODE: GLenum = 0x8A4A;

impl TextureParams {
    /// The initial state of a texture of `target` (GL 4.6 table 23.18); also a sampler object's (`target` 0).
    pub fn new(target: GLenum) -> Self {
        let rect = target == GL_TEXTURE_RECTANGLE;
        // Multisample textures have fixed sampler state, reported as NEAREST / CLAMP_TO_EDGE (as Mesa).
        let ms = super::is_multisample_target(target);
        TextureParams {
            min_filter: if ms {
                GL_NEAREST
            } else if rect {
                GL_LINEAR
            } else {
                GL_NEAREST_MIPMAP_LINEAR
            },
            mag_filter: if ms { GL_NEAREST } else { GL_LINEAR },
            wrap_s: if rect || ms { GL_CLAMP_TO_EDGE } else { GL_REPEAT },
            wrap_t: if rect || ms { GL_CLAMP_TO_EDGE } else { GL_REPEAT },
            wrap_r: if ms { GL_CLAMP_TO_EDGE } else { GL_REPEAT },
            min_lod: -1000.0,
            max_lod: 1000.0,
            lod_bias: 0.0,
            base_level: 0,
            max_level: 1000,
            compare_mode: GL_NONE,
            compare_func: GL_LEQUAL,
            max_anisotropy: 1.0,
            reduction_mode: GL_WEIGHTED_AVERAGE_ARB,
            cube_seamless: false,
            srgb_decode: SRGB_DECODE,
            border_color: [0.0; 4],
            border_kind: BorderKind::Float,
            swizzle: [GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA],
            depth_stencil_mode: GL_DEPTH_COMPONENT,
            depth_texture_mode: None,
            generate_mipmap: false,
            priority: None,
        }
    }
}

/// What the application specified for one level (or one cube face of a level).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LevelInfo {
    /// `GL_TEXTURE_WIDTH`.
    pub width: u32,
    /// `GL_TEXTURE_HEIGHT` (the layer count of a 1D array).
    pub height: u32,
    /// `GL_TEXTURE_DEPTH` (the layer count of 2D / cube arrays; 1 for cube maps).
    pub depth: u32,
    /// The sized internal format of the image (`GL_TEXTURE_INTERNAL_FORMAT` unless generic compressed).
    pub internal_format: GLenum,
    /// Specified with a generic compressed internal format (`GL_COMPRESSED_RGBA`, ...), stored uncompressed.
    pub generic_compressed: Option<GLenum>,
    /// OpenGL ES: an unsized format with `FLOAT` data (OES_texture_float) or packed 10-bit data
    /// (EXT_texture_type_2_10_10_10_REV: "explicitly unrenderable"), not color-renderable.
    pub es_unsized_float: bool,
    /// OpenGL ES (EXT_texture_format_BGRA8888): the image was specified with `BGRA_EXT` / `BGRA8_EXT`; the storage is
    /// RGBA8, and uploads to it take `BGRA` / `UNSIGNED_BYTE` data only (and the other ES images no BGRA data).
    pub es_bgra: bool,
    /// Compatibility profile: the image was specified with a one-texel border (dropped, see `border.rs`); the
    /// sizes above are those of the interior.
    pub border: u32,
}

impl LevelInfo {
    /// An image of a plain sized format.
    pub fn new(width: u32, height: u32, depth: u32, internal_format: GLenum) -> Self {
        LevelInfo { width, height, depth, internal_format, generic_compressed: None, es_unsized_float: false, es_bgra: false, border: 0 }
    }
}

/// The buffer a buffer texture reads (`glTexBuffer*`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BufferTexture {
    /// The GL name of the buffer (0: none attached).
    pub buffer: u32,
    pub offset: u64,
    /// `None`: the whole buffer.
    pub size: Option<u64>,
    pub internal_format: GLenum,
}

/// A texture view's range of its parent (`glTextureView`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ViewOf {
    pub parent: u32,
    pub min_level: u32,
    pub num_levels: u32,
    pub min_layer: u32,
    pub num_layers: u32,
}

/// A texture object (shared between the contexts of a share group; the default textures of a context are
/// `Texture`s too, kept in its `TextureBindings`).
#[derive(Debug)]
pub struct Texture {
    /// The GL name (0: a default texture object of a context).
    pub(crate) name: u32,
    /// The object's identity (`object_table::next_object_uid`): caches keyed by name compare it with the generation.
    pub(crate) uid: u64,
    /// The target of the object: 0 until its first bind (or `glCreateTextures`).
    pub(crate) target: GLenum,
    /// The format of the storage (`None` until the texture has storage).
    pub(crate) format: Option<FormatInfo>,
    pub(crate) gpu: Option<TextureId>,
    /// Size of level 0 of the GPU texture; `depth` is the layer count (arrays, cube maps: 6) or the 3D depth.
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    /// Mip levels of the GPU texture.
    pub(crate) levels: u32,
    pub(crate) samples: u32,
    /// `GL_TEXTURE_COVERAGE_SAMPLES_NV` of a multisample texture made by NV_texture_multisample (0: the samples).
    pub(crate) coverage_samples: u32,
    /// Emulated multisample storage (see `ms_emulated.rs`): `Some` for textures kept as a single-sample array with
    /// one layer per sample; `samples` is then the GL sample count and the draw path renders per sample.
    pub(crate) ms_emu: Option<super::MsEmu>,
    /// Native 4x multisample array storage kept as one 2D texture per GL layer (`ms_array.rs`; TS `GLTexture.msLayers`):
    /// empty otherwise. `gpu` is then the first layer's texture.
    pub(crate) ms_layers: Vec<TextureId>,
    /// `GL_TEXTURE_FIXED_SAMPLE_LOCATIONS` of multisample textures.
    pub(crate) fixed_sample_locations: bool,
    pub(crate) immutable: bool,
    pub(crate) immutable_levels: u32,
    /// The image specification of each level (mutable and immutable textures).
    pub(crate) level_info: Vec<Option<LevelInfo>>,
    /// Per-face specification of mutable cube maps (key: `level * 6 + face`), for cube completeness.
    pub(crate) cube_faces: HashMap<u32, LevelInfo>,
    /// Specifications of mutable levels that do not fit the current storage (their contents are not kept).
    pub(crate) orphan_levels: BTreeMap<u32, LevelInfo>,
    /// The contents of (some of) those levels: one single-level GPU texture each, moved back into the storage when
    /// it is rebuilt around them.
    pub(crate) loose_levels: HashMap<u32, TextureId>,
    pub(crate) params: TextureParams,
    /// What draw templates key the parameters with: the context's number of their values (see
    /// `Context::texture_params_changed`), 0 when not known.
    pub(crate) params_id: u32,
    pub(crate) label: String,
    /// Bumped when the GPU texture is reallocated (invalidates caches keyed by view / bind group).
    pub(crate) generation: u64,
    /// Bumped on every content change: caches derived from the contents compare it.
    pub(crate) version: u64,
    /// GPU views by descriptor, released when the storage is reallocated or the texture deleted.
    pub(crate) views: gpu::FxHashMap<TextureViewDesc, TextureViewId>,
    pub(crate) buffer: Option<BufferTexture>,
    pub(crate) view_of: Option<ViewOf>,
    /// Compressed blocks kept on the CPU, by `(level, layer)`: the blocks of the whole level image (see
    /// `compressed.rs`). Empty for textures of uncompressed formats.
    pub(crate) compressed_shadow: HashMap<(u32, u32), Vec<u8>>,
    /// The kept blocks went stale (written through a texture view): no longer maintained.
    pub(crate) compressed_shadow_lost: bool,
    /// The alias group of the storage (see `alias.rs`): set once a view of another format of the view class exists.
    pub(crate) alias: Option<super::alias::AliasMember>,
    /// The geometry of the root storage (the root and its views): what an alias copy is created from.
    pub(crate) root_geom: Option<super::alias::RootGeom>,
    /// Compatibility profile: the border texels of the images specified with a border (`border.rs`).
    pub(crate) border_store: Option<super::border::BorderStore>,
    /// `GL_TEXTURE_SPARSE_ARB` (fixed by the storage command).
    pub(crate) sparse_param: bool,
    /// `GL_VIRTUAL_PAGE_SIZE_INDEX_ARB`.
    pub(crate) page_size_index: i32,
    /// Page commitment of a sparse texture (storage created with `GL_TEXTURE_SPARSE_ARB`, see `sparse.rs`).
    pub(crate) sparse: Option<super::sparse_pages::SparseTexture>,
    /// The sparse texture a view (of a view...) reads: writes through the view dirty its pages.
    pub(crate) sparse_root: Option<u32>,
    /// A 2D copy of the slice of a 3D texture bound to a 2D image unit (see `draw/images.rs`).
    pub(crate) slice_mirror: Option<SliceMirror>,
}

/// The 2D copy of one slice of a 3D texture (TS `GLTexture.sliceMirror`): WebGPU has no 2D view of a 3D slice.
#[derive(Clone, Debug)]
pub(crate) struct SliceMirror {
    pub texture: TextureId,
    /// `level:layer:generation` of the slice it holds.
    pub key: String,
    pub view: gpu::TextureViewId,
}

impl Texture {
    /// A texture object without storage (`target` 0: not yet bound).
    pub(crate) fn new(name: u32, target: GLenum) -> Self {
        Texture {
            name,
            uid: crate::object_table::next_object_uid(),
            target,
            format: None,
            gpu: None,
            width: 0,
            height: 0,
            depth: 0,
            levels: 0,
            samples: 1,
            coverage_samples: 0,
            ms_emu: None,
            ms_layers: Vec::new(),
            fixed_sample_locations: true,
            immutable: false,
            immutable_levels: 0,
            level_info: Vec::new(),
            cube_faces: HashMap::new(),
            orphan_levels: BTreeMap::new(),
            loose_levels: HashMap::new(),
            params: TextureParams::new(target),
            params_id: 0,
            label: String::new(),
            generation: 0,
            version: 0,
            views: Default::default(),
            buffer: None,
            view_of: None,
            compressed_shadow: HashMap::new(),
            compressed_shadow_lost: false,
            alias: None,
            root_geom: None,
            border_store: None,
            sparse_param: false,
            page_size_index: 0,
            sparse: None,
            sparse_root: None,
            slice_mirror: None,
        }
    }

    /// The GPU texture that owns the storage (the key of `texture_refs`): the root's, also for views of another format.
    pub(crate) fn storage_id(&self) -> Option<TextureId> {
        self.alias.as_ref().map(|a| a.root()).or(self.gpu)
    }

    /// Gives an unbound object its target and the target's initial parameters.
    pub(crate) fn init_target(&mut self, target: GLenum) {
        self.target = target;
        self.params = TextureParams::new(target);
        self.params_id = 0;
    }

    /// The object label (`glObjectLabel`).
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Sets the object label.
    pub fn set_label(&mut self, label: &str) {
        self.label = label.to_owned();
    }

    /// The target (0 until the first bind).
    pub fn target(&self) -> GLenum {
        self.target
    }

    /// The format of the storage, if it has any.
    pub fn format(&self) -> Option<&FormatInfo> {
        self.format.as_ref()
    }

    /// The GPU texture (views share their parent's).
    pub fn gpu(&self) -> Option<TextureId> {
        self.gpu
    }

    /// Reallocation counter (see the field).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Content version (see [`Texture::touch`]).
    pub fn version(&self) -> u64 {
        self.version
    }

    /// The sampler parameters and level range.
    pub fn params(&self) -> &TextureParams {
        &self.params
    }

    /// Number of mip levels of the storage.
    pub fn levels(&self) -> u32 {
        self.levels
    }

    /// Samples of the GL image: 4 for natively multisampled storage, the GL sample count for emulated
    /// multisample storage ([`Texture::ms_emu`]), 1 otherwise.
    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// The layout of emulated multisample storage (`None`: single-sample or natively multisampled).
    pub fn ms_emu(&self) -> Option<super::MsEmu> {
        self.ms_emu
    }

    /// Whether the storage is immutable (`glTexStorage*`, views).
    pub fn is_immutable(&self) -> bool {
        self.immutable
    }

    /// The GL name of the buffer of a buffer texture (0: none).
    pub fn buffer_name(&self) -> u32 {
        self.buffer.map_or(0, |b| b.buffer)
    }

    /// Records that the GPU (or an upload) wrote the contents: caches derived from them are stale.
    pub fn touch(&mut self) {
        self.version += 1;
    }

    /// The image specification of a level.
    pub fn level_info(&self, level: u32) -> Option<&LevelInfo> {
        self.level_info.get(level as usize)?.as_ref()
    }

    pub(crate) fn level_info_mut(&mut self, level: u32) -> Option<&mut LevelInfo> {
        self.level_info.get_mut(level as usize)?.as_mut()
    }

    /// Records the specification of a level (extending the level table).
    pub(crate) fn set_level_info(&mut self, level: u32, li: LevelInfo) {
        let i = level as usize;
        if self.level_info.len() <= i {
            self.level_info.resize(i + 1, None);
        }
        self.level_info[i] = Some(li);
    }

    /// Whether the texture is complete for sampling with `params` (GL 4.6 8.17): storage exists, the base level is
    /// defined, cube maps are cube complete and, when the min filter uses mipmaps, the levels up to the max level are
    /// consistent.
    pub fn is_complete(&self, params: &TextureParams) -> bool {
        if self.gpu.is_none() || self.format.is_none() {
            return false;
        }
        if self.immutable || self.target == GL_TEXTURE_BUFFER || self.samples > 1 {
            return true;
        }
        let base = params.base_level.max(0) as u32;
        let Some(li) = self.level_info(base).filter(|l| l.width > 0) else { return false };
        let cube = self.target == GL_TEXTURE_CUBE_MAP;
        let faces_ok = |level: u32, w: u32, internal: GLenum| {
            (0..6).all(|f| {
                self.cube_faces.get(&(level * 6 + f)).is_some_and(|fi| fi.width == w && fi.height == w && fi.internal_format == internal)
            })
        };
        if cube && !faces_ok(base, li.width, li.internal_format) {
            return false;
        }
        if matches!(params.min_filter, GL_NEAREST | GL_LINEAR) {
            return true;
        }
        // Mipmap completeness requires level_base <= level_max (GL 4.6 8.17).
        if params.max_level < params.base_level.max(0) {
            return false;
        }
        let chain = super::storage::max_levels_for(self.target, li.width, li.height, li.depth);
        let last = (params.max_level.max(0) as u32).min(base + chain - 1);
        for l in base + 1..=last {
            let Some(x) = self.level_info(l) else { return false };
            if x.internal_format != li.internal_format || x.width != (li.width >> (l - base)).max(1) {
                return false;
            }
            if cube && !faces_ok(l, x.width, li.internal_format) {
                return false;
            }
        }
        !(cube && li.width != li.height)
    }

    /// The state sampling the texture uses with the sampler object state `smp` bound to its unit (`None`: no sampler
    /// object): the sampler's sampling state with the texture's own state (GL 4.6 8.2: a sampler object supersedes
    /// only the sampler state, table 23.18 vs. 23.231): base / max level, swizzle, depth-stencil texture mode and the
    /// compatibility `GL_DEPTH_TEXTURE_MODE`, `GL_GENERATE_MIPMAP` and `GL_TEXTURE_PRIORITY`.
    pub fn sampling_params(&self, smp: Option<&TextureParams>) -> TextureParams {
        let Some(s) = smp else { return self.params.clone() };
        let t = &self.params;
        TextureParams {
            base_level: t.base_level,
            max_level: t.max_level,
            swizzle: t.swizzle,
            depth_stencil_mode: t.depth_stencil_mode,
            depth_texture_mode: t.depth_texture_mode,
            generate_mipmap: t.generate_mipmap,
            priority: t.priority,
            ..s.clone()
        }
    }

    /// Whether the texture is complete for sampling with the sampler object state `smp` bound to its unit (`None`:
    /// the texture's own state), see [`Texture::sampling_params`]. Sampler state that `glTexParameter*` would reject
    /// for the texture makes it incomplete (GL 4.6 8.2): wrap modes other than the clamps on S / T and mipmapping min
    /// filters for rectangle textures (wrap R does not affect them).
    pub fn is_complete_with_sampler(&self, smp: Option<&TextureParams>) -> bool {
        if let Some(s) = smp {
            if self.target == GL_TEXTURE_RECTANGLE && !rect_sampler_state_ok(s) {
                return false;
            }
        }
        let p = self.sampling_params(smp);
        // Integer, stencil index and depth-stencil textures read in STENCIL_INDEX mode are incomplete unless both
        // filters are nearest (GL 4.6 8.17; texel fetches from an incomplete texture are undefined, 11.1.3.2).
        if self.samples <= 1 && self.target != GL_TEXTURE_BUFFER && self.format.as_ref().is_some_and(|i| unfilterable_kind(i, &p)) {
            let nearest = p.mag_filter == GL_NEAREST && matches!(p.min_filter, GL_NEAREST | GL_NEAREST_MIPMAP_NEAREST);
            if !nearest {
                return false;
            }
        }
        self.is_complete(&p)
    }

    /// Layers of the GL images of this target: the third extent of [`Texture::level_extent`] for non-3D targets.
    fn gl_layers(&self, li: &LevelInfo) -> u32 {
        match self.target {
            GL_TEXTURE_1D_ARRAY => li.height,
            GL_TEXTURE_CUBE_MAP => 6,
            GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_3D | GL_TEXTURE_2D_MULTISAMPLE_ARRAY => li.depth,
            _ => 1,
        }
    }

    /// The size of the image of `level` as a framebuffer attachment sees it: `(width, height, layers)` where
    /// `layers` is the layer count of arrays (cube maps: 6, 1D arrays: their layers, with height 1) or the depth
    /// of a 3D texture, else 1. `None` for levels without a non-empty image.
    pub fn level_extent(&self, level: u32) -> Option<(u32, u32, u32)> {
        let li = self.level_info(level)?;
        if li.width == 0 {
            return None;
        }
        let h = if matches!(self.target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY) { 1 } else { li.height };
        Some((li.width, h, self.gl_layers(li)))
    }

    /// The GPU mip level of GL level `level` (views address their parent's levels).
    pub fn gpu_level(&self, level: u32) -> u32 {
        level + self.view_of.map_or(0, |v| v.min_level)
    }

    /// The GPU array layer of GL layer / cube face `layer` (cube map arrays: `6 * layer + face`; views start at
    /// their minimum layer). 3D textures have no layers: their z is a depth slice and is not shifted.
    pub fn gpu_layer(&self, layer: u32) -> u32 {
        if self.target == GL_TEXTURE_3D {
            layer
        } else {
            layer + self.view_of.map_or(0, |v| v.min_layer)
        }
    }

    /// The GPU extent of GL level `level` of the (view's) GPU storage.
    pub(crate) fn gpu_extent(&self, level: u32) -> Extent3d {
        let w = (self.width >> level).max(1);
        let h = if matches!(self.target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY) { 1 } else { (self.height >> level).max(1) };
        let d = if self.target == GL_TEXTURE_3D { (self.depth >> level).max(1) } else { self.depth.max(1) };
        Extent3d { width: w, height: h, depth_or_array_layers: d }
    }

    /// A GPU view of the texture (cached: released with the storage).
    ///
    /// # Panics
    /// When the texture has no GPU storage: check [`Texture::gpu`] first.
    pub fn view(&mut self, adapter: &dyn GraphicsAdapter, desc: TextureViewDesc) -> TextureViewId {
        let gpu = self.gpu.expect("Texture::view on a texture without storage");
        *self.views.entry(desc).or_insert_with_key(|d| adapter.create_texture_view(gpu, d))
    }

    /// A 2D view of the texture of GL layer `layer` of per-layer multisample storage (`ms_layers` is not empty; the last
    /// layer for a larger index, as the TS engine does), cached like [`Texture::view`]. Returns the layer's GPU texture
    /// and the view (`desc.base_array_layer` is ignored: it keys the cache).
    pub(crate) fn ms_layer_view(&mut self, adapter: &dyn GraphicsAdapter, layer: u32, desc: TextureViewDesc) -> (TextureId, TextureViewId) {
        let i = (layer as usize).min(self.ms_layers.len() - 1);
        let texture = self.ms_layers[i];
        let key = TextureViewDesc { base_array_layer: i as u32, ..desc.clone() };
        let view = match self.views.get(&key) {
            Some(v) => *v,
            None => {
                let v = adapter.create_texture_view(texture, &TextureViewDesc { base_array_layer: 0, ..desc });
                self.views.insert(key, v);
                v
            }
        };
        (texture, view)
    }

    /// The view and size of one level (and layer) as a render attachment: a single-level view, with a single
    /// 2D layer when `layer` is given (`6 * layer + face` for cube arrays, the depth slice's z for 3D textures:
    /// 3D textures get a 3D view and the caller selects the slice with `depth_slice`), or all layers as a 2D
    /// array view when `layer` is `None` (3D: the 3D view). Returns `(view, gpu format, width, height)`; `None`
    /// when the texture has no storage or no such level.
    pub fn attachment_view(
        &mut self,
        adapter: &dyn GraphicsAdapter,
        level: u32,
        layer: Option<u32>,
    ) -> Option<(TextureViewId, TextureFormat, u32, u32)> {
        let format = self.format.as_ref()?.gpu;
        let (w, h, _) = self.level_extent(level)?;
        self.gpu?;
        let mut desc = TextureViewDesc {
            base_mip_level: self.gpu_level(level),
            mip_level_count: Some(1),
            ..TextureViewDesc::default()
        };
        if self.target == GL_TEXTURE_3D {
            desc.dimension = Some(ViewDimension::D3);
        } else if let Some(l) = layer {
            desc.dimension = Some(ViewDimension::D2);
            desc.base_array_layer = self.gpu_layer(l);
            desc.array_layer_count = Some(1);
        } else {
            let layers = self.view_of.map_or(self.depth.max(1), |v| v.num_layers.max(1));
            desc.dimension = Some(ViewDimension::D2Array);
            desc.base_array_layer = self.gpu_layer(0);
            desc.array_layer_count = Some(layers);
        }
        Some((self.view(adapter, desc), format, w, h))
    }

    /// Releases the cached views after the recorded work is submitted.
    pub(crate) fn release_views(&mut self, stream: &mut CommandStream) {
        for (_, v) in self.views.drain() {
            stream.release_after_submit(Resource::TextureView(v));
        }
        self.release_border_store(stream);
        if let Some(m) = self.slice_mirror.take() {
            stream.release_after_submit(Resource::TextureView(m.view));
            stream.release_after_submit(Resource::Texture(m.texture));
        }
        // The residency record of a sparse texture goes with its storage.
        if let Some(g) = self.sparse.as_mut().and_then(|s| s.gpu.take()) {
            stream.release_after_submit(Resource::Buffer(g));
        }
    }

    /// Releases the views and (unless this texture is a view) the GPU texture once recorded work is submitted.
    pub(crate) fn release(&mut self, stream: &mut CommandStream) {
        self.release_views(stream);
        self.release_loose(stream);
        if let Some(m) = self.alias.take() {
            // The last user of an aliased storage: every copy goes, the root's included.
            for id in m.take_for_release() {
                stream.release_after_submit(Resource::Texture(id));
            }
            self.gpu = None;
            return;
        }
        if self.view_of.is_none() {
            // (The first layer's texture is `gpu`, released below.)
            for l in self.ms_layers.drain(..).skip(1) {
                stream.release_after_submit(Resource::Texture(l));
            }
        }
        self.ms_layers.clear();
        if let Some(g) = self.gpu.take() {
            if self.view_of.is_none() {
                stream.release_after_submit(Resource::Texture(g));
            }
        }
    }

    /// Releases the loose levels after the recorded work is submitted.
    pub(crate) fn release_loose(&mut self, stream: &mut CommandStream) {
        for (_, t) in self.loose_levels.drain() {
            stream.release_after_submit(Resource::Texture(t));
        }
        self.orphan_levels.clear();
    }

    /// Forgets the storage and its specification (the GPU texture is released by the caller).
    pub(crate) fn clear_storage(&mut self) {
        self.format = None;
        self.gpu = None;
        self.ms_layers.clear();
        self.alias = None;
        self.root_geom = None;
        self.width = 0;
        self.height = 0;
        self.depth = 0;
        self.levels = 0;
        self.samples = 1;
        self.coverage_samples = 0;
        self.ms_emu = None;
        self.level_info.clear();
        self.cube_faces.clear();
        self.orphan_levels.clear();
    }
}

/// Whether sampler object state is legal for a rectangle texture, as `glTexParameter*` checks it (GL 4.6 8.10):
/// wrap S / T `CLAMP_TO_EDGE`, `CLAMP_TO_BORDER` or (compatibility) `CLAMP`, min filter `NEAREST` or `LINEAR`.
pub(crate) fn rect_sampler_state_ok(s: &TextureParams) -> bool {
    let wrap_ok = |w: GLenum| matches!(w, GL_CLAMP_TO_EDGE | GL_CLAMP_TO_BORDER | 0x2900);
    wrap_ok(s.wrap_s) && wrap_ok(s.wrap_t) && matches!(s.min_filter, GL_NEAREST | GL_LINEAR)
}

/// Whether a texture of format `i` read with state `p` only allows nearest filtering (GL 4.6 8.17): an integer or
/// `STENCIL_INDEX` internal format, or `DEPTH_STENCIL` read in `STENCIL_INDEX` depth-stencil mode.
pub(crate) fn unfilterable_kind(i: &FormatInfo, p: &TextureParams) -> bool {
    use crate::formats::ComponentKind;
    if i.depth && i.stencil {
        return p.depth_stencil_mode == GL_STENCIL_INDEX;
    }
    i.stencil || (!i.depth && matches!(i.kind, ComponentKind::Uint | ComponentKind::Sint))
}
