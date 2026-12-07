//! Renderbuffer objects: names, storage and parameters (port of `src/gl/framebuffers/renderbuffers.ts`).
//!
//! Multisample renderbuffers: sample counts 1..=32 are accepted and rounded up as GL requires. 4 samples of
//! formats WebGPU can multisample are stored as native 4-sample textures; every other count and the formats WebGPU
//! cannot multisample (32-bit integer, 64 / 128-bit float, snorm) are *emulated* with a single-sample array texture
//! of one layer per sample ([`crate::textures::MsEmu`], see `textures/ms_emulated.rs`). The reported
//! `GL_RENDERBUFFER_SAMPLES` is the rounded count either way.

use std::collections::HashMap;

use gpu::{
    texture_usage, ColorAttachment, CommandStream, DepthStencilAttachment, Extent3d, GraphicsAdapter, LoadOp,
    RenderPassDesc, Resource, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewDesc, TextureViewId,
};

use crate::enums::*;
use crate::formats::{gl_renderable, gpu_desc, has_format_info, multisample_counts, FormatInfo};
use crate::textures::{ms_usage, needs_emulation};
use crate::share::ShareTables;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_MAX_SAMPLES` / `GL_MAX_FRAMEBUFFER_SAMPLES` (the TS engine's `MAX_SAMPLE_COUNT`).
pub(crate) const MAX_SAMPLES: u32 = 32;
pub(crate) const SUPPORTED_SAMPLE_COUNTS: [u32; 5] = [2, 4, 8, 16, 32];

/// A renderbuffer object (shared between the contexts of a share group).
#[derive(Debug)]
pub struct Renderbuffer {
    /// The GL name.
    pub name: u32,
    /// Bound at least once (or created with `glCreateRenderbuffers`): `glIsRenderbuffer`.
    pub(crate) ever_bound: bool,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// `GL_RENDERBUFFER_SAMPLES`: 0 single-sample, else the rounded request (1 stays 1 on desktop GL).
    pub(crate) samples: u32,
    /// AMD_framebuffer_multisample_advanced: `GL_RENDERBUFFER_STORAGE_SAMPLES_AMD` when it differs from the sample
    /// count (`None`: it is the sample count).
    pub(crate) storage_samples: Option<u32>,
    /// The storage came from `glRenderbufferStorageMultisampleCoverageNV` (NV_framebuffer_multisample_coverage): the
    /// framebuffer completeness rule about equal color sample counts applies to it.
    pub(crate) nv_coverage: bool,
    pub(crate) info: Option<FormatInfo>,
    /// The format GL reports when the storage was merged with a separate depth / stencil renderbuffer's (`info`
    /// then describes the shared combined storage); `None` otherwise.
    pub(crate) gl_info: Option<FormatInfo>,
    /// The sized internal format, and the format as the application passed it.
    pub(crate) internal_format: GLenum,
    pub(crate) requested_format: GLenum,
    pub(crate) gpu: Option<TextureId>,
    /// Samples of the GPU texture (1 or 4; 1 for emulated multisample storage).
    pub(crate) gpu_samples: u32,
    /// Emulated multisample storage: a single-sample array with one layer per sample (`samples` is the GL count).
    pub(crate) ms_emu: Option<crate::textures::MsEmu>,
    /// Bumped when the storage is reallocated.
    pub(crate) generation: u64,
    pub(crate) views: HashMap<TextureViewDesc, TextureViewId>,
    /// The object label (`glObjectLabel`).
    pub label: String,
}

impl Renderbuffer {
    pub(crate) fn new(name: u32) -> Self {
        Renderbuffer {
            name,
            ever_bound: false,
            width: 0,
            height: 0,
            samples: 0,
            storage_samples: None,
            nv_coverage: false,
            info: None,
            gl_info: None,
            internal_format: GL_RGBA,
            requested_format: 0,
            gpu: None,
            gpu_samples: 1,
            ms_emu: None,
            generation: 0,
            views: HashMap::new(),
            label: String::new(),
        }
    }

    /// A cached view of the storage (`None`: no storage).
    pub(crate) fn view(&mut self, adapter: &dyn GraphicsAdapter, desc: TextureViewDesc) -> Option<TextureViewId> {
        let gpu = self.gpu?;
        Some(*self.views.entry(desc).or_insert_with_key(|d| adapter.create_texture_view(gpu, d)))
    }

    /// The format GL reports for the image (before any depth / stencil merge).
    pub(crate) fn gl_format(&self) -> Option<FormatInfo> {
        self.gl_info.or(self.info)
    }

    /// Releases the views and the storage once the recorded work is submitted. `shared`: another renderbuffer
    /// uses the same (merged depth / stencil) storage, which then stays alive.
    pub(crate) fn release(&mut self, stream: &mut CommandStream, shared: bool) {
        for (_, v) in self.views.drain() {
            stream.release_after_submit(Resource::TextureView(v));
        }
        if let Some(g) = self.gpu.take() {
            if !shared {
                stream.release_after_submit(Resource::Texture(g));
            }
        }
    }
}

/// Whether a renderbuffer other than `except` (live or deleted-but-attached) uses the GPU texture `gpu` (merged
/// depth / stencil storage).
pub(crate) fn gpu_shared(t: &ShareTables, except: &[u32], gpu: Option<TextureId>) -> bool {
    gpu.is_some()
        && (t.renderbuffers.iter().any(|(n, o)| !except.contains(&n) && o.gpu == gpu)
            || t.zombie_renderbuffers.iter().any(|(n, o)| !except.contains(n) && o.gpu == gpu))
}

/// The unsized base formats renderbuffers accept, as the sized formats the implementation stores them in.
fn sized_base_format(f: GLenum) -> GLenum {
    match f {
        GL_RED => GL_R8,
        GL_RG => GL_RG8,
        GL_RGB => GL_RGB8,
        GL_RGBA => GL_RGBA8,
        GL_DEPTH_COMPONENT => GL_DEPTH_COMPONENT24,
        GL_DEPTH_STENCIL => GL_DEPTH24_STENCIL8,
        GL_STENCIL_INDEX => GL_STENCIL_INDEX8,
        f => f,
    }
}

/// The (coverage samples, color samples) modes of NV_framebuffer_multisample_coverage.
pub(crate) fn coverage_modes() -> Vec<(u32, u32)> {
    SUPPORTED_SAMPLE_COUNTS.iter().flat_map(|&c| SUPPORTED_SAMPLE_COUNTS.iter().filter(move |&&k| k <= c).map(move |&k| (c, k))).collect()
}

pub(crate) fn round_sample_count(samples: u32) -> u32 {
    SUPPORTED_SAMPLE_COUNTS.iter().copied().find(|&n| n >= samples).unwrap_or(0)
}

/// The sRGB / linear counterpart WebGPU allows as a view format of the other.
pub(crate) fn srgb_pair(f: TextureFormat) -> Option<TextureFormat> {
    Some(match f {
        TextureFormat::Rgba8Unorm => TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Rgba8UnormSrgb => TextureFormat::Rgba8Unorm,
        TextureFormat::Bgra8Unorm => TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Bgra8UnormSrgb => TextureFormat::Bgra8Unorm,
        _ => return None,
    })
}

/// Nominal component sizes of the packed small color formats, which are stored with 8-bit components.
fn small_color_sizes(internal: GLenum) -> Option<[u32; 4]> {
    Some(match internal {
        GL_RGB5_A1 => [5, 5, 5, 1],
        GL_RGBA4 => [4, 4, 4, 4],
        GL_RGB565 => [5, 6, 5, 0],
        GL_RGBA2 => [2, 2, 2, 2],
        GL_R3_G3_B2 => [3, 3, 2, 0],
        GL_RGB4 => [4, 4, 4, 0],
        GL_RGB5 => [5, 5, 5, 0],
        _ => return None,
    })
}

/// `[R, G, B, A]` bits of a color format as GL reports them (0 for depth / stencil formats and absent
/// components); `nominal` reports the small packed formats at their nominal sizes (desktop GL).
pub(crate) fn component_sizes(info: &FormatInfo, nominal: bool) -> [u32; 4] {
    if info.depth || info.stencil {
        return [0; 4];
    }
    if nominal {
        if let Some(s) = small_color_sizes(info.internal) {
            return s;
        }
    }
    let n = usize::from(info.components);
    let fill = |b: &[u32]| -> [u32; 4] { std::array::from_fn(|i| if i < n { b[i.min(b.len() - 1)] } else { 0 }) };
    match info.internal {
        GL_RGB10_A2 | GL_RGB10_A2UI => return [10, 10, 10, 2],
        GL_R11F_G11F_B10F => return [11, 11, 10, 0],
        GL_RGB9_E5 => return [9, 9, 9, 0],
        GL_RGB10 => return fill(&[10]),
        GL_RGB12 | GL_RGBA12 => return fill(&[12]),
        // (What the storage holds them in does not change what they are.)
        GL_R16 | GL_R16_SNORM | GL_RG16 | GL_RG16_SNORM | GL_RGB16 | GL_RGB16_SNORM | GL_RGBA16 | GL_RGBA16_SNORM => return fill(&[16]),
        GL_R8_SNORM | GL_RG8_SNORM | GL_RGB8_SNORM | GL_RGBA8_SNORM => return fill(&[8]),
        _ => {}
    }
    let chans = u32::from(gpu_desc(info.gpu).n.max(1));
    fill(&[(info.bytes_per_texel * 8 + chans / 2) / chans])
}

/// Bits of the depth aspect of a format.
pub(crate) fn depth_bits(info: &FormatInfo) -> u32 {
    if !info.depth {
        0
    } else if info.gpu == TextureFormat::Depth16Unorm {
        16
    } else if matches!(info.gpu, TextureFormat::Depth24Plus | TextureFormat::Depth24PlusStencil8) {
        24
    } else {
        32
    }
}

impl Context {
    /// `glGenRenderbuffers`.
    pub fn gen_renderbuffers(&mut self, n: i32) -> GlResult<Vec<u32>> {
        self.new_renderbuffers(n, false, "glGenRenderbuffers")
    }

    /// `glCreateRenderbuffers`.
    pub fn create_renderbuffers(&mut self, n: i32) -> GlResult<Vec<u32>> {
        self.new_renderbuffers(n, true, "glCreateRenderbuffers")
    }

    fn new_renderbuffers(&mut self, n: i32, bound: bool, cmd: &str) -> GlResult<Vec<u32>> {
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value(format!("{cmd}: n < 0")))?;
        let mut t = self.share.lock();
        let names = t.renderbuffers.gen_names(n);
        for &name in &names {
            let mut rb = Renderbuffer::new(name);
            rb.ever_bound = bound;
            t.renderbuffers.insert(name, rb);
        }
        Ok(names)
    }

    /// `glDeleteRenderbuffers`: detaches the renderbuffers from the bound framebuffers and releases their storage
    /// once the recorded work is submitted.
    pub fn delete_renderbuffers(&mut self, names: &[u32]) {
        let share = self.share_ref();
        let mut t = share.lock();
        for &name in names.iter().filter(|&&n| n != 0) {
            let Some(mut rb) = t.renderbuffers.remove(name) else { continue };
            if self.framebuffers.renderbuffer == name {
                self.framebuffers.renderbuffer = 0;
            }
            let (draw, read) = (self.framebuffers.draw, self.framebuffers.read);
            for n in [draw, read] {
                if n != 0 {
                    if let Some(fb) = self.framebuffers.objects.get_mut(n) {
                        fb.detach(|a| matches!(a, super::Attachment::Renderbuffer { name: r } if *r == name));
                    }
                }
            }
            // A framebuffer that is not bound keeps the deleted renderbuffer attached (and alive).
            if self.attached_anywhere(|a| matches!(a, super::Attachment::Renderbuffer { name: r } if *r == name)) {
                let key = t.new_zombie_key(name);
                self.rekey_attachments(false, name, key);
                t.zombie_renderbuffers.insert(key, rb);
            } else {
                let shared = gpu_shared(&t, &[], rb.gpu);
                rb.release(&mut self.stream, shared);
            }
        }
    }

    /// `glIsRenderbuffer`: true for names bound at least once.
    pub fn is_renderbuffer(&self, name: u32) -> bool {
        self.share.lock().renderbuffers.get(name).is_some_and(|r| r.ever_bound)
    }

    /// `glBindRenderbuffer`.
    pub fn bind_renderbuffer(&mut self, target: GLenum, name: u32) -> GlResult<()> {
        if target != GL_RENDERBUFFER {
            return Err(GlError::invalid_enum("glBindRenderbuffer: invalid target"));
        }
        if name != 0 {
            let unreserved = self.legacy_formats();
            let mut t = self.share.lock();
            // Compatibility and ES: a name that was never generated creates the renderbuffer.
            if unreserved && !t.renderbuffers.is_name(name) {
                t.renderbuffers.insert(name, Renderbuffer::new(name));
            }
            match t.renderbuffers.get_mut(name) {
                Some(rb) => rb.ever_bound = true,
                None => return Err(GlError::invalid_operation("glBindRenderbuffer: invalid name")),
            }
        }
        self.framebuffers.renderbuffer = name;
        Ok(())
    }

    /// `glRenderbufferStorage`, `glRenderbufferStorageMultisample`: the renderbuffer bound to `target`.
    pub fn renderbuffer_storage(&mut self, target: GLenum, samples: i32, internalformat: GLenum, width: i32, height: i32, cmd: &str) -> GlResult<()> {
        if target != GL_RENDERBUFFER {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        let name = self.framebuffers.renderbuffer;
        if name == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: no renderbuffer bound")));
        }
        self.set_renderbuffer_storage(name, samples, internalformat, width, height, cmd)
    }

    /// `glRenderbufferStorageMultisampleAdvancedAMD` (AMD_framebuffer_multisample_advanced): the renderbuffer bound
    /// to `target`.
    #[allow(clippy::too_many_arguments)]
    pub fn renderbuffer_storage_advanced(&mut self, target: GLenum, samples: i32, storage_samples: i32, internalformat: GLenum, width: i32, height: i32) -> GlResult<()> {
        let cmd = "glRenderbufferStorageMultisampleAdvancedAMD";
        if target != GL_RENDERBUFFER {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        let name = self.framebuffers.renderbuffer;
        if name == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: no renderbuffer")));
        }
        self.storage_advanced(name, samples, storage_samples, internalformat, width, height, cmd, false)
    }

    /// `glRenderbufferStorageMultisampleCoverageNV` (NV_framebuffer_multisample_coverage): the renderbuffer bound to
    /// `target`. The coverage samples are the renderbuffer's samples, the color samples its storage; depth and
    /// stencil formats report the pair as given too.
    #[allow(clippy::too_many_arguments)]
    pub fn renderbuffer_storage_coverage(&mut self, target: GLenum, coverage_samples: i32, color_samples: i32, internalformat: GLenum, width: i32, height: i32) -> GlResult<()> {
        let cmd = "glRenderbufferStorageMultisampleCoverageNV";
        if target != GL_RENDERBUFFER {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        let name = self.framebuffers.renderbuffer;
        if name == 0 {
            return Err(GlError::invalid_operation(format!("{cmd}: no renderbuffer")));
        }
        self.storage_advanced(name, coverage_samples, color_samples, internalformat, width, height, cmd, true)
    }

    /// `glNamedRenderbufferStorageMultisampleCoverageEXT` (EXT_direct_state_access x NV_framebuffer_multisample_coverage).
    #[allow(clippy::too_many_arguments)]
    pub fn named_renderbuffer_storage_coverage(&mut self, renderbuffer: u32, coverage_samples: i32, color_samples: i32, internalformat: GLenum, width: i32, height: i32) -> GlResult<()> {
        let cmd = "glNamedRenderbufferStorageMultisampleCoverageEXT";
        if !self.share.lock().renderbuffers.is_object(renderbuffer) {
            return Err(GlError::invalid_operation(format!("{cmd}: no renderbuffer")));
        }
        self.storage_advanced(renderbuffer, coverage_samples, color_samples, internalformat, width, height, cmd, true)
    }

    /// `glNamedRenderbufferStorageMultisampleAdvancedAMD`.
    #[allow(clippy::too_many_arguments)]
    pub fn named_renderbuffer_storage_advanced(&mut self, renderbuffer: u32, samples: i32, storage_samples: i32, internalformat: GLenum, width: i32, height: i32) -> GlResult<()> {
        let cmd = "glNamedRenderbufferStorageMultisampleAdvancedAMD";
        if !self.share.lock().renderbuffers.is_object(renderbuffer) {
            return Err(GlError::invalid_operation(format!("{cmd}: no renderbuffer")));
        }
        self.storage_advanced(renderbuffer, samples, storage_samples, internalformat, width, height, cmd, false)
    }

    /// Separate coverage and storage sample counts. Color storage keeps all coverage samples (storage counts below
    /// the sample count are reported as given); depth / stencil take equal counts.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn storage_advanced(&mut self, name: u32, samples: i32, storage_samples: i32, internalformat: GLenum, width: i32, height: i32, cmd: &str, nv: bool) -> GlResult<()> {
        if samples < 0 || storage_samples < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative sample count")));
        }
        let zs = self.format_of(sized_base_format(internalformat)).is_some_and(|i| i.depth || i.stencil);
        let (s, ss) = (samples as u32, storage_samples as u32);
        if s > MAX_SAMPLES || ss > MAX_SAMPLES || ss > s || (zs && !nv && s != ss) {
            return Err(GlError::invalid_operation(format!("{cmd}: unsupported sample counts")));
        }
        self.set_renderbuffer_storage(name, samples, internalformat, width, height, cmd)?;
        if let Some(rb) = self.share.lock().renderbuffers.get_mut(name) {
            rb.nv_coverage = nv;
            if ss != s {
                rb.storage_samples = Some(ss);
            }
        }
        Ok(())
    }

    /// `glNamedRenderbufferStorage`, `glNamedRenderbufferStorageMultisample`.
    pub fn named_renderbuffer_storage(&mut self, renderbuffer: u32, samples: i32, internalformat: GLenum, width: i32, height: i32, cmd: &str) -> GlResult<()> {
        if !self.share.lock().renderbuffers.is_object(renderbuffer) {
            return Err(GlError::invalid_operation(format!("{cmd}: invalid renderbuffer")));
        }
        self.set_renderbuffer_storage(renderbuffer, samples, internalformat, width, height, cmd)
    }

    /// The common part: validation in the TS order, then (re)allocation.
    fn set_renderbuffer_storage(&mut self, name: u32, samples: i32, internalformat: GLenum, width: i32, height: i32, cmd: &str) -> GlResult<()> {
        let (es, native_es, compat) = (self.is_es(), self.is_native_es(), self.is_compat());
        // OpenGL ES 3.2 section 9.2.4: sized color-, depth- or stencil-renderable formats only (table 8.10).
        if native_es && (!crate::textures::es_renderable(internalformat) || (self.es_version() < 300 && crate::textures::es2_unrenderable(internalformat))) {
            return Err(GlError::invalid_enum(format!("{cmd}: format is not renderable")));
        }
        if let Some(rb) = self.share.lock().renderbuffers.get_mut(name) {
            rb.storage_samples = None;
            rb.nv_coverage = false;
        }
        let requested = internalformat;
        // EXT_texture_format_BGRA8888: BGRA_EXT / BGRA8_EXT renderbuffers are RGBA8 storage.
        let internalformat = if native_es { crate::textures::es_bgra_storage(internalformat).unwrap_or(internalformat) } else { internalformat };
        let mut internal = sized_base_format(internalformat);
        // Compatibility profile: base GL_ALPHA is ALPHA8.
        if compat && internal == GL_ALPHA {
            internal = 0x803C;
        }
        let info = self.format_of(internal);
        // The sized ALPHA formats are color-renderable in the compatibility profile (the other legacy formats are
        // accepted and make the framebuffer incomplete).
        let alpha_rb = compat && info.as_ref().is_some_and(|i| i.legacy.is_some());
        let Some(info) = info.filter(|_| alpha_rb || has_format_info(internal)) else {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format")));
        };
        if !gl_renderable(&info) {
            return Err(GlError::invalid_enum(format!("{cmd}: format is not renderable")));
        }
        let max = self.tex_limits().dim_2d as i64;
        if samples < 0 || width < 0 || height < 0 || i64::from(width) > max || i64::from(height) > max {
            return Err(GlError::invalid_value(format!("{cmd}: invalid size or sample count")));
        }
        let samples = samples as u32;
        let info = if samples > 0 { crate::formats::multisampled_info(info) } else { info };
        if samples > 0 && samples > multisample_counts(&info).first().copied().unwrap_or(0) {
            return Err(GlError::invalid_operation(format!("{cmd}: sample count not supported for this format")));
        }
        // Desktop GL: a request of 1 allocates one sample (RENDERBUFFER_SAMPLES 1, distinct from 0 and 2), stored
        // single-sampled.
        let n = if samples == 1 && !es {
            1
        } else if samples > 0 {
            round_sample_count(samples)
        } else {
            0
        };
        let (w, h) = (width as u32, height as u32);
        let emulated = n > 1 && w > 0 && h > 0 && needs_emulation(n, &info);
        let bytes = u64::from(w) * u64::from(h) * u64::from(info.bytes_per_texel.max(1)) * if emulated { u64::from(n) } else if n > 1 { 4 } else { 1 };
        if bytes > crate::textures::MAX_TEXTURE_BYTES {
            return Err(GlError::out_of_memory(format!("{cmd}: renderbuffer storage is too large")));
        }
        let share = self.share_ref();
        let mut t = share.lock();
        let old_gpu = t.renderbuffers.get(name).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: invalid renderbuffer")))?.gpu;
        let shared = gpu_shared(&t, &[name], old_gpu);
        let rb = t.renderbuffers.get_mut(name).ok_or_else(|| GlError::invalid_operation(format!("{cmd}: invalid renderbuffer")))?;
        rb.release(&mut self.stream, shared);
        rb.gl_info = None;
        rb.width = w;
        rb.height = h;
        rb.samples = n;
        rb.internal_format = internal;
        rb.requested_format = requested;
        rb.info = Some(info);
        rb.generation += 1;
        rb.gpu_samples = if n > 1 && !emulated { 4 } else { 1 };
        rb.ms_emu = None;
        if w == 0 || h == 0 {
            return Ok(());
        }
        if emulated {
            let emu = crate::textures::MsEmu { samples: n, wrap: 0, layer_limit: self.limits().max_texture_array_layers.min(u64::from(u32::MAX)) as u32 };
            let id = self.adapter.create_texture(&TextureDesc {
                label: "Twilight emulated multisample renderbuffer",
                size: Extent3d { width: w, height: h, depth_or_array_layers: n },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: info.gpu,
                usage: ms_usage(&info, self.adapter.features()),
                view_formats: srgb_pair(info.gpu).into_iter().collect(),
            });
            rb.gpu = Some(id);
            rb.ms_emu = Some(emu);
            self.init_emulated_ms(id, &info, n);
            return Ok(());
        }
        let mut usage = texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST;
        if info.renderable {
            usage |= texture_usage::RENDER_ATTACHMENT;
        }
        let id = self.adapter.create_texture(&TextureDesc {
            label: "Twilight renderbuffer",
            size: Extent3d::d2(w, h),
            mip_level_count: 1,
            sample_count: rb.gpu_samples,
            dimension: TextureDimension::D2,
            format: info.gpu,
            usage,
            view_formats: srgb_pair(info.gpu).into_iter().collect(),
        });
        rb.gpu = Some(id);
        let view = rb.view(self.adapter.as_ref(), TextureViewDesc::default());
        // GL leaves the contents undefined; like WebGL, depth starts at 1.0, stencil at 0 and the hidden alpha of
        // RGB formats stored as RGBA at 1.
        if let (true, Some(view)) = (info.renderable, view) {
            if info.depth || info.stencil {
                self.stream.begin_render_pass(RenderPassDesc {
                    color: Vec::new(),
                    depth_stencil: Some(DepthStencilAttachment::new(view, info.gpu, Some(LoadOp::Clear(1.0)), Some(LoadOp::Clear(0)))),
                    occlusion_query_set: None,
                });
                self.stream.end_pass();
            } else if info.components == 3 && !matches!(info.gpu, TextureFormat::Rg11b10Ufloat | TextureFormat::Rgb9e5Ufloat) {
                self.stream.begin_render_pass(RenderPassDesc {
                    color: vec![Some(ColorAttachment { view, resolve_target: None, depth_slice: None, load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), store: true })],
                    depth_stencil: None,
                    occlusion_query_set: None,
                });
                self.stream.end_pass();
            }
        }
        Ok(())
    }

    /// The GPU image of a renderbuffer, for copies between images (`glCopyImageSubData`): GPU texture, format,
    /// format info, width, height and GPU samples. `None` without storage.
    pub fn renderbuffer_image(&self, name: u32) -> Option<(TextureId, TextureFormat, FormatInfo, u32, u32, u32)> {
        let t = self.share.lock();
        let rb = t.renderbuffers.get(name)?;
        let info = rb.info?;
        Some((rb.gpu?, info.gpu, info, rb.width, rb.height, rb.gpu_samples))
    }

    /// `glGetRenderbufferParameteriv`.
    pub fn get_renderbuffer_parameter(&mut self, target: GLenum, pname: GLenum) -> GlResult<i32> {
        if target != GL_RENDERBUFFER {
            return Err(GlError::invalid_enum("glGetRenderbufferParameteriv: invalid target"));
        }
        let name = self.framebuffers.renderbuffer;
        if name == 0 {
            return Err(GlError::invalid_operation("glGetRenderbufferParameteriv: no renderbuffer bound"));
        }
        self.renderbuffer_param(name, pname)
    }

    /// `glGetNamedRenderbufferParameteriv`.
    pub fn get_named_renderbuffer_parameter(&mut self, renderbuffer: u32, pname: GLenum) -> GlResult<i32> {
        if !self.share.lock().renderbuffers.is_object(renderbuffer) {
            return Err(GlError::invalid_operation("glGetNamedRenderbufferParameteriv: invalid renderbuffer"));
        }
        self.renderbuffer_param(renderbuffer, pname)
    }

    fn renderbuffer_param(&self, name: u32, pname: GLenum) -> GlResult<i32> {
        let t = self.share.lock();
        let rb = t.renderbuffers.get(name).ok_or_else(|| GlError::invalid_operation("invalid renderbuffer"))?;
        let gl_info = rb.gl_format();
        let info = gl_info.as_ref();
        let compat = self.is_compat();
        let v = match pname {
            GL_RENDERBUFFER_WIDTH => rb.width,
            GL_RENDERBUFFER_HEIGHT => rb.height,
            // Compatibility profile (as Mesa): unsized formats are reported as specified.
            GL_RENDERBUFFER_INTERNAL_FORMAT => {
                if info.is_none() && self.is_es() {
                    GL_RGBA4
                } else if compat && info.is_some() && rb.requested_format != 0 {
                    rb.requested_format
                } else {
                    rb.internal_format
                }
            }
            GL_RENDERBUFFER_SAMPLES => rb.samples,
            GL_RENDERBUFFER_STORAGE_SAMPLES_AMD => rb.storage_samples.unwrap_or(rb.samples),
            GL_RENDERBUFFER_COLOR_SAMPLES_NV if !self.is_es() => rb.storage_samples.unwrap_or(rb.samples),
            GL_RENDERBUFFER_RED_SIZE | GL_RENDERBUFFER_GREEN_SIZE | GL_RENDERBUFFER_BLUE_SIZE | GL_RENDERBUFFER_ALPHA_SIZE => {
                let idx = (pname - GL_RENDERBUFFER_RED_SIZE) as usize;
                info.map_or(0, |i| component_sizes(i, !self.is_es())[idx.min(3)])
            }
            GL_RENDERBUFFER_DEPTH_SIZE => info.map_or(0, depth_bits),
            GL_RENDERBUFFER_STENCIL_SIZE => u32::from(info.is_some_and(|i| i.stencil)) * 8,
            _ => return Err(GlError::invalid_enum("glGetRenderbufferParameteriv: invalid pname")),
        };
        Ok(v as i32)
    }
}
