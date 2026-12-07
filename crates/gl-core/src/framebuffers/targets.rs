//! Framebuffer attachments as GPU images: the draw framebuffer's render targets ([`DrawTargets`], what the draw
//! path and the clears render to) and the images the read paths (reads, blits, copies) take pixels from.
//!
//! Resolution locks the share group (textures and renderbuffers are shared objects); attachments whose object is
//! gone resolve to `None` ("detached").

use gpu::{FormatKind, TextureFormat, TextureId, TextureViewDesc, TextureViewId, ViewDimension};

use super::renderbuffers::srgb_pair;
use crate::draw::ColorKind;
use super::{Attachment, Buf, DefaultFramebuffer, Framebuffer, DEPTH_STENCIL_FORMAT, MAX_DRAW_BUFFERS};
use crate::enums::*;
use crate::formats::FormatInfo;
use crate::passes::{BlitSource, BlitTarget, MsBlit, SampleKind, SampleSel, SrcMs};
use crate::share::ShareTables;
use crate::textures::{MsEmu, MsObj};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// What GL knows about an attachment's image, without GPU handles.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttInfo {
    /// `None`: the texture has no storage (or the renderbuffer none).
    pub info: Option<FormatInfo>,
    /// The format GL reports for the image: `info`, except for renderbuffers whose storage was merged into a
    /// combined depth / stencil one.
    pub gl_info: Option<FormatInfo>,
    /// The sized internal format of the image as the application specified it.
    pub internal: GLenum,
    pub width: u32,
    pub height: u32,
    /// `GL_RENDERBUFFER_SAMPLES` / `GL_TEXTURE_SAMPLES`: 0 for single-sample images.
    pub gl_samples: u32,
    /// EXT_multisampled_render_to_texture: the sample count of the implicit multisample buffer of a texture
    /// attachment (`GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_SAMPLES_EXT`); such an image is single-sample for everything but
    /// completeness (`gl_samples` stays 0).
    pub implicit_samples: u32,
    /// Samples of the GPU texture (1 for emulated multisample storage).
    pub gpu_samples: u32,
    /// Emulated multisample storage (`gl_samples` is then the GL count and `gpu_samples` 1).
    pub ms_emu: Option<MsEmu>,
    /// Layers of the image (3D: depth, arrays, cube maps: 6), 1 otherwise.
    pub layers: u32,
    /// Every layer is attached (`glFramebufferTexture` of a 3D, array or cube map texture).
    pub layered: bool,
    pub is_3d: bool,
    /// The texture target (0: a renderbuffer).
    pub target: GLenum,
    pub fixed_sample_locations: bool,
    /// The GPU storage exists and has the attached level.
    pub has_storage: bool,
}

/// The textures and renderbuffers with a layer count a layered attachment renders to.
fn is_layered_target(target: GLenum) -> bool {
    matches!(
        target,
        GL_TEXTURE_3D
            | GL_TEXTURE_2D_ARRAY
            | GL_TEXTURE_CUBE_MAP
            | GL_TEXTURE_CUBE_MAP_ARRAY
            | GL_TEXTURE_1D_ARRAY
            | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
    )
}

/// The image of attachment `a`; `None` when its object does not exist (a deleted texture or renderbuffer).
pub(crate) fn attachment_info(t: &ShareTables, a: &Attachment) -> Option<AttInfo> {
    match *a {
        Attachment::Renderbuffer { name } => {
            let rb = t.attached_renderbuffer(name)?;
            Some(AttInfo {
                info: rb.info,
                gl_info: rb.gl_format(),
                internal: rb.internal_format,
                width: rb.width,
                height: rb.height,
                gl_samples: rb.samples,
                implicit_samples: 0,
                gpu_samples: rb.gpu_samples,
                ms_emu: rb.ms_emu,
                layers: 1,
                layered: false,
                is_3d: false,
                target: 0,
                fixed_sample_locations: true,
                has_storage: rb.gpu.is_some(),
            })
        }
        Attachment::Texture { name, level, layer, msaa, .. } => {
            let tex = t.attached_texture(name).filter(|t| t.target != 0)?;
            let ext = tex.level_extent(level);
            let (w, h, layers) = ext.unwrap_or((0, 0, 1));
            let ms = crate::textures::is_multisample_target(tex.target);
            Some(AttInfo {
                info: tex.format,
                gl_info: tex.format,
                internal: tex.level_info(level).map_or(0, |l| l.internal_format),
                width: w,
                height: h,
                gl_samples: if ms { tex.samples } else { 0 },
                implicit_samples: if ms { 0 } else { msaa },
                gpu_samples: if tex.ms_emu.is_some() { 1 } else { tex.samples.max(1) },
                ms_emu: tex.ms_emu,
                layers,
                layered: layer.is_none() && is_layered_target(tex.target),
                is_3d: tex.target == GL_TEXTURE_3D,
                target: tex.target,
                fixed_sample_locations: tex.fixed_sample_locations,
                has_storage: tex.gpu.is_some() && level < tex.levels && ext.is_some(),
            })
        }
    }
}

/// A resolved attachment image: GPU texture and the single-level, single-layer view of it that a pass renders
/// to (a 3D texture: the 3D view of the level and `layer` is the slice).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Image {
    pub texture: TextureId,
    pub view: TextureViewId,
    /// The format of `view` (the linear twin of an sRGB format while `GL_FRAMEBUFFER_SRGB` is off).
    pub format: TextureFormat,
    pub info: FormatInfo,
    pub internal: GLenum,
    /// GPU mip level and layer (3D: the slice).
    pub level: u32,
    pub layer: u32,
    pub is_3d: bool,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub gl_samples: u32,
    /// Emulated multisample storage: `view` is then the 2D view of one sample's layer (`layer` its array layer),
    /// or - read images - a 2D-array view of all the sample layers of the GL layer (`layer` the first one).
    pub emu: Option<MsEmu>,
    pub layers: u32,
    pub layered: bool,
}

/// The linear twin of an sRGB format (others: themselves).
fn linear_of(f: TextureFormat) -> TextureFormat {
    match f {
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb => srgb_pair(f).unwrap_or(f),
        f => f,
    }
}

/// A color target of the draw framebuffer.
#[derive(Clone, Copy, Debug)]
pub struct ColorTarget {
    pub view: TextureViewId,
    /// The slice of a 3D view.
    pub depth_slice: Option<u32>,
    /// The format of the view.
    pub format: TextureFormat,
    pub texture: TextureId,
    pub info: FormatInfo,
    /// GPU mip level and layer (3D: slice) of the image.
    pub level: u32,
    pub layer: u32,
    /// RGB formats stored as RGBA: the hidden alpha must never be written (write masks drop it, clears use 1).
    pub no_alpha: bool,
    /// Size of the attached image.
    pub width: u32,
    pub height: u32,
    /// A multisampled default framebuffer buffer: the single-sample view the pass resolves to (`resolve_target` of the
    /// pass's color attachment; every pass writing `view` must list it, so that reads and presentation see the
    /// result). Always `None` for framebuffer objects.
    pub resolve: Option<TextureViewId>,
    /// The scalar kind of the format (TS `kind`).
    pub kind: ColorKind,
    /// Blendable as a render attachment (TS `blendable`).
    pub blendable: bool,
    /// Normalized GL format stored in a floating-point texture (RGB10 / RGB12 / RGBA12 ...): writes clamp to its range.
    pub norm: Option<NormKind>,
    /// Stand-in attachment of a framebuffer without attachments: never written (TS `noWrite`).
    pub no_write: bool,
}

/// The range a normalized format stored as float is clamped to (TS `ColorTarget.norm`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NormKind {
    Unorm,
    Snorm,
}

/// The depth / stencil target of the draw framebuffer.
#[derive(Clone, Copy, Debug)]
pub struct DepthTarget {
    /// A view of every aspect of the format.
    pub view: TextureViewId,
    pub format: TextureFormat,
    pub texture: TextureId,
    pub info: FormatInfo,
    pub level: u32,
    pub layer: u32,
    /// A depth buffer is attached (else depth testing and writes are inert).
    pub depth: bool,
    /// A stencil buffer is attached.
    pub stencil: bool,
    /// Size of the attached image.
    pub width: u32,
    pub height: u32,
}

/// The draw framebuffer as render targets.
#[derive(Clone, Debug)]
pub struct DrawTargets {
    /// The framebuffer name (0: default).
    pub framebuffer: u32,
    /// One entry per draw buffer (`None`: `GL_NONE` or nothing attached); trailing `None`s are removed.
    pub colors: Vec<Option<ColorTarget>>,
    pub depth: Option<DepthTarget>,
    /// The framebuffer size: the intersection of the attachments (the default size of a framebuffer without
    /// attachments).
    pub width: u32,
    pub height: u32,
    /// Samples of the GPU attachments (1 or 4; 1 for emulated multisample attachments).
    pub samples: u32,
    /// The GL sample count when the attachments are emulated multisample images (0: none are): the targets are
    /// those of one sample, see [`Context::fb_targets_sample`]. Natively multisampled attachments that share the
    /// framebuffer with emulated ones have been converted.
    pub ms_emu: u32,
    /// `Some(n)`: layered attachments with up to `n` layers (the targets are those of the layer asked for).
    pub layers: Option<u32>,
    /// Every attachment has the size of the framebuffer; else WebGPU passes need stand-in attachments (clears and
    /// blits handle the sizes themselves; draws use [`Context::draw_render_targets`]).
    pub uniform_size: bool,
    /// Default framebuffer only: the number of buffer sets a draw buffer such as `GL_FRONT_AND_BACK` selects (1
    /// otherwise). Draws and clears run once per `k` in `0..split` with [`Context::fb_targets_split`]; the targets
    /// after the first have no depth / stencil target.
    pub split: u32,
    /// Identifies the targets (views and attachment kinds): equal keys mean the same pass (TS `key`).
    pub key: String,
    /// Stand-ins of attachments larger than the framebuffer (see [`Context::draw_render_targets`]).
    pub proxies: Vec<AttachmentProxy>,
    /// The depth / stencil attachment is bound read-only: the draw samples the texture it is attached to and writes neither
    /// aspect (GL allows it, WebGPU allows it with a read-only attachment).
    pub depth_read_only: bool,
}

/// An attachment rendered through a stand-in of the framebuffer's size (GL renders into the intersection of
/// differently sized attachments, WebGPU needs equal sizes): the contents of the region are copied in before and out
/// after each pass (TS `AttachmentProxy`).
#[derive(Clone, Copy, Debug)]
pub struct AttachmentProxy {
    pub proxy: TextureId,
    pub real: TextureId,
    pub format: TextureFormat,
    pub level: u32,
    /// Array layer, or the slice of a 3D texture.
    pub z: u32,
    pub real_width: u32,
    pub real_height: u32,
    pub depth: bool,
    /// GL_RGB9_E5 attachment: an rgba16float stand-in, unpacked in and packed out.
    pub pack: bool,
    /// The real texture is a 3D texture (`z` is a slice).
    pub is_3d: bool,
    /// `Some`: this entry is one image of a split depth / stencil pair (see [`SplitPart`]); `proxy` is then the combined
    /// depth-stencil stand-in, of format `combined`, and `format` the real image's format.
    pub split: Option<SplitPart>,
    /// The format of `proxy` (for a split pair: the combined depth-stencil format).
    pub combined: TextureFormat,
}

/// Which aspect of a split depth / stencil pair an [`AttachmentProxy`] carries. A framebuffer whose depth and stencil
/// are different images renders through one combined depth-stencil stand-in (WebGPU passes take one attachment): the
/// depth image's depth aspect and the stencil image's stencil aspect are copied in before each pass and out after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitPart {
    Depth,
    Stencil,
}

impl Context {
    /// Whether `GL_FRAMEBUFFER_SRGB` is enabled.
    pub(crate) fn framebuffer_srgb(&self) -> bool {
        self.state.enabled(GL_FRAMEBUFFER_SRGB) == Some(true)
    }

    /// The single-sample image of color buffer `b` of the default framebuffer `d` (its resolve texture when it is
    /// multisampled).
    fn default_buf_image(&self, d: &DefaultFramebuffer, b: Buf) -> Option<Image> {
        // Without alpha the back buffer is RGB8 (etc.), stored with a hidden alpha of 1.
        let internal = d.config.color_format;
        let info = self.format_of(internal)?;
        let (texture, view) = d.buf(b).image();
        Some(Image {
            texture,
            view,
            format: d.view_format,
            info,
            internal: d.config.color_format,
            level: 0,
            layer: 0,
            is_3d: false,
            width: d.width,
            height: d.height,
            samples: 1,
            gl_samples: 0,
            emu: None,
            layers: 1,
            layered: false,
        })
    }

    /// The depth / stencil image of the default framebuffer `d` (multisampled when it is). Emulated storage: the image
    /// is the layer of sample 0 (what a resolve of depth and stencil reads).
    fn default_depth_image_of(&self, d: &DefaultFramebuffer) -> Option<Image> {
        let (texture, view) = d.depth_stencil?;
        let emu = d.config.emulated_samples().is_some();
        let view = if emu { d.depth_view(0)? } else { view };
        let info = self.format_of(GL_DEPTH24_STENCIL8)?;
        Some(Image {
            texture,
            view,
            format: DEPTH_STENCIL_FORMAT,
            info,
            internal: GL_DEPTH24_STENCIL8,
            level: 0,
            layer: 0,
            is_3d: false,
            width: d.width,
            height: d.height,
            samples: if emu { 1 } else { d.config.samples },
            gl_samples: if !emu && d.config.samples > 1 { d.config.samples } else { 0 },
            emu: None,
            layers: 1,
            layered: false,
        })
    }

    /// Resolves an attachment to its GPU image. `layer` picks the layer of a layered attachment (default 0).
    /// `srgb`: view sRGB formats as sRGB (else as their linear twin, so that stored values are not converted).
    /// Emulated multisample images get the array view of all their sample layers (see [`Image::emu`]).
    pub(crate) fn resolve_image(&mut self, a: &Attachment, layer: Option<u32>, srgb: bool) -> Option<Image> {
        self.resolve_image_ms(a, layer, srgb, None)
    }

    /// [`Context::resolve_image`] with a `sample` of emulated multisample images: `Some(s)` resolves to the 2D view
    /// of sample `s`'s layer (what a pass renders to), `None` to the array view of all samples (what blits and
    /// reads load from). Other images ignore it. Wrapped storage (more sample slots than array layers) has no
    /// attachment image.
    pub(crate) fn resolve_image_ms(&mut self, a: &Attachment, layer: Option<u32>, srgb: bool, sample: Option<u32>) -> Option<Image> {
        let share = self.share_ref();
        let mv_view = self.framebuffers.mv_view;
        let mut t = share.lock();
        let att = attachment_info(&t, a)?;
        let info = att.info?;
        if !att.has_storage || att.ms_emu.is_some_and(|e| e.wrap != 0) {
            return None;
        }
        let format = if srgb { info.gpu } else { linear_of(info.gpu) };
        // A texture view of one format of an sRGB / linear pair (`glTextureView`) shares the GPU texture of the other
        // one: the view names its format whenever the pair exists.
        let fmt_override = (format != info.gpu || srgb_pair(info.gpu).is_some()).then_some(format);
        let adapter = self.adapter.clone();
        // The view of an emulated image: one sample layer or all of them, starting at slot `base`.
        let emu_view = |emu: MsEmu, base: u32| -> (u32, TextureViewDesc) {
            let desc = TextureViewDesc { format: fmt_override, mip_level_count: Some(1), ..TextureViewDesc::default() };
            match sample {
                Some(s) => {
                    let z = base + s.min(emu.samples - 1);
                    (z, TextureViewDesc { dimension: Some(ViewDimension::D2), base_array_layer: z, array_layer_count: Some(1), ..desc })
                }
                None => (base, TextureViewDesc { dimension: Some(ViewDimension::D2Array), base_array_layer: base, array_layer_count: Some(emu.samples), ..desc }),
            }
        };
        match *a {
            Attachment::Renderbuffer { name } => {
                let rb = t.attached_renderbuffer_mut(name)?;
                let texture = rb.gpu?;
                let (gpu_layer, desc) = match rb.ms_emu {
                    Some(emu) => emu_view(emu, 0),
                    None => (0, TextureViewDesc { format: fmt_override, ..TextureViewDesc::default() }),
                };
                let view = rb.view(adapter.as_ref(), desc)?;
                Some(Image {
                    texture,
                    view,
                    format,
                    info,
                    internal: att.internal,
                    level: 0,
                    layer: gpu_layer,
                    is_3d: false,
                    width: att.width,
                    height: att.height,
                    samples: att.gpu_samples,
                    gl_samples: att.gl_samples,
                    emu: att.ms_emu,
                    layers: 1,
                    layered: false,
                })
            }
            Attachment::Texture { name, level, layer: attached, views, .. } => {
                let tex = t.attached_texture_mut(name)?;
                // (`gpu` is read: refresh the copy of an alias group.)
                self.alias_sync(tex);
                let mut texture = tex.gpu?;
                // (A layer beyond a layered attachment's layers is no target; its view is made for the last layer.)
                // OVR_multiview: the layer of the view being rendered (`mv_view`; view 0 outside a per-view loop).
                let l = if views > 0 {
                    attached.unwrap_or(0) + mv_view.unwrap_or(0).min(views - 1)
                } else {
                    attached.unwrap_or_else(|| layer.unwrap_or(0).min(att.layers.saturating_sub(1)))
                };
                let gpu_level = tex.gpu_level(level);
                let mut desc = TextureViewDesc {
                    format: fmt_override,
                    base_mip_level: gpu_level,
                    mip_level_count: Some(1),
                    ..TextureViewDesc::default()
                };
                let gpu_layer = if let Some(emu) = tex.ms_emu {
                    // GL layer L, sample s: array layer L * samples + s.
                    let (z, d) = emu_view(emu, tex.gpu_layer(l) * emu.samples);
                    desc = d;
                    z
                } else if att.is_3d {
                    desc.dimension = Some(ViewDimension::D3);
                    l
                } else {
                    desc.dimension = Some(ViewDimension::D2);
                    desc.base_array_layer = tex.gpu_layer(l);
                    desc.array_layer_count = Some(1);
                    tex.gpu_layer(l)
                };
                let (view, gpu_layer) = if tex.ms_layers.is_empty() {
                    (tex.view(adapter.as_ref(), desc), gpu_layer)
                } else {
                    // Per-layer native multisample storage: the GL layer is its own 2D texture.
                    desc.dimension = Some(ViewDimension::D2);
                    desc.base_array_layer = 0;
                    desc.array_layer_count = Some(1);
                    let (lt, v) = tex.ms_layer_view(adapter.as_ref(), l, desc);
                    texture = lt;
                    (v, 0)
                };
                Some(Image {
                    texture,
                    view,
                    format,
                    info,
                    internal: att.internal,
                    level: gpu_level,
                    layer: gpu_layer,
                    is_3d: att.is_3d,
                    width: att.width,
                    height: att.height,
                    samples: att.gpu_samples,
                    gl_samples: att.gl_samples,
                    emu: att.ms_emu,
                    layers: att.layers,
                    layered: att.layered,
                })
            }
        }
    }

    /// GL's view of the image at an attachment point of framebuffer `fb` (`GL_COLOR_ATTACHMENTi`,
    /// `GL_DEPTH_ATTACHMENT`, `GL_STENCIL_ATTACHMENT`; the default framebuffer: any color point is its color
    /// buffer): `None` when nothing is attached.
    pub(crate) fn fb_image_info(&self, fb: u32, point: GLenum) -> Option<AttInfo> {
        self.fb_image_info_with(None, fb, point)
    }

    /// [`Self::fb_image_info`] for callers that already hold the share lock (`t`): locking again would deadlock.
    pub(crate) fn fb_image_info_with(&self, t: Option<&ShareTables>, fb: u32, point: GLenum) -> Option<AttInfo> {
        if fb == 0 {
            let d = self.default_draw();
            let (img, wanted) = match point {
                GL_DEPTH_ATTACHMENT | GL_DEPTH => (self.default_depth_image_of(&d)?, d.config.depth),
                GL_STENCIL_ATTACHMENT | GL_STENCIL => (self.default_depth_image_of(&d)?, d.config.stencil),
                _ => (self.default_buf_image(&d, Buf::BackLeft)?, true),
            };
            let aspect_ok = match point {
                GL_DEPTH_ATTACHMENT | GL_DEPTH => img.info.depth,
                GL_STENCIL_ATTACHMENT | GL_STENCIL => img.info.stencil,
                _ => true,
            };
            return (wanted && aspect_ok).then_some(AttInfo {
                info: Some(img.info),
                gl_info: self.format_of(img.internal).or(Some(img.info)),
                internal: img.internal,
                width: img.width,
                height: img.height,
                gl_samples: if d.config.samples > 1 { d.config.samples } else { 0 },
                implicit_samples: 0,
                gpu_samples: if d.config.emulated_samples().is_some() { 1 } else { d.config.samples },
                ms_emu: None,
                layers: 1,
                layered: false,
                is_3d: false,
                target: 0,
                fixed_sample_locations: true,
                has_storage: true,
            });
        }
        let a = self.framebuffers.get(fb)?.attachment_at(point)?;
        match t {
            Some(t) => attachment_info(t, &a),
            None => attachment_info(&self.share.lock(), &a),
        }
    }

    /// `(samples, multisample)` of a framebuffer: the samples of its first attachment (at least 1) and whether it
    /// is a multisample image (even with 1 sample).
    pub(crate) fn fb_sample_info(&self, fb: u32) -> (u32, bool) {
        let Some(f) = self.framebuffers.get(fb) else { return (1, false) };
        if fb == 0 {
            let samples = self.surface_config().samples;
            return (samples, samples > 1);
        }
        let t = self.share.lock();
        if let Some(ai) = f.attachments().find_map(|a| attachment_info(&t, &a)) {
            return (ai.gl_samples.max(1), ai.gl_samples > 0);
        }
        (if f.default_samples > 1 { f.default_samples.next_power_of_two().min(32) } else { 1 }, false)
    }

    /// The GL sample count of an emulated multisample framebuffer, 0 when it is not one (an attachment of the
    /// framebuffer is an emulated image, or - without attachments - `GL_FRAMEBUFFER_DEFAULT_SAMPLES` is a count WebGPU
    /// cannot render natively). Natively multisampled attachments of an emulated framebuffer are converted to the
    /// emulated representation (permanently), so that all attachments are rendered per sample.
    pub(crate) fn fb_ms_emu(&mut self, fb: u32) -> u32 {
        // A draw running per sample on stand-ins of the attachments (`ms_emulation::begin_stand_ins`).
        if let Some(o) = self.draw.ms_stand_ins.as_ref().filter(|o| o.fb == fb) {
            return o.samples;
        }
        if fb == 0 {
            // The default framebuffer is emulated for the sample counts WebGPU lacks (see `default.rs`).
            return self.surface_config().emulated_samples().unwrap_or(0);
        }
        let Some(f) = self.framebuffers.get(fb) else { return 0 };
        if f.attachments().next().is_none() {
            let d = if f.default_samples > 1 { f.default_samples.next_power_of_two().min(32) } else { 0 };
            return if d == 4 { 0 } else { d };
        }
        let programmable = self.has_programmable_locations(fb);
        let mut n = 0;
        let mut natives = Vec::new();
        {
            let t = self.share.lock();
            for a in f.attachments() {
                let a = &a;
                let Some(i) = attachment_info(&t, a) else { continue };
                if let Some(e) = i.ms_emu {
                    n = e.samples;
                } else if i.gpu_samples > 1 {
                    // Programmable sample locations: WebGPU's native pattern is fixed, so the framebuffer is rendered
                    // per sample like the ones with other sample counts.
                    if programmable && n == 0 {
                        n = i.gl_samples;
                    }
                    natives.push(match *a {
                        Attachment::Renderbuffer { name } => MsObj::Renderbuffer(name),
                        Attachment::Texture { name, .. } => MsObj::Texture(name),
                    });
                }
            }
        }
        if n > 0 {
            for o in natives {
                self.convert_to_emulated(o);
            }
        }
        n
    }

    /// The draw framebuffer as render targets (the layer 0 of layered attachments).
    /// `GL_INVALID_FRAMEBUFFER_OPERATION` when it is incomplete.
    pub fn draw_targets(&mut self) -> GlResult<DrawTargets> {
        self.fb_targets(self.framebuffers.draw, None)
    }

    /// The render targets of framebuffer `fb`; `layer` selects the layer of layered attachments (attachments with
    /// fewer layers are left out).
    pub fn fb_targets(&mut self, fb: u32, layer: Option<u32>) -> GlResult<DrawTargets> {
        self.fb_targets_sample(fb, layer, 0)
    }

    /// [`Context::fb_targets_sample`] for buffer set `split` of the default framebuffer (see [`DrawTargets::split`]); other
    /// framebuffers ignore it.
    pub fn fb_targets_split(&mut self, fb: u32, layer: Option<u32>, sample: u32, split: u32) -> GlResult<DrawTargets> {
        if fb == 0 {
            let f = self.framebuffers.get(0).ok_or_else(|| GlError::invalid_operation("invalid framebuffer"))?;
            return self.default_targets(f, split as usize, sample);
        }
        self.fb_targets_sample(fb, layer, sample)
    }

    /// [`Context::fb_targets`] for one `sample` of an emulated multisample framebuffer (`DrawTargets::ms_emu`):
    /// the targets are the layers of that sample. The sample is ignored by other framebuffers.
    pub fn fb_targets_sample(&mut self, fb: u32, layer: Option<u32>, sample: u32) -> GlResult<DrawTargets> {
        if fb == 0 {
            // Borrowed, not cloned: `default_targets` only reads the default framebuffer's state.
            let f = self.framebuffers.get(0).ok_or_else(|| GlError::invalid_operation("invalid framebuffer"))?;
            return self.default_targets(f, 0, sample);
        }
        let f = self
            .framebuffers
            .get(fb)
            .ok_or_else(|| GlError::invalid_operation("invalid framebuffer"))?
            .clone();
        if self.draw.fb_status_checked != Some(fb) && self.framebuffer_status_mut(fb) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation("framebuffer incomplete"));
        }
        let srgb = self.framebuffer_srgb();
        let ms_emu = self.fb_ms_emu(fb);
        let mut colors: Vec<Option<ColorTarget>> = Vec::with_capacity(MAX_DRAW_BUFFERS);
        let (mut w, mut h) = (u32::MAX, u32::MAX);
        let mut largest = (0, 0);
        let mut has_images = false;
        let mut samples = 1;
        let mut layers: Option<u32> = None;
        let mut note = |img: &Image| {
            w = w.min(img.width);
            h = h.min(img.height);
            largest.0 = largest.0.max(img.width);
            largest.1 = largest.1.max(img.height);
            has_images = true;
            samples = img.samples;
            if img.layered {
                layers = Some(layers.map_or(img.layers, |l| l.max(img.layers)));
            }
        };
        // Rasterization dimensions include attached images even when their
        // draw buffers are disabled. In particular, GL_NONE does not turn an
        // attached framebuffer into a zero-sized attachmentless framebuffer.
        for attachment in f.color.iter().flatten() {
            if let Some(image) = self.resolve_image_ms(attachment, layer, srgb, Some(sample)) {
                note(&image);
            }
        }
        for i in 0..MAX_DRAW_BUFFERS {
            let db = f.draw_buffers[i];
            let a = if (GL_COLOR_ATTACHMENT0..GL_COLOR_ATTACHMENT0 + MAX_DRAW_BUFFERS as u32).contains(&db) {
                f.color[(db - GL_COLOR_ATTACHMENT0) as usize]
            } else {
                None
            };
            let Some(a) = a else {
                colors.push(None);
                continue;
            };
            let Some(img) = self.resolve_image_ms(&a, layer, srgb, Some(sample)) else {
                colors.push(None);
                continue;
            };
            note(&img);
            // A layer beyond a layered attachment's layers: not a target of that layer.
            if img.layered && layer.is_some_and(|l| l >= img.layers) {
                colors.push(None);
                continue;
            }
            self.alias_write_attachment(&a);
            colors.push(Some(ColorTarget {
                view: img.view,
                depth_slice: img.is_3d.then_some(img.layer),
                format: img.format,
                texture: img.texture,
                info: img.info,
                level: img.level,
                layer: img.layer,
                no_alpha: no_alpha(&img.info),
                width: img.width,
                height: img.height,
                kind: crate::draw::util::format_kind(img.format),
                blendable: img.info.blendable,
                norm: norm_of(&img.info, img.format),
                no_write: false,
                resolve: None,
            }));
        }
        while colors.last().is_some_and(Option::is_none) {
            colors.pop();
        }
        let mut depth = None;
        // Separate depth and stencil images (renderbuffers that are not merged, textures, other levels or layers of one
        // texture): both are noted, and the targets are one combined stand-in (`split_depth_stencil`, sized below).
        let mut split = None;
        if let Some((d, s)) = f.depth.zip(f.stencil).filter(|(d, s)| d != s) {
            if let (Some(di), Some(si)) = (self.resolve_image_ms(&d, layer, true, Some(sample)), self.resolve_image_ms(&s, layer, true, Some(sample))) {
                let in_range = |img: &Image| !(img.layered && layer.is_some_and(|l| l >= img.layers));
                if (di.texture, di.level, di.layer) != (si.texture, si.level, si.layer) && in_range(&di) && in_range(&si) {
                    note(&di);
                    note(&si);
                    split = Some((d, di, s, si));
                }
            }
        }
        if split.is_none() {
            if let Some(a) = f.depth.or(f.stencil) {
                if let Some(img) = self.resolve_image_ms(&a, layer, true, Some(sample)) {
                    note(&img);
                    if !(img.layered && layer.is_some_and(|l| l >= img.layers)) {
                        self.alias_write_attachment(&a);
                        depth = Some(DepthTarget {
                            view: img.view,
                            format: img.format,
                            texture: img.texture,
                            info: img.info,
                            level: img.level,
                            layer: img.layer,
                            depth: f.depth.is_some(),
                            stencil: f.stencil.is_some(),
                            width: img.width,
                            height: img.height,
                        });
                    }
                }
            }
        }
        if !has_images {
            (w, h) = (f.default_width, f.default_height);
        }
        let mut proxies = Vec::new();
        if let Some((d, di, s, si)) = split {
            self.alias_write_attachment(&d);
            self.alias_write_attachment(&s);
            depth = Some(self.split_depth_stencil(&di, &si, (w, h), &mut proxies)?);
        }
        let uniform_size = !has_images || largest == (w, h);
        // A draw running per sample on stand-ins of the natively multisampled attachments: the layers of `sample`.
        if let Some(o) = self.draw.ms_stand_ins.as_ref().filter(|o| o.fb == fb) {
            for c in colors.iter_mut().flatten() {
                if let Some(si) = o.color(c.texture) {
                    (c.view, c.texture, c.level, c.layer, c.depth_slice) = (si.view(sample), si.temp, 0, 0, None);
                }
            }
            if let Some(d) = depth.as_mut() {
                if let Some(si) = o.depth_of(d.texture) {
                    (d.view, d.texture, d.level, d.layer) = (si.view(sample), si.temp, 0, 0);
                }
            }
            samples = 1;
        }
        let mut key = target_key(fb, &colors, depth.as_ref());
        for p in &proxies {
            key.push_str(&format!("|split{}:{}", p.real.0, p.level));
        }
        Ok(DrawTargets { framebuffer: fb, colors, depth, width: w, height: h, samples, ms_emu, layers, uniform_size, split: 1, key, proxies, depth_read_only: false })
    }

    /// The draw framebuffer of the default framebuffer `f` as render targets: each draw buffer name selects buffers
    /// (`Buf`); a name that selects several (`split` > 1, see [`DrawTargets::split`]) gives the `split`-th of them in
    /// draw buffer 0 (the other slots only ever hold single buffers). Buffers the configuration aliases (a missing front
    /// buffer is the back buffer) are one target.
    fn default_targets(&self, f: &Framebuffer, split: usize, sample: u32) -> GlResult<DrawTargets> {
        self.with_default_draw(|d| self.default_targets_of(d, f, split, sample))
    }

    /// The number of buffer sets the default framebuffer's draw buffer 0 names (`fb_targets(0, None)`'s
    /// [`DrawTargets::split`]); 1 when it cannot be drawn to.
    pub(crate) fn default_draw_splits(&self) -> u32 {
        let Some(f) = self.framebuffers.get(0) else { return 1 };
        self.with_default_draw(|d| {
            if self.format_of(d.config.color_format).is_none() {
                return 1;
            }
            match f.draw_buffers.first() {
                Some(&db) if db != GL_NONE => d.draw_set(db).len().max(1) as u32,
                _ => 1,
            }
        })
    }

    /// [`Context::default_targets`] of the default framebuffer buffers `d` (the draw surface's or the context's own).
    fn default_targets_of(&self, d: &DefaultFramebuffer, f: &Framebuffer, split: usize, sample: u32) -> GlResult<DrawTargets> {
        let info = self.format_of(d.config.color_format).ok_or_else(|| GlError::invalid_operation("no default framebuffer"))?;
        let no_alpha = no_alpha(&info);
        let emu = d.config.emulated_samples();
        // A draw running per sample on stand-ins of the natively multisampled buffers (`ms_emulation::begin_stand_ins`).
        let stand_ins = self.draw.ms_stand_ins.as_ref().filter(|o| o.fb == 0);
        let target = |b: Buf| {
            let c = d.buf(b);
            // Emulated storage: the render pass of `sample` writes that sample's layer (no resolve target).
            let (view, resolve, texture) = match (stand_ins.and_then(|o| o.color(c.texture)), &c.emu) {
                (Some(si), _) => (si.view(sample), None, si.temp),
                (None, Some(views)) => (views[sample as usize], None, c.texture),
                (None, None) => {
                    let (v, r) = c.render_views();
                    (v, r, c.texture)
                }
            };
            ColorTarget {
                view,
                depth_slice: None,
                format: d.render_format,
                texture,
                info,
                level: 0,
                layer: 0,
                no_alpha,
                width: d.width,
                height: d.height,
                resolve,
                kind: crate::draw::util::format_kind(d.render_format),
                blendable: info.blendable,
                norm: None,
                no_write: false,
            }
        };
        let mut colors: Vec<Option<ColorTarget>> = Vec::with_capacity(f.draw_buffers.len().min(MAX_DRAW_BUFFERS));
        let mut used = [None::<TextureId>; MAX_DRAW_BUFFERS];
        let mut n_used = 0;
        let mut splits = 1;
        for (i, &db) in f.draw_buffers.iter().enumerate() {
            if db == GL_NONE {
                continue;
            }
            let set = d.draw_set(db);
            let b = if i == 0 {
                splits = set.len().max(1) as u32;
                set[split.min(set.len() - 1)]
            } else {
                set[0]
            };
            let t = target(b);
            // (One texture is one pass attachment: a name aliased to a buffer already drawn is dropped.)
            if !used[..n_used].contains(&Some(t.texture)) {
                used[n_used] = Some(t.texture);
                n_used += 1;
                // (The slots between the buffers kept are empty.)
                colors.resize_with(i, || None);
                colors.push(Some(t));
            }
        }
        let depth = if split > 0 {
            None
        } else {
            self.default_depth_image_of(d).map(|img| {
                let si = stand_ins.and_then(|o| o.depth_of(img.texture));
                DepthTarget {
                    view: si.map_or_else(|| d.depth_view(sample).unwrap_or(img.view), |si| si.view(sample)),
                    format: img.format,
                    texture: si.map_or(img.texture, |si| si.temp),
                    info: img.info,
                    level: 0,
                    layer: 0,
                    depth: d.config.depth,
                    stencil: d.config.stencil,
                    width: img.width,
                    height: img.height,
                }
            })
        };
        let key = target_key(0, &colors, depth.as_ref());
        let (samples, ms_emu) = match (emu, stand_ins) {
            (Some(n), _) => (1, n),
            (None, Some(o)) => (1, o.samples),
            (None, None) => (d.config.samples, 0),
        };
        Ok(DrawTargets { framebuffer: 0, colors, depth, width: d.width, height: d.height, samples, ms_emu, layers: None, uniform_size: true, split: splits, key, proxies: Vec::new(), depth_read_only: false })
    }

    /// The image `glReadPixels` / blits / copies read for a color read: the read buffer of framebuffer `fb`.
    pub(crate) fn read_color_image(&mut self, fb: u32, srgb: bool) -> Option<Image> {
        self.read_color_image_at(fb, srgb, None)
    }

    /// [`Self::read_color_image`] of layer `layer` of a layered attachment (`None`: layer 0).
    pub(crate) fn read_color_image_at(&mut self, fb: u32, srgb: bool, layer: Option<u32>) -> Option<Image> {
        if fb == 0 {
            let read_buffer = self.framebuffers.get(0)?.read_buffer;
            if read_buffer == GL_NONE {
                return None;
            }
            let d = self.default_read();
            let b = d.read_buf(read_buffer);
            self.resolve_default(&d, b);
            return self.default_buf_image(&d, b);
        }
        let a = self.framebuffers.get(fb)?.read_attachment()?;
        self.resolve_image(&a, layer, srgb)
    }

    /// Records the resolve of an emulated default color buffer into its single-sample image, which reads, blits and
    /// presentation load: the average of the samples of every layer (what a float resolve averages; see
    /// `blit_ms.rs`). Native buffers are resolved by their render passes: nothing to do.
    pub(crate) fn resolve_default(&mut self, d: &DefaultFramebuffer, b: Buf) {
        let Some(samples) = d.config.emulated_samples() else { return };
        let c = d.buf(b);
        let Some((_, rview)) = c.resolve else { return };
        let source = BlitSource { view: c.view, kind: SampleKind::of_format(d.view_format), width: d.width, height: d.height, clip_to_source: true };
        let target = BlitTarget::color(rview, d.view_format, d.width, d.height);
        let rect = [0.0, 0.0, d.width as f32, d.height as f32];
        let ms = MsBlit { src: SrcMs::Layered, sel: SampleSel::Resolve, sample: 0, samples, dst_samples: 1 };
        self.blit_ms(&source, ms, &target, rect, rect, false, None);
    }

    /// The image of the depth (or stencil) buffer of framebuffer `fb`.
    pub(crate) fn read_depth_image(&mut self, fb: u32, stencil: bool) -> Option<Image> {
        self.read_depth_image_at(fb, stencil, None)
    }

    /// [`Self::read_depth_image`] of layer `layer` of a layered attachment (`None`: layer 0).
    pub(crate) fn read_depth_image_at(&mut self, fb: u32, stencil: bool, layer: Option<u32>) -> Option<Image> {
        if fb == 0 {
            let d = self.default_read();
            let wanted = if stencil { d.config.stencil } else { d.config.depth };
            return wanted.then(|| self.default_depth_image_of(&d)).flatten();
        }
        let f = self.framebuffers.get(fb)?;
        let a = if stencil { f.stencil } else { f.depth }?;
        self.resolve_image(&a, layer, true)
    }
}

/// The pass key of render targets: the framebuffer, the views and the aspects attached as GL buffers (TS `key`).
fn target_key(fb: u32, colors: &[Option<ColorTarget>], depth: Option<&DepthTarget>) -> String {
    // Written in place (no temporary String per attachment): the same text as the parts joined.
    let mut k = String::with_capacity(16 + 16 * colors.len());
    k.push_str("fb");
    push_decimal(&mut k, u64::from(fb));
    for c in colors {
        match c {
            None => k.push_str("|-"),
            Some(c) => {
                k.push('|');
                push_decimal(&mut k, c.view.0 as u64);
                k.push(':');
                if let Some(s) = c.depth_slice {
                    push_decimal(&mut k, u64::from(s));
                }
            }
        }
    }
    if let Some(d) = depth {
        k.push_str("|d");
        push_decimal(&mut k, d.view.0 as u64);
        k.push_str(if d.depth { "D" } else { "" });
        k.push_str(if d.stencil { "S" } else { "" });
    }
    k
}

/// Appends `n` in decimal, the text `Display` gives (without the formatting machinery: keys are built per draw).
fn push_decimal(k: &mut String, mut n: u64) {
    let mut digits = [0u8; 20];
    let mut i = digits.len();
    loop {
        i -= 1;
        digits[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    for &d in &digits[i..] {
        k.push(char::from(d));
    }
}

/// Normalized GL formats stored as floating point (RGB10, RGB12, RGBA12 ...) (TS: `info.kind` unorm / snorm with a
/// float GPU format).
fn norm_of(info: &FormatInfo, format: TextureFormat) -> Option<NormKind> {
    use crate::formats::ComponentKind;
    if !format.as_str().ends_with("float") {
        return None;
    }
    match info.kind {
        ComponentKind::Unorm => Some(NormKind::Unorm),
        ComponentKind::Snorm => Some(NormKind::Snorm),
        _ => None,
    }
}

/// RGB formats stored as RGBA: the hidden alpha is never written.
pub(crate) fn no_alpha(info: &FormatInfo) -> bool {
    info.components == 3
        && !info.depth
        && !info.stencil
        && !matches!(info.gpu, TextureFormat::Rg11b10Ufloat | TextureFormat::Rgb9e5Ufloat)
        && info.gpu.kind() != FormatKind::Depth
}
