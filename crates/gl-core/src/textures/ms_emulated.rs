//! Emulated multisample images (port of `src/gl/textures/ms-emulated.ts`).
//!
//! WebGPU multisamples only some formats and only with 4 samples, and cannot write multisampled textures from
//! shaders or copies. Every other multisample image (textures and renderbuffers: counts other than 4, formats that
//! cannot be multisampled, every `GL_TEXTURE_2D_MULTISAMPLE_ARRAY`) is *emulated* by a single-sample 2D array texture
//! with one layer per sample of each GL layer: GL layer `L`, sample `s` is array layer `L * samples + s`
//! (a "sample slot" `g = L * samples + s`). Draws into such an image run once per sample with the viewport moved by
//! the sample position and shaders sample it per layer: that is the draw path's business (phase 4). Everything else
//! (storage, clears, blits, copies) is implemented here and in `framebuffers/`.
//!
//! **Data layout for the draw path**: [`Texture::ms_emu`] / `Renderbuffer::ms_emu` hold an [`MsEmu`] for emulated
//! images (`None`: single-sample or natively multisampled); `Texture::samples` is then the GL sample count and
//! `gpu_samples` of attachments is 1. Arrays whose slots exceed the array layer limit are *wrapped* into blocks
//! side by side ([`MsEmu::wrap`], see [`MsEmu::slot`]); wrapped storage is accessed through image units only and is
//! `GL_FRAMEBUFFER_UNSUPPORTED` as an attachment. Natively multisampled 4-sample 2D textures and renderbuffers
//! become emulated on demand ([`Context::convert_to_emulated`]: when a shader needs per-sample access or they share a
//! framebuffer with emulated attachments), permanently.
//!
//! Differences from the TS engine: multisample *arrays* are emulated, except when their sample slots exceed the array
//! layer limit and the format multisamples natively: those keep one natively multisampled 4x texture per GL layer
//! ([`Texture::ms_layers`], `create_ms_array_texture`; the TS keeps `msLayers` for every 4-sample array), converted to
//! emulated storage (wrapped) when a shader, a view or an emulated attachment needs per-sample access.
//!
//! **Views** (`glTextureView`, `views.rs`) of emulated storage share the root's GPU texture and carry its
//! [`MsEmu`] (`Texture::ms_emu`); their layer range is in GL layers, so GL layer `L` of a view is sample slot
//! `(min_layer + L) * samples + s` ([`Texture::gpu_layer`] times the sample count). A view of a natively
//! multisampled root converts the root first when it needs per-layer / reinterpreting access (a view as
//! `GL_TEXTURE_2D_MULTISAMPLE_ARRAY`, or another format class); views of other formats get an alias copy
//! (`alias.rs`) with the same emulated layout, because the root geometry of emulated storage is the whole emulated
//! GPU texture. Wrapped storage is never attachable (`GL_FRAMEBUFFER_UNSUPPORTED`, as the TS), hence no blit or read
//! source: copies (`copy_ms`) and clears (`ms_clear.rs`) address its slots.

use gpu::{
    texture_usage, ColorAttachment, DepthStencilAttachment, Extent3d, Features, LoadOp, Origin3d, RenderPassDesc,
    Resource, TextureAspect, TextureCopy, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewDesc,
    ViewDimension,
};

use super::alias::RootGeom;
use super::copy_image::Img;
use super::object::Texture;
use super::storage::tier1_storage;
use super::MAX_TEXTURE_BYTES;
use crate::formats::{native_multisample, FormatInfo, StorageAccess};
use crate::framebuffers::{srgb_pair, Renderbuffer};
use crate::passes::{BlitSource, BlitTarget, MsBlit, SampleKind, SampleSel, SrcMs};
use crate::{Context, GlError, GlResult};

/// The layout of an emulated multisample image (see the module documentation).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MsEmu {
    /// The GL sample count (2, 4, 8, 16 or 32).
    pub samples: u32,
    /// 0: sample slot `g` is array layer `g`. Else the number of blocks: slots are laid out in blocks of
    /// `layer_limit` array layers placed side by side (the GPU texture is `wrap` times as wide and has
    /// `layer_limit` layers).
    pub wrap: u32,
    /// The device's array layer limit (the block height of wrapped storage).
    pub layer_limit: u32,
}

impl MsEmu {
    /// Array layer and x offset (in texels, for an image `width` wide) of sample slot `g` (GL layer `L`, sample
    /// `s`: `g = L * samples + s`).
    pub fn slot(&self, g: u32, width: u32) -> (u32, u32) {
        if self.wrap == 0 {
            (g, 0)
        } else {
            (g % self.layer_limit, g / self.layer_limit * width)
        }
    }

    /// Array layers of the GPU texture of an image with `gl_layers` layers (1 for 2D multisample images).
    pub fn gpu_layers(&self, gl_layers: u32) -> u32 {
        if self.wrap == 0 {
            gl_layers.max(1) * self.samples
        } else {
            self.layer_limit
        }
    }

    /// Width of the GPU texture of an image `width` wide.
    pub fn gpu_width(&self, width: u32) -> u32 {
        width * self.wrap.max(1)
    }
}

/// Blocks of an emulated array of `layers` x `n` sample slots: `Some(0)` when they fit the layer limit; `None`
/// when even blocks side by side do not fit (`GL_OUT_OF_MEMORY`). A GL layer's samples stay within one block (the
/// limit is a multiple of the power-of-two sample counts).
pub(crate) fn wrap_blocks(width: u32, layers: u32, n: u32, layer_limit: u32, max_dim: u64) -> Option<u32> {
    if u64::from(layers) * u64::from(n) <= u64::from(layer_limit) {
        return Some(0);
    }
    let blocks = (u64::from(layers) * u64::from(n)).div_ceil(u64::from(layer_limit));
    if !layer_limit.is_multiple_of(n) || u64::from(width) * blocks > max_dim {
        return None;
    }
    Some(blocks as u32)
}

/// The alias-group geometry of emulated storage: the whole GPU texture (see `alias.rs`), so that an alias copy of
/// another format has the same layout.
fn emu_geom(gpu: TextureId, info: &FormatInfo, emu: MsEmu, width: u32, height: u32, gl_layers: u32) -> RootGeom {
    RootGeom {
        gpu,
        info: *info,
        size: Extent3d { width: emu.gpu_width(width), height, depth_or_array_layers: emu.gpu_layers(gl_layers) },
        levels: 1,
        dimension: TextureDimension::D2,
    }
}

/// Usage of single-sample textures holding emulated multisample images (render, sample, store, copy).
pub(crate) fn ms_usage(info: &FormatInfo, features: Features) -> u32 {
    let mut usage = texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST | texture_usage::RENDER_ATTACHMENT;
    let tier1 = features.has(gpu::Feature::TextureFormatsTier1) && tier1_storage(info.gpu);
    if (info.storage_access != StorageAccess::None || tier1) && !info.depth && !info.stencil {
        usage |= texture_usage::STORAGE_BINDING;
    }
    usage
}

/// Whether a multisample image of `n` samples of `info` needs the emulated representation (WebGPU multisamples 4
/// samples of some formats only).
pub(crate) fn needs_emulation(n: u32, info: &FormatInfo) -> bool {
    n > 1 && (n != 4 || !native_multisample(info))
}

impl Context {
    /// Converts the natively multisampled texture `name` (or the root of a view) to emulated storage, if it is one
    /// (a no-op otherwise). For callers that hold no lock on the share group.
    pub(crate) fn emulate_if_native_ms(&mut self, name: u32) {
        let native = {
            let t = self.share.lock();
            t.textures.get(name).is_some_and(|x| x.samples > 1 && x.ms_emu.is_none() && x.gpu.is_some())
        };
        if native {
            self.convert_to_emulated(MsObj::Texture(name));
        }
    }
}

/// A texture or renderbuffer by GL name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MsObj {
    Texture(u32),
    Renderbuffer(u32),
}

/// A native multisample image: GPU texture, format, size and sample count.
struct NativeMs {
    gpu: TextureId,
    info: FormatInfo,
    width: u32,
    height: u32,
    samples: u32,
}

impl Context {
    /// The array layer limit of emulated storage.
    fn ms_layer_limit(&self) -> u32 {
        self.limits().max_texture_array_layers.min(u64::from(u32::MAX)) as u32
    }

    /// Creates the emulated storage of a multisample texture (`layers` is 1 for `GL_TEXTURE_2D_MULTISAMPLE`) and
    /// records it in `tex`; the previous storage is released. `GL_OUT_OF_MEMORY` when the slots do not fit.
    pub(crate) fn create_ms_emulated(&mut self, tex: &mut Texture, info: &FormatInfo, width: u32, height: u32, layers: u32, n: u32) -> GlResult<()> {
        let limit = self.ms_layer_limit();
        let too_large = || GlError::out_of_memory(format!("{layers} layers of {n} samples of {width}x{height} are too large"));
        let wrap = wrap_blocks(width, layers, n, limit, self.adapter.device_limits().max_texture_dimension_2d).ok_or_else(too_large)?;
        let emu = MsEmu { samples: n, wrap, layer_limit: limit };
        let bytes = u64::from(emu.gpu_width(width)) * u64::from(height) * u64::from(emu.gpu_layers(layers)) * u64::from(info.bytes_per_texel.max(1));
        if bytes > MAX_TEXTURE_BYTES {
            return Err(too_large());
        }
        if tex.view_of.is_none() {
            self.release_storage(tex);
        } else {
            tex.release_views(&mut self.stream);
        }
        let id = self.adapter.create_texture(&TextureDesc {
            label: "Twilight emulated multisample texture",
            size: Extent3d { width: emu.gpu_width(width), height, depth_or_array_layers: emu.gpu_layers(layers) },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: info.gpu,
            usage: ms_usage(info, self.adapter.features()),
            view_formats: srgb_pair(info.gpu).into_iter().collect(),
        });
        tex.gpu = Some(id);
        tex.format = Some(*info);
        tex.width = width;
        tex.height = height;
        tex.depth = layers;
        tex.levels = 1;
        tex.samples = n;
        tex.ms_emu = Some(emu);
        tex.root_geom = Some(emu_geom(id, info, emu, width, height, layers));
        tex.generation += 1;
        tex.version += 1;
        self.init_emulated_ms(id, info, emu.gpu_layers(layers));
        Ok(())
    }

    /// Creates the per-layer native storage of a multisample array texture of a format WebGPU multisamples: one 2D
    /// texture of 4 samples per GL layer (TS `createMsArrayTexture`). Used when the emulated layout (`layers` x
    /// samples slots) would not fit the array layer limit; the previous storage is released.
    pub(crate) fn create_ms_array_texture(&mut self, tex: &mut Texture, info: &FormatInfo, width: u32, height: u32, layers: u32) -> GlResult<()> {
        let layers = layers.max(1);
        let bytes = u64::from(width) * u64::from(height) * u64::from(layers) * 4 * u64::from(info.bytes_per_texel.max(1));
        if bytes > MAX_TEXTURE_BYTES {
            return Err(GlError::out_of_memory(format!("{layers} layers of 4 samples of {width}x{height} are too large")));
        }
        if tex.view_of.is_none() {
            self.release_storage(tex);
        } else {
            tex.release_views(&mut self.stream);
        }
        let mut usage = texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST;
        if info.renderable || !info.copy_dst {
            usage |= texture_usage::RENDER_ATTACHMENT;
        }
        let ids: Vec<TextureId> = (0..layers)
            .map(|_| {
                self.adapter.create_texture(&TextureDesc {
                    label: "Twilight multisample array layer",
                    size: Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 4,
                    dimension: TextureDimension::D2,
                    format: info.gpu,
                    usage,
                    view_formats: srgb_pair(info.gpu).into_iter().collect(),
                })
            })
            .collect();
        tex.gpu = Some(ids[0]);
        tex.ms_layers = ids;
        tex.ms_emu = None;
        tex.format = Some(*info);
        tex.width = width;
        tex.height = height;
        tex.depth = layers;
        tex.levels = 1;
        tex.samples = 4;
        tex.root_geom = Some(super::alias::RootGeom {
            gpu: tex.ms_layers[0],
            info: *info,
            size: Extent3d { width, height, depth_or_array_layers: 1 },
            levels: 1,
            dimension: TextureDimension::D2,
        });
        tex.alias = None;
        tex.generation += 1;
        tex.version += 1;
        Ok(())
    }

    /// Initial contents of emulated multisample storage: RGB formats read alpha 1, depth 1.0 (as native textures).
    pub(crate) fn init_emulated_ms(&mut self, gpu: TextureId, info: &FormatInfo, array_layers: u32) {
        let rgb = info.components == 3 && !info.depth && !matches!(info.gpu, TextureFormat::Rg11b10Ufloat | TextureFormat::Rgb9e5Ufloat);
        if !rgb && !info.depth {
            return;
        }
        for z in 0..array_layers {
            let view = self.adapter.create_texture_view(
                gpu,
                &TextureViewDesc { dimension: Some(ViewDimension::D2), base_array_layer: z, array_layer_count: Some(1), ..TextureViewDesc::default() },
            );
            let desc = if info.depth {
                RenderPassDesc {
                    color: Vec::new(),
                    depth_stencil: Some(DepthStencilAttachment::new(view, info.gpu, Some(LoadOp::Clear(1.0)), Some(LoadOp::Clear(0)))),
                    occlusion_query_set: None,
                }
            } else {
                RenderPassDesc {
                    color: vec![Some(ColorAttachment { view, resolve_target: None, depth_slice: None, load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]), store: true })],
                    depth_stencil: None,
                    occlusion_query_set: None,
                }
            };
            self.stream.begin_render_pass(desc);
            self.stream.release_after_submit(Resource::TextureView(view));
        }
        self.stream.end_pass();
    }

    /// Draws every sample of the natively multisampled `natives` (one 2D texture per GL layer, `native` describes
    /// them) into the sample slots of a new emulated texture (`MsBlit` fixed-sample reads of the multisampled view, so
    /// every sample is kept as it is). `None` when the slots do not fit (even wrapped).
    fn emulate_native(&mut self, natives: &[TextureId], native: &NativeMs, label: &'static str) -> Option<(TextureId, MsEmu)> {
        let (w, h, n, info) = (native.width, native.height, native.samples, native.info);
        let layers = natives.len() as u32;
        let limit = self.ms_layer_limit();
        let wrap = wrap_blocks(w, layers, n, limit, self.adapter.device_limits().max_texture_dimension_2d)?;
        let emu = MsEmu { samples: n, wrap, layer_limit: limit };
        let id = self.adapter.create_texture(&TextureDesc {
            label,
            size: Extent3d { width: emu.gpu_width(w), height: h, depth_or_array_layers: emu.gpu_layers(layers) },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: info.gpu,
            usage: ms_usage(&info, self.adapter.features()),
            view_formats: srgb_pair(info.gpu).into_iter().collect(),
        });
        let view = |c: &mut Context, texture: TextureId, aspect: TextureAspect, layer: u32| {
            c.adapter.create_texture_view(
                texture,
                &TextureViewDesc { dimension: Some(ViewDimension::D2), aspect, base_array_layer: layer, array_layer_count: Some(1), ..TextureViewDesc::default() },
            )
        };
        let mut views = Vec::new();
        let gw = emu.gpu_width(w);
        for (l, &src) in natives.iter().enumerate() {
            for s in 0..n {
                let ms = MsBlit { src: SrcMs::Native, sel: SampleSel::Fixed, sample: s, samples: n, dst_samples: 1 };
                // (Wrapped storage: the slot's block, x offset `dx`.)
                let (z, dx) = emu.slot(l as u32 * n + s, w);
                let src_rect = [0.0, 0.0, w as f32, h as f32];
                let dst_rect = [dx as f32, 0.0, (dx + w) as f32, h as f32];
                let dst = view(self, id, TextureAspect::All, z);
                views.push(dst);
                if info.depth {
                    let aspect = if info.stencil { TextureAspect::DepthOnly } else { TextureAspect::All };
                    let sv = view(self, src, aspect, 0);
                    views.push(sv);
                    self.blit_ms(&BlitSource::new(sv, SampleKind::Depth, w, h), ms, &BlitTarget::depth(dst, info.gpu, gw, h), src_rect, dst_rect, false, None);
                } else if !info.stencil {
                    let sv = view(self, src, TextureAspect::All, 0);
                    views.push(sv);
                    self.blit_ms(&BlitSource::new(sv, SampleKind::of_format(info.gpu), w, h), ms, &BlitTarget::color(dst, info.gpu, gw, h), src_rect, dst_rect, false, None);
                }
                if info.stencil {
                    let sv = view(self, src, TextureAspect::StencilOnly, 0);
                    views.push(sv);
                    self.blit_stencil_ms(&BlitSource::new(sv, SampleKind::Uint, w, h), ms, &BlitTarget::depth(dst, info.gpu, gw, h), src_rect, dst_rect, None);
                }
            }
        }
        for v in views {
            self.stream.release_after_submit(Resource::TextureView(v));
        }
        Some((id, emu))
    }

    /// Switches a natively multisampled texture or renderbuffer to the emulated representation, copying every
    /// sample. Permanent (the TS `convertToEmulatedMs`); a no-op for images that are not natively multisampled.
    pub(crate) fn convert_to_emulated(&mut self, obj: MsObj) {
        let share = self.share_ref();
        let mut t = share.lock();
        match obj {
            MsObj::Texture(name) => {
                // A view converts its parent.
                let name = t.attached_texture(name).and_then(|v| v.view_of.map(|v| v.parent)).unwrap_or(name);
                let Some(tex) = t.attached_texture_mut(name) else { return };
                let old = tex.gpu;
                if !self.convert_texture(tex) {
                    return;
                }
                let (gpu, generation, emu, geom) = (tex.gpu, tex.generation, tex.ms_emu, tex.root_geom);
                // The views (and the user count of the storage) follow the new GPU texture.
                if let (Some(old), Some(new)) = (old, gpu) {
                    t.texture_refs.rekey(old, new);
                }
                let views: Vec<u32> = t.textures.iter().filter(|(_, v)| v.view_of.is_some_and(|o| o.parent == name)).map(|(n, _)| n).collect();
                for v in views {
                    if let Some(v) = t.textures.get_mut(v) {
                        v.release_views(&mut self.stream);
                        v.gpu = gpu;
                        v.generation = generation;
                        v.ms_emu = emu;
                        v.root_geom = geom;
                        v.version += 1;
                    }
                }
            }
            MsObj::Renderbuffer(name) => {
                let Some(old) = t.attached_renderbuffer(name).and_then(|r| r.gpu) else { return };
                let Some(rb) = t.attached_renderbuffer_mut(name) else { return };
                if !self.convert_renderbuffer(rb) {
                    return;
                }
                let (gpu, emu) = (rb.gpu, rb.ms_emu);
                // Renderbuffers sharing the (merged depth / stencil) storage keep sharing it.
                let sharers: Vec<u32> = t.renderbuffers.iter().filter(|(n, r)| *n != name && r.gpu == Some(old)).map(|(n, _)| n).collect();
                for n in sharers {
                    if let Some(r) = t.renderbuffers.get_mut(n) {
                        r.views.drain().for_each(|(_, v)| self.stream.release_after_submit(Resource::TextureView(v)));
                        (r.gpu, r.ms_emu, r.gpu_samples) = (gpu, emu, 1);
                        r.generation += 1;
                    }
                }
                for r in t.zombie_renderbuffers.values_mut().filter(|r| r.gpu == Some(old)) {
                    r.views.drain().for_each(|(_, v)| self.stream.release_after_submit(Resource::TextureView(v)));
                    (r.gpu, r.ms_emu, r.gpu_samples) = (gpu, emu, 1);
                    r.generation += 1;
                }
            }
        }
    }

    /// [`Context::convert_to_emulated`] of a texture in hand (the share group's lock is held by the caller).
    /// Returns whether the texture was converted.
    pub(crate) fn convert_texture(&mut self, tex: &mut Texture) -> bool {
        let (Some(gpu), Some(info)) = (tex.gpu, tex.format) else { return false };
        if tex.ms_emu.is_some() || tex.samples <= 1 || tex.view_of.is_some() {
            return false;
        }
        // Per-layer native storage (`ms_layers`) converts every layer; a 2D multisample texture is its only one.
        let natives: Vec<TextureId> = if tex.ms_layers.is_empty() { vec![gpu] } else { tex.ms_layers.clone() };
        let native = NativeMs { gpu, info, width: tex.width, height: tex.height, samples: tex.samples };
        let Some((id, emu)) = self.emulate_native(&natives, &native, "Twilight emulated multisample texture") else { return false };
        tex.release_views(&mut self.stream);
        for n in &natives {
            self.stream.release_after_submit(Resource::Texture(*n));
        }
        tex.ms_layers.clear();
        tex.gpu = Some(id);
        tex.ms_emu = Some(emu);
        tex.root_geom = Some(emu_geom(id, &info, emu, native.width, native.height, natives.len() as u32));
        tex.generation += 1;
        tex.version += 1;
        true
    }

    /// [`Context::convert_to_emulated`] of a renderbuffer in hand (the caller updates renderbuffers that share
    /// its storage). Returns whether it was converted.
    pub(crate) fn convert_renderbuffer(&mut self, rb: &mut Renderbuffer) -> bool {
        let (Some(gpu), Some(info)) = (rb.gpu, rb.info) else { return false };
        if rb.ms_emu.is_some() || rb.gpu_samples <= 1 {
            return false;
        }
        let native = NativeMs { gpu, info, width: rb.width, height: rb.height, samples: rb.gpu_samples };
        let Some((id, emu)) = self.emulate_native(&[gpu], &native, "Twilight emulated multisample renderbuffer") else { return false };
        rb.views.drain().for_each(|(_, v)| self.stream.release_after_submit(Resource::TextureView(v)));
        self.stream.release_after_submit(Resource::Texture(gpu));
        rb.gpu = Some(id);
        rb.ms_emu = Some(emu);
        rb.gpu_samples = 1;
        rb.generation += 1;
        true
    }

    /// The part of `glCopyImageSubData` between multisample images (both sides have the same sample count):
    /// natively multisampled images are copied whole between identical formats of different textures; everything
    /// else (regions, other formats of one texel size, copies within one image, emulated sides) runs on the
    /// emulated storage, one array layer per sample, after converting both sides. `so` / `to` are GPU origins,
    /// `(w, h, d)` the region in GL layers.
    pub(super) fn copy_ms(&mut self, s: &Img, t: &Img, so: (u32, u32, u32), to: (u32, u32, u32), (w, h, d): (u32, u32, u32)) -> GlResult<()> {
        let cmd = "glCopyImageSubData";
        let copy = |texture: TextureId, o: Origin3d| TextureCopy { texture, mip_level: 0, origin: o, aspect: TextureAspect::All };
        let depth_stencil = s.info.depth || s.info.stencil;
        let whole_image = so.0 == 0 && so.1 == 0 && to.0 == 0 && to.1 == 0 && w == s.lw && h == s.lh && w == t.lw && h == t.lh;
        // (Per-layer native storage, `Texture::ms_layers`, has one GPU texture per layer: it converts instead.)
        let layered_native = {
            let tables = self.share.lock();
            [s, t].iter().any(|side| !side.is_rb && tables.attached_texture(side.name).is_some_and(|x| !x.ms_layers.is_empty()))
        };
        if !layered_native && s.emu.is_none() && t.emu.is_none() && s.info.gpu == t.info.gpu && s.gpu != t.gpu && whole_image {
            for l in 0..d {
                self.stream.command(gpu::Command::CopyTextureToTexture {
                    src: copy(s.gpu, Origin3d { x: 0, y: 0, z: so.2 + l }),
                    dst: copy(t.gpu, Origin3d { x: 0, y: 0, z: to.2 + l }),
                    size: Extent3d { width: s.lw, height: s.lh, depth_or_array_layers: 1 },
                });
            }
            return Ok(());
        }
        for side in [s, t] {
            if side.emu.is_none() {
                self.convert_to_emulated(if side.is_rb { MsObj::Renderbuffer(side.name) } else { MsObj::Texture(side.name) });
            }
        }
        // (The images now live in their emulated storage; a copy within one image converted it once.)
        let (sg, sem) = self.ms_image_storage(s);
        let (tg, tem) = self.ms_image_storage(t);
        let (Some(sem), Some(tem)) = (sem, tem) else {
            return Err(GlError::invalid_operation(format!("{cmd}: multisample copy needs emulated storage")));
        };
        let n = sem.samples;
        // Depth / stencil sub-regions (and copies within overlapping layers): WebGPU copies those only as whole
        // subresources, so every sample layer is drawn, the region through the non-multisample draw path.
        let overlap_ds = depth_stencil && sg == tg && so.2 < to.2 + d && to.2 < so.2 + d;
        if depth_stencil && (!whole_image || overlap_ds) {
            for g in 0..d * n {
                let (sz, sx) = sem.slot(so.2 * n + g, s.lw);
                let (tz, tx) = tem.slot(to.2 * n + g, t.lw);
                let mut si = *s;
                (si.gpu, si.lw, si.mip) = (sg, sem.gpu_width(s.lw), 0);
                let mut ti = *t;
                (ti.gpu, ti.lw, ti.mip) = (tg, tem.gpu_width(t.lw), 0);
                self.copy_depth_stencil_region(&si, (0, sz), &ti, (0, tz), (so.0 + sx, so.1), (to.0 + tx, to.1), (w, h));
            }
            return Ok(());
        }
        let (cx, cy) = if depth_stencil { ((0, 0), (0, 0)) } else { ((so.0, so.1), (to.0, to.1)) };
        let (cw, ch) = if depth_stencil { (s.lw, s.lh) } else { (w, h) };
        // Sample slot by sample slot (wrapped storage places slots in x too); else whole runs of layers.
        if sem.wrap != 0 || tem.wrap != 0 {
            for g in 0..d * n {
                let (sz, sx) = sem.slot((so.2) * n + g, s.lw);
                let (tz, tx) = tem.slot((to.2) * n + g, t.lw);
                self.stream.command(gpu::Command::CopyTextureToTexture {
                    src: copy(sg, Origin3d { x: cx.0 + sx, y: cx.1, z: sz }),
                    dst: copy(tg, Origin3d { x: cy.0 + tx, y: cy.1, z: tz }),
                    size: Extent3d { width: cw, height: ch, depth_or_array_layers: 1 },
                });
            }
            return Ok(());
        }
        let (sz, tz) = (so.2 * n, to.2 * n);
        let size = Extent3d { width: cw, height: ch, depth_or_array_layers: d * n };
        let overlap = sg == tg && sz < tz + size.depth_or_array_layers && tz < sz + size.depth_or_array_layers;
        let (src, dst) = (copy(sg, Origin3d { x: cx.0, y: cx.1, z: sz }), copy(tg, Origin3d { x: cy.0, y: cy.1, z: tz }));
        // (Texels held in floats of another normalized kind than the other side's, in the same GPU format: their bits differ.)
        let held_kind = |i: &crate::formats::FormatInfo| crate::formats::held_norm(i).map(|h| (h.signed, h.bits));
        let held_differ = held_kind(&s.info) != held_kind(&t.info);
        if s.info.gpu != t.info.gpu || overlap || held_differ {
            // Another format of the same texel size, or the same layers: the bits through a buffer.
            // (16-bit normalized texels held in floats, on a device without the formats: layer by layer through their bits.)
            let (s_held, t_held) = (crate::formats::held_norm(&s.info), crate::formats::held_norm(&t.info));
            let gl_bytes = |i: &crate::formats::FormatInfo, h: Option<crate::passes::HeldNorm>| h.map_or(i.bytes_per_texel, |h| h.n * h.bits / 8);
            if (s_held.is_some() || t_held.is_some()) && !depth_stencil && gl_bytes(&s.info, s_held) == gl_bytes(&t.info, t_held) && !overlap {
                let one = Extent3d { width: cw, height: ch, depth_or_array_layers: 1 };
                for g in 0..d * n {
                    let (a, b) = (copy(sg, Origin3d { x: cx.0, y: cx.1, z: sz + g }), copy(tg, Origin3d { x: cy.0, y: cy.1, z: tz + g }));
                    self.copy_through_bits(a, one, s_held, b, one, t_held, gl_bytes(&s.info, s_held), (cw, ch));
                }
                return Ok(());
            }
            if s.info.bytes_per_texel != t.info.bytes_per_texel || depth_stencil {
                return Err(GlError::invalid_operation(format!(
                    "{cmd}: copying between these formats is not supported (0x{:X} in {}, 0x{:X} in {})",
                    s.info.internal,
                    s.info.gpu.as_str(),
                    t.info.internal,
                    t.info.gpu.as_str()
                )));
            }
            let bpr = (u64::from(size.width) * u64::from(s.info.bytes_per_texel)).next_multiple_of(256);
            let buffer = self.stream.temp_buffer(
                "glCopyImageSubData multisample reinterpretation",
                bpr * u64::from(size.height) * u64::from(size.depth_or_array_layers),
                gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST,
            );
            let layout = gpu::BufferCopy { buffer, offset: 0, bytes_per_row: bpr as u32, rows_per_image: size.height };
            self.stream.command(gpu::Command::CopyTextureToBuffer { src, dst: layout, size });
            self.stream.command(gpu::Command::CopyBufferToTexture { src: layout, dst, size });
        } else {
            self.stream.command(gpu::Command::CopyTextureToTexture { src, dst, size });
        }
        Ok(())
    }

    /// The current GPU texture and emulated layout of the storage of a copy side.
    fn ms_image_storage(&self, im: &Img) -> (TextureId, Option<MsEmu>) {
        let t = self.share.lock();
        if im.is_rb {
            t.attached_renderbuffer(im.name).map_or((im.gpu, None), |r| (r.gpu.unwrap_or(im.gpu), r.ms_emu))
        } else {
            t.attached_texture(im.name).map_or((im.gpu, None), |x| (x.gpu.unwrap_or(im.gpu), x.ms_emu))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enums::*;

    #[test]
    fn wrapping_of_large_arrays() {
        // Fits: no wrap.
        assert_eq!(wrap_blocks(64, 16, 8, 256, 8192), Some(0));
        // 64 layers x 8 samples = 512 slots in blocks of 256 layers.
        assert_eq!(wrap_blocks(64, 64, 8, 256, 8192), Some(2));
        // Too wide for blocks side by side.
        assert_eq!(wrap_blocks(8192, 64, 8, 256, 8192), None);
        // The limit must be a multiple of the sample count.
        assert_eq!(wrap_blocks(4, 100, 32, 100, 8192), None);
    }

    #[test]
    fn slots_follow_the_layout() {
        let flat = MsEmu { samples: 4, wrap: 0, layer_limit: 256 };
        assert_eq!(flat.slot(7, 64), (7, 0));
        assert_eq!(flat.gpu_layers(3), 12);
        assert_eq!(flat.gpu_width(64), 64);
        let wrapped = MsEmu { samples: 8, wrap: 2, layer_limit: 256 };
        assert_eq!(wrapped.slot(300, 64), (44, 64));
        assert_eq!(wrapped.gpu_layers(64), 256);
        assert_eq!(wrapped.gpu_width(64), 128);
    }

    #[test]
    fn emulation_is_needed_for_all_but_native_4x() {
        let f = gpu::Features::default();
        let rgba8 = crate::formats::format_info(GL_RGBA8, f).unwrap();
        let rgba32f = crate::formats::format_info(GL_RGBA32F, f).unwrap();
        assert!(!needs_emulation(4, &rgba8));
        assert!(needs_emulation(8, &rgba8));
        assert!(needs_emulation(2, &rgba8));
        assert!(needs_emulation(4, &rgba32f));
        assert!(!needs_emulation(1, &rgba32f));
    }
}
