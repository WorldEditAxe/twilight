//! Texture storage: GPU texture creation for mutable and immutable textures, level allocation and the
//! reallocation that keeps the consistent levels (`ensure_level`, port of `src/gl/textures/storage.ts`).
//!
//! Mutable textures keep *loose levels*: a level specified inconsistently with the current storage (it does not
//! fit the mip chain of the base level) keeps its *specification* ([`Texture::orphan_levels`], so queries and
//! completeness work) and, when it was written, its contents in a loose one-level GPU texture
//! ([`Texture::loose_levels`]). The loose level moves back when the storage is rebuilt around it
//! (`restore_orphan_level`; attached levels are restored by `Context::framebuffer_status_mut`; the draw path calls
//! [`Context::realign_base_level`] before sampling or binding an image unit).

use gpu::{
    texture_usage, ColorAttachment, Command, Extent3d, LoadOp, Origin3d, RenderPassDesc, Resource, TextureAspect, TextureCopy,
    TextureDesc, TextureDimension, TextureFormat, TextureViewDesc, ViewDimension,
};

use super::object::{LevelInfo, Texture};
use super::{is_cube_face, is_multisample_target, MAX_TEXTURE_BYTES};
use crate::enums::*;
use crate::formats::{native_multisample, FormatInfo};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// Mip levels of a chain starting at the largest of `dims`.
pub(crate) fn mip_count(dims: &[u32]) -> u32 {
    let m = dims.iter().copied().max().unwrap_or(1).max(1);
    32 - m.leading_zeros()
}

/// The longest mip chain of a level-0 image of `target`.
pub(crate) fn max_levels_for(target: GLenum, w: u32, h: u32, d: u32) -> u32 {
    match target {
        GL_TEXTURE_RECTANGLE | GL_TEXTURE_2D_MULTISAMPLE | GL_TEXTURE_2D_MULTISAMPLE_ARRAY | GL_TEXTURE_BUFFER => 1,
        GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY => mip_count(&[w]),
        GL_TEXTURE_3D => mip_count(&[w, h, d]),
        _ => mip_count(&[w, h]),
    }
}

/// The GPU extent of a level-0 GL image: `h` is the layer count of a 1D array, `d` the layer count of 2D / cube
/// arrays and the depth of 3D textures.
pub(crate) fn gpu_size_for(target: GLenum, w: u32, h: u32, d: u32) -> Extent3d {
    let (height, depth) = match target {
        GL_TEXTURE_1D => (1, 1),
        GL_TEXTURE_1D_ARRAY => (1, h),
        GL_TEXTURE_CUBE_MAP => (h, 6),
        GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY => (h, d),
        _ => (h, 1),
    };
    Extent3d { width: w, height, depth_or_array_layers: depth }
}

/// Layers of the GL image of a level for array targets (the image `depth` argument of 2D / cube arrays, the height
/// of 1D arrays), else 1.
pub(crate) fn tex_image_layers(target: GLenum, height: u32, depth: u32) -> u32 {
    match target {
        GL_TEXTURE_1D_ARRAY => height,
        GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => depth,
        _ => 1,
    }
}

/// The sRGB / linear partner of a format (the view format a texture of `f` may be viewed as).
pub(crate) fn srgb_pair(f: TextureFormat) -> Option<TextureFormat> {
    match f {
        TextureFormat::Rgba8Unorm => Some(TextureFormat::Rgba8UnormSrgb),
        TextureFormat::Rgba8UnormSrgb => Some(TextureFormat::Rgba8Unorm),
        TextureFormat::Bgra8Unorm => Some(TextureFormat::Bgra8UnormSrgb),
        TextureFormat::Bgra8UnormSrgb => Some(TextureFormat::Bgra8Unorm),
        _ => None,
    }
}

/// Formats `texture-formats-tier1` makes usable as storage textures.
pub(super) fn tier1_storage(f: TextureFormat) -> bool {
    use TextureFormat as T;
    matches!(
        f,
        T::R8Unorm
            | T::R8Snorm
            | T::R8Uint
            | T::R8Sint
            | T::Rg8Unorm
            | T::Rg8Snorm
            | T::Rg8Uint
            | T::Rg8Sint
            | T::R16Uint
            | T::R16Sint
            | T::R16Float
            | T::Rg16Uint
            | T::Rg16Sint
            | T::Rg16Float
            | T::Rgb10a2Uint
            | T::Rgb10a2Unorm
            | T::Rg11b10Ufloat
            | T::R16Unorm
            | T::R16Snorm
            | T::Rg16Unorm
            | T::Rg16Snorm
            | T::Rgba16Unorm
            | T::Rgba16Snorm
    )
}

/// The sample count GL rounds a request to (2, 4, 8, 16, 32; 0 above the maximum).
pub(crate) fn round_sample_count(samples: u32) -> u32 {
    [2, 4, 8, 16, 32].into_iter().find(|&n| n >= samples).unwrap_or(0)
}

fn floor_log2(v: u32) -> u32 {
    31 - v.max(1).leading_zeros()
}

impl Context {
    /// Largest valid mipmap level index of a target (log2 of the maximum size).
    pub(crate) fn max_level_index(&self, target: GLenum) -> u32 {
        let t = if is_cube_face(target) { GL_TEXTURE_CUBE_MAP } else { target };
        let l = self.tex_limits();
        match t {
            GL_TEXTURE_RECTANGLE | GL_TEXTURE_2D_MULTISAMPLE | GL_TEXTURE_2D_MULTISAMPLE_ARRAY | GL_TEXTURE_BUFFER => 0,
            GL_TEXTURE_3D => floor_log2(l.dim_3d),
            _ => floor_log2(l.dim_2d),
        }
    }

    /// The `GL_INVALID_VALUE` checks of an image size for a texture target (GL 4.6 section 8.5).
    pub(crate) fn check_image_size(&self, cmd: &str, target: GLenum, level: i32, w: i32, h: i32, d: i32) -> GlResult<()> {
        if level < 0 || level as u32 > self.max_level_index(target) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid level {level}")));
        }
        if w < 0 || h < 0 || d < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative size")));
        }
        let (w, h, d, level) = (w as u32, h as u32, d as u32, level as u32);
        let l = self.tex_limits();
        let t = if is_cube_face(target) { GL_TEXTURE_CUBE_MAP } else { target };
        let (mut mw, mut mh, mut md) = (l.dim_2d, l.dim_2d, 1u32);
        match t {
            GL_TEXTURE_3D => (mw, mh, md) = (l.dim_3d, l.dim_3d, l.dim_3d),
            GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY => md = l.layers,
            GL_TEXTURE_1D_ARRAY => mh = l.layers,
            _ => {}
        }
        if t == GL_TEXTURE_1D {
            mh = 1;
        }
        if w > mw || h > mh || d > md.max(1) || (md == 1 && d > 1) {
            return Err(GlError::invalid_value(format!("{cmd}: size exceeds the maximum")));
        }
        // The maximum size of level `lod` is max >> lod (GL 4.6 8.5; required by ES 3 / WebGL 2).
        let lw = |m: u32| (m >> level).max(1);
        if level > 0 && (w > lw(mw) || (t != GL_TEXTURE_1D_ARRAY && h > lw(mh)) || (t == GL_TEXTURE_3D && d > lw(md))) {
            return Err(GlError::invalid_value(format!("{cmd}: size exceeds the maximum for level {level}")));
        }
        if t == GL_TEXTURE_CUBE_MAP && w != h {
            return Err(GlError::invalid_value(format!("{cmd}: cube map images must be square")));
        }
        if t == GL_TEXTURE_CUBE_MAP_ARRAY && (w != h || d % 6 != 0) {
            return Err(GlError::invalid_value(format!(
                "{cmd}: cube map array images must be square with a multiple of 6 layers"
            )));
        }
        Ok(())
    }

    /// Releases the views and the GPU texture of `tex` (after the recorded work is submitted) and forgets them.
    pub(crate) fn release_storage(&mut self, tex: &mut Texture) {
        tex.release_views(&mut self.stream);
        if tex.view_of.is_none() {
            // (The first layer's texture of per-layer multisample storage is `gpu`, released below.)
            for l in tex.ms_layers.drain(..).skip(1) {
                self.stream.release_after_submit(Resource::Texture(l));
            }
        }
        tex.ms_layers.clear();
        if let Some(g) = tex.gpu.take() {
            if tex.view_of.is_none() {
                self.stream.release_after_submit(Resource::Texture(g));
            }
        }
    }

    /// The WebGPU usage flags of a texture of `info` (`multisampled`: no storage binding).
    pub(crate) fn storage_usage(&self, info: &FormatInfo, multisampled: bool) -> u32 {
        let features = self.adapter.features();
        let mut usage = texture_usage::TEXTURE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST;
        if info.renderable {
            usage |= texture_usage::RENDER_ATTACHMENT;
        }
        let tier1 = features.has(gpu::Feature::TextureFormatsTier1) && tier1_storage(info.gpu);
        if (info.storage_access != crate::formats::StorageAccess::None || tier1) && !multisampled {
            usage |= texture_usage::STORAGE_BINDING;
        }
        if !info.copy_dst {
            usage |= texture_usage::RENDER_ATTACHMENT;
        }
        usage
    }

    /// Creates the GPU texture of `tex` (port of `createGPUTexture`): `size` is the level-0 GPU extent (see
    /// [`gpu_size_for`]), `levels` the mip count, `samples` the GL sample request for multisample targets. The
    /// previous storage, if any, is released first: callers that still copy from it take it out beforehand (set
    /// `tex.gpu` to `None`). Multisample storage WebGPU cannot allocate natively (it has 1 and 4 samples, of some
    /// formats) is emulated, see `ms_emulated.rs`; `GL_OUT_OF_MEMORY` when that does not fit.
    pub(crate) fn create_gpu_texture(&mut self, tex: &mut Texture, info: &FormatInfo, size: Extent3d, levels: u32, samples: u32) -> GlResult<()> {
        let target = tex.target;
        let ms = is_multisample_target(target);
        let mut sample_count = 1;
        // (What is drawn to through a stand-in cannot be, sample by sample.)
        let held = crate::formats::multisampled_info(*info);
        let info = if ms { &held } else { info };
        if ms {
            // The supported count GL rounds the request to: natively 4 samples of a 2D texture of a format WebGPU
            // can multisample, every other count, format and every multisample array emulated (one array layer
            // per sample, see `ms_emulated.rs`).
            let n = round_sample_count(samples.max(1));
            let layers = if target == GL_TEXTURE_2D_MULTISAMPLE { 1 } else { size.depth_or_array_layers.max(1) };
            // An array whose layers x samples slots exceed the array layer limit, of a format WebGPU multisamples,
            // keeps native 4x storage, one GPU texture per layer (TS `createGPUTexture`, `createMsArrayTexture`; a
            // smaller count that does not fit is rounded up to 4). Other arrays are emulated.
            let limit = self.limits().max_texture_array_layers;
            let effective = if n < 4 && u64::from(layers) * u64::from(n) > limit { 4 } else { n };
            if target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY && effective == 4 && native_multisample(info) && u64::from(layers) * 4 > limit {
                return self.create_ms_array_texture(tex, info, size.width, size.height, layers);
            }
            if target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY || n != 4 || !native_multisample(info) {
                return self.create_ms_emulated(tex, info, size.width, size.height, layers, n);
            }
            sample_count = 4;
        }
        if tex.view_of.is_none() {
            self.release_storage(tex);
        } else {
            tex.release_views(&mut self.stream);
        }
        let usage = self.storage_usage(info, sample_count > 1);
        let dimension = if target == GL_TEXTURE_3D { TextureDimension::D3 } else { TextureDimension::D2 };
        // Natively compressed textures are padded to whole blocks at level 0 (the logical size stays in `tex.width`).
        let padded = super::compressed::padded_size(info, size);
        let id = self.adapter.create_texture(&TextureDesc {
            label: "Twilight texture",
            size: padded,
            mip_level_count: levels.max(1),
            sample_count,
            dimension,
            format: info.gpu,
            usage,
            view_formats: srgb_pair(info.gpu).into_iter().collect(),
        });
        tex.gpu = Some(id);
        tex.ms_emu = None;
        tex.format = Some(*info);
        if tex.view_of.is_none() {
            tex.root_geom = Some(super::alias::RootGeom { gpu: id, info: *info, size: padded, levels: levels.max(1), dimension });
            tex.alias = None;
        }
        tex.width = size.width;
        tex.height = size.height;
        tex.depth = size.depth_or_array_layers;
        tex.levels = levels.max(1);
        tex.samples = sample_count;
        tex.coverage_samples = 0;
        tex.generation += 1;
        tex.version += 1;
        // RGB formats stored as RGBA: the hidden alpha must read as 1.
        if info.components == 3
            && info.renderable
            && !info.depth
            && !matches!(info.gpu, TextureFormat::Rg11b10Ufloat | TextureFormat::Rgb9e5Ufloat)
        {
            self.clear_alpha_one(tex, dimension);
        }
        Ok(())
    }

    /// Clears every level and slice of a fresh storage to (0, 0, 0, 1).
    fn clear_alpha_one(&mut self, tex: &mut Texture, dimension: TextureDimension) {
        let Some(gpu) = tex.gpu else { return };
        let is_3d = dimension == TextureDimension::D3;
        for l in 0..tex.levels {
            let slices = if is_3d { (tex.depth >> l).max(1) } else { tex.depth.max(1) };
            for z in 0..slices {
                let desc = TextureViewDesc {
                    dimension: Some(if is_3d { ViewDimension::D3 } else { ViewDimension::D2 }),
                    base_mip_level: l,
                    mip_level_count: Some(1),
                    base_array_layer: if is_3d { 0 } else { z },
                    array_layer_count: if is_3d { None } else { Some(1) },
                    ..TextureViewDesc::default()
                };
                let view = self.adapter.create_texture_view(gpu, &desc);
                self.stream.begin_render_pass(RenderPassDesc {
                    color: vec![Some(ColorAttachment {
                        view,
                        resolve_target: None,
                        depth_slice: is_3d.then_some(z),
                        load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                        store: true,
                    })],
                    depth_stencil: None,
                    occlusion_query_set: None,
                });
                self.stream.release_after_submit(Resource::TextureView(view));
            }
        }
        self.stream.end_pass();
    }

    /// Copies level `l` of the old storage into a single-level texture of its own (a loose level).
    fn park_level(&mut self, tex: &mut Texture, old_gpu: gpu::TextureId, (ow, oh, od): (u32, u32, u32), l: u32, old_info: &FormatInfo) {
        let one_d = matches!(tex.target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY);
        let is_3d = tex.target == GL_TEXTURE_3D;
        let size = super::compressed::padded_size(
            old_info,
            Extent3d {
                width: (ow >> l).max(1),
                height: if one_d { 1 } else { (oh >> l).max(1) },
                depth_or_array_layers: if is_3d { (od >> l).max(1) } else { od.max(1) },
            },
        );
        let mut usage = texture_usage::COPY_SRC | texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING;
        if old_info.renderable || !old_info.copy_dst {
            usage |= texture_usage::RENDER_ATTACHMENT;
        }
        let lt = self.adapter.create_texture(&TextureDesc {
            label: "Twilight loose level",
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: if is_3d { TextureDimension::D3 } else { TextureDimension::D2 },
            format: old_info.gpu,
            usage,
            view_formats: Vec::new(),
        });
        self.stream.command(Command::CopyTextureToTexture {
            src: TextureCopy { texture: old_gpu, mip_level: l, origin: Origin3d::default(), aspect: TextureAspect::All },
            dst: TextureCopy { texture: lt, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
            size,
        });
        if let Some(prev) = tex.loose_levels.insert(l, lt) {
            self.stream.release_after_submit(Resource::Texture(prev));
        }
    }

    /// A level of a mutable texture that lies apart from its storage (see [`Context::ensure_level`]) is needed:
    /// rebuilds the storage around it (the other levels keep their contents apart in turn).
    pub(crate) fn restore_orphan_level(&mut self, tex: &mut Texture, level: u32) {
        let Some(li) = tex.orphan_levels.get(&level).copied().filter(|_| tex.level_info(level).is_none()) else { return };
        if !tex.loose_levels.contains_key(&level) || tex.immutable || tex.view_of.is_some() || tex.samples > 1 {
            return;
        }
        let Some(info) = self.format_of(li.internal_format) else { return };
        // (3D compressed storage: as glTexImage3D chose it, see `info_for_3d`.)
        let info = if tex.target == GL_TEXTURE_3D { super::compressed::info_for_3d(&info, self.adapter.features()) } else { info };
        let (h, d) = (li.height, li.depth);
        let _ = self.ensure_level(tex, level, &info, li.width, h, d, true);
    }

    /// Sampling or binding an image unit of a mutable texture whose base level lies outside its storage (the levels
    /// were specified inconsistently): rebuilds the storage around the base level (port of `realignBaseLevel`,
    /// which the TS engine calls from its image unit binding in `draw/images.ts`).
    ///
    /// Public: the draw path (a later phase) is the caller; framebuffer attachments use `restore_orphan_level`
    /// through `Context::framebuffer_status_mut`, as the TS does.
    pub fn realign_base_level(&mut self, tex: &mut Texture) {
        if tex.immutable || tex.orphan_levels.is_empty() || tex.view_of.is_some() || tex.samples > 1 {
            return;
        }
        if !matches!(tex.target, GL_TEXTURE_1D | GL_TEXTURE_2D | GL_TEXTURE_3D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_RECTANGLE) {
            return;
        }
        let base = tex.params.base_level.max(0) as u32;
        self.restore_orphan_level(tex, base);
    }

    /// The one-level stand-in texture of an orphan level of a 1D / 2D / rectangle texture, for sub-image updates
    /// (`orphanProxy`): it shares the loose GPU texture (never release it).
    pub(crate) fn orphan_proxy(&self, tex: &Texture, level: u32) -> Option<Texture> {
        let li = tex.orphan_levels.get(&level).filter(|_| tex.level_info(level).is_none())?;
        let lt = *tex.loose_levels.get(&level)?;
        if tex.immutable || tex.view_of.is_some() || !matches!(tex.target, GL_TEXTURE_1D | GL_TEXTURE_2D | GL_TEXTURE_RECTANGLE) {
            return None;
        }
        let info = self.format_of(li.internal_format)?;
        let mut p = Texture::new(0, tex.target);
        p.gpu = Some(lt);
        p.format = Some(info);
        p.width = li.width;
        p.height = li.height;
        p.depth = 1;
        p.levels = 1;
        p.level_info = vec![Some(*li)];
        p.params = tex.params.clone();
        Some(p)
    }

    /// Makes sure the GPU texture has a level `level` of the given GL image size and format, (re)creating the
    /// storage when needed (port of `ensureLevel`): levels of the old storage that still fit are copied over, the
    /// others keep only their specification. `w`, `h`, `d` are the GL image dimensions (`h`: layers of a 1D
    /// array; `d`: layers of 2D / cube arrays, depth of 3D). Errors: `GL_INVALID_VALUE` (too large),
    /// `GL_OUT_OF_MEMORY`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_level(&mut self, tex: &mut Texture, level: u32, info: &FormatInfo, w: u32, h: u32, d: u32, restore: bool) -> GlResult<()> {
        let tt = tex.target;
        let layers = tex_image_layers(tt, h, d);
        let lw = |v: u32| (v >> level).max(1);
        if tex.gpu.is_some() && tex.format.is_some_and(|f| f.gpu == info.gpu) && level < tex.levels {
            let ok_w = lw(tex.width) == w;
            let ok_h = matches!(tt, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY) || lw(tex.height) == h;
            let ok_d = match tt {
                GL_TEXTURE_3D => lw(tex.depth) == d,
                GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_1D_ARRAY => tex.depth == layers,
                _ => true,
            };
            if ok_w && ok_h && ok_d {
                tex.format = Some(*info);
                return Ok(());
            }
        }
        if tt == GL_TEXTURE_CUBE_MAP && w != h {
            return Err(GlError::invalid_value("cube map faces must be square"));
        }
        let bw = w << level;
        let bh = if matches!(tt, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY) { h } else { h << level };
        let bd = if tt == GL_TEXTURE_3D { d << level } else { d };
        let max_dim = self.tex_limits().dim_2d;
        if bw > max_dim || bh > max_dim {
            return Err(GlError::invalid_value(format!("texture size {bw}x{bh} exceeds GL_MAX_TEXTURE_SIZE")));
        }
        let mut levels = max_levels_for(tt, bw, bh, bd);
        // WebGPU reports allocation failures asynchronously: refuse storage that cannot reasonably be allocated.
        let texels = u64::from(bw)
            * u64::from(if tt == GL_TEXTURE_1D_ARRAY { layers } else { bh })
            * u64::from(if tt == GL_TEXTURE_3D { bd } else { layers });
        let bytes0 = texels * u64::from(info.bytes_per_texel.max(1));
        // A base level that fits only without its mipmap chain gets single-level storage while the texture is not
        // mipmapped (other levels, if specified later, rebuild the storage).
        let mipmapped = !matches!(tex.params.min_filter, GL_NEAREST | GL_LINEAR)
            || tex.level_info.iter().enumerate().any(|(l, li)| l > 0 && li.is_some());
        if levels > 1 && level == 0 && !mipmapped && bytes0 * 8 / 7 > MAX_TEXTURE_BYTES && bytes0 <= MAX_TEXTURE_BYTES {
            levels = 1;
        }
        let chain = if levels > 1 { bytes0 * 8 / 7 } else { bytes0 };
        if chain > MAX_TEXTURE_BYTES {
            return Err(GlError::out_of_memory(format!("texture storage {bw}x{bh}x{bd} is too large")));
        }
        // GL levels are independent images: keep the old levels that still fit the new storage.
        let old_dims = (tex.width, tex.height, tex.depth);
        let old = (tex.gpu.is_some() && tex.format.is_some() && tex.view_of.is_none() && tex.samples <= 1).then(|| {
            (tex.gpu.take().expect("checked"), tex.format.expect("checked"), std::mem::take(&mut tex.level_info))
        });
        let size = gpu_size_for(tt, bw, if tt == GL_TEXTURE_1D_ARRAY { layers } else { bh }, if tt == GL_TEXTURE_3D { bd } else { layers });
        let created = self.create_gpu_texture(tex, info, size, levels, 1);
        let Some((old_gpu, old_info, old_levels)) = old else { return created };
        if let Err(e) = created {
            // Nothing changed for the texture: the old storage stays.
            tex.gpu = Some(old_gpu);
            tex.level_info = old_levels;
            return Err(e);
        }
        let copyable = old_info.gpu == info.gpu && (info.copy_dst || info.depth || info.stencil);
        let mut kept: Vec<Option<LevelInfo>> = vec![None; tex.levels as usize];
        let mut copied = false;
        for (l, li) in old_levels.iter().enumerate() {
            let (l, Some(li)) = (l as u32, li) else { continue };
            if l == level && !restore {
                continue;
            }
            if copyable && level_fits(tex, l, li) {
                self.stream.command(Command::CopyTextureToTexture {
                    src: TextureCopy { texture: old_gpu, mip_level: l, origin: Origin3d::default(), aspect: TextureAspect::All },
                    dst: TextureCopy { texture: tex.gpu.expect("created"), mip_level: l, origin: Origin3d::default(), aspect: TextureAspect::All },
                    size: copy_extent(tex, &old_info, old_dims, l, l),
                });
                kept[l as usize] = Some(*li);
                copied = true;
            } else {
                // GL levels are independent images: one that does not fit the new storage keeps its contents apart.
                self.park_level(tex, old_gpu, old_dims, l, &old_info);
                tex.orphan_levels.insert(l, *li);
            }
        }
        // Loose levels that fit the new storage move back in.
        let orphans: Vec<(u32, LevelInfo)> = tex.orphan_levels.iter().map(|(l, li)| (*l, *li)).collect();
        for (l, li) in orphans {
            if kept.get(l as usize).is_some_and(|k| k.is_some()) || (l == level && !restore) {
                tex.orphan_levels.remove(&l);
                if let Some(lt) = tex.loose_levels.remove(&l) {
                    self.stream.release_after_submit(Resource::Texture(lt));
                }
                continue;
            }
            let loose_fmt_ok = old_info.gpu == info.gpu;
            if let (Some(&lt), true) = (tex.loose_levels.get(&l), level_fits(tex, l, &li) && loose_fmt_ok) {
                self.stream.command(Command::CopyTextureToTexture {
                    src: TextureCopy { texture: lt, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                    dst: TextureCopy { texture: tex.gpu.expect("created"), mip_level: l, origin: Origin3d::default(), aspect: TextureAspect::All },
                    size: copy_extent(tex, info, (li.width, li.height, li.depth), 0, l),
                });
                self.stream.release_after_submit(Resource::Texture(lt));
                tex.loose_levels.remove(&l);
                tex.orphan_levels.remove(&l);
                kept[l as usize] = Some(li);
                copied = true;
            }
        }
        // (The old storage is released after the copies are recorded: an empty command list would destroy it now.)
        self.stream.release_after_submit(Resource::Texture(old_gpu));
        if copied {
            tex.touch();
        }
        tex.level_info = kept;
        Ok(())
    }
}

/// The extent a copy of level `l` between storage of the same format covers: the level's size, or for natively
/// compressed formats whole blocks (the smaller of the two storages' physical sizes, which differ when their base
/// sizes round differently). `old_dims` is the logical level-0 size of the other storage `(width, height, depth)` and `old_level`
/// the level of it that is copied to level `l` of `tex`.
fn copy_extent(tex: &Texture, info: &FormatInfo, old_dims: (u32, u32, u32), old_level: u32, l: u32) -> Extent3d {
    let new = tex.gpu_copy_extent(l);
    if !super::compressed::is_native(info) {
        return tex.gpu_extent(l);
    }
    let (ow, oh) = super::compressed::physical_level_size(info, old_dims.0, old_dims.1, old_level);
    Extent3d { width: new.width.min(ow), height: new.height.min(oh), ..new }
}

/// Whether the image specified for level `l` fits level `l` of the texture's (new) storage.
fn level_fits(tex: &Texture, l: u32, li: &LevelInfo) -> bool {
    if l >= tex.levels {
        return false;
    }
    let nw = (tex.width >> l).max(1);
    let nh = (tex.height >> l).max(1);
    match tex.target {
        GL_TEXTURE_1D => li.width == nw,
        GL_TEXTURE_1D_ARRAY => li.width == nw && li.height == tex.depth,
        GL_TEXTURE_3D => li.width == nw && li.height == nh && li.depth == (tex.depth >> l).max(1),
        GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY => li.width == nw && li.height == nh && li.depth == tex.depth,
        _ => li.width == nw && li.height == nh,
    }
}
