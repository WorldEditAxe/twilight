//! `glCopyImageSubData` (ARB_copy_image, port of `src/gl/textures/copy-image.ts`) between textures: plain texel
//! copies, format reinterpretation of the same view class through a buffer, depth / stencil regions drawn by the
//! passes. Renderbuffers are images with one level and one layer; multisample images copy every sample (`copy_ms`).
//! Compressed formats: block-aligned regions copy as blocks (compressed images of the same format directly, other
//! copies between compressed and uncompressed images of the block size through a buffer); formats decoded on the
//! CPU copy through their kept blocks (`copy_emulated.rs`).
//!
//! Not ported: copies that reinterpret bits into an RGB format stored with an alpha channel (the TS patches the
//! alpha words with a compute pass), so the destination alpha then holds the source's bits.

use gpu::{
    texture_usage, BufferCopy, Command, Extent3d, Origin3d, Resource, TextureAspect, TextureCopy, TextureDesc, TextureDimension,
    TextureFormat, TextureId, TextureViewDesc, ViewDimension,
};

use crate::enums::*;
use crate::formats::{copy_image_compatible, FormatInfo};
use crate::passes::{BlitSource, BlitTarget, SampleKind};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// One side of a copy.
#[derive(Clone, Copy, Debug)]
pub(super) struct Img {
    pub(super) name: u32,
    /// A renderbuffer (not a texture of the share group's table).
    pub(super) is_rb: bool,
    pub(super) gpu: TextureId,
    pub(super) info: FormatInfo,
    ms: bool,
    samples: u32,
    /// The emulated multisample layout of the storage (`None`: single-sample or natively multisampled).
    pub(super) emu: Option<super::MsEmu>,
    pub(super) lw: u32,
    pub(super) lh: u32,
    ld: u32,
    pub(super) mip: u32,
    pub(super) zoff: u32,
    is_3d: bool,
}

/// Bytes of one texel (compressed formats: one block).
fn unit_bytes(info: &FormatInfo) -> u32 {
    info.compressed.map_or(info.bytes_per_texel, |c| c.block_bytes)
}

/// The size of a region in texels of an image of `info` that is whole blocks (compressed) or as is.
fn block_extent(info: &FormatInfo, w: u32, h: u32) -> (u32, u32) {
    match info.compressed {
        Some(c) => (w.div_ceil(c.block_width) * c.block_width, h.div_ceil(c.block_height) * c.block_height),
        None => (w, h),
    }
}

/// One side of the command: name, target, level and `(x, y, z)`.
type Side = (u32, GLenum, i32, (i32, i32, i32));

const CMD: &str = "glCopyImageSubData";

impl Context {
    /// The image of a renderbuffer side (tables locked by the caller); a renderbuffer has one level and one layer.
    fn resolve_copy_renderbuffer(&self, tables: &crate::ShareTables, (name, level): (u32, i32), what: &str) -> GlResult<Img> {
        let Some(rb) = tables.renderbuffers.get(name) else {
            return Err(GlError::invalid_value(format!("{CMD}: {what} is not a renderbuffer")));
        };
        // A generated name without storage (never bound, or bound without storage) is an incomplete object (as Mesa).
        let (true, Some(gpu), Some(info)) = (rb.ever_bound, rb.gpu, rb.info) else {
            return Err(GlError::invalid_operation(format!("{CMD}: {what} renderbuffer has no storage")));
        };
        if level != 0 {
            return Err(GlError::invalid_value(format!("{CMD}: {what} renderbuffer level must be 0")));
        }
        Ok(Img {
            name,
            is_rb: true,
            gpu,
            info,
            ms: rb.samples > 0,
            samples: rb.samples.max(1),
            emu: rb.ms_emu,
            lw: rb.width,
            lh: rb.height,
            ld: 1,
            mip: 0,
            zoff: 0,
            is_3d: false,
        })
    }

    /// `glCopyImageSubData`.
    pub fn copy_image_sub_data(&mut self, src: Side, dst: Side, (w, h, d): (i32, i32, i32)) -> GlResult<()> {
        self.scrub_sparse();
        let valid = |t: GLenum| {
            t == GL_RENDERBUFFER
                || matches!(
                    t,
                    GL_TEXTURE_1D
                        | GL_TEXTURE_2D
                        | GL_TEXTURE_3D
                        | GL_TEXTURE_1D_ARRAY
                        | GL_TEXTURE_2D_ARRAY
                        | GL_TEXTURE_RECTANGLE
                        | GL_TEXTURE_CUBE_MAP
                        | GL_TEXTURE_CUBE_MAP_ARRAY
                        | GL_TEXTURE_2D_MULTISAMPLE
                        | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
                )
        };
        if !valid(src.1) || !valid(dst.1) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid target")));
        }
        let share = self.share_ref();
        let (s, t) = {
            let mut tables = share.lock();
            let s = self.resolve_copy_side(&mut tables, src, "source")?;
            let t = self.resolve_copy_side(&mut tables, dst, "destination")?;
            (s, t)
        };
        if w < 0 || h < 0 || d < 0 {
            return Err(GlError::invalid_value(format!("{CMD}: negative size")));
        }
        let (sx, sy, sz) = src.3;
        let (dx, dy, dz) = dst.3;
        // The destination region in its own texels (compressed <-> uncompressed copies scale by the block size).
        let (sc, tc) = (s.info.compressed, t.info.compressed);
        let (mut dw, mut dh) = (w, h);
        if let (Some(c), None) = (sc, tc) {
            dw = (w + c.block_width as i32 - 1) / c.block_width as i32;
            dh = (h + c.block_height as i32 - 1) / c.block_height as i32;
        }
        if let (None, Some(c)) = (sc, tc) {
            dw = w.saturating_mul(c.block_width as i32);
            dh = h.saturating_mul(c.block_height as i32);
        }
        // Compressed <-> uncompressed: the destination may end at a partial block of the compressed image.
        let clamp_w = |im: &Img, x: i32, rw: i32| if im.info.compressed.is_some() { rw.min((im.lw as i32 - x).max(0)) } else { rw };
        let clamp_h = |im: &Img, y: i32, rh: i32| if im.info.compressed.is_some() { rh.min((im.lh as i32 - y).max(0)) } else { rh };
        let (tw, th) = (clamp_w(&t, dx, dw), clamp_h(&t, dy, dh));
        let in_bounds = |im: &Img, x: i32, y: i32, z: i32, rw: i32, rh: i32| {
            x >= 0
                && y >= 0
                && z >= 0
                && i64::from(x) + i64::from(rw) <= i64::from(im.lw)
                && i64::from(y) + i64::from(rh) <= i64::from(im.lh)
                && i64::from(z) + i64::from(d) <= i64::from(im.ld)
        };
        if !in_bounds(&s, sx, sy, sz, w, h) || !in_bounds(&t, dx, dy, dz, tw, th) {
            return Err(GlError::invalid_value(format!("{CMD}: region exceeds the image")));
        }
        let aligned = |im: &Img, x: i32, y: i32, rw: i32, rh: i32| match im.info.compressed {
            None => true,
            Some(c) => {
                let (bw, bh) = (c.block_width as i32, c.block_height as i32);
                x % bw == 0 && y % bh == 0 && (rw % bw == 0 || x + rw == im.lw as i32) && (rh % bh == 0 || y + rh == im.lh as i32)
            }
        };
        if !aligned(&s, sx, sy, w, h) || !aligned(&t, dx, dy, tw, th) {
            return Err(GlError::invalid_value(format!("{CMD}: compressed region is not block aligned")));
        }
        // (Region errors come before format errors, as in Mesa.)
        if s.ms != t.ms || s.samples != t.samples {
            return Err(GlError::invalid_operation(format!("{CMD}: sample counts differ")));
        }
        if !copy_image_compatible(&s.info, &t.info) {
            return Err(GlError::invalid_operation(format!("{CMD}: incompatible formats")));
        }
        // Alias copies (texture views of other formats): the source is read, the destination written (as `texWrite`).
        {
            let mut tables = share.lock();
            if !s.is_rb {
                if let Some(tex) = tables.textures.get_mut(s.name) {
                    self.alias_sync(tex);
                }
            }
            if !t.is_rb {
                if let Some(tex) = tables.textures.get_mut(t.name) {
                    self.alias_write(tex);
                }
            }
        }
        if w == 0 || h == 0 || d == 0 {
            return Ok(());
        }
        let (sx, sy, sz, dx, dy, dz, w, h, d) = (sx as u32, sy as u32, sz as u32, dx as u32, dy as u32, dz as u32, w as u32, h as u32, d as u32);
        // CPU-decoded compressed formats (ETC2 / EAC, ASTC without the feature, FXT1) copy through their kept blocks.
        if sc.is_some_and(|c| c.emulated) || tc.is_some_and(|c| c.emulated) {
            return self.copy_image_emulated(&s, &t, (src.2 as u32, dst.2 as u32), (sx, sy, sz), (dx, dy, dz), (w, h, d), (tw as u32, th as u32));
        }
        self.record_image_copy(&s, &t, (sx, sy, sz + s.zoff), (dx, dy, dz + t.zoff), (w, h, d), (dw as u32, dh as u32))?;
        if !t.is_rb {
            if let Some(tex) = share.lock().textures.get_mut(t.name) {
                // A GPU copy into natively compressed storage: the blocks kept on the CPU are out of date.
                if tc.is_some() {
                    tex.compressed_shadow.clear();
                    tex.compressed_shadow_lost = true;
                }
                tex.touch();
            }
        }
        Ok(())
    }

    /// The image of one side of the command (tables locked by the caller).
    fn resolve_copy_side(&mut self, tables: &mut crate::ShareTables, (name, target, level, _): Side, what: &str) -> GlResult<Img> {
        if target == GL_RENDERBUFFER {
            return self.resolve_copy_renderbuffer(tables, (name, level), what);
        }
        let Some(tex) = tables.textures.get_mut(name) else {
            return Err(GlError::invalid_value(format!("{CMD}: {what} is not a texture")));
        };
        // A generated texture name never bound has no image: incomplete (as Mesa).
        if tex.target == 0 {
            return Err(GlError::invalid_operation(format!("{CMD}: {what} texture is not complete")));
        }
        if tex.target != target {
            return Err(GlError::invalid_enum(format!("{CMD}: {what} target does not match the texture")));
        }
        if level >= 0 {
            self.restore_orphan_level(tex, level as u32);
        }
        let defined = level >= 0
            && if tex.immutable {
                (level as u32) < tex.view_of.map_or(tex.immutable_levels, |v| v.num_levels)
            } else {
                tex.level_info(level as u32).is_some_and(|l| l.width > 0)
            };
        let (Some(gpu), Some(info)) = (tex.gpu, tex.format) else {
            return Err(GlError::invalid_value(format!("{CMD}: {what} level {level} does not exist")));
        };
        if !defined || level as u32 >= tex.levels {
            return Err(GlError::invalid_value(format!("{CMD}: {what} level {level} does not exist")));
        }
        if !tex.is_complete(&tex.params) {
            return Err(GlError::invalid_operation(format!("{CMD}: {what} texture is not complete")));
        }
        let level = level as u32;
        let ext = tex.gpu_extent(level);
        // GL 4.6 18.3.3: array layers (also of 1D arrays) and cube faces are addressed with z / depth.
        let ld = if tex.target == GL_TEXTURE_3D { ext.depth_or_array_layers } else if tex.depth > 0 { tex.depth } else { 1 };
        let ld = match tex.target {
            GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_CUBE_MAP | GL_TEXTURE_2D_MULTISAMPLE_ARRAY | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_3D => ld,
            _ => 1,
        };
        Ok(Img {
            name,
            is_rb: false,
            gpu,
            info,
            ms: super::is_multisample_target(tex.target),
            samples: tex.samples,
            emu: tex.ms_emu,
            lw: ext.width,
            lh: ext.height,
            ld,
            mip: tex.gpu_level(level),
            zoff: if tex.target == GL_TEXTURE_3D { 0 } else { tex.view_of.map_or(0, |v| v.min_layer) },
            is_3d: tex.target == GL_TEXTURE_3D,
        })
    }

    /// Records the copy of a `(w, h, d)` region; origins are GPU origins (view layer offsets applied).
    fn record_image_copy(&mut self, s: &Img, t: &Img, so: (u32, u32, u32), to: (u32, u32, u32), (w, h, d): (u32, u32, u32), (dw, dh): (u32, u32)) -> GlResult<()> {
        // GL (x, y, z) to WebGPU origin / extent: compressed extents cover whole blocks.
        let (sw, sh) = block_extent(&s.info, w, h);
        let (tw, th) = block_extent(&t.info, dw, dh);
        let size = Extent3d { width: sw, height: sh, depth_or_array_layers: d };
        let dsize = Extent3d { width: tw, height: th, depth_or_array_layers: d };
        let copy = |tex: TextureId, mip: u32, o: (u32, u32, u32)| TextureCopy {
            texture: tex,
            mip_level: mip,
            origin: Origin3d { x: o.0, y: o.1, z: o.2 },
            aspect: TextureAspect::All,
        };
        if s.ms {
            // (`ms_emulated.rs`: whole native copies, else both sides in the emulated storage.)
            return self.copy_ms(s, t, so, to, (w, h, d));
        }
        // Depth / stencil regions: WebGPU copies them only whole (and depth24plus not at all): drawn instead.
        if s.info.depth || s.info.stencil {
            if s.info.gpu != t.info.gpu {
                return Err(GlError::invalid_operation(format!("{CMD}: incompatible formats")));
            }
            for l in 0..d {
                self.copy_depth_stencil_region(s, (s.mip, so.2 + l), t, (t.mip, to.2 + l), (so.0, so.1), (to.0, to.1), (w, h));
            }
            return Ok(());
        }
        // (16-bit normalized formats held in floats: their bits are made by a pass, for a format of another meaning.)
        let (s_held, t_held) = (crate::formats::norm16_held(&s.info), crate::formats::norm16_held(&t.info));
        if (s_held.is_some() || t_held.is_some()) && s.info.internal != t.info.internal {
            let bytes = s_held.map_or_else(|| unit_bytes(&s.info), |x| x.n * 2);
            let (uw, uh) = match s.info.compressed {
                Some(c) => (sw / c.block_width, sh / c.block_height),
                None => (sw, sh),
            };
            let layer = |e: Extent3d| Extent3d { depth_or_array_layers: 1, ..e };
            for l in 0..d {
                let side = |img: &Img, o: (u32, u32, u32)| copy(img.gpu, img.mip, (o.0, o.1, o.2 + l));
                self.copy_through_bits(side(s, so), layer(size), s_held, side(t, to), layer(dsize), t_held, bytes, (uw, uh));
            }
            return Ok(());
        }
        // A copy within one subresource (a 3D level, or overlapping layers of the same level) goes through a
        // temporary texture: WebGPU copies need distinct source and destination subresources.
        let same_sub = s.gpu == t.gpu
            && s.mip == t.mip
            && (s.is_3d || (so.2 < to.2 + d && to.2 < so.2 + d));
        let direct = s.info.gpu == t.info.gpu && s.info.copy_src && t.info.copy_dst;
        if same_sub && direct {
            let tmp = self.adapter.create_texture(&TextureDesc {
                label: "glCopyImageSubData temporary",
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: if s.is_3d { TextureDimension::D3 } else { TextureDimension::D2 },
                format: s.info.gpu,
                usage: texture_usage::COPY_SRC | texture_usage::COPY_DST,
                view_formats: Vec::new(),
            });
            self.stream.command(Command::CopyTextureToTexture { src: copy(s.gpu, s.mip, so), dst: copy(tmp, 0, (0, 0, 0)), size });
            self.stream.command(Command::CopyTextureToTexture { src: copy(tmp, 0, (0, 0, 0)), dst: copy(t.gpu, t.mip, to), size });
            self.stream.release_after_submit(Resource::Texture(tmp));
        } else if direct {
            self.stream.command(Command::CopyTextureToTexture { src: copy(s.gpu, s.mip, so), dst: copy(t.gpu, t.mip, to), size });
        } else {
            // (GL_R11F_G11F_B10F held in rgba16float: its bits are packed for the copy.)
            let stands_in = |i: &FormatInfo| i.internal == GL_R11F_G11F_B10F && i.gpu == TextureFormat::Rgba16Float;
            if stands_in(&s.info) != stands_in(&t.info) {
                for l in 0..d {
                    let side = |img: &Img, o: (u32, u32, u32)| copy(img.gpu, img.mip, (o.0, o.1, o.2 + l));
                    self.copy_r11f_stand_in(side(s, so), side(t, to), stands_in(&s.info), w, h);
                }
                return Ok(());
            }
            // Reinterpret the bits through a buffer (same texel / block size).
            if unit_bytes(&s.info) != unit_bytes(&t.info) || !s.info.copy_src || !t.info.copy_dst {
                return Err(GlError::invalid_operation(format!("{CMD}: copying between these formats is not supported")));
            }
            let (uw, uh) = match s.info.compressed {
                Some(c) => (sw / c.block_width, sh / c.block_height),
                None => (sw, sh),
            };
            let bpr = (u64::from(uw) * u64::from(unit_bytes(&s.info))).next_multiple_of(256);
            let buffer = self.stream.temp_buffer(
                "glCopyImageSubData reinterpretation",
                bpr * u64::from(uh) * u64::from(d),
                gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST,
            );
            let layout = BufferCopy { buffer, offset: 0, bytes_per_row: bpr as u32, rows_per_image: uh };
            self.stream.command(Command::CopyTextureToBuffer { src: copy(s.gpu, s.mip, so), dst: layout, size });
            self.stream.command(Command::CopyBufferToTexture { src: layout, dst: copy(t.gpu, t.mip, to), size: dsize });
        }
        Ok(())
    }

    /// Copies a `w` x `h` region of one depth / stencil image to another of the same format by drawing: depth
    /// through `frag_depth`, stencil bit by bit. Copies within one image go through a temporary.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_depth_stencil_region(&mut self, s: &Img, (smip, slayer): (u32, u32), t: &Img, (tmip, tlayer): (u32, u32), (sx, sy): (u32, u32), (dx, dy): (u32, u32), (w, h): (u32, u32)) {
        let format = s.info.gpu;
        if s.gpu == t.gpu && smip == tmip && slayer == tlayer {
            let tmp = self.adapter.create_texture(&TextureDesc {
                label: "glCopyImageSubData depth/stencil temporary",
                size: Extent3d::d2(w, h),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
                view_formats: Vec::new(),
            });
            self.draw_depth_stencil(format, (s.gpu, smip, slayer, s.lw, s.lh), (tmp, 0, 0, w, h), (sx, sy), (0, 0), (w, h));
            self.draw_depth_stencil(format, (tmp, 0, 0, w, h), (t.gpu, tmip, tlayer, t.lw, t.lh), (0, 0), (dx, dy), (w, h));
            self.stream.release_after_submit(Resource::Texture(tmp));
            return;
        }
        self.draw_depth_stencil(format, (s.gpu, smip, slayer, s.lw, s.lh), (t.gpu, tmip, tlayer, t.lw, t.lh), (sx, sy), (dx, dy), (w, h));
    }

    /// One draw of the depth and / or stencil aspect of a region; images are `(texture, mip, layer, width, height)`.
    fn draw_depth_stencil(
        &mut self,
        format: TextureFormat,
        (src, smip, slayer, aw, ah): (TextureId, u32, u32, u32, u32),
        (dst, dmip, dlayer, bw, bh): (TextureId, u32, u32, u32, u32),
        (ax, ay): (u32, u32),
        (bx, by): (u32, u32),
        (w, h): (u32, u32),
    ) {
        let mut views = Vec::new();
        let mk = |c: &mut Context, tex, mip, layer, aspect, views: &mut Vec<gpu::TextureViewId>| {
            let v = c.adapter.create_texture_view(
                tex,
                &TextureViewDesc {
                    format: None,
                    dimension: Some(ViewDimension::D2),
                    aspect,
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                },
            );
            views.push(v);
            v
        };
        let dv = mk(self, dst, dmip, dlayer, TextureAspect::All, &mut views);
        let target = BlitTarget::depth(dv, format, bw, bh);
        let (srect, drect) = ([ax as f32, ay as f32, (ax + w) as f32, (ay + h) as f32], [bx as f32, by as f32, (bx + w) as f32, (by + h) as f32]);
        if format.has_depth() {
            let aspect = if format.has_stencil() { TextureAspect::DepthOnly } else { TextureAspect::All };
            let sv = mk(self, src, smip, slayer, aspect, &mut views);
            self.blit(&BlitSource::new(sv, SampleKind::Depth, aw, ah), &target, srect, drect, false, None);
        }
        if format.has_stencil() {
            let sv = mk(self, src, smip, slayer, TextureAspect::StencilOnly, &mut views);
            self.blit_stencil(&BlitSource::new(sv, SampleKind::Uint, aw, ah), &target, srect, drect, None);
        }
        for v in views {
            self.stream.release_after_submit(Resource::TextureView(v));
        }
    }
}
