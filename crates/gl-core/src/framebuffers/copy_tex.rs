//! `glCopyTexImage1D/2D`, `glCopyTexSubImage1D/2D/3D`, `glCopyTextureSubImage1D/2D/3D` (port of
//! `src/gl/textures/copy-tex-image.ts`): framebuffer region -> texture level, as a texture copy (equal formats)
//! or a blit pass (format conversion, depth, stencil).
//!
//! Compatibility profile pixel transfer operations and level borders: `compat/cpu_pixel_transfer.rs`, `textures/border.rs`.

use gpu::{
    texture_usage, ColorAttachment, Command, Extent3d, LoadOp, Origin3d, RenderPassDesc, TextureAspect, TextureCopy,
    TextureViewDesc, ViewDimension,
};

use super::blit::Temps;
use super::targets::Image;
use crate::compat::pixel_transfer::TransferKind;
use crate::enums::*;
use crate::formats::{is_legacy_internal_format, resolve_internal_format, resolve_legacy_internal_format, ComponentKind, FormatInfo};
use crate::passes::{BlitSource, BlitTarget, ClearTargets, ClearValues, MsBlit, SampleKind, SrcMs, Swizzle};
use crate::textures::{cube_face_index, is_cube_face, LevelInfo, TexRef};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// What a copy needs from its destination texture, copied out under the share lock.
#[derive(Clone, Copy, Debug)]
struct Plan {
    gpu: gpu::TextureId,
    info: FormatInfo,
    gpu_level: u32,
    /// GPU layer (3D: the slice).
    gpu_layer: u32,
    is_3d: bool,
    /// GPU size of the level.
    lw: u32,
    lh: u32,
    /// The level holds a block-compressed image (copies are compressed on the CPU, see `copy_with_transfer`).
    compressed: bool,
}

/// Where a copy comes from and what it must clear first.
#[derive(Clone, Copy, Default)]
struct CopyOpts {
    /// `glCopyTexImage*`: texels outside the read framebuffer become zero.
    zero_outside: bool,
    /// A snapshot of the source (taken when the copy's destination storage is replaced).
    source: Option<Image>,
}

/// The region of the copy: destination offsets and layer, source origin and size.
#[derive(Clone, Copy, Debug)]
struct Area {
    xoff: i32,
    yoff: i32,
    layer: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl Context {
    /// `glCopyTexSubImage1D/2D/3D` (`dims`) on the texture bound to `target`.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_tex_sub_image(&mut self, dims: u32, target: GLenum, level: i32, xoff: i32, yoff: i32, zoff: i32, x: i32, y: i32, w: i32, h: i32) -> GlResult<()> {
        let cmd = ["", "glCopyTexSubImage1D", "glCopyTexSubImage2D", "glCopyTexSubImage3D"][dims as usize];
        let r = TexRef::Bound(target);
        let tt = self.with_texture(r, cmd, |_, t| Ok(t.target))?;
        self.copy_sub(r, tt, target, dims, level, [xoff, yoff, zoff], [x, y, w, h], cmd)
    }

    /// `glCopyTextureSubImage1D/2D/3D` (`dims`) on texture `texture`.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_sub_image(&mut self, dims: u32, texture: u32, level: i32, xoff: i32, yoff: i32, zoff: i32, x: i32, y: i32, w: i32, h: i32) -> GlResult<()> {
        let cmd = ["", "glCopyTextureSubImage1D", "glCopyTextureSubImage2D", "glCopyTextureSubImage3D"][dims as usize];
        let r = TexRef::Named(texture);
        let tt = self.with_texture(r, cmd, |_, t| Ok(t.target))?;
        let ok = match dims {
            1 => tt == GL_TEXTURE_1D,
            2 => matches!(tt, GL_TEXTURE_2D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_RECTANGLE),
            _ => matches!(tt, GL_TEXTURE_3D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_CUBE_MAP),
        };
        if !ok {
            return Err(GlError::invalid_operation(format!("{cmd}: invalid effective target")));
        }
        // A cube map takes its face as z.
        if tt == GL_TEXTURE_CUBE_MAP && !(0..6).contains(&zoff) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid cube map face")));
        }
        let (target, zoff_eff) = if tt == GL_TEXTURE_CUBE_MAP { (GL_TEXTURE_CUBE_MAP_POSITIVE_X + zoff.max(0) as u32, 0) } else { (tt, zoff) };
        self.copy_sub(r, tt, target, dims, level, [xoff, yoff, zoff_eff], [x, y, w, h], cmd)
    }

    /// The sub-image copy shared by both families: 1D arrays copy row by row (rows are layers).
    #[allow(clippy::too_many_arguments)]
    fn copy_sub(&mut self, r: TexRef, tex_target: GLenum, call_target: GLenum, dims: u32, level: i32, off: [i32; 3], src: [i32; 4], cmd: &str) -> GlResult<()> {
        let [xoff, yoff, zoff] = off;
        let [x, y, w, h] = src;
        if tex_target == GL_TEXTURE_1D_ARRAY && dims == 2 {
            if h < 0 {
                return Err(GlError::invalid_value(format!("{cmd}: negative offset or size")));
            }
            for row in 0..h {
                self.copy_from_framebuffer(r, call_target, level, Area { xoff, yoff: 0, layer: yoff + row, x, y: y + row, w, h: 1 }, cmd, CopyOpts::default())?;
            }
            if h == 0 {
                self.copy_from_framebuffer(r, call_target, level, Area { xoff, yoff: 0, layer: yoff, x, y, w, h: 0 }, cmd, CopyOpts::default())?;
            }
            return Ok(());
        }
        let layer = if dims == 3 { zoff } else { 0 };
        self.copy_from_framebuffer(r, call_target, level, Area { xoff, yoff: if dims == 1 { 0 } else { yoff }, layer, x, y, w, h: if dims == 1 { 1 } else { h } }, cmd, CopyOpts::default())
    }

    /// `glCopyTexImage1D` / `glCopyTexImage2D` (`dims`): specifies the level from the framebuffer region.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_tex_image(&mut self, dims: u32, target: GLenum, level: i32, internalformat: GLenum, x: i32, y: i32, width: i32, height: i32, border: i32) -> GlResult<()> {
        let cmd = ["", "glCopyTexImage1D", "glCopyTexImage2D"][dims as usize];
        let valid_target = if dims == 1 {
            target == GL_TEXTURE_1D
        } else {
            matches!(target, GL_TEXTURE_2D | GL_TEXTURE_RECTANGLE | GL_TEXTURE_1D_ARRAY) || is_cube_face(target)
        };
        if !valid_target {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid target")));
        }
        // The GL 1.0 component counts 1..4 are not internal formats of glCopyTexImage (GL 1.1 section 3.8).
        if !self.known_internal_format(internalformat) || (1..=4).contains(&internalformat) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format")));
        }
        let mut internalformat = internalformat;
        if self.legacy_formats() {
            internalformat = resolve_legacy_internal_format(internalformat, GL_UNSIGNED_BYTE);
        }
        // Compatibility profile border: the interior is copied, the border texels kept aside (see `texImageBorder`).
        if border == 1 && self.is_compat() && width >= 2 && if dims == 1 { target == GL_TEXTURE_1D } else { height >= 2 } {
            let (ih, iy) = if dims == 1 { (1, y) } else { (height - 2, y + 1) };
            self.copy_tex_image(dims, target, level, internalformat, x + 1, iy, width - 2, ih, 0)?;
            let tt = if is_cube_face(target) { GL_TEXTURE_CUBE_MAP } else { target };
            let has_border = self.with_texture(TexRef::Bound(tt), cmd, |_, t| {
                Ok(t.level_info_mut(level.max(0) as u32).filter(|li| li.width == (width - 2) as u32).map(|li| li.border = 1).is_some())
            })?;
            if has_border && (dims == 1 || target == GL_TEXTURE_2D) {
                self.copy_border_region(target, level, x, y, width, if dims == 1 { 1 } else { height }, cmd);
            }
            return Ok(());
        }
        let height = if dims == 1 { 1 } else { height };
        self.check_image_size(cmd, target, level, width, height, 1)?;
        if border != 0 {
            return Err(GlError::invalid_value(format!("{cmd}: border must be 0")));
        }
        let r = TexRef::Bound(target);
        let (immutable, tex_target, locked) = self.with_texture(r, cmd, |ctx, t| Ok((t.immutable, t.target, ctx.texture_bindless_locked(t.name))))?;
        if immutable {
            return Err(GlError::invalid_operation(format!("{cmd}: texture has immutable storage")));
        }
        if locked {
            return Err(GlError::invalid_operation(format!("{cmd}: a bindless handle references the texture")));
        }
        let read = self.framebuffers.read;
        if self.framebuffer_status_mut(read) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation(format!("{cmd}: read framebuffer incomplete")));
        }
        if read != 0 && self.fb_sample_info(read).1 {
            return Err(GlError::invalid_operation(format!("{cmd}: the read framebuffer is multisampled")));
        }
        // Depth / stencil internal formats copy from the depth (and stencil) buffer, not the read buffer.
        let ds_info = self.format_of(internalformat).filter(|i| i.depth || i.stencil);
        let ds_base = ds_info.is_some() || internalformat == GL_DEPTH_COMPONENT || internalformat == GL_DEPTH_STENCIL;
        let src = if ds_base { self.read_depth_image(read, false) } else { self.read_color_image(read, false) };
        let Some(src) = src else {
            return Err(GlError::invalid_operation(format!(
                "{cmd}: {}",
                if ds_base { "no depth buffer to read" } else { "no color attachment to read from" }
            )));
        };
        // GL 4.6 section 8.6: a depth-stencil internal format needs both a depth and a stencil buffer to read.
        if (internalformat == GL_DEPTH_STENCIL || ds_info.as_ref().is_some_and(|i| i.depth && i.stencil)) && self.read_depth_image(read, true).is_none() {
            return Err(GlError::invalid_operation(format!("{cmd}: a depth-stencil internal format needs a stencil buffer to read")));
        }
        let mut sized = if self.legacy_formats() && is_legacy_internal_format(internalformat) {
            internalformat
        } else {
            resolve_internal_format(
                internalformat,
                if ds_base { GL_DEPTH_COMPONENT } else { GL_RGBA },
                if ds_base { GL_UNSIGNED_INT } else { GL_UNSIGNED_BYTE },
            )
        };
        // Unsized RGBA / RGB take the components of the read buffer's format.
        if internalformat == GL_RGBA {
            sized = if src.internal == GL_RGBA8 { GL_RGBA8 } else { src.internal };
        } else if internalformat == GL_RGB {
            sized = if matches!(src.internal, GL_RGBA8 | GL_RGB8) || src.info.components != 3 { GL_RGB8 } else { src.internal };
        }
        let Some(info) = (sized != 0).then(|| self.format_of(sized)).flatten() else {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid internal format")));
        };
        // GL 4.6 section 8.6 (table 8.22): RGTC and BPTC are copyable, ETC2 / EAC are not (INVALID_OPERATION, the level
        // stays as it was). The other specific compressed formats (S3TC, FXT1, LATC) are copyable where a CPU encoder
        // exists (as Mesa); ASTC never. Compressed images are 2D only.
        if info.compressed.is_some() {
            let copyable = !self.is_native_es()
                && crate::formats::decoded_format_info(&info).is_some()
                && crate::formats::is_supported(&info, self.adapter.features())
                && !matches!(target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_RECTANGLE);
            if !copyable {
                return Err(GlError::invalid_operation(format!("{cmd}: cannot copy into this compressed internal format")));
            }
        }
        // GL 4.6 section 8.6: the read buffer's FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING (the default framebuffer's: that of
        // its color format, linear RGBA8 / RGB8 unless configured otherwise) and the internal format must both be
        // sRGB (table 8.32) or both not. The unsized RGBA / RGB are not sRGB formats, whatever sized format they take.
        if !ds_base && !self.is_native_es() {
            let dst_srgb = !matches!(internalformat, GL_RGBA | GL_RGB) && info.srgb;
            if src.info.srgb != dst_srgb {
                return Err(GlError::invalid_operation(format!("{cmd}: the sRGB encodings of the read buffer and the internal format differ")));
            }
        }
        // ES 3.2 section 8.6 (table 8.17): no signed normalized destination formats, and only the matching
        // combinations of read buffer and internal format.
        if self.is_es() && !self.is_native_es() && info.kind == ComponentKind::Snorm {
            return Err(GlError::invalid_operation(format!("{cmd}: signed normalized internal format")));
        }
        if self.is_native_es() {
            let why = crate::textures::es_copy_tex_image_error(&src.info, &info, sized == internalformat, (sized != internalformat).then_some(internalformat));
            if let Some(why) = why {
                return Err(GlError::invalid_operation(format!("{cmd}: {why}")));
            }
        }
        let face = if is_cube_face(target) { cube_face_index(target) } else { 0 };
        let (w, h) = (width as u32, height as u32);
        let lh_gl = if dims == 1 { 1 } else { h };
        let mut temps = Temps::default();
        // Specify the level; a source that is (a level of) the texture being respecified is copied out first.
        let respecify = |ctx: &mut Context, tex: &mut crate::textures::Texture| -> GlResult<()> {
            ctx.orphan_egl_image(tex, target, level as u32);
            if is_cube_face(target) {
                tex.cube_faces.insert(level as u32 * 6 + face, LevelInfo::new(w, lh_gl, 1, sized));
            }
            if w == 0 || lh_gl == 0 {
                tex.set_level_info(level as u32, LevelInfo::new(w, lh_gl, 1, sized));
                return Ok(());
            }
            // A new image for the level (as glTexImage): its old contents are not restored.
            ctx.ensure_level(tex, level as u32, &info, w, lh_gl, 1, false)?;
            tex.set_level_info(level as u32, LevelInfo::new(w, lh_gl, 1, sized));
            Ok(())
        };
        let snapshot = if self.with_texture(r, cmd, |_, t| Ok(t.gpu == Some(src.texture)))? {
            Some(self.snapshot_for_copy(&mut temps, &src))
        } else {
            None
        };
        let res = self.with_texture(r, cmd, respecify);
        let res = res.and_then(|()| {
            if w == 0 || h == 0 {
                return Ok(());
            }
            let layer = if tex_target == GL_TEXTURE_1D_ARRAY { 0 } else { face as i32 };
            let area = Area { xoff: 0, yoff: 0, layer, x, y, w: width, h: lh_gl as i32 };
            self.copy_from_framebuffer(r, target, level, area, cmd, CopyOpts { zero_outside: true, source: snapshot })
        });
        temps.release(self);
        res
    }

    /// Keeps the border texels of a framebuffer copy with a border (`glCopyTexImage1D/2D`, TS `copyBorderTexels`): the
    /// whole `width` x `height` region (with its border) is copied into a temporary texture, then into the border
    /// store of the bound texture. Failures leave the texture without stored border texels.
    fn copy_border_region(&mut self, target: GLenum, level: i32, x: i32, y: i32, width: i32, height: i32, cmd: &str) {
        let r = TexRef::Bound(target);
        let Ok(Some(info)) = self.with_texture(r, cmd, |_, t| Ok(t.gpu.and(t.format))) else { return };
        let (w, h) = (width as u32, height as u32);
        if info.depth && info.compressed.is_none() {
            // Depth: the depth values of the region are read back and written into the R32Float border store (see
            // `Texture::border_store_format`), with the depth scale and bias of the copy, as fixed-point depth the
            // 16-bit format's precision.
            let Ok(Some(d)) = self.read_depth_values(x, y, width, height, cmd) else { return };
            let mut px = vec![0f32; d.len() * 4];
            for (i, v) in d.iter().enumerate() {
                px[4 * i] = *v;
            }
            self.depth_pixel_pipeline(&mut px, w, h, 1);
            let unorm16 = info.gpu == gpu::TextureFormat::Depth16Unorm;
            let fixed = !info.gpu.as_str().starts_with("depth32float");
            let vals: Vec<f32> = px
                .chunks_exact(4)
                .map(|g| {
                    let v = if fixed { g[0].clamp(0.0, 1.0) } else { g[0] };
                    if unorm16 { (v * 65535.0).round() / 65535.0 } else { v }
                })
                .collect();
            let _ = self.with_texture(r, cmd, |ctx, tex| {
                ctx.upload_border_depth(tex, level.max(0) as u32, &vals, w, h);
                Ok(())
            });
            return;
        }
        if info.compressed.is_some() || info.depth || info.stencil || !info.copy_dst || !info.renderable {
            return;
        }
        // A temporary texture object holding the region (it never becomes visible to the application).
        let name = {
            let share = self.share_ref();
            let mut t = share.lock();
            let name = t.textures.gen_names(1)[0];
            t.textures.insert(name, crate::textures::Texture::new(name, GL_TEXTURE_2D));
            name
        };
        let tmp = TexRef::Named(name);
        let copied = self
            .with_texture(tmp, cmd, |ctx, tex| {
                ctx.ensure_level(tex, 0, &info, w, h, 1, false)?;
                tex.set_level_info(0, LevelInfo::new(w, h, 1, info.internal));
                Ok(())
            })
            .and_then(|()| self.copy_from_framebuffer(tmp, GL_TEXTURE_2D, 0, Area { xoff: 0, yoff: 0, layer: 0, x, y, w: width, h: height }, cmd, CopyOpts { zero_outside: true, source: None }));
        let gpu = {
            let share = self.share_ref();
            let mut t = share.lock();
            t.textures.remove(name).and_then(|mut tex| tex.gpu.take())
        };
        let Some(gpu) = gpu else { return };
        if copied.is_ok() {
            let _ = self.with_texture(r, cmd, |ctx, tex| {
                ctx.copy_border_texels(tex, level.max(0) as u32, gpu, w, h);
                Ok(())
            });
        } else {
            self.stream.release_after_submit(gpu::Resource::Texture(gpu));
        }
    }

    /// A copy of the whole source subresource (see `copy_tex_image`).
    fn snapshot_for_copy(&mut self, temps: &mut Temps, src: &Image) -> Image {
        let tmp = self.temp_texture(
            temps,
            &gpu::TextureDesc {
                label: "Twilight copy source",
                size: Extent3d::d2(src.width, src.height),
                mip_level_count: 1,
                sample_count: 1,
                dimension: gpu::TextureDimension::D2,
                format: src.info.gpu,
                usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST | texture_usage::COPY_SRC,
                view_formats: super::renderbuffers::srgb_pair(src.info.gpu).into_iter().collect(),
            },
        );
        self.stream.command(Command::CopyTextureToTexture {
            src: TextureCopy { texture: src.texture, mip_level: src.level, origin: Origin3d { x: 0, y: 0, z: src.layer }, aspect: TextureAspect::All },
            dst: TextureCopy { texture: tmp, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
            size: Extent3d { width: src.width, height: src.height, depth_or_array_layers: 1 },
        });
        let view = self.temp_view_of(temps, tmp, &TextureViewDesc { format: (src.format != src.info.gpu).then_some(src.format), dimension: Some(ViewDimension::D2), ..TextureViewDesc::default() });
        Image { texture: tmp, view, level: 0, layer: 0, is_3d: false, ..*src }
    }

    /// Copies a read-framebuffer region into a texture level (port of `copyFromFramebuffer`).
    fn copy_from_framebuffer(&mut self, r: TexRef, target: GLenum, level: i32, a: Area, cmd: &str, opts: CopyOpts) -> GlResult<()> {
        self.scrub_sparse();
        // A cube map face target names the layer.
        let a = if is_cube_face(target) { Area { layer: cube_face_index(target) as i32, ..a } } else { a };
        // The read framebuffer's attached levels are restored before the plan names the texture's storage
        // (`glCopyTexImage*` did it before respecifying the level and must not rebuild the storage again).
        let read = self.framebuffers.read;
        // OVR_multiview: commands that read the framebuffer fail when it has more than one view.
        if self.fb_view_count(read) > 1 {
            return Err(GlError::invalid_framebuffer_operation(format!("{cmd}: the read framebuffer has more than one view")));
        }
        if !opts.zero_outside {
            self.restore_attached_orphans(read);
        }
        let max_level = self.with_texture(r, cmd, |ctx, t| Ok(ctx.max_level_index(t.target)))?;
        if level < 0 || level as u32 > max_level {
            return Err(GlError::invalid_value(format!("{cmd}: invalid level")));
        }
        if a.w < 0 || a.h < 0 || a.xoff < 0 || a.yoff < 0 || a.layer < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative offset or size")));
        }
        let plan: GlResult<Option<Plan>> = self.with_texture(r, cmd, |ctx, tex| {
            // A level apart from the storage (specified inconsistently) lives in its own GPU texture.
            let proxy = if level > 0 && !opts.zero_outside { ctx.orphan_proxy(tex, level as u32) } else { None };
            let (tex, lvl): (&crate::textures::Texture, u32) = match proxy.as_ref() {
                Some(p) => (p, 0),
                None => (&*tex, level.max(0) as u32),
            };
            let Some(li) = tex.level_info(lvl).copied().filter(|_| !(lvl >= tex.levels.max(1) && tex.level_info(lvl).is_some_and(|l| l.width > 0))) else {
                return Err(GlError::invalid_operation(format!("{cmd}: level {level} is not defined")));
            };
            let (_, eh, layers) = tex.level_extent(lvl).unwrap_or((li.width, li.height, 1));
            if i64::from(a.xoff) + i64::from(a.w) > i64::from(li.width) || i64::from(a.yoff) + i64::from(a.h) > i64::from(eh) || a.layer as u32 >= layers.max(1) {
                return Err(GlError::invalid_value(format!("{cmd}: region exceeds the texture level")));
            }
            if crate::textures::is_multisample_target(tex.target) || tex.target == GL_TEXTURE_BUFFER {
                return Err(GlError::invalid_operation(format!("{cmd}: cannot copy into this texture")));
            }
            // The copy writes the texture (`texWrite`): refresh its alias copy, then make it the latest.
            ctx.alias_write(tex);
            Ok(match (tex.gpu, tex.format) {
                (Some(gpu), Some(info)) => {
                    let is_3d = tex.target == GL_TEXTURE_3D;
                    let ext = tex.gpu_extent(lvl);
                    let l = a.layer as u32;
                    Some(Plan {
                        gpu,
                        info,
                        gpu_level: tex.gpu_level(lvl),
                        gpu_layer: if is_3d || tex.target == GL_TEXTURE_1D_ARRAY { l } else { tex.gpu_layer(l) },
                        is_3d,
                        lw: ext.width,
                        lh: ext.height,
                        compressed: li.generic_compressed.is_none() && ctx.format_of(li.internal_format).is_some_and(|f| f.compressed.is_some()),
                    })
                }
                _ => None,
            })
        });
        let plan = plan?;
        // (`glCopyTexImage*` checked the framebuffer before it respecified the level: the attached level may have
        // moved out of the storage by now.)
        if !opts.zero_outside && self.framebuffer_status(read) != GL_FRAMEBUFFER_COMPLETE {
            return Err(GlError::invalid_framebuffer_operation(format!("{cmd}: read framebuffer incomplete")));
        }
        if read != 0 && self.fb_sample_info(read).1 {
            return Err(GlError::invalid_operation(format!("{cmd}: the read framebuffer is multisampled")));
        }
        // OpenGL ES 3.2 section 8.6: no copies into RGB9_E5.
        if self.is_native_es() && plan.as_ref().is_some_and(|p| p.info.internal == GL_RGB9_E5) {
            return Err(GlError::invalid_operation(format!("{cmd}: cannot copy into RGB9_E5")));
        }
        if a.w == 0 || a.h == 0 {
            return Ok(());
        }
        let Some(plan) = plan else {
            return Err(GlError::invalid_operation(format!("{cmd}: texture has no storage")));
        };
        // Compressed images (GL 4.6 8.6): the formats with a CPU encoder take copies on 4x4 block boundaries (see
        // `compressed_sub_region_ok`); ETC2 / EAC and ASTC none.
        if plan.compressed {
            let c_info = plan.info;
            if self.is_native_es() || crate::formats::decoded_format_info(&c_info).is_none() {
                return Err(GlError::invalid_operation(format!("{cmd}: cannot copy into this compressed texture")));
            }
            let (xo, yo, cw, ch) = (a.xoff as u32, a.yoff as u32, a.w as u32, a.h as u32);
            if !crate::textures::compressed_sub_region_ok(&c_info, false, (xo, yo), (cw, ch), (plan.lw, plan.lh)) {
                return Err(GlError::invalid_operation(format!("{cmd}: compressed texture regions must be block aligned")));
            }
        }
        let info = plan.info;
        let is_depth = info.depth;
        // Compatibility profile pixel transfer (scale / bias, maps, imaging): done on the CPU.
        let dims = if cmd.ends_with("1D") { 1 } else { 2 };
        if !is_depth && info.stencil == false && !plan.compressed && !matches!(info.kind, ComponentKind::Sint | ComponentKind::Uint) && self.copy_transfer_active(dims) {
            return self.copy_with_transfer(r, target, level, (a.xoff, a.yoff, a.layer), (a.x, a.y, a.w, a.h), dims, false, cmd);
        }
        // Depth-only copies with DEPTH_SCALE / DEPTH_BIAS or the image transforms (2D).
        if is_depth && info.depth && !info.stencil && !plan.compressed && dims == 2 && (self.depth_transform_active() || self.pixel_transfer_active(TransferKind::Depth)) {
            return self.copy_with_transfer(r, target, level, (a.xoff, a.yoff, a.layer), (a.x, a.y, a.w, a.h), dims, true, cmd);
        }
        let src = match opts.source {
            Some(s) => s,
            None => {
                let img = if is_depth { self.read_depth_image(read, false) } else { self.read_color_image(read, false) };
                img.ok_or_else(|| GlError::invalid_operation(format!("{cmd}: no {} to read from", if is_depth { "depth buffer" } else { "color attachment" })))?
            }
        };
        // GL 4.6 section 8.6: integer textures take integer read buffers of the same signedness (and the reverse).
        let cls = |k: ComponentKind| match k {
            ComponentKind::Sint => 1,
            ComponentKind::Uint => 2,
            _ => 0,
        };
        if !is_depth && !src.info.depth && cls(info.kind) != cls(src.info.kind) {
            return Err(GlError::invalid_operation(format!("{cmd}: integer and non-integer color buffers do not mix")));
        }
        // Compressed destination: the region is read back as RGBA floats (with the compatibility pixel transfer, if
        // any) and compressed on the CPU like a glTexSubImage upload.
        if plan.compressed {
            return self.copy_with_transfer(r, target, level, (a.xoff, a.yoff, a.layer), (a.x, a.y, a.w, a.h), dims, false, cmd);
        }
        // Clip the source to the framebuffer (widened: the arguments are application input and `INT_MIN` offsets
        // must not overflow).
        let (mut sx, mut sy, mut dx, mut dy, mut cw, mut ch) = (i64::from(a.x), i64::from(a.y), i64::from(a.xoff), i64::from(a.yoff), i64::from(a.w), i64::from(a.h));
        if sx < 0 {
            dx -= sx;
            cw += sx;
            sx = 0;
        }
        if sy < 0 {
            dy -= sy;
            ch += sy;
            sy = 0;
        }
        cw = cw.min(i64::from(src.width) - sx);
        ch = ch.min(i64::from(src.height) - sy);
        // glCopyTexImage*: texels outside the read framebuffer are zero (as WebGL requires; GL leaves them
        // undefined).
        if opts.zero_outside && (cw != i64::from(a.w) || ch != i64::from(a.h)) && !is_depth && info.copy_dst {
            let bpr = (a.w as u32 * info.bytes_per_texel).next_multiple_of(256);
            let zeros = vec![0u8; (bpr * a.h as u32) as usize];
            self.stream.upload_texture(
                &zeros,
                bpr,
                a.h as u32,
                TextureCopy { texture: plan.gpu, mip_level: plan.gpu_level, origin: Origin3d { x: a.xoff as u32, y: a.yoff as u32, z: plan.gpu_layer }, aspect: TextureAspect::All },
                Extent3d { width: a.w as u32, height: a.h as u32, depth_or_array_layers: 1 },
            );
        }
        let copied = cw > 0 && ch > 0;
        let mut temps = Temps::default();
        let res = if cw <= 0 || ch <= 0 {
            Ok(())
        } else {
            let (sx, sy, dx, dy, cw, ch) = (sx as u32, sy as u32, dx as u32, dy as u32, cw as u32, ch as u32);
            self.record_copy(&mut temps, &src, &plan, (sx, sy), (dx, dy), (cw, ch), read, cmd)
        };
        // RGB formats stored as RGBA: the zeros written outside the framebuffer cleared the hidden alpha, which
        // must read 1 over the whole region (the blit itself never writes alpha).
        let hidden_alpha = info.components == 3 && info.renderable && !is_depth && !matches!(info.gpu, gpu::TextureFormat::Rg11b10Ufloat | gpu::TextureFormat::Rgb9e5Ufloat);
        if res.is_ok() && opts.zero_outside && hidden_alpha {
            self.restore_hidden_alpha(&mut temps, &plan, (a.xoff as u32, a.yoff as u32, a.w as u32, a.h as u32));
        }
        temps.release(self);
        res?;
        // The texels changed: caches derived from them are stale.
        self.with_texture(r, cmd, |_, t| {
            t.touch();
            Ok(())
        })?;
        // GL_GENERATE_MIPMAP (compat): a copy into the base level regenerates the levels above it.
        if copied {
            self.legacy_level_changed(r, level);
        }
        Ok(())
    }

    /// Writes alpha 1 into the `(x, y, w, h)` region of the destination level (an alpha-only quad).
    fn restore_hidden_alpha(&mut self, temps: &mut Temps, p: &Plan, (x, y, w, h): (u32, u32, u32, u32)) {
        let view = self.temp_view_of(
            temps,
            p.gpu,
            &TextureViewDesc {
                format: None,
                dimension: Some(if p.is_3d { ViewDimension::D3 } else { ViewDimension::D2 }),
                aspect: TextureAspect::All,
                base_mip_level: p.gpu_level,
                mip_level_count: Some(1),
                base_array_layer: if p.is_3d { 0 } else { p.gpu_layer },
                array_layer_count: if p.is_3d { None } else { Some(1) },
            },
        );
        self.stream.begin_render_pass(RenderPassDesc {
            color: vec![Some(ColorAttachment { view, resolve_target: None, depth_slice: p.is_3d.then_some(p.gpu_layer), load: LoadOp::Load, store: true })],
            depth_stencil: None,
            occlusion_query_set: None,
        });
        self.stream.pass_command(Command::SetViewport { x: 0.0, y: 0.0, width: p.lw as f32, height: p.lh as f32, min_depth: 0.0, max_depth: 1.0 });
        self.stream.pass_command(Command::SetScissorRect { x, y, width: w, height: h });
        self.clear_in_pass(
            &ClearTargets { colors: vec![Some((p.info.gpu, 8))], depth_format: None, stencil_write_mask: 0, samples: 1 },
            &ClearValues { color: [0.0, 0.0, 0.0, 1.0], icolor: [0, 0, 0, 1], depth: None, stencil: None },
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_copy(&mut self, temps: &mut Temps, src: &Image, p: &Plan, (sx, sy): (u32, u32), (dx, dy): (u32, u32), (cw, ch): (u32, u32), read: u32, cmd: &str) -> GlResult<()> {
        let info = p.info;
        // The source may not be sampled in the pass that renders to it (same subresource).
        let mut s = *src;
        // (WebGPU copies need distinct subresources: all slices of a 3D level are one subresource.)
        let same = s.texture == p.gpu && s.level == p.gpu_level && (s.is_3d || p.is_3d || s.layer == p.gpu_layer);
        let legacy_swizzle = info.legacy.map(|l| {
            let mut sw = *b"xyzw";
            for (c, sw_c) in sw.iter_mut().enumerate() {
                let slot = l.source.get(c).copied().unwrap_or(c as u8);
                *sw_c = b"xyzw"[usize::from(if slot < 4 { slot } else { c as u8 })];
            }
            Swizzle(sw)
        });
        let hidden_alpha = info.components == 3 && info.renderable && !info.depth && !matches!(info.gpu, gpu::TextureFormat::Rg11b10Ufloat | gpu::TextureFormat::Rgb9e5Ufloat);
        if s.samples == 1 && s.info.gpu == info.gpu && !info.depth && !info.stencil && info.copy_dst && legacy_swizzle.is_none() && !same {
            self.stream.command(Command::CopyTextureToTexture {
                src: TextureCopy { texture: s.texture, mip_level: s.level, origin: Origin3d { x: sx, y: sy, z: s.layer }, aspect: TextureAspect::All },
                dst: TextureCopy { texture: p.gpu, mip_level: p.gpu_level, origin: Origin3d { x: dx, y: dy, z: p.gpu_layer }, aspect: TextureAspect::All },
                size: Extent3d { width: cw, height: ch, depth_or_array_layers: 1 },
            });
            // RGB formats stored as RGBA: the alpha the copy brought must read 1 (TS: always after the copy).
            if hidden_alpha {
                self.restore_hidden_alpha(temps, p, (dx, dy, cw, ch));
            }
            return Ok(());
        }
        if crate::formats::packed_render_target(&info) {
            if s.is_3d || same {
                s = self.snapshot_for_copy(temps, &s);
            }
            let source = BlitSource { view: s.view, kind: SampleKind::of_format(s.format), width: s.width, height: s.height, clip_to_source: false };
            let ms = if s.samples > 1 { MsBlit { src: SrcMs::Native, samples: s.samples, ..MsBlit::default() } } else { MsBlit::default() };
            self.render_into_rgb9e5(info.gpu, p.gpu, p.gpu_level, Origin3d { x: dx, y: dy, z: p.gpu_layer }, cw, ch, |ctx, target| {
                ctx.blit_ms(&source, ms, target, [sx as f32, sy as f32, (sx + cw) as f32, (sy + ch) as f32], [0.0, 0.0, cw as f32, ch as f32], false, None);
            });
            return Ok(());
        }
        if !info.renderable {
            return Err(GlError::invalid_operation(format!("{cmd}: cannot copy into format {}", info.gpu.as_str())));
        }
        if s.is_3d || same {
            s = self.snapshot_for_copy(temps, &s);
        }
        let dst_view = self.temp_view_of(
            temps,
            p.gpu,
            &TextureViewDesc {
                format: None,
                dimension: Some(if p.is_3d { ViewDimension::D3 } else { ViewDimension::D2 }),
                aspect: TextureAspect::All,
                base_mip_level: p.gpu_level,
                mip_level_count: Some(1),
                base_array_layer: if p.is_3d { 0 } else { p.gpu_layer },
                array_layer_count: if p.is_3d { None } else { Some(1) },
            },
        );
        let (srcf, dstf) = ([sx as f32, sy as f32, (sx + cw) as f32, (sy + ch) as f32], [dx as f32, dy as f32, (dx + cw) as f32, (dy + ch) as f32]);
        if info.depth {
            let aspect = if s.info.stencil { TextureAspect::DepthOnly } else { TextureAspect::All };
            let sv = self.copy_aspect_view(temps, &s, aspect);
            let target = BlitTarget::depth(dst_view, info.gpu, p.lw, p.lh);
            // (The depth of a multisampled default framebuffer: sample 0, as the TS engine.)
            let ms = |i: &Image| if i.samples > 1 { MsBlit { src: SrcMs::Native, samples: i.samples, ..MsBlit::default() } } else { MsBlit::default() };
            self.blit_ms(&BlitSource { view: sv, kind: SampleKind::Depth, width: s.width, height: s.height, clip_to_source: false }, ms(&s), &target, srcf, dstf, false, None);
            if info.stencil {
                // Depth-stencil formats also take the stencil buffer.
                if let Some(ss) = self.read_depth_image(read, true) {
                    let ss = if ss.texture == p.gpu && ss.level == p.gpu_level && ss.layer == p.gpu_layer { self.snapshot_for_copy(temps, &ss) } else { ss };
                    let sv = self.copy_aspect_view(temps, &ss, TextureAspect::StencilOnly);
                    self.blit_stencil_ms(&BlitSource { view: sv, kind: SampleKind::Uint, width: ss.width, height: ss.height, clip_to_source: false }, ms(&ss), &target, srcf, dstf, None);
                }
            }
            return Ok(());
        }
        let kind = SampleKind::of_format(s.format);
        let source = BlitSource { view: s.view, kind, width: s.width, height: s.height, clip_to_source: false };
        let target = BlitTarget {
            view: dst_view,
            format: info.gpu,
            width: p.lw,
            height: p.lh,
            depth: false,
            depth_slice: p.is_3d.then_some(p.gpu_layer),
            color_mask: if hidden_alpha { 7 } else { 15 },
            swizzle: legacy_swizzle.unwrap_or(Swizzle::IDENTITY),
        };
        self.blit(&source, &target, srcf, dstf, false, None);
        Ok(())
    }

    fn copy_aspect_view(&mut self, temps: &mut Temps, img: &Image, aspect: TextureAspect) -> gpu::TextureViewId {
        self.temp_view_of(
            temps,
            img.texture,
            &TextureViewDesc {
                format: None,
                dimension: Some(ViewDimension::D2),
                aspect,
                base_mip_level: img.level,
                mip_level_count: Some(1),
                base_array_layer: img.layer,
                array_layer_count: Some(1),
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{ctx, tex2d};
    use crate::enums::*;
    use crate::textures::TexRef;

    /// Copies into compressed textures are INVALID_OPERATION (GL 4.6 section 8.6); the level is left as it was.
    #[test]
    fn copies_into_compressed_formats_are_rejected() {
        let (mut c, _) = ctx();
        let src = tex2d(&mut c, GL_RGBA8, 8, 8);
        let f = c.gen_framebuffers(1).unwrap()[0];
        c.bind_framebuffer(GL_READ_FRAMEBUFFER, f).unwrap();
        c.framebuffer_texture_target(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src, 0, Some(0), crate::framebuffers::TexAttach::Tex2D, "t").unwrap();
        let t = c.gen_textures(1).unwrap()[0];
        c.bind_texture(GL_TEXTURE_2D, t).unwrap();
        for fmt in [GL_COMPRESSED_RGBA8_ETC2_EAC, GL_COMPRESSED_RGB8_ETC2] {
            assert_eq!(c.copy_tex_image(2, GL_TEXTURE_2D, 0, fmt, 0, 0, 4, 4, 0).unwrap_err().code, GL_INVALID_OPERATION);
        }
        assert!(c.share.lock().textures.get(t).unwrap().level_info(0).is_none(), "nothing was specified");
        // Into a compressed texture.
        c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_COMPRESSED_RGBA8_ETC2_EAC, 8, 8, 1).unwrap();
        assert_eq!(c.copy_tex_sub_image(2, GL_TEXTURE_2D, 0, 0, 0, 0, 0, 0, 4, 4).unwrap_err().code, GL_INVALID_OPERATION);
        assert_eq!(c.copy_texture_sub_image(2, t, 0, 0, 0, 0, 0, 0, 4, 4).unwrap_err().code, GL_INVALID_OPERATION);
    }
}
