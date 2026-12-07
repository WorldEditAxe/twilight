//! Compatibility profile texture borders: images specified with a one-texel border have the border texels dropped
//! (as Mesa's gallium drivers do) and the interior stored; `GL_TEXTURE_BORDER` and the level sizes (which include
//! the border) report the image as specified. Port of `texImageBorder`, `borderStoreFor`, `hasBorderTexels` of
//! `src/gl/textures/border.ts` and `copyBorderTexels` of `src/gl/textures/copy-tex-image.ts`.
//!
//! The border texels themselves are kept in the texture's *border store* (`Texture::border_store`): a 2D array
//! texture holding `slices` 2D images per level (array layers, 3D slices with the two border images, cube faces)
//! that the sampler variant `borderTexelHelpers` reads for GL_CLAMP / CLAMP_TO_BORDER sampling (flag 1024 of the
//! sampler state records; `BindingKind::Bordertex`).

use std::collections::HashMap;

use gpu::{texture_usage, Command, Extent3d, Origin3d, Resource, TextureAspect, TextureCopy, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewId};

use super::object::Texture;
use super::upload::{pad_rows, padded_row_bytes};
use super::{cube_face_index, is_cube_face, PixelSrc, TexRef};
use crate::enums::*;
use crate::formats::convert_upload;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The stored border texels of a 1D / 2D / array / 3D / cube map texture (TS `GLTexture.borderStore`).
#[derive(Debug)]
pub(crate) struct BorderStore {
    pub texture: TextureId,
    pub format: TextureFormat,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    /// 2D images per level.
    pub slices: u32,
    /// Views of the layers from a base layer to the end, by base layer.
    pub views: HashMap<u32, TextureViewId>,
}

impl Texture {
    /// The format of the texture's border store: the texture's own, or for depth formats (which WebGPU cannot write by
    /// buffer copies or partial texture copies) R32Float holding the depth in R. Depth sampling (and the comparison of
    /// shadow samplers, GL 4.6 8.23) reads the border depth from it (`_w_bts`, `_w_btd`).
    pub(crate) fn border_store_format(&self) -> Option<TextureFormat> {
        self.format.map(|f| if f.depth { TextureFormat::R32Float } else { f.gpu })
    }

    /// Whether the texture's base level has stored border texels (TS `hasBorderTexels`).
    pub(crate) fn has_border_texels(&self) -> bool {
        self.border_store.as_ref().is_some_and(|s| Some(s.format) == self.border_store_format())
            && self.view_of.is_none()
            && self.level_info(self.params.base_level.max(0) as u32).is_some_and(|l| l.border != 0)
            && matches!(self.target, GL_TEXTURE_1D | GL_TEXTURE_2D | GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_3D | GL_TEXTURE_CUBE_MAP)
    }

    /// Releases the border store after the recorded work is submitted.
    pub(crate) fn release_border_store(&mut self, stream: &mut gpu::CommandStream) {
        if let Some(s) = self.border_store.take() {
            for (_, v) in s.views {
                stream.release_after_submit(Resource::TextureView(v));
            }
            stream.release_after_submit(Resource::Texture(s.texture));
        }
    }
}

impl Context {
    /// `glTexImage{1,2,3}D` with `border == 1` in the compatibility profile (TS `texImageBorder`). `dims` 1, 2, 3;
    /// `width` etc. include the border.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tex_image_border(
        &mut self,
        dims: u32,
        target: GLenum,
        level: i32,
        internalformat: GLenum,
        width: i32,
        height: i32,
        depth: i32,
        format: GLenum,
        type_: GLenum,
        src: PixelSrc<'_>,
    ) -> GlResult<()> {
        let cmd = ["", "glTexImage1D", "glTexImage2D", "glTexImage3D"][dims as usize];
        if matches!(target, GL_TEXTURE_RECTANGLE | GL_PROXY_TEXTURE_RECTANGLE) {
            return Err(GlError::invalid_value(format!("{cmd}: rectangle textures have no border")));
        }
        let has1 = dims >= 2 && target != GL_TEXTURE_1D_ARRAY;
        let has2 = dims == 3 && target != GL_TEXTURE_2D_ARRAY && target != GL_TEXTURE_CUBE_MAP_ARRAY;
        let (w, h, d) = (width - 2, if has1 { height - 2 } else { height }, if has2 { depth - 2 } else { depth });
        if w < 0 || h < 0 || d < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: size smaller than the border")));
        }
        let saved = self.state.unpack;
        {
            let u = &mut self.state.unpack;
            u.row_length = if saved.row_length != 0 { saved.row_length } else { width };
            u.image_height = if saved.image_height != 0 { saved.image_height } else { height };
            u.skip_pixels = saved.skip_pixels + 1;
            u.skip_rows = saved.skip_rows + i32::from(has1);
            u.skip_images = saved.skip_images + i32::from(has2);
        }
        let r = self.tex_image_impl(dims, target, level, internalformat, w, h, d, 0, format, type_, src);
        self.state.unpack = saved;
        r?;
        let level_u = level.max(0) as u32;
        let (face, tt) = if is_cube_face(target) { (Some(cube_face_index(target)), GL_TEXTURE_CUBE_MAP) } else { (None, target) };
        // The level (and cube face) specified: it carries the border.
        let ok = self.with_texture(TexRef::Bound(tt), cmd, |_, tex| {
            if let Some(f) = face {
                if let Some(fi) = tex.cube_faces.get_mut(&(level_u * 6 + f)) {
                    if fi.width == w as u32 {
                        fi.border = 1;
                    }
                }
            }
            match tex.level_info_mut(level_u) {
                Some(li) if li.width == w as u32 => {
                    li.border = 1;
                    Ok(true)
                }
                _ => Ok(false),
            }
        })?;
        if !ok {
            return Ok(());
        }
        // Keep the border texels for GL_CLAMP / CLAMP_TO_BORDER sampling: the store holds `slices` 2D images per level.
        let kind = match target {
            GL_TEXTURE_1D | GL_TEXTURE_2D => Some(Kind::Plain),
            GL_TEXTURE_1D_ARRAY => Some(Kind::A1),
            GL_TEXTURE_2D_ARRAY => Some(Kind::A2),
            GL_TEXTURE_3D => Some(Kind::ThreeD),
            t if is_cube_face(t) => Some(Kind::Cube),
            _ => None,
        };
        let Some(kind) = kind else { return Ok(()) };
        let (info, tex_h, tex_d, tex_levels, tex_ok) = self.with_texture(TexRef::Bound(tt), cmd, |_, tex| Ok((tex.format, tex.height, tex.depth, tex.levels, tex.gpu.is_some())))?;
        // (Depth formats: the depth as R32Float, see `border_store_format`; stencil-only formats keep no border texels.)
        let Some(info) = info.filter(|i| tex_ok && i.compressed.is_none() && (i.depth || (!i.stencil && i.copy_dst))) else { return Ok(()) };
        if w == 0 || h == 0 || d == 0 {
            return Ok(());
        }
        if self.unpack_gpu_only().is_some() || self.unpack_buffer_mapped() {
            return Ok(());
        }
        let need = self.unpack_image_size(width, height, depth, format, type_, dims);
        let Some(data) = self.unpack_bytes(src, need, type_, cmd)? else { return Ok(()) };
        // Rows x images of the whole specified image (with its border).
        let rows = if kind == Kind::A1 || dims == 1 { 1 } else { height as u32 };
        let images = if kind == Kind::A1 { height as u32 } else if dims == 3 { depth as u32 } else { 1 };
        let mut store = saved;
        if dims != 3 {
            store.image_height = 0;
            store.skip_images = 0;
        }
        let Ok(texels) = convert_upload(&data, width as u32, if dims == 1 { 1 } else { height as u32 }, if dims == 3 { depth as u32 } else { 1 }, format, type_, &store, &info, false) else {
            return Ok(());
        };
        let slices = match kind {
            Kind::A1 => tex_h,
            Kind::A2 => tex_d,
            Kind::ThreeD => tex_d + 2,
            Kind::Cube => 6,
            Kind::Plain => 1,
        };
        let _ = tex_levels;
        let first = level_u * slices + if kind == Kind::Cube { cube_face_index(target) } else { 0 };
        // Depth: the converted texels are float depth (formats WebGPU cannot copy into) or 16-bit unorm (DEPTH_COMPONENT16).
        let (texels, bpt) = if info.depth {
            let n = (width as usize) * (rows as usize) * (images as usize);
            let d: Vec<f32> = if info.bytes_per_texel == 2 {
                texels.chunks_exact(2).take(n).map(|b| f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0).collect()
            } else {
                texels.chunks_exact(4).take(n).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
            };
            if d.len() != n {
                return Ok(());
            }
            (std::borrow::Cow::Owned(d.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()), 4)
        } else {
            (texels, info.bytes_per_texel)
        };
        let row_bytes = width as u32 * bpt;
        let padded = pad_rows(&texels, row_bytes, rows * images).into_owned();
        self.with_texture(TexRef::Bound(tt), cmd, |ctx, tex| {
            let Some(store_tex) = ctx.border_store_for(tex, level_u, w as u32, if kind == Kind::A1 { 1 } else { h as u32 }, slices) else { return Ok(()) };
            ctx.stream.upload_texture(
                &padded,
                padded_row_bytes(row_bytes),
                rows,
                TextureCopy { texture: store_tex, mip_level: 0, origin: Origin3d { x: 0, y: 0, z: first }, aspect: TextureAspect::All },
                Extent3d { width: width as u32, height: rows, depth_or_array_layers: images },
            );
            Ok(())
        })
    }

    /// The border store of a texture (see [`BorderStore`]), (re)allocated to hold `level` with an interior of w x h
    /// (layers of an older, smaller store are carried over) (TS `borderStoreFor`). The store's GPU texture.
    pub(crate) fn border_store_for(&mut self, tex: &mut Texture, level: u32, w: u32, h: u32, slices: u32) -> Option<TextureId> {
        let format = tex.border_store_format()?;
        let one_d = matches!(tex.target, GL_TEXTURE_1D | GL_TEXTURE_1D_ARRAY);
        // (A different slice count per level: the store starts over.)
        let old_ok = tex.border_store.as_ref().is_some_and(|o| o.format == format && o.slices == slices);
        let (ow, oh, ol) = tex.border_store.as_ref().filter(|_| old_ok).map_or((0, 0, 0), |o| (o.width, o.height, o.layers));
        let width = ow.max((w << level) + 2).max(tex.width + 2);
        let height = if one_d { 1 } else { oh.max((h << level) + 2).max(tex.height + 2) };
        let layers = ol.max((level + 1) * slices).max(tex.levels * slices);
        if old_ok {
            let o = tex.border_store.as_ref().expect("checked");
            if o.width == width && o.height == height && o.layers == layers {
                return Some(o.texture);
            }
        }
        let id = self.adapter.create_texture(&TextureDesc {
            label: "Twilight texture border texels",
            size: Extent3d { width, height, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST | texture_usage::COPY_SRC,
            view_formats: Vec::new(),
        });
        if old_ok {
            if let Some(o) = tex.border_store.as_ref() {
                self.end_pass();
                self.stream.command(Command::CopyTextureToTexture {
                    src: TextureCopy { texture: o.texture, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                    dst: TextureCopy { texture: id, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                    size: Extent3d { width: o.width, height: o.height, depth_or_array_layers: o.layers },
                });
            }
        }
        tex.release_border_store(&mut self.stream);
        tex.border_store = Some(BorderStore { texture: id, format, width, height, layers, slices, views: HashMap::new() });
        Some(id)
    }

    /// Keeps the border texels of a framebuffer copy with a border (`glCopyTexImage1D/2D`, see `tex_image_border`):
    /// the whole `width` x `height` region (with its border) is copied into the store. `tmp` holds it (a 2D texture of
    /// the level's format).
    pub(crate) fn copy_border_texels(&mut self, tex: &mut Texture, level: u32, tmp: TextureId, width: u32, height: u32) {
        let w = width - 2;
        let h = if tex.target == GL_TEXTURE_1D { 1 } else { height - 2 };
        let Some(store) = self.border_store_for(tex, level, w, h, 1) else { return };
        self.end_pass();
        self.stream.command(Command::CopyTextureToTexture {
            src: TextureCopy { texture: tmp, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
            dst: TextureCopy { texture: store, mip_level: 0, origin: Origin3d { x: 0, y: 0, z: level }, aspect: TextureAspect::All },
            size: Extent3d { width, height, depth_or_array_layers: 1 },
        });
        self.stream.release_after_submit(Resource::Texture(tmp));
    }

    /// Keeps the border texels of a depth framebuffer copy with a border (`glCopyTexImage1D/2D` of a depth format): the
    /// `width` x `height` depth values of the region (with its border, row-major from its first row) are written into
    /// the R32Float store (WebGPU cannot copy a depth texture into a color one).
    pub(crate) fn upload_border_depth(&mut self, tex: &mut Texture, level: u32, depth: &[f32], width: u32, height: u32) {
        if width < 2 || height == 0 || depth.len() != (width as usize) * (height as usize) {
            return;
        }
        let w = width - 2;
        let h = if tex.target == GL_TEXTURE_1D { 1 } else { height - 2 };
        let Some(store) = self.border_store_for(tex, level, w, h, 1) else { return };
        let bytes: Vec<u8> = depth.iter().flat_map(|v| v.to_le_bytes()).collect();
        let row_bytes = width * 4;
        let padded = pad_rows(&bytes, row_bytes, height).into_owned();
        self.stream.upload_texture(
            &padded,
            padded_row_bytes(row_bytes),
            height,
            TextureCopy { texture: store, mip_level: 0, origin: Origin3d { x: 0, y: 0, z: level }, aspect: TextureAspect::All },
            Extent3d { width, height, depth_or_array_layers: 1 },
        );
    }
}

/// The kinds of texture the border store holds (TS `kind`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Plain,
    A1,
    A2,
    ThreeD,
    Cube,
}
