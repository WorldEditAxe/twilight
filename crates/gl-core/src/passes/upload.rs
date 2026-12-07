//! Depth and stencil uploads for formats that cannot be written with a plain texel copy
//! (`uploadDepthViaShader`, `uploadStencilViaShader`).

use gpu::{
    texture_usage, Extent3d, Origin3d, Resource, TextureAspect, TextureCopy, TextureDesc,
    TextureDimension, TextureFormat, TextureId,
};

use super::blit::{BlitSource, BlitTarget};
use super::{f32_bytes, view2d, SampleKind};
use crate::Context;

/// Spreads `rows` rows of `row_bytes` bytes of `data` to rows padded to the copy alignment: (data, bytes per row).
fn pad_rows(data: &[u8], row_bytes: usize, rows: usize) -> (Vec<u8>, u32) {
    let bpr = row_bytes.next_multiple_of(256);
    let mut out = vec![0u8; bpr * rows];
    for (dst, src) in out.chunks_mut(bpr).zip(data.chunks(row_bytes)) {
        dst[..src.len()].copy_from_slice(src);
    }
    (out, bpr as u32)
}

impl Context {
    /// A single-use staging texture released once the operation's commands are submitted.
    fn staging_texture(&mut self, format: TextureFormat, size: Extent3d, usage: u32) -> TextureId {
        let t = self.adapter.create_texture(&TextureDesc {
            label: "Twilight upload staging",
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage,
            view_formats: Vec::new(),
        });
        self.passes.temps.push(Resource::Texture(t));
        t
    }

    /// Writes depth values into `size` = (width, height, layers) texels of level `level` of `dst` starting at
    /// `origin` (x, y) in layer `layer`, for depth formats that cannot be copy destinations (depth24plus*,
    /// depth32float*; also usable for partial writes of depth16unorm, whose copies must cover the whole level).
    /// `texels` holds `width * height * layers` values in `[0, 1]`, rows bottom to top. They are uploaded to a
    /// temporary r32float texture and blitted with depth writes; the stencil aspect is kept. `level_size` is the
    /// size of the level (the blit target).
    #[allow(clippy::too_many_arguments)]
    pub fn write_depth(
        &mut self,
        dst: TextureId,
        format: TextureFormat,
        level: u32,
        layer: u32,
        origin: (u32, u32),
        size: (u32, u32, u32),
        level_size: (u32, u32),
        texels: &[f32],
    ) {
        let (w, h, layers) = size;
        if w == 0 || h == 0 || layers == 0 {
            return;
        }
        debug_assert_eq!(texels.len(), (w * h * layers) as usize, "write_depth: wrong number of texels");
        self.op_begin();
        let staging = self.staging_texture(
            TextureFormat::R32Float,
            Extent3d { width: w, height: h, depth_or_array_layers: layers },
            texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST,
        );
        let (data, bpr) = pad_rows(&f32_bytes(texels), w as usize * 4, (h * layers) as usize);
        self.upload_staging(staging, &data, bpr, w, h, layers);
        for l in 0..layers {
            let dv = self.temp_view(dst, &view2d(None, level, layer + l, TextureAspect::All));
            let sv = self.temp_view(staging, &view2d(None, 0, l, TextureAspect::All));
            self.blit(
                &BlitSource::new(sv, SampleKind::Unfilterable, w, h),
                &BlitTarget::depth(dv, format, level_size.0, level_size.1),
                [0.0, 0.0, w as f32, h as f32],
                [origin.0 as f32, origin.1 as f32, (origin.0 + w) as f32, (origin.1 + h) as f32],
                false,
                None,
            );
        }
        self.op_end();
    }

    fn upload_staging(&mut self, staging: TextureId, data: &[u8], bpr: u32, w: u32, h: u32, layers: u32) {
        self.stream.upload_texture(
            data,
            bpr,
            h,
            TextureCopy { texture: staging, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
            Extent3d { width: w, height: h, depth_or_array_layers: layers },
        );
    }

    /// Writes stencil values (`width * height * layers` bytes, rows bottom to top) into the stencil aspect of
    /// `dst`, like [`Context::write_depth`]. A write covering a whole level takes the plain path: a texel copy
    /// with `TextureAspect::StencilOnly`, which WebGPU allows for the stencil aspect of every stencil format.
    /// A partial write (WebGPU copies into depth / stencil formats must cover the whole subresource) is uploaded to
    /// a temporary r8uint texture and written bit by bit with [`Context::blit_stencil`]; depth is kept.
    #[allow(clippy::too_many_arguments)]
    pub fn write_stencil(
        &mut self,
        dst: TextureId,
        format: TextureFormat,
        level: u32,
        layer: u32,
        origin: (u32, u32),
        size: (u32, u32, u32),
        level_size: (u32, u32),
        bytes: &[u8],
    ) {
        let (w, h, layers) = size;
        if w == 0 || h == 0 || layers == 0 {
            return;
        }
        debug_assert_eq!(bytes.len(), (w * h * layers) as usize, "write_stencil: wrong number of texels");
        let (data, bpr) = pad_rows(bytes, w as usize, (h * layers) as usize);
        let whole = origin == (0, 0) && (w, h) == level_size;
        if whole && format.aspect_copy_bytes(TextureAspect::StencilOnly).is_some() {
            self.stream.upload_texture(
                &data,
                bpr,
                h,
                TextureCopy {
                    texture: dst,
                    mip_level: level,
                    origin: Origin3d { x: 0, y: 0, z: layer },
                    aspect: TextureAspect::StencilOnly,
                },
                Extent3d { width: w, height: h, depth_or_array_layers: layers },
            );
            return;
        }
        self.op_begin();
        let staging = self.staging_texture(
            TextureFormat::R8Uint,
            Extent3d { width: w, height: h, depth_or_array_layers: layers },
            texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST,
        );
        self.upload_staging(staging, &data, bpr, w, h, layers);
        for l in 0..layers {
            let dv = self.temp_view(dst, &view2d(None, level, layer + l, TextureAspect::All));
            let sv = self.temp_view(staging, &view2d(None, 0, l, TextureAspect::All));
            self.blit_stencil(
                &BlitSource::new(sv, SampleKind::Uint, w, h),
                &BlitTarget::depth(dv, format, level_size.0, level_size.1),
                [0.0, 0.0, w as f32, h as f32],
                [origin.0 as f32, origin.1 as f32, (origin.0 + w) as f32, (origin.1 + h) as f32],
                None,
            );
        }
        self.op_end();
    }
}
