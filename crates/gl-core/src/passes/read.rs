//! Depth and stencil readback staging (the shader paths of `stageRegion` in `framebuffers/read-pixels.ts`).

use gpu::{
    texture_usage, Extent3d, Origin3d, ReadSource, Resource, TextureAspect, TextureDesc, TextureDimension, TextureFormat,
    TextureId,
};

use super::blit::{BlitSource, BlitTarget, MsBlit};
use super::{view2d, SampleKind, SrcMs};
use crate::Context;

/// How the texels of a staged depth / stencil read are encoded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StagedTexels {
    /// `f32` depth values (the shader path of every depth format, and plain copies of depth32float).
    F32,
    /// Raw `depth16unorm` values.
    U16,
    /// Stencil bytes.
    U8,
}

/// A depth / stencil region staged for `Context::read_now`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StagedRead {
    /// What to read back (rows padded to 256 bytes, see [`ReadSource::layout`]).
    pub source: ReadSource,
    /// The encoding of the texels.
    pub texels: StagedTexels,
    /// The temporary texture `source` reads, if the region went through a shader: release it with
    /// [`Context::release_staged_read`] once the read is done (the readback copies it in a submission of its
    /// own, so it must outlive the commands recorded here).
    pub temp: Option<TextureId>,
}

impl Context {
    fn staging_target(&mut self, format: TextureFormat, w: u32, h: u32) -> TextureId {
        self.adapter.create_texture(&TextureDesc {
            label: "Twilight read staging",
            size: Extent3d::d2(w, h),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC,
            view_formats: Vec::new(),
        })
    }

    /// Stages the depth of the region `(x, y, w, h)` of level `level`, layer `layer` of `src` (level size
    /// `level_size`) for a readback. WebGPU copies of depth / stencil aspects must cover whole subresources and
    /// depth24plus has no copyable depth aspect, so a partial region or such a format is first rendered into an
    /// r32float texture (`StagedTexels::F32`; a depth24 value keeps its 24-bit precision as a float32). Otherwise
    /// the result reads the texture directly (depth16unorm: `U16`, depth32float: `F32`). `src` needs
    /// `TEXTURE_BINDING` for the shader path.
    #[allow(clippy::too_many_arguments)]
    pub fn read_depth(&mut self, src: TextureId, format: TextureFormat, level: u32, layer: u32, region: (u32, u32, u32, u32), level_size: (u32, u32)) -> StagedRead {
        self.read_depth_ms(src, format, level, layer, region, level_size, 1)
    }

    /// [`Context::read_depth`] of a texture of `samples` samples: a multisampled one is read through the shader, which
    /// loads sample 0 (copies of multisampled textures are not allowed; the TS engine reads sample 0 too).
    #[allow(clippy::too_many_arguments)]
    pub fn read_depth_ms(
        &mut self,
        src: TextureId,
        format: TextureFormat,
        level: u32,
        layer: u32,
        (x, y, w, h): (u32, u32, u32, u32),
        level_size: (u32, u32),
        samples: u32,
    ) -> StagedRead {
        let aspect = if format.has_stencil() { TextureAspect::DepthOnly } else { TextureAspect::All };
        let partial = (x, y, w, h) != (0, 0, level_size.0, level_size.1);
        if let (false, false, Some(bytes_per_texel)) = (partial, samples > 1, format.aspect_copy_bytes(aspect)) {
            return StagedRead {
                source: ReadSource::Texture {
                    texture: src,
                    mip_level: level,
                    origin: Origin3d { x: 0, y: 0, z: layer },
                    size: Extent3d::d2(w, h),
                    aspect,
                    bytes_per_texel,
                },
                texels: if format == TextureFormat::Depth16Unorm { StagedTexels::U16 } else { StagedTexels::F32 },
                temp: None,
            };
        }
        self.stage_through_shader(src, level, layer, aspect, SampleKind::Depth, TextureFormat::R32Float, (x, y, w, h), level_size, StagedTexels::F32, samples)
    }

    /// Stages the stencil of a region like [`Context::read_depth`]: a whole-level read copies the stencil aspect
    /// (`TextureAspect::StencilOnly`) directly, a partial one goes through an r8uint texture.
    pub fn read_stencil(&mut self, src: TextureId, format: TextureFormat, level: u32, layer: u32, region: (u32, u32, u32, u32), level_size: (u32, u32)) -> StagedRead {
        self.read_stencil_ms(src, format, level, layer, region, level_size, 1)
    }

    /// [`Context::read_stencil`] of a texture of `samples` samples (sample 0, through the shader).
    #[allow(clippy::too_many_arguments)]
    pub fn read_stencil_ms(
        &mut self,
        src: TextureId,
        format: TextureFormat,
        level: u32,
        layer: u32,
        (x, y, w, h): (u32, u32, u32, u32),
        level_size: (u32, u32),
        samples: u32,
    ) -> StagedRead {
        let partial = (x, y, w, h) != (0, 0, level_size.0, level_size.1);
        if !partial && samples <= 1 && format.aspect_copy_bytes(TextureAspect::StencilOnly).is_some() {
            return StagedRead {
                source: ReadSource::Texture {
                    texture: src,
                    mip_level: level,
                    origin: Origin3d { x: 0, y: 0, z: layer },
                    size: Extent3d::d2(w, h),
                    aspect: TextureAspect::StencilOnly,
                    bytes_per_texel: 1,
                },
                texels: StagedTexels::U8,
                temp: None,
            };
        }
        self.stage_through_shader(src, level, layer, TextureAspect::StencilOnly, SampleKind::Uint, TextureFormat::R8Uint, (x, y, w, h), level_size, StagedTexels::U8, samples)
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_through_shader(
        &mut self,
        src: TextureId,
        level: u32,
        layer: u32,
        aspect: TextureAspect,
        kind: SampleKind,
        staging_format: TextureFormat,
        (x, y, w, h): (u32, u32, u32, u32),
        level_size: (u32, u32),
        texels: StagedTexels,
        samples: u32,
    ) -> StagedRead {
        let tmp = self.staging_target(staging_format, w, h);
        self.op_begin();
        // A level held in tiles (a texture larger than the device's), or a staging texture that is: each tile of the source drawn
        // into each piece of the staging texture it overlaps.
        let src_tiles = self.level_tiles(src, level, layer);
        let dst_tiles = self.level_tiles(tmp, 0, 0);
        if samples <= 1 && (src_tiles.is_some() || dst_tiles.is_some()) {
            let whole = |t: TextureId, l: u32, z: u32, sz: (u32, u32)| vec![(t, l, z, 0u32, 0u32, sz.0, sz.1)];
            let srcs = src_tiles.unwrap_or_else(|| whole(src, level, layer, level_size));
            let dsts = dst_tiles.unwrap_or_else(|| whole(tmp, 0, 0, (w, h)));
            for &(dt, dl, dz, dx0, dy0, dw, dh) in &dsts {
                let dv = self.temp_view(dt, &view2d(None, dl, dz, TextureAspect::All));
                for &(st, sl, sz, sx0, sy0, sw, sh) in &srcs {
                    // The texels of the region in both: source coordinates x .. x + w map to staging coordinates 0 .. w.
                    let x0 = (x + dx0).max(sx0).max(x);
                    let y0 = (y + dy0).max(sy0).max(y);
                    let x1 = (x + dx0 + dw).min(sx0 + sw).min(x + w);
                    let y1 = (y + dy0 + dh).min(sy0 + sh).min(y + h);
                    if x1 <= x0 || y1 <= y0 {
                        continue;
                    }
                    let sv = self.temp_view(st, &view2d(None, sl, sz, aspect));
                    self.blit_ms(
                        &BlitSource::new(sv, kind, sw, sh),
                        MsBlit::default(),
                        &BlitTarget::color(dv, staging_format, dw, dh),
                        [(x0 - sx0) as f32, (y0 - sy0) as f32, (x1 - sx0) as f32, (y1 - sy0) as f32],
                        [(x0 - x - dx0) as f32, (y0 - y - dy0) as f32, (x1 - x - dx0) as f32, (y1 - y - dy0) as f32],
                        false,
                        None,
                    );
                }
            }
            self.op_end();
            return StagedRead {
                source: ReadSource::Texture {
                    texture: tmp,
                    mip_level: 0,
                    origin: Origin3d::default(),
                    size: Extent3d::d2(w, h),
                    aspect: TextureAspect::All,
                    bytes_per_texel: staging_format.bytes_per_texel(),
                },
                texels,
                temp: Some(tmp),
            };
        }
        let sv = self.temp_view(src, &view2d(None, level, layer, aspect));
        let dv = self.temp_view(tmp, &view2d(None, 0, 0, TextureAspect::All));
        let ms = if samples > 1 { MsBlit { src: SrcMs::Native, samples, ..MsBlit::default() } } else { MsBlit::default() };
        self.blit_ms(
            &BlitSource::new(sv, kind, level_size.0, level_size.1),
            ms,
            &BlitTarget::color(dv, staging_format, w, h),
            [x as f32, y as f32, (x + w) as f32, (y + h) as f32],
            [0.0, 0.0, w as f32, h as f32],
            false,
            None,
        );
        self.op_end();
        StagedRead {
            source: ReadSource::Texture {
                texture: tmp,
                mip_level: 0,
                origin: Origin3d::default(),
                size: Extent3d::d2(w, h),
                aspect: TextureAspect::All,
                bytes_per_texel: staging_format.bytes_per_texel(),
            },
            texels,
            temp: Some(tmp),
        }
    }

    /// Releases the temporary texture of a staged read (after the read completed).
    pub fn release_staged_read(&mut self, read: &StagedRead) {
        if let Some(t) = read.temp {
            self.stream.release_after_submit(Resource::Texture(t));
        }
    }
}
