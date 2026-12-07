//! Mipmap generation (`generateMipmaps`, `generateDepthMipmaps`, `generate3DMipmaps`).

use gpu::{
    BindGroupEntry, BindingResource, ColorAttachment, ColorTargetState, Extent3d, LoadOp, MultisampleState,
    PrimitiveState, ProgrammableStage, RenderPassDesc, RenderPipelineDesc, RenderPipelineId, TextureAspect, TextureFormat,
    TextureId, TextureViewDesc, ViewDimension,
};

use super::blit::{BlitSource, BlitTarget, Geometry};
use super::{view2d, LayoutKey, ModuleKey, PipelineKey, SampleKind};
use crate::Context;

/// Size of mip `level` of a `size` base level (at least 1).
fn level_size(size: u32, level: u32) -> u32 {
    (size >> level.min(31)).max(1)
}

impl Context {
    /// Generates mip levels `base_level + 1 .. base_level + levels` of `layers` layers (from `first_layer`) by
    /// successive downsampling (bilinear for float formats, nearest otherwise). `extent` is the size of level 0 of
    /// the texture. RGB9_E5 levels are rendered into an RGBA16F stand-in and packed.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_mipmaps(
        &mut self,
        texture: TextureId,
        format: TextureFormat,
        extent: (u32, u32),
        base_level: u32,
        levels: u32,
        layers: u32,
        kind: SampleKind,
        first_layer: u32,
    ) {
        let linear = matches!(kind, SampleKind::Float | SampleKind::Unfilterable);
        self.op_begin();
        for layer in first_layer..first_layer + layers {
            for level in base_level + 1..base_level + levels {
                let (sw, sh) = (level_size(extent.0, level - 1), level_size(extent.1, level - 1));
                let (dw, dh) = (level_size(extent.0, level), level_size(extent.1, level));
                // A level held in tiles (a texture larger than the device's): each tile makes its part of the next level.
                if let Some(tiles) = self.level_tiles(texture, level - 1, layer) {
                    for (piece, local_level, local_layer, x0, y0, w, h) in tiles {
                        let view = self.temp_view(piece, &view2d(Some(format), local_level, local_layer, TextureAspect::All));
                        let src = BlitSource::new(view, kind, w, h);
                        let (ox, oy) = (x0 / 2, y0 / 2);
                        let (pw, ph) = (((x0 + w).div_ceil(2)).min(dw) - ox.min(dw), ((y0 + h).div_ceil(2)).min(dh) - oy.min(dh));
                        if pw == 0 || ph == 0 {
                            continue;
                        }
                        let srect = [0.0, 0.0, w as f32, h as f32];
                        if self.format_packed(format) {
                            let origin = gpu::Origin3d { x: ox, y: oy, z: layer };
                            self.render_into_rgb9e5(format, texture, level, origin, pw, ph, |c, t| c.blit(&src, t, srect, [0.0, 0.0, pw as f32, ph as f32], true, None));
                            continue;
                        }
                        let dst = self.temp_view(texture, &view2d(Some(format), level, layer, TextureAspect::All));
                        self.blit(&src, &BlitTarget::color(dst, format, dw, dh), srect, [ox as f32, oy as f32, (ox + pw) as f32, (oy + ph) as f32], linear, None);
                    }
                    continue;
                }
                let view = self.temp_view(texture, &view2d(Some(format), level - 1, layer, TextureAspect::All));
                let src = BlitSource::new(view, kind, sw, sh);
                let (srect, drect) = ([0.0, 0.0, sw as f32, sh as f32], [0.0, 0.0, dw as f32, dh as f32]);
                if self.format_packed(format) {
                    let origin = gpu::Origin3d { x: 0, y: 0, z: layer };
                    self.render_into_rgb9e5(format, texture, level, origin, dw, dh, |c, t| c.blit(&src, t, srect, drect, true, None));
                    continue;
                }
                let dst = self.temp_view(texture, &view2d(Some(format), level, layer, TextureAspect::All));
                self.blit(&src, &BlitTarget::color(dst, format, dw, dh), srect, drect, linear, None);
            }
        }
        self.op_end();
    }

    /// Mipmaps of a depth (or depth / stencil) texture: bilinear downsampling of the depth aspect written with
    /// `frag_depth` (the stencil aspect of the new levels is left alone).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_depth_mipmaps(
        &mut self,
        texture: TextureId,
        format: TextureFormat,
        extent: (u32, u32),
        base_level: u32,
        levels: u32,
        layers: u32,
        first_layer: u32,
    ) {
        self.op_begin();
        let aspect = if format.has_stencil() { TextureAspect::DepthOnly } else { TextureAspect::All };
        for layer in first_layer..first_layer + layers {
            for level in base_level + 1..base_level + levels {
                let (sw, sh) = (level_size(extent.0, level - 1), level_size(extent.1, level - 1));
                let (dw, dh) = (level_size(extent.0, level), level_size(extent.1, level));
                if let Some(tiles) = self.level_tiles(texture, level - 1, layer) {
                    let dv = self.temp_view(texture, &view2d(None, level, layer, TextureAspect::All));
                    for (piece, local_level, local_layer, x0, y0, w, h) in tiles {
                        let sv = self.temp_view(piece, &view2d(None, local_level, local_layer, aspect));
                        let (ox, oy) = (x0 / 2, y0 / 2);
                        let (pw, ph) = (((x0 + w).div_ceil(2)).min(dw) - ox.min(dw), ((y0 + h).div_ceil(2)).min(dh) - oy.min(dh));
                        if pw == 0 || ph == 0 {
                            continue;
                        }
                        self.blit(
                            &BlitSource::new(sv, SampleKind::Depth, w, h),
                            &BlitTarget::depth(dv, format, dw, dh),
                            [0.0, 0.0, w as f32, h as f32],
                            [ox as f32, oy as f32, (ox + pw) as f32, (oy + ph) as f32],
                            true,
                            None,
                        );
                    }
                    continue;
                }
                let sv = self.temp_view(texture, &view2d(None, level - 1, layer, aspect));
                let dv = self.temp_view(texture, &view2d(None, level, layer, TextureAspect::All));
                self.blit(
                    &BlitSource::new(sv, SampleKind::Depth, sw, sh),
                    &BlitTarget::depth(dv, format, dw, dh),
                    [0.0, 0.0, sw as f32, sh as f32],
                    [0.0, 0.0, dw as f32, dh as f32],
                    true,
                    None,
                );
            }
        }
        self.op_end();
    }

    fn mip3d_pipeline(&mut self, format: TextureFormat) -> RenderPipelineId {
        let pkey = PipelineKey::Mip3d { format };
        if let Some(&p) = self.passes.render.get(&pkey) {
            return p;
        }
        let adapter = self.adapter.clone();
        let module = self.passes.module(adapter.as_ref(), &ModuleKey::Mip3d);
        let (_, layout) = self.passes.layout(adapter.as_ref(), LayoutKey::Mip3d);
        let stage = |entry: &str| ProgrammableStage { module, entry_point: entry.into() };
        let p = adapter.create_render_pipeline(&RenderPipelineDesc {
            label: "Twilight mip3d".into(),
            layout,
            vertex: stage("vs"),
            vertex_buffers: Vec::new(),
            fragment: Some(stage("fs")),
            targets: vec![Some(ColorTargetState { format, blend: None, write_mask: 0xF })],
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
        });
        self.passes.render.insert(pkey, p);
        p
    }

    /// Mipmaps of a 3D texture: every texel of level l is the average of the (up to) 2x2x2 texels of level l - 1
    /// it covers (a box filter, like the linear filtering of even-sized levels). `extent` is the size of level 0.
    /// RGB9_E5 slices are rendered into an RGBA16F stand-in and packed.
    pub fn generate_3d_mipmaps(&mut self, texture: TextureId, format: TextureFormat, extent: Extent3d, base_level: u32, levels: u32) {
        self.op_begin();
        let e5 = self.format_packed(format);
        let target_format = if e5 { TextureFormat::Rgba16Float } else { format };
        let pipeline = self.mip3d_pipeline(target_format);
        let adapter = self.adapter.clone();
        let (bgl, _) = self.passes.layout(adapter.as_ref(), LayoutKey::Mip3d);
        for level in base_level + 1..base_level + levels {
            let (dw, dh, dd) = (
                level_size(extent.width, level),
                level_size(extent.height, level),
                level_size(extent.depth_or_array_layers, level),
            );
            let desc3d = |level, format| TextureViewDesc {
                format: Some(format),
                dimension: Some(ViewDimension::D3),
                aspect: TextureAspect::All,
                base_mip_level: level,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: None,
            };
            let src = self.temp_view(texture, &desc3d(level - 1, format));
            let dst = (!e5).then(|| self.temp_view(texture, &desc3d(level, format)));
            for z in 0..dd {
                let rect = [0.0, 0.0, dw as f32, dh as f32];
                let g = Geometry::new(rect, rect, dw, dh).expect("non-empty level");
                let mut u = g.uniform(1, 1);
                // extra.x: the slice; the shader reads the source size itself.
                u[48..52].copy_from_slice(&(z as f32).to_le_bytes());
                let draw = |c: &mut Context, view, slice: Option<u32>| {
                    let ub = c.stage_uniform(&u);
                    let group = c.temp_bind_group(
                        bgl,
                        vec![
                            BindGroupEntry { binding: 0, resource: ub },
                            BindGroupEntry { binding: 1, resource: BindingResource::TextureView(src) },
                        ],
                    );
                    c.stream.begin_render_pass(RenderPassDesc {
                        color: vec![Some(ColorAttachment {
                            view,
                            resolve_target: None,
                            depth_slice: slice,
                            load: LoadOp::Load,
                            store: true,
                        })],
                        depth_stencil: None,
                        occlusion_query_set: None,
                    });
                    c.draw_fullscreen(pipeline, group, &g, [0, 0, dw, dh]);
                };
                match dst {
                    Some(view) => draw(self, view, Some(z)),
                    None => {
                        let origin = gpu::Origin3d { x: 0, y: 0, z };
                        self.render_into_rgb9e5(format, texture, level, origin, dw, dh, |c, t| draw(c, t.view, None));
                    }
                }
            }
        }
        self.op_end();
    }
}

impl Context {
    /// The tiles of level `level` of layer `layer` of a texture held in pieces, when that level is in more than one: (piece texture, its level, its layer,
    /// where the tile starts, its size).
    #[allow(clippy::type_complexity)]
    pub(crate) fn level_tiles(&self, texture: TextureId, level: u32, layer: u32) -> Option<Vec<(TextureId, u32, u32, u32, u32, u32, u32)>> {
        let pieces = self.adapter.texture_pieces(texture)?;
        let tiles: Vec<_> = pieces
            .iter()
            .filter(|p| level >= p.level0 && level < p.level0 + p.levels && layer >= p.layer0 && layer < p.layer0 + p.layers)
            .map(|p| {
                let s = level - p.level0;
                (p.texture, s, layer - p.layer0, p.x0 >> s, p.y0 >> s, (p.width >> s).max(1), (p.height >> s).max(1))
            })
            .collect();
        (tiles.len() > 1).then_some(tiles)
    }
}
