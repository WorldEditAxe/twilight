//! Draws and clears to a target the device cannot draw to in one pass: level 0 of a texture larger than the device's (`gpu::TexturePiece` tiles), or a
//! viewport larger than the device's. The pass runs once for each part of the target, on the part's own attachments, with the vertex stage mapping the
//! viewport to the part (header g) and gl_FragCoord moved back (header h).

use gpu::{TextureViewDesc, ViewDimension};

use super::types::DrawOpts;
use crate::framebuffers::clear::ClearOps;
use crate::framebuffers::DrawTargets;
use crate::types::GLenum;
use crate::{Context, GlResult};

/// A part of the target: where it starts and its size, in the target's window coordinates, and the target's size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tile {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub full_w: u32,
    pub full_h: u32,
}

impl Context {
    /// Whether a pass may need parts: textures are held in pieces (the device's sizes are below OpenGL's), or the viewport is larger
    /// than the device's.
    pub(crate) fn tiles_possible(&self) -> bool {
        if self.texture_pieces_possible() {
            return true;
        }
        let side = self.adapter.device_limits().max_texture_dimension_2d;
        let [_, _, vw, vh] = self.state.viewport;
        (vw.max(0.0) as u64) > side || (vh.max(0.0) as u64) > side
    }

    /// Whether textures may be held in pieces: the device's sizes are below OpenGL's.
    pub(crate) fn texture_pieces_possible(&self) -> bool {
        let (d, l) = (self.adapter.device_limits(), self.adapter.limits());
        d.max_texture_dimension_1d < l.max_texture_dimension_1d
            || d.max_texture_dimension_2d < l.max_texture_dimension_2d
            || d.max_texture_dimension_3d < l.max_texture_dimension_3d
            || d.max_texture_array_layers < l.max_texture_array_layers
    }

    /// The parts of the draw's targets, when they need some: `None` for a target the device draws to in one pass.
    pub(crate) fn target_tiles(&self, t: &DrawTargets) -> Option<Vec<Tile>> {
        let side = self.adapter.device_limits().max_texture_dimension_2d.min(u64::from(u32::MAX)) as u32;
        let attached = t.colors.iter().flatten().map(|c| (c.texture, c.level, c.layer)).chain(t.depth.iter().map(|d| (d.texture, d.level, d.layer)));
        for (texture, level, layer) in attached {
            if level != 0 {
                continue;
            }
            let Some(pieces) = self.adapter.texture_pieces(texture) else { continue };
            let tiles: Vec<Tile> = pieces
                .iter()
                .filter(|p| p.level0 == 0 && layer >= p.layer0 && layer < p.layer0 + p.layers)
                .map(|p| Tile { x: p.x0, y: p.y0, w: p.width, h: p.height, full_w: t.width, full_h: t.height })
                .collect();
            if tiles.len() > 1 {
                return Some(tiles);
            }
        }
        // (A viewport the device does not have, on a target it has: one part, the whole target.)
        let [_, _, vw, vh] = self.state.viewport;
        if vw as u32 > side || vh as u32 > side {
            return Some(vec![Tile { x: 0, y: 0, w: t.width, h: t.height, full_w: t.width, full_h: t.height }]);
        }
        None
    }

    /// `t` on the part `tile`: the attachments that are tiles are views of the tile.
    pub(crate) fn tile_targets(&mut self, t: &DrawTargets, tile: Tile) -> DrawTargets {
        let mut out = t.clone();
        out.key = format!("{}|tile{},{}", t.key, tile.x, tile.y);
        out.width = tile.w;
        out.height = tile.h;
        // (The view of a part has the format of the target's view: an sRGB texture drawn without sRGB encoding is viewed as its linear format.)
        let part = |ctx: &mut Context, texture: gpu::TextureId, layer: u32, format: Option<gpu::TextureFormat>| -> Option<(gpu::TextureId, gpu::TextureViewId, u32)> {
            let p = ctx.adapter.texture_pieces(texture)?.into_iter().find(|p| p.level0 == 0 && p.x0 == tile.x && p.y0 == tile.y && layer >= p.layer0 && layer < p.layer0 + p.layers)?;
            let local = layer - p.layer0;
            let view = ctx.raw_view(p.texture, TextureViewDesc { format, dimension: Some(ViewDimension::D2), base_mip_level: 0, mip_level_count: Some(1), base_array_layer: local, array_layer_count: Some(1), ..TextureViewDesc::default() });
            Some((p.texture, view, local))
        };
        for c in out.colors.iter_mut().flatten() {
            if c.level == 0 {
                if let Some((texture, view, layer)) = part(self, c.texture, c.layer, Some(c.format)) {
                    (c.texture, c.view, c.layer) = (texture, view, layer);
                }
            }
            (c.width, c.height) = (tile.w, tile.h);
        }
        if let Some(d) = out.depth.as_mut() {
            if d.level == 0 {
                if let Some((texture, view, layer)) = part(self, d.texture, d.layer, None) {
                    (d.texture, d.view, d.layer) = (texture, view, layer);
                }
            }
            (d.width, d.height) = (tile.w, tile.h);
        }
        out
    }

    /// A draw on the parts of its target, when it has some (`None`: the draw is for the caller).
    pub(crate) fn draw_tiled(&mut self, func: &str, mode: GLenum, opts: &DrawOpts) -> Option<GlResult<()>> {
        if self.draw.tile.is_some() || self.draw.logic_op_redirect.is_some() || self.draw.early_tests_redirect.is_some() {
            return None;
        }
        // (A device with OpenGL's sizes, and a viewport it has: nothing to split, without working out the targets.)
        if !self.tiles_possible() {
            return None;
        }
        let t = self.draw_render_targets().ok()?;
        let tiles = self.target_tiles(&t)?;
        let mut r = Ok(());
        for tile in tiles {
            self.end_pass();
            let tt = self.tile_targets(&t, tile);
            self.draw.tile = Some(tile);
            self.draw.tile_redirect = Some(tt);
            r = self.draw(func, mode, opts.clone());
            self.end_pass();
            self.draw.tile = None;
            self.draw.tile_redirect = None;
            if r.is_err() {
                break;
            }
        }
        Some(r)
    }

    /// A clear of the parts of its target, when it has some (`false`: the clear is for the caller).
    pub(crate) fn clear_tiled(&mut self, t: &DrawTargets, ops: &ClearOps) -> bool {
        if self.draw.tile.is_some() || !self.tiles_possible() {
            return false;
        }
        let Some(tiles) = self.target_tiles(t) else { return false };
        let (scissor_on, scissor) = (self.state.enabled(crate::enums::GL_SCISSOR_TEST) == Some(true), self.state.scissor);
        for tile in tiles {
            self.end_pass();
            let tt = self.tile_targets(t, tile);
            // (The scissor box in the part's own coordinates; without one, the whole part.)
            let [sx, sy, sw, sh] = if scissor_on { scissor } else { [0, 0, t.width as i32, t.height as i32] };
            self.state.set_cap(crate::enums::GL_SCISSOR_TEST, true);
            self.state.scissor = [sx - tile.x as i32, sy - tile.y as i32, sw, sh];
            self.draw.tile = Some(tile);
            self.clear_targets(&tt, ops);
            self.end_pass();
            self.draw.tile = None;
        }
        self.state.set_cap(crate::enums::GL_SCISSOR_TEST, scissor_on);
        self.state.scissor = scissor;
        true
    }
}
