//! Textures larger than the device's: OpenGL 4.6 requires 16384 texels a side and 2048 array layers, which the smallest WebGPU adapter halves and
//! eighths. This adapter reports OpenGL's limits and holds such a texture as pieces the device has: groups of layers ("parts", a multiple of six layers so that
//! no cube is cut), and in a part wider or taller than the device's side, the level 0 as tiles and the levels from 1 as one texture (a side of 16384 is two of
//! 8192, whose level 1 fits). Copies, clears and readbacks of any region, and views that fall in one piece, go to the pieces; the engine reads the pieces of a
//! view that crosses them by itself ([`GraphicsAdapter::texture_pieces`]).

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use crate::adapter::*;
use crate::command::*;
use crate::desc::*;
use crate::features::*;
use crate::format::*;
use crate::handles::*;
use crate::limits::*;
use crate::pipeline::*;

/// One texture of a texture held in pieces: its layers `layer0..layer0 + layers` of the levels `level0..level0 + levels`, the texels from `(x0, y0)` of the
/// level `level0`, `width` by `height` there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TexturePiece {
    pub texture: TextureId,
    pub layer0: u32,
    pub layers: u32,
    pub level0: u32,
    pub levels: u32,
    pub x0: u32,
    pub y0: u32,
    pub width: u32,
    pub height: u32,
}

impl TexturePiece {
    /// The region `[x0, x1) x [y0, y1)` of the texture's level `level` this piece holds, if any.
    fn region(&self, level: u32) -> Option<(u32, u32, u32, u32)> {
        if level < self.level0 || level >= self.level0 + self.levels {
            return None;
        }
        let k = level - self.level0;
        let (x0, y0) = (self.x0 >> k, self.y0 >> k);
        let (w, h) = ((self.width >> k).max(1), (self.height >> k).max(1));
        Some((x0, y0, x0 + w, y0 + h))
    }
}

struct Large {
    desc: TextureDesc,
    pieces: Vec<TexturePiece>,
}

struct LargeTextures {
    inner: SharedAdapter,
    limits: Limits,
    side: u32,
    layers: u32,
    textures: Mutex<HashMap<TextureId, Large>>,
}

/// OpenGL's sides and layers on `inner`, with the textures past what it has held in pieces.
pub(crate) fn with_large_textures(inner: SharedAdapter) -> SharedAdapter {
    let l = inner.limits();
    let side = 1u32 << (63 - l.max_texture_dimension_2d.max(1).leading_zeros());
    let layers = (l.max_texture_array_layers as u32 / 6 * 6).max(1);
    if l.max_texture_dimension_2d >= 16384 && l.max_texture_array_layers >= 2048 {
        return inner;
    }
    let mut limits = l.clone();
    limits.max_texture_dimension_2d = limits.max_texture_dimension_2d.max(16384).min(u64::from(side) * 2);
    limits.max_texture_dimension_1d = limits.max_texture_dimension_1d.max(limits.max_texture_dimension_2d);
    limits.max_texture_array_layers = limits.max_texture_array_layers.max(2048);
    Arc::new(LargeTextures { inner, limits, side, layers, textures: Mutex::new(HashMap::new()) })
}

fn levels_of(w: u32, h: u32) -> u32 {
    32 - w.max(h).max(1).leading_zeros()
}

impl LargeTextures {
    fn tables(&self) -> std::sync::MutexGuard<'_, HashMap<TextureId, Large>> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn make(&self, d: &TextureDesc, layer0: u32, layers: u32, level0: u32, levels: u32, x0: u32, y0: u32, w: u32, h: u32) -> TexturePiece {
        let texture = self.inner.create_texture(&TextureDesc {
            label: d.label,
            size: Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: levels,
            ..d.clone()
        });
        TexturePiece { texture, layer0, layers, level0, levels, x0, y0, width: w, height: h }
    }

    /// The parts of `region` (level, x, y, z, w, h, d) of a large texture: for each, the piece, the place in it (level of the piece, origin) and the size, and
    /// where it starts in the region.
    fn split(large: &Large, level: u32, o: Origin3d, s: Extent3d) -> Vec<(TexturePiece, u32, Origin3d, Extent3d, (u32, u32, u32))> {
        let mut out = Vec::new();
        for p in &large.pieces {
            let Some((x0, y0, x1, y1)) = p.region(level) else { continue };
            let (ax, bx) = (o.x.max(x0), (o.x + s.width).min(x1));
            let (ay, by) = (o.y.max(y0), (o.y + s.height).min(y1));
            let (az, bz) = (o.z.max(p.layer0), (o.z + s.depth_or_array_layers).min(p.layer0 + p.layers));
            if ax >= bx || ay >= by || az >= bz {
                continue;
            }
            out.push((
                *p,
                level - p.level0,
                Origin3d { x: ax - x0, y: ay - y0, z: az - p.layer0 },
                Extent3d { width: bx - ax, height: by - ay, depth_or_array_layers: bz - az },
                (ax - o.x, ay - o.y, az - o.z),
            ));
        }
        out
    }

    fn buffer_at(b: BufferCopy, format: TextureFormat, aspect: TextureAspect, at: (u32, u32, u32)) -> BufferCopy {
        let (bw, bh) = format.block_dim();
        let block = u64::from(format.aspect_copy_bytes(aspect).unwrap_or(format.bytes_per_texel()));
        let offset = b.offset + u64::from(at.2) * u64::from(b.rows_per_image) * u64::from(b.bytes_per_row) + u64::from(at.1 / bh) * u64::from(b.bytes_per_row) + u64::from(at.0 / bw) * block;
        BufferCopy { offset, ..b }
    }

    fn rewrite(&self, t: &HashMap<TextureId, Large>, commands: Vec<Command>) -> Vec<Command> {
        let mut out = Vec::with_capacity(commands.len());
        for c in commands {
            match c {
                Command::CopyBufferToTexture { src, dst, size } if t.contains_key(&dst.texture) => {
                    let l = &t[&dst.texture];
                    for (p, lv, o, s, at) in Self::split(l, dst.mip_level, dst.origin, size) {
                        out.push(Command::CopyBufferToTexture { src: Self::buffer_at(src, l.desc.format, dst.aspect, at), dst: TextureCopy { texture: p.texture, mip_level: lv, origin: o, aspect: dst.aspect }, size: s });
                    }
                }
                Command::CopyTextureToBuffer { src, dst, size } if t.contains_key(&src.texture) => {
                    let l = &t[&src.texture];
                    for (p, lv, o, s, at) in Self::split(l, src.mip_level, src.origin, size) {
                        out.push(Command::CopyTextureToBuffer { src: TextureCopy { texture: p.texture, mip_level: lv, origin: o, aspect: src.aspect }, dst: Self::buffer_at(dst, l.desc.format, src.aspect, at), size: s });
                    }
                }
                Command::CopyTextureToTexture { src, dst, size } if t.contains_key(&src.texture) || t.contains_key(&dst.texture) => {
                    // The source's pieces, then the destination's of each.
                    let srcs: Vec<(TextureCopy, Extent3d, (u32, u32, u32))> = match t.get(&src.texture) {
                        Some(l) => Self::split(l, src.mip_level, src.origin, size)
                            .into_iter()
                            .map(|(p, lv, o, s, at)| (TextureCopy { texture: p.texture, mip_level: lv, origin: o, aspect: src.aspect }, s, at))
                            .collect(),
                        None => vec![(src, size, (0, 0, 0))],
                    };
                    for (s_copy, s_size, at) in srcs {
                        let d_origin = Origin3d { x: dst.origin.x + at.0, y: dst.origin.y + at.1, z: dst.origin.z + at.2 };
                        match t.get(&dst.texture) {
                            Some(l) => {
                                for (p, lv, o, s, at2) in Self::split(l, dst.mip_level, d_origin, s_size) {
                                    let so = Origin3d { x: s_copy.origin.x + at2.0, y: s_copy.origin.y + at2.1, z: s_copy.origin.z + at2.2 };
                                    out.push(Command::CopyTextureToTexture { src: TextureCopy { origin: so, ..s_copy }, dst: TextureCopy { texture: p.texture, mip_level: lv, origin: o, aspect: dst.aspect }, size: s });
                                }
                            }
                            None => out.push(Command::CopyTextureToTexture { src: s_copy, dst: TextureCopy { origin: d_origin, ..dst }, size: s_size }),
                        }
                    }
                }
                other => out.push(other),
            }
        }
        out
    }
}

impl GraphicsAdapter for LargeTextures {
    fn limits(&self) -> &Limits {
        &self.limits
    }
    fn features(&self) -> Features {
        self.inner.features()
    }
    fn info(&self) -> &AdapterInfo {
        self.inner.info()
    }
    fn stencil_is_split(&self) -> bool {
        self.inner.stencil_is_split()
    }
    fn device_limits(&self) -> &Limits {
        self.inner.device_limits()
    }
    fn texture_pieces(&self, texture: TextureId) -> Option<Vec<TexturePiece>> {
        self.tables().get(&texture).map(|l| l.pieces.clone())
    }
    fn create_buffer(&self, desc: &BufferDesc) -> BufferId {
        self.inner.create_buffer(desc)
    }
    fn create_texture(&self, d: &TextureDesc) -> TextureId {
        let (w, h, n) = (d.size.width, d.size.height, d.size.depth_or_array_layers);
        let wide = w > self.side || h > self.side;
        let deep = d.dimension == TextureDimension::D2 && n > self.inner.limits().max_texture_array_layers as u32;
        if d.dimension != TextureDimension::D2 || (!wide && !deep) {
            return self.inner.create_texture(d);
        }
        let per = if deep { self.layers } else { n };
        let mut pieces = Vec::new();
        let mut layer0 = 0;
        while layer0 < n {
            let layers = per.min(n - layer0);
            if wide {
                for y0 in (0..h).step_by(self.side as usize) {
                    for x0 in (0..w).step_by(self.side as usize) {
                        pieces.push(self.make(d, layer0, layers, 0, 1, x0, y0, (w - x0).min(self.side), (h - y0).min(self.side)));
                    }
                }
                if d.mip_level_count > 1 {
                    let (tw, th) = ((w >> 1).max(1), (h >> 1).max(1));
                    pieces.push(self.make(d, layer0, layers, 1, (d.mip_level_count - 1).min(levels_of(tw, th)), 0, 0, tw, th));
                }
            } else {
                pieces.push(self.make(d, layer0, layers, 0, d.mip_level_count, 0, 0, w, h));
            }
            layer0 += layers;
        }
        let id = pieces[0].texture;
        self.tables().insert(id, Large { desc: d.clone(), pieces });
        id
    }
    fn create_texture_view(&self, texture: TextureId, desc: &TextureViewDesc) -> TextureViewId {
        let t = self.tables();
        let Some(l) = t.get(&texture) else {
            drop(t);
            return self.inner.create_texture_view(texture, desc);
        };
        // The piece that holds the whole view; else the first piece the view starts in (the engine reads the others: `texture_pieces`).
        let levels = desc.mip_level_count.unwrap_or(l.desc.mip_level_count - desc.base_mip_level);
        let layers = desc.array_layer_count.unwrap_or(l.desc.size.depth_or_array_layers - desc.base_array_layer);
        let inside = |p: &TexturePiece| {
            desc.base_mip_level >= p.level0
                && desc.base_mip_level + levels <= p.level0 + p.levels
                && desc.base_array_layer >= p.layer0
                && desc.base_array_layer + layers <= p.layer0 + p.layers
                && (desc.base_mip_level..desc.base_mip_level + levels).all(|lv| p.region(lv).is_some_and(|(x0, y0, x1, y1)| {
                    x0 == 0 && y0 == 0 && x1 >= (l.desc.size.width >> lv).max(1) && y1 >= (l.desc.size.height >> lv).max(1)
                }))
        };
        let p = l.pieces.iter().find(|p| inside(p)).or_else(|| l.pieces.iter().find(|p| desc.base_array_layer >= p.layer0 && desc.base_array_layer < p.layer0 + p.layers && desc.base_mip_level >= p.level0)).copied().unwrap_or(l.pieces[0]);
        drop(t);
        let base = desc.base_mip_level.saturating_sub(p.level0);
        let levels = levels.min(p.levels - base.min(p.levels - 1)).max(1);
        let layer = desc.base_array_layer.saturating_sub(p.layer0).min(p.layers - 1);
        let layers = layers.min(p.layers - layer).max(1);
        self.inner.create_texture_view(p.texture, &TextureViewDesc { base_mip_level: base, mip_level_count: Some(levels), base_array_layer: layer, array_layer_count: Some(layers), ..desc.clone() })
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> SamplerId {
        self.inner.create_sampler(desc)
    }
    fn create_shader_module(&self, desc: &ShaderModuleDesc) -> ShaderModuleId {
        self.inner.create_shader_module(desc)
    }
    fn create_bind_group_layout(&self, desc: &BindGroupLayoutDesc) -> BindGroupLayoutId {
        self.inner.create_bind_group_layout(desc)
    }
    fn create_pipeline_layout(&self, desc: &PipelineLayoutDesc) -> PipelineLayoutId {
        self.inner.create_pipeline_layout(desc)
    }
    fn create_render_pipeline(&self, desc: &RenderPipelineDesc) -> RenderPipelineId {
        self.inner.create_render_pipeline(desc)
    }
    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> ComputePipelineId {
        self.inner.create_compute_pipeline(desc)
    }
    fn create_bind_group(&self, desc: &BindGroupDesc) -> BindGroupId {
        self.inner.create_bind_group(desc)
    }
    fn create_query_set(&self, desc: &QuerySetDesc) -> QuerySetId {
        self.inner.create_query_set(desc)
    }
    fn release(&self, resource: Resource) {
        if let Resource::Texture(id) = resource {
            if let Some(l) = self.tables().remove(&id) {
                for p in l.pieces.iter().skip(1) {
                    self.inner.release(Resource::Texture(p.texture));
                }
            }
        }
        self.inner.release(resource);
    }
    fn write_buffer(&self, buffer: BufferId, offset: u64, data: &[u8]) {
        self.inner.write_buffer(buffer, offset, data);
    }
    fn submit(&self, mut cmds: CommandList) -> SubmissionId {
        {
            let t = self.tables();
            if !t.is_empty() {
                cmds.commands = self.rewrite(&t, std::mem::take(&mut cmds.commands));
            }
        }
        self.inner.submit(cmds)
    }
    fn submit_from(&self, upload: Option<(BufferId, &[u8])>, cmds: &mut CommandList) -> SubmissionId {
        {
            let t = self.tables();
            if !t.is_empty() {
                cmds.commands = self.rewrite(&t, std::mem::take(&mut cmds.commands));
            }
        }
        self.inner.submit_from(upload, cmds)
    }
    fn arena_memory(&self, len: usize) -> Option<NonNull<u8>> {
        self.inner.arena_memory(len)
    }
    fn arena_memory_unused(&self, memory: NonNull<u8>) {
        self.inner.arena_memory_unused(memory);
    }
    fn readback(&self, src: &ReadSource) -> Readback {
        if let ReadSource::Texture { texture, mip_level, origin, size, aspect, bytes_per_texel } = *src {
            let t = self.tables();
            if let Some(l) = t.get(&texture) {
                // (The pieces into a buffer laid out as the texture's readback, then the buffer.)
                let (bpr, rows, total) = src.layout();
                let buffer = self.inner.create_buffer(&BufferDesc { label: "Twilight readback of a large texture", size: total.max(4).next_multiple_of(4), usage: buffer_usage::COPY_DST | buffer_usage::COPY_SRC });
                let dst = BufferCopy { buffer, offset: 0, bytes_per_row: bpr, rows_per_image: rows };
                let copy = Command::CopyTextureToBuffer { src: TextureCopy { texture, mip_level, origin, aspect }, dst, size };
                let commands = self.rewrite(&t, vec![copy]);
                drop(t);
                self.inner.submit(CommandList { writes: Vec::new(), commands });
                let r = self.inner.readback(&ReadSource::Buffer { buffer, offset: 0, size: total });
                self.inner.release(Resource::Buffer(buffer));
                let _ = bytes_per_texel;
                return Readback { bytes_per_row: bpr, rows_per_image: rows, size: total, ..r };
            }
        }
        self.inner.readback(src)
    }
    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        self.inner.take_readback(id)
    }
    fn release_readback(&self, id: ReadbackId) {
        self.inner.release_readback(id);
    }
    fn on_submitted_work_done(&self) -> FutureId {
        self.inner.on_submitted_work_done()
    }
    fn poll(&self, future: FutureId) -> bool {
        self.inner.poll(future)
    }
    fn wait(&self, future: FutureId, timeout_ns: u64) -> WaitResult {
        self.inner.wait(future, timeout_ns)
    }
    fn release_future(&self, future: FutureId) {
        self.inner.release_future(future);
    }
    fn completed_at_ns(&self, future: FutureId) -> Option<u64> {
        self.inner.completed_at_ns(future)
    }
    fn device_lost(&self) -> Option<LostReason> {
        self.inner.device_lost()
    }
    fn take_errors(&self) -> Vec<String> {
        self.inner.take_errors()
    }
    fn take_errors_async(&self) -> Vec<String> {
        self.inner.take_errors_async()
    }
    fn out_of_memory_count(&self) -> u64 {
        self.inner.out_of_memory_count()
    }
    fn out_of_memory_count_async(&self) -> u64 {
        self.inner.out_of_memory_count_async()
    }
    fn create_surface(&self, desc: &SurfaceDesc) -> SurfaceId {
        self.inner.create_surface(desc)
    }
    fn present(&self, surface: SurfaceId, texture: TextureId) -> Presented {
        self.inner.present(surface, texture)
    }
    fn release_surface(&self, surface: SurfaceId) {
        self.inner.release_surface(surface);
    }
}
