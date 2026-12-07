//! Draw calls, images: image unit state records, buffer-backed images, buffer textures and feedback loop snapshots.
//! Port of `src/gl/draw/images.ts` and `syncBufferTexture` of `src/gl/textures/buffer-textures.ts`.

use std::collections::HashMap;

use gl_shader::linker::ProgramLayout;
use gl_shader::types::SamplerDim;
use gpu::{buffer_usage, texture_usage, BufferCopy, BufferId, Command, Extent3d, Origin3d, TextureAspect, TextureCopy, TextureDesc, TextureDimension, TextureId};

use super::stages::texture_format_by_name;
use crate::enums::*;
use crate::mappings::sampler_target;
use crate::share::ShareTables;
use crate::textures::Texture;
use crate::types::GLenum;
use crate::Context;

/// The buffer mirroring a texture region for a buffer-backed image (TS `imageMirrors` value).
#[derive(Clone, Copy, Debug)]
pub struct ImageMirror {
    pub buffer: BufferId,
    /// The texture object (`Texture::uid`) and storage (`Texture::generation`) whose texels it holds: the map is keyed by
    /// texture name, and a name can come back for another object.
    pub uid: u64,
    pub generation: u64,
    /// A region larger than one binding (`image_chunking`): the buffers after `buffer`, each of `chunk` bytes.
    pub more: [Option<BufferId>; 7],
    pub chunk: u64,
}

impl ImageMirror {
    /// Buffer `c` of the mirror.
    pub fn part(&self, c: usize) -> Option<BufferId> {
        if c == 0 { Some(self.buffer) } else { self.more.get(c - 1).copied().flatten() }
    }

    /// Whether it holds the texels of `tex` (the texture now behind its name), as it is now.
    pub fn serves(&self, tex: &Texture) -> bool {
        self.uid == tex.uid && self.generation == tex.generation
    }
}

/// The buffer of one pool of a program's buffer-backed images (see `image_pools`), and the program object it was made for.
#[derive(Clone, Copy, Debug)]
pub struct ImagePool {
    pub buffer: BufferId,
    pub size: u64,
    /// `Program::uid`: the map is keyed by program name.
    pub uid: u64,
}

/// One texture region copied into its mirror buffer before the draw (and back after it when written).
#[derive(Clone, Copy, Debug)]
struct MirrorWork {
    texture: u32,
    level: u32,
    layer: u32,
    layers: u32,
    w: u32,
    h: u32,
    pitch: u32,
    buffer: BufferId,
    write: bool,
    /// The texture holds 16-bit normalized texels in 32-bit floats and the buffer the GL texels.
    held: Option<crate::passes::HeldNorm>,
    /// The mirror in several buffers (`ImageMirror::more`, `chunk`).
    mirror: ImageMirror,
    /// Wrapped multisample storage: where each sample slot (layer of the region) is in the GPU texture.
    wrap: Option<crate::textures::MsEmu>,
    /// Packed rows (`BufferedRegion::packed`): the copies go through rows of this many bytes, a multiple of 256.
    padded: u32,
}

/// The copies between the texture region of `x` and its mirror, a run of rows of one layer at a time when the mirror is in several buffers.
fn mirror_copies(x: &MirrorWork, texture: gpu::TextureId, mip_level: u32, layer0: u32, to_buffer: bool) -> Vec<Command> {
    let tc = |y: u32, z: u32| TextureCopy { texture, mip_level, origin: Origin3d { x: 0, y, z }, aspect: TextureAspect::All };
    let one = |src: TextureCopy, b: BufferCopy, size: Extent3d| if to_buffer { Command::CopyTextureToBuffer { src, dst: b, size } } else { Command::CopyBufferToTexture { src: b, dst: src, size } };
    if x.mirror.chunk == 0 && x.wrap.is_none() {
        let b = BufferCopy { buffer: x.buffer, offset: 0, bytes_per_row: x.pitch, rows_per_image: x.h };
        return vec![one(tc(0, layer0), b, Extent3d { width: x.w, height: x.h, depth_or_array_layers: x.layers })];
    }
    // (The GPU layer and x of a layer of the region: a sample slot of wrapped storage is a block side by side with others.)
    let place = |l: u32| match x.wrap {
        Some(e) => e.slot(x.layer + l, x.w),
        None => (layer0 + l, 0),
    };
    let tcx = |y: u32, l: u32| {
        let (z, xo) = place(l);
        TextureCopy { texture, mip_level, origin: Origin3d { x: xo, y, z }, aspect: TextureAspect::All }
    };
    let per = if x.mirror.chunk == 0 { u64::from(x.h) * u64::from(x.layers) } else { (x.mirror.chunk / u64::from(x.pitch)).max(1) };

    let mut out = Vec::new();
    for l in 0..x.layers {
        let mut y = 0u32;
        while y < x.h {
            let row = u64::from(l) * u64::from(x.h) + u64::from(y);
            let c = row / per;
            let rows = ((c + 1) * per - row).min(u64::from(x.h - y)) as u32;
            let Some(buffer) = x.mirror.part(c as usize) else { break };
            let b = BufferCopy { buffer, offset: (row - c * per) * u64::from(x.pitch), bytes_per_row: x.pitch, rows_per_image: rows };
            out.push(one(tcx(y, l), b, Extent3d { width: x.w, height: rows, depth_or_array_layers: 1 }));
            y += rows;
        }
    }
    out
}

/// What [`Context::prepare_buffered_images`] set up: [`Context::finish_buffered_images`] copies the written
/// regions back after the draw / dispatch (the TS returns a closure).
#[derive(Debug, Default)]
pub struct BufferedImageWork {
    work: Vec<MirrorWork>,
    buffer_images: Vec<u32>,
    /// 3D slices bound to 2D images, copied back when written.
    slices: Vec<SliceWork>,
    /// Alias group copies written by the draw: the newest of their groups afterwards.
    alias_writes: Vec<crate::textures::alias::AliasMember>,
    /// The merge of several written copies of one group, encoded after the draw.
    merge: Option<crate::textures::alias::AliasMergePlan>,
    /// Byte ranges per GPU buffer that the draw's transform feedback capture writes (TS `xfbKeep`).
    xfb_keep: Vec<(BufferId, Vec<(u64, u64)>)>,
    /// What goes back from the image pools to the mirrors after the draw: (pool, offset, mirror, bytes).
    pool_out: Vec<(BufferId, u64, BufferId, u64)>,
}

/// A slice of a 3D texture accessed through a 2D image unit (TS `slices` of `prepareBufferedImages`).
#[derive(Clone, Copy, Debug)]
struct SliceWork {
    texture: u32,
    level: u32,
    layer: u32,
    w: u32,
    h: u32,
    write: bool,
}

/// Rows of `row_bytes` bytes padded to the copy alignment (the layout of `upload_texture`).
fn pad_rows(data: &[u8], row_bytes: usize, rows: usize) -> (Vec<u8>, u32) {
    let pitch = row_bytes.next_multiple_of(256);
    let mut out = vec![0u8; pitch * rows];
    for r in 0..rows {
        let src = &data[(r * row_bytes).min(data.len())..((r + 1) * row_bytes).min(data.len())];
        out[r * pitch..r * pitch + src.len()].copy_from_slice(src);
    }
    (out, pitch as u32)
}

impl Context {
    /// Texels of a buffer texture (textureSize / imageSize): clamped to GL_MAX_TEXTURE_BUFFER_SIZE (GL 4.6 8.9)
    /// (TS `bufferTextureSize`).
    pub(crate) fn buffer_texture_size(&self, t: &ShareTables, tex: &Texture) -> u64 {
        let Some(b) = tex.buffer.filter(|b| b.buffer != 0) else { return 0 };
        let bsize = t.buffers.get(b.buffer).map_or(0, |x| x.size);
        let size = b.size.unwrap_or_else(|| bsize.saturating_sub(b.offset));
        let n = size / self.buffer_format_texel_size(b.internal_format).max(1);
        n.min(self.tex_limits().buffer_texels)
    }

    /// Refreshes the 2D texture backing a buffer texture (texelFetch(samplerBuffer) reads it) (TS
    /// `syncBufferTexture`). Locks the share group: call it before the draw's bindings are built.
    pub(crate) fn sync_buffer_texture(&mut self, name: u32) {
        // Persistent / pinned writes of the application land first (the mirror is built from the buffer's contents): those
        // to the range of the buffer the texture shows. (A frame draws with dozens of these textures: comparing every
        // mapping in full for each of them cost half the time of a game.)
        let backing = self.share.lock().textures.get(name).and_then(|x| x.buffer).filter(|b| b.buffer != 0);
        let Some(bt) = backing else { return };
        let hi = bt.size.map_or(u64::MAX, |s| bt.offset.saturating_add(s));
        crate::buffers::sync_client_writes_range(self, bt.buffer, bt.offset, hi);
        let share = self.share_ref();
        let mut t = share.lock();
        let Some(bt) = t.textures.get(name).and_then(|x| x.buffer).filter(|b| b.buffer != 0) else { return };
        let Some((bgpu, _gsize, bsize, bversion, shadow_valid)) = t.buffers.get(bt.buffer).and_then(|b| {
            let (g, gs) = b.gpu()?;
            Some((g, gs, b.size, b.version(), b.shadow_valid))
        }) else {
            return;
        };
        let has_gpu = t.textures.get(name).is_some_and(|x| x.gpu.is_some());
        if self.draw.buffer_mirror_versions.get(&name) == Some(&bversion) && has_gpu {
            return;
        }
        let Some(info) = (if crate::textures::buffer_texel_size(bt.internal_format) != 0 {
            self.format_of(bt.internal_format)
        } else if self.is_compat() {
            crate::formats::legacy_buffer_format_info(bt.internal_format, self.adapter.features())
        } else {
            None
        }) else {
            return;
        };
        let texel = self.buffer_format_texel_size(bt.internal_format);
        let size = bt.size.unwrap_or_else(|| bsize.saturating_sub(bt.offset));
        // Texels past GL_MAX_TEXTURE_BUFFER_SIZE (4096 x maxTextureDimension2D) are not accessible (GL 4.6 8.9): the
        // mirror holds at most that many (e.g. buffer textures over 1 GiB sparse buffers).
        const W: u64 = 4096;
        let count = (size / texel.max(1)).min(self.tex_limits().buffer_texels);
        let w = count.clamp(1, W) as u32;
        let h = count.div_ceil(W).max(1) as u32;
        let row_bytes = w as u64 * texel;
        let full_rows = count / u64::from(w);
        let gpu_rows = texel == u64::from(info.bytes_per_texel) && row_bytes % 256 == 0 && bt.offset % 256 == 0 && full_rows > 0;
        // The mirror is rebuilt: only now copy the bytes of the CPU copy of the buffer it is made of (an unchanged mirror
        // returns above, at every draw): the texels the texture shows, or only the last partial row when the full rows
        // are copied on the GPU. (Copying the whole buffer at every rebuild was a third of Stunt Rally 3's CPU time: its
        // buffer textures are views of large persistently mapped buffers written every frame.) `shadow[0]` is the byte
        // at `shadow_base` of the buffer.
        let shadow_base = if gpu_rows { bt.offset + full_rows * row_bytes } else { bt.offset };
        let shadow: Option<Vec<u8>> = if shadow_valid {
            t.buffers.get(bt.buffer).map(|b| {
                let end = (bt.offset.saturating_add(count.saturating_mul(texel)) as usize).min(b.shadow.len());
                let from = (shadow_base as usize).min(end);
                b.shadow[from..end].to_vec()
            })
        } else {
            None
        };
        let sb = shadow_base as usize;
        let Some(tex) = t.textures.get_mut(name) else { return };
        if tex.gpu.is_none() || tex.width != w || tex.height != h || tex.format.map(|f| f.gpu) != Some(info.gpu) {
            if self.create_gpu_texture(tex, &info, Extent3d::d2(w, h), 1, 1).is_err() {
                return;
            }
        }
        let Some(tgpu) = tex.gpu else { return };
        tex.touch();
        // The mirror is rebuilt from the buffer: it is the latest copy of its alias group from now on, so that a later
        // refresh (`write_back_buffer_texture`) never replaces it with an older copy written through an image.
        self.alias_write(tex);
        let copy_to = |origin: Origin3d| TextureCopy { texture: tgpu, mip_level: 0, origin, aspect: TextureAspect::All };
        if let (Some(held), true) = (crate::formats::norm16_held(&info), texel != u64::from(info.bytes_per_texel)) {
            // (16-bit normalized texels of the buffer, held in floats.)
            drop(t);
            self.unpack_norm_buffer(held, bgpu, bt.offset, count * texel, row_bytes, tgpu, w, h);
            self.draw.buffer_mirror_versions.insert(name, bversion);
            return;
        }
        if texel != u64::from(info.bytes_per_texel) {
            // RGB32F / RGB32I / RGB32UI (12-byte texels) live in RGBA32 textures: expand on the CPU, alpha = 1.
            if texel == 12 && info.bytes_per_texel == 16 {
                if let Some(sh) = &shadow {
                    let one: u32 = if bt.internal_format == GL_RGB32F { 0x3f80_0000 } else { 1 };
                    let mut data = vec![0u32; (w * h * 4) as usize];
                    for i in 0..count as usize {
                        for k in 0..3 {
                            let o = (i * 3 + k) * 4;
                            data[i * 4 + k] = sh.get(o..o + 4).map_or(0, |s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]));
                        }
                        data[i * 4 + 3] = one;
                    }
                    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let (padded, pitch) = pad_rows(&bytes, w as usize * 16, h as usize);
                    self.stream.upload_texture(&padded, pitch, h, copy_to(Origin3d::default()), Extent3d::d2(w, h));
                    self.draw.buffer_mirror_versions.insert(name, bversion);
                    return;
                }
            }
            self.warn("buffer texture format requires conversion; only formats with a direct WebGPU equivalent are supported");
            return;
        }
        if gpu_rows {
            self.stream.command(Command::CopyBufferToTexture {
                src: BufferCopy { buffer: bgpu, offset: bt.offset, bytes_per_row: row_bytes as u32, rows_per_image: full_rows as u32 },
                dst: copy_to(Origin3d::default()),
                size: Extent3d::d2(w, full_rows as u32),
            });
            let rest = count - full_rows * u64::from(w);
            if let (true, Some(sh)) = (rest > 0, &shadow) {
                let off = (bt.offset + full_rows * row_bytes) as usize - sb;
                let n = (rest * texel) as usize;
                if let Some(s) = sh.get(off..off + n) {
                    let (padded, pitch) = pad_rows(s, n, 1);
                    self.stream.upload_texture(&padded, pitch, 1, copy_to(Origin3d { x: 0, y: full_rows as u32, z: 0 }), Extent3d::d2(rest as u32, 1));
                }
            }
        } else if let Some(sh) = &shadow {
            let mut data = vec![0u8; (u64::from(w) * u64::from(h) * texel) as usize];
            let to = ((count * texel) as usize).min(sh.len()).min(data.len());
            data[..to].copy_from_slice(&sh[..to]);
            let (padded, pitch) = pad_rows(&data, row_bytes as usize, h as usize);
            self.stream.upload_texture(&padded, pitch, h, copy_to(Origin3d::default()), Extent3d::d2(w, h));
        } else {
            // Row-by-row GPU copies through an aligned staging buffer.
            for r in 0..u64::from(h) {
                let n = u64::from(w).min(count.saturating_sub(r * u64::from(w)));
                if n == 0 {
                    break;
                }
                let bytes = (n * texel).next_multiple_of(4);
                let staging = self.stream.temp_buffer("buffer texture row", (n * texel).next_multiple_of(256), buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
                self.stream.command(Command::CopyBufferToBuffer { src: bgpu, src_offset: bt.offset + r * row_bytes, dst: staging, dst_offset: 0, size: bytes });
                self.stream.command(Command::CopyBufferToTexture {
                    src: BufferCopy { buffer: staging, offset: 0, bytes_per_row: (n * texel).next_multiple_of(256) as u32, rows_per_image: 1 },
                    dst: copy_to(Origin3d { x: 0, y: r as u32, z: 0 }),
                    size: Extent3d::d2(n as u32, 1),
                });
            }
        }
        self.draw.buffer_mirror_versions.insert(name, bversion);
    }

    /// Between a texture holding 16-bit normalized texels in 32-bit floats and the GL texels of its mirror buffer: into the buffer (`to_words`), or back.
    /// Copies between the texture region of `x` and its mirror of packed rows (`BufferedRegion::packed`): batches of rows through a buffer of
    /// rows of `x.padded` bytes (texture copies take rows of 256-byte multiples), repacked by a compute pass.
    fn mirror_packed(&mut self, x: &MirrorWork, texture: gpu::TextureId, mip_level: u32, layer0: u32, to_buffer: bool) {
        let (pw, tw) = (x.padded / 4, x.pitch / 4);
        // Rows per batch: a staging buffer of at most 64 MiB, and every batch within one buffer of the mirror and one layer of the region.
        let batch = ((64u64 << 20) / u64::from(x.padded)).clamp(1, 65535) as u32;
        let per_chunk = if x.mirror.chunk == 0 { u64::MAX } else { (x.mirror.chunk / u64::from(x.pitch)).max(1) };
        let staging = self.stream.temp_buffer("packed image rows", u64::from(batch) * u64::from(x.padded), buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        let key = format!("packedmirror:{to_buffer}");
        let gen = move || {
            let (sa, da) = if to_buffer { ("read", "read_write") } else { ("read_write", "read") };
            gl_shader::tag_wgsl!(
                "moves texel rows between rows of 256-byte multiples (texture copies) and the packed rows of the mirror of a large buffer-backed image.",
                &format!(
                    "struct P {{ pw: u32, tw: u32, rows: u32, at: u32 }}\n@group(0) @binding(0) var<storage, {sa}> s: array<u32>;\n@group(0) @binding(1) var<storage, {da}> d: array<u32>;\n@group(0) @binding(2) var<storage, read> p: P;\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n  let row = g.y; let i = g.x;\n  if (row >= p.rows || i >= p.tw) {{ return; }}\n  {}\n}}",
                    if to_buffer { "d[p.at + row * p.tw + i] = s[row * p.pw + i];" } else { "s[row * p.pw + i] = d[p.at + row * p.tw + i];" }
                )
            )
        };
        for l in 0..x.layers {
            let (z, xo) = match x.wrap {
                Some(e) => e.slot(x.layer + l, x.w),
                None => (layer0 + l, 0),
            };
            let mut y = 0u32;
            while y < x.h {
                let row = u64::from(l) * u64::from(x.h) + u64::from(y);
                let c = row / per_chunk;
                let in_chunk = if per_chunk == u64::MAX { u64::MAX } else { (c + 1) * per_chunk - row };
                let rows = (batch as u64).min(u64::from(x.h - y)).min(in_chunk) as u32;
                let Some(buffer) = x.mirror.part(c as usize) else { break };
                let at_row = if per_chunk == u64::MAX { row } else { row - c * per_chunk };
                let tc = TextureCopy { texture, mip_level, origin: Origin3d { x: xo, y, z }, aspect: TextureAspect::All };
                let sb = BufferCopy { buffer: staging, offset: 0, bytes_per_row: x.padded, rows_per_image: rows };
                let size = Extent3d { width: x.w, height: rows, depth_or_array_layers: 1 };
                if to_buffer {
                    self.stream.command(Command::CopyTextureToBuffer { src: tc, dst: sb, size });
                }
                let words: Vec<u8> = [pw, tw, rows, (at_row * u64::from(tw)) as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
                let align = self.adapter.limits().min_storage_buffer_offset_alignment.max(16) as usize;
                let params = self.stream.stage(&words, align);
                let pb = super::emu_util::RawBinding { binding: 2, ty: gpu::BufferBindingType::ReadOnlyStorage, buffer: params.0, offset: params.1, size: Some(16) };
                let (s, d) = if to_buffer {
                    (super::emu_util::RawBinding::ro(0, staging), super::emu_util::RawBinding::rw(1, buffer))
                } else {
                    (super::emu_util::RawBinding::rw(0, staging), super::emu_util::RawBinding::ro(1, buffer))
                };
                self.run_raw_compute(&key, "packed image rows", gen, &[s, d, pb], super::emu_util::Dispatch::Groups3(tw.div_ceil(64), rows, 1));
                if !to_buffer {
                    self.stream.command(Command::CopyBufferToTexture { src: sb, dst: tc, size });
                }
                y += rows;
            }
        }
    }

    fn mirror_held(&mut self, x: &MirrorWork, texture: TextureCopy, to_words: bool) {
        let Some(h) = x.held else { return };
        let held_pitch = (x.w * h.n * 4).div_ceil(256) * 256;
        let size = u64::from(held_pitch) * u64::from(x.h) * u64::from(x.layers);
        let temp = self.stream.temp_buffer("texels of a held image", size, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        let extent = Extent3d { width: x.w, height: x.h, depth_or_array_layers: x.layers };
        let copy = BufferCopy { buffer: temp, offset: 0, bytes_per_row: held_pitch, rows_per_image: x.h };
        if to_words {
            self.stream.command(Command::CopyTextureToBuffer { src: texture, dst: copy, size: extent });
        }
        let (w, rows, layers, n, fp, wp, signed) = (x.w, x.h, x.layers, h.n, held_pitch / 4, x.pitch / 4, h.signed);
        let (decode, encode) = if signed {
            ("norm_value(f32(i32(v << 16u) >> 16u))", "u32(i32(round(clamp(f, -1.0f, 1.0f) * 32767.0f))) & 0xffffu")
        } else {
            ("norm_value(f32(v))", "u32(round(clamp(f, 0.0f, 1.0f) * 65535.0f))")
        };
        let key = format!("heldmirror:{to_words}:{w}:{rows}:{layers}:{n}:{fp}:{wp}:{signed}");
        let label = "texels of a held image";
        let body = if to_words {
            format!("let a = from16(f[o + c]);\n    let b = select(0u, from16(f[o + c + 1u]), c + 1u < {w}u * {n}u);\n    d[p + i] = a | (b << 16u);")
        } else {
            format!("let v0 = s[p + i];\n    f[o + c] = to16(v0 & 0xffffu);\n    if (c + 1u < {w}u * {n}u) {{ f[o + c + 1u] = to16(v0 >> 16u); }}")
        };
        let norm = crate::passes::wgsl::norm_value_wgsl(16, signed);
        let wgsl = move || {
            let (fb, wb) = if to_words { ("read", "read_write") } else { ("read_write", "read") };
            let wname = if to_words { "d" } else { "s" };
            gl_shader::tag_wgsl!(
                "converts between the 16-bit normalized texels of an image held in 32-bit floats and their GL layout, for an image unit of another format of that size.",
                &format!(
                    "@group(0) @binding(0) var<storage, {fb}> f: array<f32>;\n@group(0) @binding(1) var<storage, {wb}> {wname}: array<u32>;\n{norm}\nfn to16(v: u32) -> f32 {{ return {decode}; }}\nfn from16(f: f32) -> u32 {{ return {encode}; }}\n@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {{\n  let words = ({w}u * {n}u + 1u) / 2u;\n  if (g.x >= words) {{ return; }}\n  let i = g.x;\n  let c = i * 2u;\n  let o = (g.z * {rows}u + g.y) * {fp}u;\n  let p = (g.z * {rows}u + g.y) * {wp}u;\n  {{\n    {body}\n  }}\n}}\n"
                )
            )
        };
        let (fb, wb) = if to_words { (super::emu_util::RawBinding::ro(0, temp), super::emu_util::RawBinding::rw(1, x.buffer)) } else { (super::emu_util::RawBinding::rw(0, temp), super::emu_util::RawBinding::ro(1, x.buffer)) };
        self.run_raw_compute(&key, label, wgsl, &[fb, wb], super::emu_util::Dispatch::Groups3(((w * n + 1) / 2).div_ceil(64), rows, layers));
        if !to_words {
            self.stream.command(Command::CopyBufferToTexture { src: copy, dst: texture, size: extent });
        }
    }

    /// Copies the 2D mirror of a buffer texture (written through an image) back into its buffer (TS
    /// `writeBackBufferTexture`), except the texels overlapping the byte ranges `keep` (written by the draw through
    /// another path: transform feedback).
    pub(crate) fn write_back_buffer_texture(&mut self, name: u32, keep: &[(u64, u64)]) {
        let share = self.share_ref();
        // Reading `gpu` of a texture in a cross-format view group refreshes its copy first (TS getter): the
        // storage in the buffer's format may be stale after a write through an image of another format.
        if let Some(tex) = share.lock().textures.get_mut(name) {
            self.alias_sync(tex);
        }
        let t = share.lock();
        let Some(tex) = t.textures.get(name) else { return };
        let Some(bt) = tex.buffer.filter(|b| b.buffer != 0) else { return };
        let (Some(tgpu), Some(info)) = (tex.gpu, tex.format) else { return };
        let Some((bgpu, _)) = t.buffers.get(bt.buffer).and_then(|b| b.gpu()) else { return };
        let texel = self.buffer_format_texel_size(bt.internal_format);
        if texel != u64::from(info.bytes_per_texel) {
            return;
        }
        let width = u64::from(tex.width);
        // Texels past GL_MAX_TEXTURE_BUFFER_SIZE are not in the mirror (and not accessible).
        let count = self.buffer_texture_size(&t, tex).min(width * u64::from(tex.height));
        let full = count / width;
        let rest = count - full * width;
        let src = |y: u32| TextureCopy { texture: tgpu, mip_level: 0, origin: Origin3d { x: 0, y, z: 0 }, aspect: TextureAspect::All };
        let bname = bt.buffer;
        if !keep.is_empty() {
            // Texel runs [i, j) outside the kept ranges, copied row segment by row segment.
            let kept = |i: u64| keep.iter().any(|&(s0, s1)| bt.offset + i * texel < s1 && bt.offset + (i + 1) * texel > s0);
            let mut i = 0;
            while i < count {
                if kept(i) {
                    i += 1;
                    continue;
                }
                let mut j = i + 1;
                while j < count && !kept(j) && j % width != 0 {
                    j += 1;
                }
                let origin = Origin3d { x: (i % width) as u32, y: (i / width) as u32, z: 0 };
                self.copy_texel_row_to_buffer(TextureCopy { texture: tgpu, mip_level: 0, origin, aspect: TextureAspect::All }, bgpu, bt.offset + i * texel, (j - i) as u32, texel);
                i = j;
            }
        } else if full > 0 && (width * texel) % 256 == 0 {
            self.stream.command(Command::CopyTextureToBuffer {
                src: src(0),
                dst: BufferCopy { buffer: bgpu, offset: bt.offset, bytes_per_row: (width * texel) as u32, rows_per_image: full as u32 },
                size: Extent3d::d2(width as u32, full as u32),
            });
        } else {
            for r in 0..full {
                self.copy_texel_row_to_buffer(src(r as u32), bgpu, bt.offset + r * width * texel, width as u32, texel);
            }
        }
        if rest > 0 && keep.is_empty() {
            self.copy_texel_row_to_buffer(src(full as u32), bgpu, bt.offset + full * width * texel, rest as u32, texel);
        }
        drop(t);
        self.buffer_written_by_gpu(bname);
        self.draw.buffer_mirror_versions.remove(&name);
    }

    /// Copies `n` texels of one row through an aligned staging buffer into `dst` at `dst_offset`.
    fn copy_texel_row_to_buffer(&mut self, src: TextureCopy, dst: BufferId, dst_offset: u64, n: u32, texel: u64) {
        let pitch = (u64::from(n) * texel).next_multiple_of(256);
        let staging = self.stream.temp_buffer("buffer texture write-back", pitch, buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        self.stream.command(Command::CopyTextureToBuffer {
            src,
            dst: BufferCopy { buffer: staging, offset: 0, bytes_per_row: pitch as u32, rows_per_image: 1 },
            size: Extent3d::d2(n, 1),
        });
        // (Whole words only: the buffer's GPU allocation has slack for the tail.)
        self.stream.command(Command::CopyBufferToBuffer { src: staging, src_offset: 0, dst, dst_offset, size: (u64::from(n) * texel).next_multiple_of(4) });
    }

    /// Natively multisampled textures the programs access per sample (sampler2DMSArray, image2DMS*) need the emulated
    /// layered representation: converted now, the draw's pass is not open yet (the multisample part of TS
    /// `updateImageStates`). Locks the share group: not called under it.
    fn convert_ms_for_programs(&mut self, progs: &[u32]) {
        let mut convert: Vec<u32> = Vec::new();
        {
            let share = self.share_ref();
            let tbl = share.lock();
            for &p in super::util::sorted_progs(progs).iter() {
                let Some(l) = tbl.program_opt(p).and_then(|x| x.layout.as_ref()) else { continue };
                for s in &l.samplers {
                    if !s.ty.ms || !s.ty.arrayed {
                        continue;
                    }
                    if let Some(tex) = self.unit_texture(&tbl, s.unit, GL_TEXTURE_2D_MULTISAMPLE_ARRAY) {
                        if tex.name != 0 && super::ms_emulation::ms_emu_of(self, &tbl, tex) == 0 {
                            convert.push(tex.name);
                        }
                    }
                }
                for im in &l.images {
                    if !im.ty.ms {
                        continue;
                    }
                    if let Some((tex, _)) = self.image_unit_texture(&tbl, im.unit) {
                        if tex.samples > 1 && super::ms_emulation::ms_emu_of(self, &tbl, tex) == 0 {
                            convert.push(tex.name);
                        }
                    }
                }
            }
        }
        for n in convert {
            self.convert_to_emulated(crate::textures::MsObj::Texture(n));
        }
    }

    /// `alias_write` of an image the draw writes, also noted for the merge of the copies the draw writes (TS: `texWrite`
    /// and `pendingAliasWrites` / `pendingAliasLevels` of `updateImageStates`).
    fn alias_write_noted(&mut self, t: &mut ShareTables, name: u32, level: u32) {
        if let Some(tex) = t.textures.get(name) {
            self.alias_write(tex);
        }
        if let Some(m) = t.textures.get(name).and_then(|x| x.alias.clone()) {
            self.note_alias_write(m.clone());
            self.note_alias_level(&m, level);
        }
    }

    /// Cross-format views (alias groups) and orphan levels of the textures the programs sample or access through image
    /// units, before the draw's pass opens (the copies cannot be encoded inside it): image units of another format
    /// than the texture's use the storage copy in that format (`image_alias`), sampled and read images are
    /// refreshed from the newest copy of their storage (`alias_sync`), images the shader writes become the newest
    /// (`alias_write`; also noted for the merge of copies one draw writes, `plan_alias_merges`), integer textures
    /// sampled through samplers of the other signedness get their bit copy refreshed (`sign_alias`), and a sampled
    /// texture whose base level lies outside its storage is rebuilt around it (`realign_base_level`) (the alias /
    /// orphan parts of TS `updateImageStates`).
    fn sync_texture_aliases(&mut self, t: &mut ShareTables, progs: &[u32]) {
        use gl_shader::translator::stage_types::ImageAccessKind;
        enum Op {
            /// Image unit of another format: (texture, unit format, GPU format, written, unit level).
            ImageAlias(u32, GLenum, gpu::TextureFormat, bool, u32),
            /// Written image of a texture with a group.
            Write(u32, u32),
            Sync(u32),
            SignAlias(u32),
            Realign(u32),
        }
        let mut ops: Vec<Op> = Vec::new();
        {
            let tbl: &ShareTables = t;
            for &p in super::util::sorted_progs(progs).iter() {
                let Some(l) = tbl.program_opt(p).and_then(|x| x.layout.as_ref()) else { continue };
                // Units of other formats first: their storage copies join the texture's alias group before the units
                // in the texture's own format are recorded as writers of it.
                let other_format = |im: &gl_shader::linker::ProgramImage| {
                    self.image_unit_texture(tbl, im.unit).is_some_and(|(tex, _)| {
                        tex.format.is_some_and(|f| texture_format_by_name(&self.effective_image_format(tbl, im)).is_some_and(|g| g != f.gpu))
                    })
                };
                let order: Vec<&gl_shader::linker::ProgramImage> =
                    l.images.iter().filter(|im| other_format(im)).chain(l.images.iter().filter(|im| !other_format(im))).collect();
                for im in order {
                    let Some((tex, unit)) = self.image_unit_texture(tbl, im.unit) else { continue };
                    let written = im.access != ImageAccessKind::Read;
                    let fmt = texture_format_by_name(&self.effective_image_format(tbl, im));
                    let level = tex.gpu_level(unit.level.max(0) as u32);
                    if let (false, false, Some(f), Some(fmt)) = (im.buffered, im.size_only, tex.format.map(|f| f.gpu), fmt) {
                        if f != fmt || crate::textures::alias::image_needs_copy(tex, fmt) || crate::textures::alias::held_image_needs_copy(tex, self.format_of(unit.format).as_ref()) {
                            ops.push(Op::ImageAlias(tex.name, unit.format, fmt, written, level));
                            continue;
                        }
                    }
                    // Cross-format views: images written by the shader make their storage copy the newest.
                    // Earlier ImageAlias operations may create the group. Decide whether
                    // it exists when applying these operations, after those aliases are made.
                    if written {
                        ops.push(Op::Write(tex.name, level));
                    } else {
                        ops.push(Op::Sync(tex.name));
                    }
                }
                for s in &l.samplers {
                    let Some(tex) = self.unit_texture(tbl, s.unit, sampler_target(s.ty.dim.as_str(), s.ty.arrayed, s.ty.ms)) else { continue };
                    if tex.name == 0 {
                        continue;
                    }
                    if tex.alias.is_some() {
                        ops.push(Op::Sync(tex.name));
                    }
                    // Integer texture of the other signedness: refresh its bit copy in the sampler's signedness.
                    use crate::formats::ComponentKind::{Sint, Uint};
                    let k = tex.format.map(|f| f.kind);
                    let want = if s.ty.s == gl_shader::types::SampledKind::Int { Sint } else { Uint };
                    if !s.ty.ms && s.ty.s != gl_shader::types::SampledKind::Float && matches!(k, Some(Sint | Uint)) && k != Some(want) {
                        ops.push(Op::SignAlias(tex.name));
                    }
                    if !tex.orphan_levels.is_empty() {
                        ops.push(Op::Realign(tex.name));
                    }
                }
            }
        }
        for op in ops {
            match op {
                Op::ImageAlias(name, unit_format, fmt, written, level) => {
                    if self.image_alias(t, name, unit_format, fmt, written, true).is_some() {
                        if written {
                            if let Some(m) = t.textures.get(name).and_then(|x| x.alias.clone()) {
                                self.note_alias_level(&m, level);
                            }
                        }
                    } else if t.textures.get(name).is_some_and(|x| x.alias.is_some()) {
                        // No copy in the unit's format: as an image of the texture's own format.
                        if written {
                            self.alias_write_noted(t, name, level);
                        } else if let Some(tex) = t.textures.get(name) {
                            self.alias_sync(tex);
                        }
                    }
                }
                Op::Write(name, level) => self.alias_write_noted(t, name, level),
                Op::Sync(name) => {
                    if let Some(tex) = t.textures.get(name) {
                        self.alias_sync(tex);
                    }
                }
                Op::SignAlias(name) => {
                    self.sign_alias(t, name, true);
                }
                Op::Realign(name) => {
                    if let Some(tex) = t.textures.get_mut(name) {
                        self.realign_base_level(tex);
                    }
                }
            }
        }
    }

    /// Image state records read by the shaders: multisample images (width, height, layers, samples) for
    /// imageSize / imageSamples, and buffer images (texel count) for imageSize (TS `updateImageStates`).
    pub(crate) fn update_image_states(&mut self, progs: &[u32]) {
        // Buffer textures are mirrored into 2D textures by copies, which cannot be encoded once the render pass of
        // the draw is open: refresh them now.
        self.sync_sampled_buffer_textures(progs);
        self.convert_ms_for_programs(progs);
        let share = self.share_ref();
        let mut t = share.lock();
        self.sync_texture_aliases(&mut t, progs);
        for &p in super::util::sorted_progs(progs).iter() {
            let (writes, version_bump) = {
                let tbl: &ShareTables = &t;
                let Some(prog) = tbl.program_opt(p) else { continue };
                let Some(l) = prog.layout.as_ref() else { continue };
                if !l.images.iter().any(|im| im.size_only || im.ty.dim == SamplerDim::Buffer || im.ty.ms) {
                    continue;
                }
                let mut writes: Vec<(usize, u32)> = Vec::new();
                for (i, im) in l.images.iter().enumerate() {
                    if !im.size_only && im.ty.dim != SamplerDim::Buffer && !im.ty.ms {
                        continue;
                    }
                    let unit = self.image_unit_at(im.unit);
                    let tex = self.image_unit_texture(tbl, im.unit).map(|x| x.0);
                    let mut vals = [0u32; 4];
                    if let (Some(tex), true) = (tex, im.ty.dim == SamplerDim::Buffer) {
                        vals = [self.buffer_texture_size(tbl, tex) as u32, 1, 1, 0];
                    } else if let (Some(tex), Some(u)) = (tex, unit) {
                        let lv = u.level.max(0) as u32;
                        vals = [(tex.width >> lv).max(1), (tex.height >> lv).max(1), if u.layered { tex.depth } else { 1 }, tex.samples.max(1)];
                    }
                    for (k, v) in vals.iter().enumerate() {
                        writes.push((l.image_state_offset as usize + i * 16 + k * 4, *v));
                    }
                }
                let data = &prog.uniform_data;
                let changed: Vec<(usize, u32)> = writes
                    .into_iter()
                    .filter(|(o, v)| data.get(*o..*o + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]])) != Some(*v))
                    .collect();
                let bump = !changed.is_empty();
                (changed, bump)
            };
            if version_bump {
                if let Some(prog) = t.program_opt_mut(p) {
                    for (o, v) in writes {
                        if let Some(s) = prog.uniform_data.get_mut(o..o + 4) {
                            s.copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    prog.uniform_version += 1;
                }
            }
        }
    }

    /// The mirror of `key` when it holds the texels of the texture now behind the key's name (see [`ImageMirror::serves`]).
    pub(crate) fn served_mirror(&self, t: &ShareTables, key: &(u32, String)) -> Option<ImageMirror> {
        let m = self.draw.image_mirrors.get(key)?;
        t.textures.get(key.0).is_some_and(|x| m.serves(x)).then_some(*m)
    }

    /// Pool `pool` of program `prog` when it was made for the program now behind that name.
    pub(crate) fn served_pool(&self, t: &ShareTables, prog: u32, pool: u8) -> Option<ImagePool> {
        let x = self.draw.image_pools.get(&(prog, pool))?;
        t.program_opt(prog).is_some_and(|p| p.uid == x.uid).then_some(*x)
    }

    /// Releases the buffer-backed image mirrors `keep` rejects (by texture name and mirror) once the recorded work is
    /// submitted. A mirror is otherwise only replaced when its own key is used again, and texture names are not reused:
    /// without this, the mirrors of deleted textures would hold GPU memory until the context is destroyed.
    pub(crate) fn retain_image_mirrors(&mut self, mut keep: impl FnMut(u32, &ImageMirror) -> bool) {
        let stream = &mut self.stream;
        self.draw.image_mirrors.retain(|&(name, _), m| {
            if keep(name, m) {
                return true;
            }
            for c in 0..8 {
                if let Some(b) = m.part(c) {
                    stream.release_after_submit(gpu::Resource::Buffer(b));
                }
            }
            false
        });
    }

    /// True when no program of `progs` (linked ones) has image or sampler uniforms: the texture-unit work of a draw
    /// (images, buffer textures, multisample conversions, texture aliases) is empty for them.
    pub(crate) fn progs_without_units(&self, progs: &[u32]) -> bool {
        let t = self.share.lock();
        progs.iter().all(|&p| t.program_opt(p).and_then(|x| x.layout.as_ref()).is_none_or(|l| l.images.is_empty() && l.samplers.is_empty()))
    }

    /// Image atomics emulation: copies the texture images bound to buffer-backed image uniforms into storage
    /// buffers before the draw / dispatch (TS `prepareBufferedImages`). Returns the work to finish after it.
    pub(crate) fn prepare_buffered_images(&mut self, progs: &[u32]) -> Option<BufferedImageWork> {
        // Emulated vertex capture can run inside a tessellation or geometry draw.
        // The outer draw must retain its mirrors and pending alias writes until
        // every stage has finished; an inner copy-back would restore stale data.
        if self.draw.buffered_images_active {
            return None;
        }
        self.draw.alias_writes.clear();
        self.draw.alias_levels.clear();
        // Without image units or sampler units in `progs`, every step below does nothing and the result is `None` (what
        // the end of this function returns when there is no work).
        if self.progs_without_units(progs) {
            return None;
        }
        self.update_image_states(progs);
        let pending = std::mem::take(&mut self.draw.alias_writes);
        let (alias_writes, merge) = self.plan_alias_merges(pending);
        let mut work: Vec<MirrorWork> = Vec::new();
        let share = self.share_ref();
        let mut t = share.lock();
        let uniq = super::util::sorted_progs(progs);
        for &p in &uniq {
            // Plan under immutable borrows, apply after.
            let mut state_writes: Vec<(usize, u32)> = Vec::new();
            {
                let tbl: &ShareTables = &t;
                let Some(prog) = tbl.program_opt(p) else { continue };
                let Some(l) = prog.layout.as_ref() else { continue };
                if !l.images.iter().any(|im| im.buffered) {
                    continue;
                }
                for (i, im) in l.images.iter().enumerate() {
                    if !im.buffered {
                        continue;
                    }
                    let set = |vals: [u32; 4], out: &mut Vec<(usize, u32)>| {
                        for (k, v) in vals.iter().enumerate() {
                            out.push((l.image_state_offset as usize + i * 16 + k * 4, *v));
                        }
                    };
                    // Zero dimensions fail the shader's bounds test: accesses read zero and write nothing.
                    let Some(r) = self.buffered_image_region(tbl, im) else {
                        set([0, 0, 0, 0], &mut state_writes);
                        continue;
                    };
                    let Some(tex) = tbl.textures.get(r.texture) else { continue };
                    // Multisample images: the sample count in the low bits of the pitch (a multiple of 256).
                    // Buffer textures: the texel count instead of the layer count (one layer; see imageSize / the
                    // bounds test).
                    let layers = if tex.target == GL_TEXTURE_BUFFER { self.buffer_texture_size(tbl, tex) as u32 } else { r.layers };
                    // (Packed rows: the shader has their pitch as a constant, the state keeps a multiple of 256 for the bits below it.)
                    let state_pitch = if r.packed { 256 } else { r.pitch };
                    set([r.w, r.h, layers, state_pitch | if tex.samples > 1 { r.per } else { 0 }], &mut state_writes);
                    let key = (r.texture, r.key.clone());
                    let (uid, gen) = (tex.uid, tex.generation);
                    let write = im.access != gl_shader::translator::stage_types::ImageAccessKind::Read;
                    let existing = self.draw.image_mirrors.get(&key).copied().filter(|m| m.serves(tex));
                    let mirror = match existing {
                        Some(m) => m,
                        None => {
                            if let Some(old) = self.draw.image_mirrors.remove(&key) {
                                for c in 0..8 {
                                    if let Some(b) = old.part(c) {
                                        self.stream.release_after_submit(gpu::Resource::Buffer(b));
                                    }
                                }
                            }
                            // Before more memory is taken: the mirrors of textures deleted since (by any context of the
                            // share group) or whose storage was redefined since go.
                            self.retain_image_mirrors(|name, m| tbl.textures.get(name).is_some_and(|x| m.serves(x)));
                            let usage = buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST;
                            let total = r.size();
                            // (Larger than one binding: in buffers of whole rows, `image_chunking`.)
                            let (n, chunk) = crate::programs::modules::image_chunking(self.adapter.device_limits(), &r).map_or((1, 0), |(n, b)| (n.min(8), b));
                            let mut bufs = [None; 8];
                            for (c, slot) in bufs.iter_mut().enumerate().take(n as usize) {
                                let size = if chunk == 0 { total } else { chunk.min(total - c as u64 * chunk) };
                                *slot = Some(self.adapter.create_buffer(&gpu::BufferDesc { label: "texture image buffer", size, usage }));
                            }
                            let m = ImageMirror {
                                buffer: bufs[0].expect("one buffer"),
                                uid,
                                generation: gen,
                                more: [bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7]],
                                chunk,
                            };
                            self.draw.image_mirrors.insert(key, m);
                            m
                        }
                    };
                    let buffer = mirror.buffer;
                    match work.iter_mut().find(|x| x.buffer == buffer) {
                        Some(ex) => ex.write |= write,
                        None => {
                            let wrap = crate::draw::lookup::texture_root(tbl, tex).ms_emu.filter(|e| e.wrap != 0);
                            let padded = if r.packed { (r.pitch).next_multiple_of(256) } else { 0 };
                            work.push(MirrorWork { texture: r.texture, level: r.level, layer: r.layer, layers: r.layers, w: r.w, h: r.h, pitch: r.pitch, held: r.held, buffer, write, mirror, wrap, padded })
                        }
                    }
                }
            }
            if !state_writes.is_empty() {
                if let Some(prog) = t.program_opt_mut(p) {
                    let mut changed = false;
                    for (o, v) in state_writes {
                        if let Some(s) = prog.uniform_data.get_mut(o..o + 4) {
                            let nb = v.to_le_bytes();
                            if s != nb {
                                s.copy_from_slice(&nb);
                                changed = true;
                            }
                        }
                    }
                    if changed {
                        prog.uniform_version += 1;
                    }
                }
            }
        }
        // Buffer images written by the shader: their 2D mirror is copied back into the buffer afterwards.
        let mut buffer_images: Vec<u32> = Vec::new();
        for &p in &uniq {
            let Some(l) = t.program_opt(p).and_then(|x| x.layout.as_ref()) else { continue };
            for im in &l.images {
                if im.ty.dim != SamplerDim::Buffer || im.access == gl_shader::translator::stage_types::ImageAccessKind::Read || im.buffered {
                    continue;
                }
                if let Some((tex, _)) = self.image_unit_texture(&t, im.unit) {
                    if tex.target == GL_TEXTURE_BUFFER && tex.buffer.is_some_and(|b| b.buffer != 0) && !buffer_images.contains(&tex.name) {
                        buffer_images.push(tex.name);
                    }
                }
            }
        }
        // A single slice of a 3D texture bound to a 2D image: WebGPU has no 2D view of a 3D slice, so the shader
        // accesses a 2D copy of it (copied back afterwards when written).
        let mut slices: Vec<SliceWork> = Vec::new();
        let mut slice_cmds: Vec<Command> = Vec::new();
        for &p in &uniq {
            let imgs: Vec<(gl_shader::linker::ProgramImage, crate::textures::ImageUnit, u32)> = {
                let tbl: &ShareTables = &t;
                let Some(l) = tbl.program_opt(p).and_then(|x| x.layout.as_ref()) else { continue };
                l.images
                    .iter()
                    .filter(|im| !im.buffered && !im.size_only && im.ty.dim != SamplerDim::D3)
                    .filter_map(|im| {
                        let (tex, unit) = self.image_unit_texture(tbl, im.unit)?;
                        (tex.gpu.is_some() && tex.format.is_some() && tex.target == GL_TEXTURE_3D && !unit.layered).then(|| (im.clone(), unit, tex.name))
                    })
                    .collect()
            };
            for (im, unit, name) in imgs {
                let Some(tex) = t.textures.get_mut(name) else { continue };
                let (Some(gpu), Some(info)) = (tex.gpu, tex.format) else { continue };
                let level = unit.level.max(0) as u32;
                let w = (tex.width >> level).max(1);
                let h = (tex.height >> level).max(1);
                let d = (tex.depth >> level).max(1);
                if unit.layer < 0 || unit.layer as u32 >= d {
                    continue;
                }
                let layer = unit.layer as u32;
                let write = im.access != gl_shader::translator::stage_types::ImageAccessKind::Read;
                if let Some(ex) = slices.iter_mut().find(|x| x.texture == name) {
                    ex.write |= write;
                    continue;
                }
                let key = format!("{level}:{layer}:{}", tex.generation);
                if tex.slice_mirror.as_ref().is_none_or(|m| m.key != key) {
                    if let Some(old) = tex.slice_mirror.take() {
                        self.stream.release_after_submit(gpu::Resource::TextureView(old.view));
                        self.stream.release_after_submit(gpu::Resource::Texture(old.texture));
                    }
                    let texture = self.adapter.create_texture(&TextureDesc {
                        label: "texture slice",
                        size: Extent3d::d2(w, h),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: info.gpu,
                        usage: texture_usage::STORAGE_BINDING | texture_usage::COPY_SRC | texture_usage::COPY_DST,
                        view_formats: Vec::new(),
                    });
                    let view = self.adapter.create_texture_view(
                        texture,
                        &gpu::TextureViewDesc { format: None, dimension: Some(gpu::ViewDimension::D2), aspect: TextureAspect::All, base_mip_level: 0, mip_level_count: None, base_array_layer: 0, array_layer_count: None },
                    );
                    tex.slice_mirror = Some(crate::textures::SliceMirror { texture, key, view });
                }
                let Some(m) = &tex.slice_mirror else { continue };
                slice_cmds.push(Command::CopyTextureToTexture {
                    src: TextureCopy { texture: gpu, mip_level: tex.gpu_level(level), origin: Origin3d { x: 0, y: 0, z: layer }, aspect: TextureAspect::All },
                    dst: TextureCopy { texture: m.texture, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                    size: Extent3d::d2(w, h),
                });
                slices.push(SliceWork { texture: name, level, layer, w, h, write });
            }
        }
        if work.is_empty() && buffer_images.is_empty() && slices.is_empty() && alias_writes.is_empty() && merge.is_none() {
            return None;
        }
        // Transform feedback capturing into a buffer of a written buffer image: the bytes the capture may write in this
        // draw (from the binding's write position to its end) keep the captured values, not the image mirror's
        // (piglit arb_shader_image_load_store host-mem-barrier Transform feedback/WaW).
        let mut xfb_keep: Vec<(BufferId, Vec<(u64, u64)>)> = Vec::new();
        if let Some(xo) = self.xfb_keep_state() {
            let xfb = uniq.iter().find_map(|&p| t.program_opt(p).and_then(|x| x.xfb.as_ref()));
            if let Some(xfb) = xfb {
                for (k, &stride) in xfb.strides.iter().enumerate() {
                    let b = xfb.binding_of(k as u32) as usize;
                    let Some(bd) = xo.bindings.get(b) else { continue };
                    let Some(buf) = t.buffers.get(bd.name).filter(|_| bd.name != 0) else { continue };
                    let Some((gpu, _)) = buf.gpu() else { continue };
                    if stride == 0 {
                        continue;
                    }
                    let size = buf.size;
                    let end = if bd.size < 0 { size } else { size.min(bd.offset + bd.size as u64) };
                    let start = bd.offset + if xo.gpu_count { 0 } else { xo.written.get(b).copied().unwrap_or(0) };
                    if end > start {
                        match xfb_keep.iter_mut().find(|(g, _)| *g == gpu) {
                            Some((_, l)) => l.push((start, end)),
                            None => xfb_keep.push((gpu, vec![(start, end)])),
                        }
                    }
                }
            }
        }
        // Texture -> buffer copies run before the pass of the draw (callers call this before opening it).
        let cmds: Vec<Command> = work
            .iter()
            .filter(|x| x.held.is_none() && x.padded == 0)
            .filter_map(|x| {
                let tex = t.textures.get(x.texture)?;
                let g = tex.gpu?;
                Some(mirror_copies(x, g, tex.gpu_level(x.level), tex.gpu_layer(x.layer), true))
            })
            .flatten()
            .collect();
        let packed_in: Vec<(MirrorWork, gpu::TextureId, u32, u32)> = work
            .iter()
            .filter(|x| x.held.is_none() && x.padded != 0)
            .filter_map(|x| {
                let tex = t.textures.get(x.texture)?;
                Some((*x, tex.gpu?, tex.gpu_level(x.level), tex.gpu_layer(x.layer)))
            })
            .collect();
        let held_in: Vec<(MirrorWork, TextureCopy)> = work.iter().filter(|x| x.held.is_some()).filter_map(|x| {
            let tex = t.textures.get(x.texture)?;
            Some((*x, TextureCopy { texture: tex.gpu?, mip_level: tex.gpu_level(x.level), origin: Origin3d { x: 0, y: 0, z: tex.gpu_layer(x.layer) }, aspect: TextureAspect::All }))
        }).collect();
        // Pools: the mirrors' texels go into the buffers the shaders bind.
        let mut pool_in: Vec<Command> = Vec::new();
        let mut pool_out: Vec<(BufferId, u64, BufferId, u64)> = Vec::new();
        for &p in &uniq {
            let Some(pools) = self.image_pools(&t, p) else { continue };
            for pool in 0..3u8 {
                let size = pools.sizes[usize::from(pool)];
                if size == 0 {
                    continue;
                }
                let Some(uid) = t.program_opt(p).map(|x| x.uid) else { continue };
                if let Some(x) = self.draw.image_pools.get(&(p, pool)).copied() {
                    if x.uid == uid && x.size >= size {
                        continue;
                    }
                    self.draw.image_pools.remove(&(p, pool));
                    self.stream.release_after_submit(gpu::Resource::Buffer(x.buffer));
                }
                // (The pools of programs deleted since, or of other programs once behind a name, go first.)
                let stream = &mut self.stream;
                self.draw.image_pools.retain(|&(q, _), x| {
                    let live = t.program_opt(q).is_some_and(|y| y.uid == x.uid);
                    if !live {
                        stream.release_after_submit(gpu::Resource::Buffer(x.buffer));
                    }
                    live
                });
                let b = self.adapter.create_buffer(&gpu::BufferDesc {
                    label: "image pool",
                    size,
                    usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST,
                });
                self.draw.image_pools.insert((p, pool), ImagePool { buffer: b, size, uid });
            }
            for m in &pools.mirrors {
                let (Some(mirror), Some(b)) = (self.served_mirror(&t, &m.key), self.served_pool(&t, p, m.pool).map(|x| x.buffer)) else { continue };
                pool_in.push(Command::CopyBufferToBuffer { src: mirror.buffer, src_offset: 0, dst: b, dst_offset: m.at, size: m.bytes });
                if m.write {
                    pool_out.push((b, m.at, mirror.buffer, m.bytes));
                }
            }
        }
        drop(t);
        if !slice_cmds.is_empty() {
            self.end_pass();
        }
        for (x, from) in &held_in {
            self.mirror_held(x, *from, true);
        }
        for &(x, g, mip, layer0) in &packed_in {
            self.mirror_packed(&x, g, mip, layer0, true);
        }
        for c in slice_cmds.into_iter().chain(cmds).chain(pool_in) {
            self.stream.command(c);
        }
        self.draw.buffered_images_active = true;
        Some(BufferedImageWork { work, buffer_images, slices, alias_writes, merge, xfb_keep, pool_out })
    }

    /// Copies the buffer-backed images the draw wrote back into their textures, and the written buffer image
    /// mirrors back into their buffers (the closure `prepareBufferedImages` returns).
    pub(crate) fn finish_buffered_images(&mut self, w: BufferedImageWork) {
        self.draw.buffered_images_active = false;
        self.end_pass();
        let mut buffer_images = w.buffer_images;
        for &(pool, at, mirror, bytes) in &w.pool_out {
            self.stream.command(Command::CopyBufferToBuffer { src: pool, src_offset: at, dst: mirror, dst_offset: 0, size: bytes });
        }
        let share = self.share_ref();
        {
            let t = share.lock();
            for x in &w.work {
                if !x.write {
                    continue;
                }
                let Some(tex) = t.textures.get(x.texture) else { continue };
                let Some(g) = tex.gpu else { continue };
                if x.held.is_some() {
                    let to = TextureCopy { texture: g, mip_level: tex.gpu_level(x.level), origin: Origin3d { x: 0, y: 0, z: tex.gpu_layer(x.layer) }, aspect: TextureAspect::All };
                    self.mirror_held(x, to, false);
                    continue;
                }
                if x.padded != 0 {
                    let (mip, layer0) = (tex.gpu_level(x.level), tex.gpu_layer(x.layer));
                    self.mirror_packed(x, g, mip, layer0, false);
                    continue;
                }
                for c in mirror_copies(x, g, tex.gpu_level(x.level), tex.gpu_layer(x.layer), false) {
                    self.stream.command(c);
                }
            }
            // The copies the draw wrote: merged into one when several of a group were, and the newest of their groups.
            if let Some(plan) = w.merge {
                self.encode_alias_merges(plan);
            }
            self.commit_alias_writes(&w.alias_writes);
            // Buffer textures: their 2D mirror (just updated from the atomics buffer) goes back to the buffer.
            for x in &w.work {
                if x.write && t.textures.get(x.texture).is_some_and(|tex| tex.target == GL_TEXTURE_BUFFER) && !buffer_images.contains(&x.texture) {
                    buffer_images.push(x.texture);
                }
            }
        }
        for n in buffer_images {
            let keep = {
                let t = share.lock();
                t.textures.get(n).and_then(|tex| tex.buffer).filter(|b| b.buffer != 0).and_then(|b| t.buffers.get(b.buffer)).and_then(|b| b.gpu()).and_then(|(g, _)| w.xfb_keep.iter().find(|(k, _)| *k == g)).map(|(_, l)| l.clone()).unwrap_or_default()
            };
            self.write_back_buffer_texture(n, &keep);
        }
        // 3D slices written through 2D images go back into their textures.
        let t = share.lock();
        for x in &w.slices {
            if !x.write {
                continue;
            }
            let Some(tex) = t.textures.get(x.texture) else { continue };
            let (Some(g), Some(m)) = (tex.gpu, &tex.slice_mirror) else { continue };
            self.stream.command(Command::CopyTextureToTexture {
                src: TextureCopy { texture: m.texture, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                dst: TextureCopy { texture: g, mip_level: tex.gpu_level(x.level), origin: Origin3d { x: 0, y: 0, z: x.layer }, aspect: TextureAspect::All },
                size: Extent3d::d2(x.w, x.h),
            });
        }
    }

    /// Whether the draw samples the texture its depth / stencil attachment is a view of, and writes neither aspect: then the
    /// attachment is bound read-only (WebGPU allows sampling a texture that is a read-only attachment of the pass; the
    /// depth formats that cannot be copied could not be sampled through a snapshot at all).
    pub(crate) fn samples_read_only_depth(&mut self, progs: &[u32], t: &crate::framebuffers::DrawTargets) -> bool {
        let Some(d) = t.depth else { return false };
        // (A depth fetch reading the attachment itself, `fetch_depth_read_only`, checked the rest.)
        if !t.depth_read_only && super::util::ds_depth(Some(&d)) && self.draw.fetch_state.as_ref().is_some_and(|f| f.read_only_depth) {
            return true;
        }
        if t.depth_read_only || !t.proxies.is_empty() || t.ms_emu != 0 || t.split != 1 || t.samples > 1 || self.progs_without_units(progs) {
            return false;
        }
        let on = |cap| self.state.enabled(cap) == Some(true);
        if super::util::ds_depth(Some(&d)) && on(GL_DEPTH_TEST) && self.state.depth_mask {
            return false;
        }
        if super::util::ds_stencil(Some(&d)) && on(GL_STENCIL_TEST) {
            let f = self.state.frag.stencil_front;
            let b = self.state.frag.stencil_back;
            let keeps = |s: &crate::state::fragment_ops::StencilFace| {
                [s.fail, s.zfail, s.zpass].into_iter().all(|op| crate::mappings::stencil_op(op) == gpu::StencilOperation::Keep)
            };
            if f.write_mask & 0xff != 0 && !(keeps(&f) && keeps(&b)) {
                return false;
            }
        }
        let share = self.share_ref();
        let tables = share.lock();
        let uniq = super::util::sorted_progs(progs);
        for &p in &uniq {
            let Some(l) = tables.program_opt(p).and_then(|x| x.layout.as_ref()) else { continue };
            for s in &l.samplers {
                let target = sampler_target(s.ty.dim.as_str(), s.ty.arrayed, s.ty.ms);
                if self.unit_texture(&tables, s.unit, target).is_some_and(|tex| tex.gpu == Some(d.texture) && tex.samples <= 1) {
                    return true;
                }
            }
        }
        false
    }

    /// Copies (whole textures) of sampled textures that are also attachments of the targets (TS
    /// `snapshotFeedbackTextures`): name of the sampled texture -> its copy. `attached`: GPU textures the draw
    /// renders to. Runs before the draw's pass opens.
    pub(crate) fn snapshot_feedback_textures(&mut self, progs: &[u32], attached: &gpu::FxHashSet<TextureId>) -> Option<HashMap<u32, TextureId>> {
        // No attached texture and no image unit in `progs`: nothing to snapshot (the result is `None`).
        if attached.is_empty() && self.progs_without_units(progs) {
            return None;
        }
        // The attached textures, and the ones the image units add (usually none: the set is not copied for them).
        let mut image_written: Vec<TextureId> = Vec::new();
        let mut res: Option<HashMap<u32, TextureId>> = None;
        let share = self.share_ref();
        let t = share.lock();
        let uniq = super::util::sorted_progs(progs);
        // Textures the draw also writes through image units: WebGPU rejects sampling and writable storage of one
        // texture in a pass (GL leaves the sampled values undefined without a barrier): sample a copy too.
        for &p in &uniq {
            let Some(l) = t.program_opt(p).and_then(|x| x.layout.as_ref()) else { continue };
            for im in &l.images {
                if im.access == gl_shader::translator::stage_types::ImageAccessKind::Read && !im.buffered {
                    continue;
                }
                if let Some(g) = self.image_unit_texture(&t, im.unit).and_then(|x| x.0.gpu) {
                    image_written.push(g);
                }
            }
        }
        if attached.is_empty() && image_written.is_empty() {
            return None;
        }
        let mut copies: Vec<(u32, TextureId, TextureId, Extent3d, u32, bool, gpu::TextureFormat)> = Vec::new();
        for &p in &uniq {
            let Some(l) = t.program_opt(p).and_then(|x| x.layout.as_ref()) else { continue };
            for s in &l.samplers {
                let target = sampler_target(s.ty.dim.as_str(), s.ty.arrayed, s.ty.ms);
                let Some(tex) = self.unit_texture(&t, s.unit, target) else { continue };
                let (Some(src), Some(info)) = (tex.gpu, tex.format) else { continue };
                if !info.copy_src || !(attached.contains(&src) || image_written.contains(&src)) || tex.samples > 1 || copies.iter().any(|c| c.0 == tex.name) {
                    continue;
                }
                copies.push((tex.name, src, src, tex.gpu_extent(0), tex.levels, tex.target == GL_TEXTURE_3D, info.gpu));
            }
        }
        drop(t);
        if !copies.is_empty() {
            // The copies must land after the previous draw's pass (TS ends the pass before each copy).
            self.end_pass();
        }
        for (name, src, _, extent, levels, is_3d, format) in copies {
            // One copy texture per source until the next submit: commands run in recording order, so every draw's
            // copy lands after the previous draw sampled it (glTextureBarrier loops draw hundreds of times between
            // submits: a fresh copy per draw exhausted GPU memory, piglit arb_texture_barrier blending-in-shader).
            // The entry is valid until the next submit (the copy is released then, TS `afterSubmit` deletes it).
            let epoch = self.stream.submissions();
            let mut fresh = false;
            let copy = match self.draw.feedback_copy_cache.get(&src).filter(|c| c.1 == epoch) {
                Some(c) => c.0,
                None => {
                    // The previous epoch's copy is released after its submit: drop the views cached for it (ids may be
                    // reused, a stale view would sample a destroyed texture).
                    if let Some((old, _)) = self.draw.feedback_copy_cache.remove(&src) {
                        // (Released when replaced, not when made: a submit between the copy and the draw's pass - the
                        // draw's uploads can fill the arena - would destroy the copy before the draw samples it.)
                        self.stream.release_after_submit(gpu::Resource::Texture(old));
                        let keys: Vec<_> = self.draw.view_cache.keys().filter(|k| k.0 == old).cloned().collect();
                        for k in keys {
                            if let Some(v) = self.draw.view_cache.remove(&k) {
                                self.stream.release_after_submit(gpu::Resource::TextureView(v));
                            }
                        }
                    }
                    let c = self.adapter.create_texture(&TextureDesc {
                        label: "feedback copy",
                        size: extent,
                        mip_level_count: levels.max(1),
                        sample_count: 1,
                        dimension: if is_3d { TextureDimension::D3 } else { TextureDimension::D2 },
                        format,
                        usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST,
                        view_formats: Vec::new(),
                    });
                    self.draw.feedback_copy_allocations += 1;
                    self.draw.feedback_copy_cache.insert(src, (c, epoch));
                    fresh = true;
                    c
                }
            };
            for l in 0..levels.max(1) {
                let w = (extent.width >> l).max(1);
                let h = (extent.height >> l).max(1);
                let d = if is_3d { (extent.depth_or_array_layers >> l).max(1) } else { extent.depth_or_array_layers };
                self.stream.command(Command::CopyTextureToTexture {
                    src: TextureCopy { texture: src, mip_level: l, origin: Origin3d::default(), aspect: TextureAspect::All },
                    dst: TextureCopy { texture: copy, mip_level: l, origin: Origin3d::default(), aspect: TextureAspect::All },
                    size: Extent3d { width: w, height: h, depth_or_array_layers: d },
                });
            }
            let _ = fresh;
            res.get_or_insert_with(HashMap::new).insert(name, copy);
        }
        res
    }

    /// The texture names of the GL targets of a layout's samplers (helper for callers that need to wait on them).
    #[allow(dead_code)]
    pub(crate) fn sampler_targets_of(layout: &ProgramLayout) -> Vec<GLenum> {
        layout.samplers.iter().map(|s| sampler_target(s.ty.dim.as_str(), s.ty.arrayed, s.ty.ms)).collect()
    }
}
