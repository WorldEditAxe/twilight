//! Module building helpers used by draws and dispatches: atomic counter ranges, image formats and merges, buffered
//! image regions. Ports `src/gl/programs/modules.ts` (the limit helpers are in `limits.rs`).
//!
//! Every function here takes the share group's tables (`t`) and runs under the caller's lock. Results are plain
//! data (`Send`): the layout and the textures are only read while the lock is held.

use std::collections::{BTreeMap, BTreeSet};

use gl_shader::image_codec::image_texel_bytes;
use gl_shader::linker::{ProgramImage, ProgramLayout};
use gl_shader::translator::ShaderStage;
use gl_shader::translator::stage_types::ImageAccessKind;
use gpu::Feature;

use crate::draw::lookup::texture_root;
use crate::enums::*;
use crate::formats::{view_class, StorageAccess};
use crate::share::ShareTables;
use crate::textures::ImageUnit;
use crate::Context;

/// Formats `texture-formats-tier1` makes usable as read-only / write-only storage textures (TS
/// `TIER1_STORAGE_FORMATS`).
pub const TIER1_STORAGE_FORMATS: [&str; 23] = [
    "r8unorm", "r8snorm", "r8uint", "r8sint", "rg8unorm", "rg8snorm", "rg8uint", "rg8sint", "r16uint", "r16sint", "r16float",
    "rg16uint", "rg16sint", "rg16float", "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat", "r16unorm", "r16snorm", "rg16unorm",
    "rg16snorm", "rgba16unorm", "rgba16snorm",
];

/// Formats `texture-formats-tier2` makes usable as read-write storage textures (TS `READ_WRITE_TIER2`).
const READ_WRITE_TIER2: [&str; 15] = [
    "r8unorm", "r8uint", "r8sint", "rgba8unorm", "rgba8uint", "rgba8sint", "r16uint", "r16sint", "r16float", "rgba16uint",
    "rgba16sint", "rgba16float", "rgba32uint", "rgba32sint", "rgba32float",
];

/// The result of [`Context::atomic_counter_ranges`].
#[derive(Clone, Debug, Default)]
pub struct AtomicRanges {
    /// Buffer index -> the first buffer index sharing its binding.
    pub alias: BTreeMap<i64, i64>,
    /// Buffer index -> word bias of its counters.
    pub bias: BTreeMap<i64, i64>,
    /// First buffer index of a group -> (byte offset, byte size) of the binding.
    pub range: BTreeMap<i64, (u64, u64)>,
}

/// The result of [`Context::image_merges`].
#[derive(Clone, Debug, Default)]
pub struct ImageMerges {
    /// Image index -> the first image of its group.
    pub alias: BTreeMap<i64, i64>,
    /// Images declared read-write.
    pub rw: BTreeSet<i64>,
}

/// A texture region a buffer-backed image accesses (TS `bufferedImageRegion` result; `layer` and `layers` count
/// emulated multisample layers, `pitch` is the row pitch in bytes).
#[derive(Clone, Debug)]
pub struct BufferedRegion {
    pub held: Option<crate::passes::HeldNorm>,
    /// The texture name.
    pub texture: u32,
    pub level: u32,
    pub layer: u32,
    pub layers: u32,
    pub w: u32,
    pub h: u32,
    pub pitch: u32,
    pub bytes: u32,
    pub per: u32,
    pub key: String,
    /// Rows of the mirror packed (`pitch` the bytes of a row, not a multiple of 256): a region whose 256-byte rows would not fit the device's
    /// bindings; its copies go through rows of 256-byte multiples (`Context::mirror_packed`).
    pub packed: bool,
}

impl BufferedRegion {
    /// Bytes of the mirror of the region.
    pub fn size(&self) -> u64 {
        u64::from(self.pitch) * u64::from(self.h) * u64::from(self.layers)
    }
}

/// How the mirror of a buffer-backed image larger than one storage buffer binding (or buffer) of the device is split: `(n, bytes)`, `n` buffers of
/// `bytes` (whole rows of the region; the last one smaller); `None` when one buffer holds it.
pub(crate) fn image_chunking(limits: &gpu::Limits, r: &BufferedRegion) -> Option<(u32, u64)> {
    let max = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let total = r.size();
    if total <= max || r.pitch == 0 {
        return None;
    }
    let bytes = (max / u64::from(r.pitch)) * u64::from(r.pitch);
    if bytes == 0 {
        return None;
    }
    Some((total.div_ceil(bytes) as u32, bytes))
}

fn image_dim_key(im: &ProgramImage) -> String {
    format!("{}:{}:{}:{}", im.ty.dim.as_str(), im.ty.arrayed, im.ty.ms, im.ty.s.as_str())
}

/// One image mirror in a pool: its bytes at `at`.
#[derive(Clone, Debug)]
pub(crate) struct PooledMirror {
    pub key: (u32, String),
    pub pool: u8,
    pub at: u64,
    pub bytes: u64,
    pub write: bool,
}

/// The pools of a program's buffer-backed images (see `gl_shader::linker::ModuleOptions::image_pool`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ImagePools {
    pub images: BTreeMap<i64, (u8, u64)>,
    pub sizes: [u64; 3],
    pub mirrors: Vec<PooledMirror>,
}

impl Context {
    /// Storage bindings of a stage's atomic counter buffers. Each is bound from the aligned offset below its range
    /// (the shader adds the word bias), covering the counters the program declares. Counter buffers whose binding
    /// points hold ranges of one buffer share one binding over all of them (alias: buffer index -> the first one;
    /// WebGPU rejects writable storage bindings of overlapping ranges in a synchronization scope, while GL allows
    /// them, and even the same counter through two binding points).
    pub(crate) fn atomic_counter_ranges(&self, t: &ShareTables, layout: &ProgramLayout, stage: ShaderStage) -> AtomicRanges {
        let mut out = AtomicRanges::default();
        let align = self.adapter.limits().min_storage_buffer_offset_alignment.max(1);
        // Groups by buffer, in order of first appearance: (buffer name, buffer indices, offsets).
        let mut groups: Vec<(u32, Vec<usize>, Vec<u64>)> = Vec::new();
        for (i, ac) in layout.atomic_counter_buffers.iter().enumerate() {
            let Some(bb) = self.indexed_binding_raw(GL_ATOMIC_COUNTER_BUFFER, ac.binding.max(0) as u32) else { continue };
            if t.buffers.get(bb.name).is_none() || !ac.vars.iter().any(|v| v.stage == stage) {
                continue;
            }
            match groups.iter_mut().find(|g| g.0 == bb.name) {
                Some(g) => {
                    g.1.push(i);
                    g.2.push(bb.offset);
                }
                None => groups.push((bb.name, vec![i], vec![bb.offset])),
            }
        }
        for (name, idx, offs) in groups {
            let size = t.buffers.get(name).map_or(0, |b| b.size);
            let start = offs.iter().copied().min().unwrap_or(0) / align * align;
            let end = idx.iter().zip(&offs).map(|(&i, &o)| o + (layout.atomic_counter_buffers[i].data_size.max(4) as u64)).max().unwrap_or(0);
            for (k, &i) in idx.iter().enumerate() {
                if k > 0 {
                    out.alias.insert(i as i64, idx[0] as i64);
                }
                if offs[k] != start {
                    out.bias.insert(i as i64, ((offs[k] - start) / 4) as i64);
                }
            }
            out.range.insert(idx[0] as i64, (start, size.min(end).saturating_sub(start)));
        }
        out
    }

    /// Images of one stage bound to the same texture image (GL allows aliasing image units): WebGPU rejects one
    /// texture bound as writable storage together with any other storage binding in a synchronization scope, so such
    /// images share one binding (alias: image index -> the first one), declared read-write when their accesses differ
    /// (when the format allows it; otherwise they stay separate).
    pub(crate) fn image_merges(&self, t: &ShareTables, layout: &ProgramLayout, stage: ShaderStage) -> ImageMerges {
        let mut out = ImageMerges::default();
        let imgs = &layout.images;
        if imgs.len() < 2 {
            return out;
        }
        let tier2 = self.adapter.features().has(Feature::TextureFormatsTier2);
        // Groups in order of first appearance.
        let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
        for (i, im) in imgs.iter().enumerate() {
            if im.buffered || im.size_only || !im.vars.iter().any(|v| v.stage == stage) {
                continue;
            }
            let Some((tex, u)) = self.image_unit_texture(t, im.unit) else { continue };
            let root = texture_root(t, tex);
            let f = self.effective_image_format(t, im);
            let key = format!("{}:{}:{}:{}:{}:{}", root.name, tex.name, u.level, if u.layered { "L".to_string() } else { u.layer.to_string() }, f, image_dim_key(im));
            match groups.iter_mut().find(|g| g.0 == key) {
                Some(g) => g.1.push(i),
                None => groups.push((key, vec![i])),
            }
        }
        for (_, g) in groups {
            if g.len() < 2 {
                continue;
            }
            let acc: BTreeSet<&str> = g.iter().map(|&i| imgs[i].access.as_str()).collect();
            if !acc.contains("write") && !acc.contains("read_write") {
                continue;
            }
            if acc.len() > 1 {
                let f = self.effective_image_format(t, &imgs[g[0]]);
                let r32 = matches!(f.as_str(), "r32float" | "r32uint" | "r32sint");
                if !(r32 || (tier2 && READ_WRITE_TIER2.contains(&f.as_str()))) {
                    continue;
                }
                out.rw.insert(g[0] as i64);
            }
            for &j in &g[1..] {
                out.alias.insert(j as i64, g[0] as i64);
            }
        }
        out
    }

    /// Images of a program bound to one texture region with different formats, element types or unsupported mixed accesses, one of them written
    /// (GL 4.6 8.26: formats of the same size are compatible, accesses through either see the same texels): storage
    /// textures cannot alias them, so the program would be relinked once with those images buffer-backed (one buffer
    /// per region; the program keeps its uniform values, units and bindings). Returns whether the program was relinked.
    pub(crate) fn upgrade_mixed_images(&mut self, prog: u32) -> bool {
        let share = self.share_ref();
        let need = {
            let t = share.lock();
            let tbl: &ShareTables = &t;
            let Some(p) = tbl.program_opt(prog) else { return false };
            let Some(l) = p.layout.as_ref() else { return false };
            if l.images.is_empty() || p.from_spirv || p.binary_snapshot.is_none() {
                return false;
            }
            let mut need: indexmap::IndexMap<ShaderStage, Vec<String>> = indexmap::IndexMap::new();
            let mut groups: Vec<(String, Vec<usize>)> = Vec::new();
            for (i, im) in l.images.iter().enumerate() {
                if im.buffered || im.size_only {
                    continue;
                }
                let Some((tex, u)) = self.image_unit_texture(tbl, im.unit) else { continue };
                // (A texture held in pieces, larger than the device's: no storage texture view has all of an image of it; its buffer mirror has.)
                // (Only a texture larger than the device's: a sparse one reports its pages as pieces too, and binds as storage itself.)
                let d = self.adapter.device_limits();
                let larger = u64::from(tex.width) > d.max_texture_dimension_2d
                    || u64::from(tex.height) > d.max_texture_dimension_2d
                    || (tex.target == GL_TEXTURE_3D && u64::from(tex.depth) > d.max_texture_dimension_3d)
                    || (tex.target != GL_TEXTURE_3D && u64::from(tex.depth) > d.max_texture_array_layers);
                if larger && tex.gpu.and_then(|g| self.adapter.texture_pieces(g)).is_some_and(|p| p.len() > 1) {
                    let base = im.gl_name.split(['.', '[']).next().unwrap_or("").to_string();
                    for v in &im.vars {
                        let e = need.entry(v.stage).or_default();
                        if !e.contains(&base) {
                            e.push(base.clone());
                        }
                    }
                    continue;
                }
                let key = format!("{}:{}:{}", texture_root(tbl, tex).name, tex.gpu_level(u.level.max(0) as u32), if u.layered { "L".to_string() } else { u.layer.to_string() });
                match groups.iter_mut().find(|g| g.0 == key) {
                    Some(g) => g.1.push(i),
                    None => groups.push((key, vec![i])),
                }
            }
            for (_, g) in groups {
                let fmt = |i: usize| self.effective_image_format(tbl, &l.images[i]);
                // (One image that a stage writes and another reads, in a format that cannot be bound for both.)
                if g.len() < 2 {
                    let f = fmt(g[0]);
                    let both = matches!(f.as_str(), "r32float" | "r32uint" | "r32sint") || (self.adapter.features().has(Feature::TextureFormatsTier2) && READ_WRITE_TIER2.contains(&f.as_str()));
                    if l.images[g[0]].access == ImageAccessKind::ReadWrite && !both {
                        let im = &l.images[g[0]];
                        let base = im.gl_name.split(['.', '[']).next().unwrap_or("").to_string();
                        for v in &im.vars {
                            need.entry(v.stage).or_default().push(base.clone());
                        }
                    }
                    continue;
                }
                if !g.iter().any(|&i| l.images[i].access != ImageAccessKind::Read) {
                    continue;
                }
                let kinds: BTreeSet<String> = g.iter().map(|&i| format!("{}:{:?}", fmt(i), l.images[i].ty.s)).collect();
                // Mixed access to one native storage texture needs a read-write binding.
                // Formats without that capability must use the shared buffer path instead.
                let accesses: BTreeSet<&str> = g.iter().map(|&i| l.images[i].access.as_str()).collect();
                let f = fmt(g[0]);
                let read_write_supported = matches!(f.as_str(), "r32float" | "r32uint" | "r32sint")
                    || (self.adapter.features().has(Feature::TextureFormatsTier2) && READ_WRITE_TIER2.contains(&f.as_str()));
                if kinds.len() < 2 && (accesses.len() < 2 || read_write_supported) {
                    continue;
                }
                // One buffer per region holds atomic<u32> or atomic<i32> words: r32i with other formats keeps the storage
                // texture path (stores merged after the draw, see imageMerges / imageAlias).
                if g.iter().map(|&i| fmt(i) == "r32sint").collect::<BTreeSet<bool>>().len() > 1 {
                    continue;
                }
                for &i in &g {
                    let im = &l.images[i];
                    let base = im.gl_name.split(['.', '[']).next().unwrap_or("").to_string();
                    for v in &im.vars {
                        need.entry(v.stage).or_default().push(base.clone());
                    }
                }
            }
            need
        };
        if need.is_empty() {
            return false;
        }
        let env = self.link_env();
        let mut t = share.lock();
        crate::compile_stack::on_compiler_stack(|| super::link::relink_buffered(&mut t, prog, &env, &need))
    }

    /// Texel layout of the buffer of a buffer-backed image (image-codec.ts): the bound storage's format when the
    /// unit's format is the texture's (also a fallback storage format, e.g. r16float for GL_R16), else the unit
    /// format's layout over the raw texels (formats compatible by size, GL 4.6 8.26).
    pub(crate) fn buffered_image_codec(&self, t: &ShareTables, im: &ProgramImage) -> String {
        let unit = self.image_unit_at(im.unit);
        let tex = unit.filter(|u| u.texture != 0).and_then(|u| t.textures.get(u.texture));
        // (The texture's own format is what its storage holds, whatever a multisampled image of it had to be.)
        let ui = unit.and_then(|u| tex.and_then(|x| x.format).filter(|f| f.internal == u.format).or_else(|| self.format_of(u.format)));
        let (Some(tex), Some(ui)) = (tex, ui) else { return im.format.clone() };
        let Some(info) = tex.format.as_ref() else { return im.format.clone() };
        // (A unit of a 16-bit normalized format held in floats, on a texture of another format: its GL texels, the bits it reinterprets.)
        if crate::formats::norm16_held(&ui).is_some() && ui.internal != info.internal {
            let c = crate::textures::alias::alias_key_of(&ui).as_str().to_string();
            if !im.formatless && image_texel_bytes(&im.format) == image_texel_bytes(&c) && im.format != ui.gpu.as_str() {
                return im.format.clone();
            }
            return c;
        }
        let c: String = if ui.gpu == info.gpu {
            info.gpu.as_str().to_string()
        } else if image_texel_bytes(ui.gpu.as_str()) == image_texel_bytes(info.gpu.as_str()) {
            ui.gpu.as_str().to_string()
        } else {
            im.format.clone()
        };
        // A format layout qualifier other than the unit's format of the same texel size (an r8ui image on a GL_R8
        // unit, Piglit large-tex): the texels are reinterpreted in the qualifier's format, as drivers do.
        if !im.formatless && ui.gpu.as_str() != im.format && image_texel_bytes(&im.format) == image_texel_bytes(&c) {
            return im.format.clone();
        }
        c
    }

    /// Why accesses through an image unit are invalid (read zero, write nothing; GL 4.6 8.26), `None` when valid:
    /// no texture, a level outside it, an incomplete texture (Mesa's rule: the base level alone at the base level,
    /// mipmap completeness at the other levels; not the sampling filters), a texture format of another size than the
    /// unit's.
    pub(crate) fn image_unit_invalid(&self, t: &ShareTables, unit: Option<ImageUnit>) -> Option<&'static str> {
        let Some(unit) = unit else { return Some("no texture is bound") };
        let tex = (unit.texture != 0).then(|| t.textures.get(unit.texture)).flatten();
        let Some(tex) = tex.filter(|x| x.gpu.is_some() && x.format.is_some()) else { return Some("no texture is bound") };
        let level = unit.level.max(0) as u32;
        if level >= tex.levels.max(1) {
            return Some("the level is outside the texture");
        }
        let base = tex.params.base_level.max(0) as u32;
        // GL 4.6 8.26: a level below the base level or above the max level is invalid, for immutable textures too
        // (their base and max levels clamped to the levels of the storage, GL 4.6 8.17).
        if tex.target != GL_TEXTURE_BUFFER {
            let max = tex.params.max_level.max(0) as u32;
            let (lo, hi) = if tex.immutable {
                let n = tex.view_of.map_or(tex.immutable_levels, |v| v.num_levels).max(1);
                let lo = base.min(n - 1);
                (lo, max.clamp(lo, n - 1))
            } else {
                (base, max)
            };
            if level < lo || level > hi {
                return Some("the level is outside the base and max levels of the texture");
            }
        }
        let complete = tex.target == GL_TEXTURE_BUFFER || tex.samples > 1 || tex.immutable || {
            let mut p = tex.params.clone();
            p.min_filter = if level == base { GL_NEAREST } else { GL_NEAREST_MIPMAP_NEAREST };
            level >= base && tex.is_complete(&p)
        };
        if !complete {
            return Some("the texture is incomplete");
        }
        let internal = if tex.target == GL_TEXTURE_BUFFER { tex.buffer.map_or(0, |b| b.internal_format) } else { tex.format.map_or(0, |f| f.internal) };
        let tc = view_class(internal);
        if tc.is_none() || tc != view_class(unit.format) {
            return Some("the texture format is not compatible with the unit format");
        }
        None
    }

    /// What the device's compute stage holds: the sizes of a workgroup, its invocations and its workgroup storage.
    pub(crate) fn compute_limits(&self) -> ([i64; 3], i64, i64) {
        let l = self.limits();
        ([l.max_compute_workgroup_size_x as i64, l.max_compute_workgroup_size_y as i64, l.max_compute_workgroup_size_z as i64], l.max_compute_invocations_per_workgroup as i64, l.max_compute_workgroup_storage_size as i64)
    }

    /// The storage blocks of a compute program that are members of one binding, as the device's storage buffers do not hold one binding for each of them next
    /// to what else the stage binds: per block, the bytes of its bound range and where in the binding it starts, and the bytes of the binding.
    pub(crate) fn block_pool_plan(&self, t: &ShareTables, prog: u32, stage: ShaderStage) -> Option<(BTreeMap<i64, (u64, u64)>, u64)> {
        let p = t.program_opt(prog)?;
        let l = p.layout.as_ref()?;
        let used: Vec<usize> = (0..l.storage_blocks.len()).filter(|&i| l.storage_blocks[i].vars.iter().any(|v| v.stage == stage)).collect();
        if used.is_empty() {
            return None;
        }
        // (A stage that vertex pulling can run as keeps four storage buffers for it.)
        let limit = self.limits().max_storage_buffers_per_shader_stage as usize;
        let limit = if matches!(stage, ShaderStage::Compute | ShaderStage::Fragment) { limit } else { limit.saturating_sub(4) };
        let images = match self.image_pools(t, prog) {
            Some(pools) => pools.sizes.iter().filter(|&&s| s > 0).count(),
            None => l.images.iter().filter(|im| im.buffered).count(),
        };
        // (The uniform blocks past the uniform buffers of the stage, beside the default block, are storage buffers.)
        let uniforms = (l.uniform_blocks.iter().filter(|b| b.vars.iter().any(|v| v.stage == stage)).count() + 1).saturating_sub(self.limits().max_uniform_buffers_per_shader_stage as usize);
        let others = images + usize::from(!l.atomic_counter_buffers.is_empty()) + uniforms;
        let over = (used.len() + others).checked_sub(limit).filter(|&n| n > 0)?;
        let mut blocks = BTreeMap::new();
        let mut at = 0u64;
        for &i in &used[used.len() - (over + 1).min(used.len())..] {
            let bp = p.ssbo_bindings.get(i).copied().unwrap_or(-1);
            let bytes = self.indexed_buffer(t, GL_SHADER_STORAGE_BUFFER, bp).map_or(0, |(bb, buf)| if bb.size < 0 { buf.size.saturating_sub(bb.offset) } else { (bb.size as u64).min(buf.size.saturating_sub(bb.offset)) });
            let bytes = bytes.max(l.storage_blocks[i].size.max(0) as u64);
            blocks.insert(i as i64, (bytes, at));
            at = (at + bytes).next_multiple_of(256);
        }
        Some((blocks, at.max(256)))
    }

    /// Whether a stage of the draw's programs has storage blocks of [`Context::block_pool_plan`].
    pub(crate) fn draw_has_block_pools(&self) -> bool {
        let stages = self.active_stages();
        let share = self.share_ref();
        let t = share.lock();
        [(stages.vs, ShaderStage::Vertex), (stages.fs, ShaderStage::Fragment), (stages.gs, ShaderStage::Geometry), (stages.tcs, ShaderStage::TessControl), (stages.tes, ShaderStage::TessEvaluation)]
            .iter()
            .any(|&(p, s)| p.is_some_and(|p| self.block_pool_plan(&t, p, s).is_some()))
    }

    /// The pools of the buffer-backed images of a program on a device whose storage buffers would not hold one binding per image: `None` where they do.
    pub(crate) fn image_pools(&self, t: &ShareTables, prog: u32) -> Option<ImagePools> {
        if self.limits().max_storage_buffers_per_shader_stage > 10 {
            return None;
        }
        let l = t.program_opt(prog)?.layout.as_ref()?;
        let mut pools = ImagePools::default();
        let mut slots: Vec<((u32, String), u8, u64)> = Vec::new();
        let buffered = l.images.iter().filter(|im| im.buffered).count();
        if buffered < 2 {
            return None;
        }
        for (i, im) in l.images.iter().enumerate() {
            if !im.buffered {
                continue;
            }
            let write = im.access != ImageAccessKind::Read;
            let pool = if !write { 2u8 } else if im.format == "r32sint" { 1 } else { 0 };
            let Some(r) = self.buffered_image_region(t, im) else {
                // (Accesses read zero and write nothing: the zero dimensions of its state keep them out of the pool.)
                pools.images.insert(i as i64, (pool, 0));
                continue;
            };
            // (Larger than a binding: bindings of its own, `image_chunking`.)
            if image_chunking(self.adapter.device_limits(), &r).is_some() || r.packed {
                continue;
            }
            let key = (r.texture, r.key.clone());
            let first = match slots.iter().find(|s| s.0 == key && s.1 == pool) {
                Some(s) => s.2,
                None => {
                    let at = pools.sizes[usize::from(pool)];
                    let bytes = u64::from(r.pitch) * u64::from(r.h) * u64::from(r.layers);
                    pools.sizes[usize::from(pool)] = (at + bytes).next_multiple_of(256);
                    pools.mirrors.push(PooledMirror { key: key.clone(), pool, at, bytes, write });
                    slots.push((key, pool, at));
                    at
                }
            };
            pools.images.insert(i as i64, (pool, first / 4));
        }
        Some(pools)
    }

    /// Texture region a buffer-backed image accesses (`None`: accesses read zero and write nothing, GL 4.6 8.26: no
    /// texture, an incomplete one, a level / layer outside it, a texel size other than the unit format's).
    pub(crate) fn buffered_image_region(&self, t: &ShareTables, im: &ProgramImage) -> Option<BufferedRegion> {
        let unit = self.image_unit_at(im.unit)?;
        let tex = (unit.texture != 0).then(|| t.textures.get(unit.texture)).flatten()?;
        let info = tex.format.as_ref()?;
        tex.gpu?;
        // (Wrapped multisample storage, sample slots side by side: the mirror copies follow its layout, `MirrorWork::wrap`.)
        let bytes = image_texel_bytes(&self.buffered_image_codec(t, im));
        let ui = Some(*info).filter(|f| f.internal == unit.format).or_else(|| self.format_of(unit.format));
        // (A 16-bit normalized texture held in 32-bit floats, through a unit of another format of its GL size: the buffer holds its GL texels.)
        let held = crate::formats::norm16_held(info).filter(|h| h.n * 2 == bytes && bytes != info.bytes_per_texel);
        let layered_target = matches!(
            tex.target,
            GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_3D | GL_TEXTURE_CUBE_MAP | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY
        );
        let ulayer = if layered_target { unit.layer.max(0) as u32 } else { 0 };
        // (A level of a 3D texture bound without `layered`: one of its slices, a 2D image, GL 4.6 8.26.)
        let non_layered = !unit.layered && tex.target != GL_TEXTURE_BUFFER;
        let lv = unit.level.max(0) as u32;
        let unit_depth = if tex.target == GL_TEXTURE_3D { (tex.depth >> lv).max(1) } else { tex.depth.max(1) };
        let valid = self.image_unit_invalid(t, Some(unit)).is_none()
            && bytes > 0
            && (info.bytes_per_texel == bytes || held.is_some())
            && ui.is_some_and(|u| crate::formats::norm16_held(&u).filter(|_| u.internal != info.internal).map_or(u.bytes_per_texel, |h| h.n * 2) == bytes)
            && !info.depth
            && !info.stencil
            && info.compressed.is_none()
            && !(non_layered && ulayer >= unit_depth);
        if !valid {
            return None;
        }
        let level = unit.level.max(0) as u32;
        let w = (tex.width >> level).max(1);
        let h = (tex.height >> level).max(1);
        let all = unit.layered;
        // Emulated multisample textures: every sample is a layer.
        let per = crate::draw::ms_emulation::ms_emu_of(self, t, tex).max(1);
        let base_layers = if all { if tex.target == GL_TEXTURE_3D { (tex.depth >> level).max(1) } else { tex.depth } } else { 1 };
        let layers = base_layers * per;
        let layer = if all { 0 } else { ulayer } * per;
        let padded = (w * bytes).div_ceil(256) * 256;
        let tight = (w * bytes).next_multiple_of(4);
        let d = self.adapter.device_limits();
        let max = d.max_storage_buffer_binding_size.min(d.max_buffer_size);
        // (Not r32 images: their atomics address the rows by the pitch of the image state.)
        let r32 = matches!(im.format.as_str(), "r32uint" | "r32sint" | "r32float");
        let packed = !r32 && held.is_none() && tight != padded && u64::from(padded) * u64::from(h) * u64::from(layers) > max;
        let pitch = if packed { tight } else { padded };
        Some(BufferedRegion { texture: tex.name, level, layer, layers, w, h, pitch, bytes, per, held, key: format!("{level}:{layer}:{layers}:{bytes}"), packed })
    }

    /// WGSL storage format of an image: the declared one, or the bound texture's for format-less images and for
    /// write-only images declared with another format of the same type (undefined in GL; drivers convert typed
    /// stores to the texture's format, which KHR-GL46 shader_ballot_tests rely on: rgba32f images bound to RGBA8
    /// textures).
    pub(crate) fn effective_image_format(&self, t: &ShareTables, im: &ProgramImage) -> String {
        if im.formatless {
            return self.formatless_image_format(t, im);
        }
        // (A multisampled image held in another format than a single-sampled one of its format.)
        if !im.buffered {
            if let Some(u) = self.image_unit_at(im.unit) {
                let held = (u.texture != 0).then(|| t.textures.get(u.texture)).flatten().filter(|x| x.samples > 1).and_then(|x| x.format).filter(|f| f.internal == u.format);
                if let Some(f) = held.filter(|f| self.format_of(u.format).is_some_and(|o| o.gpu != f.gpu)) {
                    return f.gpu.as_str().to_string();
                }
            }
        }
        if im.access == ImageAccessKind::Write && !im.buffered && !im.size_only {
            // (Only when the unit's format is the texture's: other unit formats reinterpret the texel bits.)
            if let Some(u) = self.image_unit_at(im.unit) {
                let tex = (u.texture != 0).then(|| t.textures.get(u.texture)).flatten();
                let lf = tex.and_then(|x| x.level_info(u.level.max(0) as u32).or_else(|| x.level_info(0))).map(|l| l.internal_format);
                if lf == Some(u.format) {
                    return self.formatless_image_format(t, im);
                }
            }
        }
        im.format.clone()
    }

    /// WGSL storage format of a format-less image: the bound texture's, when it can be stored to with the image's
    /// type.
    pub(crate) fn formatless_image_format(&self, t: &ShareTables, im: &ProgramImage) -> String {
        let info = self.image_unit_texture(t, im.unit).and_then(|(tex, _)| tex.format);
        let Some(info) = info else { return im.format.clone() };
        if info.depth || info.stencil || info.compressed.is_some() {
            return im.format.clone();
        }
        // 'texture-formats-tier1' makes the 8/16-bit one- and two-channel, rgb10a2 and rg11b10 formats storable.
        if info.storage_access == StorageAccess::None
            && !(self.adapter.features().has(Feature::TextureFormatsTier1) && TIER1_STORAGE_FORMATS.contains(&info.gpu.as_str()))
        {
            return im.format.clone();
        }
        let kind = match info.kind {
            crate::formats::ComponentKind::Sint => "int",
            crate::formats::ComponentKind::Uint => "uint",
            _ => "float",
        };
        if kind == im.ty.s.as_str() {
            info.gpu.as_str().to_string()
        } else {
            im.format.clone()
        }
    }
}
