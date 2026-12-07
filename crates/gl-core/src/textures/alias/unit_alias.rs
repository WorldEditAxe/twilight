//! Alias groups for the draw path (second half of `src/gl/textures/aliasing.ts`): the copies of a storage in the
//! format of an image unit (`imageAlias`), in the format of the other signedness for integer samplers (`signAlias`,
//! `widenIntegerTexels`, `unpackRgb10a2`), and the merge of several copies written by one draw
//! (`planAliasMerges`, `commitAliasWrites`).
//!
//! A draw prepares them before its pass opens (`draw/images.rs`, `Context::update_image_states` /
//! `prepare_buffered_images`): [`Context::image_alias`] / [`Context::sign_alias`] with `prepare`, which refresh the
//! copy from the newest one (copies are encoded then) and note written copies in `DrawState::alias_writes`; the
//! bindings ask for the copies again without `prepare` and only create views.

use std::collections::BTreeSet;

use gpu::{buffer_usage, texture_usage, BufferCopy, Command, Extent3d, Origin3d, TextureAspect, TextureCopy, TextureDimension, TextureFormat, TextureId};

use super::{alias_key, alias_key_of, image_copy_key, lock, AliasMember, RootGeom};
use crate::draw::emu_util::{Dispatch, RawBinding};
use crate::enums::*;
use crate::share::ShareTables;
use crate::types::GLenum;
use crate::Context;

/// Bytes per texel of an uncompressed color format (TS `texelBytes`).
pub(crate) fn texel_bytes(f: TextureFormat) -> u32 {
    let s = f.as_str();
    if s.starts_with("rgba32") || s.starts_with("rgb32") {
        16
    } else if s.starts_with("rg32") || s.starts_with("rgba16") {
        8
    } else if ["r32", "rg16", "rgba8", "bgra8", "rgb10a2", "rg11b10", "rgb9e5"].iter().any(|p| s.starts_with(p)) {
        4
    } else if s.starts_with("r16") || s.starts_with("rg8") {
        2
    } else {
        1
    }
}

/// Internal format of the other signedness with the same storage layout (`SIGN_FLIP_FORMAT`): 8 / 16-bit formats
/// map to the 32-bit format (channels zero- or sign-extended from the texture's type, widened); RGB10_A2UI has no
/// signed twin: its channels are unpacked into RGBA16I.
fn sign_flip_format(key: TextureFormat) -> Option<GLenum> {
    Some(match key.as_str() {
        "r8sint" | "r16sint" | "r32sint" => GL_R32UI,
        "r8uint" | "r16uint" | "r32uint" => GL_R32I,
        "rg8sint" | "rg16sint" | "rg32sint" => GL_RG32UI,
        "rg8uint" | "rg16uint" | "rg32uint" => GL_RG32I,
        "rgba8sint" | "rgba16sint" | "rgba32sint" => GL_RGBA32UI,
        "rgba8uint" | "rgba16uint" | "rgba32uint" => GL_RGBA32I,
        "rgb10a2uint" => GL_RGBA16I,
        _ => return None,
    })
}

/// A written copy group's levels and copies, planned before the draw and encoded after it.
#[derive(Debug)]
struct MergeRegion {
    level: u32,
    size: Extent3d,
    bpr: u32,
    pre: gpu::BufferId,
    bytes: u64,
}

#[derive(Debug)]
struct MergeGroup {
    member: AliasMember,
    keys: Vec<TextureFormat>,
    regions: Vec<MergeRegion>,
}

/// The merge `planAliasMerges` returns as `after`: encoded after the draw / dispatch.
#[derive(Debug)]
pub(crate) struct AliasMergePlan {
    merges: Vec<MergeGroup>,
}

fn group_id(m: &AliasMember) -> usize {
    std::sync::Arc::as_ptr(&m.group) as usize
}

impl Context {
    /// Makes sure the storage of texture `name` has an alias group (the root and every view of the storage join
    /// it) and returns the texture's membership (TS `aliasTexture`'s group lookup / creation).
    fn ensure_alias_member(t: &mut ShareTables, name: u32) -> Option<AliasMember> {
        let tex = t.textures.get(name)?;
        if let Some(m) = &tex.alias {
            return Some(m.clone());
        }
        let geom: RootGeom = tex.root_geom?;
        let m = AliasMember::new_group(geom);
        let members: Vec<u32> = t.textures.iter().filter(|(_, x)| x.root_geom.is_some_and(|g| g.gpu == geom.gpu)).map(|(n, _)| n).collect();
        for n in members {
            if let Some(x) = t.textures.get_mut(n) {
                let key = alias_key_of(&x.format.unwrap_or(geom.info));
                x.alias = Some(m.with_key(key));
            }
        }
        t.textures.get(name).and_then(|x| x.alias.clone())
    }

    /// Image unit format different from the texture's (same texel size, GL 4.6 8.26 compatibility by size): the
    /// bit-synchronized copy of the storage in that format (the newest of the group when written) (TS
    /// `imageAlias`). `None` when the formats cannot be reinterpreted this way. `prepare` encodes the refresh copy
    /// (only before the draw's pass opens) and notes a written copy.
    pub(crate) fn image_alias(&mut self, t: &mut ShareTables, name: u32, unit_format: GLenum, format: TextureFormat, write: bool, prepare: bool) -> Option<TextureId> {
        let mut info = self.format_of(unit_format);
        // A format layout qualifier other than the unit's format of the same texel size (an r8ui image on a GL_R8
        // unit, Piglit large-tex): the texels are reinterpreted in the qualifier's format, as drivers do.
        if let Some(i) = info.filter(|i| i.gpu != format) {
            let q = crate::textures::IMAGE_UNIT_FORMATS.iter().filter_map(|&f| self.format_of(f)).find(|x| x.gpu == format);
            info = q.filter(|q| q.bytes_per_texel == i.bytes_per_texel);
        }
        let info = info.filter(|i| i.gpu == format)?;
        {
            let tex = t.textures.get(name)?;
            let ti = tex.format?;
            // (A 16-bit normalized texture held in floats: the texel of the format it stands for.)
            let texel = crate::formats::norm16_held(&ti).map_or(ti.bytes_per_texel, |h| h.n * 2);
            let unit_texel = crate::formats::norm16_held(&info).map_or(info.bytes_per_texel, |h| h.n * 2);
            if unit_texel != texel
                || ti.depth
                || ti.stencil
                || ti.compressed.is_some()
                || info.compressed.is_some()
                || tex.samples > 1
                || crate::draw::ms_emulation::ms_emu_of(self, t, tex) > 0
            {
                return None;
            }
        }
        let member = Self::ensure_alias_member(t, name)?;
        // (16-bit normalized formats held in floats: the unorm and snorm floats mean other bits, each has a copy of its own.)
        let key = if crate::formats::norm16_held(&info).is_some() { alias_key_of(&info) } else { image_copy_key(lock(&member.group).geom.info.gpu, info.gpu) };
        let id = self.alias_texture_as(&member, &info, key);
        if self.storage_usage(&info, false) & texture_usage::STORAGE_BINDING == 0 {
            return None;
        }
        if !prepare {
            return Some(id);
        }
        let m = member.with_key(key);
        self.alias_sync_key(&m);
        // Written: the copy becomes the newest once the draw / dispatch is encoded (see `prepare_buffered_images`).
        if write {
            self.note_alias_write(m);
        }
        Some(id)
    }

    /// Integer texture sampled through a sampler of the other signedness (isampler* on an unsigned texture or
    /// usampler* on a signed one): drivers return the texel bits, so the bit-synchronized copy of the storage in the
    /// format of the other signedness is sampled (WebGPU views cannot reinterpret sint / uint) (TS `signAlias`).
    /// `prepare` refreshes the copy (encodes copies: only before the draw's pass opens). The copy and its format.
    pub(crate) fn sign_alias(&mut self, t: &mut ShareTables, name: u32, prepare: bool) -> Option<(TextureId, TextureFormat)> {
        let (key, target) = {
            let tex = t.textures.get(name)?;
            let ti = tex.format?;
            if ti.depth || ti.stencil || ti.compressed.is_some() || tex.samples > 1 || crate::draw::ms_emulation::ms_emu_of(self, t, tex) > 0 || tex.target == GL_TEXTURE_BUFFER {
                return None;
            }
            (alias_key(ti.gpu), tex.target)
        };
        let _ = target;
        let other = sign_flip_format(key)?;
        let info = self.format_of(other)?;
        let member = Self::ensure_alias_member(t, name)?;
        let id = self.alias_texture(&member, &info);
        if prepare {
            let m = member.with_key(alias_key(info.gpu));
            self.alias_sync_key(&m);
        }
        Some((id, info.gpu))
    }

    /// Notes a copy written by the draw being prepared.
    pub(crate) fn note_alias_write(&mut self, m: AliasMember) {
        if !self.draw.alias_writes.iter().any(|w| group_id(w) == group_id(&m) && w.key == m.key) {
            self.draw.alias_writes.push(m);
        }
    }

    /// Notes a GPU level of an alias group written through an image unit by the draw being prepared.
    pub(crate) fn note_alias_level(&mut self, m: &AliasMember, level: u32) {
        let id = group_id(m);
        match self.draw.alias_levels.iter_mut().find(|(g, _)| *g == id) {
            Some((_, set)) => {
                set.insert(level);
            }
            None => self.draw.alias_levels.push((id, BTreeSet::from([level]))),
        }
    }

    /// Makes written storage copies the newest of their groups (TS `commitAliasWrites`).
    pub(crate) fn commit_alias_writes(&mut self, writes: &[AliasMember]) {
        for m in writes {
            let mut g = lock(&m.group);
            g.latest += 1;
            let latest = g.latest;
            if let Some(c) = g.copies.iter_mut().find(|c| c.key == m.key) {
                c.version = latest;
            }
            g.latest_key = m.key;
        }
    }

    /// One draw / dispatch writing several storage copies of an alias group (image units of different formats on one
    /// texture, GL 4.6 8.26): each copy only holds its own unit's stores, so instead of the last copy winning, the
    /// words that changed in each written copy are merged into the first one. Snapshots the pre-draw contents now
    /// (before the pass opens) and returns the writes left to commit plus the merge to encode after the draw (TS
    /// `planAliasMerges`).
    pub(crate) fn plan_alias_merges(&mut self, writes: Vec<AliasMember>) -> (Vec<AliasMember>, Option<AliasMergePlan>) {
        let mut by_group: Vec<(AliasMember, Vec<TextureFormat>)> = Vec::new();
        for w in &writes {
            match by_group.iter_mut().find(|(m, _)| group_id(m) == group_id(w)) {
                Some((_, keys)) => {
                    if !keys.contains(&w.key) {
                        keys.push(w.key);
                    }
                }
                None => by_group.push((w.clone(), vec![w.key])),
            }
        }
        let mut merges: Vec<MergeGroup> = Vec::new();
        for (member, keys) in by_group {
            let levels = self.draw.alias_levels.iter().find(|(g, _)| *g == group_id(&member)).map(|(_, l)| l.clone()).unwrap_or_default();
            if keys.len() < 2 || levels.is_empty() {
                continue;
            }
            let geom = lock(&member.group).geom;
            let Some(base) = member.copy_of(keys[0]) else { continue };
            let tb = texel_bytes(keys[0]);
            if keys.iter().any(|&k| texel_bytes(k) != tb) {
                continue;
            }
            // Every written copy is current at this point (synchronized when bound): snapshot one of them.
            self.end_pass();
            let mut regions = Vec::new();
            for level in levels {
                if level >= geom.levels {
                    continue;
                }
                let w = (geom.size.width >> level).max(1);
                let h = (geom.size.height >> level).max(1);
                let d = if geom.dimension == TextureDimension::D3 { (geom.size.depth_or_array_layers >> level).max(1) } else { geom.size.depth_or_array_layers };
                let bpr = (u64::from(w) * u64::from(tb)).next_multiple_of(256) as u32;
                let size = Extent3d { width: w, height: h, depth_or_array_layers: d };
                let bytes = u64::from(bpr) * u64::from(h) * u64::from(d);
                let pre = self.stream.temp_buffer("image alias merge (before)", bytes, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
                self.stream.command(Command::CopyTextureToBuffer {
                    src: TextureCopy { texture: base, mip_level: level, origin: Origin3d::default(), aspect: TextureAspect::All },
                    dst: BufferCopy { buffer: pre, offset: 0, bytes_per_row: bpr, rows_per_image: h },
                    size,
                });
                regions.push(MergeRegion { level, size, bpr, pre, bytes });
            }
            merges.push(MergeGroup { member, keys, regions });
        }
        self.draw.alias_levels.clear();
        if merges.is_empty() {
            return (writes, None);
        }
        let rest = writes.into_iter().filter(|w| !merges.iter().any(|m| group_id(&m.member) == group_id(w))).collect();
        (rest, Some(AliasMergePlan { merges }))
    }

    /// Encodes the merge of [`Context::plan_alias_merges`] after the draw / dispatch: the words each written copy
    /// changed go into the first one, which becomes the newest of its group.
    pub(crate) fn encode_alias_merges(&mut self, plan: AliasMergePlan) {
        self.end_pass();
        for m in plan.merges {
            let Some(base) = m.member.copy_of(m.keys[0]) else { continue };
            for r in &m.regions {
                let res = self.stream.temp_buffer("image alias merge (result)", r.bytes, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
                self.stream.command(Command::CopyBufferToBuffer { src: r.pre, src_offset: 0, dst: res, dst_offset: 0, size: r.bytes });
                let layout = BufferCopy { buffer: res, offset: 0, bytes_per_row: r.bpr, rows_per_image: r.size.height };
                let mut curs = Vec::new();
                for &k in &m.keys {
                    let Some(tex) = m.member.copy_of(k) else { continue };
                    let cur = self.stream.temp_buffer("image alias merge (copy)", r.bytes, buffer_usage::STORAGE | buffer_usage::COPY_DST);
                    self.stream.command(Command::CopyTextureToBuffer {
                        src: TextureCopy { texture: tex, mip_level: r.level, origin: Origin3d::default(), aspect: TextureAspect::All },
                        dst: BufferCopy { buffer: cur, ..layout },
                        size: r.size,
                    });
                    curs.push(cur);
                }
                let groups = ((r.bytes / 4).div_ceil(64)) as u32;
                let gx = groups.clamp(1, 65535);
                for cur in curs {
                    self.run_raw_compute(
                        "alias-merge",
                        "image alias merge",
                        || {
                            gl_shader::tag_wgsl!(
                                "compute pass after a draw or dispatch that wrote through several copies of one texture (an alias \
                                 group): the words each written copy changed go into the first copy, which becomes the newest of its \
                                 group.",
                                "@group(0) @binding(0) var<storage, read> pre: array<u32>;
@group(0) @binding(1) var<storage, read> cur: array<u32>;
@group(0) @binding(2) var<storage, read_write> res: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
  let i = g.x + g.y * n.x * 64u;
  if (i >= arrayLength(&res)) { return; }
  let v = cur[i];
  if (v != pre[i]) { res[i] = v; }
}"
                            )
                        },
                        &[RawBinding::ro(0, r.pre), RawBinding::ro(1, cur), RawBinding::rw(2, res)],
                        Dispatch::Groups(gx, groups.div_ceil(gx).max(1)),
                    );
                }
                self.stream.command(Command::CopyBufferToTexture {
                    src: layout,
                    dst: TextureCopy { texture: base, mip_level: r.level, origin: Origin3d::default(), aspect: TextureAspect::All },
                    size: r.size,
                });
            }
            let mut g = lock(&m.member.group);
            g.latest += 1;
            let latest = g.latest;
            if let Some(c) = g.copies.iter_mut().find(|c| c.key == m.keys[0]) {
                c.version = latest;
            }
            g.latest_key = m.keys[0];
        }
    }

    /// The copy of `src` in a format of another texel size (the sign alias of an 8 / 16-bit integer texture, widened
    /// to 32 bits, or of RGB10_A2UI, unpacked into rgba16sint) (TS `aliasSync`'s non-bit-copy branch). Every level
    /// and layer; `src` is any alias of the storage (the raw bits are the same).
    pub(super) fn convert_alias_texels(&mut self, src: TextureId, src_key: TextureFormat, dst: TextureId, dst_key: TextureFormat, geom: &RootGeom) {
        if dst_key.as_str() == "rgba16sint" {
            self.unpack_rgb10a2(src, src_key, dst, geom);
        } else {
            self.widen_integer_texels(src, src_key, dst, dst_key, geom);
        }
    }

    pub(super) fn mip_extent(geom: &RootGeom, l: u32) -> Extent3d {
        let w = (geom.size.width >> l).max(1);
        let h = (geom.size.height >> l).max(1);
        let d = if geom.dimension == TextureDimension::D3 { (geom.size.depth_or_array_layers >> l).max(1) } else { geom.size.depth_or_array_layers };
        Extent3d { width: w, height: h, depth_or_array_layers: d }
    }

    /// The copy of an 8 / 16-bit integer texture in the 32-bit format of the other signedness: each channel zero-
    /// extended (from an unsigned texture) or sign-extended (from a signed one), as drivers return the texel value of
    /// the texture's own type and the shader reinterprets its 32 bits (TS `widenIntegerTexels`).
    fn widen_integer_texels(&mut self, src: TextureId, src_key: TextureFormat, dst: TextureId, dst_key: TextureFormat, geom: &RootGeom) {
        let ds = dst_key.as_str();
        let chans: u32 = if ds.starts_with("rgba") {
            4
        } else if ds.starts_with("rg") {
            2
        } else {
            1
        };
        let sb = texel_bytes(src_key);
        let bits = sb * 8 / chans;
        if bits != 8 && bits != 16 {
            return;
        }
        let sext = u32::from(ds.ends_with("uint"));
        self.end_pass();
        let tc = |texture, mip_level| TextureCopy { texture, mip_level, origin: Origin3d::default(), aspect: TextureAspect::All };
        for l in 0..geom.levels {
            let size = Self::mip_extent(geom, l);
            let (w, h) = (size.width, size.height);
            let src_row = (u64::from(w) * u64::from(sb)).next_multiple_of(256) as u32;
            let dst_row = (u64::from(w) * u64::from(chans) * 4).next_multiple_of(256) as u32;
            let rows = h * size.depth_or_array_layers;
            let usage = buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST;
            let a = self.stream.temp_buffer("integer widen (packed)", u64::from(src_row) * u64::from(rows), usage);
            let b = self.stream.temp_buffer("integer widen (wide)", u64::from(dst_row) * u64::from(rows), usage);
            let u = self.temp_words("integer widen (params)", buffer_usage::UNIFORM, &[w * chans, rows, src_row / 4, dst_row / 4, bits, sext, 0, 0]);
            self.stream.command(Command::CopyTextureToBuffer { src: tc(src, l), dst: BufferCopy { buffer: a, offset: 0, bytes_per_row: src_row, rows_per_image: h }, size });
            self.run_raw_compute(
                "alias-widen",
                "integer texel widen",
                || {
                    gl_shader::tag_wgsl!(
                        "compute pass of integer texture aliasing: makes the copy of an 8 or 16-bit integer texture in the \
                         32-bit format of the other signedness, extending each channel with zeros (unsigned source) or with \
                         its sign (signed source), as drivers return the texel value of the texture's own type.",
                        "struct P { n: u32, rows: u32, srcRow: u32, dstRow: u32, bits: u32, sext: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let row = g.y + g.z * 65535u;
  if (g.x >= p.n || row >= p.rows) { return; }
  let bit = g.x * p.bits;
  var v = (src[row * p.srcRow + bit / 32u] >> (bit % 32u)) & ((1u << p.bits) - 1u);
  if (p.sext != 0u) { v = bitcast<u32>(bitcast<i32>(v << (32u - p.bits)) >> (32u - p.bits)); }
  dst[row * p.dstRow + g.x] = v;
}"
                    )
                },
                &[RawBinding::uniform(0, u), RawBinding::ro(1, a), RawBinding::rw(2, b)],
                Dispatch::Groups3((w * chans).div_ceil(64), rows.min(65535), rows.div_ceil(65535)),
            );
            self.stream.command(Command::CopyBufferToTexture { src: BufferCopy { buffer: b, offset: 0, bytes_per_row: dst_row, rows_per_image: h }, dst: tc(dst, l), size });
        }
    }

    /// The signed copy of an RGB10_A2UI texture: no 32-bit signed 10/10/10/2 format exists, so the channels are
    /// unpacked from the texel words into rgba16sint (TS `unpackRgb10a2`).
    fn unpack_rgb10a2(&mut self, src: TextureId, src_key: TextureFormat, dst: TextureId, geom: &RootGeom) {
        if texel_bytes(src_key) != 4 {
            return;
        }
        self.end_pass();
        let tc = |texture, mip_level| TextureCopy { texture, mip_level, origin: Origin3d::default(), aspect: TextureAspect::All };
        for l in 0..geom.levels {
            let size = Self::mip_extent(geom, l);
            let (w, h) = (size.width, size.height);
            let src_row = (u64::from(w) * 4).next_multiple_of(256) as u32;
            let dst_row = (u64::from(w) * 8).next_multiple_of(256) as u32;
            let rows = h * size.depth_or_array_layers;
            let usage = buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST;
            let a = self.stream.temp_buffer("rgb10a2uint unpack (packed)", u64::from(src_row) * u64::from(rows), usage);
            let b = self.stream.temp_buffer("rgb10a2uint unpack (unpacked)", u64::from(dst_row) * u64::from(rows), usage);
            let u = self.temp_words("rgb10a2uint unpack (params)", buffer_usage::UNIFORM, &[w, rows, src_row / 4, dst_row / 4]);
            self.stream.command(Command::CopyTextureToBuffer { src: tc(src, l), dst: BufferCopy { buffer: a, offset: 0, bytes_per_row: src_row, rows_per_image: h }, size });
            self.run_raw_compute(
                "alias-unpack-rgb10a2",
                "rgb10a2uint unpack",
                || {
                    gl_shader::tag_wgsl!(
                        "compute pass of integer texture aliasing: unpacks the 10/10/10/2 channels of RGB10_A2UI texels into \
                         an rgba16sint copy, because no signed 10/10/10/2 format exists.",
                        "struct P { w: u32, rows: u32, srcRow: u32, dstRow: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let row = g.y + g.z * 65535u;
  if (g.x >= p.w || row >= p.rows) { return; }
  let v = src[row * p.srcRow + g.x];
  let o = row * p.dstRow + 2u * g.x;
  dst[o] = (v & 0x3ffu) | (((v >> 10u) & 0x3ffu) << 16u);
  dst[o + 1u] = ((v >> 20u) & 0x3ffu) | ((v >> 30u) << 16u);
}"
                    )
                },
                &[RawBinding::uniform(0, u), RawBinding::ro(1, a), RawBinding::rw(2, b)],
                Dispatch::Groups3(w.div_ceil(64), rows.min(65535), rows.div_ceil(65535)),
            );
            self.stream.command(Command::CopyBufferToTexture { src: BufferCopy { buffer: b, offset: 0, bytes_per_row: dst_row, rows_per_image: h }, dst: tc(dst, l), size });
        }
    }
}
