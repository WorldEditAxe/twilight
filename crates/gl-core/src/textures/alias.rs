//! Texture alias groups (port of `src/gl/textures/aliasing.ts`): one storage seen in several texel formats.
//!
//! WebGPU texture views reinterpret only sRGB / linear pairs, so a `glTextureView` to another format of the same
//! view class (RGBA8 as RGBA8UI, R32F as R32UI, ...) keeps one GPU texture per format and synchronizes them by bit
//! copies. The root texture and all its views form a group; each copy carries a version, and the copy last written
//! is the *latest* one. A copy is refreshed from the latest one when it is about to be read or partly written.
//!
//! The TS engine syncs inside the `gpu` getter of its texture objects. Here `Texture::gpu` is a plain field, so
//! the sync points are explicit calls on the commands that touch the storage:
//! * [`Context::alias_sync`] before the GPU reads a texture's `gpu` (readbacks, copies, sampling, attachments);
//! * [`Context::alias_write`] before the GPU (or an upload) writes it: syncs the copy, then makes it the latest.
//!
//! Hooked outside the draw path: uploads, mipmaps, copy_image, glGet(Compressed)TexImage, compressed uploads, the
//! emulated compressed copies, `glCopyTex(Sub)Image` (write) and framebuffer attachments (`resolve_image` syncs,
//! `fb_targets` writes: clears, blits, draws). Draw-path sites of the TS for phase 4: sampling reads through the
//! `gpu` getter (`textureView` in draw/bindings.ts), storage image units (`texWrite` in draw/images.ts, then
//! `commitAliasWrites` after the dispatch / draw and the merge of written copies), and `aliasTexture` for the
//! sign aliases of integer samplers (draw/bindings.ts).
//!
//! The draw path's parts (`imageAlias`, `signAlias` with the widening / unpacking of differently sized copies,
//! `planAliasMerges`, `commitAliasWrites`) are in `alias/unit_alias.rs`.

use std::sync::{Arc, Mutex};

use gpu::{
    buffer_usage, BufferCopy, Command, Extent3d, Origin3d, TextureAspect, TextureCopy, TextureDesc, TextureDimension, TextureFormat,
    TextureId,
};

mod unit_alias;

pub(crate) use unit_alias::{texel_bytes, AliasMergePlan};

use super::object::Texture;
use super::storage::srgb_pair;
use crate::formats::FormatInfo;
use crate::Context;

/// Largest staging buffer of a format reinterpretation copy: large images go through it in bands of rows.
const COPY_BYTES: u64 = 32 << 20;

/// The geometry of a storage (kept by the root and every view of it: the root may be deleted before a group exists).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RootGeom {
    /// The GPU texture of the root format.
    pub gpu: TextureId,
    pub info: FormatInfo,
    /// Level-0 GPU size (compressed formats: padded to whole blocks).
    pub size: Extent3d,
    pub levels: u32,
    pub dimension: TextureDimension,
}

/// The storage key of a GPU format in a group: sRGB pairs share one GPU texture.
pub(crate) fn alias_key(f: TextureFormat) -> TextureFormat {
    match f.as_str().strip_suffix("-srgb") {
        Some(linear) => TextureFormat::ALL.iter().copied().find(|c| c.as_str() == linear).unwrap_or(f),
        None => f,
    }
}

/// The key of the copy of a format: its storage format, or for a 16-bit normalized format held in floats the format it stands for (the floats of
/// `GL_RGBA16` and `GL_RGBA16_SNORM` mean other bits), a key no other copy on such a device has.
pub(crate) fn alias_key_of(info: &FormatInfo) -> TextureFormat {
    use TextureFormat as T;
    match crate::formats::norm16_held(info) {
        Some(h) => match (h.n, h.signed) {
            (1, false) => T::R16Unorm,
            (1, true) => T::R16Snorm,
            (2, false) => T::Rg16Unorm,
            (2, true) => T::Rg16Snorm,
            (_, false) => T::Rgba16Unorm,
            (_, true) => T::Rgba16Snorm,
        },
        None => alias_key(info.gpu),
    }
}

/// The key of the copy an image unit of the linear format `unit` uses. A group whose root is an sRGB format keeps its root
/// copy under the linear key (see `alias_key`), but a texture of an sRGB format has no storage usage, so such images get a
/// linear copy of their own, kept under the name of the sRGB format (a key no other copy has).
pub(crate) fn image_copy_key(root: TextureFormat, unit: TextureFormat) -> TextureFormat {
    if root != unit && alias_key(root) == unit {
        root
    } else {
        alias_key(unit)
    }
}

/// Whether an image unit of the linear format `unit` needs a storage copy of its own because the storage of `tex` is an sRGB
/// format (`image_copy_key`).
pub(crate) fn image_needs_copy(tex: &Texture, unit: TextureFormat) -> bool {
    tex.root_geom.is_some_and(|g| g.info.gpu != unit && alias_key(g.info.gpu) == unit)
}

/// A 16-bit normalized texture held in floats used through an image unit of the other signedness (or another held format of its size): the floats
/// mean other bits, the unit gets a copy of its own (`alias_key_of`).
pub(crate) fn held_image_needs_copy(tex: &Texture, unit: Option<&FormatInfo>) -> bool {
    match (tex.format.as_ref(), unit) {
        (Some(t), Some(u)) => (crate::formats::norm16_held(t).is_some() || crate::formats::norm16_held(u).is_some()) && alias_key_of(t) != alias_key_of(u),
        _ => false,
    }
}

#[derive(Debug)]
struct AliasCopy {
    key: TextureFormat,
    id: TextureId,
    info: FormatInfo,
    /// The value of `latest` the copy held when last refreshed (-1: never).
    version: i64,
}

/// The copies of one storage and their versions.
#[derive(Debug)]
pub(crate) struct AliasGroup {
    geom: RootGeom,
    copies: Vec<AliasCopy>,
    latest: i64,
    latest_key: TextureFormat,
    released: bool,
}

/// A texture's membership of a group.
#[derive(Clone, Debug)]
pub(crate) struct AliasMember {
    pub group: Arc<Mutex<AliasGroup>>,
    pub key: TextureFormat,
}

fn lock(g: &Mutex<AliasGroup>) -> std::sync::MutexGuard<'_, AliasGroup> {
    g.lock().unwrap_or_else(|e| e.into_inner())
}

impl AliasGroup {
    /// A group holding only the root's copy.
    pub(crate) fn new(geom: RootGeom) -> Self {
        let key = alias_key_of(&geom.info);
        AliasGroup { geom, copies: vec![AliasCopy { key, id: geom.gpu, info: geom.info, version: 0 }], latest: 0, latest_key: key, released: false }
    }

    /// The root's GPU texture.
    pub(crate) fn root(&self) -> TextureId {
        self.geom.gpu
    }
}

impl AliasMember {
    /// A member of a new group of `geom`.
    pub(crate) fn new_group(geom: RootGeom) -> Self {
        AliasMember { key: alias_key_of(&geom.info), group: Arc::new(Mutex::new(AliasGroup::new(geom))) }
    }

    /// The same group under another key.
    pub(crate) fn with_key(&self, key: TextureFormat) -> Self {
        AliasMember { group: self.group.clone(), key }
    }

    /// The GPU textures of the group's copies other than `keep`, once (for the last user of the storage).
    pub(crate) fn take_for_release(&self) -> Vec<TextureId> {
        let mut g = lock(&self.group);
        if std::mem::replace(&mut g.released, true) {
            return Vec::new();
        }
        g.copies.iter().map(|c| c.id).collect()
    }

    /// The GPU texture of the copy `key` (`None`: not created yet).
    pub(crate) fn copy_of(&self, key: TextureFormat) -> Option<TextureId> {
        lock(&self.group).copies.iter().find(|c| c.key == key).map(|c| c.id)
    }

    /// The root's GPU texture (the key of the storage in `texture_refs`).
    pub(crate) fn root(&self) -> TextureId {
        lock(&self.group).root()
    }

    /// The number of copies (tests).
    #[cfg(test)]
    pub(crate) fn copies(&self) -> usize {
        lock(&self.group).copies.len()
    }
}

impl Context {
    /// The GPU texture holding the storage in the format of `info` (created on first use, version -1: stale).
    pub(crate) fn alias_texture(&mut self, member: &AliasMember, info: &FormatInfo) -> TextureId {
        self.alias_texture_as(member, info, alias_key_of(info))
    }

    /// [`Context::alias_texture`] for the copy under `key` (the GPU format is `info`'s, with sRGB pairs shared: `image_copy_key`).
    pub(crate) fn alias_texture_as(&mut self, member: &AliasMember, info: &FormatInfo, key: TextureFormat) -> TextureId {
        if let Some(id) = member.copy_of(key) {
            return id;
        }
        let geom = lock(&member.group).geom;
        let format = alias_key(info.gpu);
        let pair = srgb_pair(format);
        let usage = self.storage_usage(info, false);
        let id = self.adapter.create_texture(&TextureDesc {
            label: "Twilight texture alias",
            size: geom.size,
            mip_level_count: geom.levels,
            sample_count: 1,
            dimension: geom.dimension,
            format,
            usage,
            view_formats: pair.into_iter().collect(),
        });
        lock(&member.group).copies.push(AliasCopy { key, id, info: *info, version: -1 });
        id
    }

    /// Refreshes the copy of `tex` from the latest copy of its group (a no-op for textures without a group).
    pub(crate) fn alias_sync(&mut self, tex: &Texture) {
        if let Some(m) = &tex.alias {
            self.alias_sync_key(m);
        }
    }

    /// `tex` is about to be written: its copy becomes the latest of the group (after being refreshed, so that
    /// partial writes keep the other texels).
    pub(crate) fn alias_write(&mut self, tex: &Texture) {
        self.sparse_note_write(tex);
        let Some(m) = &tex.alias else { return };
        self.alias_sync_key(m);
        let mut g = lock(&m.group);
        g.latest += 1;
        let latest = g.latest;
        if let Some(c) = g.copies.iter_mut().find(|c| c.key == m.key) {
            c.version = latest;
        }
        g.latest_key = m.key;
    }

    /// `alias_write` for the texture attached under `name` (framebuffer attachments are rendered into).
    pub(crate) fn alias_write_attachment(&mut self, a: &crate::framebuffers::Attachment) {
        if let crate::framebuffers::Attachment::Texture { name, .. } = *a {
            let share = self.share_ref();
            let mut t = share.lock();
            if let Some(tex) = t.attached_texture_mut(name) {
                self.alias_write(tex);
            }
        }
    }

    fn alias_sync_key(&mut self, m: &AliasMember) {
        let (src, dst, info, dst_info, geom, keys) = {
            let mut g = lock(&m.group);
            let latest = g.latest;
            let Some(i) = g.copies.iter().position(|c| c.key == m.key) else { return };
            if g.copies[i].version == latest {
                return;
            }
            g.copies[i].version = latest;
            let Some(s) = g.copies.iter().find(|c| c.key == g.latest_key) else { return };
            (s.id, g.copies[i].id, s.info, g.copies[i].info, g.geom, (s.key, m.key))
        };
        // Normalized components held in floats: their bits are made by a pass.
        // (Every copy whose format is held so: the storage of the texture and the copies of views in such a format. A copy in another
        // format, an image unit's R32UI for instance, has that format's info and holds the bits.)
        let held_in = |_id: TextureId, info: &FormatInfo| crate::formats::norm16_held(info);
        let (s_held, d_held) = (held_in(src, &info), held_in(dst, &dst_info));
        if s_held.is_some() || d_held.is_some() {
            let bytes = s_held.map_or_else(|| d_held.map_or(info.bytes_per_texel, |h| h.n * 2), |h| h.n * 2);
            let tc = |texture, mip_level, z| TextureCopy { texture, mip_level, origin: Origin3d { x: 0, y: 0, z }, aspect: TextureAspect::All };
            for l in 0..geom.levels {
                let e = Self::mip_extent(&geom, l);
                let one = Extent3d { depth_or_array_layers: 1, ..e };
                for z in 0..e.depth_or_array_layers {
                    self.copy_through_bits(tc(src, l, z), one, s_held, tc(dst, l, z), one, d_held, bytes, (e.width, e.height));
                }
            }
            return;
        }
        // Another texel size (the sign alias of an 8 / 16-bit integer texture, RGB10_A2UI): converted by compute.
        if texel_bytes(keys.0) != texel_bytes(keys.1) {
            self.convert_alias_texels(src, keys.0, dst, keys.1, &geom);
            return;
        }
        self.copy_bits(src, dst, &info, &geom);
    }

    /// Copies every level and layer of `src` into `dst` (same texel size) through a staging buffer, in bands of
    /// whole rows when an image is large.
    fn copy_bits(&mut self, src: TextureId, dst: TextureId, info: &FormatInfo, geom: &RootGeom) {
        let (bw, bh, bytes) = match info.compressed.filter(|c| !c.emulated) {
            Some(c) => (c.block_width, c.block_height, c.block_bytes),
            None => (1, 1, info.bytes_per_texel),
        };
        struct Lv {
            blocks_w: u32,
            blocks_h: u32,
            layers: u32,
            bpr: u64,
        }
        let levels: Vec<Lv> = (0..geom.levels)
            .map(|l| {
                let w = (geom.size.width >> l).max(1);
                let h = (geom.size.height >> l).max(1);
                let layers =
                    if geom.dimension == TextureDimension::D3 { (geom.size.depth_or_array_layers >> l).max(1) } else { geom.size.depth_or_array_layers };
                let blocks_w = w.div_ceil(bw);
                Lv { blocks_w, blocks_h: h.div_ceil(bh), layers, bpr: (u64::from(blocks_w) * u64::from(bytes)).next_multiple_of(256) }
            })
            .collect();
        let chunk = |lv: &Lv| (lv.bpr * u64::from(lv.blocks_h) * u64::from(lv.layers)).min((COPY_BYTES / lv.bpr).max(1) * lv.bpr);
        let size = levels.iter().map(chunk).max().unwrap_or(4);
        let buffer = self.stream.temp_buffer("Twilight alias copy", size, buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        let tc = |texture, mip_level, origin| TextureCopy { texture, mip_level, origin, aspect: TextureAspect::All };
        for (l, lv) in levels.iter().enumerate() {
            let l = l as u32;
            if u64::from(lv.blocks_h) * u64::from(lv.layers) * lv.bpr <= chunk(lv) {
                let size = Extent3d { width: lv.blocks_w * bw, height: lv.blocks_h * bh, depth_or_array_layers: lv.layers };
                let layout = BufferCopy { buffer, offset: 0, bytes_per_row: lv.bpr as u32, rows_per_image: lv.blocks_h };
                self.stream.command(Command::CopyTextureToBuffer { src: tc(src, l, Origin3d::default()), dst: layout, size });
                self.stream.command(Command::CopyBufferToTexture { src: layout, dst: tc(dst, l, Origin3d::default()), size });
                continue;
            }
            let rows = (chunk(lv) / lv.bpr).max(1) as u32;
            for z in 0..lv.layers {
                let mut y0 = 0;
                while y0 < lv.blocks_h {
                    let n = rows.min(lv.blocks_h - y0);
                    let origin = Origin3d { x: 0, y: y0 * bh, z };
                    let size = Extent3d { width: lv.blocks_w * bw, height: n * bh, depth_or_array_layers: 1 };
                    let layout = BufferCopy { buffer, offset: 0, bytes_per_row: lv.bpr as u32, rows_per_image: n };
                    self.stream.command(Command::CopyTextureToBuffer { src: tc(src, l, origin), dst: layout, size });
                    self.stream.command(Command::CopyBufferToTexture { src: layout, dst: tc(dst, l, origin), size });
                    y0 += n;
                }
            }
        }
    }
}
