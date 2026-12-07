//! The table and the texels of the sampled images a draw or dispatch reads by hand (see `crate::bindless`).

use super::*;
use gpu::FxHashMap;
use crate::bindless::{BINDLESS_SET, HEADER_WORD, SAMPLER_WORDS, TEXTURE_WORDS};
use crate::descriptor::Descriptor;

/// What a pipeline of the draw has for the two bindings, and how it was made.
#[derive(Clone)]
pub(super) struct BoundTable {
    pub table: (BufferId, u64),
    pub texels: (BufferId, u64),
    key: (u64, Vec<(u64, u64)>, u64, u64),
}

impl Exec<'_> {
    /// The storage images a pipeline may write change what the images read by hand hold.
    pub(super) fn note_storage_writes(&mut self, pipe: &Pipeline, bp: usize) {
        if !gpu::write_log::active() {
            return;
        }
        for g in &pipe.groups {
            for e in g.entries.iter().filter(|e| e.kind == EntryKind::StorageImage) {
                if let Some((Some(v), _)) = self.bound_image(bp, e.set, e.binding, e.element) {
                    if let Some(t) = v.target().tex() {
                        gpu::write_log::note_texture(t);
                    }
                }
            }
        }
    }

    /// The buffers and the storage images of the very long arrays of `pipe`, which are to be in the arena for the draw.
    pub(super) fn bindless_arena_parts(&self, pipe: &Pipeline, bp: usize) -> (Vec<Arc<Buffer>>, Vec<Arc<ImageView>>) {
        let (mut buffers, mut images) = (Vec::new(), Vec::new());
        let Some(plan) = pipe.bindless.as_ref() else { return (buffers, images) };
        for table in plan.tables.iter().filter(|t| matches!(t.kind, 'B' | 'I')) {
            let Some(bound) = self.sets[bp].get(table.set as usize).and_then(|b| b.as_ref()) else { continue };
            let Some((bi, _)) = bound.set.layout.find(table.binding) else { continue };
            let data = lock(&bound.set.data);
            for d in data.slots.get(bi).into_iter().flatten() {
                match d {
                    Descriptor::Buffer { buffer, .. } => buffers.push(buffer.clone()),
                    Descriptor::TexelBuffer(v) => buffers.push(v.buffer.clone()),
                    Descriptor::Image { view: Some(v), .. } => images.push(v.clone()),
                    _ => {}
                }
            }
        }
        (buffers, images)
    }

    /// Fills the table of `pipe` and copies the texels that changed into the buffer (the open pass is ended when they did: the caller resumes it).
    pub(super) fn plan_bindless(&mut self, pipe: &Pipeline, bp: usize) {
        let Some(plan) = pipe.bindless.as_ref() else { return };
        gpu::write_log::activate();
        let dev = self.dev.clone();
        let mut store = lock(&dev.bindless);
        let serial = self.stream.submissions();
        store.take_writes();
        // (A table of the same sets and the same texels, in the same submission, is the one bound.)
        let versions: Vec<(u64, u64)> = self.sets[bp].iter().flatten().map(|b| (b.set.id, lock(&b.set.data).version)).collect();
        // The images of the draw are looked at for changes every time: a change has to reach the buffer.
        // (When the buffer starts over while the table is filled, the places taken before are void: the table is filled again, the
        // images taken before being copied anew from the start of the buffer. Starting over a second time means the draw's images do
        // not fit the buffer together.)
        let mut attempt = 0;
        let (mut words, sections, level_words) = loop {
            let restarts = store.restarts;
            let mut keep: Vec<(u64, VkImageAspectFlags)> = Vec::new();
            let mut words: Vec<u32> = vec![0; HEADER_WORD + 2 * plan.tables.len()];
            let mut levels_of: FxHashMap<(u64, VkImageAspectFlags), u32> = FxHashMap::default();
            let mut sections: Vec<(usize, Vec<u32>)> = Vec::new();
            let mut level_words: Vec<u32> = Vec::new();
            for (k, table) in plan.tables.iter().enumerate() {
                let Some(bound) = self.sets[bp].get(table.set as usize).and_then(|b| b.as_ref()) else { continue };
                let Some((bi, lb)) = bound.set.layout.find(table.binding) else { continue };
                let data = lock(&bound.set.data);
                let Some(slots) = data.slots.get(bi) else { continue };
                let count = slots.len();
                let sampler = table.kind == 'S';
                let mut section = vec![0u32; count * words_of(table.kind)];
                for (i, d) in slots.iter().enumerate() {
                    match (sampler, d) {
                        // A storage buffer: where it is in the arena, and its range.
                        (_, Descriptor::Buffer { buffer, offset, range }) if table.kind == 'B' => {
                            let start = match (buffer.device_address(), self.bda_staged.get(&buffer.id)) {
                                (Some(address), _) => address.wrapping_sub(crate::bda::BDA_BASE),
                                (None, Some(&staged)) => staged,
                                (None, None) => continue,
                            };
                            let range = if *range == VK_WHOLE_SIZE { buffer.size.saturating_sub(*offset) } else { *range };
                            section[i * 2] = (start + offset) as u32;
                            section[i * 2 + 1] = range.min(u64::from(u32::MAX)) as u32;
                        }
                        (_, Descriptor::Image { view: Some(v), .. }) if table.kind == 'I' => {
                            let key = v.mirror_key();
                            let Some(&(.., at, pitch)) = self.bindless_image_pitches.iter().rev().find(|p| (p.0, p.1, p.2, p.3) == key) else { continue };
                            let Some((code, bytes)) = crate::bindless::mirror_code(&v.info) else { continue };
                            let img = v.mirror_target();
                            let (w, h, d3) = img.mip_extent(v.base_mip);
                            let levels = level_words.len() as u32;
                            level_words.extend([(at / 4) as u32, pitch]);
                            let t = i * TEXTURE_WORDS;
                            section[t] = levels + 1;
                            section[t + 1] = code;
                            section[t + 2] = w;
                            section[t + 3] = if img.image_type == VK_IMAGE_TYPE_1D { 1 } else { h };
                            section[t + 4] = if img.image_type == VK_IMAGE_TYPE_3D { d3 } else { 1 };
                            section[t + 5] = v.shown_layers().1;
                            section[t + 9] = img.samples;
                            section[t + 15] = bytes;
                        }
                        (_, Descriptor::TexelBuffer(v)) if table.kind == 'I' => {
                            let start = match (v.buffer.device_address(), self.bda_staged.get(&v.buffer.id)) {
                                (Some(address), _) => address.wrapping_sub(crate::bda::BDA_BASE),
                                (None, Some(&staged)) => staged,
                                (None, None) => continue,
                            };
                            let Some((code, bytes)) = crate::bindless::format_code(v.info.gpu) else { continue };
                            let levels = level_words.len() as u32;
                            level_words.extend([((start + v.offset) / 4) as u32, 0]);
                            let t = i * TEXTURE_WORDS;
                            section[t] = levels + 1;
                            section[t + 1] = code;
                            section[t + 2] = v.texels;
                            section[t + 3] = 1;
                            section[t + 4] = 1;
                            section[t + 5] = v.texels;
                            section[t + 9] = 1;
                            section[t + 15] = bytes;
                        }
                        (true, Descriptor::Image { view, sampler }) => {
                            let sampler = sampler.clone().or_else(|| lb.immutable_samplers.get(i).cloned());
                            let Some(s) = sampler else { continue };
                            let record = sampler_state::record(view.as_deref(), Some(&s));
                            let at = i * SAMPLER_WORDS;
                            for (w, c) in section[at..at + SAMPLER_WORDS].iter_mut().zip(record.chunks_exact(4)) {
                                *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            }
                            if s.params.unnormalized {
                                section[at + 5] |= 1 << 26;
                            }
                            section[at + 10] = s.params.max_anisotropy.to_bits();
                        }
                        (false, Descriptor::Image { view: Some(v), .. }) if table.kind == 'T' => {
                            let Some(m) = store.mirror(&dev, self.stream, v, &mut keep) else { continue };
                            let key = (m.image.id, v.aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT | VK_IMAGE_ASPECT_COLOR_BIT));
                            let levels = *levels_of.entry(key).or_insert_with(|| {
                                let at = level_words.len() as u32;
                                level_words.extend(m.levels.iter().flat_map(|&(w, p)| [w, p]));
                                at
                            });
                            let Some(code) = m.own_code.or_else(|| crate::bindless::format_code(v.info.gpu).map(|c| c.0)) else { continue };
                            let (w, h, d3) = m.image.mip_extent(0);
                            let flags = if v.info.is_scaled() {
                                if matches!(v.info.gpu.kind(), gpu::FormatKind::Sint) { 512 } else { 256 }
                            } else if m.own_code == Some(47) || matches!(v.info.gpu.kind(), gpu::FormatKind::Sint | gpu::FormatKind::Uint) && m.own_code.is_none() {
                                1024
                            } else {
                                0
                            };
                            let dim = match v.view_type {
                                VK_IMAGE_VIEW_TYPE_1D | VK_IMAGE_VIEW_TYPE_1D_ARRAY => 0,
                                VK_IMAGE_VIEW_TYPE_3D => 2,
                                VK_IMAGE_VIEW_TYPE_CUBE | VK_IMAGE_VIEW_TYPE_CUBE_ARRAY => 3,
                                _ => 1,
                            };
                            let view_record = sampler_state::record(Some(v), None);
                            let word = |at: usize| u32::from_le_bytes([view_record[at], view_record[at + 1], view_record[at + 2], view_record[at + 3]]);
                            let swizzle = word(16) | if word(20) & 8 != 0 { 1 << 12 } else { 0 };
                            let at = i * TEXTURE_WORDS;
                            // (The word of the levels is relative to the end of the descriptors until they are all counted: see below.)
                            section[at] = levels + 1;
                            section[at + 1] = code | flags;
                            section[at + 2] = w;
                            section[at + 3] = if m.image.image_type == VK_IMAGE_TYPE_1D { 1 } else { h };
                            section[at + 4] = d3;
                            let (first_layer, layer_count) = v.shown_layers();
                            section[at + 5] = layer_count;
                            section[at + 6] = v.mip_count;
                            section[at + 7] = v.base_mip;
                            section[at + 8] = first_layer;
                            section[at + 9] = m.image.samples;
                            section[at + 10] = swizzle;
                            section[at + 11] = dim;
                            section[at + 12] = word(44);
                            section[at + 15] = m.bytes;
                        }
                        (false, Descriptor::TexelBuffer(v)) if table.kind == 'T' => {
                            let Some((word, pitch)) = (if v.stale() { v.refresh(self.stream); None } else { None::<(u32, u32)> }).or_else(|| {
                                let (texture, width, rows) = v.mirror_shape()?;
                                let (_, bytes) = crate::bindless::format_code(v.info.gpu)?;
                                store.mirror_texels(&dev, self.stream, v.id(), v.buffer.version(), texture, width, rows, bytes)
                            }) else {
                                continue;
                            };
                            let Some((code, bytes)) = crate::bindless::format_code(v.info.gpu) else { continue };
                            let (_, width, rows) = v.mirror_shape().unwrap_or((gpu::TextureId(0), 1, 1));
                            let at = i * TEXTURE_WORDS;
                            let levels = level_words.len() as u32;
                            level_words.extend([word, pitch]);
                            section[at] = levels + 1;
                            section[at + 1] = code | if matches!(v.info.gpu.kind(), gpu::FormatKind::Sint | gpu::FormatKind::Uint) { 1024 } else { 0 };
                            section[at + 2] = width;
                            section[at + 3] = rows;
                            section[at + 4] = 1;
                            section[at + 5] = v.texels;
                            section[at + 6] = 1;
                            section[at + 9] = 1;
                            section[at + 15] = bytes;
                        }
                        _ => {}
                    }
                }
                sections.push((k, section));
            }
            if store.restarts != restarts {
                attempt += 1;
                if attempt < 2 {
                    continue;
                }
                diag("the images a draw reads by hand do not fit the texel buffer together: some read what others left");
            }
            break (words, sections, level_words);
        };
        let (buffer, size) = store.buffer_or_new(&dev, self.stream);
        let key = (pipe.id, versions, store.epoch, serial);
        drop(store);
        if self.bound_table.as_ref().is_some_and(|b| b.key == key) {
            return;
        }
        // The descriptors after the header, the levels after them.
        let total: usize = sections.iter().map(|(_, s)| s.len()).sum();
        let levels_at = (words.len() + total) as u32;
        for (k, mut section) in sections {
            let kind = plan.tables[k].kind;
            words[HEADER_WORD + 2 * k] = words.len() as u32;
            words[HEADER_WORD + 2 * k + 1] = (section.len() / words_of(kind)) as u32;
            if matches!(kind, 'T' | 'I') {
                for t in section.chunks_exact_mut(TEXTURE_WORDS) {
                    if t[0] != 0 {
                        t[0] = t[0] - 1 + levels_at;
                    }
                }
            }
            words.extend(section);
        }
        words.extend(level_words);
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let table = self.stream.scratch_buffer("vk bindless table", bytes.len() as u64, gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_DST);
        self.stream.upload_unused_buffer(table, 0, &bytes);
        self.bound_table = Some(BoundTable { table: (table, bytes.len() as u64), texels: (buffer, size), key });
    }

    /// The two buffers of the entries of a pipeline that reads images by hand, for its bind groups.
    pub(super) fn replace_bindless(&self, pipe: &Pipeline, replaced: &mut FxHashMap<(u32, u32, u32), (BufferId, u64)>) {
        if pipe.bindless.is_none() {
            return;
        }
        if let Some(b) = &self.bound_table {
            replaced.insert((BINDLESS_SET, 0, 0), b.table);
            replaced.insert((BINDLESS_SET, 1, 0), b.texels);
        }
    }
}

/// The words of a descriptor of a table of the kind `kind`.
fn words_of(kind: char) -> usize {
    match kind {
        'S' => SAMPLER_WORDS,
        'B' => 2,
        _ => TEXTURE_WORDS,
    }
}
