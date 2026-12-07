//! The command side of exact counting (see [`crate::exact_count`]): precise occlusion queries counted by count attachments, and the
//! fragment shader invocations of pipeline statistics queries counted by the device's invocation counter.

use gpu::{ColorAttachment, LoadOp, RenderPassDesc, TextureFormat};

use super::*;
use crate::exact_count::{self as ec, CountTexture};
use crate::pipeline::{CountKey, Graphics};

/// The precise occlusion query counted exactly that has begun and not ended.
pub(super) struct ExactOcc {
    pub(super) pool: Arc<QueryPool>,
    pub(super) query: u32,
    /// The count attachments of the passes since the last fold (one per size and sample count).
    pub(super) textures: Vec<CountTexture>,
    /// Draws since the last fold.
    pub(super) draws: u32,
}

impl Exec<'_> {
    /// `vkCmdBeginQuery` of a precise occlusion query on a backend whose occlusion queries are booleans (or with the emulation forced):
    /// counted by count attachments. The open pass ends (its query word is zeroed between passes); the passes begun from here on have
    /// the count attachment.
    pub(super) fn begin_exact_occlusion(&mut self, pool: &Arc<QueryPool>, query: u32) {
        if self.exact_occ.is_some() {
            // (Not valid Vulkan: one occlusion query at a time. The one that ran ends here.)
            self.end_exact_occlusion();
        }
        pool.begin_exact(query);
        let Some(buf) = pool.exact else { return };
        self.stream.upload_buffer(buf, QueryPool::exact_offset(query, 0), &[0; (ec::QUERY_WORDS * 4) as usize]);
        self.exact_occ = Some(ExactOcc { pool: pool.clone(), query, textures: Vec::new(), draws: 0 });
    }

    /// Whether `pool`'s `query` is the exact occlusion query that runs.
    pub(super) fn is_exact_occlusion(&self, pool: &Arc<QueryPool>, query: u32) -> bool {
        self.exact_occ.as_ref().is_some_and(|e| Arc::ptr_eq(&e.pool, pool) && e.query == query)
    }

    /// `vkCmdEndQuery` of the exact occlusion query: its count attachments are added into its word of the count buffer.
    pub(super) fn end_exact_occlusion(&mut self) {
        self.fold_exact();
        self.exact_occ = None;
    }

    /// Adds every count attachment of the exact occlusion query into its word of the count buffer, and lets them go (the open pass
    /// ends: the next draw begins a pass with a fresh one, which WebGPU's lazy initialization zeroes).
    pub(super) fn fold_exact(&mut self) {
        let Some(eo) = self.exact_occ.as_mut() else { return };
        eo.draws = 0;
        let textures = std::mem::take(&mut eo.textures);
        let (pool, query) = (eo.pool.clone(), eo.query);
        if textures.is_empty() {
            return;
        }
        self.stream.end_pass();
        let word = (u64::from(query) * ec::QUERY_WORDS) as u32;
        for t in textures {
            if let (true, Some(buf)) = (t.used, pool.exact) {
                ec::record_sum(self.dev, self.stream, &t, buf, word);
            }
            self.stream.release_after_submit(gpu::Resource::TextureView(t.view));
            self.stream.release_after_submit(gpu::Resource::Texture(t.texture));
        }
    }

    /// A draw begins: the count attachments are folded every [`ec::FOLD_EVERY`] draws (an f16 sample holds 2048 passes exactly).
    pub(super) fn exact_draw_begins(&mut self) {
        if self.exact_occ.as_ref().is_some_and(|e| e.draws >= ec::FOLD_EVERY) {
            self.fold_exact();
        }
        if let Some(e) = self.exact_occ.as_mut() {
            e.draws += 1;
        }
    }

    /// The color formats of the pass `desc` of the active subpass, by target slot.
    fn pass_color_formats(&self, desc: &RenderPassDesc) -> Vec<Option<TextureFormat>> {
        let mut out: Vec<Option<TextureFormat>> = vec![None; desc.color.len()];
        if let Some(a) = self.rp.as_ref() {
            if let Some(sp) = a.rp.subpasses.get(a.subpass) {
                for (i, r) in sp.colors.iter().enumerate() {
                    let (Some(idx), Some(slot)) = (r.used(), crate::pipeline::Targets::slot_in(&a.locations, i)) else { continue };
                    let Some(slot) = self.group_target(slot) else { continue };
                    if let (Some(f), Some(att)) = (out.get_mut(slot), a.rp.attachments.get(idx)) {
                        *f = Some(att.info.gpu);
                    }
                }
            }
        }
        // (The dummy attachment of a pass without attachments, or one not found above: counted at the most a target takes.)
        for (f, c) in out.iter_mut().zip(&desc.color) {
            if c.is_some() && f.is_none() {
                *f = Some(TextureFormat::Rgba32Float);
            }
        }
        out
    }

    /// The size of the attachments of the active subpass's passes (they are all of one size: see `enter_fit`).
    fn pass_extent(&self) -> (u32, u32) {
        let Some(a) = self.rp.as_ref() else { return (1, 1) };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return self.target_size() };
        sp.colors
            .iter()
            .chain(sp.depth.iter())
            .filter_map(|r| r.used())
            .filter_map(|idx| a.views.get(idx))
            .map(|v| {
                let (w, h, _) = v.image.mip_extent(v.base_mip);
                (w, h)
            })
            .next()
            .unwrap_or_else(|| self.target_size())
    }

    /// The pass `desc` that begins for the active subpass gets the count attachment of the exact occlusion query (the passes of the
    /// group that counts: see `subpass_desc`).
    pub(super) fn add_count_attachment(&mut self, desc: &mut RenderPassDesc) {
        if self.exact_occ.is_none() || !self.rp.as_ref().is_some_and(|a| a.group == self.subpass_groups()[0]) {
            return;
        }
        let formats = self.pass_color_formats(desc);
        let limits = self.dev.adapter.limits();
        let Some(slot) = ec::count_slot(&formats, limits.max_color_attachments.min(8) as u32, limits.max_color_attachment_bytes_per_sample.min(u64::from(u32::MAX)) as u32) else {
            ec::loud("a render pass of a precise occlusion query has no color attachment slot or bytes per sample to spare for the count attachment: its draws are not counted");
            return;
        };
        let (width, height) = self.pass_extent();
        let samples = if self.native_active() { crate::native_ms::SAMPLES } else { 1 };
        let a = self.dev.adapter.clone();
        let Some(eo) = self.exact_occ.as_mut() else { return };
        let i = match eo.textures.iter().position(|t| (t.width, t.height, t.samples) == (width, height, samples)) {
            Some(i) => i,
            None => {
                let texture = a.create_texture(&gpu::TextureDesc {
                    label: "vk sample count",
                    size: Extent3d { width: width.max(1), height: height.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: gpu::TextureDimension::D2,
                    format: ec::COUNT_FORMAT,
                    usage: gpu::texture_usage::RENDER_ATTACHMENT | gpu::texture_usage::TEXTURE_BINDING,
                    view_formats: Vec::new(),
                });
                let view = a.create_texture_view(texture, &gpu::TextureViewDesc::default());
                eo.textures.push(CountTexture { texture, view, width, height, samples, used: false });
                eo.textures.len() - 1
            }
        };
        eo.textures[i].used = true;
        if desc.color.len() <= slot {
            desc.color.resize(slot + 1, None);
        }
        // (Loaded: a fresh texture is zero, a used one holds the count so far.)
        desc.color[slot] = Some(ColorAttachment { view: eo.textures[i].view, resolve_target: None, depth_slice: None, load: LoadOp::Load, store: true });
    }

    /// The target slot of the count attachment in the open pass, if it has one.
    pub(super) fn open_count_slot(&self) -> Option<usize> {
        let eo = self.exact_occ.as_ref()?;
        let d = self.stream.render_pass()?;
        d.color.iter().position(|c| c.as_ref().is_some_and(|c| eo.textures.iter().any(|t| t.view == c.view)))
    }

    /// What the draws of `g` into the open pass count exactly (`owner`: the pass is the one of the group that counts). A pass that has
    /// no count attachment while a precise occlusion query runs (something else began it) begins again with it. What cannot be counted
    /// is said on stderr.
    pub(super) fn draw_count(&mut self, g: &Graphics, owner: bool) -> Option<CountKey> {
        if !owner {
            return None;
        }
        let mut invocations = self.counting_invocations() && g.fs.is_some();
        if invocations && !g.can_count_invocations() {
            ec::loud("a pipeline statistics query does not count the fragment shader invocations of a pipeline whose fragment stage has no storage buffer to spare for the counter");
            invocations = false;
        }
        let mut slot = None;
        if self.exact_occ.is_some() {
            slot = self.open_count_slot();
            if slot.is_none() && self.stream.render_pass_open() {
                self.stream.end_pass();
                self.resume_pass();
                slot = self.open_count_slot();
            }
            if slot.is_none() {
                ec::loud("a draw under a precise occlusion query is in a pass without a count attachment: its samples are not counted");
            }
        }
        let samples = slot.is_some_and(|s| {
            let ok = g.can_count_samples(s as u32);
            if !ok {
                ec::loud("a precise occlusion query does not count the samples of a draw whose fragment shader writes the count attachment's location or blends with two sources");
            }
            ok
        });
        (slot.is_some() || invocations).then_some(CountKey { samples_at: slot.map(|s| s as u8), samples, invocations })
    }

    /// The count of one of the draws a draw is made of: the samples are counted by the draws that the query would count (see
    /// `count_early`: the depth and stencil updates of early tests, or the shader's draw), the invocations by the shader's draws.
    pub(super) fn sub_draw_count(count: Option<CountKey>, ds_only: bool, count_early: bool) -> Option<CountKey> {
        count.map(|c| CountKey { samples: c.samples && ds_only == count_early, invocations: c.invocations && !ds_only, ..c }).filter(|c| c.samples_at.is_some() || c.invocations)
    }

    /// A pipeline statistics query that counts fragment shader invocations begins: its count words are zeroed and the counter copied.
    pub(super) fn begin_invocation_count(&mut self, pool: &Arc<QueryPool>, query: u32) {
        let Some(buf) = pool.exact else { return };
        pool.begin_exact(query);
        self.stream.upload_buffer(buf, QueryPool::exact_offset(query, 0), &[0; (ec::QUERY_WORDS * 4) as usize]);
        let counter = self.dev.invocation_counter();
        self.stream.command(Command::CopyBufferToBuffer { src: counter, src_offset: 0, dst: buf, dst_offset: QueryPool::exact_offset(query, 2), size: 4 });
    }

    /// ... and ends: the counter is copied again (the result is the difference).
    pub(super) fn end_invocation_count(&mut self, pool: &Arc<QueryPool>, query: u32) {
        let Some(buf) = pool.exact else { return };
        let counter = self.dev.invocation_counter();
        self.stream.command(Command::CopyBufferToBuffer { src: counter, src_offset: 0, dst: buf, dst_offset: QueryPool::exact_offset(query, 3), size: 4 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_draw_of_a_draw_counts_what_the_query_would() {
        let c = Some(CountKey { samples_at: Some(7), samples: true, invocations: true });
        // A plain draw: samples and invocations.
        assert_eq!(Exec::sub_draw_count(c, false, false), c);
        // Early tests made by their own draws ahead of the shader's: those count the samples, the shader's draw the invocations.
        assert_eq!(Exec::sub_draw_count(c, true, true), Some(CountKey { samples_at: Some(7), samples: true, invocations: false }));
        assert_eq!(Exec::sub_draw_count(c, false, true), Some(CountKey { samples_at: Some(7), samples: false, invocations: true }));
        // ... unless the shader's draw counts (alpha to coverage): the updates count nothing, but keep the target the pass has.
        assert_eq!(Exec::sub_draw_count(c, true, false), Some(CountKey { samples_at: Some(7), samples: false, invocations: false }));
        // Invocations alone, no count attachment: the updates draw as they are.
        let inv = Some(CountKey { samples_at: None, samples: false, invocations: true });
        assert_eq!(Exec::sub_draw_count(inv, true, false), None);
        assert_eq!(Exec::sub_draw_count(None, false, false), None);
    }
}
