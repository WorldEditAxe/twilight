//! Pulled draws: a draw whose vertex stage fetches its own attributes and assembles the primitives (see
//! [`crate::pulled`]). Polygon mode LINE and POINT draw the edges and the corners of triangles, which WebGPU cannot.

use gpu::{BindGroupEntry, BindGroupId, BindingResource};
use vk_shader::{extra, pull_uniform, CaptureSpec, IndexKind, LineStyle, PullAttribData, PullParams, PullPolygon, PullPrim, PulledConfig, PulledFace};

use super::tess::TessArgs;
use super::*;
use crate::pipeline::Graphics;
use crate::descriptor::GroupSpec;
use crate::pulled::{Fetch, PulledMod};
use crate::tessellation::{Tessellation, TessAttrib, TessSlot, MERGED_BINDING};

/// The four words of a rectangle in the discard block of the state buffer: `x0`, `y0`, `x1`, `y1` (`i32`s, the end exclusive).
fn rect_words(r: VkRect2D) -> [u32; 4] {
    let (x0, y0) = (r.offset.x, r.offset.y);
    [x0, y0, x0.saturating_add(r.extent.width.min(i32::MAX as u32) as i32), y0.saturating_add(r.extent.height.min(i32::MAX as u32) as i32)].map(|v| v as u32)
}

/// `VK_TWILIGHT_EXEC_TIMES`: the draws with robust vertex access proven in range without indices, with indices, and not proven.
static ROBUST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn robust_count(i: usize) {
    ROBUST[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The line `times` prints of [`ROBUST`].
pub(super) fn robust_line() -> String {
    let [a, b, c] = [0, 1, 2].map(|i| ROBUST[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    format!("Twilight: robust vertex fetch: in range {a} without indices, {b} indexed; not proven {c} (pulled)")
}

/// The buffers a pulled vertex stage reads.
pub(super) struct PullInputs {
    /// The buffer behind each slot of the vertex input.
    pub slot_buffers: Vec<BufferId>,
    /// The attributes with their byte offset in the buffers, stride and divisor.
    pub attribs: Vec<PullAttribData>,
    /// The index buffer, its index type and the byte offset of the draw's first index.
    pub index: Option<(BufferId, IndexKind, u64)>,
    /// The bytes of the index buffer that exist from its start (`vkCmdBindIndexBuffer2`'s range), when the draw is limited by it.
    pub index_limit: Option<u64>,
}

/// How a draw is pulled.
#[derive(Clone, Copy, Debug)]
pub(super) struct PullPlan {
    pub prim: PullPrim,
    pub polygon: PullPolygon,
    /// Points are drawn as squares and lines as rectangles (WebGPU's are a pixel wide).
    pub large_points: bool,
    pub wide_lines: bool,
    /// How those lines are rasterized, and whether they are stippled.
    pub line_style: LineStyle,
    pub stipple: bool,
    /// The topology has adjacency and no geometry shader reads it: `prim` is the plain primitive of the non-adjacent vertices.
    pub adjacency: bool,
    /// The primitives are rasterized conservatively: the vertex stage encloses them, the fragment stage tests its pixel.
    pub conservative: bool,
}

/// What the draw needs of the pass that ran the pre-rasterization stages ahead of it.
pub(super) struct CaptureRun {
    /// The vertex records.
    pub cache: BufferId,
    /// The list of the records the draw's vertices are (the output primitives of a geometry shader), and the draw that
    /// reads it (instead of the application's).
    pub list: Option<(BufferId, TessArgs)>,
    /// The draw that reads the records in their order (instead of the application's), when there is no list.
    pub draw: Option<TessArgs>,
    /// The bytes of the records (the buffer may be larger than the data).
    pub bytes: u64,
}

/// What the draw itself needs of the pulled vertex stage.
pub(super) struct PulledRun {
    pub module: Arc<PulledMod>,
    /// The extra group (at the pipeline's [`crate::pulled::PullSource::extra_group`]).
    pub group: BindGroupId,
    pub extra_group: u32,
    /// Vertices per instance the pulled stage makes of the draw.
    pub vertex_count: u32,
    pub instances: u32,
    pub first_instance: u32,
}

impl Exec<'_> {
    /// The buffer that holds the vertices of every binding `attribs` read (a vertex input with more bindings than a stage
    /// has storage buffers for, see [`crate::tessellation::MAX_PULL_SLOTS`]). Bindings in one buffer stay where they are;
    /// otherwise the bytes each binding holds from its offset are copied one after the other into a buffer of its own
    /// (ending the open render pass), and `gathered` tells where each binding starts there and how many bytes it holds.
    fn gather_vertex_buffers(&mut self, attribs: &[TessAttrib], gathered: &mut HashMap<u32, (u64, u64)>) -> BufferId {
        const LIMIT: u64 = 256 << 20;
        let mut bindings: Vec<u32> = attribs.iter().map(|a| a.binding).collect();
        bindings.sort_unstable();
        bindings.dedup();
        let mut parts: Vec<(u32, Option<(BufferId, u64, u64, u64)>)> = Vec::new();
        for &b in &bindings {
            let range = self.vsizes.get(b as usize).copied().unwrap_or(VK_WHOLE_SIZE);
            let part = self.vbufs.get(b as usize).and_then(|x| x.as_ref()).and_then(|(buf, off)| {
                let src = buf.gpu()?;
                // (Copies start and end on multiples of 4: the bytes before the binding's offset come along.)
                let start = *off & !3;
                let len = buf.size.saturating_sub(*off).min(range);
                let end = (*off + len).next_multiple_of(4).min(buf.gpu_size());
                Some((src, start, *off - start, len.min(end.saturating_sub(*off))))
            });
            parts.push((b, part));
        }
        if let Some(Some((first, ..))) = parts.first().map(|p| p.1) {
            if parts.iter().all(|p| p.1.is_some_and(|x| x.0 == first)) {
                return first;
            }
        }
        let limit = self.dev.adapter.limits().max_storage_buffer_binding_size.min(LIMIT);
        let mut at = 0u64;
        let mut copies: Vec<(BufferId, u64, u64, u64)> = Vec::new();
        for (b, part) in &parts {
            match part {
                Some((src, start, head, len)) => {
                    let size = (head + len).next_multiple_of(4).min(limit.saturating_sub(at));
                    gathered.insert(*b, (at + head, size.saturating_sub(*head).min(*len)));
                    copies.push((*src, *start, at, size));
                    at = (at + size).next_multiple_of(256);
                }
                None => {
                    gathered.insert(*b, (at, 0));
                }
            }
        }
        self.stream.end_pass();
        let dst = self.stream.scratch_buffer("vk gathered vertices", at.max(256), buffer_usage::STORAGE | buffer_usage::COPY_DST);
        for (src, src_offset, dst_offset, size) in copies {
            if size > 0 {
                self.stream.command(Command::CopyBufferToBuffer { src, src_offset, dst, dst_offset, size });
            }
        }
        dst
    }

    /// Gathers the vertex buffers of a draw that the pulled vertex stage reads through one slot (before the draw's pass).
    pub(super) fn gather_merged_vertices(&mut self, g: &Graphics) {
        self.merged_vertices = None;
        if g.vs_inputs.is_empty() || !(g.geom.is_some() || g.tess.is_some() || self.pull_plan(g).is_some()) {
            return;
        }
        let Some(vi) = self.input(g) else { return };
        let mut bindings: Vec<u32> = vi.attributes.iter().filter(|a| g.vs_inputs.contains(&a.location)).map(|a| a.binding).collect();
        bindings.sort_unstable();
        bindings.dedup();
        if bindings.len() <= crate::tessellation::pull_slots(self.dev.adapter.limits()) {
            return;
        }
        let Ok(fetch) = Fetch::new(&g.vs_inputs, &vi.bindings, &vi.attributes, &vi.divisors, self.dev.enabled.linear_srgb_vertices(), crate::tessellation::pull_slots(self.dev.adapter.limits())) else { return };
        let mut map = HashMap::new();
        let buffer = self.gather_vertex_buffers(&fetch.attribs, &mut map);
        self.merged_vertices = Some((buffer, map));
    }

    /// The vertex buffers behind `slots`, where each of `attribs` starts in them, and the index buffer of the draw `a`.
    pub(super) fn pull_inputs(&mut self, dynamic_stride: bool, attribs: &[TessAttrib], slots: &[TessSlot], a: &TessArgs) -> Option<PullInputs> {
        let mut slot_buffers: Vec<BufferId> = Vec::new();
        // Where each binding's data is in the buffer of its slot, and how many of its bytes exist there (merged slots).
        let mut gathered: HashMap<u32, (u64, u64)> = HashMap::new();
        if slots.len() == 1 && slots[0].binding == MERGED_BINDING {
            match self.merged_vertices.clone() {
                Some((buffer, map)) => {
                    gathered = map;
                    slot_buffers.push(buffer);
                }
                None => slot_buffers.push(self.gather_vertex_buffers(attribs, &mut gathered)),
            }
        } else {
            for s in slots {
                let bound = self.vbufs.get(s.binding as usize).and_then(|b| b.as_ref());
                match bound.and_then(|(b, _)| b.gpu()) {
                    Some(id) => slot_buffers.push(id),
                    None => {
                        // A null vertex buffer reads zeros (maintenance6 / robustness2).
                        slot_buffers.push(self.stream.temp_buffer("vk null vertex buffer", 256, buffer_usage::STORAGE));
                    }
                }
            }
        }
        let attribs: Vec<PullAttribData> = attribs
            .iter()
            .map(|at| {
                let bound = self.vbufs.get(at.binding as usize).and_then(|b| b.as_ref());
                let stride = if dynamic_stride { self.vstrides.get(at.binding as usize).copied().unwrap_or(at.stride) } else { at.stride };
                if let Some(&(at_base, avail)) = gathered.get(&at.binding) {
                    // (The gathered copy of the binding starts at `at_base`; the bytes it holds are the ones that exist.)
                    return PullAttribData { location: at.location, offset: at_base + u64::from(at.offset), stride, divisor: at.divisor, limit: at_base + avail };
                }
                let base = bound.map_or(0, |(_, o)| *o);
                // The bytes of the bound range that exist (a robust vertex stage reads zeros past them; none for a null buffer).
                let range = self.vsizes.get(at.binding as usize).copied().unwrap_or(VK_WHOLE_SIZE);
                let limit = bound.map_or(0, |(b, o)| b.size.min(o.saturating_add(range)));
                PullAttribData { location: at.location, offset: base + u64::from(at.offset), stride, divisor: at.divisor, limit }
            })
            .collect();
        let mut index_limit = None;
        let index = if let (true, Some(r)) = (a.indexed, self.restart_list) {
            // The indices a primitive restart rewrote.
            Some((r.buffer, IndexKind::U32, r.offset))
        } else if a.indexed {
            let Some((buf, off, ty)) = self.index.clone() else {
                diag("indexed draw without an index buffer");
                return None;
            };
            let kind = Tessellation::index_kind(ty)?;
            let size = match kind {
                IndexKind::U8 => 1,
                IndexKind::U16 => 2,
                _ => 4,
            };
            index_limit = Some((off.saturating_add(self.index_size)).min(buf.size));
            Some((buf.gpu()?, kind, off + u64::from(a.first_index) * size))
        } else {
            None
        };
        Some(PullInputs { slot_buffers, attribs, index, index_limit })
    }

    /// The vertex input the draw pulls when the pipeline leaves it to the command buffer (the passes of tessellated and
    /// geometry pipelines bake the pipeline's own otherwise); `vs_inputs` are the locations the vertex shader reads.
    pub(super) fn dynamic_fetch(&self, g: &Graphics, vs_inputs: &[u32]) -> Option<Fetch> {
        if !g.dynamic.vertex_input {
            return None;
        }
        let vi = self.dynamic.vertex_input.as_ref()?;
        Fetch::new(vs_inputs, &vi.bindings, &vi.attributes, &vi.divisors, self.dev.enabled.linear_srgb_vertices(), crate::tessellation::pull_slots(self.dev.adapter.limits())).ok()
    }

    /// The primitive topology the next draw with `g` has.
    pub(super) fn effective_topology(&self, g: &Graphics) -> VkPrimitiveTopology {
        if let Some(r) = &self.restart_list {
            return r.topology;
        }
        if g.dynamic.primitive_topology {
            self.dynamic.topology.unwrap_or(g.static_topology)
        } else {
            g.static_topology
        }
    }

    /// Whether the next draw with `g` is a triangle fan, which WebGPU draws as the list of its triangles.
    pub(super) fn draw_is_fan(&self, g: &Graphics) -> bool {
        if g.dynamic.primitive_topology {
            self.dynamic.topology.map_or(g.fan, |t| t == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)
        } else {
            g.fan
        }
    }

    fn effective_polygon_mode(&self, g: &Graphics) -> VkPolygonMode {
        if g.dynamic.polygon_mode {
            self.dynamic.polygon.unwrap_or(g.static_polygon)
        } else {
            g.static_polygon
        }
    }

    /// Whether the last vertex of a primitive provokes its flat attributes.
    pub(super) fn effective_provoking_last(&self, g: &Graphics) -> bool {
        if g.dynamic.provoking_vertex {
            self.dynamic.provoking.map_or(g.static_provoking_last, |m| m == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT)
        } else {
            g.static_provoking_last
        }
    }

    /// The vertex input the next draw with `g` has.
    pub(super) fn input<'a>(&'a self, g: &'a Graphics) -> Option<&'a crate::gfxstate::VertexInput> {
        if g.dynamic.vertex_input {
            if let Some(vi) = self.dynamic.vertex_input.as_ref() {
                return Some(vi);
            }
        }
        g.static_input.as_ref()
    }

    /// The samples per pixel of the next draw with `g`.
    pub(super) fn effective_samples(&self, g: &Graphics) -> u32 {
        // (A custom resolve draws single-sampled attachments, whatever samples the application says: it reads the multisampled ones.)
        if self.in_custom_resolve() {
            1
        } else if g.dynamic.rasterization_samples {
            self.dynamic.samples.unwrap_or(g.samples)
        } else {
            g.samples
        }
    }

    /// The samples of the next draw with `g` when its fragment shader reads the mask of the samples a fragment covers and the
    /// mask can be worked out for them (2 to 16: the table of positions of the state buffer has 16): the fragment stage has the
    /// offsets to the vertices of a triangle, and tests the other samples of the pixel against it.
    pub(super) fn mask_in_samples(&self, g: &Graphics) -> Option<u32> {
        Some(self.draw_samples(g)).filter(|n| g.sample_mask_offsets && (2..=16).contains(n))
    }

    /// Whether the next draw with `g` makes the effects of its fragment shader once for each fragment: it draws a multisampled
    /// image (one sample at a time), and the shader has effects on memory (the pulled vertex stage tags the primitives).
    pub(super) fn ms_active(&self, g: &Graphics) -> bool {
        g.ms_once && self.draw_samples(g) > 1
    }

    /// The line rasterization mode of the next draw with `g`.
    fn effective_line_mode(&self, g: &Graphics) -> VkLineRasterizationMode {
        if g.dynamic.line_mode {
            self.dynamic.line_mode.unwrap_or(g.static_line_mode)
        } else {
            g.static_line_mode
        }
    }

    /// The factor and pattern of the stipple of the lines of the next draw with `g`, when they are stippled.
    fn effective_stipple(&self, g: &Graphics) -> Option<(u32, u16)> {
        let on = if g.dynamic.line_stipple_enable { self.dynamic.stipple_enable.unwrap_or(g.static_stipple_enable) } else { g.static_stipple_enable };
        on.then(|| if g.dynamic.line_stipple { self.line_stipple } else { g.static_stipple })
    }

    /// The words of the state buffer that tell the fragment stage how the lines of the next draw with `g` are stippled or smoothed (see
    /// [`vk_shader::LINE_STIPPLE_OFFSET`]): zeros when the draw has no stippled lines.
    pub(super) fn line_stipple_words(&self, g: &Graphics) -> [u32; 2] {
        let Some(p) = self.pull_plan(g).filter(|p| p.wide_lines && (p.stipple || matches!(p.line_style, LineStyle::Smooth | LineStyle::BresenhamMultisample))) else { return [0; 2] };
        let (factor, pattern) = self.effective_stipple(g).filter(|_| p.stipple).map_or((0, 0), |(f, p)| (f.clamp(1, 256), u32::from(p)));
        let counts_along_line = matches!(p.line_style, LineStyle::Rectangle | LineStyle::Smooth);
        [factor | (u32::from(counts_along_line) << 16) | (u32::from(p.line_style == LineStyle::Smooth) << 17) | (u32::from(p.line_style == LineStyle::BresenhamMultisample) << 18), pattern]
    }

    /// The conservative rasterization mode of the next draw with `g` and the size its primitives are overestimated by besides the
    /// device's own (zero).
    fn effective_conservative(&self, g: &Graphics) -> (VkConservativeRasterizationModeEXT, f32) {
        let mode = if g.dynamic.conservative_mode { self.dynamic.conservative.unwrap_or(VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT) } else { g.static_conservative };
        let extra = if g.dynamic.extra_overestimation { self.dynamic.overestimation.unwrap_or(0.0) } else { g.static_overestimation };
        (mode, extra.clamp(0.0, crate::instance::MAX_EXTRA_OVERESTIMATION))
    }

    /// The block of the state buffer at `vk_shader::CONSERVATIVE_OFFSET` for the next draw with `g`: the mode, the reach of the
    /// box around a pixel center the fragment stage tests the primitive against, the kind of primitive (0 triangles, 1 lines,
    /// 2 points), and the reach of the box `FullyCoveredEXT` tests (the pixel, grown by half of the extra size rounded up to a
    /// whole pixel when the primitive is overestimated: what the CTS expects of the built-in); zeros when the draw is not
    /// conservative.
    pub(super) fn conservative_words(&self, g: &Graphics) -> [f32; vk_shader::CONSERVATIVE_WORDS as usize] {
        let mut words = [0.0; vk_shader::CONSERVATIVE_WORDS as usize];
        let Some(plan) = self.pull_plan(g).filter(|p| p.conservative) else { return words };
        let (mode, extra) = self.effective_conservative(g);
        // (A draw that is not conservative has the offsets to the vertices for the mask of the samples a fragment covers, with the
        // corners on the grid of the rasterizer: see [`Exec::mask_in_samples`].)
        if mode == VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT {
            words[2] = 3.0;
            return words;
        }
        if mode == VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT {
            words[0] = vk_shader::CONSERVATIVE_UNDER;
            words[1] = 0.5;
        } else {
            words[0] = vk_shader::CONSERVATIVE_OVER;
            words[1] = 0.5 + crate::instance::PRIMITIVE_OVERESTIMATION_SIZE + extra;
        }
        words[3] = if mode == VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT { 0.5 } else { 0.5 + extra.ceil() * 0.5 };
        words[2] = match plan.prim {
            PullPrim::Points => 2.0,
            PullPrim::Lines | PullPrim::LineStrip | PullPrim::LineLoop => 1.0,
            _ => 0.0,
        };
        words
    }

    /// The width of the lines the next draw with `g` makes, within the range of widths.
    pub(super) fn effective_line_width(&self, g: &Graphics) -> f32 {
        let w = if g.dynamic.line_width { self.line_width } else { g.static_line_width };
        let [lo, hi] = crate::instance::LINE_WIDTH_RANGE;
        w.clamp(lo, hi)
    }

    /// The fragment flags of the next draw with `g`: whether alpha-to-coverage and alpha-to-one are on (static or dynamic
    /// state), the sample count, for the fragment shader that applies them (see `vk_shader::FRAGMENT_ALPHA_TO_COVERAGE`), and the
    /// provoking vertex.
    pub(super) fn effective_fragment_flags(&self, g: &Graphics) -> u32 {
        let a2c = if g.dynamic.alpha_to_coverage { self.dynamic.alpha_to_coverage.unwrap_or(false) } else { g.static_alpha_to_coverage };
        let a2o = if g.dynamic.alpha_to_one { self.dynamic.alpha_to_one.unwrap_or(false) } else { g.static_alpha_to_one };
        let c2c = if g.dynamic.coverage_to_color { self.dynamic.coverage_to_color.unwrap_or(false) } else { g.static_coverage_to_color };
        let location = if g.dynamic.coverage_location { self.dynamic.coverage_location.unwrap_or(0) } else { g.static_coverage_location };
        let samples = self.effective_samples(g);
        u32::from(a2c) * vk_shader::FRAGMENT_ALPHA_TO_COVERAGE
            | u32::from(a2o) * vk_shader::FRAGMENT_ALPHA_TO_ONE
            | u32::from(c2c) * vk_shader::FRAGMENT_COVERAGE_TO_COLOR
            | (location & 15) << vk_shader::FRAGMENT_COVERAGE_LOCATION_SHIFT
            | (samples & 255) << vk_shader::FRAGMENT_SAMPLES_SHIFT
            | u32::from(self.subpass_views().is_some()) * vk_shader::FRAGMENT_MULTIVIEW
            | u32::from(self.effective_provoking_last(g)) * vk_shader::FRAGMENT_PROVOKING_LAST
    }

    /// The block of the state buffer at `vk_shader::FSR_OFFSET` for the next draw with `g` (`VK_KHR_fragment_shading_rate`): the
    /// pipeline's rate (or the one `vkCmdSetFragmentShadingRateKHR` set, when it is dynamic), the subpass's shading rate
    /// attachment, and the samples of the draw (see [`crate::fsr::words`]).
    pub(super) fn effective_fsr(&self, g: &Graphics) -> [u32; vk_shader::FSR_WORDS as usize] {
        // Sample shading and custom sample locations shade per pixel (the device reports no rate beside either). Conservative rasterization
        // and a sample mask do not: the pixels of a coarse fragment are tested against the primitive one by one, and the passes of the
        // samples the mask leaves out are not drawn.
        let locations = if g.dynamic.sample_locations_enable { self.dynamic.sample_locations_enable.unwrap_or(false) } else { g.static_sample_locations_enable };
        let samples = self.effective_samples(g);
        if g.sample_shading || locations {
            return [0; vk_shader::FSR_WORDS as usize];
        }
        let rate = if g.dynamic.fragment_shading_rate { self.dynamic.fragment_rate.unwrap_or_default() } else { g.static_fragment_rate };
        crate::fsr::words(rate, self.rate_attachment().map(|(_, texel)| texel), samples, self.density_attachment().is_some())
    }

    /// The invocations a fragment of the next draw with `g` may have (`FragInvocationCountEXT`): the samples that `minSampleShading`
    /// asks to be shaded, else one.
    pub(super) fn fragment_invocations(&self, g: &Graphics) -> u32 {
        if !g.sample_shading {
            return 1;
        }
        let samples = self.effective_samples(g).max(1);
        ((g.min_sample_shading.clamp(0.0, 1.0) * samples as f32).ceil() as u32).clamp(1, samples)
    }

    /// The fragment density map of the active render pass: its view, and the size of the framebuffer its regions are worked out from.
    pub(super) fn density_attachment(&self) -> Option<(Arc<ImageView>, (u32, u32))> {
        let a = self.rp.as_ref()?;
        let d = a.rp.density?;
        // (A custom resolve may reduce the fragment area to one pixel: it does.)
        if self.in_custom_resolve() {
            return None;
        }
        let view = a.views.get(d.attachment.used()?)?.clone();
        Some((view, d.extent.unwrap_or((a.fb.width, a.fb.height))))
    }

    /// Binds the fragment density map of the active render pass at the layer a draw to `layer` is shaded by (the view of a multiview
    /// subpass, else the layer of the draw when the pass reads the map by layer, else the first), and states its regions and its
    /// offset in the block of the state buffer at `vk_shader::FDM_OFFSET`.
    pub(super) fn bind_density_map(&mut self, pipe: &Pipeline, g: &Graphics, layer: u32) {
        let Some(slot) = pipe.groups.get(pipe.state_group as usize).and_then(|s| s.density) else { return };
        // (A multisampled image is shaded per pixel whatever the map says.)
        if self.draw_fsr[0] & vk_shader::FSR_ON == 0 || self.effective_samples(g) > 1 {
            return;
        }
        let Some((view, framebuffer)) = self.density_attachment() else { return };
        let by_layer = self.subpass_views().is_some() || self.rp.as_ref().and_then(|a| a.rp.density).is_some_and(|d| d.per_layer);
        let at = if by_layer { layer } else { 0 }.min(view.layer_count.saturating_sub(1));
        let Some(id) = view.attachment_sample(at, 0) else { return };
        self.dst_views.insert((crate::descriptor::RATE_SET, slot, 0), id);
        let size = view.image.mip_extent(view.base_mip);
        let region = crate::fsr::density_region(framebuffer, (size.0, size.1));
        let offset = self.rp.as_ref().and_then(|a| a.density_offsets.get(layer as usize).or_else(|| a.density_offsets.first())).map_or((0, 0), |o| (o.x, o.y));
        self.draw_fdm = crate::fsr::density_words(region, offset, self.fragment_invocations(g));
    }

    /// The view and the texel size of the shading rate attachment of the active subpass.
    pub(super) fn rate_attachment(&self) -> Option<(Arc<ImageView>, (u32, u32))> {
        let a = self.rp.as_ref()?;
        let r = a.rp.subpasses.get(a.subpass)?.rate?;
        Some((a.views.get(r.attachment.used()?)?.clone(), r.texel))
    }

    /// Binds the shading rate attachment of the active subpass, at `layer`, as the texture the fragment shader of `pipe` reads
    /// it from (the draw's bind groups are made with it: see [`crate::descriptor::bind_group`]).
    pub(super) fn bind_rate_attachment(&mut self, pipe: &Pipeline, layer: u32) {
        let Some(slot) = pipe.groups.get(pipe.state_group as usize).and_then(|s| s.rate) else { return };
        if self.draw_fsr[0] & vk_shader::FSR_ATTACHMENT == 0 {
            return;
        }
        let Some((view, _)) = self.rate_attachment() else { return };
        if let Some(id) = view.attachment_sample(layer.min(view.layer_count.saturating_sub(1)), 0) {
            self.dst_views.insert((crate::descriptor::RATE_SET, slot, 0), id);
        }
    }

    /// The discard rectangle test of the next draw with `g` (`VK_EXT_discard_rectangles`), in the layout of the state buffer's
    /// block at `vk_shader::DISCARD_OFFSET`: the test is on when the pipeline states discard rectangles (or the enable is set,
    /// when it is dynamic); the rectangles are those of the pipeline or of `vkCmdSetDiscardRectangleEXT`.
    pub(super) fn effective_discard(&self, g: &Graphics) -> [u32; vk_shader::DISCARD_WORDS as usize] {
        let mut words = [0u32; vk_shader::DISCARD_WORDS as usize];
        let st = g.static_discard.as_ref();
        let enabled = if g.dynamic.discard_enable { self.dynamic.discard_enable.unwrap_or(false) } else { st.is_some() };
        if !enabled {
            return words;
        }
        let mode = if g.dynamic.discard_mode { self.dynamic.discard_mode } else { st.map(|s| s.mode) };
        let exclusive = mode == Some(VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT);
        let rect = |i: usize| if g.dynamic.discard_rectangles { self.dynamic.discard_rects.get(i).copied().flatten() } else { st.and_then(|s| s.rects.get(i).copied()) };
        let count = st.map_or(self.dynamic.discard_rects.len(), |s| s.count as usize).min(vk_shader::MAX_DISCARD_RECTANGLES as usize);
        words[0] = 1 | u32::from(exclusive) << 1;
        words[1] = count as u32;
        for i in 0..count {
            // (A rectangle that was never set is empty.)
            words[2 + 4 * i..][..4].copy_from_slice(&rect_words(rect(i).unwrap_or_default()));
        }
        words
    }

    /// The exclusive scissor (`VK_NV_scissor_exclusive`) the next draw with `g` tests the fragments of its viewport `viewport`
    /// against, as the four words the discard block holds, when the test is on for the viewport: the pipeline states exclusive
    /// scissors (or `vkCmdSetExclusiveScissorEnableNV` enables the viewport's), and a rectangle is set for it.
    pub(super) fn effective_exclusive_scissor(&self, g: &Graphics, viewport: usize) -> Option<[u32; 4]> {
        let enabled = if g.dynamic.exclusive_scissor_enable { self.dynamic.exclusive_enables.get(viewport).copied().flatten().unwrap_or(false) } else { g.static_exclusive_count > 0 };
        let rect = if g.dynamic.exclusive_scissor { self.dynamic.exclusive_scissors.get(viewport).copied().flatten() } else { g.static_exclusive.get(viewport).copied() };
        rect.filter(|_| enabled).map(rect_words)
    }

    /// What the next draw with `g` does to the clip position of its viewport `viewport` (`VK_NV_viewport_swizzle`,
    /// `VK_NV_clip_space_w_scaling`), in the layout of the state buffer's block at `vk_shader::NV_OFFSET`: the swizzle of the
    /// pipeline or of `vkCmdSetViewportSwizzleNV` (none: the identity), and, when the scaling is on (the pipeline's flag or
    /// `vkCmdSetViewportWScalingEnableNV`), the coefficients of the pipeline or of `vkCmdSetViewportWScalingNV` (none: zero).
    pub(super) fn effective_viewport_nv(&self, g: &Graphics, viewport: usize) -> [u32; vk_shader::NV_WORDS as usize] {
        let mut words = [0u32; vk_shader::NV_WORDS as usize];
        words[0] = if g.dynamic.viewport_swizzle { self.dynamic.viewport_swizzles.get(viewport).copied().flatten() } else { g.static_swizzles.get(viewport).copied() }.unwrap_or(0);
        let scaling = if g.dynamic.viewport_w_scaling_enable { self.dynamic.w_scaling_enable.unwrap_or(false) } else { g.static_w_scaling_enable };
        if scaling {
            let (x, y) = if g.dynamic.viewport_w_scaling { self.dynamic.w_scalings.get(viewport).copied().flatten() } else { g.static_w_scalings.get(viewport).copied() }.unwrap_or((0.0, 0.0));
            words[1] = x.to_bits();
            words[2] = y.to_bits();
            words[3] = vk_shader::NV_W_SCALING_ON;
        }
        words
    }

    /// The coverage mask of the next draw with `g`: the bit of each sample the draw covers (the pipeline's `pSampleMask` or
    /// `vkCmdSetSampleMaskEXT`).
    pub(super) fn effective_sample_mask(&self, g: &Graphics) -> u64 {
        if g.dynamic.sample_mask { self.dynamic.sample_mask.unwrap_or(!0) } else { g.static_sample_mask }
    }

    /// The position within the pixel (from its upper left corner) of sample `sample` of the `count` the attachments of the
    /// draw have: the programmed location (`VK_EXT_sample_locations`) when the draw uses them, else the standard one (the pixel
    /// center for a single-sampled draw).
    pub(super) fn sample_position(&self, g: &Graphics, count: u32, sample: u32) -> (f32, f32) {
        let count = count.max(1);
        let enabled = if g.dynamic.sample_locations_enable { self.dynamic.sample_locations_enable.unwrap_or(false) } else { g.static_sample_locations_enable };
        let locations = if g.dynamic.sample_locations { self.dynamic.sample_locations.as_ref() } else { g.static_sample_locations.as_ref() };
        locations.filter(|_| enabled).and_then(|l| l.position(count, sample)).unwrap_or_else(|| if count == 1 { (0.5, 0.5) } else { vk_shader::sample_position(count, sample) })
    }

    /// Works out [`Exec::vertex_in_range`] for the draw `args` with `pipe` (at the start of each draw, see
    /// [`Exec::fetches_in_range`]); only a pipeline with robust vertex access needs it.
    pub(super) fn prove_vertex_range(&mut self, pipe: &Arc<Pipeline>, args: Option<TessArgs>) {
        self.vertex_in_range = false;
        // (A pull plan worked out before this did not know.)
        self.pull_memo.set(None);
        let Kind::Graphics(g) = &pipe.kind else { return };
        if !g.robust_vertex || g.vs_inputs.is_empty() || g.geom.is_some() || g.tess.is_some() || g.mesh.is_some() {
            return;
        }
        // (`VK_TWILIGHT_VERTEX_PROOF=0`: every such draw is pulled, as before the proof; for comparisons.)
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let proven = *ON.get_or_init(|| std::env::var_os("VK_TWILIGHT_VERTEX_PROOF").is_none_or(|v| v != "0")) && self.fetches_in_range(pipe, g, args);
        self.vertex_in_range = proven;
        if times::on() {
            robust_count(if proven {
                if args.is_some_and(|a| a.indexed) { 1 } else { 0 }
            } else {
                2
            });
        }
    }

    /// Whether every vertex attribute the draw `args` fetches is inside the bound range of its vertex buffer
    /// (`vkCmdBindVertexBuffers2`'s size, the buffer's end), so that robust vertex access (out-of-range attributes read zero
    /// with a W of one) and WebGPU's own vertex fetch give the same values: the draw then needs no pulled vertex stage. The
    /// vertices of a draw without indices are its range; those of an indexed draw come from what the host knows of its
    /// indices ([`crate::vertex_bounds`]). Unknown (an indirect draw, indices only the GPU has): `false`.
    fn fetches_in_range(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, args: Option<TessArgs>) -> bool {
        let Some(a) = args else { return false };
        if a.count == 0 || a.instances == 0 {
            return true;
        }
        let instances = (u64::from(a.first_instance), u64::from(a.first_instance) + u64::from(a.instances) - 1);
        let vertices: Option<(u64, u64)> = if !a.indexed {
            Some((u64::from(a.first_vertex), u64::from(a.first_vertex) + u64::from(a.count) - 1))
        } else {
            let bounds = match &self.index {
                Some((buf, off, ty)) => {
                    // (Byte indices, which WebGPU has no format for, are rewritten from what the host reads of them: the pulled
                    // stage reads them as they are.)
                    let size: u32 = match *ty {
                        VK_INDEX_TYPE_UINT16 => 2,
                        VK_INDEX_TYPE_UINT32 => 4,
                        _ => return false,
                    };
                    let room = (buf.size.saturating_sub(*off)).min(self.index_size) / u64::from(size);
                    let (first, end) = (u64::from(a.first_index), u64::from(a.first_index) + u64::from(a.count));
                    let inside = end.min(room).saturating_sub(first);
                    let restart = self.restart_enabled(g) && self.dynamic.restart_index.is_none_or(|r| r == crate::restart::restart_index(size));
                    let Some(b) = crate::vertex_bounds::index_bounds(buf, off + first * u64::from(size), inside, size, restart) else { return false };
                    // (A draw that reads indices past the bound range is pulled: the pulled stage reads them as zeros, and WebGPU
                    // does not draw past its index buffer.)
                    if inside < end - first {
                        return false;
                    }
                    b
                }
                // (A null index buffer supplies zeros.)
                None if self.null_index.is_some() => Some((0, 0)),
                None => return false,
            };
            match bounds {
                Some((lo, hi)) => {
                    let (lo, hi) = (i64::from(lo) + i64::from(a.vertex_offset), i64::from(hi) + i64::from(a.vertex_offset));
                    if lo < 0 || hi > i64::from(u32::MAX) {
                        return false;
                    }
                    Some((lo as u64, hi as u64))
                }
                None => None,
            }
        };
        let vl = self.effective_vertex_layout(pipe, g);
        for (slot, &vb) in vl.bindings.iter().enumerate() {
            if vb == crate::pipeline::DEFAULT_VERTEX_BINDING {
                continue;
            }
            // (Decoded and repacked data is fetched from copies of other sizes; a null buffer is bound as zeros of the draw's
            // size, which an indexed draw does not know.)
            if vl.convert.get(slot).is_some_and(|c| c.is_some()) || vl.repack.get(slot).is_some_and(|&r| r != 0) {
                return false;
            }
            let Some(Some((buf, off))) = self.vbufs.get(vb as usize) else { return false };
            let layout = &vl.buffers[slot];
            let Some((_, last)) = (if layout.step_instance { Some(instances) } else { vertices }) else { continue };
            let stride = if g.dynamic.vertex_stride { u64::from(self.vstrides.get(vb as usize).copied().unwrap_or(0)) } else { layout.array_stride };
            let range = self.vsizes.get(vb as usize).copied().unwrap_or(VK_WHOLE_SIZE);
            let avail = buf.size.saturating_sub(*off).min(range);
            let shift = vl.shifts.get(slot).copied().unwrap_or(0);
            let needed = u128::from(last) * u128::from(stride) + u128::from(shift) + u128::from(vl.reach[slot]);
            if needed > u128::from(avail) || u128::from(*off) + needed > u128::from(buf.gpu_size()) {
                return false;
            }
        }
        true
    }

    /// Whether the draw being made must pull its vertices for robust vertex access: [`Exec::vertex_in_range`] did not prove its
    /// fetches in range. (Outside a draw nothing is proven: an indirect draw of such a pipeline reads its parameters first.)
    pub(super) fn robust_pull(&self, g: &Graphics) -> bool {
        g.robust_vertex && !g.vs_inputs.is_empty() && !(self.in_draw && self.vertex_in_range)
    }

    /// How the next draw with `g` is pulled, when WebGPU cannot draw it as it is: polygon mode LINE and POINT draw the
    /// edges and corners of triangles, an instance divisor other than 1 repeats vertices across instances, a last
    /// provoking vertex takes flat attributes from the other end of a primitive.
    pub(super) fn pull_plan(&self, g: &Graphics) -> Option<PullPlan> {
        // (The stages of a draw ask one after the other, and nothing the plan depends on changes in between.)
        if self.in_draw {
            if let Some(plan) = self.pull_memo.get() {
                return plan;
            }
            let plan = self.pull_plan_for(g, false);
            self.pull_memo.set(Some(plan));
            return plan;
        }
        self.pull_plan_for(g, false)
    }

    /// [`Exec::pull_plan`]; `reads_past`: the draw reads vertex data past the end of a buffer, which WebGPU does not
    /// draw (and Vulkan, without robust vertex access, leaves undefined): the vertex stage fetches the vertices itself.
    pub(super) fn pull_plan_for(&self, g: &Graphics, reads_past: bool) -> Option<PullPlan> {
        g.pull.as_ref()?;
        let prim = match (&g.geom, &g.tess) {
            // The draw is the list of the primitives the mesh shader made.
            _ if g.mesh.is_some() => match g.mesh.as_ref().map(|m| m.facts.prim) {
                Some(vk_shader::MeshPrim::Points) => PullPrim::Points,
                Some(vk_shader::MeshPrim::Lines) => PullPrim::Lines,
                _ => PullPrim::Triangles,
            },
            // The draw is the list of the primitives the geometry shader made.
            (Some(ge), _) => match ge.layout.facts.output {
                vk_shader::GeometryOut::Points => PullPrim::Points,
                vk_shader::GeometryOut::LineStrip => PullPrim::Lines,
                vk_shader::GeometryOut::TriangleStrip => PullPrim::Triangles,
            },
            // The primitives the tessellator generates.
            (None, Some(t)) => match t.layout.prim {
                vk_shader::TessPrim::Points => PullPrim::Points,
                vk_shader::TessPrim::Lines => PullPrim::Lines,
                vk_shader::TessPrim::Triangles => PullPrim::Triangles,
            },
            (None, None) => match self.effective_topology(g) {
                VK_PRIMITIVE_TOPOLOGY_POINT_LIST => PullPrim::Points,
                VK_PRIMITIVE_TOPOLOGY_LINE_LIST => PullPrim::Lines,
                VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => PullPrim::LineStrip,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => PullPrim::Triangles,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => PullPrim::TriangleStrip,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => PullPrim::TriangleFan,
                VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => PullPrim::Lines,
                VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => PullPrim::LineStrip,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => PullPrim::Triangles,
                VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => PullPrim::TriangleStrip,
                _ => return None,
            },
        };
        let adjacency = g.geom.is_none()
            && g.tess.is_none()
            && g.mesh.is_none()
            && matches!(
                self.effective_topology(g),
                VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY
                    | VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY
                    | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY
                    | VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY
            );
        let triangles = matches!(prim, PullPrim::Triangles | PullPrim::TriangleStrip | PullPrim::TriangleFan);
        let polygon = match (triangles, self.effective_polygon_mode(g)) {
            (true, VK_POLYGON_MODE_LINE) => PullPolygon::Line,
            (true, VK_POLYGON_MODE_POINT) => PullPolygon::Point,
            _ => PullPolygon::Fill,
        };
        // (A geometry or mesh shader's passes fetch the vertices themselves, and a geometry shader's order the flat attributes too.)
        let own = g.geom.is_none() && g.tess.is_none() && g.mesh.is_none();
        let limits = self.dev.adapter.limits();
        let (max_buffers, max_attributes) = (limits.max_vertex_buffers as usize, limits.max_vertex_attributes as usize);
        let divisors = own
            && (reads_past
                || self.input(g).is_some_and(|vi| vi.needs_pull(&g.vs_inputs) || vi.needs_reinterpret(&g.vs_input_kinds) || vi.exceeds_vertex_limits(&g.vs_inputs, max_buffers, max_attributes, g.dynamic.vertex_stride) || self.robust_pull(g)));
        let provoking = own && prim != PullPrim::Points && self.effective_provoking_last(g);
        // Points and lines are a pixel wide in WebGPU: larger ones (a size the stage writes, a width the state sets) are quads.
        let points_out = prim == PullPrim::Points || (triangles && polygon == PullPolygon::Point);
        let lines_out = matches!(prim, PullPrim::Lines | PullPrim::LineStrip | PullPrim::LineLoop) || (triangles && polygon == PullPolygon::Line);
        // Points and lines of a pipeline whose fragment stage tests its pixels against them (rectangular lines: the other styles
        // are not conservative).
        // (A mesh shader's primitives are enlarged like a vertex shader's: its records are what the stage reads either way.)
        let conservative_mode = g.conservative && (own || g.mesh.is_some()) && self.effective_conservative(g).0 != VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
        let conservative_points = conservative_mode && prim == PullPrim::Points && polygon == PullPolygon::Fill;
        let large_points = points_out && (g.writes_point_size || g.reads_point_coord || conservative_points);
        // The lines of a line primitive (not the edges of polygons) are stippled, when the fragment shader reads their quads'
        // coordinates. Lines with a stipple are Bresenham's unless the mode says otherwise (strictLines is false).
        let stipple = g.line_coord && matches!(prim, PullPrim::Lines | PullPrim::LineStrip | PullPrim::LineLoop) && self.effective_stipple(g).is_some();
        let line_style = match self.effective_line_mode(g) {
            VK_LINE_RASTERIZATION_MODE_BRESENHAM if g.line_coord && self.effective_samples(g) > 1 => Some(LineStyle::BresenhamMultisample),
            VK_LINE_RASTERIZATION_MODE_BRESENHAM => Some(LineStyle::Bresenham),
            VK_LINE_RASTERIZATION_MODE_RECTANGULAR => Some(LineStyle::Rectangle),
            VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH if g.line_coord => Some(LineStyle::Smooth),
            VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH => Some(LineStyle::Rectangle),
            _ => stipple.then_some(LineStyle::Bresenham),
        };
        let conservative_lines = conservative_mode && matches!(prim, PullPrim::Lines | PullPrim::LineStrip | PullPrim::LineLoop) && line_style.is_none_or(|s| s == LineStyle::Rectangle);
        let wide_lines = lines_out && (self.effective_line_width(g) > 1.0 || line_style.is_some() || conservative_lines);
        // (A tessellated draw is its evaluation shader's own vertex stage unless it needs the records.)
        let tess_records = g.tess.is_some() && g.geom.is_none() && (g.tes_stores || g.writes_cull || polygon != PullPolygon::Fill || large_points || wide_lines);
        // Triangles of a pipeline whose fragment stage tests its pixels against them (see `PullPlan::conservative`).
        let conservative = conservative_mode && ((triangles && polygon == PullPolygon::Fill) || conservative_points || conservative_lines);
        // Triangles whose fragment stage works out the mask of the samples they cover: the vertex stage passes the offsets to their
        // vertices, and does not enlarge them.
        let conservative = conservative || (triangles && polygon == PullPolygon::Fill && self.mask_in_samples(g).is_some());
        let plain = g.tess.is_none() && (g.vs_capture || g.reads_primitive_id || g.writes_cull || divisors || provoking || adjacency || conservative || self.ms_active(g));
        (g.geom.is_some() || g.mesh.is_some() || tess_records || plain || (g.tess.is_none() && (polygon != PullPolygon::Fill || large_points || wide_lines)))
            .then_some(PullPlan { prim, polygon, large_points, wide_lines, line_style: line_style.unwrap_or_default(), stipple: stipple && wide_lines, adjacency, conservative })
    }

    /// Whether the bound graphics pipeline pulls the vertices of draws made with the current state (the draw
    /// parameters are then read on the host, like those of tessellated draws).
    pub(super) fn gfx_pulls(&self) -> bool {
        self.gfx.as_ref().is_some_and(|p| matches!(&p.kind, Kind::Graphics(g) if self.pull_plan(g).is_some()))
    }

    /// Runs the vertex shader of the draw `a` as a compute pass that writes a record per vertex (for a vertex shader
    /// that stores to buffers or images, which WebGPU's vertex stage cannot). Ends the open render pass: the caller
    /// resumes it. `None` when there is nothing to draw.
    pub(super) fn capture_pass(&mut self, pipe: &Arc<Pipeline>, g: &Graphics, a: &TessArgs) -> Option<CaptureRun> {
        let source = g.pull.as_ref()?;
        if a.count == 0 || a.instances == 0 {
            return None;
        }
        let fetch = match self.input(g) {
            Some(vi) => Fetch::new(&g.vs_inputs, &vi.bindings, &vi.attributes, &vi.divisors, self.dev.enabled.linear_srgb_vertices(), crate::tessellation::pull_slots(self.dev.adapter.limits())),
            None => Ok(Fetch::default()),
        };
        let fetch = fetch.ok()?;
        let inputs = self.pull_inputs(g.dynamic.vertex_stride, &fetch.attribs, &fetch.slots, a)?;
        let kind = inputs.index.map_or(IndexKind::None, |i| i.1);
        let spec = CaptureSpec { attribs: fetch.pulled.clone(), slots: fetch.slots.len() as u32, index: kind };
        let cap = source.capture(self.dev, &spec)?;
        let records = u64::from(a.count) * u64::from(a.instances);
        let bytes = records * u64::from(cap.record_words) * 4;
        let limits = self.dev.adapter.limits();
        if bytes > limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) {
            // (Made again as draws of fewer instances or vertices: see `Exec::draw_cut`.)
            self.draw_too_big(bytes, a.count, a.instances);
            return None;
        }
        let pull = pull_uniform(&PullParams {
            first: a.first_vertex,
            count: a.count,
            index_offset: inputs.index.map_or(0, |i| i.2),
            base_vertex: a.vertex_offset,
            base_instance: a.first_instance,
            instances: a.instances,
            attribs: inputs.attribs,
            index_limit: inputs.index_limit,
        });
        let (pull_buf, pull_off) = self.stream.stage(&pull, 256);
        let cache = self.stream.scratch_buffer("vk vertex records", bytes.max(4), buffer_usage::STORAGE);
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        let mut entries = vec![buffer(extra::PULL, pull_buf, pull_off, Some(pull.len() as u64)), buffer(extra::CACHE_OUT, cache, 0, Some(bytes.max(4).next_multiple_of(4)))];
        for (i, &b) in inputs.slot_buffers.iter().enumerate() {
            entries.push(buffer(extra::FIRST_SLOT + i as u32, b, 0, None));
        }
        if let Some((b, _, _)) = inputs.index {
            entries.push(buffer(extra::FIRST_SLOT + inputs.slot_buffers.len() as u32, b, 0, None));
        }
        let group = self.extra_group(&cap.bgl, entries);

        let mask = self.unfilterable_mask(pipe, 0);
        let bv = (mask != 0).then(|| pipe.binding_variant(mask));
        let groups: &[GroupSpec] = match &bv {
            Some(v) => &v.groups,
            None => &pipe.groups,
        };
        let (pipeline, stage) = cap.pipeline(self.dev, source, mask, groups);
        self.stream.end_pass();
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline.id()));
        if self.bind_groups(pipe, &stage, 0, false, super::ViewportXform::default()).is_none() {
            self.stream.end_pass();
            return None;
        }
        self.stream.pass_command(Command::SetBindGroup { index: source.extra_group, group, dynamic_offsets: Vec::new() });
        let (x, y) = super::tess::grid(records.div_ceil(64));
        self.stream.pass_command(Command::Dispatch { x, y, z: 1 });
        self.stream.end_pass();
        Some(CaptureRun { cache, list: None, draw: None, bytes: bytes.max(4) })
    }

    /// Prepares the pulled vertex stage for the draw `a`: its module, its buffers and the extra group that binds them.
    /// `face`: the faces to keep (polygon mode draws are culled by the vertex stage). `capture`: the records a
    /// capture pass wrote (the vertex shader does not run here). `None` when there is nothing to draw.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pulled_run(&mut self, g: &Graphics, a: &TessArgs, plan: PullPlan, face: Option<PulledFace>, capture: Option<&CaptureRun>) -> Option<PulledRun> {
        let PullPlan { prim, polygon, large_points, wide_lines, line_style, stipple, adjacency, conservative } = plan;
        let source = g.pull.as_ref()?;
        // The draw reads the records through a list the passes before it made, or the application's own draw.
        let list = capture.and_then(|c| c.list.as_ref());
        let a = &list.map(|(_, args)| *args).or(capture.and_then(|c| c.draw)).unwrap_or(*a);
        let (fetch, inputs) = if capture.is_some() {
            let index = list.map(|(b, args)| (*b, IndexKind::U32, u64::from(args.first_index) * 4));
            (Fetch::default(), PullInputs { slot_buffers: Vec::new(), attribs: Vec::new(), index, index_limit: None })
        } else {
            let fetch = match self.input(g) {
                Some(vi) => Fetch::new(&g.vs_inputs, &vi.bindings, &vi.attributes, &vi.divisors, self.dev.enabled.linear_srgb_vertices(), crate::tessellation::pull_slots(self.dev.adapter.limits())),
                None => Ok(Fetch::default()),
            };
            let fetch = fetch.ok()?;
            let inputs = self.pull_inputs(g.dynamic.vertex_stride, &fetch.attribs, &fetch.slots, a)?;
            (fetch, inputs)
        };
        let kind = if list.is_some() { IndexKind::U32 } else if capture.is_some() { IndexKind::None } else { inputs.index.map_or(IndexKind::None, |i| i.1) };
        let cfg = PulledConfig {
            prim,
            polygon,
            index: kind,
            provoking_last: g.geom.is_none() && g.tess.is_none() && self.effective_provoking_last(g),
            unrotate_list: g.geom.is_some() && self.effective_provoking_last(g),
            face,
            attribs: fetch.pulled.clone(),
            slots: fetch.slots.len() as u32,
            cache: capture.is_some(),
            cull: g.writes_cull,
            large_points,
            wide_lines,
            line_style,
            stipple,
            adjacency,
            conservative,
        };
        let vertex_count = cfg.vertex_count(a.count);
        if vertex_count == 0 || a.instances == 0 {
            return None;
        }
        let module = source.module(self.dev, &cfg)?;
        let mut pull = pull_uniform(&PullParams {
            first: a.first_vertex,
            count: a.count,
            index_offset: inputs.index.map_or(0, |i| i.2),
            base_vertex: a.vertex_offset,
            base_instance: a.first_instance,
            instances: a.instances,
            attribs: inputs.attribs,
            index_limit: inputs.index_limit,
        });
        // (The primitives the stage numbers are the draw's own: those of tessellation and geometry shaders carry their numbers.)
        if g.tess.is_none() && g.geom.is_none() && g.mesh.is_none() {
            vk_shader::set_pull_prim_base(&mut pull, self.prim_base);
        }
        let (pull_buf, pull_off) = self.stream.stage(&pull, 256);
        let buffer = |binding: u32, buffer: BufferId, offset: u64, size: Option<u64>| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
        let mut entries = vec![buffer(extra::PULL, pull_buf, pull_off, Some(pull.len() as u64))];
        if let Some(c) = capture {
            entries.push(buffer(extra::CACHE_OUT, c.cache, 0, Some(c.bytes.next_multiple_of(4))));
            if let Some((b, _, _)) = inputs.index {
                entries.push(buffer(extra::FIRST_SLOT, b, 0, None));
            }
        } else {
            for (i, &b) in inputs.slot_buffers.iter().enumerate() {
                entries.push(buffer(extra::FIRST_SLOT + i as u32, b, 0, None));
            }
            if let Some((b, _, _)) = inputs.index {
                entries.push(buffer(extra::FIRST_SLOT + inputs.slot_buffers.len() as u32, b, 0, None));
            }
        }
        let group = self.extra_group(&module.bgl, entries);
        Some(PulledRun { module, group, extra_group: source.extra_group, vertex_count, instances: a.instances, first_instance: a.first_instance })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rectangle_is_four_words_with_the_end_exclusive_and_saturating() {
        let r = VkRect2D { offset: VkOffset2D { x: -4, y: 7 }, extent: VkExtent2D { width: 10, height: 3 } };
        assert_eq!(rect_words(r), [-4i32 as u32, 7, 6, 10]);
        let huge = VkRect2D { offset: VkOffset2D { x: 5, y: 0 }, extent: VkExtent2D { width: u32::MAX, height: 1 } };
        assert_eq!(rect_words(huge)[2], i32::MAX as u32);
    }
}
