//! The draw-time bindless dispatch tables (TS `prepareDrawResources` / `fillBindlessTables` of
//! `src/gl/context-bindless.ts`).
//!
//! Shaders hold handles as uvec2 values and look textures up through a per-draw table of slots: bindings of the
//! program declared for each sampler / image type used through handles (`BINDLESS_STAGE_UNITS` slots per type and
//! stage), filled here from the resident handles of a matching type (virtual texture / image units
//! `BINDLESS_UNIT_BASE + slot`, kept in `BindlessState` and read by `draw/lookup.rs`) and whose handle values the
//! shader compares (the table uniform).

use std::collections::{BTreeMap, HashSet};

use gl_shader::translator::ShaderStage;
use gl_shader::types_layout::{SamplerOrImage, BINDLESS_STAGE_UNITS, BINDLESS_TYPE_UNITS, BINDLESS_UNIT_BASE, BL_STAGES};
use gl_shader::types::{type_name, unhandle, GType, SampledKind};

use super::{Handle, HandleKind};
use crate::enums::*;
use crate::formats::ComponentKind;
use crate::mappings::sampler_target;
use crate::textures::{ImageUnit, Texture};
use crate::Context;

/// A candidate for a table slot.
struct Cand {
    value: (u32, u32),
    texture: u32,
    sampler: u32,
    image: Option<ImageUnit>,
}

fn stage_of(name: &str) -> Option<ShaderStage> {
    ShaderStage::parse(name)
}

fn kind_ok(tex: &Texture, s: SampledKind) -> bool {
    let Some(f) = tex.format.as_ref() else { return false };
    match s {
        SampledKind::Int => f.kind == ComponentKind::Sint,
        SampledKind::Uint => f.kind == ComponentKind::Uint || f.stencil,
        SampledKind::Float => f.kind != ComponentKind::Sint && f.kind != ComponentKind::Uint,
    }
}

fn words(v: u64) -> (u32, u32) {
    (v as u32, (v >> 32) as u32)
}

impl Context {
    /// Fills the bindless dispatch tables of the active programs (TS `prepareDrawResources`).
    pub(crate) fn bindless_prepare_draw(&mut self) {
        // Programs without bindless slots cost one scan of their samplers; with no handle and no bindless
        // uniforms there is nothing to fill.
        let progs = self.active_stages().all_programs();
        if progs.is_empty() {
            return;
        }
        // (Nothing to fill for programs with no bindless slots.)
        if !self.share.lock().any_program_bindless(&progs) {
            return;
        }
        self.bindless_prune();
        for p in progs {
            self.fill_bindless_tables(p);
        }
    }

    fn fill_bindless_tables(&mut self, program: u32) {
        let share = self.share_ref();
        let mut writes: Vec<(usize, u32, u32)> = Vec::new();
        {
            let t = share.lock();
            let Some(p) = t.program_opt(program) else { return };
            let Some(layout) = p.layout.as_ref() else { return };
            // Slots by table base unit: the type and the units.
            let mut slots: BTreeMap<i64, (SamplerOrImage, Vec<i64>)> = BTreeMap::new();
            let mut add = |ty: SamplerOrImage, unit: i64| {
                if unit < BINDLESS_UNIT_BASE {
                    return;
                }
                let base = unit - ((unit - BINDLESS_UNIT_BASE) % BINDLESS_STAGE_UNITS);
                slots.entry(base).or_insert_with(|| (ty, Vec::new())).1.push(unit);
            };
            for s in &layout.samplers {
                add(SamplerOrImage::Sampler(s.ty), s.unit);
            }
            for im in &layout.images {
                add(SamplerOrImage::Image(im.ty), im.unit);
            }
            if slots.is_empty() {
                return;
            }
            let data = &p.uniform_data;
            let read = |off: i64| -> (u32, u32) {
                let o = usize::try_from(off).unwrap_or(usize::MAX);
                match data.get(o..o.saturating_add(8)) {
                    Some(b) => (u32::from_le_bytes([b[0], b[1], b[2], b[3]]), u32::from_le_bytes([b[4], b[5], b[6], b[7]])),
                    None => (0, 0),
                }
            };
            // Handle values held by the bindless uniforms a stage uses (CPU-known), and units they name, by stage.
            let mut held_by: BTreeMap<&str, (HashSet<u64>, Vec<i64>)> = BTreeMap::new();
            let mut heldof = |stage: &str| -> (HashSet<u64>, Vec<i64>) {
                if let Some(h) = held_by.get(stage) {
                    return h.clone();
                }
                let mut held = HashSet::new();
                let mut unit_refs = Vec::new();
                let used = stage_of(stage).and_then(|s| layout.stages.get(&s)).and_then(|ts| ts.used_resources.as_ref());
                for u in &layout.uniforms {
                    let bh = match &u.ty {
                        GType::Sampler(s) => s.bh,
                        GType::Image(i) => i.bh,
                        _ => false,
                    };
                    if !bh || u.block_index != -1 {
                        continue;
                    }
                    if let Some(used) = used {
                        let root = u.name.split(['.', '[']).next().unwrap_or("");
                        if !used.contains(&format!("uniform:{root}")) {
                            continue;
                        }
                    }
                    for e in 0..u.size {
                        let (lo, hi) = read(u.offset + e * if u.size > 1 { u.array_stride } else { 0 });
                        if hi == 0 {
                            unit_refs.push(i64::from(lo));
                        } else {
                            held.insert((u64::from(hi) << 32) | u64::from(lo));
                        }
                    }
                }
                for s in &layout.samplers {
                    if s.unit < BINDLESS_UNIT_BASE && s.vars.iter().any(|v| v.stage.as_str() == stage) {
                        unit_refs.push(s.unit);
                    }
                }
                held_by.insert(stage_static(stage), (held.clone(), unit_refs.clone()));
                (held, unit_refs)
            };
            let resident: Vec<Handle> = self.ext.bindless.handles.values().filter(|h| h.resident).copied().collect();
            for (base, (ty, mut units)) in slots {
                let stage_i = (((base - BINDLESS_UNIT_BASE) % BINDLESS_TYPE_UNITS) / BINDLESS_STAGE_UNITS) as usize;
                let stage = BL_STAGES.get(stage_i).copied().unwrap_or("vertex");
                let (held, unit_refs) = heldof(stage);
                let (is_sampler, dim, arrayed, ms, sk) = match ty {
                    SamplerOrImage::Sampler(s) => (true, s.dim, s.arrayed, s.ms, s.s),
                    SamplerOrImage::Image(i) => (false, i.dim, i.arrayed, i.ms, i.s),
                };
                let target = sampler_target(dim.as_str(), arrayed, ms);
                let want = if is_sampler { HandleKind::Texture } else { HandleKind::Image };
                let mut from: Vec<&Handle> = resident
                    .iter()
                    .filter(|h| h.kind == want && t.textures.get(h.texture).is_some_and(|x| x.target == target && kind_ok(x, sk)))
                    .collect();
                from.sort_by_key(|h| (!held.contains(&h.value), h.value));
                let mut cands: Vec<Cand> = Vec::new();
                for h in &from {
                    cands.push(Cand {
                        value: words(h.value),
                        texture: h.texture,
                        sampler: h.sampler,
                        image: (h.kind == HandleKind::Image)
                            .then(|| ImageUnit { texture: h.texture, level: h.level, layered: h.layered, layer: h.layer, access: h.access, format: h.format }),
                    });
                }
                let mut seen = HashSet::new();
                for &unit in &unit_refs {
                    if !seen.insert(unit) {
                        continue;
                    }
                    let Ok(ui) = usize::try_from(unit) else { continue };
                    if is_sampler {
                        let name = self.textures.bound_name(ui, target);
                        if name != 0 && t.textures.get(name).is_some_and(|x| kind_ok(x, sk)) {
                            cands.push(Cand { value: (unit as u32, 0), texture: name, sampler: self.textures.sampler_name(ui), image: None });
                        }
                    } else if let Some(iu) = self.textures.images.get(ui).copied() {
                        if iu.texture != 0 && t.textures.get(iu.texture).is_some_and(|x| x.target == target) {
                            cands.push(Cand { value: (unit as u32, 0), texture: iu.texture, sampler: 0, image: Some(iu) });
                        }
                    }
                }
                let gt = match ty {
                    SamplerOrImage::Sampler(s) => GType::Sampler(s),
                    SamplerOrImage::Image(i) => GType::Image(i),
                };
                let name = format!("_wblh_{stage}_{}", type_name(&unhandle(&gt)));
                let leaf = layout.builtin_uniforms.iter().find(|b| b.name == name || b.name == format!("{name}[0]"));
                units.sort_unstable();
                // Fragment tables with more candidates than slots: one chunk per pass of the draw.
                let fragment = stage == "fragment";
                let chunk = if fragment { self.draw.bindless_pass_index.unwrap_or(0) as usize } else { 0 };
                let held_count = from.iter().filter(|h| held.contains(&h.value)).count();
                if fragment && self.draw.bindless_pass_index.is_none() && held_count > units.len() {
                    let passes = held_count.div_ceil(units.len()) as u32;
                    self.draw.bindless_passes = self.draw.bindless_passes.max(passes);
                }
                for (k, &unit) in units.iter().enumerate() {
                    let c = cands.get(chunk * units.len() + k);
                    if is_sampler {
                        match c {
                            Some(c) => {
                                self.ext.bindless.vtex.insert(unit, (target, c.texture));
                                self.ext.bindless.vsampler.insert(unit, c.sampler);
                            }
                            None => {
                                self.ext.bindless.vtex.remove(&unit);
                                self.ext.bindless.vsampler.remove(&unit);
                            }
                        }
                    } else {
                        let iu = c.and_then(|c| c.image).unwrap_or(self.textures.unbound_image);
                        self.ext.bindless.vimage.insert(unit, iu);
                    }
                    if let Some(leaf) = leaf {
                        let off = leaf.offset + (unit - base) * if leaf.array_stride != 0 { leaf.array_stride } else { 16 };
                        let (lo, hi) = c.map_or((0, 0xffff_ffff), |c| c.value);
                        if read(off) != (lo, hi) {
                            if let Ok(o) = usize::try_from(off) {
                                writes.push((o, lo, hi));
                            }
                        }
                    }
                }
            }
        }
        if writes.is_empty() {
            return;
        }
        let mut t = share.lock();
        if let Some(p) = t.program_opt_mut(program) {
            for (o, lo, hi) in writes {
                if let Some(dst) = p.uniform_data.get_mut(o..o + 8) {
                    dst[..4].copy_from_slice(&lo.to_le_bytes());
                    dst[4..].copy_from_slice(&hi.to_le_bytes());
                }
            }
            p.uniform_version += 1;
        }
    }

    /// The image unit state of a virtual (bindless table) image unit.
    pub(crate) fn virtual_image_unit(&self, unit: i64) -> Option<ImageUnit> {
        self.ext.bindless.vimage.get(&unit).copied()
    }
}

/// `BL_STAGES` entry of `s` (a `'static` key for the per-stage cache).
fn stage_static(s: &str) -> &'static str {
    BL_STAGES.iter().copied().find(|b| *b == s).unwrap_or("vertex")
}
