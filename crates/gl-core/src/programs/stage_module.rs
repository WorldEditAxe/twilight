//! Stage module: the WGSL module of a program stage for given options (cached on the program). Ports
//! `src/gl/programs/stage-module.ts`.
//!
//! The module of a draw depends on the state the bound textures, images and buffers are in (multisample layouts,
//! image formats and aliases, storage buffer aliasing, atomic counter ranges, cube map filtering ...): the
//! *variant* of the module. [`Context::stage_module`] derives the variant options and a key from that state,
//! builds the module through `gl_shader::linker::build_stage_module` under the share group's lock when the
//! program has none for the key yet, and returns plain `Send` data: the GPU shader module (a lease from the
//! device-wide cache) and the module's binding table.

use std::collections::BTreeMap;
use std::sync::Arc;

use gl_shader::linker::stage_module::build_stage_module;
use gl_shader::linker::{BindingKind, ModuleOptions, StageModule};
use gl_shader::translator::ShaderStage;
use gl_shader::translator::stage_types::ImageAccessKind;
use gpu::{ModuleRef, ShaderModuleDesc};

use crate::enums::*;
use crate::share::ShareTables;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// A module built for one variant of a program stage: the GPU module and its interface (TS `{ module, info }`).
#[derive(Clone, Debug)]
pub struct StageModuleRef {
    pub module: ModuleRef,
    pub info: Arc<StageModule>,
}

/// Storage buffer bindings of a stage module (counted against `maxStorageBuffersPerShaderStage`) (TS
/// `storageBindingCount`).
pub fn storage_binding_count(info: &StageModule) -> usize {
    info.bindings
        .iter()
        .filter(|b| {
            matches!(b.kind, BindingKind::Ubo | BindingKind::Default) && b.storage
                || matches!(b.kind, BindingKind::Ssbo | BindingKind::Atomic | BindingKind::Atomicpack | BindingKind::Imagebuf | BindingKind::Imagepool | BindingKind::Blockpool | BindingKind::Sharedmem | BindingKind::Virtualbase | BindingKind::Sparseres | BindingKind::Sparseresimg)
        })
        .count()
}

fn used_in(stage: ShaderStage, mut it: impl Iterator<Item = ShaderStage>) -> bool {
    it.any(|s| s == stage)
}

/// `${i}${sep}${v}` of each entry of an integer-keyed map, joined with ',' (the TS `Object.entries(..).map(..).join(',')`
/// of an object with integer keys: ascending).
fn join_entries<V>(m: &BTreeMap<i64, V>, sep: &str, f: impl Fn(&V) -> String) -> String {
    if m.is_empty() {
        return String::new();
    }
    m.iter().map(|(i, v)| format!("{i}{sep}{}", f(v))).collect::<Vec<_>>().join(",")
}

impl Context {
    /// AMD_seamless_cubemap_per_texture: the cube map on `unit` (or its sampler object) filters seamlessly.
    fn cube_seamless_at(&self, t: &ShareTables, unit: i64) -> bool {
        let tex = self.unit_texture(t, unit, GL_TEXTURE_CUBE_MAP);
        self.unit_sampler_params(t, unit).or_else(|| tex.map(|x| &x.params)).is_some_and(|p| p.cube_seamless)
    }

    /// Whether the float cube map sampler on `unit` reduces with MIN / MAX (ARB_texture_filter_minmax): it is
    /// filtered by hand through the faces' 2D array view (the non-seamless variant).
    fn minmax_cube(&self, t: &ShareTables, unit: i64) -> bool {
        let tex = self.unit_texture(t, unit, GL_TEXTURE_CUBE_MAP);
        match tex {
            Some(x) if x.format.is_some() => self.unit_sampler_params(t, unit).unwrap_or(&x.params).reduction_mode != GL_WEIGHTED_AVERAGE_ARB,
            _ => false,
        }
    }

    /// Whether the sampler on `unit` asks a texture of a format the device cannot filter to filter.
    fn unfilterable_linear(&self, t: &ShareTables, unit: i64, target: GLenum) -> bool {
        let Some(tex) = self.unit_texture(t, unit, target) else { return false };
        let Some(info) = tex.format.as_ref() else { return false };
        let p = self.unit_sampler_params(t, unit).unwrap_or(&tex.params);
        !info.depth && info.sample_type == crate::formats::SampleType::UnfilterableFloat && (p.mag_filter == GL_LINEAR || (p.min_filter != GL_NEAREST && p.min_filter != GL_NEAREST_MIPMAP_NEAREST))
    }

    /// Whether the float 1D / 2D sampler on `unit` is filtered by hand (the manual variant of the module,
    /// borderTexelHelpers): an axis wraps with GL_MIRROR_CLAMP_TO_EDGE (the hardware path cannot apply texel
    /// offsets before the mirror clamp), or with GL_CLAMP / CLAMP_TO_BORDER while the hardware path with border
    /// color blending is not exact: it weighs the border by the base level footprint of one filter, so mipmapped
    /// filtering or different min / mag filters go through the manual path. Min / max reduction and linear
    /// filtering of depth textures (WebGPU cannot filter depth formats) are manual too. Textures with stored border
    /// texels (compatibility images with a border, `border.rs`) read them through the manual variant.
    fn border_texels_in_use(&self, t: &ShareTables, unit: i64, target: GLenum) -> bool {
        let Some(tex) = self.unit_texture(t, unit, target) else { return false };
        let Some(info) = tex.format.as_ref() else { return false };
        let p = self.unit_sampler_params(t, unit).unwrap_or(&tex.params);
        if p.reduction_mode != GL_WEIGHTED_AVERAGE_ARB && !info.stencil {
            return true;
        }
        if self.unfilterable_linear(t, unit, target) {
            return true;
        }
        if info.depth
            && tex.params.depth_stencil_mode != GL_STENCIL_INDEX
            && (p.mag_filter == GL_LINEAR || (p.min_filter != GL_NEAREST && p.min_filter != GL_NEAREST_MIPMAP_NEAREST))
        {
            return true;
        }
        if target != GL_TEXTURE_1D && target != GL_TEXTURE_2D {
            // Arrays, 3D textures and cube maps (non-seamless): only for their stored border texels.
            if target == GL_TEXTURE_CUBE_MAP && self.cube_seamless_global() {
                return false;
            }
            let axes: Vec<GLenum> = match target {
                GL_TEXTURE_3D => vec![p.wrap_s, p.wrap_t, p.wrap_r],
                GL_TEXTURE_1D_ARRAY => vec![p.wrap_s],
                _ => vec![p.wrap_s, p.wrap_t],
            };
            return tex.has_border_texels() && axes.iter().any(|&m| m == 0x2900 || m == GL_CLAMP_TO_BORDER);
        }
        let axes: &[GLenum] = if target == GL_TEXTURE_2D { &[p.wrap_s, p.wrap_t] } else { &[p.wrap_s] };
        // GL_MIRROR_CLAMP_TO_EDGE: the hardware path clamps the coordinate before texel offsets apply.
        if axes.contains(&GL_MIRROR_CLAMP_TO_EDGE) {
            return true;
        }
        if !axes.iter().any(|&m| m == 0x2900 || m == GL_CLAMP_TO_BORDER) {
            return false;
        }
        if tex.has_border_texels() {
            return true;
        }
        let mipmapped = p.min_filter != GL_NEAREST && p.min_filter != GL_LINEAR;
        let min_lin = matches!(p.min_filter, GL_LINEAR | GL_LINEAR_MIPMAP_NEAREST | GL_LINEAR_MIPMAP_LINEAR);
        mipmapped || min_lin != (p.mag_filter == GL_LINEAR)
    }

    /// Whether the 1D / 2D (array) or cube map shadow sampler on `unit` compares stored border texels (compatibility depth
    /// images with a border, `border.rs`; GL 4.6 8.14.2, 8.23): the comparison by hand of the shader (`_wbtd_<tex>`, the
    /// gathers' `_wbtg_<tex>`, a cube map's faces filtered by hand, `_wnsc_<tex>` / `_wnsg_<tex>`) reaches them with
    /// GL_CLAMP_TO_BORDER or GL_CLAMP (a gather's footprint is the linear filter's whatever the filter; nearest filtering
    /// clamps to the edge texels, table 8.28, which the helpers do).
    fn shadow_border_texels_in_use(&self, t: &ShareTables, unit: i64, target: GLenum) -> bool {
        let Some(tex) = self.unit_texture(t, unit, target) else { return false };
        if !tex.has_border_texels() {
            return false;
        }
        let p = self.unit_sampler_params(t, unit).unwrap_or(&tex.params);
        let reaches = |w: GLenum| w == GL_CLAMP_TO_BORDER || w == 0x2900;
        reaches(p.wrap_s) || (matches!(target, GL_TEXTURE_2D | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_CUBE_MAP) && reaches(p.wrap_t))
    }

    /// Get (and cache) the WGSL module of a program stage for given options (TS `stageModule`). `opts` are the
    /// draw's own options; the state-dependent variant options are added here, and `key` identifies `opts`.
    ///
    /// `tbl` is the share group's tables, locked by the caller: `opts` may hold gl-shader values that share `Rc`s
    /// with the program's stages (varyings), which must be created and dropped under the lock (see
    /// `CONVENTIONS.md`). The options are consumed here.
    pub(crate) fn stage_module(&self, tbl: &mut ShareTables, prog: u32, stage: ShaderStage, opts: ModuleOptions, key: &str) -> GlResult<StageModuleRef> {
        self.stage_module_with(tbl, prog, stage, move || opts, key)
    }

    /// [`Context::stage_module`] with the options made by `make`, which runs only when the module is not built yet
    /// (the options of a draw are large and owned: a module found in the program's cache needs none of them).
    pub(crate) fn stage_module_with(&self, tbl: &mut ShareTables, prog: u32, stage: ShaderStage, make: impl FnOnce() -> ModuleOptions, key: &str) -> GlResult<StageModuleRef> {
        // -- the variant: everything below only reads the tables; the program is updated at the end.
        let (mut mopts, k, label_name) = {
            let p = tbl.program_opt(prog).ok_or_else(|| GlError::invalid_operation("stage module: not a program"))?;
            let layout = p.layout.as_ref().ok_or_else(|| GlError::invalid_operation("stage module: the program is not linked"))?;
            let layout: &gl_shader::linker::ProgramLayout = layout;
            let tbl: &ShareTables = tbl;
            let mut ms_layered: Vec<i64> = Vec::new();
            // sampler2DMS bound to emulated multisample textures: a variant with per-sample layered bindings.
            for (i, s) in layout.samplers.iter().enumerate() {
                if !s.ty.ms || s.ty.arrayed || !used_in(stage, s.vars.iter().map(|v| v.stage)) {
                    continue;
                }
                if self.unit_texture(tbl, s.unit, GL_TEXTURE_2D_MULTISAMPLE).is_some_and(|tex| crate::draw::ms_emulation::ms_emu_of(self, tbl, tex) > 0) {
                    ms_layered.push(i as i64);
                }
            }
            // Integer multisample samplers on textures of the other signedness: a variant declaring the texture's.
            let mut ms_sign_flip: Vec<i64> = Vec::new();
            for (i, s) in layout.samplers.iter().enumerate() {
                if !s.ty.ms || s.ty.s == gl_shader::types::SampledKind::Float || !used_in(stage, s.vars.iter().map(|v| v.stage)) {
                    continue;
                }
                let target = if s.ty.arrayed { GL_TEXTURE_2D_MULTISAMPLE_ARRAY } else { GL_TEXTURE_2D_MULTISAMPLE };
                let kind = self.unit_texture(tbl, s.unit, target).and_then(|x| x.format).map(|f| f.kind);
                use crate::formats::ComponentKind::{Sint, Uint};
                let sampler_kind = if s.ty.s == gl_shader::types::SampledKind::Int { Sint } else { Uint };
                if matches!(kind, Some(Sint | Uint)) && kind != Some(sampler_kind) {
                    ms_sign_flip.push(i as i64);
                }
            }
            let merges = self.image_merges(tbl, layout, stage);
            let image_read_write: Vec<i64> = merges.rw.iter().copied().collect();
            let iak = if merges.alias.is_empty() { String::new() } else { merges.alias.iter().map(|(j, i)| format!("{j}>{i}")).collect::<Vec<_>>().join(",") };
            // Format-less (writeonly) images: a variant declaring the format of the texture bound to the unit.
            let mut image_formats: BTreeMap<i64, String> = BTreeMap::new();
            for (i, im) in layout.images.iter().enumerate() {
                if !used_in(stage, im.vars.iter().map(|v| v.stage)) {
                    continue;
                }
                let f = self.effective_image_format(tbl, im);
                if f != im.format {
                    image_formats.insert(i as i64, f);
                }
            }
            let fk = join_entries(&image_formats, "=", |f| f.clone());
            // Buffer-backed images: the texel layout of the bound storage, and one binding per texture region
            // (WebGPU rejects a writable buffer bound twice).
            let mut image_codecs: BTreeMap<i64, String> = BTreeMap::new();
            let mut image_buf_aliases: BTreeMap<i64, i64> = BTreeMap::new();
            let mut image_chunks: BTreeMap<i64, (u32, u32, u32)> = BTreeMap::new();
            let mut regions: Vec<(String, usize)> = Vec::new();
            for (i, im) in layout.images.iter().enumerate() {
                if !im.buffered || !used_in(stage, im.vars.iter().map(|v| v.stage)) {
                    continue;
                }
                let c = self.buffered_image_codec(tbl, im);
                if c != im.format {
                    image_codecs.insert(i as i64, c);
                }
                let Some(r) = self.buffered_image_region(tbl, im) else { continue };
                let chunking = super::modules::image_chunking(self.adapter.device_limits(), &r);
                if chunking.is_some() || r.packed {
                    let (n, bytes) = chunking.unwrap_or((1, 0));
                    image_chunks.insert(i as i64, (n, (bytes / 4) as u32, r.pitch));
                }
                let tex = tbl.textures.get(r.texture);
                let root = tex.map_or(r.texture, |x| crate::draw::lookup::texture_root(tbl, x).name);
                let view = tex.and_then(|x| x.view_of).map(|v| format!("{}/{}", v.min_level, v.min_layer)).unwrap_or_default();
                let rk = format!("{root}:{view}:{}", r.key);
                match regions.iter().find(|(k, _)| *k == rk).map(|(_, f)| *f) {
                    None => regions.push((rk, i)),
                    Some(first) => {
                        let f = &layout.images[first];
                        if (f.format == "r32sint") == (im.format == "r32sint") || (f.access == ImageAccessKind::Read && im.access == ImageAccessKind::Read) {
                            image_buf_aliases.insert(i as i64, first as i64);
                        }
                    }
                }
            }
            let image_pool = self.image_pools(tbl, prog).map(|p| p.images);
            let ck = if image_codecs.is_empty() && image_buf_aliases.is_empty() && image_pool.is_none() && image_chunks.is_empty() {
                String::new()
            } else {
                join_entries(&image_codecs, "=", |f| f.clone())
                    + &image_buf_aliases.iter().map(|(i, f)| format!(";{i}>{f}")).collect::<String>()
                    + &image_pool.iter().flatten().map(|(i, (p, w))| format!(";{i}@{p}:{w}")).collect::<String>()
                    + &image_chunks.iter().map(|(i, (n, w, p))| format!(";{i}#{n}:{w}:{p}")).collect::<String>()
            };
            // Images bound to sparse textures with uncommitted pages: stores and atomics test the residency of their
            // texel.
            let mut sparse_images: BTreeMap<i64, gl_shader::linker::SparseImage> = BTreeMap::new();
            for (i, im) in layout.images.iter().enumerate() {
                if im.size_only || !used_in(stage, im.vars.iter().map(|v| v.stage)) {
                    continue;
                }
                let Some((t, u)) = self.image_unit_texture(tbl, im.unit) else { continue };
                let root = crate::draw::lookup::texture_root(tbl, t);
                if !root.sparse.as_ref().is_some_and(|s| !s.all_committed()) {
                    continue;
                }
                let lv = t.view_of.map_or(0, |v| i64::from(v.min_level));
                let ly = t.view_of.map_or(0, |v| i64::from(v.min_layer)) + if u.layered { 0 } else { i64::from(u.layer) };
                sparse_images.insert(i as i64, gl_shader::linker::SparseImage { level: lv + i64::from(u.level), layer: ly });
            }
            let sk = join_entries(&sparse_images, "=", |s| format!("{}/{}", s.level, s.layer));
            // Atomic counter ranges at offsets that are not storage-aligned: bound from the aligned offset below,
            // the counters indexed with the word bias.
            let ranges = self.atomic_counter_ranges(tbl, layout, stage);
            // Storage blocks of the stage bound to one buffer (ranges of it): read-only ones bind read-write when
            // another one is written (WebGPU rejects one buffer bound writable and read-only in a synchronization
            // scope).
            let mut ssbo_groups: BTreeMap<i64, i64> = BTreeMap::new();
            let mut first_block: Vec<(u32, usize)> = Vec::new();
            for (i, b) in layout.storage_blocks.iter().enumerate() {
                if !used_in(stage, b.vars.iter().map(|v| v.stage)) {
                    continue;
                }
                let bp = p.ssbo_bindings.get(i).copied().unwrap_or(-1);
                let Some((bb, _)) = self.indexed_buffer(tbl, GL_SHADER_STORAGE_BUFFER, bp) else { continue };
                let name = bb.name;
                match first_block.iter().find(|(n, _)| *n == name).map(|(_, f)| *f) {
                    None => first_block.push((name, i)),
                    Some(f) => {
                        ssbo_groups.insert(i as i64, f as i64);
                        ssbo_groups.insert(f as i64, f as i64);
                    }
                }
            }
            let sgk = if ssbo_groups.is_empty() { String::new() } else { ssbo_groups.iter().map(|(i, f)| format!("{i}>{f}")).collect::<Vec<_>>().join(",") };
            // Storage blocks bound to the same range of a buffer: one binding (WebGPU rejects aliasing writable
            // bindings) whose variable stands for all of them. The linker merges blocks of one WGSL type, and blocks
            // that are runtime arrays of elements of one size (bitcast accesses); it keeps the others apart.
            let mut ssbo_aliases: BTreeMap<i64, i64> = BTreeMap::new();
            let mut bound_ranges: Vec<(usize, u32, u64, i64)> = Vec::new();
            for (i, b) in layout.storage_blocks.iter().enumerate() {
                if !used_in(stage, b.vars.iter().map(|v| v.stage)) {
                    continue;
                }
                let bp = p.ssbo_bindings.get(i).copied().unwrap_or(-1);
                let Some((bb, _)) = self.indexed_buffer(tbl, GL_SHADER_STORAGE_BUFFER, bp) else { continue };
                bound_ranges.push((i, bb.name, bb.offset, bb.size));
            }
            let one_range = |n: usize| bound_ranges[..n].iter().any(|q| q.1 == bound_ranges[n].1 && q.2 == bound_ranges[n].2 && q.3 == bound_ranges[n].3);
            if (1..bound_ranges.len()).any(one_range) {
                let mut range_first: Vec<((u32, u64, i64), usize)> = Vec::new();
                for &(i, name, offset, size) in &bound_ranges {
                    let rk = (name, offset, size);
                    match range_first.iter().find(|(k, _)| *k == rk).map(|(_, f)| *f) {
                        None => range_first.push((rk, i)),
                        Some(f) => {
                            ssbo_aliases.insert(i as i64, f as i64);
                        }
                    }
                }
            }
            let sak = if ssbo_aliases.is_empty() { String::new() } else { ssbo_aliases.iter().map(|(i, f)| format!("{i}>{f}")).collect::<Vec<_>>().join(",") };
            let ak = if ranges.bias.is_empty() && ranges.alias.is_empty() {
                String::new()
            } else {
                ranges.bias.iter().map(|(i, b)| format!("{i}={b}")).collect::<Vec<_>>().join(",") + &ranges.alias.iter().map(|(i, f)| format!(";{i}>{f}")).collect::<String>()
            };
            // Float cube maps without seamless filtering (GL_TEXTURE_CUBE_MAP_SEAMLESS disabled, the initial
            // state): a variant filtering each face by hand. Float 1D / 2D samplers reaching stored border texels
            // (compatibility images with a border, sampled with GL_CLAMP / CLAMP_TO_BORDER): a variant reading the
            // border store. OpenGL ES 3.0 always filters cube maps seamlessly (section 3.8.9.1).
            let seamless = self.cube_seamless_global();
            let mut ns_cube: Vec<i64> = Vec::new();
            let mut ns_cube_seamless: Vec<i64> = Vec::new();
            let mut border_texels: Vec<i64> = Vec::new();
            // 1D / 2D (array) shadow samplers with a LOD bias, or a GL_CLAMP_TO_BORDER / GL_MIRROR_CLAMP_TO_EDGE wrap mode
            // (which WebGPU samplers do not have: the border's depth, GL 4.6 8.14.2): a variant keeping the comparison by
            // hand of texture().
            let mut shadow_bias: Vec<i64> = Vec::new();
            for (i, s) in layout.samplers.iter().enumerate() {
                let ty = &s.ty;
                if ty.ms || ty.s != gl_shader::types::SampledKind::Float || !used_in(stage, s.vars.iter().map(|v| v.stage)) {
                    continue;
                }
                use gl_shader::types::SamplerDim;
                if ty.shadow && ty.dim != SamplerDim::Cube {
                    // (The bias of the sampler state records: the sampler object's, else the bound texture's.)
                    let target = crate::mappings::sampler_target(ty.dim.as_str(), ty.arrayed, false);
                    let pr = self.unit_sampler_params(tbl, s.unit).or_else(|| self.unit_texture(tbl, s.unit, target).map(|x| &x.params));
                    let mut bias = f64::from(pr.map_or(0.0, |p| p.lod_bias));
                    // (Compatibility profile: the unit's GL_TEXTURE_LOD_BIAS adds to it in the record, GL 4.6 equation 8.9.)
                    if self.is_compat() {
                        let unit_bias = usize::try_from(s.unit).ok().and_then(|u| self.compat.ff.tex_units.get(u)).map_or(0.0, |u| u.lod_bias);
                        if unit_bias.is_finite() {
                            bias += unit_bias;
                        }
                    }
                    // (The axes the shader's runtime test looks at: a 1D image is read at t = 0.5.)
                    // (GL_CLAMP with a linear filter reaches the border past the edge, GL 4.6 table 8.28: by hand as well.)
                    let wraps = pr.is_some_and(|p| {
                        let linear = p.mag_filter == GL_LINEAR || matches!(p.min_filter, GL_LINEAR | GL_LINEAR_MIPMAP_NEAREST | GL_LINEAR_MIPMAP_LINEAR);
                        let hand_wrap = |w: GLenum| w == GL_CLAMP_TO_BORDER || w == GL_MIRROR_CLAMP_TO_EDGE || (linear && w == 0x2900);
                        hand_wrap(p.wrap_s) || (ty.dim != SamplerDim::D1 && hand_wrap(p.wrap_t))
                    });
                    if bias != 0.0 || wraps {
                        shadow_bias.push(i as i64);
                    }
                }
                if ty.dim == SamplerDim::Cube
                    && ((!seamless && !self.cube_seamless_at(tbl, s.unit))
                        || (!ty.arrayed && !ty.shadow && self.minmax_cube(tbl, s.unit))
                        || (!ty.shadow && self.unfilterable_linear(tbl, s.unit, if ty.arrayed { GL_TEXTURE_CUBE_MAP_ARRAY } else { GL_TEXTURE_CUBE_MAP })))
                {
                    ns_cube.push(i as i64);
                    if !ty.shadow && (seamless || self.cube_seamless_at(tbl, s.unit)) && self.unfilterable_linear(tbl, s.unit, if ty.arrayed { GL_TEXTURE_CUBE_MAP_ARRAY } else { GL_TEXTURE_CUBE_MAP }) {
                        ns_cube_seamless.push(i as i64);
                    }
                }
                // (Shadow samplers: 1D / 2D (array) depth textures and cube maps filtered face by face with stored border texels,
                // compared by hand, see `shadow_border_texels_in_use`. Cube map arrays have no border texels.)
                let bt = if ty.dim == SamplerDim::Cube && (ty.arrayed || (ty.shadow && !ns_cube.contains(&(i as i64)))) {
                    0
                } else {
                    match (ty.dim, ty.arrayed) {
                        (SamplerDim::D1, true) => GL_TEXTURE_1D_ARRAY,
                        (SamplerDim::D1, false) => GL_TEXTURE_1D,
                        (SamplerDim::D2, true) => GL_TEXTURE_2D_ARRAY,
                        (SamplerDim::D2, false) => GL_TEXTURE_2D,
                        (SamplerDim::D3, _) => GL_TEXTURE_3D,
                        (SamplerDim::Cube, _) => GL_TEXTURE_CUBE_MAP,
                        _ => 0,
                    }
                };
                // (A cube map filtered by hand across its faces, `ns_cube_seamless`, has no border to read.)
                if ty.shadow {
                    if bt != 0 && self.shadow_border_texels_in_use(tbl, s.unit, bt) {
                        border_texels.push(i as i64);
                    }
                } else if bt != 0 && !ns_cube_seamless.contains(&(i as i64)) && self.border_texels_in_use(tbl, s.unit, bt) {
                    border_texels.push(i as i64);
                }
            }
            // Textures held in pieces (larger than the device's): lookups by hand over the pieces, instead of the variants above.
            let large_samplers = self.large_samplers_of(tbl, layout, stage);
            // (Cube maps held in pieces: filtered by hand face by face, across the faces where they are seamless.)
            for l in &large_samplers {
                let s = &layout.samplers[l.index as usize];
                if s.ty.dim == gl_shader::types::SamplerDim::Cube && s.ty.s == gl_shader::types::SampledKind::Float {
                    if !ns_cube.contains(&l.index) {
                        ns_cube.push(l.index);
                    }
                    if !s.ty.shadow && (seamless || self.cube_seamless_at(tbl, s.unit)) && !ns_cube_seamless.contains(&l.index) {
                        ns_cube_seamless.push(l.index);
                    }
                }
            }
            ns_cube.sort_unstable();
            ns_cube_seamless.sort_unstable();
            border_texels.retain(|i| !large_samplers.iter().any(|l| l.index == *i));
            shadow_bias.retain(|i| !large_samplers.iter().any(|l| l.index == *i));
            let join_list = |v: &[i64]| v.iter().map(i64::to_string).collect::<Vec<_>>().join(",");
            let mut k = crate::draw::util::concat(&[stage.as_str(), "|", key]);
            for l in &large_samplers {
                k += &format!("|lg{}:{}x{}x{}:{}+{}:{}", l.index, l.width, l.height, l.layers, l.base, l.levels, l.pieces.iter().map(|p| format!("{},{},{},{},{},{},{},{}", p.layer0, p.layers, p.level0, p.levels, p.x0, p.y0, p.width, p.height)).collect::<Vec<_>>().join(";"));
            }
            if !ms_layered.is_empty() {
                k += &format!("|msl{}", join_list(&ms_layered));
            }
            if !ms_sign_flip.is_empty() {
                k += &format!("|msf{}", join_list(&ms_sign_flip));
            }
            if !image_read_write.is_empty() {
                k += &format!("|irw{}", join_list(&image_read_write));
            }
            if !iak.is_empty() {
                k += &format!("|ia{iak}");
            }
            if !fk.is_empty() {
                k += &format!("|if{fk}");
            }
            if !ck.is_empty() {
                k += &format!("|ic{ck}");
            }
            if !sk.is_empty() {
                k += &format!("|sp{sk}");
            }
            if !ak.is_empty() {
                k += &format!("|ac{ak}");
            }
            if !sgk.is_empty() {
                k += &format!("|sg{sgk}");
            }
            if !ns_cube.is_empty() {
                k += &format!("|nsc{}|nss{}", join_list(&ns_cube), join_list(&ns_cube_seamless));
            }
            if !border_texels.is_empty() {
                k += &format!("|bt{}", join_list(&border_texels));
            }
            if !shadow_bias.is_empty() {
                k += &format!("|sb{}", join_list(&shadow_bias));
            }
            if !sak.is_empty() {
                k += &format!("|sa{sak}");
            }
            let block_pool = self.block_pool_plan(tbl, prog, stage).map(|x| x.0);
            if let Some(pool) = &block_pool {
                k += &pool.iter().map(|(i, (bytes, at))| format!("|bp{i}:{bytes}:{at}")).collect::<String>();
            }
            // A module of this variant already built: the options (large, owned by the caller) are not needed.
            if let Some(m) = p.modules.get(&k) {
                return Ok(StageModuleRef { module: m.module.clone(), info: m.info.clone() });
            }
            // The module options of the variant.
            let limits = self.adapter.limits();
            let mut mopts = make();
            mopts.block_pool = block_pool;
            if stage == ShaderStage::Compute {
                let (dims, invocations, storage) = self.compute_limits();
                mopts.compute_limits = Some((dims, invocations, storage));
            }
            mopts.max_uniform_buffers = Some(limits.max_uniform_buffers_per_shader_stage as i64);
            mopts.max_uniform_binding_size = Some(limits.max_uniform_buffer_binding_size as i64);
            if !ms_layered.is_empty() {
                mopts.ms_layered = Some(ms_layered);
            }
            if !ms_sign_flip.is_empty() {
                mopts.ms_sign_flip = Some(ms_sign_flip);
            }
            if !image_read_write.is_empty() {
                mopts.image_read_write = Some(image_read_write);
            }
            if !iak.is_empty() {
                mopts.image_aliases = Some(merges.alias.clone());
            }
            if !fk.is_empty() {
                mopts.image_formats = Some(image_formats);
            }
            if !ck.is_empty() {
                mopts.image_codecs = Some(image_codecs);
                mopts.image_buf_aliases = Some(image_buf_aliases);
                mopts.image_pool = image_pool;
                if !image_chunks.is_empty() {
                    mopts.image_chunks = Some(image_chunks);
                }
            }
            if !sk.is_empty() {
                mopts.sparse_images = Some(sparse_images);
            }
            if !ak.is_empty() {
                mopts.atomic_bias = Some(ranges.bias.clone());
                mopts.atomic_aliases = Some(ranges.alias.clone());
            }
            if !sgk.is_empty() {
                mopts.ssbo_groups = Some(ssbo_groups);
            }
            if !ns_cube.is_empty() {
                mopts.ns_cube = Some(ns_cube);
                mopts.ns_cube_seamless = Some(ns_cube_seamless);
            }
            if !border_texels.is_empty() {
                mopts.border_texels = Some(border_texels);
            }
            if !large_samplers.is_empty() {
                mopts.large_samplers = Some(large_samplers);
            }
            if !shadow_bias.is_empty() {
                mopts.shadow_bias = Some(shadow_bias);
            }
            if !sak.is_empty() {
                mopts.ssbo_aliases = Some(ssbo_aliases);
            }
            (mopts, k, p.name)
        };
        // -- the module
        let p = tbl.program_opt(prog).ok_or_else(|| GlError::invalid_operation("stage module: not a program"))?;
        if let Some(m) = p.modules.get(&k) {
            return Ok(StageModuleRef { module: m.module.clone(), info: m.info.clone() });
        }
        let layout = p.layout.as_ref().ok_or_else(|| GlError::invalid_operation("stage module: the program is not linked"))?;
        let st = layout
            .stages
            .get(&stage)
            .ok_or_else(|| GlError::invalid_operation(format!("stage module: the program has no {} stage", stage.as_str())))?
            .clone();
        if crate::trace::on() {
            eprintln!("Twilight: module start program={} stage={:?}", prog, stage);
        }
        let build = |o: &ModuleOptions| {
            build_stage_module(layout, &st, o).map_err(|e| GlError::invalid_operation(format!("program {label_name} {}: shader module generation failed: {e}", stage.as_str())))
        };
        let mut info = crate::compile_stack::on_compiler_stack(|| build(&mopts))?;
        if crate::trace::on() {
            eprintln!("Twilight: module built program={} stage={:?} wgsl={}", prog, stage, info.code.len());
        }
        if std::env::var_os("TWILIGHT_DUMP_WGSL").is_some() {
            eprintln!("Twilight: module wgsl program={} stage={:?}\n{}", prog, stage, info.code);
        }
        // More storage buffers than WebGPU allows in one stage (GL counts SSBOs, atomic counter buffers and
        // uniform blocks beyond the uniform buffer slots separately): a compute stage packs its atomic counter
        // buffers into one binding, copied in before and out after the dispatch.
        if stage == ShaderStage::Compute
            && storage_binding_count(&info) as u64 > self.adapter.limits().max_storage_buffers_per_shader_stage
            && info.bindings.iter().filter(|b| b.kind == BindingKind::Atomic).count() > 1
        {
            mopts.atomic_pack = true;
            info = crate::compile_stack::on_compiler_stack(|| build(&mopts))?;
        }
        let desc = ShaderModuleDesc { label: format!("program {label_name} {}", stage.as_str()), wgsl: info.code.clone() };
        let module = self.draw.cache.shader_module(&self.adapter, &desc);
        if crate::trace::on() {
            eprintln!("Twilight: module dawn returned program={} stage={:?}", prog, stage);
        }
        let info = Arc::new(info);
        let stored = crate::programs::ProgramModule { module: module.clone(), info: info.clone() };
        if let Some(p) = tbl.program_opt_mut(prog) {
            p.modules.insert(k, stored);
        }
        Ok(StageModuleRef { module, info })
    }
}

impl Context {
    /// The samplers of a stage whose texture is held in pieces (`gpu::TexturePiece`): 2D and rectangle textures, sampled through all their pieces.
    pub(crate) fn large_samplers_of(&self, tbl: &ShareTables, layout: &gl_shader::linker::types::ProgramLayout, stage: ShaderStage) -> Vec<gl_shader::linker::types::LargeSampler> {
        use gl_shader::linker::types::{LargePiece, LargeSampler};
        use gl_shader::types::SamplerDim;
        let mut out = Vec::new();
        // (Textures are held in pieces only on a device with smaller sizes than OpenGL's.)
        let (d, l) = (self.adapter.device_limits(), self.adapter.limits());
        if d.max_texture_dimension_2d >= l.max_texture_dimension_2d && d.max_texture_array_layers >= l.max_texture_array_layers {
            return out;
        }
        for (i, s) in layout.samplers.iter().enumerate() {
            let ty = &s.ty;
            if ty.ms || !matches!(ty.dim, SamplerDim::D1 | SamplerDim::D2 | SamplerDim::Rect | SamplerDim::Cube) || !s.vars.iter().any(|v| v.stage == stage) {
                continue;
            }
            let target = crate::mappings::sampler_target(ty.dim.as_str(), ty.arrayed, false);
            let Some(tex) = self.unit_texture(tbl, s.unit, target) else { continue };
            if tex.view_of.is_some() {
                continue;
            }
            let Some(gpu) = tex.gpu else { continue };
            let Some(pieces) = self.adapter.texture_pieces(gpu) else { continue };
            if pieces.len() < 2 {
                continue;
            }
            let last = tex.levels.max(1) as i64 - 1;
            let base = i64::from(tex.params.base_level.max(0)).min(last);
            let top = i64::from(tex.params.max_level.max(0)).min(last).max(base);
            out.push(LargeSampler {
                index: i as i64,
                width: i64::from(tex.width),
                height: i64::from(tex.height),
                layers: i64::from(tex.depth.max(1)),
                levels: top - base + 1,
                base,
                pieces: pieces
                    .iter()
                    .map(|p| LargePiece {
                        layer0: i64::from(p.layer0),
                        layers: i64::from(p.layers),
                        level0: i64::from(p.level0),
                        levels: i64::from(p.levels),
                        x0: i64::from(p.x0),
                        y0: i64::from(p.y0),
                        width: i64::from(p.width),
                        height: i64::from(p.height),
                    })
                    .collect(),
            });
        }
        out
    }
}
