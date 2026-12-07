//! Draw calls, bindings: the bind groups, bind group layouts and pipeline layouts of a draw's stages. Port of
//! `src/gl/draw/bindings.ts`.
//!
//! [`Context::stage_bindings`] runs with the share group's tables locked by the caller and **before the draw's
//! pass is opened** (the TS opens the pass first only for its feedback loop test, which here uses the targets):
//! dummy resources and padded copies are uploaded through the stream, and an upload ends an open pass.
//!
use std::collections::HashSet;

use gl_shader::linker::stage_module::atomic_pack_layout;
use gl_shader::linker::geometry::GS_PARAMS_BYTES;
use gl_shader::linker::{BindingKind, ProgramImage, StageModule, LOCK64_COUNT};
use gl_shader::pulling::PULL_UNIFORM_BYTES;
use gl_shader::tessellation::TESS_PARAMS_BYTES;
use gl_shader::translator::stage_types::ImageAccessKind;
use gl_shader::types::{SamplerDim, SampledKind};
use gpu::{
    buffer_usage, shader_stage, texture_usage, BindGroupDesc, BindGroupEntry, BindGroupId, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingResource,
    BindingType, BufferBindingType, BufferId, Command, Extent3d, Origin3d, PipelineLayoutRef, SampleType, SamplerBindingType, StorageTextureAccess, TextureAspect,
    TextureCopy, TextureDesc, TextureDimension, TextureFormat, TextureId, TextureViewDesc, TextureViewId, ViewDimension,
};

use super::types::PullPlan;
use super::stages::texture_format_by_name;
use crate::enums::*;
use crate::formats::{ComponentKind, FormatInfo, SampleType as FormatSample};
use crate::mappings::sampler_target;
use crate::share::ShareTables;
use crate::textures::TextureParams;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// The bind group layout entries, resources and keys of one stage's bindings (TS `stageBindings` result).
/// Every field of a [`gpu::SamplerDesc`] (floats as their bits): the cache key of a sampler.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SamplerKey {
    address: [gpu::AddressMode; 3],
    filter: [gpu::FilterMode; 3],
    lod: [u32; 2],
    compare: Option<gpu::CompareFunction>,
    anisotropy: u16,
}

impl SamplerKey {
    fn of(d: &gpu::SamplerDesc) -> SamplerKey {
        SamplerKey {
            address: [d.address_mode_u, d.address_mode_v, d.address_mode_w],
            filter: [d.mag_filter, d.min_filter, d.mipmap_filter],
            lod: [d.lod_min_clamp.to_bits(), d.lod_max_clamp.to_bits()],
            compare: d.compare,
            anisotropy: d.max_anisotropy,
        }
    }
}

/// A comma-separated key under construction: the text `Vec<String>::join(",")` gives, without a String per part.
#[derive(Default)]
struct KeyBuf {
    text: String,
    parts: usize,
}

impl KeyBuf {
    /// Room for the usual few parts (one allocation instead of the doubling from 8 bytes).
    fn new() -> Self {
        KeyBuf { text: String::with_capacity(64), parts: 0 }
    }

    /// An empty key in the buffer of an earlier one.
    fn reuse(mut text: String) -> Self {
        text.clear();
        KeyBuf { text, parts: 0 }
    }

    fn sep(&mut self) {
        if self.parts > 0 {
            self.text.push(',');
        }
        self.parts += 1;
    }

    fn push<S: AsRef<str>>(&mut self, part: S) {
        self.sep();
        self.text.push_str(part.as_ref());
    }

    /// The concatenation of `parts` as one part.
    fn push_cat(&mut self, parts: &[&str]) {
        self.sep();
        for p in parts {
            self.text.push_str(p);
        }
    }

    fn push_num(&mut self, n: u64) {
        self.sep();
        super::util::push_uint(&mut self.text, n);
    }

    /// Numbers joined with ':' as one part.
    fn push_nums(&mut self, ns: &[u64]) {
        self.sep();
        for (i, &n) in ns.iter().enumerate() {
            if i > 0 {
                self.text.push(':');
            }
            super::util::push_uint(&mut self.text, n);
        }
    }

    fn into_string(self) -> String {
        self.text
    }
}

#[derive(Clone, Debug, Default)]
pub struct StageBindings {
    pub layout_key: String,
    pub entries: Vec<BindGroupLayoutEntry>,
    pub resources: Vec<BindGroupEntry>,
    pub res_key: String,
    pub dynamic_offsets: Vec<u32>,
    /// Which of `dynamic_offsets` is the default block's slot / the pull uniform's (a draw plan rewrites them per draw).
    pub default_at: Option<usize>,
    pub pull_at: Option<usize>,
    /// The uniform blocks of buffer ranges: what a draw template needs to bind them at other offsets of the same
    /// buffers (see [`RangeBinding`]).
    pub ranges: Vec<RangeBinding>,
    /// A binding a draw template cannot replay (a padded copy of a range in the arena, a block in a storage buffer).
    pub no_template: bool,
}

/// A uniform block bound to a GL buffer range in a stage's bindings.
#[derive(Clone, Copy, Debug)]
pub struct RangeBinding {
    /// The block's binding point.
    pub bp: i64,
    /// The range's offset and the bound size.
    pub offset: u64,
    pub size: u64,
    /// The block's size (the least the binding holds).
    pub min_size: u64,
    /// Which of the dynamic offsets is the range's offset (`None`: the offset is in the bind group).
    pub dyn_at: Option<usize>,
    /// A buffer was bound (else a dummy is).
    pub bound: bool,
}

/// The size a uniform block binds of the range at `offset` of a buffer of `buf_size` bytes (`gpu_size` allocated):
/// the range (`range_size` < 0: to the buffer's end), at least the block (`min_size`, read from the allocation's slack),
/// at most the device's binding size. `None`: the allocation is too small (the binding takes a padded copy).
pub(crate) fn ubo_range_size(range_size: i64, buf_size: u64, gpu_size: u64, offset: u64, min_size: u64, max_bind: u64) -> Option<u64> {
    let mut size = if range_size < 0 { buf_size.saturating_sub(offset) } else { (range_size as u64).min(buf_size.saturating_sub(offset)) };
    if size < min_size {
        if gpu_size.saturating_sub(offset) < min_size {
            return None;
        }
        size = min_size;
    }
    if size > max_bind {
        size = min_size.max(max_bind);
    }
    Some(size)
}

/// How many of a stage's blocks of GL buffer ranges (`glBindBufferRange`) bind with a dynamic offset, per kind of binding:
/// the range's offset is then an argument of SetBindGroup, and draws at other offsets of the same buffers share one bind
/// group instead of creating one per offset. WebGPU limits the dynamic buffers per pipeline layout, so a caller
/// shares its limit out between the groups of the layout (`Context::dynamic_buffers`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DynBuffers {
    pub uniform: u32,
    pub storage: u32,
}

impl DynBuffers {
    /// Takes one dynamic buffer binding of the kind of `ty` if there is one left.
    fn take(&mut self, ty: BufferBindingType) -> bool {
        let left = if ty == BufferBindingType::Uniform { &mut self.uniform } else { &mut self.storage };
        if *left == 0 {
            return false;
        }
        *left -= 1;
        true
    }
}

/// Geometry shader emulation resources bound to the GS stages (TS `gsRes`, set by `geometry.rs`).
#[derive(Clone, Copy, Debug)]
pub struct GsResources {
    pub params_offset: u64,
    pub cache: BufferId,
    pub out: BufferId,
    pub idx: BufferId,
}

/// Tessellation emulation resources bound to the TCS / TES stages (TS `tsRes`, set by `tessellation.rs`).
#[derive(Clone, Copy, Debug)]
pub struct TsResources {
    pub params_offset: u64,
    pub cache: BufferId,
    pub cp: BufferId,
    pub patch: BufferId,
    pub args: BufferId,
    pub read_only: bool,
    pub out: Option<BufferId>,
    pub pre: Option<BufferId>,
}

/// What a texture binding samples: the texture and how (a snapshot of the object, under the lock).
#[derive(Clone)]
struct Sampled {
    name: u32,
    target: GLenum,
    info: FormatInfo,
    gpu: TextureId,
    levels: u32,
    depth: u32,
    view_of: Option<(u32, u32)>,
    ty_target: GLenum,
}

fn sample_type_of(s: FormatSample) -> SampleType {
    match s {
        FormatSample::Float => SampleType::Float,
        FormatSample::UnfilterableFloat => SampleType::UnfilterableFloat,
        FormatSample::Depth => SampleType::Depth,
        FormatSample::Sint => SampleType::Sint,
        FormatSample::Uint => SampleType::Uint,
    }
}

/// The first letter of the sample type's name and the length of the name (a layout key part).
fn sample_letter(s: SampleType) -> &'static str {
    match s {
        SampleType::Float => "f5",
        SampleType::UnfilterableFloat => "u18",
        SampleType::Depth => "d5",
        SampleType::Sint => "s4",
        SampleType::Uint => "u4",
    }
}

fn dim_str(d: ViewDimension) -> &'static str {
    d.as_str()
}

/// The WebGPU view dimension of a sampler type for a non-emulated binding.
fn sampler_view_dim(dim: SamplerDim, arrayed: bool, ms: bool, int_cube: bool) -> ViewDimension {
    if dim == SamplerDim::D3 {
        ViewDimension::D3
    } else if int_cube {
        ViewDimension::D2Array
    } else if dim == SamplerDim::Cube {
        if arrayed {
            ViewDimension::CubeArray
        } else {
            ViewDimension::Cube
        }
    } else if arrayed && !ms {
        ViewDimension::D2Array
    } else {
        ViewDimension::D2
    }
}

impl Context {
    /// A 1x1 texture with (0, 0, 0, 1) used when a sampler has no complete texture (TS `dummyTexture`).
    pub(crate) fn dummy_texture(&mut self, dim: ViewDimension, sample: SampleType, multisampled: bool, array_layers: u32) -> TextureViewId {
        let format = match sample {
            SampleType::Depth => TextureFormat::Depth16Unorm,
            SampleType::Sint => TextureFormat::Rgba8Sint,
            SampleType::Uint => TextureFormat::Rgba8Uint,
            _ => TextureFormat::Rgba8Unorm,
        };
        let key = format!("{}:{}:{multisampled}:{array_layers}", dim_str(dim), format.as_str());
        if let Some(v) = self.draw.dummy_views.get(&key) {
            return *v;
        }
        let layers = if matches!(dim, ViewDimension::Cube | ViewDimension::CubeArray) { 6 } else { array_layers };
        let tex = self.adapter.create_texture(&TextureDesc {
            label: "dummy texture",
            size: Extent3d { width: 1, height: 1, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: if multisampled { 4 } else { 1 },
            dimension: if dim == ViewDimension::D3 { TextureDimension::D3 } else { TextureDimension::D2 },
            format,
            usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST | if multisampled || sample == SampleType::Depth { texture_usage::RENDER_ATTACHMENT } else { 0 },
            view_formats: Vec::new(),
        });
        if !multisampled && sample != SampleType::Depth {
            let px: [u8; 4] = if matches!(sample, SampleType::Float | SampleType::UnfilterableFloat) { [0, 0, 0, 255] } else { [0, 0, 0, 1] };
            let mut row = [0u8; 256];
            row[..4].copy_from_slice(&px);
            for l in 0..layers {
                self.stream.upload_texture(
                    &row,
                    256,
                    1,
                    TextureCopy { texture: tex, mip_level: 0, origin: Origin3d { x: 0, y: 0, z: l }, aspect: TextureAspect::All },
                    Extent3d::d2(1, 1),
                );
            }
        }
        let view = self.adapter.create_texture_view(tex, &TextureViewDesc { dimension: Some(dim), ..TextureViewDesc::default() });
        self.draw.dummy_textures.insert(key.clone(), tex);
        self.draw.dummy_views.insert(key, view);
        view
    }

    /// The residency record of a texture that is not sparse (0 levels: every texel resident) (TS
    /// `nonSparseResidency`).
    pub(crate) fn non_sparse_residency(&mut self) -> BufferId {
        if let Some(b) = self.draw.non_sparse {
            return b;
        }
        let b = self.adapter.create_buffer(&gpu::BufferDesc { label: "non-sparse residency", size: 64, usage: buffer_usage::STORAGE });
        self.draw.non_sparse = Some(b);
        b
    }

    /// A view of a texture object for sampling, honoring base / max level and views (TS `textureView`).
    #[allow(clippy::too_many_arguments)]
    fn sampled_view(
        &mut self,
        t: &mut ShareTables,
        s: &Sampled,
        params: &TextureParams,
        dim: ViewDimension,
        mipmapped: bool,
        aspect: TextureAspect,
        format: Option<TextureFormat>,
        gpu_override: Option<TextureId>,
    ) -> TextureViewId {
        let (min_level, min_layer, num_layers) = s.view_of.map_or((0, 0, None), |v| (0, v.0, Some(v.1)));
        let _ = min_level;
        let view_of_levels = self.texture_view_min_level(t, s.name);
        let base = (params.base_level.max(0) as u32).min(s.levels.saturating_sub(1));
        let max_level = (params.max_level.max(0) as u32).min(s.levels.saturating_sub(1));
        let count = if mipmapped { (max_level + 1).saturating_sub(base).max(1) } else { 1 };
        let base_mip = view_of_levels + base;
        let layers = if matches!(dim, ViewDimension::D2 | ViewDimension::D3) {
            1
        } else if (dim == ViewDimension::D2Array && s.target == GL_TEXTURE_CUBE_MAP) || dim == ViewDimension::Cube {
            6
        } else {
            num_layers.unwrap_or(s.depth)
        };
        let fmt = format.unwrap_or(s.info.gpu);
        let desc = TextureViewDesc {
            format: if aspect == TextureAspect::All { Some(fmt) } else { None },
            dimension: Some(dim),
            aspect,
            base_mip_level: base_mip,
            mip_level_count: Some(count),
            base_array_layer: min_layer,
            array_layer_count: Some(if dim == ViewDimension::D3 { 1 } else { layers }),
        };
        if let Some(g) = gpu_override {
            return self.raw_view(g, desc);
        }
        let adapter = self.adapter.clone();
        if s.name != 0 {
            if let Some(tex) = t.textures.get_mut(s.name) {
                return tex.view(adapter.as_ref(), desc);
            }
        }
        match self.textures.defaults.get_mut(&s.ty_target) {
            Some(tex) if tex.gpu.is_some() => tex.view(adapter.as_ref(), desc),
            _ => self.raw_view(s.gpu, desc),
        }
    }

    fn texture_view_min_level(&self, t: &ShareTables, name: u32) -> u32 {
        t.textures.get(name).and_then(|x| x.view_of).map_or(0, |v| v.min_level)
    }

    /// A view of a raw GPU texture, cached by descriptor (textures the context does not keep views of).
    pub(crate) fn raw_view(&mut self, gpu: TextureId, desc: TextureViewDesc) -> TextureViewId {
        if let Some(v) = self.draw.view_cache.get(&(gpu, desc.clone())) {
            return *v;
        }
        let v = self.adapter.create_texture_view(gpu, &desc);
        self.draw.view_cache.insert((gpu, desc), v);
        v
    }

    /// The pieces of a sampler binding that depend on the texture the unit uses.
    fn sampled_of(&self, t: &ShareTables, unit: i64, target: GLenum) -> Option<Sampled> {
        let tex = self.unit_texture(t, unit, target)?;
        let info = tex.format?;
        Some(Sampled {
            name: tex.name,
            target: tex.target,
            info,
            gpu: tex.gpu?,
            levels: tex.levels,
            depth: tex.depth,
            view_of: tex.view_of.map(|v| (v.min_layer, v.num_layers)),
            ty_target: target,
        })
    }

    /// Builds the bind group layout entries, resources and a cache key for one stage's bindings (TS
    /// `stageBindings`). `Ok(None)`: the stage cannot be bound (the caller skips the draw silently, as the TS
    /// does). `uniform_offset`: arena offset of the default block. `written`: buffers the draw may write (they are
    /// marked written by the caller after the draw).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_bindings(
        &mut self,
        t: &mut ShareTables,
        prog: u32,
        info: &StageModule,
        visibility: u32,
        uniform_offset: u64,
        written: &mut HashSet<u32>,
        func: &str,
        pull: Option<&PullPlan>,
        attachments: &gpu::FxHashSet<TextureId>,
    ) -> GlResult<Option<StageBindings>> {
        self.stage_bindings_with(t, prog, info, visibility, uniform_offset, written, func, pull, attachments, DynBuffers::default())
    }

    /// The limits of WebGPU on dynamic buffers shared out between the `groups` shader groups of a draw pipeline layout, each
    /// with `uniform` / `storage` dynamic buffers of its own that are not blocks of buffer ranges (the default block,
    /// the pull parameters).
    pub(crate) fn dynamic_buffers(&self, groups: u32, uniform: u32, storage: u32) -> DynBuffers {
        let l = self.adapter.limits();
        DynBuffers {
            uniform: (l.max_dynamic_uniform_buffers_per_pipeline_layout.saturating_sub(u64::from(uniform)) / u64::from(groups)).min(u64::from(u32::MAX)) as u32,
            storage: (l.max_dynamic_storage_buffers_per_pipeline_layout.saturating_sub(u64::from(storage)) / u64::from(groups)).min(u64::from(u32::MAX)) as u32,
        }
    }

    /// [`Context::stage_bindings`] with the blocks of buffer ranges bound with dynamic offsets as far as `dynamic`
    /// reaches (in the order of their bindings, so that the choice is the same for every draw of the program).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_bindings_with(
        &mut self,
        t: &mut ShareTables,
        prog: u32,
        info: &StageModule,
        visibility: u32,
        uniform_offset: u64,
        written: &mut HashSet<u32>,
        func: &str,
        pull: Option<&PullPlan>,
        attachments: &gpu::FxHashSet<TextureId>,
        mut dynamic: DynBuffers,
    ) -> GlResult<Option<StageBindings>> {
        // The vectors and keys of the bindings of an earlier draw come back through `recycle_bindings`.
        let (mut out, mut lk, mut rk) = match self.draw.bindings_pool.pop() {
            Some(s) => (StageBindings { entries: s.entries, resources: s.resources, dynamic_offsets: s.dynamic_offsets, ..StageBindings::default() }, KeyBuf::reuse(s.layout_key), KeyBuf::reuse(s.res_key)),
            None => (StageBindings::default(), KeyBuf::new(), KeyBuf::new()),
        };
        out.entries.reserve_exact(info.bindings.len());
        out.resources.reserve_exact(info.bindings.len());
        out.dynamic_offsets.reserve_exact(2);
        let f32_filterable = self.adapter.features().has(gpu::Feature::Float32Filterable);
        let (min_ubo_align, min_ssbo_align, max_ubo_size, max_ssbo_size) = {
            let l = self.adapter.limits();
            (l.min_uniform_buffer_offset_alignment, l.min_storage_buffer_offset_alignment, l.max_uniform_buffer_binding_size, l.max_storage_buffer_binding_size)
        };
        let arena = self.stream.arena_buffer();
        // Texture sampled by each sampler of the module (None: a dummy), for its cube face / border texel bindings.
        let mut sampled_textures: Vec<(i64, Option<(Sampled, TextureAspect, TextureParams)>)> =
            Vec::with_capacity(info.bindings.iter().filter(|b| b.kind == BindingKind::Texture).count());
        let is_compute = visibility == shader_stage::COMPUTE;
        let attachments = if is_compute { None } else { Some(attachments) };
        macro_rules! buf_entry {
            ($b:expr, $ty:expr, $dyn:expr) => {
                out.entries.push(BindGroupLayoutEntry {
                    binding: $b.binding as u32,
                    visibility,
                    ty: BindingType::Buffer { ty: $ty, has_dynamic_offset: $dyn, min_binding_size: 0 },
                })
            };
        }
        macro_rules! buf_res {
            ($b:expr, $buf:expr, $off:expr, $size:expr) => {
                out.resources.push(BindGroupEntry { binding: $b.binding as u32, resource: BindingResource::Buffer { buffer: $buf, offset: $off, size: $size } })
            };
        }
        for b in &info.bindings {
            match b.kind {
                BindingKind::Pull => {
                    buf_entry!(b, BufferBindingType::Uniform, true);
                    buf_res!(b, arena, 0, Some(PULL_UNIFORM_BYTES as u64));
                    out.pull_at = Some(out.dynamic_offsets.len());
                    out.dynamic_offsets.push(pull.map_or(0, |p| p.uniform_offset) as u32);
                    lk.push("P");
                    rk.push_num(arena.0 as u64);
                }
                BindingKind::Xfb => {
                    let buffer = match pull.and_then(|p| p.capture_buffers.as_ref()).and_then(|c| c.get(b.index as usize).copied().flatten()) {
                        Some(x) => Some(x),
                        None => {
                            let bp = t.program_opt(prog).and_then(|p| p.xfb.as_ref()).map_or(b.index, |x| i64::from(x.binding_of(b.index as u32)));
                            self.indexed_buffer(t, GL_TRANSFORM_FEEDBACK_BUFFER, bp).and_then(|(_, buf)| buf.gpu()).map(|g| g.0)
                        }
                    };
                    let Some(buffer) = buffer else { return Err(GlError::invalid_operation(format!("{func}: transform feedback buffer is not bound"))) };
                    buf_entry!(b, BufferBindingType::Storage, false);
                    // (Of a store larger than a storage binding, a binding where the capture goes: `xfb_windows`, the capture's bases are relative to it.)
                    let most = crate::xfb::capture::binding_reach(self);
                    let bp = t.program_opt(prog).and_then(|p| p.xfb.as_ref()).map_or(b.index, |x| i64::from(x.binding_of(b.index as u32)));
                    let store = self.indexed_buffer(t, GL_TRANSFORM_FEEDBACK_BUFFER, bp).and_then(|(_, buf)| buf.gpu()).filter(|g| g.0 == buffer).map(|g| g.1);
                    let start = self.draw.xfb_windows.get(b.index as usize).copied().unwrap_or(0);
                    match store {
                        Some(gpu_size) if gpu_size > most => {
                            let size = (gpu_size - start).min(most);
                            buf_res!(b, buffer, start, Some(size));
                            rk.push_nums(&[start, size]);
                        }
                        _ => buf_res!(b, buffer, 0, None),
                    }
                    lk.push("x");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Gsparams => {
                    let r = self.draw.gs_res.ok_or_else(|| GlError::invalid_operation(format!("{func}: internal error: no geometry shader resources")))?;
                    buf_entry!(b, BufferBindingType::Uniform, false);
                    buf_res!(b, arena, r.params_offset, Some(GS_PARAMS_BYTES as u64));
                    lk.push("G");
                    rk.push_nums(&[arena.0 as u64, r.params_offset as u64]);
                }
                BindingKind::Gscache | BindingKind::Gsout | BindingKind::Gsidx => {
                    let r = self.draw.gs_res.ok_or_else(|| GlError::invalid_operation(format!("{func}: internal error: no geometry shader resources")))?;
                    let buffer = match b.kind {
                        BindingKind::Gscache => r.cache,
                        BindingKind::Gsout => r.out,
                        _ => r.idx,
                    };
                    let ty = if b.kind == BindingKind::Gscache { BufferBindingType::ReadOnlyStorage } else { BufferBindingType::Storage };
                    buf_entry!(b, ty, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push(&ty.as_str()[..1]);
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Tsparams => {
                    let r = self.draw.ts_res.ok_or_else(|| GlError::invalid_operation(format!("{func}: internal error: no tessellation resources")))?;
                    buf_entry!(b, BufferBindingType::Uniform, false);
                    buf_res!(b, arena, r.params_offset, Some(TESS_PARAMS_BYTES as u64));
                    lk.push("T");
                    rk.push_nums(&[arena.0 as u64, r.params_offset as u64]);
                }
                BindingKind::Tscache | BindingKind::Tscp | BindingKind::Tspatch | BindingKind::Tsargs | BindingKind::Tsout | BindingKind::Tspre => {
                    let r = self.draw.ts_res.ok_or_else(|| GlError::invalid_operation(format!("{func}: internal error: no tessellation resources")))?;
                    let buffer = match b.kind {
                        BindingKind::Tscache => r.cache,
                        BindingKind::Tscp => r.cp,
                        BindingKind::Tspatch => r.patch,
                        BindingKind::Tsout => r.out.unwrap_or(r.args),
                        BindingKind::Tspre => r.pre.unwrap_or(r.args),
                        _ => r.args,
                    };
                    let ty = if b.kind == BindingKind::Tsout {
                        BufferBindingType::Storage
                    } else if b.kind == BindingKind::Tscache || r.read_only {
                        BufferBindingType::ReadOnlyStorage
                    } else {
                        BufferBindingType::Storage
                    };
                    buf_entry!(b, ty, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push(&ty.as_str()[..1]);
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Sparseres | BindingKind::Sparseresimg => {
                    // Page residency record of the texture bound to the sampler / image unit (a non-sparse record
                    // otherwise).
                    let root_name = {
                        let tex = if b.kind == BindingKind::Sparseres {
                            let (st, unit) = {
                                let l = t.program_opt(prog).and_then(|p| p.layout.as_ref()).ok_or_else(|| GlError::invalid_operation("bindings: not linked"))?;
                                let s = &l.samplers[b.index as usize];
                                (s.ty, s.unit)
                            };
                            self.unit_texture(t, unit, sampler_target(st.dim.as_str(), st.arrayed, st.ms))
                        } else {
                            let unit = t.program_opt(prog).and_then(|p| p.layout.as_ref()).ok_or_else(|| GlError::invalid_operation("bindings: not linked"))?.images[b.index as usize].unit;
                            self.image_unit_texture(t, unit).map(|x| x.0)
                        };
                        tex.map(|x| super::lookup::texture_root(t, x).name)
                    };
                    let rec = match root_name {
                        Some(n) if n != 0 => t.textures.get_mut(n).and_then(|tex| self.refresh_residency(tex)),
                        _ => None,
                    };
                    let buffer = match rec {
                        Some(x) => x,
                        None => self.non_sparse_residency(),
                    };
                    buf_entry!(b, BufferBindingType::ReadOnlyStorage, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("r");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Fsrimg => {
                    // EXT_fragment_shading_rate_attachment: the packed rates (R8UI), layer baseLayer of a 2D array.
                    let sr = self.framebuffers.get(self.framebuffers.draw).and_then(|f| f.shading_rate);
                    let adapter = self.adapter.clone();
                    let real = sr.and_then(|sr| {
                        let tex = t.textures.get_mut(sr.texture)?;
                        tex.gpu?;
                        // Several layers: the layer of the view (OVR_multiview) or of the framebuffer layer being rendered.
                        let sr_layer = if tex.target == GL_TEXTURE_2D_ARRAY { sr.base_layer + self.draw.mv_view.or(self.draw.layer_override).unwrap_or(0).min(sr.num_layers.max(1) - 1) } else { 0 };
                        let desc = TextureViewDesc {
                            format: None,
                            dimension: Some(ViewDimension::D2Array),
                            aspect: TextureAspect::All,
                            base_mip_level: tex.gpu_level(0),
                            mip_level_count: Some(1),
                            base_array_layer: sr_layer,
                            array_layer_count: Some(1),
                        };
                        Some(tex.view(adapter.as_ref(), desc))
                    });
                    let view = match real {
                        Some(v) => v,
                        None => self.dummy_texture(ViewDimension::D2Array, SampleType::Uint, false, 1),
                    };
                    out.entries.push(BindGroupLayoutEntry {
                        binding: b.binding as u32,
                        visibility,
                        ty: BindingType::Texture { sample_type: SampleType::Uint, view_dimension: ViewDimension::D2Array, multisampled: false },
                    });
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                    lk.push("SR");
                    rk.push_num(view.0 as u64);
                }
                BindingKind::Lock64 => {
                    // Locks of 64-bit storage atomics: always released again, so one zeroed buffer serves every pass.
                    let buffer = match self.draw.lock64_buffer {
                        Some(x) => x,
                        None => {
                            let x = self.adapter.create_buffer(&gpu::BufferDesc { label: "64-bit atomic locks", size: 4 * LOCK64_COUNT as u64, usage: buffer_usage::STORAGE });
                            self.draw.lock64_buffer = Some(x);
                            x
                        }
                    };
                    buf_entry!(b, BufferBindingType::Storage, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("lk");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Fsstat => {
                    let buffer = match self.fragment_invocations_buffer() {
                        Some(x) => x,
                        None => self.dummy_buffer(16),
                    };
                    buf_entry!(b, BufferBindingType::Storage, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("fi");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Spill => {
                    let Some(buffer) = self.draw.spill_source else {
                        return Err(GlError::invalid_operation(format!("{func}: internal error: no vertex records for spilled varyings")));
                    };
                    buf_entry!(b, BufferBindingType::ReadOnlyStorage, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("sp");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Vcache => {
                    let buffer = pull.and_then(|p| p.cache_buffer).ok_or_else(|| GlError::invalid_operation(format!("{func}: internal error: no vertex cache")))?;
                    buf_entry!(b, BufferBindingType::ReadOnlyStorage, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("c");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Vbuf | BindingKind::Ibuf => {
                    let buffer = if b.kind == BindingKind::Vbuf { pull.and_then(|p| p.slots.get(b.index as usize).copied()) } else { pull.and_then(|p| p.index) };
                    let buffer = buffer.ok_or_else(|| GlError::invalid_operation(format!("{func}: internal error: no pulled vertex buffer")))?;
                    buf_entry!(b, BufferBindingType::ReadOnlyStorage, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("r");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Default => {
                    // A default block larger than a uniform buffer binding is a read-only storage buffer (linker
                    // defaultBlockInStorage).
                    let mut size = t.program_opt(prog).and_then(|p| p.layout.as_ref()).map_or(0, |l| l.default_block_size) as u64;
                    // An array of per-draw records (gl_shader::linker::DrawRecords): the whole window (a block of its
                    // own is its first record; the arena's slack holds the rest of the binding).
                    if info.draw_records > 0 && !b.storage {
                        size = size.next_multiple_of(16) * info.draw_records as u64;
                    }
                    // (The fragment stage of the same program reads it too: `DrawState::default_for_fragment`.)
                    let shared = self.draw.default_for_fragment && !b.storage;
                    out.entries.push(BindGroupLayoutEntry {
                        binding: b.binding as u32,
                        visibility: if shared { visibility | shader_stage::FRAGMENT } else { visibility },
                        ty: BindingType::Buffer { ty: if b.storage { BufferBindingType::ReadOnlyStorage } else { BufferBindingType::Uniform }, has_dynamic_offset: true, min_binding_size: 0 },
                    });
                    buf_res!(b, arena, 0, Some(size));
                    out.default_at = Some(out.dynamic_offsets.len());
                    out.dynamic_offsets.push(uniform_offset as u32);
                    lk.push(if b.storage { "DS" } else if shared { "DF" } else { "D" });
                    rk.push_nums(&[arena.0 as u64, size]);
                }
                BindingKind::Sharedmem => {
                    // What the workgroups share: a part for each (a part is reused when a binding holds no more), starting as zeros.
                    let part = b.index.max(4) as u64;
                    let room = self.limits().max_storage_buffer_binding_size.min(self.limits().max_buffer_size) / part;
                    let count = self.draw.dispatch_workgroups.unwrap_or(room).clamp(1, room.max(1));
                    let size = (count * part).next_multiple_of(4);
                    let buffer = self.stream.temp_buffer("workgroup memory", size, buffer_usage::STORAGE | buffer_usage::COPY_DST);
                    self.stream.command(Command::ClearBuffer { buffer, offset: 0, size: Some(size) });
                    buf_entry!(b, BufferBindingType::Storage, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("s");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Virtualbase => {
                    let buffer = self.stream.temp_buffer("workgroups of the dispatch", 32, buffer_usage::STORAGE | buffer_usage::COPY_DST);
                    self.stream.command(Command::ClearBuffer { buffer, offset: 0, size: Some(32) });
                    self.draw.virtual_base = Some(buffer);
                    buf_entry!(b, BufferBindingType::ReadOnlyStorage, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("r");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Blockpool => {
                    // Storage blocks that are members of one binding: their ranges are copied in now (before the compute pass) and back by the
                    // dispatch after it.
                    let (blocks, size) = self.block_pool_plan(t, prog, info.stage).ok_or_else(|| GlError::invalid_operation("block pool: no plan"))?;
                    let buffer = self.stream.temp_buffer("pooled storage blocks", size, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
                    let mut unpack: Vec<Command> = Vec::new();
                    let bps: Vec<i64> = t.program_opt(prog).map(|p| p.ssbo_bindings.clone()).unwrap_or_default();
                    for (&i, &(_, at)) in &blocks {
                        let Some((bb, buf)) = self.indexed_buffer(t, GL_SHADER_STORAGE_BUFFER, bps.get(i as usize).copied().unwrap_or(-1)) else { continue };
                        let Some((src, gsize)) = buf.gpu() else { continue };
                        let avail = if bb.size < 0 { buf.size.saturating_sub(bb.offset) } else { (bb.size as u64).min(buf.size.saturating_sub(bb.offset)) };
                        let n = avail.min(gsize.saturating_sub(bb.offset)) / 4 * 4;
                        if n == 0 {
                            continue;
                        }
                        // (A render pass of this draw has had nothing drawn in it yet: `draw_pooled`.)
                        let copy = Command::CopyBufferToBuffer { src, src_offset: bb.offset, dst: buffer, dst_offset: at, size: n };
                        if self.stream.render_pass_open() {
                            self.stream.command_before_pass(copy);
                        } else {
                            self.stream.command(copy);
                        }
                        if b.writable && self.draw.mark_output.is_none() {
                            unpack.push(Command::CopyBufferToBuffer { src: buffer, src_offset: at, dst: src, dst_offset: bb.offset, size: n });
                            written.insert(bb.name);
                        }
                    }
                    self.draw.atomic_unpack.extend(unpack);
                    buf_entry!(b, if b.writable { BufferBindingType::Storage } else { BufferBindingType::ReadOnlyStorage }, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("s");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Atomicpack => {
                    // The stage's atomic counter buffers packed into one storage buffer: the bound ranges are copied
                    // in now (before the compute pass) and back by the dispatch after it (atomic_unpack).
                    let (regions, size) = {
                        let l = t.program_opt(prog).and_then(|p| p.layout.as_ref()).ok_or_else(|| GlError::invalid_operation("atomic pack: no layout"))?;
                        atomic_pack_layout(l, info.stage)
                    };
                    let buffer = self.stream.temp_buffer("packed atomic counters", size as u64, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
                    let mut unpack: Vec<Command> = Vec::new();
                    let acs: Vec<i64> = t.program_opt(prog).and_then(|p| p.layout.as_ref()).map(|l| l.atomic_counter_buffers.iter().map(|a| a.binding).collect()).unwrap_or_default();
                    for r in &regions {
                        let Some((bb, buf)) = self.indexed_buffer(t, GL_ATOMIC_COUNTER_BUFFER, acs[r.index as usize]) else { continue };
                        let Some((src, gsize)) = buf.gpu() else { continue };
                        let avail = if bb.size < 0 { buf.size - bb.offset } else { (bb.size as u64).min(buf.size - bb.offset) };
                        let n = (r.size as u64).min(avail).min(gsize - bb.offset) / 4 * 4;
                        if n == 0 {
                            continue;
                        }
                        self.stream.command(Command::CopyBufferToBuffer { src, src_offset: bb.offset, dst: buffer, dst_offset: r.offset as u64, size: n });
                        unpack.push(Command::CopyBufferToBuffer { src: buffer, src_offset: r.offset as u64, dst: src, dst_offset: bb.offset, size: n });
                        written.insert(bb.name);
                    }
                    self.draw.atomic_unpack.extend(unpack);
                    buf_entry!(b, BufferBindingType::Storage, false);
                    buf_res!(b, buffer, 0, None);
                    lk.push("s");
                    rk.push_num(buffer.0 as u64);
                }
                BindingKind::Ubo | BindingKind::Ssbo | BindingKind::Atomic => {
                    let (bp, target, min_size): (i64, GLenum, u64) = {
                        let p = t.program_opt(prog).ok_or_else(|| GlError::invalid_operation("bindings: not a program"))?;
                        let l = p.layout.as_ref().ok_or_else(|| GlError::invalid_operation("bindings: not linked"))?;
                        match b.kind {
                            BindingKind::Ubo => (p.ubo_bindings.get(b.index as usize).copied().unwrap_or(-1), GL_UNIFORM_BUFFER, l.uniform_blocks[b.index as usize].size as u64),
                            BindingKind::Ssbo => (p.ssbo_bindings.get(b.index as usize).copied().unwrap_or(-1), GL_SHADER_STORAGE_BUFFER, l.storage_blocks[b.index as usize].size as u64),
                            _ => (l.atomic_counter_buffers[b.index as usize].binding, GL_ATOMIC_COUNTER_BUFFER, 4),
                        }
                    };
                    let ty = if b.kind == BindingKind::Ubo && !b.storage {
                        BufferBindingType::Uniform
                    } else if b.writable {
                        BufferBindingType::Storage
                    } else {
                        BufferBindingType::ReadOnlyStorage
                    };
                    // (Atomic counters bind from an aligned offset below the range: no dynamic offset.)
                    let dyn_offset = b.kind != BindingKind::Atomic && dynamic.take(ty);
                    buf_entry!(b, ty, dyn_offset);
                    if dyn_offset {
                        lk.push_cat(&[&ty.as_str()[..1], "d"]);
                    } else {
                        lk.push(&ty.as_str()[..1]);
                    }
                    // Only whether the CPU copy is valid: the copy itself can be as large as the buffer (tens of MB for a mesh pool) and
                    // this runs for every draw; the one path that reads it takes the bound range below.
                    let bound = self.indexed_buffer(t, target, bp).and_then(|(bb, buf)| buf.gpu().map(|g| (bb, g, buf.size, buf.shadow_valid)));
                    if let Some((bb, (buffer, gpu_size), buf_size, shadow_valid)) = bound {
                        let mut offset = bb.offset;
                        let mut size: u64 = if bb.size < 0 { buf_size.saturating_sub(offset) } else { (bb.size as u64).min(buf_size.saturating_sub(offset)) };
                        // (What a shader block can reach of a larger range, and the store of a sparse buffer larger than a store: the pages past it are not committed.)
                        size = size.min(gpu_size.saturating_sub(offset));
                        if ty != BufferBindingType::Uniform {
                            size = size.min(self.limits().max_storage_buffer_binding_size);
                        }
                        if b.kind == BindingKind::Atomic {
                            // Bound from the aligned offset below the range (the shader adds the word bias), over
                            // the counters the program declares, of every binding point of the stage holding a range
                            // of this buffer (atomic_counter_ranges).
                            let ranges = {
                                let l = t.program_opt(prog).and_then(|p| p.layout.as_ref()).ok_or_else(|| GlError::invalid_operation("bindings: not linked"))?;
                                self.atomic_counter_ranges(t, l, info.stage)
                            };
                            if let Some(r) = ranges.range.get(&b.index) {
                                (offset, size) = *r;
                            }
                        }
                        // A range at an offset the device cannot bind (OpenGL's alignments are smaller): a copy of it, made before the pass, and the
                        // writes copied back after it (`draw_has_misaligned_bindings` gives the draw passes of its own; a dispatch copies back after it).
                        let dev_align = if ty == BufferBindingType::Uniform { min_ubo_align } else { min_ssbo_align }.max(1);
                        if b.kind != BindingKind::Atomic && offset % dev_align != 0 && self.draw.mark_output.is_none() {
                            // (The binding has the size of the bound range, which an unsized array's length() reads; the buffer under it is at least
                            // the block's size, which a uniform block's binding needs.)
                            let n = size.max(min_size).next_multiple_of(16).max(16);
                            let bound = if ty == BufferBindingType::Uniform { n } else { (size / 4 * 4).max(min_size.next_multiple_of(4)).max(4) };
                            let tmp = self.stream.temp_buffer("misaligned buffer binding", n, buffer_usage::UNIFORM | buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
                            let cn = size.min(gpu_size.saturating_sub(offset)) / 4 * 4;
                            if cn > 0 {
                                let copy = Command::CopyBufferToBuffer { src: buffer, src_offset: offset, dst: tmp, dst_offset: 0, size: cn };
                                if self.stream.render_pass_open() {
                                    self.stream.command_before_pass(copy);
                                } else {
                                    self.stream.command(copy);
                                }
                                if b.writable {
                                    self.draw.atomic_unpack.push(Command::CopyBufferToBuffer { src: tmp, src_offset: 0, dst: buffer, dst_offset: offset, size: cn });
                                    if let Some((bb, _)) = self.indexed_buffer(t, target, bp) {
                                        written.insert(bb.name);
                                    }
                                }
                            }
                            buf_res!(b, tmp, 0, Some(bound));
                            if dyn_offset {
                                out.dynamic_offsets.push(0);
                            }
                            rk.push_nums(&[tmp.0 as u64, bound]);
                            continue;
                        }
                        if self.draw.mark_output.is_some() && b.writable {
                            let copy = self.discarded_writes(buffer, offset, size.max(min_size).min(gpu_size.saturating_sub(offset)), size.max(min_size));
                            let n = size.max(min_size).next_multiple_of(16);
                            buf_res!(b, copy, 0, Some(n));
                            if dyn_offset {
                                out.dynamic_offsets.push(0);
                            }
                            rk.push_nums(&[copy.0 as u64, n]);
                            continue;
                        }
                        if size < min_size {
                            // Pad by using the (larger) GPU allocation when possible.
                            let avail = gpu_size.saturating_sub(offset);
                            if avail >= min_size {
                                size = min_size;
                            } else if !b.writable && shadow_valid {
                                // GL leaves reads past the bound range undefined: bind a zero-padded copy of it.
                                let mut copy = vec![0u8; (min_size as usize).div_ceil(16) * 16];
                                if let Some((_, buf)) = self.indexed_buffer(t, target, bp) {
                                    let sh = &buf.shadow;
                                    let from = (offset as usize).min(sh.len());
                                    let to = (offset as usize + size as usize).min(sh.len());
                                    copy[..to - from].copy_from_slice(&sh[from..to]);
                                }
                                let align = if b.kind == BindingKind::Ubo { min_ubo_align } else { min_ssbo_align } as usize;
                                out.no_template = true;
                                let off = self.arena_write_or_flush(&copy, align)?;
                                if dyn_offset {
                                    buf_res!(b, arena, 0, Some(copy.len() as u64));
                                    out.dynamic_offsets.push(off as u32);
                                    rk.push_nums(&[arena.0 as u64, 0, copy.len() as u64]);
                                } else {
                                    buf_res!(b, arena, off, Some(copy.len() as u64));
                                    rk.push_nums(&[arena.0 as u64, off as u64, copy.len() as u64]);
                                }
                                continue;
                            } else {
                                return Err(GlError::invalid_operation(format!(
                                    "{func}: buffer bound to {} binding {bp} is smaller than the block ({size} < {min_size})",
                                    if b.kind == BindingKind::Ubo { "uniform" } else { "storage" }
                                )));
                            }
                        }
                        if b.kind != BindingKind::Ubo {
                            size = size / 4 * 4;
                        }
                        // GL binds the whole remaining buffer (glBindBufferBase); WebGPU caps the binding size. The
                        // shader only accesses the block, so bind at most the device maximum.
                        let max_bind = if b.kind == BindingKind::Ubo { max_ubo_size } else { max_ssbo_size };
                        if size > max_bind {
                            size = if b.kind == BindingKind::Ubo { min_size.max(max_bind) } else { min_size.max(max_bind / 4 * 4) };
                        }
                        // Storage buffer bindings need a multiple of 4 bytes.
                        if b.storage {
                            size = min_size.max(size / 4 * 4);
                        }
                        if b.writable {
                            written.insert(bb.name);
                        }
                        // The offset of a dynamic binding is the argument of SetBindGroup (what does not fit it stays in the bind group).
                        let (base, dynamic_at) = if dyn_offset && offset <= u64::from(u32::MAX) { (0, offset) } else { (offset, 0) };
                        if b.kind == BindingKind::Ubo && !b.storage && ubo_range_size(bb.size, buf_size, gpu_size, offset, min_size, max_bind) == Some(size) {
                            let dyn_at = (dyn_offset && base == 0).then_some(out.dynamic_offsets.len());
                            out.ranges.push(RangeBinding { bp, offset, size, min_size, dyn_at, bound: true });
                        } else if b.kind == BindingKind::Ubo {
                            out.no_template = true;
                        }
                        if dyn_offset {
                            out.dynamic_offsets.push(dynamic_at as u32);
                        }
                        buf_res!(b, buffer, base, Some(size));
                        rk.push_nums(&[buffer.0 as u64, base, size as u64]);
                    } else {
                        let buffer = self.dummy_buffer(min_size);
                        let size = min_size.max(4);
                        if b.kind == BindingKind::Ubo {
                            out.ranges.push(RangeBinding { bp, offset: 0, size, min_size, dyn_at: None, bound: false });
                        }
                        if dyn_offset {
                            out.dynamic_offsets.push(0);
                        }
                        buf_res!(b, buffer, 0, Some(size));
                        rk.push_nums(&[buffer.0 as u64, 0, size as u64]);
                    }
                }
                BindingKind::Texture => {
                    let (st, unit) = {
                        let l = t.program_opt(prog).and_then(|p| p.layout.as_ref()).ok_or_else(|| GlError::invalid_operation("bindings: not linked"))?;
                        let s = &l.samplers[b.index as usize];
                        (s.ty, s.unit)
                    };
                    let target = sampler_target(st.dim.as_str(), st.arrayed, st.ms);
                    let mut samp = self.sampled_of(t, unit, target);
                    let smp_params = self.unit_sampler_params(t, unit).cloned();
                    // A sampler object supersedes only the sampling state: base / max level, swizzle and the depth-stencil
                    // mode stay the texture's (GL 4.6 8.2).
                    let params: Option<TextureParams> = match (self.unit_texture(t, unit, target), &smp_params) {
                        (Some(x), sp) => Some(x.sampling_params(sp.as_ref())),
                        (None, Some(sp)) => Some(sp.clone()),
                        (None, None) => None,
                    };
                    let int_cube = st.dim == SamplerDim::Cube && st.s != SampledKind::Float;
                    // Multisample samplers on per-sample layered (emulated) storage: a texture_2d_array (see
                    // msSamplerBinding).
                    let ms_l = st.ms && b.ms_layered;
                    let ms_native = st.ms && !ms_l;
                    let view_dim = if ms_l { ViewDimension::D2Array } else { sampler_view_dim(st.dim, st.arrayed, st.ms, int_cube) };
                    // Complete textures only.
                    if samp.is_some() {
                        let complete = self.unit_texture(t, unit, target).is_some_and(|x| x.is_complete_with_sampler(smp_params.as_ref()));
                        if !complete {
                            samp = None;
                        }
                    }
                    let mut sample_type = SampleType::Float;
                    let int_kind = match st.s {
                        SampledKind::Int => Some(SampleType::Sint),
                        SampledKind::Uint => Some(SampleType::Uint),
                        SampledKind::Float => None,
                    };
                    let mut sign_flip_ok = true;
                    // Integer texture sampled through a sampler of the other signedness: its bit copy.
                    let mut sign_flip: Option<(TextureId, TextureFormat)> = None;
                    if let Some(s) = &samp {
                        let info = &s.info;
                        let depth_fmt = info.depth;
                        sample_type = if st.shadow {
                            SampleType::Depth
                        } else if let Some(k) = int_kind {
                            k
                        } else if depth_fmt {
                            SampleType::UnfilterableFloat
                        } else if info.sample_type == FormatSample::UnfilterableFloat && f32_filterable && info.gpu.as_str().ends_with("32float") {
                            SampleType::Float
                        } else if info.sample_type == FormatSample::Depth {
                            SampleType::UnfilterableFloat
                        } else {
                            sample_type_of(info.sample_type)
                        };
                        // Kind mismatch (e.g. float texture on an isampler) -> dummy. Depth-stencil textures in
                        // STENCIL_INDEX mode sample their stencil as unsigned integers.
                        let stencil_mode = info.depth && info.stencil && params.as_ref().is_some_and(|p| p.depth_stencil_mode == GL_STENCIL_INDEX);
                        let tex_kind = if stencil_mode {
                            SampleType::Uint
                        } else {
                            match info.kind {
                                ComponentKind::Sint => SampleType::Sint,
                                ComponentKind::Uint => SampleType::Uint,
                                _ => SampleType::Float,
                            }
                        };
                        let want = int_kind.unwrap_or(SampleType::Float);
                        if tex_kind != want && int_kind.is_some() && tex_kind != SampleType::Float && !stencil_mode {
                            // Other integer signedness: multisample samplers are declared with the texture's
                            // (stage_module's msSignFlip variant); others sample the bit copy in the other format
                            // (signAlias).
                            if st.ms {
                                sample_type = tex_kind;
                            } else {
                                match self.sign_alias(t, s.name, false) {
                                    Some(x) => sign_flip = Some(x),
                                    None => sign_flip_ok = false,
                                }
                            }
                        } else if tex_kind != want || (st.shadow && !depth_fmt) {
                            sign_flip_ok = false;
                        }
                    }
                    if !sign_flip_ok {
                        samp = None;
                        sample_type = if st.shadow { SampleType::Depth } else { int_kind.unwrap_or(SampleType::Float) };
                    }
                    // The binding's representation must match the texture's (fixed when the module was built).
                    // Wrapped multisample storage (msWrap) is accessed through image units only.
                    let mut ms_layers: Option<(u32, u32)> = None;
                    if let Some(s) = samp.clone().filter(|_| st.ms) {
                        let info = self.unit_texture(t, unit, target).map(|x| {
                            let root = super::lookup::texture_root(t, x);
                            (super::ms_emulation::ms_emu_of(self, t, x), super::ms_emulation::ms_wrap_of(self, t, x), root.root_geom.map_or(0, |g| g.size.depth_or_array_layers))
                        });
                        match info {
                            Some((emu, _, _)) if (emu > 0) != ms_l => samp = None,
                            Some((_, true, _)) if s.view_of.is_some() || !ms_l => {
                                self.warn(&format!("{func}: views of multisample arrays of more than the array layer limit in samples cannot be sampled; texture unit {unit} reads zero"));
                                samp = None;
                            }
                            Some((emu, wrap, gpu_layers)) if ms_l => {
                                let n = emu.max(1);
                                let base = s.view_of.map_or(0, |v| v.0) * n;
                                let count = if wrap { gpu_layers } else { s.view_of.map_or(s.depth, |v| v.1) * n };
                                ms_layers = Some((base, count));
                            }
                            _ => {}
                        }
                    }
                    let mut sampled: Option<(Sampled, TextureAspect, TextureParams)> = None;
                    let view: TextureViewId;
                    if let (Some(s), Some(p)) = (samp.clone(), params.clone()) {
                        // The view spans base..max even for non-mipmapped filters: textureSize() / texelFetch()
                        // take a LOD relative to the base level; the sampler's LOD clamp keeps non-mipmapped
                        // filtering on the base level.
                        let aspect = if s.info.depth && s.info.stencil {
                            if p.depth_stencil_mode == GL_STENCIL_INDEX {
                                TextureAspect::StencilOnly
                            } else {
                                TextureAspect::DepthOnly
                            }
                        } else {
                            TextureAspect::All
                        };
                        // EXT_texture_sRGB_decode: SKIP_DECODE_EXT samples an sRGB texture through its linear view
                        // format.
                        let skip = p.srgb_decode == 0x8a4a && s.info.gpu.as_str().ends_with("-srgb") && sign_flip.is_none();
                        let linear = if skip { s.info.gpu.as_str().strip_suffix("-srgb").and_then(texture_format_by_name) } else { None };
                        let snap_copy = self.draw.feedback_copies.as_ref().and_then(|m| m.get(&s.name)).copied();
                        if let Some(copy) = snap_copy {
                            // Rendering feedback (glTextureBarrier usage): sample the copy taken before the draw.
                            view = self.sampled_view(t, &s, &p, view_dim, true, aspect, None, Some(copy));
                            sampled = Some((Sampled { gpu: copy, ..s.clone() }, aspect, p));
                        } else if attachments.is_some_and(|a| a.contains(&s.gpu)) {
                            self.warn(&format!("{func}: texture {} is bound for sampling while attached to the current framebuffer (feedback loop); sampling a dummy instead", s.name));
                            sample_type = if st.shadow { SampleType::Depth } else { int_kind.unwrap_or(SampleType::Float) };
                            view = self.dummy_texture(view_dim, sample_type, ms_native, 1);
                        } else if let (true, Some((base, count))) = (ms_l, ms_layers) {
                            // Multisample samplers on per-sample layered (emulated) storage: the layers of the samples.
                            view = self.raw_view(
                                s.gpu,
                                TextureViewDesc { format: None, dimension: Some(ViewDimension::D2Array), aspect, base_mip_level: 0, mip_level_count: None, base_array_layer: base, array_layer_count: Some(count) },
                            );
                            sampled = Some((s, aspect, p));
                        } else if let Some((id, fmt)) = sign_flip {
                            view = self.sampled_view(t, &s, &p, view_dim, true, aspect, Some(fmt), Some(id));
                            sampled = Some((s, aspect, p));
                        } else {
                            view = self.sampled_view(t, &s, &p, view_dim, true, aspect, linear, None);
                            sampled = Some((s, aspect, p));
                        }
                    } else {
                        sample_type = if st.shadow { SampleType::Depth } else { int_kind.unwrap_or(SampleType::Float) };
                        view = self.dummy_texture(view_dim, sample_type, ms_native, 1);
                    }
                    sampled_textures.push((b.index, sampled));
                    if st.ms && sample_type == SampleType::Float {
                        sample_type = SampleType::UnfilterableFloat;
                    }
                    out.entries.push(BindGroupLayoutEntry {
                        binding: b.binding as u32,
                        visibility,
                        ty: BindingType::Texture { sample_type, view_dimension: view_dim, multisampled: ms_native },
                    });
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                    lk.push_cat(&["T", sample_letter(sample_type), dim_str(view_dim), if ms_native { "m" } else { "" }]);
                    rk.push_num(view.0 as u64);
                }
                BindingKind::Cubefaces => {
                    // Non-seamless cube maps: the faces as a 2D array (layer = face + 6 * cube), read with textureLoad.
                    let shadow = t.program_opt(prog).and_then(|p| p.layout.as_ref()).is_some_and(|l| l.samplers[b.index as usize].ty.shadow);
                    let sample_type = if shadow { SampleType::Depth } else { SampleType::UnfilterableFloat };
                    let src = sampled_textures.iter().find(|x| x.0 == b.index).and_then(|x| x.1.clone());
                    let view = match src {
                        Some((s, aspect, p)) => self.sampled_view(t, &s, &p, ViewDimension::D2Array, true, aspect, None, None),
                        None => self.dummy_texture(ViewDimension::D2Array, sample_type, false, 6),
                    };
                    out.entries.push(BindGroupLayoutEntry {
                        binding: b.binding as u32,
                        visibility,
                        ty: BindingType::Texture { sample_type, view_dimension: ViewDimension::D2Array, multisampled: false },
                    });
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                    lk.push_cat(&["F", &sample_letter(sample_type)[..1]]);
                    rk.push_num(view.0 as u64);
                }
                BindingKind::Largepiece => {
                    // A piece of a texture held in pieces: all its layers and levels (`large_sampler.rs` reads the texels).
                    let src = sampled_textures.iter().find(|x| x.0 == b.index).and_then(|x| x.1.clone());
                    let k = b.layer.unwrap_or(0) as usize;
                    let (st_kind, shadow) = {
                        let l = t.program_opt(prog).and_then(|p| p.layout.as_ref()).ok_or_else(|| GlError::invalid_operation("bindings: not linked"))?;
                        let s = &l.samplers[b.index as usize];
                        (s.ty.s, s.ty.shadow)
                    };
                    let sample_type = if shadow {
                        SampleType::Depth
                    } else {
                        match st_kind {
                            gl_shader::types::SampledKind::Int => SampleType::Sint,
                            gl_shader::types::SampledKind::Uint => SampleType::Uint,
                            _ => SampleType::UnfilterableFloat,
                        }
                    };
                    let piece = src.as_ref().and_then(|(s, _, _)| self.adapter.texture_pieces(s.gpu)).and_then(|v| v.get(k).cloned());
                    let view = match (piece, src) {
                        (Some(p), Some((s, _, _))) => {
                            let aspect = if s.info.depth { TextureAspect::DepthOnly } else { TextureAspect::All };
                            self.raw_view(
                                p.texture,
                                TextureViewDesc { format: None, dimension: Some(ViewDimension::D2Array), aspect, base_mip_level: 0, mip_level_count: Some(p.levels), base_array_layer: 0, array_layer_count: Some(p.layers) },
                            )
                        }
                        _ => self.dummy_texture(ViewDimension::D2Array, sample_type, false, 1),
                    };
                    out.entries.push(BindGroupLayoutEntry {
                        binding: b.binding as u32,
                        visibility,
                        ty: BindingType::Texture { sample_type, view_dimension: ViewDimension::D2Array, multisampled: false },
                    });
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                    lk.push_cat(&["P", &sample_letter(sample_type)[..1]]);
                    rk.push_num(view.0 as u64);
                }
                BindingKind::Bordertex => {
                    // Border texels of a compatibility 1D / 2D texture (layer = level relative to the base level).
                    let src = sampled_textures.iter().find(|x| x.0 == b.index).and_then(|x| x.1.clone());
                    let adapter = self.adapter.clone();
                    let stored = src.and_then(|(s, _, p)| {
                        let tex = t.textures.get_mut(s.name)?;
                        // (Depth textures: an R32Float store, see `Texture::border_store_format`.)
                        let fmt = tex.border_store_format()?;
                        let store = tex.border_store.as_mut().filter(|st| st.format == fmt)?;
                        let slices = store.slices.max(1);
                        let base = (p.base_level.max(0) as u32 * slices).min(store.layers.saturating_sub(slices));
                        let layers = store.layers;
                        let texture = store.texture;
                        Some(*store.views.entry(base).or_insert_with(|| {
                            adapter.create_texture_view(
                                texture,
                                &TextureViewDesc {
                                    format: None,
                                    dimension: Some(ViewDimension::D2Array),
                                    aspect: TextureAspect::All,
                                    base_mip_level: 0,
                                    mip_level_count: None,
                                    base_array_layer: base,
                                    array_layer_count: Some(layers - base),
                                },
                            )
                        }))
                    });
                    let view = match stored {
                        Some(v) => v,
                        None => self.dummy_texture(ViewDimension::D2Array, SampleType::UnfilterableFloat, false, 1),
                    };
                    out.entries.push(BindGroupLayoutEntry {
                        binding: b.binding as u32,
                        visibility,
                        ty: BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: ViewDimension::D2Array, multisampled: false },
                    });
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                    lk.push("B");
                    rk.push_num(view.0 as u64);
                }
                BindingKind::Sampler => {
                    let (st, unit) = {
                        let l = t.program_opt(prog).and_then(|p| p.layout.as_ref()).ok_or_else(|| GlError::invalid_operation("bindings: not linked"))?;
                        let s = &l.samplers[b.index as usize];
                        (s.ty, s.unit)
                    };
                    // The texture binding precedes the sampler binding.
                    let sample_type = match out.entries.last().map(|e| e.ty) {
                        Some(BindingType::Texture { sample_type, .. }) => sample_type,
                        _ => SampleType::Float,
                    };
                    let target = sampler_target(st.dim.as_str(), st.arrayed, st.ms);
                    let params = self
                        .unit_sampler_params(t, unit)
                        .cloned()
                        .or_else(|| self.unit_texture(t, unit, target).map(|x| x.params.clone()))
                        .unwrap_or_else(|| TextureParams::new(GL_TEXTURE_2D));
                    let (ty, desc) = if st.shadow {
                        let mut p = params;
                        p.compare_mode = GL_COMPARE_REF_TO_TEXTURE;
                        (SamplerBindingType::Comparison, crate::samplers::sampler_desc_for(&p, true, true))
                    } else {
                        let filterable = sample_type == SampleType::Float;
                        (if filterable { SamplerBindingType::Filtering } else { SamplerBindingType::NonFiltering }, crate::samplers::sampler_desc_for(&params, filterable, false))
                    };
                    let sampler = self.gpu_sampler(&desc);
                    out.entries.push(BindGroupLayoutEntry { binding: b.binding as u32, visibility, ty: BindingType::Sampler(ty) });
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::Sampler(sampler) });
                    lk.push_cat(&["S", &ty.as_str()[..1]]);
                    rk.push_num(sampler.0 as u64);
                }
                BindingKind::Fbfetch => {
                    let Some(v) = self.draw.fetch_state.as_ref().and_then(|f| f.views.get(&b.index)).copied() else { return Ok(None) };
                    out.entries.push(BindGroupLayoutEntry {
                        binding: b.binding as u32,
                        visibility,
                        ty: BindingType::Texture {
                            sample_type: v.sample_type,
                            view_dimension: if v.layered { ViewDimension::D2Array } else { ViewDimension::D2 },
                            multisampled: v.samples > 1,
                        },
                    });
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(v.view) });
                    lk.push(format!("FF{}{}{}", sample_letter(v.sample_type), v.samples, if v.layered { "a" } else { "" }));
                    rk.push_num(v.view.0 as u64);
                }
                BindingKind::Earlymarker => {
                    let es = self.draw.early_tests_state.clone();
                    let (Some(view), Some(marker)) = (es.as_ref().and_then(|e| e.marker_view), es.as_ref().and_then(|e| e.marker)) else { return Ok(None) };
                    let vd = if marker.emu.is_some() { ViewDimension::D2Array } else { ViewDimension::D2 };
                    out.entries.push(BindGroupLayoutEntry {
                        binding: b.binding as u32,
                        visibility,
                        ty: BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: vd, multisampled: marker.samples > 1 },
                    });
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                    lk.push(format!("EM{}{}", marker.samples, if marker.emu.is_some() { "a" } else { "" }));
                    rk.push_num(view.0 as u64);
                }
                BindingKind::Earlydepth | BindingKind::Earlystencil => {
                    let es = self.draw.early_tests_state.clone();
                    let view = es.and_then(|e| if b.kind == BindingKind::Earlydepth { e.depth_view } else { e.stencil_view });
                    let Some(view) = view else { return Ok(None) };
                    out.entries.push(BindGroupLayoutEntry {
                        binding: b.binding as u32,
                        visibility,
                        ty: BindingType::Texture {
                            sample_type: if b.kind == BindingKind::Earlydepth { SampleType::Depth } else { SampleType::Uint },
                            view_dimension: ViewDimension::D2,
                            multisampled: false,
                        },
                    });
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                    lk.push(if b.kind == BindingKind::Earlydepth { "ED" } else { "ES" });
                    rk.push_num(view.0 as u64);
                }
                BindingKind::Imagepool => {
                    // (Only the pool made for the program now behind the name: `served_pool`.)
                    let pool = self.served_pool(t, prog, b.index as u8);
                    let buf = match pool {
                        Some(x) => x.buffer,
                        None => {
                            let sk = format!("pool:{visibility}:{}", b.binding);
                            match self.draw.image_scratch.get(&sk) {
                                Some(x) => *x,
                                None => {
                                    let x = self.adapter.create_buffer(&gpu::BufferDesc { label: "unbound image pool", size: 256, usage: buffer_usage::STORAGE });
                                    self.draw.image_scratch.insert(sk, x);
                                    x
                                }
                            }
                        }
                    };
                    let ty = if b.writable { BufferBindingType::Storage } else { BufferBindingType::ReadOnlyStorage };
                    let held = pool.map(|x| x.size);
                    let buf = match held.filter(|_| self.draw.mark_output.is_some() && b.writable) {
                        Some(n) => self.discarded_writes(buf, 0, n, n),
                        None => buf,
                    };
                    buf_entry!(b, ty, false);
                    buf_res!(b, buf, 0, None);
                    lk.push(if b.writable { "s" } else { "r" });
                    rk.push_num(buf.0 as u64);
                }
                BindingKind::Imagebuf => {
                    let im = self.program_image(t, prog, b.index as usize)?;
                    let region = self.buffered_image_region(t, &im);
                    // (A mirror in several buffers: the one of this binding, `BindingSlot::layer`.)
                    let part = b.layer.unwrap_or(0).max(0) as usize;
                    // (Only a mirror of the texture now behind the name, as it is now: `served_mirror`.)
                    let served = region.as_ref().and_then(|r| self.served_mirror(t, &(r.texture, r.key.clone())));
                    let mirror = served.and_then(|m| m.part(part));
                    let part_size = region.as_ref().and_then(|r| {
                        let m = served?;
                        Some(if m.chunk == 0 { r.size() } else { m.chunk.min(r.size().saturating_sub(part as u64 * m.chunk)) })
                    });
                    // GL: accesses through a unit without a valid texture read zero and write nothing (no error, GL
                    // 4.6 8.26): the shader sees zero dimensions; a scratch buffer per binding stands in for the
                    // texel mirror.
                    let buf = match mirror {
                        Some(x) => x,
                        None => {
                            let sk = format!("{visibility}:{}", b.binding);
                            match self.draw.image_scratch.get(&sk) {
                                Some(x) => *x,
                                None => {
                                    let x = self.adapter.create_buffer(&gpu::BufferDesc { label: "unbound buffer-backed image", size: 256, usage: buffer_usage::STORAGE });
                                    self.draw.image_scratch.insert(sk, x);
                                    x
                                }
                            }
                        }
                    };
                    let ty = if b.writable { BufferBindingType::Storage } else { BufferBindingType::ReadOnlyStorage };
                    let held = part_size.filter(|_| mirror.is_some());
                    let buf = match held.filter(|_| self.draw.mark_output.is_some() && b.writable) {
                        Some(n) => self.discarded_writes(buf, 0, n, n),
                        None => buf,
                    };
                    buf_entry!(b, ty, false);
                    buf_res!(b, buf, 0, None);
                    lk.push(if b.writable { "s" } else { "r" });
                    rk.push_num(buf.0 as u64);
                }
                BindingKind::Image => {
                    let im = self.program_image(t, prog, b.index as usize)?;
                    let unit = self.image_unit_at(im.unit);
                    let it = im.ty;
                    let view_dim = if it.dim == SamplerDim::D3 {
                        ViewDimension::D3
                    } else if it.arrayed || it.ms || it.dim == SamplerDim::Cube {
                        ViewDimension::D2Array
                    } else {
                        ViewDimension::D2
                    };
                    let im_access = if b.read_write { ImageAccessKind::ReadWrite } else { im.access };
                    let access = match im_access {
                        ImageAccessKind::Read => StorageTextureAccess::ReadOnly,
                        ImageAccessKind::Write => StorageTextureAccess::WriteOnly,
                        ImageAccessKind::ReadWrite => StorageTextureAccess::ReadWrite,
                    };
                    let format_name = self.effective_image_format(t, &im);
                    let format = texture_format_by_name(&format_name).ok_or_else(|| GlError::invalid_operation(format!("{func}: unknown image format {format_name}")))?;
                    out.entries.push(BindGroupLayoutEntry { binding: b.binding as u32, visibility, ty: BindingType::StorageTexture { access, format, view_dimension: view_dim } });
                    // (Full access: read-only and read-write share a first letter.)
                    lk.push(format!("I{}:{}:{}", format_name, access.as_str(), dim_str(view_dim)));
                    let tex = unit.filter(|u| u.texture != 0).and_then(|u| t.textures.get(u.texture));
                    let ulayer = tex.map_or(0, |x| image_unit_layer(x.target, unit.map_or(0, |u| u.layer)));
                    // GL: accesses through an image unit without a compatible texture read zero and drop stores (no
                    // error). A dummy storage texture stands in (also for a single layer of a 3D texture bound to a
                    // 2D image, which WebGPU cannot view).
                    let invalid = self.image_unit_invalid(t, unit);
                    // A 3D slice bound to a 2D image: its 2D copy (prepare_buffered_images).
                    if let (None, Some(x), Some(u)) = (invalid, tex, unit) {
                        let slice = x.slice_mirror.as_ref().filter(|m| {
                            x.gpu.is_some()
                                && x.target == GL_TEXTURE_3D
                                && view_dim == ViewDimension::D2
                                && !u.layered
                                && m.key == format!("{}:{}:{}", u.level, u.layer, x.generation)
                                && x.format.is_some_and(|f| f.gpu == format)
                        });
                        if let Some(m) = slice {
                            out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(m.view) });
                            rk.push_num(m.view.0 as u64);
                            continue;
                        }
                    }
                    // Unit format other than the texture's: a bit-synchronized copy of the storage in that format.
                    let alias_candidate = match (invalid, tex, unit) {
                        (None, Some(x), Some(u))
                            if x.gpu.is_some()
                                && x.format.is_some_and(|f| {
                                    f.gpu != format || crate::textures::alias::image_needs_copy(x, format) || crate::textures::alias::held_image_needs_copy(x, self.format_of(u.format).as_ref())
                                })
                                && (x.target == GL_TEXTURE_3D) == (view_dim == ViewDimension::D3) =>
                        {
                            Some((x.name, u))
                        }
                        _ => None,
                    };
                    if let Some((name, u)) = alias_candidate {
                        let write = access != StorageTextureAccess::ReadOnly;
                        if let Some(id) = self.image_alias(t, name, u.format, format, write, false) {
                            if let Some(x) = t.textures.get(name) {
                                let n = if it.ms { super::ms_emulation::ms_emu_of(self, t, x).max(1) } else { 1 };
                                let layered = u.layered && view_dim != ViewDimension::D2;
                                let vl = if view_dim == ViewDimension::D3 { 0 } else { x.view_of.map_or(0, |v| v.min_layer) * n };
                                let desc = TextureViewDesc {
                                    format: None,
                                    dimension: Some(view_dim),
                                    aspect: TextureAspect::All,
                                    base_mip_level: x.gpu_level(u.level.max(0) as u32),
                                    mip_level_count: Some(1),
                                    base_array_layer: if view_dim == ViewDimension::D3 { 0 } else { vl + if layered { 0 } else { ulayer * n } },
                                    array_layer_count: Some(if view_dim == ViewDimension::D3 { 1 } else if let Some(emu) = x.ms_emu.filter(|e| e.wrap != 0) { emu.gpu_layers(x.depth) } else if layered { x.depth * n } else { n }),
                                };
                                let view = self.raw_view(id, desc);
                                out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                                rk.push_num(view.0 as u64);
                                continue;
                            }
                        }
                    }
                    let tex = unit.filter(|u| u.texture != 0).and_then(|u| t.textures.get(u.texture));
                    let incompatible: Option<String> = match (invalid, tex, unit) {
                        (Some(why), _, _) => Some(why.to_string()),
                        (None, Some(x), Some(u)) => {
                            let gfmt = x.format.map(|f| f.gpu);
                            let three_d = x.target == GL_TEXTURE_3D;
                            if gfmt.is_none() || x.gpu.is_none() {
                                Some("no texture is bound".into())
                            } else if gfmt != Some(format) {
                                Some(format!("texture format {} does not match shader format {format_name}", gfmt.map_or("", |f| f.as_str())))
                            } else if three_d != (view_dim == ViewDimension::D3) {
                                Some("texture and image dimensionality differ".into())
                            } else if u.level.max(0) as u32 >= x.levels.max(1) {
                                Some("the level is outside the texture".into())
                            } else if !(u.layered && view_dim != ViewDimension::D2)
                                && x.target != GL_TEXTURE_3D
                                && ulayer >= x.view_of.map_or(x.depth, |v| v.num_layers).max(1)
                            {
                                Some("the layer is outside the texture".into())
                            } else if super::ms_emulation::ms_wrap_of(self, t, x)
                                && (!it.ms || !it.arrayed || !u.layered || x.view_of.is_some())
                            {
                                Some("only whole wrapped multisample arrays can be bound".into())
                            } else {
                                None
                            }
                        }
                        _ => Some("no texture is bound".into()),
                    };
                    if let Some(why) = incompatible {
                        self.warn(&format!("{func}: image unit {}: {why}; accesses read zero", im.unit));
                        let slot = if access == StorageTextureAccess::ReadOnly { "-1".to_string() } else { format!("{visibility}:{}", b.binding) };
                        let Some(dv) = self.dummy_storage_view(&format_name, view_dim, &slot) else {
                            return Err(GlError::invalid_operation(format!("{func}: image unit {}: {why}", im.unit)));
                        };
                        out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(dv) });
                        rk.push_num(dv.0 as u64);
                        continue;
                    }
                    let (Some(x), Some(u)) = (tex, unit) else { return Ok(None) };
                    let layered = u.layered && view_dim != ViewDimension::D2;
                    // Multisample images: the per-sample layers of the emulated texture (all, or those of one GL
                    // layer).
                    let n = if it.ms { super::ms_emulation::ms_emu_of(self, t, x).max(1) } else { 1 };
                    let vl = if view_dim == ViewDimension::D3 { 0 } else { x.view_of.map_or(0, |v| v.min_layer) * n };
                    let desc = TextureViewDesc {
                        format: None,
                        dimension: Some(view_dim),
                        aspect: TextureAspect::All,
                        base_mip_level: x.gpu_level(u.level.max(0) as u32),
                        mip_level_count: Some(1),
                        base_array_layer: if view_dim == ViewDimension::D3 { 0 } else { vl + if layered { 0 } else { ulayer * n } },
                        array_layer_count: Some(if view_dim == ViewDimension::D3 { 1 } else if let Some(emu) = x.ms_emu.filter(|e| e.wrap != 0) { emu.gpu_layers(x.depth) } else if layered { x.depth * n } else { n }),
                    };
                    let name = x.name;
                    let adapter = self.adapter.clone();
                    if self.draw.mark_output.is_some() && access != StorageTextureAccess::ReadOnly {
                        if let Some(x) = t.textures.get(name) {
                            let view = self.discarded_image_writes(x, &desc, format);
                            out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                            rk.push_num(view.0 as u64);
                            continue;
                        }
                    }
                    let view = match t.textures.get_mut(name) {
                        Some(tex) => tex.view(adapter.as_ref(), desc),
                        None => return Ok(None),
                    };
                    out.resources.push(BindGroupEntry { binding: b.binding as u32, resource: BindingResource::TextureView(view) });
                    rk.push_num(view.0 as u64);
                }
            }
        }
        // The parts of the key name the kinds of the entries, not their binding numbers: a group whose numbers are not
        // 0, 1, 2, ... (a fragment stage reading the default block through the vertex group's binding 0 starts at 1) names
        // them, or it would share the cached layout of a group of the same kinds at other numbers (a bind group made
        // against that layout is invalid, and so is every command buffer that sets it).
        if out.entries.iter().enumerate().any(|(i, e)| e.binding != i as u32) {
            lk.sep();
            lk.text.push('@');
            for e in &out.entries {
                lk.text.push(':');
                super::util::push_uint(&mut lk.text, u64::from(e.binding));
            }
        }
        out.layout_key = lk.into_string();
        out.res_key = rk.into_string();
        Ok(Some(out))
    }

    /// Keeps the buffers of the bindings of a draw that is made, for the next [`Context::stage_bindings`].
    pub(crate) fn recycle_bindings(&mut self, mut b: StageBindings) {
        if b.entries.capacity() == 0 || self.draw.bindings_pool.len() >= 4 {
            return;
        }
        b.entries.clear();
        b.resources.clear();
        b.dynamic_offsets.clear();
        b.layout_key.clear();
        b.res_key.clear();
        self.draw.bindings_pool.push(b);
    }

    /// What a pass that only marks fragments binds in place of a buffer the shader writes: a copy of `n` bytes of it (`room` in all). The shader reads what it would, and
    /// what it writes goes nowhere: its side effects happen once, in the draw itself.
    fn discarded_writes(&mut self, src: gpu::BufferId, offset: u64, n: u64, room: u64) -> gpu::BufferId {
        let copy = self.stream.temp_buffer("writes a marking pass discards", room.next_multiple_of(16), buffer_usage::STORAGE | buffer_usage::COPY_DST);
        let n = n / 4 * 4;
        if n > 0 {
            self.before_marking_pass(Command::CopyBufferToBuffer { src, src_offset: offset, dst: copy, dst_offset: 0, size: n });
        }
        copy
    }

    /// [`Context::discarded_writes`] of a storage texture.
    fn discarded_image_writes(&mut self, x: &crate::textures::Texture, desc: &TextureViewDesc, format: TextureFormat) -> TextureViewId {
        let level = desc.base_mip_level;
        let three_d = desc.dimension == Some(ViewDimension::D3);
        let layers = if three_d { (x.depth >> level).max(1) } else { desc.array_layer_count.unwrap_or(1) };
        let size = Extent3d { width: (x.width >> level).max(1), height: (x.height >> level).max(1), depth_or_array_layers: layers };
        let copy = self.adapter.create_texture(&TextureDesc {
            label: "writes a marking pass discards",
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: if three_d { TextureDimension::D3 } else { TextureDimension::D2 },
            format,
            usage: texture_usage::STORAGE_BINDING | texture_usage::COPY_DST,
            view_formats: Vec::new(),
        });
        self.stream.release_after_submit(gpu::Resource::Texture(copy));
        if let Some(g) = x.gpu {
            self.before_marking_pass(Command::CopyTextureToTexture {
                src: TextureCopy { texture: g, mip_level: level, origin: Origin3d { x: 0, y: 0, z: if three_d { 0 } else { desc.base_array_layer } }, aspect: TextureAspect::All },
                dst: TextureCopy { texture: copy, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                size,
            });
        }
        self.raw_view(copy, TextureViewDesc { format: None, dimension: desc.dimension, aspect: TextureAspect::All, base_mip_level: 0, mip_level_count: Some(1), base_array_layer: 0, array_layer_count: desc.array_layer_count })
    }

    /// A command before the pass of the marking draw (which has drawn nothing yet).
    fn before_marking_pass(&mut self, c: Command) {
        if self.stream.render_pass_open() {
            self.stream.command_before_pass(c);
        } else {
            self.stream.command(c);
        }
    }

    /// The image uniform `index` of a program (a copy of its record).
    fn program_image(&self, t: &ShareTables, prog: u32, index: usize) -> GlResult<ProgramImage> {
        t.program_opt(prog)
            .and_then(|p| p.layout.as_ref())
            .and_then(|l| l.images.get(index).cloned())
            .ok_or_else(|| GlError::invalid_operation("bindings: no such image"))
    }

    /// A WebGPU sampler for a descriptor, cached on the context (TS `gpuSampler`).
    pub(crate) fn gpu_sampler(&mut self, desc: &gpu::SamplerDesc) -> gpu::SamplerId {
        let key = SamplerKey::of(desc);
        if let Some(s) = self.draw.samplers.get(&key) {
            return *s;
        }
        let s = self.adapter.create_sampler(desc);
        self.draw.samplers.insert(key, s);
        s
    }

    /// The bind group layout with these entries (TS `bindGroupLayout`).
    pub(crate) fn bind_group_layout(&mut self, entries: Vec<BindGroupLayoutEntry>, key: &str) -> BindGroupLayoutRef {
        self.bind_group_layout_of(&entries, key)
    }

    /// [`Context::bind_group_layout`] for entries the caller keeps: they are copied only when the layout is new.
    pub(crate) fn bind_group_layout_of(&mut self, entries: &[BindGroupLayoutEntry], key: &str) -> BindGroupLayoutRef {
        if let Some(l) = self.draw.bgls.get(key) {
            return l.clone();
        }
        let l = self.draw.cache.bind_group_layout(&self.adapter, &BindGroupLayoutDesc { entries: entries.to_vec() });
        self.draw.bgls.insert(key.to_string(), l.clone());
        l
    }

    /// The pipeline layout of bind group layouts (TS `pipelineLayout`).
    pub(crate) fn pipeline_layout_of(&mut self, layouts: &[BindGroupLayoutRef], key: &str) -> PipelineLayoutRef {
        if let Some(l) = self.draw.pipeline_layouts.get(key) {
            return l.clone();
        }
        let l = self.draw.cache.pipeline_layout(&self.adapter, layouts);
        self.draw.pipeline_layouts.insert(key.to_string(), l.clone());
        l
    }

    /// The bind group of resources (TS `bindGroup`), cached by layout and resource key.
    pub(crate) fn bind_group(&mut self, layout: &BindGroupLayoutRef, layout_key: &str, resources: Vec<BindGroupEntry>, res_key: &str) -> BindGroupId {
        self.bind_group_of(layout, layout_key, &resources, res_key)
    }

    /// [`Context::bind_group`] for resources the caller keeps: they are copied only when the group is new.
    pub(crate) fn bind_group_of(&mut self, layout: &BindGroupLayoutRef, layout_key: &str, resources: &[BindGroupEntry], res_key: &str) -> BindGroupId {
        // (The key is built in a buffer that lives on between draws: a group that is cached needs no copy of it.)
        let mut key = std::mem::take(&mut self.draw.bind_group_key_scratch);
        key.clear();
        key.push_str(layout_key);
        key.push('|');
        key.push_str(res_key);
        if let Some(g) = self.draw.bind_groups.get(key.as_str()) {
            let g = *g;
            self.draw.bind_group_key_scratch = key;
            return g;
        }
        let g = self.adapter.create_bind_group(&BindGroupDesc { layout: layout.id(), entries: resources.to_vec() });
        if let Some(old) = self.draw.bind_groups.insert(key.clone(), g) {
            self.stream.release_after_submit(gpu::Resource::BindGroup(old));
        }
        self.draw.bind_group_key_scratch = key;
        g
    }
}

/// Layer of a non-layered image unit binding: ignored for textures without layers (GL 4.6 8.26) (TS
/// `imageUnitLayer`).
pub(crate) fn image_unit_layer(target: GLenum, layer: i32) -> u32 {
    let layered = matches!(target, GL_TEXTURE_1D_ARRAY | GL_TEXTURE_2D_ARRAY | GL_TEXTURE_3D | GL_TEXTURE_CUBE_MAP | GL_TEXTURE_CUBE_MAP_ARRAY | GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
    if layered {
        layer.max(0) as u32
    } else {
        0
    }
}
