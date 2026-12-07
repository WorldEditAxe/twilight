//! Engine-internal GPU passes on raw `gpu` handles: blits (filtered / depth / stencil), mipmap generation, depth
//! and stencil uploads and readback staging, packed-format conversions (port of `src/gl/utils.ts` and its
//! callers). No GL objects live here: the textures / framebuffers code calls these methods with `gpu` handles,
//! and they record into the context's command stream.
//!
//! Conventions (as the TS): every texture stores GL row 0 (bottom) at memory row 0; rectangles are
//! `[x0, y0, x1, y1]` in texels of that memory space (a source rectangle may be flipped, i.e. x1 < x0).
//! Passes always set viewport and scissor, and never assume a fresh render pass: the stream may continue an open
//! pass of the same targets.

mod blit;
mod clear;
mod mips;
mod read;
mod rgb9e5;
mod scaled;
#[cfg(test)]
mod tests;
mod upload;
pub(crate) mod wgsl;

use std::collections::HashMap;

use gpu::{
    shader_stage, BindGroupEntry, BindGroupId, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutId,
    BindingResource, BindingType, BufferBindingType, ComputePipelineId, GraphicsAdapter, PipelineLayoutDesc,
    PipelineLayoutId, RenderPipelineId, Resource, SampleType, SamplerBindingType, SamplerDesc, SamplerId,
    ShaderModuleDesc, ShaderModuleId, StorageTextureAccess, TextureFormat, TextureViewId, ViewDimension,
};

pub use blit::{BlitSource, BlitTarget, MsBlit};
pub use clear::{ClearTargets, ClearValues};
pub use read::{StagedRead, StagedTexels};

/// A 16-bit normalized format of `n` components held in 32-bit floats of `format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldNorm {
    pub format: TextureFormat,
    pub n: u32,
    pub signed: bool,
    /// Bits of a component in the GL format (16; 8 for the 8-bit snorm formats multisampled in floats).
    pub bits: u32,
}
#[cfg(any(test, feature = "wgsl-variants"))]
pub(crate) use wgsl::all_wgsl;

use crate::Context;

/// How a blit source is sampled.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SampleKind {
    /// Filterable float color (sampled with a sampler; bilinear when asked).
    Float,
    /// Float color that cannot be filtered (32-bit float formats): loaded, bilinear by hand.
    Unfilterable,
    Sint,
    Uint,
    /// A depth aspect.
    Depth,
}

impl SampleKind {
    /// The WebGPU sample type of a texture binding of this kind.
    fn sample_type(self) -> SampleType {
        match self {
            SampleKind::Float => SampleType::Float,
            SampleKind::Unfilterable => SampleType::UnfilterableFloat,
            SampleKind::Sint => SampleType::Sint,
            SampleKind::Uint => SampleType::Uint,
            SampleKind::Depth => SampleType::Depth,
        }
    }

    /// The kind of sampling a format needs (`Unfilterable` for 32-bit float color).
    pub fn of_format(format: TextureFormat) -> SampleKind {
        use gpu::FormatKind;
        match format.kind() {
            FormatKind::Sint => SampleKind::Sint,
            FormatKind::Uint | FormatKind::Stencil => SampleKind::Uint,
            FormatKind::Depth => SampleKind::Depth,
            FormatKind::Float => match format {
                TextureFormat::R32Float
                | TextureFormat::Rg32Float
                | TextureFormat::Rgba32Float
                | TextureFormat::R16Unorm
                | TextureFormat::Rg16Unorm
                | TextureFormat::Rgba16Unorm
                | TextureFormat::R16Snorm
                | TextureFormat::Rg16Snorm
                | TextureFormat::Rgba16Snorm => SampleKind::Unfilterable,
                _ => SampleKind::Float,
            },
        }
    }
}

/// How a blit reads a multisample source (see [`MsBlit`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SrcMs {
    /// A single-sample 2D view.
    #[default]
    Single,
    /// A natively multisampled 2D view (`texture_multisampled_2d`).
    Native,
    /// Emulated multisample storage: a 2D-array view with one layer per sample (`layer == sample`).
    Layered,
}

/// Which sample of a multisample source a blit reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SampleSel {
    /// A resolve: the average of all samples for float color, sample 0 for integer, depth and stencil images
    /// (WebGPU cannot resolve those; neither does the TS engine average them).
    #[default]
    Resolve,
    /// The sample given in [`MsBlit::sample`].
    Fixed,
    /// The destination sample being shaded (the target is a multisample texture): sample i is copied to sample i.
    PerSample,
}

/// The WGSL scalar type of a color output.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Scalar {
    F32,
    I32,
    U32,
}

impl Scalar {
    pub(crate) fn wgsl(self) -> &'static str {
        match self {
            Scalar::F32 => "f32",
            Scalar::I32 => "i32",
            Scalar::U32 => "u32",
        }
    }

    pub(crate) fn of_format(format: TextureFormat) -> Scalar {
        match SampleKind::of_format(format) {
            SampleKind::Sint => Scalar::I32,
            SampleKind::Uint => Scalar::U32,
            _ => Scalar::F32,
        }
    }
}

/// Source component written to each target channel: ASCII `x y z w` pick a source component, `0` / `1` write a
/// constant (compatibility ALPHA textures stored in one channel are `wyzw`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Swizzle(pub [u8; 4]);

impl Swizzle {
    /// `xyzw`.
    pub const IDENTITY: Swizzle = Swizzle(*b"xyzw");
}

/// What a blit shader depends on (the pipeline adds the target format and write mask).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct BlitShaderKey {
    pub kind: SampleKind,
    pub out: Scalar,
    /// Writes `frag_depth` instead of a color.
    pub depth: bool,
    /// Bilinear by hand (only for kinds that cannot use a filtering sampler).
    pub linear: bool,
    /// Fragments whose source lies outside the source image are discarded.
    pub clip: bool,
    pub swizzle: Swizzle,
    /// The source is multisampled (`Single` otherwise) and which sample is read.
    pub src: SrcMs,
    pub sel: SampleSel,
}

/// A shader module of the passes.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum ModuleKey {
    Blit(BlitShaderKey),
    /// `bit` -1: clear the region; else copy source stencil bit `bit`.
    StencilBlit { bit: i8, clip: bool, src: SrcMs, sel: SampleSel },
    /// EXT_framebuffer_multisample_blit_scaled: a float multisample source resolved and scaled in one pass.
    ScaledResolve { samples: u32, layered: bool, out: Scalar },
    Mip3d,
    Clear(Vec<Option<Scalar>>),
    Rgb9e5Pack,
    Rgb9e5Unpack { is_3d: bool },
    R11fPack,
    R11fUnpack,
    NormPack { n: u32, bits: u32, signed: bool },
    NormUnpack { n: u32, bits: u32, signed: bool, format: TextureFormat },
}

/// A bind group layout (and the pipeline layout around it).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum LayoutKey {
    Blit(SampleKind, SrcMs),
    Mip3d,
    Clear,
    Rgb9e5Pack,
    Rgb9e5Unpack { is_3d: bool },
    R11fPack,
    R11fUnpack,
    NormPack { n: u32, bits: u32, signed: bool },
    NormUnpack { n: u32, bits: u32, signed: bool, format: TextureFormat },
}

/// A render pipeline of the passes.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum PipelineKey {
    Blit { shader: BlitShaderKey, format: TextureFormat, mask: u8, dst_samples: u32 },
    StencilBlit { format: TextureFormat, bit: i8, clip: bool, src: SrcMs, sel: SampleSel, dst_samples: u32 },
    ScaledResolve { format: TextureFormat, mask: u8, samples: u32, layered: bool },
    Mip3d { format: TextureFormat },
    Clear(clear::ClearPipelineKey),
}

/// The cached pipelines, layouts, shader modules and samplers of the internal passes of a context.
#[derive(Debug, Default)]
pub struct Passes {
    modules: HashMap<ModuleKey, ShaderModuleId>,
    layouts: HashMap<LayoutKey, (BindGroupLayoutId, PipelineLayoutId)>,
    render: HashMap<PipelineKey, RenderPipelineId>,
    /// Compute pipelines by their layout key (one per layout).
    compute: HashMap<LayoutKey, ComputePipelineId>,
    linear: Option<SamplerId>,
    nearest: Option<SamplerId>,
    /// Bind groups of clear-quad parameters by their bits (each over a uniform buffer of its own, written once):
    /// clears repeat a handful of values, so the quad needs no new buffer per clear.
    pub(crate) clear_params: HashMap<[u32; 12], gpu::BindGroupId>,
    /// Per-use objects of the operations in progress: handed to the stream's release list once the outermost
    /// operation has recorded its commands (a resource released while the list is empty dies at once).
    temps: Vec<Resource>,
    /// Nesting depth of the operations in progress.
    depth: u32,
}

const BOTH: u32 = shader_stage::VERTEX | shader_stage::FRAGMENT;
const COMPUTE: u32 = shader_stage::COMPUTE;

fn entry(binding: u32, visibility: u32, ty: BindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry { binding, visibility, ty }
}

fn uniform(binding: u32, visibility: u32) -> BindGroupLayoutEntry {
    entry(
        binding,
        visibility,
        BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 0 },
    )
}

fn texture(binding: u32, visibility: u32, sample_type: SampleType, view_dimension: ViewDimension) -> BindGroupLayoutEntry {
    entry(binding, visibility, BindingType::Texture { sample_type, view_dimension, multisampled: false })
}

/// The texture entry of a blit source: multisampled, or an array of sample layers, or a plain 2D texture.
fn blit_texture(kind: SampleKind, src: SrcMs) -> BindGroupLayoutEntry {
    let view_dimension = if src == SrcMs::Layered { ViewDimension::D2Array } else { ViewDimension::D2 };
    entry(1, shader_stage::FRAGMENT, BindingType::Texture { sample_type: kind.sample_type(), view_dimension, multisampled: src == SrcMs::Native })
}

/// The bind group layout entries of `key`.
fn layout_entries(key: LayoutKey) -> Vec<BindGroupLayoutEntry> {
    const FRAGMENT: u32 = shader_stage::FRAGMENT;
    match key {
        LayoutKey::Blit(kind, src) => {
            let mut v = vec![uniform(0, BOTH), blit_texture(kind, src)];
            // (Multisample sources are loaded, never sampled: no sampler.)
            if kind == SampleKind::Float && src == SrcMs::Single {
                v.push(entry(2, FRAGMENT, BindingType::Sampler(SamplerBindingType::Filtering)));
            }
            v
        }
        LayoutKey::Mip3d => vec![uniform(0, BOTH), texture(1, FRAGMENT, SampleType::UnfilterableFloat, ViewDimension::D3)],
        LayoutKey::Clear => vec![uniform(0, BOTH)],
        LayoutKey::NormUnpack { format, .. } => vec![
            entry(0, COMPUTE, BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 0 }),
            entry(1, COMPUTE, BindingType::StorageTexture { access: StorageTextureAccess::WriteOnly, format, view_dimension: ViewDimension::D2 }),
            uniform(2, COMPUTE),
        ],
        LayoutKey::R11fUnpack => vec![
            entry(0, COMPUTE, BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 0 }),
            entry(1, COMPUTE, BindingType::StorageTexture { access: gpu::StorageTextureAccess::WriteOnly, format: TextureFormat::Rgba16Float, view_dimension: ViewDimension::D2 }),
            uniform(2, COMPUTE),
        ],
        LayoutKey::Rgb9e5Pack | LayoutKey::R11fPack | LayoutKey::NormPack { .. } => vec![
            texture(0, COMPUTE, SampleType::UnfilterableFloat, ViewDimension::D2),
            entry(
                1,
                COMPUTE,
                BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
            ),
            uniform(2, COMPUTE),
        ],
        LayoutKey::Rgb9e5Unpack { is_3d } => vec![
            texture(
                0,
                COMPUTE,
                SampleType::UnfilterableFloat,
                if is_3d { ViewDimension::D3 } else { ViewDimension::D2Array },
            ),
            entry(
                1,
                COMPUTE,
                BindingType::StorageTexture {
                    access: StorageTextureAccess::WriteOnly,
                    format: TextureFormat::Rgba16Float,
                    view_dimension: ViewDimension::D2,
                },
            ),
            uniform(2, COMPUTE),
        ],
    }
}

impl Passes {
    /// The shader module of `key`, created on first use.
    pub(crate) fn module(&mut self, adapter: &dyn GraphicsAdapter, key: &ModuleKey) -> ShaderModuleId {
        if let Some(&m) = self.modules.get(key) {
            return m;
        }
        let m = adapter.create_shader_module(&ShaderModuleDesc {
            label: format!("Twilight passes {key:?}"),
            wgsl: wgsl::source(key),
        });
        self.modules.insert(key.clone(), m);
        m
    }

    /// The (bind group layout, pipeline layout) of `key`, created on first use.
    pub(crate) fn layout(&mut self, adapter: &dyn GraphicsAdapter, key: LayoutKey) -> (BindGroupLayoutId, PipelineLayoutId) {
        if let Some(&l) = self.layouts.get(&key) {
            return l;
        }
        let bgl = adapter.create_bind_group_layout(&BindGroupLayoutDesc { entries: layout_entries(key) });
        let pl = adapter.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![bgl] });
        self.layouts.insert(key, (bgl, pl));
        (bgl, pl)
    }

    /// The linear or nearest clamping sampler.
    pub(crate) fn sampler(&mut self, adapter: &dyn GraphicsAdapter, linear: bool) -> SamplerId {
        let (slot, filter) =
            if linear { (&mut self.linear, gpu::FilterMode::Linear) } else { (&mut self.nearest, gpu::FilterMode::Nearest) };
        *slot.get_or_insert_with(|| {
            adapter.create_sampler(&SamplerDesc { mag_filter: filter, min_filter: filter, ..SamplerDesc::default() })
        })
    }

    /// The number of cached pipelines (render + compute), for tests.
    #[cfg(test)]
    pub(crate) fn pipeline_count(&self) -> usize {
        self.render.len() + self.compute.len()
    }

    /// Releases the GPU objects.
    pub fn release(&mut self, adapter: &dyn GraphicsAdapter) {
        for (_, p) in self.render.drain() {
            adapter.release(Resource::RenderPipeline(p));
        }
        for (_, p) in self.compute.drain() {
            adapter.release(Resource::ComputePipeline(p));
        }
        for (_, m) in self.modules.drain() {
            adapter.release(Resource::ShaderModule(m));
        }
        for (_, (bgl, pl)) in self.layouts.drain() {
            adapter.release(Resource::PipelineLayout(pl));
            adapter.release(Resource::BindGroupLayout(bgl));
        }
        for s in [self.linear.take(), self.nearest.take()].into_iter().flatten() {
            adapter.release(Resource::Sampler(s));
        }
    }
}

impl Context {
    /// Stages uniform `data` (a multiple of 4 bytes) for the commands recorded next. May end an open render pass
    /// (a full upload arena submits): call before beginning the pass that uses it.
    fn stage_uniform(&mut self, data: &[u8]) -> BindingResource {
        let (buffer, offset) = self.stream.stage(data, 256);
        BindingResource::Buffer { buffer, offset, size: Some(data.len() as u64) }
    }

    /// Starts an operation (they nest): its temporaries live until the outermost one ends.
    fn op_begin(&mut self) {
        self.passes.depth += 1;
    }

    /// Ends an operation; the outermost one releases the temporaries after the next submit.
    fn op_end(&mut self) {
        self.passes.depth -= 1;
        if self.passes.depth == 0 {
            for r in std::mem::take(&mut self.passes.temps) {
                self.stream.release_after_submit(r);
            }
        }
    }

    /// A bind group released when the operation ends (after the next submit).
    fn temp_bind_group(&mut self, layout: BindGroupLayoutId, entries: Vec<BindGroupEntry>) -> BindGroupId {
        let g = self.adapter.create_bind_group(&gpu::BindGroupDesc { layout, entries });
        self.passes.temps.push(Resource::BindGroup(g));
        g
    }

    /// A view released when the operation ends (after the next submit).
    fn temp_view(&mut self, texture: gpu::TextureId, desc: &gpu::TextureViewDesc) -> TextureViewId {
        let v = self.adapter.create_texture_view(texture, desc);
        self.passes.temps.push(Resource::TextureView(v));
        v
    }
}

/// A single-level, single-layer 2D view descriptor.
fn view2d(format: Option<TextureFormat>, level: u32, layer: u32, aspect: gpu::TextureAspect) -> gpu::TextureViewDesc {
    gpu::TextureViewDesc {
        format,
        dimension: Some(ViewDimension::D2),
        aspect,
        base_mip_level: level,
        mip_level_count: Some(1),
        base_array_layer: layer,
        array_layer_count: Some(1),
    }
}

/// `f32`s as little-endian bytes.
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// `u32`s as little-endian bytes.
fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}
